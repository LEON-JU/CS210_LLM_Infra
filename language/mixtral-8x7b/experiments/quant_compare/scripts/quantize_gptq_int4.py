#!/usr/bin/env python3
from __future__ import annotations

import argparse
import enum
import importlib.metadata
import json
import logging
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psutil
import torch
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from transformers import AutoTokenizer


DEFAULT_SOURCE_MODEL = "/root/autodl-fs/model"
DEFAULT_OUTPUT_MODEL = "/root/autodl-fs/model-gptq-int4-w4a16-g128"
DEFAULT_DATASET = "/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl"
DEFAULT_MANIFEST_DIR = "/root/mixtral-8x7b/experiments/quant_compare/manifests"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("quantize_gptq_int4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize Mixtral to GPTQ INT4 / W4A16.")
    parser.add_argument("--source-model", default=DEFAULT_SOURCE_MODEL)
    parser.add_argument("--output-model", default=DEFAULT_OUTPUT_MODEL)
    parser.add_argument("--dataset-path", default=DEFAULT_DATASET)
    parser.add_argument("--manifest-dir", default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--calibration-samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20240530)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--model-seqlen", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--attn-implementation", choices=["sdpa", "flash_attention_2", "eager"], default="sdpa")
    parser.add_argument("--desc-act", action="store_true")
    parser.add_argument("--use-exllama", action="store_true")
    return parser.parse_args()


def require_deps() -> None:
    missing = []
    try:
        import auto_gptq  # noqa: F401
    except Exception as exc:
        missing.append(f"auto-gptq: {type(exc).__name__}: {exc}")

    if missing:
        print("Missing GPTQ quantization dependencies:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        print(
            "Install them in the data-disk environment with: python -m pip install auto-gptq peft==0.10.0",
            file=sys.stderr,
        )
        sys.exit(1)


def resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def get_dist_version(distribution_name: str) -> str:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def build_max_memory() -> dict | None:
    if not torch.cuda.is_available():
        return None

    max_memory = {}
    for device_idx in range(torch.cuda.device_count()):
        total_gib = torch.cuda.get_device_properties(device_idx).total_memory // (1024 ** 3)
        usable_gib = max(total_gib - 6, 8)
        max_memory[device_idx] = f"{usable_gib}GiB"

    cpu_gib = int(psutil.virtual_memory().available * 0.8 / (1024 ** 3))
    max_memory["cpu"] = f"{max(cpu_gib, 16)}GiB"
    return max_memory


def build_quant_examples(tokenizer, texts: list[str], max_length: int) -> list[dict]:
    examples = []
    for text in texts:
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        examples.append(
            {
                "input_ids": encoded["input_ids"][0],
                "attention_mask": encoded["attention_mask"][0],
            }
        )
    return examples


def load_calibration_texts(dataset_path: Path, sample_count: int, seed: int) -> tuple[list[str], dict]:
    df = pd.read_pickle(dataset_path)
    if "input" not in df.columns:
        raise RuntimeError(f"Dataset {dataset_path} does not contain an 'input' column")
    if len(df) < sample_count:
        raise RuntimeError(f"Dataset only has {len(df)} rows, cannot sample {sample_count}")

    rng = random.Random(seed)
    chosen_indices = sorted(rng.sample(range(len(df)), sample_count))
    sampled = df.iloc[chosen_indices]
    texts = sampled["input"].astype(str).tolist()
    dataset_counts = Counter(sampled["dataset"].astype(str).tolist()) if "dataset" in sampled.columns else {}
    manifest = {
        "dataset_path": str(dataset_path),
        "sample_count": sample_count,
        "seed": seed,
        "sample_indices": chosen_indices,
        "dataset_breakdown": dict(sorted(dataset_counts.items())),
    }
    return texts, manifest


def dump_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, enum.Enum):
        return obj.value
    return obj


def summarize_output_dir(output_model: Path) -> dict:
    safetensors_files = sorted(p.name for p in output_model.glob("*.safetensors"))
    required_files = {
        "config.json": (output_model / "config.json").exists(),
        "generation_config.json": (output_model / "generation_config.json").exists(),
        "tokenizer_config.json": (output_model / "tokenizer_config.json").exists(),
    }
    return {
        "output_dir": str(output_model),
        "safetensors_files": safetensors_files,
        "required_files": required_files,
    }


def main() -> None:
    args = parse_args()
    require_deps()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPTQ quantization.")

    source_model = Path(args.source_model)
    output_model = Path(args.output_model)
    dataset_path = Path(args.dataset_path)
    manifest_dir = Path(args.manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now(timezone.utc)
    log.info("GPTQ quantization job started")
    log.info("Source model: %s", source_model)
    log.info("Output model: %s", output_model)
    log.info(
        "Quantization settings: bits=%d group_size=%d calibration_samples=%d model_seqlen=%d batch_size=%d dtype=%s",
        args.bits,
        args.group_size,
        args.calibration_samples,
        args.model_seqlen,
        args.batch_size,
        args.dtype,
    )
    log.info("Calibration dataset: %s", dataset_path)

    log.info("Preparing calibration texts")
    calibration_texts, calibration_manifest = load_calibration_texts(
        dataset_path=dataset_path,
        sample_count=args.calibration_samples,
        seed=args.seed,
    )
    log.info(
        "Prepared %d calibration samples with seed=%d",
        len(calibration_texts),
        args.seed,
    )

    log.info("Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        str(source_model),
        padding_side="left",
        trust_remote_code=True,
        local_files_only=source_model.exists(),
    )
    tokenizer.pad_token = tokenizer.eos_token
    log.info("Tokenizer loaded")

    quant_config = BaseQuantizeConfig(
        bits=args.bits,
        group_size=args.group_size,
        damp_percent=0.1,
        desc_act=args.desc_act,
        static_groups=False,
        sym=True,
        true_sequential=True,
    )

    log.info("Tokenizing calibration samples")
    quant_examples = build_quant_examples(
        tokenizer=tokenizer,
        texts=calibration_texts,
        max_length=args.model_seqlen,
    )
    log.info("Built %d tokenized calibration samples", len(quant_examples))

    quant_manifest = {
        "source_model": str(source_model),
        "output_model": str(output_model),
        "dataset_path": str(dataset_path),
        "bits": args.bits,
        "group_size": args.group_size,
        "model_seqlen": args.model_seqlen,
        "batch_size": args.batch_size,
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "desc_act": args.desc_act,
        "use_exllama": args.use_exllama,
        "calibration_samples": args.calibration_samples,
        "seed": args.seed,
        "command": sys.argv,
        "env": {
            "HF_HOME": os.environ.get("HF_HOME"),
            "TRANSFORMERS_CACHE": os.environ.get("TRANSFORMERS_CACHE"),
            "HF_DATASETS_CACHE": os.environ.get("HF_DATASETS_CACHE"),
            "HUGGINGFACE_HUB_CACHE": os.environ.get("HUGGINGFACE_HUB_CACHE"),
            "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME"),
            "PIP_CACHE_DIR": os.environ.get("PIP_CACHE_DIR"),
            "TMPDIR": os.environ.get("TMPDIR"),
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": get_dist_version("transformers"),
            "pandas": pd.__version__,
            "auto_gptq": get_dist_version("auto-gptq"),
            "peft": get_dist_version("peft"),
        },
        "started_at_utc": started_at.isoformat(),
    }

    dump_json(manifest_dir / "gptq_calibration_manifest.json", calibration_manifest)
    dump_json(manifest_dir / "gptq_quant_config.json", quant_manifest)
    log.info("Wrote manifests to %s", manifest_dir)

    log.info("Loading unquantized model with auto_gptq")
    model = AutoGPTQForCausalLM.from_pretrained(
        str(source_model),
        quantize_config=quant_config,
        max_memory=build_max_memory(),
        trust_remote_code=True,
        local_files_only=source_model.exists(),
        torch_dtype=resolve_dtype(args.dtype),
        use_safetensors=True,
    )
    log.info("Model loaded, starting GPTQ quantization")
    model.quantize(
        quant_examples,
        batch_size=args.batch_size,
        use_triton=False,
        use_cuda_fp16=(resolve_dtype(args.dtype) == torch.float16),
        cache_examples_on_gpu=False,
    )
    log.info("GPTQ quantization finished")

    output_model.mkdir(parents=True, exist_ok=True)
    log.info("Saving quantized checkpoint to %s", output_model)
    model.save_quantized(
        str(output_model),
        use_safetensors=True,
        safetensors_metadata={"format": "pt"},
    )
    tokenizer.save_pretrained(output_model)
    log.info("Checkpoint and tokenizer saved")

    log.info("Reloading quantized checkpoint for verification")
    reloaded = AutoGPTQForCausalLM.from_quantized(
        str(output_model),
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        disable_exllama=True,
        disable_exllamav2=True,
    )
    log.info("Reload verification finished")

    finished_at = datetime.now(timezone.utc)
    quant_manifest["finished_at_utc"] = finished_at.isoformat()
    quant_manifest["output_summary"] = summarize_output_dir(output_model)
    quant_manifest["reload_quantization_config"] = to_jsonable(dict(getattr(reloaded.model.config, "quantization_config", {}) or {}))
    dump_json(manifest_dir / "gptq_quant_config.json", quant_manifest)
    log.info("Final manifest updated")
    log.info("GPTQ quantization job completed successfully")

    print(json.dumps(quant_manifest["output_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
