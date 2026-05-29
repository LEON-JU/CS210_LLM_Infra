#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import is_flash_attn_2_available


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load Mixtral with bitsandbytes post-training quantization and optionally save the quantized artifact."
    )
    parser.add_argument(
        "--model-path",
        default="/root/autodl-fs/model",
        help="Source Hugging Face model directory or model id.",
    )
    parser.add_argument(
        "--output-dir",
        default="/root/autodl-fs/model-bnb-4bit",
        help="Directory for the quantized model/tokenizer artifact.",
    )
    parser.add_argument(
        "--quantization",
        choices=["bnb-4bit", "bnb-8bit"],
        default="bnb-4bit",
        help="Bitsandbytes post-training quantization mode.",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["flash_attention_2", "sdpa", "eager"],
        default="sdpa",
        help="Attention implementation used while loading the model.",
    )
    parser.add_argument(
        "--skip-save",
        action="store_true",
        help="Only verify that quantized loading works; do not write output-dir.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Load model-path and print quantization/dtype diagnostics without saving.",
    )
    return parser.parse_args()


def build_quantization_config(mode: str) -> BitsAndBytesConfig:
    if mode == "bnb-8bit":
        return BitsAndBytesConfig(load_in_8bit=True)

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def print_model_diagnostics(model) -> None:
    quantization_config = getattr(model.config, "quantization_config", None)
    print(f"Quantization config: {quantization_config}")

    module_counts = Counter(type(module).__name__ for module in model.modules())
    for module_name in ["Linear4bit", "Linear8bitLt", "Linear"]:
        count = module_counts.get(module_name, 0)
        if count:
            print(f"{module_name} modules: {count}")

    param_dtypes = Counter(str(param.dtype) for param in model.parameters())
    print(f"Parameter dtypes: {dict(sorted(param_dtypes.items()))}")

    param_classes = Counter(type(param).__name__ for param in model.parameters())
    interesting_param_classes = {
        name: count
        for name, count in sorted(param_classes.items())
        if "4bit" in name.lower() or "8bit" in name.lower() or name == "Parameter"
    }
    print(f"Parameter classes: {interesting_param_classes}")

    first_quantized_module = next(
        (
            (name, module)
            for name, module in model.named_modules()
            if type(module).__name__ in {"Linear4bit", "Linear8bitLt"}
        ),
        None,
    )
    if first_quantized_module is not None:
        name, module = first_quantized_module
        weight = getattr(module, "weight", None)
        print(f"First quantized module: {name} ({type(module).__name__})")
        print(f"First quantized weight class: {type(weight).__name__}")
        print(f"First quantized weight dtype: {getattr(weight, 'dtype', None)}")

    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        used_bytes = total_bytes - free_bytes
        print(
            "GPU 0 memory: "
            f"used {used_bytes / (1024 ** 3):.2f} GiB / {total_bytes / (1024 ** 3):.2f} GiB"
        )


def main() -> None:
    args = get_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for bitsandbytes quantization.")
    if args.attn_implementation == "flash_attention_2" and not is_flash_attn_2_available():
        raise RuntimeError(
            "flash_attention_2 was requested, but flash-attn 2 is not available. "
            "Use --attn-implementation sdpa if you do not need flash-attn."
        )

    model_path = Path(args.model_path)
    local_files_only = model_path.exists()
    output_dir = Path(args.output_dir)

    quantization_config = None if args.verify_only else build_quantization_config(args.quantization)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        padding_side="left",
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "use_safetensors": True,
        "local_files_only": local_files_only,
        "attn_implementation": args.attn_implementation,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        **model_kwargs,
    )
    model.eval()

    print(f"Loaded model from {args.model_path}")
    print_model_diagnostics(model)

    if args.skip_save or args.verify_only:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved quantized model and tokenizer to {output_dir}")


if __name__ == "__main__":
    main()
