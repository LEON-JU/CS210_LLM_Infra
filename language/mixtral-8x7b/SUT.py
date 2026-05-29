import os
import json
import time
import csv
import numpy as np
import array
import subprocess
import shutil
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.nn.functional import pad
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
    LogitsProcessorList,
)
from transformers.generation.streamers import BaseStreamer
from transformers.utils import is_flash_attn_2_available

import pickle
import time
import threading
import queue
from tqdm.auto import tqdm

import logging
from typing import TYPE_CHECKING, Optional, List
from pathlib import Path
from types import MethodType

import mlperf_loadgen as lg
from dataset import Dataset, build_query_cache_path

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("Mixtral-8x7B-Instruct-v0.1")

gen_kwargs = {
    # "min_new_tokens": 1,
    "min_new_tokens": 2,
    "max_new_tokens": 1024,
    "do_sample": False,
    "temperature": None,
    "top_p": None,
}


class StopAfterSequence(LogitsProcessor):
    """Logits processor (to use with HuggingFace `generate()` method :
    https://huggingface.co/docs/transformers/v4.24.0/en/main_classes/
    text_generation#transformers.generation_utils.GenerationMixin).

    This logits processor makes that when the model generates a specified
    stopping sequence, it stops generating new tokens

    Args:
        stop_seq (List[int]): ID of the space token.
        eos_token_id (int): ID of the EOS token.
        device (str): Device that the model is running
    """

    def __init__(
        self,
        eos_token_id: int,
        stop_seq: List[int] = [13, 13940, 28832, 13],
        device="cpu",
    ):
        super().__init__()
        assert len(stop_seq) >= 1
        self.device = device
        self.stop_seq = torch.tensor(stop_seq, dtype=torch.long).to(device)
        self.stop_seq_length = len(stop_seq)
        self.eos_token_id = eos_token_id

    def check_stop_condition(self, input_ids: torch.LongTensor):
        stop_condition_met = (
            input_ids[:, -self.stop_seq_length:] == self.stop_seq
        ).all(dim=1)
        return stop_condition_met

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if input_ids.size(1) > self.stop_seq_length:
            forced_eos = torch.full(
                (scores.size(1),), -float("inf")).to(self.device)
            forced_eos[self.eos_token_id] = 0
            scores[self.check_stop_condition(input_ids)] = forced_eos
        return scores


class FirstTokenStreamer(BaseStreamer):
    """Streams first tokens to a 'holder'"""

    def __init__(
        self, first_token, tokens_cache=None, is_first_token=True, response_ids=None
    ):
        """Response ids added to 'sign' the first token"""

        self.first_token = first_token  # Queue for first token
        self.is_first_token = is_first_token

        # Cache for subsequent generated tokens
        self.response_ids = response_ids or []
        batch_size = max(len(self.response_ids), 1)
        if tokens_cache is None:
            self.tokens_cache = [[] for _ in range(batch_size)]
        else:
            self.tokens_cache = tokens_cache

        if isinstance(self.is_first_token, bool):
            self.is_first_token = [self.is_first_token] * batch_size

        # The first tokens sent to the streamer are actually the input prompts
        self.is_prompt = True

    def put(self, value):
        """Caches the tokens as they're generated."""

        # Prompts are streamed first so we need to skip the first time value
        # that arrives
        if self.is_prompt:
            self.is_prompt = False
            return

        if isinstance(value, torch.Tensor):
            if value.dim() == 0:
                step_tokens = [value.item()]
            else:
                step_tokens = value.detach().cpu().tolist()
        else:
            step_tokens = list(value)

        if step_tokens and isinstance(step_tokens[0], list):
            flat_tokens = []
            for row in step_tokens:
                flat_tokens.extend(row)
            step_tokens = flat_tokens

        for idx, token in enumerate(step_tokens[: len(self.response_ids)]):
            if self.is_first_token[idx]:
                # Add generated first token together with its query response_id to
                # first tokens queue
                self.first_token.put((token, self.response_ids[idx]))
                self.is_first_token[idx] = False

            self.tokens_cache[idx].append(token)

    def end(self):
        pass

    def get_out_tokens(self):
        return self.tokens_cache


class SUT:
    def __init__(
        self,
        model_path=None,
        dtype="bfloat16",
        device="cpu",
        gpu_placement="split2",
        parallel_mode="layer",
        batch_size=None,
        total_sample_count=24576,
        dataset_path=None,
        use_cached_outputs=False,
        # Set this to True *only for test accuracy runs* in case your
        # prior session was killed partway through
        workers=1,
        attn_implementation="flash_attention_2",
        quantization=None,
        output_log_dir=None,
    ):

        self.model_path = model_path or "mistralai/Mixtral-8x7B-Instruct-v0.1"
        self.device = device
        self.gpu_placement = gpu_placement
        self.parallel_mode = parallel_mode
        self.total_sample_count = total_sample_count
        self._is_local_model = Path(self.model_path).exists()
        self.attn_implementation = attn_implementation
        self.quantization = quantization
        self.output_log_dir = Path(output_log_dir or "output-logs")
        self._is_prequantized_model = self._detect_prequantized_model()
        self._gpu_profiler_enabled = (
            "cuda" in self.device and os.getenv("MIXTRAL_GPU_PROFILER", "1") != "0"
        )
        self._gpu_profiler_interval_sec = float(
            os.getenv("MIXTRAL_GPU_PROFILER_INTERVAL_SEC", "1.0")
        )
        self._gpu_profiler_thread = None
        self._gpu_profiler_stop_event = threading.Event()
        self._gpu_profiler_samples = []
        self._gpu_profile_dir = self.output_log_dir / "gpu_profile"

        if not batch_size:
            if device == "cpu":
                batch_size = 1
            else:
                batch_size = 32  # Reduce to 8 if using 4 GPUs, 16 for 8.
        self.batch_size = batch_size

        # dtype
        if dtype == "bfloat16":
            self.amp_enabled = True
            self.amp_dtype = torch.bfloat16
        elif dtype == "float16":
            self.amp_enabled = True
            self.amp_dtype = torch.float16
        else:
            self.amp_enabled = False
            self.amp_dtype = torch.float32

        if "cuda" in self.device:
            assert torch.cuda.is_available(), "torch gpu is not available, exiting..."
            if self.parallel_mode in {"layer", "expert"} and self.gpu_placement == "split2" and torch.cuda.device_count() < 2:
                raise RuntimeError(
                    "gpu_placement='split2' requires at least 2 visible CUDA devices because this "
                    "mode explicitly splits model layers across cuda:0 and cuda:1."
                )
            if self.parallel_mode == "tensor" and torch.cuda.device_count() < 2:
                raise RuntimeError(
                    "parallel_mode='tensor' requires at least 2 visible CUDA devices."
                )

        self.dataset_path = dataset_path
        self.data_object = Dataset(
            self.model_path,
            dataset_path=self.dataset_path,
            total_sample_count=total_sample_count,
            device=self.device,
        )
        self.qsl = lg.ConstructQSL(
            self.data_object.total_sample_count,
            self.data_object.perf_count,
            self.data_object.LoadSamplesToRam,
            self.data_object.UnloadSamplesFromRam,
        )

        self.load_model()

        self.num_workers = workers
        self.worker_threads = [None] * self.num_workers
        self.query_queue = queue.Queue()
        self.test_progress = tqdm(
            total=self.total_sample_count,
            desc="Test progress",
            unit="sample",
            dynamic_ncols=True,
        )

        self.use_cached_outputs = use_cached_outputs
        self.sample_counter = 0
        self.sample_counter_lock = threading.Lock()

    def _detect_prequantized_model(self):
        if not self._is_local_model:
            return False

        config_path = Path(self.model_path) / "config.json"
        if not config_path.exists():
            return False

        try:
            with config_path.open("r", encoding="utf-8") as f:
                config = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False

        quantization_config = config.get("quantization_config") or {}
        return bool(
            quantization_config.get("load_in_4bit")
            or quantization_config.get("_load_in_4bit")
            or quantization_config.get("load_in_8bit")
            or quantization_config.get("_load_in_8bit")
            or quantization_config.get("quant_method") == "gptq"
        )

    def _is_gptq_checkpoint(self, config):
        quantization_config = getattr(config, "quantization_config", None) or {}
        return quantization_config.get("quant_method") == "gptq"

    def _build_two_gpu_device_map(self, config):
        num_layers = getattr(config, "num_hidden_layers", None)
        if num_layers is None:
            raise RuntimeError("Model config does not expose num_hidden_layers")
        if num_layers < 2:
            raise RuntimeError("Mixtral needs at least two layers to split across GPUs")

        split_idx = num_layers // 2
        device_map = {"model.embed_tokens": 0}
        for layer_idx in range(num_layers):
            device_map[f"model.layers.{layer_idx}"] = 0 if layer_idx < split_idx else 1
        device_map["model.norm"] = 1
        device_map["lm_head"] = 1
        return device_map

    def _build_single_gpu_device_map(self, config):
        num_layers = getattr(config, "num_hidden_layers", None)
        if num_layers is None:
            raise RuntimeError("Model config does not expose num_hidden_layers")

        device_map = {"model.embed_tokens": 0}
        for layer_idx in range(num_layers):
            device_map[f"model.layers.{layer_idx}"] = 0
        device_map["model.norm"] = 0
        device_map["lm_head"] = 0
        return device_map

    def _build_expert_parallel_device_map(self, config):
        num_layers = getattr(config, "num_hidden_layers", None)
        num_local_experts = getattr(config, "num_local_experts", None)
        if num_layers is None:
            raise RuntimeError("Model config does not expose num_hidden_layers")
        if num_local_experts is None:
            raise RuntimeError("Model config does not expose num_local_experts")
        if num_local_experts < 2:
            raise RuntimeError("Expert parallel requires at least 2 experts per layer")

        device_map = {
            "model.embed_tokens": 0,
            "model.norm": 0,
            "lm_head": 0,
        }
        split_expert_idx = num_local_experts // 2
        for layer_idx in range(num_layers):
            prefix = f"model.layers.{layer_idx}"
            device_map[f"{prefix}.input_layernorm"] = 0
            device_map[f"{prefix}.post_attention_layernorm"] = 0
            device_map[f"{prefix}.self_attn"] = 0
            device_map[f"{prefix}.block_sparse_moe.gate"] = 0
            for expert_idx in range(num_local_experts):
                device_map[f"{prefix}.block_sparse_moe.experts.{expert_idx}"] = (
                    0 if expert_idx < split_expert_idx else 1
                )
        return device_map

    def _patch_mixtral_expert_parallel_forward(self):
        patched_blocks = 0
        for module_name, module in self.model.named_modules():
            if module.__class__.__name__ != "MixtralSparseMoeBlock":
                continue

            def expert_parallel_forward(block, hidden_states: torch.Tensor):
                batch_size, sequence_length, hidden_dim = hidden_states.shape
                if block.training and block.jitter_noise > 0:
                    hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
                        1.0 - block.jitter_noise, 1.0 + block.jitter_noise
                    )

                hidden_states = hidden_states.view(-1, hidden_dim)
                router_logits = block.gate(hidden_states)

                routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
                routing_weights, selected_experts = torch.topk(routing_weights, block.top_k, dim=-1)
                routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
                routing_weights = routing_weights.to(hidden_states.dtype)

                final_hidden_states = torch.zeros(
                    (batch_size * sequence_length, hidden_dim),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )

                expert_mask = torch.nn.functional.one_hot(
                    selected_experts, num_classes=block.num_experts
                ).permute(2, 1, 0)

                for expert_idx in range(block.num_experts):
                    expert_layer = block.experts[expert_idx]
                    idx, top_x = torch.where(expert_mask[expert_idx])
                    if top_x.numel() == 0:
                        continue

                    current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
                    try:
                        expert_device = next(expert_layer.parameters()).device
                    except StopIteration:
                        expert_device = current_state.device

                    current_state = current_state.to(expert_device, non_blocking=True)
                    current_routing_weights = routing_weights[top_x, idx, None].to(
                        expert_device, non_blocking=True
                    )
                    current_hidden_states = expert_layer(current_state) * current_routing_weights

                    final_hidden_states.index_add_(
                        0,
                        top_x,
                        current_hidden_states.to(hidden_states.device, dtype=hidden_states.dtype),
                    )

                final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
                return final_hidden_states, router_logits

            module.forward = MethodType(expert_parallel_forward, module)
            patched_blocks += 1

        if patched_blocks == 0:
            raise RuntimeError(
                "parallel_mode='expert' was requested, but no MixtralSparseMoeBlock modules were found to patch."
            )
        log.info("Patched %d MixtralSparseMoeBlock modules for expert parallel cross-device routing", patched_blocks)

    def _build_device_map(self, config):
        if "cuda" not in str(self.device):
            return None

        if self.parallel_mode == "tensor":
            return None

        if self.parallel_mode == "expert":
            if self.gpu_placement != "split2":
                raise RuntimeError("parallel_mode='expert' requires gpu_placement='split2'")
            return self._build_expert_parallel_device_map(config)

        if self.parallel_mode == "layer":
            if self.gpu_placement == "single":
                return self._build_single_gpu_device_map(config)
            if self.gpu_placement == "split2":
                return self._build_two_gpu_device_map(config)
        raise ValueError(f"Unsupported gpu_placement: {self.gpu_placement}")

    def _build_quantization_config(self):
        if self.quantization is None:
            return None

        if self.quantization == "bnb-8bit":
            return BitsAndBytesConfig(load_in_8bit=True)

        if self.quantization == "bnb-4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        raise ValueError(f"Unsupported quantization mode: {self.quantization}")

    def _validate_gpu_only_placement(self):
        if self.parallel_mode == "tensor":
            allowed_cuda_indices = tuple(range(torch.cuda.device_count()))
            bad_tensors = []
            for name, tensor in list(self.model.named_parameters()) + list(self.model.named_buffers()):
                if tensor.is_meta or tensor.device.type != "cuda" or tensor.device.index not in allowed_cuda_indices:
                    bad_tensors.append((name, str(tensor.device)))
            if bad_tensors:
                preview = bad_tensors[:20]
                raise RuntimeError(
                    f"Model still has non-GPU tensors after tensor parallel load (showing up to 20): {preview}"
                )
            log.info("Tensor parallel load validated across visible CUDA devices")
            for device_idx in allowed_cuda_indices:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
                used_bytes = total_bytes - free_bytes
                log.info(
                    "GPU %d memory after model load: used %.2f GiB / %.2f GiB, free %.2f GiB",
                    device_idx,
                    used_bytes / (1024 ** 3),
                    total_bytes / (1024 ** 3),
                    free_bytes / (1024 ** 3),
                )
            return

        device_map = getattr(self.model, "hf_device_map", None)
        if not device_map:
            raise RuntimeError("Model does not expose an hf_device_map after loading")

        normalized_map = {}
        for module_name, placement in device_map.items():
            if isinstance(placement, torch.device):
                placement = str(placement)
            elif isinstance(placement, int):
                placement = f"cuda:{placement}"
            else:
                placement = str(placement)
            normalized_map[module_name] = placement

        if self.gpu_placement == "single":
            allowed_cuda_indices = (0,)
        else:
            allowed_cuda_indices = tuple(range(torch.cuda.device_count()))
        bad_modules = {}
        for name, dev in normalized_map.items():
            if dev.startswith("cpu") or dev.startswith("disk"):
                bad_modules[name] = dev
                continue
            if dev.startswith("cuda:"):
                try:
                    device_idx = int(dev.split(":", 1)[1])
                except ValueError:
                    bad_modules[name] = dev
                    continue
                if device_idx not in allowed_cuda_indices:
                    bad_modules[name] = dev

        if bad_modules:
            raise RuntimeError(
                f"Unexpected CPU/disk offload in hf_device_map: {bad_modules}"
            )

        bad_tensors = []
        for name, tensor in list(self.model.named_parameters()) + list(self.model.named_buffers()):
            if tensor.is_meta or tensor.device.type != "cuda" or tensor.device.index not in allowed_cuda_indices:
                bad_tensors.append((name, str(tensor.device)))

        if bad_tensors:
            preview = bad_tensors[:20]
            raise RuntimeError(
                f"Model still has non-GPU tensors after load (showing up to 20): {preview}"
            )

        log.info("Final hf_device_map:")
        for module_name in sorted(normalized_map):
            log.info("  %s -> %s", module_name, normalized_map[module_name])

        for device_idx in allowed_cuda_indices:
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
            used_bytes = total_bytes - free_bytes
            log.info(
                "GPU %d memory after model load: used %.2f GiB / %.2f GiB, free %.2f GiB",
                device_idx,
                used_bytes / (1024 ** 3),
                total_bytes / (1024 ** 3),
                free_bytes / (1024 ** 3),
            )

    def _gpu_profiler_query(self):
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi is None:
            raise RuntimeError("nvidia-smi is not available; cannot run GPU profiler")

        query_fields = (
            "index,timestamp,utilization.gpu,utilization.memory,"
            "memory.used,memory.total,power.draw"
        )
        result = subprocess.run(
            [
                nvidia_smi,
                f"--query-gpu={query_fields}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        rows = []
        sample_epoch = time.time()
        for line in result.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 7:
                continue
            rows.append(
                {
                    "sample_epoch": sample_epoch,
                    "gpu_index": int(parts[0]),
                    "gpu_timestamp": parts[1],
                    "utilization_gpu": float(parts[2]),
                    "utilization_memory": float(parts[3]),
                    "memory_used_mb": float(parts[4]),
                    "memory_total_mb": float(parts[5]),
                    "power_draw_w": float(parts[6]),
                }
            )
        return rows

    def _gpu_profiler_loop(self):
        while not self._gpu_profiler_stop_event.is_set():
            try:
                self._gpu_profiler_samples.extend(self._gpu_profiler_query())
            except Exception as exc:
                log.warning("GPU profiler sampling failed: %s", exc)
                break
            self._gpu_profiler_stop_event.wait(self._gpu_profiler_interval_sec)

    def _write_gpu_profile_outputs(self):
        if not self._gpu_profiler_samples:
            log.warning("GPU profiler collected no samples")
            return

        self._gpu_profile_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self._gpu_profile_dir / "gpu_profile.csv"
        summary_path = self._gpu_profile_dir / "gpu_profile_summary.json"

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "sample_epoch",
                    "gpu_index",
                    "gpu_timestamp",
                    "utilization_gpu",
                    "utilization_memory",
                    "memory_used_mb",
                    "memory_total_mb",
                    "power_draw_w",
                ],
            )
            writer.writeheader()
            writer.writerows(self._gpu_profiler_samples)

        per_gpu = {}
        per_sample = {}
        for row in self._gpu_profiler_samples:
            gpu_idx = row["gpu_index"]
            per_gpu.setdefault(gpu_idx, []).append(row)
            per_sample.setdefault(row["sample_epoch"], {})[gpu_idx] = row

        summary = {
            "sample_count": len(per_sample),
            "interval_sec": self._gpu_profiler_interval_sec,
            "gpus": {},
            "overlap": {
                "both_gpus_busy_samples": 0,
                "single_gpu_busy_samples": 0,
                "idle_samples": 0,
                "busy_threshold_utilization_gpu": 10.0,
            },
        }

        busy_threshold = summary["overlap"]["busy_threshold_utilization_gpu"]
        for gpu_idx, rows in sorted(per_gpu.items()):
            util_values = [row["utilization_gpu"] for row in rows]
            mem_values = [row["memory_used_mb"] for row in rows]
            power_values = [row["power_draw_w"] for row in rows]
            summary["gpus"][str(gpu_idx)] = {
                "avg_utilization_gpu": round(sum(util_values) / len(util_values), 2),
                "max_utilization_gpu": round(max(util_values), 2),
                "avg_memory_used_mb": round(sum(mem_values) / len(mem_values), 2),
                "max_memory_used_mb": round(max(mem_values), 2),
                "avg_power_draw_w": round(sum(power_values) / len(power_values), 2),
                "max_power_draw_w": round(max(power_values), 2),
            }

        for gpu_rows in per_sample.values():
            busy_gpu_count = sum(
                1
                for row in gpu_rows.values()
                if row["utilization_gpu"] >= busy_threshold
            )
            if busy_gpu_count >= 2:
                summary["overlap"]["both_gpus_busy_samples"] += 1
            elif busy_gpu_count == 1:
                summary["overlap"]["single_gpu_busy_samples"] += 1
            else:
                summary["overlap"]["idle_samples"] += 1

        sample_count = max(summary["sample_count"], 1)
        summary["overlap"]["both_gpus_busy_ratio"] = round(
            summary["overlap"]["both_gpus_busy_samples"] / sample_count, 4
        )
        summary["overlap"]["single_gpu_busy_ratio"] = round(
            summary["overlap"]["single_gpu_busy_samples"] / sample_count, 4
        )
        summary["overlap"]["idle_ratio"] = round(
            summary["overlap"]["idle_samples"] / sample_count, 4
        )

        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        plot_path = self._gpu_profile_dir / "gpu_profile.png"
        self._write_gpu_profile_plot(per_gpu, plot_path)

        log.info("GPU profiler CSV written to %s", csv_path)
        log.info("GPU profiler summary written to %s", summary_path)
        log.info("GPU profiler plot written to %s", plot_path)
        log.info("GPU overlap summary: %s", summary["overlap"])

    def _write_gpu_profile_plot(self, per_gpu, plot_path):
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        for gpu_idx, rows in sorted(per_gpu.items()):
            ordered_rows = sorted(rows, key=lambda row: row["sample_epoch"])
            base_time = ordered_rows[0]["sample_epoch"]
            rel_time = [row["sample_epoch"] - base_time for row in ordered_rows]
            gpu_util = [row["utilization_gpu"] for row in ordered_rows]
            mem_used_gb = [row["memory_used_mb"] / 1024.0 for row in ordered_rows]

            axes[0].plot(rel_time, gpu_util, label=f"GPU {gpu_idx}")
            axes[1].plot(rel_time, mem_used_gb, label=f"GPU {gpu_idx}")

        axes[0].set_title("GPU Utilization During Benchmark")
        axes[0].set_ylabel("GPU Utilization (%)")
        axes[0].set_ylim(0, 100)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].set_title("GPU Memory Usage During Benchmark")
        axes[1].set_xlabel("Time Since First Sample (s)")
        axes[1].set_ylabel("Memory Used (GiB)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    def _start_gpu_profiler(self):
        if not self._gpu_profiler_enabled:
            return

        self._gpu_profiler_stop_event.clear()
        self._gpu_profiler_samples = []
        self._gpu_profiler_thread = threading.Thread(
            target=self._gpu_profiler_loop,
            name="gpu-profiler",
            daemon=True,
        )
        self._gpu_profiler_thread.start()
        log.info(
            "GPU profiler started: interval=%.2fs output_dir=%s",
            self._gpu_profiler_interval_sec,
            self._gpu_profile_dir,
        )

    def _stop_gpu_profiler(self):
        if self._gpu_profiler_thread is None:
            return

        self._gpu_profiler_stop_event.set()
        self._gpu_profiler_thread.join()
        self._gpu_profiler_thread = None
        self._write_gpu_profile_outputs()

    def start(self):
        # Create worker threads
        self._start_gpu_profiler()
        for j in range(self.num_workers):
            worker = threading.Thread(target=self.process_queries)
            worker.start()
            self.worker_threads[j] = worker

    def stop(self):
        for _ in range(self.num_workers):
            self.query_queue.put(None)

        for worker in self.worker_threads:
            worker.join()

        self._stop_gpu_profiler()
        if self.test_progress is not None:
            self.test_progress.close()

    def process_queries(self):
        """Processor of the queued queries. User may choose to add batching logic"""

        while True:
            qitem = self.query_queue.get()
            if qitem is None:
                break

            query_ids = [q.index for q in qitem]

            fname = build_query_cache_path(query_ids)
            _p = Path(fname)
            if self.use_cached_outputs and _p.exists():
                # Read cache
                with _p.open(mode="rb") as f:
                    d = pickle.load(f)
                processed_output = d["outputs"]
                tik1 = None
                tik2 = None
                tik3 = None
                tok = None
            else:
                # Construct / collate batch
                max_seq_len = 1024

                tik1 = time.time()

                input_ids_tensor = []
                input_masks_tensor = []
                input_len = []
                input_dataset = []
                batch_texts = []
                datasets = []
                for q in qitem:
                    batch_texts.append(self.data_object.input_texts[q.index])
                    input_len.append(self.data_object.input_lens[q.index])
                    # In case we predict code generation, we can specify an
                    # additional stop sequence
                    input_dataset.append(
                        self.data_object.dataset_names[q.index])

                batch_ids = self.tokenizer.batch_encode_plus(
                    batch_texts, return_tensors="pt", padding=True)
                batch_ids = batch_ids.to(self.device)

                tik2 = time.time()
                _, length = batch_ids.input_ids.shape
                out = self.model.generate(
                    **batch_ids, num_return_sequences=1, **gen_kwargs)
                pred_output_tokens = out
                tik3 = time.time()

                processed_output = self.data_object.postProcess(
                    pred_output_tokens,
                    length=length,
                    query_id_list=query_ids,
                    dataset_list=input_dataset,
                )

            for i in range(len(qitem)):
                output_tokens = np.asarray(processed_output[i], dtype=np.int32)
                n_tokens = output_tokens.shape[0]
                response_array = array.array(
                    "B", output_tokens.tobytes())
                bi = response_array.buffer_info()
                response = [
                    lg.QuerySampleResponse(
                        qitem[i].id,
                        bi[0],
                        bi[1],
                        n_tokens)]
                lg.QuerySamplesComplete(response)

            tok = time.time()

            with self.sample_counter_lock:
                self.sample_counter += len(qitem)
                self.test_progress.update(len(qitem))
                print(f"Samples run: {self.sample_counter}")
                if tik1:
                    print(f"\tBatchMaker time: {tik2 - tik1}")
                    print(f"\tInference time: {tik3 - tik2}")
                    print(f"\tPostprocess time: {tok - tik3}")
                    print(f"\t==== Total time: {tok - tik1}")
                else:
                    print(f"\tLoaded from cache: {_p}")

    def load_model(self):
        model_path = self.model_path
        local_files_only = self._is_local_model
        attn_implementation = self.attn_implementation
        if attn_implementation == "flash_attention_2":
            if not is_flash_attn_2_available():
                raise RuntimeError(
                    "attn_implementation='flash_attention_2' was requested, "
                    "but flash-attn 2 is not available in this environment"
                )

        with tqdm(total=4, desc="Model load", unit="stage", dynamic_ncols=True) as stage_bar:
            stage_bar.set_description("Loading config")
            config = AutoConfig.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=local_files_only,
                attn_implementation=attn_implementation,
            )
            stage_bar.update(1)

            stage_bar.set_description("Loading tokenizer")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                padding_side="left",
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            self.tokenizer.pad_token = self.tokenizer.eos_token
            stage_bar.update(1)

            device_map = self._build_device_map(config)
            quantization_config = self._build_quantization_config()
            stage_bar.set_description("Loading shards")
            load_kwargs = {
                "config": config,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
                "use_safetensors": True,
                "local_files_only": local_files_only,
                "attn_implementation": attn_implementation,
            }
            if device_map is not None:
                load_kwargs["device_map"] = device_map
            if self.parallel_mode == "tensor":
                load_kwargs["tp_plan"] = "auto"
            if self._is_gptq_checkpoint(config):
                try:
                    from auto_gptq import AutoGPTQForCausalLM
                except Exception as exc:
                    raise RuntimeError(
                        "Loading a GPTQ checkpoint requires auto_gptq in the current environment."
                    ) from exc

                gptq_load_kwargs = {
                    "trust_remote_code": True,
                    "local_files_only": local_files_only,
                    "use_safetensors": True,
                    "low_cpu_mem_usage": True,
                    "disable_exllama": True,
                    "disable_exllamav2": True,
                }
                if device_map is not None:
                    gptq_load_kwargs["device_map"] = device_map
                self.model = AutoGPTQForCausalLM.from_quantized(
                    model_path,
                    **gptq_load_kwargs,
                ).model
            elif quantization_config is None and not getattr(config, "quantization_config", None):
                load_kwargs["torch_dtype"] = self.amp_dtype
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    **load_kwargs,
                )
            elif quantization_config is not None:
                load_kwargs["quantization_config"] = quantization_config
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    **load_kwargs,
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    **load_kwargs,
                )
            stage_bar.update(1)

            self.device = torch.device(self.device)
            self.model.eval()
            try:  # for systems with low ram, the below command gives error as some part is offloaded to disk
                self.model = self.model.to(memory_format=torch.channels_last)
            except BaseException:
                pass

            if self.parallel_mode == "expert":
                self._patch_mixtral_expert_parallel_forward()

            stage_bar.set_description("Validating placement")
            self._validate_gpu_only_placement()
            stage_bar.update(1)

        print("Loaded model")
        print("Loaded tokenizer")
        print(f"Attention implementation: {self.model.config._attn_implementation}")
        print(f"Quantization: {self.quantization or 'none'}")
        if "cuda" in str(self.device):
            print(f"Parallel mode: {self.parallel_mode}")
            if self.parallel_mode == "tensor":
                print("Placement: transformers tp_plan=auto across visible CUDA devices")
            elif self.parallel_mode == "expert":
                print("Placement: expert split with self-attn/router on cuda:0 and experts split across cuda:0/cuda:1")
            elif self.gpu_placement == "single":
                print("Placement: single GPU on cuda:0")
            else:
                print("Placement: explicit two-GPU split across cuda:0 and cuda:1")

    def get_sut(self):
        self.sut = lg.ConstructSUT(self.issue_queries, self.flush_queries)
        return self.sut

    def get_qsl(self):
        return self.qsl

    def predict(self, **kwargs):
        raise NotImplementedError

    def issue_queries(self, query_samples):
        """Receives samples from loadgen and adds them to queue. Users may choose to batch here"""

        list_prompts_tokens = []
        list_prompts_attn_masks = []

        print(f"IssueQuery started with {len(query_samples)} samples")
        while len(query_samples) > 0:
            self.query_queue.put(query_samples[: self.batch_size])
            query_samples = query_samples[self.batch_size:]
        print(f"IssueQuery done")

    def flush_queries(self):
        pass

    def __del__(self):
        pass


class SUTServer(SUT):
    def __init__(
        self,
        model_path=None,
        dtype="bfloat16",
        device="cpu",
        total_sample_count=24576,
        dataset_path=None,
        workers=1,
        quantization=None,
        **kwargs,
    ):

        super().__init__(
            model_path=model_path,
            dtype=dtype,
            device=device,
            total_sample_count=total_sample_count,
            dataset_path=dataset_path,
            workers=workers,
            quantization=quantization,
            **kwargs,
        )

        self.first_token_queue = queue.Queue()

    def start(self):
        self._start_gpu_profiler()

        # Create worker threads
        for j in range(self.num_workers):
            worker = threading.Thread(target=self.process_queries)
            worker.start()
            self.worker_threads[j] = worker

        # Create first token response thread
        self.ft_response_thread = threading.Thread(
            target=self.process_first_tokens)
        self.ft_response_thread.start()

    def process_first_tokens(self):

        while True:
            first_token_item = self.first_token_queue.get()

            if first_token_item is None:
                log.info("Exiting First token response thread")
                break

            first_tokens, response_id = first_token_item

            response_data = array.array(
                "B", np.array(
                    first_tokens, np.int32).tobytes())
            bi = response_data.buffer_info()
            response = [lg.QuerySampleResponse(response_id, bi[0], bi[1])]
            lg.FirstTokenComplete(response)

    def process_queries(self):
        """Processor of the queued queries. User may choose to add batching logic"""
        while True:

            qitem = self.query_queue.get()
            if qitem is None:
                break

            qitems = [qitem]
            saw_stop_sentinel = False
            while len(qitems) < self.batch_size:
                try:
                    pending_item = self.query_queue.get_nowait()
                except queue.Empty:
                    break

                if pending_item is None:
                    saw_stop_sentinel = True
                    break

                qitems.append(pending_item)

            if saw_stop_sentinel:
                self.query_queue.put(None)

            input_dataset = [self.data_object.dataset_names[item.index] for item in qitems]

            batch_texts = [self.data_object.input_texts[item.index] for item in qitems]
            batch_ids = self.tokenizer.batch_encode_plus(
                batch_texts, return_tensors="pt", padding=True)
            batch_ids = batch_ids.to(self.device)
            _, length = batch_ids.input_ids.shape

            # TODO: This PoC is super slow with significant overhead. Best to
            # create a patch to `generate`
            tokens_cache = [[] for _ in qitems]
            tokens_streamer = FirstTokenStreamer(
                self.first_token_queue,
                tokens_cache=tokens_cache,
                is_first_token=True,
                response_ids=[item.id for item in qitems],
            )

            _ = self.model.generate(
                **batch_ids,
                num_return_sequences=1,
                streamer=tokens_streamer,
                **gen_kwargs,
            )

            output_tokens = tokens_streamer.get_out_tokens()
            max_output_len = max((len(tokens) for tokens in output_tokens), default=0)
            padded_output_tokens = [
                tokens + [0] * (max_output_len - len(tokens))
                for tokens in output_tokens
            ]
            processed_output = self.data_object.postProcess(
                torch.tensor(padded_output_tokens, dtype=torch.int64),
                length=0,
                query_id_list=[item.index for item in qitems],
                dataset_list=input_dataset,
            )
            responses = []
            for item, sample_output in zip(qitems, processed_output):
                n_tokens = len(sample_output)
                response_array = array.array(
                    "B", np.array(sample_output, np.int32).tobytes()
                )
                bi = response_array.buffer_info()
                responses.append(
                    lg.QuerySampleResponse(
                        item.id,
                        bi[0],
                        bi[1],
                        n_tokens,
                    )
                )
            lg.QuerySamplesComplete(responses)

    def issue_queries(self, query_samples):
        for sample in query_samples:
            self.query_queue.put(sample)

    def stop(self):
        for _ in range(self.num_workers):
            self.query_queue.put(None)

        for worker in self.worker_threads:
            worker.join()

        self._stop_gpu_profiler()
        self.first_token_queue.put(None)
        self.ft_response_thread.join()
