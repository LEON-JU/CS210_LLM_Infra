import array
import os
import pickle
import queue
import threading
import time
from pathlib import Path

import mlperf_loadgen as lg
import numpy as np
import torch
from tqdm.auto import tqdm

from dataset import Dataset, build_query_cache_path
from SUT import gen_kwargs, log, SUT


class VLLMSUT(SUT):
    def __init__(
        self,
        model_path=None,
        dtype="bfloat16",
        device="cpu",
        batch_size=None,
        total_sample_count=24576,
        dataset_path=None,
        use_cached_outputs=False,
        workers=1,
        attn_implementation="flash_attention_2",
        quantization=None,
        output_log_dir=None,
        vllm_tensor_parallel_size=None,
        vllm_gpu_memory_utilization=None,
        vllm_max_model_len=None,
    ):
        self.model_path = model_path or "mistralai/Mixtral-8x7B-Instruct-v0.1"
        self.device = device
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
            batch_size = 32 if "cuda" in device else 1
        self.batch_size = batch_size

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

        self.vllm_tensor_parallel_size = (
            vllm_tensor_parallel_size
            if vllm_tensor_parallel_size is not None
            else (torch.cuda.device_count() if "cuda" in self.device else 1)
        )
        self.vllm_gpu_memory_utilization = (
            0.9 if vllm_gpu_memory_utilization is None else vllm_gpu_memory_utilization
        )
        self.vllm_max_model_len = vllm_max_model_len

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

    def load_model(self):
        try:
            from vllm import LLM, SamplingParams
        except Exception as exc:
            raise RuntimeError(
                "vLLM backend was requested, but importing vllm failed. "
                "Install vllm in the active environment before using --backend vllm."
            ) from exc

        dtype_map = {
            "bfloat16": "bfloat16",
            "float16": "float16",
            "float32": "float32",
        }
        vllm_dtype = dtype_map.get(str(self.amp_dtype).split(".")[-1], "auto")

        llm_kwargs = {
            "model": self.model_path,
            "tokenizer": self.model_path,
            "tensor_parallel_size": self.vllm_tensor_parallel_size,
            "dtype": vllm_dtype,
            "gpu_memory_utilization": self.vllm_gpu_memory_utilization,
            "trust_remote_code": True,
            "disable_log_stats": False,
            "max_num_seqs": self.batch_size,
        }
        if self.vllm_max_model_len is not None:
            llm_kwargs["max_model_len"] = self.vllm_max_model_len

        self.model = LLM(**llm_kwargs)
        self.tokenizer = self.data_object.tokenizer
        self.sampling_params = SamplingParams(
            min_tokens=gen_kwargs["min_new_tokens"],
            max_tokens=gen_kwargs["max_new_tokens"],
            temperature=0.0,
            top_p=1.0,
        )

        print("Loaded vLLM model")
        print("Loaded tokenizer")
        print(f"vLLM tensor_parallel_size: {self.vllm_tensor_parallel_size}")
        print(f"vLLM gpu_memory_utilization: {self.vllm_gpu_memory_utilization}")
        print(f"Quantization: {self.quantization or 'prequantized-or-none'}")

    def process_queries(self):
        while True:
            qitem = self.query_queue.get()
            if qitem is None:
                break

            query_ids = [q.index for q in qitem]
            fname = build_query_cache_path(query_ids)
            _p = Path(fname)
            if self.use_cached_outputs and _p.exists():
                with _p.open(mode="rb") as f:
                    d = pickle.load(f)
                processed_output = d["outputs"]
                tik1 = None
                tik2 = None
                tik3 = None
                tok = None
            else:
                tik1 = time.time()
                batch_texts = []
                input_dataset = []
                prompt_lens = []
                for q in qitem:
                    batch_texts.append(self.data_object.input_texts[q.index])
                    input_dataset.append(self.data_object.dataset_names[q.index])
                    prompt_lens.append(self.data_object.input_lens[q.index])

                tik2 = time.time()
                outputs = self.model.generate(batch_texts, self.sampling_params)
                tik3 = time.time()

                pred_output_tokens = []
                for output in outputs:
                    token_ids = output.outputs[0].token_ids if output.outputs else []
                    pred_output_tokens.append(token_ids)

                max_gen_len = max((len(tokens) for tokens in pred_output_tokens), default=0)
                padded = []
                for tokens in pred_output_tokens:
                    padded_tokens = tokens + [0] * (max_gen_len - len(tokens))
                    padded.append(padded_tokens)
                pred_output_tensor = torch.tensor(padded, dtype=torch.int64)

                processed_output = self.data_object.postProcess(
                    pred_output_tensor,
                    length=0,
                    query_id_list=query_ids,
                    dataset_list=input_dataset,
                )

            for i in range(len(qitem)):
                output_tokens = np.asarray(processed_output[i], dtype=np.int32)
                n_tokens = output_tokens.shape[0]
                response_array = array.array("B", output_tokens.tobytes())
                bi = response_array.buffer_info()
                response = [
                    lg.QuerySampleResponse(
                        qitem[i].id,
                        bi[0],
                        bi[1],
                        n_tokens,
                    )
                ]
                lg.QuerySamplesComplete(response)

            tok = time.time()

            with self.sample_counter_lock:
                self.sample_counter += len(qitem)
                self.test_progress.update(len(qitem))
                print(f"Samples run: {self.sample_counter}")
                if tik1:
                    print(f"\tBatchMaker time: {tik2 - tik1}")
                    print(f"\tvLLM inference time: {tik3 - tik2}")
                    print(f"\tPostprocess time: {tok - tik3}")
                    print(f"\t==== Total time: {tok - tik1}")
                else:
                    print(f"\tLoaded from cache: {_p}")
