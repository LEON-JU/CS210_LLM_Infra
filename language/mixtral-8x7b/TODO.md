# Mixtral-8x7B SUT Optimization TODO

## Scope

This TODO is for the current `Offline` MLPerf inference project based on the transformers SUT in this repo.

Current priority is:

1. First lock down a better quantization scheme.
2. Then evaluate which backend/runtime optimizations are worth implementing for the course project.

The current reference SUT is the HuggingFace backend in:

- `main.py`
- `SUT.py`
- `dataset.py`

The current 4-bit baseline is the existing bitsandbytes-prequantized model path:

- `/root/autodl-fs/model-bnb-4bit`

## Phase 1: Quantization Selection

### Goal

Choose one fixed quantized model line for later backend optimization work.

The initial candidates are:

- Existing `bnb-4bit` baseline
- New `GPTQ INT4 / W4A16` model

If needed, we can later add:

- AWQ-based INT4

But `GPTQ / INT4 W4A16` is the current preferred next step.

### Task 1.1: Preserve the current bnb-4bit baseline

Deliverables:

- Confirm current model path and config are reproducible.
- Re-run accuracy on the fixed subset.
- Re-run performance at `batch_size=64`.
- Archive logs under `quant_results/` with clear names.

Relevant local code/files:

- `run_offline_accuracy_local.sh`
- `run_offline_performance_bnb4bit_local.sh`
- `evaluate-accuracy.py`
- `SUT.py`

Expected output:

- `bnb-4bit` accuracy result
- `bnb-4bit` performance result at `batch_size=64`

### Task 1.2: Build a GPTQ INT4 / W4A16 candidate

Goal:

- Produce a new quantized checkpoint suitable for inference comparison.

Reference direction from vLLM docs:

- `docs/features/quantization/int4.md`
- `docs/features/quantization/gptqmodel.md`
- `docs/features/quantization/README.md`

Candidate tooling:

- `llm-compressor` GPTQ flow for `W4A16`
- optionally `GPTQModel` if its checkpoint format is easier to run

Questions to resolve during implementation:

- Which toolchain gives the cleanest local checkpoint for our environment?
- Which one integrates with current transformers SUT with the least loader friction?
- Whether group size `128` is a good default for Mixtral here

Deliverables:

- New quantized checkpoint path
- Exact quantization command/script
- Stored config and notes on calibration data

Suggested implementation artifact:

- Add a new script such as `quantize_gptq_int4.py` or `run_quantize_gptq_int4.sh`

### Task 1.3: Accuracy comparison

Goal:

- Compare old `bnb-4bit` against new `GPTQ INT4 / W4A16`

Required experiment:

- Use the same fixed subset as the current accuracy script
- Keep prompt formatting, dataset subset seed, and evaluation path identical

Compare:

- ROUGE-1
- ROUGE-2
- ROUGE-L
- GSM8K
- MBXP

Success criterion:

- New quantization should not materially degrade benchmark-relevant accuracy
- If there is a tradeoff, document whether the speed gain is worth it

### Task 1.4: Simple performance comparison at batch 64

Goal:

- Do a controlled quick speed comparison before deeper backend changes

Required experiment:

- `batch_size=64`
- same dataset path
- same sample count
- same GPU count
- same attention backend where possible

Compare:

- Samples/s
- Tokens/s
- load success / OOM behavior
- GPU memory usage

Success criterion:

- Pick one quantized model line as the project default for Phase 2

### Task 1.5: Freeze the quantization choice

Decision output:

- Selected default model path
- Selected quantization method
- Selected runtime loader arguments

This choice should be written back into:

- `项目说明.md`
- relevant `run_*.sh` scripts
- this `TODO.md`

## Phase 1 Test Matrix

### Accuracy

- Model A: existing `bnb-4bit`
- Model B: new `GPTQ INT4 / W4A16`
- Dataset: fixed subset from `run_offline_accuracy_local.sh`
- Output: one comparison table

### Performance

- Model A: existing `bnb-4bit`
- Model B: new `GPTQ INT4 / W4A16`
- Batch size: `64`
- Scenario: `Offline`
- Output: one comparison table with `Samples/s`, `Tokens/s`, and notes

## Phase 2: Candidate Backend Optimizations

These are not yet approved implementation targets. They remain candidate directions to evaluate after Phase 1.

## A. SUT-Level Immediate Optimizations

### A1. Remove repeated tokenizer work

Problem:

- The dataset already stores `tok_input`, but current SUT still rebuilds inputs with `tokenizer.batch_encode_plus(...)`.

Current code:

- `dataset.py`
- `SUT.py` in `process_queries()`

Potential gain:

- Lower Python overhead
- Lower CPU-side preprocessing cost
- Cleaner offline path

Likely work:

- Small

Suggested experiment:

- Before/after performance at `batch64` and `batch256`
- Measure batch construction time separately

### A2. Replace static batching with token-aware batching

Problem:

- Current batching is fixed by sample count, not by token budget.

Current code:

- `SUT.py` in `issue_queries()` and `process_queries()`

vLLM idea to borrow:

- schedule by token budget rather than only by request count
- related to continuous batching / chunked prefill thinking

Likely work:

- Medium

Suggested experiment:

- Compare fixed batch size vs token-budget batches
- Track throughput and OOM boundary

### A3. Reduce Python-side postprocess and output overhead

Problem:

- Current path writes per-batch pickle outputs under `run_outputs/`
- Postprocess is still Python-heavy

Current code:

- `dataset.py::postProcess`

Likely work:

- Small

Suggested experiment:

- Before/after postprocess timing
- Accuracy should remain identical

## B. MoE-Specific Optimization Directions

### B1. Re-evaluate current expert split against a real expert-parallel design

Problem:

- Current `parallel_mode=expert` is a custom cross-device patch, not a mature EP design.

Current code:

- `SUT.py`
- `_build_expert_parallel_device_map`
- `_patch_mixtral_expert_parallel_forward`

vLLM docs to inspect in next round:

- `docs/serving/expert_parallel_deployment.md`
- `docs/design/moe_kernel_features.md`
- `docs/design/fused_moe_modular_kernel.md`

Likely work:

- Medium to Large

Value:

- High course-report value
- Good explanation for why naive dual-GPU busy ratio did not yield best throughput

Suggested experiment:

- Compare current `layer split` vs current `expert split`
- Add expert-token distribution stats
- If a new EP-like strategy is implemented, compare against both

### B2. Add expert load observation before changing expert mapping

Problem:

- We currently do not know whether token routing is skewed enough to justify balancing logic.

Current code:

- `SUT.py`

vLLM idea to borrow:

- EPLB motivation and balancedness metrics

Likely work:

- Small to Medium

Suggested outputs:

- Per-layer expert token histogram
- Per-batch expert skew metrics
- GPU overlap vs actual throughput comparison

### B3. Study whether part of fused MoE execution chain is portable

Target idea:

- inspect `permute -> expert GEMM -> activation -> unpermute -> reduce` structure from vLLM

vLLM docs to inspect in next round:

- `docs/design/fused_moe_modular_kernel.md`
- `docs/design/moe_kernel_features.md`

Likely work:

- Large if kernel-level
- Medium if only adopting execution structure or instrumentation

Suggested experiment:

- Microbenchmark MoE-heavy batches
- Compare expert compute time and total iteration time

## C. Mature Backend Features Worth Evaluating

### C1. KV cache management upgrade

Problem:

- Current SUT relies on HuggingFace `generate()` internals and does not expose efficient KV cache management.

vLLM idea to borrow:

- paged KV cache / paged attention design

vLLM docs:

- `README.md`
- `docs/design/paged_attention.md`

Likely work:

- Large if implemented directly
- Medium if reduced to a simpler block-oriented cache management concept

Suggested experiment:

- Compare max feasible batch size
- Compare memory headroom and throughput

### C2. Continuous batching / chunked prefill style scheduling

Problem:

- Current SUT is static-batch and one-shot.

vLLM docs:

- `README.md`
- `docs/configuration/optimization.md`

Likely work:

- Large

Value:

- High systems value
- High report value

Suggested experiment:

- Throughput across mixed prompt lengths
- Throughput under larger total sample counts

### C3. Optimization of multi-GPU parallel strategy

Problem:

- Current dual-GPU approach is mostly manual layer split and not a mature distributed inference design.

vLLM docs:

- `docs/configuration/optimization.md`
- `docs/serving/parallelism_scaling.md`
- `docs/serving/expert_parallel_deployment.md`

Likely work:

- Medium to Large

Suggested experiment:

- 1 GPU vs 2 GPU
- layer split vs expert split vs any new candidate

## vLLM Reading Targets For Next Round

After Phase 1 is complete and we decide which Phase 2 items are worth doing, next-round code reading should focus on these areas:

### Quantization

- `vllm/model_executor/layers/quantization/`
- formats related to GPTQ, INT4, Marlin, and bitsandbytes

### MoE

- `vllm/model_executor/layers/fused_moe/`
- expert kernels
- prepare/finalize modular path
- expert parallel related distributed communication

### Scheduling / KV cache

- scheduler path
- KV cache manager
- paged cache related components

## Decision Log

### Pending decisions

- Which new 4-bit toolchain to use first: `llm-compressor GPTQ W4A16` or `GPTQModel`
- Whether the new quantized checkpoint can be loaded directly by current transformers SUT
- Which Phase 2 optimization candidates are worth implementing after quantization is fixed

### Current recommendation

- Finish quantization selection first.
- Keep all A/B/C optimization directions as candidates.
- Do not start deep MoE/kernel migration work until the quantized model line is fixed.
