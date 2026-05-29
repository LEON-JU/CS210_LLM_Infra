#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-/root/autodl-fs/model-bnb-4bit}"
DATASET_PATH="${DATASET_PATH:-/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl}"
RESULTS_ROOT="${RESULTS_ROOT:-/root/mixtral-8x7b/quant_results}"
OUTPUT_LOG_DIR="${OUTPUT_LOG_DIR:-${RESULTS_ROOT}/offline_performance_bnb4bit_loadgen_logs_batchsize256_2gpu_tensor}"
TOTAL_SAMPLE_COUNT="${TOTAL_SAMPLE_COUNT:-256}"
BATCH_SIZE="${BATCH_SIZE:-256}"
DTYPE="${DTYPE:-bfloat16}"
GPU_PLACEMENT="${GPU_PLACEMENT:-split2}"
PARALLEL_MODE="${PARALLEL_MODE:-layer}"
# This is the input/primary device, not the full model placement.
# Use GPU_PLACEMENT=single to pin the full model to cuda:0, or split2 to
# split layers across cuda:0 and cuda:1.
INPUT_DEVICE="${INPUT_DEVICE:-${DEVICE:-cuda:0}}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
# The checkpoint is already pre-quantized with bitsandbytes 4-bit weights.
QUANTIZATION="${QUANTIZATION:-none}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_FILE="${LOG_FILE:-${RESULTS_ROOT}/offline_performance_bnb4bit_log.log}"

mkdir -p "${OUTPUT_LOG_DIR}"
mkdir -p "$(dirname "${LOG_FILE}")"

"${PYTHON_BIN}" -u main.py \
	--scenario Offline \
	--model-path "${CHECKPOINT_PATH}" \
	--user-conf user.conf \
	--total-sample-count "${TOTAL_SAMPLE_COUNT}" \
	--batch-size "${BATCH_SIZE}" \
	--dataset-path "${DATASET_PATH}" \
	--output-log-dir "${OUTPUT_LOG_DIR}" \
	--dtype "${DTYPE}" \
	--device "${INPUT_DEVICE}" \
	--gpu-placement "${GPU_PLACEMENT}" \
	--parallel-mode "${PARALLEL_MODE}" \
	--attn-implementation "${ATTN_IMPLEMENTATION}" \
	--quantization "${QUANTIZATION}" \
	2>&1 | tee "${LOG_FILE}"
