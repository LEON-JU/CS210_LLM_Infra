#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-/root/autodl-fs/model}"
DATASET_PATH="${DATASET_PATH:-/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl}"
RESULTS_ROOT="${RESULTS_ROOT:-${SCRIPT_DIR}/quant_results}"
OUTPUT_LOG_DIR="${OUTPUT_LOG_DIR:-${RESULTS_ROOT}/offline_performance_loadgen_logs_batchsize64_2gpu}"
TOTAL_SAMPLE_COUNT="${TOTAL_SAMPLE_COUNT:-64}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DTYPE="${DTYPE:-bfloat16}"
# This is the input/primary device, not the full model placement.
# The model itself is split across cuda:0 and cuda:1 by SUT.py's explicit device_map.
INPUT_DEVICE="${INPUT_DEVICE:-${DEVICE:-cuda:0}}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
QUANTIZATION="${QUANTIZATION:-none}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_FILE="${LOG_FILE:-${RESULTS_ROOT}/offline_performance_log.log}"

mkdir -p "${RESULTS_ROOT}" "${OUTPUT_LOG_DIR}"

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
	--attn-implementation "${ATTN_IMPLEMENTATION}" \
	--quantization "${QUANTIZATION}" \
	2>&1 | tee "${LOG_FILE}"
