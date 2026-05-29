#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-/root/autodl-fs/model-bnb-4bit}"
DATASET_PATH="${DATASET_PATH:-/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl}"
RESULTS_ROOT="${RESULTS_ROOT:-${SCRIPT_DIR}/quant_results}"
OUTPUT_LOG_DIR="${OUTPUT_LOG_DIR:-${RESULTS_ROOT}/server_bnb4bit_loadgen_logs_server}"
TOTAL_SAMPLE_COUNT="${TOTAL_SAMPLE_COUNT:-256}"
DTYPE="${DTYPE:-bfloat16}"
INPUT_DEVICE="${INPUT_DEVICE:-${DEVICE:-cuda:0}}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
# The checkpoint is already pre-quantized with bitsandbytes 4-bit weights.
QUANTIZATION="${QUANTIZATION:-none}"
NUM_WORKERS="${NUM_WORKERS:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_FILE="${LOG_FILE:-${RESULTS_ROOT}/server_bnb4bit_log.log}"
USER_CONF="${USER_CONF:-user_server.conf}"

mkdir -p "${RESULTS_ROOT}" "${OUTPUT_LOG_DIR}"

"${PYTHON_BIN}" -u main.py \
	--scenario Server \
	--model-path "${CHECKPOINT_PATH}" \
	--user-conf "${USER_CONF}" \
	--total-sample-count "${TOTAL_SAMPLE_COUNT}" \
	--dataset-path "${DATASET_PATH}" \
	--output-log-dir "${OUTPUT_LOG_DIR}" \
	--dtype "${DTYPE}" \
	--device "${INPUT_DEVICE}" \
	--attn-implementation "${ATTN_IMPLEMENTATION}" \
	--quantization "${QUANTIZATION}" \
	--num-workers "${NUM_WORKERS}" \
	2>&1 | tee "${LOG_FILE}"
