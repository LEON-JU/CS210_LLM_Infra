#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-/root/autodl-fs/model-bnb-4bit}"
DATASET_PATH="${DATASET_PATH:-/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl}"
OUTPUT_LOG_DIR="${OUTPUT_LOG_DIR:-offline_performance_bnb4bit_vllm_loadgen_logs}"
TOTAL_SAMPLE_COUNT="${TOTAL_SAMPLE_COUNT:-512}"
BATCH_SIZE="${BATCH_SIZE:-512}"
DTYPE="${DTYPE:-bfloat16}"
INPUT_DEVICE="${INPUT_DEVICE:-${DEVICE:-cuda:0}}"
BACKEND="${BACKEND:-vllm}"
QUANTIZATION="${QUANTIZATION:-none}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-2}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.9}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_FILE="${LOG_FILE:-offline_performance_bnb4bit_vllm.log}"

mkdir -p "${OUTPUT_LOG_DIR}"

CMD=(
	"${PYTHON_BIN}" -u main.py
	--scenario Offline
	--backend "${BACKEND}"
	--model-path "${CHECKPOINT_PATH}"
	--user-conf user.conf
	--total-sample-count "${TOTAL_SAMPLE_COUNT}"
	--batch-size "${BATCH_SIZE}"
	--dataset-path "${DATASET_PATH}"
	--output-log-dir "${OUTPUT_LOG_DIR}"
	--dtype "${DTYPE}"
	--device "${INPUT_DEVICE}"
	--quantization "${QUANTIZATION}"
	--vllm-tensor-parallel-size "${VLLM_TP_SIZE}"
	--vllm-gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}"
)

if [[ -n "${VLLM_MAX_MODEL_LEN}" ]]; then
	CMD+=(--vllm-max-model-len "${VLLM_MAX_MODEL_LEN}")
fi

"${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
