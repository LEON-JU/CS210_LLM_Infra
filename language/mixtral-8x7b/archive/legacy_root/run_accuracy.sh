#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-mistralai/Mixtral-8x7B-Instruct-v0.1}"
DATASET_PATH="${DATASET_PATH:-dataset/2024_06_06_mixtral_15k_v4.pkl}"
RESULTS_ROOT="${RESULTS_ROOT:-${SCRIPT_DIR}/quant_results}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RESULTS_ROOT}/offline_accuracy_output_reference}"
OUTPUT_LOG_DIR="${OUTPUT_LOG_DIR:-${OUTPUT_ROOT}/loadgen_logs}"
LOG_FILE="${LOG_FILE:-${OUTPUT_ROOT}/offline_accuracy_log.log}"

mkdir -p "${RESULTS_ROOT}" "${OUTPUT_ROOT}/run_outputs" "${OUTPUT_LOG_DIR}"
cd "${OUTPUT_ROOT}"

python3 -u "${SCRIPT_DIR}/main.py" --scenario Offline \
	--model-path "${CHECKPOINT_PATH}" \
	--accuracy \
	--user-conf "${SCRIPT_DIR}/user.conf" \
	--total-sample-count 15000 \
	--dataset-path "${DATASET_PATH}" \
	--output-log-dir "${OUTPUT_LOG_DIR}" \
	--dtype float32 \
	--device cuda:0 2>&1 | tee "${LOG_FILE}"

python3 "${SCRIPT_DIR}/evaluate-accuracy.py" --checkpoint-path "${CHECKPOINT_PATH}" \
	--mlperf-accuracy-file "${OUTPUT_LOG_DIR}/mlperf_log_accuracy.json" \
	--dataset-file "${DATASET_PATH}" \
	--dtype int32

python3 consolidate_results.py --dataset-path "${DATASET_PATH}" --model-dir "${CHECKPOINT_PATH}"
