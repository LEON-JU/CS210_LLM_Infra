#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-mistralai/Mixtral-8x7B-Instruct-v0.1}"
DATASET_PATH="${DATASET_PATH:-dataset/2024_06_06_mixtral_15k_v4.pkl}"
RESULTS_ROOT="${RESULTS_ROOT:-${SCRIPT_DIR}/quant_results}"
OUTPUT_LOG_DIR="${OUTPUT_LOG_DIR:-${RESULTS_ROOT}/offline_performance_loadgen_logs_reference}"
LOG_FILE="${LOG_FILE:-${RESULTS_ROOT}/offline_performance_reference.log}"

mkdir -p "${RESULTS_ROOT}" "${OUTPUT_LOG_DIR}"

python -u "${SCRIPT_DIR}/main.py" --scenario Offline \
	--model-path "${CHECKPOINT_PATH}" \
	--user-conf "${SCRIPT_DIR}/user.conf" \
	--total-sample-count 15000 \
	--dataset-path "${DATASET_PATH}" \
	--output-log-dir "${OUTPUT_LOG_DIR}" \
	--device cpu 2>&1 | tee "${LOG_FILE}"
