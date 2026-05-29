#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"

MODE="${MODE:-all}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME="bnb4bit"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/root/autodl-fs/model-bnb-4bit}"
RESULT_ROOT="${RESULT_ROOT:-${QUANT_COMPARE_ROOT}/results/${MODEL_NAME}}"
ACCURACY_ROOT="${ACCURACY_ROOT:-${RESULT_ROOT}/accuracy}"
PERF_ROOT="${PERF_ROOT:-${RESULT_ROOT}/performance}"
DATASET_PATH="${DATASET_PATH:-/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl}"

run_accuracy() {
  mkdir -p "${ACCURACY_ROOT}"
  cd "${MIXTRAL_REPO_ROOT}"
  CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
  DATASET_PATH="${DATASET_PATH}" \
  SOURCE_DATASET_PATH="${DATASET_PATH}" \
  RESULTS_ROOT="${ACCURACY_ROOT}" \
  OUTPUT_ROOT="${ACCURACY_ROOT}" \
  OUTPUT_LOG_DIR="${ACCURACY_ROOT}/loadgen_logs" \
  TOTAL_SAMPLE_COUNT="${TOTAL_SAMPLE_COUNT_ACCURACY:-642}" \
  BATCH_SIZE="${BATCH_SIZE_ACCURACY:-64}" \
  SUBSET_PER_DATASET="${SUBSET_PER_DATASET:-214}" \
  SUBSET_SEED="${SUBSET_SEED:-20240510}" \
  DTYPE="${DTYPE:-bfloat16}" \
  INPUT_DEVICE="${INPUT_DEVICE:-cuda:0}" \
  ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}" \
  QUANTIZATION="${QUANTIZATION:-none}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  ./run_offline_accuracy_local.sh
}

run_performance() {
  mkdir -p "${PERF_ROOT}"
  cd "${MIXTRAL_REPO_ROOT}"
  CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
  DATASET_PATH="${DATASET_PATH}" \
  RESULTS_ROOT="${PERF_ROOT}" \
  OUTPUT_LOG_DIR="${PERF_ROOT}/loadgen_logs" \
  LOG_FILE="${PERF_ROOT}/offline_performance.log" \
  TOTAL_SAMPLE_COUNT="${TOTAL_SAMPLE_COUNT_PERF:-64}" \
  BATCH_SIZE="${BATCH_SIZE_PERF:-64}" \
  DTYPE="${DTYPE:-bfloat16}" \
  GPU_PLACEMENT="${GPU_PLACEMENT:-split2}" \
  PARALLEL_MODE="${PARALLEL_MODE:-layer}" \
  INPUT_DEVICE="${INPUT_DEVICE:-cuda:0}" \
  ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}" \
  QUANTIZATION="${QUANTIZATION:-none}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  ./run_offline_performance_bnb4bit_local.sh
}

case "${MODE}" in
  accuracy)
    run_accuracy
    ;;
  performance)
    run_performance
    ;;
  all)
    run_accuracy
    run_performance
    ;;
  *)
    echo "Unsupported MODE=${MODE}. Use accuracy, performance, or all." >&2
    exit 1
    ;;
esac
