#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"

PYTHON_BIN="${PYTHON_BIN:-python}"
MANIFEST_DIR="${MANIFEST_DIR:-${QUANT_COMPARE_ROOT}/manifests}"
SOURCE_MODEL="${SOURCE_MODEL:-/root/autodl-fs/model}"
OUTPUT_MODEL="${OUTPUT_MODEL:-/root/autodl-fs/model-gptq-int4-w4a16-g128}"
DATASET_PATH="${DATASET_PATH:-/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/quantize_gptq_int4.py" \
  --source-model "${SOURCE_MODEL}" \
  --output-model "${OUTPUT_MODEL}" \
  --dataset-path "${DATASET_PATH}" \
  --manifest-dir "${MANIFEST_DIR}" \
  --calibration-samples "${CALIBRATION_SAMPLES:-256}" \
  --seed "${CALIBRATION_SEED:-20240530}" \
  --bits "${GPTQ_BITS:-4}" \
  --group-size "${GPTQ_GROUP_SIZE:-128}" \
  --model-seqlen "${MODEL_SEQLEN:-1024}" \
  --batch-size "${GPTQ_BATCH_SIZE:-1}" \
  --dtype "${DTYPE:-bfloat16}" \
  --attn-implementation "${ATTN_IMPLEMENTATION:-sdpa}"
