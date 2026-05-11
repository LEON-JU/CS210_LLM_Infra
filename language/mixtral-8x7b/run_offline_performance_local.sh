#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-/root/autodl-fs/model}"
DATASET_PATH="${DATASET_PATH:-/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl}"
OUTPUT_LOG_DIR="${OUTPUT_LOG_DIR:-offline_performance_loadgen_logs}"
TOTAL_SAMPLE_COUNT="${TOTAL_SAMPLE_COUNT:-64}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DTYPE="${DTYPE:-bfloat16}"
# This is the input/primary device, not the full model placement.
# The model itself is split across cuda:0 and cuda:1 by SUT.py's explicit device_map.
INPUT_DEVICE="${INPUT_DEVICE:-${DEVICE:-cuda:0}}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"

mkdir -p "${OUTPUT_LOG_DIR}"

python3 -u main.py \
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
	2>&1 | tee offline_performance_log.log
