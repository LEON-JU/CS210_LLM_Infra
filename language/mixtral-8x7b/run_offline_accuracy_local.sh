#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-/root/autodl-fs/model}"
DATASET_PATH="${DATASET_PATH:-/root/autodl-fs/datasets/mixtral-8x7b/09292024_mixtral_15k_mintoken2_v1.pkl}"
SOURCE_DATASET_PATH="${SOURCE_DATASET_PATH:-${DATASET_PATH}}"
RESULTS_ROOT="${RESULTS_ROOT:-${SCRIPT_DIR}/quant_results}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RESULTS_ROOT}/offline_accuracy_output_bs64_subset642}"
OUTPUT_LOG_DIR="${OUTPUT_LOG_DIR:-${OUTPUT_ROOT}/loadgen_logs}"
TOTAL_SAMPLE_COUNT="${TOTAL_SAMPLE_COUNT:-642}"
BATCH_SIZE="${BATCH_SIZE:-64}"
SUBSET_PER_DATASET="${SUBSET_PER_DATASET:-214}"
SUBSET_SEED="${SUBSET_SEED:-20240510}"
DTYPE="${DTYPE:-bfloat16}"
# This is the input/primary device, not the full model placement.
# The model itself is split across cuda:0 and cuda:1 by SUT.py's explicit device_map.
INPUT_DEVICE="${INPUT_DEVICE:-${DEVICE:-cuda:0}}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
QUANTIZATION="${QUANTIZATION:-none}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/mixtral-fa2/bin/python}"

mkdir -p "${RESULTS_ROOT}" "${OUTPUT_ROOT}/run_outputs" "${OUTPUT_LOG_DIR}"
cd "${OUTPUT_ROOT}"
DATASET_PATH="${OUTPUT_ROOT}/subset_${TOTAL_SAMPLE_COUNT}_seed${SUBSET_SEED}.pkl"

"${PYTHON_BIN}" - <<'PY'
import importlib
import sys

required = ["torch", "transformers", "mlperf_loadgen"]
if "${ATTN_IMPLEMENTATION}" == "flash_attention_2":
    required.append("flash_attn")
missing = []
for module_name in required:
    try:
        importlib.import_module(module_name)
    except Exception as exc:
        missing.append(f"{module_name}: {type(exc).__name__}: {exc}")

if missing:
    print("Missing runtime dependencies for inference:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)
PY

SOURCE_DATASET_PATH="${SOURCE_DATASET_PATH}" \
DATASET_PATH="${DATASET_PATH}" \
SUBSET_PER_DATASET="${SUBSET_PER_DATASET}" \
SUBSET_SEED="${SUBSET_SEED}" \
"${PYTHON_BIN}" - <<'PY'
import os
import sys
import pandas as pd

source_path = os.environ["SOURCE_DATASET_PATH"]
subset_path = os.environ["DATASET_PATH"]
per_dataset = int(os.environ["SUBSET_PER_DATASET"])
seed = int(os.environ["SUBSET_SEED"])

df = pd.read_pickle(source_path)
required = ["GSM8K", "MBXP", "OpenOrca"]
parts = []
for name in required:
    group = df[df["dataset"] == name]
    if len(group) < per_dataset:
        print(
            f"Dataset {name} only has {len(group)} rows, cannot sample {per_dataset}",
            file=sys.stderr,
        )
        sys.exit(1)
    parts.append(group.sample(n=per_dataset, random_state=seed))

subset = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
subset.to_pickle(subset_path)

print(f"Wrote fixed stratified subset to {subset_path}")
print(subset["dataset"].value_counts().sort_index().to_string())
PY

"${PYTHON_BIN}" -u "${SCRIPT_DIR}/main.py" \
	--scenario Offline \
	--accuracy \
	--model-path "${CHECKPOINT_PATH}" \
	--user-conf "${SCRIPT_DIR}/user.conf" \
	--total-sample-count "${TOTAL_SAMPLE_COUNT}" \
	--batch-size "${BATCH_SIZE}" \
	--dataset-path "${DATASET_PATH}" \
	--output-log-dir "${OUTPUT_LOG_DIR}" \
	--dtype "${DTYPE}" \
	--device "${INPUT_DEVICE}" \
	--attn-implementation "${ATTN_IMPLEMENTATION}" \
	--quantization "${QUANTIZATION}" \
	2>&1 | tee "${OUTPUT_ROOT}/offline_accuracy_log.log"

"${PYTHON_BIN}" - <<'PY'
import importlib
import sys

required = ["evaluate", "rouge_score", "nltk", "pandas", "numpy", "mxeval"]
missing = []
for module_name in required:
    try:
        importlib.import_module(module_name)
    except Exception as exc:
        missing.append(f"{module_name}: {type(exc).__name__}: {exc}")

if missing:
    print("Missing dependencies for evaluate-accuracy.py:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    print("Install mxeval before evaluating MBXP accuracy, for example:", file=sys.stderr)
    print("  python3 -m pip install git+https://github.com/amazon-science/mxeval.git@e09974f990eeaf0c0e8f2b5eaff4be66effb2c86", file=sys.stderr)
    sys.exit(1)
PY

"${PYTHON_BIN}" "${SCRIPT_DIR}/evaluate-accuracy.py" \
	--checkpoint-path "${CHECKPOINT_PATH}" \
	--mlperf-accuracy-file "${OUTPUT_LOG_DIR}/mlperf_log_accuracy.json" \
	--dataset-file "${DATASET_PATH}" \
	--dtype int32 \
	2>&1 | tee "${OUTPUT_ROOT}/offline_accuracy_eval.log"
