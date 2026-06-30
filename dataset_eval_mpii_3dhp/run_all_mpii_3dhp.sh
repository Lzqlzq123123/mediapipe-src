#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <dataset_root> <mediapipe_venv_python> [start_frame] [end_frame] [step]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="$(realpath "$1")"
PYTHON_BIN="$2"
START_FRAME="${3:-1}"
END_FRAME="${4:-0}"
STEP="${5:-1}"
OUTPUT_ROOT="${ROOT_DIR}/../output/mpi_inf_3dhp"

mkdir -p "${OUTPUT_ROOT}"

for ts in TS1 TS2 TS3 TS4 TS5 TS6; do
  "${ROOT_DIR}/eval_mpii_3dhp_sequence.sh" \
    "${DATASET_ROOT}/${ts}" \
    "${PYTHON_BIN}" \
    default \
    "${START_FRAME}" "${END_FRAME}" "${STEP}"
done

"${PYTHON_BIN}" "${ROOT_DIR}/summarize_mpii_3dhp_results.py" \
  --root "${OUTPUT_ROOT}" \
  --out-csv "${OUTPUT_ROOT}/summary.csv" \
  --out-md "${OUTPUT_ROOT}/summary.md"

echo "${OUTPUT_ROOT}/summary.csv"
echo "${OUTPUT_ROOT}/summary.md"
