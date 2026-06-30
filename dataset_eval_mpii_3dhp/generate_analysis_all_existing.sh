#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <mediapipe_venv_python>" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$1"
OUTPUT_ROOT="${ROOT_DIR}/../output/mpi_inf_3dhp"

for ts in TS1 TS2 TS3 TS4 TS5 TS6; do
  TS_DIR="${OUTPUT_ROOT}/${ts}"
  if [[ -f "${TS_DIR}/pred.jsonl" && -f "${TS_DIR}/gt.jsonl" ]]; then
    "${PYTHON_BIN}" "${ROOT_DIR}/analyze_mpii_3dhp_sequence.py" \
      --pred "${TS_DIR}/pred.jsonl" \
      --gt "${TS_DIR}/gt.jsonl" \
      --out-dir "${TS_DIR}/analysis" \
      --num-3d-samples 3
  fi
done
