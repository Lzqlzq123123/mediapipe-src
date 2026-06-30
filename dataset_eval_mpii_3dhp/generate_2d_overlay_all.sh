#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <dataset_root> <mediapipe_venv_python> [num_frames]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="$(realpath "$1")"
PYTHON_BIN="$2"
NUM_FRAMES="${3:-200}"
OUTPUT_ROOT="${ROOT_DIR}/../output/mpi_inf_3dhp"
MODEL_PATH="/home/lzq/.local/share/Trash/files/mediapipe-holistic-demo/models/holistic_landmarker.task"

for ts in TS1 TS2 TS3 TS4 TS5 TS6; do
  OUT_DIR="${OUTPUT_ROOT}/${ts}/analysis/overlay_2d_${NUM_FRAMES}"
  mkdir -p "${OUT_DIR}"
  "${PYTHON_BIN}" "${ROOT_DIR}/visualize_mpii_3dhp_overlay.py" \
    --sequence-dir "${DATASET_ROOT}/${ts}" \
    --out-dir "${OUT_DIR}" \
    --model "${MODEL_PATH}" \
    --num-frames "${NUM_FRAMES}" \
    --start-mode first_valid
done
