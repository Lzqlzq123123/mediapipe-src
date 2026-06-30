#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: $0 <sequence_dir> <mediapipe_venv_python> <out_dir|default> [start_frame] [end_frame] [step]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEQUENCE_DIR="$(realpath "$1")"
PYTHON_BIN="$2"
OUT_DIR_ARG="$3"
START_FRAME="${4:-1}"
END_FRAME="${5:-0}"
STEP="${6:-1}"
MODEL_PATH="/home/lzq/.local/share/Trash/files/mediapipe-holistic-demo/models/holistic_landmarker.task"

if [[ "${OUT_DIR_ARG}" == "default" ]]; then
  OUT_DIR="${ROOT_DIR}/../output/mpi_inf_3dhp/$(basename "${SEQUENCE_DIR}")"
else
  mkdir -p "${OUT_DIR_ARG}"
  OUT_DIR="$(realpath "${OUT_DIR_ARG}")"
fi

mkdir -p "${OUT_DIR}"

GT_JSONL="${OUT_DIR}/gt.jsonl"
PRED_JSONL="${OUT_DIR}/pred.jsonl"
EVAL_JSON="${OUT_DIR}/eval_result.json"
ANALYSIS_DIR="${OUT_DIR}/analysis"
OVERLAY_DIR="${ANALYSIS_DIR}/overlay_2d_200"

"${PYTHON_BIN}" "${ROOT_DIR}/convert_mpii_3dhp_test_to_jsonl.py" \
  --sequence-dir "${SEQUENCE_DIR}" \
  --valid-only \
  --out "${GT_JSONL}"

"${PYTHON_BIN}" "${ROOT_DIR}/run_mediapipe_holistic_on_image_sequence.py" \
  --image-dir "${SEQUENCE_DIR}/imageSequence" \
  --model "${MODEL_PATH}" \
  --out "${PRED_JSONL}" \
  --start-frame "${START_FRAME}" \
  --end-frame "${END_FRAME}" \
  --step "${STEP}"

"${PYTHON_BIN}" "${ROOT_DIR}/../eval_skeleton_jsonl.py" \
  --pred "${PRED_JSONL}" \
  --gt "${GT_JSONL}" \
  --mapping "${ROOT_DIR}/skeleton_eval_mapping_mpii_3dhp_pose.json" \
  --out "${EVAL_JSON}"

"${PYTHON_BIN}" "${ROOT_DIR}/analyze_mpii_3dhp_sequence.py" \
  --pred "${PRED_JSONL}" \
  --gt "${GT_JSONL}" \
  --out-dir "${ANALYSIS_DIR}" \
  --num-3d-samples 3

"${PYTHON_BIN}" "${ROOT_DIR}/visualize_mpii_3dhp_overlay.py" \
  --sequence-dir "${SEQUENCE_DIR}" \
  --out-dir "${OVERLAY_DIR}" \
  --model "${MODEL_PATH}" \
  --num-frames 200 \
  --start-mode first_valid

echo "${EVAL_JSON}"
