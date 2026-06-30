#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${LANDMARK_UDP_HOST:-127.0.0.1}"
PORT="${LANDMARK_UDP_PORT:-5005}"
OUT_HOST="${JOINT_STATE_UDP_HOST:-127.0.0.1}"
OUT_PORT="${JOINT_STATE_UDP_PORT:-5010}"

exec python3 "${SCRIPT_DIR}/mediapipe_landmarks_to_joint_state.py" \
  --host "${HOST}" \
  --port "${PORT}" \
  --out-host "${OUT_HOST}" \
  --out-port "${OUT_PORT}" \
  "$@"
