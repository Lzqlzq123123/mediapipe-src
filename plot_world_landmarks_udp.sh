#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${LANDMARK_UDP_HOST:-127.0.0.1}"
PORT="${LANDMARK_UDP_PORT:-5005}"

exec python3 "${SCRIPT_DIR}/plot_world_landmarks_udp.py" --host "${HOST}" --port "${PORT}" "$@"
