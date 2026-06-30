#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="/home/lzq/bin:${PATH}"

TARGET="${TARGET:-//mediapipe/examples/desktop/pose_hand_tracking:pose_hand_tracking_gpu_camera}"
GRAPH="${GRAPH:-mediapipe/graphs/pose_hand_tracking/pose_hand_tracking_gpu.pbtxt}"

CAMERA_ID="${CAMERA_ID:-4}"
CAMERA_WIDTH="${CAMERA_WIDTH:-960}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-540}"
CAMERA_FPS="${CAMERA_FPS:-60}"
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video4}"
CAMERA_PIPELINE="${CAMERA_PIPELINE:-v4l2src device=${CAMERA_DEVICE} ! video/x-raw,width=${CAMERA_WIDTH},height=${CAMERA_HEIGHT},framerate=${CAMERA_FPS}/1 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true sync=false}"
OUTPUT_VIDEO_PATH="${OUTPUT_VIDEO_PATH:-}"
INPUT_VIDEO_PATH="${INPUT_VIDEO_PATH:-}"
LANDMARK_UDP_HOST="${LANDMARK_UDP_HOST:-127.0.0.1}"
LANDMARK_UDP_PORT="${LANDMARK_UDP_PORT:-5005}"
LANDMARK_UDP_STRIDE="${LANDMARK_UDP_STRIDE:-1}"

cd "${ROOT_DIR}"

bazel --batch build -c opt \
  --copt=-DMESA_EGL_NO_X11_HEADERS \
  --copt=-DEGL_NO_X11 \
  "${TARGET}"

CMD=(
  "${ROOT_DIR}/bazel-bin/mediapipe/examples/desktop/pose_hand_tracking/${TARGET##*:}"
  "--calculator_graph_config_file=${GRAPH}"
  "--landmark_udp_host=${LANDMARK_UDP_HOST}"
  "--landmark_udp_port=${LANDMARK_UDP_PORT}"
  "--landmark_udp_stride=${LANDMARK_UDP_STRIDE}"
)

if [[ -n "${INPUT_VIDEO_PATH}" ]]; then
  CMD+=("--input_video_path=${INPUT_VIDEO_PATH}")
else
  CMD+=(
    "--camera_id=${CAMERA_ID}"
    "--camera_width=${CAMERA_WIDTH}"
    "--camera_height=${CAMERA_HEIGHT}"
    "--camera_fps=${CAMERA_FPS}"
  )
  if [[ -n "${CAMERA_PIPELINE}" ]]; then
    CMD+=("--camera_pipeline=${CAMERA_PIPELINE}")
  fi
fi

if [[ -n "${OUTPUT_VIDEO_PATH}" ]]; then
  CMD+=("--output_video_path=${OUTPUT_VIDEO_PATH}")
fi

export GLOG_logtostderr=1
exec "${CMD[@]}"

