#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import cv2

# This script lives inside a local MediaPipe source checkout. Remove that path
# so imports resolve to the installed wheel in the chosen virtual environment.
SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPT_DIR_STR = str(SCRIPT_DIR)
if SCRIPT_DIR_STR in sys.path:
    sys.path.remove(SCRIPT_DIR_STR)

import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)
from mediapipe.tasks.python.vision.holistic_landmarker import (
    HolisticLandmarker,
    HolisticLandmarkerOptions,
)


def landmarks_to_xyz(landmarks):
    if not landmarks:
        return []
    return [[float(l.x), float(l.y), float(l.z)] for l in landmarks]


def main():
    parser = argparse.ArgumentParser(
        description="Run MediaPipe Tasks Holistic Landmarker on an image sequence and write JSONL."
    )
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--delegate", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--end-frame", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--min-face-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-face-landmarks-confidence", type=float, default=0.5)
    parser.add_argument("--min-pose-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-pose-landmarks-confidence", type=float, default=0.5)
    parser.add_argument("--min-hand-landmarks-confidence", type=float, default=0.5)
    args = parser.parse_args()

    delegate = BaseOptions.Delegate.GPU if args.delegate == "gpu" else BaseOptions.Delegate.CPU
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.model), delegate=delegate),
        running_mode=VisionTaskRunningMode.VIDEO,
        min_face_detection_confidence=args.min_face_detection_confidence,
        min_face_landmarks_confidence=args.min_face_landmarks_confidence,
        min_pose_detection_confidence=args.min_pose_detection_confidence,
        min_pose_landmarks_confidence=args.min_pose_landmarks_confidence,
        min_hand_landmarks_confidence=args.min_hand_landmarks_confidence,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )

    image_paths = sorted(args.image_dir.glob("img_*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.image_dir}")

    selected = []
    for image_path in image_paths:
        frame_index = int(image_path.stem.split("_")[-1]) - 1
        one_based = frame_index + 1
        if one_based < args.start_frame:
            continue
        if args.end_frame and one_based > args.end_frame:
            continue
        if ((one_based - args.start_frame) % args.step) != 0:
            continue
        selected.append((frame_index, image_path))

    if not selected:
        raise ValueError("No images selected after applying frame filters.")

    with HolisticLandmarker.create_from_options(options) as landmarker:
        with args.out.open("w", encoding="utf-8") as f:
            for frame_index, image_path in selected:
                image_bgr = cv2.imread(str(image_path))
                if image_bgr is None:
                    continue
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                timestamp_ms = max(1, frame_index * 33)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                packet = {
                    "schema": "mediapipe_world_landmarks_v1",
                    "sequence_name": args.image_dir.parent.name,
                    "frame_index": frame_index,
                    "person_index": 0,
                    "pose_world": landmarks_to_xyz(result.pose_world_landmarks),
                    "hands_world": [],
                }
                f.write(json.dumps(packet, separators=(",", ":")) + "\n")

    print(json.dumps({
        "sequence": args.image_dir.parent.name,
        "frames_processed": len(selected),
        "out": str(args.out),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
