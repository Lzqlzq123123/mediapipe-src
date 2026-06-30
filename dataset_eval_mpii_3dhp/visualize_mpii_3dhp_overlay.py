#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import h5py
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)
from mediapipe.tasks.python.vision.holistic_landmarker import (
    HolisticLandmarker,
    HolisticLandmarkerOptions,
)


COMMON_JOINTS = [
    ("left_shoulder", 5, 11),
    ("right_shoulder", 2, 12),
    ("left_elbow", 6, 13),
    ("right_elbow", 3, 14),
    ("left_wrist", 7, 15),
    ("right_wrist", 4, 16),
    ("left_hip", 11, 23),
    ("right_hip", 8, 24),
    ("left_knee", 12, 25),
    ("right_knee", 9, 26),
    ("left_ankle", 13, 27),
    ("right_ankle", 10, 28),
]

BONES = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

JOINT_NAMES = [name for name, _, _ in COMMON_JOINTS]
JOINT_INDEX_BY_NAME = {name: idx for idx, name in enumerate(JOINT_NAMES)}


def load_data(sequence_dir: Path):
    annot_path = sequence_dir / "annot_data.mat"
    with h5py.File(annot_path, "r") as f:
        valid_frame = np.asarray(f["valid_frame"]).reshape(-1).astype(bool)
        annot2 = np.asarray(f["annot2"], dtype=np.float64)
    return valid_frame, annot2


def choose_frame_window(
    valid_frame: np.ndarray,
    total_frames: int,
    num_frames: int,
    start_mode: str,
    start_frame_one_based: int | None,
):
    if start_frame_one_based is not None:
        start_index = max(0, start_frame_one_based - 1)
    elif start_mode == "first_valid":
        valid_indices = np.flatnonzero(valid_frame)
        start_index = int(valid_indices[0]) if len(valid_indices) else 0
    else:
        start_index = 0

    if total_frames > num_frames:
        start_index = min(start_index, total_frames - num_frames)
    end_index = min(total_frames, start_index + num_frames)
    return list(range(start_index, end_index))


def draw_bones(image, points, color):
    for start_name, end_name in BONES:
        start_idx = JOINT_INDEX_BY_NAME[start_name]
        end_idx = JOINT_INDEX_BY_NAME[end_name]
        p1 = points[start_idx]
        p2 = points[end_idx]
        if p1 is None or p2 is None:
            continue
        cv2.line(image, p1, p2, color, 2, cv2.LINE_AA)


def draw_points(image, points, color):
    for point in points:
        if point is None:
            continue
        cv2.circle(image, point, 4, color, -1, cv2.LINE_AA)


def draw_pair_lines(image, gt_points, pred_points, color):
    for gt_point, pred_point in zip(gt_points, pred_points):
        if gt_point is None or pred_point is None:
            continue
        cv2.line(image, gt_point, pred_point, color, 1, cv2.LINE_AA)


def gt_points_for_frame(annot2: np.ndarray, frame_index: int):
    frame = np.asarray(annot2[frame_index, 0], dtype=np.float64)
    points = []
    for _, gt_idx, _ in COMMON_JOINTS:
        x, y = frame[gt_idx]
        if np.isnan(x) or np.isnan(y):
            points.append(None)
        else:
            points.append((int(round(x)), int(round(y))))
    return points


def pred_points_for_frame(result, width: int, height: int):
    if not result.pose_landmarks:
        return [None] * len(COMMON_JOINTS)
    points = []
    for _, _, pred_idx in COMMON_JOINTS:
        landmark = result.pose_landmarks[pred_idx]
        x = int(round(landmark.x * (width - 1)))
        y = int(round(landmark.y * (height - 1)))
        points.append((x, y))
    return points


def compute_mean_pixel_error(gt_points, pred_points):
    errors = []
    for gt_point, pred_point in zip(gt_points, pred_points):
        if gt_point is None or pred_point is None:
            continue
        errors.append(float(np.linalg.norm(np.subtract(gt_point, pred_point))))
    if not errors:
        return None, 0
    return float(np.mean(errors)), len(errors)


def draw_legend(image, sequence_name: str, frame_index_one_based: int, frame_offset: int, total_frames: int, mean_error_px, matched_joints: int):
    cv2.rectangle(image, (8, 8), (520, 92), (255, 255, 255), -1)
    cv2.putText(
        image,
        "GT: green  MP: red  Pair error: yellow",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"{sequence_name}  raw frame {frame_index_one_based}  window {frame_offset}/{total_frames}",
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    if mean_error_px is None:
        error_text = "2D mean joint error: n/a (pose not detected)"
    else:
        error_text = f"2D mean joint error: {mean_error_px:.1f}px over {matched_joints} joints"
    cv2.putText(
        image,
        error_text,
        (16, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate continuous 2D GT vs MediaPipe Holistic body-skeleton comparison frames for MPI-INF-3DHP."
    )
    parser.add_argument("--sequence-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--num-frames", type=int, default=200)
    parser.add_argument("--start-mode", choices=("first_valid", "first_frame"), default="first_valid")
    parser.add_argument("--start-frame", type=int, default=None, help="Optional 1-based raw frame index.")
    parser.add_argument("--delegate", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    valid_frame, annot2 = load_data(args.sequence_dir)
    frame_indices = choose_frame_window(
        valid_frame=valid_frame,
        total_frames=annot2.shape[0],
        num_frames=args.num_frames,
        start_mode=args.start_mode,
        start_frame_one_based=args.start_frame,
    )
    if not frame_indices:
        raise ValueError(f"No frames selected for {args.sequence_dir}")

    delegate = BaseOptions.Delegate.GPU if args.delegate == "gpu" else BaseOptions.Delegate.CPU
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.model), delegate=delegate),
        running_mode=VisionTaskRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )

    sequence_name = args.sequence_dir.name
    written = 0
    pose_failures = 0
    per_frame_errors = []

    with HolisticLandmarker.create_from_options(options) as landmarker:
        for offset, frame_index in enumerate(frame_indices, start=1):
            image_path = args.sequence_dir / "imageSequence" / f"img_{frame_index + 1:06d}.jpg"
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            result = landmarker.detect_for_video(mp_image, max(1, frame_index * 33))

            vis = image_bgr.copy()
            height, width = vis.shape[:2]
            gt_points = gt_points_for_frame(annot2, frame_index)
            pred_points = pred_points_for_frame(result, width, height)
            mean_error_px, matched_joints = compute_mean_pixel_error(gt_points, pred_points)

            if matched_joints == 0:
                pose_failures += 1

            draw_bones(vis, gt_points, (0, 220, 0))
            draw_bones(vis, pred_points, (0, 0, 255))
            draw_pair_lines(vis, gt_points, pred_points, (0, 255, 255))
            draw_points(vis, gt_points, (0, 220, 0))
            draw_points(vis, pred_points, (0, 0, 255))
            draw_legend(
                vis,
                sequence_name=sequence_name,
                frame_index_one_based=frame_index + 1,
                frame_offset=offset,
                total_frames=len(frame_indices),
                mean_error_px=mean_error_px,
                matched_joints=matched_joints,
            )

            out_path = args.out_dir / f"frame_{frame_index + 1:06d}.jpg"
            cv2.imwrite(str(out_path), vis)
            written += 1
            per_frame_errors.append(
                {
                    "frame_index": frame_index,
                    "frame_number": frame_index + 1,
                    "matched_joints": matched_joints,
                    "mean_pixel_error": mean_error_px,
                    "image": out_path.name,
                }
            )

    summary = {
        "sequence": sequence_name,
        "start_mode": args.start_mode,
        "start_frame": frame_indices[0] + 1,
        "end_frame": frame_indices[-1] + 1,
        "num_frames_requested": args.num_frames,
        "num_frames_selected": len(frame_indices),
        "num_frames_written": written,
        "pose_failures": pose_failures,
        "out_dir": str(args.out_dir),
        "frames": per_frame_errors,
    }
    summary_path = args.out_dir / "overlay_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
