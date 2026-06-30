#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np


MEDIAPIPE_POSE_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

MPII_3DHP_RELEVANT_NAMES = [
    "head_top",
    "neck",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_hip",
    "left_knee",
    "left_ankle",
    "pelvis",
    "spine",
    "head",
]

MPII_3DHP_TO_MEDIAPIPE = {
    "head": "nose",
    "right_shoulder": "right_shoulder",
    "right_elbow": "right_elbow",
    "right_wrist": "right_wrist",
    "left_shoulder": "left_shoulder",
    "left_elbow": "left_elbow",
    "left_wrist": "left_wrist",
    "right_hip": "right_hip",
    "right_knee": "right_knee",
    "right_ankle": "right_ankle",
    "left_hip": "left_hip",
    "left_knee": "left_knee",
    "left_ankle": "left_ankle",
}


def mediapipe_template():
    return [[0.0, 0.0, 0.0] for _ in MEDIAPIPE_POSE_NAMES]


def load_mpii_3dhp_annotation(path: Path):
    with h5py.File(path, "r") as f:
        valid_frame = np.asarray(f["valid_frame"]).reshape(-1).astype(bool)
        activity = np.asarray(f["activity_annotation"]).reshape(-1).astype(int)
        univ_annot3 = np.asarray(f["univ_annot3"], dtype=np.float64)
    return valid_frame, activity, univ_annot3


def frame_points_mm_to_pose_world(frame_points_mm: np.ndarray):
    pose_world = mediapipe_template()
    source = {
        name: frame_points_mm[idx] / 1000.0
        for idx, name in enumerate(MPII_3DHP_RELEVANT_NAMES)
    }

    for src_name, dst_name in MPII_3DHP_TO_MEDIAPIPE.items():
        dst_idx = MEDIAPIPE_POSE_NAMES.index(dst_name)
        pose_world[dst_idx] = source[src_name].tolist()

    pelvis = source["pelvis"]
    pose_world[23] = source["left_hip"].tolist()
    pose_world[24] = source["right_hip"].tolist()
    pose_world[29] = source["left_ankle"].tolist()
    pose_world[30] = source["right_ankle"].tolist()
    pose_world[31] = source["left_ankle"].tolist()
    pose_world[32] = source["right_ankle"].tolist()

    if not np.allclose(source["head"], 0.0):
        pose_world[0] = source["head"].tolist()
    else:
        pose_world[0] = source["head_top"].tolist()

    for idx, point in enumerate(pose_world):
        if any(math.isnan(v) or math.isinf(v) for v in point):
            pose_world[idx] = [0.0, 0.0, 0.0]

    return pose_world, pelvis.tolist()


def build_packet(sequence_name: str, frame_index: int, pose_world, pelvis_world, activity_id: int):
    return {
        "schema": "mediapipe_world_landmarks_v1",
        "sequence_name": sequence_name,
        "frame_index": frame_index,
        "person_index": 0,
        "activity_id": int(activity_id),
        "pose_world": pose_world,
        "hands_world": [],
        "root_world": pelvis_world,
        "note": "GT converted from MPI-INF-3DHP test-set univ_annot3 to MediaPipe-like pose_world.",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Convert MPI-INF-3DHP test-sequence annot_data.mat to MediaPipe-like GT JSONL."
    )
    parser.add_argument("--sequence-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--valid-only", action="store_true", default=False)
    args = parser.parse_args()

    annot_path = args.sequence_dir / "annot_data.mat"
    if not annot_path.exists():
        raise FileNotFoundError(f"Missing annotation file: {annot_path}")

    valid_frame, activity, univ_annot3 = load_mpii_3dhp_annotation(annot_path)
    sequence_name = args.sequence_dir.name
    frames_written = 0

    with args.out.open("w", encoding="utf-8") as f:
        for frame_index in range(univ_annot3.shape[0]):
            if args.valid_only and not valid_frame[frame_index]:
                continue
            frame_points_mm = np.asarray(univ_annot3[frame_index, 0], dtype=np.float64)
            pose_world, pelvis_world = frame_points_mm_to_pose_world(frame_points_mm)
            packet = build_packet(
                sequence_name=sequence_name,
                frame_index=frame_index,
                pose_world=pose_world,
                pelvis_world=pelvis_world,
                activity_id=int(activity[frame_index]),
            )
            f.write(json.dumps(packet, separators=(",", ":")) + "\n")
            frames_written += 1

    print(json.dumps({
        "sequence": sequence_name,
        "frames_total": int(univ_annot3.shape[0]),
        "frames_written": int(frames_written),
        "valid_frames": int(valid_frame.sum()),
        "out": str(args.out),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
