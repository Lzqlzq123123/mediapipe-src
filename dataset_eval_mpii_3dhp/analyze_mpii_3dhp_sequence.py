#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


JOINTS = [
    ("left_shoulder", 11),
    ("right_shoulder", 12),
    ("left_elbow", 13),
    ("right_elbow", 14),
    ("left_wrist", 15),
    ("right_wrist", 16),
    ("left_hip", 23),
    ("right_hip", 24),
    ("left_knee", 25),
    ("right_knee", 26),
    ("left_ankle", 27),
    ("right_ankle", 28),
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

JOINT_INDEX = {name: i for i, (name, _) in enumerate(JOINTS)}


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def align_rows(pred_rows, gt_rows):
    gt_map = {
        (row["sequence_name"], int(row["frame_index"]), int(row.get("person_index", 0))): row
        for row in gt_rows
    }
    aligned = []
    for pred in pred_rows:
        key = (pred["sequence_name"], int(pred["frame_index"]), int(pred.get("person_index", 0)))
        gt = gt_map.get(key)
        if gt is not None:
            aligned.append((pred, gt))
    return aligned


def similarity_align(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    denom = float(np.sum(source_centered * source_centered))
    if denom < 1e-12:
        return source.copy()
    covariance = source_centered.T @ target_centered
    u, singular_values, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1.0
        rotation = vt.T @ u.T
    scale = float(np.sum(singular_values) / denom)
    return scale * (source_centered @ rotation) + target_mean


def extract_common_points(packet):
    pose = np.asarray(packet["pose_world"], dtype=float)
    if pose.ndim != 2 or pose.shape[0] <= max(idx for _, idx in JOINTS):
        return None
    return np.asarray([pose[idx] for _, idx in JOINTS], dtype=float)


def compute_errors(aligned_rows):
    frame_indices = []
    frame_mpjpe = []
    per_joint = {name: [] for name, _ in JOINTS}
    snapshots = []

    for pred, gt in aligned_rows:
        pred_points = extract_common_points(pred)
        gt_points = extract_common_points(gt)
        if pred_points is None or gt_points is None:
            continue
        pred_aligned = similarity_align(pred_points, gt_points)
        errors_mm = np.linalg.norm(pred_aligned - gt_points, axis=1) * 1000.0

        frame_indices.append(int(pred["frame_index"]))
        frame_mpjpe.append(float(errors_mm.mean()))
        for (name, _), err in zip(JOINTS, errors_mm):
            per_joint[name].append(float(err))

        snapshots.append({
            "frame_index": int(pred["frame_index"]),
            "pred": pred_aligned,
            "gt": gt_points,
            "mpjpe_mm": float(errors_mm.mean()),
        })

    return frame_indices, frame_mpjpe, per_joint, snapshots


def plot_frame_curve(frame_indices, frame_mpjpe, out_path: Path):
    plt.figure(figsize=(10, 4.5))
    plt.plot(frame_indices, frame_mpjpe, color="#cc3311", linewidth=1.8)
    plt.xlabel("Frame Index")
    plt.ylabel("Frame MPJPE (mm)")
    plt.title("MPI-INF-3DHP Frame-wise MPJPE")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_joint_curves(frame_indices, per_joint, out_path: Path):
    plt.figure(figsize=(12, 6))
    for name, values in per_joint.items():
        plt.plot(frame_indices, values, linewidth=1.2, label=name)
    plt.xlabel("Frame Index")
    plt.ylabel("Joint Error (mm)")
    plt.title("Per-joint Error Curves")
    plt.grid(True, alpha=0.25)
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def draw_3d_skeleton(ax, points, color, label_prefix):
    xs, ys, zs = points[:, 0], points[:, 1], points[:, 1] * 0 + points[:, 2]
    ax.scatter(xs, ys, zs, color=color, s=28)
    for start_name, end_name in BONES:
        i = JOINT_INDEX[start_name]
        j = JOINT_INDEX[end_name]
        ax.plot(
            [points[i, 0], points[j, 0]],
            [points[i, 1], points[j, 1]],
            [points[i, 2], points[j, 2]],
            color=color,
            linewidth=2.0,
        )
    for joint_name, idx in JOINT_INDEX.items():
        p = points[idx]
        ax.text(p[0], p[1], p[2], f"{label_prefix}:{joint_name}", color=color, fontsize=7)


def plot_3d_snapshot(snapshot, out_path: Path):
    pred = snapshot["pred"]
    gt = snapshot["gt"]
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    draw_3d_skeleton(ax, gt, "#00aa55", "GT")
    draw_3d_skeleton(ax, pred, "#cc2222", "MP")
    ax.set_title(f"3D Skeleton Comparison frame={snapshot['frame_index']} MPJPE={snapshot['mpjpe_mm']:.2f} mm")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=18, azim=-70)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Generate frame-wise curves and 3D skeleton comparison plots for one MPI-INF-3DHP sequence."
    )
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--num-3d-samples", type=int, default=3)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_rows = load_jsonl(args.pred)
    gt_rows = load_jsonl(args.gt)
    aligned_rows = align_rows(pred_rows, gt_rows)
    if not aligned_rows:
        raise ValueError("No aligned frames found between pred and gt.")

    frame_indices, frame_mpjpe, per_joint, snapshots = compute_errors(aligned_rows)
    plot_frame_curve(frame_indices, frame_mpjpe, args.out_dir / "frame_mpjpe_curve.png")
    plot_joint_curves(frame_indices, per_joint, args.out_dir / "joint_error_curves.png")

    if len(snapshots) <= args.num_3d_samples:
        chosen = snapshots
    else:
        picks = np.linspace(0, len(snapshots) - 1, args.num_3d_samples, dtype=int)
        chosen = [snapshots[i] for i in picks]

    for snap in chosen:
        plot_3d_snapshot(
            snap,
            args.out_dir / f"3d_compare_frame_{snap['frame_index']:06d}.png",
        )

    print(json.dumps({
        "frames_aligned": len(aligned_rows),
        "out_dir": str(args.out_dir),
        "files": sorted(p.name for p in args.out_dir.glob("*")),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
