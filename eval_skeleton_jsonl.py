#!/usr/bin/env python3
import argparse
import json
import math
from collections import defaultdict

import numpy as np


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def frame_key(packet, index):
    sequence_name = packet.get("sequence_name", "")
    frame_index = packet.get("frame_index")
    person_index = packet.get("person_index", 0)
    if frame_index is None:
        return None
    return (sequence_name, int(frame_index), int(person_index))


def align_rows(pred_rows, gt_rows):
    pred_keys = [frame_key(row, idx) for idx, row in enumerate(pred_rows)]
    gt_keys = [frame_key(row, idx) for idx, row in enumerate(gt_rows)]
    if any(key is None for key in pred_keys) or any(key is None for key in gt_keys):
        frame_count = min(len(pred_rows), len(gt_rows))
        return [
            (pred_rows[frame_idx], gt_rows[frame_idx])
            for frame_idx in range(frame_count)
        ]

    gt_map = {key: row for key, row in zip(gt_keys, gt_rows)}
    aligned = []
    for key, pred_row in zip(pred_keys, pred_rows):
        gt_row = gt_map.get(key)
        if gt_row is not None:
            aligned.append((pred_row, gt_row))
    return aligned


def get_points(packet, stream):
    if stream in ("pose", "pose_world"):
        return packet.get("pose_world", [])
    for hand in packet.get("hands_world", []):
        if hand.get("label") == stream:
            return hand.get("points", [])
    return []


def as_points(points, indices):
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return None
    if not indices or max(indices) >= len(arr):
        return None
    return arr[indices]


def similarity_align(source, target):
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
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


def safe_angle_deg(v1, v2):
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return None
    cosine = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def flexion_at(points, a, b, c):
    if len(points) <= max(a, b, c):
        return None
    angle = safe_angle_deg(points[a] - points[b], points[c] - points[b])
    if angle is None:
        return None
    return 180.0 - angle


def summarize(values):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return None
    return {
        "count": int(len(arr)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def evaluate_joint_sets(pred_rows, gt_rows, mapping, procrustes):
    per_set = {}
    per_joint_errors = defaultdict(list)
    all_errors = []

    aligned_rows = align_rows(pred_rows, gt_rows)
    for pred, gt in aligned_rows:
        for joint_set in mapping.get("joint_sets", []):
            pred_stream = joint_set["pred_stream"]
            gt_stream = joint_set["gt_stream"]
            joints = joint_set["joints"]
            pred_indices = [item["pred"] for item in joints]
            gt_indices = [item["gt"] for item in joints]
            pred_points = as_points(get_points(pred, pred_stream), pred_indices)
            gt_points = as_points(get_points(gt, gt_stream), gt_indices)
            if pred_points is None or gt_points is None:
                continue
            if procrustes:
                pred_points = similarity_align(pred_points, gt_points)
            errors_mm = np.linalg.norm(pred_points - gt_points, axis=1) * 1000.0
            set_name = joint_set.get("name", f"{pred_stream}->{gt_stream}")
            per_set.setdefault(set_name, []).extend(errors_mm.tolist())
            all_errors.extend(errors_mm.tolist())
            for item, error in zip(joints, errors_mm):
                per_joint_errors[f"{set_name}.{item['name']}"].append(float(error))

    return {
        "overall_mpjpe_mm": summarize(all_errors),
        "joint_sets": {name: summarize(values) for name, values in per_set.items()},
        "joints": {name: summarize(values) for name, values in per_joint_errors.items()},
    }


def evaluate_angle_sets(pred_rows, gt_rows, mapping):
    per_angle = defaultdict(list)
    all_errors = []
    aligned_rows = align_rows(pred_rows, gt_rows)
    for pred, gt in aligned_rows:
        for angle_set in mapping.get("angle_sets", []):
            pred_points = np.asarray(get_points(pred, angle_set["pred_stream"]), dtype=float)
            gt_points = np.asarray(get_points(gt, angle_set["gt_stream"]), dtype=float)
            if pred_points.ndim != 2 or gt_points.ndim != 2:
                continue
            for angle_spec in angle_set["angles"]:
                pred_angle = flexion_at(pred_points, *angle_spec["pred"])
                gt_angle = flexion_at(gt_points, *angle_spec["gt"])
                if pred_angle is None or gt_angle is None:
                    continue
                error = abs(pred_angle - gt_angle)
                name = f"{angle_set.get('name', 'angles')}.{angle_spec['name']}"
                per_angle[name].append(error)
                all_errors.append(error)
    return {
        "overall_angle_mae_deg": summarize(all_errors),
        "angles": {name: summarize(values) for name, values in per_angle.items()},
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MediaPipe skeleton JSONL against GT skeleton JSONL."
    )
    parser.add_argument("--pred", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--no-procrustes", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    pred_rows = load_jsonl(args.pred)
    gt_rows = load_jsonl(args.gt)
    with open(args.mapping, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    result = {
        "schema": "skeleton_eval_v1",
        "pred": args.pred,
        "gt": args.gt,
        "frames_compared": len(align_rows(pred_rows, gt_rows)),
        "position_metric": "MPJPE after similarity Procrustes alignment, unit mm"
        if not args.no_procrustes else "MPJPE without Procrustes alignment, unit mm",
        "angle_metric": "absolute flexion-angle error, unit degree",
        "position": evaluate_joint_sets(
            pred_rows, gt_rows, mapping, procrustes=not args.no_procrustes
        ),
        "angle": evaluate_angle_sets(pred_rows, gt_rows, mapping),
    }

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
