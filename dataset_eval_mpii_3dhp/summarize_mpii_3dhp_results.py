#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


SEQUENCE_ORDER = ["TS1", "TS2", "TS3", "TS4", "TS5", "TS6"]


def load_eval(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_nested(d, *keys, default=None):
    cur = d
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def row_for_sequence(seq_name: str, eval_data: dict):
    pos = get_nested(eval_data, "position", "overall_mpjpe_mm", default={}) or {}
    ang = get_nested(eval_data, "angle", "overall_angle_mae_deg", default={}) or {}
    return {
        "sequence": seq_name,
        "frames_compared": int(eval_data.get("frames_compared", 0)),
        "mpjpe_mean_mm": float(pos.get("mean", 0.0)),
        "mpjpe_median_mm": float(pos.get("median", 0.0)),
        "mpjpe_p95_mm": float(pos.get("p95", 0.0)),
        "mpjpe_max_mm": float(pos.get("max", 0.0)),
        "angle_mean_deg": float(ang.get("mean", 0.0)) if ang else 0.0,
        "angle_median_deg": float(ang.get("median", 0.0)) if ang else 0.0,
        "angle_p95_deg": float(ang.get("p95", 0.0)) if ang else 0.0,
        "angle_max_deg": float(ang.get("max", 0.0)) if ang else 0.0,
        "joint_count": int(pos.get("count", 0)),
        "angle_count": int(ang.get("count", 0)) if ang else 0,
    }


def weighted_overall(rows):
    total_joint_count = sum(row["joint_count"] for row in rows)
    total_angle_count = sum(row["angle_count"] for row in rows)
    mpjpe_mean = (
        sum(row["mpjpe_mean_mm"] * row["joint_count"] for row in rows) / total_joint_count
        if total_joint_count else 0.0
    )
    angle_mean = (
        sum(row["angle_mean_deg"] * row["angle_count"] for row in rows) / total_angle_count
        if total_angle_count else 0.0
    )
    return {
        "sequence": "OVERALL_WEIGHTED",
        "frames_compared": sum(row["frames_compared"] for row in rows),
        "mpjpe_mean_mm": mpjpe_mean,
        "mpjpe_median_mm": 0.0,
        "mpjpe_p95_mm": 0.0,
        "mpjpe_max_mm": max((row["mpjpe_max_mm"] for row in rows), default=0.0),
        "angle_mean_deg": angle_mean,
        "angle_median_deg": 0.0,
        "angle_p95_deg": 0.0,
        "angle_max_deg": max((row["angle_max_deg"] for row in rows), default=0.0),
        "joint_count": total_joint_count,
        "angle_count": total_angle_count,
    }


def write_csv(path: Path, rows):
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows):
    headers = [
        "sequence", "frames_compared", "mpjpe_mean_mm", "mpjpe_p95_mm",
        "angle_mean_deg", "angle_p95_deg"
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for row in rows:
            values = []
            for key in headers:
                value = row[key]
                if isinstance(value, float):
                    values.append(f"{value:.3f}")
                else:
                    values.append(str(value))
            f.write("| " + " | ".join(values) + " |\n")


def main():
    parser = argparse.ArgumentParser(
        description="Summarize per-sequence MPI-INF-3DHP eval_result.json files."
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out-csv", required=True, type=Path)
    parser.add_argument("--out-md", required=True, type=Path)
    args = parser.parse_args()

    rows = []
    for seq_name in SEQUENCE_ORDER:
        eval_path = args.root / seq_name / "eval_result.json"
        if not eval_path.exists():
            continue
        rows.append(row_for_sequence(seq_name, load_eval(eval_path)))

    if not rows:
        raise FileNotFoundError(f"No eval_result.json files found under {args.root}")

    rows.append(weighted_overall(rows))
    write_csv(args.out_csv, rows)
    write_markdown(args.out_md, rows)
    print(json.dumps({
        "root": str(args.root),
        "out_csv": str(args.out_csv),
        "out_md": str(args.out_md),
        "sequences": [row["sequence"] for row in rows],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
