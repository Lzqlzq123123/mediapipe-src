#!/usr/bin/env python3
import argparse
from collections import defaultdict, deque
import json
import math
import socket
import time

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_WATCH = [
    "pose.left_shoulder_elev",
    "pose.right_shoulder_elev",
    "pose.left_elbow_flex",
    "pose.right_elbow_flex",
    "left_hand.thumb_ip_flex",
    "right_hand.thumb_ip_flex",
    "left_hand.index_pip_flex",
    "right_hand.index_pip_flex",
    "hand_0.thumb_ip_flex",
    "hand_1.thumb_ip_flex",
    "hand_0.index_pip_flex",
    "hand_1.index_pip_flex",
]

HAND_FINGERS = {
    "thumb": ([0, 1, 2, 3, 4], ["cmc", "mcp", "ip"]),
    "index": ([0, 5, 6, 7, 8], ["mcp", "pip", "dip"]),
    "middle": ([0, 9, 10, 11, 12], ["mcp", "pip", "dip"]),
    "ring": ([0, 13, 14, 15, 16], ["mcp", "pip", "dip"]),
    "pinky": ([0, 17, 18, 19, 20], ["mcp", "pip", "dip"]),
}


def parse_csv(value):
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def transform_points(points):
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return np.empty((0, 3), dtype=float)
    return np.column_stack([arr[:, 0], arr[:, 2], -arr[:, 1]])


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


def put_angle(out, name, value):
    if value is None or not math.isfinite(value):
        return
    out[name] = value


def compute_pose_angles(pose_points):
    points = transform_points(pose_points)
    out = {}
    if len(points) < 33:
        return out

    put_angle(out, "pose.left_elbow_flex", flexion_at(points, 11, 13, 15))
    put_angle(out, "pose.right_elbow_flex", flexion_at(points, 12, 14, 16))
    put_angle(out, "pose.left_knee_flex", flexion_at(points, 23, 25, 27))
    put_angle(out, "pose.right_knee_flex", flexion_at(points, 24, 26, 28))

    mid_shoulder = 0.5 * (points[11] + points[12])
    mid_hip = 0.5 * (points[23] + points[24])
    torso_up = mid_shoulder - mid_hip
    for side, shoulder, elbow in [
        ("left", 11, 13),
        ("right", 12, 14),
    ]:
        angle = safe_angle_deg(points[elbow] - points[shoulder], torso_up)
        if angle is not None:
            # 0 deg means arm points down along the torso, 90 deg is horizontal.
            put_angle(out, f"pose.{side}_shoulder_elev", 180.0 - angle)

    return out


def compute_hand_angles(hand_points, prefix):
    points = transform_points(hand_points)
    out = {}
    if len(points) < 21:
        return out

    for finger_name, (path, joint_names) in HAND_FINGERS.items():
        for i, joint_name in enumerate(joint_names, start=1):
            angle = flexion_at(points, path[i - 1], path[i], path[i + 1])
            put_angle(out, f"{prefix}.{finger_name}_{joint_name}_flex", angle)
    return out


def update_angle_history(packet, history):
    angles = {}
    angles.update(compute_pose_angles(packet.get("pose_world", [])))
    for i, hand in enumerate(packet.get("hands_world", [])):
        label = hand.get("label", f"hand_{i}")
        angles.update(compute_hand_angles(hand.get("points", []), label))
    for name, value in angles.items():
        history[name].append(value)
    return angles


def choose_labels(history, requested):
    available = [name for name, values in history.items() if len(values) >= 5]
    if requested:
        return [name for name in requested if name in available]

    labels = []
    for name in DEFAULT_WATCH:
        if name in available and name not in labels:
            labels.append(name)
    if labels:
        return labels[:10]
    return sorted(available)[:10]


def stats_text(history, labels):
    lines = [
        "angle jitter over window",
        "mean / std / p2p in deg",
    ]
    for label in labels[:10]:
        values = np.asarray(history[label], dtype=float)
        mean = float(values.mean())
        std = float(values.std())
        p2p = float(values.max() - values.min())
        lines.append(f"{label}: {mean:6.1f} / {std:5.2f} / {p2p:5.2f}")
    if len(lines) == 2:
        lines.append("waiting for enough angle samples...")
    return "\n".join(lines)


def draw_angles(ax, history, labels, show_deviation):
    ax.clear()
    ax.set_title("Joint angle jitter")
    ax.set_xlabel("samples ago")
    ax.set_ylabel("angle deviation (deg)" if show_deviation else "angle (deg)")
    ax.grid(True, alpha=0.3)

    for label in labels:
        values = np.asarray(history[label], dtype=float)
        y = values - values.mean() if show_deviation else values
        x = np.arange(-len(values) + 1, 1)
        ax.plot(x, y, linewidth=1.4, label=label)
    if labels:
        ax.legend(loc="upper left", fontsize=8)


def main():
    parser = argparse.ArgumentParser(
        description="Plot joint-angle jitter from MediaPipe world-landmark UDP packets."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--plot-fps", type=float, default=8.0)
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument(
        "--watch",
        default="",
        help="Comma-separated exact angle names. Empty means auto-select key joints.",
    )
    parser.add_argument(
        "--deviation",
        action="store_true",
        help="Plot angle minus sliding-window mean instead of raw angle.",
    )
    args = parser.parse_args()

    requested = parse_csv(args.watch)
    history = defaultdict(lambda: deque(maxlen=max(5, args.window)))

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
    sock.bind((args.host, args.port))
    sock.setblocking(False)

    plt.ion()
    fig, ax = plt.subplots(num="MediaPipe joint angle jitter", figsize=(12, 6))
    fig.tight_layout()

    print(f"Listening on udp://{args.host}:{args.port}")
    print("Angles are derived from MediaPipe world landmarks.")
    print("For jitter measurement, hold a static pose; actual motion increases std/p2p.")
    print("This is an IK/joint-angle diagnostic, not a full SMPL-X model fit.")

    latest_packet = None
    last_packet_time = 0.0
    next_draw_time = 0.0
    plot_interval = 1.0 / max(1.0, args.plot_fps)

    while plt.fignum_exists(fig.number):
        drained = 0
        while True:
            try:
                data, _ = sock.recvfrom(65535)
            except BlockingIOError:
                break
            try:
                latest_packet = json.loads(data.decode("utf-8"))
                last_packet_time = time.time()
                drained += 1
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

        now = time.time()
        if latest_packet is None or now < next_draw_time:
            plt.pause(0.005)
            continue
        next_draw_time = now + plot_interval

        update_angle_history(latest_packet, history)
        labels = choose_labels(history, requested)
        draw_angles(ax, history, labels, args.deviation)

        age = time.time() - last_packet_time
        ax.text(
            0.01,
            0.98,
            f"packet age: {age:.2f}s | drained: {drained}",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
        )
        ax.text(
            0.01,
            0.88,
            stats_text(history, labels),
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            family="monospace",
        )
        plt.pause(0.001)


if __name__ == "__main__":
    main()
