#!/usr/bin/env python3
import argparse
from collections import defaultdict, deque
import json
import socket
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


POSE_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

POSE_NAMES = {
    0: "nose",
    11: "L shoulder",
    12: "R shoulder",
    15: "L wrist",
    16: "R wrist",
    23: "L hip",
    24: "R hip",
    27: "L ankle",
    28: "R ankle",
}

HAND_NAMES = {
    0: "wrist",
    4: "thumb tip",
    8: "index tip",
    12: "middle tip",
}


def parse_indices(value):
    if not value:
        return []
    return [int(item) for item in value.split(",") if item.strip()]


def transform_points(points):
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return np.empty((0, 3), dtype=float)
    return np.column_stack([arr[:, 0], arr[:, 2], -arr[:, 1]])


def draw_landmarks(ax, points, connections, color, label):
    if not points:
        return
    arr = transform_points(points)
    if len(arr) == 0:
        return
    ax.scatter(arr[:, 0], arr[:, 1], arr[:, 2], s=18, c=color, label=label)
    for a, b in connections:
        if a < len(arr) and b < len(arr):
            xs = [arr[a, 0], arr[b, 0]]
            ys = [arr[a, 1], arr[b, 1]]
            zs = [arr[a, 2], arr[b, 2]]
            ax.plot(xs, ys, zs, color=color, linewidth=1)


def draw_traces(ax, trace_history):
    for label, history in trace_history.items():
        if len(history) < 2:
            continue
        arr = np.asarray(history, dtype=float)
        ax.plot(
            arr[:, 0],
            arr[:, 1],
            arr[:, 2],
            linewidth=1.5,
            alpha=0.75,
            label=f"{label} trace",
        )


def draw_jitter_curves(ax, stats_history):
    ax.clear()
    ax.set_title("Key joint fluctuation")
    ax.set_xlabel("samples ago")
    ax.set_ylabel("displacement from window mean (mm)")
    ax.grid(True, alpha=0.3)
    max_y = 10.0
    for label, history in stats_history.items():
        if len(history) < 5:
            continue
        arr = np.asarray(history, dtype=float)
        center = arr.mean(axis=0)
        displacement_mm = np.linalg.norm(arr - center, axis=1) * 1000.0
        x = np.arange(-len(displacement_mm) + 1, 1)
        ax.plot(x, displacement_mm, linewidth=1.4, label=label)
        max_y = max(max_y, float(np.max(displacement_mm)) * 1.15)
    ax.set_ylim(0, max_y)
    if ax.lines:
        ax.legend(loc="upper left", fontsize=8)


def set_equal_axes(ax, all_points, axis_limit):
    if axis_limit > 0:
        ax.set_xlim(-axis_limit, axis_limit)
        ax.set_ylim(-axis_limit, axis_limit)
        ax.set_zlim(-axis_limit, axis_limit)
        return
    if not all_points:
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        return
    transformed = transform_points(all_points)
    center = transformed.mean(axis=0)
    radius = max(0.25, np.max(np.abs(transformed - center)) * 1.15)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def update_landmark_stats(points, prefix, names, watch_indices, trace_indices,
                          stats_history, trace_history):
    arr = transform_points(points)
    if len(arr) == 0:
        return
    for idx in watch_indices:
        if idx < len(arr):
            label = f"{prefix} {idx} {names.get(idx, '')}".strip()
            stats_history[label].append(arr[idx])
    for idx in trace_indices:
        if idx < len(arr):
            label = f"{prefix} {idx}"
            trace_history[label].append(arr[idx])


def build_stats_text(stats_history):
    lines = [
        "jitter over sliding window",
        "std / p2p: 3D fluctuation in mm",
    ]
    for label, history in stats_history.items():
        if len(history) < 5:
            continue
        arr = np.asarray(history, dtype=float)
        std_mm = float(np.linalg.norm(arr.std(axis=0)) * 1000.0)
        p2p_mm = float(np.linalg.norm((arr.max(axis=0) - arr.min(axis=0))) * 1000.0)
        lines.append(f"{label}: {std_mm:5.1f} / {p2p_mm:5.1f}")
    if len(lines) == 2:
        lines.append("waiting for enough points...")
    return "\n".join(lines[:12])


def main():
    parser = argparse.ArgumentParser(
        description="Plot MediaPipe world landmarks from UDP JSON packets."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--axis-limit", type=float, default=1.5)
    parser.add_argument("--plot-fps", type=float, default=8.0)
    parser.add_argument("--stats-window", type=int, default=60)
    parser.add_argument("--trace-length", type=int, default=45)
    parser.add_argument("--watch-pose", default="0,11,12,15,16,23,24")
    parser.add_argument("--trace-pose", default="15,16")
    parser.add_argument("--watch-hand", default="0,4,8")
    parser.add_argument("--trace-hand", default="0,8")
    args = parser.parse_args()

    watch_pose = parse_indices(args.watch_pose)
    trace_pose = parse_indices(args.trace_pose)
    watch_hand = parse_indices(args.watch_hand)
    trace_hand = parse_indices(args.trace_hand)
    stats_history = defaultdict(lambda: deque(maxlen=max(5, args.stats_window)))
    trace_history = defaultdict(lambda: deque(maxlen=max(2, args.trace_length)))

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
    sock.bind((args.host, args.port))
    sock.setblocking(False)

    plt.ion()
    fig = plt.figure("MediaPipe world landmarks UDP", figsize=(13, 6))
    grid = GridSpec(1, 2, width_ratios=[1.15, 1.0], figure=fig)
    ax = fig.add_subplot(grid[0, 0], projection="3d")
    curve_ax = fig.add_subplot(grid[0, 1])
    fig.tight_layout()
    last_packet_time = 0.0
    latest_packet = None
    next_draw_time = 0.0
    plot_interval = 1.0 / max(1.0, args.plot_fps)

    print(f"Listening on udp://{args.host}:{args.port}")
    print("Coordinates are MediaPipe world landmarks, not D435i camera coordinates.")
    print("Plot drains UDP backlog and renders only the newest packet.")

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

        pose = latest_packet.get("pose_world", [])
        hands = latest_packet.get("hands_world", [])
        all_points = list(pose)
        for hand in hands:
            all_points.extend(hand.get("points", []))
        update_landmark_stats(pose, "pose", POSE_NAMES, watch_pose, trace_pose,
                              stats_history, trace_history)
        for i, hand in enumerate(hands):
            update_landmark_stats(
                hand.get("points", []),
                hand.get("label", f"hand_{i}"),
                HAND_NAMES,
                watch_hand,
                trace_hand,
                stats_history,
                trace_history,
            )

        ax.clear()
        ax.set_title("MediaPipe world landmarks (not D435i camera coords)")
        ax.set_xlabel("X")
        ax.set_ylabel("Z")
        ax.set_zlabel("-Y")
        draw_landmarks(ax, pose, POSE_CONNECTIONS, "tab:green", "pose")
        colors = ["tab:blue", "tab:orange", "tab:red", "tab:purple"]
        for i, hand in enumerate(hands):
            draw_landmarks(
                ax,
                hand.get("points", []),
                HAND_CONNECTIONS,
                colors[i % len(colors)],
                hand.get("label", f"hand_{i}"),
            )
        draw_traces(ax, trace_history)
        set_equal_axes(ax, all_points, args.axis_limit)
        draw_jitter_curves(curve_ax, stats_history)
        age = time.time() - last_packet_time
        ax.text2D(
            0.02,
            0.96,
            f"packet age: {age:.2f}s | drained: {drained}",
            transform=ax.transAxes,
        )
        ax.text2D(0.02, 0.72, build_stats_text(stats_history), transform=ax.transAxes)
        plt.pause(0.001)


if __name__ == "__main__":
    main()
