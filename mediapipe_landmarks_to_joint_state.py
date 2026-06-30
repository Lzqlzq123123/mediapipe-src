#!/usr/bin/env python3
import argparse
from collections import OrderedDict
import json
import math
import socket
import time

import numpy as np


HAND_FINGERS = {
    "thumb": ([0, 1, 2, 3, 4], ["cmc", "mcp", "ip"]),
    "index": ([0, 5, 6, 7, 8], ["mcp", "pip", "dip"]),
    "middle": ([0, 9, 10, 11, 12], ["mcp", "pip", "dip"]),
    "ring": ([0, 13, 14, 15, 16], ["mcp", "pip", "dip"]),
    "pinky": ([0, 17, 18, 19, 20], ["mcp", "pip", "dip"]),
}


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
    if value is not None and math.isfinite(value):
        out[name] = float(value)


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
    for side, shoulder, elbow in [("left", 11, 13), ("right", 12, 14)]:
        angle = safe_angle_deg(points[elbow] - points[shoulder], torso_up)
        if angle is not None:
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


def compute_angles(packet):
    angles = {}
    angles.update(compute_pose_angles(packet.get("pose_world", [])))
    for i, hand in enumerate(packet.get("hands_world", [])):
        label = hand.get("label", f"hand_{i}")
        angles.update(compute_hand_angles(hand.get("points", []), label))
    return angles


def load_mapping(path):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clamp(value, min_value, max_value):
    if min_value is not None:
        value = max(value, min_value)
    if max_value is not None:
        value = min(value, max_value)
    return value


def mapped_joint_targets(raw_angles_deg, mapping):
    targets = OrderedDict()
    source_angles = OrderedDict()

    if mapping is None:
        for source in sorted(raw_angles_deg):
            targets[source] = math.radians(raw_angles_deg[source])
            source_angles[source] = raw_angles_deg[source]
        return targets, source_angles

    for spec in mapping.get("joints", []):
        source = spec.get("source", "")
        if source not in raw_angles_deg:
            continue
        name = spec.get("name", source)
        scale = float(spec.get("scale", 1.0))
        offset_deg = float(spec.get("offset_deg", 0.0))
        min_deg = spec.get("min_deg")
        max_deg = spec.get("max_deg")
        value_deg = raw_angles_deg[source] * scale + offset_deg
        value_deg = clamp(value_deg, min_deg, max_deg)
        targets[name] = math.radians(value_deg)
        source_angles[source] = raw_angles_deg[source]

    if mapping.get("publish_unmapped", False):
        for source in sorted(raw_angles_deg):
            if source in source_angles:
                continue
            targets[source] = math.radians(raw_angles_deg[source])
            source_angles[source] = raw_angles_deg[source]

    return targets, source_angles


class JointStateFilter:
    def __init__(self, alpha, max_velocity_deg_s):
        self.alpha = float(alpha)
        self.max_velocity_rad_s = math.radians(float(max_velocity_deg_s))
        self.last_position = {}
        self.last_timestamp_s = None

    def update(self, targets, timestamp_us):
        timestamp_s = timestamp_us / 1e6 if timestamp_us else time.time()
        dt = 0.0
        if self.last_timestamp_s is not None:
            dt = max(1e-4, timestamp_s - self.last_timestamp_s)
        self.last_timestamp_s = timestamp_s

        positions = OrderedDict()
        velocities = OrderedDict()
        for name, target in targets.items():
            previous = self.last_position.get(name)
            if previous is None or dt <= 0.0:
                filtered = target
                velocity = 0.0
            else:
                filtered = previous + self.alpha * (target - previous)
                if self.max_velocity_rad_s > 0.0:
                    max_delta = self.max_velocity_rad_s * dt
                    filtered = previous + clamp(filtered - previous,
                                                -max_delta, max_delta)
                velocity = (filtered - previous) / dt
            positions[name] = filtered
            velocities[name] = velocity
            self.last_position[name] = filtered

        return positions, velocities


def build_joint_state(packet, positions, velocities, targets, source_angles):
    timestamp_us = int(packet.get("timestamp_us") or time.time() * 1e6)
    sec = timestamp_us // 1000000
    nanosec = (timestamp_us % 1000000) * 1000
    names = list(positions.keys())
    return {
        "schema": "mediapipe_joint_state_v1",
        "header": {
            "stamp": {"sec": int(sec), "nanosec": int(nanosec)},
            "frame_id": "mediapipe_world",
        },
        "name": names,
        "position": [positions[name] for name in names],
        "velocity": [velocities[name] for name in names],
        "effort": [],
        "target_position": [targets[name] for name in names],
        "source_angles_deg": source_angles,
        "note": "Angles are derived from MediaPipe world landmarks; validate mapping before robot control.",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Convert MediaPipe world-landmark UDP packets to JointState-like JSON."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--out-host", default="127.0.0.1")
    parser.add_argument("--out-port", type=int, default=5010)
    parser.add_argument("--mapping", default="")
    parser.add_argument("--filter-alpha", type=float, default=0.35)
    parser.add_argument("--max-velocity-deg-s", type=float, default=720.0)
    parser.add_argument("--print-rate", type=float, default=2.0)
    args = parser.parse_args()

    mapping = load_mapping(args.mapping)
    joint_filter = JointStateFilter(args.filter_alpha, args.max_velocity_deg_s)

    in_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    in_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
    in_sock.bind((args.host, args.port))
    in_sock.setblocking(False)

    out_sock = None
    if args.out_port > 0:
        out_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    print(f"Listening on udp://{args.host}:{args.port}")
    if out_sock:
        print(f"Publishing joint_state JSON to udp://{args.out_host}:{args.out_port}")
    print("Use this in shadow mode first. Do not connect directly to a robot controller.")

    latest_packet = None
    last_print = 0.0
    print_interval = 1.0 / max(0.01, args.print_rate)

    while True:
        while True:
            try:
                data, _ = in_sock.recvfrom(65535)
            except BlockingIOError:
                break
            try:
                latest_packet = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

        if latest_packet is None:
            time.sleep(0.005)
            continue

        raw_angles = compute_angles(latest_packet)
        targets, source_angles = mapped_joint_targets(raw_angles, mapping)
        positions, velocities = joint_filter.update(
            targets, int(latest_packet.get("timestamp_us") or time.time() * 1e6)
        )
        joint_state = build_joint_state(
            latest_packet, positions, velocities, targets, source_angles
        )
        payload = json.dumps(joint_state, separators=(",", ":")).encode("utf-8")
        if out_sock:
            out_sock.sendto(payload, (args.out_host, args.out_port))

        now = time.time()
        if now - last_print >= print_interval:
            last_print = now
            preview = {
                name: round(math.degrees(value), 1)
                for name, value in list(positions.items())[:12]
            }
            print(json.dumps({
                "schema": joint_state["schema"],
                "num_joints": len(positions),
                "position_deg_preview": preview,
            }, ensure_ascii=False))
        time.sleep(0.001)


if __name__ == "__main__":
    main()
