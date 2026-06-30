#!/usr/bin/env python3
import argparse
import json
import socket
import time


def main():
    parser = argparse.ArgumentParser(
        description="Record MediaPipe world-landmark UDP packets to JSONL."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--out", required=True)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--max-packets", type=int, default=0)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    sock.settimeout(0.5)

    start = time.time()
    count = 0
    print(f"Listening on udp://{args.host}:{args.port}")
    print(f"Writing JSONL to {args.out}")
    with open(args.out, "w", encoding="utf-8") as f:
        while True:
            if args.duration > 0 and time.time() - start >= args.duration:
                break
            if args.max_packets > 0 and count >= args.max_packets:
                break
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                packet = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            packet["recorded_time_s"] = time.time()
            f.write(json.dumps(packet, separators=(",", ":")) + "\n")
            count += 1
            if count % 100 == 0:
                print(f"recorded {count} packets")
    print(f"done, recorded {count} packets")


if __name__ == "__main__":
    main()
