#!/usr/bin/env python3
"""
traffic_gen.py – UDP traffic generator for ESP32 CSI sensing.

Floods a target IP with small UDP datagrams at a fixed rate so the ESP32
captures enough CSI packets per second to see high-speed motions clearly.

Typical use
-----------
  # Flood 192.168.1.1 at 200 pps (packets per second)
  python traffic_gen.py --target 192.168.1.1 --pps 200

  # Broadcast on subnet at 100 pps
  python traffic_gen.py --target 192.168.1.255 --pps 100

  # Max throughput (no rate limit)
  python traffic_gen.py --target 192.168.1.1 --pps 0

Press Ctrl+C to stop.  Stats are printed every second.
"""

import argparse
import socket
import struct
import time


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="UDP traffic generator for CSI sensing")
    p.add_argument("--target",  default="192.168.1.255",
                   help="Destination IP address (default: subnet broadcast)")
    p.add_argument("--port",    type=int, default=5555,
                   help="Destination UDP port (default: 5555)")
    p.add_argument("--pps",     type=int, default=200,
                   help="Target packets per second; 0 = unlimited (default: 200)")
    p.add_argument("--size",    type=int, default=32,
                   help="UDP payload size in bytes (default: 32)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)

    payload   = b"\xAB" * args.size          # fixed pattern, minimal CPU cost
    interval  = 1.0 / args.pps if args.pps > 0 else 0.0
    dest      = (args.target, args.port)

    print(f"Traffic generator started")
    print(f"  Target  : {args.target}:{args.port}")
    print(f"  Rate    : {'unlimited' if args.pps == 0 else f'{args.pps} pps'}")
    print(f"  Payload : {args.size} bytes/packet")
    print("Press Ctrl+C to stop.\n")
    print(f"{'Elapsed':>8}  {'Sent':>10}  {'Actual pps':>12}  {'KB/s':>8}")
    print("-" * 46)

    sent       = 0
    window_sent = 0
    t_start    = time.perf_counter()
    t_window   = t_start
    t_next     = t_start

    try:
        while True:
            sock.sendto(payload, dest)
            sent        += 1
            window_sent += 1
            t_next      += interval

            # Print stats once per second
            now = time.perf_counter()
            if now - t_window >= 1.0:
                elapsed  = now - t_start
                actual   = window_sent / (now - t_window)
                kbps     = actual * args.size / 1024
                print(
                    f"{elapsed:>7.1f}s  "
                    f"{sent:>10,}  "
                    f"{actual:>11.0f}/s  "
                    f"{kbps:>7.1f}"
                )
                window_sent = 0
                t_window    = now

            # Rate limiting: busy-wait for precise timing
            if interval > 0:
                while time.perf_counter() < t_next:
                    pass

    except KeyboardInterrupt:
        elapsed = time.perf_counter() - t_start
        print(f"\nStopped.  Total: {sent:,} packets in {elapsed:.1f}s "
              f"({sent/elapsed:.0f} pps avg)")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
