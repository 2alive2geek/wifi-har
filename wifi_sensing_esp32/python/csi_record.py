#!/usr/bin/env python3
"""
csi_record.py – Single-label CSI recorder
==========================================
Records CSI frames from the ESP32 serial stream for a fixed duration and
saves them to a CSV file tagged with the given label.

Usage
-----
    python csi_record.py --label walking --duration 60 --session session_001
    python csi_record.py --label still   --duration 30 --session session_001 -p COM3
    python csi_record.py --list-ports

Output
------
    data/recordings/<session>/<label>.csv
    (if <label>.csv already exists, saves as <label>_001.csv, _002.csv, …)
"""

from __future__ import annotations

import argparse
import csv
import queue
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("pyserial not installed.  Run:  pip install pyserial", file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

_META_LEN    = 23
_CSI_LEN_IDX = 22


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def list_ports() -> None:
    ports = sorted(serial.tools.list_ports.comports())
    if not ports:
        print("No serial ports detected.")
        return
    print(f"{'Device':<18} Description")
    print("-" * 60)
    for p in ports:
        print(f"{p.device:<18} {p.description}")


def _build_csv_header(csi_len: int) -> List[str]:
    meta = [
        "label",
        "type", "timestamp_us", "rssi", "rate", "sig_mode", "mcs",
        "bandwidth", "smoothing", "not_sounding", "aggregation", "stbc",
        "fec_coding", "sgi", "noise_floor", "ampdu_cnt", "channel",
        "secondary_channel", "local_timestamp", "ant", "sig_len",
        "rx_state", "mac_src", "csi_len",
    ]
    for s in range(csi_len // 2):
        meta.append(f"csi_i_{s}")
        meta.append(f"csi_q_{s}")
    return meta


# ---------------------------------------------------------------------------
#  Recorder
# ---------------------------------------------------------------------------

class CsiRecorder:
    def __init__(
        self,
        port: str,
        baudrate: int,
        label: str,
        duration: float,
        out_path: Path,
    ) -> None:
        self.port     = port
        self.baudrate = baudrate
        self.label    = label
        self.duration = duration
        self.out_path = out_path

        self._queue: queue.Queue = queue.Queue(maxsize=10_000)
        self._running    = False
        self._ser: Optional[serial.Serial] = None
        self._pkt_count  = 0
        self._drop_count = 0

    # ------------------------------------------------------------------

    def _reader_thread(self) -> None:
        while self._running:
            try:
                raw = self._ser.readline()
                if not raw:
                    continue
                line = raw.decode("ascii", errors="replace").strip()
                if line.startswith("#"):
                    print(f"\r[ESP32] {line:<70}", flush=True)
                    continue
                parts = line.split(",")
                if len(parts) >= _META_LEN + 2 and parts[0] == "CSI":
                    try:
                        self._queue.put_nowait(parts)
                    except queue.Full:
                        self._drop_count += 1
            except serial.SerialException as exc:
                if self._running:
                    print(f"\n[WARN ] Serial: {exc} – retrying in 2 s")
                    time.sleep(2.0)
                    try:
                        self._ser.close()
                        self._ser.open()
                    except serial.SerialException:
                        pass
            except Exception as exc:
                if self._running:
                    print(f"\n[WARN ] Reader: {exc}")

    # ------------------------------------------------------------------

    def run(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Opening {self.port} @ {self.baudrate} baud …")
        try:
            self._ser = serial.Serial(self.port, self.baudrate, timeout=0.5)
        except serial.SerialException as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            sys.exit(1)

        self._running = True
        t = threading.Thread(target=self._reader_thread, daemon=True, name="csi-reader")
        t.start()

        print(f"Label    : {self.label}")
        print(f"Duration : {self.duration} s")
        print(f"Output   : {self.out_path}")
        print("Recording … (Ctrl+C to abort)\n")

        csv_fh      = open(self.out_path, "w", newline="", encoding="utf-8")
        csv_wr      = csv.writer(csv_fh)
        hdr_written = False

        t_start      = time.monotonic()
        t_end        = t_start + self.duration
        t_last_print = t_start

        try:
            while time.monotonic() < t_end:
                # Drain queue
                while True:
                    try:
                        parts = self._queue.get_nowait()
                    except queue.Empty:
                        break

                    if not hdr_written:
                        try:
                            csi_len = int(parts[_CSI_LEN_IDX])
                        except (IndexError, ValueError):
                            csi_len = 0
                        csv_wr.writerow(_build_csv_header(csi_len))
                        hdr_written = True

                    csv_wr.writerow([self.label] + parts)
                    self._pkt_count += 1
                    if self._pkt_count % 100 == 0:
                        csv_fh.flush()

                # Progress
                now = time.monotonic()
                if now - t_last_print >= 1.0:
                    elapsed = now - t_start
                    remain  = max(0.0, t_end - now)
                    rate    = self._pkt_count / elapsed if elapsed > 0 else 0.0
                    print(
                        f"\r  {elapsed:5.1f}s / {self.duration}s  "
                        f"| {self._pkt_count:>6} pkts  "
                        f"| {rate:5.1f} pkt/s  "
                        f"| {remain:5.1f}s remaining   ",
                        end="", flush=True,
                    )
                    t_last_print = now

                time.sleep(0.02)

        except KeyboardInterrupt:
            print("\n[Aborted by user]")
        finally:
            self._running = False
            # Flush remaining packets from queue
            while True:
                try:
                    parts = self._queue.get_nowait()
                    if hdr_written:
                        csv_wr.writerow([self.label] + parts)
                        self._pkt_count += 1
                except queue.Empty:
                    break
            csv_fh.flush()
            csv_fh.close()
            if self._ser and self._ser.is_open:
                self._ser.close()

        elapsed = time.monotonic() - t_start
        rate    = self._pkt_count / elapsed if elapsed > 0 else 0.0
        print(f"\n\nDone.")
        print(f"  Packets recorded  : {self._pkt_count:,}")
        print(f"  Dropped (overflow): {self._drop_count}")
        print(f"  Average rate      : {rate:.1f} pkt/s")
        print(f"  Saved to          : {self.out_path}")


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ESP32 CSI single-label recorder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python csi_record.py --label walking --duration 60 --session session_001\n"
            "  python csi_record.py --label still   --duration 30 --session session_001 -p COM4\n"
            "  python csi_record.py --list-ports\n"
        ),
    )
    p.add_argument("--list-ports", action="store_true",
                   help="List available serial ports and exit")
    p.add_argument("-p", "--port", default="COM3", metavar="PORT",
                   help="Serial port (default: COM3)")
    p.add_argument("--baudrate", type=int, default=921600,
                   help="Baud rate (default: 921600)")
    p.add_argument("--label", default=None, metavar="NAME",
                   help="Activity label, e.g. walking, still, boxing  [required]")
    p.add_argument("--duration", type=float, default=60.0, metavar="SECONDS",
                   help="Recording duration in seconds (default: 60)")
    p.add_argument("--session", default=None, metavar="NAME",
                   help="Session folder name under data/recordings/  (default: auto timestamp)")
    p.add_argument("--out-dir", default="data/recordings", metavar="DIR",
                   help="Base output directory (default: data/recordings)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.list_ports:
        list_ports()
        return

    if not args.label:
        print("[ERROR] --label is required.  Example: --label walking", file=sys.stderr)
        sys.exit(1)

    # Build session name
    if args.session:
        session = args.session
    else:
        from datetime import datetime
        session = datetime.now().strftime("session_%Y%m%d_%H%M")

    out_path = Path(args.out_dir) / session / f"{args.label}.csv"

    # Avoid overwriting an existing file
    if out_path.exists():
        i = 1
        while True:
            candidate = out_path.with_name(f"{args.label}_{i:03d}.csv")
            if not candidate.exists():
                out_path = candidate
                break
            i += 1

    CsiRecorder(
        port     = args.port,
        baudrate = args.baudrate,
        label    = args.label,
        duration = args.duration,
        out_path = out_path,
    ).run()


if __name__ == "__main__":
    main()

