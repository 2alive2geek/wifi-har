#!/usr/bin/env python3
"""
csi_logger.py – ESP32 WiFi CSI Logger
======================================
Reads CSI frames from an ESP32 over UART and writes them to timestamped CSV
files inside a session directory.

Directory layout created at runtime
------------------------------------
  <output>/
    raw/
      session_YYYYMMDD_HHMM/   (or --session NAME)
        csi_0001.csv
        csi_0002.csv
        ...

Usage examples
--------------
  # List available serial ports
  python csi_logger.py --list-ports

  # Minimal – port only
  python csi_logger.py -p COM3
  python csi_logger.py -p /dev/ttyUSB0

  # Full options
  python csi_logger.py -p COM3 -b 921600 -o data/raw \\
      --pkt-per-file 5000 --session experiment_A
"""

from __future__ import annotations

import argparse
import csv
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print(
        "pyserial is not installed.\n"
        "Run:  pip install pyserial",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
#  Protocol constants – must match the firmware output
# ---------------------------------------------------------------------------

# Metadata column names that precede the raw CSI bytes on every CSV line.
_META_COLS: List[str] = [
    "type",               # always "CSI"
    "timestamp_us",       # ESP32 timer (µs since boot)
    "rssi",               # dBm
    "rate",               # legacy rate index
    "sig_mode",           # 0=non-HT 1=HT 3=VHT
    "mcs",                # MCS index
    "bandwidth",          # 0=20 MHz 1=40 MHz
    "smoothing",
    "not_sounding",
    "aggregation",
    "stbc",
    "fec_coding",
    "sgi",                # short guard interval
    "noise_floor",        # dBm
    "ampdu_cnt",
    "channel",
    "secondary_channel",
    "local_timestamp",    # WiFi driver internal µs
    "ant",
    "sig_len",
    "rx_state",
    "mac_src",            # XX:XX:XX:XX:XX:XX
    "csi_len",            # number of raw int8 values that follow
]

_META_LEN: int = len(_META_COLS)       # = 23
_CSI_LEN_IDX: int = _META_COLS.index("csi_len")   # = 22


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def list_ports() -> None:
    """Print all detected serial ports and exit."""
    ports = sorted(serial.tools.list_ports.comports())
    if not ports:
        print("No serial ports detected.")
        return
    fmt = f"{'Device':<18} {'Description'}"
    print(fmt)
    print("-" * 60)
    for p in ports:
        print(f"{p.device:<18} {p.description}")


def make_session_dir(base: Path, name: Optional[str]) -> Path:
    """Create and return the session directory."""
    if name is None:
        name = f"session_{datetime.now().strftime('%Y%m%d_%H%M')}"
    session_dir = base / name
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def build_csv_header(num_csi_bytes: int) -> List[str]:
    """
    Construct the full CSV header list.

    CSI bytes arrive as interleaved int8 I/Q pairs.  Each pair represents one
    OFDM subcarrier: [I_0, Q_0, I_1, Q_1, ...].  We name them accordingly so
    downstream tools know which columns belong together.
    """
    header = list(_META_COLS)
    num_subcarriers = num_csi_bytes // 2
    for sub in range(num_subcarriers):
        header.append(f"csi_i_{sub}")
        header.append(f"csi_q_{sub}")
    # Handle an odd byte count (should not happen in practice)
    if num_csi_bytes % 2:
        header.append(f"csi_raw_{num_csi_bytes - 1}")
    return header


# ---------------------------------------------------------------------------
#  CsiLogger
# ---------------------------------------------------------------------------

class CsiLogger:
    """
    Reads CSI frames from a serial port and persists them as rotating CSV files.

    Each CSV file contains at most ``pkt_per_file`` data rows so that files
    remain manageable for post-processing.  A new file is opened automatically
    when the limit is reached.
    """

    def __init__(
        self,
        port: str,
        baudrate: int,
        session_dir: Path,
        pkt_per_file: int,
    ) -> None:
        self._port = port
        self._baudrate = baudrate
        self._session_dir = session_dir
        self._pkt_per_file = pkt_per_file

        self._ser: Optional[serial.Serial] = None
        self._running: bool = False

        # File state
        self._file_index: int = 1
        self._csv_fh = None          # open file handle
        self._csv_writer = None      # csv.writer bound to _csv_fh
        self._pkt_in_file: int = 0

        # Counters
        self.total_ok: int = 0
        self.total_err: int = 0
        self.total_comments: int = 0

    # ------------------------------------------------------------------
    #  Serial port management
    # ------------------------------------------------------------------

    def _open_serial(self) -> bool:
        """Try to open the serial port.  Returns True on success."""
        try:
            self._ser = serial.Serial(
                self._port,
                self._baudrate,
                timeout=2.0,
                write_timeout=1.0,
            )
            return True
        except serial.SerialException as exc:
            print(f"[ERROR] Cannot open {self._port}: {exc}", file=sys.stderr)
            return False

    def _reconnect(self) -> bool:
        """
        Attempt to reconnect after a serial error.
        Uses exponential back-off (1 s → 2 s → 4 s … capped at 30 s).
        Returns False if ``stop()`` was called while waiting.
        """
        backoff = 1
        while self._running:
            print(f"[INFO ] Reconnecting to {self._port} in {backoff} s …")
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
            if self._open_serial():
                print(f"[INFO ] Reconnected to {self._port}")
                return True
        return False

    # ------------------------------------------------------------------
    #  File management
    # ------------------------------------------------------------------

    def _rotate_file(self, num_csi_bytes: int = 0) -> None:
        """Close the current CSV file and open the next one in sequence."""
        self._close_file()

        path = self._session_dir / f"csi_{self._file_index:04d}.csv"
        self._csv_fh = open(path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_fh)
        self._csv_writer.writerow(build_csv_header(num_csi_bytes))
        self._csv_fh.flush()

        print(f"[INFO ] Opened {path}")
        self._file_index += 1
        self._pkt_in_file = 0

    def _close_file(self) -> None:
        """Flush and close the current CSV file if open."""
        if self._csv_fh is not None:
            try:
                self._csv_fh.flush()
                self._csv_fh.close()
            except OSError:
                pass
            finally:
                self._csv_fh = None
                self._csv_writer = None

    # ------------------------------------------------------------------
    #  Frame processing
    # ------------------------------------------------------------------

    def _process_raw(self, raw: bytes) -> None:
        """Decode one raw serial line and write it to the current CSV file."""
        try:
            line = raw.decode("ascii", errors="replace").strip()
        except Exception:
            self.total_err += 1
            return

        if not line:
            return

        # Comment / status messages from the ESP32 firmware
        if line.startswith("#"):
            self.total_comments += 1
            print(f"[ESP32] {line}")
            return

        parts = line.split(",")

        # ── Minimal validation ─────────────────────────────────────────
        if len(parts) < _META_LEN + 1:
            self.total_err += 1
            return

        if parts[0] != "CSI":
            self.total_err += 1
            return

        try:
            num_csi = int(parts[_CSI_LEN_IDX])
        except ValueError:
            self.total_err += 1
            return

        # The line must contain exactly _META_LEN + num_csi fields.
        expected = _META_LEN + num_csi
        if len(parts) < expected:
            self.total_err += 1
            return

        # ── File rotation ──────────────────────────────────────────────
        if self._csv_writer is None or self._pkt_in_file >= self._pkt_per_file:
            self._rotate_file(num_csi_bytes=num_csi)

        # ── Write row (trim any extra trailing fields for safety) ──────
        self._csv_writer.writerow(parts[:expected])
        self.total_ok += 1
        self._pkt_in_file += 1

        # Flush every 200 packets to bound data loss on unexpected exit
        if self.total_ok % 200 == 0:
            self._csv_fh.flush()

    # ------------------------------------------------------------------
    #  Main capture loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Open the port and loop until Ctrl-C or stop() is called."""
        if not self._open_serial():
            return

        self._running = True
        print(f"[INFO ] Port       : {self._port} @ {self._baudrate} baud")
        print(f"[INFO ] Session    : {self._session_dir}")
        print(f"[INFO ] Pkt/file   : {self._pkt_per_file:,}")
        print("[INFO ] Press Ctrl+C to stop.\n")

        last_status = time.monotonic()

        while self._running:
            try:
                raw = self._ser.readline()

                if raw:
                    self._process_raw(raw)
                # else: readline() timed out – no data, continue polling

            except serial.SerialException as exc:
                print(f"[ERROR] Serial error: {exc}", file=sys.stderr)
                if not self._reconnect():
                    break   # stop() was called

            except KeyboardInterrupt:
                break

            # Periodic status line
            now = time.monotonic()
            if now - last_status >= 10.0:
                last_status = now
                self._print_status()

        self._shutdown()

    def stop(self) -> None:
        """Signal the run() loop to exit gracefully."""
        self._running = False

    def _print_status(self) -> None:
        file_name = (
            f"csi_{self._file_index - 1:04d}.csv"
            if self._file_index > 1
            else "—"
        )
        print(
            f"[{datetime.now():%H:%M:%S}] "
            f"ok={self.total_ok:>8,}  "
            f"err={self.total_err:>5}  "
            f"comments={self.total_comments:>4}  "
            f"file={file_name}  "
            f"pkt_in_file={self._pkt_in_file:,}"
        )

    def _shutdown(self) -> None:
        self._running = False
        self._close_file()
        if self._ser and self._ser.is_open:
            try:
                self._ser.close()
            except serial.SerialException:
                pass
        print(
            f"\n[INFO ] Capture finished.\n"
            f"         Total OK      : {self.total_ok:,}\n"
            f"         Total errors  : {self.total_err}\n"
            f"         Session dir   : {self._session_dir}"
        )


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="csi_logger",
        description="ESP32 CSI Logger – stream WiFi CSI frames to CSV files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "-p", "--port",
        metavar="PORT",
        help="Serial port (e.g., COM3 or /dev/ttyUSB0). "
             "Omit and use --list-ports to discover available ports.",
    )
    p.add_argument(
        "-b", "--baudrate",
        type=int,
        default=921600,
        metavar="BPS",
        help="Serial baud rate (must match CSI_SERIAL_BAUDRATE in firmware)",
    )
    p.add_argument(
        "-o", "--output",
        default="data/raw",
        metavar="DIR",
        help="Base directory under which session sub-folders are created",
    )
    p.add_argument(
        "--pkt-per-file",
        type=int,
        default=10_000,
        metavar="N",
        help="Rotate to a new CSV file after this many packets",
    )
    p.add_argument(
        "--session",
        default=None,
        metavar="NAME",
        help="Session folder name (default: session_YYYYMMDD_HHMM)",
    )
    p.add_argument(
        "--list-ports",
        action="store_true",
        help="Print available serial ports and exit",
    )
    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # ── list-ports shortcut ───────────────────────────────────────────────────
    if args.list_ports:
        list_ports()
        return

    if args.port is None:
        parser.error("--port is required (or use --list-ports to discover ports)")

    # ── Validate baudrate ─────────────────────────────────────────────────────
    if args.baudrate <= 0:
        parser.error("--baudrate must be a positive integer")

    if args.pkt_per_file <= 0:
        parser.error("--pkt-per-file must be a positive integer")

    # ── Build session directory ───────────────────────────────────────────────
    session_dir = make_session_dir(Path(args.output), args.session)

    # ── Create logger ─────────────────────────────────────────────────────────
    logger = CsiLogger(
        port=args.port,
        baudrate=args.baudrate,
        session_dir=session_dir,
        pkt_per_file=args.pkt_per_file,
    )

    # ── Graceful shutdown on SIGTERM (service / container environments) ───────
    def _sigterm_handler(signum, frame):  # noqa: ANN001
        print(f"\n[INFO ] Received signal {signum}, shutting down …")
        logger.stop()

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # ── Run ───────────────────────────────────────────────────────────────────
    logger.run()


if __name__ == "__main__":
    main()
