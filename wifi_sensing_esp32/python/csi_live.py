#!/usr/bin/env python3
"""
csi_live.py – ESP32 WiFi CSI Live Amplitude Heatmap
=====================================================
Reads CSI frames directly from the serial port in a background thread and
renders a scrolling subcarrier-vs-time heatmap in real time.

The window always shows the last --window packets.  Colour intensity encodes
CSI amplitude  √(I² + Q²).  A second subplot shows live RSSI.

Usage
-----
    python csi_live.py -p COM3
    python csi_live.py -p COM3 --data-only          # hide DC + guard subcarriers
    python csi_live.py -p COM3 --window 400 --cmap viridis
    python csi_live.py -p COM3 --save data/raw/live/csi_0001.csv
    python csi_live.py --list-ports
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

import numpy as np

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("pyserial not installed.  Run:  pip install pyserial", file=sys.stderr)
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import AutoMinorLocator
except ImportError:
    print("matplotlib not installed.  Run:  pip install matplotlib", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
#  Protocol / subcarrier constants
# ---------------------------------------------------------------------------

_META_LEN    = 23    # CSV columns before the I/Q values
_CSI_LEN_IDX = 22    # 0-based index of csi_len column in each row

# LLTF 20 MHz subcarrier layout (64 total in the ESP32 buffer):
#   indices 0-5   → guard (null)
#   index   32    → DC   (null)
#   indices 59-63 → guard (null)
_LLTF_N      = 64
_LLTF_NULL   = set(range(0, 6)) | {32} | set(range(59, 64))
_LLTF_DATA   = [i for i in range(_LLTF_N) if i not in _LLTF_NULL]  # 52 subcarriers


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
    """Reproduce the column schema from csi_logger.py."""
    meta = [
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


def parse_line(line: str, max_sub: int) -> Optional[tuple]:
    """
    Parse one firmware CSV line.
    Returns (amp: np.ndarray, rssi: float, raw_parts: list) or None.
    amp has length min(csi_bytes // 2, max_sub).
    """
    parts = line.split(",")
    if len(parts) < _META_LEN + 2 or parts[0] != "CSI":
        return None
    try:
        rssi    = float(parts[2])
        csi_len = int(parts[_CSI_LEN_IDX])
    except (ValueError, IndexError):
        return None

    n = min(csi_len // 2, max_sub)
    amp = np.zeros(n, dtype=np.float32)
    base = _META_LEN
    for s in range(n):
        ic, qc = base + s * 2, base + s * 2 + 1
        try:
            iv = float(parts[ic]) if ic < len(parts) else 0.0
            qv = float(parts[qc]) if qc < len(parts) else 0.0
        except ValueError:
            iv = qv = 0.0
        amp[s] = np.sqrt(iv * iv + qv * qv)

    return amp, rssi, parts


# ---------------------------------------------------------------------------
#  Live plotter
# ---------------------------------------------------------------------------

class CsiLivePlotter:
    """
    Reads CSI from a serial port and renders a live scrolling heatmap.

    Threading model
    ---------------
    Serial reader  →  queue.Queue  →  FuncAnimation callback (main thread)
    All matplotlib calls stay on the main thread; only numpy arrays cross
    the thread boundary through the queue.
    """

    def __init__(
        self,
        port: str,
        baudrate: int,
        window: int,
        max_sub: int,
        data_only: bool,
        cmap: str,
        save_path: Optional[str],
    ) -> None:
        self.port      = port
        self.baudrate  = baudrate
        self.window    = window
        self.max_sub   = max_sub
        self.data_only = data_only
        self.cmap      = cmap
        self.save_path = save_path

        # Subcarrier indices that will be rendered
        if data_only:
            self.disp_idx: List[int] = [i for i in _LLTF_DATA if i < max_sub]
        else:
            self.disp_idx = list(range(max_sub))
        self.n_disp = len(self.disp_idx)

        # Rolling display buffers — written only from the main thread
        self._amp_buf  = np.zeros((window, self.n_disp), dtype=np.float32)
        self._rssi_buf = np.full(window, np.nan, dtype=np.float32)

        # Cross-thread communication
        self._queue: queue.Queue = queue.Queue(maxsize=2000)

        # Runtime state
        self._running    = False
        self._ser: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None

        # Stats (written from main thread, read for display only)
        self.total_pkt  = 0
        self.drop_count = 0
        self._rate      = 0.0
        self._rate_t    = time.monotonic()
        self._rate_n    = 0

        # CSV saving (opened once, written from main thread animation callback)
        self._csv_fh  = None
        self._csv_wr  = None
        self._csv_hdr = False   # True after header row is written

        # Matplotlib handles (set in _build_figure)
        self._fig    = None
        self._im     = None
        self._title  = None
        self._r_line = None
        self._r_med  = None
        self._cb     = None
        self._anim   = None

        # Throttle expensive renders
        self._cb_update_counter = 0   # colorbar refreshed every N animation ticks
        self._last_vmax = 50.0

    # ------------------------------------------------------------------
    #  Serial reader — runs in daemon thread
    # ------------------------------------------------------------------

    def _reader_thread(self) -> None:
        while self._running:
            try:
                raw = self._ser.readline()
                if not raw:
                    continue

                line = raw.decode("ascii", errors="replace").strip()

                if line.startswith("#"):
                    # Firmware status/comment — print without breaking the display
                    print(f"\r[ESP32] {line:<78}", end="", flush=True)
                    continue

                result = parse_line(line, self.max_sub)
                if result is None:
                    continue

                try:
                    self._queue.put_nowait(result)
                except queue.Full:
                    self.drop_count += 1

            except serial.SerialException as exc:
                if self._running:
                    print(f"\n[WARN ] Serial error: {exc} – retrying in 2 s")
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
    #  Figure construction — called once from main thread
    # ------------------------------------------------------------------

    def _build_figure(self) -> None:
        plt.style.use("dark_background")
        self._fig = plt.figure(
            figsize=(15, 8),
            facecolor="#0d0d1a",
            num="ESP32 CSI Live",
        )
        self._fig.canvas.mpl_connect("close_event", lambda _: self._stop())

        gs = GridSpec(
            3, 1, figure=self._fig,
            height_ratios=[5, 1.6, 0.08],
            hspace=0.06,
        )
        ax_h = self._fig.add_subplot(gs[0])   # heatmap
        ax_r = self._fig.add_subplot(gs[1])   # RSSI
        ax_c = self._fig.add_subplot(gs[2])   # colorbar

        self._ax_h = ax_h
        self._ax_r = ax_r

        for ax in (ax_h, ax_r):
            ax.set_facecolor("#0d0d1a")
            for sp in ax.spines.values():
                sp.set_edgecolor("#334455")

        # ── Heatmap ──────────────────────────────────────────────────────
        init = np.zeros((self.n_disp, self.window), dtype=np.float32)
        self._im = ax_h.imshow(
            init,
            aspect="auto",
            origin="lower",
            cmap=self.cmap,
            vmin=0, vmax=50,
            interpolation="nearest",
            extent=[0, self.window, 0, self.n_disp],
        )
        ax_h.set_xlim(0, self.window)
        ax_h.set_ylim(0, self.n_disp)
        ax_h.set_ylabel("Subcarrier index", color="white", fontsize=11)
        ax_h.tick_params(colors="white", labelbottom=False)
        ax_h.yaxis.set_minor_locator(AutoMinorLocator())

        # Y-axis: label actual subcarrier numbers
        step = max(1, self.n_disp // 12)
        tick_pos = list(range(0, self.n_disp, step))
        ax_h.set_yticks([p + 0.5 for p in tick_pos])
        ax_h.set_yticklabels(
            [str(self.disp_idx[p]) for p in tick_pos],
            fontsize=8, color="white",
        )

        # Cyan dashed lines at null subcarrier positions (only in full mode)
        if not self.data_only:
            for ni in _LLTF_NULL:
                # disp_idx maps display row → subcarrier index; find display row for ni
                try:
                    di = self.disp_idx.index(ni)
                    ax_h.axhline(di, color="cyan", linewidth=0.5, alpha=0.4, linestyle="--")
                except ValueError:
                    pass
            ax_h.text(
                0.01, 0.99,
                "── null subcarriers (DC / guard bands)",
                transform=ax_h.transAxes,
                color="cyan", fontsize=7, va="top", alpha=0.7,
            )

        self._title = ax_h.set_title(
            f"CSI Live  |  {self.port}  |  waiting for data…",
            color="white", fontsize=12, fontweight="bold", pad=8,
        )

        # ── Colorbar ─────────────────────────────────────────────────────
        self._cb = self._fig.colorbar(self._im, cax=ax_c, orientation="horizontal")
        self._cb.set_label("Amplitude  √(I²+Q²)  [auto-scaled]",
                           color="white", fontsize=9)
        self._cb.ax.tick_params(colors="white", labelsize=8)

        # ── RSSI subplot ──────────────────────────────────────────────────
        x = np.arange(self.window)
        self._r_line, = ax_r.plot(
            x, self._rssi_buf, color="#4fc3f7", linewidth=0.9, label="RSSI",
        )
        self._r_med = ax_r.axhline(
            -60, color="#ffb300", linestyle="--", linewidth=1,
            label="median −60 dBm",
        )
        ax_r.set_xlim(0, self.window - 1)
        ax_r.set_ylim(-105, -15)
        ax_r.set_ylabel("RSSI\n(dBm)", color="white", fontsize=9)
        ax_r.set_xlabel(
            "← older packets" + " " * 40 + "newer →",
            color="#778899", fontsize=9,
        )
        ax_r.tick_params(colors="white")
        ax_r.grid(True, alpha=0.12, color="white")
        self._r_legend = ax_r.legend(
            fontsize=8, facecolor="#1a1a2e", labelcolor="white",
            framealpha=0.7, loc="upper right",
        )

        plt.tight_layout(pad=0.5)

    # ------------------------------------------------------------------
    #  Animation update — called every 50 ms on the main thread
    # ------------------------------------------------------------------

    def _update(self, _frame_num) -> None:
        # ── Drain queue into a local list (one roll, not N rolls) ─────
        batch: list = []
        while True:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break

        n = len(batch)
        if n == 0:
            return   # nothing changed — skip redraw

        # Build new rows first (avoids calling np.roll N times)
        new_amp  = np.zeros((n, self.n_disp), dtype=np.float32)
        new_rssi = np.empty(n, dtype=np.float32)
        disp_arr = np.array(self.disp_idx, dtype=np.intp)

        for k, (amp, rssi_val, raw_parts) in enumerate(batch):
            for di, si in enumerate(disp_arr):
                if si < len(amp):
                    new_amp[k, di] = amp[si]
            new_rssi[k] = rssi_val

            self.total_pkt += 1

            # ── CSV saving ────────────────────────────────────────────
            if self._csv_wr is not None:
                if not self._csv_hdr:
                    try:
                        csi_len = int(raw_parts[_CSI_LEN_IDX])
                    except (IndexError, ValueError):
                        csi_len = 0
                    self._csv_wr.writerow(_build_csv_header(csi_len))
                    self._csv_hdr = True
                self._csv_wr.writerow(raw_parts)

        if self.total_pkt % 200 == 0 and self._csv_fh is not None:
            self._csv_fh.flush()

        # Single in-place shift — avoids N allocations
        shift = min(n, self.window)
        self._amp_buf[:-shift]  = self._amp_buf[shift:]
        self._amp_buf[-shift:]  = new_amp[-shift:]
        self._rssi_buf[:-shift] = self._rssi_buf[shift:]
        self._rssi_buf[-shift:] = new_rssi[-shift:]

        # ── Update heatmap ────────────────────────────────────────────
        data = self._amp_buf.T        # shape: (n_disp, window)
        valid = data[data > 0]
        vmax = max(float(np.percentile(valid, 99)) if len(valid) else 50.0, 1.0)
        self._im.set_data(data)

        # Only update clim + colorbar when scale changes noticeably (saves ~30% render time)
        self._cb_update_counter += 1
        if abs(vmax - self._last_vmax) > self._last_vmax * 0.10 or self._cb_update_counter >= 10:
            self._im.set_clim(0, vmax)
            self._cb.update_normal(self._im)
            self._last_vmax = vmax
            self._cb_update_counter = 0

        # ── Update RSSI line ──────────────────────────────────────────
        self._r_line.set_ydata(self._rssi_buf)
        valid_r = self._rssi_buf[~np.isnan(self._rssi_buf)]
        if len(valid_r):
            med = float(np.median(valid_r))
            self._r_med.set_ydata([med, med])
            # Update label text in-place instead of recreating the legend
            self._r_med.set_label(f"median {med:.0f} dBm")
            for txt, hdl in zip(
                self._r_legend.get_texts(),
                self._r_legend.legend_handles,
            ):
                if hdl is self._r_med:
                    txt.set_text(f"median {med:.0f} dBm")
                    break

        # ── Packet rate ───────────────────────────────────────────────
        now = time.monotonic()
        dt  = now - self._rate_t
        if dt >= 1.0:
            self._rate   = (self.total_pkt - self._rate_n) / dt
            self._rate_t = now
            self._rate_n = self.total_pkt

        # ── Title bar ─────────────────────────────────────────────────
        self._title.set_text(
            f"CSI Live  |  {self.port}  |  "
            f"{self.total_pkt:,} pkts  |  "
            f"{self._rate:.1f} pkt/s  |  "
            f"{self.n_disp} subcarriers  |  "
            f"drop={self.drop_count}"
        )

        self._fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------

    def _stop(self) -> None:
        self._running = False

    def run(self) -> None:
        print(f"Opening {self.port} @ {self.baudrate} baud…")
        try:
            self._ser = serial.Serial(self.port, self.baudrate, timeout=1.0)
        except serial.SerialException as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            sys.exit(1)

        # Open CSV if saving requested
        if self.save_path:
            p = Path(self.save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._csv_fh = open(p, "w", newline="", encoding="utf-8")
            self._csv_wr = csv.writer(self._csv_fh)
            print(f"Saving to {p}")

        self._build_figure()

        self._running = True
        self._thread = threading.Thread(
            target=self._reader_thread, daemon=True, name="csi-serial",
        )
        self._thread.start()

        print(
            f"Live view started.\n"
            f"  Displaying : {'data subcarriers only' if self.data_only else 'all subcarriers'} "
            f"({self.n_disp})\n"
            f"  Window     : {self.window} packets\n"
            f"  Colourmap  : {self.cmap}\n"
            "Close the window or press Ctrl+C to stop.\n"
        )

        self._anim = animation.FuncAnimation(
            self._fig,
            self._update,
            interval=100,          # ms — 10 fps is plenty; keeps GUI responsive
            cache_frame_data=False,
        )

        try:
            plt.show(block=True)
        except KeyboardInterrupt:
            pass
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        self._running = False
        if self._ser and self._ser.is_open:
            self._ser.close()
        if self._csv_fh:
            self._csv_fh.flush()
            self._csv_fh.close()
        print(
            f"\nStopped.  Packets: {self.total_pkt:,}  |  Dropped: {self.drop_count}"
        )


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="csi_live",
        description="ESP32 CSI – live scrolling amplitude heatmap",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-p", "--port", metavar="PORT",
                   help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    p.add_argument("-b", "--baudrate", type=int, default=921600, metavar="BPS",
                   help="Serial baud rate")
    p.add_argument("--window", type=int, default=200, metavar="N",
                   help="Number of packets shown in the rolling window")
    p.add_argument("--max-subcarriers", type=int, default=64, metavar="N",
                   help="Maximum subcarrier count to display. "
                        "64 = LLTF only; 128 = LLTF + HT-LTF")
    p.add_argument("--data-only", action="store_true",
                   help="Show only the 52 data subcarriers (hide null/guard bands)")
    p.add_argument("--cmap", default="inferno", metavar="NAME",
                   help="Matplotlib colourmap (inferno, viridis, plasma, hot, jet…)")
    p.add_argument("--save", default=None, metavar="CSV",
                   help="Also write captured frames to this CSV file")
    p.add_argument("--list-ports", action="store_true",
                   help="Print available serial ports and exit")
    return p


def main() -> None:
    args = _build_parser().parse_args()

    if args.list_ports:
        list_ports()
        return

    if args.port is None:
        _build_parser().error("--port is required (or use --list-ports)")

    if args.window <= 0:
        _build_parser().error("--window must be > 0")

    if args.max_subcarriers <= 0:
        _build_parser().error("--max-subcarriers must be > 0")

    CsiLivePlotter(
        port=args.port,
        baudrate=args.baudrate,
        window=args.window,
        max_sub=args.max_subcarriers,
        data_only=args.data_only,
        cmap=args.cmap,
        save_path=args.save,
    ).run()


if __name__ == "__main__":
    main()
