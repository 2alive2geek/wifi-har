#!/usr/bin/env python3
"""
csi_plot.py – WiFi CSI Amplitude Heatmap
==========================================
Reads one or more CSI CSV files produced by csi_logger.py and saves a
subcarrier-vs-time amplitude heatmap as a PNG image.

What the heatmap tells you
--------------------------
  • Bright / warm colours  →  high amplitude (strong signal on that subcarrier)
  • Dark colours           →  low / null subcarrier or signal fade
  • Vertical bands         →  all subcarriers reacting the same way (movement
                              events, body blocking the path)
  • Horizontal dark lines  →  permanently null subcarriers (DC, guard bands)
  • Temporal variation     →  the environment or people are changing
  • Flat / no variation    →  static environment; good baseline reference

Usage
-----
    python csi_plot.py data/raw/session_20260516_1838/csi_0001.csv
    python csi_plot.py session/csi_0001.csv --data-only --cmap viridis
    python csi_plot.py session/csi_0001.csv --max-packets 500 -o preview.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.ticker import AutoMinorLocator
except ImportError:
    print("matplotlib is not installed.  Run:  pip install matplotlib", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

_META_LEN = 23          # number of metadata columns before the I/Q values
_CSI_LEN_IDX = 22       # 0-based index of the csi_len column
_LLTF_SUBCARRIERS = 64  # LLTF 20 MHz → 64 complex subcarriers (128 bytes)

# Null subcarrier indices for LLTF 20 MHz (DC + guard bands).
# Derived from the 802.11 spec: the ESP32 CSI buffer starts at subcarrier -32.
#   Indices 0–5   → subcarriers −32…−27  (left guard)
#   Index  32     → subcarrier  0         (DC)
#   Indices 59–63 → subcarriers +27…+31   (right guard)
_LLTF_NULL_IDX = list(range(0, 6)) + [32] + list(range(59, 64))
_LLTF_DATA_IDX = [i for i in range(_LLTF_SUBCARRIERS) if i not in _LLTF_NULL_IDX]


# ---------------------------------------------------------------------------
#  Data loading
# ---------------------------------------------------------------------------

def load_csv(
    csv_path: Path,
    max_packets: Optional[int],
    max_subcarriers: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Read a CSI CSV file and return:
        amplitudes  – float32 array (n_packets × n_subcarriers)
        timestamps  – float64 array (n_packets,)  seconds since first packet
        rssi        – float32 array (n_packets,)
        csi_lens    – int array    (n_packets,)   raw csi_len per row

    Handles mixed-length rows (e.g. csi_len=128 and csi_len=256 in the same
    file) by zero-padding shorter rows to the width of the widest row.
    I/Q values are read positionally (column index), not by name, so the
    mismatch between the header width and wider data rows is not an issue.
    """
    # ── Pass 1: collect all valid CSI rows as raw string lists ───────────────
    raw_rows: List[List[str]] = []
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # skip header
        for row in reader:
            if not row:
                continue
            if row[0] != "CSI":
                continue
            raw_rows.append(row)
            if max_packets and len(raw_rows) >= max_packets:
                break

    if not raw_rows:
        raise ValueError(f"No CSI rows found in {csv_path}")

    # ── Determine the widest row and derive subcarrier count ─────────────────
    max_cols = max(len(r) for r in raw_rows)
    # Each subcarrier contributes 2 columns (I + Q); first _META_LEN are metadata
    n_sub_available = (max_cols - _META_LEN) // 2
    if max_subcarriers:
        n_sub_available = min(n_sub_available, max_subcarriers)
    n_sub = max(n_sub_available, 1)

    n_pkt = len(raw_rows)

    # ── Pass 2: build arrays ──────────────────────────────────────────────────
    amp      = np.zeros((n_pkt, n_sub), dtype=np.float32)
    ts_us    = np.zeros(n_pkt, dtype=np.float64)
    rssi     = np.zeros(n_pkt, dtype=np.float32)
    csi_lens = np.zeros(n_pkt, dtype=np.int32)

    for p, row in enumerate(raw_rows):
        try:
            ts_us[p]    = float(row[1])   # timestamp_us
        except (IndexError, ValueError):
            pass
        try:
            rssi[p]     = float(row[2])   # rssi
        except (IndexError, ValueError):
            pass
        try:
            csi_lens[p] = int(row[_CSI_LEN_IDX])   # csi_len
        except (IndexError, ValueError):
            pass

        # I/Q values start at column _META_LEN; they alternate I, Q, I, Q …
        for s in range(n_sub):
            i_col = _META_LEN + s * 2
            q_col = _META_LEN + s * 2 + 1
            try:
                iv = float(row[i_col]) if i_col < len(row) else 0.0
            except ValueError:
                iv = 0.0
            try:
                qv = float(row[q_col]) if q_col < len(row) else 0.0
            except ValueError:
                qv = 0.0
            amp[p, s] = np.sqrt(iv * iv + qv * qv)

    ts = (ts_us - ts_us[0]) / 1e6   # relative seconds
    return amp, ts, rssi, csi_lens


# ---------------------------------------------------------------------------
#  Quality report
# ---------------------------------------------------------------------------

def quality_report(amp: np.ndarray, rssi: np.ndarray, csi_lens: np.ndarray) -> None:
    """Print a short data-quality summary to the console."""
    n_pkt, n_sub = amp.shape
    nonzero_frac = np.count_nonzero(amp) / amp.size
    mean_amp = amp.mean()
    std_amp  = amp.std()
    dynamic_range = amp.max() - amp.min()

    lens, counts = np.unique(csi_lens, return_counts=True)

    print("\n── CSI Quality Report ──────────────────────────────────")
    print(f"  Packets         : {n_pkt:,}")
    print(f"  Subcarriers     : {n_sub}")
    print(f"  Non-zero cells  : {nonzero_frac * 100:.1f} %")
    print(f"  Amplitude mean  : {mean_amp:.2f}  std: {std_amp:.2f}  "
          f"max: {amp.max():.2f}")
    print(f"  Dynamic range   : {dynamic_range:.2f}  "
          f"(higher → more variation)")
    print(f"  RSSI  mean/min  : {rssi.mean():.1f} / {rssi.min():.1f} dBm")
    print(f"  csi_len counts  : { {int(k): int(v) for k, v in zip(lens, counts)} }")

    # Guidance
    print("\n── Interpretation hints ────────────────────────────────")
    if nonzero_frac < 0.5:
        print("  ⚠  >50 % of subcarriers are zero – confirm the router is on "
              "the same channel as CSI_WIFI_CHANNEL in csi_config.h")
    if rssi.mean() < -80:
        print("  ⚠  Average RSSI < −80 dBm – move the ESP32 closer to the AP")
    if dynamic_range < 5:
        print("  ℹ  Low dynamic range – environment is very static (good baseline)")
    elif dynamic_range > 40:
        print("  ℹ  High dynamic range – significant activity detected")
    else:
        print("  ✓  Amplitude variation looks typical for an active environment")
    print("─" * 55 + "\n")


# ---------------------------------------------------------------------------
#  Plotting
# ---------------------------------------------------------------------------

def plot_heatmap(
    amp: np.ndarray,
    ts: np.ndarray,
    rssi: np.ndarray,
    out_path: Path,
    title: str,
    cmap: str,
    data_only: bool,
    clip_pct: float,
) -> None:
    """Render and save the heatmap PNG."""

    n_pkt, n_sub = amp.shape

    # Optionally select only data subcarriers (skip nulls / guard bands)
    if data_only and n_sub <= _LLTF_SUBCARRIERS:
        sub_indices = [i for i in _LLTF_DATA_IDX if i < n_sub]
        plot_data = amp[:, sub_indices].T          # (n_data_sub × n_pkt)
        y_labels  = [str(i) for i in sub_indices]
        y_title   = "Data subcarrier index (nulls removed)"
    else:
        plot_data = amp.T                          # (n_sub × n_pkt)
        y_labels  = None
        y_title   = "Subcarrier index"

    n_y, n_x = plot_data.shape

    # Colour clipping for better contrast (ignore extreme outliers)
    vmax = float(np.percentile(plot_data[plot_data > 0], clip_pct)) if np.any(plot_data > 0) else 1.0
    vmin = 0.0

    # ── Figure layout ────────────────────────────────────────────────────────
    fig_w = max(14, min(n_x // 20, 40))
    fig_h = 9
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#1a1a2e")

    gs = gridspec.GridSpec(
        3, 1,
        figure=fig,
        height_ratios=[5, 1.2, 0.08],
        hspace=0.05,
    )
    ax_heat = fig.add_subplot(gs[0])
    ax_rssi = fig.add_subplot(gs[1], sharex=ax_heat)
    ax_cbar = fig.add_subplot(gs[2])

    for ax in (ax_heat, ax_rssi):
        ax.set_facecolor("#0d0d1a")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444466")

    # ── Heatmap ──────────────────────────────────────────────────────────────
    im = ax_heat.imshow(
        plot_data,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        extent=[0, n_x, 0, n_y],
    )

    ax_heat.set_ylabel(y_title, color="white", fontsize=11)
    ax_heat.set_title(title, color="white", fontsize=13, fontweight="bold", pad=10)
    ax_heat.tick_params(colors="white", which="both")
    ax_heat.yaxis.set_minor_locator(AutoMinorLocator())
    plt.setp(ax_heat.get_xticklabels(), visible=False)

    # Y-axis: show subcarrier numbers
    if y_labels and len(y_labels) <= 60:
        ax_heat.set_yticks(np.arange(len(y_labels)) + 0.5)
        ax_heat.set_yticklabels(y_labels, fontsize=7, color="white")

    # ── X-axis: time ticks shared with RSSI subplot ───────────────────────────
    n_ticks = min(10, n_x)
    tick_idxs = np.linspace(0, n_x - 1, n_ticks, dtype=int)
    ax_rssi.set_xticks(tick_idxs)
    if ts is not None and len(ts) == n_x:
        ax_rssi.set_xticklabels(
            [f"{ts[i]:.1f}s" for i in tick_idxs],
            color="white", fontsize=9,
        )
    else:
        ax_rssi.set_xticklabels(
            [str(i) for i in tick_idxs],
            color="white", fontsize=9,
        )
    ax_rssi.set_xlabel("Time →  (packet index  /  elapsed seconds)", color="white", fontsize=10)

    # ── RSSI subplot ──────────────────────────────────────────────────────────
    x_rssi = np.arange(len(rssi))
    ax_rssi.plot(x_rssi, rssi, color="#4fc3f7", linewidth=0.9, label="RSSI")
    ax_rssi.axhline(
        np.median(rssi), color="#ffb300", linestyle="--",
        linewidth=1, label=f"median {np.median(rssi):.0f} dBm",
    )
    ax_rssi.set_ylabel("RSSI\n(dBm)", color="white", fontsize=9)
    ax_rssi.tick_params(colors="white", which="both")
    ax_rssi.grid(True, alpha=0.15, color="white")
    ax_rssi.legend(fontsize=8, loc="upper right",
                   facecolor="#1a1a2e", labelcolor="white", framealpha=0.7)
    ax_rssi.set_xlim(0, n_x - 1)

    # ── Colour bar ────────────────────────────────────────────────────────────
    cb = fig.colorbar(im, cax=ax_cbar, orientation="horizontal")
    cb.set_label(
        f"CSI Amplitude   √(I² + Q²)   "
        f"[colour clipped at {clip_pct:.0f}th percentile = {vmax:.1f}]",
        color="white", fontsize=9,
    )
    cb.ax.tick_params(colors="white")

    # ── Annotation: null-subcarrier guide for LLTF data ───────────────────────
    if not data_only and n_sub <= _LLTF_SUBCARRIERS:
        for ni in _LLTF_NULL_IDX:
            if ni < n_y:
                ax_heat.axhline(ni + 0.5, color="cyan", linewidth=0.4,
                                alpha=0.5, linestyle=":")
        ax_heat.text(
            0.01, 0.98,
            "Cyan lines = null subcarriers (DC / guard)",
            transform=ax_heat.transAxes, color="cyan",
            fontsize=7, va="top", alpha=0.8,
        )

    # Stats annotation on heatmap
    stats_text = (
        f"Packets: {n_x:,}   Subcarriers: {n_y}\n"
        f"Amp mean: {amp.mean():.1f}   std: {amp.std():.1f}   max: {amp.max():.1f}\n"
        f"RSSI: {rssi.mean():.1f} dBm (avg)"
    )
    ax_heat.text(
        0.99, 0.02, stats_text,
        transform=ax_heat.transAxes, color="white",
        fontsize=8, va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#00000088", edgecolor="none"),
    )

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved → {out_path}")


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="csi_plot",
        description="ESP32 CSI – amplitude heatmap (subcarriers × time)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "csv_files",
        nargs="+",
        metavar="CSV",
        help="One or more CSI CSV files to plot",
    )
    p.add_argument(
        "-o", "--output",
        default=None,
        metavar="PNG",
        help="Output PNG path.  Defaults to <csv_name>.png next to the CSV. "
             "Ignored when multiple input files are given.",
    )
    p.add_argument(
        "--max-packets",
        type=int,
        default=None,
        metavar="N",
        help="Plot only the first N packets (useful for large files)",
    )
    p.add_argument(
        "--max-subcarriers",
        type=int,
        default=None,
        metavar="N",
        help="Cap the number of subcarriers shown (default: all available)",
    )
    p.add_argument(
        "--data-only",
        action="store_true",
        help="Show only the 52 LLTF data subcarriers – hide null / guard bands",
    )
    p.add_argument(
        "--cmap",
        default="inferno",
        metavar="NAME",
        help="Matplotlib colourmap.  Try: inferno, viridis, plasma, hot, jet",
    )
    p.add_argument(
        "--clip-pct",
        type=float,
        default=99.0,
        metavar="PCT",
        help="Percentile used for colour-scale clipping (0–100).  "
             "Lower values increase contrast by clipping bright outliers.",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()

    for csv_str in args.csv_files:
        csv_path = Path(csv_str)
        if not csv_path.exists():
            print(f"[ERROR] File not found: {csv_path}", file=sys.stderr)
            continue

        # Determine output path
        if args.output and len(args.csv_files) == 1:
            out_path = Path(args.output)
        else:
            out_path = csv_path.with_suffix(".png")

        print(f"\nLoading {csv_path} …")
        try:
            amp, ts, rssi, csi_lens = load_csv(
                csv_path,
                max_packets=args.max_packets,
                max_subcarriers=args.max_subcarriers,
            )
        except Exception as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            continue

        quality_report(amp, rssi, csi_lens)

        title = f"CSI Amplitude Heatmap  –  {csv_path.name}"
        plot_heatmap(
            amp, ts, rssi,
            out_path=out_path,
            title=title,
            cmap=args.cmap,
            data_only=args.data_only,
            clip_pct=args.clip_pct,
        )


if __name__ == "__main__":
    main()
