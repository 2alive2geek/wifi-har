#!/usr/bin/env python3
"""
csi_export.py – CSI CSV → windowed .mat files for CNN inference / training
==========================================================================
Takes one or more labeled CSV files (from csi_record.py or csi_logger.py),
slices them into fixed-length windows, and writes one .mat file per window.

Each .mat file is a dict that can be loaded in Python (scipy), MATLAB, or
any framework that handles .mat v5 files:

    {
        'csi_amp'     : float32 (n_subcarriers, window_size)  – amplitude √(I²+Q²)
        'csi_iq'      : float32 (n_subcarriers*2, window_size) – raw I/Q interleaved
        'rssi'        : float32 (window_size,)
        'timestamps'  : float64 (window_size,)   – µs since first packet in window
        'label'       : str     – activity label (e.g. 'walking')
        'label_id'    : int     – integer class index (alphabetical order)
        'window_idx'  : int     – 0-based index within the source file
        'packet_rate' : float   – estimated packets/second for this window
    }

CNN-ready shape: csi_amp is (52, window_size) — treat it like a grayscale image
(height=subcarriers, width=time).

Usage
-----
    # All CSIs from one session → mat files
    python csi_export.py data/recordings/session_20260516_1900/ --window-packets 300

    # Fixed time window (resamples internally to keep constant shape)
    python csi_export.py data/recordings/session_20260516_1900/ --window-seconds 10

    # 50 % overlap (doubles the number of windows = more training samples)
    python csi_export.py data/recordings/session_20260516_1900/ --window-packets 300 --overlap 0.5

    # Single file
    python csi_export.py data/recordings/session_20260516_1900/walking_000.csv --window-packets 300

    # Custom output directory
    python csi_export.py data/recordings/session_20260516_1900/ --window-packets 300 --out data/mat/batch1/

    # Only keep LLTF data subcarriers (52) – default – or show all 64
    python csi_export.py ... --data-only          # 52 subcarriers (default)
    python csi_export.py ... --no-data-only       # 64 subcarriers (incl DC/guard)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import scipy.io
except ImportError:
    print("scipy not installed.  Run:  pip install scipy", file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
#  Subcarrier constants (LLTF 20 MHz)
# ---------------------------------------------------------------------------

_META_LEN     = 23
_CSI_LEN_IDX  = 22
_LABEL_IDX    = 1          # csi_record.py inserts 'label' at column 1
_TIMESTAMP_IDX = 2         # after label insertion, timestamp_us shifts to col 2
_RSSI_IDX     = 4          # rssi shifts to col 4

_LLTF_N       = 64
_LLTF_NULL    = set(range(0, 6)) | {32} | set(range(59, 64))
_LLTF_DATA    = [i for i in range(_LLTF_N) if i not in _LLTF_NULL]  # 52 subcarriers


# ---------------------------------------------------------------------------
#  CSV parsing
# ---------------------------------------------------------------------------

def load_csv(
    path: Path,
    sub_indices: List[int],
    forced_label: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Parse a CSI CSV file row by row.

    Supports two formats:
      - csi_logger.py  : [type, timestamp_us, rssi, ..., csi_len, csi...]
      - csi_record.py  : [label, type, timestamp_us, rssi, ..., csi_len, csi...]

    Returns
    -------
    amp        : float32 (n_packets, n_sub)   – amplitude √(I²+Q²)
    iq         : float32 (n_packets, n_sub*2) – raw I/Q pairs
    rssi       : float32 (n_packets,)
    timestamps : float64 (n_packets,)         – µs
    label      : str
    """
    amps, iqs, rssis, tss = [], [], [], []
    label  = forced_label or "unknown"
    # offset=0 → unlabeled (type in col 0)
    # offset=1 → labeled   (label in col 0, type in col 1)
    offset: Optional[int] = None

    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        for raw in reader:
            if not raw:
                continue

            col0 = raw[0].strip().lower()

            # ── Detect format from header row ──────────────────────────
            if offset is None:
                if col0 == "label":
                    # csi_record.py header: [label, type, ...]
                    offset = 1
                elif col0 == "type":
                    # csi_logger.py header: [type, timestamp_us, ...]
                    offset = 0
                # else: no header – detect from first data row below

            # ── Skip non-CSI rows ──────────────────────────────────────
            # Labeled rows: raw[0]=activity_name, raw[1]="CSI"
            # Unlabeled rows: raw[0]="CSI"
            if col0 in ("type", "label", "#"):
                continue   # header or comment

            if offset is None:
                # No header seen – detect from this first data row
                if len(raw) > 1 and raw[1].strip() == "CSI":
                    offset = 1   # label in col 0
                elif col0 == "csi":
                    offset = 0
                else:
                    continue     # unrecognised row

            # With offset resolved, check the type field
            type_col = offset
            if type_col >= len(raw) or raw[type_col].strip() != "CSI":
                continue

            # ── Extract fields ─────────────────────────────────────────
            # offset=0: [CSI, ts, rssi, ..., csi_len, csi...]
            # offset=1: [lbl, CSI, ts, rssi, ..., csi_len, csi...]
            try:
                if offset == 1:
                    lbl      = raw[0].strip()
                    ts       = float(raw[2])
                    rssi_val = float(raw[3])
                    csi_len  = int(raw[_CSI_LEN_IDX + 1])   # col 23
                    base     = _META_LEN + 1                  # col 24
                else:
                    lbl      = forced_label or "unknown"
                    ts       = float(raw[1])
                    rssi_val = float(raw[2])
                    csi_len  = int(raw[_CSI_LEN_IDX])        # col 22
                    base     = _META_LEN                       # col 23
            except (ValueError, IndexError):
                continue

            if forced_label is None:
                label = lbl

            n_sub = csi_len // 2

            amp_row = np.zeros(len(sub_indices), dtype=np.float32)
            iq_row  = np.zeros(len(sub_indices) * 2, dtype=np.float32)

            for di, si in enumerate(sub_indices):
                if si >= n_sub:
                    continue
                ic = base + si * 2
                qc = ic + 1
                try:
                    iv = float(raw[ic]) if ic < len(raw) else 0.0
                    qv = float(raw[qc]) if qc < len(raw) else 0.0
                except ValueError:
                    iv = qv = 0.0
                amp_row[di]        = np.sqrt(iv * iv + qv * qv)
                iq_row[di * 2]     = iv
                iq_row[di * 2 + 1] = qv

            amps.append(amp_row)
            iqs.append(iq_row)
            rssis.append(rssi_val)
            tss.append(ts)

    if not amps:
        return (
            np.zeros((0, len(sub_indices)), dtype=np.float32),
            np.zeros((0, len(sub_indices) * 2), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float64),
            label,
        )

    return (
        np.stack(amps).astype(np.float32),
        np.stack(iqs).astype(np.float32),
        np.array(rssis, dtype=np.float32),
        np.array(tss, dtype=np.float64),
        label,
    )


# ---------------------------------------------------------------------------
#  Windowing
# ---------------------------------------------------------------------------

def make_windows(
    amp: np.ndarray,        # (N, n_sub)
    iq:  np.ndarray,        # (N, n_sub*2)
    rssi: np.ndarray,       # (N,)
    timestamps: np.ndarray, # (N,)
    label: str,
    label_id: int,
    window_size: int,
    overlap: float,         # 0.0 – 0.95
    window_seconds: Optional[float],
) -> List[dict]:
    """
    Slice arrays into fixed-length windows and return a list of mat dicts.

    If window_seconds is given, window_size is computed per-file from the
    measured packet rate so each window covers the requested duration.
    """
    N = amp.shape[0]
    if N == 0:
        return []

    # Estimate packet rate from timestamps
    if N > 1:
        dt = (timestamps[-1] - timestamps[0]) / 1e6   # seconds
        packet_rate = (N - 1) / dt if dt > 0 else 50.0
    else:
        packet_rate = 50.0

    # Override window_size if time-based windowing
    ws = window_size
    if window_seconds is not None:
        ws = max(10, int(round(packet_rate * window_seconds)))

    if N < ws:
        print(f"    WARNING: only {N} packets, need {ws} for one window – skipping")
        return []

    step   = max(1, int(ws * (1.0 - overlap)))
    starts = list(range(0, N - ws + 1, step))

    windows = []
    for idx, s in enumerate(starts):
        e    = s + ws
        wts  = timestamps[s:e]
        windows.append({
            "csi_amp"     : amp[s:e].T.copy(),             # (n_sub, ws)
            "csi_iq"      : iq[s:e].T.copy(),              # (n_sub*2, ws)
            "rssi"        : rssi[s:e].copy(),               # (ws,)
            "timestamps"  : (wts - wts[0]).astype(np.float64),  # relative µs
            "label"       : label,
            "label_id"    : int(label_id),
            "window_idx"  : int(idx),
            "packet_rate" : float(packet_rate),
        })

    return windows


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export CSI CSVs to windowed .mat files for CNN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "inputs", nargs="+", metavar="CSV_OR_DIR",
        help="CSV file(s) or a directory containing CSV files",
    )
    # Window size
    wg = p.add_mutually_exclusive_group()
    wg.add_argument(
        "--window-packets", type=int, default=300, metavar="N",
        help="Window size in packets (default: 300). Gives fixed CNN input shape.",
    )
    wg.add_argument(
        "--window-seconds", type=float, default=None, metavar="SEC",
        help="Window duration in seconds. Packet count computed from measured rate.",
    )
    p.add_argument(
        "--overlap", type=float, default=0.0, metavar="FRAC",
        help="Overlap fraction between windows: 0.0=no overlap, 0.5=50%% (more samples). Default: 0.0",
    )
    p.add_argument(
        "--out", default=None, metavar="DIR",
        help="Output directory (default: <input_dir>/mat/)",
    )
    p.add_argument(
        "--data-only", action="store_true", default=True,
        help="Use only the 52 LLTF data subcarriers, skip DC and guard bands (default)",
    )
    p.add_argument(
        "--no-data-only", dest="data_only", action="store_false",
        help="Include all 64 LLTF subcarriers (including DC and guard, which are always 0)",
    )
    p.add_argument(
        "--label", default=None, metavar="NAME",
        help="Override the label for all input files (useful for unlabeled logfiles)",
    )
    p.add_argument(
        "--min-packets", type=int, default=50, metavar="N",
        help="Skip files with fewer than N packets (default: 50)",
    )
    return p.parse_args()


def _collect_csvs(inputs: List[str]) -> List[Path]:
    paths: List[Path] = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.csv")))
        elif p.suffix.lower() == ".csv" and p.exists():
            paths.append(p)
        else:
            print(f"[WARN ] Not found or not a CSV: {inp}", file=sys.stderr)
    return paths


def main() -> None:
    args = _parse_args()

    # Subcarrier indices to extract
    sub_indices = _LLTF_DATA if args.data_only else list(range(_LLTF_N))
    n_sub = len(sub_indices)
    label_override = args.label

    # Collect all input CSVs
    csvs = _collect_csvs(args.inputs)
    if not csvs:
        print("No CSV files found.", file=sys.stderr)
        sys.exit(1)

    # Determine output directory
    if args.out:
        out_dir = Path(args.out)
    else:
        parent = csvs[0].parent
        out_dir = parent / "mat"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build label → integer mapping from all unique labels
    all_labels: List[str] = []
    for csv_path in csvs:
        lb = label_override if label_override else csv_path.stem.rsplit("_", 1)[0]
        if lb not in all_labels:
            all_labels.append(lb)
    all_labels.sort()
    label_to_id = {lb: i for i, lb in enumerate(all_labels)}

    print(f"Labels detected: {all_labels}")
    print(f"Output dir     : {out_dir}")
    print(f"Subcarriers    : {n_sub} ({'data only' if args.data_only else 'all incl. null'})")
    if args.window_seconds:
        print(f"Window         : {args.window_seconds} s (packet count computed per file)")
    else:
        print(f"Window         : {args.window_packets} packets  → CNN input shape ({n_sub}, {args.window_packets})")
    print(f"Overlap        : {args.overlap * 100:.0f} %")
    print()

    total_windows = 0
    manifest_rows = []

    for csv_path in csvs:
        print(f"  {csv_path.name} … ", end="", flush=True)

        amp, iq, rssi, timestamps, label = load_csv(
            csv_path, sub_indices, forced_label=label_override,
        )

        if len(amp) < args.min_packets:
            print(f"only {len(amp)} packets – skipped (< --min-packets {args.min_packets})")
            continue

        label_id = label_to_id.get(label, 0)
        windows  = make_windows(
            amp, iq, rssi, timestamps,
            label      = label,
            label_id   = label_id,
            window_size = args.window_packets,
            overlap     = args.overlap,
            window_seconds = args.window_seconds,
        )

        print(f"{len(amp)} packets → {len(windows)} windows")

        for w in windows:
            fname = f"{label}_{total_windows:05d}.mat"
            fpath = out_dir / fname
            scipy.io.savemat(str(fpath), w)
            manifest_rows.append({
                "file"       : fname,
                "label"      : label,
                "label_id"   : label_id,
                "window_idx" : w["window_idx"],
                "source_csv" : csv_path.name,
                "n_sub"      : n_sub,
                "window_size": w["csi_amp"].shape[1],
                "packet_rate": f"{w['packet_rate']:.1f}",
            })
            total_windows += 1

    # Write manifest CSV
    manifest_path = out_dir / "manifest.csv"
    if manifest_rows:
        with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

    print(f"\nDone.  {total_windows} .mat files written to {out_dir}")
    print(f"Manifest: {manifest_path}")
    print()
    print("Load in Python:")
    print("  import scipy.io, numpy as np")
    print("  d = scipy.io.loadmat('path/to/walking_00000.mat')")
    print("  X = d['csi_amp']   # shape: (n_sub, window_size)")
    print("  y = int(d['label_id'])")
    print()
    print("Load all into arrays for CNN:")
    print("  import scipy.io, numpy as np, glob")
    print("  files = sorted(glob.glob('data/mat/session_X/*.mat'))")
    print("  X = np.stack([scipy.io.loadmat(f)['csi_amp'] for f in files])  # (N, n_sub, win)")
    print("  y = np.array([int(scipy.io.loadmat(f)['label_id']) for f in files])")
    print("  # For PyTorch / TF add a channel dim: X = X[:, np.newaxis, :, :]  # (N,1,n_sub,win)")

    # Per-label summary
    print()
    label_counts: Dict[str, int] = {}
    for r in manifest_rows:
        label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1
    print("Per-label window counts:")
    for lb in sorted(label_counts):
        print(f"  {lb:<16} {label_counts[lb]:>5} windows  (label_id={label_to_id[lb]})")


if __name__ == "__main__":
    main()
