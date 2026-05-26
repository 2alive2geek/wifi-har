"""
esp32_loader.py – Load ESP32-collected CSI recordings (.mat files).

Each recording is stored as a .mat file with at least:
  csi_amp  : (52, 300)  float32  – amplitude per subcarrier × packet
  label    : str        – activity name

Directory layout expected:
  <root>/
    session_<activity>/
      mat/
        <name>_NNNNN.mat
        ...
    session_2_<activity>/   (merged into <activity>)
      mat/
        ...

Classes (sorted alphabetically): box, circle, run, still, walking
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

# Session-folder → canonical activity label
_SESSION_MAP: Dict[str, str] = {
    "walk":   "walk",
    "box":       "box",
    "circle":    "circle",
    "still":     "still",
}

# Sorted class list (alphabetical → deterministic index)
CLASSES: List[str] = sorted(set(_SESSION_MAP.values()))   # box circle still walk
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {i: c for c, i in CLASS_TO_IDX.items()}
N_CLASSES: int = len(CLASSES)

# Expected CSI shape from mat files
N_SUBCARRIERS: int = 52
N_PACKETS: int     = 300


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def load_esp32_dataset(
    root: str | Path,
    window: int = 100,
    stride: int = 25,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load all ESP32 .mat recordings, apply sliding-window segmentation, and
    optionally apply per-dataset global z-score normalisation.

    Parameters
    ----------
    root      : path that contains session_* subdirectories
    window    : number of time-steps per window
    stride    : step between consecutive windows
    normalize : if True apply z-score across all windows

    Returns
    -------
    X : float32 ndarray, shape (N, 1, 52, window)
    y : int64   ndarray, shape (N,)
    """
    root = Path(root)
    segments: List[np.ndarray] = []
    labels: List[int] = []

    for sess_name, activity in _SESSION_MAP.items():
        mat_dir = root / sess_name / "mat"
        if not mat_dir.exists():
            continue
        mat_files = sorted(mat_dir.glob("*.mat"))
        if not mat_files:
            continue

        label_idx = CLASS_TO_IDX[activity]

        for fpath in mat_files:
            amp = _read_mat_amp(fpath)
            if amp is None:
                continue
            windows = _sliding_window(amp, window, stride)   # (W, 52, window)
            for w in windows:
                segments.append(w)
                labels.append(label_idx)

    if not segments:
        raise RuntimeError(f"No .mat files found under {root}")

    X = np.stack(segments, axis=0)[:, np.newaxis, :, :]  # (N, 1, 52, W)
    y = np.array(labels, dtype=np.int64)

    if normalize:
        mean = X.mean()
        std  = X.std() + 1e-8
        X    = (X - mean) / std

    return X.astype(np.float32), y


def load_single_mat(
    path: str | Path,
    window: int = 100,
    stride: int = 25,
    mean: Optional[float] = None,
    std: Optional[float] = None,
) -> Tuple[np.ndarray, Optional[int]]:
    """
    Load a single .mat file and return windowed tensors + label index (or None).

    Useful for live inference on a freshly-recorded file.

    Returns
    -------
    X     : float32 (W, 1, 52, window) — windowed amplitude
    label : int or None
    """
    path = Path(path)
    amp  = _read_mat_amp(path)
    if amp is None:
        raise ValueError(f"Could not read csi_amp from {path}")

    windows = _sliding_window(amp, window, stride)   # (W, 52, window)
    X = windows[:, np.newaxis, :, :]                 # (W, 1, 52, window)

    if mean is not None and std is not None:
        X = (X - mean) / (std + 1e-8)

    # Try to read label
    label: Optional[int] = None
    try:
        mat = sio.loadmat(str(path))
        raw_lbl = mat.get("label", None)
        if raw_lbl is not None:
            lbl_str = str(raw_lbl.flat[0]).strip().lower()
            label = CLASS_TO_IDX.get(lbl_str, None)
    except Exception:
        pass

    return X.astype(np.float32), label


def load_csv_amp(path: str | Path, n_sub: int = N_SUBCARRIERS) -> np.ndarray:
    """
    Parse a raw CSV written by csi_logger.py / csi_live.py.

    Columns layout:
      0-22  : metadata  (type, timestamp_us, …, csi_len)
      23+   : alternating I/Q values (csi_i_0, csi_q_0, csi_i_1, …)

    The 64 raw subcarriers contain null/guard carriers; _LLTF_DATA gives
    the 52 usable indices.

    Returns float32 ndarray of shape (52, T) where T = number of valid rows.
    """
    import csv as _csv

    _META_LEN  = 23
    _LLTF_NULL = set(range(0, 6)) | {32} | set(range(59, 64))
    _LLTF_DATA = [i for i in range(64) if i not in _LLTF_NULL]  # 52 indices

    rows: List[np.ndarray] = []
    with open(str(path), "r", newline="") as f:
        reader = _csv.reader(f)
        for row in reader:
            if not row or row[0] not in ("CSI", "csi"):
                continue  # skip header / non-data rows
            try:
                base = _META_LEN
                amp_row = np.zeros(64, dtype=np.float32)
                for s in range(64):
                    ic = base + s * 2
                    qc = base + s * 2 + 1
                    iv = float(row[ic]) if ic < len(row) else 0.0
                    qv = float(row[qc]) if qc < len(row) else 0.0
                    amp_row[s] = np.sqrt(iv * iv + qv * qv)
                rows.append(amp_row[_LLTF_DATA])
            except (ValueError, IndexError):
                continue

    if not rows:
        raise ValueError(f"No valid CSI rows found in {path}")

    return np.stack(rows, axis=1).astype(np.float32)   # (52, T)


# ---------------------------------------------------------------------------
#  Dataset statistics helpers
# ---------------------------------------------------------------------------

def compute_dataset_stats(X: np.ndarray) -> Tuple[float, float]:
    """Return (mean, std) of a windowed dataset X of shape (N, 1, 52, W)."""
    return float(X.mean()), float(X.std())


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _read_mat_amp(path: Path) -> Optional[np.ndarray]:
    """Read csi_amp from a .mat file, return float32 (52, T) or None."""
    try:
        mat = sio.loadmat(str(path))
        amp = mat["csi_amp"].astype(np.float32)   # (52, 300)
        if amp.shape[0] != N_SUBCARRIERS:
            # transpose if stored transposed
            if amp.shape[1] == N_SUBCARRIERS:
                amp = amp.T
            else:
                return None
        return amp
    except Exception:
        return None


def _sliding_window(amp: np.ndarray, window: int, stride: int) -> np.ndarray:
    """
    Apply sliding window along time axis.

    Parameters
    ----------
    amp    : (52, T)
    window : time steps per window
    stride : step between windows

    Returns
    -------
    float32 ndarray of shape (n_windows, 52, window)
    """
    T = amp.shape[1]
    starts = range(0, T - window + 1, stride)
    wins = [amp[:, s: s + window] for s in starts]
    if not wins:
        return np.empty((0, amp.shape[0], window), dtype=np.float32)
    return np.stack(wins, axis=0).astype(np.float32)
