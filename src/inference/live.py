#!/usr/bin/env python3
"""
live.py – Real-time ESP32 CSI activity inference.

Two operating modes
-------------------
1. **File-watch mode** (default, --mode watch)
   Monitors a directory for newly-created .mat or .csv files written by
   csi_logger.py / csi_record.py.  Every new file is loaded, windowed,
   passed through the trained ESP32 CNN and the predicted activity is
   printed to stdout.

2. **Serial mode** (--mode serial)
   Reads raw CSI lines directly from the ESP32's UART port, accumulates a
   rolling buffer of `--window` packets, and runs inference at each step
   stride, printing predictions in real time.

Usage examples
--------------
    # Monitor a specific CSV file being written by csi_logger.py (recommended)
    python src/inference/live.py --file wifi_sensing_esp32/python/data/raw/csi_0001.csv

    # Same but also process rows already in the file before waiting for new ones
    python src/inference/live.py --file path/to/file.csv --from-start

    # Watch a directory for new .mat / .csv files
    python src/inference/live.py

    # Watch a specific folder
    python src/inference/live.py --watch-dir wifi_sensing_esp32/python/data/raw

    # Serial mode (reads directly from UART)
    python src/inference/live.py --mode serial --port COM3

    # Specify custom model / stats
    python src/inference/live.py --file path/to/file.csv \\
                                  --ckpt checkpoints/esp32_cnn_best.pt \\
                                  --stats checkpoints/esp32_stats.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# ---------------------------------------------------------------------------
#  Resolve project root & imports
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_ROOT))

from src.data.esp32_loader import (
    CLASSES, IDX_TO_CLASS, N_CLASSES, N_SUBCARRIERS,
    load_csv_amp, load_single_mat,
)
from src.models.esp32_cnn import ESP32_CNN


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ESP32 CSI live activity inference"
    )
    p.add_argument("--mode",      choices=["watch", "serial"], default="watch",
                   help="watch=poll directory, serial=read from UART")
    p.add_argument("--watch-dir", default=None,
                   help="Directory to watch for new .mat/.csv files "
                        "(default: wifi_sensing_esp32/python/data/raw)")
    p.add_argument("--port",      default="COM3",
                   help="Serial port for --mode serial (e.g. COM3, /dev/ttyUSB0)")
    p.add_argument("--baud",      type=int, default=921600)
    p.add_argument("--ckpt",      default="checkpoints/esp32_cnn_best.pt",
                   help="Path to the trained model checkpoint")
    p.add_argument("--stats",     default="checkpoints/esp32_stats.npz",
                   help="Path to normalisation stats (.npz with mean/std)")
    p.add_argument("--window",    type=int, default=100,
                   help="Time-step window size used during training")
    p.add_argument("--stride",    type=int, default=25,
                   help="Stride for windowing (lower = more frequent predictions)")
    p.add_argument("--top-k",     type=int, default=2,
                   help="Show top-k class probabilities per prediction")
    p.add_argument("--poll-ms",   type=int, default=500,
                   help="Directory polling interval in milliseconds (watch mode)")
    p.add_argument("--file",      default=None,
                   help="Path to a single CSV file to monitor for new rows "
                        "(written live by csi_logger.py). Takes priority over --mode.")
    p.add_argument("--from-start", action="store_true",
                   help="When using --file: process rows already in the file "
                        "before monitoring new ones (default: skip to tail)")
    p.add_argument("--smooth",    type=float, default=0.35,
                   help="EMA smoothing factor for probabilities, 0=no smoothing "
                        "1=no memory (default: 0.35)")
    p.add_argument("--min-conf",  type=float, default=0.40,
                   help="Minimum smoothed confidence to print a prediction "
                        "(default: 0.40)")
    p.add_argument("--cooldown",  type=float, default=1.0,
                   help="Minimum seconds between identical-class prints "
                        "(default: 1.0)")
    return p.parse_args()


# ---------------------------------------------------------------------------
#  Model loading
# ---------------------------------------------------------------------------

def load_model(
    ckpt_path: Path,
    window: int,
    device: torch.device,
) -> ESP32_CNN:
    model = ESP32_CNN(n_classes=N_CLASSES, window=window, dropout=0.0)
    state = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_stats(stats_path: Path) -> tuple[float, float]:
    data = np.load(str(stats_path))
    return float(data["mean"]), float(data["std"])


# ---------------------------------------------------------------------------
#  Inference helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_windows(
    amp: np.ndarray,        # (52, T)
    model: ESP32_CNN,
    mean: float,
    std: float,
    window: int,
    stride: int,
    device: torch.device,
    top_k: int = 2,
) -> list[dict]:
    """
    Slide a window over amp, run the model on each window.

    Returns list of {window_idx, pred_class, pred_idx, probs_top_k}.
    """
    from src.data.esp32_loader import _sliding_window

    T = amp.shape[1]
    if T < window:
        return []

    wins = _sliding_window(amp, window, stride)   # (W, 52, window)
    X = wins[:, np.newaxis, :, :].astype(np.float32)   # (W, 1, 52, window)
    X = (X - mean) / (std + 1e-8)

    X_t   = torch.from_numpy(X).to(device)
    logits = model(X_t)                              # (W, N_CLASSES)
    probs  = torch.softmax(logits, dim=1).cpu().numpy()
    preds  = probs.argmax(axis=1)

    results = []
    for i in range(len(wins)):
        top_idx = np.argsort(probs[i])[::-1][:top_k]
        results.append({
            "window_idx": i,
            "pred_class": IDX_TO_CLASS[preds[i]],
            "pred_idx":   int(preds[i]),
            "confidence": float(probs[i][preds[i]]),
            "top_k": [(IDX_TO_CLASS[j], float(probs[i][j])) for j in top_idx],
        })
    return results


def majority_vote(predictions: list[dict]) -> tuple[str, float]:
    """Return the majority-voted class and its mean confidence."""
    if not predictions:
        return "unknown", 0.0
    from collections import Counter
    votes  = Counter(p["pred_class"] for p in predictions)
    winner = votes.most_common(1)[0][0]
    conf   = float(np.mean([p["confidence"] for p in predictions
                             if p["pred_class"] == winner]))
    return winner, conf


def _fmt_prediction(preds: list[dict], source: str = "") -> str:
    activity, conf = majority_vote(preds)
    n = len(preds)
    bar_len = min(int(conf * 20), 20)
    bar = "█" * bar_len + "░" * (20 - bar_len)
    top_str = "  ".join(f"{cls}:{p*100:.0f}%" for cls, p in preds[0]["top_k"])
    src_str = f" [{source}]" if source else ""
    return (
        f"[{time.strftime('%H:%M:%S')}]{src_str}  "
        f"ACTIVITY: {activity.upper():<10}  "
        f"{bar}  {conf*100:.1f}%  "
        f"({n} windows)  | {top_str}"
    )


# ---------------------------------------------------------------------------
#  Mode 0: Single-file tail
# ---------------------------------------------------------------------------

def run_file_mode(
    csv_path: Path,
    model: ESP32_CNN,
    mean: float,
    std: float,
    window: int,
    stride: int,
    device: torch.device,
    top_k: int,
    from_start: bool = False,
    smooth: float = 0.35,
    min_conf: float = 0.40,
    cooldown: float = 1.0,
) -> None:
    """
    Tail a single CSV file written by csi_logger.py.

    New CSI rows are parsed as they arrive into a rolling amplitude buffer.
    Inference fires every `stride` new packets; raw per-class probabilities
    are smoothed with an exponential moving average (alpha=`smooth`) so the
    prediction is stable even if individual windows are uncertain.

    A new line is printed only when:
      - the predicted class changes, OR
      - `cooldown` seconds have passed since the last print
    AND the smoothed confidence >= `min_conf`.
    """
    _META_LEN  = 23
    _LLTF_NULL = set(range(0, 6)) | {32} | set(range(59, 64))
    _LLTF_DATA = [i for i in range(64) if i not in _LLTF_NULL]  # 52 indices

    print(f"\nMonitoring : {csv_path}")
    print(f"Settings   : window={window}  stride={stride}  "
          f"smooth={smooth}  min_conf={min_conf:.0%}  cooldown={cooldown}s")
    if not from_start:
        print("Mode       : tail (skipping existing rows)")
    print("Press Ctrl+C to stop.\n")
    print(f"{'Time':<10} {'Activity':<12} {'Confidence':>12}  Probability bar")
    print("-" * 65)

    buffer: list[np.ndarray] = []   # rolling amplitude rows (52,)
    step   = 0                       # packets since last inference
    partial = ""                     # incomplete line between reads
    latest_pkt_ts: float = 0.0       # Unix timestamp (seconds) of most recent packet

    # Smoothed probability vector — start with uniform prior
    smooth_probs: np.ndarray = np.ones(N_CLASSES, dtype=np.float64) / N_CLASSES
    last_activity: str | None = None
    last_print_t : float      = 0.0
    last_uncertain_t: float   = 0.0   # last time we printed UNCERTAIN

    with open(str(csv_path), "r", newline="") as f:
        if not from_start:
            f.seek(0, 2)            # jump to end of file

        while True:
            chunk = f.read(65536)   # non-blocking read
            if not chunk:
                time.sleep(0.05)    # nothing new – yield briefly
                continue

            lines = (partial + chunk).split("\n")
            partial = lines.pop()   # last element may be incomplete

            for line in lines:
                line = line.strip()
                if not line or not line.startswith("CSI"):
                    continue        # header or non-data row

                parts = line.split(",")
                try:
                    # Extract packet timestamp (column 1 = timestamp_us, Unix µs)
                    try:
                        latest_pkt_ts = int(parts[1]) / 1_000_000.0
                    except (ValueError, IndexError):
                        pass
                    amp_row = np.zeros(64, dtype=np.float32)
                    base = _META_LEN
                    for s in range(64):
                        ic = base + s * 2
                        qc = base + s * 2 + 1
                        iv = float(parts[ic]) if ic < len(parts) else 0.0
                        qv = float(parts[qc]) if qc < len(parts) else 0.0
                        amp_row[s] = np.sqrt(iv * iv + qv * qv)
                    buffer.append(amp_row[_LLTF_DATA])
                except (ValueError, IndexError):
                    continue

                if len(buffer) > window:
                    buffer = buffer[-window:]

                step += 1
                if step < stride or len(buffer) < window:
                    continue
                step = 0

                # ── Run model on current window ───────────────────────────
                amp   = np.stack(buffer[-window:], axis=1)      # (52, window)
                X     = amp[np.newaxis, np.newaxis, :, :]       # (1, 1, 52, window)
                X     = ((X - mean) / (std + 1e-8)).astype(np.float32)
                X_t   = torch.from_numpy(X).to(device)
                with torch.no_grad():
                    logits = model(X_t)
                raw_probs = torch.softmax(logits, dim=1).cpu().numpy()[0]  # (N_CLASSES,)

                # ── EMA smoothing ─────────────────────────────────────────
                smooth_probs = smooth * raw_probs + (1.0 - smooth) * smooth_probs
                smooth_probs /= smooth_probs.sum()   # re-normalise

                pred_idx  = int(smooth_probs.argmax())
                activity  = IDX_TO_CLASS[pred_idx]
                conf      = float(smooth_probs[pred_idx])

                # ── Debounce: only print on change or after cooldown ──────
                now = time.time()
                activity_changed = (activity != last_activity)
                cooldown_elapsed = (now - last_print_t) >= cooldown

                if conf >= min_conf and (activity_changed or cooldown_elapsed):
                    bar_len = min(int(conf * 30), 30)
                    bar = "█" * bar_len + "░" * (30 - bar_len)
                    top_pairs = sorted(
                        zip(CLASSES, smooth_probs.tolist()),
                        key=lambda x: -x[1],
                    )[:top_k]
                    top_str = "  ".join(f"{c}:{p*100:.0f}%" for c, p in top_pairs)
                    marker  = " ◀ NEW" if activity_changed else ""
                    ts_str = (datetime.fromtimestamp(latest_pkt_ts).strftime('%H:%M:%S')
                              if latest_pkt_ts else time.strftime('%H:%M:%S'))
                    print(
                        f"[{ts_str}]  "
                        f"{activity.upper():<12}"
                        f"{conf*100:>6.1f}%  {bar}  {top_str}{marker}"
                    )
                    last_activity = activity
                    last_print_t  = now
                elif conf < min_conf and (now - last_uncertain_t) >= max(cooldown * 2, 3.0):
                    # Show the model is alive but not confident enough to commit
                    top_pairs = sorted(
                        zip(CLASSES, smooth_probs.tolist()),
                        key=lambda x: -x[1],
                    )[:top_k]
                    top_str = "  ".join(f"{c}:{p*100:.0f}%" for c, p in top_pairs)
                    ts_str = (datetime.fromtimestamp(latest_pkt_ts).strftime('%H:%M:%S')
                              if latest_pkt_ts else time.strftime('%H:%M:%S'))
                    print(
                        f"[{ts_str}]  "
                        f"{'UNCERTAIN':<12}"
                        f"{conf*100:>6.1f}%  {'░' * 30}  {top_str}"
                    )
                    last_uncertain_t = now


# ---------------------------------------------------------------------------
#  Mode 1: File-watch
# ---------------------------------------------------------------------------

def run_watch_mode(
    watch_dir: Path,
    model: ESP32_CNN,
    mean: float,
    std: float,
    window: int,
    stride: int,
    device: torch.device,
    poll_ms: int,
    top_k: int,
) -> None:
    watch_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nWatching {watch_dir} for new .mat / .csv files …")
    print("Press Ctrl+C to stop.\n")

    seen: set[str] = set(
        f for f in os.listdir(watch_dir)
        if f.endswith((".mat", ".csv"))
    )

    while True:
        time.sleep(poll_ms / 1000.0)
        try:
            current = set(
                f for f in os.listdir(watch_dir)
                if f.endswith((".mat", ".csv"))
            )
        except FileNotFoundError:
            continue

        new_files = sorted(current - seen)
        for fname in new_files:
            fpath = watch_dir / fname
            # Small delay to ensure the file is fully written
            time.sleep(0.2)
            try:
                if fname.endswith(".mat"):
                    X, _label = load_single_mat(
                        fpath, window=window, stride=stride,
                        mean=mean, std=std,
                    )
                    # X already normalised by load_single_mat
                    X_t   = torch.from_numpy(X).to(device)
                    with torch.no_grad():
                        logits = model(X_t)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                    preds_raw = probs.argmax(axis=1)
                    preds = []
                    for i in range(len(X)):
                        top_idx = np.argsort(probs[i])[::-1][:top_k]
                        preds.append({
                            "window_idx": i,
                            "pred_class": IDX_TO_CLASS[preds_raw[i]],
                            "pred_idx":   int(preds_raw[i]),
                            "confidence": float(probs[i][preds_raw[i]]),
                            "top_k": [(IDX_TO_CLASS[j], float(probs[i][j]))
                                       for j in top_idx],
                        })
                else:  # .csv
                    amp  = load_csv_amp(fpath)
                    preds = predict_windows(
                        amp, model, mean, std, window, stride, device, top_k
                    )

                if preds:
                    print(_fmt_prediction(preds, source=fname))
                else:
                    print(f"  [skip] {fname} – not enough packets")

            except Exception as exc:
                print(f"  [error] {fname}: {exc}")

        seen = current


# ---------------------------------------------------------------------------
#  Mode 2: Serial
# ---------------------------------------------------------------------------

def run_serial_mode(
    port: str,
    baud: int,
    model: ESP32_CNN,
    mean: float,
    std: float,
    window: int,
    stride: int,
    device: torch.device,
    top_k: int,
) -> None:
    try:
        import serial
    except ImportError:
        sys.exit("pyserial not installed. Run: pip install pyserial")

    _META_LEN  = 23
    _LLTF_NULL = set(range(0, 6)) | {32} | set(range(59, 64))
    _LLTF_DATA = [i for i in range(64) if i not in _LLTF_NULL]

    print(f"\nOpening serial port {port} @ {baud} baud …")
    ser = serial.Serial(port, baud, timeout=1)
    print("Connected. Waiting for packets … (Ctrl+C to stop)\n")

    # Rolling buffer: list of amplitude vectors (52,)
    buffer: list[np.ndarray] = []
    step = 0   # counts packets since last inference

    while True:
        try:
            raw = ser.readline().decode("utf-8", errors="replace").strip()
        except serial.SerialException as e:
            print(f"Serial error: {e}")
            break

        if not raw or not raw.startswith("CSI"):
            continue

        parts = raw.split(",")
        try:
            amp_row = np.zeros(64, dtype=np.float32)
            base = _META_LEN
            for s in range(64):
                ic = base + s * 2
                qc = base + s * 2 + 1
                iv = float(parts[ic]) if ic < len(parts) else 0.0
                qv = float(parts[qc]) if qc < len(parts) else 0.0
                amp_row[s] = np.sqrt(iv * iv + qv * qv)
            buffer.append(amp_row[_LLTF_DATA])
        except (ValueError, IndexError):
            continue

        # Keep only the last `window` frames in the buffer
        if len(buffer) > window:
            buffer = buffer[-window:]

        step += 1
        if step < stride:
            continue
        step = 0

        if len(buffer) < window:
            continue

        # Build (52, window) array and run inference
        amp = np.stack(buffer[-window:], axis=1)   # (52, window)
        preds = predict_windows(
            amp, model, mean, std, window, window, device, top_k
        )
        if preds:
            activity, conf = majority_vote(preds)
            bar_len = min(int(conf * 20), 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            top_str = "  ".join(f"{cls}:{p*100:.0f}%"
                                  for cls, p in preds[0]["top_k"])
            print(
                f"[{time.strftime('%H:%M:%S')}]  "
                f"ACTIVITY: {activity.upper():<10}  "
                f"{bar}  {conf*100:.1f}%  | {top_str}"
            )


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve paths relative to project root
    ckpt_path  = Path(args.ckpt)
    stats_path = Path(args.stats)
    if not ckpt_path.is_absolute():
        ckpt_path = _ROOT / ckpt_path
    if not stats_path.is_absolute():
        stats_path = _ROOT / stats_path

    if not ckpt_path.exists():
        sys.exit(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run experiments/run_esp32_train.py first."
        )
    if not stats_path.exists():
        sys.exit(
            f"Stats file not found: {stats_path}\n"
            "Run experiments/run_esp32_train.py first."
        )

    print(f"Loading model from {ckpt_path} …")
    model      = load_model(ckpt_path, window=args.window, device=device)
    mean, std  = load_stats(stats_path)
    print(f"Model ready. Classes: {CLASSES}")
    print(f"Normalisation: mean={mean:.4f}  std={std:.4f}\n")

    if args.file is not None:
        csv_path = Path(args.file)
        if not csv_path.is_absolute():
            csv_path = _ROOT / csv_path
        if not csv_path.exists():
            sys.exit(f"CSV file not found: {csv_path}")
        run_file_mode(
            csv_path, model, mean, std,
            args.window, args.stride, device, args.top_k,
            from_start=args.from_start,
            smooth=args.smooth,
            min_conf=args.min_conf,
            cooldown=args.cooldown,
        )
    elif args.mode == "watch":
        watch_dir = (
            Path(args.watch_dir) if args.watch_dir
            else _ROOT / "wifi_sensing_esp32" / "python" / "data" / "raw"
        )
        if not watch_dir.is_absolute():
            watch_dir = _ROOT / watch_dir
        run_watch_mode(
            watch_dir, model, mean, std,
            args.window, args.stride, device, args.poll_ms, args.top_k,
        )
    else:
        run_serial_mode(
            args.port, args.baud, model, mean, std,
            args.window, args.stride, device, args.top_k,
        )


if __name__ == "__main__":
    main()
