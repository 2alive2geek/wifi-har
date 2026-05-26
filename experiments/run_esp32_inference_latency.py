"""Inference latency benchmark for all models on the ESP32 CSI dataset.

Measures per-sample inference latency (ms) for the sklearn baselines and the
ESP32_CNN on CPU (and CUDA if available).  Results are written to CSV and a
horizontal bar chart for direct inclusion in the IEEE paper.

Run from the project root:
    python experiments/run_esp32_inference_latency.py [--data-root <path>] [--reps 100]

Outputs (written to results/):
    esp32_latency_results.csv      — mean ± std latency per model
    esp32_latency_comparison.png   — horizontal bar chart (log-scale)
"""

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.esp32_loader import load_esp32_dataset, CLASSES, N_CLASSES
from src.features.pipeline import extract_esp32_features
from src.models.baselines import get_all_baselines
from src.models.esp32_cnn import ESP32_CNN, make_esp32_loaders

RESULTS_DIR       = "results"
CKPT_DIR          = "checkpoints"
DEFAULT_DATA_ROOT = "wifi_sensing_esp32/python/data/recordings"
SEED              = 42
WINDOW            = 100


def measure_latency_ms(fn, x, n_reps: int = 100) -> tuple[float, float]:
    """(mean_ms, std_ms) over n_reps calls; first call is warm-up."""
    fn(x)
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t0) * 1_000)
    return float(np.mean(times)), float(np.std(times))


@torch.no_grad()
def make_cnn_fn(model, device, cuda_sync: bool = False):
    def _fn(x):
        out = model(x.to(device)).argmax(1).cpu()
        if cuda_sync:
            torch.cuda.synchronize()
        return out
    return _fn


def quick_train_cnn(X_tr, y_tr, X_val, y_val, device, epochs: int = 5):
    """Train ESP32_CNN for a few epochs — just enough for latency benchmarking."""
    model = ESP32_CNN(n_classes=N_CLASSES, window=WINDOW).to(device)
    train_loader, _ = make_esp32_loaders(X_tr, y_tr, X_val, y_val,
                                         batch=32, augment=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(epochs):
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            criterion(model(Xb.to(device)), yb.to(device)).backward()
            optimizer.step()
    model.eval()
    return model


def main(data_root: str, n_reps: int):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    print(f"Loading ESP32 dataset from: {data_root}")
    X, y = load_esp32_dataset(data_root, window=WINDOW, stride=25, normalize=True)
    print(f"  Loaded: {X.shape}  classes: {CLASSES}")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, te_idx = next(sss.split(X, y))
    X_train, y_train = X[tr_idx], y[tr_idx]
    X_test,  y_test  = X[te_idx], y[te_idx]

    print("Extracting features …")
    X_feat_tr = extract_esp32_features(X_train)
    X_feat_te = extract_esp32_features(X_test)

    # Single-sample inputs for latency measurement
    x_feat_single = X_feat_te[:1]                               # (1, n_feat)
    x_raw_single  = torch.tensor(X_test[:1], dtype=torch.float32)  # (1, 1, 52, W)

    records = []

    # ── Classical / boosted baselines ─────────────────────────────────────────
    print("\n── Classical / boosted baselines ─────────────────────────────────")
    baselines = get_all_baselines(pca_components=50, include_boosting=True)
    for name, pipe in baselines.items():
        print(f"  Training {name} …", end=" ", flush=True)
        pipe.fit(X_feat_tr, y_train)
        mean_ms, std_ms = measure_latency_ms(pipe.predict, x_feat_single, n_reps)
        print(f"  {mean_ms:.3f} ± {std_ms:.3f} ms/sample")
        records.append({"model": name, "device": "CPU",
                        "mean_latency_ms": round(mean_ms, 4),
                        "std_latency_ms":  round(std_ms, 4)})

    # ── ESP32_CNN ─────────────────────────────────────────────────────────────
    print("\n── ESP32_CNN ──────────────────────────────────────────────────────")
    torch.manual_seed(SEED)

    ckpt_candidates = [
        os.path.join(CKPT_DIR, "esp32_cnn_best.pt"),
        os.path.join(CKPT_DIR, "esp32_cnn_notebook_best.pt"),
    ]

    for device_name in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
        device = torch.device(device_name)
        cuda_sync = device_name == "cuda"
        print(f"  Benchmarking ESP32_CNN on {device_name.upper()} …", end=" ", flush=True)

        model = ESP32_CNN(n_classes=N_CLASSES, window=WINDOW).to(device)
        loaded = False
        for ckpt in ckpt_candidates:
            if os.path.exists(ckpt):
                model.load_state_dict(torch.load(ckpt, map_location=device))
                print(f"(loaded {os.path.basename(ckpt)})", end=" ")
                loaded = True
                break
        if not loaded:
            model = quick_train_cnn(X_train, y_train, X_test, y_test, device, epochs=5)
            print("(quick-trained 5 epochs)", end=" ")

        model.eval()
        fn = make_cnn_fn(model, device, cuda_sync=cuda_sync)
        x_dev = x_raw_single.to(device)
        mean_ms, std_ms = measure_latency_ms(fn, x_dev, n_reps)
        print(f"  {mean_ms:.3f} ± {std_ms:.3f} ms/sample")
        records.append({"model": "ESP32_CNN", "device": device_name.upper(),
                        "mean_latency_ms": round(mean_ms, 4),
                        "std_latency_ms":  round(std_ms, 4)})

    # ── Save & plot ───────────────────────────────────────────────────────────
    df = pd.DataFrame(records).sort_values("mean_latency_ms")
    csv_path = os.path.join(RESULTS_DIR, "esp32_latency_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, max(4, len(df) * 0.5)))
    labels = [f"{r['model']} ({r['device']})" for _, r in df.iterrows()]
    means  = df["mean_latency_ms"].tolist()
    stds   = df["std_latency_ms"].tolist()
    colors = ["#FF9800" if "CNN" in l else "#2196F3" for l in labels]
    bars   = ax.barh(labels, means, xerr=stds, color=colors, capsize=4, alpha=0.85)
    for bar, v in zip(bars, means):
        ax.text(v + max(means)*0.01, bar.get_y() + bar.get_height()/2,
                f"{v:.3f} ms", va="center", fontsize=8)
    ax.set_xlabel("Mean inference latency (ms / sample)")
    ax.set_title("Inference latency — ESP32 CSI dataset\n"
                 "(single-sample, 100 repetitions)")
    ax.set_xscale("log")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "esp32_latency_comparison.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Plot saved to {plot_path}")
    plt.close("all")
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reps", type=int, default=100)
    args = parser.parse_args()
    main(args.data_root, args.reps)
