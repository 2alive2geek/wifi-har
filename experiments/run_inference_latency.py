"""Inference latency benchmark for all models on the NTU-Fi HAR dataset.

The project specification lists inference latency as a required reported metric.
This script measures the **per-sample latency in milliseconds** for every model
(classical baselines + CNN) under identical hardware conditions so that the
results can be included in the IEEE paper as a model-comparison table.

Methodology
-----------
- Each model is first trained on the full training set.
- A warm-up pass is performed (discarded) to eliminate JIT / cache effects.
- 100 timed repetitions are run on a single feature vector / window.
- Mean and standard deviation are reported.
- CNN latency is measured for both CPU and GPU (if available).

Run from the project root:
    python experiments/run_inference_latency.py [--reps 100]

Outputs (written to results/):
    latency_results.csv        — mean ± std latency per model (ms/sample)
    latency_comparison.png     — horizontal bar chart, log-scale x-axis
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_cached, CLASSES
from src.data.windowing import sliding_window
from src.features.pipeline import extract_features
from src.models.baselines import get_all_baselines
from src.models.cnn_model import CSI_CNN, make_loaders

RESULTS_DIR   = "results"
PROCESSED_DIR = os.path.join("data", "processed")
CKPT_DIR      = "checkpoints"
N_CLASSES     = len(CLASSES)
SEED          = 42


def measure_latency_ms(fn, x, n_reps: int = 100) -> tuple[float, float]:
    """Return (mean_ms, std_ms) over n_reps calls to fn(x).

    A warm-up call is made first and discarded.
    """
    fn(x)   # warm-up
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t0) * 1_000)   # ms
    return float(np.mean(times)), float(np.std(times))


@torch.no_grad()
def cnn_predict_fn(model, device):
    """Return a single-sample prediction callable for the CNN."""
    def _fn(x_tensor):
        return model(x_tensor.to(device)).argmax(1).cpu()
    return _fn


def main(n_reps: int = 100):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── 1. Load & preprocess ──────────────────────────────────────────────────
    print("Loading processed arrays …")
    X_train, y_train = load_cached(PROCESSED_DIR, "train")
    X_test,  y_test  = load_cached(PROCESSED_DIR, "test")

    print("Applying sliding window (window=100, stride=50) …")
    X_tr_w, y_tr_w = sliding_window(X_train, y_train, window=100, stride=50)
    X_te_w, y_te_w = sliding_window(X_test,  y_test,  window=100, stride=50)

    print("Extracting features …")
    X_feat_tr = extract_features(X_tr_w)
    X_feat_te = extract_features(X_te_w)
    print(f"  Feature shape: {X_feat_tr.shape}")

    # Single sample for latency measurement (feature vector + raw window)
    x_single_feat = X_feat_te[:1]                             # (1, n_features)
    x_single_raw  = torch.tensor(X_te_w[:1], dtype=torch.float32)  # (1, 3, 114, 100)

    records = []

    # ── 2. Classical / boosted baselines ──────────────────────────────────────
    print("\n── Classical / boosted baselines ─────────────────────────────────")
    baselines = get_all_baselines(pca_components=100, include_boosting=True)

    for name, pipe in baselines.items():
        print(f"  Training {name} …", end=" ", flush=True)
        pipe.fit(X_feat_tr, y_tr_w)
        mean_ms, std_ms = measure_latency_ms(pipe.predict, x_single_feat, n_reps)
        print(f"  latency = {mean_ms:.3f} ± {std_ms:.3f} ms/sample")
        records.append({
            "model": name,
            "device": "CPU",
            "mean_latency_ms": round(mean_ms, 4),
            "std_latency_ms": round(std_ms, 4),
        })

    # ── 3. CSI-CNN ────────────────────────────────────────────────────────────
    print("\n── CSI-CNN ────────────────────────────────────────────────────────")
    torch.manual_seed(SEED)

    def train_cnn_quick(device):
        model = CSI_CNN(n_classes=N_CLASSES).to(device)
        train_loader, val_loader = make_loaders(X_tr_w, y_tr_w, X_te_w, y_te_w,
                                                batch_size=64, num_workers=0)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        model.train()
        # Quick 5-epoch train (latency benchmark, not accuracy benchmark)
        for _ in range(5):
            for Xb, yb in train_loader:
                optimizer.zero_grad()
                criterion(model(Xb.to(device)), yb.to(device)).backward()
                optimizer.step()
        model.eval()
        return model

    # Try to load existing checkpoint first
    ckpt_path = os.path.join(CKPT_DIR, "cnn_best.pt")
    for device_name in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
        device = torch.device(device_name)
        print(f"  Benchmarking CNN on {device_name.upper()} …", end=" ", flush=True)

        model = CSI_CNN(n_classes=N_CLASSES).to(device)
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print("(loaded checkpoint)", end=" ")
        else:
            model = train_cnn_quick(device)
            print("(quick-trained 5 epochs)", end=" ")

        model.eval()
        predict_fn = cnn_predict_fn(model, device)
        x_dev = x_single_raw.to(device)

        # GPU sync needed for accurate timing
        if device_name == "cuda":
            torch.cuda.synchronize()

        def timed_fn(x):
            out = predict_fn(x)
            if device_name == "cuda":
                torch.cuda.synchronize()
            return out

        mean_ms, std_ms = measure_latency_ms(timed_fn, x_dev, n_reps)
        print(f"  latency = {mean_ms:.3f} ± {std_ms:.3f} ms/sample")
        records.append({
            "model": f"CSI-CNN",
            "device": device_name.upper(),
            "mean_latency_ms": round(mean_ms, 4),
            "std_latency_ms": round(std_ms, 4),
        })

    # ── 4. Save results ───────────────────────────────────────────────────────
    df = pd.DataFrame(records).sort_values("mean_latency_ms")
    csv_path = os.path.join(RESULTS_DIR, "latency_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    print(df.to_string(index=False))

    # ── 5. Plot ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, max(4, len(df) * 0.5)))
    labels  = [f"{r['model']} ({r['device']})" for _, r in df.iterrows()]
    means   = df["mean_latency_ms"].tolist()
    stds    = df["std_latency_ms"].tolist()
    colors  = ["#FF9800" if "CNN" in l else "#2196F3" for l in labels]

    bars = ax.barh(labels, means, xerr=stds, color=colors, capsize=4, alpha=0.85)
    for bar, v in zip(bars, means):
        ax.text(v + max(means)*0.01, bar.get_y() + bar.get_height()/2,
                f"{v:.3f} ms", va="center", fontsize=8)
    ax.set_xlabel("Mean inference latency (ms / sample)")
    ax.set_title("Inference latency comparison — NTU-Fi HAR\n"
                 "(single-sample, 100 repetitions)")
    ax.set_xscale("log")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "latency_comparison.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Plot saved to {plot_path}")
    plt.close("all")
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference latency benchmark")
    parser.add_argument("--reps", type=int, default=100,
                        help="Number of timed repetitions per model (default: 100)")
    args = parser.parse_args()
    main(n_reps=args.reps)
