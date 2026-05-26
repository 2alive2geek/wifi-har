"""Train and evaluate all classical ML baselines on the NTU-Fi HAR dataset.

Run from the project root:
    python experiments/run_baselines.py

Outputs (written to results/):
    baselines_results.csv          — per-model accuracy + F1
    confusion_<model>.png          — normalised confusion matrices
    baselines_comparison.png       — bar chart comparing all models
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Make src importable from project root ─────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_cached, CLASSES
from src.data.windowing import sliding_window
from src.evaluation.metrics import evaluate, plot_confusion, inference_latency_ms
from src.features.pipeline import extract_features
from src.models.baselines import get_all_baselines

RESULTS_DIR   = os.path.join("results")
PROCESSED_DIR = os.path.join("data", "processed")


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("Loading processed arrays …")
    X_train, y_train = load_cached(PROCESSED_DIR, "train")
    X_test,  y_test  = load_cached(PROCESSED_DIR, "test")
    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")

    # ── 2. Windowing ──────────────────────────────────────────────────────────
    print("Applying sliding window (window=100, stride=50) …")
    X_train_w, y_train_w = sliding_window(X_train, y_train, window=100, stride=50)
    X_test_w,  y_test_w  = sliding_window(X_test,  y_test,  window=100, stride=50)
    print(f"  Train windows: {X_train_w.shape}  Test windows: {X_test_w.shape}")

    # ── 3. Feature extraction ─────────────────────────────────────────────────
    print("Extracting features …")
    t0 = time.perf_counter()
    X_feat_tr = extract_features(X_train_w)
    X_feat_te = extract_features(X_test_w)
    print(f"  Feature shape: {X_feat_tr.shape}  ({time.perf_counter()-t0:.1f}s)")

    # ── 4. Train & evaluate each baseline ─────────────────────────────────────
    baselines = get_all_baselines(pca_components=100)
    records   = []

    for name, pipe in baselines.items():
        print(f"\n[{name}] fitting …", end=" ", flush=True)
        t0 = time.perf_counter()
        pipe.fit(X_feat_tr, y_train_w)
        train_s = time.perf_counter() - t0
        print(f"done ({train_s:.1f}s)")

        y_pred = pipe.predict(X_feat_te)
        metrics = evaluate(y_test_w, y_pred, CLASSES)

        # Latency: time a single window (feature already extracted)
        lat_ms = inference_latency_ms(pipe.predict, X_feat_te[:1])

        print(f"  Accuracy={metrics['accuracy']:.4f}  "
              f"Macro-F1={metrics['macro_f1']:.4f}  "
              f"Latency={lat_ms:.2f} ms/sample")
        print(metrics["report"])

        # Confusion matrix
        plot_confusion(
            y_test_w, y_pred, CLASSES,
            title=f"{name} — Confusion Matrix (test set)",
            save_path=os.path.join(RESULTS_DIR, f"confusion_{name.lower()}.png"),
        )
        plt.close("all")

        records.append({
            "model":       name,
            "accuracy":    metrics["accuracy"],
            "macro_f1":    metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "train_time_s": round(train_s, 2),
            "latency_ms":   round(lat_ms, 3),
        })

    # ── 5. Save summary CSV ───────────────────────────────────────────────────
    df = pd.DataFrame(records).sort_values("macro_f1", ascending=False)
    csv_path = os.path.join(RESULTS_DIR, "baselines_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n{'='*60}")
    print(df.to_string(index=False))
    print(f"\nResults saved to {csv_path}")

    # ── 6. Comparison bar chart ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(df))
    width = 0.35
    bars1 = ax.bar([i - width/2 for i in x], df["accuracy"],  width, label="Accuracy")
    bars2 = ax.bar([i + width/2 for i in x], df["macro_f1"],  width, label="Macro-F1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["model"].tolist())
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Baseline classifiers — NTU-Fi HAR (windowed test set)")
    ax.legend()
    ax.axhline(1.0, color="grey", linewidth=0.5, linestyle="--")
    for bar in [*bars1, *bars2]:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "baselines_comparison.png"), dpi=150)
    print(f"Bar chart saved to {RESULTS_DIR}/baselines_comparison.png")


if __name__ == "__main__":
    main()
