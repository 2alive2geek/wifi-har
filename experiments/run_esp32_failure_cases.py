"""Failure-case and robustness experiments on the ESP32 self-collected dataset.

Experiment A — Gaussian noise robustness
    Additive white Gaussian noise is injected into the raw ESP32 CSI windows at
    increasing noise levels (sigma as a fraction of per-sample signal std).
    Accuracy is recorded for each level, producing an SNR-vs-accuracy degradation
    curve.  This simulates real-world RF interference, furniture movement, or a
    different room layout.

Experiment B — Data-efficiency (learning curve)
    The best baseline (RandomForest) is trained on subsets of increasing size
    (10 %, 25 %, 50 %, 75 %, 100 %) using stratified sampling, and evaluated on
    a fixed 20 % hold-out.  Critical for understanding deployment feasibility with
    a small self-collected dataset.

Run from the project root:
    python experiments/run_esp32_failure_cases.py [--data-root <path>]

Outputs (written to results/):
    esp32_failure_noise_curve.png             — accuracy vs noise sigma
    esp32_failure_noise_curve.csv
    esp32_failure_noise_confusion_high.png    — confusion matrix at peak noise
    esp32_failure_class_recall_high_noise.csv — per-class recall at peak noise
    esp32_failure_learning_curve.png          — accuracy vs training-set fraction
    esp32_failure_learning_curve.csv
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report,
)
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.esp32_loader import load_esp32_dataset, CLASSES, N_CLASSES
from src.features.pipeline import extract_esp32_features
from src.models.baselines import get_all_baselines
from src.evaluation.metrics import plot_confusion

RESULTS_DIR       = "results"
DEFAULT_DATA_ROOT = "wifi_sensing_esp32/python/data/recordings"
SEED              = 42
PROBE_MODEL       = "RandomForest"

NOISE_LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.00]
TRAIN_FRACS  = [0.10, 0.25, 0.50, 0.75, 1.00]


def add_noise(X: np.ndarray, sigma_frac: float, rng: np.random.Generator) -> np.ndarray:
    """Inject additive Gaussian noise scaled by per-sample amplitude std."""
    if sigma_frac == 0.0:
        return X
    sample_std = X.std(axis=(1, 2, 3), keepdims=True) + 1e-8
    return X + rng.standard_normal(X.shape).astype(X.dtype) * sigma_frac * sample_std


def exp_noise_robustness(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("Experiment A — Gaussian noise robustness (ESP32)")
    print("="*60)

    rng = np.random.default_rng(SEED)
    model = get_all_baselines(pca_components=50, include_boosting=False)[PROBE_MODEL]
    print(f"Training {PROBE_MODEL} on clean data …")
    model.fit(extract_esp32_features(X_train), y_train)

    rows = []
    y_pred_high = None

    for sigma in NOISE_LEVELS:
        X_noisy = add_noise(X_test, sigma, rng)
        y_pred  = model.predict(extract_esp32_features(X_noisy))
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="macro", zero_division=0)
        print(f"  sigma={sigma:.2f}  acc={acc:.3f}  macro-F1={f1:.3f}")
        rows.append({"noise_sigma": sigma, "accuracy": acc, "macro_f1": f1})
        if sigma == NOISE_LEVELS[-1]:
            y_pred_high = y_pred

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "esp32_failure_noise_curve.csv"), index=False)

    # Noise curve plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["noise_sigma"], df["accuracy"],  "o-",  label="Accuracy",  color="#2196F3")
    ax.plot(df["noise_sigma"], df["macro_f1"],  "s--", label="Macro-F1", color="#FF5722")
    ax.axhline(1/N_CLASSES, color="grey", lw=1, ls=":", label="Chance level")
    ax.set_xlabel("Noise sigma (fraction of signal std)")
    ax.set_ylabel("Score")
    ax.set_title(f"{PROBE_MODEL} — Noise robustness (ESP32 CSI, trained on clean data)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "esp32_failure_noise_curve.png"), dpi=150)
    print(f"Saved: {os.path.join(RESULTS_DIR, 'esp32_failure_noise_curve.png')}")

    # Confusion at peak noise
    plot_confusion(
        y_test, y_pred_high, CLASSES,
        title=f"{PROBE_MODEL} — Confusion at sigma={NOISE_LEVELS[-1]:.2f} (ESP32)",
        save_path=os.path.join(RESULTS_DIR, "esp32_failure_noise_confusion_high.png"),
    )
    print(f"Saved: {os.path.join(RESULTS_DIR, 'esp32_failure_noise_confusion_high.png')}")

    # Per-class recall at peak noise
    report = classification_report(
        y_test, y_pred_high, target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    recall_rows = [{"class": c,
                    "recall_high_noise": report[c]["recall"],
                    "precision_high_noise": report[c]["precision"]}
                   for c in CLASSES]
    recall_path = os.path.join(RESULTS_DIR, "esp32_failure_class_recall_high_noise.csv")
    pd.DataFrame(recall_rows).to_csv(recall_path, index=False)
    print(f"Saved: {recall_path}")
    print("\nPer-class recall at highest noise level:")
    print(pd.DataFrame(recall_rows).to_string(index=False))

    plt.close("all")
    return df


def exp_learning_curve(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("Experiment B — Data-efficiency learning curve (ESP32)")
    print("="*60)

    X_feat_tr_full = extract_esp32_features(X_train)
    X_feat_te      = extract_esp32_features(X_test)

    rows = []
    for frac in TRAIN_FRACS:
        if frac >= 1.0:
            X_sub, y_sub = X_feat_tr_full, y_train
        else:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=1-frac, random_state=SEED)
            sub_idx, _ = next(sss.split(X_feat_tr_full, y_train))
            X_sub, y_sub = X_feat_tr_full[sub_idx], y_train[sub_idx]

        model = get_all_baselines(pca_components=50, include_boosting=False)[PROBE_MODEL]
        model.fit(X_sub, y_sub)
        y_pred = model.predict(X_feat_te)
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="macro", zero_division=0)
        print(f"  frac={frac:.0%}  n={len(y_sub):4d}  acc={acc:.3f}  macro-F1={f1:.3f}")
        rows.append({"train_frac": frac, "n_train_samples": len(y_sub),
                     "accuracy": acc, "macro_f1": f1})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "esp32_failure_learning_curve.csv"), index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax2 = ax.twiny()
    ax.plot(df["n_train_samples"], df["accuracy"],  "o-",  label="Accuracy",  color="#2196F3")
    ax.plot(df["n_train_samples"], df["macro_f1"],  "s--", label="Macro-F1", color="#FF5722")
    ax.axhline(1/N_CLASSES, color="grey", lw=1, ls=":", label="Chance level")
    ax.set_xlabel("Number of training windows")
    ax.set_ylabel("Score")
    ax.set_title(f"{PROBE_MODEL} — Learning curve (ESP32 CSI, clean test set)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(df["n_train_samples"].tolist())
    ax2.set_xticklabels([f"{f:.0%}" for f in df["train_frac"].tolist()])
    ax2.set_xlabel("Fraction of training data")
    plt.tight_layout()
    path_lc = os.path.join(RESULTS_DIR, "esp32_failure_learning_curve.png")
    fig.savefig(path_lc, dpi=150)
    print(f"Saved: {path_lc}")
    plt.close("all")
    return df


def main(data_root: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Loading ESP32 dataset from: {data_root}")
    X, y = load_esp32_dataset(data_root, window=100, stride=25, normalize=True)
    print(f"  Loaded: {X.shape}  classes: {CLASSES}")

    # 80/20 stratified split — train for fitting, test for evaluation
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, te_idx = next(sss.split(X, y))
    X_train, y_train = X[tr_idx], y[tr_idx]
    X_test,  y_test  = X[te_idx], y[te_idx]
    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")

    df_noise = exp_noise_robustness(X_train, y_train, X_test, y_test)
    df_lc    = exp_learning_curve(X_train, y_train, X_test, y_test)

    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    clean_acc = df_noise[df_noise["noise_sigma"] == 0.0]["accuracy"].item()
    noisy_acc = df_noise[df_noise["noise_sigma"] == NOISE_LEVELS[-1]]["accuracy"].item()
    print(f"\nA. Clean accuracy:  {clean_acc:.3f}")
    print(f"   High-noise acc:  {noisy_acc:.3f}")
    print(f"   Degradation:     {clean_acc - noisy_acc:.3f}")
    print(f"\nB. 10% data acc:   {df_lc[df_lc['train_frac']==0.10]['accuracy'].item():.3f}")
    print(f"   Full data acc:   {df_lc[df_lc['train_frac']==1.00]['accuracy'].item():.3f}")
    print("\nDone. See results/ for all outputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    main(args.data_root)
