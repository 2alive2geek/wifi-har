"""Failure-case and robustness experiments on the NTU-Fi HAR dataset.

The project specification requires at least one *negative* experiment — i.e.,
a test that intentionally stresses the system and reveals where it breaks.
This script implements three complementary failure modes:

Experiment A — Gaussian noise robustness
    Additive white Gaussian noise is injected into the raw CSI windows at
    increasing noise levels (sigma as a fraction of per-sample signal std).
    Accuracy is recorded for each noise level to produce an SNR-vs-accuracy
    degradation curve.  This simulates real-world interference, multipath
    fluctuations, or a different room layout.

Experiment B — Data-efficiency (learning curve)
    The best baseline is trained on subsets of increasing size
    (10 %, 25 %, 50 %, 75 %, 100 %) of the training data, evaluating on the
    full test set.  This reveals the minimum labelled data needed for
    acceptable performance — critical for new deployment environments.

Experiment C — Class confusion under noise (false-alarm analysis)
    At the highest noise level from Experiment A, the per-class recall is
    reported.  Activities that are geometrically similar (e.g. walk vs run,
    box vs circle) are expected to confuse first, quantifying the false-alarm
    rate for safety-critical classes (fall).

Run from the project root:
    python experiments/run_failure_cases.py

Outputs (written to results/):
    failure_noise_curve.png            — accuracy vs noise sigma
    failure_noise_curve.csv            — tabular data for the curve
    failure_noise_confusion_high.png   — confusion matrix at highest noise level
    failure_learning_curve.png         — accuracy vs training-set fraction
    failure_learning_curve.csv         — tabular data for learning curve
    failure_class_recall_high_noise.csv — per-class recall at high noise
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score,
    confusion_matrix, classification_report,
)
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_cached, CLASSES
from src.data.windowing import sliding_window
from src.features.pipeline import extract_features
from src.models.baselines import get_all_baselines
from src.evaluation.metrics import plot_confusion

RESULTS_DIR   = "results"
PROCESSED_DIR = os.path.join("data", "processed")
SEED          = 42

# Noise levels: sigma as a fraction of per-sample std (0 = clean, 1.0 = very noisy)
NOISE_LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.00]

# Training fractions for the learning curve
TRAIN_FRACS = [0.10, 0.25, 0.50, 0.75, 1.00]

# Use RandomForest as the representative model (fast, typically best classical baseline)
PROBE_MODEL = "RandomForest"


def add_noise(X: np.ndarray, sigma_frac: float, rng: np.random.Generator) -> np.ndarray:
    """Inject additive Gaussian noise scaled by per-sample amplitude std.

    Parameters
    ----------
    X          : shape (N, n_antennas, n_subcarriers, T)
    sigma_frac : noise std as a fraction of each sample's own std
    rng        : NumPy random generator for reproducibility
    """
    if sigma_frac == 0.0:
        return X
    # Per-sample std for adaptive scaling
    sample_std = X.std(axis=(1, 2, 3), keepdims=True) + 1e-8
    noise = rng.standard_normal(X.shape).astype(X.dtype) * sigma_frac * sample_std
    return X + noise


# ─────────────────────────────────────────────────────────────────────────────
# Experiment A: Gaussian noise robustness
# ─────────────────────────────────────────────────────────────────────────────

def exp_noise_robustness(X_train_w, y_train_w, X_test_w, y_test_w):
    print("\n" + "="*60)
    print("Experiment A — Gaussian noise robustness")
    print("="*60)

    rng = np.random.default_rng(SEED)

    # Train on clean data
    model = get_all_baselines(pca_components=100, include_boosting=False)[PROBE_MODEL]
    print(f"Training {PROBE_MODEL} on clean data …")
    X_feat_tr = extract_features(X_train_w)
    model.fit(X_feat_tr, y_train_w)

    rows = []
    y_pred_high_noise = None

    for sigma in NOISE_LEVELS:
        X_noisy  = add_noise(X_test_w, sigma, rng)
        X_feat   = extract_features(X_noisy)
        y_pred   = model.predict(X_feat)
        acc      = accuracy_score(y_test_w, y_pred)
        f1       = f1_score(y_test_w, y_pred, average="macro", zero_division=0)
        print(f"  sigma={sigma:.2f}  acc={acc:.3f}  macro-F1={f1:.3f}")
        rows.append({"noise_sigma": sigma, "accuracy": acc, "macro_f1": f1})
        if sigma == NOISE_LEVELS[-1]:
            y_pred_high_noise = y_pred

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "failure_noise_curve.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # Plot noise curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["noise_sigma"], df["accuracy"],  "o-", label="Accuracy",  color="#2196F3")
    ax.plot(df["noise_sigma"], df["macro_f1"],  "s--", label="Macro-F1", color="#FF5722")
    ax.axhline(1/len(CLASSES), color="grey", lw=1, ls=":", label="Chance level")
    ax.set_xlabel("Noise sigma (fraction of signal std)")
    ax.set_ylabel("Score")
    ax.set_title(f"{PROBE_MODEL} — Accuracy vs Gaussian noise level\n(NTU-Fi HAR, trained on clean data)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path_curve = os.path.join(RESULTS_DIR, "failure_noise_curve.png")
    fig.savefig(path_curve, dpi=150)
    print(f"Saved: {path_curve}")

    # Confusion matrix at highest noise level
    plot_confusion(
        y_test_w, y_pred_high_noise, CLASSES,
        title=f"{PROBE_MODEL} — Confusion at sigma={NOISE_LEVELS[-1]:.2f} (high noise)",
        save_path=os.path.join(RESULTS_DIR, "failure_noise_confusion_high.png"),
    )
    print(f"Saved: {os.path.join(RESULTS_DIR, 'failure_noise_confusion_high.png')}")

    # Per-class recall at high noise
    report = classification_report(
        y_test_w, y_pred_high_noise,
        target_names=CLASSES, output_dict=True, zero_division=0,
    )
    recall_rows = [
        {"class": cls, "recall_high_noise": report[cls]["recall"],
         "precision_high_noise": report[cls]["precision"]}
        for cls in CLASSES
    ]
    df_recall = pd.DataFrame(recall_rows)
    recall_path = os.path.join(RESULTS_DIR, "failure_class_recall_high_noise.csv")
    df_recall.to_csv(recall_path, index=False)
    print(f"Saved: {recall_path}")
    print("\nPer-class recall at highest noise level:")
    print(df_recall.to_string(index=False))

    plt.close("all")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Experiment B: Data-efficiency learning curve
# ─────────────────────────────────────────────────────────────────────────────

def exp_learning_curve(X_train_w, y_train_w, X_test_w, y_test_w):
    print("\n" + "="*60)
    print("Experiment B — Data-efficiency (learning curve)")
    print("="*60)

    X_feat_tr_full = extract_features(X_train_w)
    X_feat_te      = extract_features(X_test_w)

    rows = []
    for frac in TRAIN_FRACS:
        if frac >= 1.0:
            X_sub, y_sub = X_feat_tr_full, y_train_w
        else:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=1-frac, random_state=SEED)
            sub_idx, _ = next(sss.split(X_feat_tr_full, y_train_w))
            X_sub = X_feat_tr_full[sub_idx]
            y_sub = y_train_w[sub_idx]

        n_samples = len(y_sub)
        model = get_all_baselines(pca_components=100, include_boosting=False)[PROBE_MODEL]
        model.fit(X_sub, y_sub)
        y_pred = model.predict(X_feat_te)
        acc = accuracy_score(y_test_w, y_pred)
        f1  = f1_score(y_test_w, y_pred, average="macro", zero_division=0)
        print(f"  frac={frac:.0%}  n={n_samples:5d}  acc={acc:.3f}  macro-F1={f1:.3f}")
        rows.append({"train_frac": frac, "n_train_samples": n_samples,
                     "accuracy": acc, "macro_f1": f1})

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "failure_learning_curve.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # Plot learning curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax2 = ax.twiny()
    ax.plot(df["n_train_samples"], df["accuracy"],  "o-", label="Accuracy",  color="#2196F3")
    ax.plot(df["n_train_samples"], df["macro_f1"],  "s--", label="Macro-F1", color="#FF5722")
    ax.axhline(1/len(CLASSES), color="grey", lw=1, ls=":", label="Chance level")
    ax.set_xlabel("Number of training windows")
    ax.set_ylabel("Score")
    ax.set_title(f"{PROBE_MODEL} — Learning curve (NTU-Fi HAR, clean test set)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Secondary x-axis showing fraction
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(df["n_train_samples"].tolist())
    ax2.set_xticklabels([f"{f:.0%}" for f in df["train_frac"].tolist()])
    ax2.set_xlabel("Fraction of training data")

    plt.tight_layout()
    path_lc = os.path.join(RESULTS_DIR, "failure_learning_curve.png")
    fig.savefig(path_lc, dpi=150)
    print(f"Saved: {path_lc}")
    plt.close("all")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading processed arrays …")
    X_train, y_train = load_cached(PROCESSED_DIR, "train")
    X_test,  y_test  = load_cached(PROCESSED_DIR, "test")

    print("Applying sliding window (window=100, stride=50) …")
    X_train_w, y_train_w = sliding_window(X_train, y_train, window=100, stride=50)
    X_test_w,  y_test_w  = sliding_window(X_test,  y_test,  window=100, stride=50)
    print(f"  Train windows: {X_train_w.shape}  Test windows: {X_test_w.shape}")

    df_noise = exp_noise_robustness(X_train_w, y_train_w, X_test_w, y_test_w)
    df_lc    = exp_learning_curve(X_train_w, y_train_w, X_test_w, y_test_w)

    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"\nA. Clean accuracy:  {df_noise[df_noise['noise_sigma']==0.0]['accuracy'].item():.3f}")
    print(f"   High-noise acc:  {df_noise[df_noise['noise_sigma']==NOISE_LEVELS[-1]]['accuracy'].item():.3f}")
    print(f"   Degradation:     "
          f"{df_noise[df_noise['noise_sigma']==0.0]['accuracy'].item() - df_noise[df_noise['noise_sigma']==NOISE_LEVELS[-1]]['accuracy'].item():.3f}")
    print(f"\nB. 10% data acc:   {df_lc[df_lc['train_frac']==0.10]['accuracy'].item():.3f}")
    print(f"   Full data acc:   {df_lc[df_lc['train_frac']==1.00]['accuracy'].item():.3f}")

    print("\nDone. See results/ for all outputs.")


if __name__ == "__main__":
    main()
