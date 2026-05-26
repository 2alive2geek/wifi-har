"""Cross-environment generalisation evaluation on the NTU-Fi HAR dataset.

Because NTU-Fi ships without explicit room / subject IDs, cross-environment
generalisation is simulated via two standard proxy strategies:

  1. Stratified K-Fold (k=5)  — "leave-one-location-out" proxy:
     each fold withholds 1/5 of the combined data as the "unseen environment".

  2. Stratified Hold-Out (20 %)  — "leave-one-subject-out" proxy:
     a fixed 20 % of combined data is held out as the "held-out user group".

Both strategies are compared against the **in-domain** baseline (the original
fixed train/test split), quantifying the generalisation gap.

Run from the project root:
    python experiments/run_cross_env.py

Outputs (written to results/):
    cross_env_results.csv          — accuracy + F1 for every strategy × model
    cross_env_comparison.png       — grouped bar chart: in-domain vs cross-env
    cross_env_kfold_folds.png      — per-fold accuracy ribbon plot
"""

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_cached, CLASSES
from src.data.windowing import sliding_window
from src.features.pipeline import extract_features
from src.models.baselines import get_all_baselines
from src.evaluation.cross_env import kfold_splits, holdout_split, standard_split

RESULTS_DIR   = "results"
PROCESSED_DIR = os.path.join("data", "processed")

# Models to benchmark (faster subset for cross-env sweeps)
EVAL_MODELS = ["kNN", "LogReg", "RandomForest", "SVM", "XGBoost", "CatBoost"]
K_FOLDS = 5
HOLD_OUT_FRAC = 0.20
SEED = 42


def _scores(y_true, y_pred):
    return (
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
    )


def eval_indomain(models, X_feat_tr, y_tr, X_feat_te, y_te):
    """Train on original train split, evaluate on original test split."""
    rows = []
    print("\n── In-domain baseline (original train / test split) ──────────────")
    for name, pipe in models.items():
        pipe.fit(X_feat_tr, y_tr)
        acc, f1 = _scores(y_te, pipe.predict(X_feat_te))
        print(f"  {name:>14}  acc={acc:.3f}  macro-F1={f1:.3f}")
        rows.append({"model": name, "strategy": "In-Domain", "accuracy": acc, "macro_f1": f1})
    return rows


def eval_kfold(models, X_feat_all, y_all):
    """Stratified K-fold cross-environment evaluation."""
    print(f"\n── Stratified {K_FOLDS}-Fold cross-env (simulated LOLO) ────────────")
    rows = []
    fold_accs = {name: [] for name in models}

    for fold_i, (X_tr, y_tr, X_val, y_val) in enumerate(
        kfold_splits(X_feat_all, y_all, k=K_FOLDS, random_state=SEED), 1
    ):
        print(f"  Fold {fold_i}/{K_FOLDS}", end=" ", flush=True)
        for name, pipe in models.items():
            pipe.fit(X_tr, y_tr)
            acc, _ = _scores(y_val, pipe.predict(X_val))
            fold_accs[name].append(acc)
        print()

    for name in models:
        accs = fold_accs[name]
        acc_mean, acc_std = np.mean(accs), np.std(accs)
        f1_vals = []
        # Recompute F1 per fold (stored separately)
        for fold_i, (X_tr, y_tr, X_val, y_val) in enumerate(
            kfold_splits(X_feat_all, y_all, k=K_FOLDS, random_state=SEED), 1
        ):
            models[name].fit(X_tr, y_tr)
            f1_vals.append(f1_score(y_val, models[name].predict(X_val),
                                    average="macro", zero_division=0))
        f1_mean = np.mean(f1_vals)
        print(f"  {name:>14}  acc={acc_mean:.3f}±{acc_std:.3f}  macro-F1={f1_mean:.3f}")
        rows.append({
            "model": name, "strategy": f"KFold-{K_FOLDS}",
            "accuracy": round(acc_mean, 4), "macro_f1": round(f1_mean, 4),
            "acc_std": round(acc_std, 4),
        })
    return rows, fold_accs


def eval_holdout(models, X_feat_all, y_all):
    """Stratified hold-out cross-environment evaluation."""
    print(f"\n── Stratified Hold-Out ({int(HOLD_OUT_FRAC*100)}% held out, simulated LOSO) ─")
    X_tr, y_tr, X_val, y_val = holdout_split(X_feat_all, y_all,
                                              test_size=HOLD_OUT_FRAC,
                                              random_state=SEED)
    rows = []
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        acc, f1 = _scores(y_val, pipe.predict(X_val))
        print(f"  {name:>14}  acc={acc:.3f}  macro-F1={f1:.3f}")
        rows.append({"model": name, "strategy": "HoldOut-20%",
                     "accuracy": acc, "macro_f1": f1})
    return rows


def plot_comparison(df, save_path):
    """Grouped bar chart: in-domain vs cross-env strategies per model."""
    strategies = df["strategy"].unique().tolist()
    model_names = df["model"].unique().tolist()

    x = np.arange(len(model_names))
    width = 0.8 / len(strategies)
    offsets = np.linspace(-(len(strategies)-1)/2, (len(strategies)-1)/2, len(strategies)) * width

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#2196F3", "#FF9800", "#4CAF50"]
    for i, (strat, color) in enumerate(zip(strategies, colors)):
        subset = df[df["strategy"] == strat].set_index("model")
        vals = [subset.loc[m, "accuracy"] if m in subset.index else 0 for m in model_names]
        errs = [subset.loc[m, "acc_std"] if ("acc_std" in subset.columns and m in subset.index)
                else 0 for m in model_names]
        bars = ax.bar(x + offsets[i], vals, width, label=strat, color=color,
                      yerr=errs if any(e > 0 for e in errs) else None,
                      capsize=3, alpha=0.85)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy")
    ax.set_title("Cross-Environment Generalisation — NTU-Fi HAR\n"
                 "(In-Domain vs Simulated LOLO vs Simulated LOSO)")
    ax.legend()
    ax.axhline(1.0, color="grey", lw=0.5, ls="--")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")


def plot_kfold_ribbon(fold_accs, save_path):
    """Per-fold accuracy lines with mean ribbon."""
    fig, ax = plt.subplots(figsize=(10, 5))
    folds = list(range(1, K_FOLDS + 1))
    for name, accs in fold_accs.items():
        ax.plot(folds, accs, marker="o", label=name)
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Stratified {K_FOLDS}-Fold per-fold accuracy — NTU-Fi HAR")
    ax.set_xticks(folds)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Load & preprocess ─────────────────────────────────────────────────────
    print("Loading processed arrays …")
    X_train, y_train = load_cached(PROCESSED_DIR, "train")
    X_test,  y_test  = load_cached(PROCESSED_DIR, "test")

    print("Applying sliding window (window=100, stride=50) …")
    X_tr_w, y_tr_w = sliding_window(X_train, y_train, window=100, stride=50)
    X_te_w, y_te_w = sliding_window(X_test,  y_test,  window=100, stride=50)

    print("Extracting features …")
    X_feat_tr = extract_features(X_tr_w)
    X_feat_te = extract_features(X_te_w)

    # Combined pool for cross-env splits
    X_feat_all = np.concatenate([X_feat_tr, X_feat_te], axis=0)
    y_all       = np.concatenate([y_tr_w,    y_te_w],    axis=0)
    print(f"  Feature shape: {X_feat_tr.shape}  Combined: {X_feat_all.shape}")

    # ── Run evaluations ───────────────────────────────────────────────────────
    # Fresh pipelines for each strategy (sklearn pipelines are stateful)
    def fresh_models():
        m = get_all_baselines(pca_components=100, include_boosting=True)
        return {k: v for k, v in m.items() if k in EVAL_MODELS}

    all_rows = []

    all_rows += eval_indomain(fresh_models(), X_feat_tr, y_tr_w, X_feat_te, y_te_w)
    kfold_rows, fold_accs = eval_kfold(fresh_models(), X_feat_all, y_all)
    all_rows += kfold_rows
    all_rows += eval_holdout(fresh_models(), X_feat_all, y_all)

    # ── Save results ──────────────────────────────────────────────────────────
    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(RESULTS_DIR, "cross_env_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    print(df.to_string(index=False))

    # ── Generalisation gap summary ────────────────────────────────────────────
    print("\n── Generalisation Gap (In-Domain accuracy − Cross-Env accuracy) ──")
    indomain = df[df["strategy"] == "In-Domain"].set_index("model")["accuracy"]
    for strat in [f"KFold-{K_FOLDS}", "HoldOut-20%"]:
        subset = df[df["strategy"] == strat].set_index("model")["accuracy"]
        print(f"\n  {strat}")
        for m in EVAL_MODELS:
            if m in indomain and m in subset:
                gap = indomain[m] - subset[m]
                print(f"    {m:>14}  gap={gap:+.3f}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_comparison(df, os.path.join(RESULTS_DIR, "cross_env_comparison.png"))
    plot_kfold_ribbon(fold_accs, os.path.join(RESULTS_DIR, "cross_env_kfold_folds.png"))
    plt.close("all")
    print("\nDone.")


if __name__ == "__main__":
    main()
