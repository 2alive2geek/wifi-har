"""Cross-environment generalisation evaluation on the ESP32 self-collected dataset.

Because the ESP32 recordings come from a single room without explicit session IDs,
cross-environment generalisation is simulated with two proxy strategies:

  1. Stratified K-Fold (k=5)  — "leave-one-session-out" proxy.
  2. Stratified Hold-Out (25 %) — "held-out user group" proxy.

Both are compared against a reference in-domain split (80/20 stratified hold-out
trained on 75 % data) to quantify the generalisation gap.

Run from the project root:
    python experiments/run_esp32_cross_env.py [--data-root <path>]

Outputs (written to results/):
    esp32_cross_env_results.csv        — accuracy + F1 for every strategy × model
    esp32_cross_env_comparison.png     — grouped bar chart: in-domain vs cross-env
    esp32_cross_env_kfold_folds.png    — per-fold accuracy ribbon
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.esp32_loader import load_esp32_dataset, CLASSES, N_CLASSES
from src.features.pipeline import extract_esp32_features
from src.models.baselines import get_all_baselines

RESULTS_DIR = "results"
DEFAULT_DATA_ROOT = "wifi_sensing_esp32/python/data/recordings"
K_FOLDS = 5
HOLD_OUT_FRAC = 0.25
SEED = 42
EVAL_MODELS = ["kNN", "LogReg", "RandomForest", "SVM", "XGBoost", "CatBoost"]


def _scores(y_true, y_pred):
    return (
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
    )


def fresh_models():
    m = get_all_baselines(pca_components=50, include_boosting=True)
    return {k: v for k, v in m.items() if k in EVAL_MODELS}


def eval_indomain(X_feat, y):
    """80/20 stratified split as in-domain reference."""
    print("\n── In-domain baseline (80/20 stratified split) ───────────────────")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, te_idx = next(sss.split(X_feat, y))
    rows = []
    for name, pipe in fresh_models().items():
        pipe.fit(X_feat[tr_idx], y[tr_idx])
        acc, f1 = _scores(y[te_idx], pipe.predict(X_feat[te_idx]))
        print(f"  {name:>14}  acc={acc:.3f}  macro-F1={f1:.3f}")
        rows.append({"model": name, "strategy": "In-Domain", "accuracy": acc, "macro_f1": f1})
    return rows


def eval_kfold(X_feat, y):
    """Stratified K-fold cross-env evaluation."""
    print(f"\n── Stratified {K_FOLDS}-Fold (simulated LOLO) ─────────────────────")
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    fold_accs = {name: [] for name in EVAL_MODELS if name in fresh_models()}
    model_names = list(fold_accs.keys())

    for fold_i, (tr_idx, val_idx) in enumerate(skf.split(X_feat, y), 1):
        print(f"  Fold {fold_i}/{K_FOLDS}", end=" ", flush=True)
        for name, pipe in fresh_models().items():
            if name not in fold_accs:
                continue
            pipe.fit(X_feat[tr_idx], y[tr_idx])
            acc, _ = _scores(y[val_idx], pipe.predict(X_feat[val_idx]))
            fold_accs[name].append(acc)
        print()

    rows = []
    for name in model_names:
        accs = fold_accs[name]
        f1s = []
        for tr_idx, val_idx in skf.split(X_feat, y):
            models_tmp = fresh_models()
            models_tmp[name].fit(X_feat[tr_idx], y[tr_idx])
            f1s.append(f1_score(y[val_idx], models_tmp[name].predict(X_feat[val_idx]),
                                average="macro", zero_division=0))
        acc_mean, acc_std, f1_mean = np.mean(accs), np.std(accs), np.mean(f1s)
        print(f"  {name:>14}  acc={acc_mean:.3f}±{acc_std:.3f}  macro-F1={f1_mean:.3f}")
        rows.append({"model": name, "strategy": f"KFold-{K_FOLDS}",
                     "accuracy": round(acc_mean, 4), "macro_f1": round(f1_mean, 4),
                     "acc_std": round(acc_std, 4)})
    return rows, fold_accs


def eval_holdout(X_feat, y):
    """25% stratified hold-out cross-env evaluation."""
    print(f"\n── Stratified Hold-Out ({int(HOLD_OUT_FRAC*100)}%) ─────────────────────────")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=HOLD_OUT_FRAC, random_state=SEED)
    tr_idx, te_idx = next(sss.split(X_feat, y))
    rows = []
    for name, pipe in fresh_models().items():
        pipe.fit(X_feat[tr_idx], y[tr_idx])
        acc, f1 = _scores(y[te_idx], pipe.predict(X_feat[te_idx]))
        print(f"  {name:>14}  acc={acc:.3f}  macro-F1={f1:.3f}")
        rows.append({"model": name, "strategy": f"HoldOut-{int(HOLD_OUT_FRAC*100)}%",
                     "accuracy": acc, "macro_f1": f1})
    return rows


def plot_comparison(df, save_path):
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
    ax.set_title("Cross-Environment Generalisation — ESP32 CSI\n"
                 "(In-Domain vs Simulated LOLO vs Simulated LOSO)")
    ax.legend()
    ax.axhline(1.0, color="grey", lw=0.5, ls="--")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")


def plot_kfold_ribbon(fold_accs, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    folds = list(range(1, K_FOLDS + 1))
    for name, accs in fold_accs.items():
        ax.plot(folds, accs, marker="o", label=name)
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Stratified {K_FOLDS}-Fold per-fold accuracy — ESP32 CSI")
    ax.set_xticks(folds)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")


def main(data_root: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Loading ESP32 dataset from: {data_root}")
    X, y = load_esp32_dataset(data_root, window=100, stride=25, normalize=True)
    print(f"  Loaded: {X.shape}  classes: {CLASSES}")

    print("Extracting features …")
    X_feat = extract_esp32_features(X)
    print(f"  Feature shape: {X_feat.shape}")

    all_rows = []
    all_rows += eval_indomain(X_feat, y)
    kfold_rows, fold_accs = eval_kfold(X_feat, y)
    all_rows += kfold_rows
    all_rows += eval_holdout(X_feat, y)

    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(RESULTS_DIR, "esp32_cross_env_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    print(df.to_string(index=False))

    print("\n── Generalisation Gap ─────────────────────────────────────────────")
    indomain = df[df["strategy"] == "In-Domain"].set_index("model")["accuracy"]
    for strat in [f"KFold-{K_FOLDS}", f"HoldOut-{int(HOLD_OUT_FRAC*100)}%"]:
        subset = df[df["strategy"] == strat].set_index("model")["accuracy"]
        print(f"\n  {strat}")
        for m in [n for n in EVAL_MODELS if n in indomain and n in subset]:
            print(f"    {m:>14}  gap={indomain[m] - subset[m]:+.3f}")

    plot_comparison(df, os.path.join(RESULTS_DIR, "esp32_cross_env_comparison.png"))
    plot_kfold_ribbon(fold_accs, os.path.join(RESULTS_DIR, "esp32_cross_env_kfold_folds.png"))
    plt.close("all")
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    main(args.data_root)
