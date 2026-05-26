#!/usr/bin/env python3
"""
run_esp32_train.py – Train & evaluate the lightweight ESP32 CNN.

Because the dataset is small (~88 recordings, ~792 windows after windowing),
we use Stratified K-Fold cross-validation (default k=5) to get a stable
accuracy estimate, then do a final retrain on ALL data and save the checkpoint.

Usage
-----
    python experiments/run_esp32_train.py
    python experiments/run_esp32_train.py --epochs 80 --batch 32 --k 5
    python experiments/run_esp32_train.py --data-root wifi_sensing_esp32/python/data/recordings
    python experiments/run_esp32_train.py --no-cv      # single train/val split only

Outputs
-------
    checkpoints/esp32_cnn_best.pt   – best final model
    results/esp32_cv_results.csv    – per-fold metrics
    results/esp32_confusion.png     – confusion matrix on hold-out fold
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Resolve project root (works from any cwd)
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from src.data.esp32_loader import (
    CLASSES, N_CLASSES, compute_dataset_stats, load_esp32_dataset
)
from src.models.esp32_cnn import ESP32_CNN, make_esp32_loaders


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ESP32 CSI CNN")
    p.add_argument("--data-root", default="wifi_sensing_esp32/python/data/recordings",
                   help="Path to the recordings folder")
    p.add_argument("--window",   type=int, default=100)
    p.add_argument("--stride",   type=int, default=25)
    p.add_argument("--epochs",   type=int, default=80)
    p.add_argument("--batch",    type=int, default=32)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--dropout",  type=float, default=0.4)
    p.add_argument("--patience", type=int, default=15,
                   help="Early-stopping patience (val-loss epochs)")
    p.add_argument("--k",        type=int, default=5,
                   help="Number of CV folds")
    p.add_argument("--no-cv",    action="store_true",
                   help="Skip k-fold CV; use simple 80/20 split")
    p.add_argument("--seed",     type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
#  Training helpers
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Return (avg_loss, accuracy)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        correct    += (logits.argmax(1) == y_batch).sum().item()
        n          += len(y_batch)
    return total_loss / n, correct / n


def train_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    ckpt_path: Path,
) -> dict:
    """Train for one CV fold (or final full train). Returns metrics dict."""
    train_dl, val_dl = make_esp32_loaders(
        X_tr, y_tr, X_val, y_val, batch=args.batch, augment=True
    )

    model     = ESP32_CNN(n_classes=N_CLASSES, window=args.window, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    best_val_loss = float("inf")
    best_val_acc  = 0.0
    patience_cnt  = 0
    history       = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        t0        = time.time()
        tr_loss   = train_one_epoch(model, train_dl, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_dl, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc  = val_acc
            torch.save(model.state_dict(), ckpt_path)
            patience_cnt = 0
        else:
            patience_cnt += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{args.epochs}  "
                f"train={tr_loss:.4f}  val={val_loss:.4f}  "
                f"val_acc={val_acc*100:.1f}%  "
                f"({time.time()-t0:.1f}s)"
            )

        if patience_cnt >= args.patience:
            print(f"  Early stop at epoch {epoch}")
            break

    return {"best_val_loss": best_val_loss, "best_val_acc": best_val_acc, "history": history}


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main() -> None:
    import csv
    from sklearn.model_selection import StratifiedKFold, train_test_split

    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"Device: {device}")

    # Resolve data root relative to project root
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = _ROOT / data_root
    if not data_root.exists():
        sys.exit(f"Data root not found: {data_root}")

    # --- Load dataset -------------------------------------------------------
    print("\nLoading ESP32 dataset …")
    X, y = load_esp32_dataset(
        data_root,
        window=args.window,
        stride=args.stride,
        normalize=True,
    )
    mean, std = compute_dataset_stats(X)

    print(f"  X shape: {X.shape}  y shape: {y.shape}")
    print(f"  Global stats: mean={mean:.4f}  std={std:.4f}")
    for i, cls in enumerate(CLASSES):
        print(f"  class {i} ({cls:8s}): {(y==i).sum()} windows")

    # Ensure checkpoints / results dirs exist
    ckpt_dir    = _ROOT / "checkpoints"
    results_dir = _ROOT / "results"
    ckpt_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    final_ckpt = ckpt_dir / "esp32_cnn_best.pt"

    # --- Cross-validation ---------------------------------------------------
    fold_results = []

    if not args.no_cv:
        print(f"\nRunning {args.k}-fold stratified CV …")
        skf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=args.seed)

        for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\n--- Fold {fold_idx+1}/{args.k} "
                  f"(train={len(tr_idx)}, val={len(val_idx)}) ---")
            ckpt_fold = ckpt_dir / f"esp32_cnn_fold{fold_idx+1}.pt"
            res = train_fold(
                X[tr_idx], y[tr_idx],
                X[val_idx], y[val_idx],
                args, device, ckpt_fold,
            )
            fold_results.append({
                "fold": fold_idx + 1,
                "val_acc": res["best_val_acc"],
                "val_loss": res["best_val_loss"],
            })
            print(f"  Fold {fold_idx+1} best val_acc = {res['best_val_acc']*100:.2f}%")

        # Save CV summary
        csv_path = results_dir / "esp32_cv_results.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["fold", "val_acc", "val_loss"])
            writer.writeheader()
            writer.writerows(fold_results)

        accs = [r["val_acc"] for r in fold_results]
        print(f"\nCV summary: mean={np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%")

    # --- Final retrain on all data ------------------------------------------
    print("\nFinal retrain on ALL data (80 / 20 split for reference) …")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=args.seed
    )
    res_final = train_fold(X_tr, y_tr, X_val, y_val, args, device, final_ckpt)
    print(f"  Final model val_acc = {res_final['best_val_acc']*100:.2f}%")
    print(f"  Checkpoint saved → {final_ckpt}")

    # --- Confusion matrix on the 20% hold-out  ------------------------------
    from src.evaluation.metrics import plot_confusion
    import torch

    model = ESP32_CNN(n_classes=N_CLASSES, window=args.window, dropout=0.0).to(device)
    model.load_state_dict(torch.load(final_ckpt, map_location=device))
    model.eval()

    X_val_t = torch.from_numpy(X_val).to(device)
    with torch.no_grad():
        y_pred = model(X_val_t).argmax(1).cpu().numpy()

    fig = plot_confusion(y_val, y_pred, CLASSES, title="ESP32 CNN – Hold-out")
    fig_path = results_dir / "esp32_confusion.png"
    fig.savefig(fig_path, bbox_inches="tight", dpi=150)
    print(f"  Confusion matrix → {fig_path}")

    # Save dataset stats for live inference
    stats_path = ckpt_dir / "esp32_stats.npz"
    np.savez(stats_path, mean=np.array(mean), std=np.array(std))
    print(f"  Normalisation stats → {stats_path}")


if __name__ == "__main__":
    main()
