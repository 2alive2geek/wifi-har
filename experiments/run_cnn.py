"""Train and evaluate the CSI-CNN on the NTU-Fi HAR dataset.

Run from the project root:
    python experiments/run_cnn.py [--epochs 50] [--batch 64] [--lr 1e-3]

Outputs (written to results/):
    cnn_training_curves.png    — loss + accuracy over epochs
    confusion_cnn.png          — normalised confusion matrix (test set)
    cnn_results.txt            — final metrics

Checkpoints (written to checkpoints/):
    cnn_best.pt                — weights of the best validation-accuracy epoch
"""

import argparse
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# ── Make src importable from project root ─────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_cached, CLASSES
from src.data.windowing import sliding_window
from src.evaluation.metrics import evaluate, plot_confusion, inference_latency_ms
from src.models.cnn_model import CSI_CNN, make_loaders

RESULTS_DIR  = os.path.join("results")
CKPT_DIR     = os.path.join("checkpoints")
PROCESSED_DIR = os.path.join("data", "processed")

N_CLASSES = 6


# ── Training utilities ────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y_batch)
            correct    += (logits.argmax(1) == y_batch).sum().item()
            total      += len(y_batch)
    return total_loss / total, correct / total


def train_cnn(
    model, train_loader, val_loader,
    n_epochs: int, lr: float, device,
    patience: int = 10,
):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    wait = 0

    for epoch in range(1, n_epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        elapsed = time.perf_counter() - t0
        print(f"Epoch {epoch:03d}/{n_epochs}  "
              f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
              f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}  "
              f"({elapsed:.1f}s)")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            wait = 0
            os.makedirs(CKPT_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, "cnn_best.pt"))
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}  (best val_acc={best_val_acc:.4f})")
                break

    return history, best_val_acc


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, labels = [], []
    for X_batch, y_batch in loader:
        logits = model(X_batch.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(y_batch.numpy())
    return np.concatenate(preds), np.concatenate(labels)


def plot_curves(history: dict, save_path: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"],   label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"],   label="Val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train CSI-CNN on NTU-Fi HAR")
    p.add_argument("--epochs",    type=int,   default=50)
    p.add_argument("--batch",     type=int,   default=64)
    p.add_argument("--lr",        type=float, default=1e-3)
    p.add_argument("--patience",  type=int,   default=10)
    p.add_argument("--val_frac",  type=float, default=0.15,
                   help="Fraction of training windows to use as validation set")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── 1. Load & window ──────────────────────────────────────────────────────
    print("Loading data …")
    X_train, y_train = load_cached(PROCESSED_DIR, "train")
    X_test,  y_test  = load_cached(PROCESSED_DIR, "test")

    print("Applying windowing …")
    X_tr_w, y_tr_w = sliding_window(X_train, y_train, window=100, stride=50)
    X_te_w, y_te_w = sliding_window(X_test,  y_test,  window=100, stride=50)
    print(f"  Train windows: {X_tr_w.shape}  Test windows: {X_te_w.shape}")

    # ── 2. Validation split from training windows ─────────────────────────────
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_w, y_tr_w,
        test_size=args.val_frac,
        stratify=y_tr_w,
        random_state=42,
    )
    print(f"  Training: {X_tr.shape}  Validation: {X_val.shape}")

    # ── 3. DataLoaders ────────────────────────────────────────────────────────
    # num_workers=0 is safest on Windows; increase on Linux if I/O is a bottleneck
    train_loader, val_loader = make_loaders(
        X_tr, y_tr, X_val, y_val,
        batch_size=args.batch, num_workers=0,
    )
    # Dedicated test loader (no shuffling)
    from torch.utils.data import DataLoader
    from src.models.cnn_model import CSIDataset
    test_loader = DataLoader(
        CSIDataset(X_te_w, y_te_w),
        batch_size=args.batch * 2, shuffle=False, num_workers=0,
    )

    # ── 4. Model ──────────────────────────────────────────────────────────────
    model = CSI_CNN(n_classes=N_CLASSES, dropout=0.5).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: CSI_CNN  |  trainable params: {total_params:,}")

    # ── 5. Train ──────────────────────────────────────────────────────────────
    print(f"\nTraining for up to {args.epochs} epochs "
          f"(lr={args.lr}, batch={args.batch}, patience={args.patience}) …\n")
    history, best_val_acc = train_cnn(
        model, train_loader, val_loader,
        n_epochs=args.epochs, lr=args.lr, device=device,
        patience=args.patience,
    )

    # ── 6. Evaluate best checkpoint on test set ───────────────────────────────
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "cnn_best.pt"),
                                     map_location=device))
    y_pred, y_true = predict(model, test_loader, device)
    metrics = evaluate(y_true, y_pred, CLASSES)

    print(f"\n{'='*60}")
    print(f"Best val accuracy : {best_val_acc:.4f}")
    print(f"Test accuracy     : {metrics['accuracy']:.4f}")
    print(f"Test macro-F1     : {metrics['macro_f1']:.4f}")
    print(f"Test weighted-F1  : {metrics['weighted_f1']:.4f}")
    print(f"\n{metrics['report']}")

    # Latency on CPU (more representative than GPU for deployment)
    cpu_model = CSI_CNN(n_classes=N_CLASSES).to("cpu")
    cpu_model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "cnn_best.pt"),
                                          map_location="cpu"))
    cpu_model.eval()
    sample_np = X_te_w[:1]

    def _cpu_predict(x):
        with torch.no_grad():
            return cpu_model(torch.from_numpy(x))

    lat_ms = inference_latency_ms(_cpu_predict, sample_np)
    print(f"CPU inference latency: {lat_ms:.2f} ms/sample")

    # ── 7. Save outputs ───────────────────────────────────────────────────────
    plot_curves(history, os.path.join(RESULTS_DIR, "cnn_training_curves.png"))
    plot_confusion(
        y_true, y_pred, CLASSES,
        title="CSI-CNN — Confusion Matrix (test set)",
        save_path=os.path.join(RESULTS_DIR, "confusion_cnn.png"),
    )
    plt.close("all")

    txt_path = os.path.join(RESULTS_DIR, "cnn_results.txt")
    with open(txt_path, "w") as f:
        f.write(f"best_val_accuracy = {best_val_acc:.6f}\n")
        f.write(f"test_accuracy     = {metrics['accuracy']:.6f}\n")
        f.write(f"test_macro_f1     = {metrics['macro_f1']:.6f}\n")
        f.write(f"test_weighted_f1  = {metrics['weighted_f1']:.6f}\n")
        f.write(f"latency_cpu_ms    = {lat_ms:.3f}\n\n")
        f.write(metrics["report"])

    print(f"\nResults saved to {RESULTS_DIR}/")
    print(f"Best checkpoint  : {CKPT_DIR}/cnn_best.pt")


if __name__ == "__main__":
    main()
