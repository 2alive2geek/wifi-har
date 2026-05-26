"""
esp32_cnn.py – Lightweight CNN for ESP32 CSI activity recognition.

Input:  (batch, 1, 52, W)   — 1 antenna, 52 subcarriers, W time steps
Output: (batch, N_CLASSES)  — raw logits

Architecture (≈ 40 k parameters, appropriate for small dataset):
  Conv(1→16, 3×7) + BN + ReLU → MaxPool(2,2)   → (16, 26, W//2)
  Conv(16→32, 3×5) + BN + ReLU → MaxPool(2,2)  → (32, 13, W//4)
  Conv(32→64, 3×3) + BN + ReLU                  → (64, 13, W//4)
  AdaptiveAvgPool(1,1)          → (64, 1, 1)
  Flatten → Dropout(0.4) → Linear(64 → N_CLASSES)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
#  Model
# ---------------------------------------------------------------------------

class ESP32_CNN(nn.Module):
    """Lightweight 2-D CNN for (batch, 1, 52, W) CSI amplitude input."""

    def __init__(self, n_classes: int = 5, window: int = 100, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1 – capture wide frequency patterns
            nn.Conv2d(1, 16, kernel_size=(3, 7), padding=(1, 3), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),          # → (16, 26, W//2)

            # Block 2
            nn.Conv2d(16, 32, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),          # → (32, 13, W//4)

            # Block 3 – deepen without losing spatial info
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),              # → (64, 1, 1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
#  Dataset wrapper
# ---------------------------------------------------------------------------

class ESP32Dataset(Dataset):
    """Wraps (X, y) numpy arrays with optional amplitude jitter augmentation."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        noise_std: float = 0.05,
    ):
        """
        Parameters
        ----------
        X         : float32 (N, 1, 52, W)
        y         : int64   (N,)
        augment   : if True add Gaussian noise during __getitem__
        noise_std : std of the additive Gaussian noise (in normalised units)
        """
        self.X         = torch.from_numpy(X)
        self.y         = torch.from_numpy(y)
        self.augment   = augment
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        if self.augment:
            x = x + torch.randn_like(x) * self.noise_std
        return x, self.y[idx]


def make_esp32_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch: int = 32,
    augment: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Return (train_loader, val_loader)."""
    train_ds = ESP32Dataset(X_train, y_train, augment=augment)
    val_ds   = ESP32Dataset(X_val,   y_val,   augment=False)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True,  drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch, shuffle=False)
    return train_dl, val_dl
