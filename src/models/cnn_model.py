"""PyTorch 2-D CNN for WiFi CSI human activity recognition.

Input:  (batch, 3, 114, 100) — antennas × subcarriers × time steps
Output: (batch, 6)           — raw logits for 6 activity classes

Architecture
------------
Block 1: Conv2d(3  → 32,  3×3, pad=1) → BN → ReLU → MaxPool(2×2)
         → (32, 57, 50)
Block 2: Conv2d(32 → 64,  3×3, pad=1) → BN → ReLU → MaxPool(2×2)
         → (64, 28, 25)
Block 3: Conv2d(64 → 128, 3×3, pad=1) → BN → ReLU → AdaptiveAvgPool(1×1)
         → (128, 1, 1)
Head:    Flatten → Dropout(0.5) → Linear(128 → n_classes)

Rationale
---------
- Treating antennas as channels lets the network learn cross-antenna
  correlations in the very first layer.
- AdaptiveAvgPool in the last block makes the network robust to small
  changes in window length at inference time.
- Bias=False in Conv layers before BatchNorm avoids redundant parameters.
"""

import torch
import torch.nn as nn


class CSI_CNN(nn.Module):
    """2-D convolutional network for CSI-based activity recognition."""

    def __init__(self, n_classes: int = 6, dropout: float = 0.5) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            # ── Block 1 ──────────────────────────────────────────────────
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ── Block 2 ──────────────────────────────────────────────────
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ── Block 3 ──────────────────────────────────────────────────
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),   # → (128, 1, 1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, 3, 114, 100)

        Returns
        -------
        torch.Tensor, shape (batch, n_classes)  — raw logits
        """
        return self.classifier(self.encoder(x))


# ── Convenience helpers ───────────────────────────────────────────────────────

class CSIDataset(torch.utils.data.Dataset):
    """Minimal PyTorch Dataset wrapping numpy CSI windows."""

    def __init__(self, X: "np.ndarray", y: "np.ndarray") -> None:  # noqa: F821
        import numpy as np
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def make_loaders(
    X_train, y_train, X_val, y_val,
    batch_size: int = 64,
    num_workers: int = 0,
):
    """Create train and validation DataLoaders.

    Parameters
    ----------
    num_workers : int
        Set >0 only on Linux/macOS (Windows multiprocessing can deadlock
        inside a notebook).
    """
    train_ds = CSIDataset(X_train, y_train)
    val_ds   = CSIDataset(X_val,   y_val)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader
