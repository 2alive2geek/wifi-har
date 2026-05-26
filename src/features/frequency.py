"""Frequency-domain features extracted per (antenna, subcarrier) pair via FFT.

Input shape : (N, 3, 114, T)
Output shape: (N, 3 * 114 * (top_k + 1))  →  (N, 2052) for top_k = 5

Features per time-series:
    - Magnitudes of the top-K FFT bins  (dominant oscillation strengths)
    - Normalised index of the dominant frequency bin (dominant motion rate)
"""

import numpy as np


def extract(X: np.ndarray, top_k: int = 5) -> np.ndarray:
    """Extract frequency-domain features via one-sided FFT.

    Parameters
    ----------
    X     : np.ndarray, shape (N, antennas, subcarriers, time)
    top_k : int
        Number of highest-magnitude frequency bins to retain per series.

    Returns
    -------
    np.ndarray of float32, shape (N, antennas * subcarriers * (top_k + 1))
    """
    N, A, S, T = X.shape
    x = X.reshape(N, A * S, T)  # (N, 342, T)

    # One-sided FFT magnitudes; drop DC component (index 0)
    fft_mag = np.abs(np.fft.rfft(x, axis=-1))[:, :, 1:]  # (N, 342, T//2)
    n_bins = fft_mag.shape[-1]

    # Top-K bin magnitudes (sorted ascending, take last K)
    top_k_idx = np.argsort(fft_mag, axis=-1)[:, :, -top_k:]   # (N, 342, K)
    top_k_mag = np.take_along_axis(fft_mag, top_k_idx, axis=-1)  # (N, 342, K)

    # Normalised dominant frequency index  ∈ [0, 1]
    dom_freq = fft_mag.argmax(axis=-1).astype(np.float32) / n_bins  # (N, 342)

    # Concatenate top-K mags + dominant freq → (N, 342, K+1) → (N, 342*(K+1))
    features = np.concatenate(
        [top_k_mag, dom_freq[:, :, np.newaxis]], axis=-1
    )
    return features.reshape(N, -1).astype(np.float32)
