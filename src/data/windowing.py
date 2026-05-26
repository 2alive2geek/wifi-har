"""Sliding-window segmentation for CSI samples.

Why windowing?
--------------
Each NTU-Fi HAR sample covers ~2 seconds of activity (500 time steps at ~250 Hz).
Sliding-window segmentation:
  1. Increases the effective training set size (each 500-step sample yields ~8 windows).
  2. Makes the CNN input a fixed, shorter temporal context — easier to learn local
     motion patterns (e.g. a single stride, one punch).
  3. Allows the model to be applied to streaming data at inference time.

Default parameters
------------------
  window : 100 time steps  ≈ 0.4 seconds of activity
  stride :  50 time steps  ≈ 0.2 seconds  →  50 % overlap

With these defaults, one 500-step sample produces 9 windows:
  floor((500 - 100) / 50) + 1 = 9
"""

from typing import Tuple

import numpy as np


def sliding_window(
    X: np.ndarray,
    y: np.ndarray,
    window: int = 100,
    stride: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply sliding-window segmentation along the time axis of CSI data.

    Parameters
    ----------
    X:
        CSI amplitude array of shape ``(N, antennas, subcarriers, time)``.
    y:
        Integer class labels of shape ``(N,)``.
    window:
        Number of time steps per window.
    stride:
        Step size between consecutive windows (< window means overlap).

    Returns
    -------
    X_win : np.ndarray, shape ``(M, antennas, subcarriers, window)``
        Windowed samples.  M = N × n_windows_per_sample.
    y_win : np.ndarray, shape ``(M,)``
        Label for each window — same as the parent sample's label.

    Raises
    ------
    ValueError
        If *window* is larger than the time dimension of *X*, or if *stride* < 1.
    """
    if X.ndim != 4:
        raise ValueError(
            f"X must be 4-D (N, antennas, subcarriers, time), got shape {X.shape}"
        )
    n_samples, n_ant, n_sub, n_time = X.shape

    if window > n_time:
        raise ValueError(
            f"window ({window}) is larger than the time dimension ({n_time})."
        )
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")

    # Compute number of windows per sample
    n_windows = (n_time - window) // stride + 1

    # Pre-allocate output arrays
    M = n_samples * n_windows
    X_win = np.empty((M, n_ant, n_sub, window), dtype=X.dtype)
    y_win = np.empty(M, dtype=y.dtype)

    out_idx = 0
    for i in range(n_samples):
        for w in range(n_windows):
            t_start = w * stride
            t_end = t_start + window
            X_win[out_idx] = X[i, :, :, t_start:t_end]
            y_win[out_idx] = y[i]
            out_idx += 1

    return X_win, y_win


def window_stats(n_time: int, window: int, stride: int) -> dict:
    """Return a summary of windowing parameters without processing any data.

    Useful for quickly verifying the chosen settings before loading a large
    dataset.

    Parameters
    ----------
    n_time:
        Length of the time axis of the source array.
    window:
        Window size in time steps.
    stride:
        Stride in time steps.

    Returns
    -------
    dict with keys: n_windows, expansion_factor, window_seconds, stride_seconds,
    coverage_seconds.  Timing assumes 250 Hz sampling rate after 4x downsampling.
    """
    SAMPLE_RATE_HZ = 250.0  # after 4x downsampling of original 1000 Hz
    n_windows = (n_time - window) // stride + 1
    return {
        "n_windows_per_sample": n_windows,
        "expansion_factor": n_windows,
        "window_seconds": window / SAMPLE_RATE_HZ,
        "stride_seconds": stride / SAMPLE_RATE_HZ,
        "coverage_seconds": n_time / SAMPLE_RATE_HZ,
    }
