"""Time-domain statistical features extracted per (antenna, subcarrier) pair.

Input shape : (N, 3, 114, T)  — T is window length (100 by default)
Output shape: (N, 3 * 114 * N_STATS)  →  (N, 2052) with N_STATS = 6

Features computed for each of the 342 antenna×subcarrier time-series:
    mean, standard deviation, minimum, maximum, skewness, kurtosis
"""

import numpy as np
from scipy.stats import skew, kurtosis

N_STATS = 6  # features per (antenna, subcarrier) pair


def extract(X: np.ndarray) -> np.ndarray:
    """Extract time-domain statistical features.

    Parameters
    ----------
    X : np.ndarray, shape (N, antennas, subcarriers, time)

    Returns
    -------
    np.ndarray of float32, shape (N, antennas * subcarriers * N_STATS)
    """
    N, A, S, T = X.shape
    # (N, A*S, T) — vectorise over all antenna-subcarrier pairs
    x = X.reshape(N, A * S, T)

    mean_ = x.mean(axis=-1)                  # (N, 342)
    std_  = x.std(axis=-1)                   # (N, 342)
    min_  = x.min(axis=-1)                   # (N, 342)
    max_  = x.max(axis=-1)                   # (N, 342)
    skew_ = skew(x, axis=-1)                 # (N, 342)
    kurt_ = kurtosis(x, axis=-1)             # (N, 342)

    # Stack → (N, 342, 6) → flatten → (N, 2052)
    features = np.stack([mean_, std_, min_, max_, skew_, kurt_], axis=-1)
    return features.reshape(N, -1).astype(np.float32)
