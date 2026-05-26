"""CSI signal processing utilities.

The NTU-Fi HAR dataset ships pre-computed CSI amplitude (the 'CSIamp' key in
each .mat file).  These helpers exist for completeness and for any pipeline
that starts from raw complex-valued CSI (e.g. ESP32 or Intel 5300 captures).

References
----------
- Xie et al. (2015). Precise Power Delay Profiling with Commodity Wi-Fi.
  ACM MobiCom. (Phase sanitization via linear regression across subcarriers.)
- Yang et al. (2023). SenseFi benchmark.
  https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark
"""

import numpy as np


# ── Amplitude ─────────────────────────────────────────────────────────────────

def complex_to_amplitude(csi_complex: np.ndarray) -> np.ndarray:
    """Extract amplitude from complex-valued CSI.

    Parameters
    ----------
    csi_complex:
        Complex CSI array of any shape (e.g. from raw Intel 5300 captures).

    Returns
    -------
    np.ndarray
        Absolute value (amplitude), same shape, dtype float32.
    """
    return np.abs(csi_complex).astype(np.float32)


# ── Phase sanitization ────────────────────────────────────────────────────────

def sanitize_phase(phase: np.ndarray, subcarrier_axis: int = -2) -> np.ndarray:
    """Remove hardware-induced phase distortions via linear detrending.

    Carrier frequency offset (CFO) and sampling frequency offset (SFO) impose
    a linear trend across subcarriers that is not related to human activity.
    This function unwraps the phase and subtracts the least-squares linear fit,
    following the standard approach from Xie et al. (2015).

    Parameters
    ----------
    phase:
        Raw phase array in radians.  Expected shape is
        ``(..., n_subcarriers, n_time)`` — the subcarrier axis is ``-2`` by
        default, matching the ``(antennas, subcarriers, time)`` layout of the
        NTU-Fi data.
    subcarrier_axis:
        Axis index of the subcarrier dimension.

    Returns
    -------
    np.ndarray
        Sanitized phase, same shape as input, dtype float32.
    """
    unwrapped = np.unwrap(phase, axis=subcarrier_axis)

    # Move subcarrier axis to second-to-last position for vectorised fitting
    unwrapped = np.moveaxis(unwrapped, subcarrier_axis, -2)
    original_shape = unwrapped.shape
    n_sub = original_shape[-2]
    n_time = original_shape[-1]

    # Flatten all leading dimensions → (batch, n_sub, n_time)
    flat = unwrapped.reshape(-1, n_sub, n_time)

    subcarrier_idx = np.arange(n_sub, dtype=np.float32)
    A = np.column_stack([subcarrier_idx, np.ones(n_sub)])  # (n_sub, 2)

    sanitized = np.empty_like(flat)
    for b in range(flat.shape[0]):
        # Fit linear model: A @ [slope, intercept] ≈ flat[b, :, t] for each t
        coeffs, _, _, _ = np.linalg.lstsq(A, flat[b], rcond=None)  # (2, n_time)
        trend = A @ coeffs  # (n_sub, n_time)
        sanitized[b] = flat[b] - trend

    sanitized = sanitized.reshape(original_shape)
    sanitized = np.moveaxis(sanitized, -2, subcarrier_axis)
    return sanitized.astype(np.float32)


# ── Normalisation ─────────────────────────────────────────────────────────────

def per_sample_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a CSI sample to zero mean and unit variance.

    This is an alternative to the dataset-level z-score applied in
    :func:`src.data.loader.load_split`.  It can improve performance when
    samples from different environments have very different global amplitude
    levels (cross-room generalization).

    Parameters
    ----------
    x:
        CSI amplitude array.  Can be a single sample
        ``(antennas, subcarriers, time)`` or a batch
        ``(N, antennas, subcarriers, time)``.
    eps:
        Small constant added to the standard deviation to avoid division by
        zero on constant-valued inputs.

    Returns
    -------
    np.ndarray
        Normalized array, same shape, dtype float32.
    """
    mean = x.mean()
    std = x.std()
    return ((x - mean) / (std + eps)).astype(np.float32)


def subcarrier_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize each subcarrier independently (zero mean, unit variance).

    Useful when subcarriers have very different amplitude distributions.
    Operates on the last two axes assuming shape ``(..., n_subcarriers, n_time)``.

    Parameters
    ----------
    x:
        CSI amplitude array of shape ``(..., n_subcarriers, n_time)``.
    eps:
        Numerical stability constant.

    Returns
    -------
    np.ndarray
        Per-subcarrier normalized array, same shape, dtype float32.
    """
    x = x.astype(np.float32)
    # Mean and std across the time axis (last axis) per subcarrier
    mean = x.mean(axis=-1, keepdims=True)  # (..., n_sub, 1)
    std = x.std(axis=-1, keepdims=True)    # (..., n_sub, 1)
    return (x - mean) / (std + eps)


# ── Amplitude smoothing ───────────────────────────────────────────────────────

def moving_average(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply a causal moving-average filter along the time axis (last axis).

    Reduces high-frequency noise in CSI amplitude traces before feature
    extraction or model input.

    Parameters
    ----------
    x:
        CSI amplitude array of shape ``(..., n_time)``.
    window:
        Smoothing window length in samples.

    Returns
    -------
    np.ndarray
        Smoothed array, same shape, dtype float32.
    """
    if window <= 1:
        return x.astype(np.float32)

    kernel = np.ones(window, dtype=np.float32) / window
    original_shape = x.shape
    flat = x.reshape(-1, original_shape[-1])  # (batch, time)

    smoothed = np.array(
        [np.convolve(row, kernel, mode='same') for row in flat],
        dtype=np.float32,
    )
    return smoothed.reshape(original_shape)
