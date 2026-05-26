"""NTU-Fi HAR dataset loader.

Dataset layout:

    data/raw/NTU-Fi_HAR/
        train_amp/
            box/     *.mat
            circle/  *.mat
            clean/   *.mat
            fall/    *.mat
            run/     *.mat
            walk/    *.mat
        test_amp/
            box/     *.mat
            ...

Each .mat file contains the key 'CSIamp' with raw shape (342 elements of size 2000),
where 342 = 3 antennas × 114 subcarriers (flattened).
After 4x downsampling and reshape the working shape is (3, 114, 500):
  - axis 0 : 3 transmit-receive antenna pairs
  - axis 1 : 114 OFDM subcarriers
  - axis 2 : 500 time steps

Source: SenseFi benchmark (Yang et al., 2023)
  https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark
"""

import os
import glob
from typing import Tuple

import numpy as np
import scipy.io as sio

# class catalogue
CLASSES: list[str] = ['box', 'circle', 'clean', 'fall', 'run', 'walk']
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for c, i in CLASS_TO_IDX.items()}

# _INITIAL_FREQUENCY: float = 1000.0  # Hz, for time axis scaling if needed

# dataset-level normalization constants computed by the SenseFi benchmark
_AMP_MEAN: float = 42.3199
_AMP_STD: float = 4.9802

# Downsampling factor: raw 2000 time steps -> 500 working time steps
_DOWNSAMPLE_FACTOR: int = 4


def load_split(
    split_dir: str,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load all .mat files from one split directory.

    Parameters
    ----------
    split_dir:
        Path to a split folder, e.g. ``data/raw/NTU-Fi_HAR/train_amp``.
    normalize:
        If True, apply dataset-level z-score: ``(x - 42.3199) / 4.9802``.

    Returns
    -------
    X : np.ndarray, shape (N, 3, 114, 500), dtype float32
    y : np.ndarray, shape (N,), dtype int64

    Raises
    ------
    FileNotFoundError
        If no .mat files are found under *split_dir*.
    """
    # Use os.path.join for cross-platform compatibility
    pattern = os.path.join(split_dir, '*', '*.mat')
    mat_files = sorted(glob.glob(pattern))

    if not mat_files:
        raise FileNotFoundError(
            f"No .mat files found under '{split_dir}'.\n"
            "Download the dataset and place it at:\n"
            "  data/raw/NTU-Fi_HAR/train_amp/<class>/*.mat\n"
            "  data/raw/NTU-Fi_HAR/test_amp/<class>/*.mat"
        )
    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for path in mat_files:
        # class label is the immediate parent directory name
        class_name = os.path.basename(os.path.dirname(path))
        if class_name not in CLASS_TO_IDX:
            continue  # skip any unexpected sub-folders

        # Raw shape on disk is (342, 2000) where 342 = 3 antennas × 114 subcarriers
        raw = sio.loadmat(path)['CSIamp'].astype(np.float32)  # (342, 2000)

        # Downsample time axis: 2000 -> 500 samples
        raw = raw[:, ::_DOWNSAMPLE_FACTOR]   # (342, 500)

        # Restore antenna × subcarrier structure
        raw = raw.reshape(3, 114, 500)       # (3, 114, 500)

        # bring the whole dataset to a common scale (SenseFi benchmark normalization)
        if normalize:
            raw = (raw - _AMP_MEAN) / _AMP_STD

        X_list.append(raw)
        y_list.append(CLASS_TO_IDX[class_name])

    X = np.stack(X_list, axis=0)          # (N, 3, 114, 500)
    y = np.array(y_list, dtype=np.int64)  # (N,)

    return X, y

def load_dataset(
    raw_root: str = os.path.join('data', 'raw', 'NTU-Fi_HAR'),
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper that loads both train and test splits.

    Parameters
    ----------
    raw_root:
        Root folder of the NTU-Fi_HAR dataset.
    normalize:
        Passed through to :func:`load_split`.

    Returns
    -------
    X_train, y_train, X_test, y_test
    """
    X_train, y_train = load_split(os.path.join(raw_root, 'train_amp'), normalize)
    X_test, y_test = load_split(os.path.join(raw_root, 'test_amp'), normalize)
    return X_train, y_train, X_test, y_test

def cache_processed(
    X: np.ndarray,
    y: np.ndarray,
    out_dir: str,
    split_name: str,
) -> None:
    """Save arrays to disk as compressed NumPy files for fast reloading.

    Parameters
    ----------
    X, y:
        Feature and label arrays.
    out_dir:
        Directory to write into (created if absent).
    split_name:
        File-name prefix, e.g. ``'train'`` or ``'test'``.
    """
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f'{split_name}_X.npy'), X)
    np.save(os.path.join(out_dir, f'{split_name}_y.npy'), y)


def load_cached(out_dir: str, split_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load previously cached arrays from *out_dir*.

    Raises
    ------
    FileNotFoundError
        If the cached files do not exist.
    """
    X_path = os.path.join(out_dir, f'{split_name}_X.npy')
    y_path = os.path.join(out_dir, f'{split_name}_y.npy')
    if not os.path.exists(X_path):
        raise FileNotFoundError(
            f"Cached file not found: '{X_path}'. "
            "Run the EDA notebook or loader first to generate it."
        )
    return np.load(X_path), np.load(y_path)
