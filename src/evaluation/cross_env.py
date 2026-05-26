"""Cross-environment evaluation split generators.

Background
----------
The NTU-Fi HAR dataset ships as a single pre-defined train/test split.  It does
**not** include explicit room-ID or subject-ID metadata per recording.  This is a
common limitation of processed public WiFi sensing benchmarks.

To still evaluate cross-environment and cross-subject generalisation (as required
by the project specification), this module implements two simulation strategies:

1. **Stratified K-Fold (simulated LOLO)**
   The combined dataset is split into K folds, each fold holding out a different
   portion of the data as the "unseen environment".  This is the standard proxy
   when explicit location labels are absent.

2. **Class-Stratified Hold-Out (simulated LOSO)**
   A fixed fraction of the data (default 20 %) is held out as a "held-out user
   group", with the remainder used for training.  Stratification preserves class
   balance in both subsets.

3. **Fixed Train/Test (standard split)**
   Returns the dataset's original train/test partition — used as the in-domain
   baseline against which generalisation degradation is measured.

Usage example
-------------
>>> from src.data.loader import load_dataset
>>> from src.evaluation.cross_env import kfold_splits, holdout_split
>>>
>>> X_train, y_train, X_test, y_test = load_dataset()
>>> X_all = np.concatenate([X_train, X_test], axis=0)
>>> y_all = np.concatenate([y_train, y_test], axis=0)
>>>
>>> for fold, (X_tr, y_tr, X_val, y_val) in enumerate(kfold_splits(X_all, y_all, k=5)):
...     # train on X_tr / y_tr, evaluate on X_val / y_val
...     pass
"""

from typing import Generator, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


# ── Type alias ────────────────────────────────────────────────────────────────
Split = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
# (X_train, y_train, X_val, y_val)


# ── Standard split ────────────────────────────────────────────────────────────

def standard_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Split:
    """Return the original dataset train/test split unchanged.

    This is the in-domain baseline.  Compare all cross-environment results
    against this to quantify the generalisation gap.

    Parameters
    ----------
    X_train, y_train:
        Training partition as loaded by :func:`src.data.loader.load_dataset`.
    X_test, y_test:
        Test partition as loaded by :func:`src.data.loader.load_dataset`.

    Returns
    -------
    (X_train, y_train, X_test, y_test) — unchanged.
    """
    return X_train, y_train, X_test, y_test


# ── Simulated LOLO — Stratified K-Fold ───────────────────────────────────────

def kfold_splits(
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
) -> Generator[Split, None, None]:
    """Yield K stratified train/validation splits (simulated LOLO).

    Each fold withholds 1/K of the data as the "unseen environment" (validation)
    and trains on the remaining K-1 folds.  Stratification ensures that each
    fold contains a proportional number of samples from every class.

    Parameters
    ----------
    X:
        Full feature array, shape ``(N, ...)``.
    y:
        Integer label array, shape ``(N,)``.
    k:
        Number of folds.  Typical values: 5 or 10.
    shuffle:
        Whether to shuffle before splitting.
    random_state:
        Random seed for reproducibility.

    Yields
    ------
    (X_train, y_train, X_val, y_val) for each fold.

    Notes
    -----
    Fold size is approximately N/K samples.  With NTU-Fi HAR (1200 total
    samples) and k=5, each fold holds out ~240 samples (~40 per class).
    """
    skf = StratifiedKFold(n_splits=k, shuffle=shuffle, random_state=random_state)
    for train_idx, val_idx in skf.split(X, y):
        yield (
            X[train_idx], y[train_idx],
            X[val_idx],   y[val_idx],
        )


# ── Simulated LOSO — Stratified Hold-Out ─────────────────────────────────────

def holdout_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Split:
    """Return a single stratified hold-out split (simulated LOSO).

    A fixed fraction of the data is withheld as the "held-out user group".
    Stratification preserves class balance in both subsets.

    Parameters
    ----------
    X:
        Full feature array, shape ``(N, ...)``.
    y:
        Integer label array, shape ``(N,)``.
    test_size:
        Fraction of data to hold out.  Default 0.20 (20 %).
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    (X_train, y_train, X_holdout, y_holdout)
    """
    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, holdout_idx = next(sss.split(X, y))
    return (
        X[train_idx],    y[train_idx],
        X[holdout_idx],  y[holdout_idx],
    )


# ── Generalisation gap helper ─────────────────────────────────────────────────

def generalisation_gap(
    in_domain_score: float,
    cross_env_score: float,
) -> dict:
    """Compute the generalisation gap between in-domain and cross-env accuracy.

    Parameters
    ----------
    in_domain_score:
        Accuracy (or F1) on the standard in-domain test split.
    cross_env_score:
        Mean accuracy (or F1) across cross-environment folds.

    Returns
    -------
    dict with keys: in_domain, cross_env, absolute_gap, relative_gap_pct.
    """
    absolute_gap = in_domain_score - cross_env_score
    relative_gap = (absolute_gap / in_domain_score * 100) if in_domain_score > 0 else float('nan')
    return {
        "in_domain": in_domain_score,
        "cross_env": cross_env_score,
        "absolute_gap": absolute_gap,
        "relative_gap_pct": relative_gap,
    }
