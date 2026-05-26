"""Evaluation metrics for activity recognition models."""

import time
from typing import Callable, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> dict:
    """Compute standard classification metrics.

    Returns
    -------
    dict with keys:
        accuracy    : float
        macro_f1    : float
        weighted_f1 : float
        report      : str  (full per-class breakdown)
    """
    return {
        "accuracy":    accuracy_score(y_true, y_pred),
        "macro_f1":    f1_score(y_true, y_pred, average="macro",    zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "report":      classification_report(y_true, y_pred, target_names=class_names,
                                             zero_division=0),
    }


def plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: str = None,
) -> plt.Figure:
    """Plot a row-normalised confusion matrix heatmap.

    Parameters
    ----------
    save_path : str or None
        If given, the figure is saved to this path.

    Returns
    -------
    matplotlib.Figure
    """
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def inference_latency_ms(
    predict_fn: Callable,
    X_sample: np.ndarray,
    n_repeats: int = 50,
) -> float:
    """Measure mean inference latency in milliseconds per sample.

    Parameters
    ----------
    predict_fn : callable
        Function accepting X and returning predictions.
    X_sample   : np.ndarray
        Input to time (single sample or small batch).
    n_repeats  : int
        Number of warm-up + measurement repetitions.

    Returns
    -------
    float : ms per sample
    """
    n_samples = X_sample.shape[0] if hasattr(X_sample, "shape") else 1
    times = []
    # warm-up
    predict_fn(X_sample)
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        predict_fn(X_sample)
        times.append(time.perf_counter() - t0)
    return (np.mean(times) / n_samples) * 1_000  # ms per sample
