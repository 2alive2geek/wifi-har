"""Feature extraction pipeline combining statistical and frequency features.

Usage
-----
>>> from src.features.pipeline import extract_features, build_pipeline
>>> from sklearn.svm import SVC
>>>
>>> X_feat = extract_features(X_train_w)          # (N, n_raw_features)
>>> pipe   = build_pipeline(SVC(), pca_components=100)
>>> pipe.fit(X_feat, y_train_w)
>>> y_pred = pipe.predict(extract_features(X_test_w))
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import frequency, statistical


def extract_features(X: np.ndarray, top_k: int = 5) -> np.ndarray:
    """Concatenate statistical and frequency features into one matrix.

    Parameters
    ----------
    X     : np.ndarray, shape (N, 3, 114, T)
    top_k : int
        FFT bins to include per antenna-subcarrier pair.

    Returns
    -------
    np.ndarray of float32, shape (N, n_features)
        n_features = 2052 (stat) + 342*(top_k+1) (freq)
    """
    stat_feat = statistical.extract(X)              # (N, 2052)
    freq_feat = frequency.extract(X, top_k=top_k)  # (N, 342*(top_k+1))
    return np.concatenate([stat_feat, freq_feat], axis=1)


def extract_esp32_features(X: np.ndarray, top_k: int = 6) -> np.ndarray:
    """Handcrafted statistical + FFT features for ESP32 CSI windows.

    Parameters
    ----------
    X     : np.ndarray, shape (N, 1, 52, T)
        Windowed ESP32 CSI amplitude.  1 antenna, 52 LLTF subcarriers.
    top_k : int
        Number of top FFT magnitude bins to include per subcarrier.

    Returns
    -------
    np.ndarray of float32, shape (N, 52*(6+top_k))
        Default: 52 * 12 = 624 features.
    """
    from scipy.stats import skew, kurtosis as kurt

    N = X.shape[0]
    # Remove antenna dim: (N, 52, T)
    X2d = X[:, 0, :, :]
    feats = []
    for i in range(N):
        s = X2d[i]                          # (52, T)
        stat = np.concatenate([
            s.mean(axis=1),
            s.std(axis=1),
            s.min(axis=1),
            s.max(axis=1),
            skew(s, axis=1),
            kurt(s, axis=1),
        ])                                  # 6 * 52 = 312
        fft_mag = np.abs(np.fft.rfft(s, axis=1))[:, 1:top_k+1]  # (52, top_k)
        feats.append(np.concatenate([stat, fft_mag.ravel()]))
    return np.array(feats, dtype=np.float32)


def build_pipeline(classifier, pca_components: int = 100) -> Pipeline:
    """Wrap a classifier in StandardScaler → optional PCA → classifier.

    Parameters
    ----------
    classifier    : sklearn-compatible estimator
    pca_components: int or None
        Number of PCA components. Pass None to skip PCA.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    steps = [('scaler', StandardScaler())]
    if pca_components is not None:
        steps.append(('pca', PCA(n_components=pca_components, random_state=42)))
    steps.append(('clf', classifier))
    return Pipeline(steps)
