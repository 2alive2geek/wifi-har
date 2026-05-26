"""Classical and boosted ML baseline classifiers with a uniform sklearn Pipeline interface.

Every model is wrapped in:  StandardScaler → PCA(n) → classifier

Included models
---------------
Core (always available — pure sklearn):
  kNN, LogReg, RandomForest, SVM, MLP

Optional boosting (require xgboost / catboost — installed automatically on first use):
  XGBoost, CatBoost

Note
----
Mini Transformer is intentionally excluded: it requires a custom PyTorch training loop
and does not fit the sklearn Pipeline interface. Use it directly in the notebooks.

Usage
-----
>>> from src.models.baselines import get_all_baselines
>>> from src.features.pipeline import extract_features
>>>
>>> baselines = get_all_baselines()          # all available models
>>> X_feat_tr = extract_features(X_train_w)
>>> X_feat_te = extract_features(X_test_w)
>>>
>>> for name, pipe in baselines.items():
...     pipe.fit(X_feat_tr, y_train_w)
...     acc = pipe.score(X_feat_te, y_test_w)
...     print(f'{name}: {acc:.3f}')
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from src.features.pipeline import build_pipeline


def get_all_baselines(
    pca_components: int = 100,
    include_boosting: bool = True,
) -> dict:
    """Return an ordered dict of name → Pipeline for all baseline classifiers.

    Parameters
    ----------
    pca_components : int or None
        PCA dimensionality applied before every classifier. Pass ``None`` to
        skip PCA (not recommended for high-dimensional CSI features).
    include_boosting : bool
        When True (default), attempt to add XGBoost and CatBoost.  If either
        package is not installed a warning is printed and that model is skipped
        — the rest still run.

    Returns
    -------
    dict[str, sklearn.pipeline.Pipeline]
    """
    models: dict = {}

    # ── Core sklearn models ───────────────────────────────────────────────────
    models["kNN"] = build_pipeline(
        KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=-1),
        pca_components=pca_components,
    )
    models["LogReg"] = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            random_state=42,
            n_jobs=-1,
        ),
        pca_components=pca_components,
    )
    models["RandomForest"] = build_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
        ),
        pca_components=pca_components,
    )
    models["SVM"] = build_pipeline(
        SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            random_state=42,
        ),
        pca_components=pca_components,
    )
    # MLP via sklearn — no PyTorch required; uses PCA-reduced feature vector.
    # hidden_layer_sizes mirrors the PyTorch MLP used in the notebooks.
    models["MLP"] = build_pipeline(
        MLPClassifier(
            hidden_layer_sizes=(512, 256, 128),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        ),
        pca_components=pca_components,
    )

    # ── Optional boosting models ──────────────────────────────────────────────
    if include_boosting:
        # XGBoost
        try:
            from xgboost import XGBClassifier

            models["XGBoost"] = build_pipeline(
                XGBClassifier(
                    n_estimators=400,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    use_label_encoder=False,
                    eval_metric="mlogloss",
                    random_state=42,
                    n_jobs=-1,
                ),
                pca_components=pca_components,
            )
        except ImportError:
            import warnings
            warnings.warn(
                "xgboost not installed — skipping XGBoost baseline. "
                "Install with: pip install xgboost",
                stacklevel=2,
            )

        # CatBoost
        try:
            from catboost import CatBoostClassifier

            models["CatBoost"] = build_pipeline(
                CatBoostClassifier(
                    iterations=400,
                    depth=6,
                    learning_rate=0.1,
                    loss_function="MultiClass",
                    verbose=0,
                    random_seed=42,
                    thread_count=-1,
                ),
                pca_components=pca_components,
            )
        except ImportError:
            import warnings
            warnings.warn(
                "catboost not installed — skipping CatBoost baseline. "
                "Install with: pip install catboost",
                stacklevel=2,
            )

    return models
