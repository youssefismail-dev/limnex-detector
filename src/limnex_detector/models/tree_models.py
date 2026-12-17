"""
models/tree_models.py

Tree-family models: RandomForestModel and CatBoostModel, both conforming
to the BaseModel contract.

Design notes
------------
- Both consume the engineered tabular feature vector, so both declare
  `supports_feature_importance = True` (explicit -- the capability has no
  default). The deep models (CNN/Transformer, later phase) consume raw
  URL sequences and will declare False.
- Determinism: every stochastic component is seeded through the
  constructor (`random_state` / `random_seed`), defaulting to a fixed
  seed so two identical runs produce identical models.
- Class imbalance: phishing corpora are imbalanced, so RandomForest
  defaults to `class_weight="balanced"` and CatBoost to
  `auto_class_weights="Balanced"` -- overridable via constructor kwargs.
- Persistence: each model owns its format. RandomForest uses joblib
  (bundling estimator + tuned threshold in one file). CatBoost uses its
  native .cbm format (robust across library versions) with the tuned
  threshold carried in the model's metadata rather than a sidecar file,
  so a saved model is always a single self-contained artifact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier

from .base import BaseModel

_DEFAULT_SEED = 42
# The key under which the tree member files store their decision threshold
# (fixed by the published model files; do not rename).
_THRESHOLD_META_KEY = "phishguard_threshold"


class RandomForestModel(BaseModel):
    """Random Forest wrapper conforming to the BaseModel contract."""

    supports_feature_importance = True

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int | None = None,
        class_weight: str | dict | None = "balanced",
        random_state: int = _DEFAULT_SEED,
        n_jobs: int = -1,
        **kwargs,
    ) -> None:
        self._estimator = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )

    @property
    def name(self) -> str:
        return "random_forest"

    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self._estimator.fit(X, y)

    def _predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._estimator.predict_proba(X)[:, 1]

    def native_feature_importances(self) -> np.ndarray | None:
        """Impurity-based importances, aligned with the training columns."""
        if not self._is_fitted:
            return None
        return np.asarray(self._estimator.feature_importances_, dtype=float)

    def shap_explainer(self) -> object | None:
        """Exact, fast TreeExplainer (lazy import keeps shap optional)."""
        if not self._is_fitted:
            return None
        import shap
        return shap.TreeExplainer(self._estimator)

    def save(self, path: Union[str, Path]) -> None:
        """Persists estimator + tuned threshold as one joblib artifact."""
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} is not fitted; nothing to save.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"estimator": self._estimator, "threshold": self._threshold},
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RandomForestModel":
        """Loads the joblib artifact. Scoring is set to ONE job: with several,
        scikit-learn adds the trees' votes in thread order, so a probability can
        move by ~1e-16 between runs, and at a tie in the fusion's reference
        quantiles that can move the final score. One job makes every score
        reproducible (the parity checks of the released model use one job too)."""
        artifact = joblib.load(Path(path))
        model = cls()
        model._estimator = artifact["estimator"]
        model._estimator.set_params(n_jobs=1)
        model._threshold = artifact["threshold"]
        model._is_fitted = True
        return model


class CatBoostModel(BaseModel):
    """CatBoost wrapper conforming to the BaseModel contract."""

    supports_feature_importance = True

    def __init__(
        self,
        iterations: int = 500,
        depth: int = 6,
        learning_rate: float = 0.1,
        auto_class_weights: str | None = "Balanced",
        random_seed: int = _DEFAULT_SEED,
        **kwargs,
    ) -> None:
        self._estimator = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            auto_class_weights=auto_class_weights,
            random_seed=random_seed,
            verbose=False,               # no console spam during training
            allow_writing_files=False,   # no catboost_info/ litter in cwd
            **kwargs,
        )

    @property
    def name(self) -> str:
        return "catboost"

    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self._estimator.fit(X, y)

    def _predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._estimator.predict_proba(X)[:, 1]

    def native_feature_importances(self) -> np.ndarray | None:
        """CatBoost PredictionValuesChange importances, training-column order."""
        if not self._is_fitted:
            return None
        return np.asarray(self._estimator.get_feature_importance(), dtype=float)

    def shap_explainer(self) -> object | None:
        """Exact, fast TreeExplainer (lazy import keeps shap optional)."""
        if not self._is_fitted:
            return None
        import shap
        return shap.TreeExplainer(self._estimator)

    def save(self, path: Union[str, Path]) -> None:
        """Persists a single self-contained .cbm artifact; the tuned
        threshold rides inside CatBoost's native metadata store."""
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} is not fitted; nothing to save.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._estimator.get_metadata()[_THRESHOLD_META_KEY] = repr(float(self._threshold))
        self._estimator.save_model(str(path))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CatBoostModel":
        model = cls()
        model._estimator = CatBoostClassifier()
        model._estimator.load_model(str(Path(path)))
        stored = model._estimator.get_metadata().get(_THRESHOLD_META_KEY)
        if stored is not None:
            model._threshold = float(stored)
        model._is_fitted = True
        return model
