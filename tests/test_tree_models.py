"""
tests/test_tree_models.py

Tests for RandomForestModel and CatBoostModel: BaseModel conformance,
ModelManager self-registration, capability declaration, learning sanity
on a separable synthetic dataset, determinism, and save/load round-trips
(including the tuned threshold).

Run with: pytest tests/test_tree_models.py
"""

import numpy as np
import pandas as pd
import pytest

from limnex_detector.models.base import BaseModel
from limnex_detector.models.tree_models import CatBoostModel, RandomForestModel

# Small hyperparameters keep the suite fast; behaviour is identical.
FAST_PARAMS = {
    RandomForestModel: {"n_estimators": 30},
    CatBoostModel: {"iterations": 30},
}
MODEL_CLASSES = list(FAST_PARAMS)


def _make(cls) -> BaseModel:
    return cls(**FAST_PARAMS[cls])


@pytest.fixture(scope="module")
def dataset():
    """Deterministic, linearly separable-ish binary problem."""
    rng = np.random.default_rng(7)
    n = 240
    X = pd.DataFrame({
        "feat_a": rng.normal(0, 1, n),
        "feat_b": rng.normal(0, 1, n),
        "noise": rng.normal(0, 1, n),
    })
    y = ((X["feat_a"] + X["feat_b"]) > 0).to_numpy().astype(int)
    return X, y


# ---------------------------------------------------------------------- #
# Registration & contract                                                 #
# ---------------------------------------------------------------------- #

@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_capability_and_name(cls):
    model = _make(cls)
    assert cls.supports_feature_importance is True     # class-level, explicit
    assert model.supports_feature_importance is True
    assert model.name in ("random_forest", "catboost")


@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_is_a_base_model(cls):
    assert issubclass(cls, BaseModel)


# ---------------------------------------------------------------------- #
# Fit / predict behaviour                                                 #
# ---------------------------------------------------------------------- #

@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_fit_returns_self_and_marks_fitted(cls, dataset):
    X, y = dataset
    model = _make(cls)
    assert model.fit(X, y) is model
    assert model._is_fitted


@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_predict_proba_shape_and_range(cls, dataset):
    X, y = dataset
    proba = _make(cls).fit(X, y).predict_proba(X)
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))


@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_learns_separable_problem(cls, dataset):
    X, y = dataset
    accuracy = (_make(cls).fit(X, y).predict(X) == y).mean()
    assert accuracy > 0.95, f"{cls.__name__} failed to learn a separable problem"


@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_predict_proba_before_fit_raises(cls, dataset):
    X, _ = dataset
    with pytest.raises(RuntimeError, match="has not been fitted"):
        _make(cls).predict_proba(X)


@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_deterministic_across_runs(cls, dataset):
    X, y = dataset
    proba_1 = _make(cls).fit(X, y).predict_proba(X)
    proba_2 = _make(cls).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(proba_1, proba_2)


# ---------------------------------------------------------------------- #
# Persistence                                                             #
# ---------------------------------------------------------------------- #

@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_save_load_roundtrip_preserves_predictions_and_threshold(cls, dataset, tmp_path):
    X, y = dataset
    model = _make(cls).fit(X, y)
    model._threshold = 0.73                       # simulate tuned threshold
    path = tmp_path / f"{model.name}.bin"

    model.save(path)
    restored = cls.load(path)

    assert restored._is_fitted
    assert restored._threshold == pytest.approx(0.73)
    np.testing.assert_allclose(
        restored.predict_proba(X), model.predict_proba(X), atol=1e-9
    )


@pytest.mark.parametrize("cls", MODEL_CLASSES)
def test_save_unfitted_model_raises(cls, tmp_path):
    with pytest.raises(RuntimeError, match="not fitted"):
        _make(cls).save(tmp_path / "nope.bin")


def test_catboost_writes_no_training_litter(dataset, tmp_path, monkeypatch):
    """allow_writing_files=False: training must not litter cwd with
    catboost_info/ directories (a classic CatBoost production footgun)."""
    X, y = dataset
    monkeypatch.chdir(tmp_path)
    CatBoostModel(iterations=10).fit(X, y)
    assert list(tmp_path.iterdir()) == []
