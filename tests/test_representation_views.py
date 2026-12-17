"""
tests/test_representation_views.py

Representation views:

    each model declares which representation VIEW of the composite input
    frame it consumes (`required_view`), and the ensemble selects that
    view per member -- so tabular members (RF/CatBoost) and sequence
    members (CNN/Transformer) can coexist in one ensemble.

Also locks the default: with no `tabular_columns` configured, every member
gets the whole frame.

Run with: pytest tests/test_representation_views.py
"""

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import pytest

from limnex_detector.models.base import BaseModel
from limnex_detector.models.views import (
    COMPOSITE,
    TABULAR,
    URL,
    ViewError,
    select_view,
)


# --------------------------------------------------------------------------- #
# Stand-ins                                                                    #
# --------------------------------------------------------------------------- #

class _TabularStandIn(BaseModel):
    """A tabular member: predicts from the numeric feature columns and
    FAILS (like real sklearn/catboost estimators) if given unexpected
    columns -- which is what makes view selection load-bearing."""

    supports_feature_importance = True
    # required_view: inherits the "tabular" default on purpose (that IS
    # the backward-compatibility contract under test).

    def __init__(self, expected_columns) -> None:
        self._expected = list(expected_columns)
        self._is_fitted = True

    @property
    def name(self) -> str:
        return "tabular_standin"

    def _fit(self, X, y):  # pragma: no cover
        pass

    def _predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self._expected:
            raise ValueError(
                f"column mismatch: got {list(X.columns)}, expected {self._expected}"
            )
        return np.clip(X[self._expected[0]].to_numpy(dtype=float), 0, 1)

    def save(self, path: Union[str, Path]) -> None:  # pragma: no cover
        raise NotImplementedError

    @classmethod
    def load(cls, path):  # pragma: no cover
        raise NotImplementedError


class _URLStandIn(BaseModel):
    """A sequence member: consumes ONLY the raw `url` column (as a real
    CNN/Transformer would) and fails on anything else."""

    supports_feature_importance = False
    required_view = URL

    def __init__(self) -> None:
        self._is_fitted = True

    @property
    def name(self) -> str:
        return "url_standin"

    def _fit(self, X, y):  # pragma: no cover
        pass

    def _predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert list(X.columns) == ["url"], "url model must receive the url view"
        return np.array([min(len(u), 100) / 100 for u in X["url"]], dtype=float)

    def save(self, path: Union[str, Path]) -> None:  # pragma: no cover
        raise NotImplementedError

    @classmethod
    def load(cls, path):  # pragma: no cover
        raise NotImplementedError


class _PersistableTabular(_TabularStandIn):
    """Module-level (save/load reconstructs members by importable
    class_path, so a test-local class cannot round-trip)."""

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(",".join(self._expected), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(Path(path).read_text("utf-8").split(","))


def _composite_frame(n=8):
    """A serving-style frame: raw url + engineered features together."""
    return pd.DataFrame({
        "url": [f"http://example{i}.test/{'a' * (i * 10)}" for i in range(n)],
        "f1": np.linspace(0.1, 0.9, n),
        "f2": np.linspace(0.9, 0.1, n),
    })


FEATURES = ["f1", "f2"]


# --------------------------------------------------------------------------- #
# select_view                                                                  #
# --------------------------------------------------------------------------- #

def test_tabular_view_slices_declared_columns():
    X = _composite_frame()
    out = select_view(X, TABULAR, FEATURES)
    assert list(out.columns) == FEATURES

def test_tabular_view_without_columns_is_passthrough():
    # Default: callers that configure no columns and
    # must get the frame unchanged.
    X = _composite_frame()
    out = select_view(X, TABULAR, None)
    assert out is X

def test_url_view_selects_only_the_url_column():
    out = select_view(_composite_frame(), URL, FEATURES)
    assert list(out.columns) == ["url"]

def test_composite_view_is_passthrough():
    X = _composite_frame()
    assert select_view(X, COMPOSITE, FEATURES) is X

def test_missing_url_column_raises():
    with pytest.raises(ViewError, match="url"):
        select_view(pd.DataFrame({"f1": [1.0]}), URL)

def test_missing_tabular_columns_raise():
    with pytest.raises(ViewError, match="missing"):
        select_view(pd.DataFrame({"f1": [1.0]}), TABULAR, ["f1", "f9"])

def test_unknown_view_raises():
    with pytest.raises(ViewError, match="unknown"):
        select_view(_composite_frame(), "graph")


# --------------------------------------------------------------------------- #
# BaseModel capability                                                         #
# --------------------------------------------------------------------------- #

def test_default_required_view_is_tabular():
    # A model that declares no view is tabular; the default keeps it valid.
    assert BaseModel.required_view == TABULAR
    assert _TabularStandIn(FEATURES).required_view == TABULAR

def test_sequence_model_declares_url_view():
    assert _URLStandIn().required_view == URL

