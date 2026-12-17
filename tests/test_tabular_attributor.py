"""
tests/test_tabular_attributor.py

TabularAttributor (explanation/tabular_attributor.py): local TreeSHAP feature
attributions aggregated across the tabular members by fusion weight.

Uses fake members exposing the real capability surface
(`supports_feature_importance`, `shap_explainer()`), so the aggregation +
sign + capability + fail-open logic is tested without training real trees.

Run with: pytest tests/test_tabular_attributor.py
"""

import numpy as np
import pandas as pd
import pytest

from limnex_detector.explanation.tabular_attributor import TabularAttributor

COLUMNS = ["f0", "f1", "f2"]


class _FakeExplainer:
    """Returns a fixed per-row SHAP matrix (n_rows, n_features)."""

    def __init__(self, matrix):
        self._matrix = np.asarray(matrix, dtype=float)

    def shap_values(self, X):
        return self._matrix[: len(X)]


class _FakeTreeMember:
    supports_feature_importance = True

    def __init__(self, name, matrix):
        self._name, self._matrix = name, matrix

    @property
    def name(self):
        return self._name

    def shap_explainer(self):
        return _FakeExplainer(self._matrix)


class _NoShapMember:
    supports_feature_importance = True

    def shap_explainer(self):
        return None


class _SequenceMember:
    supports_feature_importance = False   # not a tabular participant


def _frame(n=2):
    return pd.DataFrame(np.arange(n * 3, dtype=float).reshape(n, 3), columns=COLUMNS)


def test_aggregates_shap_weighted_by_fusion_weight():
    # Two members, one row. Aggregate = w_a*shap_a + w_b*shap_b per feature.
    a = _FakeTreeMember("a", [[0.5, -0.2, 0.0]])
    b = _FakeTreeMember("b", [[0.1, 0.1, 0.4]])
    attr = TabularAttributor({"a": a, "b": b}, {"a": 0.25, "b": 0.75}, COLUMNS, top_k=0)
    rows = attr.attribute(_frame(1))
    got = {fa.feature: fa.attribution for fa in rows[0]}
    assert got["f0"] == pytest.approx(0.25 * 0.5 + 0.75 * 0.1)
    assert got["f1"] == pytest.approx(0.25 * -0.2 + 0.75 * 0.1)
    assert got["f2"] == pytest.approx(0.25 * 0.0 + 0.75 * 0.4)


def test_sign_gives_direction_and_sorted_by_magnitude():
    m = _FakeTreeMember("m", [[0.9, -0.5, 0.05]])
    attr = TabularAttributor({"m": m}, {"m": 1.0}, COLUMNS, top_k=0)
    row = attr.attribute(_frame(1))[0]
    assert [fa.feature for fa in row] == ["f0", "f1", "f2"]     # |0.9|>|0.5|>|0.05|
    assert row[0].attribution > 0 and row[1].attribution < 0
    assert all(fa.faithful for fa in row)


def test_feature_value_is_carried():
    m = _FakeTreeMember("m", [[0.9, 0.1, 0.1]])
    attr = TabularAttributor({"m": m}, {"m": 1.0}, COLUMNS, top_k=0)
    X = _frame(1)
    row = {fa.feature: fa.value for fa in attr.attribute(X)[0]}
    assert row["f0"] == X.iloc[0]["f0"]


def test_top_k_caps_output():
    m = _FakeTreeMember("m", [[0.9, -0.5, 0.05]])
    attr = TabularAttributor({"m": m}, {"m": 1.0}, COLUMNS, top_k=2)
    assert len(attr.attribute(_frame(1))[0]) == 2


def test_sequence_member_is_excluded():
    attr = TabularAttributor({"seq": _SequenceMember()}, {"seq": 1.0}, COLUMNS)
    assert not attr.participates
    assert attr.attribute(_frame(1)) == [[]]


def test_no_shap_member_yields_empty_but_does_not_crash():
    attr = TabularAttributor({"m": _NoShapMember()}, {"m": 1.0}, COLUMNS)
    assert not attr.participates
    assert attr.attribute(_frame(2)) == [[], []]


def test_batch_is_per_row():
    m = _FakeTreeMember("m", [[0.9, 0.0, 0.0], [0.0, 0.0, -0.9]])
    attr = TabularAttributor({"m": m}, {"m": 1.0}, COLUMNS, top_k=1)
    rows = attr.attribute(_frame(2))
    assert rows[0][0].feature == "f0"      # row 0 dominated by f0
    assert rows[1][0].feature == "f2"      # row 1 dominated by f2


class _RecordingExplainer:
    """Records the kwargs each shap_values call receives."""

    def __init__(self, matrix, sink):
        self._matrix = np.asarray(matrix, dtype=float)
        self._sink = sink

    def shap_values(self, X, **kwargs):
        self._sink.append(dict(kwargs))
        return self._matrix[: len(X)]


class _RecordingTreeMember:
    supports_feature_importance = True

    def __init__(self, name, matrix, sink):
        self._name, self._matrix, self._sink = name, matrix, sink

    @property
    def name(self):
        return self._name

    def shap_explainer(self):
        return _RecordingExplainer(self._matrix, self._sink)


def test_member_shap_kwargs_forwarded_per_member_only():
    # Serving can bound ONE member's SHAP (e.g. RF tree_limit) without touching
    # another member's exact call, and without changing the aggregation.
    sink_a, sink_b = [], []
    a = _RecordingTreeMember("a", [[0.5, -0.2, 0.0]], sink_a)
    b = _RecordingTreeMember("b", [[0.1, 0.1, 0.4]], sink_b)
    attr = TabularAttributor(
        {"a": a, "b": b}, {"a": 0.25, "b": 0.75}, COLUMNS, top_k=0,
        member_shap_kwargs={"a": {"tree_limit": 75, "check_additivity": False}},
    )
    rows = attr.attribute(_frame(1))
    # 'a' received exactly the injected kwargs; 'b' stayed exact (empty kwargs)
    assert sink_a == [{"tree_limit": 75, "check_additivity": False}]
    assert sink_b == [{}]
    # aggregation identical to the exact weighted sum
    got = {fa.feature: fa.attribution for fa in rows[0]}
    assert got["f0"] == pytest.approx(0.25 * 0.5 + 0.75 * 0.1)
    assert got["f1"] == pytest.approx(0.25 * -0.2 + 0.75 * 0.1)


def test_default_is_exact_passes_no_kwargs():
    # With no member_shap_kwargs, shap_values is called with NO extra kwargs,
    # so a strict fake accepting only (X) works -> default path is untouched.
    sink = []
    m = _RecordingTreeMember("m", [[0.9, -0.5, 0.05]], sink)
    attr = TabularAttributor({"m": m}, {"m": 1.0}, COLUMNS, top_k=0)
    attr.attribute(_frame(1))
    assert sink == [{}]
