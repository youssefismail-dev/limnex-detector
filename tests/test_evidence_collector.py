"""
tests/test_evidence_collector.py

EvidenceCollector (explanation/evidence_collector.py): the collection layer
that assembles per-URL Evidence bundles before any human phrasing.

Tests the orchestration contract: member contributions always collected,
tabular batched, sequence gated by config, scheme passed through, and
fail-open partial semantics (a degraded collector never raises and marks
the bundle partial; an intentionally-disabled collector does NOT).

Run with: pytest tests/test_evidence_collector.py
"""

import numpy as np
import pandas as pd
import pytest

from limnex_detector.explanation.contracts import SchemeEvidence
from limnex_detector.explanation.evidence_collector import EvidenceCollector
from limnex_detector.explanation.member_contributions import MemberContributionAnalyzer
from limnex_detector.explanation.sequence_attributor import SequenceAttributor
from limnex_detector.explanation.tabular_attributor import TabularAttributor

COLUMNS = ["f0", "f1", "f2"]


class _FakeExplainer:
    def __init__(self, matrix):
        self._m = np.asarray(matrix, float)

    def shap_values(self, X):
        return self._m[: len(X)]


class _TreeMember:
    supports_feature_importance = True

    def __init__(self, matrix, boom=False):
        self._m, self._boom = matrix, boom

    def shap_explainer(self):
        if self._boom:
            class _Boom:
                def shap_values(self, X):
                    raise RuntimeError("shap boom")
            return _Boom()
        return _FakeExplainer(self._m)


class _SalientMember:
    def char_saliency(self, url):
        return [{"position": i, "char": url[i], "score": (9.0 if i < 3 else 0.0)}
                for i in range(len(url))]


def _weights():
    return {"m": 1.0}


def _references():
    return {"m": np.sort(np.linspace(0.0, 1.0, 101))}


def _composite(n=2):
    df = pd.DataFrame(np.arange(n * 3, dtype=float).reshape(n, 3), columns=COLUMNS)
    df.insert(0, "url", [f"http://s{i}.test" for i in range(n)])
    return df


def _collector(tree_matrix=None, boom=False, include_sequence=False,
               sequence_member=None):
    members = {}
    if tree_matrix is not None:
        members["m"] = _TreeMember(tree_matrix, boom=boom)
    weights = {"m": 1.0}
    analyzer = MemberContributionAnalyzer(weights, _references())
    tabular = TabularAttributor(members, weights, COLUMNS, top_k=0)
    seq_members = {"t": sequence_member} if sequence_member else {}
    sequence = SequenceAttributor(seq_members)
    return EvidenceCollector(analyzer, tabular, sequence, COLUMNS,
                             include_sequence=include_sequence)


def _scores(n=2):
    return {"m": np.linspace(0.2, 0.8, n)}


def _schemes(n=2):
    return [SchemeEvidence("assumed_https", True, True, "HTTPS assumed.", "https")
            for _ in range(n)]


def test_member_contributions_always_present():
    c = _collector(tree_matrix=[[0.5, 0.0, 0.0], [0.0, 0.0, 0.5]])
    ev = c.collect_batch(_composite(2), _scores(2), _schemes(2))
    assert all(len(e.member_contributions) == 1 for e in ev)


def test_tabular_attributions_collected_per_row():
    c = _collector(tree_matrix=[[0.9, 0.0, 0.0], [0.0, 0.0, -0.9]])
    ev = c.collect_batch(_composite(2), _scores(2), _schemes(2))
    assert ev[0].feature_attributions[0].feature == "f0"
    assert ev[1].feature_attributions[0].feature == "f2"
    assert not any(e.partial for e in ev)


def test_scheme_passed_through():
    c = _collector(tree_matrix=[[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]])
    ev = c.collect_batch(_composite(2), _scores(2), _schemes(2))
    assert ev[0].scheme.https_assumed is True


def test_sequence_off_by_default_is_not_partial():
    c = _collector(tree_matrix=[[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]],
                   sequence_member=_SalientMember(), include_sequence=False)
    ev = c.collect_batch(_composite(2), _scores(2), _schemes(2))
    assert all(e.substrings == () for e in ev)
    assert not any(e.partial for e in ev)      # disabled by config != failure


def test_sequence_included_when_enabled():
    c = _collector(tree_matrix=[[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]],
                   sequence_member=_SalientMember(), include_sequence=True)
    ev = c.collect_batch(_composite(2), _scores(2), _schemes(2))
    assert all(len(e.substrings) >= 1 for e in ev)


def test_shap_failure_is_fail_open_and_marks_partial():
    c = _collector(tree_matrix=[[0.1, 0.1, 0.1]], boom=True)
    ev = c.collect_batch(_composite(1), _scores(1), _schemes(1))
    assert ev[0].feature_attributions == ()
    assert ev[0].partial is True               # degraded, but did not raise
    assert len(ev[0].member_contributions) == 1   # other evidence still there


def test_no_tabular_member_is_not_partial():
    c = _collector(tree_matrix=None)           # no SHAP-capable member exists
    ev = c.collect_batch(_composite(1), _scores(1), _schemes(1))
    assert ev[0].feature_attributions == ()
    assert ev[0].partial is False              # nothing to collect != failure


def test_scheme_length_mismatch_rejected():
    c = _collector(tree_matrix=[[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]])
    with pytest.raises(ValueError, match="one entry per row"):
        c.collect_batch(_composite(2), _scores(2), _schemes(1))
