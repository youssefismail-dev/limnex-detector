"""
tests/test_explanation_engine.py

ExplanationEngine (explanation/engine.py): the facade that assembles risk +
evidence + reasons into per-URL Explanations for a scored batch.

Tests the facade contract with the REAL sub-components (built over fake
members) — batch enrichment, versioning, PARTIAL/UNAVAILABLE fail-open,
the BLOCKED (rejected-scheme) path, and `from_ensemble` wiring over a fake
ensemble exposing the read-only accessors.

Run with: pytest tests/test_explanation_engine.py
"""

import numpy as np
import pandas as pd

from limnex_detector.explanation.contracts import (
    EXPLANATION_VERSION,
    ExplanationStatus,
    RiskLevel,
    SchemeEvidence,
)
from limnex_detector.explanation.engine import ExplanationEngine
from limnex_detector.explanation.evidence_collector import EvidenceCollector
from limnex_detector.explanation.member_contributions import MemberContributionAnalyzer
from limnex_detector.explanation.reason_generator import DEFAULT_FEATURE_PHRASING, ReasonGenerator
from limnex_detector.explanation.risk_interpreter import RiskInterpreter
from limnex_detector.explanation.sequence_attributor import SequenceAttributor
from limnex_detector.explanation.tabular_attributor import TabularAttributor

COLUMNS = list(DEFAULT_FEATURE_PHRASING)
THRESHOLD = 0.4678


class _FakeExplainer:
    def __init__(self, matrix):
        self._m = np.asarray(matrix, float)

    def shap_values(self, X):
        return self._m[: len(X)]


class _TreeMember:
    supports_feature_importance = True

    def __init__(self, matrix):
        self._m = matrix

    def shap_explainer(self):
        return _FakeExplainer(self._m)


def _weights():
    return {"rf": 0.4, "cnn": 0.6}


def _references():
    return {"rf": np.sort(np.linspace(0, 1, 101)),
            "cnn": np.sort(np.linspace(0, 1, 201))}


def _members():
    # rf is a SHAP-capable tabular member; cnn is a sequence member (no shap).
    matrix = np.tile(np.linspace(0.3, -0.3, len(COLUMNS)), (2, 1))
    return {"rf": _TreeMember(matrix), "cnn": object()}


def _engine():
    weights, refs, members = _weights(), _references(), _members()
    analyzer = MemberContributionAnalyzer(weights, refs)
    tabular = TabularAttributor(members, weights, COLUMNS)
    sequence = SequenceAttributor(members)
    collector = EvidenceCollector(analyzer, tabular, sequence, COLUMNS)
    return ExplanationEngine(RiskInterpreter(THRESHOLD), collector,
                             ReasonGenerator(COLUMNS))


def _composite(n=2):
    df = pd.DataFrame(np.random.default_rng(0).random((n, len(COLUMNS))),
                      columns=COLUMNS)
    df.insert(0, "url", [f"http://s{i}.test" for i in range(n)])
    return df


def _scores(n=2):
    return {"rf": np.linspace(0.2, 0.9, n), "cnn": np.linspace(0.3, 0.8, n)}


def _schemes(n=2):
    return [SchemeEvidence("assumed_https", True, True, "HTTPS assumed.", "https")
            for _ in range(n)]


def test_batch_produces_one_explanation_per_row():
    eng = _engine()
    exps = eng.explain_batch(_composite(2), _scores(2), [0.3, 0.9],
                             [False, True], _schemes(2))
    assert len(exps) == 2
    assert all(e.version == EXPLANATION_VERSION for e in exps)
    assert all(e.status is ExplanationStatus.OK for e in exps)


def test_risk_level_matches_probability_and_reasons_present():
    eng = _engine()
    exps = eng.explain_batch(_composite(2), _scores(2), [0.02, 0.97],
                             [False, True], _schemes(2))
    assert exps[0].risk.level is RiskLevel.BENIGN
    assert exps[1].risk.level is RiskLevel.CRITICAL
    assert all(len(e.reasons) > 0 for e in exps)      # features + member + scheme


def test_https_assumed_disclosure_in_reasons():
    eng = _engine()
    exp = eng.explain_batch(_composite(1), _scores(1), [0.6], [True], _schemes(1))[0]
    assert any(r.code == "scheme:assumed_https" for r in exp.reasons)


def test_rejected_scheme_is_blocked_with_reason():
    eng = _engine()
    scheme = SchemeEvidence("rejected_dangerous", False, False,
                            "Rejected dangerous scheme 'javascript:'.", "javascript")
    exp = eng.explain_rejected(scheme)
    assert exp.risk.level is RiskLevel.BLOCKED
    assert exp.risk.probability is None
    assert any("javascript" in r.detail for r in exp.reasons)


def test_fail_open_yields_unavailable_not_exception():
    # A collector that raises inside collect_batch -> UNAVAILABLE, no crash,
    # but the risk band still comes through from the probability.
    class _BoomCollector:
        def collect_batch(self, *a, **k):
            raise RuntimeError("collector boom")
    eng = ExplanationEngine(RiskInterpreter(THRESHOLD), _BoomCollector(),
                            ReasonGenerator(COLUMNS))
    exps = eng.explain_batch(_composite(1), _scores(1), [0.9], [True], _schemes(1))
    assert exps[0].status is ExplanationStatus.UNAVAILABLE
    assert exps[0].reasons == ()
    assert exps[0].risk.level is RiskLevel.HIGH


def test_partial_status_when_evidence_degraded():
    # SHAP raises -> evidence.partial -> Explanation PARTIAL, still has reasons.
    class _BoomExplainer:
        def shap_values(self, X):
            raise RuntimeError("shap boom")

    class _BoomTree:
        supports_feature_importance = True

        def shap_explainer(self):
            return _BoomExplainer()

    weights = {"rf": 1.0}
    refs = {"rf": np.sort(np.linspace(0, 1, 101))}
    members = {"rf": _BoomTree()}
    analyzer = MemberContributionAnalyzer(weights, refs)
    tabular = TabularAttributor(members, weights, COLUMNS)
    collector = EvidenceCollector(analyzer, tabular,
                                  SequenceAttributor({}), COLUMNS)
    eng = ExplanationEngine(RiskInterpreter(THRESHOLD), collector,
                            ReasonGenerator(COLUMNS))
    df = pd.DataFrame(np.zeros((1, len(COLUMNS))), columns=COLUMNS)
    df.insert(0, "url", ["http://a.test"])
    exp = eng.explain_batch(df, {"rf": np.array([0.9])}, [0.9], [True],
                            [None])[0]
    assert exp.status is ExplanationStatus.PARTIAL


def test_from_ensemble_wires_the_stack():
    class _FakeEnsemble:
        weights = {"rf": 0.4, "cnn": 0.6}
        references = _references()
        operating_threshold = THRESHOLD
        tabular_columns = COLUMNS

        @property
        def members(self):
            return _members()

    eng = ExplanationEngine.from_ensemble(_FakeEnsemble())
    exps = eng.explain_batch(_composite(1), _scores(1), [0.9], [True], _schemes(1))
    assert exps[0].status is ExplanationStatus.OK
    assert exps[0].risk.level is RiskLevel.HIGH
