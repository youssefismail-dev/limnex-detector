"""
tests/test_serving_scorer.py

PhishingScorer (serving/scorer.py): the composition root of the V1
inference path. Uses a fake ensemble + the real normalizer/validator/
extractor, so what's tested is the ORCHESTRATION contract:

- fail-closed: invalid URLs never reach the ensemble; a structured
  INVALID result comes back; extraction failures yield ERROR,
- the composite frame carries url + the active features,
- batch: one ensemble pass, order preserved, mixed valid/invalid,
- structured logs are emitted,
- the registry resolves versions and fails loudly on unknown ones.

Run with: pytest tests/test_serving_scorer.py
"""

import json
import logging

import numpy as np
import pytest

from limnex_detector.feature_engineering.url_extractor import URLExtractor
from limnex_detector.serving.registry import list_versions, resolve_bundle
from limnex_detector.serving.score_result import ScoreStatus
from limnex_detector.serving.scorer import PhishingScorer

ACTIVE = URLExtractor.feature_names()[:5]     # a small real feature subset


class _FakeEnsemble:
    """Deterministic ensemble stand-in recording what it was given."""

    def __init__(self):
        self.version = "fake-v9"
        self.operating_threshold = 0.5
        self.tabular_columns = list(ACTIVE)
        self.calls = []

    def score_with_members(self, X):
        self.calls.append(X.copy())
        proba = np.linspace(0.1, 0.9, len(X))
        return proba, {"m1": proba, "m2": 1 - proba}

    def decide(self, proba, X=None):
        return np.asarray(proba) >= self.operating_threshold

    @property
    def weights(self):
        return {"m1": 0.5, "m2": 0.5}


@pytest.fixture()
def scorer():
    return PhishingScorer(ensemble=_FakeEnsemble())


def test_valid_url_is_scored(scorer):
    result = scorer.score("http://phish-example.test/login")
    assert result.status is ScoreStatus.SCORED
    assert result.model_version == "fake-v9"
    assert 0.0 <= result.probability <= 1.0
    assert result.decision == (result.probability >= 0.5)
    assert set(result.member_scores) == {"m1", "m2"}

def test_normalization_is_applied_before_scoring(scorer):
    # Whitespace is stripped, and a scheme-less input is resolved to HTTPS
    # by the product-layer SchemeResolver (NOT the http:// the shared
    # normalizer would default to).
    result = scorer.score("  bare-domain.test/path  ")
    assert result.status is ScoreStatus.SCORED
    assert result.url_normalized == "https://bare-domain.test/path"
    assert result.scheme_assumed is True
    assert result.scheme_resolution == "assumed_https"
    assert result.url_input == "  bare-domain.test/path  "

def test_explicit_http_is_honored_by_scorer(scorer):
    # An EXPLICIT http:// is respected exactly (never upgraded to https).
    result = scorer.score("http://a.test/login")
    assert result.status is ScoreStatus.SCORED
    assert result.url_normalized == "http://a.test/login"
    assert result.scheme_assumed is False
    assert result.scheme_resolution == "explicit_http"

def test_dangerous_scheme_is_rejected_without_touching_models(scorer):
    result = scorer.score("javascript:alert(1)")
    assert result.status is ScoreStatus.INVALID
    assert result.scheme_resolution == "rejected_dangerous"
    assert result.url_input == "javascript:alert(1)"
    assert scorer._ensemble.calls == []          # models never consulted

def test_unsupported_scheme_is_rejected(scorer):
    result = scorer.score("ftp://files.test/a")
    assert result.status is ScoreStatus.INVALID
    assert result.scheme_resolution == "rejected_unsupported"

def test_dangerous_scheme_emits_security_log(scorer, caplog):
    with caplog.at_level(logging.WARNING, logger="serving.scorer"):
        scorer.score("data:text/html,<script>")
    events = [json.loads(r.message) for r in caplog.records
              if r.name == "serving.scorer"]
    assert any(e.get("event") == "dangerous_scheme_rejected"
               and e.get("scheme") == "data" for e in events)

def test_batch_summary_logs_scheme_resolutions(scorer, caplog):
    with caplog.at_level(logging.INFO, logger="serving.scorer"):
        scorer.score_batch(["google.com", "http://a.test/x", "javascript:x"])
    batch = [json.loads(r.message) for r in caplog.records
             if r.name == "serving.scorer"
             and json.loads(r.message).get("event") == "score_batch"][0]
    assert batch["scheme_resolutions"]["assumed_https"] == 1
    assert batch["scheme_resolutions"]["explicit_http"] == 1
    assert batch["scheme_resolutions"]["rejected_dangerous"] == 1

def test_invalid_url_fails_closed_without_touching_models(scorer):
    result = scorer.score("http://")             # no hostname
    assert result.status is ScoreStatus.INVALID
    assert result.probability is None and result.decision is None
    assert scorer._ensemble.calls == []          # models never consulted

def test_non_string_is_invalid_not_exception(scorer):
    result = scorer.score(None)                  # type: ignore[arg-type]
    assert result.status is ScoreStatus.INVALID

def test_composite_frame_carries_url_and_active_features(scorer):
    scorer.score("http://a.test/x")
    frame = scorer._ensemble.calls[0]
    assert list(frame.columns) == ["url"] + list(ACTIVE)

def test_extraction_failure_yields_error(scorer):
    class _Boom:
        def extract(self, url):
            raise RuntimeError("boom")
    broken = PhishingScorer(ensemble=_FakeEnsemble(), extractor=_Boom())
    result = broken.score("http://a.test/x")
    assert result.status is ScoreStatus.ERROR
    assert "boom" in result.detail

def test_ensemble_failure_yields_error_not_exception():
    class _Failing(_FakeEnsemble):
        def score_with_members(self, X):
            raise RuntimeError("inference exploded")
    result = PhishingScorer(ensemble=_Failing()).score("http://a.test/x")
    assert result.status is ScoreStatus.ERROR

def test_batch_preserves_order_and_mixes_statuses(scorer):
    urls = ["http://ok1.test/a", "http://", "ok2.test/b", 12345]
    results = scorer.score_batch(urls)
    assert [r.status for r in results] == [
        ScoreStatus.SCORED, ScoreStatus.INVALID, ScoreStatus.SCORED, ScoreStatus.INVALID,
    ]
    assert len(scorer._ensemble.calls) == 1      # ONE batched ensemble pass
    assert len(scorer._ensemble.calls[0]) == 2   # only the two valid rows


# ---------------------------------------------------------------------- #
# feature_validation="batch": a scale optimization that must NOT change   #
# any score. Validation only inspects features, so validating the whole   #
# batch once is bit-identical to validating each row, and much cheaper.   #
#                                                                         #
# ---------------------------------------------------------------------- #

def test_batch_validation_is_bit_identical_to_per_row(scorer):
    urls = ["http://a.test/x", "https://b.test", "  bare.test/p  ",
            "ftp://nope", "", "http://c.test/login?q=1", 999]
    per_row = scorer.score_batch(urls, feature_validation="per_row")
    batch = scorer.score_batch(urls, feature_validation="batch")
    key = lambda r: (r.status, r.probability, r.decision, r.url_normalized)
    assert [key(r) for r in per_row] == [key(r) for r in batch]

def test_invalid_feature_validation_mode_raises(scorer):
    with pytest.raises(ValueError):
        scorer.score_batch(["http://a.test"], feature_validation="bogus")

def test_batch_validation_fallback_isolates_the_bad_row():
    """On a batch-validation failure, only the offending row is marked ERROR
    and pruned; the rest are scored exactly as in per_row mode."""
    import pandas as pd
    from limnex_detector.validation.feature_validator import FeatureValidationError

    class _MarkerValidator:
        SENTINEL = -999.0
        def validate(self, X):                    # raises iff a row is marked
            if (X.to_numpy() == self.SENTINEL).any():
                raise FeatureValidationError("marker row")
            return X

    class _Res:
        class resolution:
            value = "assumed_https"

    sc = PhishingScorer(ensemble=_FakeEnsemble(), feature_validator=_MarkerValidator())
    cols = list(ACTIVE)
    def _row(url, marked):
        vals = [(_MarkerValidator.SENTINEL if marked else 1.0)] + [1.0] * (len(cols) - 1)
        r = pd.DataFrame([vals], columns=cols); r.insert(0, "url", url); return r

    valid_rows = [_row("u0", False), _row("u1", True), _row("u2", False)]
    valid_indices = [0, 1, 2]
    composite = pd.concat(valid_rows, ignore_index=True)
    results = [None, None, None]
    urls = normalized = ["u0", "u1", "u2"]
    resolutions = [_Res(), _Res(), _Res()]

    comp, idx = sc._validate_batch_features(
        composite, valid_rows, valid_indices, results, urls, normalized, resolutions)
    assert idx == [0, 2]                           # bad row pruned
    assert len(comp) == 2
    assert results[1] is not None and results[1].status is ScoreStatus.ERROR
    assert results[0] is None and results[2] is None   # survivors untouched here


def test_structured_logs_are_emitted(scorer, caplog):
    with caplog.at_level(logging.INFO, logger="serving.scorer"):
        scorer.score("http://a.test/x")
    payloads = [json.loads(r.message) for r in caplog.records
                if r.name == "serving.scorer"]
    batch_events = [p for p in payloads if p.get("event") == "score_batch"]
    assert batch_events and batch_events[0]["model_version"] == "fake-v9"
    assert "latency_ms" in batch_events[0]

def test_score_result_serializes(scorer):
    payload = scorer.score("http://a.test/x").as_dict()
    json.dumps(payload)                          # JSON-ready for the REST API
    assert payload["status"] == "scored"


# --------------------------------------------------------------------------- #
# Registry convention                                                          #
# --------------------------------------------------------------------------- #

def test_registry_lists_and_resolves(tmp_path):
    from limnex_detector.ensemble.ensemble_scorer import SCORER_MANIFEST
    (tmp_path / "v1.0").mkdir()
    (tmp_path / "v1.0" / SCORER_MANIFEST).write_text("{}", encoding="utf-8")
    (tmp_path / "junk").mkdir()                  # no manifest -> not a version
    assert list_versions(tmp_path) == ["v1.0"]
    assert resolve_bundle("v1.0", tmp_path).name == "v1.0"

def test_registry_unknown_version_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError, match="available"):
        resolve_bundle("v9.9", tmp_path)


# --------------------------------------------------------------------------- #
# Explanation Engine integration (wiring: flag, field attachment, fail-open)   #
# --------------------------------------------------------------------------- #

from limnex_detector.explanation.contracts import (
    EXPLANATION_VERSION, Explanation, ExplanationStatus, MemberContribution,
    Reason, ReasonDirection, EvidenceSource, RiskAssessment, RiskLevel,
)


def _explanation(level=RiskLevel.SUSPICIOUS, p=0.7):
    return Explanation(
        risk=RiskAssessment(level, p, "high", 1.0, "d"),
        reasons=(Reason("feature:x", "X", "because", ReasonDirection.TOWARD_PHISHING,
                        EvidenceSource.FEATURE, 0.4),),
        member_contributions=(MemberContribution("m1", 0.7, 0.7, 0.5, 0.1),),
        status=ExplanationStatus.OK, version=EXPLANATION_VERSION,
    )


class _FakeExplainer:
    def __init__(self):
        self.batch_calls = 0

    def explain_batch(self, composite, member_scores, probabilities, decisions, schemes):
        self.batch_calls += 1
        return [_explanation() for _ in range(len(composite))]

    def explain_rejected(self, scheme_evidence):
        return Explanation(
            risk=RiskInterpreter_blocked(scheme_evidence.detail),
            reasons=(Reason(f"scheme:{scheme_evidence.resolution}", "Scheme rejected",
                            scheme_evidence.detail, ReasonDirection.INFORMATIONAL,
                            EvidenceSource.SCHEME, 0.0, faithfulness="not_applicable"),),
            member_contributions=(), status=ExplanationStatus.OK,
            version=EXPLANATION_VERSION,
        )


def RiskInterpreter_blocked(detail):
    return RiskAssessment(RiskLevel.BLOCKED, None, "high", None, detail)


@pytest.fixture()
def explaining_scorer():
    return PhishingScorer(ensemble=_FakeEnsemble(), explainer=_FakeExplainer())


def test_explanation_attached_by_default_when_explainer_present(explaining_scorer):
    r = explaining_scorer.score("http://a.test/x")
    assert r.threat_level == RiskLevel.SUSPICIOUS.value
    assert r.reasons and r.reasons[0]["source"] == "feature"
    assert r.member_contributions and r.member_contributions[0]["member"] == "m1"
    assert r.explanation_status == "ok"
    assert r.explanation_version == EXPLANATION_VERSION


def test_include_explanation_false_skips_it(explaining_scorer):
    r = explaining_scorer.score("http://a.test/x", include_explanation=False)
    assert r.status is ScoreStatus.SCORED
    assert r.threat_level is None and r.reasons is None
    assert explaining_scorer._explainer.batch_calls == 0     # not even computed


def test_no_explainer_means_no_explanation(scorer):
    r = scorer.score("http://a.test/x")                      # scorer has no explainer
    assert r.status is ScoreStatus.SCORED and r.threat_level is None


def test_rejected_scheme_gets_blocked_explanation(explaining_scorer):
    r = explaining_scorer.score("javascript:alert(1)")
    assert r.status is ScoreStatus.INVALID
    assert r.threat_level == RiskLevel.BLOCKED.value
    assert any("javascript" in reason["detail"] for reason in r.reasons)


def test_explanation_failure_is_fail_open(scorer_factory=None):
    # A broken explainer must not sink an already-valid score.
    class _BoomExplainer:
        def explain_batch(self, *a, **k):
            raise RuntimeError("explain boom")
    s = PhishingScorer(ensemble=_FakeEnsemble(), explainer=_BoomExplainer())
    r = s.score("http://a.test/x")
    assert r.status is ScoreStatus.SCORED                     # score survived
    assert r.probability is not None
    assert r.threat_level is None                            # explanation dropped


def test_explained_result_serializes(explaining_scorer):
    payload = explaining_scorer.score("http://a.test/x").as_dict()
    json.dumps(payload)
    assert payload["explanation_version"] == EXPLANATION_VERSION
