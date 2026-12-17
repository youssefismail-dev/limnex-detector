"""
tests/test_api_schema_drift.py

Drift guard: PredictResponse is a TYPED MIRROR of ScoreResult.as_dict(); the
dict remains the single source of truth. If a field is added to ScoreResult
without mirroring it in the API schema (or vice versa), this fails — the same
anti-drift discipline used across the project.

Also checks the URL-redaction helper (api/logging.py) never leaks the
query/fragment when redaction is on.

Run with: pytest tests/test_api_schema_drift.py
"""

from limnex_detector.api.logging import redact_url
from limnex_detector.api.schemas import PredictResponse
from limnex_detector.serving.score_result import ScoreResult, ScoreStatus


def test_predict_response_mirrors_score_result_exactly():
    result_keys = set(ScoreResult(
        status=ScoreStatus.SCORED, url_normalized="x", model_version="v",
    ).as_dict().keys())
    schema_keys = set(PredictResponse.model_fields.keys())
    assert schema_keys == result_keys, (
        f"drift: only in ScoreResult={result_keys - schema_keys}, "
        f"only in PredictResponse={schema_keys - result_keys}")


def test_redaction_strips_query_and_fragment():
    raw = "http://host.test/path?token=SECRET#frag"
    redacted = redact_url(raw, redact=True)
    assert "SECRET" not in redacted
    assert "path" not in redacted
    assert "host.test" in redacted          # host kept for triage


def test_redaction_off_returns_raw():
    raw = "http://host.test/p?q=1"
    assert redact_url(raw, redact=False) == raw
