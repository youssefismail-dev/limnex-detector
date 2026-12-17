"""
tests/test_smoke_model.py

Smoke test of the real model: loads v3.9.4 from the model cache and checks two
invented links. Skipped when the model files have not been downloaded
(`limnex-detector download`).

Run with: pytest tests/test_smoke_model.py
"""

import pytest

from limnex_detector.model_files import MODEL_VERSION, ModelFilesError, file_status

RISKY_LINK = "example-bank-login.test/verify-account"
PLAIN_LINK = "www.example.com/about-us"  # an inner page: a popular home page is answered by policy, not the model


def _model_files_present() -> bool:
    try:
        return all(s.state == "ok" for s in file_status(MODEL_VERSION, check_sha=False))
    except ModelFilesError:
        return False


pytestmark = pytest.mark.skipif(not _model_files_present(),
                                reason="model files not downloaded (run `limnex-detector download`)")


@pytest.fixture(scope="module")
def scorer():
    from limnex_detector import load_scorer

    return load_scorer(with_explanation=True)


def test_the_real_model_checks_two_invented_links(scorer):
    from limnex_detector.serving import ScoreStatus

    assert scorer.model_version == MODEL_VERSION
    risky, plain = scorer.score_batch([RISKY_LINK, PLAIN_LINK], include_explanation=True)
    for result in (risky, plain):
        assert result.status is ScoreStatus.SCORED and result.decision_source == "model"
        assert 0.0 <= result.probability <= 1.0
        assert result.level in ("red", "amber", "none")
        assert set(result.member_scores) == {"rf", "cb", "cnn", "t"}
        assert result.scheme_assumed is True
    assert risky.reasons, "an explained result carries reasons"
    assert risky.probability > plain.probability


def test_a_single_link_scores_the_same_twice(scorer):
    first = scorer.score(RISKY_LINK).probability
    assert scorer.score(RISKY_LINK).probability == first
