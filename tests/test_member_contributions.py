"""
tests/test_member_contributions.py

MemberContributionAnalyzer (explanation/member_contributions.py): the exact
fusion decomposition that is the backbone of every explanation.

The property that matters most: the decomposition is EXACT — the
contributions reconstruct the scorer's own fused rank score, not merely a
plausible split. We assert that against the EnsembleScorer's real fusion.

Run with: pytest tests/test_member_contributions.py
"""

import numpy as np
import pytest

from limnex_detector.explanation.member_contributions import (
    NEUTRAL_QUANTILE,
    MemberContributionAnalyzer,
)
from limnex_detector.ensemble.ensemble_scorer import reference_quantiles


@pytest.fixture()
def fusion_state():
    weights = {"rf": 0.2, "cb": 0.3, "cnn": 0.5}
    references = {
        "rf": np.sort(np.linspace(0.0, 1.0, 101)),
        "cb": np.sort(np.linspace(0.0, 1.0, 51)),
        "cnn": np.sort(np.linspace(0.0, 1.0, 201)),
    }
    return weights, references


def test_contribution_formula_is_weight_times_quantile_minus_half(fusion_state):
    weights, references = fusion_state
    analyzer = MemberContributionAnalyzer(weights, references)
    scores = {"rf": 0.9, "cb": 0.1, "cnn": 0.5}
    contribs = {c.member: c for c in analyzer.analyze(scores)}
    for m in weights:
        q = reference_quantiles(references[m], np.array([scores[m]]))[0]
        assert contribs[m].quantile == pytest.approx(q)
        assert contribs[m].contribution == pytest.approx(
            weights[m] * (q - NEUTRAL_QUANTILE)
        )


def test_decomposition_reconstructs_the_fused_score_exactly(fusion_state):
    # The faithfulness property: Σ c_m + 0.5 == the scorer's fused value.
    weights, references = fusion_state
    analyzer = MemberContributionAnalyzer(weights, references)
    scores = {"rf": 0.73, "cb": 0.22, "cnn": 0.66}

    fused_scorer = sum(
        weights[m] * reference_quantiles(references[m], np.array([scores[m]]))[0]
        for m in weights
    )
    contribs = analyzer.analyze(scores)
    assert MemberContributionAnalyzer.fused_from(contribs) == pytest.approx(fused_scorer)


def test_neutral_member_contributes_zero(fusion_state):
    weights, references = fusion_state
    analyzer = MemberContributionAnalyzer(weights, references)
    # A score at the reference median has quantile ~0.5 -> ~0 contribution.
    contribs = {c.member: c for c in analyzer.analyze({"rf": 0.5, "cb": 0.5, "cnn": 0.5})}
    for m in weights:
        assert contribs[m].contribution == pytest.approx(0.0, abs=0.02)


def test_results_sorted_by_absolute_contribution(fusion_state):
    weights, references = fusion_state
    analyzer = MemberContributionAnalyzer(weights, references)
    contribs = analyzer.analyze({"rf": 0.95, "cb": 0.05, "cnn": 0.55})
    magnitudes = [abs(c.contribution) for c in contribs]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_sign_follows_direction(fusion_state):
    weights, references = fusion_state
    analyzer = MemberContributionAnalyzer(weights, references)
    contribs = {c.member: c for c in analyzer.analyze({"rf": 0.99, "cb": 0.01, "cnn": 0.5})}
    assert contribs["rf"].contribution > 0     # high score -> pushes phishing
    assert contribs["cb"].contribution < 0     # low score -> pushes legitimate


def test_key_mismatch_is_rejected():
    with pytest.raises(ValueError, match="share the same member keys"):
        MemberContributionAnalyzer({"a": 1.0}, {"b": np.array([0.5])})


def test_missing_member_score_is_rejected(fusion_state):
    weights, references = fusion_state
    analyzer = MemberContributionAnalyzer(weights, references)
    with pytest.raises(ValueError, match="missing members"):
        analyzer.analyze({"rf": 0.5, "cb": 0.5})     # cnn missing
