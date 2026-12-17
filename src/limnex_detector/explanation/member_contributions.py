"""
explanation/member_contributions.py

MemberContributionAnalyzer: the exact, always-on decomposition of the fused
ensemble score into per-member contributions.

Why this is the backbone of the explanation
--------------------------------------------
The EnsembleScorer fuses members as

    fused = Σ_m  w_m · q_m ,   q_m = reference_quantile(score_m) ∈ [0, 1]
    proba = calibrator(fused)          # a MONOTONE final squashing

With the neutral baseline q = 0.5 (a member scoring at its own reference
median contributes nothing), each member's signed contribution is

    c_m = w_m · (q_m − 0.5)     and     Σ_m c_m + 0.5 = fused.

This is EXACT arithmetic, not an approximation — "the character models drove
60% of this verdict" is a fact, computed for free from values the serving
path already produced (`score_with_members`). The isotonic calibrator is
monotone, so it preserves ordering and the SIGN of every contribution; the
contributions are reported on the fused-rank scale (stated honestly).

This component is a PURE function of (weights, references, member scores):
it takes no model handles and performs no I/O, so it is trivially testable
and cannot perturb scoring.
"""

from __future__ import annotations

from typing import Collection, List, Mapping

import numpy as np

from limnex_detector.ensemble.ensemble_scorer import reference_quantiles

from .contracts import MemberContribution

#: The neutral quantile — a member at its reference median is uninformative.
NEUTRAL_QUANTILE = 0.5


class MemberContributionAnalyzer:
    """Decomposes one URL's fused score into exact per-member contributions."""

    def __init__(
        self,
        weights: Mapping[str, float],
        references: Mapping[str, np.ndarray],
    ) -> None:
        """
        Parameters
        ----------
        weights : the fusion weights (EnsembleScorer.weights).
        references : each member's SORTED reference score distribution
            (the same arrays the scorer fuses against). Keys must match
            `weights` exactly — a mismatch is a wiring bug, raised loudly.
        """
        if set(weights) != set(references):
            raise ValueError(
                "weights and references must share the same member keys; "
                f"got {sorted(weights)} vs {sorted(references)}."
            )
        self._weights = dict(weights)
        self._references = {k: np.asarray(v) for k, v in references.items()}

    def analyze(self, member_scores: Mapping[str, float],
                abstained: Collection[str] = ()) -> List[MemberContribution]:
        """Decompose a SINGLE URL's member scores into contributions.

        `member_scores` maps member key -> that member's raw P(phishing)
        for one URL (a single row of `EnsembleScorer.score_with_members`).
        `abstained` names the members the scorer neutralised for this URL
        (IDN hosts): they sit at the neutral quantile and contribute 0, exactly
        as in the fusion, so Σ c + 0.5 = fused holds on those rows too.
        Returns contributions sorted by descending |contribution| — the
        order the ReasonGenerator ranks against.
        """
        missing = set(self._weights) - set(member_scores)
        if missing:
            raise ValueError(f"member_scores is missing members {sorted(missing)}.")

        contributions: List[MemberContribution] = []
        for member, weight in self._weights.items():
            raw = float(member_scores[member])
            quantile = (NEUTRAL_QUANTILE if member in abstained else float(
                reference_quantiles(self._references[member], np.array([raw]))[0]
            ))
            contributions.append(MemberContribution(
                member=member,
                raw_score=raw,
                quantile=quantile,
                weight=float(weight),
                contribution=float(weight) * (quantile - NEUTRAL_QUANTILE),
            ))

        contributions.sort(key=lambda c: abs(c.contribution), reverse=True)
        return contributions

    @staticmethod
    def fused_from(contributions: List[MemberContribution]) -> float:
        """Reconstruct the fused rank score from contributions (Σ c + 0.5).

        Exposed for verification/tests: it must equal the scorer's internal
        fused value up to floating-point noise, proving the decomposition is
        exact rather than merely plausible.
        """
        return NEUTRAL_QUANTILE + sum(c.contribution for c in contributions)
