"""
explanation/risk_interpreter.py

RiskInterpreter: maps a calibrated probability (plus the decision and the
members' agreement) to a human-facing RiskLevel with a confidence signal.

Honest stance (documented default, NOT ground truth)
----------------------------------------------------
The absolute calibrated probability DRIFTS under distribution shift (proven
in the calibration phase): its ordering is trustworthy, its absolute value
and the val-tuned threshold's real FPR are not, on novel traffic. So the
risk bands here are a *documented, versioned default* — the same stance the
serving path takes on the operating threshold. The band boundary that
matters (SUSPICIOUS) is pinned to the ensemble's OPERATING THRESHOLD, so
"flagged as phishing" (decision=True) always corresponds to level ≥
SUSPICIOUS — the risk label can never contradict the decision.

Confidence is a SECONDARY, honest signal derived from member agreement: when
the members disagree on direction, the verdict is reported as lower
confidence even if the probability is extreme. It never changes the level.

Pure function of its inputs; no I/O, no model handles.
"""

from __future__ import annotations

from typing import Optional, Sequence

from .contracts import MemberContribution, RiskAssessment, RiskLevel

#: Fixed probability cut points ABOVE the operating threshold (documented
#: default). Below the threshold the split is BENIGN vs LOW at `benign_below`.
DEFAULT_HIGH_BAND = 0.80        # SUSPICIOUS -> HIGH
DEFAULT_CRITICAL_BAND = 0.95    # HIGH -> CRITICAL
DEFAULT_BENIGN_BELOW = 0.20     # BENIGN if p < this (and below threshold)


class RiskInterpreter:
    """Calibrated probability + agreement -> RiskAssessment."""

    def __init__(
        self,
        operating_threshold: float,
        benign_below: float = DEFAULT_BENIGN_BELOW,
        high_band: float = DEFAULT_HIGH_BAND,
        critical_band: float = DEFAULT_CRITICAL_BAND,
    ) -> None:
        if not (0.0 <= benign_below <= operating_threshold <= high_band
                <= critical_band <= 1.0):
            raise ValueError(
                "risk bands must satisfy 0 <= benign_below <= operating_threshold "
                f"<= high_band <= critical_band <= 1; got {benign_below}, "
                f"{operating_threshold}, {high_band}, {critical_band}."
            )
        self._threshold = operating_threshold
        self._benign_below = benign_below
        self._high = high_band
        self._critical = critical_band

    def assess(
        self,
        probability: float,
        decision: bool,
        member_contributions: Optional[Sequence[MemberContribution]] = None,
    ) -> RiskAssessment:
        """Interpret a scored URL's probability into a risk band."""
        level = self._level(probability)
        agreement, confidence = self._agreement(member_contributions, decision)
        return RiskAssessment(
            level=level,
            probability=probability,
            confidence=confidence,
            agreement=agreement,
            detail=self._detail(level, confidence),
        )

    @classmethod
    def blocked(cls, detail: str) -> RiskAssessment:
        """A rejected (dangerous/unsupported) scheme: no score, BLOCKED."""
        return RiskAssessment(
            level=RiskLevel.BLOCKED, probability=None,
            confidence="high", agreement=None, detail=detail,
        )

    # ------------------------------------------------------------------ #

    def _level(self, p: float) -> RiskLevel:
        if p >= self._critical:
            return RiskLevel.CRITICAL
        if p >= self._high:
            return RiskLevel.HIGH
        if p >= self._threshold:
            return RiskLevel.SUSPICIOUS
        if p < self._benign_below:
            return RiskLevel.BENIGN
        return RiskLevel.LOW

    @staticmethod
    def _agreement(
        contributions: Optional[Sequence[MemberContribution]],
        decision: bool,
    ) -> tuple[Optional[float], str]:
        """Fraction of members whose contribution points the verdict's way.

        Direction of the verdict: phishing (decision=True) -> positive
        contribution agrees; legitimate -> negative agrees. A member whose
        contribution is ~0 is counted as neutral (does not agree).
        """
        if not contributions:
            return None, "moderate"
        want_positive = decision
        agree = sum(
            1 for c in contributions
            if (c.contribution > 0) == want_positive and c.contribution != 0.0
        )
        agreement = agree / len(contributions)
        if agreement >= 0.75:
            confidence = "high"
        elif agreement >= 0.5:
            confidence = "moderate"
        else:
            confidence = "low"
        return agreement, confidence

    @staticmethod
    def _detail(level: RiskLevel, confidence: str) -> str:
        return f"Risk assessed {level.value} ({confidence} confidence)."
