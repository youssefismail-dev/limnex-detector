"""
explanation/contracts.py

The immutable data contracts every Explanation Engine component speaks
. Kept in one module so the collectors,
the ReasonGenerator, the RiskInterpreter, and the facade share exactly one
vocabulary — and so the JSON surface the REST API serialises has a single
definition.

Design notes
------------
- Everything here is a frozen dataclass or an Enum: an explanation is a
  *record of what the model did*, produced once and never mutated.
- `EXPLANATION_VERSION` versions this contract independently of the model
  (`model_version`): the explanation schema will evolve on its own cadence,
  and consumers branch on it.
- Faithfulness is encoded, not assumed: `FeatureAttribution.faithful` and
  `Reason.faithfulness` record whether a number is an exact attribution
  (TreeSHAP, fusion arithmetic) or an advisory approximation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple

#: Version of the explanation contract (independent of model_version).
EXPLANATION_VERSION = "v1.0"


class RiskLevel(str, Enum):
    """Human-facing risk band (RiskInterpreter output)."""

    BENIGN = "benign"
    LOW = "low"
    SUSPICIOUS = "suspicious"
    HIGH = "high"
    CRITICAL = "critical"
    BLOCKED = "blocked"        # scheme rejected; no model score was produced


class ExplanationStatus(str, Enum):
    """Whether the explanation is complete, degraded, or absent."""

    OK = "ok"                  # every requested collector succeeded
    PARTIAL = "partial"        # some evidence degraded (fail-open); score valid
    UNAVAILABLE = "unavailable"  # explanation could not be produced at all


class EvidenceSource(str, Enum):
    """Where a piece of evidence / a reason originated."""

    MEMBER = "member"          # a model's contribution to the fused score
    FEATURE = "feature"        # an engineered tabular feature (SHAP)
    SUBSTRING = "substring"    # a salient URL substring (char saliency)
    SCHEME = "scheme"          # SchemeResolver metadata


class ReasonDirection(str, Enum):
    """Which way a reason pushes the verdict."""

    TOWARD_PHISHING = "toward_phishing"
    TOWARD_LEGITIMATE = "toward_legitimate"
    INFORMATIONAL = "informational"   # e.g. "HTTPS assumed" — not a signal


# --------------------------------------------------------------------------- #
# Evidence (produced by EvidenceCollector, consumed by ReasonGenerator)        #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MemberContribution:
    """One member's exact, signed contribution to the fused rank score.

    `contribution = weight * (quantile - 0.5)`, so the contributions plus the
    0.5 neutral baseline reconstruct the pre-calibration fused score exactly.
    """

    member: str
    raw_score: float           # the member's raw P(phishing) on its view
    quantile: float            # reference quantile of raw_score in [0, 1]
    weight: float              # fusion weight
    contribution: float        # weight * (quantile - 0.5); signed

    def as_dict(self) -> dict:
        return {
            "member": self.member,
            "raw_score": self.raw_score,
            "quantile": self.quantile,
            "weight": self.weight,
            "contribution": self.contribution,
        }


@dataclass(frozen=True)
class FeatureAttribution:
    """A tabular feature's local attribution for a single URL."""

    feature: str
    value: float               # the extracted feature value
    attribution: float         # signed local contribution (SHAP if faithful)
    faithful: bool             # True = exact SHAP; False = advisory fallback

    def as_dict(self) -> dict:
        return {
            "feature": self.feature,
            "value": self.value,
            "attribution": self.attribution,
            "faithful": self.faithful,
        }


@dataclass(frozen=True)
class SubstringSaliency:
    """A salient contiguous slice of the URL (character-model attribution)."""

    text: str
    start: int
    end: int                   # exclusive
    score: float               # aggregated saliency (non-negative)

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "score": self.score,
        }


@dataclass(frozen=True)
class SchemeEvidence:
    """SchemeResolver's decision, lifted into the evidence vocabulary."""

    resolution: str            # SchemeResolution value
    accepted: bool
    https_assumed: bool
    detail: str
    scheme: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "resolution": self.resolution,
            "accepted": self.accepted,
            "https_assumed": self.https_assumed,
            "detail": self.detail,
            "scheme": self.scheme,
        }


@dataclass(frozen=True)
class OverrideEvidence:
    """The confidence override decided this URL's score: the override member's
    own calibrated probability was higher than the calibrated fusion's, so it
    became the final probability (bundles with an override). Both numbers are the scorer's own."""

    member: str
    member_probability: float      # the override member's calibrated P(phishing)
    fusion_probability: float      # the calibrated weighted fusion's, before the override

    def as_dict(self) -> dict:
        return {
            "member": self.member,
            "member_probability": self.member_probability,
            "fusion_probability": self.fusion_probability,
        }


@dataclass(frozen=True)
class Evidence:
    """The complete, immutable evidence bundle for one URL.

    `partial` is True when any sub-collector degraded (fail-open): the score
    is still valid, but some evidence (e.g. SHAP or saliency) is missing.
    `override` is set only when a confidence override decided the score.
    """

    member_contributions: Tuple[MemberContribution, ...] = ()
    feature_attributions: Tuple[FeatureAttribution, ...] = ()
    substrings: Tuple[SubstringSaliency, ...] = ()
    scheme: Optional[SchemeEvidence] = None
    partial: bool = False
    override: Optional[OverrideEvidence] = None

    def as_dict(self) -> dict:
        return {
            "member_contributions": [m.as_dict() for m in self.member_contributions],
            "feature_attributions": [f.as_dict() for f in self.feature_attributions],
            "substrings": [s.as_dict() for s in self.substrings],
            "scheme": self.scheme.as_dict() if self.scheme else None,
            "partial": self.partial,
            "override": self.override.as_dict() if self.override else None,
        }


# --------------------------------------------------------------------------- #
# Risk (produced by RiskInterpreter)                                           #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RiskAssessment:
    """The risk band plus a confidence signal derived from member agreement."""

    level: RiskLevel
    probability: Optional[float]     # None when BLOCKED (no score)
    confidence: str                  # "high" | "moderate" | "low"
    agreement: Optional[float]       # share of members agreeing with the verdict
    detail: str

    def as_dict(self) -> dict:
        return {
            "level": self.level.value,
            "probability": self.probability,
            "confidence": self.confidence,
            "agreement": self.agreement,
            "detail": self.detail,
        }


# --------------------------------------------------------------------------- #
# Reason (produced by ReasonGenerator; the human-facing output)                #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Reason:
    """One ranked, human-readable reason, traceable to its evidence."""

    code: str                        # stable machine key, e.g. "scheme_assumed_https"
    title: str                       # short human label
    detail: str                      # one-sentence explanation
    direction: ReasonDirection
    source: EvidenceSource
    contribution: float              # signed magnitude used for ranking
    evidence: Dict[str, object] = field(default_factory=dict)
    faithfulness: str = "exact"      # "exact" | "advisory" | "not_applicable"

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "title": self.title,
            "detail": self.detail,
            "direction": self.direction.value,
            "source": self.source.value,
            "contribution": self.contribution,
            "evidence": self.evidence,
            "faithfulness": self.faithfulness,
        }


# --------------------------------------------------------------------------- #
# Explanation (produced by the ExplanationEngine facade; enriches ScoreResult) #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Explanation:
    """The full explanation for one scored URL — the facade's output."""

    risk: RiskAssessment
    reasons: Tuple[Reason, ...]
    member_contributions: Tuple[MemberContribution, ...]
    status: ExplanationStatus
    version: str = EXPLANATION_VERSION

    def as_dict(self) -> dict:
        return {
            "risk": self.risk.as_dict(),
            "reasons": [r.as_dict() for r in self.reasons],
            "member_contributions": [m.as_dict() for m in self.member_contributions],
            "status": self.status.value,
            "version": self.version,
        }
