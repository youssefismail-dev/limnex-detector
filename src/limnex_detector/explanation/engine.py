"""
explanation/engine.py

ExplanationEngine: the facade that assembles the full explanation for a
scored batch — risk band, ranked reasons, and status — from the collection
layer (EvidenceCollector), the RiskInterpreter, and the ReasonGenerator.

Contracts it upholds
--------------------
- It EXPLAINS; it never decides. It consumes probabilities/decisions/member
  scores produced by the EnsembleScorer and never recomputes them.
- Fail-open: any per-row synthesis error yields an UNAVAILABLE explanation
  over an already-valid score — never an exception, never a fabricated
  reason. A degraded evidence bundle yields PARTIAL.
- `from_ensemble` builds the whole stack from a loaded EnsembleScorer via
  read-only accessors, so the serving layer wires it in one call.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Callable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .contracts import (
    EXPLANATION_VERSION,
    Explanation,
    ExplanationStatus,
    OverrideEvidence,
    SchemeEvidence,
)
from .evidence_collector import EvidenceCollector
from .member_contributions import MemberContributionAnalyzer
from .reason_generator import ReasonGenerator
from .risk_interpreter import DEFAULT_BENIGN_BELOW, RiskInterpreter
from .sequence_attributor import SequenceAttributor
from .tabular_attributor import TabularAttributor

logger = logging.getLogger("explanation.engine")

#: Serving-only SHAP latency control. NEVER touches scoring or the RF model --
#: it only bounds how many of the RF's 300 trees TreeSHAP walks when building
#: the EXPLANATION. Exact TreeSHAP on the full forest is slow per link; a
#: 75-tree subsample is several times faster and keeps the same top driving
#: features. CatBoost stays fully EXACT.
#: `check_additivity=False` is REQUIRED with `tree_limit` because a tree subset
#: does not sum to the full model output. Passed only by the serving layer
#: (PhishingScorer.load); `from_ensemble`'s default is exact, so the test
#: suite is unaffected.
SERVING_SHAP_KWARGS = {"rf": {"tree_limit": 75, "check_additivity": False}}


class ExplanationEngine:
    """Turns a scored batch into per-URL Explanations (facade)."""

    def __init__(
        self,
        risk_interpreter: RiskInterpreter,
        evidence_collector: EvidenceCollector,
        reason_generator: ReasonGenerator,
        override_member: Optional[str] = None,
        override_inspector: Optional[Callable[[pd.DataFrame, Mapping[str, np.ndarray]], tuple]] = None,
    ) -> None:
        """`override_inspector(composite, member_scores)` returns the scorer's own
        (calibrated fusion, override probability) arrays; given only when the bundle
        has a confidence override."""
        self._risk = risk_interpreter
        self._collector = evidence_collector
        self._reasons = reason_generator
        self._override_member = override_member
        self._override_inspector = override_inspector

    # ------------------------------------------------------------------ #
    # Composition root: build the whole stack from a loaded ensemble       #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_ensemble(
        cls,
        ensemble,
        include_sequence: bool = False,
        member_shap_kwargs=None,
    ) -> "ExplanationEngine":
        """Assemble the engine from a loaded EnsembleScorer (read-only).

        Uses the ensemble's read-only explainability accessors (weights,
        references, members, tabular_columns, operating_threshold); it never
        mutates the ensemble or alters scoring.

        `member_shap_kwargs` (optional) forwards per-member kwargs to the
        TabularAttributor's `shap_values` calls (e.g. the serving layer passes
        `SERVING_SHAP_KWARGS` to bound RF latency). Default None -> exact SHAP.
        """
        weights = ensemble.weights
        references = ensemble.references
        members = ensemble.members
        columns = list(ensemble.tabular_columns)

        analyzer = MemberContributionAnalyzer(weights, references)
        tabular = TabularAttributor(members, weights, columns,
                                    member_shap_kwargs=member_shap_kwargs)
        sequence = SequenceAttributor(members)
        collector = EvidenceCollector(analyzer, tabular, sequence, columns,
                                      include_sequence=include_sequence,
                                      idn_abstain_members=getattr(ensemble, "idn_abstain_members", ()),
                                      idn_mask=getattr(ensemble, "idn_mask", None))
        high_band = getattr(ensemble, "high_band", None)
        # BENIGN means "below the decision line and far from it": the boundary can never sit above the line.
        # When a version's line is below the default 0.20, everything under the line is BENIGN (LOW is empty).
        benign_below = min(DEFAULT_BENIGN_BELOW, ensemble.operating_threshold)
        risk = RiskInterpreter(operating_threshold=ensemble.operating_threshold, benign_below=benign_below,
                               **({"high_band": high_band} if high_band is not None else {}))
        reasons = ReasonGenerator(columns)
        override_member = getattr(ensemble, "override_member", None)
        inspector = None
        if override_member is not None:
            def inspector(composite, member_scores):
                idn = ensemble.idn_mask(composite)
                return (ensemble.fusion_probability(member_scores, idn),
                        ensemble.override_probability(member_scores, idn))
        return cls(risk, collector, reasons, override_member, inspector)

    # ------------------------------------------------------------------ #
    # Explanation                                                          #
    # ------------------------------------------------------------------ #

    def explain_batch(
        self,
        composite: pd.DataFrame,
        member_scores: Mapping[str, np.ndarray],
        probabilities: Sequence[float],
        decisions: Sequence[bool],
        scheme_evidence: Sequence[Optional[SchemeEvidence]],
    ) -> List[Explanation]:
        """One Explanation per row of the scored batch (fail-open)."""
        n = len(composite)
        try:
            evidence = self._collector.collect_batch(
                composite, member_scores, scheme_evidence)
        except Exception:  # noqa: BLE001 -- fail open at the batch boundary
            logger.exception("evidence collection failed; explanations unavailable")
            return [self._unavailable(probabilities[i], decisions[i])
                    for i in range(n)]
        evidence = self._with_override(composite, member_scores, evidence)

        out: List[Explanation] = []
        for i in range(n):
            try:
                risk = self._risk.assess(
                    float(probabilities[i]), bool(decisions[i]),
                    evidence[i].member_contributions)
                reasons = self._reasons.generate(
                    evidence[i], risk, bool(decisions[i]))
                status = (ExplanationStatus.PARTIAL if evidence[i].partial
                          else ExplanationStatus.OK)
                out.append(Explanation(
                    risk, tuple(reasons), evidence[i].member_contributions,
                    status, EXPLANATION_VERSION))
            except Exception:  # noqa: BLE001 -- one row failing must not sink the batch
                logger.exception("explanation synthesis failed for row %d", i)
                out.append(self._unavailable(probabilities[i], decisions[i]))
        return out

    def explain_rejected(self, scheme_evidence: SchemeEvidence) -> Explanation:
        """Explanation for a rejected (dangerous/unsupported) scheme: the
        rejection IS the explanation; risk is BLOCKED, no model ran."""
        from .contracts import Evidence
        risk = RiskInterpreter.blocked(scheme_evidence.detail)
        reasons = self._reasons.generate(
            Evidence(scheme=scheme_evidence), risk, decision=False)
        return Explanation(risk, tuple(reasons), (), ExplanationStatus.OK,
                           EXPLANATION_VERSION)

    # ------------------------------------------------------------------ #

    def _with_override(self, composite, member_scores, evidence):
        """Marks the rows whose score the confidence override decided (its own
        probability above the fusion's). Fail-open: if the check fails, the rows
        are marked partial rather than silently explained as plain fusion."""
        if self._override_inspector is None:
            return evidence
        try:
            fusion, override = self._override_inspector(composite, member_scores)
        except Exception:  # noqa: BLE001 -- fail open
            logger.exception("override inspection failed; explanations partial")
            return [dataclasses.replace(e, partial=True) for e in evidence]
        out = []
        for i, e in enumerate(evidence):
            if not np.isnan(override[i]) and override[i] > fusion[i]:
                e = dataclasses.replace(e, override=OverrideEvidence(
                    self._override_member, float(override[i]), float(fusion[i])))
            out.append(e)
        return out

    def _unavailable(self, probability: float, decision: bool) -> Explanation:
        """A minimal, honest fallback: the risk band still (from probability),
        but no reasons — explicitly UNAVAILABLE rather than fabricated."""
        try:
            risk = self._risk.assess(float(probability), bool(decision))
        except Exception:  # noqa: BLE001
            from .contracts import RiskAssessment, RiskLevel
            risk = RiskAssessment(RiskLevel.SUSPICIOUS, float(probability),
                                  "low", None, "Risk interpretation unavailable.")
        return Explanation(risk, (), (), ExplanationStatus.UNAVAILABLE,
                           EXPLANATION_VERSION)
