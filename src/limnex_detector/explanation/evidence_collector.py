"""
explanation/evidence_collector.py

EvidenceCollector: gathers ALL faithful attribution evidence for a batch of
scored URLs into one immutable `Evidence` bundle per URL, BEFORE any human
phrasing happens. This is the seam that keeps "faithfulness over plausibility"
enforceable: the ReasonGenerator downstream can only phrase evidence that was
actually collected here.

Responsibilities
----------------
- Member contributions (exact, always on) via MemberContributionAnalyzer.
- Tabular feature attributions (TreeSHAP, batched) via TabularAttributor.
- Sequence substrings (gated OFF by default) via SequenceAttributor.
- Scheme evidence, passed through from the serving layer.

Fail-open per sub-collector: if a collector degrades (SHAP unavailable, an
attributor raises), that evidence is simply absent and the bundle is marked
`partial=True`. The score is never affected; an explanation degrades, a
verdict never fails. Sequence attribution being disabled BY CONFIG is not
"partial" — it is an intentional scope choice, not a failure.
"""

from __future__ import annotations

from typing import Callable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .contracts import Evidence, SchemeEvidence
from .member_contributions import MemberContributionAnalyzer
from .sequence_attributor import SequenceAttributor
from .tabular_attributor import TabularAttributor


class EvidenceCollector:
    """Assembles the per-URL Evidence bundle for a scored batch."""

    def __init__(
        self,
        member_analyzer: MemberContributionAnalyzer,
        tabular_attributor: TabularAttributor,
        sequence_attributor: SequenceAttributor,
        tabular_columns: List[str],
        include_sequence: bool = False,
        idn_abstain_members: Sequence[str] = (),
        idn_mask: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
    ) -> None:
        """`idn_abstain_members` + `idn_mask` (the scorer's own) make member
        contributions neutral where the scorer neutralised those members."""
        self._analyzer = member_analyzer
        self._tabular = tabular_attributor
        self._sequence = sequence_attributor
        self._columns = list(tabular_columns)
        self._include_sequence = include_sequence
        self._idn_abstain = tuple(idn_abstain_members)
        self._idn_mask = idn_mask

    def collect_batch(
        self,
        composite: pd.DataFrame,
        member_scores: Mapping[str, np.ndarray],
        scheme_evidence: Sequence[Optional[SchemeEvidence]],
    ) -> List[Evidence]:
        """One Evidence per row of `composite` (a `url` column + tabular cols).

        `member_scores` maps member -> per-row raw P(phishing) (the scorer's
        `score_with_members` output). `scheme_evidence[i]` is the row's
        SchemeEvidence (or None).
        """
        n = len(composite)
        if len(scheme_evidence) != n:
            raise ValueError("scheme_evidence must have one entry per row.")

        feature_rows, tabular_degraded = self._collect_tabular(composite, n)
        urls = composite["url"].tolist() if "url" in composite.columns else [""] * n
        idn = (np.asarray(self._idn_mask(composite), dtype=bool)
               if self._idn_abstain and self._idn_mask is not None else np.zeros(n, dtype=bool))

        bundles: List[Evidence] = []
        for i in range(n):
            member_contribs, member_degraded = self._collect_members(
                member_scores, i, self._idn_abstain if idn[i] else ())
            substrings = self._collect_sequence(urls[i])
            bundles.append(Evidence(
                member_contributions=tuple(member_contribs),
                feature_attributions=tuple(feature_rows[i]),
                substrings=tuple(substrings),
                scheme=scheme_evidence[i],
                partial=tabular_degraded or member_degraded,
            ))
        return bundles

    # ------------------------------------------------------------------ #

    def _collect_tabular(self, composite: pd.DataFrame, n: int):
        """Batched SHAP; degraded=True if tabular members exist but failed."""
        if not self._tabular.participates:
            # No SHAP-capable tabular member at all -> not a degradation of
            # THIS request; there is simply no tabular evidence to collect.
            return [[] for _ in range(n)], False
        try:
            return self._tabular.attribute(composite[self._columns]), False
        except Exception:  # noqa: BLE001 -- fail open
            return [[] for _ in range(n)], True

    def _collect_members(self, member_scores: Mapping[str, np.ndarray], i: int,
                         abstained: Sequence[str] = ()):
        try:
            row = {m: float(member_scores[m][i]) for m in member_scores}
            return self._analyzer.analyze(row, abstained), False
        except Exception:  # noqa: BLE001 -- fail open
            return [], True

    def _collect_sequence(self, url: str):
        if not self._include_sequence or not self._sequence.participates:
            return []
        return self._sequence.attribute(url)   # already fail-open internally
