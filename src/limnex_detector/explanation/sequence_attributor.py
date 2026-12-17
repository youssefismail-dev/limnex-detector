"""
explanation/sequence_attributor.py

SequenceAttributor: salient URL substrings from the character models, via
the faithful `char_saliency(url)` surface (gradient x embedding — attention
maps are deliberately NOT used, per the model layer).

Scope (V1, my §10 recommendation, accepted by default)
------------------------------------------------------
This is GATED OFF on the default serving path: it is per-URL (not batchable)
and the Transformer forward+backward is ~10x the CNN. When disabled, the
character models are still fully explained at the exact CONTRIBUTION level
(MemberContributionAnalyzer) — we report HOW MUCH they mattered, and simply
do not compute WHICH substrings until this is enabled. Turning it on is one
constructor flag; the component and its tests exist now so enabling it later
is wiring, not new design.

Capability-based: only members exposing `char_saliency` participate (today,
the Transformer; the CNN does not offer it). Fail-open: any error yields an
empty result, never an exception — an explanation degrades, a score never
fails.

Substrings, not characters: per-character saliency is grouped into the top
contiguous high-saliency spans, which is what a human can read ("the token
`paypa1` drew attention") rather than a scatter of single characters.
"""

from __future__ import annotations

from typing import List, Mapping

import numpy as np

from limnex_detector.models.base import BaseModel

from .contracts import SubstringSaliency

#: A character joins a salient span when its saliency exceeds
#: mean + Z * std of the URL's saliency profile.
DEFAULT_Z = 1.0
#: Max number of spans returned per URL.
DEFAULT_MAX_SPANS = 5


class SequenceAttributor:
    """Top salient substrings for the character members of the ensemble."""

    def __init__(
        self,
        members: Mapping[str, BaseModel],
        z: float = DEFAULT_Z,
        max_spans: int = DEFAULT_MAX_SPANS,
    ) -> None:
        # Capability query: keep only members that can produce saliency.
        self._members = {
            key: model for key, model in members.items()
            if hasattr(model, "char_saliency")
        }
        self._z = z
        self._max_spans = max_spans

    @property
    def participates(self) -> bool:
        return bool(self._members)

    def attribute(self, url: str) -> List[SubstringSaliency]:
        """Top salient substrings for one URL (aggregated over char members).

        Fail-open: on any error (or no capable member) returns []. The score
        is unaffected; the evidence is simply marked partial upstream.
        """
        if not self._members or not url:
            return []
        try:
            profile = self._aggregate_saliency(url)
        except Exception:  # noqa: BLE001 -- explanation must never crash scoring
            return []
        if profile.size == 0:
            return []
        return self._top_spans(url, profile)

    # ------------------------------------------------------------------ #

    def _aggregate_saliency(self, url: str) -> np.ndarray:
        """Sum per-character saliency across capable members (aligned to url)."""
        n = len(url)
        total = np.zeros(n, dtype=float)
        for model in self._members.values():
            for item in model.char_saliency(url):
                pos = item["position"]
                if 0 <= pos < n:
                    total[pos] += max(float(item["score"]), 0.0)
        return total

    def _top_spans(self, url: str, profile: np.ndarray) -> List[SubstringSaliency]:
        """Group contiguous high-saliency characters into readable spans."""
        threshold = profile.mean() + self._z * profile.std()
        spans: List[SubstringSaliency] = []
        start = None
        for i, score in enumerate(profile):
            if score >= threshold and score > 0:
                start = i if start is None else start
            elif start is not None:
                spans.append(self._span(url, profile, start, i))
                start = None
        if start is not None:
            spans.append(self._span(url, profile, start, len(profile)))

        spans.sort(key=lambda s: s.score, reverse=True)
        return spans[: self._max_spans]

    @staticmethod
    def _span(url: str, profile: np.ndarray, start: int, end: int) -> SubstringSaliency:
        return SubstringSaliency(
            text=url[start:end],
            start=start,
            end=end,
            score=float(profile[start:end].sum()),
        )
