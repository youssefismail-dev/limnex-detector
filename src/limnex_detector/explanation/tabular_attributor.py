"""
explanation/tabular_attributor.py

TabularAttributor: local, signed, per-feature attributions for the tabular
members (RandomForest, CatBoost) via exact TreeSHAP.

Faithfulness
------------
Each member's SHAP values are EXACT local attributions of THAT member's raw
P(phishing): the sign is the direction (positive -> pushes phishing), the
magnitude is the local contribution. We aggregate across the tabular members
weighted by each member's FUSION WEIGHT, so a feature's reported attribution
reflects how much it moved the members in proportion to their actual say in
the verdict. The SHAP source is exact (`faithful=True`); the cross-member
weighted sum is a documented aggregation, not an approximation of a different
quantity.

Honest scope note: SHAP explains the members in their own probability space,
before the monotone quantile+calibration fusion. It answers "which features
drove the tabular models", which is precisely what a human reason needs; it
is not re-projected onto the fused-rank scale (that is the
MemberContributionAnalyzer's exact job, at the model level).

Capability-based and fail-open: only members exposing `shap_explainer()`
participate; a member without one is silently skipped (never a crash, never
a KernelExplainer fallback). Explainers are built once and cached.

Serving latency (optional, off by default): exact TreeSHAP on a large forest
can cost tens of seconds per URL. A caller may pass `member_shap_kwargs` to
forward per-member kwargs to `shap_values` -- e.g. `tree_limit` to walk a
random SUBSET of a forest's trees. Because a forest's output is the mean over
its trees and SHAP is linear in that mean, a tree subset is a statistically
unbiased estimate of the full-forest SHAP (variance shrinks as the subset
grows); the member stays IN the explanation, only its exactness/latency
trade changes. Default (no kwargs) is exact for every member.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from limnex_detector.models.base import BaseModel

from .contracts import FeatureAttribution

def positive_class_matrix(raw: object, n_features: int) -> np.ndarray:
    """
    Normalises shap_values output to an (n_samples, n_features) matrix for the
    positive class, across the output shapes different shap versions / model
    families produce: a plain 2-D matrix, a [class0, class1] list, or a 3-D
    (n, features, classes) array.
    """
    if isinstance(raw, list):
        return np.asarray(raw[-1])
    array = np.asarray(raw)
    if array.ndim == 3:
        return array[:, :, -1]
    if array.ndim == 2 and array.shape[1] == n_features:
        return array
    raise ValueError(f"Unrecognised SHAP output shape: {array.shape}")


#: Cap on features returned per URL (evidence stays bounded; ReasonGenerator
#: caps again for display). 0 -> no cap.
DEFAULT_TOP_K = 20


class TabularAttributor:
    """TreeSHAP local feature attributions, aggregated across tree members."""

    def __init__(
        self,
        members: Mapping[str, BaseModel],
        weights: Mapping[str, float],
        tabular_columns: List[str],
        top_k: int = DEFAULT_TOP_K,
        member_shap_kwargs: Optional[Mapping[str, Mapping[str, object]]] = None,
    ) -> None:
        # Only members that both consume features AND expose a SHAP explainer
        # can participate; capability query, never isinstance.
        self._members = {
            key: model for key, model in members.items()
            if getattr(model, "supports_feature_importance", False)
        }
        self._weights = dict(weights)
        self._columns = list(tabular_columns)
        self._top_k = top_k
        self._explainers: Dict[str, Optional[object]] = {}
        # Per-member kwargs forwarded verbatim to that member's shap_values().
        # EMPTY by default -> EXACT TreeSHAP for every member (the test suite
        # uses this). Serving may inject, e.g.,
        # {"rf": {"tree_limit": 75, "check_additivity": False}} to bound the
        # RF's latency with a subsampled forest. This changes ONLY how many of
        # a member's trees SHAP walks -- the aggregation, fusion weighting,
        # sign/direction, sorting, and output shape are all identical.
        self._shap_kwargs: Dict[str, Dict[str, object]] = {
            key: dict(kw) for key, kw in (member_shap_kwargs or {}).items()
        }

    def _explainer(self, key: str) -> Optional[object]:
        """Lazily build and cache a member's SHAP explainer (or None)."""
        if key not in self._explainers:
            explainer = self._members[key].shap_explainer()
            self._explainers[key] = explainer
        return self._explainers[key]

    def attribute(self, X: pd.DataFrame) -> List[List[FeatureAttribution]]:
        """Per-row signed feature attributions for a tabular batch.

        `X` must contain exactly the tabular columns (no `url`). Returns one
        list of FeatureAttribution per row, sorted by descending
        |attribution| and capped to `top_k`. Empty per-row lists mean no
        tabular member could be explained (the collector marks the evidence
        partial).
        """
        X = X[self._columns]
        n_rows, n_features = X.shape
        aggregate = np.zeros((n_rows, n_features), dtype=float)
        any_member = False

        for key, model in self._members.items():
            explainer = self._explainer(key)
            if explainer is None:
                continue
            # Default kwargs = {} -> plain exact shap_values(X). A serving
            # config may pass tree_limit/check_additivity for THIS member only.
            raw = explainer.shap_values(X, **self._shap_kwargs.get(key, {}))
            matrix = positive_class_matrix(raw, n_features)
            aggregate += float(self._weights.get(key, 0.0)) * np.asarray(matrix)
            any_member = True

        if not any_member:
            return [[] for _ in range(n_rows)]

        values = X.to_numpy(dtype=float)
        results: List[List[FeatureAttribution]] = []
        for row in range(n_rows):
            attributions = [
                FeatureAttribution(
                    feature=self._columns[j],
                    value=float(values[row, j]),
                    attribution=float(aggregate[row, j]),
                    faithful=True,
                )
                for j in range(n_features)
            ]
            attributions.sort(key=lambda a: abs(a.attribution), reverse=True)
            if self._top_k:
                attributions = attributions[: self._top_k]
            results.append(attributions)
        return results

    @property
    def participates(self) -> bool:
        """True if at least one tabular member can be SHAP-explained."""
        return any(self._explainer(k) is not None for k in self._members)
