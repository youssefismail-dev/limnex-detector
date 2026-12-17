"""
serving/scorer.py

PhishingScorer: the composition root of the inference path and the
single public inference surface.

    raw URL -> resolve scheme (product intent) -> normalize (shared training
            transform) -> validate -> extract 85 features -> select active
            -> validate features -> composite frame (url + features)
            -> EnsembleScorer -> [ExplanationEngine] -> level -> ScoreResult

The optional ExplanationEngine enriches results with risk/reasons/member
contributions when `include_explanation` is on; it EXPLAINS, never decides.

Design properties:
- Pure orchestration: no ML or feature logic lives here (SRP) — every
  collaborator is constructor-injected with production defaults, so tests
  swap fakes without patching (composition over frameworks).
- The SchemeResolver (product layer) runs ABOVE the shared normalizer: it
  turns a user's scheme intent into a complete URL (bare domain -> https)
  and rejects dangerous/unsupported schemes, WITHOUT altering the frozen
  training transform (serving/scheme_resolver.py, TD-SCHEME).
- FAIL-CLOSED: an invalid URL or an internal failure yields a structured
  ScoreResult (INVALID/ERROR + detail); models are never consulted with
  bad input and the caller never receives a garbage probability.
- Structured logging: one INFO record per request / batch with stable
  fields (event, status, latency_ms, model_version) — the Logging &
  Monitoring seam of the V1 architecture; formatting/aggregation is the
  application's concern, not this module's.
- Batch scoring runs ONE batched member pass for all valid rows (the
  Transformer's latency mitigation), preserving input order in results.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import pandas as pd

from limnex_detector.core.url_normalization import NORMALIZERS, normalize_url
from limnex_detector.ensemble.ensemble_scorer import EnsembleScorer
from limnex_detector.explanation import Explanation, ExplanationEngine, SchemeEvidence
from limnex_detector.explanation.engine import SERVING_SHAP_KWARGS
from limnex_detector.validation.feature_validator import FeatureValidator
from limnex_detector.validation.url_validator import URLValidator

from limnex_detector.model_files import MODEL_VERSION

from .allowlist import DEFAULT_ALLOWLIST_PATH, AllowList
from .popular_homepages import DEFAULT_POPULAR_PATH, PopularHomepages
from .levels import Level, SiteLevels
from .registry import load_serving_info, resolve_bundle
from .scheme_resolver import ResolvedScheme, SchemeResolution, SchemeResolver
from .score_result import ScoreResult, ScoreStatus

logger = logging.getLogger("serving.scorer")


class PhishingScorer:
    """URL -> ScoreResult, over a loaded frozen ensemble bundle."""

    def __init__(
        self,
        ensemble: EnsembleScorer,
        extractor: Optional[object] = None,
        feature_validator: Optional[FeatureValidator] = None,
        url_validator: Optional[URLValidator] = None,
        normalizer: Callable[[str], str] = normalize_url,
        scheme_resolver: Optional[SchemeResolver] = None,
        explainer: Optional[ExplanationEngine] = None,
        allowlist: Optional[AllowList] = None,
        popular: Optional[PopularHomepages] = None,
        levels: Optional[SiteLevels] = None,
    ) -> None:
        """
        `ensemble` is required (the loaded bundle). Other collaborators
        default to the production components; inject fakes in tests.
        The FeatureValidator defaults to schema/dtype/finiteness checks
        over the ensemble's active columns — no value-range constraints,
        because training applied none at extraction time and a stricter
        serving gate would reject inputs training accepted (skew).
        The SchemeResolver defaults to the production allow-list (http/https
        scored; bare inputs assumed https; dangerous/unsupported rejected).
        """
        self._ensemble = ensemble
        if extractor is None:
            from limnex_detector.feature_engineering.url_extractor import URLExtractor
            extractor = URLExtractor()
        self._extractor = extractor
        self._feature_validator = feature_validator or FeatureValidator(
            expected_columns=ensemble.tabular_columns
        )
        self._url_validator = url_validator or URLValidator()
        self._normalize = normalizer
        self._scheme_resolver = scheme_resolver or SchemeResolver()
        # Optional post-scoring enrichment. When present, results carry the
        # Explanation Engine's risk/reasons/contributions; it EXPLAINS, never
        # decides — the probability and decision above are never altered.
        self._explainer = explainer
        # Serving-layer policy: a reviewed registrable-domain allow-list that
        # short-circuits known-good domains to benign BEFORE the model runs.
        # None disables it (behaviour byte-identical to no policy).
        self._allowlist = allowlist
        self._popular = popular
        # The red/amber/none levels (serving/levels.py); None -> no `level` field.
        self._levels = levels

    # ------------------------------------------------------------------ #
    # Loading (the registry convention)                                   #
    # ------------------------------------------------------------------ #

    @classmethod
    def load(
        cls,
        version: str = MODEL_VERSION,
        registry_dir: Union[str, Path, None] = None,
        verify_integrity: bool = True,
        with_explanation: bool = True,
        include_sequence_explanation: bool = False,
        allowlist_path: Union[str, Path, None] = DEFAULT_ALLOWLIST_PATH,
        popular_path: Union[str, Path, None] = DEFAULT_POPULAR_PATH,
    ) -> "PhishingScorer":
        """Loads the versioned serving bundle (SHA-verified) and builds a
        production scorer around it. Rollback = pass an older version.

        `with_explanation` attaches the Explanation Engine (built from the
        loaded ensemble's read-only accessors); per-request output is still
        gated by the `include_explanation` flag on score/score_batch.
        `include_sequence_explanation` enables the gated char-saliency layer.

        `registry_dir=None` loads from the model cache: the packaged bundle is
        installed there and every member file must have been downloaded
        (`limnex-detector download`). The bundle's `serving.json` picks the
        feature reading its tree members were trained with and the red line.
        """
        if registry_dir is None:
            from limnex_detector.model_files import ensure_ready
            registry_dir = ensure_ready(version)
        bundle = resolve_bundle(version, registry_dir)
        info = load_serving_info(bundle)
        ensemble = EnsembleScorer.load(bundle, verify_integrity=verify_integrity)
        explainer = (ExplanationEngine.from_ensemble(
            ensemble, include_sequence=include_sequence_explanation,
            member_shap_kwargs=SERVING_SHAP_KWARGS)
            if with_explanation else None)
        # Per-bundle normalizer: each version serves under the exact transform
        # its models trained on (v3.4 -> 'legacy', v3.5 -> 'strip_scheme'), so
        # they coexist in the registry without train/serve skew.
        normalizer = NORMALIZERS.get(ensemble.normalization, normalize_url)
        # Reviewed serving-layer allow-list (default-on). A bad config fails loud
        # at load; allowlist_path=None ships without the policy.
        allowlist = AllowList.load(allowlist_path) if allowlist_path is not None else None
        popular = PopularHomepages.load(popular_path) if popular_path is not None else None
        levels = (SiteLevels(amber=ensemble.operating_threshold, red=info.red_line)
                  if info.red_line is not None else None)
        scorer = cls(ensemble=ensemble, extractor=_extractor(info.feature_extractor),
                     explainer=explainer, normalizer=normalizer, allowlist=allowlist, popular=popular,
                     levels=levels)
        logger.info(json.dumps({
            "event": "scorer_loaded", "model_version": ensemble.version,
            "bundle": str(bundle), "members": list(ensemble.weights),
            "feature_extractor": info.feature_extractor,
            "explanation": with_explanation,
            "allowlist": None if allowlist is None else
                         {"version": allowlist.version, "size": len(allowlist)},
            "popular_homepages": None if popular is None else
                                 {"version": popular.version, "size": len(popular)},
        }))
        return scorer

    @property
    def model_version(self) -> str:
        return self._ensemble.version

    # ------------------------------------------------------------------ #
    # Public inference surface                                            #
    # ------------------------------------------------------------------ #

    def score(self, url: str, include_explanation: Optional[bool] = None) -> ScoreResult:
        """Scores one URL; always returns a ScoreResult (fail-closed)."""
        return self.score_batch([url], include_explanation=include_explanation)[0]

    def score_batch(
        self,
        urls: Sequence[str],
        include_explanation: Optional[bool] = None,
        feature_validation: str = "per_row",
    ) -> List[ScoreResult]:
        """Scores many URLs with ONE batched ensemble pass over the valid
        rows; results preserve input order.

        `include_explanation`: None (default) enriches when an explainer is
        configured; True forces it (no-op without an explainer); False skips
        it even when one is configured (the cheap scoring-only path).

        `feature_validation`: "per_row" (default, unchanged production
        behavior) validates each URL's feature row individually. "batch"
        validates the whole batch's features in ONE pass instead of once per
        row -- identical scores (validation never mutates features), but it
        removes the per-row pandas overhead that dominates on large
        batches. On the rare batch-validation failure it falls back to
        per-row validation, so a malformed row is still isolated and marked
        ERROR exactly as in "per_row" mode.
        """
        if feature_validation not in ("per_row", "batch"):
            raise ValueError(
                f"feature_validation must be 'per_row' or 'batch', got {feature_validation!r}.")
        started = time.perf_counter()
        enrich = self._explainer is not None and include_explanation is not False
        results: List[Optional[ScoreResult]] = [None] * len(urls)
        valid_rows: List[pd.DataFrame] = []
        valid_indices: List[int] = []
        normalized: List[str] = [""] * len(urls)
        resolutions: List[Optional[ResolvedScheme]] = [None] * len(urls)
        scheme_counts: dict = {}

        # ---- per-URL: resolve scheme -> normalize -> validate -> extract ----
        for index, raw in enumerate(urls):
            # 1. Product-layer scheme intent (above the shared normalizer).
            try:
                resolution = self._scheme_resolver.resolve(raw)
            except TypeError as exc:
                results[index] = self._non_score(
                    ScoreStatus.INVALID, str(raw), str(exc),
                    url_input=raw if isinstance(raw, str) else None,
                )
                continue
            resolutions[index] = resolution
            scheme_counts[resolution.resolution.value] = \
                scheme_counts.get(resolution.resolution.value, 0) + 1

            if not resolution.accepted:
                if resolution.resolution is SchemeResolution.REJECTED_DANGEROUS:
                    logger.warning(json.dumps({
                        "event": "dangerous_scheme_rejected",
                        "scheme": resolution.scheme,
                        "model_version": self._ensemble.version,
                    }))
                explanation = (self._explain_rejected(resolution)
                               if enrich else None)
                results[index] = self._non_score(
                    ScoreStatus.INVALID, raw.strip(), resolution.detail,
                    url_input=raw, scheme_resolution=resolution.resolution.value,
                    explanation=explanation,
                )
                continue

            # 2. Shared normalization (UNCHANGED) on the resolved URL.
            url = self._normalize(resolution.url)
            normalized[index] = url

            if not self._url_validator.is_valid(url):
                results[index] = self._non_score(
                    ScoreStatus.INVALID, url,
                    "URL failed structural validation (scheme/host/port).",
                    url_input=raw, scheme_resolution=resolution.resolution.value,
                )
                continue

            # 3. Serving-layer policy: a reviewed known-good registrable domain is
            # decided benign by POLICY, bypassing feature extraction AND the model.
            # The model is NOT consulted, so probability is None and the result is
            # tagged decision_source="allowlist" (honest, not a fabricated 0.0).
            # 3b. The exact home page of a very popular site is answered the same way
            # (decision_source="popular_homepage"); every other link on that site is scored.
            verdict = self._allowlist.decide(url) if self._allowlist is not None else None
            if verdict is None and self._popular is not None:
                verdict = self._popular.decide(url)
            if verdict is not None:
                logger.info(json.dumps({
                    "event": f"{verdict.source}_bypass",
                    "registrable_domain": verdict.matched_domain,
                    "model_version": self._ensemble.version,
                }))
                label = "Trusted domain" if verdict.source == "allowlist" else "Popular site's home page"
                code = "allowlisted" if verdict.source == "allowlist" else verdict.source
                reasons = ([{"code": code, "label": label,
                             "detail": verdict.reason}] if enrich else None)
                results[index] = ScoreResult(
                    status=ScoreStatus.SCORED, url_input=raw, url_normalized=url,
                    model_version=self._ensemble.version,
                    probability=None, decision=False, decision_source=verdict.source,
                    operating_threshold=self._ensemble.operating_threshold,
                    member_scores=None,
                    scheme_assumed=resolution.https_assumed,
                    scheme_resolution=resolution.resolution.value,
                    detail=verdict.reason,
                    threat_level=("benign" if enrich else None), reasons=reasons,
                    explanation_status=("ok" if enrich else None),
                    level=(Level.NONE.value if self._levels is not None else None),
                )
                continue

            try:
                features = self._extractor.extract(url)
                features = features[list(self._ensemble.tabular_columns)]
                if feature_validation == "per_row":
                    features = self._feature_validator.validate(features)
            except Exception as exc:  # noqa: BLE001 -- fail closed, never crash the batch
                results[index] = self._non_score(
                    ScoreStatus.ERROR, url, str(exc),
                    url_input=raw, scheme_resolution=resolution.resolution.value,
                )
                continue

            row = features.copy()
            row.insert(0, "url", url)
            valid_rows.append(row)
            valid_indices.append(index)

        # ---- one batched ensemble pass over the valid rows ----
        if valid_rows:
            composite = pd.concat(valid_rows, ignore_index=True)
            if feature_validation == "batch":
                composite, valid_indices = self._validate_batch_features(
                    composite, valid_rows, valid_indices, results,
                    urls, normalized, resolutions)

        if valid_indices:
            try:
                probabilities, member_scores = self._ensemble.score_with_members(composite)
                decisions = self._ensemble.decide(probabilities, composite)
                explanations = self._explain_scored(
                    composite, member_scores, probabilities, decisions,
                    [resolutions[i] for i in valid_indices]) if enrich else None
                for position, index in enumerate(valid_indices):
                    resolution = resolutions[index]
                    exp = explanations[position] if explanations else None
                    results[index] = ScoreResult(
                        status=ScoreStatus.SCORED,
                        url_input=urls[index],
                        url_normalized=normalized[index],
                        model_version=self._ensemble.version,
                        probability=float(probabilities[position]),
                        decision=bool(decisions[position]),
                        decision_source="model",
                        operating_threshold=self._ensemble.operating_threshold,
                        member_scores={k: float(v[position])
                                       for k, v in member_scores.items()},
                        scheme_assumed=resolution.https_assumed,
                        scheme_resolution=resolution.resolution.value,
                        level=self._level(float(probabilities[position])),
                        **self._explanation_fields(exp),
                    )
            except Exception as exc:  # noqa: BLE001 -- fail closed
                logger.exception("ensemble inference failed")
                for index in valid_indices:
                    results[index] = self._non_score(
                        ScoreStatus.ERROR, normalized[index],
                        f"ensemble inference failed: {exc}",
                        url_input=urls[index],
                        scheme_resolution=resolutions[index].resolution.value,
                    )

        latency_ms = (time.perf_counter() - started) * 1000.0
        final = [r for r in results if r is not None]
        counts = {status.value: sum(1 for r in final if r.status is status)
                  for status in ScoreStatus}
        logger.info(json.dumps({
            "event": "score_batch", "n": len(urls), **counts,
            "scheme_resolutions": scheme_counts,
            "latency_ms": round(latency_ms, 2),
            "model_version": self._ensemble.version,
        }))
        return final

    # ------------------------------------------------------------------ #

    def _level(self, probability: float) -> Optional[str]:
        """The red/amber/none level of a model probability (None without levels)."""
        return self._levels.level(probability).value if self._levels is not None else None

    def _validate_batch_features(self, composite, valid_rows, valid_indices,
                                 results, urls, normalized, resolutions):
        """Validate the whole batch's features in ONE pass. On success returns
        `(composite, valid_indices)` unchanged. On the rare failure, falls back
        to per-row validation: the offending row(s) are marked ERROR (exactly
        as in per_row mode) and pruned, and the surviving composite + indices
        are returned. Validation never mutates features, so surviving rows are
        scored bit-identically to the per_row path."""
        tab = list(self._ensemble.tabular_columns)
        try:
            self._feature_validator.validate(composite[tab])
            return composite, valid_indices
        except Exception:  # noqa: BLE001 -- isolate the bad row(s) per-URL
            keep_rows: List[pd.DataFrame] = []
            keep_idx: List[int] = []
            for row, index in zip(valid_rows, valid_indices):
                try:
                    self._feature_validator.validate(row[tab])
                    keep_rows.append(row)
                    keep_idx.append(index)
                except Exception as exc:  # noqa: BLE001 -- fail closed per URL
                    results[index] = self._non_score(
                        ScoreStatus.ERROR, normalized[index], str(exc),
                        url_input=urls[index],
                        scheme_resolution=resolutions[index].resolution.value,
                    )
            composite = pd.concat(keep_rows, ignore_index=True) if keep_rows else composite
            return composite, keep_idx

    def _non_score(
        self,
        status: ScoreStatus,
        url: str,
        detail: str,
        *,
        url_input: Optional[str] = None,
        scheme_resolution: Optional[str] = None,
        explanation: Optional[Explanation] = None,
    ) -> ScoreResult:
        logger.warning(json.dumps({
            "event": "non_score", "status": status.value,
            "scheme_resolution": scheme_resolution,
            "model_version": self._ensemble.version, "detail": detail[:300],
        }))
        return ScoreResult(
            status=status,
            url_input=url_input,
            url_normalized=url,
            model_version=self._ensemble.version,
            scheme_resolution=scheme_resolution,
            detail=detail,
            **self._explanation_fields(explanation),
        )

    # ------------------------------------------------------------------ #
    # Explanation enrichment (fail-open: scoring already succeeded)        #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _scheme_evidence(resolution: ResolvedScheme) -> SchemeEvidence:
        """Lift a SchemeResolver decision into the explanation vocabulary."""
        return SchemeEvidence(
            resolution=resolution.resolution.value,
            accepted=resolution.accepted,
            https_assumed=resolution.https_assumed,
            detail=resolution.detail,
            scheme=resolution.scheme,
        )

    def _explain_scored(
        self, composite, member_scores, probabilities, decisions,
        resolutions: List[ResolvedScheme],
    ) -> Optional[List[Explanation]]:
        """Batch explanation for the valid rows; None on failure (fail-open —
        a broken explainer must never sink an already-valid score)."""
        try:
            scheme_evidence = [self._scheme_evidence(r) for r in resolutions]
            return self._explainer.explain_batch(
                composite, member_scores, probabilities, decisions, scheme_evidence)
        except Exception:  # noqa: BLE001
            logger.exception("explanation failed; returning scores without it")
            return None

    def _explain_rejected(self, resolution: ResolvedScheme) -> Optional[Explanation]:
        try:
            return self._explainer.explain_rejected(self._scheme_evidence(resolution))
        except Exception:  # noqa: BLE001
            logger.exception("rejected-scheme explanation failed")
            return None

    @staticmethod
    def _explanation_fields(explanation: Optional[Explanation]) -> dict:
        """Map an Explanation onto the additive ScoreResult fields (or {})."""
        if explanation is None:
            return {}
        return {
            "threat_level": explanation.risk.level.value,
            "reasons": [r.as_dict() for r in explanation.reasons],
            "member_contributions": [m.as_dict()
                                     for m in explanation.member_contributions],
            "explanation_status": explanation.status.value,
            "explanation_version": explanation.version,
        }


def _extractor(name: str) -> object:
    """The feature extractor a bundle declares (registry.FEATURE_EXTRACTORS)."""
    if name == "site_split":
        from limnex_detector.feature_engineering.site_split_extractor import SiteSplitURLExtractor
        return SiteSplitURLExtractor()
    from limnex_detector.feature_engineering.url_extractor import URLExtractor
    return URLExtractor()
