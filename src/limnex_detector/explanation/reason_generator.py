"""
explanation/reason_generator.py

ReasonGenerator: turns a collected `Evidence` bundle into ranked, human-readable
`Reason`s. This is the VALIDATED replacement for the quarantined
`explainability/reasons.py` (TD-EXPL).

How it avoids the TD-EXPL trap
------------------------------
`reasons.py` hard-coded rules against feature names (`is_https`,
`suspicious_tld`, ...) with no check that those names still exist, so it could
drift out of sync with the active feature set SILENTLY. Here:

1. The feature→phrasing map is validated against the ensemble's active
   `tabular_columns` AT CONSTRUCTION — a map key naming a feature that is not
   in the active set raises loudly. Drift is impossible to ship.
2. Every reason is derived from a COLLECTED attribution (SHAP value, member
   contribution, saliency span, scheme metadata). Nothing is invented; a
   feature with no phrasing entry still yields a faithful, humanized reason
   rather than a fabricated or a missing one.
3. Reasons carry their evidence and a `faithfulness` marker ("exact" for
   SHAP / fusion arithmetic, "advisory" for unsigned saliency).

Ranking: concrete signal reasons (features, then salient substrings) are
ranked by |contribution| — the drivers that actually moved the score come
first. A member-family summary and any informational scheme disclosure follow
as context. This ordering self-adjusts when V2 removes scheme bias (scheme is
never hard-pinned to the top; it ranks / is placed as the disclosure it is).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

from .contracts import (
    Evidence,
    EvidenceSource,
    Reason,
    ReasonDirection,
    RiskAssessment,
)

#: Human phrasing for the interpretable / security-relevant features. Keys MUST
#: be real feature names (validated at construction). Value = (title, meaning).
#:
#: Keys must stay a SUBSET of every served bundle's `tabular_columns`, because
#: the construction guard below is checked against whichever bundle is loaded.
#: `is_https` and `port_scheme_mismatch` used to live here; v3.5 dropped both
#: features when it went protocol-free, which made this map unloadable against
#: v3.5/v3.6 — see tests/test_reason_phrasing_bundles.py, which now pins the
#: subset property against every bundle in the registry.
DEFAULT_FEATURE_PHRASING: Dict[str, Tuple[str, str]] = {
    "suspicious_tld": ("Suspicious top-level domain", "an abused/low-cost TLD"),
    "has_ip_address": ("IP-address host", "a raw IP instead of a domain name"),
    "is_obfuscated_ip": ("Obfuscated IP host", "a dword/hex-encoded IP address"),
    "has_at_symbol": ("'@' in URL", "an '@' that can hide the real host"),
    "has_punycode": ("Punycode host", "an internationalized/lookalike domain"),
    "typosquatting_score": ("Typosquatting signal", "closeness to a known brand"),
    "has_combosquatting": ("Combosquatting", "a brand name fused with extra words"),
    "has_brand_in_subdomain": ("Brand in subdomain", "a brand placed in a subdomain"),
    "has_brand_in_path": ("Brand in path", "a brand name placed in the URL path"),
    "has_brand_in_query": ("Brand in query", "a brand name placed in the query"),
    "has_suspicious_keyword": ("Suspicious keyword", "login/verify/secure-type words"),
    "has_suspicious_keyword_in_path": ("Suspicious keyword in path", "phishy path words"),
    "is_url_shortener": ("URL shortener", "a link-shortening service"),
    "has_suspicious_extension": ("Suspicious file extension", "an executable-like ending"),
    "url_length": ("URL length", "the overall length of the URL"),
    "hostname_length": ("Hostname length", "the length of the hostname"),
    "num_subdomains": ("Subdomain count", "how many subdomains are present"),
    "num_hyphens": ("Hyphen count", "hyphens in the URL"),
    "num_dots": ("Dot count", "dots in the URL"),
    "entropy": ("URL randomness", "character-level randomness of the URL"),
    "domain_entropy": ("Domain randomness", "randomness of the domain"),
    "digit_ratio": ("Digit ratio", "how digit-heavy the URL is"),
    "has_port": ("Explicit port", "a non-default port in the URL"),
    "has_redirect_param": ("Redirect parameter", "an open-redirect-style parameter"),
    "has_embedded_url": ("Embedded URL", "another URL embedded in this one"),
    "has_hex_encoding": ("Hex encoding", "percent/hex-encoded characters"),
    "has_double_encoding": ("Double encoding", "doubly percent-encoded characters"),
    "path_depth": ("Path depth", "how deep the URL path is"),
    "has_www_prefix": ("www prefix", "presence of a www prefix"),
}

#: Friendly names for the ensemble members (the "which model" summary).
DEFAULT_MEMBER_NAMES: Dict[str, str] = {
    "rf": "Random Forest (lexical features)",
    "cb": "CatBoost (lexical features)",
    "cnn": "Character CNN",
    "t": "Character Transformer",
    "uie": "URL Intelligence Engine (URL structure)",
}

DEFAULT_MAX_FEATURE_REASONS = 5
DEFAULT_MAX_SUBSTRING_REASONS = 3


class ReasonGenerator:
    """Evidence -> ranked, human-readable Reasons (faithful, never invented)."""

    def __init__(
        self,
        tabular_columns: List[str],
        feature_phrasing: Optional[Mapping[str, Tuple[str, str]]] = None,
        member_names: Optional[Mapping[str, str]] = None,
        max_feature_reasons: int = DEFAULT_MAX_FEATURE_REASONS,
        max_substring_reasons: int = DEFAULT_MAX_SUBSTRING_REASONS,
    ) -> None:
        phrasing = dict(feature_phrasing if feature_phrasing is not None
                        else DEFAULT_FEATURE_PHRASING)
        # TD-EXPL guard: every phrasing key must be a REAL active feature.
        unknown = set(phrasing) - set(tabular_columns)
        if unknown:
            raise ValueError(
                "feature_phrasing references features not in the active set "
                f"(drift): {sorted(unknown)}."
            )
        self._phrasing = phrasing
        self._member_names = dict(member_names or DEFAULT_MEMBER_NAMES)
        self._max_features = max_feature_reasons
        self._max_substrings = max_substring_reasons

    def generate(
        self,
        evidence: Evidence,
        risk: RiskAssessment,
        decision: bool,
    ) -> List[Reason]:
        """Produce the ordered reason list for one scored URL."""
        reasons: List[Reason] = []
        reasons.extend(self._feature_reasons(evidence))
        reasons.extend(self._substring_reasons(evidence, decision))
        reasons.extend(self._member_reason(evidence))
        reasons.extend(self._scheme_reasons(evidence))
        return reasons

    # ------------------------------------------------------------------ #

    def _feature_reasons(self, evidence: Evidence) -> List[Reason]:
        # Already sorted by |attribution| from the attributor; take the top.
        out: List[Reason] = []
        for fa in evidence.feature_attributions[: self._max_features]:
            if fa.attribution == 0.0:
                continue
            title, meaning = self._phrasing.get(
                fa.feature, (self._humanize(fa.feature), "a lexical URL property"))
            direction = (ReasonDirection.TOWARD_PHISHING if fa.attribution > 0
                         else ReasonDirection.TOWARD_LEGITIMATE)
            verb = "raised" if fa.attribution > 0 else "lowered"
            out.append(Reason(
                code=f"feature:{fa.feature}",
                title=title,
                detail=f"{title} ({meaning}) {verb} the phishing assessment.",
                direction=direction,
                source=EvidenceSource.FEATURE,
                contribution=fa.attribution,
                evidence={"feature": fa.feature, "value": fa.value,
                          "attribution": fa.attribution},
                faithfulness="exact" if fa.faithful else "advisory",
            ))
        return out

    def _substring_reasons(self, evidence: Evidence, decision: bool) -> List[Reason]:
        # Saliency is UNSIGNED influence: it shows what the character models
        # focused on, not a direction. We align it with the verdict and mark
        # it advisory (honest about what saliency can and cannot claim).
        direction = (ReasonDirection.TOWARD_PHISHING if decision
                     else ReasonDirection.TOWARD_LEGITIMATE)
        out: List[Reason] = []
        for sub in evidence.substrings[: self._max_substrings]:
            out.append(Reason(
                code="substring",
                title=f"Salient substring '{sub.text}'",
                detail=f"The character models focused on '{sub.text}'.",
                direction=direction,
                source=EvidenceSource.SUBSTRING,
                contribution=sub.score,
                evidence={"text": sub.text, "start": sub.start, "end": sub.end},
                faithfulness="advisory",
            ))
        return out

    def _member_reason(self, evidence: Evidence) -> List[Reason]:
        if evidence.override is not None:
            # The override member's own probability set the score, so the fusion's
            # "strongest model" summary would not explain the final number.
            o = evidence.override
            name = self._member_names.get(o.member, o.member)
            return [Reason(
                code=f"override:{o.member}",
                title=f"Decided by {name}",
                detail=f"{name} rated this URL as phishing more confidently "
                       f"({o.member_probability:.0%}) than the combined models "
                       f"({o.fusion_probability:.0%}), so its probability is the final score.",
                direction=ReasonDirection.TOWARD_PHISHING,
                source=EvidenceSource.MEMBER,
                contribution=o.member_probability - o.fusion_probability,
                evidence=o.as_dict(),
                faithfulness="exact",
            )]
        if not evidence.member_contributions:
            return []
        top = evidence.member_contributions[0]        # sorted by |contribution|
        if top.contribution == 0.0:
            return []
        name = self._member_names.get(top.member, top.member)
        direction = (ReasonDirection.TOWARD_PHISHING if top.contribution > 0
                     else ReasonDirection.TOWARD_LEGITIMATE)
        pct = abs(top.contribution) / self._total_abs(evidence)
        return [Reason(
            code=f"member:{top.member}",
            title=f"Strongest model: {name}",
            detail=f"{name} was the largest single driver of this verdict "
                   f"({pct:.0%} of the models' net signal).",
            direction=direction,
            source=EvidenceSource.MEMBER,
            contribution=top.contribution,
            evidence={"member": top.member, "contribution": top.contribution,
                      "weight": top.weight},
            faithfulness="exact",
        )]

    def _scheme_reasons(self, evidence: Evidence) -> List[Reason]:
        scheme = evidence.scheme
        if scheme is None:
            return []
        if not scheme.accepted:
            return [Reason(
                code=f"scheme:{scheme.resolution}",
                title="Scheme rejected",
                detail=scheme.detail,
                direction=ReasonDirection.INFORMATIONAL,
                source=EvidenceSource.SCHEME,
                contribution=0.0,
                evidence=scheme.as_dict(),
                faithfulness="not_applicable",
            )]
        if scheme.https_assumed:
            return [Reason(
                code="scheme:assumed_https",
                title="HTTPS assumed",
                detail="No protocol was provided, so HTTPS was assumed (a browser "
                       "would use HTTPS). This verdict is conditional on that "
                       "assumption — an explicit http:// URL can score differently.",
                direction=ReasonDirection.INFORMATIONAL,
                source=EvidenceSource.SCHEME,
                contribution=0.0,
                evidence=scheme.as_dict(),
                faithfulness="not_applicable",
            )]
        return []

    @staticmethod
    def _total_abs(evidence: Evidence) -> float:
        total = sum(abs(c.contribution) for c in evidence.member_contributions)
        return total if total > 0 else 1.0

    @staticmethod
    def _humanize(feature: str) -> str:
        return feature.replace("_", " ").strip().capitalize()
