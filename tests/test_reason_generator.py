"""
tests/test_reason_generator.py

ReasonGenerator (explanation/reason_generator.py): the validated replacement
for the quarantined reasons.py.

Locks the anti-TD-EXPL guarantees:
- phrasing keys validated against the active feature set at construction,
- every reason is derived from collected evidence (nothing invented),
- unmapped features still yield a faithful humanized reason,
- the "HTTPS assumed" conditionality disclosure and scheme rejection surface,
- reasons are faithful-tagged.

Run with: pytest tests/test_reason_generator.py
"""

import pytest

from limnex_detector.explanation.contracts import (
    Evidence,
    EvidenceSource,
    FeatureAttribution,
    MemberContribution,
    ReasonDirection,
    RiskAssessment,
    RiskLevel,
    SchemeEvidence,
    SubstringSaliency,
)
from limnex_detector.explanation.reason_generator import DEFAULT_FEATURE_PHRASING, ReasonGenerator

# A realistic active-feature set: every default-phrasing feature plus one that
# is deliberately NOT phrased (to exercise the humanized fallback).
COLUMNS = list(DEFAULT_FEATURE_PHRASING) + ["some_new_feature"]


def _risk(level=RiskLevel.SUSPICIOUS, p=0.7):
    return RiskAssessment(level, p, "high", 1.0, "detail")


def _gen(**kw):
    return ReasonGenerator(COLUMNS, **kw)


def test_construction_rejects_phrasing_drift():
    # A phrasing key that is not an active feature = the TD-EXPL bug -> loud.
    with pytest.raises(ValueError, match="drift"):
        ReasonGenerator(COLUMNS, feature_phrasing={"is_https": ("x", "y"),
                                                   "ghost_feature": ("a", "b")})


def test_feature_reason_uses_mapped_phrasing_and_direction():
    ev = Evidence(feature_attributions=(
        FeatureAttribution("suspicious_tld", 1.0, 0.4, True),
    ))
    r = _gen().generate(ev, _risk(), decision=True)
    feat = [x for x in r if x.source is EvidenceSource.FEATURE][0]
    assert feat.title == "Suspicious top-level domain"
    assert feat.direction is ReasonDirection.TOWARD_PHISHING
    assert feat.faithfulness == "exact"


def test_negative_attribution_is_toward_legitimate():
    ev = Evidence(feature_attributions=(
        FeatureAttribution("is_https", 1.0, -0.5, True),
    ))
    feat = [x for x in _gen().generate(ev, _risk(), False)
            if x.source is EvidenceSource.FEATURE][0]
    assert feat.direction is ReasonDirection.TOWARD_LEGITIMATE


def test_unmapped_feature_gets_humanized_fallback():
    ev = Evidence(feature_attributions=(
        FeatureAttribution("some_new_feature", 3.0, 0.2, True),
    ))
    feat = [x for x in _gen().generate(ev, _risk(), True)
            if x.source is EvidenceSource.FEATURE][0]
    assert feat.title == "Some new feature"          # humanized, not fabricated


def test_zero_attribution_features_skipped():
    ev = Evidence(feature_attributions=(
        FeatureAttribution("is_https", 1.0, 0.0, True),
    ))
    assert not [x for x in _gen().generate(ev, _risk(), True)
                if x.source is EvidenceSource.FEATURE]


def test_max_feature_reasons_capped():
    ev = Evidence(feature_attributions=tuple(
        FeatureAttribution(f, 1.0, 1.0 / (i + 1), True)
        for i, f in enumerate(["is_https", "suspicious_tld", "url_length"])
    ))
    feats = [x for x in _gen(max_feature_reasons=2).generate(ev, _risk(), True)
             if x.source is EvidenceSource.FEATURE]
    assert len(feats) == 2


def test_member_summary_reason_reports_share():
    ev = Evidence(member_contributions=(
        MemberContribution("cnn", 0.9, 0.9, 0.5, 0.30),
        MemberContribution("rf", 0.6, 0.6, 0.125, 0.10),
    ))
    m = [x for x in _gen().generate(ev, _risk(), True)
         if x.source is EvidenceSource.MEMBER][0]
    assert "Character CNN" in m.detail
    assert "75%" in m.detail                          # 0.30 / (0.30+0.10)


def test_https_assumed_disclosure_present():
    ev = Evidence(scheme=SchemeEvidence("assumed_https", True, True,
                                        "HTTPS assumed.", "https"))
    s = [x for x in _gen().generate(ev, _risk(), False)
         if x.source is EvidenceSource.SCHEME][0]
    assert s.code == "scheme:assumed_https"
    assert "conditional" in s.detail
    assert s.direction is ReasonDirection.INFORMATIONAL


def test_rejected_scheme_reason_present():
    ev = Evidence(scheme=SchemeEvidence("rejected_dangerous", False, False,
                                        "Rejected dangerous scheme 'javascript:'.",
                                        "javascript"))
    s = [x for x in _gen().generate(ev, _risk(RiskLevel.BLOCKED, None), False)
         if x.source is EvidenceSource.SCHEME][0]
    assert s.title == "Scheme rejected"
    assert "javascript" in s.detail


def test_substring_reason_is_advisory_and_verdict_aligned():
    ev = Evidence(substrings=(SubstringSaliency("paypa1", 7, 13, 9.0),))
    s = [x for x in _gen().generate(ev, _risk(), decision=True)
         if x.source is EvidenceSource.SUBSTRING][0]
    assert "paypa1" in s.detail
    assert s.faithfulness == "advisory"
    assert s.direction is ReasonDirection.TOWARD_PHISHING


def test_reasons_are_json_serializable():
    import json
    ev = Evidence(
        feature_attributions=(FeatureAttribution("suspicious_tld", 1.0, 0.4, True),),
        member_contributions=(MemberContribution("cnn", 0.9, 0.9, 0.5, 0.3),),
        scheme=SchemeEvidence("assumed_https", True, True, "HTTPS assumed.", "https"),
    )
    for r in _gen().generate(ev, _risk(), True):
        json.dumps(r.as_dict())
