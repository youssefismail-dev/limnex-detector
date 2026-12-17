"""
tests/test_risk_interpreter.py

RiskInterpreter (explanation/risk_interpreter.py): calibrated probability +
member agreement -> risk band + confidence.

The invariant that matters: the risk label can NEVER contradict the decision
— decision=True (flagged phishing) always maps to level >= SUSPICIOUS,
because the SUSPICIOUS boundary is pinned to the operating threshold.

Run with: pytest tests/test_risk_interpreter.py
"""

import pytest

from limnex_detector.explanation.contracts import MemberContribution, RiskLevel
from limnex_detector.explanation.risk_interpreter import RiskInterpreter

THRESHOLD = 0.4678       # an example operating threshold


@pytest.fixture()
def interpreter():
    return RiskInterpreter(operating_threshold=THRESHOLD)


def _contribs(*signs):
    # Build members with the given contribution signs (+1/-1/0).
    return [MemberContribution(f"m{i}", 0.5, 0.5, 0.25, float(s))
            for i, s in enumerate(signs)]


@pytest.mark.parametrize("p,level", [
    (0.01, RiskLevel.BENIGN),
    (0.19, RiskLevel.BENIGN),
    (0.30, RiskLevel.LOW),          # below threshold, above benign
    (0.50, RiskLevel.SUSPICIOUS),   # above threshold
    (0.85, RiskLevel.HIGH),
    (0.97, RiskLevel.CRITICAL),
])
def test_bands(interpreter, p, level):
    assert interpreter.assess(p, p >= THRESHOLD).level is level


def test_decision_and_level_never_contradict(interpreter):
    # Just above the threshold: decision True AND level SUSPICIOUS (not LOW).
    a = interpreter.assess(THRESHOLD + 1e-6, decision=True)
    assert a.level is RiskLevel.SUSPICIOUS
    # Just below: decision False AND level below SUSPICIOUS.
    b = interpreter.assess(THRESHOLD - 1e-6, decision=False)
    assert b.level in (RiskLevel.BENIGN, RiskLevel.LOW)


def test_confidence_high_when_members_agree(interpreter):
    a = interpreter.assess(0.9, decision=True, member_contributions=_contribs(1, 1, 1, 1))
    assert a.confidence == "high"
    assert a.agreement == pytest.approx(1.0)


def test_confidence_low_when_members_disagree(interpreter):
    # Verdict phishing, but 3 of 4 members point the other way.
    a = interpreter.assess(0.9, decision=True, member_contributions=_contribs(1, -1, -1, -1))
    assert a.confidence == "low"
    assert a.agreement == pytest.approx(0.25)


def test_confidence_does_not_change_level(interpreter):
    # Extreme probability, total disagreement -> still CRITICAL, but low conf.
    a = interpreter.assess(0.99, decision=True, member_contributions=_contribs(1, -1, -1, -1))
    assert a.level is RiskLevel.CRITICAL
    assert a.confidence == "low"


def test_agreement_none_without_contributions(interpreter):
    a = interpreter.assess(0.9, decision=True)
    assert a.agreement is None and a.confidence == "moderate"


def test_blocked_has_no_probability():
    a = RiskInterpreter.blocked("Rejected dangerous scheme 'javascript:'.")
    assert a.level is RiskLevel.BLOCKED
    assert a.probability is None
    assert "javascript" in a.detail


def test_invalid_bands_rejected():
    with pytest.raises(ValueError, match="risk bands must satisfy"):
        RiskInterpreter(operating_threshold=0.5, high_band=0.4)   # high < threshold
