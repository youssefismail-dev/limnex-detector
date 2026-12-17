"""
tests/test_allowlist.py

Serving-layer domain allow-list (serving/allowlist.py) + its short-circuit in
PhishingScorer. Covers: exact registrable-domain matching (incl. the anti-gaming
cases), fail-loud rejection of UGC/hosting + non-registrable entries, the honest
result contract (probability None, decision_source="allowlist", model bypassed),
and the disabled (None) path being byte-identical to no policy.

Run: pytest tests/test_allowlist.py
"""

import json

import numpy as np
import pytest

from limnex_detector.serving.allowlist import (
    DEFAULT_ALLOWLIST_PATH,
    INELIGIBLE_HOSTS,
    AllowList,
    AllowListError,
    PolicyVerdict,
)
from limnex_detector.serving.score_result import ScoreStatus
from limnex_detector.serving.scorer import PhishingScorer
from limnex_detector.feature_engineering.url_extractor import URLExtractor


# --------------------------------------------------------------------------- #
# AllowList — matching                                                        #
# --------------------------------------------------------------------------- #

@pytest.fixture()
def al():
    return AllowList({"paypal.com", "bankofamerica.com"}, version="test")


@pytest.mark.parametrize("url", [
    "paypal.com",
    "https://paypal.com/login",
    "http://login.paypal.com/verify",        # subdomain -> same registrable
    "https://secure.accounts.paypal.com/x",
    "paypal.com/login",                       # scheme-less (v3.5 style)
])
def test_allowlisted_urls_match(al, url):
    v = al.decide(url)
    assert v is not None and v.benign is True
    assert v.source == "allowlist" and v.matched_domain == "paypal.com"


@pytest.mark.parametrize("url", [
    "http://paypal.com.attacker.test/x",            # registrable = attacker.test
    "https://paypal-secure.test/login",        # different registrable
    "http://notpaypal.test/",
    "https://example.com/",
])
def test_non_allowlisted_urls_do_not_match(al, url):
    assert al.decide(url) is None


def test_verdict_is_frozen_policyverdict(al):
    v = al.decide("https://paypal.com/x")
    assert isinstance(v, PolicyVerdict)
    with pytest.raises(Exception):
        v.benign = False  # frozen


# --------------------------------------------------------------------------- #
# AllowList.load — fail-loud curation guard                                   #
# --------------------------------------------------------------------------- #

def _write(tmp_path, domains):
    p = tmp_path / "al.json"
    p.write_text(json.dumps({"version": "9.9", "domains": domains}), encoding="utf-8")
    return p


def test_load_accepts_closed_corporate(tmp_path):
    al = AllowList.load(_write(tmp_path, ["paypal.com", "Fedex.com"]))
    assert al.version == "9.9" and len(al) == 2
    assert al.decide("https://fedex.com/track") is not None   # lowercased on load


def test_load_rejects_ugc_hosting(tmp_path):
    with pytest.raises(AllowListError, match="permanently ineligible"):
        AllowList.load(_write(tmp_path, ["paypal.com", "github.io"]))


def test_load_rejects_same_registrable_ugc_corporate(tmp_path):
    # the subtle case: google.com hosts UGC via sites.google.com
    with pytest.raises(AllowListError, match="permanently ineligible"):
        AllowList.load(_write(tmp_path, ["google.com"]))


def test_load_rejects_non_registrable_entry(tmp_path):
    # a subdomain/host is not a bare registrable domain
    with pytest.raises(AllowListError, match="not a bare registrable domain"):
        AllowList.load(_write(tmp_path, ["login.paypal.com"]))


def test_load_rejects_empty(tmp_path):
    with pytest.raises(AllowListError):
        AllowList.load(_write(tmp_path, ["paypal.com", "  "]))


def test_ineligible_hosts_documents_reasons():
    # rationale lives in code (answers "why isn't google.com allow-listed?")
    assert "sites.google.com" in INELIGIBLE_HOSTS["google.com"]
    assert INELIGIBLE_HOSTS["github.io"]


def test_production_config_loads_and_is_safe():
    al = AllowList.load(DEFAULT_ALLOWLIST_PATH)
    assert len(al) >= 1
    for d in ("google.com", "github.io", "sites.google.com", "microsoft.com"):
        assert al.decide(f"https://x.{d}/p") is None or d not in INELIGIBLE_HOSTS


# --------------------------------------------------------------------------- #
# PhishingScorer short-circuit                                                #
# --------------------------------------------------------------------------- #

ACTIVE = URLExtractor.feature_names()[:5]


class _FakeEnsemble:
    def __init__(self):
        self.version = "fake-v9"
        self.operating_threshold = 0.5
        self.tabular_columns = list(ACTIVE)
        self.calls = []

    def score_with_members(self, X):
        self.calls.append(X.copy())
        proba = np.linspace(0.1, 0.9, len(X))
        return proba, {"m1": proba, "m2": 1 - proba}

    def decide(self, proba, X=None):
        return np.asarray(proba) >= self.operating_threshold

    @property
    def weights(self):
        return {"m1": 0.5, "m2": 0.5}


def test_allowlisted_url_bypasses_model_honestly():
    ens = _FakeEnsemble()
    scorer = PhishingScorer(ensemble=ens, allowlist=AllowList({"paypal.com"}, "t"))
    r = scorer.score("https://login.paypal.com/verify")
    assert r.status is ScoreStatus.SCORED
    assert r.probability is None            # model NOT consulted -> no fabricated 0.0
    assert r.decision is False
    assert r.decision_source == "allowlist"
    assert r.member_scores is None
    assert ens.calls == []                  # ensemble never ran
    assert "allow-list" in (r.detail or "")


def test_non_allowlisted_url_is_scored_by_model():
    ens = _FakeEnsemble()
    scorer = PhishingScorer(ensemble=ens, allowlist=AllowList({"paypal.com"}, "t"))
    r = scorer.score("http://phish-example.test/login")
    assert r.status is ScoreStatus.SCORED
    assert r.decision_source == "model"
    assert r.probability is not None
    assert len(ens.calls) == 1              # ensemble ran exactly once


def test_disabled_allowlist_scores_everything():
    ens = _FakeEnsemble()
    scorer = PhishingScorer(ensemble=ens, allowlist=None)
    r = scorer.score("https://login.paypal.com/verify")
    assert r.decision_source == "model" and r.probability is not None
    assert len(ens.calls) == 1
