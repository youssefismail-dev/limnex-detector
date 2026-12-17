"""
serving/allowlist.py

Reviewed serving-layer domain **allow-list** — a POLICY that pre-empts the ML
model for a small, curated set of closed corporate registrable domains, killing
the worst false positives with no retrain.

Design properties:
- **Registrable-domain EXACT match only** (via core.domains). Subdomains
  of a listed domain pass (`login.paypal.com` -> `paypal.com`); look-alikes and
  `...evil.tk` suffixes do NOT (`paypal.com.evil.tk` -> `evil.tk`). No substring,
  wildcard, or suffix matching.
- **Model-independent**: a serving-layer policy, identical across model versions.
- **Reviewed, offline config**: a version-controlled JSON file; every addition is
  a code-reviewed change. No downloading, no online updates.
- **Fail-loud curation guard**: the loader REJECTS any entry that is not a bare
  registrable domain, or that is on the permanently-ineligible UGC/hosting list
  (`INELIGIBLE_HOSTS`) -- a bad config crashes at startup, never silently trusts
  user-controlled content.

Extensibility: `decide()` returns an optional `PolicyVerdict` carrying a
`source`; a future deny-list / reputation policy is a sibling returning the same
shape, so `ScoreResult.decision_source` gains a value without a contract change.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

from limnex_detector.core.domains import registrable_domain

#: Production config location (version-controlled, reviewed).
DEFAULT_ALLOWLIST_PATH = Path(__file__).resolve().parent / "allowlist_domains.json"

#: Registrable domains PERMANENTLY INELIGIBLE for the allow-list, each with the
#: reason it is excluded -- so "why isn't google.com allow-listed?" is answered
#: in code, not tribal knowledge. Two classes:
#:  (a) UGC / hosting platforms where arbitrary users publish. Most are Public
#:      Suffix List entries, so `<user>.<platform>` already resolves to its OWN
#:      registrable domain and can't be captured by allow-listing the platform
#:      -- listed here belt-and-suspenders.
#:  (b) closed corporates that ALSO host user content on a SAME-registrable
#:      subdomain (e.g. google.com via sites.google.com). This is the subtle,
#:      dangerous case: exact-registrable matching would otherwise let attacker
#:      content on that subdomain inherit the corporate domain's trust.
INELIGIBLE_HOSTS: Dict[str, str] = {
    # (b) closed corporates hosting UGC on a same-registrable subdomain
    "google.com": "Hosts user-generated content via sites.google.com (Google Sites).",
    "microsoft.com": "Hosts UGC via answers.microsoft.com / techcommunity.microsoft.com.",
    "apple.com": "Hosts UGC via discussions.apple.com (Apple Support Communities).",
    "adobe.com": "Hosts UGC via community.adobe.com (Adobe Support Community).",
    "amazon.com": "Marketplace with third-party seller pages and user reviews.",
    "linkedin.com": "Hosts UGC via user profiles and posts (linkedin.com/in/...).",
    # (a) UGC / hosting platforms
    "github.io": "GitHub Pages -- arbitrary users publish at <user>.github.io.",
    "pages.dev": "Cloudflare Pages -- user-deployed sites.",
    "vercel.app": "Vercel -- user-deployed sites.",
    "netlify.app": "Netlify -- user-deployed sites.",
    "web.app": "Firebase Hosting -- user-deployed sites.",
    "firebaseapp.com": "Firebase Hosting -- user-deployed sites.",
    "azurewebsites.net": "Azure App Service -- user-deployed sites.",
    "cloudfront.net": "AWS CloudFront -- user-controlled distributions.",
    "amazonaws.com": "AWS -- user-controlled infrastructure (S3, etc.).",
    "s3.amazonaws.com": "AWS S3 -- user-controlled buckets.",
    "blogspot.com": "Blogger -- user blogs.",
    "wordpress.com": "WordPress.com -- user blogs.",
    "sites.google.com": "Google Sites -- user-generated content.",
    "herokuapp.com": "Heroku -- user-deployed apps.",
}


class AllowListError(RuntimeError):
    """Raised when the allow-list config is invalid or unsafe (fail loud)."""


@dataclass(frozen=True)
class PolicyVerdict:
    """A serving-layer policy decision that pre-empts the model.

    `source` distinguishes the policy family (currently only "allowlist"); it maps
    onto ScoreResult.decision_source, so future policies (deny-list, reputation)
    extend the enum without a contract change.
    """

    benign: bool
    source: str
    reason: str
    matched_domain: str


class AllowList:
    """Immutable, reviewed registrable-domain allow-list."""

    def __init__(self, domains: Iterable[str], version: str) -> None:
        self._domains = frozenset(domains)
        self._version = str(version)

    @property
    def version(self) -> str:
        return self._version

    def __len__(self) -> int:
        return len(self._domains)

    def __contains__(self, domain: str) -> bool:
        return domain in self._domains

    @classmethod
    def load(cls, path: Union[str, Path] = DEFAULT_ALLOWLIST_PATH) -> "AllowList":
        """Load + VALIDATE the reviewed config. Every entry must be a bare,
        lowercase registrable domain that is not on `INELIGIBLE_HOSTS`; anything
        else raises `AllowListError` (fail loud at startup)."""
        data = json.loads(Path(path).read_text("utf-8"))
        version = str(data.get("version", "unversioned"))
        clean: set[str] = set()
        for entry in data.get("domains", []):
            if not isinstance(entry, str):
                raise AllowListError(f"allow-list entries must be strings, got {entry!r}.")
            domain = entry.strip().lower()
            if not domain:
                raise AllowListError("allow-list contains an empty domain.")
            if domain in INELIGIBLE_HOSTS:
                raise AllowListError(
                    f"'{domain}' is permanently ineligible for the allow-list: "
                    f"{INELIGIBLE_HOSTS[domain]}"
                )
            resolved = registrable_domain(domain)
            if resolved != domain:
                raise AllowListError(
                    f"'{domain}' is not a bare registrable domain "
                    f"(registrable_domain -> {resolved!r}); allow-list entries must be "
                    f"exact registrable domains (no subdomains, hosts, or suffixes)."
                )
            clean.add(domain)
        return cls(clean, version)

    def decide(self, url: str) -> Optional[PolicyVerdict]:
        """A benign `PolicyVerdict` iff the URL's registrable domain is on the
        list, else None (defer to the model). Match is exact on the registrable
        domain only."""
        domain = registrable_domain(url)
        if domain and domain in self._domains:
            return PolicyVerdict(
                benign=True,
                source="allowlist",
                reason=(f"Registrable domain '{domain}' is present in the reviewed "
                        f"serving allow-list; scoring bypassed."),
                matched_domain=domain,
            )
        return None
