"""
Serving policy: the home page of a very popular site is answered without the model.

Why: the model reads the link alone, and a bare famous domain (`microsoft.com`, `apple.com`) is one of its known weak
spots (a brand name counts as a suspicious word, and bare domains were rare among the normal links it learned from).
The home page of such a site is controlled by its owner and is never a phishing page, so the policy answers it
directly and says so (`decision_source = "popular_homepage"`), instead of a misleading model score.

The rule is deliberately narrow (see `popular_homepages.json`): ONLY the exact home page, i.e. the host is the listed
domain or `www.` + the domain, with no path beyond "/", no query, no fragment, no user info and no port. Any other
link on the same site, and every other subdomain (`sites.google.com`, `docs.google.com/...`), still goes to the model,
so user-made pages on big platforms are never waved through.

The list is the first 1,000 domains of a Tranco list (a research popularity ranking; see NOTICE).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import FrozenSet, Optional, Union
from urllib.parse import urlsplit

from .allowlist import PolicyVerdict

DEFAULT_POPULAR_PATH = Path(__file__).resolve().parent / "popular_homepages.json"
SOURCE = "popular_homepage"


class PopularHomepages:
    """Immutable set of popular sites whose exact home page is answered by policy."""

    def __init__(self, domains: FrozenSet[str], version: str) -> None:
        self._domains = domains
        self.version = version

    def __len__(self) -> int:
        return len(self._domains)

    @classmethod
    def load(cls, path: Union[str, Path] = DEFAULT_POPULAR_PATH) -> "PopularHomepages":
        data = json.loads(Path(path).read_text("utf-8"))
        domains = frozenset(str(d).strip().lower() for d in data.get("domains", []) if str(d).strip())
        if not domains or any("/" in d or ":" in d or "." not in d for d in domains):
            raise ValueError("popular_homepages.json: every entry must be a bare domain like 'example.com'.")
        return cls(domains, str(data.get("version", "unversioned")))

    def decide(self, url: str) -> Optional[PolicyVerdict]:
        """A benign verdict iff `url` (scheme optional) is exactly the home page of a listed site, else None."""
        text = url.strip()
        parts = urlsplit(text if "://" in text else "https://" + text)
        try:
            port = parts.port
        except ValueError:
            return None
        if parts.username or parts.password or port is not None or parts.query or parts.fragment:
            return None
        if parts.path not in ("", "/"):
            return None
        host = (parts.hostname or "").rstrip(".").lower()
        domain = host[4:] if host.startswith("www.") else host
        if domain in self._domains:
            return PolicyVerdict(
                benign=True,
                source=SOURCE,
                reason=(f"'{host}' is the home page of {domain}, one of the most visited sites on the web; "
                        f"a home page is controlled by the site's owner, so scoring was skipped. Other links on "
                        f"this site are still scored."),
                matched_domain=domain,
            )
        return None
