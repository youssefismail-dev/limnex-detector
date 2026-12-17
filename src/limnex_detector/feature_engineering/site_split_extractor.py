"""
feature_engineering/site_split_extractor.py

The platform fix's feature reading: a site on a shared hosting platform is read with its own name as the domain.

`URLExtractor` takes the label before the last one as the "root domain". On a platform that label is the platform's
name, so `my-portfolio.pages.dev` is read as the domain `pages` with a subdomain `my-portfolio`, and every pages.dev site
gets the same domain features. `SiteSplitURLExtractor` changes only that split, and only when the host sits on a Public
Suffix List *private* suffix (`core.domains.private_suffix`, the bundled snapshot, offline):

- the root domain is the label just before the private suffix (`my-portfolio`);
- the subdomain is every label before the root domain (`3f2a1c` in `3f2a1c.my-portfolio.pages.dev`, else empty);
- the number of subdomains is the number of those labels.

Everything else is `URLExtractor`'s own code: the top-level-domain features keep the ICANN suffix, the hostname-level
features read the whole host, and a host with no private suffix (or that is the suffix itself, `pages.dev`) is read
exactly as before. There is no "is on a platform" feature. Bundles from v3.9.3 on (v3.9.4 included) use this class; a
bundle declares it in its `serving.json` (`"feature_extractor": "site_split"`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from limnex_detector.core.domains import private_suffix

from .url_extractor import URLExtractor

#: The name a bundle records for this reading (its `feature_extractor` field); absent means `URLExtractor`.
FEATURE_EXTRACTOR_NAME = "site_split"


@dataclass
class SiteSplitURLExtractor(URLExtractor):
    """`URLExtractor` with a platform site's own name read as its domain."""

    _site_suffix: str = field(init=False, repr=False, default="")

    def _split(self):
        """(private suffix, root label, subdomain) for the current host, or None when the host has no private suffix
        or is the suffix itself."""
        host = self._hostname or (self._parsed.hostname or "").lower()
        if not host:
            return None
        suffix = private_suffix(host)
        if not suffix or host == suffix or not host.endswith("." + suffix):
            return None
        labels = host[: -(len(suffix) + 1)].split(".")
        if not labels or not labels[-1]:
            return None
        return suffix, labels[-1], ".".join(label for label in labels[:-1] if label)

    def _extract_root_domain(self) -> str:
        # `extract` sets `_hostname` before calling this.
        split = self._split()
        if split is None:
            self._site_suffix = ""
            return super()._extract_root_domain()
        self._site_suffix = split[0]
        return split[1]

    def _extract_subdomain(self) -> str:
        if not self._site_suffix:
            return super()._extract_subdomain()
        split = self._split()
        return split[2] if split else ""

    def _num_subdomains(self) -> int:
        if not self._site_suffix:
            return super()._num_subdomains()
        return len(self._subdomain_labels())
