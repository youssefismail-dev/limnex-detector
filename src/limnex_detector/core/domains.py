"""
core/domains.py

Public Suffix List lookups for a URL's host, offline.

- `registrable_domain`: the PSL registrable domain (eTLD+1), used by the serving allow-list
  (`login.example.com` -> `example.com`).
- `private_suffix`: the PSL *private* suffix a host sits on (`pages.dev`, `github.io`, ...), used by
  `SiteSplitURLExtractor` to read a platform site's own name as its domain.

Design decisions:

- **Public Suffix List via tldextract, WITH private suffixes.** Hosting platforms on the PSL private
  section (github.io, web.app, firebaseapp.com, ...) act as suffixes, so `user1.github.io` and
  `user2.github.io` are DIFFERENT registrable domains -- different registrants.
- **Offline and reproducible.** tldextract is configured to use only its BUNDLED PSL snapshot
  (`suffix_list_urls=()`): no network fetch, no cache mutation, identical output for a given
  tldextract version. This is why tldextract is pinned exactly: the model's features were computed
  with this snapshot.
- **Total function.** Hosts the PSL cannot decompose (raw IPs, `localhost`, exotic labels) fall back
  to the full lowercased hostname; empty/unparseable URLs return "" (callers decide policy).
"""

from __future__ import annotations

import urllib.parse
from functools import lru_cache

import tldextract

from limnex_detector.core.url_normalization import for_parsing

TLDEXTRACT_VERSION: str = tldextract.__version__

# Bundled snapshot only (offline, deterministic); private suffixes ON so
# shared-hosting platform users are distinct registrable domains.
_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True,
)


@lru_cache(maxsize=1 << 20)
def _registrable_of_host(host: str) -> str:
    result = _EXTRACT(host)
    return result.top_domain_under_public_suffix or host


def private_suffix(url: str) -> str:
    """
    The PSL *private* suffix `url`'s host sits on (`pages.dev`, `github.io`, `blogspot.com`, ...), else "".

    Same bundled snapshot as `registrable_domain`. Platforms missing from the PSL private section (for example
    Blogger's country domains such as `blogspot.ro`, or `weebly.com`) return "": this reports the list, it does not
    guess.
    """
    try:
        host = (urllib.parse.urlparse(for_parsing(str(url))).hostname or "").lower()
    except ValueError:
        return ""
    if not host:
        return ""
    result = _EXTRACT(host)
    return result.suffix if result.is_private else ""


def registrable_domain(url: str) -> str:
    """
    PSL registrable domain (eTLD+1) of `url`, lowercased and port-free.

    Examples: `https://login.example.com/x` -> `example.com`;
    `http://user1.github.io/a` -> `user1.github.io`;
    `http://192.168.0.1/x` -> `192.168.0.1`; unparseable -> ``""``.
    """
    try:
        # for_parsing is the identity on already-schemed URLs, and lends a
        # temporary scheme to protocol-free URLs so urllib can locate the
        # host -- without ever storing a scheme back into the data.
        host = (urllib.parse.urlparse(for_parsing(str(url))).hostname or "").lower()
    except ValueError:
        return ""
    if not host:
        return ""
    return _registrable_of_host(host)
