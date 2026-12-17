"""
core/url_normalization.py

THE URL normalization applied before validation, feature extraction, and
sequence encoding — the same transform the models were trained under,
applied here by the serving path (serving/scorer.py).

Why one function matters: the frozen
models were trained on URLs that received EXACTLY this transformation.
If serving normalized differently — more, less, or subtly otherwise —
the frozen models would see inputs from a distribution they never
trained on and degrade SILENTLY (train/serve skew). Sharing the literal
code path makes skew impossible by construction, not by discipline.

Why so minimal (deliberate, twice over):
1. Consistency: this is precisely what was done to the links the models
   were trained on — strip surrounding whitespace, then default a missing
   scheme. Nothing more: no lowercasing, no percent-decoding, no punycode,
   no path canonicalization.
2. Security: obfuscation is SIGNAL for a phishing detector. Percent-
   encoding tricks, mixed case, dword IPs, weird paths — features exist
   to detect exactly these. Aggressive canonicalization would erase the
   evidence (see validation/url_validator.py's dword-IP rationale).
"""

from __future__ import annotations

from typing import Callable, Dict
from urllib.parse import urlsplit, urlunsplit

import idna

#: Scheme prefixes that count as "already has a scheme" (checked
#: case-insensitively, exactly as in training).
SCHEME_PREFIXES = ("http://", "https://", "ftp://", "//")

#: Scheme prepended when none is present ('google.com' -> 'http://google.com'),
#: matching the training-time default.
DEFAULT_SCHEME = "http"

#: The two schemes the protocol-free (v3.5) normalizer removes. Only the
#: http/https shortcut is stripped; ftp://, javascript:, data:, // are left
#: intact so dangerous-scheme signal survives.
STRIPPABLE_SCHEMES = ("http://", "https://")


def normalize_url(raw: str, default_scheme: str = DEFAULT_SCHEME) -> str:
    """
    Normalizes a raw URL string exactly as the training pipeline did:
    strip surrounding whitespace; prepend `default_scheme://` iff the
    string does not already start (case-insensitively) with a known
    scheme prefix. Deterministic and idempotent.

    Returns the normalized string. An empty/whitespace-only input
    normalizes to the empty string — rejection is the URLValidator's
    job, not this function's (single responsibility).

    Raises
    ------
    TypeError
        If `raw` is not a string (never coerce silently).
    """
    if not isinstance(raw, str):
        raise TypeError(f"normalize_url expects str, got {type(raw).__name__}.")
    url = raw.strip()
    if not url:
        return ""
    if not url.lower().startswith(SCHEME_PREFIXES):
        url = f"{default_scheme}://{url}"
    return url


def strip_scheme(raw: str) -> str:
    """
    Protocol-free normalizer (v3.5): strip surrounding whitespace, then
    remove a leading `http://` or `https://` (case-insensitively). Bare
    domains and every other scheme (ftp://, javascript:, data:, //) are left
    untouched -- only the http/https shortcut is removed, because the
    ablation proved it is a spurious, net-negative feature. Deterministic
    and idempotent.

    Unlike `normalize_url`, this NEVER adds a scheme: the whole point is to
    keep the persisted data 100% protocol-free. Scheme-requiring parsers get
    a temporary scheme via `for_parsing()` at their call site only.

    Raises
    ------
    TypeError
        If `raw` is not a string (never coerce silently).
    """
    if not isinstance(raw, str):
        raise TypeError(f"strip_scheme expects str, got {type(raw).__name__}.")
    url = raw.strip()
    if not url:
        return ""
    low = url.lower()
    for prefix in STRIPPABLE_SCHEMES:
        if low.startswith(prefix):
            return url[len(prefix):]
    return url


def for_parsing(url: str) -> str:
    """
    Return `url` unchanged if it already carries a known scheme, else the
    same string with `http://` prepended -- an IN-MEMORY parsing aid for
    scheme-requiring libraries (urllib.parse, the URL validator, tldextract).
    Callers use the result to PARSE, never to store.

    Correctness contract (why v3.4 is provably unaffected): this is the
    IDENTITY on any string that already starts with a `SCHEME_PREFIXES`
    entry. Under the legacy normalizer every URL carries a scheme, so
    `urlparse(for_parsing(u)) == urlparse(u)` byte-for-byte -- the validator
    and domain patches change nothing for v3.4. Under `strip_scheme` it
    restores a scheme for the parse without putting one back into the data.

    Raises
    ------
    TypeError
        If `url` is not a string (never coerce silently).
    """
    if not isinstance(url, str):
        raise TypeError(f"for_parsing expects str, got {type(url).__name__}.")
    if url and not url.lower().startswith(SCHEME_PREFIXES):
        return f"{DEFAULT_SCHEME}://{url}"
    return url


def _idna_canonical_host(host: str) -> str:
    """
    IDNA2008 / UTS #46 (nontransitional) canonicalization of a host to its
    ASCII (punycode) form, label by label.

    NO-OP on an all-ASCII host: returned byte-for-byte unchanged -- no
    lowercasing, no re-encoding -- so "case is signal" holds and every
    ASCII URL's lexical features stay untouched. Only a label that actually
    contains non-ASCII characters is encoded; a label that fails IDNA
    validation is left as-is (fail-safe: canonicalization must never raise
    or drop a URL -- rejection is the validator's job).

    Uses the `idna` package (IDNA2008 + UTS #46) deliberately, NOT
    str.encode("idna"): the stdlib codec is the obsolete IDNA2003 processing
    (mishandles emoji, ß/ς, and diverges from what browsers actually display).
    """
    if not host or host.isascii():
        return host
    out = []
    for label in host.split("."):
        if label.isascii():
            out.append(label)
        else:
            try:
                out.append(idna.encode(label, uts46=True, transitional=False).decode("ascii"))
            except Exception:
                out.append(label)      # fail-safe: leave an un-encodable label intact
    return ".".join(out)


def strip_scheme_idn(raw: str) -> str:
    """
    Protocol-free + IDN-canonical normalizer (v3.6): apply `strip_scheme`
    (v3.5 -- whitespace + http/https removal), then canonicalize the HOST to
    its IDNA2008 / UTS #46 punycode form.

    Byte-identical to `strip_scheme` on every URL whose host is ASCII (the
    fast path), so it changes almost nothing on ordinary URLs. ONLY a host that
    genuinely contains non-ASCII characters is rewritten to punycode -- which
    (a) unifies the Unicode and punycode spellings of one domain, (b) gives
    the char models in-vocab ASCII instead of UNK, and (c) is the canonical
    representation the homograph detector (P2b) computes confusable features
    over. Non-ASCII in the path/query/fragment is NEVER touched -- it is
    signal, and IDN is a host concept only. Deterministic and idempotent.

    Fail-safe: a host label that cannot be IDNA-encoded is left intact
    (see `_idna_canonical_host`); the normalizer never raises on content.

    Raises
    ------
    TypeError
        If `raw` is not a string (never coerce silently).
    """
    if not isinstance(raw, str):
        raise TypeError(f"strip_scheme_idn expects str, got {type(raw).__name__}.")
    s = strip_scheme(raw)
    if not s or s.isascii():
        return s                        # fast path: ASCII host guaranteed -> == strip_scheme
    parsed = urlsplit(for_parsing(s))   # temporary scheme so the authority parses
    userinfo, hostport = "", parsed.netloc
    if "@" in hostport:
        userinfo, hostport = hostport.rsplit("@", 1)
        userinfo += "@"
    host, port = hostport, ""
    if not hostport.startswith("[") and ":" in hostport:   # host:port (IPv6 is ASCII anyway)
        host, sep, tail = hostport.rpartition(":")
        port = sep + tail
    if host.isascii():
        return s                        # the non-ASCII was outside the host -> leave URL as-is
    new_netloc = f"{userinfo}{_idna_canonical_host(host)}{port}"
    rebuilt = urlunsplit((parsed.scheme, new_netloc, parsed.path, parsed.query, parsed.fragment))
    return strip_scheme(rebuilt)        # drop the temporary scheme -> stays protocol-free


#: Schemes without an authority: their text is not host + path, so no path is canonicalised.
OPAQUE_SCHEMES = ("javascript:", "vbscript:", "data:", "mailto:", "tel:", "sms:", "about:", "blob:", "file:")


def canonical_empty_path(s: str) -> str:
    """
    RFC 3986 section 6.2.3 (scheme-based normalization): for http(s) an empty path is
    equivalent to `/`, so `example.com`, `example.com?q=1` and `example.com#top` become
    `example.com/`, `example.com/?q=1` and `example.com/#top`. Applied to the scheme-less form
    `strip_scheme` leaves (http/https already removed, or never typed); a string that still
    carries a scheme (`ftp://`, `//`, `javascript:` ...) is returned unchanged. Deterministic
    and idempotent.
    """
    if not s or s.startswith(SCHEME_PREFIXES) or s.lower().startswith(OPAQUE_SCHEMES):
        return s
    cut = min((i for i in (s.find("/"), s.find("?"), s.find("#")) if i != -1), default=len(s))
    if cut < len(s) and s[cut] == "/":
        return s
    return s[:cut] + "/" + s[cut:]


def strip_scheme_idn_path(raw: str) -> str:
    """
    `strip_scheme_idn` (v3.6), then `canonical_empty_path`.

    Why: the training rows always carry a path (at least `/`), so a bare address --
    `example.com`, or `https://example.com` once the scheme is stripped -- would be a rare and
    suspicious form to every member. The two spellings are the same address, so the normalizer
    makes them the same string. Identical to `strip_scheme_idn` on every address that already
    has a path.

    Raises
    ------
    TypeError
        If `raw` is not a string (never coerce silently).
    """
    if not isinstance(raw, str):
        raise TypeError(f"strip_scheme_idn_path expects str, got {type(raw).__name__}.")
    return canonical_empty_path(strip_scheme_idn(raw))


#: Serving-bundle normalizer registry. A bundle's manifest declares which
#: transform its models were trained under (the `"normalization"` field);
#: absent -> DEFAULT_NORMALIZATION, so pre-existing bundles (v3.4) load
#: unchanged. Registering a normalizer here is the ONLY sanctioned way a new
#: model version changes preprocessing -- selection is per-bundle, never a
#: global edit, so versions coexist without train/serve skew.
NORMALIZERS: Dict[str, Callable[[str], str]] = {
    "legacy": normalize_url,
    "strip_scheme": strip_scheme,
    "strip_scheme_idn": strip_scheme_idn,
    "strip_scheme_idn_path": strip_scheme_idn_path,
}
DEFAULT_NORMALIZATION = "legacy"
