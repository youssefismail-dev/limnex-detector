"""
tests/test_scheme_resolver.py

SchemeResolver (serving/scheme_resolver.py): the product-layer scheme-intent
resolver that sits ABOVE the shared normalizer.

Locks the decision table that makes the product usable for real users
(who type `google.com`, not `https://google.com`) while preserving the
frozen models and the shared normalization untouched, and while rejecting
dangerous/unsupported schemes.

Run with: pytest tests/test_scheme_resolver.py
"""

import pytest

from limnex_detector.serving.scheme_resolver import (
    SchemeResolution,
    SchemeResolver,
)


@pytest.fixture()
def resolver():
    return SchemeResolver()


# --------------------------------------------------------------------------- #
# Explicit schemes are honored EXACTLY as entered (case + form preserved)      #
# --------------------------------------------------------------------------- #

def test_explicit_https_is_honored(resolver):
    r = resolver.resolve("https://a.test/x")
    assert r.resolution is SchemeResolution.EXPLICIT_HTTPS
    assert r.url == "https://a.test/x"
    assert r.accepted and not r.https_assumed

def test_explicit_http_is_honored_and_not_upgraded(resolver):
    # The whole point: an EXPLICIT http:// is respected, never silently
    # rewritten to https (that would discard the user's assertion).
    r = resolver.resolve("http://a.test/login")
    assert r.resolution is SchemeResolution.EXPLICIT_HTTP
    assert r.url == "http://a.test/login"
    assert r.accepted and not r.https_assumed

def test_explicit_scheme_case_and_path_preserved(resolver):
    # Anti-skew: case/percent-encoding are SIGNAL; the resolver must not
    # canonicalize the URL body, only decide the scheme.
    raw = "HtTpS://EvIl.test/%6C%6F%67%69%6E?Q=1#frag"
    r = resolver.resolve(raw)
    assert r.resolution is SchemeResolution.EXPLICIT_HTTPS
    assert r.url == raw

def test_surrounding_whitespace_stripped_for_explicit(resolver):
    assert resolver.resolve("  https://a.test  ").url == "https://a.test"


# --------------------------------------------------------------------------- #
# Scheme-less input -> HTTPS assumed (the usability fix)                        #
# --------------------------------------------------------------------------- #

def test_bare_domain_assumes_https(resolver):
    r = resolver.resolve("google.com")
    assert r.resolution is SchemeResolution.ASSUMED_HTTPS
    assert r.url == "https://google.com"
    assert r.accepted and r.https_assumed
    assert "HTTPS assumed" in r.detail

def test_bare_domain_with_path_assumes_https(resolver):
    assert resolver.resolve("sub.domain.test/path?q=1").url \
        == "https://sub.domain.test/path?q=1"

def test_host_port_is_not_mistaken_for_a_scheme(resolver):
    # `google.com:8080` — the ':' precedes digits (a port), and the token
    # has a dot, so it is a bare host:port, NOT a scheme.
    r = resolver.resolve("google.com:8080/a")
    assert r.resolution is SchemeResolution.ASSUMED_HTTPS
    assert r.url == "https://google.com:8080/a"

def test_localhost_port_is_not_mistaken_for_a_scheme(resolver):
    # `localhost:3000` — no dot, but ':' precedes a digit -> port, not scheme.
    r = resolver.resolve("localhost:3000")
    assert r.resolution is SchemeResolution.ASSUMED_HTTPS
    assert r.url == "https://localhost:3000"

def test_protocol_relative_assumes_https(resolver):
    r = resolver.resolve("//cdn.test/lib.js")
    assert r.resolution is SchemeResolution.ASSUMED_HTTPS
    assert r.url == "https://cdn.test/lib.js"
    assert r.https_assumed

def test_ip_literal_assumes_https(resolver):
    assert resolver.resolve("2130706433/login").url \
        == "https://2130706433/login"


# --------------------------------------------------------------------------- #
# Dangerous schemes are REJECTED (security allow-list)                          #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("raw", [
    "javascript:alert(1)",
    "JavaScript:alert(1)",
    "data:text/html;base64,PHNjcmlwdD4=",
    "vbscript:msgbox",
    "file:///etc/passwd",
    "blob:https://a.test/uuid",
    "about:blank",
    "  javascript:alert(1)  ",
])
def test_dangerous_schemes_are_rejected(resolver, raw):
    r = resolver.resolve(raw)
    assert r.resolution is SchemeResolution.REJECTED_DANGEROUS
    assert not r.accepted
    assert r.url == ""
    assert "dangerous" in r.detail.lower()


# --------------------------------------------------------------------------- #
# Other explicit non-web schemes are REJECTED as unsupported                    #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("raw,scheme", [
    ("ftp://files.test/a", "ftp"),
    ("mailto:a@b.test", "mailto"),
    ("tel:+15551234", "tel"),
    ("ws://a.test/socket", "ws"),
    ("ssh://host.test", "ssh"),
])
def test_unsupported_schemes_are_rejected(resolver, raw, scheme):
    r = resolver.resolve(raw)
    assert r.resolution is SchemeResolution.REJECTED_UNSUPPORTED
    assert not r.accepted
    assert r.scheme == scheme
    assert "only http/https" in r.detail


# --------------------------------------------------------------------------- #
# Empty / non-string                                                           #
# --------------------------------------------------------------------------- #

def test_empty_is_passthrough_for_validator(resolver):
    # Emptiness is the URLValidator's job, not the resolver's (SRP): the
    # resolver accepts it so the downstream validator produces the INVALID.
    r = resolver.resolve("   ")
    assert r.resolution is SchemeResolution.EMPTY
    assert r.accepted and r.url == "" and not r.https_assumed

def test_non_string_raises(resolver):
    with pytest.raises(TypeError):
        resolver.resolve(None)   # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Purity + immutability                                                        #
# --------------------------------------------------------------------------- #

def test_resolution_is_immutable(resolver):
    r = resolver.resolve("google.com")
    with pytest.raises(Exception):
        r.url = "changed"        # frozen dataclass

def test_resolve_is_pure(resolver):
    # Same input -> identical decision, no hidden state.
    a = resolver.resolve("google.com")
    b = resolver.resolve("google.com")
    assert a == b

def test_custom_dangerous_set_is_injectable():
    # DI: a deployment can extend the block-list without editing call sites.
    r = SchemeResolver(dangerous_schemes=frozenset({"ftp"})).resolve("ftp://x.test")
    assert r.resolution is SchemeResolution.REJECTED_DANGEROUS
