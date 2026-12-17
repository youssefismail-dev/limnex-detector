"""
tests/test_protocol_free_normalization.py

Phase 0 of the v3.5 protocol-free architecture: the `strip_scheme` normalizer,
the `for_parsing` in-memory parsing aid, and the backward-compatible validator/
domain patches. The central guarantees under test:

1. strip_scheme removes ONLY http/https, is idempotent, and is twin-invariant
   (http-twin and https-twin collapse to the identical string) -> flip = 0 by
   construction, end to end.
2. for_parsing is the IDENTITY on already-schemed URLs -> v3.4's validator and
   domain grouping are byte-identical (the baseline is provably untouched).
3. The validator accepts protocol-free URLs while still rejecting malformed ones.

Run: pytest tests/test_protocol_free_normalization.py
"""

import pytest

from limnex_detector.core.url_normalization import (
    DEFAULT_NORMALIZATION,
    NORMALIZERS,
    SCHEME_PREFIXES,
    for_parsing,
    normalize_url,
    strip_scheme,
)
from limnex_detector.core.domains import registrable_domain
from limnex_detector.validation.url_validator import URLValidator

BODIES = [
    "example.com/login",
    "sub.example.co.uk/a/b?q=1#frag",
    "192.168.0.1:8080/x",
    "user1.github.io/path",
    "xn--l-7sbq6ba.test/login",
    "WWW.MixedCase.COM/Path",
]


# --------------------------------------------------------------------------- #
# strip_scheme                                                                #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("body", BODIES)
def test_strip_scheme_removes_http_and_https(body):
    assert strip_scheme(f"http://{body}") == body
    assert strip_scheme(f"https://{body}") == body


@pytest.mark.parametrize("body", BODIES)
def test_strip_scheme_is_twin_invariant(body):
    # the whole point: the two scheme-twins become byte-identical -> flip == 0
    assert strip_scheme(f"http://{body}") == strip_scheme(f"https://{body}")


def test_strip_scheme_is_case_insensitive_on_prefix_only():
    assert strip_scheme("HTTPS://Example.COM/Path") == "Example.COM/Path"
    assert strip_scheme("HtTp://Example.COM") == "Example.COM"


def test_strip_scheme_leaves_bare_and_other_schemes_untouched():
    assert strip_scheme("example.com/login") == "example.com/login"   # bare
    assert strip_scheme("ftp://host/f") == "ftp://host/f"             # preserved
    assert strip_scheme("javascript:alert(1)") == "javascript:alert(1)"
    assert strip_scheme("data:text/html,x") == "data:text/html,x"
    assert strip_scheme("//cdn.example.com/x") == "//cdn.example.com/x"


def test_strip_scheme_strips_whitespace_and_handles_empty():
    assert strip_scheme("  https://x/y  ") == "x/y"
    assert strip_scheme("   ") == ""
    assert strip_scheme("") == ""


@pytest.mark.parametrize("raw", [f"http://{b}" for b in BODIES] + [f"https://{b}" for b in BODIES] + BODIES)
def test_strip_scheme_is_idempotent(raw):
    once = strip_scheme(raw)
    assert strip_scheme(once) == once


def test_strip_scheme_rejects_non_str():
    with pytest.raises(TypeError):
        strip_scheme(None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# for_parsing  (the v3.4-untouched safeguard)                                 #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("prefix", SCHEME_PREFIXES)
def test_for_parsing_is_identity_on_already_schemed(prefix):
    # This IS the proof that v3.4 is unaffected: for any string that already
    # starts with a known scheme prefix, for_parsing returns it unchanged, so
    # urlparse(for_parsing(u)) == urlparse(u) for every legacy-normalized URL.
    url = f"{prefix}host.example.com/path?q=1"
    assert for_parsing(url) == url


def test_for_parsing_prepends_only_when_schemeless():
    assert for_parsing("example.com/login") == "http://example.com/login"
    assert for_parsing("") == ""
    assert for_parsing("HTTP://x") == "HTTP://x"   # case-insensitive prefix check


def test_for_parsing_rejects_non_str():
    with pytest.raises(TypeError):
        for_parsing(123)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# normalizer registry                                                         #
# --------------------------------------------------------------------------- #

def test_normalizer_registry_wiring():
    assert NORMALIZERS["legacy"] is normalize_url
    assert NORMALIZERS["strip_scheme"] is strip_scheme
    assert DEFAULT_NORMALIZATION == "legacy"


def test_legacy_normalizer_unchanged():
    # v3.4's transform must still add-a-scheme, never strip
    assert normalize_url("example.com") == "http://example.com"
    assert normalize_url("https://x/y") == "https://x/y"


# --------------------------------------------------------------------------- #
# validator: accepts protocol-free, still rejects malformed, v3.4 unchanged    #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("body", BODIES)
def test_validator_accepts_protocol_free(body):
    assert URLValidator.is_valid(body) is True                 # v3.5 stripped
    assert URLValidator.is_valid(f"http://{body}") is True     # v3.4 schemed


def test_validator_still_rejects_malformed():
    assert URLValidator.is_valid("") is False
    assert URLValidator.is_valid("   ") is False
    assert URLValidator.is_valid("/login") is False            # no host
    assert URLValidator.is_valid("hello world") is False       # whitespace host
    assert URLValidator.is_valid(123) is False                 # type: ignore[arg-type]


def test_validator_v34_dword_ip_still_valid():
    # the deliberately-valid case from the module docstring must not regress
    assert URLValidator.is_valid("http://2130706433/login") is True


# --------------------------------------------------------------------------- #
# domain grouping: identical registrable domain, schemed or stripped          #
# --------------------------------------------------------------------------- #

def test_registrable_domain_scheme_agnostic():
    assert registrable_domain("https://login.example.net/x") == "example.net"
    assert registrable_domain("login.example.net/x") == "example.net"      # stripped
    assert registrable_domain("http://user1.github.io/a") == "user1.github.io"
    assert registrable_domain("user1.github.io/a") == "user1.github.io"


# --------------------------------------------------------------------------- #
# end-to-end: extractor yields twin-identical features on stripped input      #
# --------------------------------------------------------------------------- #

def test_extractor_twin_identical_and_is_https_constant():
    from limnex_detector.feature_engineering.url_extractor import URLExtractor
    ext = URLExtractor()
    body = "secure-login.example.com/account/verify?id=42"
    fh = ext.extract(strip_scheme(f"http://{body}")).iloc[0]
    fs = ext.extract(strip_scheme(f"https://{body}")).iloc[0]
    # twins collapse to one string -> every feature identical
    assert fh.equals(fs)
    # is_https is now constant (extractor internally prepends http:// to parse)
    assert int(fh["is_https"]) == 0
