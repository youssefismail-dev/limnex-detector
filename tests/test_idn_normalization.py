"""
tests/test_idn_normalization.py

Foundation tests for the v3.6 IDN-canonical normalizer
(core.url_normalization.strip_scheme_idn). Proves the properties the design
froze BEFORE any model touches it:

  * ASCII NO-OP        -- byte-identical to strip_scheme on any ASCII-host URL
                          (no lowercasing; "case is signal"; features unchanged).
  * Unicode<->punycode -- the two spellings of one domain canonicalize equal.
  * host-only          -- non-ASCII in path/query/fragment is left intact.
  * idempotency        -- f(f(u)) == f(u) (an explicit property, not a hope).
  * fail-safe          -- an un-encodable host never raises; the URL survives.
  * standards          -- UTS #46 mapping (soft-hyphen deletion) matches browsers.

Run: pytest tests/test_idn_normalization.py
"""

import pytest

from limnex_detector.core.url_normalization import (
    NORMALIZERS,
    strip_scheme,
    strip_scheme_idn,
)


# --------------------------------------------------------------------------- #
# ASCII NO-OP: plain ASCII input is never changed                            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("url", [
    "http://paypal.com/login",
    "https://Login.PayPal.COM/Verify",        # mixed case host preserved (not lowercased)
    "paypal.com",
    "paypal.com/login",                        # scheme-less (v3.5 style)
    "http://192.168.0.1:8080/x",               # IPv4 + port
    "http://[2001:db8::1]:443/path",           # IPv6 literal
    "ftp://host.example/f",                    # non-http scheme survives
    "//cdn.example.com/a.js",                  # scheme-relative
    "http://user:pass@host.example.com/p?q=1#f",
    "HTTP://UPPER.EXAMPLE.COM/PATH",
])
def test_ascii_host_is_byte_identical_to_strip_scheme(url):
    assert strip_scheme_idn(url) == strip_scheme(url)


# --------------------------------------------------------------------------- #
# Unicode <-> punycode canonicalization                                       #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("unicode_url, expected", [
    ("http://münchen.de/", "xn--mnchen-3ya.de/"),
    ("münchen.de", "xn--mnchen-3ya.de"),
    ("http://例え.jp/path", "xn--r8jz45g.jp/path"),
    ("http://xn--mnchen-3ya.de/", "xn--mnchen-3ya.de/"),   # already punycode -> unchanged
])
def test_unicode_host_canonicalizes_to_punycode(unicode_url, expected):
    assert strip_scheme_idn(unicode_url) == expected


def test_unicode_and_punycode_spellings_are_equivalent():
    # the core correctness property: two spellings of ONE domain collapse to one
    assert strip_scheme_idn("http://münchen.de/x") == strip_scheme_idn("http://xn--mnchen-3ya.de/x")


# --------------------------------------------------------------------------- #
# host-only: non-ASCII in the path must be preserved (it is signal)           #
# --------------------------------------------------------------------------- #

def test_nonascii_in_path_is_preserved_and_host_untouched():
    # ASCII host + non-ASCII path -> whole URL returned unchanged (no round-trip mangling)
    u = "http://example.com/café"
    assert strip_scheme_idn(u) == strip_scheme(u) == "example.com/café"


def test_nonascii_host_canonicalized_while_nonascii_path_kept():
    out = strip_scheme_idn("http://münchen.de/café")
    assert out == "xn--mnchen-3ya.de/café"


# --------------------------------------------------------------------------- #
# idempotency (explicit property)                                             #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("url", [
    "http://münchen.de/café",
    "http://例え.jp/path",
    "paypal.com/login",
    "http://example.com/café",
    "http://xn--mnchen-3ya.de/",
    "ér.example",
])
def test_idempotent(url):
    once = strip_scheme_idn(url)
    assert strip_scheme_idn(once) == once


# --------------------------------------------------------------------------- #
# regression pins                                                             #
# --------------------------------------------------------------------------- #

def test_soft_hyphen_and_idn_regressions():
    # soft hyphen (U+00AD) in a host is deleted by UTS #46 -> stays ASCII (no xn--)
    assert strip_scheme_idn("example­shop.test") == "exampleshop.test"
    # genuine IDN -> punycode
    assert strip_scheme_idn("ér.example").startswith("xn--")


# --------------------------------------------------------------------------- #
# fail-safe + contract                                                        #
# --------------------------------------------------------------------------- #

def test_failsafe_never_raises_on_weird_hosts():
    # doubly-encoded / illegal IDN content must not raise; URL survives somehow
    for u in ["http://xn--.example/", "http://​​.tld/", "http://--.example/"]:
        assert isinstance(strip_scheme_idn(u), str)


def test_empty_and_whitespace():
    assert strip_scheme_idn("") == ""
    assert strip_scheme_idn("   ") == ""


def test_type_error_on_non_str():
    with pytest.raises(TypeError):
        strip_scheme_idn(None)  # type: ignore[arg-type]


def test_registered_in_normalizers():
    assert NORMALIZERS["strip_scheme_idn"] is strip_scheme_idn
