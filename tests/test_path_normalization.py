"""
tests/test_path_normalization.py

Tests for the canonical empty path (core.url_normalization.strip_scheme_idn_path;
RFC 3986 section 6.2.3):

  * the two spellings of one address -- with and without the trailing `/` -- normalise equal;
  * an address that already has a path is byte-identical to strip_scheme_idn;
  * other schemes are left unchanged;
  * idempotent; the older strip_scheme_idn normalizer is untouched.

Run: pytest tests/test_path_normalization.py
"""

import pytest

from limnex_detector.core.url_normalization import (
    NORMALIZERS,
    canonical_empty_path,
    strip_scheme_idn,
    strip_scheme_idn_path,
)


@pytest.mark.parametrize("raw, expected", [
    ("example.com", "example.com/"),
    ("https://example.com", "example.com/"),
    ("HTTP://WWW.Example.COM", "WWW.Example.COM/"),            # case is signal: untouched
    ("example.com:8080", "example.com:8080/"),
    ("example.com?q=1", "example.com/?q=1"),
    ("example.com#top", "example.com/#top"),
    ("user@example.com", "user@example.com/"),
    ("paypal.com@evil.example", "paypal.com@evil.example/"),
    ("  example.com  ", "example.com/"),
    ("münchen.de", "xn--mnchen-3ya.de/"),
])
def test_an_empty_path_becomes_a_slash(raw, expected):
    assert strip_scheme_idn_path(raw) == expected


@pytest.mark.parametrize("pair", [
    ("example.com", "example.com/"),
    ("https://example.com", "https://example.com/"),
    ("https://münchen.de", "xn--mnchen-3ya.de/"),
    ("a.b.example.co.uk?x=1", "a.b.example.co.uk/?x=1"),
])
def test_both_spellings_of_one_address_are_equal(pair):
    assert strip_scheme_idn_path(pair[0]) == strip_scheme_idn_path(pair[1])


@pytest.mark.parametrize("url", [
    "example.com/",
    "https://example.com/login.php?id=1#x",
    "my-sample-site.pages.dev/",
    "www.example.or.kr/2022/05/08/2229/",
    "a.example/путь?ключ=1",
])
def test_an_address_with_a_path_is_unchanged(url):
    assert strip_scheme_idn_path(url) == strip_scheme_idn(url)


@pytest.mark.parametrize("url", [
    "ftp://example.com", "//example.com", "javascript:alert(1)", "JavaScript:alert(1)", "data:text/html,hi",
    "mailto:a@example.com", "", "   ",
])
def test_other_schemes_and_empty_input_are_left_alone(url):
    assert strip_scheme_idn_path(url) == strip_scheme_idn(url)


@pytest.mark.parametrize("url", ["example.com", "example.com?q", "https://münchen.de#a", "x.y/z", "ftp://h"])
def test_idempotent(url):
    once = strip_scheme_idn_path(url)
    assert strip_scheme_idn_path(once) == once and canonical_empty_path(once) == once


def test_registered_and_the_older_normalizers_untouched():
    assert NORMALIZERS["strip_scheme_idn_path"] is strip_scheme_idn_path
    assert NORMALIZERS["strip_scheme_idn"] is strip_scheme_idn
    assert NORMALIZERS["strip_scheme_idn"]("example.com") == "example.com"      # v3.6/v3.7 behaviour kept


def test_type_error_on_non_str():
    with pytest.raises(TypeError):
        strip_scheme_idn_path(None)
