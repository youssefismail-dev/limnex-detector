"""
tests/test_url_validator.py

Tests for the shared structural URL validator (validation/url_validator.py).
Run with: pytest tests/test_url_validator.py
"""

import pytest

from limnex_detector.validation.url_validator import URLValidator


@pytest.mark.parametrize("url", [
    "http://google.com",
    "https://sub.example.co.uk:8443/path?q=1#frag",
    "ftp://files.example.com/pub",
    "HTTP://GOOGLE.COM",                 # scheme/host case-insensitive
    "http://café.example",                   # unicode hostname
    "http://[::1]:8080/path",            # well-formed IPv6 literal
    "http://192.168.0.1/login",          # dotted-decimal IP host
    "http://2130706433/login",           # dword IP: must stay valid
    "http://0x7f000001/",                # hex IP: must stay valid
    # Scheme-less inputs are now valid (v3.5 protocol-free pipeline feeds the
    # validator stripped URLs). v3.4 is unaffected: normalize_url() adds a
    # scheme before validation, so a bare host never reaches here at runtime.
    "google.com",                        # bare host
    "sub.example.co.uk/path?q=1",        # bare host + path
    "192.168.0.1/login",                 # bare IP host
])
def test_valid_urls(url):
    assert URLValidator.is_valid(url) is True


@pytest.mark.parametrize("url", [
    "",                                  # empty
    "   ",                               # whitespace only
    None,                                # not a string
    123,                                 # not a string
    "http://",                           # scheme but no host
    "/login",                            # path only, no host (v3.5: still invalid)
    "http://[::1/broken",                # unterminated IPv6 literal
    "http://a.com:notaport/",            # non-numeric port
    "http://hello world.com/",           # whitespace inside hostname
])
def test_invalid_urls(url):
    assert URLValidator.is_valid(url) is False


def test_does_not_judge_suspiciousness():
    """Suspicious-but-well-formed URLs are the extractor's job, not ours."""
    assert URLValidator.is_valid("http://paypal-secure.attacker.test/login.exe") is True
