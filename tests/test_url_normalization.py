"""
tests/test_url_normalization.py

The shared URL normalization (core/url_normalization.py): the model must
see links written exactly the way it saw them when it was built. Locks the
transform itself.

Run with: pytest tests/test_url_normalization.py
"""

import pytest

from limnex_detector.core.url_normalization import normalize_url


# --------------------------------------------------------------------------- #
# The transform (strip + case-insensitive scheme default)                     #
# --------------------------------------------------------------------------- #

def test_strips_surrounding_whitespace():
    assert normalize_url("  http://a.test/x  ") == "http://a.test/x"

def test_defaults_missing_scheme():
    assert normalize_url("google.com") == "http://google.com"

def test_existing_schemes_untouched():
    for url in ("http://a.test", "https://a.test", "ftp://a.test", "//a.test"):
        assert normalize_url(url) == url

def test_scheme_check_is_case_insensitive():
    # 'HTTPS://X' already has a scheme, so nothing is prepended.
    assert normalize_url("HTTPS://A.test/Path") == "HTTPS://A.test/Path"

def test_nothing_else_is_normalized():
    # Case, percent-encoding, fragments, weird paths are SIGNAL — untouched.
    url = "http://EvIl.test/%6C%6F%67%69%6E/../a//b?Q=1#frag"
    assert normalize_url(url) == url

def test_idempotent():
    once = normalize_url("  site.test/a ")
    assert normalize_url(once) == once

def test_empty_normalizes_to_empty_and_rejection_is_validators_job():
    assert normalize_url("   ") == ""

def test_non_string_raises():
    with pytest.raises(TypeError):
        normalize_url(None)

def test_custom_default_scheme():
    assert normalize_url("a.test", default_scheme="https") == "https://a.test"

