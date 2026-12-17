"""
tests/test_url_extractor.py

Regression tests for the three bugs fixed during the feature_engineering
migration. Run with: pytest tests/test_url_extractor.py
"""

from limnex_detector.feature_engineering.url_extractor import URLExtractor


def _feat(url: str) -> dict:
    return URLExtractor().extract(url).iloc[0].to_dict()


def test_extract_does_not_raise():
    # Regression: extract() used to raise AttributeError on every call
    # because _has_hex_encoding was referenced but never defined.
    # extract() now emits the full candidate set (85 features); the
    # feature_extraction_failed sentinel is appended by the pipeline, not here.
    features = _feat("http://example.com/login")
    assert len(features) == 87   # 85 lexical + 2 IDN/homograph (v3.6)


def test_suspicious_tld_ignores_port():
    # Regression: suspicious_tld used to check netloc (host:port), so a
    # non-standard port let a suspicious TLD evade detection.
    assert _feat("http://invented-site.tk/login")["suspicious_tld"] == 1
    assert _feat("http://invented-site.tk:8080/login")["suspicious_tld"] == 1


def test_at_symbol_ignores_query_string_emails():
    # Regression: has_at_symbol used to scan the whole URL, flagging any
    # legitimate URL with an email address in a query parameter.
    legit = _feat("http://legit-shop.test/unsubscribe?email=user@example.com")
    assert legit["has_at_symbol"] == 0

    attack = _feat("http://trusted.test@attacker.test/login")
    assert attack["has_at_symbol"] == 1


def test_has_hex_encoding_flags_encoded_keywords_not_normal_encoding():
    encoded_login = _feat("http://attacker.test/%6C%6F%67%69%6E")
    assert encoded_login["has_hex_encoding"] == 1

    normal_space = _feat("http://example.com/search?q=hello%20world")
    assert normal_space["has_hex_encoding"] == 0
