"""
tests/test_domains.py

Tests for the PSL registrable-domain helper (core/domains.py):
sibling subdomains must collapse to one registrable domain, hosting-platform
users (PSL private suffixes) must stay separate, and hosts the PSL cannot
decompose must fall back to the full hostname.

Run with: pytest tests/test_domains.py
"""

from limnex_detector.core.domains import TLDEXTRACT_VERSION, registrable_domain


def test_sibling_subdomains_collapse_to_one_registrable_domain():
    # sibling hosts of one site share one registrable domain
    assert registrable_domain("https://www.example.net/a") == "example.net"
    assert registrable_domain("http://login.example.net/b") == "example.net"
    assert registrable_domain("http://example.net/c") == "example.net"


def test_platform_users_are_separate_registrable_domains():
    # PSL private suffixes: different registrants on a shared platform must
    # remain separable (the naive eTLD+1 heuristic over-grouped these)
    assert registrable_domain("http://user1.github.io/x") == "user1.github.io"
    assert registrable_domain("http://user2.github.io/x") == "user2.github.io"
    assert registrable_domain("https://p1.firebaseapp.com/") == "p1.firebaseapp.com"
    assert registrable_domain("https://abc.web.app/login") == "abc.web.app"


def test_deep_subdomains_on_platforms_group_with_their_user():
    assert registrable_domain("http://a.b.user1.github.io/x") == "user1.github.io"


def test_multi_part_public_tlds():
    assert registrable_domain("http://sub.invented-shop.co.uk/x") == "invented-shop.co.uk"
    assert registrable_domain("https://invented-shop.co.uk/") == "invented-shop.co.uk"


def test_undecomposable_hosts_fall_back_to_hostname():
    assert registrable_domain("http://192.168.0.1:8080/x") == "192.168.0.1"
    assert registrable_domain("http://localhost/admin") == "localhost"


def test_case_and_port_are_normalised():
    assert registrable_domain("HTTP://WWW.EXAMPLE.NET:8443/A") == "example.net"


def test_unparseable_urls_return_empty():
    assert registrable_domain("") == ""
    assert registrable_domain("http://") == ""


def test_deterministic_and_version_recorded():
    url = "https://login.paypal-secure.test/verify"
    assert registrable_domain(url) == registrable_domain(url)
    assert isinstance(TLDEXTRACT_VERSION, str) and TLDEXTRACT_VERSION
