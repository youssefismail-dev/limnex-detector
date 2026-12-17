"""The platform fix's feature reading: SiteSplitURLExtractor."""

import pytest

from limnex_detector.feature_engineering.site_split_extractor import FEATURE_EXTRACTOR_NAME, SiteSplitURLExtractor
from limnex_detector.feature_engineering.url_extractor import URLExtractor

#: The 63 tabular features the v3.9.4 tree members read (the bundle's `tabular_columns`).
FEATS_63 = [
    'url_length', 'num_dots', 'num_hyphens', 'num_special_chars', 'num_subdomains', 'has_at_symbol',
    'has_ip_address', 'has_suspicious_keyword', 'suspicious_tld', 'has_port', 'path_depth', 'entropy',
    'typosquatting_score', 'digit_ratio', 'domain_entropy', 'max_consecutive_consonants',
    'has_brand_in_subdomain', 'has_punycode', 'hostname_length', 'has_hex_encoding', 'is_url_shortener',
    'has_suspicious_extension', 'num_slashes', 'num_underscores', 'num_equals', 'num_ampersands', 'num_percent',
    'num_at_symbols', 'letter_ratio', 'num_uppercase_chars', 'domain_length', 'tld_length', 'is_obfuscated_ip',
    'domain_vowel_ratio', 'domain_token_count', 'longest_domain_token_length', 'domain_digit_ratio',
    'subdomain_entropy', 'has_www_prefix', 'num_hyphens_in_subdomain', 'avg_subdomain_length', 'path_length',
    'max_path_segment_length', 'has_double_slash_in_path', 'has_suspicious_keyword_in_path', 'path_digit_ratio',
    'path_special_char_count', 'query_length', 'has_redirect_param', 'has_embedded_url', 'fragment_length',
    'num_query_special_chars', 'path_entropy', 'ratio_unique_chars', 'vowel_ratio', 'longest_letter_run',
    'has_double_encoding', 'non_ascii_char_count', 'has_brand_in_path', 'has_combosquatting',
    'has_brand_in_query', 'mixed_confusable_script', 'skeleton_collides_with_brand',
]

#: The registration's list: the only tree features that may change, and only on a host with a private suffix.
MAY_CHANGE = {
    "num_subdomains", "domain_length", "domain_vowel_ratio", "domain_token_count", "longest_domain_token_length",
    "domain_digit_ratio", "typosquatting_score", "has_combosquatting", "has_brand_in_subdomain", "has_brand_in_path",
    "has_brand_in_query", "subdomain_entropy", "num_hyphens_in_subdomain", "avg_subdomain_length",
}

NOT_ON_A_PLATFORM = [
    "www.example.com/", "mail.google.com/inbox", "example.co.uk/a/b?c=1", "paypal-login.test/", "1.2.3.4/x",
    "xn--l-7sbq6ba.test/", "localhost/", "a.b.c.d.example.org/", "pages.dev/", "github.io/", "", "/just/a/path",
    "https://user:pw@login.example.net:8080/x#y", "dev/", "foo.dev/",
]

ON_A_PLATFORM = [
    "my-portfolio.pages.dev/", "3f2a1c.my-portfolio.pages.dev/", "paypal-login.pages.dev/",
    "x.github.io/paypal/login?brand=google", "foo.blogspot.com/2024/01/post.html", "bafy.ipfs.dweb.link/",
    "paypal.secure.my-app.vercel.app/", "user.wixsite.com/site", "a-b-c.netlify.app/", "ABC.WORKERS.DEV/",
    "www.shop2024.webflow.io/", "app99.duckdns.org/login",
]


def _row(extractor, url):
    return extractor.extract(url).iloc[0]


def test_the_name_recorded_in_a_bundle():
    assert FEATURE_EXTRACTOR_NAME == "site_split"


@pytest.mark.parametrize("url", NOT_ON_A_PLATFORM)
def test_a_host_without_a_private_suffix_is_read_exactly_as_before(url):
    a, b = _row(URLExtractor(), url), _row(SiteSplitURLExtractor(), url)
    assert list(a.index) == list(b.index)
    for col in a.index:                                   # every one of the 85 features, not only the 63
        assert a[col] == b[col] or (a[col] != a[col] and b[col] != b[col]), (url, col)


@pytest.mark.parametrize("url", ON_A_PLATFORM)
def test_on_a_platform_only_the_listed_features_can_change(url):
    a, b = _row(URLExtractor(), url), _row(SiteSplitURLExtractor(), url)
    changed = {c for c in FEATS_63 if a[c] != b[c]}
    assert changed <= MAY_CHANGE, (url, changed - MAY_CHANGE)
    assert changed, url                                   # every one of these examples is read differently


@pytest.mark.parametrize("url,root,sub,n_sub", [
    ("my-portfolio.pages.dev/", "my-portfolio", "", 0),
    ("3f2a1c.my-portfolio.pages.dev/", "my-portfolio", "3f2a1c", 1),
    ("a.b.my-app.vercel.app/x", "my-app", "a.b", 2),
    ("foo.blogspot.com/", "foo", "", 0),                  # a two-label private suffix
    ("bafy.ipfs.dweb.link/", "bafy", "", 0),              # a three-label private suffix
    ("pages.pages.dev/", "pages", "", 0),                 # the site's name equals the platform's
    ("ABC.WORKERS.DEV/", "abc", "", 0),
])
def test_the_split(url, root, sub, n_sub):
    ex = SiteSplitURLExtractor()
    row = _row(ex, url)
    assert (ex._root_domain, ex._subdomain) == (root, sub)
    assert row["num_subdomains"] == n_sub
    assert row["domain_length"] == len(root)


def test_a_platform_site_reads_like_the_same_name_on_its_own_domain():
    ex = SiteSplitURLExtractor()
    for name in ("my-portfolio", "paypal-login", "shop2024"):
        plat, own = _row(ex, f"{name}.pages.dev/"), _row(ex, f"{name}.com/")
        for col in MAY_CHANGE:
            assert plat[col] == own[col], (name, col)


def test_no_state_carries_from_one_url_to_the_next():
    ex = SiteSplitURLExtractor()
    _row(ex, "3f2a1c.my-portfolio.pages.dev/")
    after = _row(ex, "mail.google.com/")
    fresh = _row(URLExtractor(), "mail.google.com/")
    assert all(after[c] == fresh[c] for c in FEATS_63)
    assert ex._site_suffix == ""


def test_the_brand_features_follow_the_site_name():
    ex = SiteSplitURLExtractor()
    row = _row(ex, "paypal-login.pages.dev/")
    assert (row["has_combosquatting"], row["has_brand_in_subdomain"]) == (1, 0)    # like paypal-login.test
    row = _row(ex, "x.github.io/paypal/login")
    assert row["has_brand_in_path"] == 1             # the domain is "x", not the brand "github"
