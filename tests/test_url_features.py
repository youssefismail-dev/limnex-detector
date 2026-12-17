"""
tests/test_url_features.py

Tests for the lexical feature set, organised by category (A-J), plus schema,
determinism, and backward-compatibility invariants.

Run with: pytest tests/test_url_features.py
"""

import math

import numpy as np
import pytest

from limnex_detector.feature_engineering.url_extractor import URLExtractor


def _feat(url: str) -> dict:
    return URLExtractor().extract(url).iloc[0].to_dict()


# ====================================================================== #
# Schema / structural invariants                                          #
# ====================================================================== #

def test_extract_columns_match_feature_names_minus_sentinel():
    cols = list(URLExtractor().extract("http://example.com/login").columns)
    names = URLExtractor.feature_names()
    assert names[-1] == "feature_extraction_failed"     # sentinel is last
    assert cols == names[:-1]                            # exact order + names
    assert len(cols) == 87                               # 85 lexical + 2 IDN/homograph (v3.6)
    assert len(names) == 88                              # + sentinel


def test_feature_names_have_no_duplicates():
    names = URLExtractor.feature_names()
    assert len(names) == len(set(names))


def test_all_feature_values_are_finite_numbers():
    for url in [
        "http://example.com/login",
        "https://sub.a-b.co.uk:8443/p/q?x=1&y=2#frag",
        "javascript:alert(1)",
        "http://2130706433/%252e%6c",
    ]:
        for key, value in _feat(url).items():
            assert isinstance(value, (int, float, np.integer, np.floating)), key
            assert math.isfinite(value), key


def test_extract_is_deterministic():
    url = "https://secure-paypal.attacker.test/login?next=https://x.com"
    assert _feat(url) == _feat(url)


# ====================================================================== #
# Backward compatibility -- the original 25 features are unchanged         #
# ====================================================================== #

def test_original_features_preserved():
    f = _feat("https://mail.google.com/inbox")
    assert f["is_https"] == 1
    assert f["num_subdomains"] == 1
    assert f["hostname_length"] == len("mail.google.com")
    # brand in the actual domain -> not a typosquat, not brand-in-subdomain
    assert f["typosquatting_score"] == 0.0
    assert f["has_brand_in_subdomain"] == 0


# ====================================================================== #
# Category A -- URL-global lexical & length                               #
# ====================================================================== #

def test_category_a_counts():
    f = _feat("http://a.com/b/c")
    assert f["num_slashes"] == 4                 # 2 from scheme + /b + /c

    assert _feat("http://a.com/x_y")["num_underscores"] == 1
    assert _feat("http://a.com/?x=1&y=2")["num_equals"] == 2
    assert _feat("http://a.com/?x=1&y=2")["num_ampersands"] == 1
    assert _feat("http://a.com/%20")["num_percent"] == 1
    assert _feat("http://a.com/?a=1?b=2")["num_question_marks"] == 2
    assert _feat("http://u@a.com/@x")["num_at_symbols"] == 2


def test_category_a_letters_and_case():
    f = _feat("http://ab.cd")
    assert f["num_letters"] == 8
    assert f["letter_ratio"] == round(8 / len("http://ab.cd"), 4)

    upper = _feat("http://A.com/PaTh")
    assert upper["num_uppercase_chars"] == 3
    assert upper["has_uppercase"] == 1
    assert _feat("http://a.com/path")["has_uppercase"] == 0


# ====================================================================== #
# Category B -- Host / domain structure                                   #
# ====================================================================== #

def test_category_b_domain_metrics():
    f = _feat("http://mail.google.com")
    assert f["domain_length"] == len("google")
    assert f["num_dots_in_hostname"] == 2

    assert _feat("http://a.co.uk")["tld_length"] == len("co.uk")
    assert _feat("http://a.com")["tld_length"] == len("com")

    assert _feat("http://g00gle.test")["has_digit_in_domain"] == 1
    assert _feat("http://google.com")["has_digit_in_domain"] == 0
    assert _feat("http://g00gle.test")["domain_digit_ratio"] == round(2 / 6, 4)

    assert _feat("http://a-b.test")["domain_hyphen_ratio"] == round(1 / 3, 4)
    assert _feat("http://google.com")["domain_vowel_ratio"] == round(3 / 6, 4)

    combo = _feat("http://secure-paypal-login.test")
    assert combo["domain_token_count"] == 3
    assert combo["longest_domain_token_length"] == 6


@pytest.mark.parametrize("url,expected", [
    ("http://2130706433", 1),        # decimal / dword
    ("http://0x7f000001", 1),        # whole-host hex
    ("http://0x7f.0.0.1", 1),        # dotted hex octets
    ("http://0177.0.0.1", 1),        # dotted octal octets
    ("http://192.168.0.1", 0),       # normal IPv4 -> has_ip_address, not obfuscated
    ("http://example.com", 0),       # ordinary domain
])
def test_category_b_obfuscated_ip(url, expected):
    assert _feat(url)["is_obfuscated_ip"] == expected


def test_obfuscated_ip_does_not_overlap_normal_ip():
    normal = _feat("http://192.168.0.1")
    assert normal["has_ip_address"] == 1
    assert normal["is_obfuscated_ip"] == 0

    dword = _feat("http://2130706433")
    assert dword["has_ip_address"] == 0
    assert dword["is_obfuscated_ip"] == 1


# ====================================================================== #
# Category C -- Subdomain analysis                                        #
# ====================================================================== #

def test_category_c_subdomain_metrics():
    f = _feat("http://a.bb.example.com")
    assert f["subdomain_length"] == len("a.bb")
    assert f["subdomain_entropy"] > 0
    assert f["avg_subdomain_length"] == round((1 + 2) / 2, 4)
    assert f["max_subdomain_length"] == 2

    assert _feat("http://www.example.com")["has_www_prefix"] == 1
    assert _feat("http://example.com")["has_www_prefix"] == 0
    assert _feat("http://a-b.example.com")["num_hyphens_in_subdomain"] == 1
    # no subdomain -> zeroed
    assert _feat("http://example.com")["max_subdomain_length"] == 0


# ====================================================================== #
# Category D -- Path analysis                                             #
# ====================================================================== #

def test_category_d_path_metrics():
    f = _feat("http://a.com/abc/de")
    assert f["path_length"] == len("/abc/de")
    assert f["max_path_segment_length"] == 3

    assert _feat("http://a.com/a//b")["has_double_slash_in_path"] == 1
    assert _feat("http://a.com/a/b")["has_double_slash_in_path"] == 0
    assert _feat("http://a.com/login")["has_suspicious_keyword_in_path"] == 1
    assert _feat("http://a.com/home")["has_suspicious_keyword_in_path"] == 0
    assert _feat("http://a.com/123ab")["path_digit_ratio"] == round(3 / 6, 4)
    assert _feat("http://a.com/pa^th")["path_special_char_count"] == 1


# ====================================================================== #
# Category E -- Query / fragment analysis                                 #
# ====================================================================== #

def test_category_e_query_metrics():
    assert _feat("http://a.com/?ab=cd")["query_length"] == len("ab=cd")

    assert _feat("http://a.com/?next=https://attacker.test")["has_redirect_param"] == 1
    assert _feat("http://a.com/?q=1")["has_redirect_param"] == 0

    assert _feat("http://a.com/?next=https://attacker.test")["has_embedded_url"] == 1
    assert _feat("http://a.com/redirect/http%3a%2f%2fattacker.test")["has_embedded_url"] == 1
    assert _feat("http://a.com/?q=1")["has_embedded_url"] == 0

    assert _feat("http://a.com/#section")["has_fragment"] == 1
    assert _feat("http://a.com/")["has_fragment"] == 0
    assert _feat("http://a.com/#abc")["fragment_length"] == 3

    assert _feat("http://a.com/?a=1&b=12345")["max_query_value_length"] == 5
    assert _feat("http://a.com/?a=1&bb=22")["avg_query_param_length"] == round((3 + 5) / 2, 4)


# ====================================================================== #
# Category F -- Character composition & statistical                       #
# ====================================================================== #

def test_category_f_statistical():
    f = _feat("http://a.com/12345x99")
    assert f["max_consecutive_digits"] == 5
    assert f["path_entropy"] > 0

    assert _feat("http://aaa")["alphabet_size"] == len(set("http://aaa"))
    assert _feat("http://abcdef.test")["longest_letter_run"] == 6

    ratio = _feat("https://example.com/path")
    assert 0.0 <= ratio["ratio_unique_chars"] <= 1.0
    assert 0.0 <= ratio["symbol_ratio"] <= 1.0
    assert 0.0 <= ratio["vowel_ratio"] <= 1.0


# ====================================================================== #
# Category G -- Encoding & obfuscation                                    #
# ====================================================================== #

def test_category_g_encoding():
    assert _feat("http://a.com/%20%21")["num_percent_encodings"] == 2
    assert _feat("http://a.com/%252E")["has_double_encoding"] == 1
    assert _feat("http://a.com/%2E")["has_double_encoding"] == 0
    assert _feat("http://exämple.com")["non_ascii_char_count"] >= 1

    enc = _feat("http://a.com/%20")
    assert 0.0 <= enc["percent_encoding_ratio"] <= 1.0


def test_category_g_dangerous_schemes():
    js = _feat("javascript:alert(1)")
    assert js["has_dangerous_scheme"] == 1
    assert js["has_javascript_scheme"] == 1
    assert js["has_data_uri_scheme"] == 0

    data = _feat("data:text/html,<h1>x</h1>")
    assert data["has_dangerous_scheme"] == 1
    assert data["has_data_uri_scheme"] == 1

    normal = _feat("http://a.com/page")
    assert normal["has_dangerous_scheme"] == 0
    assert normal["has_javascript_scheme"] == 0
    assert normal["has_data_uri_scheme"] == 0


# ====================================================================== #
# Category H -- Brand impersonation & typosquatting                       #
# ====================================================================== #

def test_category_h_brand():
    assert _feat("http://attacker.test/paypal/login")["has_brand_in_path"] == 1
    assert _feat("http://paypal.com/paypal")["has_brand_in_path"] == 0

    assert _feat("http://paypal-secure.test")["has_combosquatting"] == 1
    assert _feat("http://paypal.com")["has_combosquatting"] == 0
    assert _feat("http://google.com")["has_combosquatting"] == 0

    assert _feat("http://google.com")["brand_edit_distance"] == 0
    assert _feat("http://gooogle.test")["brand_edit_distance"] == 1

    assert _feat("http://attacker.test/?ref=paypal")["has_brand_in_query"] == 1
    assert _feat("http://attacker.test/?ref=x")["has_brand_in_query"] == 0


# ====================================================================== #
# Category I -- Scheme & transport                                        #
# ====================================================================== #

@pytest.mark.parametrize("url,expected", [
    ("https://a.com:80/", 1),
    ("http://a.com:443/", 1),
    ("https://a.com:443/", 0),
    ("http://a.com:80/", 0),
    ("http://a.com", 0),
])
def test_category_i_port_scheme_mismatch(url, expected):
    assert _feat(url)["port_scheme_mismatch"] == expected
