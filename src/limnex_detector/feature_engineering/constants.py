"""
feature_engineering/constants.py

Shared lookup tables and compiled patterns used by URLExtractor.
Relocated verbatim from the original ml_pipeline.py, plus two new
constants (HEX_ENCODING_PATTERN, UNRESERVED_CHARS) added to support
the has_hex_encoding fix.
"""

import re
from typing import List, Set

SUSPICIOUS_KEYWORDS: List[str] = [
    "login", "signin", "verify", "secure", "account", "update",
    "banking", "paypal", "ebay", "amazon", "apple", "microsoft",
    "confirm", "password", "credential", "wallet", "free", "lucky",
]

SUSPICIOUS_TLDS: List[str] = [
    ".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top",
    ".club", ".online", ".site", ".icu", ".cyou",
]

URL_SHORTENERS: List[str] = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "cutt.ly",
    "short.link", "tiny.cc", "is.gd", "rb.gy", "buff.ly", "rebrand.ly",
    "shorturl.at", "bl.ink", "snip.ly", "clck.ru", "lnkd.in",
]

SUSPICIOUS_EXTENSIONS: List[str] = [
    ".exe", ".scr", ".bat", ".cmd", ".pif", ".vbs",
    ".js",  ".jar", ".zip", ".rar", ".7z", ".iso",
    ".img", ".apk", ".dmg", ".msi", ".ps1", ".hta",
]

POPULAR_DOMAINS: List[str] = [
    "google", "facebook", "amazon", "apple", "microsoft", "paypal",
    "twitter", "instagram", "youtube", "netflix", "linkedin", "github",
    "yahoo", "gmail", "outlook", "dropbox", "spotify", "adobe",
    "bankofamerica", "chase", "wellsfargo", "citibank", "ebay",
    "whatsapp", "tiktok", "reddit", "wikipedia", "wordpress",
]

MULTI_PART_TLDS: Set[str] = {
    "co.uk", "co.jp", "co.in", "co.nz", "co.za", "co.au", "co.kr",
    "com.au", "com.br", "com.ar", "com.mx", "com.sg", "com.hk", "com.tr",
    "org.uk", "net.uk", "net.au", "gov.uk", "gov.au", "ac.uk",
}

LEET_MAP = str.maketrans({
    '0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's',
    '6': 'b', '7': 't', '8': 'b', '9': 'g',
    '@': 'a', '$': 's', '|': 'l',
})

# --- Added for the has_hex_encoding fix ---------------------------------
# Matches any percent-encoded byte, e.g. %6C, %3F, %20
HEX_ENCODING_PATTERN = re.compile(r"%[0-9a-fA-F]{2}")

# RFC 3986 "unreserved" characters -- these NEVER require percent-encoding.
# Finding one of these hex-encoded (e.g. 'l' as %6C) has no legitimate
# purpose other than hiding it from a keyword or visual filter.
UNRESERVED_CHARS: Set[str] = set(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)

# --- Added for the Version 1 candidate feature catalog ------------------

# Single source of truth for "special" (non-standard-URL) characters, shared
# by num_special_chars, path_special_char_count, num_query_special_chars,
# and symbol_ratio. Anything NOT in the RFC-3986 permitted set is "special".
SPECIAL_CHAR_PATTERN = re.compile(r"[^a-zA-Z0-9\-._~:/?#\[\]@!$&'()*+,;=%]")

# Double percent-encoding: an already-encoded '%' (%25) followed by two more
# hex digits, e.g. '%252E' decodes to '%2E' then '.'. A classic way to slip a
# payload past a filter that only decodes once.
DOUBLE_ENCODING_PATTERN = re.compile(r"%25[0-9a-fA-F]{2}", re.IGNORECASE)

# A full URL (or its percent-encoded form) smuggled inside the path/query of
# another URL -- e.g. open-redirect targets: '...?next=https://evil.com'.
EMBEDDED_URL_PATTERN = re.compile(
    r"(?:https?|ftp)(?::|%3a)(?://|%2f%2f)|www\.", re.IGNORECASE
)

# Query-parameter keys commonly used to carry a redirect/forward target.
# Presence of one is a strong open-redirect / target-smuggling signal.
REDIRECT_PARAM_KEYS: Set[str] = {
    "url", "redirect", "redirect_uri", "redirect_url", "redirecturl",
    "next", "return", "returnurl", "return_url", "dest", "destination",
    "continue", "goto", "target", "link", "out", "u", "r",
}

# Non-navigational URL schemes used to deliver payloads rather than fetch a
# page (script execution, inline documents, local file access).
DANGEROUS_SCHEMES: Set[str] = {"javascript", "data", "file", "vbscript"}

# Vowels, for pronounceability / language-likeness ratios.
VOWELS: Set[str] = set("aeiou")
