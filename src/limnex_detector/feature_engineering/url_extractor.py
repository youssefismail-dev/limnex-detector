"""
feature_engineering/url_extractor.py

Converts a raw URL string into a fixed-length numeric feature vector for
the phishing classifier.

History
-------
Originally relocated from the monolithic ml_pipeline.py with three bug
fixes (see the git history / the FIX notes on the individual methods).

Version 1 candidate freeze: expanded from the
original 25 features to 85, organised by category (A-J). The original 25
are preserved verbatim in name, order, and semantics; the 60 new features
are appended after them. `feature_names()` remains the single ordered
schema source, with the `feature_extraction_failed` sentinel (added by the
training pipeline, not by extract()) always last -> 86 schema columns.

Guardrails every feature obeys: pure function of the URL string, no
dataset-derived state, no randomness, no network. Brand/keyword features
depend only on the static curated constants.
"""

import math
import ipaddress
import urllib.parse
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List

import pandas as pd

from .constants import (
    SUSPICIOUS_KEYWORDS,
    SUSPICIOUS_TLDS,
    URL_SHORTENERS,
    SUSPICIOUS_EXTENSIONS,
    POPULAR_DOMAINS,
    MULTI_PART_TLDS,
    LEET_MAP,
    HEX_ENCODING_PATTERN,
    UNRESERVED_CHARS,
    SPECIAL_CHAR_PATTERN,
    DOUBLE_ENCODING_PATTERN,
    EMBEDDED_URL_PATTERN,
    REDIRECT_PARAM_KEYS,
    DANGEROUS_SCHEMES,
    VOWELS,
)
from .homographs import (
    is_mixed_confusable_script,
    skeleton_collides_with_brand,
    load_brand_labels,
)

_CONSONANTS = set("bcdfghjklmnpqrstvwxyz")


@dataclass
class URLExtractor:
    """
    Extracts 85 numerical features from a raw URL string (plus a
    `feature_extraction_failed` sentinel added by the training pipeline
    for rows where extraction raises -- 86 columns total, matching
    `feature_names()`).

    Each feature is deliberately chosen to reflect a known, independent
    offline security signal.
    """

    _parsed:       urllib.parse.ParseResult = field(init=False, repr=False)
    _hostname:     str  = field(init=False, repr=False, default="")
    _root_domain:  str  = field(init=False, repr=False, default="")
    _dom_parts:    list = field(init=False, repr=False, default_factory=list)
    _subdomain:    str  = field(init=False, repr=False, default="")
    _path:         str  = field(init=False, repr=False, default="")
    _query:        str  = field(init=False, repr=False, default="")
    _fragment:     str  = field(init=False, repr=False, default="")
    _input_scheme: str  = field(init=False, repr=False, default="")

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def extract(self, url: str) -> pd.DataFrame:
        """
        Entry point. Returns a single-row DataFrame whose columns
        correspond to the 85 extracted features (schema order matches
        `feature_names()` minus the trailing sentinel).

        Parameters
        ----------
        url : str  -- The raw URL to analyse.

        Returns
        -------
        pd.DataFrame -- Shape (1, 85), all values numeric.
        """
        # Capture the caller's original scheme *before* we normalise, so
        # dangerous-scheme detection isn't masked by the http:// prepend below.
        self._input_scheme = urllib.parse.urlparse(url).scheme.lower()

        if not url.startswith(("http://", "https://", "ftp://", "//")):
            url = "http://" + url

        self._parsed      = urllib.parse.urlparse(url)
        self._hostname    = (self._parsed.hostname or "").lower()
        self._root_domain = self._extract_root_domain()
        self._dom_parts   = self._hostname.split(".")
        self._subdomain   = self._extract_subdomain()
        self._path        = self._parsed.path or ""
        self._query       = self._parsed.query or ""
        self._fragment    = self._parsed.fragment or ""

        features = {
            # --- Existing 25 (order and semantics preserved) ------------
            "url_length":               self._url_length(url),
            "num_dots":                 self._num_dots(url),
            "num_hyphens":              self._num_hyphens_in_domain(),
            "num_digits":               self._num_digits(url),
            "num_special_chars":        self._num_special_chars(url),
            "num_subdomains":           self._num_subdomains(),
            "has_at_symbol":            self._has_at_symbol(),
            "has_ip_address":           self._has_ip_address(),
            "is_https":                 self._is_https(),
            "has_suspicious_keyword":   self._has_suspicious_keyword(url),
            "suspicious_tld":           self._suspicious_tld(),
            "has_port":                 self._has_port(),
            "path_depth":               self._path_depth(),
            "num_query_params":         self._num_query_params(),
            "entropy":                  self._shannon_entropy(url),
            "typosquatting_score":      self._typosquatting_score(),
            "digit_ratio":              self._digit_ratio(url),
            "domain_entropy":           self._domain_entropy(),
            "max_consecutive_consonants": self._max_consecutive_consonants(url),
            "has_brand_in_subdomain":   self._has_brand_in_subdomain(),
            "has_punycode":             self._has_punycode(),
            "hostname_length":          self._hostname_length(),
            "has_hex_encoding":         self._has_hex_encoding(url),
            "is_url_shortener":         self._is_url_shortener(),
            "has_suspicious_extension": self._has_suspicious_extension(),

            # --- Category A: URL-global lexical & length ----------------
            "num_slashes":              self._num_slashes(url),
            "num_underscores":          self._num_underscores(url),
            "num_equals":               self._num_equals(url),
            "num_ampersands":           self._num_ampersands(url),
            "num_percent":              self._num_percent(url),
            "num_question_marks":       self._num_question_marks(url),
            "num_at_symbols":           self._num_at_symbols(url),
            "num_letters":              self._num_letters(url),
            "letter_ratio":             self._letter_ratio(url),
            "num_uppercase_chars":      self._num_uppercase_chars(url),
            "has_uppercase":            self._has_uppercase(url),

            # --- Category B: Host / domain structure --------------------
            "domain_length":            self._domain_length(),
            "tld_length":               self._tld_length(),
            "has_digit_in_domain":      self._has_digit_in_domain(),
            "is_obfuscated_ip":         self._is_obfuscated_ip(),
            "domain_hyphen_ratio":      self._domain_hyphen_ratio(),
            "domain_vowel_ratio":       self._domain_vowel_ratio(),
            "num_dots_in_hostname":     self._num_dots_in_hostname(),
            "domain_token_count":       self._domain_token_count(),
            "longest_domain_token_length": self._longest_domain_token_length(),
            "domain_digit_ratio":       self._domain_digit_ratio(),

            # --- Category C: Subdomain analysis -------------------------
            "subdomain_length":         self._subdomain_length(),
            "subdomain_entropy":        self._subdomain_entropy(),
            "has_www_prefix":           self._has_www_prefix(),
            "num_hyphens_in_subdomain": self._num_hyphens_in_subdomain(),
            "avg_subdomain_length":     self._avg_subdomain_length(),
            "max_subdomain_length":     self._max_subdomain_length(),

            # --- Category D: Path analysis ------------------------------
            "path_length":              self._path_length(),
            "max_path_segment_length":  self._max_path_segment_length(),
            "has_double_slash_in_path": self._has_double_slash_in_path(),
            "has_suspicious_keyword_in_path": self._has_suspicious_keyword_in_path(),
            "path_digit_ratio":         self._path_digit_ratio(),
            "path_special_char_count":  self._path_special_char_count(),

            # --- Category E: Query / fragment analysis ------------------
            "query_length":             self._query_length(),
            "has_redirect_param":       self._has_redirect_param(),
            "has_embedded_url":         self._has_embedded_url(),
            "has_fragment":             self._has_fragment(),
            "fragment_length":          self._fragment_length(),
            "num_query_special_chars":  self._num_query_special_chars(),
            "max_query_value_length":   self._max_query_value_length(),
            "avg_query_param_length":   self._avg_query_param_length(),

            # --- Category F: Character composition & statistical --------
            "path_entropy":             self._path_entropy(),
            "ratio_unique_chars":       self._ratio_unique_chars(url),
            "max_consecutive_digits":   self._max_consecutive_digits(url),
            "symbol_ratio":             self._symbol_ratio(url),
            "vowel_ratio":              self._vowel_ratio(url),
            "alphabet_size":            self._alphabet_size(url),
            "longest_letter_run":       self._longest_letter_run(url),

            # --- Category G: Encoding & obfuscation ---------------------
            "num_percent_encodings":    self._num_percent_encodings(url),
            "has_double_encoding":      self._has_double_encoding(url),
            "non_ascii_char_count":     self._non_ascii_char_count(url),
            "has_dangerous_scheme":     self._has_dangerous_scheme(),
            "percent_encoding_ratio":   self._percent_encoding_ratio(url),
            "has_javascript_scheme":    self._has_javascript_scheme(),
            "has_data_uri_scheme":      self._has_data_uri_scheme(),

            # --- Category H: Brand impersonation & typosquatting --------
            "has_brand_in_path":        self._has_brand_in_path(),
            "has_combosquatting":       self._has_combosquatting(),
            "brand_edit_distance":      self._brand_edit_distance(),
            "has_brand_in_query":       self._has_brand_in_query(),

            # --- Category I: Scheme & transport -------------------------
            "port_scheme_mismatch":     self._port_scheme_mismatch(),

            # --- Category J: IDN / homograph (v3.6) ---------------------
            "mixed_confusable_script":      self._mixed_confusable_script(),
            "skeleton_collides_with_brand": self._skeleton_collides_with_brand(),
        }
        return pd.DataFrame([features])

    @staticmethod
    def feature_names() -> List[str]:
        """Returns the ordered list of feature column names (86 total)."""
        return [
            # Existing 25
            "url_length", "num_dots", "num_hyphens", "num_digits",
            "num_special_chars", "num_subdomains", "has_at_symbol",
            "has_ip_address", "is_https", "has_suspicious_keyword",
            "suspicious_tld", "has_port", "path_depth",
            "num_query_params", "entropy", "typosquatting_score",
            "digit_ratio", "domain_entropy",
            "max_consecutive_consonants", "has_brand_in_subdomain",
            "has_punycode", "hostname_length", "has_hex_encoding",
            "is_url_shortener", "has_suspicious_extension",
            # A
            "num_slashes", "num_underscores", "num_equals", "num_ampersands",
            "num_percent", "num_question_marks", "num_at_symbols",
            "num_letters", "letter_ratio", "num_uppercase_chars", "has_uppercase",
            # B
            "domain_length", "tld_length", "has_digit_in_domain",
            "is_obfuscated_ip", "domain_hyphen_ratio", "domain_vowel_ratio",
            "num_dots_in_hostname", "domain_token_count",
            "longest_domain_token_length", "domain_digit_ratio",
            # C
            "subdomain_length", "subdomain_entropy", "has_www_prefix",
            "num_hyphens_in_subdomain", "avg_subdomain_length",
            "max_subdomain_length",
            # D
            "path_length", "max_path_segment_length", "has_double_slash_in_path",
            "has_suspicious_keyword_in_path", "path_digit_ratio",
            "path_special_char_count",
            # E
            "query_length", "has_redirect_param", "has_embedded_url",
            "has_fragment", "fragment_length", "num_query_special_chars",
            "max_query_value_length", "avg_query_param_length",
            # F
            "path_entropy", "ratio_unique_chars", "max_consecutive_digits",
            "symbol_ratio", "vowel_ratio", "alphabet_size", "longest_letter_run",
            # G
            "num_percent_encodings", "has_double_encoding", "non_ascii_char_count",
            "has_dangerous_scheme", "percent_encoding_ratio",
            "has_javascript_scheme", "has_data_uri_scheme",
            # H
            "has_brand_in_path", "has_combosquatting", "brand_edit_distance",
            "has_brand_in_query",
            # I
            "port_scheme_mismatch",
            # J: IDN / homograph (v3.6)
            "mixed_confusable_script", "skeleton_collides_with_brand",
            # Sentinel (schema-only, appended by the training pipeline)
            "feature_extraction_failed",
        ]

    # ================================================================== #
    # Category J -- IDN / homograph (v3.6)                                #
    # ================================================================== #

    def _mixed_confusable_script(self) -> int:
        """1 if a host label mixes >=2 Latin-confusable scripts (e.g. Latin +
        Cyrillic in 'pаypal') -- the classic partial-homograph signal. Brand-
        independent; does NOT fire on legit diacritics, single-script IDNs, or
        ASCII+CJK/Arabic mixes. See feature_engineering.homographs."""
        return int(is_mixed_confusable_script(self._hostname))

    def _skeleton_collides_with_brand(self) -> int:
        """1 if a host label is a homograph of a KNOWN brand (UTS #39 skeleton
        equals a brand label but the label is not the plain-ASCII brand) --
        catches whole-script AND single-swap spoofs. The real brand (any case)
        and full-width equivalents are correctly benign."""
        return int(skeleton_collides_with_brand(self._hostname, load_brand_labels()))

    # ================================================================== #
    # Existing 25 -- Private Feature Methods (unchanged behaviour)        #
    # ================================================================== #

    @staticmethod
    def _url_length(url: str) -> int:
        """Total character count of the URL."""
        return len(url)

    @staticmethod
    def _num_dots(url: str) -> int:
        """Count of '.' characters in the full URL."""
        return url.count(".")

    def _num_hyphens_in_domain(self) -> int:
        """Count of '-' characters in the domain part only."""
        return self._parsed.netloc.count("-")

    @staticmethod
    def _num_digits(url: str) -> int:
        """Count of digit characters in the full URL."""
        return sum(c.isdigit() for c in url)

    @staticmethod
    def _num_special_chars(url: str) -> int:
        """Count of non-alphanumeric, non-standard-URL characters."""
        return len(SPECIAL_CHAR_PATTERN.findall(url))

    def _num_subdomains(self) -> int:
        """Number of subdomains in the netloc, e.g. mail.google.com -> 1."""
        return max(0, len(self._dom_parts) - 2)

    def _has_at_symbol(self) -> int:
        """
        Binary: 1 if '@' appears in the authority section (netloc), else 0.

        FIX: previously checked the *entire* URL string, so a completely
        legitimate URL like '.../unsubscribe?email=user@x.com' was flagged
        identically to the real 'http://trusted.com@evil.com' attack.
        The phishing-relevant '@' can only ever do damage in netloc -- it's
        the userinfo/host separator browsers exploit -- so that's the only
        place worth checking.
        """
        return int("@" in self._parsed.netloc)

    def _has_ip_address(self) -> int:
        """Binary: 1 if the host is a raw IPv4/IPv6 address, else 0."""
        try:
            ipaddress.ip_address(self._hostname)
            return 1
        except ValueError:
            return 0

    def _is_https(self) -> int:
        """Binary: 1 if scheme is 'https', else 0."""
        return int(self._parsed.scheme.lower() == "https")

    @staticmethod
    def _has_suspicious_keyword(url: str) -> int:
        """Binary: 1 if any suspicious keyword appears anywhere in the URL."""
        url_lower = url.lower()
        return int(any(kw in url_lower for kw in SUSPICIOUS_KEYWORDS))

    def _suspicious_tld(self) -> int:
        """
        Binary: 1 if the TLD belongs to a list of high-abuse extensions.

        FIX: previously matched against `self._parsed.netloc`, which
        includes the port (e.g. 'evil.tk:8080'). `.endswith('.tk')` then
        fails purely because of the trailing ':8080', letting a suspicious
        TLD through undetected. Now uses the cached, port-free `_hostname`.
        """
        return int(any(self._hostname.endswith(tld) for tld in SUSPICIOUS_TLDS))

    def _has_port(self) -> int:
        """Binary: 1 if a non-standard port is explicitly specified."""
        try:
            port = self._parsed.port
        except ValueError:
            # Malformed authority (e.g. a non-numeric ':port' left by a
            # non-http scheme like 'javascript:...'): treat as no port.
            return 0
        return int(port not in (None, 80, 443))

    def _path_depth(self) -> int:
        """Number of '/' segments in the URL path."""
        path = self._parsed.path
        return len([p for p in path.split("/") if p])

    def _num_query_params(self) -> int:
        """Number of distinct parameter names in the query string."""
        query = self._parsed.query
        if not query:
            return 0
        return len(urllib.parse.parse_qs(query))

    def _digit_ratio(self, url: str) -> float:
        """Ratio of digit characters to total URL length."""
        if not url:
            return 0.0
        return round(sum(c.isdigit() for c in url) / len(url), 4)

    def _domain_entropy(self) -> float:
        """Shannon entropy of the domain name only."""
        return self._shannon_entropy(self._hostname)

    @staticmethod
    def _max_consecutive_consonants(url: str) -> int:
        """Longest run of consecutive consonants anywhere in the URL."""
        max_run = current = 0
        for ch in url.lower():
            if ch in _CONSONANTS:
                current += 1
                max_run  = max(max_run, current)
            else:
                current = 0
        return max_run

    def _has_brand_in_subdomain(self) -> int:
        """Binary: 1 if a popular brand appears in the subdomain but not the domain."""
        if len(self._dom_parts) < 3:
            return 0
        return int(
            any(brand in self._subdomain for brand in POPULAR_DOMAINS)
            and self._root_domain not in POPULAR_DOMAINS
        )

    def _has_punycode(self) -> int:
        """Binary: 1 if hostname contains Punycode (xn-- prefix)."""
        return int("xn--" in self._hostname)

    def _hostname_length(self) -> int:
        """Character count of the hostname only."""
        return len(self._hostname)

    @staticmethod
    def _has_hex_encoding(url: str) -> int:
        """
        Binary: 1 if the URL percent-encodes a character that never needs
        encoding (RFC 3986 "unreserved" set: letters, digits, -._~).

        A legitimate URL only percent-encodes characters that actually
        require it (spaces, unicode, reserved delimiters used literally in a
        value). Encoding a plain letter like 'l' as '%6C' serves no
        functional purpose -- it's a classic way to hide a keyword like
        'login' from a filter as '%6C%6F%67%69%6E' while browsers decode it.
        """
        for match in HEX_ENCODING_PATTERN.finditer(url):
            try:
                decoded_char = chr(int(match.group(0)[1:], 16))
            except ValueError:
                continue
            if decoded_char in UNRESERVED_CHARS:
                return 1
        return 0

    def _is_url_shortener(self) -> int:
        """Binary: 1 if the domain is a known URL shortening service."""
        return int(
            self._hostname in URL_SHORTENERS or
            any(self._hostname.endswith("." + s) for s in URL_SHORTENERS)
        )

    def _has_suspicious_extension(self) -> int:
        """Binary: 1 if the URL path ends with a dangerous file extension."""
        path = (self._parsed.path or "").lower()
        return int(any(path.endswith(ext) for ext in SUSPICIOUS_EXTENSIONS))

    def _extract_root_domain(self) -> str:
        """Extract the registered (root) domain, handling multi-part TLDs."""
        host  = (self._parsed.hostname or "").lower()
        parts = host.split(".")
        if len(parts) >= 3:
            two_part = f"{parts[-2]}.{parts[-1]}"
            if two_part in MULTI_PART_TLDS:
                return parts[-3]
        return parts[-2] if len(parts) >= 2 else (parts[0] if parts else "")

    def _typosquatting_score(self) -> float:
        """Detects visual character substitution attacks (typosquatting)."""
        domain = self._root_domain

        if domain in POPULAR_DOMAINS:
            return 0.0

        normalised = domain.translate(LEET_MAP)

        best = 0.0
        for brand in POPULAR_DOMAINS:
            if normalised == brand:
                return 1.0
            sim  = SequenceMatcher(None, normalised, brand).ratio()
            best = max(best, sim)

        return round(best, 4) if best >= 0.85 else 0.0

    @staticmethod
    def _shannon_entropy(url: str) -> float:
        """Shannon entropy of the given string (bits per character)."""
        if not url:
            return 0.0
        freq = {}
        for ch in url:
            freq[ch] = freq.get(ch, 0) + 1
        length  = len(url)
        entropy = -sum(
            (count / length) * math.log2(count / length)
            for count in freq.values()
        )
        return round(entropy, 6)

    # ================================================================== #
    # Shared derived state                                                #
    # ================================================================== #

    def _extract_subdomain(self) -> str:
        """The label(s) preceding the registered domain, e.g.
        'a.b.google.com' -> 'a.b'. Empty when there is no subdomain."""
        if not self._root_domain or len(self._dom_parts) < 3:
            return ""
        root_idx = self._hostname.rfind(self._root_domain)
        return self._hostname[:root_idx].rstrip(".")

    def _tld(self) -> str:
        """Registered public suffix, honouring known multi-part TLDs."""
        parts = self._dom_parts
        if len(parts) >= 2:
            two_part = f"{parts[-2]}.{parts[-1]}"
            if two_part in MULTI_PART_TLDS:
                return two_part
            return parts[-1]
        return ""

    # ================================================================== #
    # Category A -- URL-global lexical & length                           #
    # ================================================================== #

    @staticmethod
    def _num_slashes(url: str) -> int:
        """Count of '/' characters in the full URL (scheme slashes included)."""
        return url.count("/")

    @staticmethod
    def _num_underscores(url: str) -> int:
        """Count of '_' characters (invalid in hostnames, mildly anomalous)."""
        return url.count("_")

    @staticmethod
    def _num_equals(url: str) -> int:
        """Count of '=' characters (key-value / embedded-payload density)."""
        return url.count("=")

    @staticmethod
    def _num_ampersands(url: str) -> int:
        """Count of '&' characters (query-parameter density proxy)."""
        return url.count("&")

    @staticmethod
    def _num_percent(url: str) -> int:
        """Count of '%' characters (percent-encoding volume)."""
        return url.count("%")

    @staticmethod
    def _num_question_marks(url: str) -> int:
        """Count of '?' characters (>1 is malformed/obfuscated)."""
        return url.count("?")

    @staticmethod
    def _num_at_symbols(url: str) -> int:
        """Count of '@' characters anywhere in the URL."""
        return url.count("@")

    @staticmethod
    def _num_letters(url: str) -> int:
        """Count of alphabetic characters in the full URL."""
        return sum(c.isalpha() for c in url)

    @staticmethod
    def _letter_ratio(url: str) -> float:
        """Ratio of alphabetic characters to total URL length."""
        if not url:
            return 0.0
        return round(sum(c.isalpha() for c in url) / len(url), 4)

    @staticmethod
    def _num_uppercase_chars(url: str) -> int:
        """Count of uppercase characters in the full URL."""
        return sum(c.isupper() for c in url)

    @staticmethod
    def _has_uppercase(url: str) -> int:
        """Binary: 1 if the URL contains any uppercase character."""
        return int(any(c.isupper() for c in url))

    # ================================================================== #
    # Category B -- Host / domain structure                               #
    # ================================================================== #

    def _domain_length(self) -> int:
        """Character count of the registered (root) domain only."""
        return len(self._root_domain)

    def _tld_length(self) -> int:
        """Character count of the public suffix (multi-part aware)."""
        return len(self._tld())

    def _has_digit_in_domain(self) -> int:
        """Binary: 1 if the registered domain contains any digit."""
        return int(any(c.isdigit() for c in self._root_domain))

    def _is_obfuscated_ip(self) -> int:
        """
        Binary: 1 if the host is an IP expressed in a non-dotted-decimal form
        that `has_ip_address` (which relies on ipaddress) does not recognise:
        decimal/dword (2130706433), hex (0x7f000001), or dotted octets using
        hex/octal parts (0x7f.0.0.1, 0177.0.0.1). Standard dotted-decimal and
        IPv6 addresses are intentionally excluded -- those are has_ip_address.
        """
        host = self._hostname
        if not host:
            return 0

        # A well-formed IP is already covered by has_ip_address, not "obfuscated".
        try:
            ipaddress.ip_address(host)
            return 0
        except ValueError:
            pass

        # Whole-host decimal (dword) form, e.g. 2130706433.
        if host.isdigit():
            return int(0 <= int(host) <= 0xFFFFFFFF)

        # Whole-host hex form, e.g. 0x7f000001 (dotted hex handled below).
        if host.startswith("0x") and "." not in host:
            try:
                return int(0 <= int(host, 16) <= 0xFFFFFFFF)
            except ValueError:
                return 0

        # Dotted form with hex/octal octets, e.g. 0x7f.0.0.1 or 0177.0.0.1.
        parts = host.split(".")
        if 2 <= len(parts) <= 4:
            obfuscated = False
            for part in parts:
                if not part:
                    return 0
                if part.startswith("0x"):
                    try:
                        int(part, 16)
                    except ValueError:
                        return 0
                    obfuscated = True
                elif part.startswith("0") and len(part) > 1 and part.isdigit():
                    if any(c in "89" for c in part):  # not a valid octal octet
                        return 0
                    obfuscated = True
                elif part.isdigit():
                    continue  # plain decimal octet
                else:
                    return 0  # a non-numeric label means this is a domain
            return int(obfuscated)

        return 0

    def _domain_hyphen_ratio(self) -> float:
        """Hyphens per character within the registered domain."""
        if not self._root_domain:
            return 0.0
        return round(self._root_domain.count("-") / len(self._root_domain), 4)

    def _domain_vowel_ratio(self) -> float:
        """Vowels per character within the registered domain."""
        if not self._root_domain:
            return 0.0
        vowels = sum(c in VOWELS for c in self._root_domain)
        return round(vowels / len(self._root_domain), 4)

    def _num_dots_in_hostname(self) -> int:
        """Count of '.' characters in the hostname only."""
        return self._hostname.count(".")

    def _domain_token_count(self) -> int:
        """Number of hyphen-separated tokens in the registered domain."""
        if not self._root_domain:
            return 0
        return len([t for t in self._root_domain.split("-") if t])

    def _longest_domain_token_length(self) -> int:
        """Length of the longest hyphen-separated token in the domain."""
        if not self._root_domain:
            return 0
        return max(len(t) for t in self._root_domain.split("-"))

    def _domain_digit_ratio(self) -> float:
        """Digits per character within the registered domain."""
        if not self._root_domain:
            return 0.0
        digits = sum(c.isdigit() for c in self._root_domain)
        return round(digits / len(self._root_domain), 4)

    # ================================================================== #
    # Category C -- Subdomain analysis                                    #
    # ================================================================== #

    def _subdomain_labels(self) -> List[str]:
        """Non-empty subdomain labels, e.g. 'a.b' -> ['a', 'b']."""
        return [label for label in self._subdomain.split(".") if label]

    def _subdomain_length(self) -> int:
        """Total character count of the subdomain portion."""
        return len(self._subdomain)

    def _subdomain_entropy(self) -> float:
        """Shannon entropy of the subdomain portion (randomness signal)."""
        return self._shannon_entropy(self._subdomain)

    def _has_www_prefix(self) -> int:
        """Binary: 1 if the hostname starts with 'www.'."""
        return int(self._hostname.startswith("www."))

    def _num_hyphens_in_subdomain(self) -> int:
        """Count of '-' characters in the subdomain portion."""
        return self._subdomain.count("-")

    def _avg_subdomain_length(self) -> float:
        """Mean length of the subdomain labels (0 if none)."""
        labels = self._subdomain_labels()
        if not labels:
            return 0.0
        return round(sum(len(l) for l in labels) / len(labels), 4)

    def _max_subdomain_length(self) -> int:
        """Length of the longest single subdomain label (0 if none)."""
        labels = self._subdomain_labels()
        return max((len(l) for l in labels), default=0)

    # ================================================================== #
    # Category D -- Path analysis                                         #
    # ================================================================== #

    def _path_length(self) -> int:
        """Character count of the URL path."""
        return len(self._path)

    def _max_path_segment_length(self) -> int:
        """Length of the longest '/'-separated path segment (0 if none)."""
        segments = [s for s in self._path.split("/") if s]
        return max((len(s) for s in segments), default=0)

    def _has_double_slash_in_path(self) -> int:
        """Binary: 1 if '//' appears inside the path (redirect/confusion)."""
        return int("//" in self._path)

    def _has_suspicious_keyword_in_path(self) -> int:
        """Binary: 1 if a suspicious keyword appears in the path specifically."""
        path_lower = self._path.lower()
        return int(any(kw in path_lower for kw in SUSPICIOUS_KEYWORDS))

    def _path_digit_ratio(self) -> float:
        """Digits per character within the path (0 if empty)."""
        if not self._path:
            return 0.0
        return round(sum(c.isdigit() for c in self._path) / len(self._path), 4)

    def _path_special_char_count(self) -> int:
        """Count of special (non-standard-URL) characters in the path."""
        return len(SPECIAL_CHAR_PATTERN.findall(self._path))

    # ================================================================== #
    # Category E -- Query / fragment analysis                             #
    # ================================================================== #

    def _query_length(self) -> int:
        """Character count of the query string."""
        return len(self._query)

    def _has_redirect_param(self) -> int:
        """Binary: 1 if any query key is a known redirect/forward-target key."""
        if not self._query:
            return 0
        keys = urllib.parse.parse_qs(self._query, keep_blank_values=True).keys()
        return int(any(k.lower() in REDIRECT_PARAM_KEYS for k in keys))

    def _has_embedded_url(self) -> int:
        """Binary: 1 if a second URL is smuggled inside path/query/fragment."""
        haystack = f"{self._path}?{self._query}#{self._fragment}"
        return int(bool(EMBEDDED_URL_PATTERN.search(haystack)))

    def _has_fragment(self) -> int:
        """Binary: 1 if the URL has a non-empty fragment (#...)."""
        return int(bool(self._fragment))

    def _fragment_length(self) -> int:
        """Character count of the fragment."""
        return len(self._fragment)

    def _num_query_special_chars(self) -> int:
        """Count of special (non-standard-URL) characters in the query string."""
        return len(SPECIAL_CHAR_PATTERN.findall(self._query))

    def _max_query_value_length(self) -> int:
        """Length of the longest query-parameter value (0 if none)."""
        if not self._query:
            return 0
        values = urllib.parse.parse_qs(self._query, keep_blank_values=True).values()
        return max((len(v) for vals in values for v in vals), default=0)

    def _avg_query_param_length(self) -> float:
        """Mean length of the raw '&'-separated query parameters (0 if none)."""
        params = [p for p in self._query.split("&") if p]
        if not params:
            return 0.0
        return round(sum(len(p) for p in params) / len(params), 4)

    # ================================================================== #
    # Category F -- Character composition & statistical                   #
    # ================================================================== #

    def _path_entropy(self) -> float:
        """Shannon entropy of the path (isolates obfuscated payloads)."""
        return self._shannon_entropy(self._path)

    @staticmethod
    def _ratio_unique_chars(url: str) -> float:
        """Distinct characters divided by total length (0 if empty)."""
        if not url:
            return 0.0
        return round(len(set(url)) / len(url), 4)

    @staticmethod
    def _max_consecutive_digits(url: str) -> int:
        """Longest run of consecutive digits anywhere in the URL."""
        max_run = current = 0
        for ch in url:
            if ch.isdigit():
                current += 1
                max_run  = max(max_run, current)
            else:
                current = 0
        return max_run

    @staticmethod
    def _symbol_ratio(url: str) -> float:
        """Special (non-standard-URL) characters divided by total length."""
        if not url:
            return 0.0
        return round(len(SPECIAL_CHAR_PATTERN.findall(url)) / len(url), 4)

    @staticmethod
    def _vowel_ratio(url: str) -> float:
        """Vowels divided by total URL length (language-likeness signal)."""
        if not url:
            return 0.0
        return round(sum(c in VOWELS for c in url.lower()) / len(url), 4)

    @staticmethod
    def _alphabet_size(url: str) -> int:
        """Number of distinct characters in the URL."""
        return len(set(url))

    @staticmethod
    def _longest_letter_run(url: str) -> int:
        """Longest run of consecutive alphabetic characters."""
        max_run = current = 0
        for ch in url:
            if ch.isalpha():
                current += 1
                max_run  = max(max_run, current)
            else:
                current = 0
        return max_run

    # ================================================================== #
    # Category G -- Encoding & obfuscation                                #
    # ================================================================== #

    @staticmethod
    def _num_percent_encodings(url: str) -> int:
        """Count of percent-encoded byte sequences (%XX)."""
        return len(HEX_ENCODING_PATTERN.findall(url))

    @staticmethod
    def _has_double_encoding(url: str) -> int:
        """Binary: 1 if a double percent-encoding (%25XX) is present."""
        return int(bool(DOUBLE_ENCODING_PATTERN.search(url)))

    @staticmethod
    def _non_ascii_char_count(url: str) -> int:
        """Count of non-ASCII characters (homograph beyond punycode)."""
        return sum(ord(c) > 127 for c in url)

    def _has_dangerous_scheme(self) -> int:
        """Binary: 1 if the caller's original scheme is non-navigational."""
        return int(self._input_scheme in DANGEROUS_SCHEMES)

    @staticmethod
    def _percent_encoding_ratio(url: str) -> float:
        """Percent-encoded sequences divided by total URL length."""
        if not url:
            return 0.0
        return round(len(HEX_ENCODING_PATTERN.findall(url)) / len(url), 4)

    def _has_javascript_scheme(self) -> int:
        """Binary: 1 if the caller's original scheme is 'javascript'."""
        return int(self._input_scheme == "javascript")

    def _has_data_uri_scheme(self) -> int:
        """Binary: 1 if the caller's original scheme is 'data'."""
        return int(self._input_scheme == "data")

    # ================================================================== #
    # Category H -- Brand impersonation & typosquatting                   #
    # ================================================================== #

    def _has_brand_in_path(self) -> int:
        """Binary: 1 if a brand appears in the path but not the registered domain."""
        if self._root_domain in POPULAR_DOMAINS:
            return 0
        path_lower = self._path.lower()
        return int(any(brand in path_lower for brand in POPULAR_DOMAINS))

    def _has_combosquatting(self) -> int:
        """
        Binary: 1 if the registered domain embeds a brand as a substring
        without being that brand exactly, e.g. 'paypal-secure', 'securepaypal'.
        """
        if self._root_domain in POPULAR_DOMAINS:
            return 0
        return int(any(brand in self._root_domain for brand in POPULAR_DOMAINS))

    def _brand_edit_distance(self) -> int:
        """Minimum Levenshtein distance from the registered domain to any brand."""
        domain = self._root_domain
        if not domain:
            return 0
        return min(self._levenshtein(domain, brand) for brand in POPULAR_DOMAINS)

    def _has_brand_in_query(self) -> int:
        """Binary: 1 if a brand appears in the query but not the registered domain."""
        if self._root_domain in POPULAR_DOMAINS:
            return 0
        query_lower = self._query.lower()
        return int(any(brand in query_lower for brand in POPULAR_DOMAINS))

    @staticmethod
    def _levenshtein(a: str, b: str) -> int:
        """Classic dynamic-programming Levenshtein edit distance."""
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)
        previous = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            current = [i]
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                current.append(min(
                    previous[j] + 1,        # deletion
                    current[j - 1] + 1,     # insertion
                    previous[j - 1] + cost  # substitution
                ))
            previous = current
        return previous[-1]

    # ================================================================== #
    # Category I -- Scheme & transport                                    #
    # ================================================================== #

    def _port_scheme_mismatch(self) -> int:
        """Binary: 1 if scheme and explicit port disagree (https:80 / http:443)."""
        scheme = self._parsed.scheme.lower()
        try:
            port = self._parsed.port
        except ValueError:
            return 0
        if port is None:
            return 0
        return int((scheme == "https" and port == 80) or
                   (scheme == "http" and port == 443))
