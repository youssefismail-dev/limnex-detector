"""
core package: cross-cutting primitives shared by the data pipeline and the
serving layer (Project_Context "Core": URLValidator, URLNormalizer, ...).
"""

from .url_normalization import (
    DEFAULT_NORMALIZATION,
    DEFAULT_SCHEME,
    NORMALIZERS,
    SCHEME_PREFIXES,
    STRIPPABLE_SCHEMES,
    for_parsing,
    normalize_url,
    strip_scheme,
)

__all__ = [
    "normalize_url",
    "strip_scheme",
    "for_parsing",
    "NORMALIZERS",
    "DEFAULT_NORMALIZATION",
    "DEFAULT_SCHEME",
    "SCHEME_PREFIXES",
    "STRIPPABLE_SCHEMES",
]
