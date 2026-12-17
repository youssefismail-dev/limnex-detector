"""
tests/test_homographs.py

The two IDN homograph features (feature_engineering/homographs.py) on invented labels:
a label that mixes Latin with a look-alike script, and a whole-script spoof whose
Unicode skeleton equals a brand label.

Run with: pytest tests/test_homographs.py
"""

import pytest

from limnex_detector.feature_engineering.homographs import (
    decode_label,
    is_mixed_confusable_script,
    load_brand_labels,
    load_skeleton_map,
    skeleton,
    skeleton_collides_with_brand,
)

BRANDS = frozenset({"paypal", "example", "cocoa"})

MIXED_PAYPAL = "xn--pypal-4ve"        # 'pаypal': Latin with one Cyrillic 'а'
MIXED_EXAMPLE = "xn--exampe-0kg"      # 'exampӏe': Latin with a Cyrillic palochka
WHOLE_COCOA = "xn--80a1aakb"          # 'сосоа': all Cyrillic, skeleton 'cocoa'
MUNCHEN = "xn--mnchen-3ya"            # 'münchen': Latin with a diacritic
KNIGA = "xn--80afohp"                 # 'книга': all Cyrillic, no brand


def test_skeleton_folds_look_alikes_to_their_latin_prototype():
    assert skeleton("p\u0430ypal") == "paypal"
    assert skeleton("\u0441\u043e\u0441\u043e\u0430") == "cocoa"
    assert skeleton("PayPal") == "paypal"


def test_decode_label():
    assert decode_label(MUNCHEN) == "münchen"
    assert decode_label("example") == "example"
    assert decode_label("xn--zz") == "xn--zz"          # not valid punycode: kept as is


@pytest.mark.parametrize("host, mixed", [
    (f"{MIXED_PAYPAL}.test", True),
    (f"login.{MIXED_EXAMPLE}.test", True),
    (f"{WHOLE_COCOA}.test", False),       # one script: the skeleton rule catches it
    (f"{MUNCHEN}.test", False),           # diacritics are still Latin
    (f"{KNIGA}.test", False),             # a plain Cyrillic word
    ("example.test", False),
])
def test_mixed_confusable_script(host, mixed):
    assert is_mixed_confusable_script(host) is mixed


@pytest.mark.parametrize("host, collides", [
    (f"{MIXED_PAYPAL}.test", True),
    (f"{WHOLE_COCOA}.test", True),
    (f"secure.{MIXED_EXAMPLE}.test", True),
    ("paypal.test", False),               # the plain brand itself is not a homograph
    ("COCOA.test", False),                # in any case
    (f"{KNIGA}.test", False),
    (f"{MUNCHEN}.test", False),
])
def test_skeleton_collides_with_brand(host, collides):
    assert skeleton_collides_with_brand(host, BRANDS) is collides


def test_the_shipped_data_files_load():
    brands = load_brand_labels()
    assert len(brands) > 10 and all(b == b.lower() and b.isascii() for b in brands)
    table = load_skeleton_map()
    assert table["\u0430"] == "a" and table["\u0441"] == "c"


def test_a_missing_confusables_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_skeleton_map(tmp_path / "confusables.txt")
