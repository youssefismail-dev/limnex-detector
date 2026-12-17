"""
feature_engineering/homographs.py

The two IDN homograph features of `URLExtractor`:

- `is_mixed_confusable_script`: some host label mixes two or more Latin-confusable scripts
  (Latin + Cyrillic in `pаypal`), the classic partial homograph;
- `skeleton_collides_with_brand`: some host label is a homograph of a brand label (its Unicode
  UTS #39 skeleton equals the brand, but the label is not the plain brand itself), which catches
  whole-script spoofs that mix no scripts.

Runtime data (offline, shipped with the package):

- `data/idn/unicode/confusables.txt`: the Unicode Security Mechanisms (UTS #39) confusables table;
- `data/idn/brands.json`: the brand labels the skeleton is compared with.

Both files are required: a missing file raises instead of silently computing different features.
"""

from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "idn"
CONFUSABLES_PATH = DATA_DIR / "unicode" / "confusables.txt"
BRANDS_PATH = DATA_DIR / "brands.json"


def _script_of(ch: str) -> str:
    """Coarse script tag from the character's Unicode name ('cyrillic', 'greek',
    'armenian', 'latin', ...). '<unknown>' if the char is unnamed."""
    try:
        return unicodedata.name(ch).split()[0].lower()
    except ValueError:
        return "<unknown>"


def load_skeleton_map(path: Path = CONFUSABLES_PATH) -> Dict[str, str]:
    """FULL UTS #39 skeleton relation: every single-codepoint non-ASCII SOURCE -> its
    prototype string (TARGET may be multiple codepoints), so every confusable used in a
    real attack (ӏ->l, ḅ->b, ...) folds correctly."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"the Unicode confusables table is missing: {path}")
    mp: Dict[str, str] = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 2 or len(parts[0].split()) != 1:
            continue
        try:
            src = chr(int(parts[0], 16))
            tgt = "".join(chr(int(cp, 16)) for cp in parts[1].split())
        except ValueError:
            continue
        if src.isascii():           # ASCII is already canonical; never fold it
            continue                # (the table maps m->rn etc., which corrupts skeletons)
        mp[src] = tgt
    return mp


_SKELETON_MAP: Dict[str, str] = load_skeleton_map()


def skeleton(label: str) -> str:
    """UTS #39 skeleton: fold every confusable char to its prototype, lowercased.
    Two labels are confusable iff their skeletons are equal. MUST be computed on the
    UNICODE label -- once IDNA-encoded to punycode the confusables are gone."""
    return "".join(_SKELETON_MAP.get(ch, ch) for ch in label).lower()


def decode_label(label: str) -> str:
    """Punycode label -> its Unicode form ('xn--mnchen-3ya' -> 'münchen'); any
    other label returned unchanged. The extractor sees NORMALIZED (punycode)
    hosts, so it must decode before computing confusable features. Fail-safe."""
    if label.startswith("xn--"):
        try:
            return label[4:].encode("ascii").decode("punycode")
        except Exception:
            return label
    return label


def skeleton_collides_with_brand(punycode_host: str, brand_labels: frozenset[str]) -> bool:
    """True iff some label of a (punycode) host is a HOMOGRAPH of a brand: its
    Unicode skeleton equals a brand label, but the canonical label is not itself
    that plain-ASCII brand.

    Benign for the real brand (`examplebank` -> skeleton `examplebank` == label) and for
    full-width spellings (they canonicalize to the plain brand); a homograph for a
    Cyrillic/Greek/... spoof whose skeleton is the brand but whose label is not."""
    for label in punycode_host.split("."):
        uni = decode_label(label)
        sk = skeleton(uni)
        # case-insensitive: the real brand in ANY case is not a homograph
        if sk in brand_labels and label.lower() != sk:
            return True
    return False


#: Scripts that visually resemble Latin (so mixing them into a Latin label is a
#: homograph signal). Deliberately EXCLUDES Han/Arabic/Hebrew/Hiragana/etc.: a
#: legit domain mixing ASCII + native CJK/Arabic is NOT a homograph, so those
#: never trip the feature (prevents "legit multilingual = suspicious" bias).
_CONFUSABLE_SCRIPT_NAMES = frozenset(
    {"latin", "cyrillic", "greek", "armenian", "coptic", "cherokee"})


def _letter_scripts(unicode_label: str) -> set[str]:
    """Distinct script tags among the LETTERS of a label (ASCII letters -> latin;
    non-ASCII via the Unicode name prefix). Non-letters/marks are ignored."""
    out: set[str] = set()
    for ch in unicode_label:
        if not ch.isalpha():
            continue
        out.add("latin" if ch.isascii() else _script_of(ch))
    return out


def is_mixed_confusable_script(punycode_host: str) -> bool:
    """True iff some host label mixes >=2 distinct LATIN-CONFUSABLE scripts (e.g.
    Latin + Cyrillic in 'pаypal') -- the classic partial-homograph signal.

    Brand-INDEPENDENT (catches spoofs of unlisted brands too).
    Does NOT fire on:
      * legit diacritics ('café' -- all Latin script)         -> 1 script
      * legit single-script IDNs ('книга', pure Cyrillic)      -> 1 script
      * legit ASCII+CJK/Arabic mixes (Han/Arabic not in set)   -> 1 confusable script
      * whole-script spoofs (pure Cyrillic)                     -> skeleton catches those
    """
    for label in punycode_host.split("."):
        scripts = _letter_scripts(decode_label(label)) & _CONFUSABLE_SCRIPT_NAMES
        if len(scripts) >= 2:
            return True
    return False


@lru_cache(maxsize=1)
def load_brand_labels(path: Path = BRANDS_PATH) -> frozenset:
    """Frozen set of brand LABELS for skeleton collision (cached)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return frozenset(b["label"] for b in data["brands"])
