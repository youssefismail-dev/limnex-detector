"""
models/char_encoding.py

The URL -> character-id representation contract of the two sequence members
(the character CNN and the character Transformer).

This is the exact mapping from a URL string to the integer tensor the models
consume. It is VERSIONED and PERSISTED inside every model file: a model scored
against ids produced by a different vocabulary or truncation rule is silently
wrong, so `from_manifest` refuses a manifest of another version.

Contract (version url-char-v1):
- Vocabulary: PAD=0, UNK=1, then the 94 printable ASCII characters
  '!' (33) .. '~' (126) mapped to ids 2..95  =>  vocab size 96.
  Case is preserved: URLs are case-sensitive in path/query, and case
  patterns are themselves signal. Anything outside printable ASCII maps to
  UNK rather than being dropped.
- Truncation: URLs longer than max_len keep the HEAD (scheme, host, path
  start) plus the TAIL (file name, query end).
- Padding: PAD (id 0) on the right up to max_len; models embed PAD with
  padding_idx=0 so it contributes nothing.

Framework-free on purpose (numpy only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

ENCODING_VERSION = "url-char-v1"

PAD_ID = 0
UNK_ID = 1
_FIRST_CHAR = 33   # '!'
_LAST_CHAR = 126   # '~'
_CHAR_OFFSET = 2 - _FIRST_CHAR   # printable ASCII c -> id c + offset


@dataclass(frozen=True)
class URLCharEncoder:
    """Deterministic URL -> fixed-length character-id sequence."""

    max_len: int = 160
    head_len: int = 120
    tail_len: int = 40

    def __post_init__(self) -> None:
        if self.max_len <= 0:
            raise ValueError("max_len must be positive.")
        if self.head_len < 0 or self.tail_len < 0:
            raise ValueError("head_len/tail_len must be non-negative.")
        if self.head_len + self.tail_len != self.max_len:
            raise ValueError(
                f"head_len + tail_len must equal max_len "
                f"({self.head_len} + {self.tail_len} != {self.max_len})."
            )

    @property
    def vocab_size(self) -> int:
        """PAD + UNK + 94 printable ASCII characters."""
        return 2 + (_LAST_CHAR - _FIRST_CHAR + 1)

    # ------------------------------------------------------------------ #
    # Encoding                                                            #
    # ------------------------------------------------------------------ #

    def encode(self, url: str) -> np.ndarray:
        """A (max_len,) int64 id sequence; never silently accepts bad input."""
        if not isinstance(url, str) or not url:
            raise ValueError(
                f"URLCharEncoder.encode expects a non-empty str, got "
                f"{type(url).__name__!s}."
            )

        if len(url) > self.max_len:
            url = url[: self.head_len] + url[len(url) - self.tail_len:]

        ids = np.full(self.max_len, PAD_ID, dtype=np.int64)
        codes = np.frombuffer(url.encode("utf-8", errors="replace"), dtype=np.uint8)
        codes = codes[: self.max_len]   # multi-byte replacements can lengthen
        in_vocab = (codes >= _FIRST_CHAR) & (codes <= _LAST_CHAR)
        ids[: len(codes)] = np.where(
            in_vocab, codes.astype(np.int64) + _CHAR_OFFSET, UNK_ID
        )
        return ids

    def encode_batch(self, urls: Sequence[str]) -> np.ndarray:
        """A (n, max_len) int64 matrix."""
        if len(urls) == 0:
            return np.empty((0, self.max_len), dtype=np.int64)
        return np.stack([self.encode(url) for url in urls])

    # ------------------------------------------------------------------ #
    # The versioned manifest                                              #
    # ------------------------------------------------------------------ #

    def to_manifest(self) -> dict:
        return {
            "version": ENCODING_VERSION,
            "max_len": self.max_len,
            "head_len": self.head_len,
            "tail_len": self.tail_len,
            "vocab_size": self.vocab_size,
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "char_range": [_FIRST_CHAR, _LAST_CHAR],
            "case_sensitive": True,
        }

    @classmethod
    def from_manifest(cls, manifest: dict) -> "URLCharEncoder":
        """Reconstructs an encoder, refusing manifests from a different
        contract version -- a silent mismatch would mis-score every URL."""
        if manifest.get("version") != ENCODING_VERSION:
            raise ValueError(
                f"encoding manifest version {manifest.get('version')!r} does "
                f"not match this implementation ({ENCODING_VERSION!r})."
            )
        encoder = cls(
            max_len=manifest["max_len"],
            head_len=manifest["head_len"],
            tail_len=manifest["tail_len"],
        )
        if encoder.vocab_size != manifest["vocab_size"]:
            raise ValueError(
                f"manifest vocab_size {manifest['vocab_size']} does not match "
                f"this implementation ({encoder.vocab_size})."
            )
        return encoder
