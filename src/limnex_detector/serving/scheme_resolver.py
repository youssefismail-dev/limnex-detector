"""
serving/scheme_resolver.py

SchemeResolver: the PRODUCT-LAYER interpretation of a user's scheme intent,
sitting ABOVE the shared URL normalization (core/url_normalization.py).

    REST API -> SchemeResolver -> URLNormalizer -> URLValidator -> ...

Why this exists
-------------------------------------------------------
Real users type `google.com`, not `https://google.com`. The shared
normalizer — which is the frozen models' *training* transform and MUST NOT
change — defaults a missing scheme to `http://`. But the frozen models
learned a strong (largely dataset-artefactual) "http => phishing"
association, so a bare domain defaulted to http is scored ~0.90 PHISH while
its https form is ~0.01. That makes the product unusable for the single
most common input form.

This is a PRODUCT decision, not an ML decision: when the user omits the
scheme, a browser navigates to `https://`, so that is what the user means.
The resolver translates that intent into a complete URL *before* the shared
pipeline runs. It NEVER touches the normalizer, the models, or the training
pipeline — the frozen contract is preserved exactly.

  * NOTE (skew, stated honestly): the same raw string `google.com` now maps
    to `http://google.com` on the TRAINING path (sanitizer -> normalizer)
    and `https://google.com` on the SERVING path (resolver -> normalizer).
    This divergence is deliberate and benign: it moves inputs INTO the
    training distribution (abundant legitimate https URLs) rather than out
    of it, and it is isolated entirely to this one product-layer component.
    The ROOT fix (removing scheme bias from the models) is Version 2.

Decision table (raw input, after stripping surrounding whitespace)
------------------------------------------------------------------
| Raw input                    | Resolution           | Fed downstream           | https_assumed | accepted |
|------------------------------|----------------------|--------------------------|:-------------:|:--------:|
| `https://a.test/x`           | EXPLICIT_HTTPS       | `https://a.test/x` (as-is)|      no       |   yes    |
| `HtTpS://A.test`             | EXPLICIT_HTTPS       | `HtTpS://A.test` (as-is) |      no       |   yes    |
| `http://a.test/x`            | EXPLICIT_HTTP        | `http://a.test/x` (as-is)|      no       |   yes    |
| `google.com`                 | ASSUMED_HTTPS        | `https://google.com`     |     YES       |   yes    |
| `google.com:8080/a`          | ASSUMED_HTTPS        | `https://google.com:8080/a`|   YES       |   yes    |
| `localhost:3000`             | ASSUMED_HTTPS        | `https://localhost:3000` |     YES       |   yes    |
| `//cdn.test/lib.js`          | ASSUMED_HTTPS        | `https://cdn.test/lib.js`|     YES       |   yes    |
| `javascript:alert(1)`        | REJECTED_DANGEROUS   | — (short-circuit INVALID)|      no       |    no    |
| `data:text/html,...`         | REJECTED_DANGEROUS   | — (short-circuit INVALID)|      no       |    no    |
| `file:///etc/passwd`         | REJECTED_DANGEROUS   | — (short-circuit INVALID)|      no       |    no    |
| `ftp://files.test/a`         | REJECTED_UNSUPPORTED | — (short-circuit INVALID)|      no       |    no    |
| `mailto:a@b.test`            | REJECTED_UNSUPPORTED | — (short-circuit INVALID)|      no       |    no    |
| `` (empty / whitespace)      | EMPTY                | `` (URLValidator rejects)|      no       |   yes    |

Security posture: allow-list. Only `http` and `https` are scored. Every
other explicit scheme is rejected — the well-known injection/local-resource
schemes (`javascript:`, `data:`, `file:`, ...) loudly as DANGEROUS, all
others as UNSUPPORTED. A novel dangerous scheme not on the block-list is
still rejected (it is simply not http/https), so the allow-list is the real
guarantee; the block-list only sharpens the reason and the security log.

Purity: `resolve()` is a deterministic pure function with no side effects
(no logging, no I/O) so it is trivially unit-testable; the orchestrator
(serving/scorer.py) owns logging and result construction (SRP).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

#: Scheme assumed when the user provides no scheme (modern browser default).
ASSUMED_SCHEME = "https"

#: Explicit schemes that are scored. Everything else is rejected.
SUPPORTED_SCHEMES = frozenset({"http", "https"})

#: Non-web schemes that are actively dangerous to fetch/interpret — code
#: execution, inline documents, local resources. Rejected LOUDLY (security
#: log). Not exhaustive by design: the allow-list above is the guarantee;
#: this set only escalates the reason/severity for the common attack schemes.
DANGEROUS_SCHEMES = frozenset({
    "javascript", "vbscript", "data", "file", "blob", "about",
    "view-source", "chrome", "chrome-extension", "resource", "filesystem",
})

#: A scheme token per RFC 3986: ALPHA *( ALPHA / DIGIT / "+" / "-" / "." ).
#: Group 2 captures the single character following the colon, used to tell a
#: real scheme (`javascript:a`) from a bare host:port (`localhost:3000`).
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*):(.?)")


class SchemeResolution(str, Enum):
    """How the resolver interpreted the input's scheme."""

    EXPLICIT_HTTP = "explicit_http"            # user typed http://  -> honored
    EXPLICIT_HTTPS = "explicit_https"          # user typed https:// -> honored
    ASSUMED_HTTPS = "assumed_https"            # no scheme -> https assumed
    REJECTED_DANGEROUS = "rejected_dangerous"  # javascript:/data:/file:/...
    REJECTED_UNSUPPORTED = "rejected_unsupported"  # ftp:/mailto:/other
    EMPTY = "empty"                            # blank input; validator rejects


@dataclass(frozen=True)
class ResolvedScheme:
    """The resolver's structured decision (immutable, self-describing)."""

    resolution: SchemeResolution
    #: The complete URL to feed downstream when `accepted`; "" otherwise.
    url: str
    #: True -> proceed through normalize/validate/extract; False -> the
    #: scheme is rejected and the request short-circuits to INVALID.
    accepted: bool
    #: True only for ASSUMED_HTTPS (surfaced to the user as "HTTPS assumed").
    https_assumed: bool
    #: Human-readable explanation (drives the API message and the log).
    detail: str
    #: The explicit scheme detected (lower-cased), if any.
    scheme: Optional[str] = None


class SchemeResolver:
    """Interprets a user's scheme intent into a complete, scorable URL.

    Constructor-injectable knobs default to production values so tests and
    future configuration can override them without touching call sites.
    """

    def __init__(
        self,
        assumed_scheme: str = ASSUMED_SCHEME,
        supported_schemes: frozenset = SUPPORTED_SCHEMES,
        dangerous_schemes: frozenset = DANGEROUS_SCHEMES,
    ) -> None:
        self._assumed = assumed_scheme
        self._supported = supported_schemes
        self._dangerous = dangerous_schemes

    def resolve(self, raw: str) -> ResolvedScheme:
        """Resolve a raw user URL string into a scheme decision.

        Raises
        ------
        TypeError
            If `raw` is not a string (never coerce silently — mirrors
            core.url_normalization.normalize_url).
        """
        if not isinstance(raw, str):
            raise TypeError(
                f"SchemeResolver.resolve expects str, got {type(raw).__name__}."
            )

        s = raw.strip()
        if not s:
            return ResolvedScheme(
                SchemeResolution.EMPTY, "", accepted=True, https_assumed=False,
                detail="Empty input; no URL to score.",
            )

        low = s.lower()

        # 1. Well-formed http(s) -> honored exactly as entered (case kept).
        if low.startswith("https://"):
            return ResolvedScheme(
                SchemeResolution.EXPLICIT_HTTPS, s, accepted=True,
                https_assumed=False, detail="Explicit https scheme honored.",
                scheme="https",
            )
        if low.startswith("http://"):
            return ResolvedScheme(
                SchemeResolution.EXPLICIT_HTTP, s, accepted=True,
                https_assumed=False, detail="Explicit http scheme honored.",
                scheme="http",
            )

        # 2. Protocol-relative (`//host`) -> inherit the assumed scheme.
        if s.startswith("//"):
            return self._assume(f"{self._assumed}:{s}", "protocol-relative URL")

        # 3. Any other explicit scheme? Distinguish a real scheme from a bare
        #    host:port. A scheme candidate is a REAL scheme only when it has
        #    no dot (real schemes never do) AND is not immediately followed by
        #    a digit (that would be a port, e.g. `localhost:3000`).
        match = _SCHEME_RE.match(s)
        if match:
            scheme = match.group(1).lower()
            following = match.group(2)
            is_real_scheme = ("." not in scheme) and (not following.isdigit())
            if is_real_scheme and scheme not in self._supported:
                if scheme in self._dangerous:
                    return ResolvedScheme(
                        SchemeResolution.REJECTED_DANGEROUS, "", accepted=False,
                        https_assumed=False,
                        detail=f"Rejected dangerous scheme '{scheme}:'.",
                        scheme=scheme,
                    )
                return ResolvedScheme(
                    SchemeResolution.REJECTED_UNSUPPORTED, "", accepted=False,
                    https_assumed=False,
                    detail=f"Unsupported scheme '{scheme}:'; only http/https "
                           "are scored.",
                    scheme=scheme,
                )
            # A supported scheme without `://` (e.g. `http:foo`) falls through
            # to be honored here; the URLValidator rejects it if malformed.
            if is_real_scheme and scheme in self._supported:
                res = (SchemeResolution.EXPLICIT_HTTPS if scheme == "https"
                       else SchemeResolution.EXPLICIT_HTTP)
                return ResolvedScheme(
                    res, s, accepted=True, https_assumed=False,
                    detail=f"Explicit {scheme} scheme honored.", scheme=scheme,
                )

        # 4. Scheme-less (bare host, host:port, path) -> assume https.
        return self._assume(f"{self._assumed}://{s}", "no scheme provided")

    def _assume(self, url: str, why: str) -> ResolvedScheme:
        return ResolvedScheme(
            SchemeResolution.ASSUMED_HTTPS, url, accepted=True,
            https_assumed=True,
            detail=f"HTTPS assumed because {why}.", scheme=self._assumed,
        )
