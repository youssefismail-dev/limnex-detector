"""
serving package: the inference path.

PhishingScorer is the composition root and the ONLY public inference
surface (URL -> ScoreResult); the REST API and the command line are thin
clients of it.
"""

from .levels import LEVEL_VERDICTS, Level, SiteLevels
from .registry import default_registry_dir, list_versions, resolve_bundle
from .scheme_resolver import (
    ResolvedScheme,
    SchemeResolution,
    SchemeResolver,
)
from .score_result import ScoreResult, ScoreStatus
from .scorer import PhishingScorer

__all__ = [
    "PhishingScorer",
    "ScoreResult",
    "ScoreStatus",
    "SchemeResolver",
    "SchemeResolution",
    "ResolvedScheme",
    "Level",
    "LEVEL_VERDICTS",
    "SiteLevels",
    "resolve_bundle",
    "list_versions",
    "default_registry_dir",
]
