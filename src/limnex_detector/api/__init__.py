"""
api package: the REST API (`limnex-detector serve`).

A thin FastAPI adapter over serving.PhishingScorer — URL -> ScoreResult
over HTTP, with auth, rate limiting, request correlation, and Prometheus
metrics. Owns no ML/feature/scheme/explanation logic.
"""

from .config import Settings, get_settings
from .main import create_app

__all__ = ["create_app", "Settings", "get_settings"]
