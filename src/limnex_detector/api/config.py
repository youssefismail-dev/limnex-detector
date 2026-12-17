"""
api/config.py

Settings for the REST API — env-driven via pydantic-settings, so every
operational knob (the service name included) is configuration, never a
hard-coded constant.

Env prefix `PHISH_` is a functional namespace: e.g. `PHISH_SERVICE_NAME`,
`PHISH_AUTH_ENABLED`, `PHISH_MAX_BATCH`, ...
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from limnex_detector.model_files import MODEL_VERSION


class Settings(BaseSettings):
    """Immutable, env-overridable API configuration."""

    model_config = SettingsConfigDict(
        env_prefix="PHISH_",
        env_file=os.environ.get("PHISH_ENV_FILE", ".env"),
        extra="ignore",
        frozen=True,
    )

    # --- Deployment environment ---------------------------------------------
    # Drives the SAFE-BY-DEFAULT resolution below: settings that are convenient
    # in development and dangerous in production resolve differently here, so
    # shipping safely is the default and relaxing it has to be deliberate.
    environment: Literal["development", "production"] = "development"

    # --- Identity (configurable; NO hard-coded brand anywhere else) ---------
    service_name: str = "Limnex Detector"        # override via PHISH_SERVICE_NAME
    api_version: str = "v1"                      # HTTP contract; also route prefix

    # --- Model / registry ---------------------------------------------------
    model_version: str = MODEL_VERSION           # the version this package ships
    registry_dir: Optional[str] = None           # None -> the model cache (limnex_detector.model_files)
    verify_integrity: bool = True                # SHA-verify the bundle on load
    include_sequence_explanation: bool = False   # gated char-saliency layer
    warm_up: bool = True                         # dummy inference at startup

    # --- Request limits (overload / DoS bounds) -----------------------------
    max_batch: int = Field(default=100, ge=1)
    url_max_length: int = Field(default=2048, ge=1)
    max_request_bytes: int = Field(default=1_048_576, ge=1)   # 1 MiB body cap

    # --- Concurrency & rate limiting ----------------------------------------
    max_concurrency: int = Field(default_factory=lambda: os.cpu_count() or 4, ge=1)
    rate_limit_per_minute: int = Field(default=120, ge=1)
    rate_limit_burst: int = Field(default=40, ge=1)

    # --- Auth ---------------------------------------------------------------
    auth_enabled: bool = False                   # trusted network by default
    api_keys_file: Optional[str] = None          # JSON of key records (hashed)

    # --- Logging / audit ----------------------------------------------------
    log_level: str = "INFO"
    redact_urls_in_logs: bool = True             # URLs can carry secrets

    # --- CORS (the React frontend calls this API cross-origin) --------------
    cors_allow_origins: List[str] = [
        "http://localhost:3000", "http://localhost:5173",
        "http://127.0.0.1:3000", "http://127.0.0.1:5173",
    ]
    cors_allow_credentials: bool = True

    # --- Response / timeouts ------------------------------------------------
    gzip_min_bytes: int = Field(default=500, ge=0)   # compress bodies over this
    request_timeout_s: float = Field(default=30.0, gt=0)

    # --- Docs ---------------------------------------------------------------
    # None (the default) means "decide from `environment`": served in
    # development, off in production. Interactive docs on a public endpoint
    # advertise every route, limit and schema to anyone probing the service.
    # Set explicitly to True/False to override in either direction.
    docs_enabled: Optional[bool] = None

    @field_validator("cors_allow_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        """Accept a comma-separated env string OR a JSON/list; normalize to a
        list. `PHISH_CORS_ALLOW_ORIGINS=https://app.example,https://admin.example`."""
        if isinstance(value, str) and not value.strip().startswith("["):
            return [o.strip() for o in value.split(",") if o.strip()]
        return value

    @property
    def route_prefix(self) -> str:
        """The versioned route prefix, e.g. '/v1'."""
        return f"/{self.api_version}"

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def serve_docs(self) -> bool:
        """Whether to mount /docs and /redoc.

        Unset resolves from the environment (development yes, production no);
        an explicit value always wins.
        """
        if self.docs_enabled is None:
            return not self.is_production
        return self.docs_enabled

    def production_warnings(self) -> List[str]:
        """Unsafe-but-survivable production settings, for a loud startup log.

        Deliberately NOT fatal: running a public service without API keys is a
        legitimate product decision, and refusing to boot over it would be this
        module overruling the operator. Anything genuinely unsafe raises in
        `check_production()` instead.
        """
        problems: List[str] = []
        if not self.is_production:
            return problems
        if not self.auth_enabled:
            problems.append(
                "auth_enabled=False: every caller shares the 'anonymous' rate-limit "
                "bucket, so one client can exhaust the limit for everyone.")
        if self.docs_enabled:
            problems.append(
                "docs_enabled=True: interactive docs are exposed publicly.")
        if any("localhost" in o or "127.0.0.1" in o for o in self.cors_allow_origins):
            problems.append(
                "cors_allow_origins still contains a localhost origin.")
        return problems

    def check_production(self) -> None:
        """Fail loudly on configurations that are unsafe under any reading.

        Only one rule today, and it is a genuine vulnerability rather than a
        preference: a wildcard origin combined with credentialed CORS lets any
        site on the internet make authenticated requests on a user's behalf.
        Browsers reject that pairing, but a proxy or non-browser client will
        not, so it must never be configured.
        """
        if self.cors_allow_credentials and "*" in self.cors_allow_origins:
            raise ValueError(
                "Unsafe CORS: cors_allow_credentials=True with a '*' origin. "
                "List explicit origins, or disable credentials.")


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings singleton (cached). Tests clear the cache or
    override the FastAPI dependency."""
    return Settings()
