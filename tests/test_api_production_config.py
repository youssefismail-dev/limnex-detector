"""
tests/test_api_production_config.py

Production configuration hardening (V2 roadmap P5/P6).

The rule these pin: a setting that is convenient in development and dangerous
in public must resolve SAFELY unless someone opts out on purpose. Getting this
backwards is how services ship with interactive docs on a public endpoint.

Run with: pytest tests/test_api_production_config.py
"""

import pytest

from limnex_detector.api.config import Settings
from limnex_detector.api.main import create_app


class _FakeScorer:
    """Stands in for the real ensemble so no weights are loaded."""
    model_version = "v3.6"

    def score(self, *args, **kwargs):  # pragma: no cover - never called here
        raise AssertionError("scoring not expected in a config test")


def _routes(app):
    return {getattr(r, "path", "") for r in app.routes}


# --- docs resolution ---------------------------------------------------- #

def test_docs_served_in_development_by_default():
    assert Settings().serve_docs is True


def test_docs_off_in_production_by_default():
    # The default is None ("decide from environment"), NOT True — an operator
    # who sets nothing must still get the safe outcome.
    settings = Settings(environment="production")
    assert settings.docs_enabled is None
    assert settings.serve_docs is False


def test_docs_can_be_forced_on_in_production():
    # Safe-by-default, not safe-by-force: an explicit choice still wins.
    assert Settings(environment="production", docs_enabled=True).serve_docs is True


def test_docs_can_be_forced_off_in_development():
    assert Settings(docs_enabled=False).serve_docs is False


def test_production_app_does_not_mount_docs_routes():
    app = create_app(Settings(environment="production", warm_up=False),
                     scorer=_FakeScorer())
    assert "/docs" not in _routes(app)
    assert "/redoc" not in _routes(app)


def test_development_app_mounts_docs_routes():
    app = create_app(Settings(warm_up=False), scorer=_FakeScorer())
    assert "/docs" in _routes(app)


# --- fatal misconfiguration --------------------------------------------- #

def test_wildcard_origin_with_credentials_is_refused():
    """A genuine vulnerability, not a preference.

    '*' plus credentialed CORS would let any site on the internet make
    authenticated requests on a user's behalf. Browsers reject the pairing,
    but proxies and non-browser clients do not — so the service must refuse
    to start rather than rely on the client to protect us.
    """
    unsafe = Settings(cors_allow_origins=["*"], cors_allow_credentials=True)
    with pytest.raises(ValueError, match="Unsafe CORS"):
        unsafe.check_production()


def test_unsafe_cors_prevents_the_app_from_being_built():
    unsafe = Settings(environment="production", cors_allow_origins=["*"],
                      cors_allow_credentials=True, warm_up=False)
    with pytest.raises(ValueError, match="Unsafe CORS"):
        create_app(unsafe, scorer=_FakeScorer())


def test_wildcard_origin_is_fine_without_credentials():
    Settings(cors_allow_origins=["*"], cors_allow_credentials=False).check_production()


# --- non-fatal warnings -------------------------------------------------- #

def test_development_produces_no_warnings():
    assert Settings().production_warnings() == []


def test_production_warns_about_shared_anonymous_rate_limit():
    """auth_enabled=False means every caller shares one bucket.

    The rate-limit key is `principal.key_id` (api/dependencies.py), which is
    the constant "anonymous" when auth is off — so the per-minute limit is
    global across the whole internet and one client can exhaust it for
    everyone. Warned, not fatal: running open is a legitimate product choice.
    """
    warnings = Settings(environment="production").production_warnings()
    assert any("anonymous" in w for w in warnings)


def test_production_warns_about_leftover_localhost_origins():
    warnings = Settings(environment="production").production_warnings()
    assert any("localhost" in w for w in warnings)


def test_a_correctly_configured_production_service_is_silent():
    clean = Settings(
        environment="production",
        auth_enabled=True,
        cors_allow_origins=["https://app.example.com"],
    )
    assert clean.production_warnings() == []
    clean.check_production()
