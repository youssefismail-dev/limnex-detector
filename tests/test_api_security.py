"""
tests/test_api_security.py

API-key security primitives (api/security.py): salted hashing, the key store's
constant-time verification, scope logic, disabled/expired handling.

Run with: pytest tests/test_api_security.py
"""


from limnex_detector.api.security import (
    SCOPE_ADMIN,
    SCOPE_EXPLAIN_FULL,
    SCOPE_PREDICT,
    KeyStore,
    Principal,
    generate_key,
    hash_key,
)


def test_hash_is_salted_and_deterministic():
    assert hash_key("secret", "00ff") == hash_key("secret", "00ff")
    assert hash_key("secret", "00ff") != hash_key("secret", "aa11")   # salt matters
    assert hash_key("secret", "00ff") != hash_key("other", "00ff")


def test_generate_key_record_verifies():
    plaintext, record = generate_key("k1", "svc", [SCOPE_PREDICT])
    assert record["hash"] != plaintext                    # never stores plaintext
    store = KeyStore([record])
    principal = store.verify(plaintext)
    assert principal is not None and principal.key_id == "k1"
    assert principal.has_scope(SCOPE_PREDICT)


def test_wrong_key_rejected():
    _, record = generate_key("k1", "svc", [SCOPE_PREDICT])
    assert KeyStore([record]).verify("not-the-key") is None
    assert KeyStore([record]).verify("") is None


def test_disabled_key_rejected():
    plaintext, record = generate_key("k1", "svc", [SCOPE_PREDICT])
    record["enabled"] = False
    assert KeyStore([record]).verify(plaintext) is None


def test_expired_key_rejected():
    plaintext, record = generate_key("k1", "svc", [SCOPE_PREDICT],
                                     expires_at="2000-01-01T00:00:00+00:00")
    assert KeyStore([record]).verify(plaintext) is None


def test_scopes_resolved():
    plaintext, record = generate_key("k1", "svc", [SCOPE_PREDICT, SCOPE_EXPLAIN_FULL])
    p = KeyStore([record]).verify(plaintext)
    assert p.has_scope(SCOPE_PREDICT) and p.has_scope(SCOPE_EXPLAIN_FULL)


def test_admin_scope_is_wildcard():
    p = Principal("k", "n", frozenset({SCOPE_ADMIN}))
    assert p.has_scope(SCOPE_PREDICT) and p.has_scope(SCOPE_EXPLAIN_FULL)


def test_predict_only_key_lacks_explain_full():
    plaintext, record = generate_key("k1", "svc", [SCOPE_PREDICT])
    p = KeyStore([record]).verify(plaintext)
    assert p.has_scope(SCOPE_PREDICT)
    assert not p.has_scope(SCOPE_EXPLAIN_FULL)
