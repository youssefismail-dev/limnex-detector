"""
tests/test_api_rate_limit.py

Overload protection (api/rate_limit.py): the per-key token bucket and the
global concurrency semaphore (the primary guard for a CPU-bound service).

Run with: pytest tests/test_api_rate_limit.py
"""

import pytest

from limnex_detector.api.rate_limit import (
    ConcurrencyLimiter,
    OverloadedError,
    RateLimiter,
    TokenBucket,
)


def test_token_bucket_allows_up_to_capacity_then_denies():
    # Very slow refill -> deterministic within the test's instant.
    bucket = TokenBucket(capacity=3, refill_per_sec=1e-6)
    assert all(bucket.try_consume()[0] for _ in range(3))
    allowed, retry_after = bucket.try_consume()
    assert not allowed and retry_after > 0


def test_rate_limiter_is_per_key():
    limiter = RateLimiter(per_minute=60, burst=2)
    assert limiter.check("a")[0] and limiter.check("a")[0]
    assert not limiter.check("a")[0]          # a exhausted
    assert limiter.check("b")[0]              # b independent


def test_concurrency_limiter_sheds_load_past_capacity():
    limiter = ConcurrencyLimiter(max_slots=1, acquire_timeout=0.0)
    with limiter.slot():
        assert limiter.in_use == 1
        with pytest.raises(OverloadedError):
            with limiter.slot():              # no free slot -> shed
                pass
    assert limiter.in_use == 0                # released on exit


def test_concurrency_capacity_reported():
    assert ConcurrencyLimiter(max_slots=4).capacity == 4


def test_slot_releases_on_exception():
    limiter = ConcurrencyLimiter(max_slots=1, acquire_timeout=0.0)
    with pytest.raises(ValueError):
        with limiter.slot():
            raise ValueError("boom")
    # If the slot leaked, this would raise OverloadedError instead of entering.
    with limiter.slot():
        assert limiter.in_use == 1
