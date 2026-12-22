from __future__ import annotations

import json

import httpx
import pytest

from filing_analyst.edgar.client import (
    EdgarClient,
    EdgarHTTPError,
    RateLimiter,
    ResponseCache,
)

URL = "https://data.sec.gov/submissions/CIK0000320193.json"


# --- rate limiting -----------------------------------------------------------


def test_first_acquire_does_not_sleep(clock):
    limiter = RateLimiter(10.0, monotonic=clock.monotonic, sleep=clock.sleep)
    limiter.acquire()
    assert clock.slept == []


def test_back_to_back_acquires_are_spaced(clock):
    limiter = RateLimiter(10.0, monotonic=clock.monotonic, sleep=clock.sleep)
    limiter.acquire()
    limiter.acquire()
    assert clock.slept == pytest.approx([0.1])


def test_no_sleep_when_caller_was_already_slow(clock):
    limiter = RateLimiter(10.0, monotonic=clock.monotonic, sleep=clock.sleep)
    limiter.acquire()
    clock.now += 5.0  # caller did other work
    limiter.acquire()
    assert clock.slept == []


def test_rate_must_be_positive():
    with pytest.raises(ValueError):
        RateLimiter(0)


# --- caching -----------------------------------------------------------------


def test_cache_round_trip(tmp_path):
    cache = ResponseCache(tmp_path)
    assert cache.get(URL) is None
    cache.put(URL, b"payload", content_type="application/json")
    assert cache.get(URL) == b"payload"


def test_cache_entry_expires_against_ttl(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put(URL, b"payload")
    _, meta_path = cache._paths(URL)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fetched_at"] = 0.0  # epoch
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    assert cache.get(URL, ttl_seconds=3600) is None
    assert cache.get(URL) == b"payload", "no TTL means the entry never expires"


def test_cache_keys_differ_per_url(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put(URL, b"a")
    cache.put(URL + "?x=1", b"b")
    assert cache.get(URL) == b"a"
    assert cache.get(URL + "?x=1") == b"b"


# --- client ------------------------------------------------------------------


def _client(settings, handler, clock):
    return EdgarClient(
        settings, transport=httpx.MockTransport(handler), sleep=clock.sleep
    )


def test_declares_the_configured_user_agent(settings, clock):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["user-agent"])
        return httpx.Response(200, content=b"{}")

    with _client(settings, handler, clock) as client:
        client.get(URL)
    assert seen == [settings.user_agent]


def test_second_get_is_served_from_cache(settings, clock):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=b"body")

    with _client(settings, handler, clock) as client:
        assert client.get(URL) == b"body"
        assert client.get(URL) == b"body"
    assert calls["n"] == 1, "the SEC should only have been asked once"


def test_retries_on_429_then_succeeds(settings, clock):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "2"})
        return httpx.Response(200, content=b"ok")

    with _client(settings, handler, clock) as client:
        assert client.get(URL) == b"ok"
    assert attempts["n"] == 2
    assert clock.slept[0] == pytest.approx(2.0), "Retry-After should be honoured"


def test_gives_up_after_max_retries(settings, clock):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with _client(settings, handler, clock) as client:
        with pytest.raises(EdgarHTTPError) as caught:
            client.get(URL)
    assert caught.value.status == 503


def test_does_not_retry_a_404(settings, clock):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(404, text="not found")

    with _client(settings, handler, clock) as client:
        with pytest.raises(EdgarHTTPError):
            client.get(URL)
    assert attempts["n"] == 1, "a 404 is our mistake; retrying it is rude"


def test_failures_are_not_cached(settings, clock):
    statuses = [503, 503, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        status = statuses.pop(0)
        return httpx.Response(status, content=b"good" if status == 200 else b"")

    with _client(settings, handler, clock) as client:
        assert client.get(URL) == b"good"
    assert ResponseCache(settings.cache_dir).get(URL) == b"good"


def test_get_json_rejects_non_json(settings, clock):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>nope</html>")

    with _client(settings, handler, clock) as client:
        with pytest.raises(EdgarHTTPError, match="not JSON"):
            client.get_json(URL)
