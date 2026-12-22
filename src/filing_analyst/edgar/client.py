"""A polite, cached HTTP client for SEC EDGAR.

Three concerns, deliberately kept separate so each can be tested on its own:

``RateLimiter``
    Enforces a minimum interval between requests. The clock and sleep function
    are injectable, so the tests verify the pacing arithmetic without actually
    sleeping.

``ResponseCache``
    Content-addressed on-disk cache. Documents under ``/Archives/`` are
    immutable once filed, so they are cached indefinitely; the submissions
    index changes as a company files, so callers pass a TTL for it. Only 200
    responses are ever written, so a transient error never poisons the cache.

``EdgarClient``
    Ties them together and adds bounded retries with exponential backoff,
    honouring ``Retry-After`` when the SEC sends it.

The caching is not an optimisation detail: re-running ingestion during
development would otherwise hammer a public service for bytes that cannot have
changed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from filing_analyst.config import Settings

log = logging.getLogger(__name__)

#: Status codes worth retrying. 429 is explicit throttling; 5xx is the SEC
#: having a bad moment. Everything else is our fault and retrying is rude.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

#: Upper bound on a single backoff sleep, so a Retry-After of "3600" does not
#: hang an ingest run for an hour.
MAX_BACKOFF_SECONDS = 60.0


class EdgarHTTPError(RuntimeError):
    """A non-retryable HTTP error, or retries exhausted."""

    def __init__(self, url: str, status: int, body_excerpt: str = "") -> None:
        self.url = url
        self.status = status
        self.body_excerpt = body_excerpt
        detail = f": {body_excerpt[:200]}" if body_excerpt else ""
        super().__init__(f"GET {url} returned HTTP {status}{detail}")


class RateLimiter:
    """Allows at most ``rate_per_second`` acquisitions, spaced evenly."""

    def __init__(
        self,
        rate_per_second: float,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be greater than zero")
        self._min_interval = 1.0 / rate_per_second
        self._monotonic = monotonic
        self._sleep = sleep
        self._last_at: float | None = None

    @property
    def min_interval(self) -> float:
        return self._min_interval

    def acquire(self) -> None:
        """Block until the next request is allowed."""
        now = self._monotonic()
        if self._last_at is not None:
            wait = self._min_interval - (now - self._last_at)
            if wait > 0:
                self._sleep(wait)
                now = self._monotonic()
        self._last_at = now


class ResponseCache:
    """Content-addressed cache of successful response bodies."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @staticmethod
    def key_for(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()

    def _paths(self, url: str) -> tuple[Path, Path]:
        key = self.key_for(url)
        folder = self.root / key[:2]
        return folder / f"{key}.body", folder / f"{key}.meta.json"

    def get(self, url: str, *, ttl_seconds: float | None = None) -> bytes | None:
        """Return the cached body, or ``None`` on a miss or an expired entry."""
        body_path, meta_path = self._paths(url)
        if not body_path.exists() or not meta_path.exists():
            return None
        if ttl_seconds is not None:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                fetched_at = float(meta["fetched_at"])
            except (OSError, ValueError, KeyError):
                return None
            if time.time() - fetched_at > ttl_seconds:
                return None
        try:
            return body_path.read_bytes()
        except OSError:
            return None

    def put(self, url: str, body: bytes, *, content_type: str = "") -> None:
        body_path, meta_path = self._paths(url)
        body_path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name first: a half-written cache entry that looks
        # complete is worse than a miss.
        tmp = body_path.with_suffix(".body.tmp")
        tmp.write_bytes(body)
        tmp.replace(body_path)
        meta_path.write_text(
            json.dumps(
                {
                    "url": url,
                    "fetched_at": time.time(),
                    "content_type": content_type,
                    "bytes": len(body),
                },
                indent=2,
            ),
            encoding="utf-8",
        )


class EdgarClient:
    """Fetches EDGAR URLs politely, with caching and bounded retries."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._cache = ResponseCache(settings.cache_dir)
        self._limiter = RateLimiter(settings.requests_per_second, sleep=sleep)
        self._sleep = sleep
        self._http = httpx.Client(
            headers={
                # The SEC asks for an identifying contact address and
                # compressed responses.
                "User-Agent": settings.user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=settings.timeout_seconds,
            transport=transport,
            follow_redirects=True,
        )

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def get(self, url: str, *, ttl_seconds: float | None = None) -> bytes:
        """GET ``url``, returning the body.

        Args:
            url: Absolute SEC URL.
            ttl_seconds: Cache lifetime. ``None`` means the cached copy never
                expires, which is correct for ``/Archives/`` documents. Pass a
                TTL for endpoints that change, such as the submissions index.
        """
        cached = self._cache.get(url, ttl_seconds=ttl_seconds)
        if cached is not None:
            log.debug("cache hit %s", url)
            return cached

        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            self._limiter.acquire()
            try:
                response = self._http.get(url)
            except httpx.TransportError as exc:
                last_error = exc
                self._backoff(attempt, reason=f"transport error: {exc}")
                continue

            if response.status_code == 200:
                body = response.content
                self._cache.put(
                    url, body, content_type=response.headers.get("content-type", "")
                )
                return body

            if response.status_code in RETRYABLE_STATUS:
                last_error = EdgarHTTPError(url, response.status_code)
                self._backoff(
                    attempt,
                    reason=f"HTTP {response.status_code}",
                    retry_after=response.headers.get("retry-after"),
                )
                continue

            raise EdgarHTTPError(url, response.status_code, response.text[:200])

        assert last_error is not None
        if isinstance(last_error, EdgarHTTPError):
            raise last_error
        raise EdgarHTTPError(url, 0, str(last_error))

    def get_json(self, url: str, *, ttl_seconds: float | None = None) -> Any:
        """GET ``url`` and parse it as JSON."""
        body = self.get(url, ttl_seconds=ttl_seconds)
        try:
            return json.loads(body)
        except ValueError as exc:
            raise EdgarHTTPError(url, 200, f"response was not JSON: {exc}") from exc

    def _backoff(
        self, attempt: int, *, reason: str, retry_after: str | None = None
    ) -> None:
        """Sleep before the next attempt."""
        if retry_after:
            try:
                delay = min(float(retry_after), MAX_BACKOFF_SECONDS)
            except ValueError:
                delay = min(2.0**attempt, MAX_BACKOFF_SECONDS)
        else:
            # Exponential with jitter, so concurrent workers do not retry in
            # lockstep and re-trigger the same throttle.
            delay = min(2.0**attempt, MAX_BACKOFF_SECONDS) * (0.5 + random.random() / 2)
        log.warning("retrying after %s (attempt %d, sleeping %.1fs)", reason, attempt + 1, delay)
        self._sleep(delay)
