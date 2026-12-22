"""Configuration, loaded from the environment.

The SEC requires automated clients to identify themselves with a contact
address, and throttles or blocks those that do not. That makes the user agent a
hard requirement rather than a default: a placeholder value fails loudly at
startup instead of silently getting the caller rate-limited mid-ingest.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

#: Shipped in .env.example. Treated as "not configured".
PLACEHOLDER_FRAGMENTS = ("you@example.com", "change-me", "changeme", "your-email")

#: The SEC's published ceiling. See
#: https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data
SEC_MAX_RPS = 10.0


class ConfigError(RuntimeError):
    """Raised when configuration is missing or unusable."""


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings."""

    user_agent: str
    cache_dir: Path
    requests_per_second: float
    timeout_seconds: float = 30.0
    max_retries: int = 4
    anthropic_api_key: str | None = None
    planner_model: str = "claude-haiku-5-5"
    answerer_model: str = "claude-sonnet-5-5"
    verifier_model: str = "claude-sonnet-5-5"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        """Build settings from ``env`` (defaults to ``os.environ``).

        Raises:
            ConfigError: if ``EDGAR_USER_AGENT`` is absent, still a placeholder,
                or carries no contact address.
        """
        src = os.environ if env is None else env

        ua = (src.get("EDGAR_USER_AGENT") or "").strip()
        if not ua:
            raise ConfigError(
                "EDGAR_USER_AGENT is not set. The SEC requires automated clients to "
                "identify themselves. Copy .env.example to .env and set it to "
                '"filing-analyst <your email>".'
            )
        lowered = ua.lower()
        if any(fragment in lowered for fragment in PLACEHOLDER_FRAGMENTS):
            raise ConfigError(
                f"EDGAR_USER_AGENT is still the example value ({ua!r}). Put a real "
                "contact address in it, or the SEC will throttle this client."
            )
        if "@" not in ua:
            raise ConfigError(
                f"EDGAR_USER_AGENT ({ua!r}) has no contact address. The SEC asks for "
                "a name and an email, e.g. \"filing-analyst someone@somewhere.com\"."
            )

        rps = _positive_float(src, "EDGAR_RPS", default=8.0)
        if rps > SEC_MAX_RPS:
            raise ConfigError(
                f"EDGAR_RPS={rps} exceeds the SEC's published ceiling of "
                f"{SEC_MAX_RPS:g} requests/second. Lower it."
            )

        return cls(
            user_agent=ua,
            cache_dir=Path(src.get("EDGAR_CACHE_DIR") or ".cache/edgar"),
            requests_per_second=rps,
            timeout_seconds=_positive_float(src, "EDGAR_TIMEOUT", default=30.0),
            max_retries=int(_positive_float(src, "EDGAR_MAX_RETRIES", default=4.0)),
            anthropic_api_key=(src.get("ANTHROPIC_API_KEY") or None),
            planner_model=src.get("PLANNER_MODEL") or "claude-haiku-5-5",
            answerer_model=src.get("ANSWERER_MODEL") or "claude-sonnet-5-5",
            verifier_model=src.get("VERIFIER_MODEL") or "claude-sonnet-5-5",
            embedding_model=src.get("EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5",
        )


def _positive_float(src: dict[str, str] | os._Environ, key: str, *, default: float) -> float:
    raw = (src.get(key) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key}={raw!r} is not a number.") from exc
    if value <= 0:
        raise ConfigError(f"{key}={raw!r} must be greater than zero.")
    return value
