from __future__ import annotations

from pathlib import Path

import pytest

from filing_analyst.config import Settings


class FakeClock:
    """A monotonic clock that only advances when something sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        user_agent="filing-analyst tests@invalid.test",
        cache_dir=tmp_path / "cache",
        requests_per_second=8.0,
        timeout_seconds=5.0,
        max_retries=3,
    )
