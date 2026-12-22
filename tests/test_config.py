from __future__ import annotations

import pytest

from filing_analyst.config import SEC_MAX_RPS, ConfigError, Settings

GOOD_UA = "filing-analyst someone@somewhere.test"


def test_missing_user_agent_is_rejected():
    with pytest.raises(ConfigError, match="EDGAR_USER_AGENT is not set"):
        Settings.from_env({})


def test_example_user_agent_is_rejected():
    """The shipped placeholder must not reach the SEC."""
    with pytest.raises(ConfigError, match="still the example value"):
        Settings.from_env({"EDGAR_USER_AGENT": "filing-analyst you@example.com"})


def test_user_agent_without_contact_is_rejected():
    with pytest.raises(ConfigError, match="no contact address"):
        Settings.from_env({"EDGAR_USER_AGENT": "filing-analyst"})


def test_rps_above_sec_ceiling_is_rejected():
    with pytest.raises(ConfigError, match="exceeds the SEC's published ceiling"):
        Settings.from_env({"EDGAR_USER_AGENT": GOOD_UA, "EDGAR_RPS": str(SEC_MAX_RPS + 1)})


def test_non_numeric_rps_is_rejected():
    with pytest.raises(ConfigError, match="not a number"):
        Settings.from_env({"EDGAR_USER_AGENT": GOOD_UA, "EDGAR_RPS": "fast"})


def test_zero_rps_is_rejected():
    with pytest.raises(ConfigError, match="greater than zero"):
        Settings.from_env({"EDGAR_USER_AGENT": GOOD_UA, "EDGAR_RPS": "0"})


def test_defaults_are_applied():
    resolved = Settings.from_env({"EDGAR_USER_AGENT": GOOD_UA})
    assert resolved.requests_per_second == 8.0
    assert resolved.cache_dir.as_posix().endswith(".cache/edgar")
    assert resolved.anthropic_api_key is None
