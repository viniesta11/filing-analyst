from __future__ import annotations

import json

import httpx
import pytest

from filing_analyst.edgar.client import EdgarClient
from filing_analyst.edgar.submissions import (
    CompanyNotFound,
    Filing,
    list_filings,
    resolve_cik,
)

TICKERS = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corporation"},
}


def recent_block(rows: list[tuple[str, str, str, str, str]]) -> dict:
    """Build EDGAR's column-oriented filings block from row tuples."""
    return {
        "accessionNumber": [row[0] for row in rows],
        "form": [row[1] for row in rows],
        "filingDate": [row[2] for row in rows],
        "reportDate": [row[3] for row in rows],
        "primaryDocument": [row[4] for row in rows],
    }


ROWS = [
    ("0000320193-25-000073", "10-K", "2025-10-31", "2025-09-27", "aapl-20250927.htm"),
    ("0000320193-25-000050", "10-Q", "2025-08-01", "2025-06-28", "aapl-20250628.htm"),
    ("0000320193-24-000123", "10-K", "2024-11-01", "2024-09-28", "aapl-20240928.htm"),
    ("0000320193-24-000080", "8-K", "2024-08-01", "", "aapl-8k.htm"),
]

OLDER_ROWS = [
    ("0000320193-23-000106", "10-K", "2023-11-03", "2023-09-30", "aapl-20230930.htm"),
]


def make_client(settings, clock, *, pages: list[dict] | None = None, files=None):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(200, content=json.dumps(TICKERS).encode())
        if "CIK0000320193.json" in url:
            body = {
                "name": "Apple Inc.",
                "filings": {"recent": recent_block(ROWS), "files": files or []},
            }
            return httpx.Response(200, content=json.dumps(body).encode())
        if "CIK0000000000.json" in url:
            return httpx.Response(200, content=json.dumps({"name": "", "filings": {}}).encode())
        if url.endswith("CIK0000320193-submissions-001.json"):
            return httpx.Response(
                200, content=json.dumps(recent_block(OLDER_ROWS)).encode()
            )
        return httpx.Response(404)

    return EdgarClient(settings, transport=httpx.MockTransport(handler), sleep=clock.sleep)


# --- ticker resolution -------------------------------------------------------


def test_resolve_cik(settings, clock):
    with make_client(settings, clock) as client:
        assert resolve_cik(client, "AAPL") == (320193, "Apple Inc.")


def test_resolve_cik_is_case_insensitive(settings, clock):
    with make_client(settings, clock) as client:
        assert resolve_cik(client, " aapl ")[0] == 320193


def test_unknown_ticker_raises(settings, clock):
    with make_client(settings, clock) as client:
        with pytest.raises(CompanyNotFound):
            resolve_cik(client, "NOTREAL")


def test_empty_ticker_raises(settings, clock):
    with make_client(settings, clock) as client:
        with pytest.raises(CompanyNotFound):
            resolve_cik(client, "   ")


# --- filing discovery --------------------------------------------------------


def test_only_requested_forms_are_returned(settings, clock):
    with make_client(settings, clock) as client:
        filings = list_filings(client, 320193, forms=("10-K",), limit=10)
    assert [f.form for f in filings] == ["10-K", "10-K"]


def test_amendments_are_not_included_implicitly(settings, clock):
    """'10-K' must not match '10-K/A' — an amendment is a different document."""
    with make_client(settings, clock) as client:
        filings = list_filings(client, 320193, forms=("10-K",), limit=10)
    assert all(f.form == "10-K" for f in filings)


def test_limit_is_respected(settings, clock):
    with make_client(settings, clock) as client:
        assert len(list_filings(client, 320193, forms=("10-K", "10-Q"), limit=2)) == 2


def test_since_filters_by_filing_date(settings, clock):
    with make_client(settings, clock) as client:
        filings = list_filings(client, 320193, forms=("10-K",), limit=10, since="2025-01-01")
    assert [f.filing_date for f in filings] == ["2025-10-31"]


def test_older_filings_are_followed_into_overflow_pages(settings, clock):
    """Stopping at 'recent' returns a short list that looks like a full one."""
    files = [{"name": "CIK0000320193-submissions-001.json"}]
    with make_client(settings, clock, files=files) as client:
        filings = list_filings(client, 320193, forms=("10-K",), limit=10)
    assert [f.report_date for f in filings] == ["2025-09-27", "2024-09-28", "2023-09-30"]


def test_no_filings_returns_empty_list(settings, clock):
    with make_client(settings, clock) as client:
        assert list_filings(client, 0, forms=("10-K",)) == []


def test_malformed_accession_rows_are_skipped(settings, clock):
    """A corrupt row is dropped rather than turned into an unfetchable URL."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "name": "Test Co",
            "filings": {
                "recent": recent_block(
                    [
                        ("not-an-accession", "10-K", "2025-01-01", "2024-12-31", "a.htm"),
                        ("0000320193-25-000073", "10-K", "2025-10-31", "2025-09-27", "b.htm"),
                    ]
                )
            },
        }
        return httpx.Response(200, content=json.dumps(body).encode())

    with EdgarClient(
        settings, transport=httpx.MockTransport(handler), sleep=clock.sleep
    ) as client:
        filings = list_filings(client, 320193, forms=("10-K",), limit=10)
    assert [f.primary_document for f in filings] == ["b.htm"]


def test_short_columns_do_not_misalign_rows(settings, clock):
    """Parallel arrays of different lengths must not shift fields across rows."""

    def handler(request: httpx.Request) -> httpx.Response:
        block = recent_block(ROWS)
        block["primaryDocument"] = block["primaryDocument"][:1]  # truncated column
        return httpx.Response(
            200,
            content=json.dumps({"name": "Apple Inc.", "filings": {"recent": block}}).encode(),
        )

    with EdgarClient(
        settings, transport=httpx.MockTransport(handler), sleep=clock.sleep
    ) as client:
        filings = list_filings(client, 320193, forms=("10-K", "10-Q", "8-K"), limit=10)
    assert len(filings) == 1
    assert filings[0].accession == "0000320193-25-000073"


# --- citation identity --------------------------------------------------------


def test_document_and_index_urls():
    filing = Filing(
        cik=320193,
        company="Apple Inc.",
        form="10-K",
        accession="0000320193-25-000073",
        filing_date="2025-10-31",
        report_date="2025-09-27",
        primary_document="aapl-20250927.htm",
    )
    assert filing.accession_compact == "000032019325000073"
    assert filing.document_url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019325000073/"
        "aapl-20250927.htm"
    )
    assert filing.index_url.endswith("0000320193-25-000073-index.htm")
    assert filing.fiscal_label == "10-K 2025-09-27"
