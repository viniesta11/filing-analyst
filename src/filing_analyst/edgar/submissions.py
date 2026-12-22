"""Finding filings: ticker to CIK, and CIK to a list of filings.

EDGAR splits a company's filing history across the ``submissions`` endpoint:
``filings.recent`` holds the most recent batch inline, and ``filings.files``
names additional JSON pages for anything older. A company that files frequently
pushes its older 10-Ks out of ``recent``, so asking for five years of annual
reports means following those pages. Stopping at ``recent`` is the quiet bug
here — it returns a plausible-looking short list rather than an error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from filing_analyst.edgar.client import EdgarClient

TICKER_INDEX_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"

#: The submissions index changes whenever a company files, so it is cached for
#: an hour rather than indefinitely.
SUBMISSIONS_TTL_SECONDS = 3600.0
#: The ticker-to-CIK map changes rarely.
TICKER_INDEX_TTL_SECONDS = 86400.0

_ACCESSION_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")


class CompanyNotFound(LookupError):
    """No company matched the given ticker."""


@dataclass(frozen=True)
class Filing:
    """One filing, with enough identity to fetch and to cite."""

    cik: int
    company: str
    form: str
    accession: str
    filing_date: str
    report_date: str | None
    primary_document: str

    @property
    def accession_compact(self) -> str:
        """Accession number without dashes, as the Archives paths use it."""
        return self.accession.replace("-", "")

    @property
    def document_url(self) -> str:
        """Absolute URL of the filing's primary document."""
        return (
            f"{ARCHIVES_BASE}/{self.cik}/{self.accession_compact}/{self.primary_document}"
        )

    @property
    def index_url(self) -> str:
        """Human-readable filing index — the citation a reader can open."""
        return (
            f"{ARCHIVES_BASE}/{self.cik}/{self.accession_compact}/{self.accession}-index.htm"
        )

    @property
    def fiscal_label(self) -> str:
        """Short label for citations, e.g. ``10-K 2025-09-27``."""
        return f"{self.form} {self.report_date or self.filing_date}"


def resolve_cik(client: EdgarClient, ticker: str) -> tuple[int, str]:
    """Map a ticker symbol to ``(cik, company_name)``.

    Raises:
        CompanyNotFound: if the ticker is not in the SEC's index.
    """
    wanted = ticker.strip().upper()
    if not wanted:
        raise CompanyNotFound("no ticker given")

    index = client.get_json(TICKER_INDEX_URL, ttl_seconds=TICKER_INDEX_TTL_SECONDS)
    # Shape: {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...}
    rows = index.values() if isinstance(index, dict) else index
    for row in rows:
        if str(row.get("ticker", "")).upper() == wanted:
            return int(row["cik_str"]), str(row.get("title", "")).strip()
    raise CompanyNotFound(f"ticker {wanted!r} is not in the SEC ticker index")


def list_filings(
    client: EdgarClient,
    cik: int,
    *,
    forms: tuple[str, ...] = ("10-K",),
    limit: int = 5,
    since: str | None = None,
) -> list[Filing]:
    """List a company's filings, newest first.

    Args:
        client: Fetcher.
        cik: Central Index Key.
        forms: Form types to keep, e.g. ``("10-K", "10-Q")``. Matching is exact,
            so an amendment (``10-K/A``) is only included when asked for by name.
        limit: Maximum filings to return.
        since: Optional ``YYYY-MM-DD`` floor on the filing date.

    Returns:
        Up to ``limit`` filings, newest first.
    """
    payload = client.get_json(
        SUBMISSIONS_URL.format(cik=cik), ttl_seconds=SUBMISSIONS_TTL_SECONDS
    )
    company = str(payload.get("name", "")).strip()
    filings_block = payload.get("filings", {}) or {}

    collected: list[Filing] = []
    seen: set[str] = set()

    pages: list[dict] = [filings_block.get("recent", {}) or {}]
    # Older filings live in separate JSON pages, newest page first.
    overflow = filings_block.get("files", []) or []

    page_index = 0
    while True:
        if page_index < len(pages):
            page = pages[page_index]
        elif page_index - len(pages) < len(overflow):
            name = overflow[page_index - len(pages)].get("name")
            if not name:
                break
            page = client.get_json(
                f"https://data.sec.gov/submissions/{name}",
                ttl_seconds=SUBMISSIONS_TTL_SECONDS,
            )
        else:
            break
        page_index += 1

        for filing in _rows(page, cik=cik, company=company):
            if filing.form not in forms:
                continue
            if since and filing.filing_date < since:
                continue
            if filing.accession in seen:
                continue
            seen.add(filing.accession)
            collected.append(filing)
            if len(collected) >= limit:
                return collected

    return collected


def _rows(page: dict, *, cik: int, company: str) -> list[Filing]:
    """Turn EDGAR's column-oriented page into Filing rows.

    The submissions payload stores parallel arrays rather than records, so a
    short column silently misaligns the rest. Zip to the shortest length and
    skip rows missing identity rather than fabricating one.
    """
    accessions = page.get("accessionNumber") or []
    forms = page.get("form") or []
    filing_dates = page.get("filingDate") or []
    report_dates = page.get("reportDate") or []
    documents = page.get("primaryDocument") or []

    count = min(len(accessions), len(forms), len(filing_dates), len(documents))
    out: list[Filing] = []
    for i in range(count):
        accession = str(accessions[i]).strip()
        document = str(documents[i]).strip()
        if not _ACCESSION_RE.match(accession) or not document:
            continue
        report = str(report_dates[i]).strip() if i < len(report_dates) else ""
        out.append(
            Filing(
                cik=cik,
                company=company,
                form=str(forms[i]).strip(),
                accession=accession,
                filing_date=str(filing_dates[i]).strip(),
                report_date=report or None,
                primary_document=document,
            )
        )
    return out


def fetch_document(client: EdgarClient, filing: Filing) -> bytes:
    """Download a filing's primary document.

    Archived documents are immutable once filed, so no TTL is passed: a cached
    copy is as good as a fresh request and costs the SEC nothing.
    """
    return client.get(filing.document_url)
