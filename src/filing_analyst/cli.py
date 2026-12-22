"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from filing_analyst.config import ConfigError, Settings
from filing_analyst.edgar.client import EdgarClient, EdgarHTTPError
from filing_analyst.edgar.submissions import (
    CompanyNotFound,
    Filing,
    fetch_document,
    list_filings,
    resolve_cik,
)
from filing_analyst.parse.html import to_text
from filing_analyst.parse.sections import split_items

log = logging.getLogger("filing_analyst")


def _load_dotenv() -> None:
    """Load .env if python-dotenv is available. Absence is not an error."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="filing-analyst",
        description="Cited question answering over SEC filings.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    subcommands = parser.add_subparsers(dest="command", required=True)

    ingest = subcommands.add_parser(
        "ingest", help="download filings for a ticker and split them into items"
    )
    ingest.add_argument("--ticker", required=True, help="e.g. AAPL")
    ingest.add_argument(
        "--forms",
        default="10-K",
        help="comma-separated form types, exact match (default: 10-K)",
    )
    ingest.add_argument("--limit", type=int, default=3, help="how many filings (default: 3)")
    ingest.add_argument("--since", default=None, help="only filings on or after YYYY-MM-DD")
    ingest.add_argument(
        "--out", default="data/raw", help="output directory (default: data/raw)"
    )

    inspect = subcommands.add_parser(
        "sections", help="summarise the items parsed out of an ingested filing"
    )
    inspect.add_argument("path", help="path to an ingested .json file")

    return parser


def main(argv: list[str] | None = None) -> int:
    # Filings are full of curly quotes and em-dashes. The Windows console
    # defaults to cp1252, which renders them as replacement characters and makes
    # correctly-decoded text look corrupted.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "ingest":
        return _ingest(args)
    if args.command == "sections":
        return _sections(args)
    return 2


def _ingest(args: argparse.Namespace) -> int:
    _load_dotenv()
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    forms = tuple(form.strip() for form in args.forms.split(",") if form.strip())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with EdgarClient(settings) as client:
        try:
            cik, name = resolve_cik(client, args.ticker)
        except CompanyNotFound as exc:
            print(f"{exc}", file=sys.stderr)
            return 1
        log.info("%s -> CIK %d (%s)", args.ticker.upper(), cik, name)

        filings = list_filings(
            client, cik, forms=forms, limit=args.limit, since=args.since
        )
        if not filings:
            print(
                f"no {'/'.join(forms)} filings found for {args.ticker.upper()}",
                file=sys.stderr,
            )
            return 1
        log.info("found %d filing(s)", len(filings))

        written = 0
        for filing in filings:
            try:
                raw = fetch_document(client, filing)
            except EdgarHTTPError as exc:
                log.error("skipping %s: %s", filing.accession, exc)
                continue
            path = _write_filing(out_dir, filing, raw)
            written += 1
            print(f"wrote {path}")

    return 0 if written else 1


def _write_filing(out_dir: Path, filing: Filing, raw: bytes) -> Path:
    text = to_text(raw)
    sections = split_items(text)
    stubs = [section.key for section in sections if section.is_stub]
    if stubs:
        # Visible rather than silent: a stub usually means the heading matched
        # a contents entry and the real section was missed.
        log.warning("%s: short sections %s", filing.accession, ", ".join(stubs))

    payload = {
        "cik": filing.cik,
        "company": filing.company,
        "form": filing.form,
        "accession": filing.accession,
        "filing_date": filing.filing_date,
        "report_date": filing.report_date,
        "document_url": filing.document_url,
        "index_url": filing.index_url,
        "characters": len(text),
        "sections": [
            {
                "key": section.key,
                "item": section.item,
                "part": section.part,
                "title": section.title,
                "characters": len(section.text),
                "text": section.text,
            }
            for section in sections
        ],
    }
    path = out_dir / f"{filing.cik}_{filing.form.replace('/', '-')}_{filing.accession}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _sections(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        print(f"no such file: {path}", file=sys.stderr)
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"{payload['company']} — {payload['form']} filed {payload['filing_date']}")
    print(f"{payload['characters']:,} characters of text, {len(payload['sections'])} items\n")
    print(f"{'ITEM':<8} {'CHARS':>10}  TITLE")
    for section in payload["sections"]:
        flag = "  <-- short" if section["characters"] < 200 else ""
        print(f"{section['key']:<8} {section['characters']:>10,}  {section['title'][:60]}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
