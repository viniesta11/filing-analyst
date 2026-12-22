"""Command line entry point."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import os
import sys
from pathlib import Path

from filing_analyst.chunking import (
    DEFAULT_CHUNK_CHARS,
    DEFAULT_OVERLAP_CHARS,
    chunk_filing,
)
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

    index = subcommands.add_parser(
        "index", help="chunk and embed ingested filings into a searchable index"
    )
    index.add_argument("--raw", default="data/raw", help="ingested filings directory")
    index.add_argument("--out", default="data/index", help="where to write the index")
    index.add_argument(
        "--items", default=None, help="restrict to these items, e.g. 1A,7,7A"
    )
    index.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    index.add_argument("--overlap-chars", type=int, default=DEFAULT_OVERLAP_CHARS)

    search = subcommands.add_parser("search", help="query the index")
    search.add_argument("question", help="the question, quoted")
    search.add_argument("--index", default="data/index")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--items", default=None, help="restrict to these items")
    search.add_argument("--chars", type=int, default=300, help="excerpt length")
    _add_retriever_flags(search)

    evaluate_cmd = subcommands.add_parser(
        "eval", help="score retrieval against the golden set"
    )
    evaluate_cmd.add_argument("--index", default="data/index")
    evaluate_cmd.add_argument("--golden", default="eval/golden.jsonl")
    evaluate_cmd.add_argument(
        "-k", type=int, action="append", default=None, help="repeatable, e.g. -k 1 -k 5"
    )
    evaluate_cmd.add_argument("--json", action="store_true", help="machine-readable output")
    evaluate_cmd.add_argument(
        "--no-validate", action="store_true", help="skip the golden-set sanity check"
    )
    evaluate_cmd.add_argument(
        "--compare",
        action="store_true",
        help="score every retriever side by side instead of just one",
    )
    evaluate_cmd.add_argument(
        "--answers",
        action="store_true",
        help="score generation instead of retrieval (needs ANTHROPIC_API_KEY)",
    )
    _add_retriever_flags(evaluate_cmd)

    ask = subcommands.add_parser(
        "ask", help="answer a question with citations (needs ANTHROPIC_API_KEY)"
    )
    ask.add_argument("question", help="the question, quoted")
    ask.add_argument("--index", default="data/index")
    ask.add_argument("-k", type=int, default=8, help="excerpts to retrieve")
    ask.add_argument("--items", default=None, help="restrict to these items")
    ask.add_argument(
        "--show-dropped",
        action="store_true",
        help="also print the claims the verifier cut, and why",
    )
    _add_retriever_flags(ask)

    gate = subcommands.add_parser(
        "gate",
        help="fail if retrieval quality regressed against recorded thresholds",
    )
    gate.add_argument("--index", default="data/index")
    gate.add_argument("--golden", default="eval/golden.jsonl")
    gate.add_argument("--thresholds", default="eval/thresholds.json")
    gate.add_argument(
        "--record",
        action="store_true",
        help="write the current numbers as the new baseline instead of checking",
    )
    gate.add_argument(
        "--slack-questions",
        type=float,
        default=1.0,
        help=(
            "how many questions of regression to tolerate (default: 1). "
            "The tolerance is expressed in questions, not percent, because "
            "the metric cannot move in smaller steps than one question."
        ),
    )
    _add_retriever_flags(gate)

    return parser


def _add_retriever_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--retriever",
        choices=("dense", "lexical", "hybrid"),
        default="hybrid",
        help="retrieval strategy (default: hybrid)",
    )
    parser.add_argument(
        "--fusion",
        choices=("rrf", "weighted"),
        default="rrf",
        help="how hybrid combines the two rankings (default: rrf)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="weight on the dense arm for --fusion weighted (default: 0.5)",
    )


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
    if args.command == "index":
        return _index(args)
    if args.command == "search":
        return _search(args)
    if args.command == "eval":
        return _eval(args)
    if args.command == "ask":
        return _ask(args)
    if args.command == "gate":
        return _gate(args)
    return 2


GATE_DEPTHS = (1, 5, 10)


def _corpus_fingerprint(store, questions) -> dict:
    """Identify the corpus the numbers were measured on.

    Comparing a score measured on one corpus against a baseline recorded on
    another is not a regression check, it is a category error: the gate would
    report a quality drop when all that changed was the filings indexed. The
    gate refuses that comparison rather than explaining a red build wrongly.
    """
    accessions = sorted({chunk.accession for chunk in store.chunks})
    return {
        "chunks": len(store.chunks),
        "accessions": accessions,
        "questions": len(list(questions)),
    }


def _gate_metrics(retriever, questions) -> tuple[dict, int]:
    from filing_analyst.evaluation import evaluate

    reports = {depth: evaluate(retriever, questions, k=depth) for depth in GATE_DEPTHS}
    metrics = {}
    for depth in GATE_DEPTHS:
        metrics[f"phrase_recall_at_{depth}"] = reports[depth].phrase_recall
    metrics["section_recall_at_10"] = reports[10].section_recall
    metrics["mrr_at_10"] = reports[10].mean_reciprocal_rank
    return metrics, reports[GATE_DEPTHS[0]].graded


def _gate(args: argparse.Namespace) -> int:
    _load_dotenv()
    from filing_analyst.evaluation import load_golden

    store = _load_index(args.index)
    if store is None:
        return 1

    golden_path = Path(args.golden)
    if not golden_path.exists():
        print(f"no golden set at {golden_path}", file=sys.stderr)
        return 1
    questions = load_golden(golden_path)

    retriever = _make_retriever(store, args)
    metrics, graded = _gate_metrics(retriever, questions)
    fingerprint = _corpus_fingerprint(store, questions)

    # The golden set has a finite number of questions, so every recall figure
    # moves in steps of 1/graded and nothing finer is measurable. A tolerance
    # tighter than one question would fail on noise the harness cannot even
    # represent; one expressed in percent silently becomes exactly that as the
    # golden set grows.
    slack = args.slack_questions / graded if graded else 0.0

    payload = {
        "recorded_at": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "retriever": args.retriever
        + (f"/{args.fusion}" if args.retriever == "hybrid" else ""),
        "graded_questions": graded,
        "corpus": fingerprint,
        "metrics": {name: round(value, 4) for name, value in metrics.items()},
    }

    thresholds_path = Path(args.thresholds)
    if args.record:
        thresholds_path.parent.mkdir(parents=True, exist_ok=True)
        thresholds_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        print(f"\nrecorded to {thresholds_path}")
        return 0

    if not thresholds_path.is_file():
        print(
            f"no thresholds at {thresholds_path}. "
            "Run `filing-analyst gate --record` first.",
            file=sys.stderr,
        )
        return 1

    recorded = json.loads(thresholds_path.read_text(encoding="utf-8"))
    if recorded.get("corpus") != fingerprint:
        print("corpus mismatch: these numbers were measured on a different index.", file=sys.stderr)
        print(f"  recorded: {recorded.get('corpus')}", file=sys.stderr)
        print(f"  measured: {fingerprint}", file=sys.stderr)
        print("Re-record the baseline instead of comparing across corpora.", file=sys.stderr)
        return 1

    regressed = []
    rows = []
    for name, value in metrics.items():
        limit = recorded["metrics"].get(name)
        if limit is None:
            rows.append((name, None, value, "new"))
            continue
        ok = value >= limit - slack - 1e-9
        rows.append((name, limit, value, "ok" if ok else "REGRESSED"))
        if not ok:
            regressed.append(name)

    width = max(len(name) for name, *_ in rows)
    print(f"{'metric':<{width}}  {'recorded':>9}  {'measured':>9}  verdict")
    for name, limit, value, verdict in rows:
        shown = f"{limit:.4f}" if limit is not None else "-"
        print(f"{name:<{width}}  {shown:>9}  {value:>9.4f}  {verdict}")
    print(
        f"\ntolerance: {args.slack_questions:g} question(s) of {graded} "
        f"= {slack:.1%}"
    )

    if regressed:
        print(
            f"\n{len(regressed)} metric(s) regressed: {', '.join(regressed)}",
            file=sys.stderr,
        )
        return 1
    print("\nall gates pass")
    return 0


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


def _parse_items(raw: str | None) -> tuple[str, ...] | None:
    if not raw:
        return None
    return tuple(item.strip().upper() for item in raw.split(",") if item.strip())


def _build_embedder(model_name: str):
    """Load the local embedding model, with a usable message if torch is absent."""
    from filing_analyst.embeddings import SentenceTransformerEmbedder

    try:
        return SentenceTransformerEmbedder(model_name)
    except ImportError as exc:
        raise SystemExit(
            "the embedding model needs the optional 'rag' extras: "
            'pip install -e ".[rag]"'
        ) from exc


def _index(args: argparse.Namespace) -> int:
    _load_dotenv()
    from filing_analyst.store import NumpyStore

    raw_dir = Path(args.raw)
    paths = sorted(raw_dir.glob("*.json"))
    if not paths:
        print(f"no ingested filings in {raw_dir} — run 'ingest' first", file=sys.stderr)
        return 1

    items = _parse_items(args.items)
    chunks = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        produced = chunk_filing(
            payload,
            chunk_chars=args.chunk_chars,
            overlap_chars=args.overlap_chars,
            items=items,
        )
        log.info("%s -> %d chunks", path.name, len(produced))
        chunks.extend(produced)

    if not chunks:
        print("no chunks produced", file=sys.stderr)
        return 1

    settings_model = os.environ.get("EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5"
    embedder = _build_embedder(settings_model)
    log.info("embedding %d chunks with %s", len(chunks), embedder.name)
    vectors = embedder.encode([chunk.embed_text for chunk in chunks])

    store = NumpyStore(embedder.dimension, embedder_name=embedder.name)
    store.add(chunks, vectors)
    store.save(Path(args.out))

    sections = {chunk.section_key for chunk in chunks}
    longest = max(len(chunk.text) for chunk in chunks)
    mean = sum(len(chunk.text) for chunk in chunks) // len(chunks)
    print(
        f"indexed {len(chunks)} chunks from {len(paths)} filing(s), "
        f"{len(sections)} sections, mean {mean} chars, longest {longest} -> {args.out}"
    )
    return 0


def _load_index(path: str):
    from filing_analyst.store import NumpyStore

    directory = Path(path)
    if not (directory / "index.json").exists():
        print(f"no index at {directory} — run 'index' first", file=sys.stderr)
        return None
    return NumpyStore.load(directory)


def _make_retriever(store, args: argparse.Namespace, kind: str | None = None):
    """Build the requested retriever.

    The dense arm needs the embedding model; the lexical arm does not, so a
    lexical-only run stays free of torch entirely.
    """
    from filing_analyst.retrieval import DenseRetriever, HybridRetriever, LexicalRetriever

    kind = kind or args.retriever
    if kind == "lexical":
        return LexicalRetriever(store.chunks)

    embedder = _build_embedder(store.embedder_name or "BAAI/bge-small-en-v1.5")
    dense = DenseRetriever(store, embedder)
    if kind == "dense":
        return dense
    return HybridRetriever(
        dense,
        LexicalRetriever(store.chunks),
        method=getattr(args, "fusion", "rrf"),
        alpha=getattr(args, "alpha", 0.5),
    )


def _search(args: argparse.Namespace) -> int:
    _load_dotenv()
    from filing_analyst.retrieval import Scope

    store = _load_index(args.index)
    if store is None:
        return 1

    retriever = _make_retriever(store, args)
    items = _parse_items(args.items)
    scope = Scope(items=frozenset(items)) if items else None

    hits = retriever.search(args.question, k=args.k, scope=scope)
    if not hits:
        print("no results")
        return 0

    for hit in hits:
        excerpt = " ".join(hit.chunk.text.split())[: args.chars]
        print(f"\n[{hit.rank}] {hit.score:.3f}  {hit.citation}")
        print(f"      {hit.chunk.index_url}")
        print(f"      {excerpt}...")
    return 0


def _eval(args: argparse.Namespace) -> int:
    _load_dotenv()
    from filing_analyst.evaluation import evaluate, load_golden, validate_golden

    store = _load_index(args.index)
    if store is None:
        return 1

    golden_path = Path(args.golden)
    if not golden_path.exists():
        print(f"no golden set at {golden_path}", file=sys.stderr)
        return 1
    questions = load_golden(golden_path)

    if not args.no_validate:
        corpus = "\n".join(chunk.text for chunk in store.chunks)
        problems = validate_golden(questions, corpus)
        if problems:
            # A bad golden set reads as a retriever failure, so it fails here
            # instead of quietly lowering the score.
            print("golden set is inconsistent with the corpus:", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1

    if args.answers:
        # -k is repeatable for retrieval depths; generation takes one value.
        args.k = (args.k or [8])[-1]
        return _eval_answers(store, args, questions)

    depths = sorted(set(args.k or [1, 3, 5, 10]))

    if args.compare:
        return _eval_compare(store, args, questions, depths)

    retriever = _make_retriever(store, args)
    reports = {depth: evaluate(retriever, questions, k=depth) for depth in depths}

    if args.json:
        print(json.dumps({str(d): r.as_dict() for d, r in reports.items()}, indent=2))
        return 0

    first = reports[depths[0]]
    label = args.retriever + (f"/{args.fusion}" if args.retriever == "hybrid" else "")
    print(
        f"{len(store)} chunks indexed | retriever: {label} | {first.graded} graded "
        f"questions, {first.skipped_unanswerable} unanswerable held back "
        f"for the refusal stage\n"
    )
    print(f"{'k':>4}  {'section recall':>14}  {'phrase recall':>13}  {'MRR':>6}  {'P@k':>6}")
    for depth in depths:
        report = reports[depth]
        print(
            f"{depth:>4}  {report.section_recall:>13.1%}  {report.phrase_recall:>12.1%}  "
            f"{report.mean_reciprocal_rank:>6.3f}  {report.precision_at_k:>6.3f}"
        )

    deepest = reports[depths[-1]]
    if deepest.misses:
        print(f"\nnot retrieved at k={depths[-1]} ({len(deepest.misses)}):")
        for miss in deepest.misses:
            print(f"  {miss.question.id}  {miss.question.question[:66]}")
            print(f"            wanted: {miss.question.must_contain}")
    else:
        print(f"\nevery answer span retrieved at k={depths[-1]}")
    return 0


def _build_pipeline(store, args: argparse.Namespace):
    """Assemble the answer pipeline, or exit with a usable message."""
    from filing_analyst.generation import AnthropicClient
    from filing_analyst.pipeline import Answerer, AnswerPipeline, Verifier

    try:
        client = AnthropicClient()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    answerer_model = os.environ.get("ANSWERER_MODEL") or "claude-sonnet-5-5"
    verifier_model = os.environ.get("VERIFIER_MODEL") or "claude-sonnet-5-5"
    return AnswerPipeline(
        _make_retriever(store, args),
        Answerer(client, answerer_model),
        Verifier(client, verifier_model),
        k=args.k,
    )


def _ask(args: argparse.Namespace) -> int:
    _load_dotenv()
    from filing_analyst.generation import load_price_table
    from filing_analyst.retrieval import Scope

    store = _load_index(args.index)
    if store is None:
        return 1

    pipeline = _build_pipeline(store, args)
    items = _parse_items(args.items)
    scope = Scope(items=frozenset(items)) if items else None
    answer = pipeline.answer(args.question, scope=scope, k=args.k)

    print(f"\nQ: {args.question}\n")
    if answer.refused:
        print(f"REFUSED: {answer.refusal_reason}")
    else:
        print(answer.text)
        print("\nSources:")
        for citation in answer.citations:
            print(f"  - {citation}")

    dropped = answer.dropped_claims
    if dropped and (args.show_dropped or answer.refused):
        print(f"\nCut by the verifier ({len(dropped)}):")
        for claim in dropped:
            print(f"  [{claim.verdict}] {claim.text[:90]}")
            if claim.reason:
                print(f"       {claim.reason[:90]}")
    elif dropped:
        print(f"\n({len(dropped)} claim(s) cut by the verifier — --show-dropped to see them)")

    print(f"\n{answer.usage.summary(load_price_table())}")
    return 0


def _eval_answers(store, args: argparse.Namespace, questions) -> int:
    from filing_analyst.evaluation import evaluate_answers
    from filing_analyst.generation import load_price_table

    prices = load_price_table()
    pipeline = _build_pipeline(store, args)
    report = evaluate_answers(pipeline, questions, k=args.k, prices=prices)

    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
        return 0

    print(
        f"\n{report.answerable} answerable + {report.unanswerable} unanswerable "
        f"questions | retriever: {args.retriever} | k={args.k}\n"
    )
    print(f"  grounded answer rate    {report.grounded_rate:>7.1%}   "
          "(answer contains the expected span)")
    print(f"  false refusal rate      {report.false_refusal_rate:>7.1%}   "
          "(refused something answerable)")
    print(f"  correct refusal rate    {report.correct_refusal_rate:>7.1%}   "
          "(refused the unanswerable)")
    print(f"  claims drafted          {report.claims_total:>7}")
    print(f"  claims cut by verifier  {report.claims_dropped:>7}   "
          f"({report.claim_drop_rate:.1%})")
    print(f"  fabricated citations    {report.fabricated_citations:>7}   "
          "(cited an excerpt never retrieved)")
    total = report.input_tokens + report.output_tokens
    per_q = total // max(report.answerable + report.unanswerable, 1)
    cost = f"{report.total_cost:.4f}" if report.total_cost is not None else "unpriced"
    print(f"  tokens                  {total:>7}   ({per_q}/question)")
    print(f"  cost                    {cost:>7}   (set MODEL_PRICES to price it)")

    wrong = [r for r in report.results if r.wrongly_answered]
    if wrong:
        print(f"\nANSWERED THE UNANSWERABLE ({len(wrong)}) — the failure that matters most:")
        for result in wrong:
            print(f"  {result.question.id}  {result.answer.text[:88]}")

    ungrounded = [
        r for r in report.results if not r.question.unanswerable and not r.grounded
    ]
    if ungrounded:
        print(f"\nnot grounded ({len(ungrounded)}):")
        for result in ungrounded:
            state = "refused" if result.answer.refused else "answered"
            print(f"  {result.question.id}  [{state}] {result.question.question[:62]}")
    return 0


def _eval_compare(store, args: argparse.Namespace, questions, depths: list[int]) -> int:
    """Score every retriever on the same golden set, side by side.

    The comparison is the deliverable, not the hybrid number on its own: a
    hybrid score means nothing without the baseline it is supposed to beat, and
    the lexical-only column is what shows whether fusion is actually combining
    two useful signals or just carrying one of them.
    """
    from filing_analyst.evaluation import evaluate
    from filing_analyst.retrieval import HybridRetriever, LexicalRetriever

    dense = _make_retriever(store, args, kind="dense")
    lexical = LexicalRetriever(store.chunks)
    variants = {
        "dense": dense,
        "lexical": lexical,
        "hybrid/rrf": HybridRetriever(dense, lexical, method="rrf"),
        "hybrid/weighted": HybridRetriever(
            dense, lexical, method="weighted", alpha=args.alpha
        ),
    }

    results = {
        name: {depth: evaluate(retriever, questions, k=depth) for depth in depths}
        for name, retriever in variants.items()
    }

    if args.json:
        print(
            json.dumps(
                {
                    name: {str(d): r.as_dict() for d, r in by_depth.items()}
                    for name, by_depth in results.items()
                },
                indent=2,
            )
        )
        return 0

    sample = results["dense"][depths[0]]
    print(
        f"{len(store)} chunks indexed | {sample.graded} graded questions, "
        f"{sample.skipped_unanswerable} unanswerable held back\n"
    )
    print("phrase recall @k  (the honest metric)\n")
    header = "  ".join(f"{('k=' + str(d)):>7}" for d in depths)
    print(f"{'retriever':<18}{header}  {'MRR':>7}")
    for name, by_depth in results.items():
        cells = "  ".join(f"{by_depth[d].phrase_recall:>6.1%}" + " " for d in depths)
        mrr = by_depth[depths[-1]].mean_reciprocal_rank
        print(f"{name:<18}{cells} {mrr:>7.3f}")

    print("\nquestions no retriever found, by variant:")
    for name, by_depth in results.items():
        misses = by_depth[depths[-1]].misses
        ids = ", ".join(m.question.id for m in misses) or "none"
        print(f"  {name:<18} {ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
