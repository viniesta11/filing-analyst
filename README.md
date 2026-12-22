# filing-analyst

Cited question answering over SEC filings — and, more to the point, an
evaluation harness strict enough to tell when it is wrong.

> **Status: stage 1 of 6.** Ingestion and structure-aware parsing work
> end-to-end against live EDGAR. Chunking, embedding, retrieval, the agent
> pipeline and the evaluation harness are not built yet. This README describes
> what exists and what does not, and says which is which.

## The problem

An analyst covering a listed company has to answer questions like *"how did the
stated supply-chain risks change between FY23 and FY25?"* or *"which segments
drove the revenue change, in the company's own words?"* Today that means
opening three 200-page filings and using Ctrl-F.

The goal is to answer those questions **with a citation to the exact filing,
section and paragraph — and to refuse when the filings do not support an
answer.** The refusal is the product, not a limitation: an analyst who cannot
trust a citation cannot use the tool at all, so an unsupported-but-plausible
answer is worse than no answer.

## What works today

```bash
cp .env.example .env          # then put your own contact address in it
pip install -e ".[dev]"
pytest                        # 54 tests, no network
filing-analyst ingest --ticker AAPL --forms 10-K --limit 2
filing-analyst sections data/raw/320193_10-K_0000320193-25-000079.json
```

Real output from that last command:

```
Apple Inc. — 10-K filed 2025-10-31
212,024 characters of text, 23 items

ITEM          CHARS  TITLE
I.1          16,033  Business
I.1A         68,137  Risk Factors
I.1B              5  Unresolved Staff Comments  <-- short
I.1C          2,678  Cybersecurity
II.7         18,547  Management's Discussion and Analysis
II.8         64,543  Financial Statements and Supplementary Data
III.11          124  Executive Compensation  <-- short
...
```

Every section flagged `short` is legitimately short — `1B` is "None.", `6` is
"[Reserved]", and `11`–`14` are incorporated by reference to the proxy
statement. That is the flag doing its job rather than finding a fault.

## Design decisions, and why

### The table-of-contents trap drove the parser's design

Every 10-K names `Item 1A. Risk Factors` at least twice: once in its contents,
once over the actual section. Matching the first occurrence returns a page
number instead of forty pages of risk disclosure — and **nothing downstream
looks broken.** Retrieval still runs, answers still come back, they are just
empty. A silent failure that produces confident output is the worst kind.

So every heading occurrence is treated as a candidate, each is measured by how
much text it actually governs, and the fattest wins. A contents entry governs
the next contents line; the real heading governs the section.

A 10-Q genuinely reuses item numbers across parts — Part I Item 1 is the
financial statements, Part II Item 1 is legal proceedings — so that case is
detected by both candidates holding real text, and both are kept.

### Section structure is a retrieval filter, not decoration

An analyst's question is almost always scoped to a section. Carrying the item
on every chunk turns that scope into a metadata filter and gives every citation
somewhere real to point. Blind fixed-size chunking throws that away for
nothing.

### Two bugs the tests found that reading the code did not

- **`PART I - FINANCIAL INFORMATION`.** The part regex was anchored to the end
  of the line, so it matched `PART I` but not the form every real quarterly
  report actually uses. Consequence: Part I Item 1 and Part II Item 1 merged
  into one section, losing whichever was shorter.
- **Encoding.** Handing raw bytes to `lxml` lets it guess the charset, and it
  guesses wrong on filings that declare none — a UTF-8 non-breaking space comes
  back as `�`. That mojibake then rides through embedding and into every quoted
  citation, where it is much harder to trace. The charset is now resolved
  explicitly: declared, then UTF-8, then cp1252 (where filings keep their smart
  quotes). cp1252 and latin-1 decode any byte sequence, so they can only be
  tried last.

Both are recorded here because "the tests caught it" is the point of writing
them.

### Being a good citizen of a public service

The SEC publishes a 10 requests/second ceiling and requires automated clients
to identify themselves with a contact address. So:

- `EDGAR_USER_AGENT` is a **hard requirement**. A missing value, the shipped
  placeholder, or anything without a contact address fails at startup rather
  than getting throttled mid-ingest.
- `EDGAR_RPS` defaults to 8 and refuses to be set above 10.
- Filing documents are immutable once filed, so they are cached indefinitely;
  the submissions index changes, so it carries a TTL. Re-running ingestion
  during development costs the SEC nothing.
- Only 200 responses are cached, so a transient error never poisons the cache.
- Retries are bounded, back off exponentially with jitter, and honour
  `Retry-After`.

## Architecture

```
EDGAR ingest ──► section parser ──► chunker ──► embeddings ──► vector store
   (10-K/Q/8-K)    (Item 1A, 7, 8)   (structure-   (local, CPU)   (pluggable)
       ✅                ✅           aware)  ⬜       ⬜              ⬜
                                                         │
  question ──► PLANNER agent ──► RETRIEVER agent ──► VERIFIER agent ──► answer
      ⬜      decomposes into   hybrid search       checks every        + citations
              sub-questions,   (BM25 + dense),     claim against the   (or refusal)
              picks filings     reranks            retrieved text
```

The verifier is the interesting one: it reads the draft answer alongside the
retrieved chunks and marks every claim `supported` or `unsupported`. Anything
unsupported is cut before the user sees it.

## The evaluation harness (not built yet — this is the plan)

Most RAG projects stop at "it answers questions." The intended bar here:

| Metric | Why it is in the gate |
|---|---|
| Citation accuracy | Does the cited paragraph actually contain the claim? |
| Hallucination rate | Unsupported claims per 100 answers |
| Refusal correctness | Does it refuse when it should, and *only* then? |
| Recall@k, MRR | Retrieval quality, separable from generation quality |
| Cost and p95 latency | Per query, tracked per commit |

With regression gates in CI: a prompt change that raises the hallucination rate
fails the build. A single-agent baseline gets measured **before** any agents are
added, so the added complexity has to earn its place.

## Deliberate non-choices

- **No vector database yet.** At the scale this starts from — a handful of
  companies, a few thousand chunks — exact brute-force cosine search is the
  correct answer, and a vector DB would add a dependency and an index-build step
  for no measurable gain. The store goes behind an interface so it can be
  swapped when the numbers say to, not because the acronym is fashionable.
- **No voice, no chat UI, no agent framework beyond what the pipeline needs.**
- **Embeddings run locally on CPU** via sentence-transformers, so retrieval can
  be built and evaluated at zero API cost. Only the answer and verify stages
  need an API key.

## Stack

Python 3.11+, httpx, lxml, numpy, sentence-transformers, Anthropic Claude for
the planner/answerer/verifier, pytest. Built with
[Claude Code](https://claude.com/claude-code).

## Licence

MIT.
