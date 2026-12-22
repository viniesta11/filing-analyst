# filing-analyst

Cited question answering over SEC filings — and, more to the point, an
evaluation harness strict enough to tell when it is wrong.

> **Status: stages 1–2 of 6.** Ingestion, structure-aware parsing, chunking,
> embedding, dense retrieval and the retrieval evaluation harness all work
> end-to-end against live EDGAR. Answer generation, the agent pipeline, hybrid
> search and CI gates are not built yet. This README says which is which, and
> reports the numbers that exist rather than the ones intended.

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

## Results so far

Corpus: Apple's FY2025 and FY2026 10-Ks — 408 chunks, 18 sections. Golden set:
25 questions, every expected phrase verified to exist in the corpus before the
harness is believed. Retrieval is dense-only (`BAAI/bge-small-en-v1.5`, 384-d,
CPU), scored against the 22 answerable questions; the 3 unanswerable ones are
held back for the refusal metrics in the generation stage.

| k | section recall | phrase recall | MRR | P@k |
|---:|---:|---:|---:|---:|
| 1 | 77.3% | 63.6% | 0.636 | 0.636 |
| 3 | 86.4% | 90.9% | 0.758 | 0.409 |
| 5 | 90.9% | **95.5%** | 0.767 | 0.327 |
| 10 | 95.5% | 95.5% | 0.767 | 0.191 |

**Phrase recall is the honest number.** Section recall only asks whether a
retrieved chunk came from the right item, and Item 1A is 68,000 characters —
landing anywhere inside it is weak evidence. Phrase recall asks whether a
retrieved chunk actually contains a span of the answer.

Reproduce with:

```bash
filing-analyst ingest --ticker AAPL --forms 10-K --limit 2
filing-analyst index
filing-analyst eval -k 1 -k 3 -k 5 -k 10
```

### What the one failure is worth

One question never retrieves its answer at any depth: *"Where are most of
Apple's supplier manufacturing and assembly facilities located?"* The target
passage sits at **rank 18 of 193**, and the chunks ranked above it are all
genuinely on-topic — outsourcing partners, custom components, the Cupertino
headquarters. They simply do not contain the fact.

The answer is buried mid-paragraph in a risk factor that is mostly about
international operations and economic conditions, so the sentence
*"...are located outside the U.S."* carries little of that chunk's semantic
weight. A lexical search would have found that string immediately.

That is the case for hybrid retrieval, stated as a measurement rather than an
assumption — which is why the baseline was built first. Dense-only is the
control, and stage 3 now has a number to beat.

## What works today

```bash
cp .env.example .env          # then put your own contact address in it
pip install -e ".[dev,rag]"
pytest                        # 112 tests, no network, no API key
filing-analyst ingest --ticker AAPL --forms 10-K --limit 2
filing-analyst sections data/raw/320193_10-K_0000320193-25-000079.json
filing-analyst index
filing-analyst search "how did Greater China net sales change" -k 5
filing-analyst eval
```

Parsing a real filing:

```
Apple Inc. — 10-K filed 2025-10-31
212,024 characters of text, 23 items

ITEM          CHARS  TITLE
I.1          16,033  Business
I.1A         68,137  Risk Factors
I.1B              5  Unresolved Staff Comments  <-- short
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

### What gets embedded is not what gets quoted

A chunk pulled out of Item 1A loses the fact that it is a risk factor, and out
of a 10-K it loses which company and which year. So the vector is computed over
the chunk prefixed with that provenance, while the stored text stays verbatim.
Prefixing the stored text instead would put synthetic words inside every
quotation — and a citation a reader cannot match against the source document is
not a citation.

### Scope is an argument, not a query string

"Apple's risk factors in FY25" written as text asks the embedding model to
encode a filter, which it does unreliably. Expressed as a predicate it is exact,
and filtering before scoring means the budget of `k` results is spent inside the
scope that was asked for.

This also matters for honest evaluation: filings repeat language across years,
so an unscoped hit on the FY2026 filing would be scored as a success while being
the wrong document. Each golden question is scoped to the filing it was written
against.

### Query and passage embeddings are asymmetric

BGE models are trained with an instruction prefix on the *query* side only.
Embedding both sides identically is a quiet quality loss — nothing fails, recall
is just worse than it should be, and the cause is invisible unless you knew to
look. There is a test asserting the retriever passes `is_query` through.

### Bugs the tests found that reading the code did not

- **`PART I - FINANCIAL INFORMATION`.** The part regex was anchored to the end
  of the line, so it matched `PART I` but not the form every real quarterly
  report uses. Consequence: Part I Item 1 and Part II Item 1 merged into one
  section, losing whichever was shorter.
- **Encoding.** Handing raw bytes to `lxml` lets it guess the charset, and it
  guesses wrong on filings that declare none — a UTF-8 non-breaking space comes
  back as `�`. That mojibake then rides through embedding and into every quoted
  citation, where it is much harder to trace. The charset is now resolved
  explicitly: declared, then UTF-8, then cp1252 (where filings keep their smart
  quotes). cp1252 and latin-1 decode any byte sequence, so they can only be
  tried last.
- **The overlap escaped the chunk budget.** Trailing context was carried into
  the next chunk on top of a full budget rather than inside it, so chunks
  reached 1,572 characters against a documented 1,400. The budget exists to stay
  under the embedder's 512-token limit, so a bound that drifts is a bound that
  does not hold.

Recorded here because "the tests caught it" is the entire point of writing them.

### Being a good citizen of a public service

The SEC publishes a 10 requests/second ceiling and requires automated clients to
identify themselves with a contact address. So:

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
   (10-K/Q/8-K)    (Item 1A, 7, 8)   (paragraph-  (local, CPU)  (exact cosine)
       ✅                ✅           aware) ✅        ✅              ✅
                                                         │
                                                  dense retrieval ✅
                                                  + scope filter  ✅
                                                         │
  question ──► PLANNER agent ──► RETRIEVER agent ──► VERIFIER agent ──► answer
      ⬜      decomposes into    hybrid search ⬜     checks every  ⬜   + citations
              sub-questions ⬜   + reranking   ⬜     claim against        (or refusal)
                                                     the retrieved text
```

The verifier is the interesting one: it reads the draft answer alongside the
retrieved chunks and marks every claim `supported` or `unsupported`. Anything
unsupported is cut before the user sees it.

## The evaluation harness

Retrieval is evaluated with **no API key and no model calls** beyond the local
embedder. That is deliberate: retrieval quality is separable from generation
quality, and it is the half that decides whether a cited answer is even
possible. If the paragraph holding the answer never reaches the context, no
amount of prompting recovers it — the model instead produces something fluent
and unsupported, which is the failure this project exists to prevent.

The harness also **validates the golden set against the corpus before trusting
it**. A typo in an expected phrase shows up as a retrieval failure and sends you
debugging the retriever; `eval` refuses to run until every expected phrase is
confirmed present.

Built, measured ✅ · planned ⬜:

| Metric | Status |
|---|---|
| Section recall@k | ✅ |
| Phrase recall@k, MRR, P@k | ✅ |
| Golden-set/corpus consistency check | ✅ |
| Citation accuracy — does the cited paragraph contain the claim? | ⬜ |
| Hallucination rate — unsupported claims per 100 answers | ⬜ |
| Refusal correctness — refuses when it should, and only then | ⬜ |
| Cost and p95 latency per query | ⬜ |
| CI gates: a prompt change that raises hallucination rate fails the build | ⬜ |

## Deliberate non-choices

- **No vector database.** A filing produces a few hundred chunks, so a handful
  of companies across several years is on the order of 10,000 vectors of 384
  dimensions — about 15 MB. Exact cosine search over that is one matrix multiply
  in a few milliseconds, and it is *exact*: there is no approximate-recall loss
  to confound the retrieval metrics while the chunker is still changing. The
  store sits behind a protocol, so swapping it is a one-file change when the
  numbers call for it — not when the acronym becomes fashionable.
- **No hybrid search yet, no reranker, no agents.** Adding them before the
  baseline was measured would mean never knowing what any of them was worth.
- **Embeddings run locally on CPU**, so retrieval can be built and evaluated at
  zero API cost — which is what makes it affordable to run the harness on every
  change instead of occasionally.

## Stack

Python 3.11+, httpx, lxml, numpy, sentence-transformers, Anthropic Claude for
the planner/answerer/verifier (stage 3), pytest. Built with
[Claude Code](https://claude.com/claude-code).

## Licence

MIT.
