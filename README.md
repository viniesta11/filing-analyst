# filing-analyst

[![ci](https://github.com/viniesta11/filing-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/viniesta11/filing-analyst/actions/workflows/ci.yml)

Cited question answering over SEC filings — and, more to the point, an
evaluation harness strict enough to tell when it is wrong.

> **Status: stages 1–4 of 6.** Ingestion, structure-aware parsing, chunking,
> embedding, dense/lexical/hybrid retrieval, the retrieval harness, and answer
> generation with an independent verifier are all built. **Retrieval numbers
> below are measured; generation numbers are not yet** — the generation pipeline
> is fully tested against a scripted client but has never been run against a
> live model, because no API key was configured. Planner decomposition and
> reranking are not built; the retrieval regression gate is, and runs in CI.
> This README says which is which, and reports the numbers that exist rather
> than the ones intended.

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
harness is believed. Scored against the 22 answerable questions; the 3
unanswerable ones are held back for the refusal metrics in the generation stage.
Embeddings are `BAAI/bge-small-en-v1.5` (384-d, CPU).

**Phrase recall @k** — does a retrieved chunk actually contain a span of the
answer?

| retriever | k=1 | k=3 | k=5 | k=10 | MRR |
|---|---:|---:|---:|---:|---:|
| dense | **63.6%** | 90.9% | 95.5% | 95.5% | 0.767 |
| lexical (BM25) | 54.5% | 90.9% | 95.5% | **100.0%** | 0.736 |
| hybrid / RRF | **63.6%** | 90.9% | 95.5% | **100.0%** | 0.782 |
| hybrid / weighted | **63.6%** | 90.9% | **100.0%** | **100.0%** | **0.786** |

Phrase recall is the metric to quote. Section recall — whether a chunk came from
the right item at all — reads higher (77.3% → 95.5% for dense across k) but Item
1A is 68,000 characters, so landing anywhere inside it is weak evidence.

Reproduce with:

```bash
filing-analyst ingest --ticker AAPL --forms 10-K --limit 2
filing-analyst index
filing-analyst eval --compare -k 1 -k 3 -k 5 -k 10
```

### What that table does and does not show

**Hybrid wins, and the margin is small.** MRR goes from 0.767 to 0.786 — about
2.5% relative. With 22 graded questions, **one question is worth 4.5 percentage
points**, so the k=5 gap between dense and hybrid/weighted is literally one
question. RRF versus weighted is a tie that this golden set cannot separate;
telling them apart would need a few hundred questions, not twenty-two. Anyone
reading 0.786 > 0.782 as a result is reading noise.

**The defensible claim is structural, not statistical.** Dense retrieval
systematically cannot find a fact that sits mid-paragraph inside a passage about
something else, because the sentence carrying it contributes almost nothing to
the chunk's embedding. Lexical search has no such problem and no opinion about
meaning. Tracking the one question dense never answered — *"Where are most of
Apple's supplier manufacturing and assembly facilities located?"* — through each
retriever:

| retriever | rank of the chunk holding the answer |
|---|---:|
| dense | 18 |
| lexical | **1** |
| hybrid / RRF | 6 |
| hybrid / weighted | 2 |

Everything dense ranked above it was genuinely on-topic — outsourcing partners,
custom components, the Cupertino headquarters — and none of it contained the
fact. BM25 found it instantly, because the question used the words the filing
used.

**Neither arm dominates, which is the actual argument for fusion.** Lexical is
best at k=10 and *worst* at k=1 (54.5% against dense's 63.6%): it finds the
answer but ranks it behind keyword-dense boilerplate. The two have complementary
failure modes, so fusing them beats switching to whichever looked better.

**RRF is the weaker fusion here, for a legible reason.** It uses ranks only and
damps with k=60, so a chunk at rank 18 in one arm and rank 1 in the other
averages out to rank 6. Weighted fusion keeps the magnitude — lexical's score of
16.3 was far above its own field — and lands it at rank 2. RRF's rank-only
design is exactly what makes it robust without calibration, and exactly what
costs it here.

**The honest next step is a bigger golden set**, not a better retriever. At 22
questions the harness can detect a structural failure but cannot rank two
reasonable designs.

## What works today

```bash
cp .env.example .env          # then put your own contact address in it
pip install -e ".[dev,rag]"
pytest                        # 182 tests, no network, no API key
filing-analyst ingest --ticker AAPL --forms 10-K --limit 2
filing-analyst sections data/raw/320193_10-K_0000320193-25-000079.json
filing-analyst index
filing-analyst search "how did Greater China net sales change" -k 5
filing-analyst search "supplier facilities" --retriever lexical
filing-analyst eval --compare
filing-analyst ask "where are supplier facilities?"   # needs ANTHROPIC_API_KEY
filing-analyst gate                                   # fail if retrieval regressed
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

### The verifier sees only what a claim cites

This is the decision the generation stage rests on. The answerer drafts separate
factual claims, each citing specific excerpts. The verifier then checks each
claim **against only the excerpts that claim cited** — not against everything
that was retrieved.

Shown the whole context, a verifier could confirm a claim against some *other*
excerpt, and the citation would become decorative: the answer would be true and
the pointer wrong. That is the failure an analyst cannot detect by reading the
output, and therefore the one that destroys the tool's usefulness. Checking
against the cited text alone is what makes a citation load-bearing.

It costs one model call per claim rather than one per answer. That is the
deliberate trade — the expensive thing is the thing the product is for.

### Fabricated citations are caught without a model call

A claim citing an excerpt that was never retrieved is a fabricated citation, and
finding it needs no judgement — just a set membership test. Spending a model
call to discover that would be slower, costlier and less reliable than a lookup.
Those claims never reach the verifier at all.

### Everything fails closed

A malformed response, an empty retrieval, a claim with no citation, zero
surviving claims — each produces a refusal, not a best-effort answer. A tool
whose premise is "it refuses when the filings do not support an answer" cannot
degrade into guessing under stress without invalidating the only guarantee it
makes. There are tests for each of those branches.

### Excerpts are labelled E1..En, not by chunk id

Models copy short labels accurately and mangle long ones like
`0000320193-25-000079:I.1A:1`. Labels map back to real chunks on return, so a
label outside the offered range is still caught as fabricated.

### Tokens are measured; price is configuration

Usage comes back from the API and is recorded exactly. Converting it to money
needs a price table, and prices change — so there is no hardcoded rate anywhere
in this repository. An unconfigured table reports cost as *unpriced* rather than
quietly presenting a stale number as fact, and a partially-priced run reports no
total at all, because a total that silently omits the costliest model is worse
than no total. Set `MODEL_PRICES=claude-sonnet-5-5=3:15,claude-haiku-5-5=0.8:4`
(per million tokens, input:output) to price a run.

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
                                       ┌─────────────────┴─────────────────┐
                                  dense arm ✅                    BM25 arm ✅
                                       └──────────► fusion ◄──────────────┘
                                            (RRF | weighted) ✅
                                          + scope predicate   ✅
                                                  │
  question ──► PLANNER agent ──► retrieval ✅ ──► ANSWERER ✅ ──► VERIFIER ✅
      ⬜      decomposes into    + reranking ⬜   drafts claims   checks each claim
              sub-questions ⬜                   + citations     against ONLY the
                                                                excerpts it cited
                                                                       │
                                        answer + citations ◄───────────┘
                                        (or refusal) ✅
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
| Section recall@k | ✅ measured |
| Phrase recall@k, MRR, P@k | ✅ measured |
| Side-by-side retriever comparison | ✅ measured |
| Golden-set/corpus consistency check | ✅ measured |
| Grounded answer rate — the shown answer contains the expected span | ✅ built, not yet run live |
| Correct refusal rate — refuses the unanswerable | ✅ built, not yet run live |
| False refusal rate — refuses something answerable | ✅ built, not yet run live |
| Claim drop rate — share of drafted claims the verifier cut | ✅ built, not yet run live |
| Fabricated citations — cited an excerpt never retrieved | ✅ built, not yet run live |
| Token and cost accounting per question | ✅ built, not yet run live |
| p95 latency per query | ⬜ |
| CI gate: a retrieval regression fails the build | ✅ built, runs weekly |
| CI gate: a prompt change that raises the claim drop rate fails the build | ⬜ needs the generation numbers first |

**Grounded answer rate needs no LLM judge.** The golden set already carries the
span the answer must contain, so correctness is a substring test against the
final text: no judge, no judge-of-the-judge, no spend, and no disagreement
between runs. A judge would be needed for nuanced partial credit; it is not
needed to catch the failures that matter.

**Claim drop rate is not a quality score on its own.** Zero could mean a careful
answerer or a rubber-stamp verifier, and only the grounded and refusal rates
beside it tell those apart. It is reported next to them for that reason.

To produce the generation numbers, set `ANTHROPIC_API_KEY` in `.env` and run:

```bash
filing-analyst ask "how did Greater China net sales change in 2025?" --show-dropped
filing-analyst eval --answers -k 8
```

## CI, and what a gate is allowed to claim

Two jobs, split by what they can honestly promise.

**`test` runs on every push**, on Python 3.11, 3.12 and 3.13. The whole suite is
hermetic — no network, no API key, no model download — and that property is the
reason it can gate every commit. 182 tests, plus `ruff`.

**`retrieval-gate` runs weekly and on demand, never on push.** It fetches real
filings from EDGAR and downloads a 130 MB embedding model, so putting it in
front of every commit would buy flakiness rather than safety: a red build caused
by someone else's rate limiter teaches a team to ignore red builds.

`filing-analyst gate` compares the current numbers against `eval/thresholds.json`:

| metric | recorded |
|---|---:|
| phrase recall @1 | 0.6364 |
| phrase recall @5 | 0.9545 |
| phrase recall @10 | 1.0000 |
| section recall @10 | 1.0000 |
| MRR @10 | 0.7818 |

Three decisions in that gate are worth more than the numbers:

**The tolerance is counted in questions, not percent.** The golden set has 22
graded questions, so every recall figure moves in steps of 1/22 = 4.5 points and
nothing finer is measurable. A 2% tolerance would sound stricter and would in
fact fail on a change the harness cannot represent; the default tolerates one
question of movement and is stated that way.

**The gate fingerprints the corpus and refuses to compare across different
ones.** Scores measured on two Apple 10-Ks are not comparable with scores
measured on three, and reporting that difference as a quality regression is a
category error. When Apple files a new 10-K the scheduled run fails with
`corpus mismatch` and says to re-record — a true statement instead of a
plausible, wrong one.

**A missing secret fails rather than skips.** EDGAR's fair-access policy needs a
real contact address in the User-Agent, supplied as the `EDGAR_USER_AGENT`
secret. Without it the job stops with an error, because a gate that quietly
skips is indistinguishable on the dashboard from one that passed.

## Deliberate non-choices

- **No vector database.** A filing produces a few hundred chunks, so a handful
  of companies across several years is on the order of 10,000 vectors of 384
  dimensions — about 15 MB. Exact cosine search over that is one matrix multiply
  in a few milliseconds, and it is *exact*: there is no approximate-recall loss
  to confound the retrieval metrics while the chunker is still changing. The
  store sits behind a protocol, so swapping it is a one-file change when the
  numbers call for it — not when the acronym becomes fashionable.
- **BM25 is implemented here, not imported.** It is sixty lines, so the
  dependency would cost more than it saves — and the tokeniser has to be *this*
  tokeniser. Filings are full of figures like `416,161` and `132.4`, and a
  tokeniser that splits on every punctuation mark turns those into `416` and
  `161`, which both destroys the match and pollutes the term statistics with
  meaningless unigrams.
- **The lexical arm indexes the verbatim text, not `embed_text`.** The
  provenance prefix would add "Apple Inc. 10-K Item 1A Risk Factors" to every
  single document, inflating the document frequency of exactly the terms a
  scoped query uses and flattening their IDF to nothing.
- **No planner agent yet.** Question decomposition is the remaining agent, and
  it only earns its place once there are generation numbers to show it moving.
- **No reranker yet.** Same discipline as the hybrid: adding them
  before the current numbers exist would mean never knowing what either was
  worth.
- **Embeddings run locally on CPU**, so retrieval can be built and evaluated at
  zero API cost — which is what makes it affordable to run the harness on every
  change instead of occasionally.

## Stack

Python 3.11+, httpx, lxml, numpy, sentence-transformers, Anthropic Claude for
the planner/answerer/verifier (stage 3), pytest. Built with
[Claude Code](https://claude.com/claude-code).

## Licence

MIT.
