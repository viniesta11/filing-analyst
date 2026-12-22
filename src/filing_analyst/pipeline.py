"""Answer generation with an independent verifier.

The shape of this is one decision, and everything else follows from it.

**The verifier sees only the excerpts a claim actually cites.** Not the whole
retrieved context — only the text the answerer pointed at. If the verifier were
shown everything, it could confirm a claim against some *other* excerpt and the
citation would become decorative: the answer would be true and the pointer
wrong, which is the failure an analyst cannot detect and therefore cannot
forgive. Checking against the cited text alone is what makes a citation
load-bearing rather than ornamental.

This costs one model call per claim instead of one per answer. That is the
deliberate trade: the expensive thing is the thing the product is for.

**Citations are validated mechanically before any model sees them.** A claim
citing an excerpt that was never retrieved is a fabricated citation, and
detecting it needs no judgement at all — just a set membership test. Spending a
model call to discover that is both slower and less reliable than a lookup.

**Everything fails closed.** A malformed response, an empty retrieval, a claim
with no citation, zero surviving claims — each produces a refusal, not a
best-effort answer. For a tool whose premise is "it refuses when the filings do
not support an answer", degrading into a guess under stress would invalidate the
one guarantee it makes.

**Excerpts are labelled E1..En rather than by chunk id.** Models copy short
labels accurately and mangle long ones like
``0000320193-25-000079:I.1A:1``. The labels map back to real chunks on return,
so a label outside the offered range is still caught as fabricated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from filing_analyst.chunking import Chunk
from filing_analyst.generation import (
    LLMClient,
    ParseError,
    UsageLedger,
    parse_json_object,
)
from filing_analyst.retrieval import Retrieved, Retriever, Scope

log = logging.getLogger(__name__)

#: Claim verdicts.
SUPPORTED = "supported"
UNSUPPORTED = "unsupported"
#: Cited an excerpt that was never retrieved — caught without a model call.
FABRICATED = "fabricated_citation"
#: Carried no citation at all.
UNCITED = "uncited"

ANSWERER_SYSTEM = """\
You answer questions about SEC filings using ONLY the excerpts provided.

Rules:
- Every statement you make must be supported by a specific excerpt.
- Cite the excerpt label (for example E1) for every statement.
- Never use knowledge from outside the excerpts, even if you are confident.
- If the excerpts do not contain enough to answer, refuse. Refusing is correct \
and expected; guessing is not.
- Break the answer into separate factual statements, one per claim.

Reply with JSON only, in this exact shape:
{"refused": false, "reason": "", "claims": [{"text": "...", "cites": ["E1"]}]}

To refuse:
{"refused": true, "reason": "<what is missing from the excerpts>", "claims": []}"""

VERIFIER_SYSTEM = """\
You check whether an excerpt supports a claim.

You are shown one claim and only the excerpt(s) that claim cites. Judge solely \
on that text.

- "supported": the excerpt states the claim, or the claim follows directly from \
it with no added facts.
- "unsupported": the excerpt does not state it, contradicts it, or the claim \
adds detail, figures or qualifiers the excerpt does not contain.

A claim that is probably true in the real world but absent from this excerpt is \
unsupported. That is the distinction you exist to draw.

Reply with JSON only:
{"verdict": "supported", "reason": "<one short sentence>"}"""


@dataclass(frozen=True)
class Claim:
    """One factual statement, its citations and its verdict."""

    text: str
    labels: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    verdict: str = UNSUPPORTED
    reason: str = ""

    @property
    def is_supported(self) -> bool:
        return self.verdict == SUPPORTED


@dataclass
class Answer:
    """The result of one question."""

    question: str
    claims: list[Claim] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""
    retrieved: list[Retrieved] = field(default_factory=list)
    usage: UsageLedger = field(default_factory=UsageLedger)

    @property
    def supported_claims(self) -> list[Claim]:
        return [claim for claim in self.claims if claim.is_supported]

    @property
    def dropped_claims(self) -> list[Claim]:
        """Claims cut before the answer was shown."""
        return [claim for claim in self.claims if not claim.is_supported]

    @property
    def fabricated_citations(self) -> list[Claim]:
        return [claim for claim in self.claims if claim.verdict == FABRICATED]

    @property
    def text(self) -> str:
        """The answer as shown, assembled only from surviving claims."""
        if self.refused:
            return f"Not answerable from these filings: {self.refusal_reason}"
        return " ".join(claim.text for claim in self.supported_claims)

    @property
    def citations(self) -> list[str]:
        """Distinct sources behind the surviving claims, in order."""
        by_id = {hit.chunk.chunk_id: hit.chunk for hit in self.retrieved}
        seen: list[str] = []
        for claim in self.supported_claims:
            for chunk_id in claim.chunk_ids:
                chunk = by_id.get(chunk_id)
                if chunk and chunk.citation not in seen:
                    seen.append(chunk.citation)
        return seen


def format_excerpts(hits: list[Retrieved]) -> tuple[str, dict[str, Chunk]]:
    """Render excerpts for the prompt and return the label -> chunk mapping."""
    lines: list[str] = []
    mapping: dict[str, Chunk] = {}
    for position, hit in enumerate(hits, start=1):
        label = f"E{position}"
        mapping[label] = hit.chunk
        lines.append(f"[{label}] {hit.chunk.citation}\n{hit.chunk.text}")
    return "\n\n".join(lines), mapping


class Answerer:
    """Drafts claims with citations from retrieved excerpts."""

    def __init__(self, client: LLMClient, model: str, *, max_tokens: int = 2048) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def draft(
        self, question: str, hits: list[Retrieved], ledger: UsageLedger
    ) -> tuple[bool, str, list[Claim]]:
        """Return ``(refused, reason, claims)`` with citations unresolved."""
        excerpts, mapping = format_excerpts(hits)
        prompt = f"EXCERPTS\n{excerpts}\n\nQUESTION\n{question}"

        text, usage = self.client.complete(
            system=ANSWERER_SYSTEM,
            prompt=prompt,
            model=self.model,
            max_tokens=self.max_tokens,
        )
        ledger.record(usage)

        try:
            payload = parse_json_object(text)
        except ParseError as exc:
            log.warning("answerer returned unusable JSON: %s", exc)
            return True, f"the answering step returned an unusable response ({exc})", []

        if payload.get("refused"):
            return True, str(payload.get("reason", "")).strip() or "not stated", []

        raw_claims = payload.get("claims") or []
        if not isinstance(raw_claims, list):
            return True, "the answering step returned a malformed claim list", []

        claims: list[Claim] = []
        for raw in raw_claims:
            if not isinstance(raw, dict):
                continue
            body = str(raw.get("text", "")).strip()
            if not body:
                continue
            labels = tuple(str(label).strip() for label in raw.get("cites", []) if label)
            claims.append(
                Claim(
                    text=body,
                    labels=labels,
                    chunk_ids=tuple(
                        mapping[label].chunk_id for label in labels if label in mapping
                    ),
                )
            )

        if not claims:
            return True, "the answering step produced no claims", []
        return False, "", claims


class Verifier:
    """Checks each claim against only the excerpts it cites."""

    def __init__(self, client: LLMClient, model: str, *, max_tokens: int = 512) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def check(
        self, claim: Claim, mapping: dict[str, Chunk], ledger: UsageLedger
    ) -> Claim:
        """Return ``claim`` with a verdict attached."""
        if not claim.labels:
            return Claim(
                text=claim.text,
                labels=(),
                chunk_ids=(),
                verdict=UNCITED,
                reason="the claim carried no citation",
            )

        unknown = [label for label in claim.labels if label not in mapping]
        if unknown:
            # No model call: a label outside the offered range cannot be checked
            # and is already disqualifying.
            return Claim(
                text=claim.text,
                labels=claim.labels,
                chunk_ids=claim.chunk_ids,
                verdict=FABRICATED,
                reason=f"cites excerpt(s) that were never retrieved: {', '.join(unknown)}",
            )

        cited = "\n\n".join(
            f"[{label}] {mapping[label].citation}\n{mapping[label].text}"
            for label in claim.labels
        )
        prompt = f"CLAIM\n{claim.text}\n\nCITED EXCERPT(S)\n{cited}"

        text, usage = self.client.complete(
            system=VERIFIER_SYSTEM,
            prompt=prompt,
            model=self.model,
            max_tokens=self.max_tokens,
        )
        ledger.record(usage)

        try:
            payload = parse_json_object(text)
        except ParseError as exc:
            # Fail closed: an unreadable verdict is not a passing verdict.
            return Claim(
                text=claim.text,
                labels=claim.labels,
                chunk_ids=claim.chunk_ids,
                verdict=UNSUPPORTED,
                reason=f"verifier response was unusable ({exc})",
            )

        verdict = str(payload.get("verdict", "")).strip().lower()
        return Claim(
            text=claim.text,
            labels=claim.labels,
            chunk_ids=claim.chunk_ids,
            verdict=SUPPORTED if verdict == SUPPORTED else UNSUPPORTED,
            reason=str(payload.get("reason", "")).strip(),
        )


class AnswerPipeline:
    """Retrieve, draft, verify, assemble."""

    def __init__(
        self,
        retriever: Retriever,
        answerer: Answerer,
        verifier: Verifier,
        *,
        k: int = 8,
    ) -> None:
        self.retriever = retriever
        self.answerer = answerer
        self.verifier = verifier
        self.k = k

    def answer(
        self, question: str, *, scope: Scope | None = None, k: int | None = None
    ) -> Answer:
        """Answer one question, or refuse."""
        ledger = UsageLedger()
        hits = self.retriever.search(question, k=k or self.k, scope=scope)
        if not hits:
            return Answer(
                question=question,
                refused=True,
                refusal_reason="nothing in the indexed filings matched the question",
                usage=ledger,
            )

        _, mapping = format_excerpts(hits)
        refused, reason, drafted = self.answerer.draft(question, hits, ledger)
        if refused:
            return Answer(
                question=question,
                refused=True,
                refusal_reason=reason,
                retrieved=hits,
                usage=ledger,
            )

        checked = [self.verifier.check(claim, mapping, ledger) for claim in drafted]
        answer = Answer(
            question=question, claims=checked, retrieved=hits, usage=ledger
        )

        if not answer.supported_claims:
            # Every claim was cut. There is no answer left to show, and showing
            # the cut claims anyway would defeat the verifier entirely.
            answer.refused = True
            answer.refusal_reason = (
                "no claim survived verification against the cited excerpts"
            )
        return answer
