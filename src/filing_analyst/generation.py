"""LLM access: a thin client protocol, token accounting, and tolerant JSON parsing.

Three things live here that are easy to get wrong and expensive to discover
late.

**The client is a protocol.** Every test in this project runs against a
scripted client, so the answerer and verifier are exercised — including their
failure branches — without a key, a network call or a cent of spend. A pipeline
whose tests need an API key is a pipeline whose tests do not get run.

**Tokens are measured; price is configuration.** Usage comes back from the API
and is recorded exactly. Converting it to money needs a price table, and prices
change, so there is no hardcoded rate in this file. An unconfigured price table
reports cost as unavailable rather than quietly reporting a stale number as
fact — which is the same principle the rest of the project applies to citations.

**Parsing fails closed.** The model is asked for JSON and usually returns it.
When it does not, the parse raises rather than guessing, and the pipeline turns
that into a refusal. For a tool whose entire value proposition is "it refuses
when it cannot support an answer", a malformed response is precisely the
situation in which guessing is least acceptable.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

log = logging.getLogger(__name__)

#: Matches the outermost brace-delimited block, so a model that wraps its JSON
#: in prose or a ```json fence is still parseable.
_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class ParseError(ValueError):
    """The model's response was not usable JSON."""


@dataclass(frozen=True)
class Usage:
    """Token counts for one call."""

    model: str
    input_tokens: int
    output_tokens: int

    def cost(self, prices: dict[str, tuple[float, float]] | None) -> float | None:
        """Cost in the price table's currency, or ``None`` if unpriced.

        Args:
            prices: ``{model: (input_per_million, output_per_million)}``.
        """
        if not prices or self.model not in prices:
            return None
        per_input, per_output = prices[self.model]
        return (
            self.input_tokens * per_input + self.output_tokens * per_output
        ) / 1_000_000


@dataclass
class UsageLedger:
    """Running total of what a pipeline spent."""

    calls: list[Usage] = field(default_factory=list)

    def record(self, usage: Usage) -> None:
        self.calls.append(usage)

    @property
    def input_tokens(self) -> int:
        return sum(call.input_tokens for call in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(call.output_tokens for call in self.calls)

    def total_cost(self, prices: dict[str, tuple[float, float]] | None) -> float | None:
        """Total cost, or ``None`` if any call is unpriced.

        Returning ``None`` rather than a partial sum is deliberate: a total that
        silently omits the most expensive model is worse than no total.
        """
        if not prices:
            return None
        costs = [call.cost(prices) for call in self.calls]
        if any(cost is None for cost in costs):
            return None
        return sum(costs)  # type: ignore[arg-type]

    def summary(self, prices: dict[str, tuple[float, float]] | None = None) -> str:
        cost = self.total_cost(prices)
        money = f", cost {cost:.4f}" if cost is not None else ", cost unpriced"
        return (
            f"{len(self.calls)} call(s), {self.input_tokens} in / "
            f"{self.output_tokens} out{money}"
        )


@runtime_checkable
class LLMClient(Protocol):
    """Anything that can answer a single-turn prompt."""

    def complete(
        self, *, system: str, prompt: str, model: str, max_tokens: int = 2048
    ) -> tuple[str, Usage]: ...


class AnthropicClient:
    """Calls the Anthropic Messages API."""

    def __init__(self, api_key: str | None = None) -> None:
        # Imported lazily so the rest of the package stays importable without it.
        import anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Generation needs it; ingestion, "
                "indexing and retrieval evaluation do not."
            )
        self._client = anthropic.Anthropic(api_key=key)

    def complete(
        self, *, system: str, prompt: str, model: str, max_tokens: int = 2048
    ) -> tuple[str, Usage]:
        response = self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            # Deterministic, because the evaluation harness compares runs and
            # sampling noise would be indistinguishable from a real regression.
            temperature=0.0,
        )
        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )
        usage = Usage(
            model=model,
            input_tokens=int(getattr(response.usage, "input_tokens", 0)),
            output_tokens=int(getattr(response.usage, "output_tokens", 0)),
        )
        return text, usage


class ScriptedClient:
    """Returns canned responses in order. For tests only."""

    def __init__(self, responses: list[str], *, model: str = "scripted") -> None:
        self.responses = list(responses)
        self.model = model
        self.prompts: list[tuple[str, str]] = []

    def complete(
        self, *, system: str, prompt: str, model: str, max_tokens: int = 2048
    ) -> tuple[str, Usage]:
        self.prompts.append((system, prompt))
        if not self.responses:
            raise AssertionError("ScriptedClient ran out of responses")
        text = self.responses.pop(0)
        return text, Usage(
            model=model, input_tokens=len(prompt) // 4, output_tokens=len(text) // 4
        )


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from a model response.

    Tolerates surrounding prose and code fences, because models add them. Raises
    rather than guessing when nothing parses.

    Raises:
        ParseError: if no JSON object can be recovered.
    """
    if not text or not text.strip():
        raise ParseError("empty response")

    stripped = text.strip()
    try:
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass

    match = _JSON_BLOCK.search(stripped)
    if not match:
        raise ParseError(f"no JSON object found in response: {stripped[:120]!r}")
    try:
        value = json.loads(match.group(0))
    except ValueError as exc:
        raise ParseError(f"malformed JSON in response: {exc}") from exc
    if not isinstance(value, dict):
        raise ParseError("response JSON was not an object")
    return value


def load_price_table(raw: str | None = None) -> dict[str, tuple[float, float]]:
    """Parse a price table from ``MODEL_PRICES``.

    Format: ``model=input_per_million:output_per_million`` entries separated by
    commas, e.g. ``claude-sonnet-5-5=3:15,claude-haiku-5-5=0.8:4``.

    Prices are configuration rather than code because they change, and a stale
    rate committed to a repository is worse than no rate — it looks
    authoritative. An unparseable entry is skipped with a warning rather than
    taking the pipeline down over a reporting concern.
    """
    source = raw if raw is not None else os.environ.get("MODEL_PRICES", "")
    table: dict[str, tuple[float, float]] = {}
    for entry in source.split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            model, rates = entry.split("=", 1)
            per_input, per_output = rates.split(":", 1)
            table[model.strip()] = (float(per_input), float(per_output))
        except ValueError:
            log.warning("ignoring unparseable MODEL_PRICES entry: %r", entry)
    return table
