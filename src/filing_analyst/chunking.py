"""Splitting sections into retrievable chunks.

Two decisions here matter more than the chunk size.

**Paragraph boundaries are respected.** A chunk cut mid-sentence embeds badly
and quotes worse: the citation it supports reads as a fragment, and a reader
checking it against the filing cannot tell whether the tool dropped something.
Paragraphs are packed whole until the budget is reached; only a paragraph that
is itself oversized gets split, and then on sentence boundaries.

**What gets embedded is not what gets quoted.** A chunk pulled out of Item 1A
loses the fact that it is a risk factor, and out of a 10-K it loses which
company and which year. So the vector is computed over the chunk prefixed with
that context, while ``text`` stays verbatim. Prefixing the stored text instead
would put synthetic words inside every quotation, and a citation a reader cannot
match against the source document is not a citation.

The budget is in characters rather than tokens on purpose: the embedding model
truncates at 512 tokens, and ~1,400 characters sits under that for English
prose with room for the context prefix. Counting exactly would couple the
chunker to one tokeniser for no gain, but the margin is deliberate, not
accidental.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

#: Target characters of filing text per chunk, before the context prefix.
DEFAULT_CHUNK_CHARS = 1400
#: Trailing text repeated into the next chunk, so an answer spanning a boundary
#: is still retrievable from one side of it.
DEFAULT_OVERLAP_CHARS = 200
#: Chunks shorter than this carry no usable signal (section stubs such as
#: "None." and stray table furniture).
MIN_CHUNK_CHARS = 80

_PARAGRAPH_SPLIT = re.compile(r"\n{2,}")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(“])")


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage, carrying everything a citation needs."""

    chunk_id: str
    text: str
    company: str
    cik: int
    form: str
    accession: str
    report_date: str | None
    item: str
    part: str | None
    section_title: str
    index: int
    char_start: int
    char_end: int
    index_url: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        """The text actually embedded: chunk prefixed with its provenance.

        Without this a passage about "component shortages" is indistinguishable
        from the same words in any other company's filing, in any other year.
        """
        period = self.report_date or "undated"
        return (
            f"{self.company} {self.form} {period} | "
            f"Item {self.item} {self.section_title} | {self.text}"
        )

    @property
    def citation(self) -> str:
        """Short human-readable source, e.g. ``Apple Inc. 10-K 2025-09-27, Item 1A``."""
        period = self.report_date or self.accession
        return f"{self.company} {self.form} {period}, Item {self.item}"

    @property
    def section_key(self) -> str:
        return f"{self.part}.{self.item}" if self.part else self.item


def chunk_filing(
    payload: dict[str, Any],
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    items: tuple[str, ...] | None = None,
) -> list[Chunk]:
    """Chunk an ingested filing payload (as written by ``filing-analyst ingest``).

    Args:
        payload: Parsed JSON from the ingest step.
        chunk_chars: Target characters per chunk.
        overlap_chars: Characters of trailing context repeated into the next chunk.
        items: Restrict to these item numbers, e.g. ``("1A", "7")``. ``None``
            keeps every item.

    Returns:
        Chunks in document order.
    """
    out: list[Chunk] = []
    for section in payload.get("sections", []):
        item = str(section.get("item", "")).upper()
        if items is not None and item not in items:
            continue
        out.extend(
            chunk_section(
                text=section.get("text", "") or "",
                item=item,
                part=section.get("part"),
                section_title=str(section.get("title", "")),
                company=str(payload.get("company", "")),
                cik=int(payload.get("cik", 0)),
                form=str(payload.get("form", "")),
                accession=str(payload.get("accession", "")),
                report_date=payload.get("report_date"),
                index_url=str(payload.get("index_url", "")),
                chunk_chars=chunk_chars,
                overlap_chars=overlap_chars,
                start_index=len(out),
            )
        )
    return out


def chunk_section(
    *,
    text: str,
    item: str,
    part: str | None,
    section_title: str,
    company: str,
    cik: int,
    form: str,
    accession: str,
    report_date: str | None,
    index_url: str = "",
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    start_index: int = 0,
) -> list[Chunk]:
    """Chunk one section's text."""
    if not text or not text.strip():
        return []
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be greater than zero")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than chunk_chars")

    chunks: list[Chunk] = []
    for position, body in _pack(text, chunk_chars, overlap_chars):
        if len(body) < MIN_CHUNK_CHARS:
            continue
        index = start_index + len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{accession}:{part or '-'}.{item}:{len(chunks)}",
                text=body,
                company=company,
                cik=cik,
                form=form,
                accession=accession,
                report_date=report_date,
                item=item,
                part=part,
                section_title=section_title,
                index=index,
                char_start=position,
                char_end=position + len(body),
                index_url=index_url,
            )
        )
    return chunks


def _pack(text: str, chunk_chars: int, overlap_chars: int) -> Iterator[tuple[int, str]]:
    """Yield ``(char_offset, chunk_text)`` packed from paragraph units."""
    units = list(_units(text, chunk_chars))
    if not units:
        return

    current: list[tuple[int, str]] = []
    current_len = 0

    for offset, unit in units:
        addition = len(unit) + (2 if current else 0)
        if current and current_len + addition > chunk_chars:
            yield current[0][0], _join(current)
            current = _overlap_tail(current, overlap_chars)
            current_len = sum(len(piece) + 2 for _, piece in current)
            # The overlap is part of the budget, not an allowance on top of it.
            # Carrying it unconditionally let a chunk reach chunk_chars +
            # overlap_chars, which is how the documented bound gets quietly
            # exceeded — and the bound exists to stay under the embedding
            # model's token limit.
            if current and current_len + len(unit) + 2 > chunk_chars:
                current = []
                current_len = 0
        current.append((offset, unit))
        current_len += len(unit) + (2 if len(current) > 1 else 0)

    if current:
        yield current[0][0], _join(current)


def _units(text: str, chunk_chars: int) -> Iterator[tuple[int, str]]:
    """Split into paragraphs, further splitting any that exceed the budget."""
    position = 0
    for paragraph in _PARAGRAPH_SPLIT.split(text):
        found = text.find(paragraph, position)
        offset = found if found >= 0 else position
        position = offset + len(paragraph)

        stripped = paragraph.strip()
        if not stripped:
            continue
        if len(stripped) <= chunk_chars:
            yield offset, stripped
            continue

        # Oversized paragraph: fall back to sentence boundaries, and to a hard
        # character cut only if a single "sentence" is still too long (which in
        # filings means a flattened table with no terminal punctuation).
        inner = offset
        for sentence in _SENTENCE_SPLIT.split(stripped):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= chunk_chars:
                yield inner, sentence
                inner += len(sentence) + 1
                continue
            for start in range(0, len(sentence), chunk_chars):
                piece = sentence[start : start + chunk_chars].strip()
                if piece:
                    yield inner + start, piece
            inner += len(sentence) + 1


def _join(pieces: list[tuple[int, str]]) -> str:
    return "\n\n".join(piece for _, piece in pieces)


def _overlap_tail(
    pieces: list[tuple[int, str]], overlap_chars: int
) -> list[tuple[int, str]]:
    """The trailing units that fit inside the overlap budget."""
    if overlap_chars <= 0:
        return []
    tail: list[tuple[int, str]] = []
    total = 0
    for offset, piece in reversed(pieces):
        if total + len(piece) > overlap_chars:
            break
        tail.insert(0, (offset, piece))
        total += len(piece)
    return tail
