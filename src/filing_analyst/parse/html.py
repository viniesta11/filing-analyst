"""Filing HTML to plain text, preserving block structure.

Two things make filing HTML different from ordinary web pages, and both bite a
naive ``text_content()`` call:

1. **Inline XBRL.** Modern filings wrap an ``<ix:header>`` block holding
   thousands of machine-readable facts that never render. Pulled into the text
   it dwarfs the prose, and chunks of it then compete with real content for
   retrieval slots.
2. **Layout tables.** Filings use tables for page furniture as well as for
   financial data. Flattening them without separators runs adjacent cells into
   single nonsense words, which wrecks both embedding quality and any quote a
   citation later points at.

So the walk below drops the non-rendering machinery, inserts newlines at block
boundaries, and marks cell edges with a pipe so a table row survives as a row.
"""

from __future__ import annotations

import re

import lxml.html
from lxml import etree

#: Elements whose content never belongs in the prose.
_DROP_TAGS = frozenset({"script", "style", "noscript", "head", "title"})

#: Elements that start and end a line.
_BLOCK_TAGS = frozenset(
    {
        "p", "div", "tr", "li", "section", "article", "header", "footer",
        "h1", "h2", "h3", "h4", "h5", "h6", "table", "thead", "tbody",
        "ul", "ol", "dl", "dd", "dt", "blockquote", "pre", "hr",
    }
)

#: Table cells, separated so a row reads as a row.
_CELL_TAGS = frozenset({"td", "th"})

_XML_DECL_RE = re.compile(r"^\s*<\?xml[^>]*\?>", re.IGNORECASE)
_META_CHARSET_RE = re.compile(rb"""charset\s*=\s*["']?\s*([\w-]+)""", re.IGNORECASE)

_WS_RUN = re.compile(r"[ \t   ]+")
_BLANK_RUN = re.compile(r"\n{3,}")
_EMPTY_CELLS = re.compile(r"(?:\|\s*){2,}")


def to_text(source: bytes | str) -> str:
    """Convert filing HTML to newline-structured plain text.

    Args:
        source: Raw HTML, as bytes from EDGAR or as a string.

    Returns:
        Plain text with block boundaries as newlines. Empty if the input holds
        no parseable markup.
    """
    if not source or not source.strip():
        return ""

    markup = _decode(source) if isinstance(source, bytes) else source
    # lxml refuses a str that still carries an encoding declaration.
    markup = _XML_DECL_RE.sub("", markup, count=1)
    if not markup.strip():
        return ""

    try:
        doc = lxml.html.fromstring(markup)
    except (ValueError, etree.ParserError):
        return ""

    _prune(doc)

    parts: list[str] = []
    _walk(doc, parts)
    return _normalise("".join(parts))


def _decode(raw: bytes) -> str:
    """Decode filing bytes to text.

    Handing raw bytes to lxml lets it guess the encoding, and it guesses wrong
    on filings that declare no charset: a UTF-8 non-breaking space comes back as
    a replacement character. That mojibake then rides through embedding and into
    every quoted citation, where it is far harder to trace.

    So the charset is resolved explicitly: whatever the document declares, then
    UTF-8, then cp1252 (which is where filings keep their smart quotes and
    em-dashes). cp1252 and latin-1 decode any byte sequence, so they can only be
    tried last.
    """
    declared = _META_CHARSET_RE.search(raw[:4096])
    candidates: list[str] = []
    if declared:
        candidates.append(declared.group(1).decode("ascii", "ignore"))
    candidates += ["utf-8", "cp1252", "latin-1"]

    for encoding in candidates:
        if not encoding:
            continue
        try:
            return raw.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _prune(doc: lxml.html.HtmlElement) -> None:
    """Remove elements that never render as prose."""
    for element in list(doc.iter()):
        tag = element.tag
        if not isinstance(tag, str):
            # A comment or processing instruction.
            parent = element.getparent()
            if parent is not None:
                parent.remove(element)
            continue

        lowered = tag.lower()
        drop = lowered in _DROP_TAGS
        # Inline XBRL metadata containers: ix:header and ix:hidden carry facts
        # that are deliberately not displayed.
        if not drop and lowered.startswith("ix:"):
            drop = lowered in {"ix:header", "ix:hidden", "ix:references", "ix:resources"}
        if not drop:
            style = (element.get("style") or "").replace(" ", "").lower()
            if "display:none" in style or "visibility:hidden" in style:
                drop = True

        if drop:
            parent = element.getparent()
            if parent is not None:
                # Keep the tail text: it belongs to the parent's flow, not to
                # the element being removed.
                tail = element.tail
                if tail:
                    previous = element.getprevious()
                    if previous is not None:
                        previous.tail = (previous.tail or "") + tail
                    else:
                        parent.text = (parent.text or "") + tail
                parent.remove(element)


def _walk(element: lxml.html.HtmlElement, out: list[str]) -> None:
    tag = element.tag.lower() if isinstance(element.tag, str) else ""

    if tag in _BLOCK_TAGS:
        out.append("\n")
    if tag == "br":
        out.append("\n")

    if element.text:
        out.append(element.text)

    for child in element:
        _walk(child, out)
        if child.tail:
            out.append(child.tail)

    if tag in _CELL_TAGS:
        out.append(" | ")
    if tag in _BLOCK_TAGS:
        out.append("\n")


def _normalise(text: str) -> str:
    """Collapse whitespace without losing paragraph boundaries."""
    # Non-breaking spaces are everywhere in filings; treat them as spaces.
    text = text.replace(" ", " ")
    text = _WS_RUN.sub(" ", text)
    # Strip trailing spaces per line, drop lines that are only cell separators.
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            lines.append("")
            continue
        line = _EMPTY_CELLS.sub("| ", line).strip()
        if line in {"|", "|  |", ""}:
            lines.append("")
            continue
        lines.append(line)
    text = "\n".join(lines)
    return _BLANK_RUN.sub("\n\n", text).strip()
