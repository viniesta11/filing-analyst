"""Splitting a filing into its numbered items.

Why bother instead of chunking the whole document blindly: an analyst's question
is almost always scoped to a section. "What are the risk factors" means Item 1A,
and "how does management explain the revenue change" means Item 7. Carrying the
item on every chunk turns that scope into a retrieval filter and gives every
citation somewhere real to point.

The hard part is not finding the headings — it is telling a heading apart from
its own table-of-contents entry. Every 10-K names "Item 1A. Risk Factors" at
least twice: once in the contents, once over the actual section. Matching the
first occurrence silently yields a few lines of contents instead of forty pages
of risk disclosure, and nothing downstream looks broken.

The fix here is to treat every occurrence as a candidate, measure how much text
each one actually governs, and keep the fattest. A contents entry governs the
next contents line; the real heading governs the section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: ``Item 1A.`` / ``ITEM 7 —`` / ``Item 9B:`` at the start of a line, tolerating
#: the pipes left by table flattening.
_ITEM_RE = re.compile(
    r"(?im)^[\s|>]*item\s+(?P<item>\d{1,2}[A-Ca-c]?)\s*[.:–—\-)]*\s*(?P<title>[^\n]{0,120})"
)

#: ``Part I`` / ``PART II``, which 10-Qs need because their item numbers repeat
#: across parts. The trailing title is optional and must be allowed: real
#: quarterly reports write "PART I - FINANCIAL INFORMATION", and anchoring the
#: pattern to the end of the line misses every one of them — which silently
#: merges Part I Item 1 with Part II Item 1.
_PART_RE = re.compile(
    r"(?im)^[\s|>]*part\s+(?P<part>IV|I{1,3})\b[\s.:–—-]*(?:[A-Z][A-Za-z\s]{0,60})?$"
)

#: Canonical 10-K item titles, used to label sections whose own heading text was
#: lost to markup. Not used for matching.
ANNUAL_ITEM_TITLES: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Reserved",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

#: Below this, a match is assumed to be a contents entry rather than a section.
#: Item 6 is routinely "[Reserved]" and legitimately short, so this is a floor
#: for reporting, not a filter that drops sections.
SHORT_SECTION_CHARS = 200


@dataclass(frozen=True)
class Section:
    """One item of a filing."""

    item: str
    title: str
    text: str
    part: str | None = None
    start: int = 0
    end: int = 0

    @property
    def key(self) -> str:
        """Stable identifier, e.g. ``1A`` or ``II.1A`` for a quarterly report."""
        return f"{self.part}.{self.item}" if self.part else self.item

    @property
    def is_stub(self) -> bool:
        """True when the section holds too little text to be the real one."""
        return len(self.text) < SHORT_SECTION_CHARS


def split_items(text: str) -> list[Section]:
    """Split filing text into its numbered items.

    Args:
        text: Plain text from :func:`filing_analyst.parse.html.to_text`.

    Returns:
        Sections in document order, one per item, each the longest candidate
        found for that item. Text before the first item heading is discarded —
        it is the cover page and contents.
    """
    if not text:
        return []

    parts = _part_positions(text)
    matches = list(_ITEM_RE.finditer(text))
    if not matches:
        return []

    # Each heading governs the text up to the next heading.
    candidates: list[Section] = []
    for index, match in enumerate(matches):
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        item = match.group("item").upper()
        raw_title = (match.group("title") or "").strip(" .:|-–—")
        candidates.append(
            Section(
                item=item,
                title=raw_title or ANNUAL_ITEM_TITLES.get(item, f"Item {item}"),
                text=text[body_start:body_end].strip(),
                part=_part_at(parts, match.start()),
                start=match.start(),
                end=body_end,
            )
        )

    return sorted(_pick_best(candidates), key=lambda section: section.start)


def _pick_best(candidates: list[Section]) -> list[Section]:
    """Reduce repeated headings for the same item to the real one(s).

    Grouping is by item number alone, not by ``(part, item)``. A contents block
    often sits above the first ``PART I`` heading, so its entries carry no part
    while the real sections carry one — keying on the pair would file them
    separately and keep both.

    A 10-Q genuinely does reuse item numbers across parts (Part I Item 1 is the
    financial statements, Part II Item 1 is legal proceedings). That case is
    recognised by both candidates holding real text, in which case both are
    kept, one per part.
    """
    groups: dict[str, list[Section]] = {}
    for candidate in candidates:
        groups.setdefault(candidate.item, []).append(candidate)

    chosen: list[Section] = []
    for group in groups.values():
        substantial = [candidate for candidate in group if not candidate.is_stub]
        if len({candidate.part for candidate in substantial}) > 1:
            per_part: dict[str | None, Section] = {}
            for candidate in substantial:
                incumbent = per_part.get(candidate.part)
                if incumbent is None or _weight(candidate) > _weight(incumbent):
                    per_part[candidate.part] = candidate
            chosen.extend(per_part.values())
        else:
            # Ties break to the later occurrence: the contents always precedes
            # the section it points at.
            chosen.append(max(group, key=_weight))
    return chosen


def _weight(section: Section) -> tuple[int, int]:
    return len(section.text), section.start


def find_item(sections: list[Section], item: str, *, part: str | None = None) -> Section | None:
    """Return the section for ``item``, or ``None``."""
    wanted = item.upper()
    for section in sections:
        if section.item == wanted and (part is None or section.part == part):
            return section
    return None


def _part_positions(text: str) -> list[tuple[int, str]]:
    return [(match.start(), match.group("part").upper()) for match in _PART_RE.finditer(text)]


def _part_at(parts: list[tuple[int, str]], position: int) -> str | None:
    """The part heading in force at ``position``."""
    current: str | None = None
    for start, label in parts:
        if start <= position:
            current = label
        else:
            break
    return current
