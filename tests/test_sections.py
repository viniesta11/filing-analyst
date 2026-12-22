from __future__ import annotations

from filing_analyst.parse.sections import find_item, split_items

RISK_PROSE = (
    "The Company's business, reputation, results of operations and financial condition "
    "can be affected by a number of factors, whether currently known or unknown, "
    "including those described below. Any one or more of such factors could directly "
    "or indirectly cause the Company's actual results of operations and financial "
    "condition to vary materially from past, or anticipated future, results. "
) * 3

BUSINESS_PROSE = (
    "The Company designs, manufactures and markets smartphones, personal computers, "
    "tablets, wearables and accessories, and sells a variety of related services. "
) * 3

MDA_PROSE = (
    "Total net sales increased during fiscal year 2025 compared to 2024 due primarily "
    "to higher net sales of Services and iPhone. "
) * 3


def annual_report() -> str:
    """A 10-K shaped document: contents block, then the real sections."""
    return "\n".join(
        [
            "APPLE INC. ANNUAL REPORT ON FORM 10-K",
            "TABLE OF CONTENTS",
            "Item 1. Business | 1",
            "Item 1A. Risk Factors | 12",
            "Item 7. Management's Discussion and Analysis | 40",
            "PART I",
            "Item 1. Business",
            BUSINESS_PROSE,
            "Item 1A. Risk Factors",
            RISK_PROSE,
            "PART II",
            "Item 7. Management's Discussion and Analysis of Financial Condition",
            MDA_PROSE,
        ]
    )


def test_table_of_contents_entries_do_not_win():
    """The regression this splitter exists to prevent.

    Every 10-K names 'Item 1A. Risk Factors' in its contents as well as over the
    section itself. Taking the first match returns a page number; nothing
    downstream looks broken, the answers are just empty.
    """
    sections = split_items(annual_report())
    risk = find_item(sections, "1A")
    assert risk is not None
    assert risk.text.startswith("The Company's business")
    assert len(risk.text) > 500


def test_each_item_appears_once():
    sections = split_items(annual_report())
    keys = [section.key for section in sections]
    assert len(keys) == len(set(keys)), "an item was returned twice"
    assert {"1", "1A", "7"} <= {section.item for section in sections}


def test_sections_are_returned_in_document_order():
    sections = split_items(annual_report())
    starts = [section.start for section in sections]
    assert starts == sorted(starts)


def test_part_is_recorded():
    sections = split_items(annual_report())
    assert find_item(sections, "1A").part == "I"
    assert find_item(sections, "7").part == "II"


def test_lettered_items_are_not_swallowed_by_their_number():
    """'Item 1A' must not be parsed as 'Item 1' followed by stray text."""
    sections = split_items(annual_report())
    assert find_item(sections, "1").text.startswith("The Company designs")
    assert find_item(sections, "1A").text.startswith("The Company's business")


def test_quarterly_report_keeps_the_same_item_under_both_parts():
    """A 10-Q legitimately reuses item numbers across parts."""
    text = "\n".join(
        [
            "PART I - FINANCIAL INFORMATION",
            "Item 1. Financial Statements",
            "Condensed consolidated statements of operations are presented here. " * 10,
            "Item 2. Management's Discussion and Analysis",
            MDA_PROSE,
            "PART II - OTHER INFORMATION",
            "Item 1. Legal Proceedings",
            "The Company is subject to various legal proceedings and claims. " * 10,
        ]
    )
    sections = split_items(text)
    keys = {section.key for section in sections}
    assert "I.1" in keys and "II.1" in keys
    assert find_item(sections, "1", part="II").text.startswith("The Company is subject")


def test_uppercase_and_dash_separated_headings_match():
    text = "\n".join(
        ["ITEM 1A — RISK FACTORS", RISK_PROSE, "ITEM 7: MD&A", MDA_PROSE]
    )
    sections = split_items(text)
    assert {"1A", "7"} <= {section.key for section in sections}


def test_pipe_prefixed_headings_match():
    """Headings inside flattened tables keep their cell separators."""
    text = "\n".join(["| Item 1A. | Risk Factors", RISK_PROSE])
    assert find_item(split_items(text), "1A") is not None


def test_short_sections_are_flagged_not_dropped():
    """'Item 6. [Reserved]' is genuinely short and must still be reported."""
    text = "\n".join(["Item 6. Reserved", "[Reserved]", "Item 7. MD&A", MDA_PROSE])
    sections = split_items(text)
    reserved = find_item(sections, "6")
    assert reserved is not None
    assert reserved.is_stub


def test_text_before_the_first_item_is_discarded():
    sections = split_items(annual_report())
    assert all("TABLE OF CONTENTS" not in section.text for section in sections)


def test_empty_and_itemless_text():
    assert split_items("") == []
    assert split_items("No numbered items in this document at all.") == []
