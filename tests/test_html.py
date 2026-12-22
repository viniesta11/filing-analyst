from __future__ import annotations

from filing_analyst.parse.html import to_text


def test_inline_xbrl_header_is_dropped():
    """ix:header holds thousands of non-rendering facts. It must not reach the text."""
    html = b"""
    <html><body>
      <ix:header><ix:hidden><ix:nonNumeric name="dei:EntityRegistrantName">
        MACHINE READABLE NOISE
      </ix:nonNumeric></ix:hidden></ix:header>
      <p>Item 1A. Risk Factors</p>
      <p>Real prose here.</p>
    </body></html>
    """
    text = to_text(html)
    assert "MACHINE READABLE NOISE" not in text
    assert "Real prose here." in text


def test_hidden_elements_are_dropped():
    html = b'<html><body><div style="display:none">hidden</div><p>shown</p></body></html>'
    text = to_text(html)
    assert "hidden" not in text
    assert "shown" in text


def test_script_and_style_are_dropped():
    html = (
        b"<html><body><script>var x=1;</script>"
        b"<style>p{color:red}</style><p>body</p></body></html>"
    )
    assert to_text(html).strip() == "body"


def test_table_cells_are_separated():
    """Without separators, adjacent cells run together into nonsense tokens."""
    html = b"<html><body><table><tr><td>Revenue</td><td>391,035</td></tr></table></body></html>"
    text = to_text(html)
    assert "Revenue" in text and "391,035" in text
    assert "Revenue391,035" not in text


def test_block_elements_become_paragraph_breaks():
    """Paragraphs stay separated, so a chunker can split on real boundaries."""
    html = b"<html><body><p>First</p><p>Second</p></body></html>"
    assert to_text(html) == "First\n\nSecond"


def test_br_becomes_a_line_break():
    html = b"<html><body><p>one<br/>two</p></body></html>"
    assert to_text(html).splitlines() == ["one", "two"]


def test_non_breaking_spaces_are_normalised():
    html = "<html><body><p>Item 1A. Risk Factors</p></body></html>".encode()
    assert to_text(html) == "Item 1A. Risk Factors"


def test_tail_text_survives_a_dropped_element():
    """Text after a removed tag belongs to the parent, not to the tag."""
    html = b'<html><body><p>before <span style="display:none">x</span> after</p></body></html>'
    text = to_text(html)
    assert "before" in text and "after" in text


def test_empty_input_returns_empty_string():
    assert to_text(b"") == ""
    assert to_text("   ") == ""
