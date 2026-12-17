"""The text-quote anchor of a Gloss (issue #1808, stage five).

The quote is a digest of the definition's own text with its NAME masked and
whitespace normalised, so a pure rename or a reformat leaves it unchanged
while any edit to the body flips it. The prefix and suffix digest the
non-blank lines around the definition and only break ties between
definitions whose bodies are identical.
"""

from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.gloss_anchor import ParsedSource, parse_source, text_anchor
from codebase_rag.parser_loader import load_parsers

_PARSERS, _ = load_parsers()


def _parsed(source: str) -> ParsedSource:
    return ParsedSource(source, parse_source(_PARSERS, Path("mod.py"), source))


SRC = """import os


def helper(x):
    return x + 1


def run(v):
    y = helper(v)
    return y * 2


def tail():
    pass
"""


def _anchor(source: str, name: str | None, start: int, end: int):
    anchor = text_anchor(_parsed(source), name, start, end)
    assert anchor is not None
    return anchor


def test_a_pure_rename_keeps_the_quote() -> None:
    before = _anchor(SRC, "run", 8, 10)
    renamed = SRC.replace("def run(v):", "def execute(v):")
    after = _anchor(renamed, "execute", 8, 10)
    assert after.quote == before.quote
    assert before.quote.startswith(cs.ANCHOR_QUOTE_VERSION)


def test_a_body_edit_flips_the_quote() -> None:
    before = _anchor(SRC, "run", 8, 10)
    edited = SRC.replace("return y * 2", "return y * 3")
    assert _anchor(edited, "run", 8, 10).quote != before.quote


def test_a_string_literal_is_kept_exactly_as_written() -> None:
    """The bot review on PR #1966: a text-only reading masked the name and
    collapsed whitespace inside literals too, so a rename plus a literal
    edit was still followed. A literal is a token whose text is the body."""
    src = SRC.replace("return y * 2", 'return "run  x"')
    before = _anchor(src, "run", 8, 10)
    # The name inside the literal is not masked; the literal is the literal.
    renamed = src.replace("def run(v):", "def execute(v):")
    assert _anchor(renamed, "execute", 8, 10).quote == before.quote
    # A literal edit -- to the new name, or just its spacing -- flips it.
    literal_renamed = renamed.replace('"run  x"', '"execute  x"')
    assert _anchor(literal_renamed, "execute", 8, 10).quote != before.quote
    respaced = src.replace('"run  x"', '"run x"')
    assert _anchor(respaced, "run", 8, 10).quote != before.quote


def test_prefix_and_suffix_take_the_neighbouring_non_blank_lines() -> None:
    anchor = _anchor(SRC, "run", 8, 10)
    # Moving the definition keeps its quote but changes its neighbours.
    moved = "import os\n\n\ndef run(v):\n    y = helper(v)\n    return y * 2\n\n\ndef helper(x):\n    return x + 1\n\n\ndef tail():\n    pass\n"
    other = _anchor(moved, "run", 4, 6)
    assert other.quote == anchor.quote
    assert other.prefix != anchor.prefix
    assert other.suffix != anchor.suffix


_CPP_TEMPLATE = """template <typename T>
T run(T a) {
    return a;
}
"""


def _cpp_anchor(source: str, name: str | None, start: int, end: int):
    parsed = ParsedSource(source, parse_source(_PARSERS, Path("mod.cpp"), source))
    anchor = text_anchor(parsed, name, start, end)
    assert anchor is not None
    return anchor


def test_a_templated_cpp_rename_keeps_the_quote() -> None:
    """`template` matched C++'s `template_declaration` as a literal kind.

    Every leaf of a templated definition was then classified literal, so
    the definition's own name was never masked and a pure rename changed
    the quote -- the anchor could not follow it. The JS literal this entry
    exists for is `template_string` (Copilot, #1966).
    """
    before = _cpp_anchor(_CPP_TEMPLATE, "run", 1, 4)
    renamed = _CPP_TEMPLATE.replace("T run(T a)", "T execute(T a)")

    assert _cpp_anchor(renamed, "execute", 1, 4).quote == before.quote


def _js_quote(source: str, name: str) -> str:
    parsed = ParsedSource(source, parse_source(_PARSERS, Path("mod.js"), source))
    anchor = text_anchor(parsed, name, 1, 1)
    assert anchor is not None
    return anchor.quote


_TWO_ON_A_LINE = "function alpha(){return 1} function beta(){return 2}\n"


def test_a_sibling_on_the_same_line_does_not_change_the_quote() -> None:
    """Two declarations can share a line in JS, TS and C++.

    Selecting the quote's leaves by LINE RANGE alone put each one's leaves
    into the other's quote, so editing `beta` made the unchanged `alpha`
    look changed and its note would be re-graded (Copilot, #1808).
    """
    edited_sibling = _TWO_ON_A_LINE.replace("return 2", "return 99")

    assert _js_quote(_TWO_ON_A_LINE, "alpha") == _js_quote(edited_sibling, "alpha")
