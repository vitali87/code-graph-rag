"""Whole-output pins for `_clean_cypher_response`'s branches."""

from __future__ import annotations

from codebase_rag.services.llm import _clean_cypher_response

MATCH = "MATCH (n) RETURN n"
MATCH_SEMI = "MATCH (n) RETURN n;"


def test_fenced_blocks() -> None:
    for raw, expected in (
        ("```MATCH (n) RETURN n```", MATCH_SEMI),
        ("```cypher\nMATCH (n) RETURN n\n```", MATCH_SEMI),
        ("```CYPHER\nMATCH (n) RETURN n\n```", MATCH_SEMI),
        ("Here you go:\n```cypher\nMATCH (n) RETURN n\n```", MATCH_SEMI),
        ("```MATCH (n) RETURN n", "```MATCH (n) RETURN n;"),
        ("``````", ";"),
    ):
        assert _clean_cypher_response(raw) == expected, raw


def test_markdown_stripping_and_prefix_order() -> None:
    for raw, expected in (
        ("**Query:** MATCH (n) RETURN n", MATCH_SEMI),
        ("**Note** MATCH (n) RETURN n", MATCH_SEMI),
        ("**Query**: MATCH (n) RETURN n", MATCH_SEMI),
        ("**Q**::Q", ":Q;"),
        ("**A**: **B**: MATCH (n) RETURN n", MATCH_SEMI),
        ("**A:** **B:** MATCH (n) RETURN n", MATCH_SEMI),
        ("**Query MATCH (n) RETURN n", "**Query MATCH (n) RETURN n;"),
        ("`MATCH (n) RETURN n`", MATCH_SEMI),
        ("cypher MATCH (n) RETURN n", MATCH_SEMI),
        ("CYPHER MATCH (n) RETURN n", MATCH_SEMI),
        ("**Q:** cypher MATCH (n) RETURN n", MATCH_SEMI),
    ):
        assert _clean_cypher_response(raw) == expected, raw


def test_termination_whitespace_and_multiline() -> None:
    multiline = "MATCH (n)\nWHERE n.type = 'class'\nRETURN n.name"
    for raw, expected in (
        (MATCH, MATCH_SEMI),
        (MATCH_SEMI, MATCH_SEMI),
        ("   MATCH (n) RETURN n   ", MATCH_SEMI),
        ("", ";"),
        ("   ", ";"),
        (multiline, multiline + ";"),
    ):
        assert _clean_cypher_response(raw) == expected, raw
