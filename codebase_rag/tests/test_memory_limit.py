from __future__ import annotations

import pytest

from codebase_rag.services.graph_service import _apply_memory_limit


class TestApplyMemoryLimit:
    def test_appends_hint_to_simple_query(self) -> None:
        result = _apply_memory_limit("MATCH (n) RETURN n;", 4096)
        assert result == "MATCH (n) RETURN n QUERY MEMORY LIMIT 4096 MB;"

    def test_appends_hint_when_no_trailing_semicolon(self) -> None:
        result = _apply_memory_limit("MATCH (n) RETURN n", 256)
        assert result == "MATCH (n) RETURN n QUERY MEMORY LIMIT 256 MB;"

    def test_preserves_existing_hint(self) -> None:
        query = "MATCH (n) RETURN n QUERY MEMORY LIMIT 1024 MB;"
        assert _apply_memory_limit(query, 4096) == query

    def test_preserves_existing_hint_case_insensitive(self) -> None:
        query = "MATCH (n) RETURN n query memory limit 1024 mb;"
        assert _apply_memory_limit(query, 4096) == query

    def test_handles_trailing_whitespace(self) -> None:
        result = _apply_memory_limit("MATCH (n) RETURN n;\n  ", 4096)
        assert result == "MATCH (n) RETURN n QUERY MEMORY LIMIT 4096 MB;"

    def test_handles_whitespace_before_semicolon(self) -> None:
        result = _apply_memory_limit("MATCH (n) RETURN n  ;", 4096)
        assert result == "MATCH (n) RETURN n QUERY MEMORY LIMIT 4096 MB;"

    def test_handles_multiline_query(self) -> None:
        query = "MATCH (a)-[:CALLS*1..6]->(b)\nRETURN a, b;"
        result = _apply_memory_limit(query, 2048)
        assert result == (
            "MATCH (a)-[:CALLS*1..6]->(b)\nRETURN a, b QUERY MEMORY LIMIT 2048 MB;"
        )

    @pytest.mark.parametrize("mb", [128, 256, 1024, 4096, 16384])
    def test_uses_configured_megabytes(self, mb: int) -> None:
        result = _apply_memory_limit("MATCH (n) RETURN n;", mb)
        assert f"QUERY MEMORY LIMIT {mb} MB" in result

    def test_string_literal_cannot_spoof_memory_limit(self) -> None:
        query = "MATCH (n) WHERE n.name = 'QUERY MEMORY LIMIT 1 MB' RETURN n;"
        result = _apply_memory_limit(query, 512)
        assert result.endswith(" QUERY MEMORY LIMIT 512 MB;")

    def test_comment_cannot_spoof_memory_limit(self) -> None:
        query = "MATCH (n) RETURN n // QUERY MEMORY LIMIT 1 MB"
        result = _apply_memory_limit(query, 512)
        assert result == f"{query}\nQUERY MEMORY LIMIT 512 MB;"

    def test_trailing_line_comment_does_not_swallow_appended_limit(self) -> None:
        query = "MATCH (n) RETURN n // trailing comment"
        result = _apply_memory_limit(query, 256)
        assert (
            result
            == "MATCH (n) RETURN n // trailing comment\nQUERY MEMORY LIMIT 256 MB;"
        )

    def test_string_ending_with_slashes_is_not_mistaken_for_comment(self) -> None:
        query = "MATCH (n) RETURN 'http://example.com'"
        result = _apply_memory_limit(query, 256)
        assert (
            result == "MATCH (n) RETURN 'http://example.com' QUERY MEMORY LIMIT 256 MB;"
        )

    @pytest.mark.parametrize(
        "clause",
        [
            "QUERY MEMORY LIMIT UNLIMITED;",
            "QUERY MEMORY LIMIT 999999 MB;",
            "QUERY MEMORY LIMIT 64 GB;",
        ],
    )
    def test_unlimited_or_larger_trailing_limit_is_replaced(self, clause: str) -> None:
        query = f"MATCH (n) RETURN n {clause}"
        result = _apply_memory_limit(query, 512)
        assert result == "MATCH (n) RETURN n QUERY MEMORY LIMIT 512 MB;"

    def test_replacing_trailing_limit_preserves_prefix_with_literals_and_comments(
        self,
    ) -> None:
        query = (
            "MATCH (n) WHERE n.name = 'foo' /* note */ RETURN n "
            "QUERY MEMORY LIMIT UNLIMITED;"
        )
        result = _apply_memory_limit(query, 512)
        assert (
            result
            == "MATCH (n) WHERE n.name = 'foo' /* note */ RETURN n QUERY MEMORY LIMIT 512 MB;"
        )
