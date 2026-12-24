from __future__ import annotations

from codebase_rag.services.graph_service import _apply_memory_limit


class TestApplyMemoryLimit:
    def test_appends_and_preserves_existing_limits(self) -> None:
        assert (
            _apply_memory_limit("MATCH (n) RETURN n;", 4096)
            == "MATCH (n) RETURN n QUERY MEMORY LIMIT 4096 MB;"
        )
        assert (
            _apply_memory_limit("MATCH (n) RETURN n", 256)
            == "MATCH (n) RETURN n QUERY MEMORY LIMIT 256 MB;"
        )
        for existing in (
            "MATCH (n) RETURN n QUERY MEMORY LIMIT 1024 MB;",
            "MATCH (n) RETURN n query memory limit 1024 mb;",
        ):
            assert _apply_memory_limit(existing, 4096) == existing
        for query in ("MATCH (n) RETURN n;\n  ", "MATCH (n) RETURN n  ;"):
            assert (
                _apply_memory_limit(query, 4096)
                == "MATCH (n) RETURN n QUERY MEMORY LIMIT 4096 MB;"
            )
        assert (
            _apply_memory_limit("MATCH (a)-[:CALLS*1..6]->(b)\nRETURN a, b;", 2048)
            == "MATCH (a)-[:CALLS*1..6]->(b)\nRETURN a, b QUERY MEMORY LIMIT 2048 MB;"
        )
        for mb in (128, 256, 1024, 4096, 16384):
            assert f"QUERY MEMORY LIMIT {mb} MB" in _apply_memory_limit(
                "MATCH (n) RETURN n;", mb
            )

    def test_spoofing_comments_and_oversized_limit_replacement(self) -> None:
        assert _apply_memory_limit(
            "MATCH (n) WHERE n.name = 'QUERY MEMORY LIMIT 1 MB' RETURN n;", 512
        ).endswith(" QUERY MEMORY LIMIT 512 MB;")
        comment_spoof = "MATCH (n) RETURN n // QUERY MEMORY LIMIT 1 MB"
        assert (
            _apply_memory_limit(comment_spoof, 512)
            == f"{comment_spoof}\nQUERY MEMORY LIMIT 512 MB;"
        )
        assert (
            _apply_memory_limit("MATCH (n) RETURN n // trailing comment", 256)
            == "MATCH (n) RETURN n // trailing comment\nQUERY MEMORY LIMIT 256 MB;"
        )
        assert (
            _apply_memory_limit("MATCH (n) RETURN 'http://example.com'", 256)
            == "MATCH (n) RETURN 'http://example.com' QUERY MEMORY LIMIT 256 MB;"
        )
        for clause in (
            "QUERY MEMORY LIMIT UNLIMITED;",
            "QUERY MEMORY LIMIT 999999 MB;",
            "QUERY MEMORY LIMIT 64 GB;",
        ):
            assert (
                _apply_memory_limit(f"MATCH (n) RETURN n {clause}", 512)
                == "MATCH (n) RETURN n QUERY MEMORY LIMIT 512 MB;"
            )
        assert (
            _apply_memory_limit(
                "MATCH (n) WHERE n.name = 'foo' /* note */ RETURN n "
                "QUERY MEMORY LIMIT UNLIMITED;",
                512,
            )
            == "MATCH (n) WHERE n.name = 'foo' /* note */ RETURN n QUERY MEMORY LIMIT 512 MB;"
        )
