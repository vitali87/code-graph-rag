import re

import pytest

from codebase_rag import constants as cs
from codebase_rag import exceptions as ex
from codebase_rag.services.llm import (
    _build_keyword_pattern,
    _validate_call_procedures,
    _validate_cypher_read_only,
    _validate_no_memory_limit_override,
    _validate_no_unbounded_paths,
)


class TestBuildKeywordPattern:
    def test_single_word_uses_word_boundaries(self) -> None:
        pattern = _build_keyword_pattern("DELETE")
        assert pattern.search("DELETE n") is not None
        assert pattern.search("XDELETE") is None
        assert pattern.search("DELETEX") is None

    def test_multi_word_allows_whitespace_between_parts(self) -> None:
        pattern = _build_keyword_pattern("LOAD CSV")
        assert pattern.search("LOAD CSV") is not None
        assert pattern.search("LOAD  CSV") is not None
        assert pattern.search("LOAD\nCSV") is not None
        assert pattern.search("LOAD\t CSV") is not None

    def test_multi_word_allows_block_comment_between_parts(self) -> None:
        pattern = _build_keyword_pattern("LOAD CSV")
        assert pattern.search("LOAD/*bypass*/CSV") is not None
        assert pattern.search("LOAD /* comment */ CSV") is not None

    def test_multi_word_allows_single_line_comment_between_parts(self) -> None:
        pattern = _build_keyword_pattern("LOAD CSV")
        assert pattern.search("LOAD //comment\nCSV") is not None
        assert pattern.search("LOAD //\nCSV") is not None

    def test_multi_word_respects_word_boundaries(self) -> None:
        pattern = _build_keyword_pattern("LOAD CSV")
        assert pattern.search("PRELOAD CSV") is None
        assert pattern.search("LOAD CSVX") is None

    def test_single_word_is_case_sensitive_on_input(self) -> None:
        pattern = _build_keyword_pattern("DELETE")
        assert pattern.search("DELETE") is not None
        assert pattern.search("delete") is None

    def test_returns_compiled_pattern(self) -> None:
        pattern = _build_keyword_pattern("SET")
        assert isinstance(pattern, re.Pattern)

    def test_multi_word_has_dotall_flag(self) -> None:
        pattern = _build_keyword_pattern("CREATE INDEX")
        assert pattern.flags & re.DOTALL

    def test_all_dangerous_keywords_produce_valid_patterns(self) -> None:
        for kw in cs.CYPHER_DANGEROUS_KEYWORDS:
            pattern = _build_keyword_pattern(kw)
            assert pattern.search(kw) is not None


class TestValidateCypherReadOnly:
    def test_safe_match_query_passes(self) -> None:
        _validate_cypher_read_only("MATCH (n) RETURN n;")

    def test_safe_match_with_where_passes(self) -> None:
        _validate_cypher_read_only("MATCH (n:Function) WHERE n.name = 'foo' RETURN n;")

    def test_safe_optional_match_passes(self) -> None:
        _validate_cypher_read_only(
            "MATCH (a)-[:CALLS]->(b) OPTIONAL MATCH (b)-[:DEFINES]->(c) RETURN a, b, c;"
        )

    @pytest.mark.parametrize(
        "keyword",
        sorted(cs.CYPHER_DANGEROUS_KEYWORDS),
    )
    def test_rejects_all_dangerous_keywords(self, keyword: str) -> None:
        query = f"MATCH (n) {keyword} n;"
        with pytest.raises(ex.LLMGenerationError):
            _validate_cypher_read_only(query)

    def test_rejects_delete(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="DELETE"):
            _validate_cypher_read_only("MATCH (n) DELETE n;")

    def test_rejects_detach_delete(self) -> None:
        with pytest.raises(ex.LLMGenerationError):
            _validate_cypher_read_only("MATCH (n) DETACH DELETE n;")

    def test_rejects_drop(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="DROP"):
            _validate_cypher_read_only("MATCH (n) DROP INDEX idx;")

    def test_rejects_set(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="SET"):
            _validate_cypher_read_only("MATCH (n) SET n.name = 'x';")

    def test_rejects_merge(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="MERGE"):
            _validate_cypher_read_only("MERGE (n:Node {id: 1});")

    def test_rejects_create(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="CREATE"):
            _validate_cypher_read_only("CREATE (n:Node {name: 'test'});")

    def test_rejects_load_csv(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="LOAD CSV"):
            _validate_cypher_read_only(
                "LOAD CSV FROM 'http://evil.com/data.csv' AS row;"
            )

    def test_rejects_create_index(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="CREATE INDEX"):
            _validate_cypher_read_only("CREATE INDEX ON :Node(name);")

    def test_case_insensitive(self) -> None:
        with pytest.raises(ex.LLMGenerationError):
            _validate_cypher_read_only("match (n) delete n;")

    def test_rejects_block_comment_bypass(self) -> None:
        with pytest.raises(ex.LLMGenerationError):
            _validate_cypher_read_only("LOAD/*bypass*/CSV FROM 'http://evil.com';")

    def test_rejects_single_line_comment_bypass(self) -> None:
        with pytest.raises(ex.LLMGenerationError):
            _validate_cypher_read_only("LOAD //bypass\nCSV FROM 'http://evil.com';")

    def test_does_not_flag_substring_matches(self) -> None:
        _validate_cypher_read_only("MATCH (n) WHERE n.name = 'DATASET' RETURN n;")

    def test_does_not_flag_reset(self) -> None:
        _validate_cypher_read_only("MATCH (n) WHERE n.name = 'RESET' RETURN n;")

    def test_does_not_flag_created_at(self) -> None:
        _validate_cypher_read_only("MATCH (n) WHERE n.created_at > 0 RETURN n;")

    def test_error_includes_keyword_and_query(self) -> None:
        query = "MATCH (n) DELETE n;"
        with pytest.raises(ex.LLMGenerationError, match="DELETE") as exc_info:
            _validate_cypher_read_only(query)
        assert query in str(exc_info.value)

    def test_rejects_foreach(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="FOREACH"):
            _validate_cypher_read_only(
                "MATCH p=(a)-[*]->(b) FOREACH (n IN nodes(p) | SET n.marked = true);"
            )

    def test_rejects_remove(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="REMOVE"):
            _validate_cypher_read_only("MATCH (n) REMOVE n.prop;")

    def test_call_no_longer_in_keyword_blocklist(self) -> None:
        _validate_cypher_read_only("CALL nxalg.strongly_connected_components();")

    def test_rejects_create_constraint(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="CREATE CONSTRAINT"):
            _validate_cypher_read_only(
                "CREATE CONSTRAINT ON (n:Node) ASSERT n.id IS UNIQUE;"
            )

    def test_rejects_multiline_block_comment_bypass(self) -> None:
        with pytest.raises(ex.LLMGenerationError):
            _validate_cypher_read_only("LOAD/*\nbypass\n*/CSV FROM 'http://evil.com';")


class TestValidateNoUnboundedPaths:
    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (n) RETURN n;",
            "MATCH (a)-[:CALLS]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*5]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*1..6]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*..6]->(b) RETURN a, b;",
            "MATCH (a)-[r:CALLS*1..6]->(b) RETURN r;",
            "MATCH (a)-[*1..3]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*2..2]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*1..6 {weight: 1}]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*3 {weight: 1}]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*1..2]->(b) WHERE b.name IN ['*'] RETURN a;",
            "MATCH (a)-[:CALLS]->(b) RETURN [x IN a.xs | x * a.k];",
        ],
    )
    def test_bounded_or_no_varlen_passes(self, query: str) -> None:
        _validate_no_unbounded_paths(query)

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH path = (a)-[:CALLS*]->(b) RETURN path;",
            "MATCH (a)-[:CALLS*1..]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*..]->(b) RETURN a, b;",
            "MATCH (a)-[*]->(b) RETURN a, b;",
            "MATCH (a)-[r:CALLS*]->(b) RETURN r;",
            "MATCH (a)-[:CALLS*10..]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS* {weight: 1}]->(b) RETURN a, b;",
            'MATCH (a)-[:CALLS* {x: "*"}]->(b) RETURN a;',
            "MATCH (a)-[:CALLS*{x: '1..3'}]->(b) RETURN a;",
            "MATCH (a)-[:CALLS*1.. {weight: 1}]->(b) RETURN a, b;",
            "MATCH (a) - [:CALLS*] -> (b) RETURN a, b;",
        ],
    )
    def test_unbounded_varlen_rejected(self, query: str) -> None:
        with pytest.raises(ex.LLMGenerationError, match="unbounded"):
            _validate_no_unbounded_paths(query)

    def test_error_includes_query(self) -> None:
        query = "MATCH (a)-[:CALLS*]->(b) RETURN a;"
        with pytest.raises(ex.LLMGenerationError) as exc_info:
            _validate_no_unbounded_paths(query)
        assert query in str(exc_info.value)

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (a)-[`r]x`*]->(b) RETURN a;",
            "MATCH (a)-[:`CALLS]`*1..]->(b) RETURN a;",
            "MATCH (a)-[`]`:CALLS*..]->(b) RETURN a;",
        ],
        ids=["variable", "type", "variable-then-type"],
    )
    def test_a_bracket_inside_a_backtick_name_does_not_hide_the_range(
        self, query: str
    ) -> None:
        # A backtick name is a name, whatever it holds: its `]` does not
        # close the relationship, so the `*` after it is still the range.
        with pytest.raises(ex.LLMGenerationError, match="unbounded"):
            _validate_no_unbounded_paths(query)

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (a)-[`*`*1..3]->(b) RETURN a;",
            "MATCH (a)-[`x*]`:CALLS]->(b) RETURN a;",
        ],
        ids=["star-in-name", "star-then-bracket-in-name"],
    )
    def test_a_star_inside_a_backtick_name_is_not_a_range(self, query: str) -> None:
        _validate_no_unbounded_paths(query)


class TestValidateCallProcedures:
    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (n) RETURN n;",
            "CALL nxalg.strongly_connected_components() YIELD components RETURN components;",
            "CALL nxalg.simple_cycles() YIELD cycles RETURN cycles LIMIT 10;",
            "CALL nxalg.topological_sort() YIELD nodes RETURN nodes;",
            "CALL pagerank.get() YIELD node, rank RETURN node, rank ORDER BY rank DESC LIMIT 10;",
            "CALL betweenness_centrality.get() YIELD node, betweenness_centrality RETURN node;",
            "CALL community_detection.get() YIELD node, community_id RETURN node, community_id;",
            "CALL leiden_community_detection.get() YIELD node, community_id RETURN node;",
            "CALL weakly_connected_components.get() YIELD node, component_id RETURN node;",
            "CALL graph_util.ancestors(node) YIELD ancestors RETURN ancestors;",
            "CALL path.expand(start, ['CALLS>'], ['Function'], 1, 6) YIELD path RETURN path;",
            "CALL algo.all_simple_paths(src, tgt, ['CALLS'], 10) YIELD paths RETURN paths;",
            "CALL bridges.get() YIELD bridges RETURN bridges;",
            "CALL biconnected_components.get() YIELD components RETURN components;",
        ],
    )
    def test_allowed_procedure_passes(self, query: str) -> None:
        _validate_call_procedures(query)

    @pytest.mark.parametrize(
        "query",
        [
            "CALL db.schema.visualization();",
            "CALL refactor.merge_nodes([a, b]) YIELD node RETURN node;",
            "CALL create.node(['Foo'], {x: 1}) YIELD node RETURN node;",
            "CALL export_util.json('out.json');",
            "CALL migrate.postgresql('...') YIELD row RETURN row;",
            "CALL mg.load('mod');",
            "CALL csv_utils.create_csv_file('a','b');",
            "CALL link_prediction.train();",
        ],
    )
    def test_disallowed_procedure_rejected(self, query: str) -> None:
        with pytest.raises(ex.LLMGenerationError, match="outside the read-only"):
            _validate_call_procedures(query)

    def test_call_is_case_insensitive(self) -> None:
        _validate_call_procedures(
            "call nxalg.strongly_connected_components() YIELD components RETURN components;"
        )

    def test_error_includes_procedure_name(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="refactor.merge_nodes"):
            _validate_call_procedures(
                "CALL refactor.merge_nodes([a, b]) YIELD n RETURN n;"
            )


class TestCypherResourceLimitsHardening:
    """SOSSF 21357: huge hop bounds, quantified relationships/QPPs, memory overrides."""

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (a)-[:CALLS*1..1000000000]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*50]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS*..25]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS]->+(b) RETURN a, b;",
            "MATCH (a)-[:CALLS]->*(b) RETURN a, b;",
            "MATCH (a)-[:CALLS]->{1,}(b) RETURN a, b;",
            "MATCH (a)-[:CALLS]->{1,500}(b) RETURN a, b;",
            "MATCH (a)<-[:CALLS]-+(b) RETURN a, b;",
            "MATCH ((a)-[:CALLS]->(b))+ RETURN a, b;",
            "MATCH ((a)-[:CALLS]->(b))* RETURN a, b;",
            "MATCH ((a)-[:CALLS]->(b)){1,} RETURN a, b;",
            "MATCH ((a)-[:CALLS]->(b)){1,100} RETURN a, b;",
            "MATCH ((a)-->(b))+ RETURN a, b;",
            "MATCH((a)-[:CALLS]->(b))+ RETURN a, b;",
            "MATCH SHORTEST 1 ((a)-[:CALLS]->(b))+ RETURN a, b;",
            "MATCH (a)-[r:CALLS WHERE 1 IN [1]]->+(b) RETURN a, b;",
            "MATCH (a)-[r:CALLS WHERE 1 IN [1]]->{1,}(b) RETURN a, b;",
            "MATCH (a)-[r:CALLS*1.. WHERE 1 IN [1]]->(b) RETURN a, b;",
            "MATCH (a)-[r:CALLS {tags: [1]} *1..]->(b) RETURN a, b;",
            "MATCH ((a)-[r:CALLS WHERE 1 IN [1]]->(b))+ RETURN a, b;",
        ],
    )
    def test_excessive_and_quantified_paths_are_rejected(self, query: str) -> None:
        with pytest.raises(ex.LLMGenerationError):
            _validate_no_unbounded_paths(query)

    @pytest.mark.parametrize(
        "query",
        [
            "MATCH (a)-[:CALLS*1..20]->(b) RETURN a, b;",
            "MATCH (a)-[:CALLS]->{1,6}(b) RETURN a, b;",
            "MATCH ((a)-[:CALLS]->(b)){1,5} RETURN a, b;",
            "MATCH (a)-[:CALLS]->(b) RETURN (a.x + b.y) * 2, (a.x - b.y) + 1;",
            "MATCH (n) RETURN (n.end_line - (n.start_line)) + 1 AS lines;",
            "MATCH (n) RETURN ((n.end_line + 1) - (n.start_line + 2)) + 3 AS lines;",
            "MATCH (a) RETURN size([(a)-[:CALLS]->(b) | b]) * 2 AS score;",
            "MATCH (a) RETURN size([(a)-[:CALLS]->(b) | b]) + 1 AS score;",
            "MATCH (a) RETURN (size([(a)-[:CALLS]->(b) | b])) * 2 AS score;",
            "MATCH (a) RETURN size((a)-[:CALLS]->(b)) * 2 AS score;",
            "MATCH (a) RETURN size ((a)-[:CALLS]->(b)) + 1 AS score;",
            "MATCH (n) RETURN n.items[0] - +1 AS delta;",
            "MATCH (a)-[r:CALLS WHERE 1 IN [1]]->{1,5}(b) RETURN a, b;",
            "MATCH (a)-[r:CALLS*1..5 WHERE 1 IN [1]]->(b) RETURN a, b;",
            "MATCH ((a)-[r:CALLS WHERE 1 IN [1]]->(b)){1,5} RETURN a, b;",
        ],
    )
    def test_bounded_quantified_paths_and_arithmetic_still_pass(
        self, query: str
    ) -> None:
        _validate_no_unbounded_paths(query)

    def test_memory_limit_override_in_llm_query_is_rejected(self) -> None:
        with pytest.raises(ex.LLMGenerationError, match="QUERY MEMORY LIMIT"):
            _validate_no_memory_limit_override(
                "MATCH (n) RETURN n QUERY MEMORY LIMIT UNLIMITED;"
            )
        with pytest.raises(ex.LLMGenerationError, match="QUERY MEMORY LIMIT"):
            _validate_no_memory_limit_override(
                "MATCH (n) RETURN n QUERY /*bypass*/ MEMORY LIMIT 99999 MB;"
            )
        # Inside a string literal it is inert data, not a clause.
        _validate_no_memory_limit_override(
            "MATCH (n) WHERE n.name = 'QUERY MEMORY LIMIT' RETURN n;"
        )
