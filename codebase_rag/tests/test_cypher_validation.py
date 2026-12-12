from __future__ import annotations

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


def test_build_keyword_pattern_boundaries_comments_and_all_keywords() -> None:
    pat = _build_keyword_pattern("DELETE")
    assert isinstance(pat, re.Pattern)
    assert pat.search("DELETE n") is not None
    assert pat.search("XDELETE") is None
    assert pat.search("DELETEX") is None
    assert pat.search("delete") is None

    mw = _build_keyword_pattern("LOAD CSV")
    assert mw.flags & re.DOTALL
    for matching in (
        "LOAD CSV",
        "LOAD  CSV",
        "LOAD\nCSV",
        "LOAD\t CSV",
        "LOAD/*bypass*/CSV",
        "LOAD /* comment */ CSV",
        "LOAD //comment\nCSV",
        "LOAD //\nCSV",
    ):
        assert mw.search(matching) is not None, matching
    assert mw.search("PRELOAD CSV") is None
    assert mw.search("LOAD CSVX") is None

    for kw in cs.CYPHER_DANGEROUS_KEYWORDS:
        assert _build_keyword_pattern(kw).search(kw) is not None, kw


def test_validate_cypher_read_only_allows_reads_and_rejects_writes_and_bypasses() -> (
    None
):
    for safe in (
        "MATCH (n) RETURN n;",
        "MATCH (n:Function) WHERE n.name = 'foo' RETURN n;",
        "MATCH (a)-[:CALLS]->(b) OPTIONAL MATCH (b)-[:DEFINES]->(c) RETURN a, b, c;",
        "MATCH (n) WHERE n.name = 'DATASET' RETURN n;",
        "MATCH (n) WHERE n.name = 'RESET' RETURN n;",
        "MATCH (n) WHERE n.created_at > 0 RETURN n;",
        "CALL nxalg.strongly_connected_components();",
    ):
        _validate_cypher_read_only(safe)

    for kw in sorted(cs.CYPHER_DANGEROUS_KEYWORDS):
        with pytest.raises(ex.LLMGenerationError):
            _validate_cypher_read_only(f"MATCH (n) {kw} n;")

    for unsafe in (
        "MATCH (n) DELETE n;",
        "MATCH (n) DETACH DELETE n;",
        "MATCH (n) DROP INDEX idx;",
        "MATCH (n) SET n.name = 'x';",
        "MERGE (n:Node {id: 1});",
        "CREATE (n:Node {name: 'test'});",
        "LOAD CSV FROM 'http://evil.com/data.csv' AS row;",
        "CREATE INDEX ON :Node(name);",
        "CREATE CONSTRAINT ON (n:Node) ASSERT n.id IS UNIQUE;",
        "MATCH p=(a)-[*]->(b) FOREACH (n IN nodes(p) | SET n.marked = true);",
        "MATCH (n) REMOVE n.prop;",
        "match (n) delete n;",
        "LOAD/*bypass*/CSV FROM 'http://evil.com';",
        "LOAD //bypass\nCSV FROM 'http://evil.com';",
        "LOAD/*\nbypass\n*/CSV FROM 'http://evil.com';",
    ):
        with pytest.raises(ex.LLMGenerationError):
            _validate_cypher_read_only(unsafe)

    query = "MATCH (n) DELETE n;"
    with pytest.raises(ex.LLMGenerationError, match="DELETE") as exc_info:
        _validate_cypher_read_only(query)
    assert query in str(exc_info.value)


def test_validate_no_unbounded_excessive_or_quantified_paths() -> None:
    for safe in (
        "MATCH (n) RETURN n;",
        "MATCH (a)-[:CALLS]->(b) RETURN a, b;",
        "MATCH (a)-[:CALLS*5]->(b) RETURN a, b;",
        "MATCH (a)-[:CALLS*1..6]->(b) RETURN a, b;",
        "MATCH (a)-[:CALLS*..6]->(b) RETURN a, b;",
        "MATCH (a)-[*1..3]->(b) RETURN a, b;",
        "MATCH (a)-[:CALLS*1..6 {weight: 1}]->(b) RETURN a, b;",
        "MATCH (a)-[:CALLS*1..2]->(b) WHERE b.name IN ['*'] RETURN a;",
        "MATCH (a)-[:CALLS]->(b) RETURN [x IN a.xs | x * a.k];",
        "MATCH (a)-[`*`*1..3]->(b) RETURN a;",
        "MATCH (a)-[`x*]`:CALLS]->(b) RETURN a;",
        "MATCH (a)-[:CALLS*1..20]->(b) RETURN a, b;",
        "MATCH (a)-[:CALLS]->{1,6}(b) RETURN a, b;",
        "MATCH ((a)-[:CALLS]->(b)){1,5} RETURN a, b;",
        "MATCH (a)-[:CALLS]->(b) RETURN (a.x + b.y) * 2, (a.x - b.y) + 1;",
        "MATCH (a) RETURN size([(a)-[:CALLS]->(b) | b]) * 2 AS score;",
        "MATCH (a) RETURN size((a)-[:CALLS]->(b)) * 2 AS score;",
        "MATCH (n) RETURN n.items[0] - +1 AS delta;",
        "MATCH (a)-[r:CALLS WHERE 1 IN [1]]->{1,5}(b) RETURN a, b;",
        "MATCH (a)-[r:CALLS*1..5 WHERE 1 IN [1]]->(b) RETURN a, b;",
        "MATCH ((a)-[r:CALLS WHERE 1 IN [1]]->(b)){1,5} RETURN a, b;",
    ):
        _validate_no_unbounded_paths(safe)

    for unsafe in (
        "MATCH path = (a)-[:CALLS*]->(b) RETURN path;",
        "MATCH (a)-[:CALLS*1..]->(b) RETURN a, b;",
        "MATCH (a)-[:CALLS*..]->(b) RETURN a, b;",
        "MATCH (a)-[*]->(b) RETURN a, b;",
        "MATCH (a)-[:CALLS* {weight: 1}]->(b) RETURN a, b;",
        'MATCH (a)-[:CALLS* {x: "*"}]->(b) RETURN a;',
        "MATCH (a)-[:CALLS*{x: '1..3'}]->(b) RETURN a;",
        "MATCH (a)-[`r]x`*]->(b) RETURN a;",
        "MATCH (a)-[:`CALLS]`*1..]->(b) RETURN a;",
        "MATCH (a)-[`]`:CALLS*..]->(b) RETURN a;",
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
        "MATCH SHORTEST 1 ((a)-[:CALLS]->(b))+ RETURN a, b;",
        "MATCH (a)-[r:CALLS WHERE 1 IN [1]]->+(b) RETURN a, b;",
        "MATCH (a)-[r:CALLS*1.. WHERE 1 IN [1]]->(b) RETURN a, b;",
        "MATCH (a)-[r:CALLS {tags: [1]} *1..]->(b) RETURN a, b;",
        "MATCH ((a)-[r:CALLS WHERE 1 IN [1]]->(b))+ RETURN a, b;",
    ):
        with pytest.raises(ex.LLMGenerationError):
            _validate_no_unbounded_paths(unsafe)

    q = "MATCH (a)-[:CALLS*]->(b) RETURN a;"
    with pytest.raises(ex.LLMGenerationError, match="unbounded") as exc_info:
        _validate_no_unbounded_paths(q)
    assert q in str(exc_info.value)


def test_validate_call_procedures_allowlist_and_denylist() -> None:
    for allowed in (
        "MATCH (n) RETURN n;",
        "CALL nxalg.strongly_connected_components() YIELD components RETURN components;",
        "call nxalg.simple_cycles() YIELD cycles RETURN cycles LIMIT 10;",
        "CALL pagerank.get() YIELD node, rank RETURN node, rank;",
        "CALL betweenness_centrality.get() YIELD node RETURN node;",
        "CALL community_detection.get() YIELD node RETURN node;",
        "CALL leiden_community_detection.get() YIELD node RETURN node;",
        "CALL weakly_connected_components.get() YIELD node RETURN node;",
        "CALL graph_util.ancestors(node) YIELD ancestors RETURN ancestors;",
        "CALL path.expand(start, ['CALLS>'], ['Function'], 1, 6) YIELD path RETURN path;",
        "CALL algo.all_simple_paths(src, tgt, ['CALLS'], 10) YIELD paths RETURN paths;",
        "CALL bridges.get() YIELD bridges RETURN bridges;",
        "CALL biconnected_components.get() YIELD components RETURN components;",
    ):
        _validate_call_procedures(allowed)

    for disallowed in (
        "CALL db.schema.visualization();",
        "CALL refactor.merge_nodes([a, b]) YIELD node RETURN node;",
        "CALL create.node(['Foo'], {x: 1}) YIELD node RETURN node;",
        "CALL export_util.json('out.json');",
        "CALL migrate.postgresql('...') YIELD row RETURN row;",
        "CALL mg.load('mod');",
        "CALL csv_utils.create_csv_file('a','b');",
        "CALL link_prediction.train();",
    ):
        with pytest.raises(ex.LLMGenerationError, match="outside the read-only"):
            _validate_call_procedures(disallowed)

    with pytest.raises(ex.LLMGenerationError, match="refactor.merge_nodes"):
        _validate_call_procedures("CALL refactor.merge_nodes([a, b]) YIELD n RETURN n;")


def test_memory_limit_override_in_llm_query_is_rejected() -> None:
    for bad in (
        "MATCH (n) RETURN n QUERY MEMORY LIMIT UNLIMITED;",
        "MATCH (n) RETURN n QUERY /*bypass*/ MEMORY LIMIT 99999 MB;",
    ):
        with pytest.raises(ex.LLMGenerationError, match="QUERY MEMORY LIMIT"):
            _validate_no_memory_limit_override(bad)
    _validate_no_memory_limit_override(
        "MATCH (n) WHERE n.name = 'QUERY MEMORY LIMIT' RETURN n;"
    )
