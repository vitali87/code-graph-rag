from __future__ import annotations

import pytest

from codebase_rag import constants as cs
from codebase_rag import exceptions as ex
from codebase_rag.graph_dialects import DIALECT_MEMGRAPH, get_dialect
from codebase_rag.services.cypher_guard import (
    check_plan,
    is_allowed_procedure,
    mask_literals_and_comments,
    memgraph_plan_operators,
    neo4j_plan_operators,
)
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.services.llm import (
    _validate_call_procedures,
    _validate_cypher_read_only,
)
from codebase_rag.types_defs import PropertyDict

_READ_PLAN = [
    " * Limit",
    " * OrderBy {n, count(m)}",
    " * Produce {n, count(m)}",
    " * Aggregate {COUNT-1} {n}",
    " * ExpandVariable (n)-[r]->(m)",
    " * Filter {n.name}",
    " * ScanAll (n)",
    " * Once",
]
_PAGERANK_PLAN = [
    " * Produce {node, rank}",
    " * CallProcedure<pagerank.get> {node, rank}",
    " * Once",
]
_SUBQUERY_WRITE_PLAN = [
    " * Produce {x}",
    " * Apply",
    " |\\ ",
    " | * Produce {x}",
    " | * CreateNode",
    " | * Produce {n}",
    " | * Once",
    " * ScanAll (n)",
    " * Once",
]


def _check_memgraph(rows: list[str], query: str) -> None:
    check_plan(memgraph_plan_operators(rows), query)


def test_mask_literals_comments_and_backticks() -> None:
    for raw, expected in (
        ("WHERE f.name = 'delete' RETURN f", "WHERE f.name = '' RETURN f"),
        ('RETURN "SET x"', "RETURN ''"),
        (r"RETURN 'a\' DELETE n' AS x", "RETURN '' AS x"),
        ("CALL `mg.create_module_file`('a')", "CALL mg.create_module_file('')"),
        ("RETURN `a``b`", "RETURN a`b"),
        ("CALL/*x*/mg.x() // tail\nRETURN 1", "CALL mg.x()  \nRETURN 1"),
        ("RETURN '//' , 1", "RETURN '' , 1"),
    ):
        assert mask_literals_and_comments(raw) == expected, raw

    for unterminated in (
        "RETURN 'unterminated DELETE",
        "RETURN 1 /* DELETE",
        "CALL `mg.x",
    ):
        assert mask_literals_and_comments(unterminated) == unterminated

    for raw, expected in (
        ("MATCH (a)-[`r]x`*]->(b)", "MATCH (a)-[_*]->(b)"),
        ("MATCH (a)-[`*`:`T]`]->(b)", "MATCH (a)-[_:_]->(b)"),
        ("RETURN `a``b`, 'x'", "RETURN _, ''"),
        ("MATCH (a)-[`r]*]->(b)", "MATCH (a)-[`r]*]->(b)"),
    ):
        assert mask_literals_and_comments(raw, unquote_identifiers=False) == expected


def test_procedure_allowlist_and_text_validators_through_quoting() -> None:
    for allowed in ("pagerank.get", "nxalg.simple_cycles", "graph_util.ancestors"):
        assert is_allowed_procedure(allowed), allowed
    for denied in (
        *sorted(cs.CYPHER_DENIED_PROCEDURES),
        "mg.create_module_file",
        "export_util.json",
        "SCHEMA.assert",
    ):
        assert is_allowed_procedure(denied) is False, denied

    for hidden in (
        "MATCH (n:Project) CALL `mg.create_module_file`('p.py', 'x') YIELD path RETURN path;",
        "MATCH (n) CALL /*c*/ export_util.json('/tmp/x.json');",
        "MATCH (n) CALL // c\n export_util.json('/tmp/x.json');",
        "MATCH (n) CALL `mg`.`create_module_file`('p.py', 'x') YIELD path RETURN path;",
        "MATCH (n) CALL mg . create_module_file('p.py', 'x') YIELD path RETURN path;",
        "MATCH (n) CALL schema.assert({}, {}, {}, true) YIELD label RETURN label;",
        "MATCH (n) WITH collect(n) AS ns CALL graph_util.chain_nodes(ns, 'X') YIELD connections RETURN 1;",
    ):
        with pytest.raises(ex.LLMGenerationError, match="outside the read-only"):
            _validate_call_procedures(hidden)

    for literal_safe in (
        "MATCH (f:Function) WHERE f.name = 'delete' RETURN f;",
        "MATCH (f:Function) WHERE f.name STARTS WITH 'set' RETURN f;",
        'MATCH (f:Function) WHERE f.name = "create_user" RETURN f;',
        "MATCH (f:Function) // find merge helpers\nRETURN f;",
    ):
        _validate_cypher_read_only(literal_safe)
    with pytest.raises(ex.LLMGenerationError, match="DELETE"):
        _validate_cypher_read_only("MATCH (n) WHERE n.x = 'a' DETACH DELETE n;")


def test_memgraph_plan_guard_allows_reads_and_refuses_writes_and_bad_plans() -> None:
    _check_memgraph(_READ_PLAN, "q")
    _check_memgraph(_PAGERANK_PLAN, "q")

    for op in (
        "CreateNode",
        "CreateExpand (a)-[anon3:R]->(b)",
        "SetProperty",
        "SetProperties",
        "SetLabels",
        "RemoveProperty",
        "RemoveLabels",
        "Delete",
        "Merge",
        "Foreach",
        "LoadCsv {r}",
        "SomeFutureWrite",
    ):
        with pytest.raises(ex.ReadOnlyQueryError):
            _check_memgraph([" * EmptyResult", f" * {op}", " * Once"], "q")

    with pytest.raises(ex.ReadOnlyQueryError, match="CreateNode"):
        _check_memgraph(_SUBQUERY_WRITE_PLAN, "q")
    for proc in ("mg.create_module_file", "graph_util.chain_nodes", "schema.assert"):
        with pytest.raises(ex.ReadOnlyQueryError, match=proc):
            _check_memgraph([f" * CallProcedure<{proc}> {{path}}"], "q")
    with pytest.raises(ex.ReadOnlyQueryError, match="no plan"):
        check_plan([], "q")
    with pytest.raises(ex.ReadOnlyQueryError, match="CallProcedure"):
        _check_memgraph([" * CallProcedure pagerank.get"], "q")


def test_fetch_read_only_plans_then_runs_and_blocks_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for plan, should_pass in ((_READ_PLAN, True), (_SUBQUERY_WRITE_PLAN, False)):
        executed: list[str] = []

        def fake_execute(
            self: MemgraphIngestor,
            query: str,
            params: PropertyDict | None = None,
            _plan: list[str] = plan,
            _executed: list[str] = executed,
        ) -> list[dict[str, str]]:
            _executed.append(query)
            if query.startswith(cs.CYPHER_EXPLAIN_PREFIX):
                return [{"QUERY PLAN": row} for row in _plan]
            return [{"name": "f"}]

        monkeypatch.setattr(MemgraphIngestor, "_execute_query", fake_execute)
        ingestor = MemgraphIngestor(
            host="localhost", port=7687, dialect=get_dialect(DIALECT_MEMGRAPH)
        )
        if should_pass:
            assert ingestor.fetch_read_only("MATCH (n) RETURN n") == [{"name": "f"}]
            assert len(executed) == 2 and executed[0].startswith(
                cs.CYPHER_EXPLAIN_PREFIX
            )
        else:
            with pytest.raises(ex.ReadOnlyQueryError):
                ingestor.fetch_read_only(
                    "MATCH (n) CALL { CREATE (x:Y) RETURN x } RETURN x"
                )
            assert len(executed) == 1 and executed[0].startswith(
                cs.CYPHER_EXPLAIN_PREFIX
            )


def test_neo4j_plan_guard_allows_reads_and_refuses_writes() -> None:
    check_plan(
        neo4j_plan_operators(
            [
                ("ProduceResults@neo4j", "`n.name`"),
                ("Projection@neo4j", "n.name AS `n.name`"),
                ("Expand(All)@neo4j", "(a)-[:CALLS]->(b)"),
                ("VarLengthExpand(Into)@neo4j", "(a)-[:CALLS*1..6]->(a)"),
                ("NodeUniqueIndexSeekByRange@neo4j", "a:Function"),
                ("DirectedRelationshipTypeScan@neo4j", "(a)-[r:CALLS]->(b)"),
                ("ProcedureCall@neo4j", "pagerank.get() :: (node :: NODE)"),
            ]
        ),
        "q",
    )
    for bad_op in (
        ("SetNodePropertiesFromMap@neo4j", ""),
        ("DetachDelete@neo4j", "n"),
        ("SetProperty@neo4j", "n.x = $autoint_0"),
        ("Merge@neo4j", "CREATE (anon_0:X)"),
        ("Create@neo4j", "(n:X)"),
        ("RemoveLabels@neo4j", "n:L"),
        ("Foreach@neo4j", "i IN [1], CREATE (anon_0:A)"),
        ("LoadCSV@neo4j", "r"),
    ):
        with pytest.raises(ex.ReadOnlyQueryError):
            check_plan(
                neo4j_plan_operators([("ProduceResults@neo4j", ""), bad_op]), "q"
            )

    proc_ops = neo4j_plan_operators(
        [("ProcedureCall@neo4j", "db.labels() :: (label :: STRING)")]
    )
    assert proc_ops[0].procedure == "db.labels"
    with pytest.raises(ex.ReadOnlyQueryError, match="db.labels"):
        check_plan(proc_ops, "q")
