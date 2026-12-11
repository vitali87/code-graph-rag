"""Cypher prompt contracts: backend matching (#1813), project scoping, and relationship context."""

from __future__ import annotations

import re
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import prompts
from codebase_rag.cypher_queries import CYPHER_EXAMPLE_FUNCTION_CALLERS
from codebase_rag.exceptions import LLMGenerationError
from codebase_rag.graph_dialects import DIALECT_MEMGRAPH, DIALECT_NEO4J
from codebase_rag.services.llm import CypherGenerator, _validate_call_procedures

_CALL_RE = re.compile(r"CALL\s+([A-Za-z_][\w.]*)\s*\(")


def _recommended_procedures(backend: str | None) -> set[str]:
    return set(_CALL_RE.findall(prompts.build_cypher_query_rules(backend)))  # type: ignore[arg-type]


def test_backend_rules_catalogue_and_alternatives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Memgraph keeps MAGE catalogue; Neo4j recommends no procedures & offers built-ins.
    assert _recommended_procedures(DIALECT_NEO4J) == set()
    mg_procs = _recommended_procedures(DIALECT_MEMGRAPH)
    assert {
        "nxalg.strongly_connected_components",
        "pagerank.get",
        "path.expand",
    } <= mg_procs
    assert len(mg_procs) > 15

    neo_rules = prompts.build_cypher_query_rules(DIALECT_NEO4J)
    assert "shortestPath(" in neo_rules and "[:CALLS*1..6]" in neo_rules
    assert "MAGE catalogue" in neo_rules
    assert "EXISTS { (a)-[:CALLS]->(b) }" in neo_rules
    assert "use a MAGE procedure" in prompts.build_cypher_query_rules(DIALECT_MEMGRAPH)
    assert "use a MAGE procedure" not in neo_rules

    for m in re.finditer(r"exists", neo_rules, re.IGNORECASE):
        win = neo_rules[max(0, m.start() - 120) : m.end() + 120].lower()
        assert "removed" not in win and "deprecated" not in win

    # Backend is read at call time, not frozen at import time.
    monkeypatch.setattr(prompts.settings, "GRAPH_BACKEND", DIALECT_NEO4J)
    assert _recommended_procedures(None) == set()
    monkeypatch.setattr(prompts.settings, "GRAPH_BACKEND", DIALECT_MEMGRAPH)
    assert "nxalg.simple_cycles" in _recommended_procedures(None)


def test_prompt_preamble_shared_rules_and_example_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for backend, engine in ((DIALECT_MEMGRAPH, "Memgraph"), (DIALECT_NEO4J, "Neo4j")):
        full = prompts.build_graph_schema_and_rules(backend)
        assert f"**{engine} knowledge graph**" in full
        assert "{name: 'VatManager'}" in full
        rules = prompts.build_cypher_query_rules(backend)
        assert "**2. Critical Cypher Query Rules**" in rules
        assert prompts._UNBOUNDED_REACHABILITY_SLOT not in rules

    # Neo4j prompt fragments pass read-only procedure guard & ranking example scopes all aliases.
    neo_rules = prompts.build_cypher_query_rules(DIALECT_NEO4J)
    fragments = [
        f
        for f in re.findall(r"`([^`]+)`", neo_rules)
        if re.search(r"\b(MATCH|CALL|WHERE|RETURN)\b", f)
    ]
    assert fragments
    for frag in fragments:
        _validate_call_procedures(frag)
    with pytest.raises(LLMGenerationError, match="gds.pageRank.stream"):
        _validate_call_procedures("CALL gds.pageRank.stream('g') YIELD nodeId")

    ranking = next(f for f in re.findall(r"`([^`]+)`", neo_rules) if "count(r)" in f)
    for alias in set(re.findall(r"\((\w+):Function\)", ranking)):
        assert f"{alias}.qualified_name STARTS WITH" in ranking

    monkeypatch.setattr(prompts.settings, "GRAPH_BACKEND", DIALECT_MEMGRAPH)
    for build in (
        prompts.build_cypher_system_prompt,
        prompts.build_local_cypher_system_prompt,
    ):
        assert "Neo4j" not in build().strip().splitlines()[0]
    assert not re.search(
        r"^\s*cypher\s*//", prompts.build_cypher_system_prompt(), re.MULTILINE
    )


def test_cypher_prompts_include_project_scoping_and_caller_example() -> None:
    # Caller example and relationship guidance.
    for token in (
        "-[r:CALLS]->",
        "type(r) AS relationship",
        "MATCH (caller)-",
        "callee:Function|Method",
        f"LIMIT {cs.CYPHER_DEFAULT_LIMIT}",
        "callee.qualified_name ENDS WITH '.process_payment'",
        "callee.qualified_name AS callee_qualified_name",
    ):
        assert token in CYPHER_EXAMPLE_FUNCTION_CALLERS
    assert "callee.name" not in CYPHER_EXAMPLE_FUNCTION_CALLERS

    main_p = prompts.build_cypher_system_prompt(active_projects=["myproj"])
    local_p = prompts.build_local_cypher_system_prompt(active_projects=["only_one"])
    assert (
        CYPHER_EXAMPLE_FUNCTION_CALLERS in main_p
        and CYPHER_EXAMPLE_FUNCTION_CALLERS in local_p
    )
    assert "STARTS WITH 'myproj.'" in main_p and "STARTS WITH 'only_one.'" in local_p
    assert (
        "type(r) AS relationship" in main_p
        and "RETURN THE RELATIONSHIP TYPE" in local_p
    )
    assert (
        "ENDS WITH '.VatManager'" in local_p and "NOT `qualified_name`" not in local_p
    )

    # Multi-project parentheses and apostrophe escaping.
    multi = prompts.build_cypher_system_prompt(active_projects=["a", "b"])
    assert (
        "(<var>.qualified_name STARTS WITH 'a.' OR <var>.qualified_name STARTS WITH 'b.')"
        in multi
    )
    escaped = prompts.build_cypher_system_prompt(active_projects=["team's-app"])
    assert "team\\'s-app" in escaped and "'team's-app" not in escaped
    assert (
        "qualified_name STARTS WITH 'myproject.'"
        in prompts.build_cypher_system_prompt(active_projects=None)
    )

    # CypherGenerator threads active_projects into its system prompt.
    with (
        patch("codebase_rag.services.llm.settings") as mock_settings,
        patch("codebase_rag.services.llm.get_provider_from_config") as mock_get_prov,
        patch("codebase_rag.services.llm.Agent") as mock_agent,
    ):
        mock_settings.active_cypher_config = MagicMock(provider=cs.Provider.GOOGLE)
        mock_settings.AGENT_RETRIES = 3
        mock_get_prov.return_value.create_model.return_value = MagicMock()
        CypherGenerator(active_projects=["scoped_proj"])
        assert (
            "STARTS WITH 'scoped_proj.'" in mock_agent.call_args.kwargs["system_prompt"]
        )
