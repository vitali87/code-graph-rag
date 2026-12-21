"""Definition lookups match a closed label set and pick deterministically.

Issue #1925. Identity constraints are label-scoped, so two nodes may
legitimately share one `qualified_name` -- a Python `@property` backed by
`self.x` emits both a `Field` and a `Method` at `<cls>.x`. A `Field` row
carries no `end_line`, so when one won a definition lookup the caller's own
validation rejected it and reported an indexed definition as not found.

The first fix excluded `Field` and `Parameter` by name. That closes the
instance but fails OPEN: the next property-bearing label added starts
winning definition lookups again, silently. These tests pin the two
properties that make the failure impossible rather than merely absent:

* the lookups match an ALLOWLIST, so an unknown label cannot be returned
  no matter when it was added;
* the pick among equals is ordered, so it does not depend on storage order.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.cypher_queries import (
    CYPHER_FIND_BY_QUALIFIED_NAME,
    CYPHER_GLOSS_TARGET,
    CYPHER_GRAPH_DEFINITION,
)
from codebase_rag.schema_parse import parsed_node_schemas
from codebase_rag.tools.code_retrieval import CodeRetriever

# The scalar type names the schema grammar uses, as `schema_parse` reports
# them in `PropertySpec.type_name`. Spelled here rather than imported because
# `schema_parse` keeps its vocabulary private, and a test naming the literal
# is what catches a rename of the declared type itself.
_SCHEMA_TYPE_STRING = "string"
_SCHEMA_TYPE_INT = "int"

# Every lookup that resolves one qualified name to a single definition row.
_DEFINITION_LOOKUPS = {
    "find_by_qualified_name": CYPHER_FIND_BY_QUALIFIED_NAME,
    "graph_definition": CYPHER_GRAPH_DEFINITION,
    "gloss_target": CYPHER_GLOSS_TARGET,
}

# Labels that carry no end_line, so a definition lookup returning one makes a
# real definition read as not found. Field and Parameter exist today; the list
# is what a future property-bearing label joins.
_PROPERTY_BEARING = (cs.NodeLabel.FIELD, cs.NodeLabel.PARAMETER)


def _matched_labels(query: str) -> set[str]:
    """The labels the query's MATCH admits on `n`.

    Read from `(n:A|B|C)`, or from the `(n:A OR n:B OR n:C)` test the
    queries now spell in WHERE so engines without label alternation accept
    them (issue #386).
    """
    match = re.search(r"MATCH \(n:([A-Za-z|]+)\)", query)
    if match is not None:
        return set(match.group(1).split("|"))
    test = re.search(r"MATCH \(n\)\s+WHERE \((n:\w+(?: OR n:\w+)*)\)", query)
    assert test is not None, f"no label-scoped MATCH found in:\n{query}"
    return {part.split(":", 1)[1] for part in test.group(1).split(" OR ")}


# The snippet lookup reads source, so it admits the definition labels plus any
# other node carrying a readable span; the graph-query and gloss lookups admit
# definitions only. Both are named sets, which is the point.
_LOOKUP_LABEL_SETS = {
    "find_by_qualified_name": "SNIPPET_NODE_LABELS",
    "graph_definition": "DEFINITION_NODE_LABELS",
    "gloss_target": "DEFINITION_NODE_LABELS",
}


def test_definition_lookups_closed_allowlist_ordering_and_schema_parity() -> None:
    for name, query in sorted(_DEFINITION_LOOKUPS.items()):
        labels = _matched_labels(query)
        expected = {label.value for label in getattr(cs, _LOOKUP_LABEL_SETS[name])}
        assert labels == expected, (name, sorted(labels), sorted(expected))
        assert "LIMIT 1" in query, name
        order_at = query.find("ORDER BY")
        assert order_at != -1, name
        assert order_at < query.find("LIMIT 1"), name
        order_clause = query[order_at:].splitlines()[0]
        assert "labels(n)" in order_clause, (name, order_clause)
        assert "NOT n:" not in query, name

    for label in _PROPERTY_BEARING:
        assert label not in cs.DEFINITION_NODE_LABELS, label

    admitted_snippet = _matched_labels(CYPHER_FIND_BY_QUALIFIED_NAME)
    for label in sorted(cs.SPAN_BEARING_NODE_LABELS, key=lambda x: x.value):
        assert label in cs.SNIPPET_NODE_LABELS
        assert label not in cs.DEFINITION_NODE_LABELS
        assert label.value in admitted_snippet

    readable = {
        (cs.KEY_PATH, _SCHEMA_TYPE_STRING),
        (cs.KEY_START_LINE, _SCHEMA_TYPE_INT),
        (cs.KEY_END_LINE, _SCHEMA_TYPE_INT),
    }
    declared = {
        label
        for label, specs in parsed_node_schemas().items()
        if readable <= {(spec.name, spec.type_name) for spec in specs}
    }
    assert declared == cs.SNIPPET_NODE_LABELS


_READABLE = {
    cs.NodeLabel.METHOD: "proj.mod.Cls.run",
    cs.NodeLabel.SECTION: "proj.README.Install",
    cs.NodeLabel.PATTERN: "proj.mod.12.4.singleton",
    cs.NodeLabel.CODE_SMELL: "proj.mod.30.0.long-method",
    cs.NodeLabel.SECURITY_ISSUE: "proj.mod.7.2.sql-injection",
}


@pytest.mark.asyncio
async def test_readable_span_nodes_are_retrievable(tmp_path: Path) -> None:
    source = tmp_path / "file.txt"
    source.write_text("one\ntwo\nthree\n")
    admitted = _matched_labels(CYPHER_FIND_BY_QUALIFIED_NAME)
    row = {
        "name": "x",
        "start": 1,
        "end": 3,
        "path": source.name,
        "absolute_path": str(source),
        "docstring": None,
    }
    for label, qn in sorted(_READABLE.items(), key=lambda x: x[0].value):
        ingestor = MagicMock()
        ingestor.fetch_all.return_value = [row] if label.value in admitted else []
        retriever = CodeRetriever(str(tmp_path), ingestor)
        result = await retriever.find_code_snippet(qn)
        assert result.found, label.value
        assert result.source_code, label.value
