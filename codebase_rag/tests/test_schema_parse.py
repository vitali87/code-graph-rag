# Machine-readable node schemas (issue #386).
#
# NODE_SCHEMAS declares each label's properties as prose consumed by README
# generation and LLM prompts. Nothing parsed it, so nothing could check it or
# generate from it -- which is why three labels drifted out of
# codec/schema.proto unnoticed (#1452), and why a Kuzu backend (which requires
# an explicit table per label) could not be written.
from __future__ import annotations

import pytest

from codebase_rag.schema_parse import (
    SchemaParseError,
    parse_properties,
    parsed_node_schemas,
)
from codebase_rag.types_defs import NODE_SCHEMAS, NodeLabel


def test_parse_properties_and_live_node_schemas() -> None:
    # Optionality, list element extraction, and declared order.
    specs = parse_properties("{a: string, b: string?}")
    assert [(s.name, s.optional) for s in specs] == [("a", False), ("b", True)]

    list_specs = parse_properties("{tags: list[string]?}")
    assert (list_specs[0].type_name, list_specs[0].element, list_specs[0].optional) == (
        "list[string]",
        "string",
        True,
    )

    ordered = parse_properties("{qualified_name: string, name: string, path: string?}")
    assert [s.name for s in ordered] == ["qualified_name", "name", "path"]

    # Every shipped NODE_SCHEMAS declaration parses cleanly, matches known Module fields, and has no duplicates.
    parsed = parsed_node_schemas()
    assert len(parsed) == len(NODE_SCHEMAS)
    assert set(parsed) == {schema.label for schema in NODE_SCHEMAS}

    module = {spec.name: spec for spec in parsed[NodeLabel.MODULE]}
    assert module["qualified_name"].type_name == "string"
    assert module["qualified_name"].optional is False
    assert "name" in module

    for label, label_specs in parsed.items():
        names = [spec.name for spec in label_specs]
        assert len(names) == len(set(names)), (label.value, names)


def test_parse_properties_rejects_invalid_declarations() -> None:
    for invalid in (
        "{weird: nonesuch}",
        "not braced at all",
        "{missing_type}",
        "{: string}",
        "{a: string, a: int}",
    ):
        with pytest.raises(SchemaParseError):
            parse_properties(invalid)
