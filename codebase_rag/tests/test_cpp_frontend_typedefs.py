from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.parsers.cpp_frontend import cpp_frontend_available
from codebase_rag.tests.conftest import (
    get_nodes,
    get_qualified_names,
    get_relationships,
    run_updater,
)

_HEADER = """\
typedef struct node {
    int value;
    struct node *next;
} node;
typedef struct skiplist {
    struct level { struct skiplist *forward; } levels[4];
} skiplist;
typedef struct { int x; } point;
typedef enum { FAST, SAFE } mode;
typedef union value { int i; float f; } value;
typedef struct node *node_ptr;
typedef struct node other;
typedef int status_t;
typedef struct handle { int fd; } *handle;
"""

_SOURCE = """\
#include "list.h"
node *node_new(void) { return 0; }
skiplist *skiplist_new(void) { return 0; }
point make_point(void) { point p = {0}; return p; }
"""


def _index(
    root: Path,
    mode: cs.CppFrontend,
    monkeypatch: pytest.MonkeyPatch,
    *,
    header: str = _HEADER,
    source: str = _SOURCE,
) -> MagicMock:
    if mode != cs.CppFrontend.TREESITTER and not cpp_frontend_available():
        pytest.skip("libclang not available")
    monkeypatch.setattr(settings, "CPP_FRONTEND", mode)
    root.mkdir()
    (root / "list.h").write_text(header, encoding="utf-8")
    (root / "list.c").write_text(source, encoding="utf-8")
    entry = {
        "directory": str(root),
        "file": str(root / "list.c"),
        "arguments": ["cc", "-c", "list.c", "-I."],
    }
    (root / "compile_commands.json").write_text(json.dumps([entry]), encoding="utf-8")
    ingestor = MagicMock()
    run_updater(root, ingestor)
    return ingestor


@pytest.mark.parametrize("mode", [cs.CppFrontend.TREESITTER, cs.CppFrontend.HYBRID])
def test_record_owns_members_and_return_edges(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, mode: cs.CppFrontend
) -> None:
    ingestor = _index(temp_repo / "proj", mode, monkeypatch)
    classes = get_qualified_names(get_nodes(ingestor, "Class"))
    assert classes == {
        "proj.list.h.handle",
        "proj.list.h.node",
        "proj.list.h.point",
        "proj.list.h.skiplist",
        "proj.list.h.skiplist.level",
    }
    assert get_qualified_names(get_nodes(ingestor, "Enum")) == {"proj.list.h.mode"}
    assert get_qualified_names(get_nodes(ingestor, "Union")) == {"proj.list.h.value"}
    assert {
        (call.args[0][2], call.args[2][0], call.args[2][2])
        for call in get_relationships(ingestor, "RETURNS")
    } == {
        ("proj.list.node_new", "Class", "proj.list.h.node"),
        ("proj.list.skiplist_new", "Class", "proj.list.h.skiplist"),
        ("proj.list.make_point", "Class", "proj.list.h.point"),
    }
    assert [
        (call.args[0][0], call.args[0][2])
        for call in get_relationships(ingestor, "DEFINES")
        if call.args[2][2] == "proj.list.h.skiplist.level"
    ] == [("Class", "proj.list.h.skiplist")]


@pytest.mark.parametrize("mode", [cs.CppFrontend.HYBRID, cs.CppFrontend.LIBCLANG])
def test_libclang_emits_only_distinct_aliases(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, mode: cs.CppFrontend
) -> None:
    ingestor = _index(temp_repo / "proj", mode, monkeypatch)
    aliases = get_qualified_names(get_nodes(ingestor, "Type"))
    assert aliases.isdisjoint(get_qualified_names(get_nodes(ingestor, "Class")))
    expected = {"proj.list.h.node_ptr", "proj.list.h.other", "proj.list.h.status_t"}
    handle = next(
        call.args[1]
        for call in get_nodes(ingestor, "Type")
        if call.args[1]["name"] == "handle"
    )
    expected.add(f"proj.list.h.handle@{handle['start_line']}")
    assert "proj.list.h.handle" in get_qualified_names(get_nodes(ingestor, "Class"))
    if mode == cs.CppFrontend.LIBCLANG:
        # The standalone frontend does not emit Enum and Union nodes.
        expected.update({"proj.list.h.mode", "proj.list.h.value"})
    assert aliases == expected


def test_same_spelling_pointer_alias_owns_returns(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingestor = _index(
        temp_repo / "proj",
        cs.CppFrontend.HYBRID,
        monkeypatch,
        header=_HEADER + "static inline handle local_handle(void) { return 0; }\n",
        source=_SOURCE + "handle make_handle(void) { return 0; }\n",
    )
    targets = {
        (call.args[0][2], str(call.args[2][0]), call.args[2][2])
        for call in get_relationships(ingestor, "RETURNS")
        if call.args[0][2].endswith((".local_handle", ".make_handle"))
    }
    alias = next(
        qn
        for qn in get_qualified_names(get_nodes(ingestor, "Type"))
        if ".handle@" in qn
    )
    assert targets == {
        ("proj.list.make_handle", "Type", alias),
        ("proj.list.h.local_handle", "Type", alias),
    }
