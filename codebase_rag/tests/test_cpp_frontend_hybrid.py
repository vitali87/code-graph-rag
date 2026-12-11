from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp_frontend import (
    cpp_frontend_available,
    run_cpp_frontend_hybrid,
)
from codebase_rag.tests.conftest import (
    get_nodes,
    get_qualified_names,
    run_updater,
)
from evals.cgr_graph import _StatefulIngestor

pytestmark = pytest.mark.skipif(
    not cpp_frontend_available(),
    reason="libclang not available",
)


_CALC_H = """\
#ifndef CALC_H
#define CALC_H
#define SQUARE(x) ((x)*(x))
#define MAX_SIZE 100
int compute(int v);
#endif
"""


_CALC_SRC = """\
#include "calc.h"
int compute(int v) {
    return MAX_SIZE + SQUARE(v);
}
int global_limit = MAX_SIZE;
"""


_NESTED_H = """\
#ifndef NESTED_H
#define NESTED_H
#define SQUARE(x) ((x)*(x))
#define QUAD(x) (SQUARE(x)*SQUARE(x))
int compute(int v);
#endif
"""


_NESTED_SRC = """\
#include "nested.h"
int compute(int v) { return QUAD(v); }
"""


def _compdb_entry(root: Path, source: Path) -> dict[str, str | list[str]]:
    return {
        "directory": str(root),
        "arguments": ["c++", "-std=c++17", f"-I{root}", str(source)],
        "file": str(source),
    }


def _write_nested(root: Path) -> None:
    root.mkdir()
    (root / "nested.h").write_text(_NESTED_H, encoding="utf-8")
    (root / "nested.cpp").write_text(_NESTED_SRC, encoding="utf-8")
    (root / "compile_commands.json").write_text(
        json.dumps([_compdb_entry(root, root / "nested.cpp")]), encoding="utf-8"
    )


def _write_calc(root: Path) -> None:
    root.mkdir()
    (root / "calc.h").write_text(_CALC_H, encoding="utf-8")
    (root / "calc.cpp").write_text(_CALC_SRC, encoding="utf-8")
    (root / "compile_commands.json").write_text(
        json.dumps([_compdb_entry(root, root / "calc.cpp")]), encoding="utf-8"
    )


def _calls(ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == "CALLS"
    }


def _imports(ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == "IMPORTS"
    }


def _run_hybrid(root: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setattr(gu.settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    ingestor = MagicMock()
    run_updater(root, ingestor)
    return ingestor


def test_hybrid_macro_nodes_coexist_with_treesitter_definitions(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "hybproj"
    _write_calc(root)
    ingestor = _run_hybrid(root, monkeypatch)
    functions = get_qualified_names(get_nodes(ingestor, "Function"))
    # frontend macro nodes AND the tree-sitter definition for the SAME
    # file: covered files are not skipped in hybrid mode
    assert "hybproj.calc.h.SQUARE" in functions, sorted(functions)
    assert "hybproj.calc.h.MAX_SIZE" in functions, sorted(functions)
    assert "hybproj.calc.compute" in functions, sorted(functions)


def test_hybrid_macro_use_calls_from_treesitter_enclosing_function(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "hybcalls"
    _write_calc(root)
    ingestor = _run_hybrid(root, monkeypatch)
    calls = _calls(ingestor)
    assert ("hybcalls.calc.compute", "hybcalls.calc.h.MAX_SIZE") in calls, sorted(calls)
    assert ("hybcalls.calc.compute", "hybcalls.calc.h.SQUARE") in calls, sorted(calls)


def test_hybrid_file_scope_macro_use_attributes_to_module(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "hybmod"
    _write_calc(root)
    ingestor = _run_hybrid(root, monkeypatch)
    # `int global_limit = MAX_SIZE;` expands outside every tree-sitter
    # definition span -> the Module, mirroring the module-caller rule
    assert ("hybmod.calc", "hybmod.calc.h.MAX_SIZE") in _calls(ingestor), sorted(
        _calls(ingestor)
    )


def test_hybrid_emits_include_imports(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "hybimp"
    _write_calc(root)
    ingestor = _run_hybrid(root, monkeypatch)
    assert ("hybimp.calc", "hybimp.calc.h") in _imports(ingestor), sorted(
        _imports(ingestor)
    )


def test_hybrid_macro_body_reference_emits_macro_to_macro_call(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "hybnest"
    _write_nested(root)
    ingestor = _run_hybrid(root, monkeypatch)
    calls = _calls(ingestor)
    assert ("hybnest.nested.h.QUAD", "hybnest.nested.h.SQUARE") in calls, sorted(calls)
    # a macro does not call itself
    assert ("hybnest.nested.h.SQUARE", "hybnest.nested.h.SQUARE") not in calls


def test_hybrid_incremental_run_keeps_macro_callers_for_unchanged_files(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "hybinc"
    _write_calc(root)
    monkeypatch.setattr(gu.settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    gu.GraphUpdater(
        ingestor=store, repo_path=root, parsers=parsers, queries=queries
    ).run(force=True)

    # A new unrelated file makes the second run incremental-but-dirty
    # while calc.cpp itself stays unchanged, so Pass 2 records no spans
    # for it; the frontend still queues its macro uses (libclang parses
    # every TU each run).
    (root / "other.cpp").write_text("int other_fn() { return 0; }\n", encoding="utf-8")
    gu.GraphUpdater(
        ingestor=store, repo_path=root, parsers=parsers, queries=queries
    ).run(force=False)

    calls = {
        (str(from_val), str(to_val))
        for _fl, from_val, rel_type, _tl, to_val in store.edges
        if rel_type == cs.RelationshipType.CALLS.value
    }
    # SQUARE's only use is inside compute(); span-less resolution on the
    # incremental run would wrongly re-attribute it to the Module
    assert ("hybinc.calc", "hybinc.calc.h.SQUARE") not in calls, sorted(calls)
    assert ("hybinc.calc.compute", "hybinc.calc.h.SQUARE") in calls, sorted(calls)


def test_hybrid_drops_macro_uses_in_ignored_directories(temp_repo: Path) -> None:
    root = temp_repo / "hybskip"
    _write_calc(root)
    (root / "build").mkdir()
    (root / "build" / "gen.h").write_text(
        '#include "calc.h"\nstatic int cap = MAX_SIZE;\n', encoding="utf-8"
    )
    (root / "calc.cpp").write_text(
        '#include "build/gen.h"\n' + _CALC_SRC, encoding="utf-8"
    )
    pending, _expansion = run_cpp_frontend_hybrid(MagicMock(), root, root.name, root)
    # build/ is an ignored directory: its files carry no module qn, so a
    # macro use there has no possible Module fallback and must be dropped
    assert all(p.rel_path != "build/gen.h" for p in pending), pending
    assert any(p.rel_path == "calc.cpp" for p in pending), pending


_B3_H = """\
#ifndef B3_H
#define B3_H
namespace ui {
using Handle = int;
struct Widget { using Member = char; };
}
typedef long FileScope;
int target(int v);
int decoy_target(int v);
#define CALL_TARGET(v) target(v)
#endif
"""


_B3_SRC = """\
#include "b3.h"
int target(int v) { return v + 1; }
int decoy_target(int v) { return v + 2; }
int driver(int v) { return CALL_TARGET(v); }
int module_level = CALL_TARGET(3);
"""


def _write_b3(root: Path) -> None:
    root.mkdir()
    (root / "b3.h").write_text(_B3_H, encoding="utf-8")
    (root / "b3.cpp").write_text(_B3_SRC, encoding="utf-8")
    (root / "compile_commands.json").write_text(
        json.dumps([_compdb_entry(root, root / "b3.cpp")]), encoding="utf-8"
    )


def _defines(ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == "DEFINES"
    }


def test_hybrid_emits_namespace_and_file_scope_type_aliases(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "hybalias"
    _write_b3(root)
    ingestor = _run_hybrid(root, monkeypatch)
    types = get_qualified_names(get_nodes(ingestor, "Type"))
    assert "hybalias.b3.h.ui.Handle" in types, sorted(types)
    assert "hybalias.b3.h.FileScope" in types, sorted(types)
    defines = _defines(ingestor)
    assert ("hybalias.b3.h", "hybalias.b3.h.ui.Handle") in defines
    assert ("hybalias.b3.h", "hybalias.b3.h.FileScope") in defines


def test_hybrid_macro_body_call_resolves_post_expansion(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `CALL_TARGET(v)` expands to `target(v)`: the call to target exists
    # only post-expansion. Both ends location-join to tree-sitter spans, so
    # driver -> target lands with tree-sitter qns; decoy_target never does.
    root = temp_repo / "hybexp"
    _write_b3(root)
    ingestor = _run_hybrid(root, monkeypatch)
    calls = _calls(ingestor)
    assert ("hybexp.b3.driver", "hybexp.b3.target") in calls, sorted(calls)
    assert not any(callee == "hybexp.b3.decoy_target" for _, callee in calls), sorted(
        calls
    )


def test_hybrid_is_default_frontend() -> None:
    # HYBRID degrades to pure tree-sitter when libclang or a compdb is
    # missing, so it is safe as the default and strictly better with one.
    from codebase_rag.config import AppConfig

    default = AppConfig.model_fields["CPP_FRONTEND"].default
    assert default == cs.CppFrontend.HYBRID, default


def test_find_compile_commands_checks_parent_build_dirs(tmp_path: Path) -> None:
    # Indexing a subdirectory (nlohmann's include/nlohmann) must discover
    # the repo root's conventional build/compile_commands.json: bare
    # parents were checked but never their build/ subdirs, so the default
    # hybrid frontend silently fell back to pure tree-sitter.
    from codebase_rag.parsers.cpp_frontend import find_compile_commands

    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "compile_commands.json").write_text("[]", encoding="utf-8")
    target = tmp_path / "include" / "proj"
    target.mkdir(parents=True)
    assert find_compile_commands(target) == tmp_path / "build"


def _index_dup(
    root: Path, monkeypatch: pytest.MonkeyPatch, store: _StatefulIngestor
) -> None:
    monkeypatch.setattr(gu.settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    parsers, queries = load_parsers()
    gu.GraphUpdater(
        ingestor=store, repo_path=root, parsers=parsers, queries=queries
    ).run(force=True)


def _write_two_limits(root: Path, use_h: str, one: str, two: str) -> None:
    root.mkdir()
    (root / "a.h").write_text("#define LIMIT 3\n", encoding="utf-8")
    (root / "b.h").write_text("#define LIMIT 4\n", encoding="utf-8")
    (root / "use.h").write_text(use_h, encoding="utf-8")
    (root / "one.cpp").write_text(one, encoding="utf-8")
    (root / "two.cpp").write_text(two, encoding="utf-8")
    (root / "compile_commands.json").write_text(
        json.dumps(
            [
                _compdb_entry(root, root / "one.cpp"),
                _compdb_entry(root, root / "two.cpp"),
            ]
        ),
        encoding="utf-8",
    )


def test_hybrid_rename_of_a_macro_with_uses_of_its_own_still_plans(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative: each LIMIT is used in its own unit only.
    from codebase_rag.editing.rename import rename

    root = temp_repo / "ownlimits"
    _write_two_limits(
        root,
        "int unused();\n",
        '#include "a.h"\nint one() { return LIMIT; }\n',
        '#include "b.h"\nint two() { return LIMIT; }\n',
    )
    store = _StatefulIngestor()
    _index_dup(root, monkeypatch, store)
    report = rename(
        root, store.fetch_all, "ownlimits", "ownlimits.a.LIMIT", "CAP", dry_run=True
    )
    assert "+#define CAP 3" in report.diff, report.message
    assert "+int one() { return CAP; }" in report.diff, report.diff
    assert "two.cpp" not in report.diff, report.diff
