from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_processor import CallProcessor
from evals.cgr_graph import _StatefulIngestor


def _run_calls(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    parsers, queries = load_parsers()
    if "go" not in parsers:
        pytest.skip("go parser not available")
    for name, src in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock, repo_path=tmp_path, parsers=parsers, queries=queries
    ).run()
    out: set[tuple[str, str]] = set()
    for c in mock.ensure_relationship_batch.call_args_list:
        if c.args[1] == "CALLS":
            out.add((c.args[0][2], c.args[2][2]))
    return out


def _has(calls: set[tuple[str, str]], caller_suffix: str, callee_suffix: str) -> bool:
    return any(
        a.endswith(caller_suffix) and b.endswith(callee_suffix) for a, b in calls
    )


def test_go_callback_invoked_directly_is_traced(tmp_path: Path) -> None:
    # apply invokes its parameter cb directly; the function value passed at the
    # call site must be traced apply -> target.
    src = (
        "package m\n\n"
        "func apply(cb func() int) int {\n"
        "\treturn cb()\n"
        "}\n\n"
        "func target() int { return 1 }\n\n"
        "var _ = apply(target)\n"
    )
    calls = _run_calls(tmp_path, {"m.go": src})
    assert _has(calls, "m.apply", "m.target")


def test_go_callback_invoked_in_closure_is_traced(tmp_path: Path) -> None:
    # apply invokes cb only inside a returned func_literal closure.
    src = (
        "package m\n\n"
        "func apply(cb func() int) func() int {\n"
        "\trun := func() int { return cb() }\n"
        "\treturn run\n"
        "}\n\n"
        "func target() int { return 1 }\n\n"
        "var _ = apply(target)\n"
    )
    calls = _run_calls(tmp_path, {"m.go": src})
    assert _has(calls, "m.apply", "m.target")


def test_go_factory_alias_callback_stays_reachable(tmp_path: Path) -> None:
    # run := makeRunner(); run(target): run is unresolved (holds a returned func
    # value), so target stays reachable via the reference edge. The precise
    # closure edge needs the func literal registered as a function, which Go
    # lacks, but the callback must not be dropped.
    src = (
        "package m\n\n"
        "func makeRunner() func(func() int) int {\n"
        "\trunner := func(cb func() int) int { return cb() }\n"
        "\treturn runner\n"
        "}\n\n"
        "func target() int { return 1 }\n\n"
        "func main() {\n"
        "\trun := makeRunner()\n"
        "\trun(target)\n"
        "}\n"
    )
    calls = _run_calls(tmp_path, {"m.go": src})
    assert _has(calls, "m.main", "m.target")


def test_go_factory_returning_named_function_same_file_emits_calls(
    tmp_path: Path,
) -> None:
    src = (
        "package m\n\n"
        "func helper() {}\n"
        "func factory() func() { return helper }\n"
        "func Use() {\n"
        "\tf := factory()\n"
        "\tf()\n"
        "}\n"
    )
    calls = _run_calls(tmp_path, {"m.go": src})
    assert _has(calls, "m.Use", "m.helper"), calls


def test_go_factory_returning_named_function_sibling_file_emits_calls(
    tmp_path: Path,
) -> None:
    files = {
        "factory.go": (
            "package m\n\nfunc helper() {}\nfunc factory() func() { return helper }\n"
        ),
        "use.go": "package m\n\nfunc Use() {\n\tf := factory()\n\tf()\n}\n",
    }
    calls = _run_calls(tmp_path, files)
    assert _has(calls, "use.Use", "factory.helper"), calls


def test_go_factory_returning_imported_selector_emits_calls(tmp_path: Path) -> None:
    files = {
        "go.mod": "module example.com/proj\n\ngo 1.22\n",
        "sub/sub.go": "package sub\n\nfunc Helper() {}\n",
        "main.go": (
            "package main\n\n"
            'import "example.com/proj/sub"\n\n'
            "func factory() func() { return sub.Helper }\n"
            "func Use() {\n"
            "\tf := factory()\n"
            "\tf()\n"
            "}\n"
        ),
    }
    calls = _run_calls(tmp_path, files)
    assert _has(calls, "main.Use", "sub.Helper"), calls


def test_go_two_value_return_records_nothing_callable(tmp_path: Path) -> None:
    src = (
        "package m\n\n"
        "func helper() {}\n"
        "func factory() (func(), error) { return helper, nil }\n"
        "func Use() {\n"
        "\tf, _ := factory()\n"
        "\tf()\n"
        "}\n"
    )
    calls = _run_calls(tmp_path, {"m.go": src})
    assert not _has(calls, "m.Use", "m.helper"), calls


def test_returned_names_unwraps_lua_single_expression_list_and_skips_tuples() -> None:
    parsers, _ = load_parsers()
    if cs.SupportedLanguage.LUA not in parsers:
        pytest.skip("lua parser not available")
    processor = object.__new__(CallProcessor)

    def _first_return(lang: cs.SupportedLanguage, source: bytes) -> list[str]:
        tree = parsers[lang].parse(source)
        stack = [tree.root_node]
        while stack:
            node = stack.pop()
            if node.type == cs.TS_PY_RETURN_STATEMENT:
                return processor._returned_names(node)
            stack.extend(reversed(node.children))
        pytest.fail("no return_statement in parsed source")

    assert _first_return(
        cs.SupportedLanguage.LUA, b"function f() return helper end\n"
    ) == ["helper"]
    assert _first_return(
        cs.SupportedLanguage.LUA, b"function f() return m.helper end\n"
    ) == ["m.helper"]
    assert (
        _first_return(
            cs.SupportedLanguage.LUA, b"function f() return helper, nil end\n"
        )
        == []
    )
    assert (
        _first_return(cs.SupportedLanguage.PYTHON, b"def f():\n    return helper,\n")
        == []
    )


def test_go_factory_incremental_sync_updates_returned_callable_edge(
    tmp_path: Path,
) -> None:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("go parser not available")
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "use").mkdir(parents=True)
    (repo / "go.mod").write_text(
        "module example.com/proj\n\ngo 1.22\n", encoding="utf-8"
    )
    factory_file = repo / "sub" / "factory.go"
    use_file = repo / "use" / "use.go"
    factory_file.write_text(
        "package sub\n\n"
        "func HelperA() {}\n"
        "func HelperB() {}\n"
        "func Factory() func() { return HelperA }\n",
        encoding="utf-8",
    )
    use_file.write_text(
        "package use\n\n"
        'import "example.com/proj/sub"\n\n'
        "func Use() {\n\tf := sub.Factory()\n\tf()\n}\n",
        encoding="utf-8",
    )
    ingestor = _StatefulIngestor()
    GraphUpdater(
        ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries
    ).run(force=True)
    factory_file.write_text(
        "package sub\n\n"
        "func HelperA() {}\n"
        "func HelperB() {}\n"
        "func Factory() func() { return HelperB }\n",
        encoding="utf-8",
    )
    GraphUpdater(
        ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries
    ).run()
    edges = {
        (from_val, to_val)
        for _fl, from_val, rel, _tl, to_val in ingestor.edges
        if rel == cs.RelationshipType.CALLS
    }
    assert _has(edges, "use.Use", "factory.HelperB"), edges
    assert not _has(edges, "use.Use", "factory.HelperA"), edges


def test_go_factory_returning_shadowed_parameter_does_not_bind_package_function(
    tmp_path: Path,
) -> None:
    src = (
        "package m\n\n"
        "func helper() {}\n"
        "func other() {}\n"
        "func factory(helper func()) func() { return helper }\n"
        "func Use() {\n"
        "\tf := factory(other)\n"
        "\tf()\n"
        "}\n"
    )
    calls = _run_calls(tmp_path, {"m.go": src})
    assert not _has(calls, "m.Use", "m.helper"), calls


def test_go_edited_caller_adding_factory_callback_emits_receiver_edge_on_sync(
    tmp_path: Path,
) -> None:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("go parser not available")
    repo = tmp_path / "repo"
    (repo / "runner").mkdir(parents=True)
    (repo / "fac").mkdir(parents=True)
    (repo / "use").mkdir(parents=True)
    (repo / "go.mod").write_text(
        "module example.com/proj\n\ngo 1.22\n", encoding="utf-8"
    )
    (repo / "runner" / "run.go").write_text(
        "package runner\n\nfunc Run(cb func()) { cb() }\n",
        encoding="utf-8",
    )
    (repo / "fac" / "fac.go").write_text(
        "package fac\n\n"
        'import "example.com/proj/runner"\n\n'
        "func Factory() func(func()) { return runner.Run }\n",
        encoding="utf-8",
    )
    use_file = repo / "use" / "use.go"
    use_file.write_text(
        "package use\n\nfunc target() {}\nfunc Use() {}\n",
        encoding="utf-8",
    )
    ingestor = _StatefulIngestor()
    GraphUpdater(
        ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries
    ).run(force=True)
    use_file.write_text(
        "package use\n\n"
        'import "example.com/proj/fac"\n\n'
        "func target() {}\n"
        "func Use() {\n\tf := fac.Factory()\n\tf(target)\n}\n",
        encoding="utf-8",
    )
    GraphUpdater(
        ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries
    ).run()
    edges = {
        (from_val, to_val)
        for _fl, from_val, rel, _tl, to_val in ingestor.edges
        if rel == cs.RelationshipType.CALLS
    }
    assert _has(edges, "run.Run", "use.target"), edges
