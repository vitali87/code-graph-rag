"""Issue #2459: a callable-parameter CALLS edge is located in its source's file.

`apply(double, 3)` in main.py hands `double` to `apply`, which invokes it as
`f(y)` in util.py, so the graph records `apply -[:CALLS]-> double`. That edge
carried the span of the ARGUMENT `double` in main.py while its source node
lives in util.py, so every consumer applied a main.py position to util.py:
`cgr graph callers` pointed past the end of the file, and `cgr rename` crashed
with a PatcherError (or, in a longer file, silently dropped the site). Go also
got a second copy at 1:0-7, a site left over from an unrelated pass.

The edge is now located at each invocation of the parameter inside the source
(`f(y)`, util.py:6) and names that parameter in `via_param`. The passing site
stays what it always was: the REFERENCES edge from the passing scope.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from watchdog.events import FileModifiedEvent

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_query, watch
from codebase_rag.config import settings
from codebase_rag.editing.rename import QueryFn, RenameRefused, rename
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import call_processor as cp
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.types_defs import PropertyDict, PropertyParams, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "cbloc"
DOUBLE = f"{PROJECT}.pkg.main.double"

PY_UTIL = "# helpers\n\n\ndef apply(f, x):\n    y = x + 1\n    return f(y)\n"
PY_MAIN = (
    "from pkg.util import apply\n"
    "\n"
    "\n"
    "def double(x):\n"
    "    return x * 2\n"
    "\n"
    "\n"
    "def main():\n"
    "    total = 0\n"
    "    total += apply(double, 3)\n"
    "    return total\n"
)
PY_ISSUE = {"pkg/__init__.py": "", "pkg/util.py": PY_UTIL, "pkg/main.py": PY_MAIN}

Span = tuple[int, int, int, int]


def _span(text: str, needle: str, occurrence: int = 0) -> Span:
    """(line, col, end_line, end_col) of the n-th `needle` in `text`."""
    idx = -1
    for _ in range(occurrence + 1):
        idx = text.index(needle, idx + 1)
    line = text.count("\n", 0, idx) + 1
    col = idx - (text.rfind("\n", 0, idx) + 1)
    end = idx + len(needle)
    end_line = text.count("\n", 0, end) + 1
    end_col = end - (text.rfind("\n", 0, end) + 1)
    return line, col, end_line, end_col


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _rels(
    mock: MagicMock, rel_type: str, src_suffix: str, dst_suffix: str
) -> list[PropertyDict]:
    out: list[PropertyDict] = []
    for c in mock.ensure_relationship_batch.call_args_list:
        if c.args[1] != rel_type:
            continue
        src, dst = str(c.args[0][2]), str(c.args[2][2])
        if not (src.endswith(src_suffix) and dst.endswith(dst_suffix)):
            continue
        props = c.kwargs.get("properties")
        if props is None and len(c.args) > 3:
            props = c.args[3]
        out.append(dict(props or {}))
    return out


def _site(props: PropertyDict) -> Span | None:
    if cs.KEY_LINE not in props:
        return None
    return (
        props[cs.KEY_LINE],
        props[cs.KEY_COL],
        props[cs.KEY_END_LINE],
        props[cs.KEY_END_COL],
    )


def _sites(props: list[PropertyDict]) -> set[Span | None]:
    return {_site(p) for p in props}


def _index(
    root: Path, files: dict[str, str], skip_if_missing: str | None = None
) -> MagicMock:
    _write(root, files)
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=skip_if_missing)
    return mock


def _store(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    _write(root, files)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return store


def _query(store: _StatefulIngestor) -> QueryFn:
    def fetch_all(query: str, params: PropertyParams | None) -> list[ResultRow]:
        return store.fetch_all(query, None if params is None else dict(params))

    return fetch_all


def test_python_callback_sites_direct_multi_closure_and_shadowing(
    tmp_path: Path,
) -> None:
    # Basic single site + direct call and REFERENCES edge stay at passing site.
    mock = _index(tmp_path / "basic", PY_ISSUE)
    edges = _rels(mock, "CALLS", ".pkg.util.apply", ".pkg.main.double")
    assert _sites(edges) == {_span(PY_UTIL, "f(y)")}
    assert {p.get(cs.KEY_VIA_PARAM) for p in edges} == {"f"}

    direct = _rels(mock, "CALLS", ".pkg.main.main", ".pkg.util.apply")
    assert _sites(direct) == {_span(PY_MAIN, "apply(double, 3)")}
    assert all(p[cs.KEY_ARG_COUNT] == 2 for p in direct)
    assert all(cs.KEY_VIA_PARAM not in p for p in direct)

    passed = _rels(mock, "REFERENCES", ".pkg.main.main", ".pkg.main.double")
    assert _sites(passed) == {_span(PY_MAIN, "double", occurrence=1)}
    assert all(cs.KEY_VIA_PARAM not in p for p in passed)

    # Multiple invocations, nested closure invocation, and shadowing closure parameter.
    util_multi = "def apply(f, x):\n    a = f(x)\n    return f(a)\n"
    mock_m = _index(tmp_path / "multi", {**PY_ISSUE, "pkg/util.py": util_multi})
    assert _sites(_rels(mock_m, "CALLS", ".pkg.util.apply", ".pkg.main.double")) == {
        _span(util_multi, "f(x)"),
        _span(util_multi, "f(a)"),
    }

    util_closure = (
        "def apply(f, x):\n"
        "    def run(v):\n        return f(v)\n"
        "    def shadowed(f):\n        return f(0)\n"
        "    return run(x), shadowed\n"
    )
    mock_c = _index(tmp_path / "closure", {**PY_ISSUE, "pkg/util.py": util_closure})
    assert _sites(_rels(mock_c, "CALLS", ".pkg.util.apply", ".pkg.main.double")) == {
        _span(util_closure, "f(v)")
    }


def test_forwarded_uninvoked_and_siteless_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    util = "def apply(f, x):\n    return f(x)\n\ndef register(f):\n    HANDLERS.append(f)\n"
    mid = "from pkg.util import apply\n\ndef relay(g):\n    return apply(g, 1)\n"
    main = (
        "from pkg.mid import relay\n"
        "from pkg.util import register\n\n"
        "def double(x):\n    return x * 2\n\n"
        "def main():\n    register(double)\n    return relay(double)\n"
    )
    mock = _index(
        tmp_path / "fwd",
        {
            "pkg/__init__.py": "",
            "pkg/util.py": util,
            "pkg/mid.py": mid,
            "pkg/main.py": main,
        },
    )
    edges = _rels(mock, "CALLS", ".pkg.util.apply", ".pkg.main.double")
    assert _sites(edges) == {_span(util, "f(x)")}
    assert {p.get(cs.KEY_VIA_PARAM) for p in edges} == {"f"}
    assert _rels(mock, "CALLS", ".pkg.util.register", ".pkg.main.double") == []
    assert _rels(mock, "REFERENCES", ".pkg.main.main", ".pkg.main.double")

    # Siteless fallback when no invocation walk recorded positions, which
    # Python's pass alone can be made to do: the Rust engine reads them anew.
    monkeypatch.setattr(
        settings, "INDEX_ENGINE", f"{cs.SupportedLanguage.PYTHON}=python"
    )
    monkeypatch.setattr(cp, "callable_parameter_invocations", lambda *_: {})
    mock_sl = _index(tmp_path / "siteless", PY_ISSUE)
    sl_edges = _rels(mock_sl, "CALLS", ".pkg.util.apply", ".pkg.main.double")
    assert sl_edges
    assert _sites(sl_edges) == {None}
    assert all(cs.KEY_VIA_PARAM not in p for p in sl_edges)


def test_go_and_js_callback_sites(tmp_path: Path) -> None:
    go_store = (
        "package store\n\n"
        "func Map(xs []int, f func(int) int) []int {\n"
        "\tout := []int{}\n"
        "\tfor _, x := range xs {\n\t\tout = append(out, f(x))\n\t}\n"
        "\treturn out\n}\n"
    )
    go_main = (
        'package main\n\nimport (\n\t"fmt"\n\t"example.com/demo/store"\n)\n\n'
        "func double(x int) int { return x * 2 }\n"
        "func main() { fmt.Println(store.Map([]int{1, 2}, double)) }\n"
    )
    mock_go = _index(
        tmp_path / "go_repo",
        {
            "go.mod": "module example.com/demo\n\ngo 1.21\n",
            "store/store.go": go_store,
            "main.go": go_main,
        },
        skip_if_missing="go",
    )
    go_edges = _rels(mock_go, "CALLS", ".store.store.Map", ".main.double")
    assert _sites(go_edges) == {_span(go_store, "f(x)")}
    assert {p.get(cs.KEY_VIA_PARAM) for p in go_edges} == {"f"}

    js_util = "export function apply(f, x) {\n  const y = x + 1;\n  return f(y);\n}\n"
    js_main = (
        'import { apply } from "./util.js";\n\n'
        "function double(x) { return x * 2; }\n"
        "export function main() {\n  apply(double, 3);\n  return apply((v) => v * 2, 3);\n}\n"
    )
    mock_js = _index(
        tmp_path / "js_repo",
        {"util.js": js_util, "main.js": js_main},
        skip_if_missing="javascript",
    )
    assert _sites(_rels(mock_js, "CALLS", ".util.apply", ".main.double")) == {
        _span(js_util, "f(y)")
    }
    arrow_edges = _rels(mock_js, "CALLS", ".util.apply", ".main.main.anonymous_5_15")
    assert arrow_edges
    assert _sites(arrow_edges) == {_span(js_util, "f(y)")}


def test_watch_edits_preserve_or_move_invocation_site(tmp_path: Path) -> None:
    project = tmp_path / "cbwatch"
    _write(project, PY_ISSUE)
    parsers, queries = load_parsers()
    mock = MagicMock()
    updater = GraphUpdater(
        ingestor=mock, repo_path=project, parsers=parsers, queries=queries
    )
    updater.run()
    handler = watch.CodeChangeEventHandler(updater, debounce_seconds=0)

    # Editing main.py keeps util.py's invocation site.
    main = project / "pkg" / "main.py"
    main.write_text(
        PY_MAIN.replace("apply(double, 3)", "apply(double, 4)") + "\n# edited\n",
        encoding="utf-8",
    )
    mock.reset_mock()
    handler.dispatch(FileModifiedEvent(str(main)))
    assert _sites(_rels(mock, "CALLS", ".pkg.util.apply", ".pkg.main.double")) == {
        _span(PY_UTIL, "f(y)")
    }

    # Editing util.py shifts the invocation site to its new line.
    util = project / "pkg" / "util.py"
    moved = "# helpers\n# more\n" + PY_UTIL.split("\n", 1)[1]
    util.write_text(moved, encoding="utf-8")
    mock.reset_mock()
    handler.dispatch(FileModifiedEvent(str(util)))
    assert _sites(_rels(mock, "CALLS", ".pkg.util.apply", ".pkg.main.double")) == {
        _span(moved, "f(y)")
    }


def test_callers_row_and_dry_run_rename_on_callback(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    store = _store(repo, PY_ISSUE)
    q = _query(store)

    rows = graph_query.callers(q, PROJECT, DOUBLE)
    assert [(r["qualified_name"], r["path"], r["line"], r["col"]) for r in rows] == [
        (f"{PROJECT}.pkg.util.apply", "pkg/util.py", 6, 11)
    ]
    plain = graph_query.callers(q, PROJECT, f"{PROJECT}.pkg.util.apply")
    assert [(r["qualified_name"], r["path"], r["line"], r["col"]) for r in plain] == [
        (f"{PROJECT}.pkg.main.main", "pkg/main.py", 10, 13)
    ]

    report = rename(repo, q, PROJECT, DOUBLE, "twice", dry_run=True)
    assert report.unlocatable == ()
    assert sorted((s.kind, s.path, s.line, s.col) for s in report.sites) == [
        ("definition", "pkg/main.py", 4, 4),
        ("reference", "pkg/main.py", 10, 19),
    ]
    assert (repo / "pkg" / "util.py").read_text(encoding="utf-8") == PY_UTIL


def test_rename_callback_same_name_as_parameter_leaves_receiver_untouched(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "same"
    util = "def run(callback):\n    return callback()\n"
    main = (
        "from pkg.util import run\n\n\n"
        "def callback():\n    return 1\n\n\n"
        "def main():\n    return run(callback)\n"
    )
    store = _store(
        repo, {"pkg/__init__.py": "", "pkg/util.py": util, "pkg/main.py": main}
    )
    report = rename(
        repo, _query(store), PROJECT, f"{PROJECT}.pkg.main.callback", "handler"
    )
    assert report.applied, report.message
    assert (repo / "pkg" / "util.py").read_text(encoding="utf-8") == util
    assert (repo / "pkg" / "main.py").read_text(encoding="utf-8") == (
        main.replace("def callback", "def handler").replace(
            "run(callback)", "run(handler)"
        )
    )


def test_rename_refuses_stale_position_and_class_via_param(tmp_path: Path) -> None:
    repo1 = tmp_path / "stale"
    store1 = _store(repo1, PY_ISSUE)
    honest = _query(store1)

    def stale(query: str, params: PropertyParams | None) -> list[ResultRow]:
        rows = honest(query, params)
        if query == cq.CYPHER_GRAPH_CALLERS:
            return [{**row, cs.KEY_LINE: 40, cs.KEY_END_LINE: 40} for row in rows]
        return rows

    with pytest.raises(RenameRefused) as refused:
        rename(repo1, stale, PROJECT, DOUBLE, "twice", dry_run=True)
    assert refused.value.unlocatable == [
        cs.RENAME_UNLOCATABLE_SITE.format(
            owner=f"{PROJECT}.pkg.util.apply",
            resolution=cs.RENAME_RESOLUTION_BAD_POSITION,
        )
    ]

    repo2 = tmp_path / "cls"
    util = "def build(Model):\n    return Model()\n"
    main = (
        "from pkg.util import build\n\n\n"
        "class Model:\n    pass\n\n\n"
        "def main():\n    return build(Model)\n"
    )
    files = {"pkg/__init__.py": "", "pkg/util.py": util, "pkg/main.py": main}
    _arg_1 = _query(_store(repo2, files))
    with pytest.raises(RenameRefused) as refused2:
        rename(repo2, _arg_1, PROJECT, f"{PROJECT}.pkg.main.Model", "Entity")
    assert refused2.value.unlocatable == [
        cs.RENAME_UNLOCATABLE_SITE.format(
            owner=f"{PROJECT}.pkg.util.build",
            resolution=cs.RENAME_RESOLUTION_CLASS_VIA_PARAM.format(param="Model"),
        )
    ]
    for rel, text in files.items():
        assert (repo2 / rel).read_text(encoding="utf-8") == text
