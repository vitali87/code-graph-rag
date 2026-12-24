"""Issue #2564: `cgr rename` must not trust an incomplete graph blindly.

The plan comes from graph edges, and the indexer misses call sites in known
ways (#2542 Rust re-exports, #2544 Java static imports, #2546 method refs,
...). A rename that rewrote only the sites it knew reported success and left
every other call under the old name, so the build broke. The plan is now
cross-checked against the source: an occurrence of the old name in call or
reference position that no site of the plan (and no other same-named symbol
the graph knows) accounts for refuses the rename, like a guessed site does,
and `allow_heuristic` rewrites it as one.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.cli import app
from codebase_rag.editing.occurrences import (
    Target,
    find_occurrences,
)
from codebase_rag.editing.rename import QueryFn, RenameRefused, rename
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyParams, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "unplanned"
HELPER = f"{PROJECT}.pkg.util.helper"

PY = {
    "pkg/__init__.py": "",
    "pkg/util.py": "def helper(a, b):\n    return a + b\n",
    "pkg/app.py": "from pkg.util import helper\n\n\ndef run():\n    return helper(1, 2)\n",
    "pkg/late.py": "from pkg import util\n\n\ndef later():\n    return util.helper(3, 4)\n",
}
# `    return util.` is 16 bytes: the column of `helper` on line 5.
LATE_SITE = ("call", "pkg/late.py", 5, 16, "unplanned")

RUST = {
    "Cargo.toml": '[package]\nname = "mr"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": "mod parse;\npub use parse::Parse;\npub mod cmd;\n",
    "src/parse.rs": (
        "pub struct Parse {\n"
        "    parts: Vec<String>,\n"
        "}\n"
        "\n"
        "impl Parse {\n"
        "    pub fn new() -> Parse {\n"
        "        Parse { parts: Vec::new() }\n"
        "    }\n"
        "\n"
        "    pub(crate) fn next_string(&mut self) -> Option<String> {\n"
        "        self.parts.pop()\n"
        "    }\n"
        "}\n"
    ),
    "src/cmd/mod.rs": "pub mod get;\n",
    # `Parse` arrives through the crate-root re-export, the shape #2542 misses.
    "src/cmd/get.rs": (
        "use crate::Parse;\n"
        "\n"
        "pub fn key(parse: &mut Parse) -> Option<String> {\n"
        "    // parse.next_string() is the key\n"
        "    let key = parse.next_string()?;\n"
        "    Some(key)\n"
        "}\n"
    ),
}
NEXT_STRING = "mr.src.parse.Parse.next_string"


def _indexed(
    root: Path, files: dict[str, str], project: str = PROJECT
) -> tuple[_StatefulIngestor, GraphUpdater]:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
    )
    updater.run(force=True)
    return store, updater


def _query(store: _StatefulIngestor) -> QueryFn:
    def fetch_all(query: str, params: PropertyParams | None) -> list[ResultRow]:
        return store.fetch_all(query, None if params is None else dict(params))

    return fetch_all


def _missing(store: _StatefulIngestor, *paths: str) -> QueryFn:
    """The graph as an indexer that missed every call and reference in `paths`."""

    def fetch_all(query: str, params: PropertyParams | None) -> list[ResultRow]:
        rows = store.fetch_all(query, None if params is None else dict(params))
        if query in (cq.CYPHER_GRAPH_CALLERS, cq.CYPHER_GRAPH_REFERENCES):
            return [row for row in rows if row.get(cs.KEY_PATH) not in paths]
        return rows

    return fetch_all


def _tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".cgr" not in path.name
    }


def _site(site: tuple[str, str, int, int, str | None]) -> tuple[str, str, int, int]:
    return site[0], site[1], site[2], site[3]


@pytest.fixture
def py_repo(tmp_path: Path) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = tmp_path / PROJECT
    root.mkdir()
    store, updater = _indexed(root, PY)
    return root, store, updater


# --- red: the rename no longer reports success over a site it never saw ------


@pytest.mark.parametrize("dry_run", [False, True], ids=["apply", "dry-run"])
def test_a_call_site_the_graph_missed_refuses_the_rename(
    py_repo: tuple[Path, _StatefulIngestor, GraphUpdater], dry_run: bool
) -> None:
    root, store, _updater = py_repo
    before = _tree(root)

    graph = _missing(store, "pkg/late.py")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            HELPER,
            "assist",
            dry_run=dry_run,
        )

    assert [
        (s.kind, s.path, s.line, s.col, s.resolution) for s in refused.value.unplanned
    ] == [LATE_SITE]
    assert "pkg/late.py:5" in str(refused.value)
    assert _tree(root) == before


def test_the_rust_reexport_case_never_leaves_a_call_under_the_old_name(
    tmp_path: Path,
) -> None:
    # The issue's own case, with nothing hidden: the indexer itself misses
    # `parse.next_string()` when `Parse` comes through `use crate::Parse`.
    # Should that be fixed, the rename may apply, but only with the call
    # rewritten; it must never apply around it.
    root = tmp_path / "mr"
    root.mkdir()
    store, updater = _indexed(root, RUST, project="mr")

    try:
        report = rename(
            root,
            _query(store),
            "mr",
            NEXT_STRING,
            "next_str",
            reingest=updater.reingest,
        )
    except RenameRefused as refused:
        assert ("call", "src/cmd/get.rs", 5, 20) in {
            (s.kind, s.path, s.line, s.col) for s in refused.unplanned
        }
        assert (root / "src/cmd/get.rs").read_text() == RUST["src/cmd/get.rs"]
        assert (root / "src/parse.rs").read_text() == RUST["src/parse.rs"]
        return
    assert report.applied, report.message
    assert "parse.next_str()?" in (root / "src/cmd/get.rs").read_text()


JAVA = {
    "src/main/java/a/Greeter.java": (
        "package a;\n"
        "\n"
        "public class Greeter {\n"
        "    public static String greet(String n) {\n"
        '        return "hi " + n;\n'
        "    }\n"
        "}\n"
    ),
    "src/main/java/a/Use.java": (
        "package a;\n"
        "\n"
        "import java.util.List;\n"
        "\n"
        "public class Use {\n"
        "    public void all(List<String> xs) {\n"
        "        xs.forEach(Greeter::greet);\n"
        "    }\n"
        "}\n"
    ),
    "src/main/java/b/Stat.java": (
        "package b;\n"
        "\n"
        "import static a.Greeter.greet;\n"
        "\n"
        "public class Stat {\n"
        "    public String go() {\n"
        '        return greet("y");\n'
        "    }\n"
        "}\n"
    ),
}


def test_a_missed_java_method_reference_and_static_import_call_refuse(
    tmp_path: Path,
) -> None:
    # #2546 (method reference) and #2544 (static import): a scoped name and
    # a bare call both name the method.
    root = tmp_path / PROJECT
    root.mkdir()
    store, _updater = _indexed(root, JAVA)

    graph = _missing(store, "src/main/java/a/Use.java", "src/main/java/b/Stat.java")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            f"{PROJECT}.src.main.java.a.Greeter.Greeter.greet(String)",
            "welcome",
            dry_run=True,
        )

    assert sorted((s.kind, s.path, s.line, s.col) for s in refused.value.unplanned) == [
        ("call", "src/main/java/b/Stat.java", 7, 15),
        # The static import names the method through its class as well.
        ("reference", "src/main/java/a/Use.java", 7, 28),
        ("reference", "src/main/java/b/Stat.java", 3, 24),
    ]


ERRORS = {
    "pkg/__init__.py": "",
    "pkg/errors.py": "class MyError(Exception):\n    pass\n",
    "pkg/use.py": (
        "from pkg.errors import MyError\n"
        "\n"
        "\n"
        "def go():\n"
        "    try:\n"
        "        return 1\n"
        "    except MyError:\n"
        "        return 0\n"
    ),
}


def test_a_type_is_held_to_every_occurrence_not_only_calls(tmp_path: Path) -> None:
    # `except MyError:` neither calls nor scopes the class, but leaving it
    # under the old name is a NameError the first time something is raised.
    root = tmp_path / PROJECT
    root.mkdir()
    store, _updater = _indexed(root, ERRORS)

    graph = _missing(store, "pkg/use.py")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            f"{PROJECT}.pkg.errors.MyError",
            "Oops",
            dry_run=True,
        )

    assert [(s.kind, s.path, s.line, s.col) for s in refused.value.unplanned] == [
        ("reference", "pkg/use.py", 7, 11)
    ]


@pytest.mark.parametrize(
    ("body", "col"),
    [
        ("    callback = helper\n    return callback(1, 2)\n", 15),
        ("    return list(map(helper, xs, xs))\n", 20),
        ("    return helper\n", 11),
    ],
    ids=["assigned", "passed", "returned"],
)
def test_a_function_named_without_a_call_is_held_to_the_plan(
    tmp_path: Path, body: str, col: int
) -> None:
    # Review of PR #2797: renaming the import and leaving `callback = helper`
    # is a NameError the moment the module loads.
    root = tmp_path / PROJECT
    root.mkdir()
    text = f"from pkg.util import helper\n\n\ndef use(xs):\n{body}"
    store, _updater = _indexed(root, {**PY, "pkg/refs.py": text})

    graph = _missing(store, "pkg/refs.py")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            HELPER,
            "assist",
            dry_run=True,
        )

    assert [
        (s.kind, s.path, s.line, s.col, s.resolution) for s in refused.value.unplanned
    ] == [("reference", "pkg/refs.py", 5, col, "unplanned")]


CACHE = {
    "pkg/__init__.py": "",
    "pkg/cache.py": "class Cache:\n    def get(self, key):\n        return key\n",
    "pkg/use.py": (
        "from pkg.cache import Cache\n"
        "\n"
        "\n"
        "def read(d, key):\n"
        "    c = Cache()\n"
        "    return c.get(key), d.get(key)\n"
    ),
}
CACHE_GET = f"{PROJECT}.pkg.cache.Cache.get"


def test_a_call_through_an_unknown_object_refuses_even_with_allow_heuristic(
    tmp_path: Path,
) -> None:
    # Review of PR #2797: `d.get(key)` may be a dict's, and rewriting it as a
    # guessed site broke code the postcondition cannot see. `c` is built as
    # a Cache, so `c.get` is certain; `d` is unknown, so nothing is written.
    root = tmp_path / PROJECT
    root.mkdir()
    store, updater = _indexed(root, CACHE)
    before = _tree(root)

    graph = _missing(store, "pkg/use.py")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            CACHE_GET,
            "fetch",
            allow_heuristic=True,
            reingest=updater.reingest,
        )

    assert [
        (s.kind, s.path, s.line, s.col, s.resolution) for s in refused.value.unplanned
    ] == [
        ("call", "pkg/use.py", 6, 13, "unplanned"),
        ("call", "pkg/use.py", 6, 25, "receiver_unknown"),
    ]
    assert "check them by hand" in str(refused.value)
    assert _tree(root) == before


def test_allow_heuristic_rewrites_a_call_on_a_receiver_declared_as_the_class(
    tmp_path: Path,
) -> None:
    # The issue's own shape: `parse: &mut Parse` shows what `parse` is, so
    # the missed call is rewritten with the rest.
    root = tmp_path / "mr"
    root.mkdir()
    store, updater = _indexed(root, RUST, project="mr")

    report = rename(
        root,
        _missing(store, "src/cmd/get.rs"),
        "mr",
        NEXT_STRING,
        "next_str",
        allow_heuristic=True,
        reingest=updater.reingest,
    )

    assert report.applied, report.message
    assert [(s.path, s.line, s.resolution) for s in report.unplanned] == [
        ("src/cmd/get.rs", 5, "unplanned")
    ]
    assert "let key = parse.next_str()?;" in (root / "src/cmd/get.rs").read_text()
    # The comment is prose, and stays as written.
    assert "// parse.next_string() is the key" in (root / "src/cmd/get.rs").read_text()


def test_the_refusal_names_ten_locations_and_counts_the_rest(tmp_path: Path) -> None:
    root = tmp_path / PROJECT
    root.mkdir()
    calls = "".join(f"    helper({n}, {n})\n" for n in range(12))
    store, _updater = _indexed(
        root,
        {**PY, "pkg/many.py": f"from pkg.util import helper\n\n\ndef many():\n{calls}"},
    )
    graph = _missing(store, "pkg/many.py")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            HELPER,
            "assist",
            dry_run=True,
        )

    assert len(refused.value.unplanned) == 12
    message = str(refused.value)
    assert "pkg/many.py:14" in message
    assert "pkg/many.py:15" not in message
    assert "and 2 more" in message


def test_a_guessed_and_an_unplanned_site_are_both_reported(
    py_repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, _updater = py_repo
    hidden = _missing(store, "pkg/late.py")

    def guessed(query: str, params: PropertyParams | None) -> list[ResultRow]:
        rows = hidden(query, params)
        if query != cq.CYPHER_GRAPH_CALLERS:
            return rows
        return [
            {**row, cs.KEY_RESOLUTION: cs.EdgeResolution.HEURISTIC.value}
            for row in rows
        ]

    with pytest.raises(RenameRefused) as refused:
        rename(root, guessed, PROJECT, HELPER, "assist", dry_run=True)

    assert [(s.path, s.line) for s in refused.value.ambiguous] == [("pkg/app.py", 5)]
    assert [(s.path, s.line) for s in refused.value.unplanned] == [("pkg/late.py", 5)]
    assert "1 graph site(s) were also resolved heuristically" in str(refused.value)


def test_allow_heuristic_rewrites_the_unplanned_site_and_reports_it(
    py_repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = py_repo

    report = rename(
        root,
        _missing(store, "pkg/late.py"),
        PROJECT,
        HELPER,
        "assist",
        allow_heuristic=True,
        reingest=updater.reingest,
    )

    assert report.applied, report.message
    assert [
        (s.kind, s.path, s.line, s.col, s.resolution) for s in report.unplanned
    ] == [LATE_SITE]
    assert _site(LATE_SITE) in {(s.kind, s.path, s.line, s.col) for s in report.sites}
    assert (root / "pkg/late.py").read_text() == PY["pkg/late.py"].replace(
        "util.helper", "util.assist"
    )
    assert "pkg/late.py" in report.files


def test_cli_refusal_lists_the_unplanned_sites_and_exits_nonzero(
    py_repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = py_repo
    before = _tree(root)
    with (
        patch(
            "codebase_rag.graph_cli._project_and_fetch",
            return_value=(PROJECT, _missing(store, "pkg/late.py"), MagicMock()),
        ),
        patch("codebase_rag.graph_updater.GraphUpdater", return_value=updater),
    ):
        result = CliRunner().invoke(
            app,
            ["rename", HELPER, "assist", "--repo-path", str(root)],
        )

    assert result.exit_code == 1, result.output
    assert "pkg/late.py" in result.stderr
    assert "unplanned" in result.stderr
    assert _tree(root) == before


def test_cli_payload_lists_what_allow_heuristic_rewrote(
    py_repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = py_repo
    with (
        patch(
            "codebase_rag.graph_cli._project_and_fetch",
            return_value=(PROJECT, _missing(store, "pkg/late.py"), MagicMock()),
        ),
        patch("codebase_rag.graph_updater.GraphUpdater", return_value=updater),
    ):
        result = CliRunner().invoke(
            app,
            [
                "rename",
                HELPER,
                "assist",
                "--repo-path",
                str(root),
                "--allow-heuristic",
            ],
        )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["applied"] is True
    assert [
        (s["kind"], s["path"], s["line"], s["col"], s["resolution"])
        for s in payload["unplanned"]
    ] == [LATE_SITE]


def test_mcp_refusal_payload_lists_the_unplanned_sites(
    py_repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, _updater = py_repo
    ingestor = MagicMock()
    ingestor.fetch_all = _missing(store, "pkg/late.py")
    ingestor.list_projects.return_value = []
    registry = MCPToolsRegistry.__new__(MCPToolsRegistry)
    registry.ingestor = ingestor
    registry.project_root = str(root)
    registry._live_updater = None
    before = _tree(root)

    payload = registry._run_rename(PROJECT, HELPER, "assist", False, False)

    assert isinstance(payload, dict)
    assert cs.DICT_KEY_ERROR in payload
    assert [
        (s["kind"], s["path"], s["line"], s["col"], s["resolution"])
        for s in payload["unplanned"]
    ] == [LATE_SITE]
    assert _tree(root) == before


# --- negative: what the cross-check must not flag ----------------------------


def test_a_complete_graph_renames_as_before_with_nothing_unplanned(
    py_repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, updater = py_repo

    report = rename(
        root, _query(store), PROJECT, HELPER, "assist", reingest=updater.reingest
    )

    assert report.applied, report.message
    assert report.unplanned == ()
    assert "util.assist(3, 4)" in (root / "pkg/late.py").read_text()
    assert "return assist(1, 2)" in (root / "pkg/app.py").read_text()


PROSE_AND_LOCALS = (
    '"""Call helper(1, 2) to add."""\n'
    "\n"
    "# helper(3, 4) as well\n"
    'LABEL = "helper(5, 6)"\n'
    "\n"
    "\n"
    "def configure(**kw):\n"
    "    return kw\n"
    "\n"
    "\n"
    "def settings(obj):\n"
    "    helper = 3\n"
    "    obj.helper = helper\n"
    "    return configure(helper=helper)\n"
)


def test_prose_strings_locals_and_attributes_are_not_unplanned(
    tmp_path: Path,
) -> None:
    root = tmp_path / PROJECT
    root.mkdir()
    store, updater = _indexed(root, {**PY, "pkg/notes.py": PROSE_AND_LOCALS})

    report = rename(
        root, _query(store), PROJECT, HELPER, "assist", reingest=updater.reingest
    )

    assert report.applied, report.message
    assert report.unplanned == ()
    assert (root / "pkg/notes.py").read_text() == PROSE_AND_LOCALS


def test_another_language_ignored_dirs_and_cgrignore_are_not_scanned(
    tmp_path: Path,
) -> None:
    root = tmp_path / PROJECT
    root.mkdir()
    outside = {
        # Another language family: a JavaScript `helper` is not this symbol.
        "web/app.js": "export function go() {\n  return helper(1, 2);\n}\n",
        # A built-in ignored directory and a user exclusion: not the project.
        "node_modules/dep/index.py": "def go():\n    return helper(1, 2)\n",
        "vendor/copy.py": "def go():\n    return helper(1, 2)\n",
        ".cgrignore": "vendor/\n",
    }
    store, updater = _indexed(root, {**PY, **outside})

    report = rename(
        root, _query(store), PROJECT, HELPER, "assist", reingest=updater.reingest
    )

    assert report.applied, report.message
    assert report.unplanned == ()
    for rel, text in outside.items():
        assert (root / rel).read_text() == text


JS = {
    "package.json": '{"name": "web", "type": "module"}\n',
    "src/util.js": "export function helper(a, b) {\n  return a + b;\n}\n",
    "src/app.js": (
        "import { helper } from './util.js';\n"
        "\n"
        "export const options = { helper: 1 };\n"
        "export const table = { helper };\n"
    ),
}


def test_a_js_key_is_a_label_and_shorthand_is_a_use(tmp_path: Path) -> None:
    # `{ helper: 1 }` names a property; `{ helper }` reads the function.
    root = tmp_path / PROJECT
    root.mkdir()
    store, _updater = _indexed(root, JS)

    graph = _missing(store, "src/app.js")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            f"{PROJECT}.src.util.helper",
            "assist",
            dry_run=True,
        )

    assert [(s.kind, s.path, s.line, s.col) for s in refused.value.unplanned] == [
        ("reference", "src/app.js", 4, 23)
    ]


# --- review of PR #2797, third round ----------------------------------------

# `    return cache.` is 17 bytes: the column of `get` on line 6.


SCOPED_IMPORT = (
    "from pkg.util import helper\n"
    "\n"
    "\n"
    "def local():\n"
    "    from pkg.other import helper\n"
    "\n"
    "    return helper()\n"
    "\n"
    "\n"
    "def outer():\n"
    "    return helper(1, 2)\n"
)
OTHER_HELPER = "def helper():\n    return 0\n"


def test_a_function_scoped_import_of_a_namesake_binds_only_that_function(
    tmp_path: Path,
) -> None:
    # Review of PR #2797: `from pkg.other import helper` inside `local`
    # makes `helper` the other function there, and nowhere else. The call
    # in `outer` is ours, and the graph has no site for it.
    root = tmp_path / PROJECT
    root.mkdir()
    files = {**PY, "pkg/other.py": OTHER_HELPER, "pkg/mixed.py": SCOPED_IMPORT}
    store, _updater = _indexed(root, files)
    before = _tree(root)

    graph = _missing(store, "pkg/mixed.py")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            HELPER,
            "assist",
        )

    # The indexer keeps one binding per name and file, so the graph has the
    # function's import and not line 1's: both of ours are listed. Line 7,
    # the other function's call inside `local`, is not.
    assert [
        (s.kind, s.path, s.line, s.col, s.resolution) for s in refused.value.unplanned
    ] == [
        ("reference", "pkg/mixed.py", 1, 21, "unplanned"),
        ("call", "pkg/mixed.py", 11, 11, "unplanned"),
    ]
    assert _tree(root) == before


# Each reads `get` from the other module's Cache; the second element is the
# (line, col) of `get`.


# --- review of PR #2797, fourth round ---------------------------------------

# Each imports from `vendor.cache`, a module that only shares its name with
# the class's `pkg.cache`, and reads a dict.


# Each imports from the class's own module; `get` is at (6, 17).


# A Cache from `pkg2.cache`, whose module has the same name as the target's.


def test_a_parameter_named_like_the_class_shadows_it_in_its_own_function(
    tmp_path: Path,
) -> None:
    root = tmp_path / PROJECT
    root.mkdir()
    shadowed = (
        "from pkg.cache import Cache\n\n\ndef read(Cache, key):\n"
        "    c = Cache()\n    return c.get(key)\n"
    )
    store, _updater = _indexed(root, {**CACHE, "pkg/use.py": shadowed})
    before = _tree(root)

    graph = _missing(store, "pkg/use.py")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            CACHE_GET,
            "fetch",
            allow_heuristic=True,
        )

    assert [
        (s.kind, s.path, s.line, s.col, s.resolution) for s in refused.value.unplanned
    ] == [("call", "pkg/use.py", 6, 13, "receiver_unknown")]
    assert _tree(root) == before


# --- review of PR #2797, fifth round ----------------------------------------

# A project function named like a builtin or a global, its importer, and a
# file that calls the builtin: (files, function, new name, that file).


# The same file with the project's `sorted` reached three ways: the second
# element is the resolution the bare call at (5, 11) gets.


def _function_occurrences(
    root: Path, files: dict[str, str], name: str, language: cs.SupportedLanguage
) -> list[tuple[str, int, bool]]:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    definition = next(iter(files))
    target = Target(
        name,
        language,
        cs.RenameTargetKind.FUNCTION,
        definition,
        frozenset(),
        frozenset({definition}),
    )
    return [
        (found.path, found.line, found.certain)
        for found in find_occurrences(root, target)
    ]


def test_a_go_call_in_the_same_package_needs_no_import(tmp_path: Path) -> None:
    files = {
        "pkg/util.go": "package pkg\n\nfunc Helper() int {\n\treturn 1\n}\n",
        "pkg/use.go": "package pkg\n\nfunc Use() int {\n\treturn Helper()\n}\n",
    }

    found = _function_occurrences(tmp_path, files, "Helper", cs.SupportedLanguage.GO)

    assert ("pkg/use.go", 4, True) in found


def test_a_rust_bare_call_without_a_use_is_not_the_function(tmp_path: Path) -> None:
    files = {
        "src/util.rs": "pub fn helper() -> i32 {\n    1\n}\n",
        "src/lib.rs": "mod util;\nmod app;\n",
        "src/app.rs": "pub fn go() -> i32 {\n    helper()\n}\n",
    }

    found = _function_occurrences(tmp_path, files, "helper", cs.SupportedLanguage.RUST)

    assert [found for found in found if found[0] == "src/app.rs"] == []


# --- review of PR #2797, sixth round ----------------------------------------

# `pkg.cache` under two source roots: the repository's and `src/`.


CLASSIC = {
    "web/lib.js": "function helper(a) {\n  return a;\n}\n",
    "web/page.js": "function run() {\n  return helper(1);\n}\n",
}


@pytest.mark.parametrize("allow_heuristic", [False, True], ids=["plain", "heuristic"])
def test_a_classic_scripts_global_function_is_held_in_every_script(
    tmp_path: Path, allow_heuristic: bool
) -> None:
    # Review of PR #2797: a classic script (no import or export) puts its
    # top-level `helper` on the page's global object, and another script
    # calls it by its bare name. It may be the function, so it is held to
    # the plan and never rewritten on a guess.
    root = tmp_path / PROJECT
    root.mkdir()
    store, _updater = _indexed(root, CLASSIC)
    before = _tree(root)

    graph = _missing(store, "web/page.js")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            f"{PROJECT}.web.lib.helper",
            "assist",
            allow_heuristic=allow_heuristic,
        )

    assert [
        (s.kind, s.path, s.line, s.col, s.resolution) for s in refused.value.unplanned
    ] == [("call", "web/page.js", 2, 9, "receiver_unknown")]
    assert _tree(root) == before


# What a classic script may say about modules without being one: prose and
# data, never code.


# --- review of PR #2797, seventh round --------------------------------------


# An importer of the function, and where its import names it.


# A classic script's own `exports`, `module` or `require`: a local of a
# function, not the Node module's.


# --- review of PR #2797, eighth round ---------------------------------------

# A free `require('fs')` beside a `require` declared where it cannot reach.


# A `require` every call of which a declaration around it shadows.


# --- review of PR #2797, ninth round ----------------------------------------

# A `.pyi` stub declares its module's interface (#2445). The indexer skips a
# stub whose `.py` it parses, so the graph has no site in it.
STUBBED = {
    "pkg/__init__.py": "",
    "pkg/widget.py": (
        "class Widget:\n"
        "    def spin(self):\n"
        "        return 1\n"
        "\n"
        "\n"
        "def make():\n"
        "    return Widget()\n"
    ),
    "pkg/widget.pyi": (
        '__all__ = ["Widget", "make"]\n'
        "\n"
        "class Widget:\n"
        "    def spin(self) -> int: ...\n"
        "\n"
        "peer: Widget\n"
        "\n"
        "def make() -> Widget: ...\n"
    ),
}
# Each target, its new name and where the stub spells it: the declaration,
# then the uses.
STUB_TARGETS = {
    "class": (f"{PROJECT}.pkg.widget.Widget", "Gadget", [(3, 6), (6, 6), (8, 14)]),
    "function": (f"{PROJECT}.pkg.widget.make", "build", [(8, 4)]),
    "method": (f"{PROJECT}.pkg.widget.Widget.spin", "turn", [(4, 8)]),
}


@pytest.mark.parametrize("kind", sorted(STUB_TARGETS))
def test_a_companion_stub_is_renamed_with_its_module_by_default(
    tmp_path: Path, kind: str
) -> None:
    # Issue #3333: skipped sibling `.pyi` stubs are planned as exact sites
    # alongside the `.py` module, so renaming `Widget`, `make`, or
    # `Widget.spin` updates declarations, in-stub annotations, and `__all__`
    # without needing `allow_heuristic`.
    qn, new_name, positions = STUB_TARGETS[kind]
    old_name = qn.rsplit(".", 1)[-1]
    root = tmp_path / PROJECT
    root.mkdir()
    store, updater = _indexed(root, STUBBED)

    report = rename(
        root, _query(store), PROJECT, qn, new_name, reingest=updater.reingest
    )

    assert report.applied, report.message
    assert report.unplanned == ()
    planned = {(s.path, s.line, s.col) for s in report.sites}
    for line, col in positions:
        assert ("pkg/widget.pyi", line, col) in planned
    for path in ("pkg/widget.py", "pkg/widget.pyi"):
        assert (root / path).read_text() == STUBBED[path].replace(old_name, new_name)


# Where a stub sits beside the module it declares, as the indexer pairs
# them: `x.pyi` for `x.py`, `__init__.pyi` for the `__init__.py` beside it,
# and `x.pyi` for the package `x/`.


# Another module's stub with a `Widget` of its own: beside its `.py`, or as
# the module itself.


# --- review of PR #2797: crate names and tsconfig aliases -------------------

CRATE_MANIFEST = '[package]\nname = "mini-redis"\nversion = "0.1.0"\nedition = "2021"\n'
CRATE = {
    "src/util.rs": "pub fn helper() -> i32 {\n    1\n}\n",
    "Cargo.toml": CRATE_MANIFEST,
    "src/lib.rs": "pub mod util;\n",
}
# Files outside the library that reach `helper` by the crate's name, as
# Cargo builds them, with the lines that name it.


def _user_occurrences(
    root: Path,
    files: dict[str, str],
    user: str,
    name: str,
    language: cs.SupportedLanguage,
) -> list[tuple[str, int, bool]]:
    return [
        found
        for found in _function_occurrences(root, files, name, language)
        if found[0] == user
    ]


def test_a_lib_name_in_the_manifest_is_the_name_code_imports(tmp_path: Path) -> None:
    manifest = CRATE_MANIFEST + '\n[lib]\nname = "redis_core"\n'
    user = "use redis_core::util::helper;\n\nfn go() -> i32 {\n    helper()\n}\n"
    files = {**CRATE, "Cargo.toml": manifest, "tests/it.rs": user}

    found = _user_occurrences(
        tmp_path, files, "tests/it.rs", "helper", cs.SupportedLanguage.RUST
    )

    assert found == [("tests/it.rs", 1, True), ("tests/it.rs", 4, True)]


# A crate-name path the project cannot resolve: another crate, a manifest
# that is missing or unreadable. Each is read as before.


TS_HELPER = "export function helper(): number {\n  return 1;\n}\n"
TS_USER = "import { helper } from '%s';\n\nexport function go(): number {\n  return helper();\n}\n"
# tsconfig is JSONC: a comment and trailing commas.
TS_ALIAS_CONFIG = (
    "{\n"
    "  // the app's aliases\n"
    '  "compilerOptions": {\n'
    '    "baseUrl": ".",\n'
    '    "paths": {\n'
    '      "@/*": ["src/*"],\n'
    "    },\n"
    "  },\n"
    "}\n"
)
# A config and the specifier that reaches `src/utils/helper.ts` through it.


def test_an_alias_the_nearest_config_cannot_resolve_is_held_as_uncertain(
    tmp_path: Path,
) -> None:
    # With its base missing, web cannot resolve the alias. The root
    # declares it, so hold a possible use to the plan without rewriting it.
    files = {
        "src/utils/helper.ts": TS_HELPER,
        "tsconfig.json": TS_ALIAS_CONFIG,
        "web/tsconfig.json": '{"extends": "../missing.json"}\n',
        "web/app.ts": TS_USER % "@/utils/helper",
    }

    found = _user_occurrences(
        tmp_path, files, "web/app.ts", "helper", cs.SupportedLanguage.TS
    )

    assert found == [("web/app.ts", 1, False), ("web/app.ts", 4, False)]


# A non-relative specifier that is not the project's own, or a project
# with no config to resolve one: read as before.


# --- review of PR #2797: the re-export alias idiom --------------------------

ALIASED = {
    "pkg/__init__.py": "from .widget import Widget, helper\n",
    "pkg/widget.py": "class Widget:\n    pass\n\n\ndef helper():\n    return 1\n",
}
# A file the graph has no site in, importing the target under its own name
# or another, with the positions that name the target: the imported name,
# then the alias and its uses where the alias spells the target.


def _unseen(store: _StatefulIngestor, *paths: str) -> QueryFn:
    """The graph as an indexer that recorded nothing in `paths`: no call,
    reference, type edge or import."""
    calls = _missing(store, *paths)

    def fetch_all(query: str, params: PropertyParams | None) -> list[ResultRow]:
        rows = calls(query, params)
        if query in (cq.CYPHER_GRAPH_IMPORTERS, cq.CYPHER_GRAPH_TYPE_EDGES):
            return [row for row in rows if row.get(cs.KEY_PATH) not in paths]
        return rows

    return fetch_all


def test_an_import_under_the_targets_name_from_another_module_is_not_held(
    tmp_path: Path,
) -> None:
    # `other` has a `Widget` of its own; its stub re-exports that one.
    root = tmp_path / PROJECT
    root.mkdir()
    other_stub = "from .widget import Widget as Widget\n\nDEFAULT: Widget\n"
    files = {
        **ALIASED,
        "other/__init__.py": "from .widget import Widget\n",
        "other/__init__.pyi": other_stub,
        "other/widget.py": "class Widget:\n    pass\n",
    }
    store, updater = _indexed(root, files)

    report = rename(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.widget.Widget",
        "Gadget",
        allow_heuristic=True,
        reingest=updater.reingest,
    )

    assert report.applied, report.message
    assert report.unplanned == ()
    assert (root / "other/__init__.pyi").read_text() == other_stub


# --- review of PR #2797: a `.d.ts` beside its module ------------------------

TS_UTIL = "export function helper(): number {\n  return 1;\n}\n\nexport class Widget {\n  spin(): number {\n    return 1;\n  }\n}\n"
TS_DECLARATIONS = (
    "export declare function helper(): number;\n"
    "export declare class Widget {\n"
    "  spin(): number;\n"
    "}\n"
    "export declare const make: typeof helper;\n"
)
# Each target, its new name, and where the `.d.ts` spells it.
DECLARED_TARGETS = {
    "function": (f"{PROJECT}.src.util.helper", "assist", [(1, 24), (5, 34)]),
    "class": (f"{PROJECT}.src.util.Widget", "Gadget", [(2, 21)]),
    "method": (f"{PROJECT}.src.util.Widget.spin", "turn", [(3, 2)]),
}
# The module the `.d.ts` declares, in each language it may be written in.
DECLARED_MODULES = {
    "ts": "src/util.ts",
    "js": "src/util.js",
}


def _declared_module(language: str) -> dict[str, str]:
    path = DECLARED_MODULES[language]
    text = TS_UTIL if language == "ts" else TS_UTIL.replace("(): number", "()")
    return {path: text, "src/util.d.ts": TS_DECLARATIONS}


@pytest.mark.parametrize("language", sorted(DECLARED_MODULES))
@pytest.mark.parametrize("kind", sorted(DECLARED_TARGETS))
def test_a_declaration_file_beside_the_module_refuses_by_default(
    tmp_path: Path, kind: str, language: str
) -> None:
    # Review of PR #2797: the graph indexes `util.d.ts` beside `util.ts` as
    # a module of its own, so its `helper` was credited to that symbol and
    # the rename left the declaration under the old name.
    qn, new_name, positions = DECLARED_TARGETS[kind]
    root = tmp_path / PROJECT
    root.mkdir()
    store, _updater = _indexed(root, _declared_module(language))

    graph = _query(store)
    with pytest.raises(RenameRefused) as refused:
        rename(root, graph, PROJECT, qn, new_name, dry_run=True)

    assert [(s.path, s.line, s.col, s.resolution) for s in refused.value.unplanned] == [
        ("src/util.d.ts", line, col, "unplanned") for line, col in positions
    ]


# Declaration files that are not the target's: another module's, beside its
# own `.ts` or alone, and the target's module declared only by a `.d.ts`.


# --- review of PR #2797: a class another module's import binds --------------

PY_CLASS_BODY = (
    "\n\n\ndef build(x: Widget) -> Widget:\n"
    "    if isinstance(x, Widget):\n"
    "        return x\n"
    "    return Widget()\n"
    "\n\n"
    "class Sub(Widget):\n"
    "    pass\n"
)
TWO_WIDGETS = {
    "pkg/__init__.py": "",
    "pkg/widget.py": "class Widget:\n    pass\n",
    "other/__init__.py": "",
    "other/widget.py": "class Widget:\n    pass\n",
}
# `Widget` in each position of PY_CLASS_BODY after a one-line import.
PY_CLASS_USES = [(4, 13), (4, 24), (5, 21), (7, 11), (10, 10)]


# How a file reaches a module's `Widget`: imported by name, under its own
# name, or through the module (`other.widget.Widget`).


def test_a_class_through_a_star_import_from_elsewhere_is_held_uncertain(
    tmp_path: Path,
) -> None:
    # `from other.widget import *` may bring in the other `Widget`: held to
    # the plan, never rewritten.
    root = tmp_path / PROJECT
    root.mkdir()
    user = "from other.widget import *" + PY_CLASS_BODY
    store, _updater = _indexed(root, {**TWO_WIDGETS, "app.py": user})

    graph = _unseen(store, "app.py")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            f"{PROJECT}.pkg.widget.Widget",
            "Gadget",
            allow_heuristic=True,
        )

    assert {(s.line, s.col) for s in refused.value.unplanned} == set(PY_CLASS_USES)
    assert {s.resolution for s in refused.value.unplanned} == {"receiver_unknown"}


# Each language's files, the user's path and body, how an import names
# the other `Widget` and how one names the target's, and the uses.


# --- a JS/TS import under the importer's own name (#2464) -------------------

# Imports binding `mul` as a name the importer chose for the default export
# or the module: the rename leaves each import and every use behind it.


# --- a C# class whose qualified name carries a marker (#2579) ---------------

# `PB<T>` beside `PB` is ``PB`1`` in the graph, but code spells it `PB`.
CS_TWINS = (
    "namespace Acme;\n"
    "public class PB\n{\n    public void Run() { }\n}\n"
    "public class PB<T>\n{\n    public void Run() { }\n}\n"
)
CS_TWINS_USE = (
    "namespace Acme;\n"
    "public static class Use\n{\n"
    "    public static void Go()\n    {\n"
    "        PB<int> p = new PB<int>();\n"
    "        p.Run();\n"
    "        PB q = new PB();\n"
    "        q.Run();\n"
    "    }\n}\n"
)
CS_PLAIN_USE = (
    "namespace Acme;\n"
    "public static class Use\n{\n"
    "    public static void Go()\n    {\n"
    "        PB q = new PB();\n"
    "        q.Run();\n"
    "    }\n}\n"
)
CS_TWIN_FILES = {"src/Acme/Policy.cs": CS_TWINS, "src/Acme/Use.cs": CS_TWINS_USE}
CS_GENERIC_RUN = f"{PROJECT}.src.Acme.Policy.PB`1.Run"


@pytest.mark.parametrize("dry_run", [False, True], ids=["apply", "dry-run"])
def test_a_missed_call_on_a_csharp_generic_twin_refuses_the_rename(
    tmp_path: Path, dry_run: bool
) -> None:
    # `Use.cs` names `PB`, so either call may be the generic's `Run`: the
    # graph has no site for them, and the rename must not go ahead past them.
    root = tmp_path / PROJECT
    root.mkdir()
    store, _updater = _indexed(root, CS_TWIN_FILES)
    before = _tree(root)

    graph = _missing(store, "src/Acme/Use.cs")
    with pytest.raises(RenameRefused) as refused:
        rename(
            root,
            graph,
            PROJECT,
            CS_GENERIC_RUN,
            "Exec",
            dry_run=dry_run,
        )

    assert [
        (s.kind, s.path, s.line, s.col, s.resolution) for s in refused.value.unplanned
    ] == [
        ("call", "src/Acme/Use.cs", 7, 10, "receiver_unknown"),
        ("call", "src/Acme/Use.cs", 9, 10, "receiver_unknown"),
    ]
    assert _tree(root) == before


def test_the_generic_twins_rename_never_rewrites_the_plain_twins_call(
    tmp_path: Path,
) -> None:
    # `PB q` is the non-generic `PB`, whose own `Run` this call is: even
    # with the graph missing it, `allow_heuristic` must not rename it.
    root = tmp_path / PROJECT
    root.mkdir()
    store, updater = _indexed(
        root, {"src/Acme/Policy.cs": CS_TWINS, "src/Acme/Use.cs": CS_PLAIN_USE}
    )

    try:
        report = rename(
            root,
            _missing(store, "src/Acme/Use.cs"),
            PROJECT,
            CS_GENERIC_RUN,
            "Exec",
            allow_heuristic=True,
            reingest=updater.reingest,
        )
        unplanned = list(report.unplanned)
    except RenameRefused as refused:
        unplanned = refused.unplanned

    assert "unplanned" not in {s.resolution for s in unplanned}
    assert (root / "src/Acme/Use.cs").read_text() == CS_PLAIN_USE


def test_rename_stays_inside_the_package_that_owns_the_alias(tmp_path: Path) -> None:
    files = {}
    for package in ("api", "web"):
        files[f"{package}/tsconfig.json"] = TS_ALIAS_CONFIG
        files[f"{package}/src/utils/helper.ts"] = TS_HELPER
        files[f"{package}/src/main.ts"] = TS_USER % "@/utils/helper"
    store, _ = _indexed(tmp_path, files)
    report = rename(
        tmp_path,
        _query(store),
        PROJECT,
        f"{PROJECT}.api.src.utils.helper.helper",
        "assist",
        dry_run=True,
    )
    assert sorted((site.path, site.line) for site in report.sites) == [
        ("api/src/main.ts", 1),
        ("api/src/main.ts", 4),
        ("api/src/utils/helper.ts", 1),
    ]


def test_an_alias_inherited_from_a_shared_config_is_certain(tmp_path: Path) -> None:
    files = {
        "src/utils/helper.ts": TS_HELPER,
        "tsconfig.json": TS_ALIAS_CONFIG,
        "web/tsconfig.json": '{"extends": "../tsconfig.json"}',
        "web/app.ts": TS_USER % "@/utils/helper",
    }
    found = _user_occurrences(
        tmp_path, files, "web/app.ts", "helper", cs.SupportedLanguage.TS
    )
    assert found == [("web/app.ts", 1, True), ("web/app.ts", 4, True)]
