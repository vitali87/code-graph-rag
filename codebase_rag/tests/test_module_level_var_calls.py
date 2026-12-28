"""Calls through single-binding module/package-level variables in Python and Go (issue #3931)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import call_resolver
from codebase_rag.parsers.go.package_vars import exported_functions
from codebase_rag.parsers.py.module_vars import ModuleName
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_fresh,
    _repo,
    _write,
)
from codebase_rag.types_defs import LanguageQueries
from evals.cgr_graph import _StatefulIngestor


def _edges_by_caller(root: Path, rel_type: str) -> dict[str, set[str]]:
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="demo",
    ).run()
    store.flush_all()
    out: dict[str, set[str]] = {}
    for _sl, src, rel, _tl, dst in store.edges:
        if rel == rel_type:
            out.setdefault(str(src), set()).add(str(dst))
    return out


def test_python_module_level_class_function_and_callable_instance_edges(
    tmp_path: Path,
) -> None:
    root = tmp_path / "demo"
    (root / "net").mkdir(parents=True)
    (root / "net" / "__init__.py").write_text("", encoding="utf-8")
    (root / "net" / "routing.py").write_text(
        "class CompiledRouter:\n"
        "    pass\n\n"
        "DefaultRouter = CompiledRouter\n\n"
        "def real_handler():\n"
        "    return 1\n\n"
        "handler_alias = real_handler\n\n"
        "class App:\n"
        "    def __call__(self):\n"
        "        return 'ok'\n\n"
        "app = App()\n\n"
        "def run_local():\n"
        "    DefaultRouter()\n"
        "    handler_alias()\n"
        "    app()\n",
        encoding="utf-8",
    )
    (root / "net" / "caller.py").write_text(
        "from net import routing\n"
        "from net.routing import DefaultRouter, handler_alias, app\n\n"
        "def via_module_attr():\n"
        "    routing.DefaultRouter()\n"
        "    routing.handler_alias()\n"
        "    routing.app()\n\n"
        "def via_from_import():\n"
        "    DefaultRouter()\n"
        "    handler_alias()\n"
        "    app()\n",
        encoding="utf-8",
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)
    insts = _edges_by_caller(root, cs.RelationshipType.INSTANTIATES.value)

    for caller in (
        "demo.net.routing.run_local",
        "demo.net.caller.via_module_attr",
        "demo.net.caller.via_from_import",
    ):
        assert "demo.net.routing.CompiledRouter" in insts.get(caller, set()), (
            f"{caller} missing INSTANTIATES -> CompiledRouter: {insts}"
        )
        assert "demo.net.routing.real_handler" in calls.get(caller, set()), (
            f"{caller} missing CALLS -> real_handler: {calls}"
        )
        assert "demo.net.routing.App.__call__" in calls.get(caller, set()), (
            f"{caller} missing CALLS -> App.__call__: {calls}"
        )


def test_python_rebound_module_level_variable_gets_no_edge(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "mod.py").write_text(
        "def first():\n"
        "    pass\n\n"
        "def second():\n"
        "    pass\n\n"
        "swap = first\n"
        "swap = second\n\n"
        "def run():\n"
        "    swap()\n",
        encoding="utf-8",
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)
    assert "demo.mod.run" not in calls, calls


def test_go_package_level_var_function_binding_edges(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    (root / "app").mkdir(parents=True)
    (root / "cmd").mkdir(parents=True)
    (root / "go.mod").write_text(
        "module example.com/demo\n\ngo 1.22\n", encoding="utf-8"
    )
    (root / "app" / "help.go").write_text(
        "package app\n\n"
        "func DefaultShowHelp(name string) error {\n"
        "\treturn nil\n"
        "}\n\n"
        "var ShowHelp = DefaultShowHelp\n\n"
        "var (\n"
        "\tShowHelpGrouped = DefaultShowHelp\n"
        ")\n\n"
        "func Run() {\n"
        '\t_ = ShowHelp("root")\n'
        '\t_ = ShowHelpGrouped("root")\n'
        "}\n\n"
        "func Given(ShowHelp func(string) error) {\n"
        '\t_ = ShowHelp("root")\n'
        "}\n",
        encoding="utf-8",
    )
    (root / "cmd" / "main.go").write_text(
        "package cmd\n\n"
        'import "example.com/demo/app"\n\n'
        "func Main() {\n"
        '\t_ = app.ShowHelp("root")\n'
        "}\n",
        encoding="utf-8",
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)
    assert "demo.app.help.DefaultShowHelp" in calls.get("demo.app.help.Run", set()), (
        calls
    )
    assert "demo.app.help.DefaultShowHelp" in calls.get("demo.cmd.main.Main", set()), (
        calls
    )
    # A parameter of the variable's name is what its function calls.
    assert "demo.app.help.Given" not in calls


def test_python_module_var_rebound_in_control_flow_is_conservative(
    tmp_path: Path,
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "mod.py").write_text(
        "def f():\n"
        "    return 1\n\n"
        "def g():\n"
        "    return 2\n\n"
        "X = f\n"
        "if True:\n"
        "    X = g\n\n"
        "def run():\n"
        "    return X()\n",
        encoding="utf-8",
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)
    assert "demo.mod.f" not in calls.get("demo.mod.run", set()), calls


def test_python_external_qualified_alias_does_not_hit_local_same_name(
    tmp_path: Path,
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "mod.py").write_text(
        "import os\n\n"
        "def getcwd():\n"
        "    return 'local'\n\n"
        "alias = os.getcwd\n\n"
        "def run():\n"
        "    return alias()\n",
        encoding="utf-8",
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)
    assert "demo.mod.getcwd" not in calls.get("demo.mod.run", set()), calls


def test_go_package_var_written_in_init_is_conservative(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    (root / "app").mkdir(parents=True)
    (root / "go.mod").write_text(
        "module example.com/demo\n\ngo 1.22\n", encoding="utf-8"
    )
    (root / "app" / "hook.go").write_text(
        "package app\n\n"
        "func f() {}\n"
        "func g() {}\n\n"
        "var Hook = f\n\n"
        "func init() {\n"
        "\tHook = g\n"
        "}\n\n"
        "func Run() {\n"
        "\tHook()\n"
        "}\n",
        encoding="utf-8",
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)
    assert "demo.app.hook.f" not in calls.get("demo.app.hook.Run", set()), calls


def test_go_external_qualified_var_does_not_hit_local_same_name(
    tmp_path: Path,
) -> None:
    root = tmp_path / "demo"
    (root / "app").mkdir(parents=True)
    (root / "go.mod").write_text(
        "module example.com/demo\n\ngo 1.22\n", encoding="utf-8"
    )
    (root / "app" / "hook.go").write_text(
        "package app\n\n"
        'import "fmt"\n\n'
        "func Println() {}\n\n"
        "var Hook = fmt.Println\n\n"
        "func Run() {\n"
        "\t_, _ = Hook()\n"
        "}\n",
        encoding="utf-8",
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)
    assert "demo.app.hook.Println" not in calls.get("demo.app.hook.Run", set()), calls


def test_python_global_rebind_in_function_suppresses_call_edge(tmp_path: Path) -> None:
    repo = tmp_path / "demo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "mod.py").write_text(
        "def first():\n    return 1\n\n"
        "def second():\n    return 2\n\n"
        "swap = first\n\n"
        "def mutate():\n"
        "    global swap\n"
        "    swap = second\n\n"
        "def caller():\n"
        "    return swap()\n",
        encoding="utf-8",
    )
    calls = _edges_by_caller(repo, cs.RelationshipType.CALLS.value)
    assert "demo.pkg.mod.first" not in calls.get("demo.pkg.mod.caller", set()), calls
    assert "demo.pkg.mod.second" not in calls.get("demo.pkg.mod.caller", set()), calls


def test_go_dotted_filename_counts_second_package_var_binding(tmp_path: Path) -> None:
    repo = tmp_path / "demo"
    (repo / "app").mkdir(parents=True)
    (repo / "go.mod").write_text(
        "module example.com/demo\n\ngo 1.22\n", encoding="utf-8"
    )
    (repo / "app" / "hook.go").write_text(
        "package app\n\nfunc first() {}\nvar Hook = first\nfunc Run() { Hook() }\n",
        encoding="utf-8",
    )
    (repo / "app" / "hook.gen.go").write_text(
        "package app\n\nfunc second() {}\nvar Hook = second\n",
        encoding="utf-8",
    )
    calls = _edges_by_caller(repo, cs.RelationshipType.CALLS.value)
    assert "demo.app.hook.first" not in calls.get("demo.app.hook.Run", set()), calls
    assert "demo.app.hook.gen.second" not in calls.get("demo.app.hook.Run", set()), (
        calls
    )


_TWO = "def f():\n    pass\n\n\ndef g():\n    pass\n\n\n"
# {what binds the name again: the module, whose `run` calls `X`}. No edge to
# `f` in any: `X` holds, or may hold, something else.
_NOT_F = {
    "a_def_bound_again": _TWO + "f = g\nX = f\n",
    "an_import_star_after_it": _TWO + "X = f\nfrom other import *\n",
    "a_walrus": _TWO + "X = f\nif (X := g):\n    pass\n",
    "a_loop": _TWO + "X = f\nfor X in (g,):\n    pass\n",
    "a_with": _TWO + "X = f\nwith g() as X:\n    pass\n",
    "an_unpacking": _TWO + "X, Y = f, g\n",
    "an_augmented_assignment": _TWO + "X = f\nX += g\n",
    "a_def": _TWO + "X = f\n\n\ndef X():\n    pass\n",
    "an_import": _TWO + "X = f\nfrom other import X\n",
    "itself": _TWO + "X = X\n",
}


@pytest.mark.parametrize("bound", sorted(_NOT_F))
def test_a_name_that_may_hold_another_value_gets_no_edge(
    bound: str, tmp_path: Path
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "other.py").write_text("def h():\n    pass\n", encoding="utf-8")
    (root / "mod.py").write_text(
        _NOT_F[bound] + "\n\ndef run():\n    X()\n", encoding="utf-8"
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)

    assert "demo.mod.f" not in calls.get("demo.mod.run", set()), calls


@pytest.mark.parametrize(
    "caller",
    [
        "def run(X):\n    X()\n",
        "def run():\n    X = other()\n    X()\n",
        "def run():\n    for X in other():\n        X()\n",
        "def run():\n    with other() as X:\n        X()\n",
        "def run():\n    return [X() for X in other()]\n",
        "def run():\n    def X():\n        pass\n    X()\n",
        "def run(X):\n    def inner():\n        X()\n    inner()\n",
    ],
)
def test_a_local_name_is_not_the_modules(caller: str, tmp_path: Path) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "mod.py").write_text(
        f"from outside import other\n\n\n{_TWO}X = f\n\n\n{caller}", encoding="utf-8"
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)

    assert not {c for c, to in calls.items() if "demo.mod.f" in to}, calls


def test_names_that_hold_one_function_are_followed(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "mod.py").write_text(
        _TWO + "A = B = f\nC = B\nif A:\n    D = g\nE: object = g\n\n\n"
        "def run():\n    A()\n    C()\n\n\ndef runs():\n    D()\n    E()\n",
        encoding="utf-8",
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)

    assert calls["demo.mod.run"] == {"demo.mod.f"}
    assert calls["demo.mod.runs"] == {"demo.mod.g"}


@pytest.mark.parametrize(
    "hooks",
    ["from source import f\n\nhook = f\n", "import source\n\nhook = source.f\n"],
)
@pytest.mark.parametrize("bound_again", ["f = g\n", "for f in (g,):\n    pass\n"])
def test_an_imported_name_is_what_its_module_leaves_in_it(
    bound_again: str, hooks: str, tmp_path: Path
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "source.py").write_text(_TWO + bound_again, encoding="utf-8")
    (root / "hooks.py").write_text(hooks, encoding="utf-8")
    (root / "use.py").write_text(
        "from hooks import hook\n\n\ndef run():\n    hook()\n", encoding="utf-8"
    )

    calls = _edges_by_caller(root, cs.RelationshipType.CALLS.value)

    assert "demo.use.run" not in calls


def test_a_module_is_read_once_however_many_calls_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each call that named no variable walked the module again.
    root = tmp_path / "demo"
    root.mkdir()
    body = "".join(f"    missing_{i}()\n    mod.gone_{i}()\n" for i in range(50))
    (root / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (root / "use.py").write_text(f"import mod\n\n\ndef run():\n{body}", "utf-8")
    read: list[int] = []
    real = call_resolver.module_names

    def counted(node: Node) -> dict[str, ModuleName]:
        read.append(node.id)
        return real(node)

    monkeypatch.setattr(call_resolver, "module_names", counted)
    _edges_by_caller(root, cs.RelationshipType.CALLS.value)

    assert len(read) <= 2


_M = (
    _TWO + "class K:\n    def __call__(self):\n        pass\n\n\n"
    "class L:\n    def __call__(self):\n        pass\n"
)
_A = "from pkg.m import K, L, f, g\n\nX = f\napp = K()\n"
_RUN = "from pkg.{} import X, app\n\n\ndef run():\n    X()\n    app()\n"
_PKG = {
    "pkg/__init__.py": "",
    "pkg/m.py": _M,
    "pkg/a.py": _A,
    "pkg/run.py": _RUN.format("a"),
}
_MOVED = {"pkg/a.py": _A.replace("X = f", "X = g").replace("K()", "L()")}
# {what a sync finds changed: (the files, the edit)}
_SYNCS: dict[str, tuple[dict[str, str], dict[str, str]]] = {
    "another_value": (_PKG, _MOVED),
    "bound_twice": (_PKG, {"pkg/a.py": f"{_A}X = g\napp = L()\n"}),
    "through_another_module": (
        {
            **_PKG,
            "pkg/b.py": "from pkg import a\n\nX = a.X\napp = a.app\n",
            "pkg/run.py": _RUN.format("b"),
        },
        _MOVED,
    ),
    "written_by_a_function": (
        {**_PKG, "pkg/a.py": f"{_A}\n\ndef swap():\n    return 1\n"},
        {"pkg/a.py": f"{_A}\n\ndef swap():\n    global X\n    X = g\n    return 1\n"},
    ),
    "a_class_gains_its_call": (
        {**_PKG, "pkg/m.py": f"{_TWO}class K:\n    pass\n\n\nclass L:\n    pass\n"},
        {"pkg/m.py": _M},
    ),
    "a_class_another_name_reaches_gains_its_call": (
        {
            "pkg/__init__.py": "",
            "pkg/m.py": f"{_TWO}class Base:\n    pass\n\n\nclass K(Base):\n    pass\n",
            "pkg/a.py": "from pkg.m import K, f\n\nX = f\nmade = K()\napp = made\n",
            "pkg/run.py": _RUN.format("a"),
        },
        {
            "pkg/m.py": f"{_TWO}class Base:\n    def __call__(self):\n        pass\n\n\n"
            "class K(Base):\n    pass\n"
        },
    ),
}


@pytest.mark.parametrize("change", sorted(_SYNCS))
def test_a_sync_moves_the_edges_as_a_fresh_index_does(
    change: str, tmp_path: Path
) -> None:
    files, edit = _SYNCS[change]
    repo = _repo(tmp_path / "repo", files)
    synced = Synced(repo, tmp_path / "synced", cs.SupportedLanguage.PYTHON)

    _write(repo, edit)
    synced.run()

    _assert_fresh(synced, tmp_path / "fresh")


def test_only_a_class_of_the_project_is_waited_on_for_a_call(tmp_path: Path) -> None:
    files = {
        "pkg/__init__.py": "",
        "pkg/a.py": "import struct\n\npacker = struct.Struct('>Q')\npack = packer.pack\n",
        "pkg/run.py": "from pkg.a import pack, packer\n\n\n"
        "def run():\n    pack(1)\n    packer()\n",
    }

    graph = Synced(
        _repo(tmp_path / "repo", files), tmp_path, cs.SupportedLanguage.PYTHON
    ).graph

    assert graph
    assert not [line for line in graph if cs.PY_DUNDER_CALL in line]


def test_go_variables_are_looked_for_only_where_one_can_start() -> None:
    parsers, _ = load_parsers()
    parsed: list[bytes] = []

    def parse(source: bytes) -> Node:
        parsed.append(source)
        return parsers[cs.SupportedLanguage.GO].parse(source).root_node

    declares = b"package p\n\nvar (\n\tHook = f\n\tlow = f\n\tMade = f()\n)\n"
    plain = b"package p\n\nfunc F() int {\n\tx := 1\n\treturn x\n}\n"
    assigns = b"package p\n\nfunc init() { Hook = g }\n"

    held = exported_functions({"p/a.go": plain}, {"p/b.go": declares}, parse)
    assert held == ({"Hook"}, False)
    assert exported_functions({"p/a.go": assigns}, {"p/b.go": declares}, parse) == (
        {"Hook"},
        True,
    )
    parsed.clear()
    assert exported_functions({}, {"p/a.go": plain}, parse) == (set(), False)
    assert parsed == []


class _Asked(Mapping[cs.SupportedLanguage, LanguageQueries]):
    """The query store, noting each language whose grammar is asked for."""

    def __init__(self, queries: Mapping[cs.SupportedLanguage, LanguageQueries]) -> None:
        self._queries = queries
        self.languages: set[cs.SupportedLanguage] = set()

    def __getitem__(self, language: cs.SupportedLanguage) -> LanguageQueries:
        self.languages.add(language)
        return self._queries[language]

    def __iter__(self) -> Iterator[cs.SupportedLanguage]:
        return iter(self._queries)

    def __len__(self) -> int:
        return len(self._queries)


def test_a_sync_without_go_files_asks_for_no_go_grammar(tmp_path: Path) -> None:
    # On a base install the grammar is not there, and conftest skips a test
    # that asks for it: a sync that always asked had about 1,100 tests skipped.
    # Written plainly: `_repo` adds Go files of its own.
    repo = tmp_path / "repo"
    _write(repo, {"a.py": "def f():\n    return 1\n"})
    parsers, queries = load_parsers()
    asked = _Asked(queries)
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=repo,
        parsers=parsers,
        queries=asked,
        project_name="demo",
    )

    updater.run()
    _write(repo, {"a.py": "def f():\n    return 2\n"})
    updater.run()

    assert cs.SupportedLanguage.PYTHON in asked.languages
    assert cs.SupportedLanguage.GO not in asked.languages
