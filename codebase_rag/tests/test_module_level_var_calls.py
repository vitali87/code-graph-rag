"""Calls through single-binding module/package-level variables in Python and Go (issue #3931)."""

from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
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
        "package app\n\n"
        "func first() {}\n"
        "var Hook = first\n"
        "func Run() { Hook() }\n",
        encoding="utf-8",
    )
    (repo / "app" / "hook.gen.go").write_text(
        "package app\n\n"
        "func second() {}\n"
        "var Hook = second\n",
        encoding="utf-8",
    )
    calls = _edges_by_caller(repo, cs.RelationshipType.CALLS.value)
    assert "demo.app.hook.first" not in calls.get("demo.app.hook.Run", set()), calls
    assert "demo.app.hook.gen.second" not in calls.get("demo.app.hook.Run", set()), calls
