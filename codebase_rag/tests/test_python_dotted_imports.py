"""Python binds a package once but loads every imported submodule (#2653)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _index(root: Path, source: str) -> MagicMock:
    files = {
        "pkg/__init__.py": "def top(): return 0\n",
        "pkg/a.py": "def fa(): return 1\n",
        "pkg/b.py": "def fb(): return 2\n",
        "consumer.py": source,
        "elsewhere.py": "def fa(): return 3\ndef fb(): return 4\ndef top(): return 5\n",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="python")
    return mock


def _imports(graph: MagicMock, root: Path) -> list[tuple[str, str, int, str | None]]:
    result = []
    for edge in get_relationships(graph, "IMPORTS"):
        props = edge.kwargs["properties"]
        result.append(
            (
                edge.args[2][2].removeprefix(f"{root.name}."),
                props[cs.KEY_ALIAS],
                props[cs.KEY_LINE],
                props.get(cs.KEY_IMPORT_SCOPE),
            )
        )
    return sorted(result)


def _calls(graph: MagicMock, root: Path) -> set[tuple[str, str]]:
    calls = set()
    for edge in get_relationships(graph, "CALLS"):
        props = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
        calls.add(
            (edge.args[2][2].removeprefix(f"{root.name}."), props[cs.KEY_RESOLUTION])
        )
    return calls


@pytest.mark.parametrize(
    "order", [("pkg", "pkg.a", "pkg.b"), ("pkg.b", "pkg.a", "pkg")]
)
def test_each_statement_loads_its_module_and_binds_the_package(
    temp_repo: Path, order: tuple[str, ...]
) -> None:
    source = "".join(f"import {name}\n" for name in order)
    graph = _index(
        temp_repo, source + "def use(): return pkg.top() + pkg.a.fa() + pkg.b.fb()\n"
    )
    assert _imports(graph, temp_repo) == sorted(
        (name, "pkg", line, None) for line, name in enumerate(order, 1)
    )
    assert _calls(graph, temp_repo) == {
        ("pkg.top", "exact"),
        ("pkg.a.fa", "exact"),
        ("pkg.b.fb", "exact"),
    }


def test_grouped_dotted_imports_keep_scope_without_a_phantom_package_edge(
    temp_repo: Path,
) -> None:
    graph = _index(
        temp_repo,
        """import pkg.b as helpers
def use():
    import pkg.a, pkg.b
    return pkg.top() + pkg.a.fa() + helpers.fb()
""",
    )
    assert _imports(graph, temp_repo) == [
        ("pkg.a", "pkg", 3, "function"),
        ("pkg.b", "helpers", 1, None),
        ("pkg.b", "pkg", 3, "function"),
    ]
    assert _calls(graph, temp_repo) == {
        ("pkg.top", "exact"),
        ("pkg.a.fa", "exact"),
        ("pkg.b.fb", "exact"),
    }


def test_lazy_import_of_a_sibling_does_not_displace_the_eager_edge(
    temp_repo: Path,
) -> None:
    graph = _index(
        temp_repo,
        """import pkg.a
def use():
    import pkg.b
    return pkg.b.fb()
""",
    )
    assert _imports(graph, temp_repo) == [
        ("pkg.a", "pkg", 1, None),
        ("pkg.b", "pkg", 3, "function"),
    ]


def test_dotted_import_reexports_the_package_and_preserves_typing_scopes(
    temp_repo: Path,
) -> None:
    (temp_repo / "client.py").write_text(
        "from consumer import pkg\ndef run(): return pkg.top()\n", encoding="utf-8"
    )
    graph = _index(
        temp_repo,
        """from typing import TYPE_CHECKING as TC
import pkg.a
if TC:
    import pkg.a, pkg.b
""",
    )
    assert _calls(graph, temp_repo) == {("pkg.top", "exact")}
    assert [row for row in _imports(graph, temp_repo) if row[0].startswith("pkg.")] == [
        ("pkg.a", "pkg", 2, None),
        ("pkg.a", "pkg", 4, "type_checking"),
        ("pkg.b", "pkg", 4, "type_checking"),
    ]


def test_ambiguous_package_reexport_cannot_choose_a_receiver(temp_repo: Path) -> None:
    (temp_repo / "client.py").write_text(
        "from consumer import pkg\ndef run(): return pkg.top()\n", encoding="utf-8"
    )
    graph = _index(
        temp_repo,
        """if flag:
    import pkg.a
else:
    import elsewhere as pkg
""",
    )
    assert not _calls(graph, temp_repo)


def test_nested_modules_keep_the_discovered_source_root(temp_repo: Path) -> None:
    package = temp_repo / "src" / "ns" / "tools"
    package.mkdir(parents=True)
    for module in ("first", "second"):
        (package / f"{module}.py").write_text("def run(): pass\n", encoding="utf-8")
    graph = _index(
        temp_repo,
        """import ns.tools.first
import ns.tools.second
def use():
    ns.tools.first.run()
    ns.tools.second.run()
""",
    )
    assert _imports(graph, temp_repo) == [
        ("src.ns.tools.first", "ns", 1, None),
        ("src.ns.tools.second", "ns", 2, None),
    ]
    assert _calls(graph, temp_repo) == {
        ("src.ns.tools.first.run", "exact"),
        ("src.ns.tools.second.run", "exact"),
    }


def test_a_submodule_named_after_its_package_does_not_take_its_calls(
    temp_repo: Path,
) -> None:
    # Review of PR 4219.
    (temp_repo / "pkg").mkdir()
    (temp_repo / "pkg/pkg.py").write_text("def top(): return 9\n", encoding="utf-8")
    graph = _index(
        temp_repo,
        """import pkg.a
def use(): return pkg.top()
""",
    )
    assert _calls(graph, temp_repo) == {("pkg.top", "exact")}
