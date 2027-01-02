# Resolving Python calls reads whole modules through `ast`. Every module's tree
# used to stay for the rest of the run: 572 MB on Django. Only the trees read
# last are kept now, so a tree may be parsed twice, and every answer read off it
# must stay the same.
from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers.call_resolver import CallResolver
from codebase_rag.tests.conftest import create_and_run_updater

_KEPT = 3
_MODULES = tuple(f"m{i}" for i in range(6))


def _resolver(repo: Path, files: dict[str, str]) -> tuple[CallResolver, str]:
    for name, source in files.items():
        # As bytes: Windows would write `\r\n`, and move every offset.
        (repo / f"{name}.py").write_bytes(source.encode(cs.ENCODING_UTF8))
    updater = create_and_run_updater(repo, MagicMock())
    resolver = updater.factory.call_processor._resolver
    resolver.reset_resolution_caches()
    return resolver, f"{repo.name}{cs.SEPARATOR_DOT}"


@pytest.fixture
def few_trees(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "PY_MODULE_TREES_KEPT", _KEPT)


def _numbered(repo: Path) -> tuple[CallResolver, list[str]]:
    resolver, prefix = _resolver(
        repo, {name: f"# {name}\ndef f_{name}():\n    pass\n" for name in _MODULES}
    )
    return resolver, [f"{prefix}{name}" for name in _MODULES]


def test_only_the_trees_read_last_are_kept(temp_repo: Path, few_trees: None) -> None:
    resolver, modules = _numbered(temp_repo)
    for module_qn in modules[:_KEPT]:
        resolver._python_module_ast(module_qn)
    # Read again, so the second module is now the one read longest ago.
    resolver._python_module_ast(modules[0])
    resolver._python_module_ast(modules[_KEPT])

    assert set(resolver._py_module_ast_cache) == {modules[0], modules[2], modules[3]}


def test_a_kept_tree_is_not_parsed_again(temp_repo: Path, few_trees: None) -> None:
    resolver, modules = _numbered(temp_repo)
    first = resolver._python_module_ast(modules[0])

    assert first is not None
    assert resolver._python_module_ast(modules[0]) is first


def test_a_position_is_found_again_after_its_tree_was_let_go(
    temp_repo: Path, few_trees: None
) -> None:
    resolver, modules = _numbered(temp_repo)
    second_line = len("# m0\n")
    before = resolver._py_call_pos(modules[0], second_line + 4)
    for module_qn in modules[1:]:
        resolver._py_call_pos(module_qn, second_line)

    assert modules[0] not in resolver._py_module_ast_cache
    assert modules[0] not in resolver._py_module_line_starts_cache
    assert before == (2, 4)
    assert resolver._py_call_pos(modules[0], second_line + 4) == before


def test_an_unreadable_module_is_asked_about_once(
    temp_repo: Path, few_trees: None
) -> None:
    resolver, prefix = _resolver(temp_repo, {"broken": "def f(:\n", "fine": "x = 1\n"})
    with patch.object(ast, "parse", wraps=ast.parse) as parse:
        trees = [resolver._python_module_ast(f"{prefix}broken") for _ in range(2)]

    # The grammar reads what the interpreter cannot.
    assert trees[0] is not None
    assert trees[1] is trees[0]
    assert parse.call_count == 1


def test_a_module_outside_the_repository_takes_no_room(
    temp_repo: Path, few_trees: None
) -> None:
    resolver, modules = _numbered(temp_repo)
    resolver._python_module_ast(modules[0])
    for name in ("os", "sys", "json", "re"):
        assert resolver._python_module_ast(name) is None

    assert set(resolver._py_module_ast_cache) == {modules[0]}


_CHAIN = {
    "a": "import b\n",
    "b": "import c\n",
    "c": "import d\n",
    "d": "import b\n",
}


def test_an_import_cycle_search_reads_each_module_s_imports_once(
    temp_repo: Path,
) -> None:
    resolver, prefix = _resolver(temp_repo, _CHAIN)
    read: list[str] = []
    real = CallResolver._python_module_import_targets

    def reading(self: CallResolver, module_qn: str) -> list[str]:
        read.append(module_qn)
        return real(self, module_qn)

    with patch.object(CallResolver, "_python_module_import_targets", reading):
        cycles = {
            name: resolver._python_module_in_import_cycle(f"{prefix}{name}")
            for name in _CHAIN
        }

    assert cycles == {"a": False, "b": True, "c": True, "d": True}
    assert sorted(read) == [f"{prefix}{name}" for name in _CHAIN]


def test_an_edited_module_s_imports_are_read_again(temp_repo: Path) -> None:
    resolver, prefix = _resolver(temp_repo, _CHAIN)
    before = resolver._python_module_in_import_cycle(f"{prefix}a")
    (temp_repo / "d.py").write_text("import a\n", encoding=cs.ENCODING_UTF8)
    resolver.reset_resolution_caches()

    assert not before
    assert resolver._python_module_in_import_cycle(f"{prefix}a")
