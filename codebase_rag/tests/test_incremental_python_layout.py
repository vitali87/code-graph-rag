"""A sync after a change of where the Python packages are matches a fresh index.

What `import acme.work` names is decided by the root's folders and files, by
the packages and `src` folders further down, and by the `package-dir` tables of
the `pyproject.toml` files. The import processor read those once, when it was
built, so the watcher and the MCP server, which hold one updater across runs,
kept their first run's answers. And a file whose import such a change moves is
itself unchanged, with no edge to what changed, so a new updater left its old
edges in place too (docs/reports/PHASE4_PYTHON.md, section 4).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.python_layout import (
    PythonLayout,
    imports_any_of,
    layout_as_json,
    layout_from_json,
    moved_names,
    read_python_layout,
)
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _materialise,
    _snapshot,
)
from codebase_rag.tests.test_incremental_js_resolution_config import (
    _MODES,
    _ConfigChange,
    _sync_and_index_fresh,
    _updater,
    _write_after_cache,
)
from evals.cgr_graph import _StatefulIngestor


def _run(value: int) -> str:
    return f"def run():\n    return {value}\n"


def _main(module: str) -> str:
    return f"from {module} import run\n\n\ndef main():\n    return run()\n"


def _package_dir(folder: str) -> str:
    return f'[tool.setuptools.package-dir]\n"acme" = "lib/{folder}"\n'


def _notebook(source: str) -> str:
    """As a tool writes one without line ends, its cell in one string."""
    cell = {"cell_type": "code", "metadata": {}, "outputs": [], "source": source}
    return json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4})


_WORK = "newpkg.work"
_BY_PATH = {"src/newpkg/work.py": _run(1), "app/main.py": _main(_WORK)}
_DEEP = {"tools/deep/newpkg/work.py": _run(1), "app/main.py": _main(_WORK)}
_DEEP_PACKAGE = {**_DEEP, "tools/deep/newpkg/__init__.py": ""}
_REMAPPED = {
    "lib/one/work.py": _run(1),
    "lib/two/work.py": _run(2),
    "app/main.py": _main("acme.work"),
}
_TWO_ROOTS = {
    "a/src/pkg/__init__.py": "",
    "b/src/pkg/__init__.py": "",
    "app/main.py": _main("pkg.work"),
}
# `python/proj` holds the package the clone is named after.
_CLONE_NAMED = {
    "python/proj/__init__.py": "",
    "python/proj/work.py": _run(1),
    "app/main.py": _main("proj.work"),
}

# A folder below a source root answers for its name whatever it holds.
_BESIDE_DATA = {"src/tool.py": _run(1), "app/main.py": "import data\n"}
_BESIDE_LIB_DATA = {
    "pyproject.toml": '[tool.setuptools.package-dir]\n"" = "lib"\n',
    "lib/tool.py": _run(1),
    "app/main.py": "import data\n",
}

_CHANGES = {
    "package-below-src-appears": _ConfigChange(
        {"app/main.py": _main(_WORK)}, "src/newpkg/work.py", None, _run(1)
    ),
    "package-below-src-goes": _ConfigChange(
        {"app/main.py": _main(_WORK)}, "src/newpkg/work.py", _run(1), None
    ),
    "folder-becomes-a-package": _ConfigChange(
        _DEEP, "tools/deep/newpkg/__init__.py", None, ""
    ),
    "folder-becomes-a-package-by-a-stub": _ConfigChange(
        _DEEP, "tools/deep/newpkg/__init__.pyi", None, ""
    ),
    "folder-is-no-package-any-more": _ConfigChange(
        _DEEP, "tools/deep/newpkg/__init__.py", "", None
    ),
    "parent-becomes-a-package": _ConfigChange(
        _DEEP_PACKAGE, "tools/deep/__init__.py", None, ""
    ),
    "parent-is-no-package-any-more": _ConfigChange(
        _DEEP_PACKAGE, "tools/deep/__init__.py", "", None
    ),
    "imported-whole": _ConfigChange(
        {
            **_DEEP,
            "app/main.py": (
                "import newpkg.work\n\n\ndef main():\n    return newpkg.work.run()\n"
            ),
        },
        "tools/deep/newpkg/__init__.py",
        None,
        "",
    ),
    "imported-by-star": _ConfigChange(
        {
            **_DEEP,
            "app/main.py": (
                "from newpkg.work import *\n\n\ndef main():\n    return run()\n"
            ),
        },
        "tools/deep/newpkg/__init__.py",
        None,
        "",
    ),
    "imported-by-the-root-package": _ConfigChange(
        {"tools/deep/newpkg/work.py": _run(1), "__init__.py": _main(_WORK)},
        "tools/deep/newpkg/__init__.py",
        None,
        "",
    ),
    "package-dir-added": _ConfigChange(
        _REMAPPED, "pyproject.toml", None, _package_dir("one")
    ),
    "package-dir-edited": _ConfigChange(
        _REMAPPED, "pyproject.toml", _package_dir("one"), _package_dir("two")
    ),
    "package-dir-entry-goes": _ConfigChange(
        _REMAPPED, "pyproject.toml", _package_dir("one"), "[project]\nname = 'x'\n"
    ),
    "package-dir-goes": _ConfigChange(
        _REMAPPED, "pyproject.toml", _package_dir("one"), None
    ),
    "root-becomes-a-package": _ConfigChange(
        {"work.py": _run(1), "app/main.py": _main("work")}, "__init__.py", None, ""
    ),
    "root-is-no-package-any-more": _ConfigChange(
        {"work.py": _run(1), "app/main.py": _main("work")}, "__init__.py", "", None
    ),
    "folder-named-as-the-project-appears": _ConfigChange(
        {"work.py": _run(1), "app/main.py": _main("proj.work")},
        "proj/work.py",
        None,
        _run(2),
    ),
    "folder-named-as-the-project-goes": _ConfigChange(
        {"work.py": _run(1), "app/main.py": _main("proj.work")},
        "proj/work.py",
        _run(2),
        None,
    ),
    "root-folder-takes-over-from-src": _ConfigChange(
        _BY_PATH, "newpkg/work.py", None, _run(2)
    ),
    "root-folder-gives-back-to-src": _ConfigChange(
        _BY_PATH, "newpkg/work.py", _run(2), None
    ),
    # `newpkg` names the root's folder whatever that holds.
    "root-folder-of-data-takes-over": _ConfigChange(
        _BY_PATH, "newpkg/data.json", None, "{}"
    ),
    # The import led to a module the folder lacks, so it left no edge.
    "root-folder-of-data-goes": _ConfigChange(_BY_PATH, "newpkg/data.json", "{}", None),
    "root-folder-of-data-goes-beside-a-notebook": _ConfigChange(
        {
            "src/newpkg/work.py": _run(1),
            "app/main.ipynb": _notebook(f"import os\n{_main(_WORK)}"),
        },
        "newpkg/data.json",
        "{}",
        None,
    ),
    "one-of-two-roots-gains-the-module": _ConfigChange(
        _TWO_ROOTS, "b/src/pkg/work.py", None, _run(1)
    ),
    "one-of-two-roots-loses-the-module": _ConfigChange(
        _TWO_ROOTS, "a/src/pkg/work.py", _run(1), None
    ),
    "the-first-of-two-roots-gains-the-module": _ConfigChange(
        {**_TWO_ROOTS, "b/src/pkg/work.py": _run(1)},
        "a/src/pkg/work.py",
        None,
        _run(2),
    ),
    "clone-named-package-appears": _ConfigChange(
        {
            "work.py": _run(1),
            "python/proj/work.py": _run(2),
            "app/main.py": _main("proj.work"),
        },
        "python/proj/__init__.py",
        None,
        "",
    ),
    "root-gains-what-the-clone-named-package-has": _ConfigChange(
        _CLONE_NAMED, "work.py", None, _run(2)
    ),
    "root-loses-what-the-clone-named-package-has": _ConfigChange(
        _CLONE_NAMED, "work.py", _run(2), None
    ),
    "folder-without-python-below-src-appears": _ConfigChange(
        _BESIDE_DATA, "src/data/info.json", None, "{}"
    ),
    "folder-without-python-below-src-goes": _ConfigChange(
        _BESIDE_DATA, "src/data/info.json", "{}", None
    ),
    "folder-without-python-below-package-dir-appears": _ConfigChange(
        _BESIDE_LIB_DATA, "lib/data/info.json", None, "{}"
    ),
    "folder-without-python-below-package-dir-goes": _ConfigChange(
        _BESIDE_LIB_DATA, "lib/data/info.json", "{}", None
    ),
}


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize("change", list(_CHANGES.values()), ids=list(_CHANGES))
def test_a_sync_after_a_layout_change_matches_a_fresh_index(
    temp_repo: Path, change: _ConfigChange, updater_kind: str, mode: str
) -> None:
    before, synced, fresh = _sync_and_index_fresh(temp_repo, change, updater_kind, mode)
    # Each change must move an edge, or the comparison holds trivially.
    assert before != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


def _indexed(root: Path, files: dict[str, str]) -> GraphUpdater:
    _materialise(root, files)
    updater = _updater(_StatefulIngestor(), root)
    updater.run(force=True)
    return updater


def _state_of(updater: GraphUpdater) -> Path:
    return gu._python_layout_file(updater.state_dir, updater.project_name)


_BESIDE = {
    "app/other.py": "import json\n\n\ndef other():\n    return json.dumps(1)\n",
    "app/near.py": "from newpkgs.work import run\n",
}


def test_only_the_files_that_import_the_moved_name_are_read_again(
    temp_repo: Path,
) -> None:
    root = temp_repo / "proj"
    updater = _indexed(root, {**_DEEP, **_BESIDE})
    _write_after_cache(root, "tools/deep/newpkg/__init__.py", "")
    report = updater.reingest(["tools/deep/newpkg/__init__.py"])
    assert "app/main.py" in report.affected
    assert not {"app/other.py", "app/near.py"}.intersection(report.affected)


def test_a_change_that_moves_no_name_reads_nothing_again(temp_repo: Path) -> None:
    root = temp_repo / "proj"
    pyproject = "[project]\nname = 'x'\nversion = '1'\n"
    updater = _indexed(root, {**_BY_PATH, "pyproject.toml": pyproject})
    _write_after_cache(root, "pyproject.toml", pyproject.replace("'1'", "'2'"))
    assert updater.reingest(["pyproject.toml"]).affected == ()


@pytest.mark.parametrize("kept", [None, "", "[]", '{"package": false}', "{"])
def test_without_the_last_layout_every_python_file_is_read_again(
    temp_repo: Path, kept: str | None
) -> None:
    # A state directory of an older cgr, or one somebody emptied.
    root = temp_repo / "proj"
    updater = _indexed(root, {**_DEEP, **_BESIDE})
    state = _state_of(updater)
    assert layout_from_json(json.loads(state.read_text(encoding=cs.ENCODING_UTF8)))
    if kept is None:
        state.unlink()
    else:
        state.write_text(kept, encoding=cs.ENCODING_UTF8)
    _write_after_cache(root, "tools/deep/newpkg/__init__.py", "")
    fresh = _updater(_store_of(updater), root)
    report = fresh.reingest(["tools/deep/newpkg/__init__.py"])
    assert {"app/main.py", "app/other.py", "app/near.py"} <= set(report.affected)
    # And the layout is known from here on.
    assert layout_from_json(json.loads(state.read_text(encoding=cs.ENCODING_UTF8)))


def _store_of(updater: GraphUpdater) -> _StatefulIngestor:
    store = updater.ingestor
    assert isinstance(store, _StatefulIngestor)
    return store


def test_a_held_updater_keeps_the_layout_where_no_file_can(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refusing(state_path: Path, payload: str) -> None:
        raise PermissionError(state_path)

    root = temp_repo / "proj"
    updater = _indexed(root, {**_DEEP, **_BESIDE})
    replace = gu._replace_state_file
    monkeypatch.setattr(
        gu,
        "_replace_state_file",
        lambda path, payload: (refusing if path == _state_of(updater) else replace)(
            path, payload
        ),
    )
    updater.run(force=True)
    assert not _state_of(updater).exists()
    _write_after_cache(root, "tools/deep/newpkg/__init__.py", "")
    report = updater.reingest(["tools/deep/newpkg/__init__.py"])
    assert "app/main.py" in report.affected
    assert "app/other.py" not in report.affected


def test_a_run_that_fails_leaves_the_last_layout(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Kept early, the layout would tell the next run that the graph already
    # follows it, and the importers would keep their old edges for good.
    root = temp_repo / "proj"
    updater = _indexed(root, _DEEP)
    before = _state_of(updater).read_bytes()
    _write_after_cache(root, "tools/deep/newpkg/__init__.py", "")
    store = _store_of(updater)

    def refusing() -> None:
        raise ConnectionError("store refused")

    with monkeypatch.context() as patch:
        patch.setattr(store, "flush_all", refusing)
        again = _updater(store, root)
        with pytest.raises(ConnectionError, match="store refused"):
            again.run(force=False)
    assert _state_of(updater).read_bytes() == before

    _updater(store, root).run(force=False)
    clean = _updater(_StatefulIngestor(), root)
    clean.run(force=True)
    assert _snapshot(store) == _snapshot(_store_of(clean))


def test_the_layout_reads_what_the_root_and_the_source_roots_hold(
    tmp_path: Path,
) -> None:
    root = tmp_path / "proj"
    _materialise(
        root,
        {
            **_BY_PATH,
            "tools/deep/newpkg/__init__.py": "",
            "one.py": "",
            "two.pyi": "",
            "notes.md": "",
            "proj/work.py": "",
        },
    )
    layout = read_python_layout(root, "proj")
    assert layout.package is False
    assert layout.named is True
    assert layout.tops == {"src", "app", "tools", "one", "two", "proj"}
    assert set(layout.roots["newpkg"]) == {
        ("newpkg", "src.newpkg"),
        ("newpkg", "tools.deep.newpkg"),
    }
    assert layout_from_json(json.loads(json.dumps(layout_as_json(layout)))) == layout


def test_a_root_that_cannot_be_listed_has_no_names(tmp_path: Path) -> None:
    assert read_python_layout(tmp_path / "gone", "proj").tops == frozenset()


def _layout(
    tops: Iterable[str] = (),
    roots: dict[str, tuple[tuple[str, str], ...]] | None = None,
    package: bool = False,
    named: bool = False,
) -> PythonLayout:
    return PythonLayout(package, named, frozenset(tops), roots or {})


_ACME = {"acme": (("acme", "src.acme"),)}
_ACME_TWICE = {"acme": (("acme", "a.acme"), ("acme", "b.acme"))}


@pytest.mark.parametrize(
    ("old", "new", "keys", "moved"),
    [
        (_layout(), _layout(), ["pkg/x.py"], set()),
        (_layout({"a"}), _layout({"b"}), [], {"a", "b"}),
        (_layout(roots=_ACME), _layout(), [], {"acme"}),
        # Only the part the new root answers for.
        (
            _layout(roots=_ACME),
            _layout(roots={"acme": (*_ACME["acme"], ("acme.ui", "ui"))}),
            [],
            {"acme.ui"},
        ),
        (
            _layout(roots=_ACME_TWICE),
            _layout(roots={"acme": _ACME_TWICE["acme"][::-1]}),
            [],
            {"acme"},
        ),
        # One root answers for its names whatever it holds; two do by it.
        (_layout(roots=_ACME), _layout(roots=_ACME), ["src/acme/x.py"], set()),
        (
            _layout(roots=_ACME_TWICE),
            _layout(roots=_ACME_TWICE),
            ["b/acme/x.py", "b/acme/ui/__init__.py", "c/y.py"],
            {"acme.x", "acme.ui"},
        ),
        (
            _layout({"x"}, {"proj": (("proj", "src.proj"),)}),
            _layout(set(), {"proj": (("proj", "src.proj"),)}),
            ["src/proj/y.py"],
            {"x", "proj.x", "proj.y"},
        ),
        (None, _layout(), [], None),
        (_layout(), _layout(package=True), [], None),
        (_layout(), _layout(named=True), [], None),
        (_layout(), _layout(roots={"proj": (("proj", "src.proj"),)}), [], {"proj"}),
    ],
)
def test_the_names_a_new_layout_moves(
    old: PythonLayout | None,
    new: PythonLayout,
    keys: list[str],
    moved: set[str] | None,
) -> None:
    assert moved_names(old, new, keys, "proj") == moved


@pytest.mark.parametrize(
    "text",
    [
        "import acme.ui",
        "import acme.ui.button as b",
        "import os, acme.ui",
        "import os, \\\n    acme.ui",
        "try: import acme.ui\nexcept ImportError: pass",
        "from acme.ui import button",
        "from acme.ui.button import (\n    Button,\n)",
        "from acme import ui",
        "from acme \\\n    import (ui)",
        "from acme.ui import*",
        "x = 1; import acme.ui; y = 2",
    ],
)
def test_text_that_imports_the_name(text: str) -> None:
    assert imports_any_of(text, frozenset({"json", "acme.ui"}))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "import acme",
        "import acme.uikit",
        "import os, acme.other",
        "from acme.other import ui",
        "from .acme.ui import x",
        "from . import acme",
        "from os import (acme, ui)",
        "import os  # not acme.ui, json",
        "import os; json, acme.ui",
        "acme.ui.run()",
    ],
)
def test_text_that_imports_something_else(text: str) -> None:
    assert not imports_any_of(text, frozenset({"json", "acme.ui"}))
