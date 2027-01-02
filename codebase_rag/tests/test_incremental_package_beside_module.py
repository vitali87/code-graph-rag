"""A module beside a package of its name, added or deleted by a sync, hands the
module's name over as a clean index does.

`acme.py` and `acme/__init__.py` both name `proj.acme`, and so do `net.rs` and
`net/mod.rs`. A clean index gives the name to the first in walk order and the
other its suffixed one. A sync that added or deleted the package's file moved
the module's name (issue #2445), but not the other way round: with `acme.py`
deleted, the package kept `proj.acme.py`, and with `acme.py` added, `proj.acme`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.tests.test_graph_updater_incremental_rename import (
    InMemoryGraph,
    _make_updater,
)

_PACKAGE = {
    "acme/__init__.py": "def run():\n    return 1\n",
    "use.py": "from acme import run\n\n\ndef main():\n    return run()\n",
}
_MODULE = {"acme.py": "def run():\n    return 2\n"}
_STUB = {"acme.pyi": "def run() -> int: ...\n"}
_RUST = {
    "src/main.rs": "mod net;\nfn main() { net::dial(); }\n",
    "src/net/mod.rs": "pub fn dial() {}\n",
}
_RUST_MODULE = {"src/net.rs": "pub fn dial() {}\npub fn hang_up() {}\n"}
_CASES = {
    "module": (_PACKAGE, _MODULE),
    "no importer": ({"acme/__init__.py": _PACKAGE["acme/__init__.py"]}, _MODULE),
    "stub": (_PACKAGE, _STUB),
    "nested module": (
        {f"lib/{path}": text for path, text in _PACKAGE.items()},
        {f"lib/{path}": text for path, text in _MODULE.items()},
    ),
    "rust": (_RUST, _RUST_MODULE),
}


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _assert_clean(
    graph: InMemoryGraph, clean_root: Path, files: dict[str, str]
) -> None:
    """`graph` is what a clean index of `files` writes."""
    _write(clean_root, files)
    clean = InMemoryGraph()
    _make_updater(clean_root, clean).run(force=True)
    (clean_nodes, clean_rels), (nodes, rels) = clean.snapshot(), graph.snapshot()
    assert nodes == clean_nodes, {
        "extra": sorted(map(str, nodes - clean_nodes)),
        "missing": sorted(map(str, clean_nodes - nodes)),
    }
    assert rels == clean_rels, {
        "extra": sorted(map(str, rels - clean_rels)),
        "missing": sorted(map(str, clean_rels - rels)),
    }


@pytest.mark.parametrize("how", ["new updater", "held updater", "reingest"])
@pytest.mark.parametrize("case", _CASES)
class TestTheNameMovesAsInACleanIndex:
    def test_when_the_module_is_deleted(
        self, tmp_path: Path, case: str, how: str
    ) -> None:
        package, module = _CASES[case]
        root, graph = tmp_path / "sync" / "proj", InMemoryGraph()
        _write(root, {**package, **module})
        updater = _make_updater(root, graph)
        updater.run(force=True)
        gone = [root / name for name in module]
        for path in gone:
            path.unlink()

        if how == "reingest":
            updater.reingest([], deleted=gone)
        else:
            synced = updater if how == "held updater" else _make_updater(root, graph)
            synced.run(force=False)

        _assert_clean(graph, tmp_path / "clean" / "proj", package)

    def test_when_the_module_is_added(
        self, tmp_path: Path, case: str, how: str
    ) -> None:
        package, module = _CASES[case]
        root, graph = tmp_path / "sync" / "proj", InMemoryGraph()
        _write(root, package)
        updater = _make_updater(root, graph)
        updater.run(force=True)
        _write(root, module)

        if how == "reingest":
            updater.reingest([root / name for name in module])
        else:
            synced = updater if how == "held updater" else _make_updater(root, graph)
            synced.run(force=False)

        _assert_clean(graph, tmp_path / "clean" / "proj", {**package, **module})


@pytest.mark.parametrize("how", ["new updater", "reingest"])
def test_a_package_behind_a_link_is_no_neighbour(tmp_path: Path, how: str) -> None:
    """The walk follows no link, so neither may the search for the files whose
    name a new module moves."""
    root, graph = tmp_path / "sync" / "proj", InMemoryGraph()
    files = {"lib/__init__.py": _PACKAGE["acme/__init__.py"], "other.py": "x = 1\n"}
    _write(root, files)
    try:
        (root / "acme").symlink_to("lib", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need privileges on this host")
    updater = _make_updater(root, graph)
    updater.run(force=True)
    _write(root, _MODULE)

    if how == "reingest":
        updater.reingest([root / "acme.py"])
    else:
        _make_updater(root, graph).run(force=False)

    _assert_clean(graph, tmp_path / "clean" / "proj", {**files, **_MODULE})
