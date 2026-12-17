"""Issue #2445: `.pyi` stubs and PEP 263 source encodings.

Two gaps in how Python source reaches the grammar:

* A `.pyi` stub got a File node and nothing else. For a compiled extension
  (`fastmath/_core.pyi` describing a `.so`) the stub is the only source of its
  definitions, so `from ._core import add` in `fastmath/__init__.py` resolved
  to nothing and every `fastmath.add` call stayed unresolved.
* A PEP 263 declaration (`# -*- coding: latin-1 -*-`) was ignored and the
  bytes were read as UTF-8, so `def café():` was indexed as `caf`.

What each group pins:

* The stub tests are the regression for the first gap. A stub with no
  implementation beside it IS the module, under the qualified name the `.py`
  would have had.
* The sibling tests are the negative side: a stub beside its `.py` (or its
  package directory) must not become a second Module, in either walk order,
  and must not add stub-only definitions to the implementation.
* The encoding tests are the regression for the second gap, including the
  call pass and the snippet reader, which slice the same source by position.
* The encoding negatives hold PEP 263's own limits: an undeclared UTF-8 file
  is untouched, an unknown or non-text codec degrades to the old reading with
  a warning instead of failing the run, a declaration on line 3 or after a
  code line is not a declaration, and only Python sources are transcoded.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_node_names,
    get_nodes,
    get_relationships,
)
from codebase_rag.types_defs import PropertyDict, ResultRow
from codebase_rag.utils.source_encoding import grammar_bytes
from codebase_rag.utils.source_extraction import extract_source_lines
from evals.cgr_graph import _StatefulIngestor

_LATIN1_LEGACY = (
    b"# -*- coding: latin-1 -*-\n"
    b"def caf\xe9():\n"
    b"    return 1\n"
    b"\n"
    b"def order():\n"
    b"    return caf\xe9()\n"
)

_STUB_CORE = (
    b"def add(a: int, b: int) -> int: ...\n"
    b"def mul(a: int, b: int) -> int: ...\n"
    b"class Vector:\n"
    b"    def norm(self) -> float: ...\n"
)


@pytest.fixture
def project(temp_repo: Path) -> Path:
    root = temp_repo / "proj"
    root.mkdir()
    return root


@pytest.fixture
def warnings_logged() -> Iterator[list[str]]:
    captured: list[str] = []
    sink = logger.add(
        lambda m: captured.append(m.record["message"]),
        level="WARNING",
        format="{message}",
    )
    yield captured
    logger.remove(sink)


def _write(root: Path, files: dict[str, bytes]) -> None:
    for rel, payload in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def _index(root: Path, ingestor: MagicMock, files: dict[str, bytes]) -> None:
    _write(root, files)
    create_and_run_updater(root, ingestor)


def _definitions(ingestor: MagicMock) -> set[str]:
    return (
        get_node_names(ingestor, cs.NodeLabel.FUNCTION.value)
        | get_node_names(ingestor, cs.NodeLabel.METHOD.value)
        | get_node_names(ingestor, cs.NodeLabel.CLASS.value)
    )


def _module_paths(ingestor: MagicMock) -> dict[str, set[str]]:
    """{module qn: every path any write recorded for it}."""
    found: dict[str, set[str]] = {}
    for call in get_nodes(ingestor, cs.NodeLabel.MODULE.value):
        props = call[0][1]
        path = props.get(cs.KEY_PATH)
        entry = found.setdefault(props[cs.KEY_QUALIFIED_NAME], set())
        if isinstance(path, str):
            entry.add(path)
    return found


def _file_paths(ingestor: MagicMock) -> set[str]:
    return {
        call[0][1][cs.KEY_PATH] for call in get_nodes(ingestor, cs.NodeLabel.FILE.value)
    }


def _edges(ingestor: MagicMock, rel: cs.RelationshipType) -> set[tuple[str, str]]:
    return {
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(ingestor, rel.value)
    }


def _function_props(ingestor: MagicMock, qn: str) -> PropertyDict:
    for call in get_nodes(ingestor, cs.NodeLabel.FUNCTION.value):
        if call[0][1][cs.KEY_QUALIFIED_NAME] == qn:
            return call[0][1]
    raise AssertionError(f"no Function node {qn}")


# --- `.pyi` stubs --------------------------------------------------------


def _fastmath(extra: dict[str, bytes] | None = None) -> dict[str, bytes]:
    files = {
        "fastmath/_core.pyi": _STUB_CORE,
        "fastmath/__init__.py": b"from ._core import add, mul\n",
        "main.py": (b"import fastmath\n\ndef run():\n    return fastmath.add(1, 2)\n"),
    }
    files.update(extra or {})
    return files


def _subproj(base: Path, name: str) -> Path:
    root = base / name / "proj"
    root.mkdir(parents=True)
    return root


def test_stub_without_implementation_defines_imports_calls_and_init_stub(
    tmp_path: Path,
) -> None:
    root = _subproj(tmp_path, "fastmath")
    ing = MagicMock()
    _index(
        root,
        ing,
        _fastmath({"typed/__init__.pyi": b"def f() -> int: ...\n"}),
    )
    definitions = _definitions(ing)
    assert {
        "proj.fastmath._core.add",
        "proj.fastmath._core.mul",
        "proj.fastmath._core.Vector",
        "proj.fastmath._core.Vector.norm",
        "proj.typed.f",
    } <= definitions
    modules = _module_paths(ing)
    assert modules.get("proj.fastmath._core") == {"fastmath/_core.pyi"}
    assert not any("__init__" in qn for qn in modules)
    assert ("proj.fastmath", "proj.fastmath._core") in _edges(
        ing, cs.RelationshipType.IMPORTS
    )
    assert ("proj.main.run", "proj.fastmath._core.add") in _edges(
        ing, cs.RelationshipType.CALLS
    )


def test_stub_beside_implementation_or_package_yields_unless_excluded(
    tmp_path: Path,
) -> None:
    # Sibling .py, __init__.py, and package dir all take ownership over .pyi.
    root = _subproj(tmp_path, "siblings")
    ing = MagicMock()
    _index(
        root,
        ing,
        {
            "pkg/__init__.py": b"def real_pkg():\n    return 1\n",
            "pkg/__init__.pyi": b"def real_pkg() -> int: ...\ndef ghost_pkg() -> int: ...\n",
            "pkg/x.py": b"def add(a, b):\n    return a + b\n",
            "pkg/x.pyi": (
                b"def add(a: int, b: int) -> int: ...\n"
                b"def only_in_stub() -> None: ...\n"
            ),
            "dirpkg/__init__.py": b"def real_dir():\n    return 1\n",
            "dirpkg.pyi": b"def ghost_dir() -> int: ...\n",
        },
    )
    modules = _module_paths(ing)
    assert modules["proj.pkg.x"] == {"pkg/x.py"}
    assert modules["proj.pkg"] == {"pkg/__init__.py"}
    assert modules["proj.dirpkg"] == {"dirpkg/__init__.py"}
    definitions = _definitions(ing)
    assert "proj.pkg.x.add" in definitions
    assert not {
        qn
        for qn in definitions
        if any(g in qn for g in ("only_in_stub", "ghost_pkg", "ghost_dir", ".pyi"))
    }
    assert "pkg/x.pyi" in _file_paths(ing)

    # Excluded implementation leaves the stub as the module.
    excl_root = _subproj(tmp_path, "excluded")
    excl_ing = MagicMock()
    _write(
        excl_root,
        {
            "pkg/__init__.py": b"",
            "pkg/x.py": b"def add(a, b):\n    return a + b\n",
            "pkg/x.pyi": b"def add(a: int, b: int) -> int: ...\n",
        },
    )
    create_and_run_updater(excl_root, excl_ing, exclude_paths=frozenset({"pkg/x.py"}))
    assert _module_paths(excl_ing)["proj.pkg.x"] == {"pkg/x.pyi"}
    assert "proj.pkg.x.add" in _definitions(excl_ing)


# --- PEP 263 source encodings ---------------------------------------------


def test_latin1_declaration_preserves_names_calls_spans_and_stubs(
    tmp_path: Path, warnings_logged: list[str]
) -> None:
    root = _subproj(tmp_path, "latin1")
    ing = MagicMock()
    _index(
        root,
        ing,
        {
            "legacy.py": _LATIN1_LEGACY,
            "ext.pyi": b"# -*- coding: latin-1 -*-\ndef caf\xe9() -> int: ...\n",
            "l2.py": b"#!/usr/bin/env python\n# -*- coding: latin-1 -*-\ndef caf\xe9():\n    pass\n",
            "vim.py": b"# vim: set fileencoding=iso-8859-1 :\ndef caf\xe9():\n    pass\n",
            "eq.py": b"# coding=cp1252\ndef caf\xe9():\n    pass\n",
        },
    )
    definitions = _definitions(ing)
    for expected in (
        "proj.legacy.café",
        "proj.ext.café",
        "proj.l2.café",
        "proj.vim.café",
        "proj.eq.café",
    ):
        assert expected in definitions, expected
    assert "proj.legacy.caf" not in definitions
    assert not [w for w in warnings_logged if "legacy.py" in w]
    assert ("proj.legacy.order", "proj.legacy.café") in _edges(
        ing, cs.RelationshipType.CALLS
    )
    props = _function_props(ing, "proj.legacy.café")
    assert (props[cs.KEY_START_LINE], props[cs.KEY_END_LINE]) == (2, 3)
    assert extract_source_lines(root / "legacy.py", 2, 3) == "def café():\n    return 1"


def test_utf8_and_bom_precedence(tmp_path: Path, warnings_logged: list[str]) -> None:
    root = _subproj(tmp_path, "utf8bom")
    ing = MagicMock()
    _index(
        root,
        ing,
        {
            "modern.py": "def café():\n    return 1\n".encode(),
            "bom.py": b"\xef\xbb\xbf" + "def café():\n    return 1\n".encode(),
            "conflict.py": (
                b"\xef\xbb\xbf# -*- coding: latin-1 -*-\n"
                + "def café():\n    return 1\n".encode()
            ),
        },
    )
    definitions = _definitions(ing)
    assert {"proj.modern.café", "proj.bom.café", "proj.conflict.café"} <= definitions
    assert not [w for w in warnings_logged if "modern.py" in w]
    assert extract_source_lines(root / "bom.py", 1, 2) == "def café():\n    return 1"
    assert [w for w in warnings_logged if "conflict.py" in w and "latin-1" in w]


def test_unusable_ignored_and_non_python_declarations(
    tmp_path: Path, warnings_logged: list[str]
) -> None:
    files: dict[str, bytes] = {}
    codecs = (b"no-such-codec", b"base64", b"utf-16", b"ascii")
    for idx, codec in enumerate(codecs):
        files[f"bad_{idx}.py"] = (
            b"# -*- coding: "
            + codec
            + b" -*-\ndef caf\xe9():\n    return 1\ndef plain():\n    return 2\n"
        )
    ignored_headers = (
        b"#!/usr/bin/env python\n#\n# -*- coding: latin-1 -*-\n",
        b"import os\n# -*- coding: latin-1 -*-\n",
        b'x = "# coding: latin-1"\n',
    )
    for idx, header in enumerate(ignored_headers):
        files[f"ign_{idx}.py"] = header + b"def caf\xe9():\n    pass\n"
    files["legacy.php"] = (
        b"# -*- coding: latin-1 -*-\n<?php\nfunction caf\xe9() { return 1; }\n"
    )

    root = _subproj(tmp_path, "neg")
    ing = MagicMock()
    _index(root, ing, files)
    definitions = _definitions(ing)
    for idx, codec in enumerate(codecs):
        assert f"proj.bad_{idx}.plain" in definitions
        assert f"proj.bad_{idx}.café" not in definitions
        assert [
            w for w in warnings_logged if f"bad_{idx}.py" in w and codec.decode() in w
        ], (codec, warnings_logged)
    for idx in range(len(ignored_headers)):
        assert f"proj.ign_{idx}.café" not in definitions
    assert not {qn for qn in definitions if "café" in qn}


class TestTranscoderContract:
    """The helper's own guarantees, below the indexer."""

    def test_transcoder_passthrough_and_line_preservation(self) -> None:
        source = "def café():\n    pass\n".encode()
        assert (
            grammar_bytes(source, cs.SupportedLanguage.PYTHON, Path("m.py")) is source
        )
        for language in (cs.SupportedLanguage.PHP, cs.SupportedLanguage.JS, None):
            assert grammar_bytes(_LATIN1_LEGACY, language, Path("m")) is _LATIN1_LEGACY
        out = grammar_bytes(_LATIN1_LEGACY, cs.SupportedLanguage.PYTHON, Path("m.py"))
        assert out.count(b"\n") == _LATIN1_LEGACY.count(b"\n")
        assert out.decode(cs.ENCODING_UTF8).splitlines()[1] == "def café():"


class TestStubDefinitionsInDeadCode:
    """A stub's definitions are declarations of code that lives elsewhere."""

    @staticmethod
    def _dead(path: str) -> set[str]:
        row: ResultRow = {
            "label": cs.NodeLabel.FUNCTION.value,
            "qualified_name": "proj.fastmath._core.mul",
            "name": "mul",
            "path": path,
            "start_line": 1,
            "end_line": 1,
            "decorators": [],
            "is_exported": False,
            "overrides_external": False,
        }

        class _Store:
            def fetch_all(
                self, query: str, params: dict[str, str] | None = None
            ) -> list[ResultRow]:
                return [row] if query == cq.CYPHER_DEAD_CODE_NODES else []

        found = collect_dead_code(
            _Store(),
            "proj",
            default_dead_code_config(include_tests=True, include_classes=False),
        )
        return {r["qualified_name"] for r in found}

    def test_stub_function_is_excluded_from_dead_code_while_source_is_not(self) -> None:
        assert "proj.fastmath._core.mul" not in self._dead("fastmath/_core.pyi")
        assert "proj.fastmath._core.mul" in self._dead("fastmath/_core.py")


class TestStubOwnershipAcrossIncrementalRuns:
    """Adding or deleting `.py` hands module ownership back and forth with `.pyi`."""

    _STUB = b"def add(a: int, b: int) -> int: ...\ndef only_in_stub() -> None: ...\n"
    _IMPL = b"def add(a, b):\n    return a + b\n"

    @staticmethod
    def _updater(store: _StatefulIngestor, root: Path) -> GraphUpdater:
        parsers, queries = load_parsers()
        return GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )

    def _sync(
        self, store: _StatefulIngestor, root: Path, changed: str, scoped: bool
    ) -> None:
        if scoped:
            self._updater(store, root).reingest([changed])
        else:
            self._updater(store, root).run(force=False)

    @staticmethod
    def _state(store: _StatefulIngestor) -> tuple[dict[str, str], set[str]]:
        modules = {
            str(uid): str(props.get(cs.KEY_PATH))
            for (label, uid), props in store.nodes.items()
            if label == cs.NodeLabel.MODULE.value
        }
        functions = {
            str(uid)
            for (label, uid) in store.nodes
            if label == cs.NodeLabel.FUNCTION.value
        }
        return modules, functions

    def test_incremental_add_and_delete_transfers_stub_ownership(
        self, tmp_path: Path
    ) -> None:
        for impl in ("x.py", "x/__init__.py"):
            for scoped in (False, True):
                root = _subproj(tmp_path, f"inc_{impl.replace('/', '_')}_{scoped}")
                store = _StatefulIngestor()
                (root / "x.pyi").write_bytes(self._STUB)
                self._updater(store, root).run(force=True)
                modules, functions = self._state(store)
                assert modules["proj.x"] == "x.pyi"
                assert "proj.x.only_in_stub" in functions

                # Adding the implementation takes the module from the stub.
                _write(root, {impl: self._IMPL})
                self._sync(store, root, impl, scoped)
                modules, functions = self._state(store)
                assert {
                    qn: p for qn, p in modules.items() if qn.startswith("proj.x")
                } == {"proj.x": impl}
                assert "proj.x.add" in functions
                assert "proj.x.only_in_stub" not in functions

                # Deleting the implementation hands the module back to the stub.
                (root / impl).unlink()
                self._sync(store, root, impl, scoped)
                modules, functions = self._state(store)
                assert modules["proj.x"] == "x.pyi"
                assert {"proj.x.add", "proj.x.only_in_stub"} <= functions
