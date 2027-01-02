"""A run whose Python files the Rust engine reads (docs/reports/PHASE4_PYTHON.md,
step 4d): the engine reads them ahead of pass 2, pass 2 registers each at its
place in the walk from that read and parses none, and stage 6 fills the run's
tables from the fold and writes the engine's rows.

Each case indexes one repository on Python and on Rust and holds the file
plans, the project indexes and the stored graphs to each other line by line, on
a fresh index, on syncs after an edit, and where a file changes, cannot be read
or stops the run between the two reads.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Concatenate, NamedTuple

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import engine_frame, index_engine, python_engine
from codebase_rag import logs as ls
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.notebook import is_notebook_path
from codebase_rag.python_hand_back import forget_modules_of_no_file
from codebase_rag.tests.engine_modes import SCRATCH_RUN_KEY, not_compared
from codebase_rag.tests.python_engine_corpus import python_project
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_fresh,
    _assert_same,
)
from codebase_rag.types_defs import FunctionLocation, NodeType, PythonSlotFile
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
PYTHON = L.PYTHON
_PROJECT = "demo"
_SELECTION = f"{PYTHON}=rust"
type _Files = Mapping[str, str | bytes | None]


@pytest.fixture
def warnings() -> Generator[list[str]]:
    """The warnings the updaters log, but those of the scratch runs
    `--engine-mode both` makes beside them."""
    logged: list[str] = []
    sink = logger.add(
        lambda message: logged.append(message.record["message"]),
        level="WARNING",
        filter=lambda record: SCRATCH_RUN_KEY not in record["extra"],
    )
    yield logged
    logger.remove(sink)


def _notebook(*cells: str, language: str = "python") -> str:
    return json.dumps(
        {
            "metadata": {"kernelspec": {"language": language}},
            "nbformat": 4,
            "cells": [
                {"cell_type": "code", "metadata": {}, "outputs": [], "source": cell}
                for cell in cells
            ],
        }
    )


_BASE = (
    '"""The base."""\nimport abc\nfrom functools import cached_property\n'
    "LIMIT: int = 3\n"
    "class Base(abc.ABC):\n"
    "    size: int = 0\n"
    "    @abc.abstractmethod\n    def run(self) -> 'Base': ...\n"
    "    @property\n    def name(self): return self.helper()\n"
    "    @name.setter\n    def name(self, value): self._name = value\n"
    "    @cached_property\n    def big(self): return LIMIT\n"
    "    def helper(self): return LIMIT\n"
)
_CHILD = (
    "from . import Base\nfrom .base import LIMIT as most\n"
    "from fastapi import FastAPI\napp = FastAPI()\n"
    "class Child(Base):\n"
    "    def run(self) -> Base:\n"
    "        def inner(): return most\n"
    "        return self.helper() or inner()\n"
    "@app.get('/things/{name}')\ndef things(name: str) -> Child:\n"
    "    return Child().run()\n"
    "def apply(fn): return fn()\n"
    "def go(): return apply(things)\n"
)
# Every kind of file the engine reads as Python, beside files of another
# language whose names meet theirs.
_REPO: _Files = {
    "pkg/__init__.py": "from .base import *\nfrom .base import Base\n__all__ = ['Base']\n",
    "pkg/base.py": _BASE,
    "pkg/child.py": _CHILD,
    "pkg/child.pyi": "class Child: ...\ndef go() -> int: ...\n",
    "pkg/notes.ipynb": _notebook(
        "from .child import Child\n", "%time\ndef cell(): return Child().run()\n"
    ),
    "pkg/other.ipynb": _notebook("f <- function() 1\n", language="R"),
    "pkg/base.ts": "export class Base { run() {} }\nexport function helper() {}\n",
    "pkg.ts": "import { Base } from './pkg/base';\nexport class base extends Base {}\n",
    "tool": "#!/usr/bin/env python3\nfrom pkg.child import go\ndef main(): go()\nmain()\n",
    "star.py": "from pkg import *\nclass Far(Base):\n    def run(self): return self\n",
    "twice.py": "if x:\n    def f(): pass\nelse:\n    def f(): pass\nf = lambda: 1\n",
    "tests/conftest.py": (
        "import pytest\nfrom pkg.child import Child\n"
        "@pytest.fixture\ndef child(): return Child()\n"
    ),
    "tests/test_child.py": "def test_run(child): assert child.run()\n",
    "empty.py": "",
    "lone.py": "import missing\nmissing.call()\n",
}

_EDITS: dict[str, _Files] = {
    "a body": {"pkg/base.py": _BASE.replace("return LIMIT\n", "return LIMIT + 1\n")},
    "a method renamed": {"pkg/base.py": _BASE.replace("helper", "assist")},
    "a property made a method": {
        "pkg/base.py": _BASE.replace("    @cached_property\n", "")
    },
    "a base dropped": {"pkg/child.py": _CHILD.replace("Child(Base)", "Child")},
    "a re-export changed": {
        "pkg/__init__.py": "from .child import Child as Base\nfrom .base import LIMIT\n"
    },
    "a file added": {
        "pkg/more.py": "from .child import Child\nclass More(Child):\n    pass\n"
    },
    "a file deleted": {"pkg/base.py": None},
    "a module made a package": {
        "star.py": None,
        "star/__init__.py": "from pkg import *\nclass Far(Base): pass\n",
        "star/deep.py": "from . import Far\nclass Deep(Far): pass\n",
    },
    "a stub gone": {"pkg/child.pyi": None},
    "a file that takes the stub's name": {"lone.pyi": "def call(): ...\n"},
    "a notebook": {
        "pkg/notes.ipynb": _notebook("def other(): pass\n", "class Cell: pass\n")
    },
    "a notebook that turns to Python": {
        "pkg/other.ipynb": _notebook("def f(): pass\n")
    },
    "a notebook that turns from it": {
        "pkg/notes.ipynb": _notebook("f <- 1\n", language="R")
    },
    "another language's file": {
        "pkg/base.ts": "export class Base { stop() {} }\nexport class Added {}\n"
    },
    "another language takes a name": {
        "star.ts": "export class Far {}\nexport function f() {}\n"
    },
    "another language gives a name up": {"pkg.ts": None, "pkg/base.ts": None},
    "a fixture nearer its test": {
        "tests/sub/conftest.py": (
            "import pytest\n@pytest.fixture\ndef child(): return None\n"
        ),
        "tests/sub/test_near.py": "def test_near(child): assert child\n",
    },
    "the layout": {
        "pyproject.toml": '[project]\nname = "kit"\n[tool.setuptools.packages.find]\nwhere = ["src"]\n',
        "src/kit/__init__.py": "from .core import run\n",
        "src/kit/core.py": "def run(): pass\n",
        "lone.py": "from kit import run\nrun()\n",
    },
    "bytes that are no text": {
        "twice.py": b"# coding: no-such-codec\ndef f(): pass\n",
        "lone.py": b"def caf\xe9(): pass\n",
    },
}


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))


def _write(repo: Path, files: _Files) -> None:
    for rel, data in files.items():
        path = repo / rel
        if data is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())


def _repo(root: Path, files: _Files = _REPO) -> Path:
    _write(root, files)
    return root


def _is_scratch(updater: GraphUpdater, scratch: Path) -> bool:
    """Whether `updater` is the one the test runs, not one `--engine-mode
    both` runs beside it."""
    return updater.state_dir.is_relative_to(scratch)


class _Parsed:
    """The files pass 2 parses, by language."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self.files: set[tuple[Path, L]] = set()
        patch.setattr(
            DefinitionProcessor,
            "process_file",
            self._noted(DefinitionProcessor.process_file),
        )

    def _noted[**P, R](
        self, real: Callable[Concatenate[DefinitionProcessor, Path, L, P], R]
    ) -> Callable[Concatenate[DefinitionProcessor, Path, L, P], R]:
        def process_file(
            processor: DefinitionProcessor,
            path: Path,
            language: L,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> R:
            self.files.add((path, language))
            return real(processor, path, language, *args, **kwargs)

        return process_file

    def of(self, language: L) -> set[str]:
        return {path.name for path, held in self.files if held == language}


class TestTheGraphIsPythons:
    def test_on_a_fresh_index_of_which_pass_2_parses_no_python(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _repo(tmp_path / "repo")
        with monkeypatch.context() as patch, not_compared():
            parsed = _Parsed(patch)
            rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)
            assert parsed.of(PYTHON) == set()
            # The probe sees them where Python reads them.
            python = Synced(repo, tmp_path / "python", spec=PYTHON)
            assert parsed.of(PYTHON) >= {"base.py", "notes.ipynb", "tool"}

        _assert_engines_agree(python, rust, fresh=True)

    @pytest.mark.parametrize("held", [False, True], ids=["new_updater", "held"])
    @pytest.mark.parametrize("edit", _EDITS)
    def test_on_a_sync_and_a_re_ingest_after_an_edit(
        self, edit: str, held: bool, tmp_path: Path
    ) -> None:
        repo = _repo(tmp_path / "repo")
        files = _EDITS[edit]
        with ExitStack() as stack:
            held_open = stack if held else None
            python = Synced(repo, tmp_path / "python", held_open, spec=PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)

            _write(repo, files)
            for synced in (python, rust):
                synced.run()
            _assert_engines_agree(python, rust)

            # Back again, by the watcher's path, and a sync after it.
            _write(repo, {rel: _REPO.get(rel) for rel in files})
            there = [rel for rel in files if rel in _REPO]
            gone = [rel for rel in files if rel not in _REPO]
            for synced in (python, rust):
                synced.reingest(there, gone)
            _assert_engines_agree(python, rust)
            for synced in (python, rust):
                synced.run()
            _assert_engines_agree(python, rust)

    @pytest.mark.parametrize("held", [False, True], ids=["new_updater", "held"])
    def test_on_a_sync_whose_edit_takes_an_unchanged_files_name(
        self, held: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # `a/__init__.py` is `demo.a.py` beside `a.py`, whose class `py` takes
        # the name of its `go`: the sync has to know before it writes.
        files = {"a.py": "def f(): pass\n", "a/__init__.py": "def go(): pass\n"}
        taker = {"a.py": "class py:\n    def go(self): pass\n"}
        repo = _repo(tmp_path / "repo", files)
        with ExitStack() as stack, not_compared():
            held_open = stack if held else None
            python = Synced(repo, tmp_path / "python", held_open, spec=PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            _write(repo, taker)
            python.run()
            parsed = _Parsed(monkeypatch)
            rust.run()

            assert parsed.of(PYTHON) == set()
            _assert_engines_agree(python, rust)
            _assert_fresh(rust, tmp_path / "fresh")

    def test_on_a_forced_run_after_a_file_went(self, tmp_path: Path) -> None:
        # The graph holds no Python module when stage 6 asks it which are
        # gone: the engine's rows are written after.
        repo = _repo(tmp_path / "repo", {"a.py": "def f(): pass\n", "b.py": "x = 1\n"})
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            (repo / "a.py").unlink()
            for synced in (python, rust):
                synced.run(force=True)
            _assert_engines_agree(python, rust, fresh=True)
            assert rust.held is not None
            modules = rust.held.factory.definition_processor.module_qn_to_file_path
            assert set(modules) == {f"{_PROJECT}.b"}


def test_a_module_of_no_file_is_forgotten_and_no_other(tmp_path: Path) -> None:
    modules = {
        "p.here": tmp_path / "here.py",
        "p.gone": tmp_path / "gone.py",
        "p.stub": tmp_path / "stub.pyi",
        "p.note": tmp_path / "note.ipynb",
        "p.tool": tmp_path / "tool",
        "p.other": tmp_path / "other.ts",
    }

    forget_modules_of_no_file(modules, {tmp_path / "here.py"})

    assert set(modules) == {"p.here", "p.tool", "p.other"}


class TestTheTwoReads:
    """The engine reads a file the run re-parses from the bytes the run hashed,
    and every other from the disk."""

    def test_a_file_edited_during_the_run_is_written_as_the_run_read_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _repo(tmp_path / "repo")
        first = _repo(tmp_path / "first" / "repo")
        before = Synced(first, tmp_path / "before", spec=PYTHON)
        edit = _EDITS["a method renamed"]
        real = GraphUpdater._read_python_ahead

        def edited_first(
            updater: GraphUpdater,
            walked: list[tuple[Path, str]] | None,
            sources: Mapping[str, bytes],
        ) -> None:
            if _is_scratch(updater, tmp_path / "rust"):
                _write(repo, edit)
            real(updater, walked, sources)

        with monkeypatch.context() as racing:
            racing.setattr(GraphUpdater, "_read_python_ahead", edited_first)
            rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)
        root = str(tmp_path)
        assert [line.replace(f"{root}/first", root) for line in before.graph] == (
            rust.graph
        )

        rust.run()

        python = Synced(repo, tmp_path / "python", spec=PYTHON)
        _assert_same(python.graph, rust.graph, "graph")

    def test_a_file_the_run_leaves_alone_edited_during_it_is_the_next_runs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        warnings: list[str],
    ) -> None:
        # The sync re-parses `lone.py` alone, and the engine reads `base.py`
        # from the disk: other bytes than the sync judged it by.
        repo = _repo(tmp_path / "repo")
        python = Synced(repo, tmp_path / "python", spec=PYTHON)
        rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)
        _write(repo, {"lone.py": "def call(): pass\n"})
        real = GraphUpdater._read_python_ahead

        def edited_during(
            updater: GraphUpdater,
            walked: list[tuple[Path, str]] | None,
            sources: Mapping[str, bytes],
        ) -> None:
            if not _is_scratch(updater, tmp_path / "rust"):
                real(updater, walked, sources)
                return
            _write(repo, _EDITS["a method renamed"])
            try:
                real(updater, walked, sources)
            finally:
                _write(repo, {"pkg/base.py": _BASE})

        with monkeypatch.context() as racing:
            racing.setattr(GraphUpdater, "_read_python_ahead", edited_during)
            rust.run()
        apart = ls.ENGINE_READ_APART.format(count=1, family=cs.PYTHON_FAMILY_NAME)
        assert apart in warnings

        for synced in (python, rust):
            synced.run()

        _assert_same(python.graph, rust.graph, "graph")

    def test_a_file_the_engine_could_not_read_is_the_next_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The run hashed it, and the engine's read of it did not finish: the
        # run writes the others, and the next one reads it.
        repo = _repo(tmp_path / "repo")
        real = GraphUpdater._read_python_ahead

        def unread(
            updater: GraphUpdater,
            walked: list[tuple[Path, str]] | None,
            sources: Mapping[str, bytes],
        ) -> None:
            if walked is not None and _is_scratch(updater, tmp_path / "rust"):
                walked = [entry for entry in walked if entry[1] != "pkg/base.py"]
            real(updater, walked, sources)

        with monkeypatch.context() as failing:
            failing.setattr(GraphUpdater, "_read_python_ahead", unread)
            rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)
        assert not any("demo.pkg.base.py.Base.big" in line for line in rust.graph)
        assert any("demo.pkg.child.Child.run" in line for line in rust.graph)

        rust.run()

        python = Synced(repo, tmp_path / "python", spec=PYTHON)
        _assert_same(python.graph, rust.graph, "graph")


def _updater(repo: Path, state: Path, selection: str) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=state,
        index_engine=index_engine.parse_index_engine(selection),
    )


def _names(updater: GraphUpdater) -> set[str]:
    store = updater.ingestor
    assert isinstance(store, _StatefulIngestor)
    return {str(props.get(cs.KEY_QUALIFIED_NAME)) for props in store.nodes.values()}


class TestAStoppedRun:
    @pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
    def test_writes_the_engines_rows_on_its_way_out(
        self,
        error: type[BaseException],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Stopped between pass 2 and stage 6, which writes them, after the old
        # subtrees went.
        def stop(_self: GraphUpdater) -> None:
            raise error("stopped")

        monkeypatch.setattr(GraphUpdater, "_run_java_frontend", stop)
        updater = _updater(_repo(tmp_path / "repo"), tmp_path / "state", _SELECTION)

        with pytest.raises(error, match="stopped"):
            updater.run(force=True)

        assert _names(updater) >= {
            "demo.pkg.base.py.Base.big",
            "demo.pkg.child.Child.run",
            "demo.tool.script.main",
            "demo.pkg.notes.ipynb.cell",
        }
        assert updater._python_rows_files == []

    def test_in_pass_2_writes_those_of_the_files_it_reached(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = GraphUpdater._register_python_slot

        def stopped(
            updater: GraphUpdater, filepath: Path, key: str, file_bytes: bytes | None
        ) -> bool:
            if key == "b.py":
                raise KeyboardInterrupt
            return real(updater, filepath, key, file_bytes)

        monkeypatch.setattr(GraphUpdater, "_register_python_slot", stopped)
        files = {f"{name}.py": f"def of_{name}(): pass\n" for name in "abc"}
        repo = _repo(tmp_path / "repo", files)
        updater = _updater(repo, tmp_path / "state", _SELECTION)

        with pytest.raises(KeyboardInterrupt):
            updater.run(force=True)

        names = _names(updater)
        assert "demo.a.of_a" in names
        assert not names & {"demo.b.of_b", "demo.c.of_c"}

        monkeypatch.undo()
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))
        updater.run()

        assert _names(updater) >= {"demo.a.of_a", "demo.b.of_b", "demo.c.of_c"}


class _Places(NamedTuple):
    """What the run's tables hold once pass 2 is over."""

    registry: dict[str, tuple[str, L | None, list[str]]]
    simple_names: dict[str, set[str]]
    locations: dict[tuple[str, int, int], FunctionLocation]
    class_owners: dict[str, str]


def _places_after_pass_2(repo: Path, state: Path, selection: str) -> _Places:
    found: list[_Places] = []
    real = GraphUpdater._run_java_frontend

    def noted(updater: GraphUpdater) -> None:
        if _is_scratch(updater, state):
            registry = updater.function_registry
            dp = updater.factory.definition_processor
            found.append(
                _Places(
                    {
                        qn: (label, registry.language_of(qn), registry.variants(qn))
                        for qn, label in registry.items()
                    },
                    {
                        name: set(names)
                        for name, names in updater.simple_name_lookup.items()
                        if names
                    },
                    dict(dp.function_locations),
                    dict(dp.class_owner_module),
                )
            )
        real(updater)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(GraphUpdater, "_run_java_frontend", noted)
        _updater(repo, state, selection).run(force=True)
    return found[0]


class TestPass2sPlaces:
    """What a file's place in pass 2 registers from the engine's read, before
    stage 6 names the definitions again in the fold."""

    def test_hold_what_parsing_it_registers(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo")

        python = _places_after_pass_2(repo, tmp_path / "python", PYTHON)
        rust = _places_after_pass_2(repo, tmp_path / "rust", _SELECTION)

        assert rust == python
        assert "demo.pkg.child.Child.run" in python.registry

    def test_a_name_cut_short_is_warned_of_once(
        self,
        tmp_path: Path,
        warnings: list[str],
    ) -> None:
        # The grammar ends a name at a byte that is no letter (#1810).
        files = {"a.py": b"def calc\xffulate(): pass\nclass Bo\xffx: pass\n"}
        repo = _repo(tmp_path / "repo", files)
        logged: dict[str, Counter[str]] = {}
        for selection in (PYTHON, _SELECTION):
            warnings.clear()
            _updater(repo, tmp_path / selection, selection).run(force=True)
            logged[selection] = Counter(text for text in warnings if "a.py" in text)

        assert logged[_SELECTION] == logged[PYTHON]
        assert logged[PYTHON]


class TestTheEngineIsAsked:
    def test_an_extension_that_reads_none_ahead_leaves_the_run_to_python(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        warnings: list[str],
    ) -> None:
        repo = _repo(tmp_path / "repo")
        python = Synced(repo, tmp_path / "python", spec=PYTHON)
        monkeypatch.setattr(cs, "EG_RUST_PYTHON_READ_AHEAD", "python_read_ahead_absent")

        rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)

        assert ls.PYTHON_ENGINE_FOLD_MISSING in warnings
        assert rust.held is not None
        assert rust.held.python_engine_index is None
        _assert_same(python.graph, rust.graph, "graph")

    @pytest.mark.parametrize("first", [True, False], ids=["full", "sync"])
    def test_a_run_whose_fold_raises_stops_and_the_next_one_mends_the_graph(
        self, first: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _repo(tmp_path / "repo")
        updater = _updater(repo, tmp_path / "rust", _SELECTION)
        if not first:
            updater.run(force=True)
            _write(repo, _EDITS["a method renamed"])

        with monkeypatch.context() as patch:
            patch.setattr(python_engine, "python_index", _refused)
            with pytest.raises(ValueError, match="refused"):
                updater.run()
        updater.run()

        python = _updater(repo, tmp_path / "python", PYTHON)
        python.run(force=True)
        assert _names(updater) == _names(python)

    def test_a_notebook_claims_a_module_where_the_engine_finds_python(
        self, tmp_path: Path
    ) -> None:
        repo = _repo(tmp_path / "repo")
        updater = _updater(repo, tmp_path / "state", _SELECTION)
        updater.run(force=True)

        assert {
            path.name
            for path, _language in updater._parsed_files
            if is_notebook_path(path)
        } == {"notes.ipynb"}


class TestTheReadAhead:
    """`python_engine.python_read_ahead` on its own."""

    def test_reads_what_the_run_holds_from_it_and_the_rest_from_the_disk(
        self, tmp_path: Path
    ) -> None:
        repo = _repo(
            tmp_path,
            {
                "a.py": "def on_disk(): pass\n",
                "b.py": "def b(): pass\n",
                "r.ipynb": _notebook("f <- 1\n", language="R"),
            },
        )
        paths = ("a.py", "b.py", "r.ipynb", "gone.py")
        sources = {
            "a.py": b"class Held:\n    def m(self): pass\n",
            "r.ipynb": (repo / "r.ipynb").read_bytes(),
        }

        read, slots = _read_ahead(repo, paths, sources)
        index = python_engine.python_index(
            repo,
            python_project(repo, _PROJECT),
            _claims(*paths),
            None,
            None,
            [],
            read=read,
        )

        # The places of the run's own files alone, and none of a notebook that
        # holds no Python.
        assert {
            path: [(found.name, found.label, found.owner) for found in file.definitions]
            for path, file in slots.items()
        } == {"a.py": [("Held", NodeType.CLASS, None), ("m", NodeType.METHOD, 0)]}
        assert [held.qualified_name for held in index.definitions] == [
            "demo.a.Held",
            "demo.a.Held.m",
            "demo.b.b",
        ]
        assert set(index.unreadable) == {"gone.py", "r.ipynb"}

    def test_a_fold_of_another_project_is_refused(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path, {"a.py": "x = 1\n"})
        read, _slots = _read_ahead(repo, ("a.py",), {})
        project = python_project(repo, "another")
        claims = _claims("a.py")

        with pytest.raises(ValueError, match="read"):
            python_engine.python_index(
                repo,
                project,
                claims,
                None,
                None,
                [],
                read=read,
            )

    def test_an_extension_without_it_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", lambda: None)

        with pytest.raises(RuntimeError, match="holds no Python engine"):
            _read_ahead(tmp_path, (), {})


def _refused(*_args: Path, **_kwargs: bool) -> None:
    raise ValueError("the fold refused a file")


def _claims(*paths: str) -> list[engine_frame.ModuleClaim]:
    return [
        engine_frame.ModuleClaim(place, path, PYTHON)
        for place, path in enumerate(paths)
    ]


def _read_ahead(
    repo: Path, paths: tuple[str, ...], sources: Mapping[str, bytes]
) -> tuple[engine_frame.PythonReadHandle, dict[str, PythonSlotFile]]:
    return python_engine.python_read_ahead(
        repo, python_project(repo, _PROJECT), _claims(*paths), None, None, sources
    )
