"""The files a call names, indexed by the Rust engine on the preview
(docs/reports/PHASE4_PYTHON.md, step 8): a re-ingest, as the watcher and the
MCP server make them, and a run of a single file (`cgr index path/to/file.py`).

Both re-parse a few files while what these import, call and extend is in files
the graph holds, so the engine reads those beside them
(`GraphUpdater._reingest_python_walk`, `_engine_walk`) and writes the rows of
the re-parsed ones alone. `test_python_engine_reads.py` holds re-ingests after
each kind of edit to Python's; here is what a call does around them.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Concatenate

import pytest

from codebase_rag import constants as cs
from codebase_rag import index_engine
from codebase_rag.graph_updater import GraphUpdater, ReingestAborted
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_same,
    _repo,
    _write,
)
from codebase_rag.tests.test_go_engine_single_file import Indexed

PYTHON = cs.SupportedLanguage.PYTHON
_SELECTION = f"{PYTHON}=rust"

_FILES = {
    "lib.py": "def act(): pass\nclass Job:\n    def run(self): act()\n",
    "pkg/__init__.py": "from lib import Job\n",
    "pkg/use.py": "from . import Job\ndef use(): Job().run()\n",
    "web.js": "function show() {}\nshow();\n",
}
_EDIT = {
    "lib.py": (
        "def act(): pass\ndef each(fn): fn()\n"
        "class Job:\n    def run(self): each(act)\n    def stop(self): pass\n"
    ),
}


def _nodes(graph: list[str]) -> set[str]:
    """What the nodes of `graph` are called."""
    return {json.loads(line.split("\t")[2]) for line in graph if line[0] == "N"}


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))


@pytest.fixture
def parsed(monkeypatch: pytest.MonkeyPatch) -> Iterator[set[str]]:
    """The Python files that Python's pass 2 and its call pass took: this
    test's own runs, without those `--engine-mode both` would add."""
    taken: set[str] = set()

    def noted[S, R, **P](
        real: Callable[Concatenate[S, Path, P], R],
        language_of: Callable[P, cs.SupportedLanguage],
    ) -> Callable[Concatenate[S, Path, P], R]:
        def process(taker: S, path: Path, *args: P.args, **kwargs: P.kwargs) -> R:
            if language_of(*args, **kwargs) == PYTHON:
                taken.add(path.name)
            return real(taker, path, *args, **kwargs)

        return process

    monkeypatch.setattr(
        DefinitionProcessor,
        "process_file",
        noted(DefinitionProcessor.process_file, lambda language, *_, **__: language),
    )
    monkeypatch.setattr(
        CallProcessor,
        "process_calls_in_file",
        noted(
            CallProcessor.process_calls_in_file,
            lambda _root, language, *_, **__: language,
        ),
    )
    with not_compared():
        yield taken


class TestAReIngest:
    def test_parses_no_python_file(self, tmp_path: Path, parsed: set[str]) -> None:
        repo = _repo(tmp_path / "repo", _FILES)
        rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)
        _write(repo, _EDIT)
        rust.reingest(["lib.py"], [])
        assert parsed == set()

        # The probe sees them where Python reads them.
        python = Synced(repo, tmp_path / "python", spec=PYTHON)
        assert parsed == {"lib.py", "__init__.py", "use.py"}
        _assert_same(python.graph, rust.graph, "graph against a fresh index")

    def test_of_another_languages_file_asks_the_engine_for_no_python(
        self, tmp_path: Path
    ) -> None:
        # Nor does it forget what the files of Python's hand on, which the
        # next one starts from.
        files = {
            "lib.py": "def each(fn): fn()\n",
            "app.py": "from lib import each\ndef act(): pass\neach(act)\n",
            "web.js": _FILES["web.js"],
        }
        repo = _repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            _write(repo, {"web.js": "function show() {}\nfunction go() { show(); }\n"})
            for synced in (python, rust):
                synced.reingest(["web.js"], [])
            assert rust.held is not None
            assert rust.held.python_engine_index is None
            _assert_engines_agree(python, rust)

            _write(repo, {"lib.py": "def each(fn):\n    print(1)\n    fn()\n"})
            for synced in (python, rust):
                synced.reingest(["lib.py"], [])
            assert rust.held.python_engine_index is not None
            _assert_engines_agree(python, rust)

    def test_a_file_the_graph_does_not_hold_yet_adds_nothing(
        self, tmp_path: Path
    ) -> None:
        # Saved beside the one the call names: the next sync indexes it, and
        # reads again the file that waits for it.
        repo = _repo(tmp_path / "repo", _FILES)
        rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)
        _write(
            repo,
            {
                "new.py": "def fresh(): pass\n",
                "pkg/use.py": "from new import fresh\ndef use(): fresh()\n",
            },
        )

        rust.reingest(["pkg/use.py"], [])

        assert "demo.pkg.use.use" in _nodes(rust.graph)
        assert "demo.new" not in _nodes(rust.graph)
        rust.run()
        fresh = Synced(repo, tmp_path / "fresh", spec=PYTHON)
        _assert_same(fresh.graph, rust.graph, "graph against a fresh index")

    def test_a_deletion_it_is_not_told_of_is_settled_by_the_next_sync(
        self, tmp_path: Path
    ) -> None:
        repo = _repo(tmp_path / "repo", _FILES)
        rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)
        _write(repo, {"lib.py": None, "pkg/use.py": "def use(): pass\n"})

        rust.reingest(["pkg/use.py"], [])
        assert "demo.lib.Job" in _nodes(rust.graph)

        rust.run()
        fresh = Synced(repo, tmp_path / "fresh", spec=PYTHON)
        _assert_same(fresh.graph, rust.graph, "graph against a fresh index")

    def test_a_refusal_before_its_first_write_leaves_the_graph(
        self, tmp_path: Path
    ) -> None:
        def refuse() -> None:
            raise OSError("no room")

        repo = _repo(tmp_path / "repo", _FILES)
        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            before = rust.graph
            _write(repo, _EDIT)
            with rust._updater() as updater, pytest.raises(ReingestAborted):
                updater.reingest(["lib.py"], [], before_write=refuse)
            assert rust.graph == before

            rust.reingest(["lib.py"], [])

        fresh = Synced(repo, tmp_path / "fresh", spec=PYTHON)
        _assert_same(fresh.graph, rust.graph, "graph against a fresh index")


_SETTLED: dict[str, dict[str, str]] = {
    "the callee": _EDIT,
    "the caller": {
        "pkg/use.py": "from . import Job\ndef use(): Job().run()\nclass More(Job): pass\n"
    },
    "a package": {"pkg/__init__.py": "from lib import Job, act\nact()\n"},
}


class TestAFileRunAlone:
    @pytest.mark.parametrize("edit", _SETTLED)
    def test_leaves_a_fresh_indexs_graph(
        self, edit: str, tmp_path: Path, parsed: set[str]
    ) -> None:
        repo = _repo(tmp_path / "repo", _FILES)
        indexed = Indexed(repo, tmp_path / "scratch", _SELECTION)
        indexed.run(force=True)

        _write(repo, _SETTLED[edit])
        for key in _SETTLED[edit]:
            indexed.run(key)

        assert parsed == set()
        indexed.assert_fresh()
        python = Indexed(repo, tmp_path / "python", PYTHON)
        python.run(force=True)
        _assert_same(python.graph, indexed.graph, "graph against Python's")

    def test_finds_what_the_graph_holds_and_no_more(self, tmp_path: Path) -> None:
        files = {
            **_FILES,
            "pkg/use.py": "from lib import Job\nfrom new import at\nJob().run()\nat()\n",
        }
        repo = _repo(tmp_path / "repo", {**files, "new.py": "def at(): pass\n"})
        indexed = Indexed(repo, tmp_path / "scratch", _SELECTION)

        for key in ("lib.py", "pkg/use.py"):
            indexed.run(key)

        assert indexed.calls("demo.pkg.use", '"demo.lib.Job.run"')
        assert "demo.new" not in _nodes(indexed.graph)
        indexed.run()
        indexed.assert_fresh()

    def test_of_another_language_asks_the_engine_for_no_python(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _repo(tmp_path / "repo", _FILES)
        indexed = Indexed(repo, tmp_path / "scratch", _SELECTION)
        indexed.run(force=True)
        walks: list[list[tuple[Path, str]] | None] = []
        read = GraphUpdater._read_python_ahead

        def noted(
            updater: GraphUpdater,
            walked: list[tuple[Path, str]] | None,
            sources: dict[str, bytes],
        ) -> None:
            walks.append(walked)
            read(updater, walked, sources)

        monkeypatch.setattr(GraphUpdater, "_read_python_ahead", noted)
        _write(repo, {"web.js": "function show() {}\n"})

        indexed.run("web.js")

        assert walks == [None]
        indexed.assert_fresh()
