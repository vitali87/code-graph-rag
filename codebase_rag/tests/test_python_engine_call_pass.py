"""A run whose Python calls the Rust engine walks (docs/reports/PHASE4_PYTHON.md,
step 7): on the preview, stage 7 asks the engine for what every Python file
writes (`GraphUpdater._run_python_calls_on_the_engine`), and Python's call pass
walks and parses none of them.

What the two engines write is held to each other file by file in
`test_python_engine_files.py`, and run by run in `test_python_engine_reads.py`
and by the suite's `--engine-mode both`. Here is what a run does around it:
which pass takes which files, what goes to the engine beside them, and what it
leaves for the next run.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater, index_engine
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.frontends.protocol import ResolvedCallSite
from codebase_rag.parsers.string_call import CONFIG_FILENAME as STRING_CALL_CONFIG
from codebase_rag.python_engine import CallWriter
from codebase_rag.tests.js_ts_calls_harness import written_repo
from codebase_rag.tests.python_calls_harness import PROJECT
from codebase_rag.tests.python_files_harness import WrittenFiles
from codebase_rag.tests.test_go_engine_incremental import Synced, _assert_engines_agree
from codebase_rag.types_defs import GoCallRow, PythonFileCalls
from evals.cgr_graph import _StatefulIngestor

PYTHON = cs.SupportedLanguage.PYTHON
_SELECTION = f"{PYTHON}=rust"

_FILES = {
    "lib.py": "def act(): pass\ndef each(fn): fn()\nclass Job:\n    def run(self): act()\n",
    "app.py": "from lib import Job, act, each\neach(act)\nJob().run()\n",
    "pkg/__init__.py": "from lib import act\nact()\n",
    "web.js": "function show() {}\nshow();\n",
    "work.lua": "local function go() end\ngo()\n",
}


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))


class Walked(NamedTuple):
    """The files Python's passes of stage 7 took, with the call processor that
    took each, and how many each run's engine walked."""

    python: list[tuple[CallProcessor, Path, cs.SupportedLanguage]]
    engine: list[int]

    def on_python(self, run: Synced, language: cs.SupportedLanguage) -> set[str]:
        assert run.held is not None
        processor = run.held.factory.call_processor
        return {
            path.relative_to(run.repo).as_posix()
            for by, path, held in self.python
            if by is processor and held == language
        }


@pytest.fixture
def walked(monkeypatch: pytest.MonkeyPatch) -> Walked:
    made = Walked([], [])
    for name in ("collect_callable_field_bindings", "process_calls_in_file"):
        monkeypatch.setattr(
            CallProcessor, name, _noted(getattr(CallProcessor, name), made)
        )
    finish = CallWriter.finish

    def finished(writer: CallWriter, rows: list[GoCallRow]) -> None:
        made.engine.append(writer.files)
        finish(writer, rows)

    monkeypatch.setattr(CallWriter, "finish", finished)
    return made


def _noted[**P, R](real: Callable[P, R], made: Walked) -> Callable[P, R]:
    def noted(*args: P.args, **kwargs: P.kwargs) -> R:
        processor, path, _root, language = args[:4]
        assert isinstance(processor, CallProcessor)
        assert isinstance(path, Path)
        assert isinstance(language, cs.SupportedLanguage)
        made.python.append((processor, path, language))
        return real(*args, **kwargs)

    return noted


def _calls(run: Synced) -> set[tuple[str, str]]:
    """The CALLS of the graph `run` left, by the names of their ends within
    the project."""
    return {
        (_within(fields[3]), _within(fields[5]))
        for line in run.graph
        if (fields := line.split("\t"))[1] == cs.RelationshipType.CALLS
    }


def _within(name: str) -> str:
    return name.strip('"').removeprefix(f"{PROJECT}.")


def _both(
    tmp_path: Path, files: dict[str, str], held_open: ExitStack | None = None
) -> tuple[Synced, Synced]:
    """`files` indexed on Python and on Rust, and the two graphs the same."""
    repo = written_repo(tmp_path / "repo", files)
    python = Synced(repo, tmp_path / "python", held_open, spec=PYTHON)
    rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
    _assert_engines_agree(python, rust, fresh=True)
    return python, rust


class TestWhichPassTakesAFile:
    def test_the_engine_takes_every_python_file_and_no_other(
        self, tmp_path: Path, walked: Walked
    ) -> None:
        python, rust = _both(tmp_path, _FILES)

        files = {rel for rel in _FILES if rel.endswith(cs.EXT_PY)}
        assert walked.on_python(rust, PYTHON) == set()
        assert walked.engine == [len(files)]
        assert walked.on_python(python, PYTHON) == files
        assert walked.on_python(rust, cs.SupportedLanguage.LUA) == {"work.lua"}
        assert _calls(rust) >= {("lib.each", "lib.act"), ("app", "lib.Job.run")}

    def test_pythons_takes_them_for_the_io_group(
        self, tmp_path: Path, walked: Walked, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)
        files = {
            **_FILES,
            "read.py": "def load():\n    with open('a.txt') as f:\n        return f.read()\n",
        }

        _, rust = _both(tmp_path, files)

        assert walked.engine == []
        assert "read.py" in walked.on_python(rust, PYTHON)
        kinds = {line.split("\t")[1] for line in rust.graph}
        assert cs.RelationshipType.READS_FROM in kinds


class TestWhatTheEngineIsToldBesideTheFiles:
    def test_the_dispatchers_that_the_project_declares(self, tmp_path: Path) -> None:
        config = '[[string_calls]]\ncallee = "emit"\narg_index = 1\n'
        files = {
            STRING_CALL_CONFIG: config,
            "lib.py": "def act(): pass\nclass Job:\n    def act(self): pass\n",
            "bus.py": "def emit(where, name): pass\n",
            "app.py": (
                "from bus import emit\nimport other\n"
                "emit(0, 'act')\nother.emit(0, 'Job.act')\nemit('act')\n"
                "def late(): emit(0, 'lib.act')\n"
            ),
        }

        _, rust = _both(tmp_path, files)

        assert _calls(rust) == {
            ("app", "bus.emit"),
            ("app", "lib.act"),
            ("app", "lib.Job.act"),
            ("app.late", "bus.emit"),
            ("app.late", "lib.act"),
        }

    def test_what_a_type_checker_says(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # By the name called: a fact of another name there says nothing, nor
        # does one of a place that holds no function.
        files = {
            "lib.py": "def act(): pass\ndef other(): pass\n",
            "app.py": (
                "from lib import act\nimport lib\n"
                "act()\nact(1)\nlib.act()\nact(2)\nact(3)\n"
            ),
        }
        sites = {
            ("app.py", 3, 0, "act"): ResolvedCallSite("other", "lib.py", 2, 0),
            ("app.py", 5, 4, "act"): ResolvedCallSite("other", "lib.py", 2, 0),
            ("app.py", 6, 0, "run"): ResolvedCallSite("other", "lib.py", 2, 0),
            ("app.py", 7, 0, "act"): ResolvedCallSite("gone", "lib.py", 9, 0),
        }

        def told(updater: GraphUpdater) -> None:
            definitions = updater.factory.definition_processor
            definitions.python_call_sites.update(sites)
            definitions.python_external_sites.update({("app.py", 4, 0, "act"), *sites})

        monkeypatch.setattr(GraphUpdater, "_run_python_frontend", told)

        _, rust = _both(tmp_path, files)

        lines = {
            (_within(fields[5]), line.split('"line":')[1].split(",")[0].rstrip("}"))
            for line in rust.graph
            if (fields := line.split("\t"))[1] == cs.RelationshipType.CALLS
        }
        assert lines == {
            ("lib.other", "3"),
            ("lib.other", "5"),
            ("lib.act", "6"),
            ("lib.act", "7"),
        }

    def test_the_classes_of_another_language(self, tmp_path: Path) -> None:
        # A name of Python's that only another language's class holds.
        files = {
            "base.ts": "export class Base { run() {} }\nexport class Near extends Base {}\n",
            "app.py": "from base import Near\nNear().run()\n",
        }

        _both(tmp_path, files)


_WAITING = {
    "a class gains __call__": (
        {
            "lib.py": "class App:\n    pass\n",
            "app.py": "from lib import App\napp = App()\ndef go(): app()\n",
        },
        {"lib.py": "class App:\n    def __call__(self): pass\n"},
        ("app.go", "lib.App.__call__"),
    ),
    "a fixture comes": (
        {
            "tests/conftest.py": "import pytest\n",
            "tests/test_a.py": "def test_a(client): pass\n",
        },
        {
            "tests/conftest.py": "import pytest\n@pytest.fixture\ndef client(): pass\n",
        },
        ("tests.test_a.test_a", "tests.conftest.client"),
    ),
    "a function calls what it is given": (
        {
            "lib.py": "def each(fn): pass\n",
            "app.py": "from lib import each\ndef act(): pass\neach(act)\n",
        },
        {"lib.py": "def each(fn): fn()\n"},
        ("lib.each", "app.act"),
    ),
    "a class keeps what it is made with": (
        {
            "lib.py": (
                "class Job:\n    def __init__(self, fn): self.other = 1\n"
                "    def run(self): self.fn()\n"
            ),
            "app.py": "from lib import Job\ndef act(): pass\nJob(act).run()\n",
        },
        {
            "lib.py": (
                "class Job:\n    def __init__(self, fn): self.fn = fn\n"
                "    def run(self): self.fn()\n"
            )
        },
        ("lib.Job.run", "app.act"),
    ),
}


@pytest.mark.parametrize("how", ["held", "afresh", "re-ingest"])
@pytest.mark.parametrize("case", _WAITING)
def test_a_file_left_alone_gets_the_edge_it_waited_for(
    case: str, how: str, tmp_path: Path, walked: Walked
) -> None:
    """What the walk of its file left says that an edit elsewhere concerns
    it."""
    files, edit, edge = _WAITING[case]
    with ExitStack() as opened:
        python, rust = _both(tmp_path, files, None if how == "afresh" else opened)
        walked.python.clear()

        written_repo(rust.repo, edit)
        for synced in (python, rust):
            if how == "re-ingest":
                synced.reingest(sorted(edit), [])
            else:
                synced.run()

        _assert_engines_agree(python, rust)
        assert edge in _calls(rust)
        assert walked.on_python(rust, PYTHON) == set()


_ROUND = {
    "lib.py": "def each(fn):\n    def run(): fn()\n    return run\n",
    "util.py": "def log(text): pass\n",
    "app.py": (
        "from lib import each\nfrom util import log\n"
        "def go():\n    def act(): pass\n    log(1)\n    each(act)\n"
    ),
}


@pytest.mark.parametrize("how", ["held", "afresh", "re-ingest"])
def test_a_function_left_alone_calls_a_callback_where_its_own_walk_said(
    how: str, tmp_path: Path
) -> None:
    """Only app.py joins an edit of what it imports beside lib.py, so lib.py's
    edge to what app.py hands it stays the one its own walk wrote: another, at
    no place, stood beside it on Django."""
    with ExitStack() as opened:
        python, rust = _both(tmp_path, _ROUND, None if how == "afresh" else opened)
        before = [line for line in rust.graph if "act" in line and "lib.each" in line]
        edit = {"util.py": "def log(text, level=0): pass\n"}

        written_repo(rust.repo, edit)
        for synced in (python, rust):
            if how == "re-ingest":
                synced.reingest(sorted(edit), [])
            else:
                synced.run()

        _assert_engines_agree(python, rust)
        after = [line for line in rust.graph if "act" in line and "lib.each" in line]
        assert before
        assert after == before


_ROUND = {
    "lib.py": "def each(fn):\n    def run(): fn()\n    return run\n",
    "util.py": "def log(text): pass\n",
    "app.py": (
        "from lib import each\nfrom util import log\n"
        "def go():\n    def act(): pass\n    log(1)\n    each(act)\n"
    ),
}


@pytest.mark.parametrize("how", ["held", "afresh"])
def test_a_function_left_alone_calls_a_callback_where_its_own_walk_said(
    how: str, tmp_path: Path
) -> None:
    """Only app.py joins an edit of what it imports beside lib.py, so lib.py's
    edge to what app.py hands it stays the one its own walk wrote: another, at
    no place, stood beside it on Django."""
    with ExitStack() as opened:
        python, rust = _both(tmp_path, _ROUND, None if how == "afresh" else opened)
        before = [line for line in rust.graph if "act" in line and "lib.each" in line]

        written_repo(rust.repo, {"util.py": "def log(text, level=0): pass\n"})
        for synced in (python, rust):
            synced.run()

        _assert_engines_agree(python, rust)
        after = [line for line in rust.graph if "act" in line and "lib.each" in line]
        assert before
        assert after == before


def test_what_a_sync_needs_next_is_what_pythons_pass_leaves(tmp_path: Path) -> None:
    files = {
        **_FILES,
        "kept.py": (
            "from lib import act\nfrom far import Far\n"
            "class Job:\n    def __init__(self, fn, *, at=None):\n"
            "        self.fn = fn\n        self._at = at\n"
            "    def run(self): self.fn(); self._at(); self.none()\n"
            "class Own(Job):\n    size: int\n    class In(Far): pass\n"
            "def make(cb): return Job(cb, at=act)\n"
            "make(act); Own(act); Job(act)\n"
        ),
    }

    python, rust = _both(tmp_path, files)

    states = [
        graph_updater._load_flow_state(
            graph_updater._flow_state_file(synced.scratch / "state", PROJECT)
        )
        for synced in (python, rust)
    ]
    assert states[0] is not None
    assert states[0].field_sites
    assert states[0].field_calls
    assert states[1] == states[0]


def test_a_file_changed_since_the_index_was_made_of_it_is_not_read(
    tmp_path: Path,
) -> None:
    # Its definitions are not where the index says, nor for the files that
    # ask what it holds.
    files = {
        "lib.py": "class Job:\n    def run(self): pass\ndef made(): return Job()\n",
        "app.py": "from lib import made\njob = made()\njob.run()\n",
    }
    read = WrittenFiles(written_repo(tmp_path / "repo", files), tmp_path)
    written_repo(read.repo, {"lib.py": f"\n{files['lib.py']}"})

    found = read.engine().files

    assert found[f"{PROJECT}.lib"] is None
    assert found[f"{PROJECT}.app"] is not None


def test_a_file_that_the_engine_cannot_read_is_read_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = CallWriter.write

    def unread(
        writer: CallWriter, module_qn: str, calls: PythonFileCalls | None
    ) -> None:
        write(writer, module_qn, None if module_qn == f"{PROJECT}.app" else calls)

    repo = written_repo(tmp_path / "repo", _FILES)
    with monkeypatch.context() as patch:
        patch.setattr(CallWriter, "write", unread)
        rust = Synced(repo, tmp_path / "rust", spec=_SELECTION)
        assert ("app", "lib.Job.run") not in _calls(rust)

    rust.run()

    assert ("app", "lib.Job.run") in _calls(rust)


def test_what_the_engine_answers_is_written_and_noted() -> None:
    run, start = f"{PROJECT}.a.run", f"{PROJECT}.a.start"
    function, calls = cs.NodeLabel.FUNCTION, cs.RelationshipType.CALLS
    written: GoCallRow = (function, start, calls, function, run, [])
    followed: GoCallRow = (function, run, calls, function, start, [])
    store = _StatefulIngestor()
    noted = {f"{PROJECT}.a": {"imported"}, f"{PROJECT}.c": {"kept"}}

    writer = CallWriter(noted, store)
    writer.write(
        f"{PROJECT}.a", PythonFileCalls([written], {"__call__"}, set(), {}, [])
    )
    writer.write(f"{PROJECT}.b", PythonFileCalls([], {"fixture:it"}, set(), {}, []))
    writer.write(f"{PROJECT}.d", PythonFileCalls([], set(), {"run"}, {}, []))
    writer.write(f"{PROJECT}.e", None)
    writer.finish([followed])

    assert noted == {
        f"{PROJECT}.a": {"imported", "__call__"},
        f"{PROJECT}.b": {"fixture:it"},
        f"{PROJECT}.c": {"kept"},
    }
    assert writer.unread == [f"{PROJECT}.e"]
    assert writer.files == 3
    assert {(edge[1], edge[4]) for edge in store.keyed_edges} == {
        (start, run),
        (run, start),
    }
