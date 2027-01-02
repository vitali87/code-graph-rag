"""The I/O group's view of Python on the Rust engine
(docs/reports/PHASE4_PYTHON.md, section 6 and step 9).

With the `io` capture group on, the engine walks the calls of the Python files
as it does with the group off, and lists each caller: its node's span, and the
callee of each call under it. Python's I/O access and flow walks run on those
callers (`engine_io_view.py`), the flow walk's `resolve_function_call` answered
from the caller's table. Each case indexes one repository on Python and on Rust
and holds the two graphs to each other line by line.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, graph_updater, index_engine
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.call_resolver import CallResolver
from codebase_rag.parsers.engine_io_view import EngineIoFile
from codebase_rag.python_engine import CallWriter
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_fresh,
)
from codebase_rag.types_defs import PythonFileCalls, SpanCaller

PYTHON = cs.SupportedLanguage.PYTHON
_SELECTION = f"{PYTHON}=rust"
_IO_RELATIONSHIPS = tuple(
    f"\t{rel}\t" for rel in cs.CAPTURE_GROUP_RELS[cs.CaptureGroup.IO]
)
_SEED = 4127
_GENERATED = 12
type _Files = Mapping[str, str | bytes]

# ---------------------------------------------------------------------------
# What a value passes through between a read and a write.
# ---------------------------------------------------------------------------

_HELPERS = (
    "import os\n"
    "def save(held, at='saved.txt'):\n"
    "    with open(at, 'w') as out:\n"
    "        out.write(held)\n"
    "def same(held): return held\n"
    "def token(): return os.environ['TOKEN']\n"
)


def _notebook(*cells: str) -> str:
    return json.dumps(
        {
            "cells": [
                {"cell_type": "code", "source": cell.splitlines(keepends=True)}
                for cell in cells
            ],
            "metadata": {"language_info": {"name": "python"}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    )


IO_CORNERS: dict[str, _Files] = {
    "helpers_of_another_file": {
        "help.py": _HELPERS,
        "app.py": (
            "from help import save, same, token as secret\n"
            "def run():\n"
            "    key = secret()\n"
            "    save(key)\n"
            "    save(same(key), 'other.txt')\n"
        ),
    },
    "a_package_that_re_exports": {
        "kit/__init__.py": "from .help import *\nfrom .help import save as keep\n",
        "kit/help.py": _HELPERS,
        "app.py": (
            "import kit\ndef run():\n    key = kit.token()\n    kit.keep(key)\n"
        ),
    },
    "methods_and_attributes": {
        "store.py": (
            "import os\n"
            "class Store:\n"
            "    first = os.getenv('FIRST')\n"
            "    def __init__(self, name): self.name = name\n"
            "    @staticmethod\n"
            "    def open(name):\n"
            "        print(name)\n"
            "        return Store(name)\n"
            "    def read(self): return os.getenv('HELD')\n"
            "    def put(self, value): open('store.txt', 'w').write(value)\n"
            "    def swap(self):\n"
            "        old = self.read()\n"
            "        self.put(old)\n"
            "        return old\n"
            "def use():\n"
            "    store = Store.open('a')\n"
            "    store.put(store.swap())\n"
        ),
    },
    "functions_in_functions_and_lambdas": {
        "app.py": (
            "import os\n"
            "def log(value): print(value)\n"
            "def every(names):\n"
            "    key = os.environ['KEY']\n"
            "    each = lambda name: log(key)\n"
            "    for name in names: each(name)\n"
            "    def inner(value=log(key)): log(value)\n"
            "    inner(key)\n"
            "    return [log(name) for name in names if log(name)]\n"
            "every([])\n"
        ),
    },
    "the_files_top_level": {
        "help.py": _HELPERS,
        "app.py": (
            "import os\n"
            "from help import save\n"
            "text = open('in.txt').read()\n"
            "save(text)\n"
            "if __name__ == '__main__':\n"
            "    save(os.environ['LAST'])\n"
        ),
    },
    "a_name_another_language_holds": {
        "work.js": "function save(held) { console.log(held); }\n",
        "work.py": (
            "import os\n"
            "def save(held): print(held)\n"
            "def run(): save(os.environ['HOLDER'])\n"
        ),
    },
    "a_notebook": {
        "help.py": _HELPERS,
        "notes.ipynb": _notebook(
            "%matplotlib inline\nfrom help import save, token",
            "def keep(value):\n    save(value)",
            "keep(token())",
        ),
    },
    "a_source_in_latin_1": {
        "app.py": (
            "# coding: latin-1\n"
            "import os\n"
            "def gr\xfc\xdfe(wert): print(wert)\n"
            "def lauf(): gr\xfc\xdfe(os.environ['M\xdcLL'])\n"
        ).encode("latin-1"),
    },
    "a_chain_of_calls": {
        "app.py": (
            "import os\n"
            "class Row:\n"
            "    def add(self, value):\n"
            "        print(value)\n"
            "        return self\n"
            "def row() -> Row: return Row()\n"
            "def run():\n"
            "    row().add(os.environ['ONE']).add(os.environ['TWO'])\n"
        ),
    },
    "a_flow_named_by_a_string": {
        "flows.py": (
            "from prefect import flow\n"
            "@flow(name='clean')\n"
            "def clean_all(): pass\n"
            "@flow\n"
            "def load_all(): pass\n"
        ),
        "app.py": (
            "NAME = 'load-all'\n"
            "def start(client):\n"
            "    client.create(workflow_name='clean')\n"
            "    client.create(workflow_name=NAME)\n"
        ),
    },
    "a_topic": {
        "send.py": (
            "import os\n"
            "from kafka import KafkaProducer\n"
            "producer = KafkaProducer()\n"
            "def post(value): producer.send('audit', value)\n"
            "def run(): post(os.environ['INPUT'])\n"
        ),
    },
    "a_route": {
        "app.py": (
            "from flask import Flask, request\n"
            "app = Flask(__name__)\n"
            "def save(value): open('posted.txt', 'w').write(value)\n"
            "@app.route('/keep', methods=['POST'])\n"
            "def keep():\n"
            "    save(request.get_data())\n"
            "    return ''\n"
        ),
    },
    "a_header_without_a_body": {
        "app.py": (
            "import os\n"
            "def save(held): print(held)\n"
            "def run(key=save(os.environ['EARLY'])):\n"
        ),
    },
    "two_functions_of_one_name": {
        "app.py": (
            "import os\n"
            "def save(held): print(held)\n"
            "def save(held): open('later.txt', 'w').write(held)\n"
            "def run(): save(os.environ['TWICE'])\n"
        ),
    },
}
# ---------------------------------------------------------------------------
# Files that mix all of it.
# ---------------------------------------------------------------------------

_READS = (
    "os.environ['{name}']",
    "os.getenv('{name}')",
    "open('{name}.txt').read()",
    "requests.get('http://{name}.example/')",
)
_WRITES = (
    "print({value})",
    "open('{name}.out', 'w').write({value})",
    "requests.post('http://{name}.example/', data={value})",
)


class _Writer:
    """Python files at random: functions, classes with methods, and the
    module's own statements, each of which reads, hands on, and writes."""

    def __init__(self, seed: int, count: int) -> None:
        self._random = random.Random(seed)
        self._count = count

    def files(self) -> dict[str, str]:
        return {f"m{at}.py": self._file(at) for at in range(self._count)}

    def _file(self, at: int) -> str:
        others = self._random.sample(range(self._count), 3)
        lines = ["import os, requests"]
        for other in others:
            lines.append(
                self._random.choice(
                    (
                        f"import m{other}",
                        f"from m{other} import f0, f1 as g{other}, C as D{other}",
                        f"from m{other} import *",
                    )
                )
            )
        known = [
            "f0",
            "f1",
            "C().m0",
            "C.make",
            *(f"m{other}.f0" for other in others),
            *(f"g{other}" for other in others),
            *(f"D{other}().m1" for other in others),
        ]
        for name in ("f0", "f1"):
            lines += self._function(name, ("a",), known, "")
        lines.append("class C:")
        lines.append(f"    held = {self._value((), known)}")
        for name in ("m0", "m1"):
            lines += self._function(name, ("self", "a"), known, "    ")
        lines += ["    @classmethod", "    def make(cls, a=None): return cls().m0(a)"]
        lines += self._statements([], known, "", 2)
        return "\n".join(lines) + "\n"

    def _function(
        self, name: str, parameters: Sequence[str], known: Sequence[str], indent: str
    ) -> list[str]:
        decorated = self._random.random() < 0.2
        names = [one for one in parameters if one != "self"]
        known = [*known, "self.m0", "self.m1"] if "self" in parameters else known
        return [
            *([f"{indent}@{self._random.choice(('f0', 'f1'))}"] if decorated else []),
            f"{indent}def {name}({', '.join(parameters)}=None):",
            *self._statements(names, known, indent + "    ", 3),
            f"{indent}    return {self._value(names, known)}",
        ]

    def _statements(
        self, names: list[str], known: Sequence[str], indent: str, count: int
    ) -> list[str]:
        lines: list[str] = []
        for _ in range(count):
            value = self._value(names, known)
            new = f"v{len(names)}"
            match self._random.randrange(7):
                case 0 | 1:
                    lines.append(f"{indent}{new} = {value}")
                    names = [*names, new]
                case 2:
                    write = self._random.choice(_WRITES)
                    name = f"w{self._random.randrange(5)}"
                    lines.append(indent + write.format(name=name, value=value))
                case 3:
                    lines += [
                        f"{indent}if {self._value(names, known)}:",
                        f"{indent}    {self._call(names, known)}",
                        f"{indent}else: print({value})",
                    ]
                case 4:
                    lines += [
                        f"{indent}def inner(b={value}):",
                        f"{indent}    return {self._call(['b', *names], known)}",
                        f"{indent}inner({self._value(names, known)})",
                    ]
                case 5:
                    lines += [
                        f"{indent}with open('{new}.log', 'w') as {new}:",
                        f"{indent}    {new}.write({value})",
                    ]
                    names = [*names, new]
                case _:
                    lines.append(
                        f"{indent}{new} = [{self._call(['x', *names], known)} for x in ({value},)]"
                    )
                    names = [*names, new]
        return lines

    def _call(self, names: Sequence[str], known: Sequence[str]) -> str:
        return f"{self._random.choice(known)}({self._value(names, ())})"

    def _value(self, names: Sequence[str], known: Sequence[str]) -> str:
        chosen = self._random.random()
        if names and chosen < 0.5:
            return self._random.choice(names)
        if known and chosen < 0.8:
            return self._call(names, known)
        name = f"R{self._random.randrange(6)}"
        return self._random.choice(_READS).format(name=name)


def generated_files(seed: int, count: int) -> dict[str, str]:
    return _Writer(seed, count).files()


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = resolve_capture([cs.CAPTURE_TOKEN_ALL])
    monkeypatch.setattr(graph_updater, "default_capture", lambda: captured)
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))


def _repo(root: Path, files: _Files) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
    return root


class Asked:
    """What the engine's call pass answered, each time with the names it left
    unresolved, by which a test tells its own run's from another's
    (`--engine-mode both`), and the files Python's pass walked."""

    def __init__(self) -> None:
        self.answered: list[
            tuple[MutableMapping[str, set[str]], str, PythonFileCalls]
        ] = []
        self.walked: list[tuple[CallProcessor, Path]] = []

    def files(self, run: Synced) -> dict[str, PythonFileCalls]:
        """What the engine answered last for each module `run` asked of."""
        noted = _held(run).factory.import_processor.unresolved_references
        return {module: calls for into, module, calls in self.answered if into is noted}

    def callers(self, run: Synced) -> dict[str, SpanCaller]:
        return {
            caller.qualified_name: caller
            for calls in self.files(run).values()
            for caller in calls.callers
        }

    def on_python(self, run: Synced) -> list[str]:
        processor = _held(run).factory.call_processor
        return [path.name for by, path in self.walked if by is processor]


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    made = Asked()
    real_write = CallWriter.write
    real_walk = CallProcessor.process_calls_in_file

    def writing(
        self: CallWriter, module_qn: str, calls: PythonFileCalls | None
    ) -> None:
        assert calls is not None
        made.answered.append((self.unresolved, module_qn, calls))
        real_write(self, module_qn, calls)

    def walking(self: CallProcessor, file_path: Path, *args, **kwargs) -> None:
        made.walked.append((self, file_path))
        real_walk(self, file_path, *args, **kwargs)

    monkeypatch.setattr(CallWriter, "write", writing)
    monkeypatch.setattr(CallProcessor, "process_calls_in_file", walking)
    return made


def _held(run: Synced) -> GraphUpdater:
    assert run.held is not None
    return run.held


def _io_lines(run: Synced) -> list[str]:
    """The relationships of the I/O group in the graph `run` left."""
    return [line for line in run.graph if any(rel in line for rel in _IO_RELATIONSHIPS)]


def _within(name: str) -> str:
    return name.strip('"').removeprefix("demo.").removeprefix("resource::")


def _flows(run: Synced) -> set[tuple[str, str]]:
    """The edges of the I/O group, by the names of their ends within the
    project."""
    lines = (line.split("\t") for line in _io_lines(run))
    return {(_within(fields[3]), _within(fields[5])) for fields in lines}


# The flow each corner is about, from the read to the write, and one step of
# it that only what a call reaches gives.
_CORNER_FLOWS = {
    "helpers_of_another_file": {
        ("ENV::TOKEN", "FILE::<dynamic>"),
        ("help.token", "app.run"),
        ("app.run", "help.same"),
    },
    "a_package_that_re_exports": {
        ("ENV::TOKEN", "FILE::<dynamic>"),
        ("app.run", "kit.help.save"),
    },
    "methods_and_attributes": {
        ("ENV::HELD", "FILE::store.txt"),
        ("store.Store.swap", "store.Store.put"),
        ("store.use", "store.Store.put"),
    },
    "functions_in_functions_and_lambdas": {
        ("ENV::KEY", "STDOUT::<dynamic>"),
        ("app.every", "app.log"),
        ("app.every", "app.every.inner"),
    },
    "the_files_top_level": {
        ("FILE::in.txt", "FILE::<dynamic>"),
        ("ENV::LAST", "FILE::<dynamic>"),
        ("app", "help.save"),
    },
    "a_name_another_language_holds": {
        ("ENV::HOLDER", "STDOUT::<dynamic>"),
        ("work.py.run", "work.py.save"),
    },
    "a_notebook": {("ENV::TOKEN", "FILE::<dynamic>")},
    "a_source_in_latin_1": {
        ("ENV::M\xdcLL", "STDOUT::<dynamic>"),
        ("app.lauf", "app.gr\xfc\xdfe"),
    },
    "a_chain_of_calls": {
        ("ENV::TWO", "STDOUT::<dynamic>"),
        ("app.run", "app.Row.add"),
    },
    "a_flow_named_by_a_string": {
        ("flows.clean_all", "DISPATCH::clean"),
        ("app.start", "DISPATCH::load-all"),
    },
    "a_topic": {
        ("ENV::INPUT", "TOPIC::kafka::audit"),
        ("send.run", "send.post"),
    },
    "a_route": {("app.keep", "ENDPOINT::demo::POST /keep")},
    "a_header_without_a_body": {
        ("ENV::EARLY", "STDOUT::<dynamic>"),
        ("app", "app.save"),
    },
    "two_functions_of_one_name": {
        ("ENV::TWICE", "STDOUT::<dynamic>"),
        ("app.run", "app.save"),
    },
}


class TestTheIoGroupsView:
    @pytest.mark.parametrize("corner", sorted(IO_CORNERS))
    def test_each_corner(self, corner: str, tmp_path: Path, asked: Asked) -> None:
        repo = _repo(tmp_path / "repo", IO_CORNERS[corner])
        with ExitStack() as held_open, not_compared():
            python = Synced(repo, tmp_path / "python", spec=PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)

            _assert_engines_agree(python, rust, fresh=True)
            assert _flows(rust) >= _CORNER_FLOWS[corner], sorted(_flows(rust))
            assert asked.callers(rust)
            assert asked.on_python(rust) == []

    @pytest.mark.parametrize("seed", range(_SEED, _SEED + 4))
    def test_on_generated_files(self, seed: int, tmp_path: Path, asked: Asked) -> None:
        files = generated_files(seed, _GENERATED)
        repo = _repo(tmp_path / "repo", files)
        with ExitStack() as held_open, not_compared():
            python = Synced(repo, tmp_path / "python", spec=PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)

            _assert_engines_agree(python, rust, fresh=True)
            assert len(_flows(rust)) > _GENERATED
            assert len(asked.files(rust)) == len(files)
            assert asked.on_python(rust) == []

    def test_on_one_thread_two_and_every_core(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", generated_files(_SEED, _GENERATED))
        graphs: list[list[str]] = []
        for threads in (1, 2, 0):
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild the crate"
            with pytest.MonkeyPatch.context() as patch, not_compared():
                patch.setattr(engine_frame, "engine", lambda made=made: made)
                scratch = tmp_path / f"t{threads}"
                graphs.append(Synced(repo, scratch, spec=_SELECTION).graph)

        one, *others = graphs
        assert all(other == one for other in others)

    def test_the_calls_are_those_of_a_run_without_the_group(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: Asked
    ) -> None:
        repo = _repo(tmp_path / "repo", generated_files(_SEED, _GENERATED))
        with ExitStack() as held_open, not_compared():
            on = Synced(repo, tmp_path / "on", held_open, spec=_SELECTION)
            with_group = asked.files(on)
            without = resolve_capture([f"{cs.CAPTURE_DROP_PREFIX}io"])
            monkeypatch.setattr(graph_updater, "default_capture", lambda: without)
            off = Synced(repo, tmp_path / "off", held_open, spec=_SELECTION)
            without_group = asked.files(off)

        assert any(calls.callers for calls in with_group.values())
        assert {
            module_qn: calls._replace(callers=[])
            for module_qn, calls in with_group.items()
        } == without_group

    def test_the_flow_walks_callees_are_the_engines(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answered: list[tuple[CallResolver, str, tuple[str, str] | None]] = []
        real = CallResolver.resolve_function_call

        def watched(
            self: CallResolver, call_name: str, *args, **kwargs
        ) -> tuple[str, str] | None:
            found = real(self, call_name, *args, **kwargs)
            if (listed := self.span_engine_callees) is not None:
                call = kwargs["call_node"]
                # Listed even when it reaches nothing.
                assert listed[(call.start_byte, call.end_byte)] == found
                answered.append((self, call_name, found))
            return found

        monkeypatch.setattr(CallResolver, "resolve_function_call", watched)
        repo = _repo(tmp_path / "repo", generated_files(_SEED, _GENERATED))
        _repo(repo, IO_CORNERS["helpers_of_another_file"])
        with ExitStack() as held_open:
            run = Synced(repo, tmp_path / "run", held_open, spec=_SELECTION)

        resolver = _held(run).factory.call_processor._resolver
        own = {(name, found) for by, name, found in answered if by is resolver}
        assert ("save", (cs.NodeLabel.FUNCTION, "demo.help.save")) in own
        assert ("secret", (cs.NodeLabel.FUNCTION, "demo.help.token")) in own
        # Nothing is left for the next caller of another language.
        assert resolver.span_engine_callees is None


_EDITED = {
    "help.py": _HELPERS,
    "app.py": (
        "from help import save, token\ndef run():\n    key = token()\n    save(key)\n"
    ),
    "other.py": (
        "import os\n"
        "from app import run\n"
        "def start():\n"
        "    print(os.environ['MODE'])\n"
        "    run()\n"
    ),
}


class TestAfterAnEdit:
    @pytest.mark.parametrize("how", ["sync", "reingest"])
    @pytest.mark.parametrize(
        ("edited", "old", "new", "expected"),
        [
            pytest.param(
                "help.py",
                "os.environ['TOKEN']",
                "os.environ['OTHER']",
                ("ENV::OTHER", "FILE::<dynamic>"),
                id="the_read",
            ),
            pytest.param(
                "app.py",
                "save(key)",
                "print(key)",
                ("ENV::TOKEN", "STDOUT::<dynamic>"),
                id="the_write",
            ),
        ],
    )
    def test_the_graph_is_pythons(
        self,
        edited: str,
        old: str,
        new: str,
        expected: tuple[str, str],
        how: str,
        tmp_path: Path,
        asked: Asked,
    ) -> None:
        repo = _repo(tmp_path / "repo", _EDITED)
        with ExitStack() as held_open, not_compared():
            python = Synced(repo, tmp_path / "python", held_open, spec=PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=_SELECTION)
            _repo(repo, {edited: _EDITED[edited].replace(old, new)})
            for run in (python, rust):
                if how == "sync":
                    run.run()
                else:
                    run.reingest([edited], [])

            _assert_engines_agree(python, rust)
            assert expected in _flows(rust), _flows(rust)
            assert asked.callers(rust)
            assert asked.on_python(rust) == []
            # A re-ingest leaves the Resource no file reads any more to a run.
            if how == "sync":
                _assert_fresh(rust, tmp_path / "fresh")

    def test_a_file_edited_before_the_walks_read_it_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The engine listed app.py's callers by their spans in the bytes it
        # read; the file is edited before the walks read its tree, and put back
        # before the next sync, whose hash then matches. The walks take no tree
        # of other bytes than the engine's, and the file is marked for the next
        # sync, which writes its edges. Only this test's own run:
        # `--engine-mode both` indexes the repository again.
        source = _HELPERS + "def run():\n    key = token()\n    save(key)\n"
        repo = _repo(
            tmp_path / "repo",
            {"app.py": source, "work.py": "import os\nprint(os.environ['MODE'])\n"},
        )
        path, own_state = repo / "app.py", tmp_path / "run" / "state"
        real = GraphUpdater._walk_io_on_the_engine

        def edited_first(self: GraphUpdater, files: Iterable[EngineIoFile]) -> None:
            if self._state_dir == own_state:
                path.write_text("# moved\n" + source, encoding="utf-8")
            real(self, files)

        with monkeypatch.context() as racing:
            racing.setattr(GraphUpdater, "_walk_io_on_the_engine", edited_first)
            run = Synced(repo, tmp_path / "run", spec=_SELECTION)
        assert ("ENV::MODE", "STDOUT::<dynamic>") in _flows(run)
        assert not any("demo.app" in line for line in _io_lines(run))

        path.write_text(source, encoding="utf-8")
        run.run()

        assert ("ENV::TOKEN", "FILE::<dynamic>") in _flows(run)
        _assert_fresh(run, tmp_path / "fresh")
