"""What contains each Python definition, on the Rust engine against Python's
passes.

docs/reports/PHASE4_PYTHON.md, step 4b: pass 2 writes what contains a Python
file's Module (CONTAINS_MODULE) and each of its definitions, DEFINES from the
module or DEFINES_METHOD from a method's class, and stage 6 the DEFINES from
the function around one (`resolve_deferred_parent_links`). These tests index
repositories with Python under the preview, count each of those calls, and hold
the engine's relationship rows (`PythonDefinitionFile.relationships`) to them.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import index_engine
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from codebase_rag.tests.python_engine_corpus import (
    generated_definition_sources,
    notebook,
    written_snippets,
)
from codebase_rag.tests.test_python_engine_fold import CORNERS as FOLD_CORNERS
from codebase_rag.types_defs import NodeIdentifier, PropertyDict, PropertyValue
from evals.cgr_graph import _StatefulIngestor

PYTHON = cs.SupportedLanguage.PYTHON
_PROJECT = "proj"
_SEED = 6101
_GENERATED = 300
_SHOWN = 20
_CONTAINING = frozenset(
    {
        cs.RelationshipType.CONTAINS_MODULE,
        cs.RelationshipType.DEFINES,
        cs.RelationshipType.DEFINES_METHOD,
    }
)

type Files = Mapping[str, str | bytes]
# A relationship call: `(start, rel_type, end)`, its ends by label, key and
# value.
type _Edge = tuple[NodeIdentifier, str, NodeIdentifier]

_LOCAL_CLASSES = (
    "class A:\n    def m(self): pass\n"
    "def f():\n    class B:\n        def m(self):\n            def g(): pass\n"
    "    return lambda: B\n"
)
CORNERS: dict[str, Files] = {
    "a module in a package, a folder and the project": {
        "top.py": "def f(): pass\n",
        "pkg/__init__.py": "def f(): pass\n",
        "pkg/mod.py": "class C: pass\n",
        "pkg/plain/mod.py": "class C: pass\n",
        "pkg/plain/sub/__init__.py": "",
        "script": "#!/usr/bin/env python3\ndef f(): pass\n",
        "plain/n.ipynb": notebook("def f():\n    def g(): pass\n"),
    },
    "a function around a class around a function": {
        "a.py": (
            "def f():\n    class C:\n        def m(self):\n"
            "            def g():\n                class D:\n"
            "                    def n(self): pass\n"
            "        class E:\n            def m(self): pass\n"
            "class F:\n    class G:\n        class H: pass\n"
            "        def n(self):\n            async def o(): pass\n"
            "    if x:\n        def p(self): pass\n"
            "h = [lambda: (lambda: 1)]\n"
        ),
    },
    "two functions of one name, each around one": {
        "a.py": (
            "def f():\n    def a(): pass\n"
            "def f():\n    def a(): pass\n    def b(): pass\n"
            "class C:\n    def m(self):\n        def a(): pass\n"
            "    def m(self):\n        def b(): pass\n"
            "class C:\n    def m(self):\n        def c(): pass\n"
        ),
    },
    "a class that has the name of the function around one": {
        "a.py": (
            "class f: pass\ndef f():\n    def a(): pass\n"
            "def g():\n    class g:\n        def g(self):\n            def g(): pass\n"
        ),
    },
    "an overload stub around a function": {
        "a.py": (
            "from typing import overload\n"
            "@overload\ndef f(x: int):\n    def a(): pass\n"
            "@overload\ndef f(x: str):\n    class B: pass\n"
            "def f(x): pass\n"
            "class C:\n    @overload\n    def m(self, x: int):\n"
            "        def c(): pass\n    def m(self, x): pass\n"
        ),
    },
    "a function around one under another language's name": {
        "Core.cs": "namespace Util { class f { void g() {} } class C { void m() {} } }\n",
        "Core/Util.py": (
            "def f():\n    def a(): pass\n"
            "class C:\n    def m(self):\n        def b(): pass\n"
        ),
    },
    "definitions the parser recovered": {
        "a.py": (
            "def ():\n    def a(): pass\n"
            "class C:\n    def ():\n        def b(): pass\n"
            "    def (self):\n        class D: pass\n"
            "class :\n    def e(self):\n        def f(): pass\n"
        ),
        "b.py": "def anonymous_1_0():\n    def a(): pass\ndef (:\n    def b(): pass\n",
        "c.py": "x = (\ndef f(:\n    def g(): pass\n  class H(\n    def i(self): pass\n",
    },
    "one name for a method and a module": {
        "a/__init__.py": "class b:\n    def f(self):\n        def g(): pass\n",
        "a/b.py": "def f():\n    def g(): pass\n",
        "a/b/f.py": "def g():\n    def h(): pass\n",
    },
}


class _Recording(_StatefulIngestor):
    """The graph store, which also counts each call that says what contains a
    definition."""

    def __init__(self) -> None:
        super().__init__()
        self.containing: Counter[_Edge] = Counter()

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        if rel_type in _CONTAINING:
            assert properties is None
            self.containing[(from_spec, rel_type, to_spec)] += 1
        super().ensure_relationship_batch(from_spec, rel_type, to_spec, properties)


def _written(repo: Path, files: Files) -> None:
    for rel, data in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())


class _Run(NamedTuple):
    """A repository indexed with Python under the preview, and its graph."""

    updater: GraphUpdater
    store: _Recording


def _indexed(
    root: Path, files: Files, store: _Recording | None = None, *, force: bool = True
) -> _Run:
    """`files` written in the repository of `root`, and it indexed into
    `store`."""
    repo = root / "repo"
    _written(repo, files)
    store = _Recording() if store is None else store
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=root / "state",
        index_engine=index_engine.parse_index_engine(f"{PYTHON}=rust"),
    )
    updater.run(force=force)
    return _Run(updater, store)


def _by_engine(run: _Run) -> dict[str, Counter[_Edge]]:
    """The engine's relationship rows of each file."""
    index = run.updater.python_engine_index
    assert index is not None
    found = {}
    for file in index.files:
        assert not any(link.properties for link in file.relationships)
        contained = [link.end[2] for link in file.relationships]
        assert contained == [row.qualified_name for row in file.rows]
        found[file.path] = Counter(
            (link.start, str(link.rel_type), link.end) for link in file.relationships
        )
    return found


def _by_python(run: _Run) -> dict[str, Counter[_Edge]]:
    """The calls that say what contains a definition of each file."""
    path_of = {
        node: properties.get(cs.KEY_PATH)
        for node, properties in run.store.nodes.items()
    }
    found: dict[str, Counter[_Edge]] = {}
    for edge, times in run.store.containing.items():
        label, _key, name = edge[2]
        path = str(path_of[(str(label), name)])
        found.setdefault(path, Counter())[edge] += times
    return found


def _apart(run: _Run, reparsed: set[str] | None = None) -> list[str]:
    """Where the two differ, of the files `reparsed` or every one: together, as
    two files can come to one name."""
    engine, python = _by_engine(run), _by_python(run)
    paths = engine.keys() if reparsed is None else reparsed
    mine: Counter[_Edge] = Counter()
    theirs: Counter[_Edge] = Counter()
    for path in paths:
        mine.update(engine[path])
        theirs.update(python.get(path, Counter()))
    return [f"-{edge}" for edge in (theirs - mine)] + [
        f"+{edge}" for edge in (mine - theirs)
    ]


def _assert_same(run: _Run, reparsed: set[str] | None = None) -> None:
    apart = _apart(run, reparsed)
    assert not apart, f"{len(apart)} differ, - Python's, + the engine's:\n" + "\n".join(
        apart[:_SHOWN]
    )


def _parents(run: _Run, path: str) -> dict[str, str]:
    """What the engine says contains each definition of the file at `path`."""
    return {
        str(end[2]).removeprefix(f"{_PROJECT}."): str(start[2]).removeprefix(
            f"{_PROJECT}."
        )
        for start, _rel_type, end in _by_engine(run)[path]
    }


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    fold_beside_pass_2(monkeypatch)


@pytest.mark.parametrize("corner", CORNERS)
def test_each_corner_is_contained_as_python_has_it(corner: str, tmp_path: Path) -> None:
    _assert_same(_indexed(tmp_path, CORNERS[corner]))


@pytest.mark.parametrize("corner", FOLD_CORNERS)
def test_names_told_apart_are_contained_as_python_has_it(
    corner: str, tmp_path: Path
) -> None:
    _assert_same(_indexed(tmp_path, FOLD_CORNERS[corner]))


def test_generated_and_written_sources_are_contained_as_python_has_it(
    tmp_path: Path,
) -> None:
    rng = random.Random(_SEED)
    sources = generated_definition_sources(rng, _GENERATED)
    files: dict[str, str | bytes] = {
        f"g{number % 7}/m{number}.py": text for number, text in enumerate(sources)
    }
    files.update(
        (f"w{number % 5}/s/m{number}.py", text)
        for number, text in enumerate(written_snippets())
    )

    run = _indexed(tmp_path, files)

    _assert_same(run)
    edges = Counter(
        (str(start[0]), str(end[0]))
        for file in _by_engine(run).values()
        for start, _rel_type, end in file.elements()
    )
    for pair in (("Function", "Function"), ("Method", "Function"), ("Method", "Class")):
        assert edges[pair] > 10, edges


def test_a_sync_contains_what_it_reads_again_as_python_has_it(tmp_path: Path) -> None:
    before = {
        "pkg/__init__.py": "",
        "pkg/a.py": "class C:\n    def m(self): pass\n",
        "pkg/b.py": "def f():\n    def g(): pass\n",
        "gone.py": "def f(): pass\n",
    }
    after = {
        "pkg/a.py": "class C:\n    def m(self):\n        def g(): pass\n",
        "new/a.py": "def f():\n    class C: pass\n",
    }
    first = _indexed(tmp_path, before)
    first.store.containing.clear()
    (first.updater.repo_path / "gone.py").unlink()

    run = _indexed(tmp_path, after, first.store, force=False)

    _assert_same(run, set(after))
    assert _by_python(run).keys() == after.keys()
    assert _by_engine(run).keys() == {"pkg/__init__.py", "pkg/b.py", *after}


class TestWithLocalMethodsLeftOut:
    """`CGR_CAPTURE_LOCAL_DEFINITIONS=false`."""

    @pytest.fixture(autouse=True)
    def _left_out(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "CAPTURE_FUNCTION_LOCAL_DEFINITIONS", False)

    def test_the_methods_are_python_s(self, tmp_path: Path) -> None:
        run = _indexed(tmp_path, {"a.py": _LOCAL_CLASSES})

        _assert_same(run)
        assert _parents(run, "a.py") == {
            "a": _PROJECT,
            "a.A": "a",
            "a.A.m": "a.A",
            "a.f": "a",
            "a.f.B": "a.f",
            # Its method has no node.
            "a.f.B.m.g": "a",
        }

    def test_a_class_s_own_class_keeps_its_methods(self, tmp_path: Path) -> None:
        text = (
            "class A:\n    class B:\n        def m(self): pass\n"
            "    def n(self):\n        class C:\n            def o(self): pass\n"
        )

        parents = _parents(_indexed(tmp_path, {"a.py": text}), "a.py")

        assert parents["a.A.B.m"] == "a.A.B"
        assert parents["a.A.n.C"] == "a.A.n"
        assert "a.A.n.C.o" not in parents
