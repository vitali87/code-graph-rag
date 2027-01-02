"""The run's own tables as the Rust engine's fold of Python fills them, against
what pass 2 fills them with.

docs/reports/PHASE4_PYTHON.md, step 4d: once the engine alone reads Python
files, `python_hand_back.hand_back` fills every table the passes after stage 6
read of them. These tests index Python repositories with Python under the
preview, keep what pass 2 has filled when the fold is made, fill a fresh
updater's tables from the fold and hold the two to each other, table by table
and in order where a table is read in one. What the registry says is read as an
attribute is compared once stage 6 has decided it.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import python_hand_back
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from codebase_rag.tests.python_engine_corpus import (
    generated_definition_sources,
    generated_fact_sources,
    notebook,
    written_snippets,
)
from codebase_rag.tests.test_python_engine_fold import _indexed
from codebase_rag.types_defs import PythonIndexParts
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "proj"
_SEED = 20270102
_GENERATED = 150
_SHOWN = 20

type _Files = Mapping[str, str]
# A table as it is compared, each entry spelled out: a list where its order is
# read, else by key.
type _Table = list[str] | dict[str, str]
type _Tables = dict[str, _Table]

CORNERS: dict[str, _Files] = {
    "names": {
        "a.py": (
            "def f(): pass\ndef f(): pass\nclass f: pass\n"
            "class C:\n    def m(self): pass\n    def m(self): pass\n"
            "class C:\n    class D:\n        def m(self): pass\n"
            "def g():\n    def h(): pass\n    class K:\n        def h(self): pass\n"
            "(lambda: 1)()\nx = lambda: (lambda: 2)\n"
        ),
        "a/__init__.py": "def C(): pass\n",
        "b.py": "",
    },
    "three files that ask for one name": {
        "a.py": "def f(): pass\n",
        "a.py.py": "def f(): pass\n",
        "a/__init__.py": "def f(): pass\n",
    },
    "a nameless function": {"a.py": "def (x): pass\nclass C:\n    def (y): pass\n"},
    "marks": {
        "a.py": (
            "import abc\nfrom abc import abstractmethod\n"
            "class C(abc.ABC):\n"
            "    @property\n    def p(self): pass\n"
            "    @p.setter\n    def p(self, v): pass\n"
            "    @p.deleter\n    def p(self): pass\n"
            "    @x.p.getter\n    def p(self): pass\n"
            "    @p.setter\n    def q(self, v): pass\n"
            "    @abstractmethod\n    def a(self): pass\n"
            "    @abc.abstractmethod\n    def b(self): pass\n"
            "    @staticmethod\n    def s(): pass\n"
            "    @Lazy\n    def z(self): pass\n"
            "    run = a\n    go = run = b\n    none = None\n    a2 = b2 = 1\n"
            "class Lazy:\n    def __get__(self, o, t): pass\n"
            "@property\ndef p(): pass\n@abstractmethod\ndef q(): pass\n"
        ),
    },
    "called parameters": {
        "a.py": (
            "def f(a, b, *c, d=1, **e):\n    a(); d(); e()\n"
            "    def g(b): b()\n"
            "class C:\n"
            "    def m(self, cb, x): cb(); x.y()\n"
            "    @classmethod\n    def n(cls, cb): return cb()\n"
            "    @staticmethod\n    def o(self, cb): self(); cb()\n"
            "    def q(self, cb):\n        cb = 1\n        cb()\n"
        ),
    },
    "stubs": {
        "a.py": (
            "from typing import overload\n"
            "@overload\ndef f(a: int): ...\n@overload\ndef f(a: str): ...\n"
            "def f(a): pass\n"
            "class C:\n    @overload\n    def m(self): ...\n    def m(self, a=1): pass\n"
        ),
        "b.py": "from typing import overload\n@overload\ndef f(): ...\n",
    },
    "bases": {
        "a.py": (
            "from b import Base, other as O\nimport b\n"
            "class A: pass\nclass B(A, Base, b.Base, O.K, unknown, metaclass=M): pass\n"
            "class C(B, *args, B): pass\n"
            "def f():\n    class D(A): pass\n    class A: pass\n    class E(A): pass\n"
        ),
        "b.py": "class Base: pass\nclass other:\n    class K(Base): pass\n",
    },
    "imports": {
        "pkg/__init__.py": (
            "from .b import *\nfrom . import b as c\nimport pkg.b, os.path as p\n"
            "__all__ = ['x', 'b']\n"
        ),
        "pkg/b.py": (
            "try:\n    import json\nexcept ImportError:\n    import simplejson as json\n"
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from pkg import c\n"
            "def f():\n    from pkg import c, x\n    import os\n"
            "import os\nx = os\nfrom x import *\n"
        ),
        "pkg/c.py": "x = 1\n",
    },
    "routes": {
        "a.py": (
            "@app.get('/x')\ndef f(): pass\n"
            "class V:\n    @app.route('/y', methods=['POST'])\n    def g(self): pass\n"
            "    @other\n    def h(self): pass\n"
            "@app.get('/z')\nclass W: pass\n"
        ),
    },
    "a notebook": {
        "a.ipynb": notebook(
            "import os\ndef f(cb): cb()\n", "%time\nclass C(D): pass\n"
        ),
        "a.py": "import a\n",
    },
    "deeper than Python reads": {
        "a.py": "import os\n" + "x = " + "(" * 3000 + "1" + ")" * 3000 + "\n",
    },
}


class _Run(NamedTuple):
    """What pass 2 filled when the fold was made, the methods stage 6 said are
    read as attributes, and the tables the fold fills."""

    python: _Tables
    engine: _Tables
    parts: PythonIndexParts


def _tables(updater: GraphUpdater) -> _Tables:
    """Every table the definition pass fills of the repository's files, but
    the marks stage 6 adds to."""
    registry = updater.function_registry
    definitions = updater.factory.definition_processor
    imports = updater.factory.import_processor
    tables: _Tables = {
        "modules": _entries(definitions.module_qn_to_file_path),
        "locations": _entries(definitions.function_locations),
        "class modules": _entries(definitions.class_owner_module),
        "overloads": _entries(definitions.folded_overloads),
        "bases": _entries(definitions.class_inheritance),
        "simple names": {
            name: _spelled(set(held))
            for name, held in updater.simple_name_lookup.items()
            if held
        },
        "duplicates": _entries(registry._duplicates),
        "variant columns": _entries(registry._variant_columns),
        "variant origins": _entries(registry._variant_origins),
        "languages": _entries(registry._languages),
        "abstract": _names(registry._abstracts),
        "accessors": _entries(registry._python_accessors),
        "called parameters": _entries(registry._callable_params),
        "aliases": _entries(registry._member_aliases),
        "aliases by target": _entries(registry._aliases_by_target),
        "alias holders": _entries(registry._alias_holders),
        "other members": _entries(registry._non_method_members),
        "holders of other members": _entries(registry._non_method_holders),
        "import sites": _entries(
            {name: sites for name, sites in imports._import_sites.items() if sites}
        ),
        "site writers": _entries(imports._import_site_writers),
        "conditional": _entries(imports.conditional_imports),
        "binding order": _entries(imports.python_binding_order),
        "rebinds": _entries(imports.python_import_rebinds),
        "__all__": _entries(imports.python_module_all),
        "runtime": _entries(imports.python_runtime_export_states),
        "runtime names": _entries(imports.python_runtime_exports),
        "deferred modules": _names(imports._python_deferred_modules),
        "imports": _entries(imports.import_mapping),
        "definitions": [_spelled(found) for found in registry.items()],
        "deferred bases": [_spelled(base) for base in definitions.deferred_inherits],
        "handlers": [_spelled(found) for found in definitions.pending_endpoints],
    }
    return tables


def _entries[Key, Value](table: Mapping[Key, Value]) -> dict[str, str]:
    return {_spelled(key): _spelled(value) for key, value in table.items()}


def _names(names: Iterable[str]) -> list[str]:
    return sorted(names)


def _spelled[Value](value: Value) -> str:
    """`value` as text, a set's members sorted and a dict's as they stand."""
    if isinstance(value, set | frozenset):
        return f"{{{', '.join(sorted(map(_spelled, value)))}}}"
    if isinstance(value, dict):
        pairs = (f"{_spelled(key)}: {_spelled(held)}" for key, held in value.items())
        return f"{{{', '.join(pairs)}}}"
    return repr(value)


def _attributes(updater: GraphUpdater) -> _Tables:
    registry = updater.function_registry
    return {
        "attributes": _names(registry._properties),
        "their names": _names(registry._property_names),
    }


def _fresh(updater: GraphUpdater, state: Path) -> GraphUpdater:
    """An updater of the same repository that has read nothing."""
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=updater.repo_path,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=state,
    )


def _filled(updater: GraphUpdater, state: Path) -> GraphUpdater:
    """A fresh updater whose tables the fold of `updater` fills."""
    parts = updater.python_engine_index
    assert parts is not None
    fresh = _fresh(updater, state)
    _fill(fresh, parts, {file.path for file in parts.files})
    return fresh


def _fill(updater: GraphUpdater, parts: PythonIndexParts, reparsed: set[str]) -> None:
    python_hand_back.hand_back(
        parts,
        reparsed,
        python_hand_back.PythonTables(
            repo_path=updater.repo_path,
            registry=updater.function_registry,
            definitions=updater.factory.definition_processor,
            imports=updater.factory.import_processor,
            held=(),
        ),
    )


def _run(root: Path, files: _Files) -> _Run:
    """`files` indexed with Python under the preview, pass 2's tables kept when
    the fold is made and a fresh updater's filled from it."""
    updater, python = _index(root, files)
    fresh = _filled(updater, root / "fresh")
    parts = updater.python_engine_index
    assert parts is not None
    return _Run(python, {**_tables(fresh), **_attributes(fresh)}, parts)


def _index(root: Path, files: _Files) -> tuple[GraphUpdater, _Tables]:
    for path, text in files.items():
        (root / "repo" / path).parent.mkdir(parents=True, exist_ok=True)
        (root / "repo" / path).write_bytes(text.encode(cs.ENCODING_UTF8))
    python: _Tables = {}
    folded: list[GraphUpdater] = []
    with pytest.MonkeyPatch.context() as patch:
        _keep_what_pass_2_fills(patch, python, folded)
        _indexed(root / "repo", root / "state", _StatefulIngestor(), force=True)
    return folded[0], python


def _keep_what_pass_2_fills(
    patch: pytest.MonkeyPatch, python: _Tables, folded: list[GraphUpdater]
) -> None:
    fold: Callable[[GraphUpdater], None] = GraphUpdater._hand_back_python_index
    resolve = DefinitionProcessor.resolve_python_properties

    def keep(self: GraphUpdater) -> None:
        fold(self)
        python.update(_tables(self))
        folded.append(self)

    def decide(self: DefinitionProcessor) -> None:
        resolve(self)
        python.update(_attributes(folded[0]))

    patch.setattr(GraphUpdater, "_hand_back_python_index", keep)
    patch.setattr(DefinitionProcessor, "resolve_python_properties", decide)


def _entries_apart(name: str, python: _Table, engine: _Table) -> list[str]:
    """Where two tables differ, entry by entry."""
    if python == engine:
        return []
    if isinstance(python, dict) and isinstance(engine, dict):
        return [
            f"{name}[{key}]: - {python.get(key)}\n  + {engine.get(key)}"
            for key in sorted(python.keys() | engine.keys())
            if python.get(key) != engine.get(key)
        ]
    if isinstance(python, list) and isinstance(engine, list):
        apart = [
            f"{name}[{at}]: - {expected}\n  + {found}"
            for at, (expected, found) in enumerate(zip(python, engine, strict=False))
            if expected != found
        ]
        if len(python) != len(engine):
            apart.append(f"{name}: - {len(python)} entries, + {len(engine)}")
        return apart
    return [f"{name}: - a {type(python).__name__}, + a {type(engine).__name__}"]


def _apart(run: _Run) -> list[str]:
    assert run.python.keys() == run.engine.keys()
    return [
        line
        for name, held in run.python.items()
        for line in _entries_apart(name, held, run.engine[name])
    ]


def _assert_same(run: _Run) -> None:
    apart = _apart(run)
    assert not apart, f"{len(apart)} differ, - pass 2's, + the engine's:\n" + "\n".join(
        apart[:_SHOWN]
    )


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    fold_beside_pass_2(monkeypatch)


@pytest.mark.parametrize("corner", CORNERS)
def test_the_engine_fills_what_pass_2_fills(corner: str, tmp_path: Path) -> None:
    _assert_same(_run(tmp_path, CORNERS[corner]))


def test_on_generated_and_written_sources(tmp_path: Path) -> None:
    rng = random.Random(_SEED)
    sources = [
        *generated_definition_sources(rng, _GENERATED),
        *generated_fact_sources(rng, _GENERATED),
        *written_snippets(),
    ]
    files = {f"g{n % 7}/m{n}.py": text for n, text in enumerate(sources)}

    run = _run(tmp_path, files)

    _assert_same(run)
    empty = [name for name, held in run.python.items() if not held]
    assert empty == ["variant origins"]


# What `CORNERS` holds, and the same modules with other things in them.
_EARLIER = {
    f"{corner.replace(' ', '_')}/{path}": text
    for corner, files in CORNERS.items()
    for path, text in files.items()
}
_LATER = dict(
    zip(
        [path for path in _EARLIER if path.endswith(cs.EXT_PY)],
        [text for path, text in _EARLIER.items() if path.endswith(cs.EXT_PY)][::-1],
        strict=True,
    )
)


def test_a_later_fold_takes_the_place_of_an_earlier_one(tmp_path: Path) -> None:
    earlier, _ = _index(tmp_path / "1", _EARLIER)
    later, _ = _index(tmp_path / "2", {**_EARLIER, **_LATER})
    first, second = earlier.python_engine_index, later.python_engine_index
    assert first is not None and second is not None
    expected = _fresh(later, tmp_path / "expected")
    _fill(expected, second, set())

    updater = _fresh(later, tmp_path / "state")
    _fill(updater, first, set())
    assert _apart(_Run(_tables(expected), _tables(updater), first))
    for _ in range(2):
        _fill(updater, second, set())

        # A name that both hold keeps its place in the registry.
        found, wanted = _tables(updater), _tables(expected)
        for tables in (found, wanted):
            tables["definitions"] = sorted(tables["definitions"])
        _assert_same(_Run(wanted, found, second))
        assert _attributes(updater) == _attributes(expected)


_UNMARKED = {
    "a.py": (
        "class C:\n    def p(self): pass\n    def q(self): pass\n"
        "    def r(self, cb): pass\n    s = None\n"
        "def f(cb): pass\n"
    )
}
_MARKED = {
    "a.py": (
        "class C:\n    @property\n    def p(self): pass\n"
        "    @abstractmethod\n    def q(self): pass\n"
        "    def r(self, cb): cb()\n    s = r\n"
        "def f(cb): cb()\n"
    )
}


def test_a_definition_that_stays_loses_the_marks_a_later_fold_has_not(
    tmp_path: Path,
) -> None:
    marked, _ = _index(tmp_path / "1", _MARKED)
    unmarked, _ = _index(tmp_path / "2", _UNMARKED)
    first, second = marked.python_engine_index, unmarked.python_engine_index
    assert first is not None and second is not None
    expected = _fresh(unmarked, tmp_path / "expected")
    _fill(expected, second, set())

    updater = _fresh(unmarked, tmp_path / "state")
    _fill(updater, first, set())
    marks = updater.function_registry
    assert marks.property_names() == {"p"}
    assert marks.is_abstract("proj.a.C.q")
    assert marks.callable_params("proj.a.f") == {"cb": 0}
    _fill(updater, second, set())

    _assert_same(_Run(_tables(expected), _tables(updater), second))
    assert marks.property_names() == set()
