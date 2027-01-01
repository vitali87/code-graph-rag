"""Python definitions on the Rust engine against Python's pass 2.

docs/reports/PHASE4_PYTHON.md, step 4a: the engine reads every Python file of
a run and extracts what pass 2 registers from it: the Module, every function
the function pass names, and every class with its methods, each under the name
the file's registrations give it and with the properties pass 2 writes on its
node (`python_engine.python_read`). These tests index the same repository on
Python, record what the Module node pass, the function pass and the class
pass wrote, and hold the engine's rows to them node for node and key by key,
absent keys included: the corners of each rule (the strings that are
docstrings, `__all__` in each form, decorators and modifiers, parameter
shapes, overload stubs, second names, names declared twice, definitions in
every statement, recovered parses, other encodings, notebooks), every Python source the
tests write, and files generated from all those pieces. The rows are the same
on one thread, two and every core.

The engine's read leaves out what the file alone does not decide: a method
that overrides one of a base from outside the repository
(`KEY_OVERRIDES_EXTERNAL`), which the fold adds
(`test_python_engine_methods.py`), and the keys the run sets.
"""

from __future__ import annotations

import ast
import codecs
import hashlib
import random
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import pytest
from tree_sitter import Language

from codebase_rag import constants as cs
from codebase_rag import engine_frame, index_engine, parser_loader, python_engine
from codebase_rag import exceptions as ex
from codebase_rag.constants import ast_python
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.tests.python_engine_corpus import (
    generated_definition_sources,
    notebook,
    python_project,
    written_snippets,
)
from codebase_rag.types_defs import (
    PropertyDict,
    PropertyValue,
    PythonClaim,
    PythonDefinitionFile,
)
from codebase_rag.utils.path_utils import cached_relative_path
from evals.cgr_graph import _StatefulIngestor

PYTHON = cs.SupportedLanguage.PYTHON
_PROJECT = "demo"
_SHOWN = 20
_SEED = 3629
_GENERATED = 400
# What a key Python leaves off reads as, so a missing key differs from None.
_ABSENT = "<absent>"
_LABELS = frozenset(
    {
        cs.NodeLabel.MODULE,
        cs.NodeLabel.FUNCTION,
        cs.NodeLabel.METHOD,
        cs.NodeLabel.CLASS,
    }
)
# The passes of pass 2 the engine extracts: the Module node, the functions,
# and the classes with their methods.
_COVERED_PASSES = (
    "_ingest_module_node",
    "_ingest_all_functions",
    "_ingest_classes_and_methods",
)
# The keys the engine leaves to Python, as they are the file's or the run's
# (its paths, and a Module's flow and generator marks) or another file's.
_RUN_KEYS = frozenset(
    {
        cs.KEY_PATH,
        cs.KEY_ABSOLUTE_PATH,
        cs.KEY_FLOW_COVERED,
        cs.KEY_GENERATED,
        cs.KEY_GENERATOR,
        cs.KEY_OVERRIDES_EXTERNAL,
    }
)

# The corners of each rule, each a repository of its own.
CORNERS: dict[str, dict[str, str | bytes]] = {
    "a notebook": {
        "n.ipynb": notebook(
            "'''Module doc.'''\n__all__ = ['f']\n",
            "%%bash\ndef lost(): pass\n",
            "%load_ext x\n@dec\ndef f(a: int) -> int:\n    'F doc'\n    return a\n",
            "%%time\nclass C(B):\n    '''C doc.\n\n    !ls\n    '''\n"
            "    def m(self): !ls\n    def f(self): pass\n    n = f\n",
            "files = !ls\nif files:\n    !rm {files}\n    def f(): pass\n",
            "text = 'é'; f(\n",
        ),
        "one_string.ipynb": '{"cells": [{"cell_type": "code", "source": '
        '"def f():\\n  pass\\nclass C: pass"}], "nbformat": 4}',
        "only_prose.ipynb": notebook(),
    },
    "declarations": {
        "a.py": (
            '"""Module doc."""\n'
            "import functools\n\n\n"
            "def f(a: int, b='x', *args, c: str = 1, **kw) -> int:\n"
            '    """F doc."""\n    return 1\n\n\n'
            "async def g(a, /, b, *, d): pass\n"
            "h = lambda x: x\n\n\n"
            "@functools.cache\n@dec(1)\ndef decorated(): ...\n\n\n"
            "class A(Base, metaclass=M):\n    'A doc'\n\n"
            "    def m(self): return self\n\n"
            "    @staticmethod\n    def s(a): pass\n\n"
            "    @classmethod\n    async def c(cls): pass\n\n"
            "    @property\n    def p(self) -> 'A': pass\n\n"
            "    @p.setter\n    def p(self, value): pass\n\n"
            "    class Inner:\n        def deep(self): pass\n\n"
            "def generic[T: int](a: T) -> T: ...\n"
            "class Box[T]:\n    def get(self) -> T: ...\n"
        ),
        "empty.py": "",
        "comment.py": "# only a comment\n",
        "pkg/__init__.py": "from .inner import *\ndef in_package(): pass\n",
        "pkg/inner.pyi": "def stub(a: int) -> str: ...\nclass S: x: int\n",
    },
    "nesting": {
        "a.py": (
            "def outer():\n    def inner():\n        class Local:\n"
            "            def m(self):\n                def in_method(): pass\n"
            "        return Local\n    lambda: inner\n    return inner\n\n"
            "class C:\n    if x:\n        def conditional(self): pass\n"
            "    else:\n        def conditional(self): pass\n"
            "    for i in x:\n        def looped(self): pass\n"
            "    def m(self):\n        def helper(): pass\n"
            "        class InMethod:\n            def k(self): pass\n"
            "    class D:\n        class E:\n            def e(self): pass\n\n"
            "try:\n    def tried(): pass\nexcept E:\n    def tried(): pass\n"
            "else:\n    def orelse(): pass\nfinally:\n    def final(): pass\n"
            "with x:\n    class W: pass\nwhile x:\n    def w(): pass\n"
            "match x:\n    case 1:\n        def one(): pass\n"
            "    case _:\n        class Other: pass\n"
        ),
    },
    "names": {
        "twice.py": (
            "def f(): pass\ndef f(): pass\n"
            "class f: pass\nclass f:\n    def m(self): pass\n    def m(self): pass\n"
            "if x:\n    def g(): pass\nelse:\n    def g(): pass\n"
            "class g:\n    def g(self): pass\n"
            "class C: pass\ndef C(): pass\nclass C: pass\n"
            "class C:\n    def D(self): pass\n    class D: pass\n"
        ),
        "one_line.py": (
            "class A: pass; x = 1\n"
            "if 1: a = lambda: 0; b = 1\n"
            "class K:\n    def a(self): pass; b = 1\n"
        ),
        "wide.py": "def été(ñ: 'é'): pass\nclass Ünï:\n    def ß(self): pass\n",
    },
    "docstrings": {
        "a.py": (
            "'one' \"two\"\n"
            "def raw(): r'a\\d'\n"
            "def bytes_(): b'no'\n"
            "def formatted(): f'no {x}'\n"
            "def template(): t'no {x}'\n"
            "def escaped(): 'tab\\t \\x41 \\101 \\u00e9 \\U0001F600 \\N{BULLET} \\q'\n"
            "def bad(): '\\N{NO SUCH NAME}'\n"
            "def short(): '\\x4'\n"
            "def surrogate(): '\\ud800'\n"
            "def continued(): 'a\\\nb'\n"
            "def upper(): R'x' U'y'\n"
            "def parens(): ('p')\n"
            "def called(): 'p'.strip()\n"
            "def empty(): ''\n"
            "def blank(): '   '\n"
            "def mixed(): 'a' f'b'\n"
            "def bytes_mixed(): 'a' b'b'\n"
            'def spanning():\n    """\n\n      A.\n\n    B.\n    """\n'
            "def later():\n    x = 1\n    'no'\n"
            "def commented():\n    # c\n    'yes'\n"
            "def joined(): 'a' + 'b'\n"
            "def tupled(): 'a', 'b'\n"
            "def two(): 'a'; 'b'\n"
            "class Doc:\n    'class doc'\n    x = 1\n"
            "class NoDoc:\n    x = 1\n    'attribute doc'\n"
        ),
        "crlf.py": "'''Doc\r\n  more\r\n'''\r\ndef f():\r\n    '''In\r\n    f'''\r\n",
        "late.py": "import x\n'not the module doc'\n",
        "future.py": "# coding: utf-8\n\n\n'the doc'\nfrom __future__ import annotations\n",
    },
    "overloads": {
        "a.py": (
            "import typing\nimport typing as t\n"
            "from typing import overload, overload as o\n"
            "@overload\ndef f(a: int) -> int: ...\n"
            "@typing.overload\ndef f(a: str) -> str: ...\n"
            "@t.overload\ndef f(a: bytes) -> bytes: ...\n"
            "@o\ndef f(a: list) -> list: ...\n"
            "def f(a): return a\n"
            "@overload\ndef alone(a: int) -> int: ...\n"
            "@overload\ndef alone(a: str) -> str: ...\n"
            "class C:\n    @overload\n    def m(self, a: int): ...\n"
            "    @overload\n    def m(self, a: str): ...\n"
            "    def m(self, a): pass\n"
            "    @overload\n    @staticmethod\n    def s(a: int): ...\n"
            "    @staticmethod\n    def s(a): pass\n"
            "if x:\n    @overload\n    def g(a: int): ...\n"
            "    def g(a): pass\n"
        ),
        "not_typings.py": (
            "from mylib import overload\n@overload\ndef f(a: int): ...\n"
            "def f(a): pass\n"
        ),
        "stub.pyi": (
            "from typing import overload\n@overload\ndef f(a: int) -> int: ...\n"
            "@overload\ndef f(a: str) -> str: ...\n"
        ),
    },
    "aliases": {
        "a.py": (
            "class C:\n    def _get(self): pass\n    def _set(self, v): pass\n"
            "    size = property(_get, _set)\n    get = _get\n"
            "    first = second = _get\n    _get = staticmethod(_get)\n"
            "    x = 1\n    y: int = 2\n    z: str\n"
            "    a, b = _get, _set\n    (c, d) = 1, 2\n    [e, *rest] = [1]\n"
            "    import os\n    from sys import path as p, argv\n"
            "    for i in range(3): w = i\n    with x as opened: pass\n"
            "    try: pass\n    except E as err: pass\n"
            "    class Inner: pass\n    del x\n    x = _set\n"
            "    if (walrus := 1): pass\n    type T = int\n"
            "    match x:\n        case Foo(captured): pass\n"
            "        case {**more}: pass\n"
            "    _set = functools.wraps(_get)(_set)\n"
            "class E:\n    def run(self): pass\n    run = run\n"
            "    def run(self): pass\n    go = run\n    run = 1\n"
        ),
    },
    "exports": {
        "listed.py": (
            "__all__ = ['f', 'C']\n__all__ += ['g']\n__all__.append('h')\n"
            "__all__.extend(('i', '_j'))\n"
            "def f(): pass\ndef g(): pass\ndef h(): pass\ndef i(): pass\n"
            "def _j(): pass\ndef k(): pass\n"
            "class C:\n    def m(self): pass\n    def _p(self): pass\n"
            "class D:\n    def f(self): pass\n"
        ),
        "computed.py": (
            "__all__ = [n for n in dir()]\ndef f(): pass\ndef _g(): pass\n"
        ),
        "starred.py": (
            "from . import listed\n__all__ = [*listed.__all__, 'f']\n"
            "def f(): pass\ndef g(): pass\n"
        ),
        "annotated.py": "__all__: list[str] = ['f']\ndef f(): pass\ndef g(): pass\n",
        "unlisted.py": (
            "def f(): pass\ndef _g(): pass\ndef __h__(): pass\n"
            "class _P:\n    def m(self): pass\n    def __init__(self): pass\n"
            "class Q:\n    def _m(self): pass\n    def __priv(self): pass\n"
        ),
        "in_branch.py": (
            "if x:\n    __all__ = ['f']\nelse:\n    __all__ = ['g']\n"
            "def f(): pass\ndef g(): pass\ndef h(): pass\n"
        ),
        "escaped.py": (
            "__all__ = ['\\x66', 'g' 'h', r'i', b'j']\n"
            "def f(): pass\ndef gh(): pass\ndef i(): pass\ndef j(): pass\n"
        ),
    },
    "type_checking": {
        "a.py": (
            "if TYPE_CHECKING:\n    class A: pass\n    if x:\n"
            "        class B:\n            class C: pass\n"
            "    else:\n        class D: pass\nelse:\n    class E: pass\n"
            "if typing.TYPE_CHECKING:\n    def f():\n        class F: pass\n"
            "elif y:\n    class G: pass\n"
            "if not TYPE_CHECKING:\n    class H: pass\n"
            "if x:\n    pass\nelif TYPE_CHECKING:\n    class I: pass\n"
            "if (TYPE_CHECKING):\n    class J: pass\n"
            "if TYPE_CHECKING and x:\n    class K: pass\n"
            "if TYPE_CHECKING: L = type('L', (), {})\n"
            "if TYPE_CHECKING.x:\n    class M: pass\n"
        ),
    },
    "decorators": {
        "a.py": (
            "@a.b.c\n@d(e=1)\n@ f\n@g[0]\n@(yield_)\n@lambda x: x\n"
            "def many(): pass\n"
            "@a  # why\n\n@b\n# between\nclass C:\n"
            "    @x.setter\n    def x(self, v): pass\n"
            "    @functools.cached_property\n    def y(self): pass\n"
            "    @abc.abstractmethod\n    async def z(self): pass\n"
            "@app.route(\n    '/x',\n    methods=['GET'],\n)\n"
            "async def handler(request): pass\n"
        ),
    },
    "parameters": {
        "a.py": (
            "def a(x, y=1, *, z): pass\ndef b(x: int, y: 'T' = 1, *a: int, **k: str): pass\n"
            "def c(x, /, y, *, z=1): pass\ndef d(\n    x,  # first\n    y: int,\n): pass\n"
            "def e(*, x): pass\ndef f(*args): pass\ndef g(**kw): pass\n"
            "def h(self, x: Callable[[int], str] = lambda a: 1): pass\n"
            "def i(x: int | None = None) -> dict[str,  int]: pass\n"
            "def j((a, b), c): pass\n"
            "class C:\n    def m(self, x: int): pass\n    def n(): pass\n"
            "    @staticmethod\n    def s(x: int): pass\n"
            "    @classmethod\n    def k(cls, x: int): pass\n"
        ),
    },
    "recovered": {
        "a.py": (
            "def (a):\n    pass\nclass :\n    def m(self): pass\n"
            "def ok(): pass\ndef broken(a:\n    pass\n"
            "class K(\n    def q(self): pass\n"
        ),
        "b.py": "x = (\n    def f(): pass\n)\nfoo(class A: pass)\n",
        "c.py": "class A:\ndef f(): pass\n  def g(): pass\n",
        "d.py": "print 'x'\nexec 'y' in z\ndef old(a, (b, c)): pass\n",
        "e.py": (
            b"# caf\xc3\xa9\n'''Doc \xff\xfe.'''\ndef f\xc3\xa9(): pass\ndef g(a\xff): pass\n"
        ),
        "open.py": "'text'\n'''\\ \\u\\1",
        "f.py": b"def nul(): 'a\x00b'\nx = '\x00'\nclass C: pass\n",
    },
    "encodings": {
        "latin.py": "# coding: latin-1\ndef caf\u00e9(): 'd\u00e9j\u00e0'\n".encode(
            "latin-1"
        ),
        "bom.py": codecs.BOM_UTF8 + "'doc \u00e9'\ndef f(): pass\n".encode(),
        "sjis.py": "# -*- coding: shift_jis -*-\ndef f(): '\u65e5\u672c'\n".encode(
            "shift_jis"
        ),
        "unknown.py": b"# coding: no-such\ndef f(): 'x'\n",
        "wide.py": codecs.BOM_UTF16_LE + "def f(): pass\n".encode("utf-16-le"),
        "utf7.py": b"# coding: utf-7\ndef f(): '+AOk-'\n",
        "form_feed.py": "\x0cdef f():\n    '''a\x0cb'''\n\x0c\ndef g(): pass\n",
        "tabs.py": "class C:\n\tdef m(self):\n\t\t'''a\n\t\tb'''\n\t\tpass\n",
    },
}


def _typed(value: PropertyValue) -> tuple[str, PropertyValue]:
    # `True == 1` in Python: the type is part of what the row writes.
    return type(value).__name__, value


class _CoveredStore(_StatefulIngestor):
    """The graph store, which also keeps, for each node the covered passes
    write, what they wrote, merged as the store merges it."""

    def __init__(self) -> None:
        super().__init__()
        self.covering = False
        self.covered: dict[tuple[str, str], PropertyDict] = {}

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        if self.covering and label in _LABELS:
            node = (str(label), str(properties[cs.KEY_QUALIFIED_NAME]))
            self.covered.setdefault(node, {}).update(properties)
        super().ensure_node_batch(label, properties)


def _marking[**P, R](store: _CoveredStore, original: Callable[P, R]) -> Callable[P, R]:
    """`original`, marking what it writes as the covered passes'."""

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        store.covering = True
        try:
            return original(*args, **kwargs)
        finally:
            store.covering = False

    return run


@contextmanager
def _covering(store: _CoveredStore) -> Generator[None]:
    """Mark what the covered passes write, while the block runs."""
    with pytest.MonkeyPatch.context() as patch:
        for name in _COVERED_PASSES:
            patch.setattr(
                DefinitionProcessor,
                name,
                _marking(store, getattr(DefinitionProcessor, name)),
            )
        yield


def _updater(
    repo: Path, state: Path, store: _StatefulIngestor, selection: str
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=state,
        index_engine=parse_index_engine(selection),
    )


class Read:
    """A repository Python indexed: what its covered passes wrote on each
    Python node, and the files the engine reads, in the order the run parsed
    them, under the module names it gave them."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        store = _CoveredStore()
        updater = _updater(repo, scratch / "state", store, PYTHON)
        with _covering(store):
            updater.run(force=True)
        self.python = store.covered
        modules = {
            path: module_qn
            for module_qn, path in updater.factory.definition_processor.module_qn_to_file_path.items()
        }
        self.claims = [
            PythonClaim(cached_relative_path(path, repo).as_posix(), modules[path])
            for path, language in updater._parsed_files
            if language == PYTHON and path in modules
        ]
        self.repo = repo

    def files(self) -> list[PythonDefinitionFile | None]:
        project = python_project(self.repo, _PROJECT)
        return python_engine.python_read(self.repo, self.claims, project)

    def engine(self) -> dict[tuple[str, str], PropertyDict]:
        return {
            (str(row.label), row.qualified_name): row.properties
            for file in self.files()
            if file is not None
            for row in file.rows
        }


def _differences(
    python: Mapping[tuple[str, str], PropertyDict],
    engine: Mapping[tuple[str, str], PropertyDict],
) -> list[str]:
    differences = [f"-{node}" for node in sorted(set(python) - set(engine))]
    differences += [f"+{node}" for node in sorted(set(engine) - set(python))]
    for node in sorted(set(python) & set(engine)):
        written, read = python[node], engine[node]
        if carried := set(read) & _RUN_KEYS:
            differences.append(f"{node} carries the run's {sorted(carried)}")
        for key in sorted((set(written) | set(read)) - _RUN_KEYS):
            expected = _typed(written.get(key, _ABSENT))
            found = _typed(read.get(key, _ABSENT))
            if expected != found:
                differences.append(f"{node} {key}: - {expected!r} + {found!r}")
    return differences


def _assert_same(read: Read) -> int:
    engine = read.engine()
    differences = _differences(read.python, engine)
    assert not differences, (
        f"{len(differences)} differences, - Python's, + the engine's:\n"
        + "\n".join(differences[:_SHOWN])
    )
    return len(engine)


def _repo(root: Path, files: Mapping[str, str | bytes]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_bytes(data.encode(cs.ENCODING_UTF8))
    return root


def _generated() -> Iterator[tuple[str, str]]:
    sources = generated_definition_sources(random.Random(_SEED), _GENERATED)
    for index, text in enumerate(sources):
        if index % 5:
            yield f"g{index:04d}/g.py", text
        else:
            yield f"g{index:04d}/g.ipynb", notebook("%time\n", text, text)


def _written() -> Iterator[tuple[str, str]]:
    for index, text in enumerate(written_snippets()):
        yield f"s{index:04d}/s.py", text


class TestTheEnginesDefinitionsArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", CORNERS[corner])

        assert _assert_same(Read(repo, tmp_path)) > len(CORNERS[corner])

    def test_on_generated_files(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", dict(_generated()))

        assert _assert_same(Read(repo, tmp_path)) > 2000

    def test_on_every_python_source_the_tests_write(self, tmp_path: Path) -> None:
        files = dict(_written())
        repo = _repo(tmp_path / "repo", files)

        rows = _assert_same(Read(repo, tmp_path))

        # The corpus must not shrink unnoticed.
        assert len(files) > 1500
        assert rows > 6000


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Read:
    root = tmp_path_factory.mktemp("python_props")
    files: dict[str, str | bytes] = dict(_generated())
    files.update(
        (f"c_{corner}/{rel}", data)
        for corner, corner_files in CORNERS.items()
        for rel, data in corner_files.items()
    )
    return Read(_repo(root / "repo", files), root)


def _files_on(read: Read, threads: int) -> list[PythonDefinitionFile | None]:
    made = engine_frame.new_engine(threads)
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_frame, "engine", lambda: made)
        return read.files()


class TestTheReadIsTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(self, corpus: Read) -> None:
        one = _files_on(corpus, 1)

        assert sum(len(file.rows) for file in one if file is not None) > 2000
        assert _files_on(corpus, 2) == one
        assert _files_on(corpus, 0) == one

    def test_each_file_carries_the_md5_of_the_bytes_read(self, corpus: Read) -> None:
        for claim, file in zip(corpus.claims, corpus.files(), strict=True):
            assert file is not None
            data = (corpus.repo / claim.path).read_bytes()
            assert (file.path, file.digest) == (
                claim.path,
                hashlib.md5(data, usedforsecurity=False).hexdigest(),
            )

    def test_a_file_that_cannot_be_read_reads_as_none(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", {"a.py": "def f(): pass\n"})
        claims = [
            PythonClaim("a.py", f"{_PROJECT}.a"),
            PythonClaim("gone.py", f"{_PROJECT}.gone"),
        ]

        found = python_engine.python_read(repo, claims, python_project(repo, _PROJECT))

        assert [file is None for file in found] == [False, True]


class TestTheRulesAreTheSameText:
    def test_the_modifiers_query_is_the_one_python_compiles(self) -> None:
        _names, highlights = _made().PYTHON_DEFINITION_NAMES

        assert highlights == parser_loader._highlights_source(PYTHON)

    def test_the_rows_carry_the_graphs_names(self) -> None:
        names, _highlights = _made().PYTHON_DEFINITION_NAMES

        assert dict(names) == {name: getattr(cs, name) for name, _value in names}

    def test_every_node_kind_and_field_ast_python_names_is_the_engines(self) -> None:
        # Each value `constants/ast_python.py` names that the grammar has as
        # a named node kind, a token or a field is one of the engine's.
        package = pytest.importorskip("tree_sitter_python")
        grammar = Language(package.language())
        made = _made()
        kinds, tokens, fields = set(), set(), set()
        for name in _module_names():
            for value in _string_values(name):
                kind = grammar.id_for_node_kind(value, True)
                # `expression` is the grammar's name for a choice of kinds,
                # which no node has; the constants name a field by it.
                if kind and not grammar.node_kind_is_supertype(kind):
                    kinds.add(value)
                elif name.startswith("TS_") and grammar.id_for_node_kind(value, False):
                    tokens.add(value)
                if grammar.field_id_for_name(value):
                    fields.add(value)

        assert len(kinds) > 60
        assert len(fields) > 10
        assert kinds <= set(made.PYTHON_NODE_KINDS)
        assert tokens <= set(made.PYTHON_TOKENS)
        assert fields <= set(made.PYTHON_FIELDS)


def _made() -> engine_frame.EngineHandle:
    made = engine_frame.engine()
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    return made


def _module_names() -> list[str]:
    """The names `constants/ast_python.py` assigns, its imports left out."""
    tree = ast.parse(Path(ast_python.__file__).read_text(encoding=cs.ENCODING_UTF8))
    return [
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    ]


def _string_values(name: str) -> list[str]:
    """The strings `ast_python` binds `name` to: itself, or a collection's."""
    value = getattr(ast_python, name)
    if isinstance(value, str):
        return [value]
    if isinstance(value, frozenset | set | tuple | list):
        return [item for item in value if isinstance(item, str)]
    return []


def _index(
    repo: Path, scratch: Path, selection: str
) -> tuple[GraphUpdater, _StatefulIngestor]:
    store = _StatefulIngestor()
    updater = _updater(repo, scratch, store, selection)
    updater.run(force=True)
    return updater, store


def _nodes(store: _StatefulIngestor) -> dict[tuple[str, str], PropertyDict]:
    """The store's nodes but the time each run synced at."""
    return {
        (label, str(uid)): {
            key: value for key, value in props.items() if key != cs.KEY_LAST_SYNCED_AT
        }
        for (label, uid), props in store.nodes.items()
    }


class TestThePreviewReadsBesidePass2:
    def test_a_run_under_the_preview_keeps_the_engines_read_and_writes_pythons(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = {
            f"c_{corner}/{rel}": data
            for corner, corner_files in CORNERS.items()
            for rel, data in corner_files.items()
        }
        repo = _repo(tmp_path / "repo", files)
        python_run, python_store = _index(repo, tmp_path / "python", PYTHON)
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))

        preview_run, preview_store = _index(
            repo, tmp_path / "preview", f"{PYTHON}=rust"
        )

        assert python_run.python_engine_index is None
        index = preview_run.python_engine_index
        assert index is not None
        assert {file.path for file in index.files} == set(files)
        assert not index.unreadable
        assert _nodes(preview_store) == _nodes(python_store)
        assert preview_store.edge_props == python_store.edge_props

    def test_an_extension_without_it_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", lambda: None)

        with pytest.raises(RuntimeError, match="holds no Python engine") as raised:
            python_engine.python_read(tmp_path, [], python_project(tmp_path))

        assert str(raised.value) == ex.PYTHON_ENGINE_MISSING
