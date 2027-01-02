"""Which Python methods are properties and which override the standard
library's, on the Rust engine against Python's passes.

docs/reports/PHASE4_PYTHON.md, step 4a: pass 2 marks a method with the name of
one a standard library class its own extends has (`KEY_OVERRIDES_EXTERNAL`,
`_method_override_context`), and stage 6 one a decorator makes an attribute of
(`KEY_IS_PROPERTY`, `resolve_python_properties`). These tests index
repositories with Python under the preview and hold both keys of the engine's
rows (`PythonIndexParts.files`) to the nodes Python wrote.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.py_stdlib import stdlib_class_members, stdlib_table
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from codebase_rag.tests.test_python_engine_reexports import Files, indexed
from codebase_rag.types_defs import PropertyDict
from evals.cgr_graph import _StatefulIngestor

PYTHON = cs.SupportedLanguage.PYTHON
_SEED = 5502
_GENERATED = 100
_LIBRARY_CLASSES = 250
_KEYS = (cs.KEY_OVERRIDES_EXTERNAL, cs.KEY_IS_PROPERTY)

_DESCRIPTORS = (
    "class Get:\n    def __get__(self, owner, kind): pass\n"
    "class Below(Get): pass\n"
    "class Called(Get):\n    def __call__(self): pass\n"
    "class Cached(cached_property): pass\n"
    "class Plain: pass\n"
    "class Loop(Round): pass\nclass Round(Loop): pass\n"
    "def property(function): return function\n"
)
_DECORATED = (
    "class A:\n"
    "    @property\n    def a(self): pass\n"
    "    @a.setter\n    def a(self, value): pass\n"
    "    @ functools . cached_property\n    def b(self): pass\n"
    "    @functools.cached_property(1)\n    def c(self): pass\n"
    "    @Get\n    def d(self): pass\n"
    "    @Below\n    def e(self): pass\n"
    "    @Called\n    def f(self): pass\n"
    "    @Cached\n    def g(self): pass\n"
    "    @Plain\n    def h(self): pass\n"
    "    @Loop\n    def i(self): pass\n"
    "    @named\n    @reify\n    def j(self): pass\n"
    "    @named\n    def k(self): pass\n"
    "    @d.Get\n    def l(self): pass\n"
    "    @property\n    class M: pass\n"
    "    def n(self):\n        @property\n        def o(): pass\n"
)

CORNERS: dict[str, Files] = {
    "each way to extend the library's classes": {
        "a.py": (
            "import builtins, textwrap, unittest as u\n"
            "from textwrap import TextWrapper as Wrapper\nfrom unittest.case import *\n"
            "class A(textwrap.TextWrapper):\n"
            "    def _wrap_chunks(self, chunks): pass\n    def other(self): pass\n"
            "class B(Wrapper):\n    def wrap(self): pass\n"
            "class C(u.TestCase):\n    def setUp(self): pass\n    def helper(self): pass\n"
            "class D(u.case.TestCase, A):\n    def setUp(self): pass\n"
            "class E(D):\n    def setUp(self): pass\n"
            "class F(TestCase):\n    def setUp(self): pass\n"
            "class G(builtins.dict):\n    def keys(self): pass\n"
            "class H(dict):\n    def keys(self): pass\n"
            "class I(u.TestCase):\n    class J:\n        def setUp(self): pass\n"
            "    def run(self):\n        def setUp(): pass\n"
            "    run_ = run\n"
        ),
    },
    "a module of the project with a library's name": {
        "cmd.py": "class Cmd:\n    def precmd(self): pass\n",
        "a/cmd.py": "class Cmd: pass\n",
        "a/b.py": (
            "import cmd\nfrom .cmd import Cmd\n"
            "class A(cmd.Cmd):\n    def precmd(self): pass\n"
            "class B(Cmd):\n    def precmd(self): pass\n"
            "    @property\n    def prompt(self): pass\n"
        ),
    },
    "a decorator of each kind": {
        "a.py": (
            "import functools\nfrom pyramid.decorator import reify\nimport d\n"
            "from d import Get, Below, Called, Cached, Plain, Loop\n"
            "from d import property as named\n" + _DECORATED
        ),
        "d.py": _DESCRIPTORS,
    },
    "a decorator read after its use, through a star import": {
        "a.py": "from z import *\nimport z as d\n" + _DECORATED,
        "z/__init__.py": "from .last import *\n",
        "z/last.py": _DESCRIPTORS,
    },
    "a decorator's class in another language": {
        "a.py": (
            "from lib import Get, reify\nfrom lib.deep import Get as Deep\n"
            "class A:\n"
            "    @Get\n    def a(self): pass\n"
            "    @reify\n    def b(self): pass\n"
            "    @Deep\n    def c(self): pass\n"
        ),
        "lib.ts": (
            "export class Get { __get__() {} }\nexport class reify {}\n"
            "export function property() {}\n"
        ),
        "lib/deep.js": "export class Get { __get__() {} }\n",
        "b.py": "class A:\n    @property\n    def m(self): pass\n",
        "b.ts": "export class property {}\n",
    },
}


def _marks(properties: PropertyDict) -> PropertyDict:
    return {key: properties[key] for key in _KEYS if key in properties}


def _apart(updater: GraphUpdater) -> list[str]:
    """The methods the engine marks otherwise than Python."""
    index = updater.python_engine_index
    assert index is not None
    store = updater.ingestor
    assert isinstance(store, _StatefulIngestor)
    nodes = {
        str(name): properties
        for (label, name), properties in store.nodes.items()
        if label == cs.NodeLabel.METHOD
    }
    apart = []
    for file in index.files:
        for row in file.rows:
            python = _marks(nodes.get(row.qualified_name, {}))
            engine = _marks(row.properties)
            if python != engine:
                apart.append(f"{row.qualified_name}: python {python} engine {engine}")
    return apart


def _marked(updater: GraphUpdater, key: str) -> list[str]:
    index = updater.python_engine_index
    assert index is not None
    return [
        row.qualified_name
        for file in index.files
        for row in file.rows
        if key in row.properties
    ]


def _indexed(root: Path, files: Files) -> GraphUpdater:
    with pytest.MonkeyPatch.context() as patch:
        fold_beside_pass_2(patch)
        return indexed(root / "repo", root / "state", files)


@pytest.mark.parametrize("corner", CORNERS)
def test_each_corner_is_marked_as_python_marks_it(corner: str, tmp_path: Path) -> None:
    updater = _indexed(tmp_path, CORNERS[corner])

    assert not _apart(updater)
    assert any(_marked(updater, key) for key in _KEYS)


def _library_source(rng: random.Random, path: str) -> str:
    """A class that extends the one the library has at `path`, with methods of
    its names and of others."""
    module, _, name = path.rpartition(".")
    members = sorted(stdlib_class_members(path) or ())
    taken = rng.sample(members, min(len(members), 4))
    methods = [*taken, "_of_its_own", rng.choice(("run", "close", "get", "__init__"))]
    body = "".join(f"    def {method}(self): pass\n" for method in methods)
    if module:
        return f"import {module}\nclass Mine({path}):\n{body}"
    return f"import builtins\nclass Mine(builtins.{name}):\n{body}"


def test_a_class_of_the_library_is_overridden_as_python_s_table_says(
    tmp_path: Path,
) -> None:
    rng = random.Random(_SEED)
    table = stdlib_table()
    paths = sorted(table.classes | table.aliases)
    files: Files = {
        f"m{number}.py": _library_source(rng, path)
        for number, path in enumerate(rng.sample(paths, _LIBRARY_CLASSES))
    }

    updater = _indexed(tmp_path, files)

    assert not _apart(updater)
    assert len(_marked(updater, cs.KEY_OVERRIDES_EXTERNAL)) > _LIBRARY_CLASSES


_BASES = (
    "Get",
    "Below",
    "Called",
    "property",
    "functools.cached_property",
    "enum.property",
    "cmd.Cmd",
    "Cmd",
    "u.TestCase",
    "builtins.dict",
    "dict",
    "b.Get",
    "b.Below",
)
_METHODS = ("precmd", "setUp", "keys", "__get__", "__call__", "own")
_IMPORTS = (
    "import functools, enum, cmd, builtins\n",
    "import unittest as u\n",
    "from cmd import Cmd\n",
    "from unittest import *\n",
    "from . import b\n",
    "from .b import *\n",
    "from .c import Get, Below\n",
    "from .a import Called as Cmd\n",
    "from enum import property\n",
    "Get = property\n",
)


def _class(rng: random.Random, name: str) -> str:
    bases = ", ".join(rng.sample(_BASES, rng.randint(0, 2)))
    lines = [f"class {name}({bases}):"]
    for method in rng.sample(_METHODS, rng.randint(1, 4)):
        for decorator in rng.sample(_BASES, rng.choice((0, 0, 1, 2))):
            called = rng.choice(("", "", "()", "(1)"))
            lines.append(f"    @{decorator}{called}")
        lines.append(f"    def {method}(self): pass")
    return "\n".join(lines) + "\n"


def generated_package(rng: random.Random, folder: str) -> Files:
    """A package whose modules import decorators and bases from one another and
    from the library, a module of the library's name among them now and then."""
    files: Files = {}
    names = ("Get", "Below", "Called", "property", "Other", "Cmd")
    for module in ("__init__", "a", "b", "c", rng.choice(("cmd", "enum", "d"))):
        statements = rng.sample(_IMPORTS, rng.randint(1, 5))
        classes = [_class(rng, name) for name in rng.sample(names, rng.randint(1, 4))]
        for text in classes:
            statements.insert(rng.randint(0, len(statements)), text)
        files[f"{folder}/{module}.py"] = "".join(statements)
    if rng.random() < 0.3:
        files[f"{folder}/a.ts"] = (
            "export class Get { __get__() {} }\nexport class property {}\n"
        )
    return files


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> GraphUpdater:
    rng = random.Random(_SEED)
    files: Files = {}
    for number in range(_GENERATED):
        files.update(generated_package(rng, f"p{number}"))
    return _indexed(tmp_path_factory.mktemp("python_methods"), files)


def test_generated_packages_are_marked_as_python_marks_them(
    generated: GraphUpdater,
) -> None:
    assert not _apart(generated)
    for key in _KEYS:
        assert len(_marked(generated, key)) >= _GENERATED // 2


def test_the_decorators_that_make_properties_are_python_s() -> None:
    made = engine_frame.engine()
    assert made is not None, "the extension lacks the engine; rebuild the crate"

    names = made.PYTHON_PROPERTY_DECORATORS

    assert len(names) == len(set(names))
    assert set(names) == cs.PROPERTY_DECORATORS
