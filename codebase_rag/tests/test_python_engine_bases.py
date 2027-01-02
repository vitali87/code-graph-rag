"""The bases of a repository's Python classes, on the Rust engine against
Python's passes.

docs/reports/PHASE4_PYTHON.md, step 4a: pass 2 names each base a class writes
by what is registered so far (`_resolve_python_base_head`), and stage 6 names
it again once every file is read (`resolve_deferred_inherits`), which writes
the INHERITS edges and replaces the first name in `class_inheritance`. These
tests index repositories with Python under the preview and hold the engine's
bases (`PythonIndexParts.bases`) to both names, the edges and their sites.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import index_engine
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.class_ingest.relationships import site_properties
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.tests.python_engine_corpus import notebook
from codebase_rag.tests.test_python_engine_reexports import Files, indexed
from codebase_rag.types_defs import DeferredInherit, PropertyDict, PythonBase
from evals.cgr_graph import _StatefulIngestor

PYTHON = cs.SupportedLanguage.PYTHON
_PROJECT = "proj"
_SEED = 5501
_GENERATED = 120

_NAMESPACE = (
    "export namespace m {\n  export class Box {}\n  export class Form {}\n"
    "  export function Base() {}\n}\n"
)

# Few names, so that a base often has more than one class it could name.
_NAMES = ("Box", "Form", "Base", "_Own", "make")
_MODULES = ("a", "b", "c")
_PACKAGE = "PACKAGE"


class _Run(NamedTuple):
    updater: GraphUpdater
    # What pass 2 left for stage 6.
    deferred: list[DeferredInherit]


def _run(repo: Path, state: Path, files: Files) -> _Run:
    deferred: list[DeferredInherit] = []
    resolve = DefinitionProcessor.resolve_deferred_inherits

    def recorded(self: DefinitionProcessor) -> int:
        deferred.extend(self._deferred_inherits)
        return resolve(self)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))
        patch.setattr(DefinitionProcessor, "resolve_deferred_inherits", recorded)
        return _Run(indexed(repo, state, files), deferred)


def _bases(run: _Run) -> list[PythonBase]:
    index = run.updater.python_engine_index
    assert index is not None
    return index.bases


type _Shown = tuple[str, str, str, tuple[tuple[str, str], ...]]


def _shown(child: str, label: str, parent: str, properties: PropertyDict) -> _Shown:
    return (
        child,
        label,
        parent,
        tuple(sorted((k, str(v)) for k, v in properties.items())),
    )


def _names_apart(run: _Run) -> list[str]:
    """The bases pass 2 names otherwise than the engine, or in another order."""
    python = [
        (entry.child_qn, entry.base_index, entry.parent_qn, site_properties(entry.site))
        for entry in run.deferred
        if entry.language == PYTHON
    ]
    engine = [
        (base.child, base.base_index, base.deferred, site_properties(base.site))
        for base in _bases(run)
    ]
    if python == engine:
        return []
    apart = [
        f"python {one} engine {other}"
        for one, other in zip(python, engine, strict=False)
        if one != other
    ]
    return [f"{len(python)} bases, the engine has {len(engine)}", *apart]


def _edges_apart(run: _Run) -> set[_Shown]:
    """The INHERITS edges of Python's classes that only one side has."""
    store = run.updater.ingestor
    assert isinstance(store, _StatefulIngestor)
    registry = run.updater.function_registry
    engine: set[_Shown] = set()
    for base in _bases(run):
        if base.parent is None:
            continue
        label = (
            cs.NodeLabel.EXTERNAL_MODULE.value
            if base.external
            else str(registry[base.parent])
        )
        properties = {
            cs.KEY_BASE_INDEX: base.base_index,
            **(site_properties(base.site) or {}),
        }
        engine.add(_shown(base.child, label, base.parent, properties))
    children = {base.child for base in _bases(run)}
    python = {
        _shown(str(child), label, str(parent), store.edge_props[edge])
        for edge in store.keyed_edges
        for _, child, kind, label, parent, _ in (edge,)
        if kind == cs.RelationshipType.INHERITS and child in children
    }
    return python ^ engine


def _parents_apart(run: _Run) -> list[str]:
    """The classes whose bases end under another name than the engine's."""
    engine: dict[str, list[str]] = {}
    for base in _bases(run):
        engine.setdefault(base.child, []).append(base.parent or base.deferred)
    held = run.updater.factory.definition_processor.class_inheritance
    registry = run.updater.function_registry
    python = {
        child: parents
        for child, parents in held.items()
        if parents and registry.language_of(child) == PYTHON
    }
    return [
        f"{child}: python {python.get(child)} engine {engine.get(child)}"
        for child in python.keys() | engine.keys()
        if python.get(child) != engine.get(child)
    ]


def _assert_same(run: _Run) -> None:
    for apart in (_names_apart(run), _parents_apart(run), sorted(_edges_apart(run))):
        assert not apart, f"{len(apart)} differ\n" + "\n".join(map(str, apart[:20]))


CORNERS: dict[str, Files] = {
    "what a base list holds": {
        "a.py": (
            "import abc\nimport typing as t\nT = t.TypeVar('T')\n"
            "class Plain: pass\n"
            "class Empty(): pass\n"
            "class All(Plain, abc.ABC, t.Generic[T], metaclass=Meta): pass\n"
            "class Odd(*bases, make(Plain), Plain if x else Empty, **kw): pass\n"
            "class Dots(\n    abc . ABC,  # a note\n    a.b.c.D[int][str],\n"
            "    Plain[int],\n): pass\n"
            "class Text('Plain', 3, None, (Plain)): pass\n"
            "@dec\nclass Wrapped[T](Plain): pass\n"
        ),
    },
    "the bodies around a class": {
        "a.py": (
            "import os\nclass Base: pass\n"
            "class Outer:\n"
            "    class Base: pass\n"
            "    class In(Base):\n"
            "        class Deep(Base, In): pass\n"
            "    def m(self):\n"
            "        class Base: pass\n"
            "        class Local(Base): pass\n"
            "        return Local\n"
            "def make():\n"
            "    class Base(Base): pass\n"
            "    class Two(Base): pass\n"
            "class Last(Outer.Base, Outer.In.Deep, make.Base): pass\n"
        ),
    },
    "a base defined further down and in a later file": {
        "a.py": "import z\nclass One(Two, Three, z.Three): pass\nclass Two: pass\n",
        "b.py": "class One(Two, Three): pass\n",
        "z.py": "class Three: pass\n",
    },
    "one name in many places": {
        "pkg/__init__.py": "class Base: pass\n",
        "pkg/a.py": "import os\nclass C(Base, Far, Near): pass\n",
        "pkg/sub/__init__.py": "class Near: pass\n",
        "pkg/sub/b.py": "import os\nclass C(Base, Far, Near): pass\n",
        "other/x.py": "class Far: pass\nclass Outer:\n    class Near: pass\n",
        "other/y.py": "def Far(): pass\nclass Far: pass\n",
    },
    "itself": {
        "a.py": (
            "class Error(Error): pass\nclass Outer:\n    class Error(Error): pass\n"
            "    class Entry(Entry): pass\n"
            "class Twice: pass\nclass Twice(Twice): pass\n"
        ),
        "b.py": "from a import Error\nclass Error(Error): pass\n",
    },
    "star imports": {
        "pkg/__init__.py": "from .one import *\nfrom .two import *\n",
        "pkg/one.py": "class Both: pass\nclass One: pass\nclass _Own: pass\n",
        "pkg/two.py": "__all__ = ['Both', '_Own']\nclass Both: pass\nclass _Own: pass\n"
        "class Kept: pass\n",
        "a.py": (
            "from pkg import *\nclass Here: pass\n"
            "class C(Both, One, _Own, Kept, Here, Nowhere): pass\n"
            "class Outer:\n    class Nested: pass\nclass D(Nested): pass\n"
        ),
        "b.py": "from pkg import *\nBoth = One\nclass C(Both): pass\n",
        "c.py": "from pkg import *\nfrom lib import *\nOne = make()\nclass C(One, Two): pass\n",
        "d.py": (
            "if x:\n    from pkg.one import *\nelse:\n    from pkg.two import *\n"
            "class C(Both, One): pass\n"
        ),
        "e.py": (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
            "    from pkg.two import *\nfrom pkg.one import *\nclass C(Both, _Own): pass\n"
        ),
    },
    "a package that re-exports a class": {
        "pkg/__init__.py": "from .forms.models import *\nfrom .deep import Deep\n",
        "pkg/forms/__init__.py": "from .models import Form, make\n",
        "pkg/forms/models.py": "class Form: pass\ndef make(): pass\nclass Kept: pass\n",
        "pkg/forms/other.py": "class Form: pass\nclass Kept: pass\n",
        "pkg/deep.py": "class Deep: pass\n",
        "a.py": (
            "import pkg\nfrom pkg import forms, Form\n"
            "class A(forms.Form, Form, forms.Kept, pkg.Deep, pkg.deep.Deep): pass\n"
            "class B(forms.make, forms.models.Form, pkg.forms.Form): pass\n"
        ),
    },
    "a path the project spells otherwise": {
        "proj/src/lib/base.py": "class Base: pass\nclass Two: pass\n",
        "tests/lib/base.py": "class Two: pass\n",
        "lib/__init__.py": "",
        "a.py": (
            "from lib.base import Base, Two\nfrom proj.lib import base\n"
            "class A(Base, Two, base.Base): pass\n"
        ),
    },
    "another language's classes": {
        "mod.py": (
            "import os\nclass Base: pass\n"
            "class Outer:\n    class In(Base): pass\n    class Own(Kept): pass\n"
        ),
        "mod/Outer.js": "export class Base {}\nexport class Kept {}\nexport class Own {}\n",
        "box.js": "export class Box {}\n",
        "use.py": "import os\nfrom mod import *\nclass A(Box, Base, Own): pass\n",
        "pkg/__init__.py": "class Own: pass\n",
        "pkg.h": "class Own {};\nunion Both { int a; };\nclass Theirs {};\n",
        "b.py": (
            "from pkg import *\nclass A(Own, Both, Theirs): pass\n"
            "class In:\n    class Both: pass\n"
        ),
    },
    "names another language's definitions hold first": {
        "pkg/taken.ts": _NAMESPACE,
        "pkg/taken/m.py": (
            "import os\nclass Box: pass\nclass Base: pass\n"
            "class C(Box, Form, Base): pass\n"
        ),
        "pkg/use.py": (
            "from .taken.m import Box, Form, Base\nclass C(Box, Form, Base): pass\n"
        ),
        "pkg/stars.py": (
            "from .taken.m import *\nclass C(Box, Form, Base): pass\n"
            "class Outer:\n    class Form: pass\n"
        ),
    },
    "a notebook and a script": {
        "plot.ipynb": notebook(
            "from lib import *\nclass A(Base): pass\n", "class B(A): pass\n"
        ),
        "lib.py": "class Base: pass\n",
        "stub.pyi": "from lib import *\nclass A(Base): ...\n",
        "use.py": "from plot import A\nimport stub\nclass C(A, stub.A): pass\n",
    },
    "names that are broken off": {
        "a.py": "import b\nclass A(b.): pass\nclass B(b..C, .D): pass\nclass C(D::E, x\n",
        "b.py": "class C(A, B\nclass D(: pass\nclass (A): pass\nclass E A: pass\n",
    },
}


def _class(rng: random.Random, depth: int) -> str:
    bases = ", ".join(_base(rng) for _ in range(rng.choice((0, 1, 1, 2, 3))))
    body = "pass\n"
    if depth < 3 and rng.random() < 0.35:
        inside = "".join(_class(rng, depth + 1) for _ in range(rng.choice((1, 2))))
        if rng.random() < 0.3:
            inside = f"def m(self):\n{_indented(inside)}"
        body = f"\n{_indented(inside)}"
    return f"class {rng.choice(_NAMES)}({bases}): {body}"


def _indented(text: str) -> str:
    return "".join(f"    {line}\n" for line in text.splitlines())


def _base(rng: random.Random) -> str:
    name, other, module = rng.choice(_NAMES), rng.choice(_NAMES), rng.choice(_MODULES)
    return rng.choice(
        (
            name,
            name,
            name,
            f"{name}[int]",
            f"{module}.{name}",
            f"{name}.{other}",
            f"{_PACKAGE}.{module}.{name}",
            "object",
        )
    )


def _source(rng: random.Random) -> str:
    module = rng.choice(_MODULES)
    return rng.choice(
        (
            f".{module}",
            f".{module}",
            ".",
            ".sub",
            ".sub.a",
            ".taken.m",
            "..",
            f"{_PACKAGE}.{module}",
            "lib",
        )
    )


def _statement(rng: random.Random) -> str:
    name, other, module = rng.choice(_NAMES), rng.choice(_NAMES), rng.choice(_MODULES)
    drawn = rng.randrange(16)
    if drawn < 7:
        return _class(rng, 0)
    if drawn < 9:
        return f"from {_source(rng)} import {name}\n"
    if drawn == 9:
        return f"from {_source(rng)} import {name} as {other}\n"
    if drawn == 10:
        return f"from . import {module}\n"
    if drawn == 11:
        return f"import {_PACKAGE}.{module}\n"
    if drawn == 12:
        return f"def {name}(): pass\n"
    if drawn == 13:
        return f"{name} = {rng.choice((other, f'{module}.{other}', 'None'))}\n"
    if drawn == 14:
        return f"if x:\n{_indented(_statement(rng))}"
    return f"from {_source(rng)} import *\n"


def _module(rng: random.Random, package: str) -> str:
    starred = rng.random() < 0.4
    text = f"from {_source(rng)} import *\n" if starred else ""
    if rng.random() < 0.2:
        text += f"__all__ = {rng.sample(_NAMES, 2)}\n"
    text += "".join(_statement(rng) for _ in range(rng.randrange(2, 8)))
    return text.replace(_PACKAGE, package)


def generated_package(rng: random.Random, folder: str) -> Files:
    """A package whose classes name one another as their bases, some of its
    modules below a source folder, and other languages' files and notebooks
    beside some."""
    files: Files = {}
    deep = rng.choice(("sub", "sub", f"src/{folder}"))
    for name in ("__init__", *_MODULES, f"{deep}/__init__", f"{deep}/a", "sub/b"):
        drawn = rng.random()
        if drawn < 0.9 or name == "__init__":
            files[f"{folder}/{name}.py"] = _module(rng, folder)
        if drawn > 0.85:
            files[f"{folder}/{name}.js"] = "export class Box {}\nexport class Form {}\n"
        if drawn < 0.1:
            files[f"{folder}/{name}.ipynb"] = notebook(
                _module(rng, folder), _module(rng, folder)
            )
    if rng.random() < 0.3:
        outer = rng.choice(_NAMES)
        files[f"{folder}/a/{outer}.js"] = "export class Box {}\nexport class Base {}\n"
    if rng.random() < 0.3:
        files[f"{folder}/sub.h"] = "class Box {};\nunion Base { int a; };\n"
    if rng.random() < 0.5:
        # Named as the classes of `taken/m.py` are, and read before them.
        files[f"{folder}/taken.ts"] = _NAMESPACE
        files[f"{folder}/taken/m.py"] = _module(rng, folder)
    return files


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> _Run:
    """Generated packages, each a folder of one repository."""
    rng = random.Random(_SEED)
    files: Files = {}
    for number in range(_GENERATED):
        files.update(generated_package(rng, f"p{number}"))
    root = tmp_path_factory.mktemp("python_bases")
    return _run(root / "repo", root / "state", files)


@pytest.mark.parametrize("corner", CORNERS)
def test_each_corner_has_python_s_bases(corner: str, tmp_path: Path) -> None:
    run = _run(tmp_path / "repo", tmp_path / "state", CORNERS[corner])

    _assert_same(run)
    assert _bases(run)


def test_generated_packages_have_python_s_bases(generated: _Run) -> None:
    _assert_same(generated)


def test_the_generated_bases_take_every_way_to_a_parent(generated: _Run) -> None:
    bases = _bases(generated)

    kept = sum(base.parent == base.deferred for base in bases)
    external = sum(base.external for base in bases)
    found = sum(
        base.parent not in (None, base.deferred) and not base.external for base in bases
    )
    dropped = sum(base.parent is None for base in bases)
    variants = sum("@" in (base.parent or "") for base in bases)
    counts = {
        "kept": kept,
        "external": external,
        "found": found,
        "dropped": dropped,
        "variants": variants,
    }
    assert min(counts.values()) >= 10, counts


def test_a_class_in_a_class_body_has_no_base_of_another_language(
    tmp_path: Path,
) -> None:
    """`mod/Outer.js` names its class as `mod.py`'s `Outer` would one in its
    body."""
    files = {
        "mod/Outer.js": "export class Base {}\n",
        "mod.py": "class Base: pass\nclass Outer:\n    class In(Base): pass\n",
    }

    run = _run(tmp_path / "repo", tmp_path / "state", files)

    [base] = _bases(run)
    assert (base.child, base.parent) == ("proj.mod.Outer.In", "proj.mod.Base")
    _assert_same(run)
