"""What pass 2 holds and writes of each Python definition besides its node, on
the Rust engine against Python's passes.

docs/reports/PHASE4_PYTHON.md, step 4c: pass 2 queues each function's and
method's type facts, each parameter's, field's and constant's declared type and
each IMPORTS edge for the passes after stage 6, and writes, when the capture
groups ask for them, the parameters, the fields, the enum members and the
constants each file declares. These tests index repositories with Python under
the preview and every group on, keep the run's lists as the passes after stage
6 read them and each member and edge as it is written, and hold what the engine
read of each file (`PythonDefinitionFile.pending`, `members` and
`relationships`) to them: entry for entry, in order, and key for key.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, graph_updater, js_ts_engine
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.go_engine import GoPendingFacts
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.constant_nodes import PendingConstantType
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.type_facts import TypeFacts
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from codebase_rag.tests.python_engine_corpus import (
    generated_definition_sources,
    generated_fact_sources,
    notebook,
    written_snippets,
)
from codebase_rag.tests.test_python_engine_rows import _indexed
from codebase_rag.tests.test_python_engine_rows import _Recording as _Store
from codebase_rag.types_defs import (
    DeferredImportEdge,
    PendingTypeFact,
    PropertyDict,
    PropertyValue,
    PythonDefinitionFile,
)

PYTHON = cs.SupportedLanguage.PYTHON
_SEED = 7204
_GENERATED = 300
_SHOWN = 20
_GROUPS = ["+parameters", "+fields", "+enum_variants", "+constants"]
_MEMBERS = frozenset(
    {
        cs.NodeLabel.PARAMETER,
        cs.NodeLabel.FIELD,
        cs.NodeLabel.ENUM_VARIANT,
        cs.NodeLabel.CONSTANT,
    }
)
_DECLARING = frozenset(
    {
        cs.RelationshipType.HAS_PARAMETER,
        cs.RelationshipType.HAS_FIELD,
        cs.RelationshipType.HAS_VARIANT,
        cs.RelationshipType.DEFINES_CONSTANT,
    }
)

type Files = Mapping[str, str | bytes]
type _Node = tuple[str, str]
type _Edge = tuple[str, str, str, tuple[tuple[str, PropertyValue], ...]]

CORNERS: dict[str, Files] = {
    "annotations": {
        "a.py": (
            "def a(x: int, y: 'B' = 1, *args: C, z, **kw: D) -> E: ...\n"
            "def b(): ...\ndef c() -> None: ...\ndef d(x): ...\n"
            "def e(x,  # why\n      # and\n      y: list[\n    int,\n  ]) -> (\n    F\n): ...\n"
            "def f(x, /, y: int, *, z: int = 1): ...\n"
            "def g((a, b), c=(1, 2), *(d)): ...\n"
            "async def h(x: a.b.C | None) -> Callable[[int], 'a.B']: ...\n"
            "class K:\n    def m(self, x: 'K') -> 'K': ...\n"
            "    @staticmethod\n    def s(self, x: int): ...\n"
            "    @classmethod\n    def c(cls, x: int): ...\n"
            "    @abc.staticmethod ()\n    def t(cls, x): ...\n"
            "    @(staticmethod)\n    def u(cls, x): ...\n"
            "    def n(this, self): ...\n    def o(*self, cls): ...\n"
            "    def p(self=1, x=2): ...\n    def q(self: 'K', x): ...\n"
            "    def r(\n        # first\n        self, x): ...\n"
            "def outer(self, x):\n    def inner(self, y): ...\n"
        ),
    },
    "type parameters": {
        "a.py": (
            "def a[T](x: T, y: 'T', z: list[T, 'a.T', 'T.b', 'xT', '1T']) -> T: ...\n"
            "def b[T: int, *Ts, **P](x: Ts, y: P.args, z: a.T.P) -> tuple[*Ts]: ...\n"
            "class C[T, U = int]:\n    def m[V: (int, str)](self, x: T, y: V) -> 'U | V': ...\n"
            "    class D[W]:\n        def n(self, x: dict[T, W], y: 'dict[\"T\", W]'): ...\n"
            '    def o(self):\n        def p[X](x: X, t: T) -> "T . x": ...\n'
            "def d[\u00e9](x: \u00e9, y: '\u00e9 | e\u0301 | \u0663\u00e9 | \u00e9\u0663'): ...\n"
            "def e[T](x: '''\n  T\n  | int'''): ...\n"
            "def f[T](x: b'T', y: f'{T}', z: 'a' 'T', t: lambda T: T): ...\n"
            "def g[(T)](x: T): ...\ndef h[](x: T): ...\ndef i[T(x: T): ...\n"
            "def j[T: U, U: 'V'](x: T, y: U, z: V) -> T.U: ...\n"
            "def k[T](x: Literal['T', ' . T', 'T\\x2e']): ...\n"
        ),
        "b.py": b"def a[T](x: 'T \xff', y: T) -> 'T': ...\n",
    },
    "fields": {
        "a.py": (
            "class A:\n    x: int = 1\n    y = z = 2\n    w: 'A'\n"
            "    a, b = 1, 2\n    (c, d) = 1, 2\n    [e, f] = 1, 2\n"
            "    (g, (h, i)), *j = 1\n    k.l = 1\n    m[0] = 1\n    n += 1\n"
            "    x = 2\n    __slots__ = ('s', \"t\", 'x', b'u', f'v', 'w' 'x', '')\n"
            "    o = 1; p = 2\n    if x:\n        q = 1\n"
            "    def __init__(self, r):\n        self.x = 1\n        self.r: int = r\n"
            "        self.aa = self.bb = 1\n        self.cc, self.dd = 1, 2\n"
            "        (self.ee, ff), [self.gg] = 1\n        if r:\n"
            "            self.hh = 1\n            with r:\n                self.ii: str = 1\n"
            "        else:\n            self.ii = 1\n        self.ii: bytes = 1\n"
            "        self.jj.kk = 1\n        self.ll[0] = 1\n        other.mm = 1\n"
            "        self.nn += 1\n        oo = self.pp = 1\n"
            "        def inner(self): self.qq = 1\n"
            "        class Inner:\n            def i(self): self.rr = 1\n"
            "        f = lambda: (self.ss := 1)\n"
            "        for self.tt in r: self.uu = 1\n"
            "        try: self.vv = 1\n        except E as self.ww: self.xx = 1\n"
            "        match r:\n            case 1: self.yy = 1\n"
            "    @property\n    def p2(self): self.zz = 1\n"
            "    @classmethod\n    def c2(cls): cls.ab = 1\n"
            "    def t2(this): this.ac = 1\n"
            "    @dec\n    class N:\n        def i(self): self.ad = 1\n"
            "    async def a2(self): self . ae = 1\n"
            "class B: __slots__ = 'a', 'b'\n"
            "class C: __slots__ = 'a'\nclass D: __slots__ = ['a', x, 'b']\n"
            "class E: __slots__: tuple = {'a': 1}\nclass F: __slots__\nclass G: pass\n"
            "class H(x=1): x = 1\n"
        ),
    },
    "enums": {
        "a.py": (
            "import enum\nimport enum as en\nimport functools\n"
            "from enum import Enum, IntFlag as F, auto, nonmember, property as prop\n"
            "from functools import cached_property as cp\n"
            "from django.db import models\nfrom django.db.models import TextChoices\n"
            "class A(Enum):\n    X = 1\n    Y = auto()\n    Z: int = 3\n    W: int\n"
            "    X = 2\n    a = b = 4\n    c, d = 5, 6\n    e, f = g()\n    [h, i] = [7, 8]\n"
            "    (j, k) = (9,)\n    l, *m = 1, 2\n    _ignore_ = ['n', 'o' 'p', q]\n"
            "    n = 1\n    op = 2\n    q = 3\n    _order_ = 'X'\n    __r = 1\n    __s__ = 2\n"
            "    _t = 3\n    u_ = 4\n    _v__ = 5\n    _ = 6\n    ___ = 7\n"
            "    def w(self): pass\n    x = lambda self: 1\n    y = property(w)\n"
            "    z = staticmethod(w)\n    aa = functools.cached_property(w)\n"
            "    bb = cp(w)\n    cc = en.nonmember(1)\n    dd = nonmember(1)\n"
            "    ee = enum.member(w)\n    ff = prop(w)\n    gg = other.property(w)\n"
            "    hh = types.DynamicClassAttribute(w)\n    ii = (lambda: 1)\n"
            "    jj = property(w).getter(w)\n    class K: pass\n    if X:\n        kk = 1\n"
            "    ll += 1\n    mm.nn = 1\n"
            "class B(en.Flag):\n    _ignore_ = 'a b,c'\n    a = 1\n    b = 2\n    c = 3\n    d = 4\n"
            "class C(F): X = 1; Y = 2\n"
            "class D(models.TextChoices): X = 'x', 'X'\n"
            "class E(TextChoices): X = 'x'\n"
            "class G(A): X = 1\nclass H(int, Enum): X = 1\nclass I(Enum[int]): X = 1\n"
            "class J: X = 1\nclass K(object): X = 1\nclass L(enum.EnumMeta): X = 1\n"
            "class M(metaclass=Enum): X = 1\n"
            "class N(Enum):\n    _ignore_: list\n    X = 1\n"
            "class O(Enum):\n    property = 1\n    X = property(1)\n"
        ),
        "b.py": "from a import A, Enum\nclass B(Enum): X = 1\nclass C(A): X = 1\n",
        "c.py": "from enum import *\nclass B(Enum): X = 1\n",
    },
    "a module of the project that is called enum": {
        "a.py": "from enum import Enum\nclass B(Enum): X = 1\n",
        "enum.py": "class Enum: pass\nclass B(Enum): X = 1\n",
    },
    "constants": {
        "a.py": (
            "MAX = 1\nMax = 2\nX = 3\n_A = 4\nA1_ = 5\nB = C = d = 6\n"
            "__all__ = ['MAX']\n__VERSION__ = 1\n____ = 2\nD, E = 1, 2\no.F = 1\nG += 1\n"
            "H: int = 1\nI: Final = 1\ni: Final[int] = 1\nj: typing.Final[  str  ] = 1\n"
            "k: t.u.Final = 1\nl: Final[list[Final]] = 1\nm: Final [int] = 1\n"
            "n: NotFinal = 1\no: 'Final' = 1\np: a().Final = 1\nq: Final[int] | None = 1\n"
            "r: Final[\n  int\n] = 1\ns: caf\u00e9.Final = 1\nu: cafe\u0301_mod.Final[int] = 1\n"
            "v: Final[()] = 1\nw: Final\nJ: int\nK = '''a\n  b'''\n"
            "MAX = 7\nH = 8\nif X:\n    L = 1\ntry: M = 1\nexcept E: M = 2\n"
            "N = 1; O = 2\nP = (\n    1\n)\nQ = lambda: 1\nR = yield\n"
            f"S = '{'x' * 198}'\nT = '{'x' * 199}'\nU = '{'\u00e9' * 198}'\n"
            "def f():\n    V = 1\nclass C2:\n    W = 1\n\u00c9 = 1\n"
            "A: int = B2 = 1\n"
        ),
        "pkg/__init__.py": "VERSION = '1'\n",
        "n.ipynb": notebook("TOTAL = 1\n", "%time\nRATE: Final = 2\n"),
    },
    "what the imports queue": {
        "pkg/__init__.py": "from .a import f as g, h\nfrom . import b\n",
        "pkg/a.py": (
            "import os, sys as s\nimport a.b.c\nfrom .. import top\nfrom .b import *\n"
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .c import C\n"
            "def f():\n    import json\n    from .b import x\n"
            "try:\n    import ujson as json\nexcept ImportError:\n    import json\n"
        ),
        "pkg/b.py": "x = 1\n",
        "pkg/c.py": "class C: pass\n",
        "top.py": "import pkg.a\nimport pkg.b as b\n",
    },
    "what the parser recovered": {
        "a.py": (
            "def (a: int, b): pass\ndef f(a:, b: int =, *, **): pass\n"
            "class C(Enum:\n    X = \n    Y: = 1\n    self.z = 1\n"
            "    def g(self, :\n        self.a = \n        self. = 1\n"
            "class D:\n    def h(self x: int y):\n        self.b = 1 self.c = 2\n"
            "MAX = = 1\nMIN: Final[ = 2\n: int = 3\n"
        ),
        "b.py": "x = (\nclass E(enum.Enum):\n    A = 1\ndef f(x: 'T'\n)\nZ = 1\n",
        "c.py": "print 'x'\nclass O:\n  a = 1\n   b = 2\n def m(self, (a, b)): self.x = 1\n",
    },
}


class _Recording(_Store):
    """The graph store, which also keeps each member pass 2 writes, by its
    label and name, and counts each edge that says what declares one."""

    def __init__(self) -> None:
        super().__init__()
        self.members: dict[_Node, PropertyDict] = {}
        self.declaring: Counter[_Edge] = Counter()

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        if label in _MEMBERS:
            node = (str(label), str(properties[cs.KEY_QUALIFIED_NAME]))
            self.members.setdefault(node, {}).update(properties)
        super().ensure_node_batch(label, properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        if rel_type in _DECLARING:
            self.declaring[_edge(from_spec, rel_type, to_spec, properties)] += 1
        super().ensure_relationship_batch(from_spec, rel_type, to_spec, properties)


def _edge(
    start: tuple[str, str, PropertyValue],
    rel_type: str,
    end: tuple[str, str, PropertyValue],
    properties: PropertyDict | None,
) -> _Edge:
    ends = f"{start[0]} {start[2]}", f"{end[0]} {end[2]}"
    return ends[0], str(rel_type), ends[1], tuple(sorted((properties or {}).items()))


class _Queued(NamedTuple):
    """A run's lists when the passes after stage 6 read them."""

    pending: GoPendingFacts
    constant_types: list[PendingConstantType]


class _Run(NamedTuple):
    """A repository indexed with Python under the preview: what the engine read
    of each Python file, what the run's pass 2 queued and what it wrote."""

    files: list[PythonDefinitionFile]
    queued: _Queued
    store: _Recording


@contextmanager
def _keeping_the_lists() -> Iterator[list[_Queued]]:
    """What the runs in the block queued, each as its type-edge pass and its
    IMPORTS flush read it."""
    kept: list[_Queued] = []
    edges = DefinitionProcessor.emit_type_edges
    flush = ImportProcessor.flush_deferred_import_edges

    def emit(
        self: DefinitionProcessor,
        restore_imports: Callable[[str], None] | None = None,
        recover_facts: Callable[[PendingTypeFact], TypeFacts | None] | None = None,
        resolve_java_type: Callable[[str, str, str], str | None] | None = None,
    ) -> int:
        facts = GoPendingFacts(
            list(self.pending_type_facts),
            list(self.pending_parameter_types),
            list(self.pending_field_types),
            [],
        )
        kept.append(_Queued(facts, list(self.pending_constant_types)))
        return edges(self, restore_imports, recover_facts, resolve_java_type)

    imports: list[list[DeferredImportEdge]] = []

    def flushed(self: ImportProcessor, known_module_paths: dict[str, str]) -> int:
        imports.append(list(self.deferred_import_edges))
        return flush(self, known_module_paths)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(DefinitionProcessor, "emit_type_edges", emit)
        patch.setattr(ImportProcessor, "flush_deferred_import_edges", flushed)
        yield kept
    for number, (found, held) in enumerate(zip(kept, imports, strict=True)):
        kept[number] = found._replace(pending=found.pending._replace(imports=held))


def _run(root: Path, files: Files, groups: list[str] | None = None) -> _Run:
    """`files` indexed with the capture groups `groups` on, every member's by
    default."""
    captured = resolve_capture(_GROUPS if groups is None else groups)

    def chosen() -> CaptureSelection:
        return captured

    with pytest.MonkeyPatch.context() as patch, _keeping_the_lists() as kept:
        patch.setattr(graph_updater, "default_capture", chosen)
        store = _Recording()
        updater = _indexed(root, files, store).updater
    return _of_python(updater, kept[-1], store)


def _of_python(updater: GraphUpdater, queued: _Queued, store: _Recording) -> _Run:
    """The run, without what other languages' files queued."""
    index = updater.python_engine_index
    assert index is not None
    paths = {file.path for file in index.files}
    facts, parameters, fields, imports = queued.pending
    pending = GoPendingFacts(
        [fact for fact in facts if fact.path in paths],
        [held for held in parameters if held.path in paths],
        [held for held in fields if held.path in paths],
        [edge for edge in imports if edge.language == PYTHON],
    )
    constants = [held for held in queued.constant_types if held.path in paths]
    return _Run(index.files, _Queued(pending, constants), store)


def _engine_queued(run: _Run) -> _Queued:
    """What the engine read for the run's lists, in the files' order."""
    pending = GoPendingFacts([], [], [], [])
    constants: list[PendingConstantType] = []
    for file in run.files:
        for held, found in zip(pending, file.pending, strict=True):
            held.extend(found)
        constants += js_ts_engine.types_of_constants(
            file.path, file.members, file.relationships
        )
    return _Queued(pending, constants)


def _list_apart[T](name: str, python: list[T], engine: list[T]) -> list[str]:
    apart = [
        f"{name}[{at}]: - {expected!r}\n  + {found!r}"
        for at, (expected, found) in enumerate(zip(python, engine, strict=False))
        if expected != found
    ]
    if len(python) != len(engine):
        apart.append(f"{name}: - {len(python)} entries, + {len(engine)}")
    return apart


def _members_apart(run: _Run) -> list[str]:
    """Where the members the engine read differ from those pass 2 wrote, but
    for their files' paths, which the run adds to the engine's."""
    engine: dict[_Node, PropertyDict] = {}
    declaring: Counter[_Edge] = Counter()
    for file in run.files:
        for row in file.members:
            node = (str(row.label), row.qualified_name)
            engine.setdefault(node, {}).update(
                {**row.properties, cs.KEY_PATH: file.path}
            )
        declaring.update(
            _edge(link.start, link.rel_type, link.end, link.properties)
            for link in file.relationships
            if link.rel_type in _DECLARING
        )
    paths = {file.path for file in run.files}
    python = {
        node: {k: v for k, v in properties.items() if k != cs.KEY_ABSOLUTE_PATH}
        for node, properties in run.store.members.items()
        if properties[cs.KEY_PATH] in paths
    }
    owned = {
        edge: times
        for edge, times in run.store.declaring.items()
        if tuple(edge[2].split(" ", 1)) in python
    }
    apart = [
        f"{node}: - {python.get(node)!r}\n  + {engine.get(node)!r}"
        for node in sorted(python.keys() | engine.keys())
        if python.get(node) != engine.get(node)
    ]
    apart += [f"-{edge}" for edge in Counter(owned) - declaring]
    return apart + [f"+{edge}" for edge in declaring - Counter(owned)]


def _apart(run: _Run) -> list[str]:
    python, engine = run.queued, _engine_queued(run)
    lists = zip(GoPendingFacts._fields, python.pending, engine.pending, strict=True)
    apart = [line for name, *held in lists for line in _list_apart(name, *held)]
    apart += _list_apart("constant types", python.constant_types, engine.constant_types)
    return apart + _members_apart(run)


def _sizes(run: _Run) -> dict[str, int]:
    """How much of each the engine read."""
    queued = _engine_queued(run)
    sizes = dict(zip(GoPendingFacts._fields, map(len, queued.pending), strict=True))
    sizes["constant_types"] = len(queued.constant_types)
    labels = Counter(str(row.label) for file in run.files for row in file.members)
    return {**sizes, **labels}


def _assert_same(run: _Run) -> None:
    apart = _apart(run)
    assert not apart, f"{len(apart)} differ, - Python's, + the engine's:\n" + "\n".join(
        apart[:_SHOWN]
    )


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    fold_beside_pass_2(monkeypatch)


@pytest.mark.parametrize("corner", CORNERS)
def test_each_corner_is_read_as_python_reads_it(corner: str, tmp_path: Path) -> None:
    _assert_same(_run(tmp_path, CORNERS[corner]))


def test_generated_and_written_sources_are_read_as_python_reads_them(
    tmp_path: Path,
) -> None:
    rng = random.Random(_SEED)
    sources = [
        *generated_definition_sources(rng, _GENERATED),
        *generated_fact_sources(rng, _GENERATED),
        *written_snippets(),
    ]
    files = {f"g{number % 7}/m{number}.py": text for number, text in enumerate(sources)}

    run = _run(tmp_path, files)

    _assert_same(run)
    sizes = _sizes(run)
    assert len(sizes) == 9
    assert min(sizes.values()) > 20, sizes


def test_a_group_that_is_off_has_no_members(tmp_path: Path) -> None:
    files = {
        **CORNERS["enums"],
        "f.py": CORNERS["annotations"]["a.py"],
        "k.py": CORNERS["constants"]["a.py"],
    }

    for group, label in zip(
        _GROUPS,
        ("Parameter", "Field", "EnumVariant", "Constant"),
        strict=True,
    ):
        run = _run(tmp_path / label, files, [group])
        _assert_same(run)
        assert {str(row.label) for file in run.files for row in file.members} == {label}
    run = _run(tmp_path / "none", files, [])
    _assert_same(run)
    assert not any(file.members for file in run.files)
    assert _engine_queued(run).pending.type_facts


def test_the_engine_holds_python_s_tables() -> None:
    made = engine_frame.engine()
    assert made is not None
    bases, callees, others = made.PYTHON_FACT_NAMES
    assert set(bases) == cs.PY_ENUM_BASE_QNS
    assert set(callees) == cs.PY_ENUM_NON_MEMBER_CALLEES
    assert not set(others) & set(made.PYTHON_NODE_KINDS)
