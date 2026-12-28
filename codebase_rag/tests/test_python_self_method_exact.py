"""Issue #2475: a Python `self.m()` / `cls.m()` call is `exact` on its own class.

The self-dispatch pass wrote the call site's edge as `exact`, then the
resolved-call pass wrote the same site again as `heuristic`: `self.helper`
resolved through the bare-name trie, because nothing resolved `self` on the
enclosing class unless the class had a subclass. The two rows share the
site's merge key, so the later `heuristic` won, and `cgr rename` refused
every method of a class that is never subclassed (most of them).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import QueryFn, rename
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.py.receiver_rebinding import receiver_annotation
from codebase_rag.parsers.py.utils import class_object_target
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write
from codebase_rag.types_defs import PropertyParams, ResultRow

FILES = {
    "class_object.py": (
        "import typing\n"
        "class BaseObject:\n"
        "    @classmethod\n"
        "    def make_object(cls): pass\n"
        "    @classmethod\n"
        '    def run(cls: type["BaseObject"]): return cls.make_object()\n'
        "    @classmethod\n"
        "    def create(cls: typing.Type[BaseObject]): return cls.make_object()\n"
        "class ChildObject(BaseObject):\n"
        "    @classmethod\n"
        "    def make_object(cls): pass\n"
    ),
    # Python resolves `self.m()` in D along D's C3 MRO, D, B, A, C: A.m,
    # though a breadth-first walk of the bases meets C first (Greptile, PR
    # #2908).
    "mro.py": (
        "class A:\n    def m(self):\n        return 1\n\n\n"
        "class B(A):\n    pass\n\n\n"
        "class C:\n    def m(self):\n        return 2\n\n\n"
        "class D(B, C):\n    def run(self):\n        return self.m()\n"
    ),
    # A static method's `self` is an ordinary parameter, typed here.
    "static_self.py": (
        "class Other:\n    def m(self):\n        return 3\n\n\n"
        "class Host:\n"
        "    def m(self):\n        return 4\n\n"
        "    @staticmethod\n"
        "    def run(self: Other):\n        return self.m()\n"
    ),
    "leaf.py": (
        "class Leaf:\n"
        "    def helper(self):\n        return 1\n\n"
        "    def _private(self):\n        return 2\n\n"
        "    def __mangled(self):\n        return 3\n\n"
        "    def run(self):\n"
        "        return self.helper() + self._private() + self.__mangled()\n\n"
        "    @property\n"
        "    def value(self):\n        return self._private()\n\n"
        "    @classmethod\n"
        "    def make(cls):\n        return cls.build()\n\n"
        "    @classmethod\n"
        "    def build(cls):\n        return 1\n"
    ),
    "inherit.py": (
        "class Base:\n    def shared(self):\n        return 1\n\n\n"
        "class Child(Base):\n    def run(self):\n        return self.shared()\n"
    ),
    "overridden.py": (
        "class P:\n    def hook(self):\n        return 1\n\n"
        "    def run(self):\n        return self.hook()\n\n\n"
        "class Q(P):\n    def hook(self):\n        return 2\n"
    ),
    "derived.py": (
        "class Base2:\n    def helper(self):\n        return 1\n\n"
        "    def run(self):\n        return self.helper()\n\n\n"
        "class Sub2(Base2):\n    pass\n"
    ),
    "other.py": "class Other:\n    def orphan(self):\n        return 1\n",
    "nodef.py": "class NoDef:\n    def run(self):\n        return self.orphan()\n",
    "abstract.py": (
        "from abc import ABC, abstractmethod\n\n\n"
        "class Step(ABC):\n    @abstractmethod\n    def step(self): ...\n\n"
        "    def run(self):\n        return self.step()\n\n\n"
        "class Impl(Step):\n    def step(self):\n        return 1\n"
    ),
    "mixin.py": (
        "class A:\n    def run(self):\n        return self.helper2()\n\n\n"
        "class B:\n    def helper2(self):\n        return 1\n\n\n"
        "class C(A, B):\n    pass\n"
    ),
    "annotated.py": (
        "class Other2:\n    def m(self):\n        return 2\n\n\n"
        "class Mine:\n    def m(self):\n        return 1\n\n"
        "    def typed(self: Other2):\n        return self.m()\n"
    ),
    # `self` assigned a value nothing types: the later call may run on it,
    # not on the class (CodeRabbit, PR #2908).
    "rebound.py": (
        "def factory():\n    return make_thing()\n\n\n"
        "class Rebound:\n    def rb_m(self):\n        return 1\n\n"
        "    def run(self):\n        self = factory()\n        return self.rb_m()\n"
    ),
    # Second review round (Greptile, CodeRabbit, PR #2908).
    # An annotation naming the class itself still dispatches to overrides.
    "annotated_own.py": (
        "class OwnBase:\n    def hook2(self):\n        return 1\n\n"
        '    def run(self: "OwnBase"):\n        return self.hook2()\n\n\n'
        "class OwnSub(OwnBase):\n    def hook2(self):\n        return 2\n"
    ),
    # A later rebinding of an annotated receiver does not type the call
    # before it.
    "rebind_later.py": (
        "class RA:\n    def m2(self):\n        return 1\n\n\n"
        "class RB:\n    def m2(self):\n        return 2\n\n\n"
        "class RHost:\n    @staticmethod\n    def run(self: RA):\n"
        "        first = self.m2()\n        self = RB()\n        return first\n"
    ),
    # An instance attribute is found before the class's method.
    "shadowed.py": (
        "def callback():\n    return 0\n\n\n"
        "class Holder:\n    def __init__(self):\n        self.m3 = callback\n\n"
        "    def m3(self):\n        return 1\n\n"
        "    def run(self):\n        return self.m3()\n"
    ),
    # `self.__pm()` in MD looks up `_MD__pm`, never MB's `_MB__pm`.
    "mangled.py": (
        "class MB:\n    def __pm(self):\n        return 1\n\n\n"
        "class MD(MB):\n    def run(self):\n        return self.__pm()\n"
    ),
    # A `case` pattern can bind the receiver.
    "matched.py": (
        "class Mine3:\n    def mm(self):\n        return 1\n\n"
        "    def run(self, supplied):\n        match supplied:\n"
        "            case _ as self:\n                return self.mm()\n"
    ),
    # Third review round (Greptile, CodeRabbit, PR #2908).
    # A qualified annotation naming the class itself still dispatches.
    "qualpkg/__init__.py": "",
    "qualpkg/qbase.py": (
        "class QBase:\n    def qh(self):\n        return 1\n\n"
        '    def run(self: "qualpkg.qbase.QBase"):\n        return self.qh()\n\n\n'
        "class QSub(QBase):\n    def qh(self):\n        return 2\n"
    ),
    # Fifth review round (Greptile, PR #2908): only the bound receiver is
    # the instance, and a write through any name it is bound to, or by a
    # `for` target, replaces the method.
    "receivers.py": (
        "def cb():\n    return 0\n\n\n"
        "class RHolder:\n"
        "    def __init__(this, callback):\n        this.r1 = callback\n\n"
        "    def load(self, callback):\n"
        "        for self.r2 in [callback]:\n            pass\n\n"
        "    def r1(self):\n        return 1\n\n"
        "    def r2(self):\n        return 2\n\n"
        "    def r3(self):\n        return 3\n\n"
        "    def call_r1(self):\n        return self.r1()\n\n"
        "    def call_r2(self):\n        return self.r2()\n\n"
        "    def other(self, cls):\n        return cls.r3()\n"
    ),
    # A method under a class-body `if` still writes the instance.
    "conditional.py": (
        "def cb():\n    return 0\n\n\n"
        "class CHolder:\n    if True:\n\n"
        "        def __init__(self, callback):\n            self.c5 = callback\n\n"
        "    def c5(self):\n        return 1\n\n"
        "    def run(self):\n        return self.c5()\n"
    ),
    # A lambda or nested def taking its own `self` names that parameter, not
    # the instance, and so does a lambda whose body binds `self` with `:=`;
    # one that takes or binds other names leaves `self` alone.
    "nested_self.py": (
        "class NHolder:\n    def nm(self):\n        return 1\n\n"
        "    def run(self):\n        return (lambda self: self.nm())(None)\n\n"
        "    def run_def(self):\n"
        "        def inner(self):\n            return self.nm()\n\n"
        "        return inner(None)\n\n"
        "    def run_other(self):\n        return (lambda x: self.nm())(1)\n\n"
        "    def pool(self):\n        return []\n\n"
        "    def run_comp(self, items):\n"
        "        return [self.nm() for self in items]\n\n"
        "    def run_comp_iter(self):\n"
        "        return [self.nm() for self in self.pool()]\n\n"
        "    def run_comp_attr(self, items):\n"
        "        return [self.nm() for self.slot in items]\n\n"
        "    def run_lambda_walrus(self, make):\n"
        "        return (lambda: ((self := make()), self.nm()))()\n\n"
        "    def run_lambda_walrus_other(self, make):\n"
        "        return (lambda: ((x := make()), self.nm()))()\n"
    ),
    # A static method's `self` is whatever its caller passed.
    "static_untyped.py": (
        "class SHost:\n    def sm(self):\n        return 1\n\n"
        "    @staticmethod\n    def run(self):\n        return self.sm()\n"
    ),
    # A tuple target writes the instance attribute too.
    "tuple_attr.py": (
        "def cb():\n    return 0\n\n\n"
        "class THolder:\n    def __init__(self):\n        self.tm2, self.x = cb, 0\n\n"
        "    def tm2(self):\n        return 1\n\n"
        "    def run(self):\n        return self.tm2()\n"
    ),
    # A base the graph holds no class for, ahead of the one defining the
    # method, may define it first; a builtin one is read for the name
    # (CodeRabbit, PR #2908).
    "extbase.py": (
        "from somelib import ExternalBase\n\n\n"
        "class Local:\n    def ext_m(self):\n        return 1\n\n\n"
        "class ExternalFirst(ExternalBase, Local):\n"
        "    def run(self):\n        return self.ext_m()\n\n\n"
        "class ExternalLast(Local, ExternalBase):\n"
        "    def run(self):\n        return self.ext_m()\n\n\n"
        "class BuiltinFirst(Exception, Local):\n"
        "    def run(self):\n        return self.ext_m()\n"
    ),
}


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("selfcalls") / "selfp"
    for rel, text in FILES.items():
        _write(root, rel, text)
    return _index(root, MagicMock())


def _calls(graph: RecordedGraph, caller: str) -> dict[str, str]:
    """Each callee's resolution as the graph keeps it, one edge per site.

    CALLS rows merge on their site, so a later row for the same site
    overwrites an earlier one, as the flush does.
    """
    sites: dict[tuple[str, object, object], dict] = {}
    for src, rel, dst, props in graph.edges:
        if rel == "CALLS" and src == f"{graph.project}.{caller}":
            sites[(dst, props.get("line"), props.get("col"))] = props
    return {
        dst.removeprefix(f"{graph.project}."): str(props.get("resolution"))
        for (dst, _line, _col), props in sites.items()
    }


def test_self_calls_on_enclosing_and_inherited_classes_are_exact(
    graph: RecordedGraph,
) -> None:
    for caller, callee in (
        ("leaf.Leaf.run", "leaf.Leaf.helper"),
        ("leaf.Leaf.run", "leaf.Leaf._private"),
        ("leaf.Leaf.run", "leaf.Leaf.__mangled"),
        ("leaf.Leaf.value", "leaf.Leaf._private"),
        ("leaf.Leaf.make", "leaf.Leaf.build"),
        ("inherit.Child.run", "inherit.Base.shared"),
        ("overridden.P.run", "overridden.P.hook"),
        ("extbase.ExternalLast.run", "extbase.Local.ext_m"),
        ("extbase.BuiltinFirst.run", "extbase.Local.ext_m"),
        ("nested_self.NHolder.run_other", "nested_self.NHolder.nm"),
        ("nested_self.NHolder.run_comp_iter", "nested_self.NHolder.pool"),
        ("nested_self.NHolder.run_comp_attr", "nested_self.NHolder.nm"),
        ("nested_self.NHolder.run_lambda_walrus_other", "nested_self.NHolder.nm"),
    ):
        assert _calls(graph, caller)[callee] == "exact", (caller, callee)


def _rename_query(graph: RecordedGraph) -> QueryFn:
    def fetch(query: str, params: PropertyParams | None) -> list[ResultRow]:
        return graph.fetch_all(query, dict(params) if params is not None else None)

    return fetch


def test_python_rename_updates_both_forms_of_super_on_one_line(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """class Base:
    def helper(self):
        return 1


class Child(Base):
    def run(self):
        return super(Child, self).helper() + super().helper()
"""
    _write(temp_repo, "m.py", source)
    graph = _index(temp_repo, mock_ingestor)
    report = rename(
        temp_repo,
        _rename_query(graph),
        graph.project,
        f"{graph.project}.m.Base.helper",
        "assist",
    )
    assert report.applied, report.message
    assert (temp_repo / "m.py").read_text() == source.replace("helper", "assist")


def test_a_leaf_method_renames_without_allow_heuristic(
    graph: RecordedGraph,
) -> None:
    assert graph.root_path is not None

    query = _rename_query(graph)
    report = rename(
        Path(graph.root_path),
        query,
        graph.project,
        f"{graph.project}.leaf.Leaf.helper",
        "assist",
        dry_run=True,
    )

    assert {(s.kind, s.line) for s in report.sites} == {
        ("definition", 2),
        ("call", 12),
    }


def test_dispatch_mixins_mro_and_overrides_still_resolve(
    graph: RecordedGraph,
) -> None:
    assert _calls(graph, "abstract.Step.run") == {"abstract.Impl.step": "exact"}
    assert _calls(graph, "mixin.A.run") == {"mixin.B.helper2": "exact"}
    assert _calls(graph, "derived.Base2.run") == {"derived.Base2.helper": "exact"}
    assert _calls(graph, "overridden.P.run")["overridden.Q.hook"] == "exact"

    mro_calls = _calls(graph, "mro.D.run")
    assert mro_calls.get("mro.A.m") == "exact"
    assert "mro.C.m" not in mro_calls


def test_heuristic_and_non_exact_self_call_cases(
    graph: RecordedGraph,
) -> None:
    assert _calls(graph, "nodef.NoDef.run") == {"other.Other.orphan": "heuristic"}
    assert _calls(graph, "rebound.Rebound.run")["rebound.Rebound.rb_m"] == "heuristic"
    assert (
        _calls(graph, "extbase.ExternalFirst.run")["extbase.Local.ext_m"] == "heuristic"
    )

    for caller, callee in (
        ("rebind_later.RHost.run", "rebind_later.RB.m2"),
        ("shadowed.Holder.run", "shadowed.Holder.m3"),
        ("mangled.MD.run", "mangled.MB.__pm"),
        ("matched.Mine3.run", "matched.Mine3.mm"),
        ("static_untyped.SHost.run", "static_untyped.SHost.sm"),
        ("tuple_attr.THolder.run", "tuple_attr.THolder.tm2"),
        ("receivers.RHolder.call_r1", "receivers.RHolder.r1"),
        ("receivers.RHolder.call_r2", "receivers.RHolder.r2"),
        ("receivers.RHolder.other", "receivers.RHolder.r3"),
        ("conditional.CHolder.run", "conditional.CHolder.c5"),
        ("nested_self.NHolder.run", "nested_self.NHolder.nm"),
        ("nested_self.NHolder.run_def.inner", "nested_self.NHolder.nm"),
        ("nested_self.NHolder.run_comp", "nested_self.NHolder.nm"),
        ("nested_self.NHolder.run_comp_iter", "nested_self.NHolder.nm"),
        ("nested_self.NHolder.run_lambda_walrus", "nested_self.NHolder.nm"),
    ):
        assert _calls(graph, caller).get(callee) != "exact", (caller, callee)


def test_annotated_and_static_receivers_bind_and_dispatch(
    graph: RecordedGraph,
) -> None:
    assert _calls(graph, "annotated.Mine.typed").get("annotated.Other2.m") == "exact"

    static_calls = _calls(graph, "static_self.Host.run")
    assert static_calls.get("static_self.Other.m") == "exact"
    assert "static_self.Host.m" not in static_calls

    assert "annotated_own.OwnSub.hook2" in _calls(graph, "annotated_own.OwnBase.run")
    qual_calls = _calls(graph, "qualpkg.qbase.QBase.run")
    assert "qualpkg.qbase.QSub.qh" in qual_calls, qual_calls

    parsers, _ = load_parsers()
    for annotation, named in (
        ('type["TBase"]', "TBase"),
        ("typing.Type[TBase]", "TBase"),
        ('"pkg.Host"', "pkg.Host"),
        ("Other", "Other"),
    ):
        source = f"def run(cls: {annotation}):\n    return cls.m()\n".encode()
        tree = parsers[cs.SupportedLanguage.PYTHON].parse(source)
        call = tree.root_node.descendant_for_byte_range(
            source.index(b"cls.m()"), source.index(b"cls.m()") + len(b"cls.m()")
        )
        assert call is not None
        assert receiver_annotation(call, "cls") == named, annotation


def test_class_object_annotations_keep_override_dispatch(graph: RecordedGraph) -> None:
    for method in ("run", "create"):
        assert _calls(graph, f"class_object.BaseObject.{method}") == {
            "class_object.BaseObject.make_object": "exact",
            "class_object.ChildObject.make_object": "exact",
        }


def test_class_object_targets_respect_imports_and_reject_other_wrappers() -> None:
    assert class_object_target("t.Type[pkg.A]", {"t": "typing"}) == "pkg.A"
    assert class_object_target("ClassOf[A]", {"ClassOf": "typing.Type"}) == "A"
    assert class_object_target("Type[A]", {"Type": "custom.Type"}) is None
    assert class_object_target("Type[A]", {}) is None
    assert class_object_target("Type[A]", {"*typing": "typing"}) == "A"
    assert (
        class_object_target(
            "Type[A]", {"*typing": "typing"}, is_defined=lambda name: name == "Type"
        )
        is None
    )
    assert (
        class_object_target("type[A]", {}, is_defined=lambda name: name == "type")
        is None
    )
    assert class_object_target("type[A, B]", {}) is None
    assert class_object_target("list[A]", {}) is None


def test_class_object_call_does_not_hit_instance_dunder_call(tmp_path: Path) -> None:
    # Greptile P1, PR #4033: calling `factory()` on `factory: type[A]` constructs
    # `A`, not `A.__call__`; an instance parameter still calls `A.__call__`.
    root = tmp_path / "factory_call"
    _write(
        root,
        "mod.py",
        "class A:\n"
        "    def __call__(self): return 1\n"
        "def build(factory: type[A]):\n"
        "    return factory()\n"
        "def invoke(inst: A):\n"
        "    return inst()\n",
    )
    recorded = _index(root, MagicMock())
    assert "mod.A.__call__" not in _calls(recorded, "mod.build")
    assert _calls(recorded, "mod.invoke").get("mod.A.__call__") == "exact"


def test_shadowed_type_wrapper_does_not_target_inner_class(tmp_path: Path) -> None:
    # Greptile P1, PR #4033: a module-defined `class Type(Generic[T])` must not
    # be unwrapped to its type argument `A` when resolving `x.send()`.
    root = tmp_path / "custom_wrapper"
    _write(
        root,
        "mod.py",
        "from typing import Generic, TypeVar\n"
        "T = TypeVar('T')\n"
        "class Type(Generic[T]):\n"
        "    def send(self): return 1\n"
        "class A:\n"
        "    def send(self): return 2\n"
        "def run(x: Type[A]):\n"
        "    return x.send()\n",
    )
    recorded = _index(root, MagicMock())
    assert "mod.A.send" not in _calls(recorded, "mod.run")


def test_class_object_property_read_does_not_call_getter(tmp_path: Path) -> None:
    # Codex P2, PR #4033: reading `cls.value` on `cls: type[A]` returns the
    # property descriptor object without executing the getter; reading on an
    # instance still resolves the getter.
    root = tmp_path / "class_prop"
    _write(
        root,
        "mod.py",
        "class A:\n"
        "    @property\n"
        "    def value(self): return 1\n"
        "def read_cls(cls: type[A]):\n"
        "    return cls.value\n"
        "def read_inst(inst: A):\n"
        "    return inst.value\n",
    )
    recorded = _index(root, MagicMock())
    assert "mod.A.value" not in _calls(recorded, "mod.read_cls")
    assert _calls(recorded, "mod.read_inst").get("mod.A.value") == "exact"


def test_star_imported_type_rebound_by_assignment_does_not_unwrap(
    tmp_path: Path,
) -> None:
    # CodeRabbit Minor, PR #4033: `from typing import *; Type = MyGeneric`
    # rebinds `Type` at module level, so `x: Type[A]` must not unwrap to `A`.
    root = tmp_path / "rebound_star"
    _write(
        root,
        "mod.py",
        "from typing import *\n"
        "T = TypeVar('T')\n"
        "class MyGeneric(Generic[T]):\n"
        "    def send(self): return 1\n"
        "Type = MyGeneric\n"
        "class A:\n"
        "    def send(self): return 2\n"
        "def run(x: Type[A]):\n"
        "    return x.send()\n",
    )
    recorded = _index(root, MagicMock())
    assert "mod.A.send" not in _calls(recorded, "mod.run")
