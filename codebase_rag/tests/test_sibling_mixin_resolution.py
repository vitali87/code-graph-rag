# L3 finding from the evals/ harness: PythonAstAnalyzerMixin._traverse_single_pass
# calls self._infer_instance_variable_types_from_assignments(...), a method defined
# on the sibling PythonVariableAnalyzerMixin. Neither is the other's base; both are
# combined into the concrete PythonTypeInferenceEngine. A same-named stub in another
# class makes the bare-name trie fallback ambiguous, so resolution must go through
# the concrete subclass's MRO to land on the real sibling method.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_resolver import CallResolver
from codebase_rag.parsers.class_ingest.utils import c3_linearize
from codebase_rag.tests.time_bounds import cpu_time
from codebase_rag.types_defs import NodeType, PropertyDict, PropertyValue, ResultRow

PROJECT = "proj"

FILES = {
    "pkg/__init__.py": "",
    # A decoy class declaring the same method name (mirrors a TYPE_CHECKING stub)
    # so the trie fallback alone cannot pick the right target.
    "pkg/decoy.py": ("class Deps:\n    def infer_vars(self):\n        return None\n"),
    "pkg/mixin_a.py": (
        "class AMixin:\n    def traverse(self):\n        return self.infer_vars()\n"
    ),
    "pkg/mixin_b.py": ("class BMixin:\n    def infer_vars(self):\n        return {}\n"),
    "pkg/engine.py": (
        "from .mixin_a import AMixin\n"
        "from .mixin_b import BMixin\n\n\n"
        "class Engine(AMixin, BMixin):\n"
        "    def other(self):\n"
        "        return None\n"
    ),
}


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue]] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append((from_spec[2], str(rel_type), to_spec[2]))

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        return None


def _calls(
    tmp_path: Path, files: dict[str, str] = FILES
) -> set[tuple[PropertyValue, PropertyValue]]:
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    parsers, queries = load_parsers()
    cap = _Capture()
    GraphUpdater(
        ingestor=cap,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return {
        (frm, to) for (frm, rel, to) in cap.rels if rel == cs.RelationshipType.CALLS
    }


class TestSiblingMixinResolution:
    def test_self_call_resolves_to_sibling_mixin_method(self, tmp_path: Path) -> None:
        calls = _calls(tmp_path)
        assert (
            "proj.pkg.mixin_a.AMixin.traverse",
            "proj.pkg.mixin_b.BMixin.infer_vars",
        ) in calls, calls

    def test_does_not_resolve_to_decoy_class(self, tmp_path: Path) -> None:
        calls = _calls(tmp_path)
        assert (
            "proj.pkg.mixin_a.AMixin.traverse",
            "proj.pkg.decoy.Deps.infer_vars",
        ) not in calls, calls


_SUPER_FILES = {
    "shapes.py": """class Shape:
    def __init__(self): pass
    def area(self): return 1

class Square(Shape):
    def __init__(self): super(Square, self).__init__()
    def area(self): return super(Square, self).area() + 10

class Tile(Square):
    def area(self): return super(Square, self).area() + 100
    def other(self, clone): return super(Square, clone).area()

class Saver:
    def save(self): return "Saver.save"

class Model(Saver): pass

class AuditMixin:
    def save(self): return "AuditMixin.save"

class Invoice(Model, AuditMixin): pass

class LogMixin:
    def save(self): return "log+" + super().save()

class Order(LogMixin, Model): pass

def submit():
    inv = Invoice()
    return inv.save()
""",
    "other.py": """import shapes
from shapes import Square as Alias

class Unrelated:
    def area(self): return -1

class Wide(shapes.Square):
    def area(self): return super(shapes.Square, self).area() + 1000
    def aliased(self): return super(Alias, self).area()

def from_outside(obj):
    return super(Alias, obj).area()
""",
}


def test_explicit_super_starts_after_the_named_class(tmp_path: Path) -> None:
    calls = _calls(tmp_path, _SUPER_FILES)
    for caller in (
        "shapes.Square.area",
        "shapes.Tile.area",
        "shapes.Tile.other",
        "other.Wide.area",
        "other.Wide.aliased",
        "other.from_outside",
    ):
        assert {to for frm, to in calls if frm == f"proj.{caller}"} == {
            "proj.shapes.Shape.area"
        }, caller
    assert {to for frm, to in calls if frm == "proj.shapes.Square.__init__"} == {
        "proj.shapes.Shape.__init__"
    }


def test_inherited_and_mixin_lookups_use_python_order(tmp_path: Path) -> None:
    calls = _calls(tmp_path, _SUPER_FILES)
    for caller in ("submit", "LogMixin.save"):
        assert {to for frm, to in calls if frm == f"proj.shapes.{caller}"} == {
            "proj.shapes.Saver.save"
        }


def test_super_rejects_conflicting_mixin_targets(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "m.py": """class M:
    def run(self): return super().act()
class A:
    def act(self): pass
class B:
    def act(self): pass
class X(M, A): pass
class Y(M, B): pass
"""
        },
    )
    assert not any(frm == "proj.m.M.run" for frm, _ in calls)


def test_inconsistent_bases_keep_the_breadth_first_fallback(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "m.py": """class A:
    def act(self): pass
class B(A): pass
class Invalid(A, B):
    def run(self): return super().act()
"""
        },
    )
    assert ("proj.m.Invalid.run", "proj.m.A.act") in calls


def test_python_mro_handles_a_deep_base_chain() -> None:
    registry = FunctionRegistryTrie()
    classes = [f"proj.m.C{i}" for i in range(1200)]
    for name in classes:
        registry[name] = NodeType.CLASS
    resolver = CallResolver(
        function_registry=registry,
        import_processor=MagicMock(import_mapping={}),
        type_inference=MagicMock(),
        class_inheritance={
            cls: [base] for cls, base in zip(classes[:-1], classes[1:], strict=True)
        },
    )
    assert resolver.python_class_mro(classes[0]) == classes


def test_c3_handles_a_deep_branch_in_multiple_inheritance() -> None:
    chain = [f"C{i}" for i in range(1200)]
    bases = {cls: [base] for cls, base in zip(chain[:-1], chain[1:], strict=True)}
    bases["Root"] = [chain[0], "Mixin"]
    assert c3_linearize("Root", lambda cls: bases.get(cls, [])) == [
        "Root",
        *chain,
        "Mixin",
    ]


def test_c3_depth_limit_includes_the_longer_path_to_a_shared_base() -> None:
    bases = {"D": ["B", "C"], "B": ["A"], "C": ["X"], "X": ["A"], "A": []}
    assert c3_linearize("D", bases.__getitem__, max_depth=2) is None
    assert c3_linearize("D", bases.__getitem__, max_depth=3) == [
        "D",
        "B",
        "C",
        "X",
        "A",
    ]


def test_c3_cycle_is_rejected_without_recursing() -> None:
    bases = {"B": ["C"], "C": ["B"]}
    assert c3_linearize("B", bases.__getitem__) is None


def test_c3_gives_up_on_a_hierarchy_no_person_writes() -> None:
    # Each class adds a base, so the orders together hold N * N / 2 names.
    ladder = {f"C{i}": [f"C{i + 1}", f"M{i}"] for i in range(5000)}
    # One class with every other as a base compares each with each.
    wide = {"Root": [f"B{i}" for i in range(5000)]}
    with cpu_time() as spent:
        assert c3_linearize("C0", lambda cls: ladder.get(cls, [])) is None
        assert c3_linearize("Root", lambda cls: wide.get(cls, [])) is None
        assert spent() < 5


def test_a_long_chain_under_two_bases_costs_its_length() -> None:
    chain = {f"D{i}": [f"D{i + 1}"] for i in range(20_000)}
    chain["Top"] = ["Other", "D0"]
    read: list[str] = []

    def bases_of(cls: str) -> list[str]:
        read.append(cls)
        return chain.get(cls, [])

    order = c3_linearize("Top", bases_of)
    assert len(order or ()) == 20_003
    assert len(read) == 20_003


def test_a_class_order_is_read_once_until_the_caches_are_reset() -> None:
    registry = FunctionRegistryTrie()
    registry["proj.m.A"] = registry["proj.m.B"] = NodeType.CLASS
    inherits = {"proj.m.A": ["proj.m.B"]}
    resolver = CallResolver(
        function_registry=registry,
        import_processor=MagicMock(import_mapping={}),
        type_inference=MagicMock(),
        class_inheritance=inherits,
    )
    assert resolver.python_class_mro("proj.m.A") == ["proj.m.A", "proj.m.B"]
    inherits["proj.m.A"] = []
    assert resolver.python_class_mro("proj.m.A") == ["proj.m.A", "proj.m.B"]
    resolver.reset_resolution_caches()
    assert resolver.python_class_mro("proj.m.A") == ["proj.m.A"]


def test_super_with_an_unknown_receiver_takes_what_every_one_reaches(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/m.py": (
                "class A:\n"
                "    def act(self): pass\n"
                "    def only(self): pass\n"
                "class M(A): pass\n"
                "class B(A):\n"
                "    def act(self): pass\n"
                "class D(M, B): pass\n"
                "def unknown(obj): return super(M, obj).act()\n"
                "def agreed(obj): return super(M, obj).only()\n"
                "def known(obj: D): return super(M, obj).act()\n"
                "class N(M):\n"
                "    def inside(self, obj): return super(M, obj).act()\n"
                "    def own(self): return super(M, self).act()\n"
            ),
        },
    )
    reached = {
        (str(src).removeprefix("proj.pkg.m."), str(dst).removeprefix("proj.pkg.m."))
        for src, dst in calls
    }
    assert reached >= {
        ("agreed", "A.only"),
        ("known", "B.act"),
        ("N.own", "A.act"),
    }
    assert not {src for src, _ in reached} & {"unknown", "N.inside"}
