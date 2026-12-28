"""Java name lookups read each scope once and a nested type by its name.

The variable map walked its scope once per kind of declaration, a lookup of a
name in a file walked the whole file again for each name, and a nested type was
found by listing every definition of the module. A method's return type was read
from its file again for every call to it, and an overload's type variables for
every call it was weighed for. The bounds below count nodes and rows, never
time, so they hold on any machine.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.ast_cache import BoundedASTCache
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.java import variable_analyzer
from codebase_rag.parsers.java.type_inference import JavaTypeInferenceEngine
from codebase_rag.types_defs import NodeType, SimpleNameLookup

PARSERS, QUERIES = load_parsers()
MODULE = "proj.src.Shop"
OTHER = "proj.src.Depot"

SHOP = """
class Shop {
  Cart cart;
  void run(Order order) {
    Item first = order.first();
    Item second;
    second = first;
    for (Item each : order.items()) { each.touch(); }
    try (Reader in = open()) { in.read(); } catch (Failure bad) { bad.log(); }
  }
}
"""


class _Tree:
    """A parsed file whose nodes count each read of their children."""

    def __init__(self, source: str) -> None:
        self.root = PARSERS[cs.SupportedLanguage.JAVA].parse(source.encode()).root_node
        self.size = sum(1 for _ in _nodes(self.root))


def _nodes(root: Node) -> Iterator[Node]:
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.children)


class _Counted:
    """A node that counts how many nodes a walk from it opens."""

    def __init__(self, node: Node, counter: list[int] | None = None) -> None:
        self._node = node
        self._counter = [0] if counter is None else counter

    @property
    def opened(self) -> int:
        return self._counter[0]

    def reset(self) -> None:
        self._counter[0] = 0

    @property
    def children(self) -> list[_Counted]:
        self._counter[0] += 1
        return [_Counted(child, self._counter) for child in self._node.children]

    def __getattr__(self, name: str) -> object:
        return getattr(self._node, name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Counted) and self._node == other._node

    def __hash__(self) -> int:
        return hash(self._node)


def _engine(
    tmp_path: Path, trees: dict[str, object]
) -> tuple[JavaTypeInferenceEngine, FunctionRegistryTrie, dict[Path, object]]:
    lookup: SimpleNameLookup = defaultdict(set)
    registry = FunctionRegistryTrie(simple_name_lookup=lookup)
    paths = {qn: tmp_path / f"{qn}.java" for qn in trees}
    loaded = {paths[qn]: root for qn, root in trees.items()}
    cache = MagicMock(spec=BoundedASTCache)
    cache.load.side_effect = lambda path: (loaded[path], cs.SupportedLanguage.JAVA)
    engine = JavaTypeInferenceEngine(
        import_processor=ImportProcessor(
            repo_path=tmp_path,
            project_name="proj",
            ingestor=MagicMock(),
            function_registry=registry,
        ),
        function_registry=registry,
        repo_path=tmp_path,
        project_name="proj",
        ast_cache=cache,
        queries=QUERIES,
        module_qn_to_file_path=paths,
        class_inheritance={},
        simple_name_lookup=lookup,
    )
    return engine, registry, loaded


def test_a_scope_is_walked_once_for_all_its_declarations(tmp_path: Path) -> None:
    tree = _Tree(SHOP)
    counted = _Counted(tree.root)
    engine, _, _ = _engine(tmp_path, {MODULE: tree.root})

    types = engine.build_variable_type_map(counted, MODULE)

    # Every kind of declaration is still read.
    assert {
        name: types.get(name) for name in ("first", "second", "each", "in", "bad")
    } == {
        "first": "Item",
        "second": "Item",
        "each": "Item",
        "in": "Reader",
        "bad": "Failure",
    }
    # One walk, and the few nodes the declarations themselves open.
    assert counted.opened < 2 * tree.size


def test_each_further_name_looked_up_in_a_file_does_not_walk_it_again(
    tmp_path: Path,
) -> None:
    tree = _Tree(SHOP)
    counted = _Counted(tree.root)
    engine, _, _ = _engine(tmp_path, {MODULE: counted})
    engine._lookup_variable_type("first", MODULE)
    counted.reset()

    assert engine._lookup_variable_type("each", MODULE) == "Item"
    assert engine._lookup_variable_type("bad", MODULE) == "Failure"
    assert engine._lookup_variable_type("absent", MODULE) is None

    assert counted.opened < tree.size


def test_a_file_is_never_answered_from_another_files_walk(tmp_path: Path) -> None:
    shop = _Tree(SHOP)
    depot = _Tree("class Depot { void go() { Crate first = null; } }")
    engine, _, _ = _engine(tmp_path, {MODULE: shop.root, OTHER: depot.root})

    assert engine._lookup_variable_type("first", MODULE) == "Item"
    assert engine._lookup_variable_type("first", OTHER) == "Crate"
    assert engine._lookup_variable_type("each", OTHER) is None


def test_an_edited_file_is_read_from_its_new_tree(tmp_path: Path) -> None:
    engine, _, loaded = _engine(tmp_path, {MODULE: _Tree(SHOP).root})
    assert engine._lookup_variable_type("first", MODULE) == "Item"

    (path,) = loaded
    loaded[path] = _Tree(SHOP.replace("Reader in", "Stream in")).root
    engine.reset_resolution_memos()

    assert engine._lookup_variable_type("in", MODULE) == "Stream"


RETURNS = """
class Till {
  Coin change(int cents) { return null; }
  Note change(String label) { return null; }
}
"""


def test_a_return_type_is_read_from_its_file_once(tmp_path: Path) -> None:
    tree = _Tree(RETURNS)
    counted = _Counted(tree.root)
    engine, _, _ = _engine(tmp_path, {MODULE: counted})
    till = f"{MODULE}.Till"
    assert engine._find_method_return_type(till, "change", ("int",)) == "Coin"
    assert engine._find_method_return_type(till, "refund") is None
    counted.reset()

    assert engine._find_method_return_type(till, "change", ("int",)) == "Coin"
    # That a class has no such method is remembered too.
    assert engine._find_method_return_type(till, "refund") is None

    assert counted.opened == 0


def test_a_return_type_is_not_another_overloads_or_another_files(
    tmp_path: Path,
) -> None:
    other = _Tree("class Till { Card change(int cents) { return null; } }")
    engine, _, _ = _engine(tmp_path, {MODULE: _Tree(RETURNS).root, OTHER: other.root})
    find = engine._find_method_return_type
    assert find(f"{MODULE}.Till", "change", ("int",)) == "Coin"

    assert find(f"{MODULE}.Till", "change", ("String",)) == "Note"
    assert find(f"{OTHER}.Till", "change", ("int",)) == "Card"
    assert find(f"{MODULE}.Till", "refund", ("int",)) is None


def test_a_return_type_an_edit_changed_is_read_again(tmp_path: Path) -> None:
    engine, _, loaded = _engine(tmp_path, {MODULE: _Tree(RETURNS).root})
    till = f"{MODULE}.Till"
    assert engine._find_method_return_type(till, "change", ("int",)) == "Coin"

    (path,) = loaded
    loaded[path] = _Tree(RETURNS.replace("Coin", "Token")).root
    engine.reset_resolution_memos()

    assert engine._find_method_return_type(till, "change", ("int",)) == "Token"


GENERIC = """
class Box<T> {
  <U> void put(U item) { }
  void put(int count) { }
  class Lid<V> { <W> void shut(W with) { } }
}
"""


def test_a_candidates_type_variables_are_read_from_its_file_once(
    tmp_path: Path,
) -> None:
    counted = _Counted(_Tree(GENERIC).root)
    engine, _, _ = _engine(tmp_path, {MODULE: counted})
    put = f"{MODULE}.Box.put(U)"
    absent = f"{MODULE}.Crate.put(U)"
    assert engine._java_type_variables(put) == {"T", "U"}
    assert engine._java_type_variables(absent) == frozenset()
    counted.reset()

    assert engine._java_type_variables(put) == {"T", "U"}
    # That a method has none is remembered too.
    assert engine._java_type_variables(absent) == frozenset()

    assert counted.opened == 0


def test_type_variables_are_not_another_overloads_or_another_files(
    tmp_path: Path,
) -> None:
    other = _Tree("class Box<K> { void put(U item) { } }")
    engine, _, _ = _engine(tmp_path, {MODULE: _Tree(GENERIC).root, OTHER: other.root})
    names = engine._java_type_variables
    assert names(f"{MODULE}.Box.put(U)") == {"T", "U"}

    assert names(f"{MODULE}.Box.put(int)") == {"T"}
    assert names(f"{MODULE}.Box.Lid.shut(W)") == {"T", "V", "W"}
    assert names(f"{OTHER}.Box.put(U)") == {"K"}


def test_type_variables_an_edit_changed_are_read_again(tmp_path: Path) -> None:
    engine, _, loaded = _engine(tmp_path, {MODULE: _Tree(GENERIC).root})
    put = f"{MODULE}.Box.put(U)"
    assert engine._java_type_variables(put) == {"T", "U"}

    (path,) = loaded
    loaded[path] = _Tree(GENERIC.replace("Box<T>", "Box<S>")).root
    engine.reset_resolution_memos()

    assert engine._java_type_variables(put) == {"S", "U"}


def _register(registry: FunctionRegistryTrie, **kinds: NodeType) -> None:
    for name, kind in kinds.items():
        registry[f"{MODULE}.{name.replace('__', '.')}"] = kind


def test_a_nested_type_is_found_without_listing_the_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, registry, _ = _engine(tmp_path, {})
    _register(registry, Shop=NodeType.CLASS, Shop__Slot=NodeType.CLASS)
    for i in range(400):
        registry[f"{MODULE}.Shop.method{i}()"] = NodeType.METHOD
    listed: list[int] = []
    real = FunctionRegistryTrie.find_with_prefix

    def counting(self: FunctionRegistryTrie, prefix: str) -> list[tuple[str, NodeType]]:
        found = real(self, prefix)
        listed.append(len(found))
        return found

    monkeypatch.setattr(FunctionRegistryTrie, "find_with_prefix", counting)

    assert engine._module_local_type("Slot", MODULE) == f"{MODULE}.Shop.Slot"
    assert sum(listed) < 10


def test_a_name_that_is_no_single_nested_type_stays_unresolved(tmp_path: Path) -> None:
    engine, registry, _ = _engine(tmp_path, {})
    _register(
        registry,
        Shop=NodeType.CLASS,
        Shop__Slot=NodeType.CLASS,
        Shop__Inner__Slot=NodeType.CLASS,
        Shop__Label=NodeType.METHOD,
    )
    registry[f"{OTHER}.Depot.Crate"] = NodeType.CLASS
    registry[f"{MODULE}Extra.Shop.Pallet"] = NodeType.CLASS

    # Two nested types of the name, a method of the name, a type of another
    # module, and a type of a module this one's name merely begins.
    assert engine._module_local_type("Slot", MODULE) is None
    assert engine._module_local_type("Label", MODULE) is None
    assert engine._module_local_type("Crate", MODULE) is None
    assert engine._module_local_type("Pallet", MODULE) is None
    assert engine._module_local_type("ot", MODULE) is None


def test_a_type_under_a_double_underscore_name_counts(tmp_path: Path) -> None:
    # Listing the module left these out: the registry's tree reads a segment
    # named like its own keys as one of them.
    engine, registry, _ = _engine(tmp_path, {})
    registry[f"{MODULE}.__Shop.Slot"] = NodeType.CLASS
    assert engine._module_local_type("Slot", MODULE) == f"{MODULE}.__Shop.Slot"

    # So a second type of the name leaves it unresolved, as two others would.
    registry[f"{MODULE}.Shop.Slot"] = NodeType.CLASS
    assert engine._module_local_type("Slot", MODULE) is None


def test_the_kept_walks_are_few() -> None:
    # A kept walk keeps its parse tree alive, which the bounded tree cache is
    # there to prevent.
    limit = variable_analyzer._name_sites.cache_info().maxsize
    assert limit is not None
    assert limit <= 16
