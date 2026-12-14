# Scala imports of the project's own packages, `new C()` and parameterless
# method selections (issue #2450).
#
# The layout is the one the issue indexed for Java and Scala side by side:
# `src/main/scala/shop/Cart.scala` declaring `package shop`, imported from
# `src/main/scala/app/App.scala`. Java bound the import to the project's own
# Module; Scala minted an ExternalModule named `shop`, and everything resolved
# through the import (the cross-package `Item("x")`) went with it.
#
# Each assertion names the exact target qn and label. A test that only counted
# IMPORTS edges would pass on the broken build, which emitted two of them --
# both to the phantom ExternalModule.


import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.scala import (
    scan_scala_packages,
)
from codebase_rag.tests.conftest import (
    get_relationships,
    run_updater,
)
from evals.cgr_graph import _StatefulIngestor

SKIP = "scala"


PROJECT = "scalaimp"


SRC = f"{PROJECT}.src.main.scala"


CART_SCALA = """package shop
class Cart { def total(): Double = 0; def size: Int = 0; val count: Int = 0 }
case class Item(name: String)
"""


@pytest.fixture
def project(temp_repo: Path) -> Path:
    root = temp_repo / PROJECT
    root.mkdir()
    return root


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _edges(mock_ingestor: MagicMock, rel_type: str) -> list[tuple[str, str, str]]:
    return [
        (str(c.args[0][2]), str(c.args[2][0]), str(c.args[2][2]))
        for c in get_relationships(mock_ingestor, rel_type)
    ]


def _targets_from(
    mock_ingestor: MagicMock, rel_type: str, source_qn: str
) -> set[tuple[str, str]]:
    return {
        (label, target)
        for source, label, target in _edges(mock_ingestor, rel_type)
        if source == source_qn
    }


def _index(root: Path, mock_ingestor: MagicMock, files: dict[str, str]) -> None:
    _write(root, files)
    run_updater(root, mock_ingestor, skip_if_missing=SKIP)


def test_a_selector_import_of_a_project_package_lands_on_its_module(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """`import shop.{Cart, Item}` targets the Module declaring package shop.

    Item lives in Cart.scala, so no file is named after it: the target has to
    come from the package declaration, not from probing `shop/Item.scala`.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/Cart.scala": CART_SCALA,
            "src/main/scala/app/App.scala": """package app
import shop.{Cart, Item}
object App { def run(): Double = { val c = new Cart(); val i = Item("x"); c.total() } }
""",
        },
    )

    imports = _targets_from(mock_ingestor, "IMPORTS", f"{SRC}.app.App")

    assert imports == {("Module", f"{SRC}.shop.Cart")}, imports


def test_a_cross_package_case_class_construction_instantiates_the_class(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """`Item("x")` in package app INSTANTIATES shop's Item through the import.

    Inside package shop the same construction already resolved; across the
    package boundary the import named an external `shop.Item`, so the
    resolver treated the name as external and dropped it.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/Cart.scala": CART_SCALA,
            "src/main/scala/app/App.scala": """package app
import shop.Item
object App { def run(): Item = Item("x") }
""",
        },
    )

    instantiates = _targets_from(
        mock_ingestor, "INSTANTIATES", f"{SRC}.app.App.App.run"
    )

    assert ("Class", f"{SRC}.shop.Cart.Item") in instantiates, instantiates


def test_a_package_not_mirroring_its_directory_still_resolves(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """The package clause decides, not the directory the file sits in.

    Scala does not tie packages to directories, and flattening the common
    prefix (`com/acme` omitted) is an accepted layout.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/flat/Models.scala": """package com.acme.shop
class Cart { def total(): Double = 0 }
""",
            "src/main/scala/app/App.scala": """package com.acme.app
import com.acme.shop.Cart
object App { def run(): Cart = new Cart() }
""",
        },
    )

    imports = _targets_from(mock_ingestor, "IMPORTS", f"{SRC}.app.App")
    instantiates = _targets_from(
        mock_ingestor, "INSTANTIATES", f"{SRC}.app.App.App.run"
    )

    assert imports == {("Module", f"{SRC}.flat.Models")}, imports
    assert ("Class", f"{SRC}.flat.Models.Cart") in instantiates, instantiates


def test_a_wildcard_import_targets_the_modules_the_file_uses(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """`import shop._` lands on the package's modules whose names are used.

    The package spans two files; App uses Cart only, so Pricing.scala gets no
    edge. Calls through the wildcard still bind to the project's class.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/Cart.scala": CART_SCALA,
            "src/main/scala/shop/Pricing.scala": """package shop
object Pricing { def rate(): Double = 1 }
""",
            "src/main/scala/app/App.scala": """package app
import shop._
object App { def run(): Cart = new Cart() }
""",
        },
    )

    imports = _targets_from(mock_ingestor, "IMPORTS", f"{SRC}.app.App")
    instantiates = _targets_from(
        mock_ingestor, "INSTANTIATES", f"{SRC}.app.App.App.run"
    )

    assert imports == {("Module", f"{SRC}.shop.Cart")}, imports
    assert ("Class", f"{SRC}.shop.Cart.Cart") in instantiates, instantiates


def test_a_project_base_class_imported_across_packages_is_inherited(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """`class Special extends Cart` binds INHERITS to the imported class."""
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/Cart.scala": CART_SCALA,
            "src/main/scala/app/Special.scala": """package app
import shop.Cart
class Special extends Cart
""",
        },
    )

    inherits = _targets_from(mock_ingestor, "INHERITS", f"{SRC}.app.Special.Special")

    assert ("Class", f"{SRC}.shop.Cart.Cart") in inherits, inherits


def test_new_instantiates_the_class_in_the_same_file(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """`new Cart()`, `new Cart` and `new Box[Int](1)` all INSTANTIATE.

    instance_expression was not a call node, so no construction through
    `new` emitted anything, even beside the class it names.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/Cart.scala": """package shop
class Cart { def total(): Double = 0 }
class Bag
class Box[T](v: T)
object Use { def a() = { val c = new Cart(); val b = new Bag; val x = new Box[Int](1); c } }
""",
        },
    )

    instantiates = _targets_from(
        mock_ingestor, "INSTANTIATES", f"{SRC}.shop.Cart.Use.a"
    )

    assert instantiates == {
        ("Class", f"{SRC}.shop.Cart.Cart"),
        ("Class", f"{SRC}.shop.Cart.Bag"),
        ("Class", f"{SRC}.shop.Cart.Box"),
    }, instantiates


def test_new_also_calls_the_auxiliary_constructors(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """A `def this(...)` runs on `new`, as a Java constructor does."""
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/Cart.scala": """package shop
class Cart(n: Int) { def this() = this(0) }
object Use { def a(): Cart = new Cart() }
""",
        },
    )

    calls = _targets_from(mock_ingestor, "CALLS", f"{SRC}.shop.Cart.Use.a")

    assert ("Method", f"{SRC}.shop.Cart.Cart.this") in calls, calls


def test_a_parameterless_selection_on_a_typed_receiver_calls_the_method(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """`c.size` and `println(c.total)` CALLS the method once c's type is known.

    Calling a parameterless def without parentheses is the idiomatic form, and
    the only legal one for a def declared without `()`.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/Cart.scala": CART_SCALA,
            "src/main/scala/app/App.scala": """package app
import shop.Cart
object App {
  def run(): Int = { val c = new Cart(); println(c.total); c.size }
  def typed(c: Cart): Int = c.size
  def annotated(): Int = { val c: Cart = make(); c.size }
  def make(): Cart = new Cart()
}
""",
        },
    )

    run_calls = _targets_from(mock_ingestor, "CALLS", f"{SRC}.app.App.App.run")
    typed_calls = _targets_from(mock_ingestor, "CALLS", f"{SRC}.app.App.App.typed")
    annotated_calls = _targets_from(
        mock_ingestor, "CALLS", f"{SRC}.app.App.App.annotated"
    )

    assert ("Method", f"{SRC}.shop.Cart.Cart.size") in run_calls, run_calls
    assert ("Method", f"{SRC}.shop.Cart.Cart.total") in run_calls, run_calls
    assert ("Method", f"{SRC}.shop.Cart.Cart.size") in typed_calls, typed_calls
    assert ("Method", f"{SRC}.shop.Cart.Cart.size") in annotated_calls, annotated_calls


def test_an_inner_block_binding_hides_the_outer_one_only_inside_it(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """An inner `val c = new Crate()` does not untype the outer `c: Cart`.

    Each selection reads the binding in effect where it sits: `c.size`
    before the block is a Cart's, `c.weight` inside it a Crate's.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/Cart.scala": CART_SCALA
            + """class Crate { def weight: Int = 1; def size: Int = 2 }
object Use {
  def run(): Int = {
    val c = new Cart()
    val n = c.size
    { val c = new Crate(); c.weight }
    n
  }
}
""",
        },
    )

    calls = _targets_from(mock_ingestor, "CALLS", f"{SRC}.shop.Cart.Use.run")

    assert {
        ("Method", f"{SRC}.shop.Cart.Cart.size"),
        ("Method", f"{SRC}.shop.Cart.Crate.weight"),
    } <= calls, calls
    assert ("Method", f"{SRC}.shop.Cart.Crate.size") not in calls, calls


def test_an_external_import_still_targets_an_external_module(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """A library import keeps its ExternalModule, even beside a namesake class.

    The project declares its own `List` in package shop; `java.util.List`
    must not be captured by it.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/shop/List.scala": """package shop
class List
""",
            "src/main/scala/app/App.scala": """package app
import java.util.List
import scala.collection.mutable.{Queue, Stack}
object App { def run(): Int = 1 }
""",
        },
    )

    imports = _targets_from(mock_ingestor, "IMPORTS", f"{SRC}.app.App")

    assert imports == {
        ("ExternalModule", "java.util"),
        ("ExternalModule", "scala.collection.mutable"),
    }, imports


def test_each_package_block_resolves_its_imports_from_its_own_package(
    project: Path, mock_ingestor: MagicMock
) -> None:
    """Sibling `package left { ... }` and `package right { ... }` blocks each
    resolve a relative import against their OWN package.

    Under `package outer`, `import model.Item` in block `left` names
    `outer.left.model.Item`. Read against the file's top-level package
    alone it named the decoy `outer.model.Item` instead.
    """
    _index(
        project,
        mock_ingestor,
        {
            "src/main/scala/left/model/Item.scala": """package outer.left.model
class Item
""",
            "src/main/scala/right/model/Part.scala": """package outer.right.model
class Part
""",
            "src/main/scala/model/Decoy.scala": """package outer.model
class Item
class Part
""",
            "src/main/scala/app/Multi.scala": """package outer
package left {
  import model.Item
  object UseLeft { def make(): Item = new Item() }
}
package right {
  import model.Part
  object UseRight { def make(): Part = new Part() }
}
""",
        },
    )

    imports = _targets_from(mock_ingestor, "IMPORTS", f"{SRC}.app.Multi")
    left = _targets_from(mock_ingestor, "INSTANTIATES", f"{SRC}.app.Multi.UseLeft.make")
    right = _targets_from(
        mock_ingestor, "INSTANTIATES", f"{SRC}.app.Multi.UseRight.make"
    )

    assert imports == {
        ("Module", f"{SRC}.left.model.Item"),
        ("Module", f"{SRC}.right.model.Part"),
    }, imports
    assert left == {("Class", f"{SRC}.left.model.Item.Item")}, left
    assert right == {("Class", f"{SRC}.right.model.Part.Part")}, right


def _stateful_index(store: _StatefulIngestor, root: Path, force: bool) -> None:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.SCALA not in parsers:
        pytest.skip("scala parser not available")
    GraphUpdater(ingestor=store, repo_path=root, parsers=parsers, queries=queries).run(
        force=force
    )


def _stateful_edges(
    store: _StatefulIngestor, rel_type: str
) -> set[tuple[str, str, str]]:
    return {
        (str(source), str(label), str(target))
        for (_fl, source, rel, label, target) in store.edges
        if rel == rel_type
    }


def test_an_incremental_run_keeps_imports_into_an_unchanged_provider(
    project: Path,
) -> None:
    """Editing only App.scala keeps its imports on shop's Module.

    A fresh updater parses only the changed file, so Cart.scala's package
    clause has to be recovered from disk; without it the import would fall
    back to the phantom ExternalModule a clean index never emits.
    """
    _write(
        project,
        {
            "src/main/scala/shop/Cart.scala": CART_SCALA,
            "src/main/scala/app/App.scala": """package app
import shop.{Cart, Item}
object App { def run(): Item = { val c = new Cart(); println(c.size); Item("x") } }
""",
        },
    )
    store = _StatefulIngestor()
    _stateful_index(store, project, force=True)
    clean_imports = _stateful_edges(store, "IMPORTS")

    app = project / "src/main/scala/app/App.scala"
    cache_mtime = state_file(project, cs.HASH_CACHE_FILENAME).stat().st_mtime
    app.write_text(app.read_text() + "// touched\n")
    os.utime(app, (cache_mtime + 1, cache_mtime + 1))
    _stateful_index(store, project, force=False)

    run_qn = f"{SRC}.app.App.App.run"
    assert (
        _stateful_edges(store, "IMPORTS")
        == clean_imports
        == {(f"{SRC}.app.App", "Module", f"{SRC}.shop.Cart")}
    ), _stateful_edges(store, "IMPORTS")
    assert (run_qn, "Class", f"{SRC}.shop.Cart.Item") in _stateful_edges(
        store, "INSTANTIATES"
    )
    assert (run_qn, "Method", f"{SRC}.shop.Cart.Cart.size") in _stateful_edges(
        store, "CALLS"
    )


def _parse_scala(source: str) -> Node:
    parsers, _queries = load_parsers()
    if cs.SupportedLanguage.SCALA not in parsers:
        pytest.skip("scala parser not available")
    return parsers[cs.SupportedLanguage.SCALA].parse(source.encode()).root_node


def test_a_package_object_declares_its_members_in_its_own_package() -> None:
    """`package object util` inside `package shop` holds shop.util's members.

    A destructuring `val (lo, hi)` declares no single member, and a package
    object with no body declares nothing at all.
    """
    with_body = _parse_scala(
        "package shop\npackage object util "
        "{ def helper(): Int = 1; val rate = 2; val (lo, hi) = (0, 1) }"
    )
    bodiless = _parse_scala("package shop\npackage object util")

    assert scan_scala_packages(with_body).packages == {
        "shop": frozenset(),
        "shop.util": frozenset({"helper", "rate"}),
    }
    assert scan_scala_packages(bodiless).packages == {"shop": frozenset()}
