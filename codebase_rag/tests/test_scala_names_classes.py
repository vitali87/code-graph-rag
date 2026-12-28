"""The class a Scala name stands for: one of a Java file, or behind an alias.

Scala and Java compile into one set of packages, so a Scala file names a Java
class as it does a Scala one. A package object gives names to classes and
objects that live elsewhere (`val Show = kernel.Show`), and a companion's
`apply` with type arguments alone returns the instance the member is read on
(`Show[Int].show(1)`).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_incremental_interface_skip import (
    PROJECT,
    _diff,
    _edit_after_cache,
    _materialise,
    _snapshot,
    _updater,
)
from evals.cgr_graph import _StatefulIngestor

SKIP = "scala"

R = cs.RelationshipType
KINDS = {R.CALLS, R.INSTANTIATES}

GREETER = (
    "public class Greeter {\n"
    "    public int greet(int a) { return a; }\n"
    "    public int greet(int a, int b) { return a; }\n"
    "    public int greet(String a, int b) { return b; }\n"
    "    public static int make(int a) { return a; }\n"
    "}\n"
)
IN_ACME = f"package com.acme;\n{GREETER}"
RUN = (
    "object Program {\n  def run(g: Greeter): Int = {\n"
    "    g.greet(1)\n    new Greeter().greet(1)\n    Greeter.make(1)\n  }\n}\n"
)
CALLED = {
    ("CALLS", "Greeter.greet(int)", "exact"),
    ("CALLS", "Greeter.make(int)", "exact"),
    ("INSTANTIATES", "Greeter", "exact"),
}
# (the Scala file, its text, the Java file, its text)
NAMED = {
    "imported": (
        "app/Program.scala",
        f"package app\nimport com.acme.Greeter\n{RUN}",
        "src/com/acme/Greeter.java",
        IN_ACME,
    ),
    "wildcard": (
        "app/Program.scala",
        f"package app\nimport com.acme._\n{RUN}",
        "src/com/acme/Greeter.java",
        IN_ACME,
    ),
    "relative import": (
        "app/Program.scala",
        f"package com\nimport acme.Greeter\n{RUN}",
        "src/com/acme/Greeter.java",
        IN_ACME,
    ),
    "same package": (
        "app/Program.scala",
        f"package com.acme\n{RUN}",
        "src/com/acme/Greeter.java",
        IN_ACME,
    ),
    "no package": ("app/Program.scala", RUN, "lib/Greeter.java", GREETER),
    "package block": (
        "app/Program.scala",
        f"package app {{\nimport com.acme.Greeter\n{RUN}}}\n",
        "src/com/acme/Greeter.java",
        IN_ACME,
    ),
}
# A Greeter that the Scala file cannot mean.
NOT_NAMED = {
    "another package": (f"package app\n{RUN}", IN_ACME),
    "another import": (f"package app\nimport com.other.Greeter\n{RUN}", IN_ACME),
    "outside every package": (f"package app\n{RUN}", GREETER),
}


def _need(*languages: cs.SupportedLanguage) -> None:
    parsers, _queries = load_parsers()
    if missing := [str(lang) for lang in languages if lang not in parsers]:
        pytest.skip(f"{missing} grammar not available")


@pytest.fixture
def root(temp_repo: Path) -> Path:
    _need(cs.SupportedLanguage.SCALA, cs.SupportedLanguage.JAVA)
    return temp_repo / PROJECT


def _index(root: Path) -> _StatefulIngestor:
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    return store


def _reached(store: _StatefulIngestor, caller: str) -> set[tuple[str, str, str]]:
    """(relationship, the target without its module, the certainty) of the
    calls `caller` makes."""
    modules = sorted(
        (str(uid) for (label, uid) in store.nodes if label == cs.NodeLabel.MODULE),
        key=len,
        reverse=True,
    )
    found = set()
    for edge in store.keyed_edges:
        _, source, rel, _, target, _site = edge
        if rel not in KINDS or not str(source).endswith(caller):
            continue
        module = next(m for m in modules if str(target).startswith(f"{m}."))
        resolution = str(store.props_for(edge).get(cs.KEY_RESOLUTION))
        found.add((str(rel), str(target)[len(module) + 1 :], resolution))
    return found


@pytest.mark.parametrize("name", NAMED)
def test_a_scala_file_names_a_java_class(root: Path, name: str) -> None:
    caller, scala, callee, java = NAMED[name]
    _materialise(root, {caller: scala, callee: java})

    assert _reached(_index(root), "Program.run") == CALLED


@pytest.mark.parametrize("name", NOT_NAMED)
def test_a_java_class_of_another_package_is_not_named(root: Path, name: str) -> None:
    scala, java = NOT_NAMED[name]
    _materialise(root, {"app/Program.scala": scala, "lib/Greeter.java": java})

    exact = {row for row in _reached(_index(root), "Program.run") if row[2] == "exact"}
    assert exact == set()


@pytest.mark.parametrize("name", NAMED)
def test_a_sync_reaches_the_java_class_as_a_new_index_does(
    root: Path, name: str
) -> None:
    caller, scala, callee, java = NAMED[name]
    _materialise(root, {caller: scala, callee: java})
    store = _index(root)

    _edit_after_cache(root, {caller: f"// edited\n{scala}"})
    _updater(store, root).run()

    assert _reached(store, "Program.run") == CALLED
    synced, clean = _snapshot(store), _snapshot(_index(root))
    assert synced == clean, _diff(synced, clean)


def test_java_overloads_that_only_types_tell_apart_are_a_guess(root: Path) -> None:
    scala = "object Program {\n  def run(g: Greeter): Int = g.greet(1, 2)\n}\n"
    _materialise(root, {"Program.scala": scala, "lib/Greeter.java": GREETER})

    assert _reached(_index(root), "Program.run") == {
        ("CALLS", "Greeter.greet(int,int)", "heuristic")
    }


def test_a_scala_class_calls_what_its_java_base_declares(root: Path) -> None:
    scala = (
        "package app\nimport com.acme.Greeter\n"
        "class Loud extends Greeter {\n"
        "  override def greet(a: Int): Int = a\n"
        "  def run(): Int = {\n    greet(1)\n    this.greet(1, 2)\n  }\n}\n"
    )
    java = (
        "package com.acme;\npublic class Greeter {\n"
        "    public int greet(int a) { return a; }\n"
        "    public int greet(int a, int b) { return a; }\n}\n"
    )
    _materialise(root, {"app/Loud.scala": scala, "com/acme/Greeter.java": java})

    assert _reached(_index(root), "Loud.run") == {
        ("CALLS", "Loud.greet", "exact"),
        ("CALLS", "Greeter.greet(int,int)", "exact"),
    }


def test_files_without_a_package_see_one_another(root: Path) -> None:
    _materialise(
        root,
        {
            "app/Program.scala": "object Program {\n"
            "  def run(g: Greeter): Int = g.greet(1) + Maker.make(1)\n}\n",
            "lib/Greeter.scala": "class Greeter { def greet(a: Int): Int = a }\n"
            "object Maker { def make(a: Int): Int = a }\n",
        },
    )

    assert _reached(_index(root), "Program.run") == {
        ("CALLS", "Greeter.greet", "exact"),
        ("CALLS", "Maker.make", "exact"),
    }


SHOW = """package shop.kernel
trait Show[A] extends Show.Showing[A]
abstract class ShowFunctions { def quoted(x: String): String = x }
object Show extends ShowFunctions {
  val always = new Function1[Int, Int] { def apply(x: Int): Int = x }
  trait Showing[A] { def show(x: A): String }
  def apply[A](implicit instance: Show[A]): Show[A] = instance
}
"""
BAG = """package shop
package data
private[data] object BagImpl { def empty(n: Int): Int = n }
"""


@pytest.mark.parametrize("imported", ["shop.Show", "shop._"])
def test_an_alias_in_a_package_object_names_what_it_stands_for(
    root: Path, imported: str
) -> None:
    _materialise(
        root,
        {
            "kernel/Show.scala": SHOW,
            "package.scala": "package object shop {\n"
            "  type Show[A] = shop.kernel.Show[A]\n"
            "  val Show = shop.kernel.Show\n}\n",
            "data/Bag.scala": BAG,
            # The alias sees the members of its own package.
            "data/package.scala": "package shop\n"
            "package object data {\n  val Bag = BagImpl\n}\n",
            "data/Use.scala": f"package shop.data\nimport {imported}\n"
            "class Use {\n"
            "  def run(s: Show[Int]): Int = {\n"
            '    Show.quoted("a")\n    s.show(1)\n    Bag.empty(1)\n  }\n'
            "  def summon(): String = Show[Int].show(2)\n}\n",
        },
    )
    store = _index(root)

    show = ("CALLS", "Show$.Showing.show", "exact")
    assert _reached(store, "Use.run") == {
        ("CALLS", "ShowFunctions.quoted", "exact"),
        ("CALLS", "BagImpl.empty", "exact"),
        show,
    }
    # A method of an anonymous class is no other result type of `apply`.
    assert show in _reached(store, "Use.summon")


def test_aliases_that_name_each_other_end_the_search(root: Path) -> None:
    _materialise(
        root,
        {
            "Use.scala": "object Loop {\n  val A = B\n  val B = A\n"
            "  def run(): Int = A.go(1)\n}\n",
            "package.scala": "package object shop {\n  val C = D\n  val D = C\n}\n",
            "shop/Use.scala": "package shop\nobject Use { def run(): Int = C.go(1) }\n",
        },
    )

    store = _index(root)

    assert _reached(store, "Loop.run") == _reached(store, "Use.run") == set()
