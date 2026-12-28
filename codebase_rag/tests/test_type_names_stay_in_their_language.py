"""A written type name reaches no type its language cannot name (issue #4316).

A receiver's or a construction's type is found by its simple name when nothing
closer declares it. That search answered any registered type, so a C# `new
Greeter()` built the C++ class of that name, and `g.greet()` called into it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_incremental_interface_skip import (
    PROJECT,
    _diff,
    _edit_after_cache,
    _materialise,
    _snapshot,
    _updater,
)
from codebase_rag.types_defs import NodeType
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
R = cs.RelationshipType

CPP_TYPE = (
    "class Greeter {\n public:\n  int greet(int a, int b);\n"
    "  int greet(int a, int b, int c);\n};\n"
)
CPP_CALLER = (
    '#include "greeter.h"\nint run() {\n  Greeter g;\n  return g.greet(1, 2);\n}\n'
)
CS_CALLER = (
    "class Program {\n    static void Run() {\n"
    "        Greeter g = new Greeter();\n        g.greet(1, 2);\n    }\n}\n"
)
CS_TYPE = "class Greeter {\n    public void greet(int a, int b) {}\n}\n"
DART_CALLER = "int run(Greeter g) {\n  return g.greet(1, 2);\n}\n"
DART_TYPE = "class Greeter {\n  int greet(int a, int b) => a + b;\n}\n"
PY_CALLER = "def run(g: Greeter):\n    return g.greet(1, 2)\n"
JAVA_TYPE = (
    "public class Greeter {\n    public int greet(int a, int b) { return a; }\n}\n"
)
JAVA_CALLER = (
    "class Program {\n    int run() {\n        Greeter g = new Greeter();\n"
    "        return g.greet(1, 2);\n    }\n}\n"
)
SCALA_CALLER = (
    "object Program {\n  def run(g: Greeter): Int = {\n    g.greet(1, 2)\n  }\n}\n"
)

CPP = {"cpp/greeter.h": CPP_TYPE}
# (the caller's language, its file, its text)
FOREIGN = {
    "csharp": (L.CSHARP, "app/Program.cs", CS_CALLER),
    "dart": (L.DART, "app/main.dart", DART_CALLER),
    "java": (L.JAVA, "app/Program.java", JAVA_CALLER),
    "python": (L.PYTHON, "app/main.py", PY_CALLER),
}
# (languages, files, the file whose `greet` the call reaches). Each holds the
# C++ type too, as the namesake the search must pass over or take.
REACHABLE = {
    "cpp": ((L.CPP,), {"app/main.cpp": CPP_CALLER}, "cpp/greeter.h"),
    "csharp": (
        (L.CSHARP, L.CPP),
        {"app/Program.cs": CS_CALLER, "zlib/Greeter.cs": CS_TYPE},
        "zlib/Greeter.cs",
    ),
    "dart": (
        (L.DART, L.CPP),
        {
            "app/main.dart": f"import '../zlib/greeter.dart';\n{DART_CALLER}",
            "zlib/greeter.dart": DART_TYPE,
        },
        "zlib/greeter.dart",
    ),
    "scala-to-java": (
        (L.SCALA, L.JAVA, L.CPP),
        {"app/Program.scala": SCALA_CALLER, "zlib/Greeter.java": JAVA_TYPE},
        "zlib/Greeter.java",
    ),
}


def _need(*languages: cs.SupportedLanguage) -> None:
    parsers, _queries = load_parsers()
    if missing := [str(lang) for lang in languages if lang not in parsers]:
        pytest.skip(f"grammars not installed: {missing}")


def _index(root: Path) -> _StatefulIngestor:
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    return store


def _greeter_edges(store: _StatefulIngestor) -> set[tuple[str, str]]:
    """(relationship, the target's file) of the edges from `app/` into a
    `Greeter` or its members."""
    paths = {
        str(uid): (props or {}).get(cs.KEY_PATH)
        for (_, uid), props in store.nodes.items()
    }
    kinds = {R.CALLS, R.INSTANTIATES}
    return {
        (str(rel), str(paths[str(target)]))
        for (_, caller, rel, _, target, _site) in store.keyed_edges
        if rel in kinds
        and str(caller).startswith(f"{PROJECT}.app.")
        and "Greeter" in str(target)
    }


@pytest.mark.parametrize("name", FOREIGN)
def test_a_type_name_reaches_no_type_of_an_unrelated_language(
    temp_repo: Path, name: str
) -> None:
    language, path, text = FOREIGN[name]
    _need(language, L.CPP)
    root = temp_repo / PROJECT
    _materialise(root, {**CPP, path: text})

    assert _greeter_edges(_index(root)) == set()


@pytest.mark.parametrize("name", REACHABLE)
def test_a_type_name_still_reaches_its_own_family(temp_repo: Path, name: str) -> None:
    languages, files, declared_in = REACHABLE[name]
    _need(*languages)
    root = temp_repo / PROJECT
    _materialise(root, {**CPP, **files})

    edges = _greeter_edges(_index(root))

    assert (str(R.CALLS), declared_in) in edges
    assert {target for _, target in edges} == {declared_in}


@pytest.mark.parametrize("name", ["csharp", "dart"])
def test_a_sync_keeps_the_languages_apart_as_a_fresh_index_does(
    temp_repo: Path, name: str
) -> None:
    # The C++ header is not parsed again, so its types come from the graph.
    language, path, text = FOREIGN[name]
    _need(language, L.CPP)
    root = temp_repo / PROJECT
    _materialise(root, {**CPP, path: text})
    store = _index(root)

    _edit_after_cache(root, {path: f"// edited\n{text}"})
    _updater(store, root).run()

    assert _greeter_edges(store) == set()
    synced, clean = _snapshot(store), _snapshot(_index(root))
    assert synced == clean, _diff(synced, clean)


# (the subclass's language, its file, its text)
SUBCLASSES = {
    "csharp": (L.CSHARP, "app/Loud.cs", "class Loud : Greeter {\n}\n"),
    "dart": (L.DART, "app/loud.dart", "class Loud extends Greeter {}\n"),
    "java": (L.JAVA, "app/Loud.java", "class Loud extends Greeter {\n}\n"),
    "python": (L.PYTHON, "app/loud.py", "class Loud(Greeter):\n    pass\n"),
    "typescript": (L.TS, "app/loud.ts", "class Loud extends Greeter {}\n"),
    "scala": (L.SCALA, "app/Loud.scala", "class Loud extends Greeter {\n}\n"),
}
# (languages, the subclass's key, the base's file, its text)
OWN_BASES = {
    "csharp": ((L.CSHARP, L.CPP), "csharp", "zlib/Greeter.cs", CS_TYPE),
    "dart": ((L.DART, L.CPP), "dart", "zlib/greeter.dart", DART_TYPE),
    "scala-to-java": (
        (L.SCALA, L.JAVA, L.CPP),
        "scala",
        "zlib/Greeter.java",
        JAVA_TYPE,
    ),
}


def _base_files(store: _StatefulIngestor) -> set[str]:
    """The files declaring the project types that `Loud` derives from; a base
    the project does not declare is an external node, not one of them."""
    paths = {
        str(uid): (props or {}).get(cs.KEY_PATH)
        for (_, uid), props in store.nodes.items()
    }
    return {
        str(path)
        for (_, child, rel, label, parent, _site) in store.keyed_edges
        if rel in {R.INHERITS, R.IMPLEMENTS}
        and label != cs.NodeLabel.EXTERNAL_MODULE
        and str(child).endswith(".Loud")
        and (path := paths.get(str(parent))) is not None
    }


@pytest.mark.parametrize("name", SUBCLASSES)
def test_a_base_name_reaches_no_type_of_an_unrelated_language(
    temp_repo: Path, name: str
) -> None:
    language, path, text = SUBCLASSES[name]
    _need(language, L.CPP)
    root = temp_repo / PROJECT
    _materialise(root, {**CPP, path: text})

    assert _base_files(_index(root)) == set()


@pytest.mark.parametrize("name", OWN_BASES)
def test_a_base_name_still_reaches_its_own_family(temp_repo: Path, name: str) -> None:
    languages, subclass, declared_in, base = OWN_BASES[name]
    _need(*languages)
    _, path, text = SUBCLASSES[subclass]
    root = temp_repo / PROJECT
    _materialise(root, {**CPP, path: text, declared_in: base})

    assert _base_files(_index(root)) == {declared_in}


# `app.h` declares its class as `proj.app.Greeter`, the name a type of the
# package around every file in `app/` would have.
CPP_AS_PACKAGE = {"app.h": CPP_TYPE}


@pytest.mark.parametrize("name", FOREIGN)
def test_a_type_name_reaches_no_enclosing_type_of_an_unrelated_language(
    temp_repo: Path, name: str
) -> None:
    language, path, text = FOREIGN[name]
    _need(language, L.CPP)
    root = temp_repo / PROJECT
    _materialise(root, {**CPP_AS_PACKAGE, path: text})
    store = _index(root)

    assert (str(cs.NodeLabel.CLASS), f"{PROJECT}.app.Greeter") in {
        (str(label), str(uid)) for label, uid in store.nodes
    }
    assert _greeter_edges(store) == set()


@pytest.mark.parametrize("name", SUBCLASSES)
def test_a_base_name_reaches_no_enclosing_type_of_an_unrelated_language(
    temp_repo: Path, name: str
) -> None:
    language, path, text = SUBCLASSES[name]
    _need(language, L.CPP)
    root = temp_repo / PROJECT
    _materialise(root, {**CPP_AS_PACKAGE, path: text})

    assert _base_files(_index(root)) == set()


@pytest.mark.parametrize("name", OWN_BASES)
def test_a_base_name_passes_over_an_enclosing_type_of_another_language(
    temp_repo: Path, name: str
) -> None:
    languages, subclass, declared_in, base = OWN_BASES[name]
    _need(*languages)
    _, path, text = SUBCLASSES[subclass]
    root = temp_repo / PROJECT
    _materialise(root, {**CPP_AS_PACKAGE, path: text, declared_in: base})

    assert _base_files(_index(root)) == {declared_in}


SHARED = "proj.util.x.I"


@pytest.mark.parametrize("order", [(L.PYTHON, L.TS), (L.TS, L.PYTHON)])
def test_a_name_two_languages_share_is_nameable_from_both_and_no_third(
    order: tuple[cs.SupportedLanguage, cs.SupportedLanguage],
) -> None:
    # A Python class and a TypeScript interface hold one name between them.
    kinds = {L.PYTHON: NodeType.CLASS, L.TS: NodeType.INTERFACE}
    registry = FunctionRegistryTrie()
    for language in order:
        with registry.in_language(language):
            registry[registry.register_unique_qn(SHARED, 1, kind=kinds[language])] = (
                kinds[language]
            )
    assert registry.held_name(SHARED)[0] == SHARED

    assert registry.is_nameable_in(SHARED, L.PYTHON)
    assert registry.is_nameable_in(SHARED, L.TS)
    assert not registry.is_nameable_in(SHARED, L.GO)

    del registry[SHARED]
    with registry.in_language(L.GO):
        registry[SHARED] = NodeType.CLASS
    assert not registry.is_nameable_in(SHARED, L.TS)


def test_a_base_beside_its_subclass_is_found_under_a_name_another_language_holds(
    temp_repo: Path,
) -> None:
    _need(L.PYTHON, L.TS)
    root = temp_repo / PROJECT
    held = "class x:\n    class Greeter:\n        pass\n"
    own = "export interface Greeter {}\nexport interface Loud extends Greeter {}\n"
    decoy = {"alib/main.ts": "export interface Greeter {}\n"}
    _materialise(root, {"util.py": held, "util/x.ts": own, **decoy})
    store = _index(root)

    bases = {
        (str(label), str(parent))
        for (_, child, rel, label, parent, _site) in store.keyed_edges
        if rel == R.INHERITS and str(child).endswith(".Loud")
    }
    # Python's class has the same qualified name, so the label tells them apart.
    assert bases == {(str(cs.NodeLabel.INTERFACE), f"{PROJECT}.util.x.Greeter")}


# (the importing subclass's language, its file, its text). Each names a file
# the project holds only as `lib/gone/greeter`, in C++.
IMPORTED = {
    "python": (
        L.PYTHON,
        "app/loud.py",
        "from gone.greeter import Greeter\n\n\nclass Loud(Greeter):\n    pass\n",
    ),
    "typescript": (
        L.TS,
        "loud.ts",
        "import { Greeter } from './gone/greeter';\nclass Loud extends Greeter {}\n",
    ),
}


@pytest.mark.parametrize("name", IMPORTED)
def test_an_imported_base_reaches_no_type_of_an_unrelated_language(
    temp_repo: Path, name: str
) -> None:
    language, path, text = IMPORTED[name]
    _need(language, L.CPP)
    root = temp_repo / PROJECT
    _materialise(root, {"lib/gone/greeter.h": CPP_TYPE, path: text})

    assert _base_files(_index(root)) == set()
