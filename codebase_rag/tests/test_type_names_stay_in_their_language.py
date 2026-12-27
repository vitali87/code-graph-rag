"""A written type name reaches no type its language cannot name (issue #4316).

A receiver's or a construction's type is found by its simple name when nothing
closer declares it. That search answered any registered type, so a C# `new
Greeter()` built the C++ class of that name, and `g.greet()` called into it.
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
        {"app/main.dart": DART_CALLER, "zlib/greeter.dart": DART_TYPE},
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
