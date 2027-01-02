"""The methods of classes in functions' bodies, and of classes in classes.

`CGR_CAPTURE_LOCAL_DEFINITIONS=false` leaves out the first and nothing else
(docs/architecture/graph-schema.md): the walks from a method outwards told a
class by the node object, which py-tree-sitter makes anew for each `parent`, so
they never stopped at it and gave an inner class's methods to the outer one too.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage

# Each holds `Outer` with a method `own`, `Outer.Inner` with `kept`, and `Local`
# with `dropped` in a function's body.
_SOURCES: dict[cs.SupportedLanguage, tuple[str, str]] = {
    L.PYTHON: (
        "a.py",
        "class Outer:\n    class Inner:\n        def kept(self): pass\n"
        "    def own(self):\n        class Local:\n            def dropped(self): pass\n"
        "def f():\n    class Local:\n        def dropped(self): pass\n",
    ),
    L.JS: (
        "a.js",
        "class Outer {\n  own() {\n    class Local { dropped() {} }\n"
        "    return new (class { dropped() {} })();\n  }\n"
        "  static Inner = class { kept() {} };\n}\n"
        "const f = () => { class Local { dropped() {} } };\n",
    ),
    L.TS: (
        "a.ts",
        "class Outer {\n  own(): void { class Local { dropped(): void {} } }\n"
        "  static Inner = class { kept(): void {} };\n}\n"
        "export function f(): void { class Local { dropped(): void {} } }\n",
    ),
    L.JAVA: (
        "A.java",
        "class Outer {\n  class Inner { void kept() {} }\n"
        "  void own() { class Local { void dropped() {} } }\n}\n",
    ),
    L.CPP: (
        "a.cpp",
        "struct Outer {\n  struct Inner { void kept() {} };\n"
        "  void own() { struct Local { void dropped() {} }; }\n};\n",
    ),
    L.SCALA: (
        "a.scala",
        "class Outer {\n  class Inner { def kept(): Int = 1 }\n"
        "  def own(): Int = { class Local { def dropped(): Int = 2 }; 1 }\n}\n",
    ),
}


def _indexed(
    tmp_path: Path, files: dict[str, str], engine: str = "python"
) -> _StatefulIngestor:
    repo = tmp_path / "repo"
    repo.mkdir()
    for name, text in files.items():
        (repo / name).write_text(text)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name="p",
        skip_embeddings=True,
        state_dir=tmp_path / "state",
        index_engine=parse_index_engine(engine),
    ).run(force=True)
    return store


def _methods(store: _StatefulIngestor) -> list[str]:
    """The methods by name, each as its class and itself."""
    return sorted(
        ".".join(str(name).partition("(")[0].split(".")[-2:])
        for label, name in store.nodes
        if label == cs.NodeLabel.METHOD
    )


_RUNS = [(language, "python") for language in _SOURCES] + [
    (language, "rust") for language in (L.JS, L.TS)
]


@pytest.mark.parametrize(("language", "engine"), _RUNS)
def test_turned_off_only_the_methods_of_local_classes_are_left_out(
    language: cs.SupportedLanguage,
    engine: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if language not in load_parsers()[0]:
        pytest.skip(f"no {language} grammar")
    monkeypatch.setattr(settings, "CAPTURE_FUNCTION_LOCAL_DEFINITIONS", False)
    path, source = _SOURCES[language]

    store = _indexed(tmp_path, {path: source}, engine)

    assert _methods(store) == ["Inner.kept", "Outer.own"]


@pytest.mark.parametrize(("language", "engine"), _RUNS)
def test_turned_on_they_are_captured(
    language: cs.SupportedLanguage, engine: str, tmp_path: Path
) -> None:
    if language not in load_parsers()[0]:
        pytest.skip(f"no {language} grammar")
    path, source = _SOURCES[language]

    methods = _methods(_indexed(tmp_path, {path: source}, engine))

    assert {"Inner.kept", "Outer.own", "Local.dropped"} <= set(methods)
    assert "Outer.kept" not in methods


def test_a_class_in_an_anonymous_one_overrides_nothing_of_its_base(
    tmp_path: Path,
) -> None:
    if L.JAVA not in load_parsers()[0]:
        pytest.skip("no Java grammar")
    files = {
        "Base.java": "class Base { void run() {} void stop() {} }\n",
        "Outer.java": (
            "class Outer {\n  Base make() {\n    return new Base() {\n"
            "      void stop() {}\n      class Helper { void run() {} }\n"
            "    };\n  }\n}\n"
        ),
    }

    store = _indexed(tmp_path, files)

    overridden = [
        str(target)
        for _, _, kind, _, target, _ in store.keyed_edges
        if kind == cs.RelationshipType.OVERRIDES
    ]
    assert overridden == ["p.Base.Base.stop()"]
