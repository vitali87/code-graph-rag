"""C# `Foo` and `Foo<T>` are two types, `Foo` and ``Foo`1`` (issue #2579).

A non-generic type and a generic one sharing a simple name used to register
under one name plus a line-numbered duplicate (`PB` and `PB@8`), and nothing
that constructs, calls, extends or names one of them looked at the written
generic arity: a fresh index fanned every `new PB(...)` and `new
PB<int>(...)` out to both, an incremental one bound them all to the
non-generic type, and base lists and parameter types took whichever the name
search found first. The generic twin now carries its CLR arity in its
qualified name, and every reference binds the declaration its written arity
names, the same way from a clean index and from an incremental one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import pytest
from tree_sitter import Parser

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import LanguageQueries
from evals.cgr_graph import _StatefulIngestor

PLAIN_SOURCE = (
    "public partial class PB\n{\n"
    "    internal PB(System.Func<System.Exception, System.Exception?> p) { }\n"
    "    public static PB Make() => null;\n}\n"
)


GENERIC_SOURCE = (
    "public partial class PB<TResult>\n{\n"
    "    internal PB(System.Func<TResult, bool> p) { }\n"
    "    public static PB<TResult> Make() => null;\n}\n"
)


USE_SOURCE = (
    "namespace Acme;\n"
    "public static class Explicit\n{\n"
    "    public static object NonGeneric() => new PB(e => e);\n"
    "    public static object GenericInt() => new PB<int>(x => x > 0);\n"
    "    public static PB<string> TargetTyped() => new(s => s.Length > 0);\n"
    "    public static object StaticPlain() => PB.Make();\n"
    "    public static object StaticGeneric() => PB<int>.Make();\n"
    "    public static void TakesPlain(PB p) { }\n"
    "    public static void TakesGeneric(PB<int> p) { }\n}\n"
    "public class FromPlain : PB { }\n"
    "public class FromGeneric : PB<int> { }\n"
)


NAMESPACE = "namespace Acme;\n"


USE_PATH = "src/Acme/Explicit.cs"


LAYOUTS = {
    "one_file": (
        {"src/Acme/Policy.cs": NAMESPACE + PLAIN_SOURCE + "\n" + GENERIC_SOURCE},
        "proj.src.Acme.Policy.PB",
        "proj.src.Acme.Policy.PB`1",
    ),
    # Polly's own layout: the generic twin in `<Name>.TResult.cs`.
    "two_files": (
        {
            "src/Acme/PB.cs": NAMESPACE + PLAIN_SOURCE,
            "src/Acme/PB.TResult.cs": NAMESPACE + GENERIC_SOURCE,
        },
        "proj.src.Acme.PB.PB",
        "proj.src.Acme.PB.TResult.PB",
    ),
}


PAIR_RELS = (
    cs.RelationshipType.INSTANTIATES,
    cs.RelationshipType.CALLS,
    cs.RelationshipType.INHERITS,
    cs.RelationshipType.ACCEPTS,
    cs.RelationshipType.RETURNS,
)


def _parsers() -> tuple[
    Mapping[cs.SupportedLanguage, Parser],
    Mapping[cs.SupportedLanguage, LanguageQueries],
]:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.CSHARP not in parsers:
        pytest.skip("c_sharp parser not available")
    return parsers, queries


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _run(store: _StatefulIngestor, root: Path, force: bool) -> None:
    parsers, queries = _parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    ).run(force=force)


def _index(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    _write(root, files)
    store = _StatefulIngestor()
    _run(store, root, force=True)
    return store


def _targets(
    store: _StatefulIngestor, rel: cs.RelationshipType, member: str
) -> set[str]:
    # A C# method qn carries its parameter signature; match on the name.
    return {
        str(target)
        for _sl, source, kind, _tl, target in store.edges
        if kind == rel.value
        and str(source).split(cs.CHAR_PAREN_OPEN, 1)[0].endswith(f".{member}")
    }


def _resolutions(
    store: _StatefulIngestor, rel: cs.RelationshipType, member: str
) -> set[object]:
    return {
        store.props_for(edge).get(cs.KEY_RESOLUTION)
        for edge in store.edges
        if edge[2] == rel.value
        and str(edge[1]).split(cs.CHAR_PAREN_OPEN, 1)[0].endswith(f".{member}")
    }


def _class_nodes(store: _StatefulIngestor) -> dict[str, dict]:
    return {
        str(uid): props
        for (label, uid), props in store.nodes.items()
        if label == cs.NodeLabel.CLASS.value
    }


USE_SOURCES = (".Explicit.", ".FromPlain", ".FromGeneric")


def _pair_edges(store: _StatefulIngestor) -> set[tuple[object, ...]]:
    # Every edge leaving the using file, with its resolution, so a clean
    # index and an incremental one can be compared whole.
    rels = {rel.value for rel in PAIR_RELS}
    return {
        (*edge, store.props_for(edge).get(cs.KEY_RESOLUTION))
        for edge in store.edges
        if edge[2] in rels and any(part in str(edge[1]) for part in USE_SOURCES)
    }


@pytest.fixture(params=sorted(LAYOUTS))
def layout(request: pytest.FixtureRequest) -> tuple[dict[str, str], str, str]:
    return LAYOUTS[request.param]


@pytest.fixture
def indexed(
    tmp_path: Path, layout: tuple[dict[str, str], str, str]
) -> tuple[_StatefulIngestor, str, str]:
    files, plain, generic = layout
    store = _index(tmp_path / "proj", {**files, USE_PATH: USE_SOURCE})
    return store, plain, generic


class TestTheGenericTwinIsItsOwnType:
    def test_the_generic_twin_carries_its_clr_arity_in_its_name(
        self, tmp_path: Path
    ) -> None:
        files, plain, generic = LAYOUTS["one_file"]
        store = _index(tmp_path / "proj", files)
        classes = _class_nodes(store)
        assert set(classes) == {plain, generic}, sorted(classes)
        # The simple name stays the written one; only the qn tells them apart.
        assert classes[plain][cs.KEY_NAME] == "PB"
        assert classes[generic][cs.KEY_NAME] == "PB"

    def test_each_arity_of_a_family_is_named_for_its_own_arity(
        self, tmp_path: Path
    ) -> None:
        store = _index(
            tmp_path / "proj",
            {
                "src/Acme/Tuple.cs": NAMESPACE
                + "public class Tup<T1> { }\n"
                + "public class Tup<T1, T2> { }\n"
            },
        )
        base = "proj.src.Acme.Tuple"
        assert set(_class_nodes(store)) == {f"{base}.Tup`1", f"{base}.Tup`2"}


class TestEachReferenceBindsItsWrittenArity:
    def test_each_construction_instantiates_its_own_type(
        self, indexed: tuple[_StatefulIngestor, str, str]
    ) -> None:
        store, plain, generic = indexed
        rel = cs.RelationshipType.INSTANTIATES
        assert _targets(store, rel, "Explicit.NonGeneric") == {plain}
        assert _targets(store, rel, "Explicit.GenericInt") == {generic}
        assert _targets(store, rel, "Explicit.TargetTyped") == {generic}
        for member in ("NonGeneric", "GenericInt", "TargetTyped"):
            assert cs.EdgeResolution.OVERLOAD not in _resolutions(
                store, rel, f"Explicit.{member}"
            ), member

    def test_a_base_list_binds_the_written_arity(
        self, indexed: tuple[_StatefulIngestor, str, str]
    ) -> None:
        store, plain, generic = indexed
        rel = cs.RelationshipType.INHERITS
        assert _targets(store, rel, "FromPlain") == {plain}
        assert _targets(store, rel, "FromGeneric") == {generic}

    def test_parameter_and_return_types_bind_the_written_arity(
        self, indexed: tuple[_StatefulIngestor, str, str]
    ) -> None:
        store, plain, generic = indexed
        accepts = cs.RelationshipType.ACCEPTS
        assert _targets(store, accepts, "Explicit.TakesPlain") == {plain}
        assert _targets(store, accepts, "Explicit.TakesGeneric") == {generic}
        returns = cs.RelationshipType.RETURNS
        assert _targets(store, returns, "Explicit.TargetTyped") == {generic}


def test_an_incremental_run_binds_like_a_clean_index(
    tmp_path: Path, layout: tuple[dict[str, str], str, str]
) -> None:
    # The pair is indexed first; the using file arrives in an incremental
    # run, which knows the pair only from what the graph stores.
    files, plain, generic = layout
    root = tmp_path / "proj"
    store = _index(root, files)
    use = root / USE_PATH
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    use.write_text(USE_SOURCE, encoding="utf-8")
    os.utime(use, (cache_mtime + 1, cache_mtime + 1))
    _run(store, root, force=False)

    clean = _StatefulIngestor()
    _run(clean, root, force=True)
    assert _pair_edges(store) == _pair_edges(clean)
    rel = cs.RelationshipType.INSTANTIATES
    assert _targets(store, rel, "Explicit.GenericInt") == {generic}
    assert _targets(store, rel, "Explicit.NonGeneric") == {plain}


def test_a_target_typed_new_argument_binds_the_parameter_type(tmp_path: Path) -> None:
    # C# types `new(...)` in an argument from the parameter the resolved
    # callee declares there.
    store = _index(
        tmp_path / "proj",
        {
            "src/Acme/Builder.cs": NAMESPACE
            + "public sealed class Builder { internal Builder(int seed) { } }\n"
            + "public static class Factory\n{\n"
            + "    public static int Arg() => Use(new(4));\n"
            + "    private static int Use(Builder b) => 0;\n}\n"
        },
    )
    builder = "proj.src.Acme.Builder.Builder"
    assert _targets(store, cs.RelationshipType.INSTANTIATES, "Factory.Arg") == {builder}
    assert f"{builder}.Builder(int)" in _targets(
        store, cs.RelationshipType.CALLS, "Factory.Arg"
    )


class TestWhatStaysAsItWas:
    def test_a_lone_generic_type_keeps_its_bare_name_and_binds_exactly(
        self, tmp_path: Path
    ) -> None:
        store = _index(
            tmp_path / "proj",
            {
                "src/Acme/Box.cs": NAMESPACE
                + "public class Box<T> { public Box() { } public static Box<T> Make() => null; }\n",
                "src/Acme/Use.cs": NAMESPACE
                + "public class Use\n{\n"
                + "    public object Build() => new Box<int>();\n"
                + "    public object Static() => Box<int>.Make();\n"
                + "    public void Takes(Box<int> b) { }\n}\n"
                + "public class Sub : Box<int> { }\n",
            },
        )
        box = "proj.src.Acme.Box.Box"
        assert set(_class_nodes(store)) >= {box}
        assert not any("`" in qn for qn in _class_nodes(store))
        rel = cs.RelationshipType.INSTANTIATES
        assert _targets(store, rel, "Use.Build") == {box}
        assert _resolutions(store, rel, "Use.Build") == {cs.EdgeResolution.EXACT}
        assert _targets(store, cs.RelationshipType.CALLS, "Use.Static") == {
            f"{box}.Make"
        }
        assert _targets(store, cs.RelationshipType.ACCEPTS, "Use.Takes") == {box}
        assert _targets(store, cs.RelationshipType.INHERITS, "Sub") == {box}
