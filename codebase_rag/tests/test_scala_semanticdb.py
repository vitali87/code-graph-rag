"""Compiler positions, fallback boundaries and Scala 3 scopes (#1186)."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends import FRONTENDS, LanguageFrontend
from codebase_rag.parsers.handlers import get_handler
from codebase_rag.parsers.handlers.scala import ScalaHandler
from codebase_rag.parsers.scala_frontend.frontend import analyze, scala_fingerprint
from codebase_rag.tests.conftest import get_nodes, get_relationships, run_updater
from codebase_rag.tests.test_incremental_deleted_dependents import _snapshot
from codec import semanticdb_pb2 as pb
from evals.cgr_graph import _StatefulIngestor

_SCALA = cs.SupportedLanguage.SCALA
_ROOT = Path("classes/META-INF/semanticdb")
_API = "api/Flow.scala"
_MAIN = "src/Main.scala"
_EXTRA = "src/Extras.scala"
_FLOW = "proj.api.Flow"
_CALLER = "proj.src.Main.Main"
_INT = "lib/Pick.choose()."
_STRING = "lib/Pick.choose(+1)."
_BOX = "lib/Box#"


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(text.encode())


def _graph(root: Path) -> MagicMock:
    sink = MagicMock()
    run_updater(root, sink, skip_if_missing="scala")
    return sink


def _targets(graph: MagicMock, caller: str) -> set[str]:
    return {
        call.args[2][2]
        for call in get_relationships(graph, "CALLS")
        if call.args[0][2] == f"{_CALLER}.{caller}"
    }


@pytest.mark.parametrize("locals_enabled", [True, False])
def test_given_definitions_own_their_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locals_enabled: bool
) -> None:
    monkeypatch.setattr(settings, "SCALA_SEMANTICDB_ROOT", None)
    monkeypatch.setattr(settings, "CAPTURE_FUNCTION_LOCAL_DEFINITIONS", locals_enabled)
    root = tmp_path / "proj"
    _write(
        root,
        {
            "api/Api.scala": """package api
trait Kind { def id(): Int }
case class Card(code: Int) extends Kind { def id(): Int = code }
object Card { def make(): Card = Card(1) }
object Helpers {
  given intOrdering: Ordering[Int] = Ordering.Int
  given showCard: Ordering[Card] with {
    def compare(a: Card, b: Card): Int = a.id() - b.id()
  }
  given Ordering[Long] with { def compare(a: Long, b: Long): Int = 0 }
  extension (card: Card) def extra(): Int = card.id()
}
""",
            "app/Run.scala": """package app
import api.{Card as Item}
import api.Helpers.given
import api.Helpers.*
object Run {
  def outer(): Int = {
    def nested(): Int = Item.make().id()
    nested()
  }
}
""",
        },
    )
    graph = _graph(root)
    givens = {
        n.args[1]["qualified_name"]
        for n in get_nodes(graph, "Class")
        if n.args[1].get("kind") == "given"
    }
    prefix = "proj.api.Api.Helpers"
    assert givens == {
        f"{prefix}.intOrdering",
        f"{prefix}.showCard",
        f"{prefix}.anonymous_9_2",
    }
    methods = {n.args[1]["qualified_name"] for n in get_nodes(graph, "Method")}
    assert {name for name in methods if ".compare" in name} == {
        f"{prefix}.showCard.compare",
        f"{prefix}.anonymous_9_2.compare",
    }
    assert f"{prefix}.extra" in methods
    calls = {(c.args[0][2], c.args[2][2]) for c in get_relationships(graph, "CALLS")}
    assert (f"{prefix}.showCard.compare", "proj.api.Api.Card.id") in calls
    if locals_enabled:
        assert ("proj.app.Run.Run.nested", "proj.api.Api.Card$.make") in calls
    assert any(
        c.args[2][2] == "proj.api.Api.Kind"
        for c in get_relationships(graph, "INHERITS")
    )
    assert len(get_relationships(graph, "IMPORTS")) == 3


def test_scala_handler_distinguishes_members_and_local_defs() -> None:
    handler = get_handler(_SCALA)
    assert isinstance(handler, ScalaHandler)
    parser = load_parsers()[0].get(_SCALA)
    if parser is None:
        pytest.skip("Scala parser unavailable")
    root = parser.parse(
        b"object Scope { extension(n: Int) def run(): Int = { def local() = n; local() } }"
    ).root_node
    stack = [root]
    methods = {}
    while stack:
        node = stack.pop()
        if node.type == cs.TS_SCALA_FUNCTION_DEFINITION:
            methods[handler.extract_function_name(node)] = handler.is_class_method(node)
        stack.extend(node.named_children)
    assert methods == {"run": True, "local": False}


_SOURCES = {
    _API: """package lib
trait Named { def name(): String }
trait Counted { def count(): Int }
final class Box[A](val value: A) {
  def map[B](f: A => B): Box[B] = new Box(f(value))
  def flatMap[B](f: A => Box[B]): Box[B] = f(value)
}
object Box {
  def apply[A](value: A): Box[A] = new Box(value)
}
case class Card(id: Int) extends Named with Counted {
  def name(): String = "card"
  def count(): Int = id
}
object Pick {
  def choose(n: Int): Int = n
  def choose(s: String): Int = s.length
}
object Syntax {
  import scala.language.implicitConversions
  final class Rich(val n: Int) {
    def plusOne(): Int = n + 1
  }
  implicit def enrich(n: Int): Rich = new Rich(n)
}
""",
    _MAIN: """package sample
import lib.{Box => Wrap, Pick, Card}
import lib.Syntax._
object Main {
  def viaInt(): Int = Pick.choose(1)
  def viaText(): Int = { val tag = "🪶"; Pick.choose(tag) }
  def viaConversion(i: Int): Int = i.plusOne()
  def viaFor(a: Wrap[Int], b: Wrap[Int]): Wrap[Int] =
    for { i <- a; j <- b } yield i + j
  def viaSelection(): String = Wrap(Card(8)).value.name()
  def viaExternal(): Int = List(1,2).map(_ + 1).sum
  def viaExplicit(a: Wrap[Int]): Wrap[Int] = a.map(_ + 1)
}
""",
    _EXTRA: """package sample
import lib.Box
object More {
  extension (box: Box[Int]) def doubled(): Int = box.value * 2
}
object Use {
  import More.*
  def viaExtension(item: Box[Int]): Int = item.doubled()
}
""",
}


def _doc(name: str) -> pb.TextDocument:
    return pb.TextDocument(uri=name, schema=4, language=1, text=_SOURCES[name])


def _span(doc: pb.TextDocument, row: int, token: str) -> pb.Range:
    text = doc.text.splitlines()[row - 1]
    index = text.index(token)
    col = len(text[:index].encode("utf-16-le")) // 2
    return pb.Range(
        start_line=row - 1,
        start_character=col,
        end_line=row - 1,
        end_character=col + len(token),
    )


def _definition(doc: pb.TextDocument, row: int, text: str, symbol: str) -> None:
    doc.occurrences.add(
        symbol=symbol, range=_span(doc, row, text), role=pb.SymbolOccurrence.DEFINITION
    )


def _reference(doc: pb.TextDocument, row: int, text: str, symbol: str) -> None:
    doc.occurrences.add(
        symbol=symbol, range=_span(doc, row, text), role=pb.SymbolOccurrence.REFERENCE
    )


def _save(root: Path, file: str, *docs: pb.TextDocument) -> Path:
    output = root / _ROOT / file
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(pb.TextDocuments(documents=docs).SerializeToString())
    return output


def _fixture(root: Path) -> tuple[pb.TextDocument, pb.TextDocument, pb.TextDocument]:
    _write(root, _SOURCES)
    api, main, extensions = _doc(_API), _doc(_MAIN), _doc(_EXTRA)
    for row, name, symbol in [
        (2, "Named", "lib/Named#"),
        (3, "Counted", "lib/Counted#"),
        (4, "Box", _BOX),
        (5, "map", "lib/Box#map()."),
        (6, "flatMap", "lib/Box#flatMap()."),
        (12, "name", "lib/Card#name()."),
        (16, "choose", _INT),
        (17, "choose", _STRING),
        (22, "plusOne", "lib/Syntax.Rich#plusOne()."),
        (24, "enrich", "lib/Syntax.enrich()."),
    ]:
        _definition(api, row, name, symbol)
    _reference(api, 11, "Named", "lib/Named#")
    _reference(api, 11, "Counted", "lib/Counted#")
    for row, name, symbol in [
        (5, "choose", _INT),
        (6, "choose", _STRING),
        (7, "plusOne", "lib/Syntax.Rich#plusOne()."),
        (10, "name", "lib/Card#name()."),
        (11, "map", "scala/collection/immutable/List#map()."),
        (12, "map", "lib/Box#map()."),
    ]:
        _reference(main, row, name, symbol)
    _reference(main, 12, "a.map", "sample/Main.viaExplicit().(a)")
    main.occurrences[-1].range.end_character = 46
    param = main.symbols.add(symbol="sample/Main.viaExplicit().(a)")
    param.signature.value_signature.tpe.type_ref.symbol = _BOX
    convert = main.synthetics.add(range=_span(main, 7, "i.plusOne"))
    convert.tree.apply_tree.function.id_tree.symbol = "lib/Syntax.enrich()."
    comprehension = main.synthetics.add(
        range=_span(main, 9, "for { i <- a; j <- b } yield i + j")
    )
    applied = comprehension.tree.apply_tree
    applied.function.type_apply_tree.function.select_tree.id.symbol = (
        "lib/Box#flatMap()."
    )
    applied.arguments.add().function_tree.body.apply_tree.function.select_tree.id.symbol = "lib/Box#map()."
    applied.arguments.add().id_tree.symbol = _INT
    _definition(extensions, 4, "doubled", "sample/More.doubled().")
    _reference(extensions, 8, "doubled", "sample/More.doubled().")
    extensions.md5 = (
        hashlib.md5(extensions.text.encode(), usedforsecurity=False).hexdigest().upper()
    )
    extensions.ClearField("text")
    _save(root, "api/Flow.scala.semanticdb", api)
    _save(root, "src/All.semanticdb", main, extensions)
    return api, main, extensions


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "SCALA_SEMANTICDB_ROOT", _ROOT)
    root = tmp_path / "proj"
    if _SCALA not in load_parsers()[0]:
        pytest.skip("Scala parser unavailable")
    return root


def test_semanticdb_projects_declarations_types_and_synthetics(repo: Path) -> None:
    _fixture(repo)
    frontend = FRONTENDS[_SCALA]
    assert isinstance(frontend, LanguageFrontend)
    assert frontend.available()
    assert frontend.applies(repo)
    facts = frontend.run(repo, [])
    assert facts.checked_files == frozenset(_SOURCES)
    calls = facts.resolved_call_sites
    assert calls[_MAIN, 5, 27, "choose"].target_line == 16
    assert calls[_MAIN, 6, 48, "choose"].target_line == 17
    assert calls[_EXTRA, 8, 47, "doubled"].target_col == 28
    assert facts.external_sites == {(_MAIN, 11, 37, "map")}
    assert facts.base_kinds[_API, 11] == {"Named": "trait", "Counted": "trait"}
    assert facts.base_targets[_API, 11, 33][0].target_line == 2
    assert facts.expression_types[_MAIN, 12, 45].name == "Box"
    assert {(q.caller_line, q.target_line) for q in facts.query_calls} == {
        (7, 24),
        (8, 5),
        (8, 6),
    }


def _assert_targets(graph: MagicMock) -> None:
    assert _targets(graph, "viaInt") == {f"{_FLOW}.Pick.choose"}
    assert _targets(graph, "viaText") == {f"{_FLOW}.Pick.choose@17"}
    assert _targets(graph, "viaConversion") == {
        f"{_FLOW}.Syntax.Rich.plusOne",
        f"{_FLOW}.Syntax.enrich",
    }
    assert _targets(graph, "viaExplicit") == {f"{_FLOW}.Box.map"}
    assert not _targets(graph, "viaExternal")
    assert f"{_FLOW}.Card.name" in _targets(graph, "viaSelection")


def test_exact_edges_do_not_expand_the_first_overload(repo: Path) -> None:
    _fixture(repo)
    graph = _graph(repo)
    _assert_targets(graph)
    assert _targets(graph, "viaFor") == {f"{_FLOW}.Box.flatMap", f"{_FLOW}.Box.map"}
    calls = get_relationships(graph, "CALLS")
    assert any(
        c.args[0][2] == "proj.src.Extras.Use.viaExtension"
        and c.args[2][2] == "proj.src.Extras.More.doubled"
        for c in calls
    )
    assert {
        (c.args[3]["line"], c.args[3]["col"], c.args[3]["resolution"])
        for c in calls
        if c.args[0][2].endswith(".viaFor")
    } == {(9, 4, "exact")}


def _updater(store: _StatefulIngestor, target: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=target,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )


@pytest.mark.parametrize("scoped", [False, True], ids=["sync", "reingest"])
def test_a_reused_updater_forgets_the_compiler_once_it_is_switched_off(
    repo: Path, monkeypatch: pytest.MonkeyPatch, scoped: bool
) -> None:
    # PR #4239 review: only a run that is on cleared the answers of the one
    # before it, so the edited call kept its old overload.
    _fixture(repo)
    store = _StatefulIngestor()
    updater = _updater(store, repo)
    updater.run(force=True)
    monkeypatch.setattr(settings, "SCALA_SEMANTICDB_ROOT", None)
    (repo / _MAIN).write_text(
        _SOURCES[_MAIN].replace("choose(1)", 'choose("a")'), encoding="utf-8"
    )
    if scoped:
        updater.reingest([_MAIN])
    else:
        updater.run(force=False)
    clean = _StatefulIngestor()
    _updater(clean, repo).run(force=True)
    caller = "proj.src.Main.Main.viaInt"
    assert (outgoing := {e[4] for e in _snapshot(clean)[1] if e[1] == caller})
    assert {e[4] for e in _snapshot(store)[1] if e[1] == caller} == outgoing


def test_a_single_file_run_keeps_calls_into_the_other_files(repo: Path) -> None:
    # PR #4239 review: reading the target's document alone made every
    # declaration of the other files look like another project's.
    _fixture(repo)
    (repo / ".git").mkdir()
    store = _StatefulIngestor()
    _updater(store, repo).run(force=True)
    before = _snapshot(store)
    # The document holds the source as it is on disk, "\n" on Windows too.
    with (repo / _MAIN).open("a", encoding="utf-8", newline="\n") as source:
        source.write("\n")
    main = _doc(_MAIN)
    main.CopyFrom(
        next(
            doc
            for doc in pb.TextDocuments.FromString(
                (repo / _ROOT / "src/All.semanticdb").read_bytes()
            ).documents
            if doc.uri == _MAIN
        )
    )
    main.text += "\n"
    _save(repo, "src/All.semanticdb", main)
    _updater(store, repo / _MAIN).run(force=False)
    after = _snapshot(store)
    assert after[1] - before[1] == frozenset()
    assert before[1] - after[1] == frozenset()
    assert after == before


def test_disabled_missing_stale_and_conflicting_documents(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not FRONTENDS[_SCALA].applies(repo)
    assert analyze(repo, []).is_empty()
    api, main, ext = _fixture(repo)
    main.text += "\n"
    ext.md5 = "not-current"
    _save(repo, "src/All.semanticdb", main, ext)
    assert analyze(repo, []).checked_files == {_API}
    assert len(_targets(_graph(repo), "viaInt")) == 2
    api.occurrences[0].symbol = "other/Named#"
    _save(repo, "conflict.semanticdb", api)
    assert analyze(repo, []).is_empty()
    monkeypatch.setattr(settings, "SCALA_SEMANTICDB_ROOT", None)
    _fixture(repo)
    assert not FRONTENDS[_SCALA].applies(repo)
    assert analyze(repo, []).is_empty()
    assert not list(scala_fingerprint(repo))


def test_selection_bad_offsets_and_corrupt_siblings(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, main, _ = _fixture(repo)
    main.occurrences[0].range.start_character = -1
    main.occurrences[1].range.end_line = 10000
    bad = _doc(_EXTRA)
    bad.uri = "../" + _EXTRA
    _save(repo, "src/All.semanticdb", bad, main)
    (repo / _ROOT / "broken.semanticdb").write_bytes(b"\x0a\x80")
    monkeypatch.setattr(settings, "SCALA_SEMANTICDB_ROOT", repo / _ROOT)
    before = list(scala_fingerprint(repo))
    assert analyze(repo, [repo / _MAIN]).checked_files == {_MAIN}
    facts = analyze(repo, [])
    assert facts.checked_files == {_API, _MAIN}
    assert not any(k[-1] == "choose" for k in facts.resolved_call_sites)
    assert len(facts.query_calls) == 3
    _save(repo, "new.semanticdb", _doc(_EXTRA))
    assert list(scala_fingerprint(repo)) != before
    assert analyze(repo, [Path(_API), Path(_MAIN)]).checked_files == {_API, _MAIN}


def test_partial_identifiers_and_symlinked_outputs_are_ignored(
    repo: Path, tmp_path: Path
) -> None:
    _, main, extra = _fixture(repo)
    main.occurrences[0].range.end_character -= 1
    _save(repo, "src/All.semanticdb", main, extra)
    api = repo / _ROOT / "api/Flow.scala.semanticdb"
    before = analyze(repo, [])
    assert (_MAIN, 5, 27, "choose") not in before.resolved_call_sites
    assert (_MAIN, 6, 48, "choose") in before.resolved_call_sites
    outside = tmp_path / "outside.semanticdb"
    api.rename(outside)
    try:
        api.symlink_to(outside)
    except OSError:
        pytest.skip("Cannot create symlinks on this host")
    assert _API not in analyze(repo, []).checked_files


def test_stale_target_does_not_turn_a_local_call_into_external_proof(
    repo: Path,
) -> None:
    _fixture(repo)
    (repo / _API).write_text("\n" + _SOURCES[_API], encoding="utf-8")
    facts = analyze(repo, [])
    assert (_MAIN, 5, 27, "choose") not in facts.external_sites
    assert (_MAIN, 11, 37, "map") in facts.external_sites
    assert len(_targets(_graph(repo), "viaInt")) == 2


def test_for_inference_needs_a_unique_declared_method_and_no_synthetic(
    repo: Path,
) -> None:
    api, main, extra = _fixture(repo)
    scope = api.symbols.add(symbol=_BOX).signature.class_signature.declarations
    for name in ("flatMap", "map"):
        symbol = f"{_BOX}{name}()."
        scope.symlinks.append(symbol)
        api.symbols.add(
            symbol=symbol, kind=pb.SymbolInformation.METHOD, display_name=name
        )
    for name in ("a", "b"):
        param = main.symbols.add(symbol=f"sample/Main.viaFor().({name})")
        param.signature.value_signature.tpe.type_ref.symbol = _BOX
        _reference(main, 9, name, param.symbol)
    _save(repo, "api/Flow.scala.semanticdb", api)
    _save(repo, "src/All.semanticdb", main, extra)
    facts = analyze(repo, [])
    assert len(facts.query_calls) == 3
    assert all(q.resolution == cs.EdgeResolution.EXACT for q in facts.query_calls)
    main.ClearField("synthetics")
    _save(repo, "src/All.semanticdb", main, extra)
    facts = analyze(repo, [])
    assert {q.target_line for q in facts.query_calls} == {5, 6}
    assert all(q.resolution == cs.EdgeResolution.HEURISTIC for q in facts.query_calls)
    scope.symlinks.append("lib/Box#map(+1).")
    api.symbols.add(
        symbol="lib/Box#map(+1).", kind=pb.SymbolInformation.METHOD, display_name="map"
    )
    _save(repo, "api/Flow.scala.semanticdb", api)
    assert [q.target_line for q in analyze(repo, []).query_calls] == [6]


@pytest.mark.parametrize("version", ["2.13.16", "3.3.6"])
def test_real_compiler_output(repo: Path, version: str) -> None:
    tool = os.getenv("CGR_TEST_SCALA_CLI")
    if not tool:
        pytest.skip("Set CGR_TEST_SCALA_CLI to run the SemanticDB integration")
    files = dict(_SOURCES)
    scala2 = version.startswith("2.")
    if scala2:
        del files[_EXTRA]
    _write(repo, files)
    output = repo / "classes"
    output.mkdir()
    subprocess.run(
        [
            tool,
            "compile",
            ".",
            "--server=false",
            "--jvm",
            "system",
            "-S",
            version,
            "--semanticdb",
            "--semanticdb-source-root",
            str(repo),
            "--semanticdb-target-root",
            str(output),
            "-d",
            str(output),
            *(["-P:semanticdb:synthetics:on"] if scala2 else []),
        ],
        cwd=repo,
        check=True,
        timeout=300,
    )
    graph = _graph(repo)
    _assert_targets(graph)
    assert _targets(graph, "viaFor") == {f"{_FLOW}.Box.flatMap", f"{_FLOW}.Box.map"}
    expected = "exact" if scala2 else "heuristic"
    assert {
        c.args[3]["resolution"]
        for c in get_relationships(graph, "CALLS")
        if c.args[0][2].endswith(".viaFor")
    } == {expected}
    if not scala2:
        assert any(
            c.args[0][2] == "proj.src.Extras.Use.viaExtension"
            and c.args[2][2] == "proj.src.Extras.More.doubled"
            for c in get_relationships(graph, "CALLS")
        )
