# A Dart getter access is an attribute read, not an invocation: no CALLS
# edge can ever land on one, so dead-code flagged every read-only getter
# (roughly 15 of the wonderous app's ~20 residual candidates: _enableVideo,
# _artifactRoute, startYr/endYr and kin). Mirror the C# property-read
# design: mark getter_signature methods is_property and emit REFERENCES
# edges for bare and receiver-position reads (issue #869).


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

REFERENCES = cs.RelationshipType.REFERENCES.value


def _run(tmp_path: Path, files: dict[str, str]) -> MagicMock:
    parsers, queries = load_parsers()
    if "dart" not in parsers:
        pytest.skip("dart parser not available")
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock, repo_path=tmp_path, parsers=parsers, queries=queries
    ).run()
    return mock


def _rels(mock: MagicMock) -> set[tuple[str, str, str]]:
    return {
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
    }


def _has(
    rels: set[tuple[str, str, str]], caller_suffix: str, rel: str, callee_suffix: str
) -> bool:
    return any(
        a.endswith(caller_suffix) and r == rel and b.endswith(callee_suffix)
        for a, r, b in rels
    )


def test_getter_is_marked_is_property(tmp_path: Path) -> None:
    mock = _run(
        tmp_path,
        {"m.dart": "class Money {\n  bool get enabled => true;\n}\n"},
    )
    props: dict[str, dict] = {}
    for c in mock.ensure_node_batch.call_args_list:
        if c.args[0] == cs.NodeLabel.METHOD:
            props.setdefault(c.args[1][cs.KEY_QUALIFIED_NAME], {}).update(c.args[1])
    enabled = next(v for k, v in props.items() if k.endswith("Money.enabled"))
    assert enabled.get(cs.KEY_IS_PROPERTY) is True, enabled


def test_bare_getter_read_is_referenced(tmp_path: Path) -> None:
    files = {
        "app.dart": (
            "class Player {\n"
            "  bool get enableVideo => true;\n"
            "  bool get unusedFlag => false;\n"
            "  void start() {\n"
            "    if (enableVideo) {\n"
            "      run();\n"
            "    }\n"
            "  }\n"
            "  void run() {}\n"
            "}\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    assert _has(rels, ".Player.start", REFERENCES, ".Player.enableVideo"), rels
    assert not _has(rels, ".Player.start", REFERENCES, ".Player.unusedFlag")


def test_receiver_getter_read_is_referenced(tmp_path: Path) -> None:
    files = {
        "app.dart": (
            "class Marker {\n"
            "  int get startYr => 1900;\n"
            "}\n"
            "\n"
            "class Timeline {\n"
            "  void draw(Marker marker) {\n"
            "    print(marker.startYr);\n"
            "  }\n"
            "}\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    assert _has(rels, ".Timeline.draw", REFERENCES, ".Marker.startYr"), rels


def test_local_shadow_suppresses_bare_read(tmp_path: Path) -> None:
    # A local (or parameter) named like the getter hides it for bare reads;
    # emitting an edge here would fabricate liveness for a dead getter.
    files = {
        "app.dart": (
            "class Cart {\n"
            "  int get total => 3;\n"
            "  void tally(int total) {\n"
            "    print(total);\n"
            "  }\n"
            "}\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    assert not _has(rels, ".Cart.tally", REFERENCES, ".Cart.total"), rels


def test_cascade_getter_read_is_referenced(tmp_path: Path) -> None:
    # `marker..startYr` reads through a cascade_section, not the ordinary
    # selector chain; a cascade holding an argument_part is an invocation
    # the call pass owns, and a cascade WRITE (`..endYr = 5`) targets the
    # setter, so neither may fabricate a getter read.
    files = {
        "app.dart": (
            "class Marker {\n"
            "  int get startYr => 1900;\n"
            "  int get endYr => 2000;\n"
            "  void refresh() {}\n"
            "}\n"
            "\n"
            "class Board {\n"
            "  void ping(Marker marker) {\n"
            "    marker..startYr;\n"
            "    marker..refresh();\n"
            "  }\n"
            "}\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    assert _has(rels, ".Board.ping", REFERENCES, ".Marker.startYr"), rels
    assert not _has(rels, ".Board.ping", REFERENCES, ".Marker.refresh"), rels


def test_field_initializer_getter_read_is_referenced(tmp_path: Path) -> None:
    # A class FIELD INITIALIZER reads getters outside any method body
    # (wonderous: `late final TextStyle body = _createFont(contentFont, ...)`),
    # so neither a method caller's walk nor the module pass (which skipped
    # class subtrees) saw it, and the getter reported dead.
    files = {
        "app.dart": (
            "int wrap(int v) {\n"
            "  return v;\n"
            "}\n"
            "\n"
            "class Palette {\n"
            "  int get base => 3;\n"
            "  int get factor => 2;\n"
            "  int get unusedTone => 9;\n"
            "  late final int wrapped = wrap(base);\n"
            "  late final int scaled = factor * 2;\n"
            "}\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    assert any(r == REFERENCES and b.endswith(".Palette.base") for _a, r, b in rels), (
        rels
    )
    assert any(
        r == REFERENCES and b.endswith(".Palette.factor") for _a, r, b in rels
    ), rels
    assert not any(
        r == REFERENCES and b.endswith(".Palette.unusedTone") for _a, r, b in rels
    ), rels


def test_receiver_position_getter_read_is_referenced(tmp_path: Path) -> None:
    # `_wonders.length` reads the `_wonders` getter even though the FINAL
    # member (`length`) is external: the chain head in receiver position is
    # a read (issue #873, wonderous `_HomeScreenState._wonders`).
    files = {
        "app.dart": (
            "class Screen {\n"
            "  List<int> get _wonders => [1, 2];\n"
            "  int get _numWonders => _wonders.length;\n"
            "}\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    assert _has(rels, ".Screen._numWonders", REFERENCES, ".Screen._wonders"), rels


def test_construction_receiver_getter_read_is_referenced(tmp_path: Path) -> None:
    # A member read on a construction receiver names the member on the
    # constructed class, for the `new` and type-argument forms as well as
    # the bare one (issue #2015). The call pass already types the same
    # receiver, which is why `Box<int>(1).describe()` binds; the read pass
    # lost the `new` form to an unhandled new_expression base and the
    # generic form to a `<`/`>` relational mis-parse.
    files = {
        "app.dart": (
            "class Box<T> {\n"
            "  Box(T v);\n"
            "  int get height => 2;\n"
            "  String describe() => 'b';\n"
            "}\n"
            "int bareGet() { return Box(1).height; }\n"
            "int newGet() { return new Box(1).height; }\n"
            "int genGet() { return Box<int>(1).height; }\n"
            "void chained() { Box<int>(1).describe(); }\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    # Control: the bare form and the generic CALL already bind on main.
    assert _has(rels, ".app.bareGet", REFERENCES, ".Box.height"), rels
    assert _has(rels, ".app.chained", "CALLS", ".Box.describe"), rels
    assert _has(rels, ".app.newGet", REFERENCES, ".Box.height"), rels
    assert _has(rels, ".app.genGet", REFERENCES, ".Box.height"), rels


def test_import_prefixed_construction_receiver_keeps_the_class_hop(
    tmp_path: Path,
) -> None:
    # An import-prefixed construction (`p.Box<int>(1).height`,
    # `new p.Box(1).height`) must name the member on the CLASS, not on the
    # prefix (issue #2033). Both shapes put the prefix where the unprefixed
    # ones put the class: `new p.Box(1)` is type_identifier(p) +
    # identifier(Box), and the mis-parsed generic's left spine leads with
    # the prefix identifier and carries `.Box` as a selector.
    files = {
        "lib.dart": ("class Box<T> {\n  Box(T v);\n  int get height => 2;\n}\n"),
        "app.dart": (
            "import 'lib.dart' as p;\n"
            "int genGet() { return p.Box<int>(1).height; }\n"
            "int newGet() { return new p.Box(1).height; }\n"
            "int bareGet() { return p.Box(1).height; }\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    # Control: the bare prefixed form already keeps its class hop on main.
    assert _has(rels, ".app.bareGet", REFERENCES, ".Box.height"), rels
    assert _has(rels, ".app.genGet", REFERENCES, ".Box.height"), rels
    assert _has(rels, ".app.newGet", REFERENCES, ".Box.height"), rels


def test_a_prefixed_factory_function_types_the_chain_by_its_return(
    tmp_path: Path,
) -> None:
    # A hop after an import prefix need not be a constructor: `p.make()` is a
    # FUNCTION, so the fold types the chain from its recorded return type
    # instead of treating `make` as a class (issue #2033). This is the
    # positive case for that branch -- the factory guard test asserts only an
    # absence, which a fold-nothing implementation would also satisfy.
    files = {
        "lib.dart": (
            "class Thing {\n  int get v => 1;\n}\n\nThing make() { return Thing(); }\n"
        ),
        "app.dart": ("import 'lib.dart' as p;\nint f() { return p.make().v; }\n"),
    }
    rels = _rels(_run(tmp_path, files))
    assert _has(rels, ".app.f", "CALLS", ".lib.make"), rels
    assert _has(rels, ".app.f", REFERENCES, ".Thing.v"), rels


def test_an_inherited_accessor_is_reached_by_its_bare_name(tmp_path: Path) -> None:
    files = {
        "base.dart": (
            "abstract class Base<S> {\n"
            "  Base(this._state);\n"
            "  S _state;\n"
            "  S get state => _state;\n"
            "  set state(S value) { _state = value; }\n"
            "  void emit(S next) {}\n"
            "}\n"
        ),
        "counter.dart": (
            "import 'base.dart';\n"
            "class Counter extends Base<int> {\n"
            "  Counter() : super(0);\n"
            "  void argument() => emit(state + 1);\n"
            "  void local() { final kept = state; }\n"
            "  void through() { print(this.state); }\n"
            "  void hidden(int state) { print(state); }\n"
            "}\n"
        ),
    }
    rels = _rels(_run(tmp_path, files))
    readers = {
        caller.rsplit(".", 1)[-1]
        for caller, rel, target in rels
        if rel == REFERENCES and target.endswith(".Base.state")
    }
    assert readers == {"argument", "local", "through"}
