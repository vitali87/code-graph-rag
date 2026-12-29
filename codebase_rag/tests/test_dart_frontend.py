"""Analyzer symbol joins and syntax-only Dart grading (#1184)."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.parsers.dart_frontend import frontend as dart
from codebase_rag.parsers.dart_frontend.payload import Definition, Unit, to_facts
from codebase_rag.parsers.frontends import FRONTENDS, LanguageFrontend
from codebase_rag.parsers.scip.schema import Point
from codebase_rag.tests.conftest import get_relationships, run_updater

_TOOL = FRONTENDS[cs.SupportedLanguage.DART]
_MANIFEST = "name: fixture\nenvironment:\n  sdk: '>=3.11.0 <4.0.0'\n"
_LIB = "lib/app.dart"
_PART = "lib/part.dart"
_SDK = "Dart SDK version: 3.11.0 (stable)"


def _repo(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(text.encode())
    return root


def _graph(root: Path) -> MagicMock:
    sink = MagicMock()
    run_updater(root, sink, skip_if_missing="dart")
    return sink


def _pairs(graph: MagicMock, rel: str) -> set[tuple[str, str]]:
    return {
        (call.args[0][2], call.args[2][2]) for call in get_relationships(graph, rel)
    }


def test_disabled_or_unconfigured_auto_does_not_start_sdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path / "proj", {_LIB: "void local() {}"})
    assert isinstance(_TOOL, LanguageFrontend)
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.AUTO)
    version = MagicMock(return_value=_SDK)
    monkeypatch.setattr(dart, "_version", version)
    assert not _TOOL.applies(root)
    assert _TOOL.run(root, []).is_empty()
    assert dart.dart_fingerprint(root) == ["DART_FRONTEND=treesitter"]
    (root / "pubspec.yaml").write_text(_MANIFEST)
    assert _TOOL.applies(root)
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.TREESITTER)
    assert _TOOL.run(root, []).is_empty()
    assert dart.dart_fingerprint(root) == ["DART_FRONTEND=treesitter"]
    version.assert_not_called()


def test_sdk_probe_and_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _repo(
        tmp_path / "proj", {"pubspec.yaml": _MANIFEST, _LIB: "void local() {}"}
    )
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.AUTO)
    monkeypatch.setattr(dart, "program_on_path", lambda name: name)
    run = MagicMock(
        return_value=subprocess.CompletedProcess(
            ["dart"], 0, b"Dart SDK version: 3.10.4"
        )
    )
    monkeypatch.setattr(dart.subprocess, "run", run)
    assert not _TOOL.available()
    assert dart.resolve_dart_frontend() == cs.DartFrontend.TREESITTER
    run.return_value = subprocess.CompletedProcess(["dart"], 0, _SDK.encode())
    assert dart.resolve_dart_frontend() == cs.DartFrontend.ANALYZER
    fields = dart.dart_fingerprint(root)
    assert fields[:2] == ["DART_FRONTEND=analyzer", _SDK]
    for name in (
        "pubspec.lock",
        "analysis_options.yaml",
        ".dart_tool/package_config.json",
    ):
        _repo(root, {name: "{}"})
        updated = dart.dart_fingerprint(root)
        assert updated != fields
        fields = updated
    run.return_value = subprocess.CompletedProcess(
        ["dart"], 0, b"Dart SDK version: 3.12.0"
    )
    assert dart.dart_fingerprint(root) != fields
    run.side_effect = subprocess.TimeoutExpired("dart", 1)
    assert not _TOOL.available()


def test_snapshot_cache_is_locked_to_tool_and_sdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(settings, "CGR_HOME", root / ".cgr")
    build = MagicMock()
    monkeypatch.setattr(dart, "_build", build)
    assert dart._tool("dart", _SDK, root) is None
    build.assert_not_called()
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "cache")

    def compile_tool(binary: str, cache: Path, artifact: Path) -> bool:
        assert binary == "dart"
        assert not cache.is_relative_to(root)
        artifact.write_bytes(b"compiled")
        return True

    build.side_effect = compile_tool
    first = dart._tool("dart", _SDK, root)
    assert first
    assert first == dart._tool("dart", _SDK, root)
    build.assert_called_once()
    assert dart._tool("dart", _SDK + " new", root) != first
    assert build.call_count == 2


def test_runner_keeps_valid_units_and_filters_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(
        tmp_path / "proj",
        {
            "pubspec.yaml": _MANIFEST,
            _LIB: "void local() {}",
            _PART: "void excluded() {}",
            "broken.dart": "void bad( {",
        },
    )
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.AUTO)
    monkeypatch.setattr(dart, "_version", lambda: _SDK)
    monkeypatch.setattr(dart, "program_on_path", lambda name: name)
    monkeypatch.setattr(dart, "_tool", lambda *args: tmp_path / "tool.dill")
    valid = Unit(file=_LIB, declarations=[], bases=[], types=[], calls=[])
    outside = valid.model_copy(update={"file": _PART})
    out = "\n".join(
        ["not json", outside.model_dump_json(), valid.model_dump_json()]
    ).encode()
    run = MagicMock(return_value=subprocess.CompletedProcess(["dart"], 0, out))
    monkeypatch.setattr(dart.subprocess, "run", run)
    facts = _TOOL.run(
        root, [root / _LIB, Path("broken.dart"), tmp_path / "outside.dart"]
    )
    assert facts.checked_files == {_LIB}
    data = json.loads(run.call_args.kwargs["input"])
    assert data == {"files": ["broken.dart", _LIB], "packages": {"fixture": "."}}
    run.side_effect = subprocess.TimeoutExpired("dart", 1)
    assert _TOOL.run(root, []).is_empty()


def test_unavailable_sdk_keeps_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(
        tmp_path / "proj",
        {"pubspec.yaml": _MANIFEST, _LIB: "void local() {}\nvoid call() { local(); }"},
    )
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.ANALYZER)
    monkeypatch.setattr(dart, "_version", lambda: None)
    assert ("proj.lib.app.call", "proj.lib.app.local") in _pairs(_graph(root), "CALLS")


def test_symbol_targets_precede_spelling_and_partial_results_fall_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers.dart_frontend.payload import to_facts
    from codebase_rag.parsers.frontends import ResolvedCallSite

    root = _repo(
        tmp_path / "proj",
        {
            _LIB: "void work() {}\nvoid local() {}\nvoid run() { work(); local(); }\n",
            "lib/other.dart": "void work() {}\n",
            "lib/skipped.dart": "void help() {}\nvoid client() { help(); }\n",
        },
    )
    a = Unit.model_validate(
        dict(
            file=_LIB,
            declarations=[
                dict(id="decoy", name="work", kind="Function", site=[1, 0], end=1)
            ],
            calls=[
                dict(site=[3, 13], name="work", target="other"),
                dict(site=[3, 21], name="local", target=""),
            ],
            bases=[],
            types=[],
        )
    )
    b = Unit.model_validate(
        dict(
            file="lib/other.dart",
            declarations=[
                dict(id="other", name="work", kind="Function", site=[1, 0], end=1)
            ],
            calls=[],
            bases=[],
            types=[],
        )
    )
    facts = to_facts([a, b])
    assert facts.resolved_call_sites[_LIB, 3, 13, "work"] == ResolvedCallSite(
        "work", "lib/other.dart", 1, 0
    )
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.ANALYZER)
    monkeypatch.setattr(_TOOL, "run", MagicMock(return_value=facts))
    calls = _pairs(_graph(root), "CALLS")
    assert {t for s, t in calls if s == "proj.lib.app.run"} == {"proj.lib.other.work"}
    assert ("proj.lib.skipped.client", "proj.lib.skipped.help") in calls


def test_generic_construction_is_not_its_arguments_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers.dart_frontend.payload import to_facts

    text = """\
class Box<T> { Box(T value); }
int build() => 1;
void run() { final box = Box<int>(build()); }
"""
    root = _repo(tmp_path / "proj", {_LIB: text})
    line = text.splitlines()[2]
    unit = Unit.model_validate(
        dict(
            file=_LIB,
            declarations=[
                dict(id="box", name="Box", kind="Class", site=[1, 0], end=1),
                dict(id="build", name="build", kind="Function", site=[2, 0], end=2),
            ],
            calls=[
                dict(site=[3, line.index("Box<")], name="Box", target="box"),
                dict(site=[3, line.index("build")], name="build", target="build"),
            ],
            bases=[],
            types=[],
        )
    )
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.ANALYZER)
    monkeypatch.setattr(_TOOL, "run", MagicMock(return_value=to_facts([unit])))
    graph = _graph(root)
    assert ("proj.lib.app.run", "proj.lib.app.Box") in _pairs(graph, "INSTANTIATES")
    assert ("proj.lib.app.run", "proj.lib.app.build") in _pairs(graph, "CALLS")


def test_generated_parts_select_their_own_annotation() -> None:
    def unit(file: str, *declarations: Definition) -> Unit:
        return Unit(
            file=file,
            library=_LIB,
            declarations=list(declarations),
            bases=[],
            calls=[],
            types=[],
        )

    library = unit(
        _LIB,
        Definition.model_validate(
            {
                "id": "p",
                "kind": "Class",
                "name": "Profile",
                "site": (1, 0),
                "end": 4,
                "annotations": [
                    {"name": "immutable", "site": (1, 0)},
                    {"name": "freezed", "site": (2, 0)},
                    {"name": "json.JsonSerializable", "site": (3, 0)},
                ],
            }
        ),
    )
    freezed = unit(
        "lib/app.freezed.dart",
        Definition(
            id="copy",
            kind=cs.NodeLabel.CLASS,
            name="_$ProfileCopyWith",
            site=(1, 0),
            end=3,
        ),
        Definition(
            id="copy.call",
            owner="copy",
            kind=cs.NodeLabel.METHOD,
            name="call",
            site=(2, 2),
            end=2,
        ),
        Definition(
            id="unrelated",
            kind=cs.NodeLabel.CLASS,
            name="ProfileData",
            site=(4, 0),
            end=4,
        ),
    )
    json_part = unit(
        "lib/app.g.dart",
        Definition(
            id="parse",
            kind=cs.NodeLabel.FUNCTION,
            name="_$ProfileFromJson",
            site=(1, 0),
            end=1,
            related=("p",),
        ),
    )
    facts = to_facts([library, freezed, json_part])
    assert [
        (item.declaration.name, item.generator, item.owner)
        for item in facts.invisible_constructs
    ] == [
        ("_$ProfileCopyWith", "freezed", Point(_LIB, 2, 0)),
        ("call", "freezed", Point(_LIB, 2, 0)),
        ("_$ProfileFromJson", "json.JsonSerializable", Point(_LIB, 3, 0)),
    ]


def test_analyzer_local_types_use_declaration_identity() -> None:
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.parsers.dart.type_inference import DartTypeInferenceEngine

    parsers, _ = load_parsers()
    parser = parsers.get(cs.SupportedLanguage.DART)
    if parser is None:
        pytest.skip("Dart grammar unavailable")
    tree = parser.parse(b"void run() { final item = identity(create()); }")
    caller = tree.root_node.named_children[0]
    resolved = DartTypeInferenceEngine().build_local_variable_type_map(
        caller, lambda token: "proj.lib.items.Item" if token.text == b"item" else None
    )
    assert resolved["item"] == "proj.lib.items.Item"


def test_eval_uses_analyzer_only_on_oracle_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import retrieval_eval
    from evals.dart_retrieval import cgr_dart_call_edges
    from evals.oracles import OracleUnavailable, run_dart_call_oracle

    root = _repo(
        tmp_path / "proj", {"pubspec.yaml": _MANIFEST, _LIB: "void local() {}"}
    )
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.AUTO)

    def capture(path: Path, project: str) -> MagicMock:
        assert settings.DART_FRONTEND == cs.DartFrontend.TREESITTER
        raise RuntimeError("failed capture")

    monkeypatch.setattr(retrieval_eval, "_capture", capture)
    with pytest.raises(RuntimeError, match="failed capture"):
        cgr_dart_call_edges(root, "proj", frozenset(), frozenset())
    assert settings.DART_FRONTEND == cs.DartFrontend.AUTO
    monkeypatch.setattr(dart, "_version", lambda: None)
    with pytest.raises(OracleUnavailable):
        run_dart_call_oracle(root)


@pytest.fixture
def analyzer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import os

    tool = os.getenv("CGR_TEST_DART")
    if not tool:
        pytest.skip("Set CGR_TEST_DART to a Dart 3.11+ binary for analyzer integration")
    monkeypatch.setenv("PATH", str(Path(tool).parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(settings, "DART_FRONTEND", cs.DartFrontend.AUTO)
    assert _TOOL.available()
    return tmp_path / "proj"


def test_real_parts_mixins_extensions_and_generated_factories(analyzer: Path) -> None:
    from codebase_rag.tests.conftest import get_nodes
    from evals.oracles._common import payload_call_edges, payload_to_graph
    from evals.oracles.dart_oracle import _payload

    root = _repo(
        analyzer,
        {
            "pubspec.yaml": """name: fixture
environment:
  sdk: '>=3.11.0 <4.0.0'
dependencies:
  remote:
    path: ../remote
""",
            "lib/app.dart": """import 'package:remote/remote.dart' as api;
import 'model.dart';
part 'part.dart';
part 'app.g.dart';

class Card extends Widget with Tappable implements Selectable {
  final String label;
  const Card(this.label);
  factory Card.blank() => const Card('demo');
  @override
  int select() => label.length;
}

class Mark {
  const Mark();
}

@Mark()
class Profile {
  final int id;
  Profile(this.id);
  factory Profile.parse(int x) => _$ProfileFromJson(x);
}

T identity<T>(T value) => value;

Widget render(bool condition) {
  final item = identity(Card.blank());
  final String icon = '💡';
  final n = '💡'.length + [item].single.highlight();
  final profile = Profile.parse(4);
  final other = api.ping();
  final text = icon.toUpperCase();
  return Column([item, TextWidget('$n$other$text'), ...children(profile)]);
}
""",
            "lib/model.dart": """abstract class Widget { const Widget(); }
class Column extends Widget {
  final List<Widget> children;
  Column(this.children);
}
class TextWidget extends Widget {
  final String text;
  TextWidget(this.text);
}
mixin Tappable {
  int tap() => 1;
}
abstract class Selectable {
  int select();
}
class Unrelated {
  int highlight() => -1;
  void toUpperCase() {}
  void ping() {}
  int tap() => 0;
  int select() => 0;
}
int ping() => -2;
String toUpperCase() => '';
""",
            "lib/part.dart": """part of 'app.dart';

extension Decoration on Card {
  int highlight() => tap() + select();
}
List<Widget> children(Profile profile) => [Card('entry')];
""",
            "lib/app.g.dart": """// GENERATED CODE - DO NOT MODIFY BY HAND
part of 'app.dart';
Profile _$ProfileFromJson(int id) => Profile(id);
""",
        },
    )
    _repo(
        root.parent / "remote",
        {
            "pubspec.yaml": _MANIFEST.replace("fixture", "remote"),
            "lib/remote.dart": "int ping()=>14;",
        },
    )
    subprocess.run(
        ["dart", "pub", "get", "--offline"],
        cwd=root,
        timeout=60,
        check=True,
        capture_output=True,
    )
    units = dart.analyze(root, [])
    facts = dart.to_facts(units)
    assert facts.checked_files == {_LIB, _PART, "lib/app.g.dart", "lib/model.dart"}
    assert {s[3] for s in facts.external_sites} == {"ping", "toUpperCase"}
    line = (root / _LIB).read_bytes().splitlines()[29]
    assert (
        facts.resolved_call_sites[
            _LIB, 30, line.index(b"highlight"), "highlight"
        ].target_file
        == _PART
    )
    assert facts.expression_types[_LIB, 28, 8].name == "Card"
    assert facts.base_kinds[_LIB, 6] == {
        "Widget": "class",
        "Tappable": "mixin",
        "Selectable": "interface",
    }
    graph = _graph(root)
    base = "proj.lib.app"
    model = "proj.lib.model"
    ext = "proj.lib.part.Decoration.highlight"
    calls = _pairs(graph, "CALLS")
    assert {
        (base + ".render", ext),
        (ext, base + ".Card.select"),
        (ext, model + ".Tappable.tap"),
        (base + ".render", base + ".Card.blank"),
        (base + ".Profile.parse", "proj.lib.app.g._$ProfileFromJson"),
    } <= calls
    assert not any(target.endswith((".ping", ".toUpperCase")) for _, target in calls)
    assert (base + ".render", base + ".Card") in _pairs(graph, "INSTANTIATES")
    assert (base + ".Card", model + ".Selectable") in _pairs(graph, "IMPLEMENTS")
    assert {
        (base + ".Card", model + "." + parent) for parent in ("Tappable", "Widget")
    } <= _pairs(graph, "INHERITS")
    generated = [
        n.args[1] for n in get_nodes(graph, "Function") if n.args[1].get("generated")
    ]
    assert [p["generator"] for p in generated] == ["@Mark lib/app.dart:18:0"]
    oracle = _payload(units)
    assert payload_to_graph(oracle).edges
    check = payload_call_edges(oracle, use_covered=True)
    assert check.covered == facts.checked_files
    assert (_LIB, "highlight") in check.edges
    assert (_LIB, "ping") not in check.edges


def test_missing_dependency_and_invalid_sibling_do_not_hide_local_calls(
    analyzer: Path,
) -> None:
    root = _repo(
        analyzer,
        {
            "pubspec.yaml": _MANIFEST,
            _LIB: """import 'package:fixture/model.dart';
import 'package:missing/lib.dart' as absent;
void run() { make(); absent.ping(); }
""",
            "lib/model.dart": "void make() {}",
            "lib/broken.dart": "void broken( {",
        },
    )
    facts = _TOOL.run(root, [])
    assert facts.checked_files == {_LIB, "lib/model.dart"}
    assert [target.name for target in facts.resolved_call_sites.values()] == ["make"]
    assert {site[3] for site in facts.external_sites} == {"ping"}
    assert not (root / ".dart_tool").exists()
    assert not (root / "pubspec.lock").exists()
