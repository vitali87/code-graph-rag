from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import run_updater
from codebase_rag.tests.test_go_engine_incremental import Synced

TS_FILES = {
    "service.ts": """
export class Logic { boot(): number { return 1; } }
export class Decoy { boot(): number { return 2; } }
export const logic = new Logic();
function makeLogic(): Logic { return new Logic(); }
const fromFactory = makeLogic();
let declared: Logic;
export function viaLocal(): number { return logic.boot(); }
export function viaFactory(): number { return fromFactory.boot(); }
export function viaAnnotation(): number { return declared.boot(); }
export function unknownShadow(logic: unknown): number { return logic.boot(); }
export function shadowed(): number {
    const logic = new Decoy();
    return logic.boot();
}
""",
    "consumer.ts": """
import { logic as shared } from "./service";
export function viaImport(): number { return shared.boot(); }
""",
}

DART_FILES = {
    "service.dart": """
class Logic {
  int boot() => 1;
  int get width => 1;
}
class Decoy { int boot() => 2; }
class Holder {
  final Logic child = Logic();
  Logic get getter => child;
}
final Logic logic = Logic();
final inferred = Logic();
final fromFactory = makeLogic();
Logic makeLogic() => Logic();
Logic get shared => logic;
Holder get holder => Holder();
int viaLocal() => logic.boot();
int viaInferred() => inferred.boot();
int viaFactory() => fromFactory.boot();
int shadowed(Decoy logic) => logic.boot();
int unknownShadow(dynamic logic) => logic.boot();
""",
    "consumer.dart": """
import 'service.dart';
int viaImport() => logic.boot();
int viaGetter() => shared.boot();
int viaField() => holder.child.boot();
int viaNestedGetter() => holder.getter.boot();
int viaGetterRead() => holder.child.width;
""",
}


@pytest.mark.parametrize(
    ("language", "files", "expected"),
    [
        (
            "typescript",
            TS_FILES,
            {
                ("service.viaLocal", "service.Logic.boot"),
                ("service.viaFactory", "service.Logic.boot"),
                ("service.viaAnnotation", "service.Logic.boot"),
                ("consumer.viaImport", "service.Logic.boot"),
                ("service.shadowed", "service.Decoy.boot"),
            },
        ),
        (
            "dart",
            DART_FILES,
            {
                ("service.viaLocal", "service.Logic.boot"),
                ("service.viaInferred", "service.Logic.boot"),
                ("service.viaFactory", "service.Logic.boot"),
                ("consumer.viaImport", "service.Logic.boot"),
                ("consumer.viaGetter", "service.Logic.boot"),
                ("consumer.viaField", "service.Logic.boot"),
                ("consumer.viaNestedGetter", "service.Logic.boot"),
                ("service.shadowed", "service.Decoy.boot"),
            },
        ),
    ],
)
def test_module_instance_receivers(
    tmp_path: Path,
    mock_ingestor: MagicMock,
    language: str,
    files: dict[str, str],
    expected: set[tuple[str, str]],
) -> None:
    for name, source in files.items():
        (tmp_path / name).write_text(source, encoding=cs.ENCODING_UTF8)
    run_updater(tmp_path, mock_ingestor, skip_if_missing=language)
    callers = {caller for caller, _ in expected} | {"service.unknownShadow"}
    actual = {
        (caller, callee, rel.kwargs["properties"][cs.KEY_RESOLUTION])
        for rel in mock_ingestor.ensure_relationship_batch.call_args_list
        if rel.args[1] == cs.RelationshipType.CALLS
        and (caller := rel.args[0][2].partition(".")[2]) in callers
        and (callee := rel.args[2][2].partition(".")[2]).endswith(".boot")
        and (
            caller != "service.unknownShadow"
            or rel.kwargs["properties"][cs.KEY_RESOLUTION] == cs.EdgeResolution.EXACT
        )
    }
    assert actual == {
        (caller, callee, cs.EdgeResolution.EXACT) for caller, callee in expected
    }
    if language == "dart":
        getter_reads = {
            (rel.args[0][2].partition(".")[2], rel.args[2][2].partition(".")[2])
            for rel in mock_ingestor.ensure_relationship_batch.call_args_list
            if rel.args[1] == cs.RelationshipType.REFERENCES
        }
        assert ("consumer.viaGetterRead", "service.Logic.width") in getter_reads


_LOGIC_AND_DECOY = """
class Logic {{ boot() {{}} }}
class Factory {{ static create(){returned} {{ return new Logic(); }} boot() {{}} }}
const logic = Factory.create();
"""
_DART_TYPES = """
class Logic {
  Logic.named(int x);
  factory Logic.make() => Logic.named(1);
  int boot() => 1;
}
class Factory {
  static Logic create() => Logic.named(1);
  static nothing() {}
  int boot() => 2;
}
class Decoy {
  const Decoy();
  int boot() => 3;
}
"""
# {what the case shows: (file, source, the callee of `run`'s `logic.boot()`)}
_RECEIVERS: dict[str, tuple[str, str, str | None]] = {
    "js_factory": (
        "a.js",
        _LOGIC_AND_DECOY.format(returned="") + "function run() { logic.boot(); }",
        "Logic.boot",
    ),
    "ts_annotated_factory": (
        "a.ts",
        _LOGIC_AND_DECOY.format(returned=": Logic")
        + "function run() { logic.boot(); }",
        "Logic.boot",
    ),
    # The object's own function runs, not the interface's declaration.
    "ts_annotated_object": (
        "a.ts",
        "interface Logic { boot(): void }\n"
        "const logic: Logic = { boot() {} };\n"
        "function run() { logic.boot(); }\n",
        "boot",
    ),
    "js_block_binding": (
        "a.js",
        _LOGIC_AND_DECOY.format(returned="")
        + "function run(all) { for (const logic of all) { logic.boot(); } }",
        None,
    ),
    "dart_static_factory": (
        "a.dart",
        f"{_DART_TYPES}final logic = Factory.create();\nint run() => logic.boot();\n",
        "Logic.boot",
    ),
    "dart_named_constructor": (
        "a.dart",
        f"{_DART_TYPES}final logic = Logic.named(1);\nint run() => logic.boot();\n",
        "Logic.boot",
    ),
    "dart_factory_constructor": (
        "a.dart",
        f"{_DART_TYPES}var logic = Logic.make();\nint run() => logic.boot();\n",
        "Logic.boot",
    ),
    "dart_const_constructor": (
        "a.dart",
        f"{_DART_TYPES}const logic = const Decoy();\nint run() => logic.boot();\n",
        "Decoy.boot",
    ),
    "dart_untyped_factory": (
        "a.dart",
        f"{_DART_TYPES}final logic = Factory.nothing();\nint run() => logic.boot();\n",
        None,
    ),
    "dart_longer_chain": (
        "a.dart",
        f"{_DART_TYPES}final logic = Decoy().boot();\nint run() => logic.boot();\n",
        None,
    ),
    "dart_untyped_field": (
        "a.dart",
        f"{_DART_TYPES}final logic = Decoy();\n"
        "class Holder { final logic = pick(); int run() => logic.boot(); }\n",
        None,
    ),
    "dart_static_field": (
        "a.dart",
        f"{_DART_TYPES}final logic = Decoy();\n"
        "class Holder { static final logic = pick(); int run() => logic.boot(); }\n",
        None,
    ),
    "dart_enum_constant": (
        "a.dart",
        f"{_DART_TYPES}final logic = Decoy();\n"
        "enum Holder { logic, other; int run() => logic.boot(); }\n",
        None,
    ),
    # A top-level name is found before a parent's field is looked for in
    # `this`, and a parameter of another member is no field.
    "dart_inherited_field": (
        "a.dart",
        f"{_DART_TYPES}final logic = Decoy();\n"
        "class Parent { final logic = pick(); }\n"
        "class Holder extends Parent { int run() => logic.boot(); }\n",
        "Decoy.boot",
    ),
    "dart_abstract_parameter": (
        "a.dart",
        f"{_DART_TYPES}final logic = Decoy();\n"
        "abstract class Holder { void f(int logic); int run() => logic.boot(); }\n",
        "Decoy.boot",
    ),
}


@pytest.mark.parametrize("case", sorted(_RECEIVERS))
def test_the_receiver_is_what_the_module_variable_holds(
    case: str, tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    name, source, expected = _RECEIVERS[case]
    (tmp_path / name).write_text(source, encoding=cs.ENCODING_UTF8)
    run_updater(tmp_path, mock_ingestor)

    exact = {
        rel.args[2][2].partition(".a.")[2]
        for rel in mock_ingestor.ensure_relationship_batch.call_args_list
        if rel.args[1] == cs.RelationshipType.CALLS
        and rel.args[0][2].endswith(".run")
        and rel.args[2][2].endswith(".boot")
        and rel.kwargs["properties"][cs.KEY_RESOLUTION] == cs.EdgeResolution.EXACT
    }

    assert exact == ({expected} if expected else set())


_TS_CLASSES = "export class Logic { boot() {} }\nexport class Decoy { boot() {} }\n"
_TS_HOLDER = 'import { Logic, Decoy } from "./k";\nexport const logic = new Logic();\n'
_TS_CALLER = 'import { logic } from "./s";\nexport function run() { logic.boot(); }\n'
_TS_FACTORY = (
    'import { Logic, Decoy } from "./k";\n'
    "export class Factory { static create() { return new Logic(); } }\n"
)
_DART_CLASSES = "class Logic { int boot() => 1; }\nclass Decoy { int boot() => 2; }\n"
_DART_HOLDER = "import 'k.dart';\nfinal logic = Logic();\n"
_DART_CALLER = "import 's.dart';\nint run() => logic.boot();\n"
_DART_FACTORY = (
    "import 'k.dart';\nclass Factory { static Logic create() => Logic(); }\n"
)
# {what the edit shows: (the files, what the edit writes)}; `run` in `c` calls
# a method of the instance `s` holds, and only `c`'s callee may change.
_EDITS: dict[str, tuple[dict[str, str], dict[str, str]]] = {
    "ts_holds_another_class": (
        {"k.ts": _TS_CLASSES, "s.ts": _TS_HOLDER, "c.ts": _TS_CALLER},
        {"s.ts": _TS_HOLDER.replace("new Logic", "new Decoy")},
    ),
    "ts_class_gains_the_method": (
        {
            "k.ts": _TS_CLASSES.replace("Logic { boot() {} }", "Logic { }"),
            "s.ts": _TS_HOLDER,
            "c.ts": _TS_CALLER,
        },
        {"k.ts": _TS_CLASSES},
    ),
    "js_factory_builds_another_class": (
        {
            "k.js": _TS_CLASSES,
            "f.js": _TS_FACTORY,
            "s.js": 'import { Factory } from "./f";\n'
            "export const logic = Factory.create();\n",
            "c.js": _TS_CALLER,
        },
        {"f.js": _TS_FACTORY.replace("new Logic", "new Decoy")},
    ),
    "dart_holds_another_class": (
        {"k.dart": _DART_CLASSES, "s.dart": _DART_HOLDER, "c.dart": _DART_CALLER},
        {"s.dart": _DART_HOLDER.replace("= Logic", "= Decoy")},
    ),
    "dart_class_gains_the_method": (
        {
            "k.dart": _DART_CLASSES.replace("{ int boot() => 1; }", "{ }"),
            "s.dart": _DART_HOLDER,
            "c.dart": _DART_CALLER,
        },
        {"k.dart": _DART_CLASSES},
    ),
    "dart_factory_builds_another_class": (
        {
            "k.dart": _DART_CLASSES,
            "f.dart": _DART_FACTORY,
            "s.dart": "import 'f.dart';\nimport 'k.dart';\n"
            "final logic = Factory.create();\n",
            "c.dart": _DART_CALLER,
        },
        {"f.dart": _DART_FACTORY.replace("Logic", "Decoy")},
    ),
}


@pytest.mark.parametrize("edit", sorted(_EDITS))
def test_a_sync_moves_the_call_as_a_fresh_index_does(edit: str, tmp_path: Path) -> None:
    files, after = _EDITS[edit]
    repo = tmp_path / "repo"
    for folder in (repo, tmp_path / "synced", tmp_path / "fresh"):
        folder.mkdir()
    for name, source in files.items():
        (repo / name).write_text(source, encoding=cs.ENCODING_UTF8)
    synced = Synced(repo, tmp_path / "synced", cs.IndexEngine.PYTHON)
    before = set(synced.graph)
    for name, source in after.items():
        (repo / name).write_text(source, encoding=cs.ENCODING_UTF8)
    synced.run()

    fresh = Synced(repo, tmp_path / "fresh", cs.IndexEngine.PYTHON)

    assert synced.graph == fresh.graph
    assert {line for line in fresh.graph if _calls_boot(line)} - before


def _calls_boot(line: str) -> bool:
    return line.startswith("E\tCALLS") and ".c.run" in line and ".boot" in line
