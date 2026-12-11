from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import run_updater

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
