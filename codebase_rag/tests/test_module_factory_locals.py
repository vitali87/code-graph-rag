"""Factory locals use the return type visible at the declaration (#3136)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater


@pytest.mark.parametrize(
    ("language", "sources", "expected"),
    [
        (
            "python",
            {
                "pkg/strutil.py": """class Builder:
    def add(self, s: str) -> None: ...


def new_builder() -> Builder:
    return Builder()
""",
                "app.py": """import pkg.strutil as su
from pkg import strutil
from pkg.strutil import new_builder


class Renderer:
    def add(self, s: str) -> None: ...


def direct():
    b = new_builder()
    b.add("x")


def via_module():
    b = strutil.new_builder()
    b.add("x")


def via_alias():
    b = su.new_builder()
    b.add("x")


def shadow(su):
    b = su.new_builder()
    b.add("x")
""",
                "pkg/__init__.py": "",
            },
            {"direct", "via_module", "via_alias"},
        ),
        (
            "typescript",
            {
                "strutil.ts": """export class Builder { add(s: string): void {} }
export function newBuilder(): Builder { return new Builder(); }
declare const single: Builder;
export function other(): Builder { return single; }
""",
                "other.ts": """export class Renderer { add(s: string): void {} }
""",
                "app.ts": """import { newBuilder } from "./strutil";
export function direct(): void { const b = newBuilder(); b.add("x"); }
""",
                "alias.ts": """import { newBuilder as make, other } from "./strutil";
export function alias() { const b = make(); b.add("x"); }
export function annotated() { const b = other(); b.add("x"); }
""",
                "ns.ts": """import * as su from "./strutil";
export function viaNamespace(): void { const b = su.newBuilder(); b.add("x"); }
export function shadow(su: { newBuilder(): { add(s: string): void } }) { const b = su.newBuilder(); b.add("x"); }
""",
            },
            {"direct", "viaNamespace", "alias", "annotated"},
        ),
        (
            "javascript",
            {
                "strutil.js": """class Builder { add(s) {} }
function newBuilder() { return new Builder(); }
module.exports = { Builder, newBuilder };
""",
                "other.js": """class Renderer { add(s) {} }
module.exports = { Renderer };
""",
                "app.js": """const { newBuilder } = require("./strutil");
function direct() { const b = newBuilder(); b.add("x"); }
module.exports = { direct };
""",
                "alias.js": """const { newBuilder: make } = require("./strutil");
function alias() { const b = make(); b.add("x"); }
module.exports = { alias };
""",
                "ns.js": """const su = require("./strutil");
function viaRequire() { const b = su.newBuilder(); b.add("x"); }
module.exports = { viaRequire };
function shadow(su) { const b = su.newBuilder(); b.add("x"); }
""",
            },
            {"direct", "viaRequire", "alias"},
        ),
        (
            "c_sharp",
            {
                "App.cs": """namespace Acme {
  public class Builder { public void Add(string s) {} }
  public class Renderer { public void Add(string s) {} }
  public static class Factory { public static Builder Create() => new Builder(); }
  public class App {
    Builder Make() => new Builder();
    public void ViaStatic() { var b = Factory.Create(); b.Add("x"); }
    public void ViaOwn() { var b = Make(); b.Add("x"); }
    public void Declared() { Builder b = Factory.Create(); b.Add("x"); }
  }
}
""",
            },
            {"ViaOwn", "ViaStatic", "Declared"},
        ),
        (
            "dart",
            {
                "lib/m.dart": """class Builder { void add(String s) {} }
Builder make() => Builder();
""",
                "lib/api.dart": "export 'm.dart' show make;",
                "lib/use.dart": """import 'm.dart';
import 'm.dart' as mm;
import 'api.dart' as api;
class Renderer { void add(String s) {} }
void direct() { final b = make(); b.add('x'); }
void prefixed() { final b = mm.make(); b.add('x'); }
void exported() { final b = api.make(); b.add('x'); }
void declared() { final Builder b = make(); b.add('x'); }
void shadow(dynamic mm) { final b = mm.make(); b.add("x"); }
""",
                "pubspec.yaml": """name: factlocals
environment:
  sdk: ">=3.0.0 <4.0.0"
""",
            },
            {"direct", "prefixed", "declared", "exported"},
        ),
    ],
)
def test_local_from_module_factory(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    language: str,
    sources: dict[str, str],
    expected: set[str],
) -> None:
    for file, source in sources.items():
        target = temp_repo / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    run_updater(temp_repo, mock_ingestor, skip_if_missing=language)
    actual: set[tuple[str, str, str]] = set()
    for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        caller = edge.args[0][2].split(".")[-1]
        target_name = edge.args[2][2].split("(")[0]
        if target_name.lower().endswith(".add"):
            props = edge.kwargs.get("properties") or edge.args[3]
            if caller == "shadow":
                assert props[cs.KEY_RESOLUTION] != cs.EdgeResolution.EXACT
                continue
            actual.add((caller, target_name.split(".")[-2], props[cs.KEY_RESOLUTION]))
    assert actual == {(name, "Builder", cs.EdgeResolution.EXACT) for name in expected}


def _added(root: Path, mock: MagicMock, files: dict[str, str]) -> dict[str, set[str]]:
    """The classes whose `add` each caller calls exactly."""
    for name, source in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    run_updater(root, mock)
    added: dict[str, set[str]] = {}
    for edge in get_relationships(mock, cs.RelationshipType.CALLS):
        props = edge.kwargs.get("properties") or edge.args[3]
        target_qn = edge.args[2][2].split("(")[0]
        if (
            target_qn.endswith(".add")
            and props[cs.KEY_RESOLUTION] == cs.EdgeResolution.EXACT
        ):
            caller = edge.args[0][2].split(".")[-1]
            added.setdefault(caller, set()).add(target_qn.split(".")[-2])
    return added


def test_what_a_dart_factory_is_read_as_where_it_is_called(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    added = _added(
        temp_repo,
        mock_ingestor,
        {
            "pubspec.yaml": "name: held\nenvironment:\n  sdk: '>=3.0.0 <4.0.0'\n",
            "lib/a.dart": """class Builder { void add(String s) {} }
Builder make() => Builder();
""",
            "lib/b.dart": """class Renderer { void add(String s) {} }
Renderer make() => Renderer();
""",
            "lib/use.dart": """import 'a.dart' as p show make;
import 'b.dart' as p hide make;
import 'a.dart';
import 'b.dart' show Renderer;
void inner() { final b = make(); { final Renderer b = Renderer(); b.add('x'); } }
void outer() { final b = make(); { final Renderer b = Renderer(); } b.add('x'); }
void shown() { final b = p.make(); b.add('x'); }
class Base { Renderer make() => Renderer(); }
class Own { Renderer make() => Renderer(); void own() { final b = make(); b.add('x'); } }
class Sub extends Base { void inherited() { final b = make(); b.add('x'); } }
class Other { void other() { final b = make(); b.add('x'); } }
""",
        },
    )
    assert added["inner"] == {"Renderer"}
    assert added["outer"] == {"Builder"}
    assert added["shown"] == {"Builder"}
    assert added["other"] == {"Builder"}
    assert added.get("own", set()) <= {"Renderer"}
    assert added.get("inherited", set()) <= {"Renderer"}


def test_a_returned_call_reads_its_own_functions_names(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    assert _added(
        temp_repo,
        mock_ingestor,
        {
            "strutil.py": """class Builder:
    def add(self, s): ...
def make() -> Builder: return Builder()
class Renderer:
    def add(self, s): ...
""",
            "app.py": """import strutil as su
def wrap(su): return su.make()
def assigned():
    su = pick()
    return su.make()
def plain(): return su.make()
def hidden():
    b = wrap(provider)
    b.add("x")
def rebound():
    b = assigned()
    b.add("x")
def seen():
    b = plain()
    b.add("x")
""",
        },
    ) == {"seen": {"Builder"}}
