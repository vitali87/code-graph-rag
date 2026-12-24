"""Issue #2890: a TS method call on a cast receiver binds the cast's type."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

SOURCE = """\
class Service { handle(x: number): number { return x + 1; } }
class Box<T> { get(): number { return 1; } }
class Other { other(): number { return 2; } }

function plain(s: Service) { return s.handle(1); }
function casted(s: unknown) { return (s as Service).handle(2); }
function angleCast(s: unknown) { return (<Service>s).handle(3); }
function doubleCast(s: string) { return (s as unknown as Service).handle(4); }
function nestedParens(s: unknown) { return ((s as Service)).handle(5); }
function assertedCast(s: unknown) { return (s as Service)!.handle(6); }
function genericCast(b: unknown) { return (b as Box<number>).get(); }
function anyCast(s: unknown) { return (s as any).handle(7); }
function otherCast(s: unknown) { return (s as Other).other(); }
"""

SHADOW = """\
class Real { run(): number { return 1; } }
class Fake { run(): number { return 2; } }

function shadowedCast(s: unknown) {
  const Real = new Fake();
  return (s as Real).run();
}
"""

UTILITY = """\
class Service { handle(): number { return 1; } }
class Rival { handle(): number { return 2; } }

function readonlyCast(s: unknown) { return (s as Readonly<Service>).handle(); }
function nestedUtility(s: unknown) {
  return (s as Readonly<Partial<Service>>).handle();
}
function angleUtility(s: unknown) { return (<Required<Service>>s).handle(); }
"""

OWN_READONLY = """\
export class Service { handle(): number { return 1; } }
export class Readonly<T> { handle(): number { return 3; } }

export function ownReadonly(s: unknown) {
  return (s as Readonly<Service>).handle();
}
"""

SCOPED = """\
export class Service { handle(): number { return 1; } }
export class Other { handle(): number { return 2; } }

export function localReadonly(s: unknown) {
  class Readonly<T> { handle(): number { return 3; } }
  return (s as Readonly<Service>).handle();
}

export function typeParameter<Service extends Other>(s: unknown) {
  return (s as Service).handle();
}

export function localClass(s: unknown) {
  class Service { handle(): number { return 4; } }
  return (s as Service).handle();
}

export class Exported {
  handle(): number { return 5; }
  self(s: unknown) { return (s as Exported).handle(); }
}
"""

STATIC = """\
class Base { run(): number { return 1; } }
class Child extends Base { static run(): number { return 2; } }
class Own extends Base {
  static run(): number { return 3; }
  run(): number { return 4; }
}

function castChild(s: unknown) { return (s as Child).run(); }
function angleChild(s: unknown) { return (<Child>s).run(); }
function readonlyChild(s: unknown) { return (s as Readonly<Child>).run(); }
function castOwn(s: unknown) { return (s as Own).run(); }
function onClass() { return Child.run(); }
"""

HANDLE = "m.Service.handle"


def _module_callees(graph: RecordedGraph, caller: str) -> dict[str, str]:
    prefix = f"{graph.project}."
    return {
        dst.removeprefix(prefix): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and src == f"{prefix}{caller}"
    }


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("tscast") / "tscast"
    _write(root, "m.ts", SOURCE)
    _write(root, "shadow.ts", SHADOW)
    _write(root, "util.ts", UTILITY)
    _write(root, "own.ts", OWN_READONLY)
    _write(root, "scoped.ts", SCOPED)
    _write(root, "st.ts", STATIC)
    return _index(root, MagicMock())


def test_cast_receivers_shadowing_and_any_boundaries(graph: RecordedGraph) -> None:
    for caller, callee in (
        ("m.plain", HANDLE),
        ("m.casted", HANDLE),
        ("m.angleCast", HANDLE),
        ("m.doubleCast", HANDLE),
        ("m.nestedParens", HANDLE),
        ("m.assertedCast", HANDLE),
        ("m.genericCast", "m.Box.get"),
        ("m.otherCast", "m.Other.other"),
        ("shadow.shadowedCast", "shadow.Real.run"),
    ):
        assert _module_callees(graph, caller) == {callee: "exact"}, caller
    assert HANDLE not in _module_callees(graph, "m.anyCast")


def test_utility_casts_and_scoped_shadowing(graph: RecordedGraph) -> None:
    for caller in ("util.readonlyCast", "util.nestedUtility", "util.angleUtility"):
        assert _module_callees(graph, caller) == {"util.Service.handle": "exact"}, (
            caller
        )
    assert _module_callees(graph, "own.ownReadonly") == {"own.Readonly.handle": "exact"}
    for caller in ("scoped.localReadonly", "scoped.typeParameter", "scoped.localClass"):
        assert "scoped.Service.handle" not in _module_callees(graph, caller), caller
    assert _module_callees(graph, "scoped.Exported.self") == {
        "scoped.Exported.handle": "exact"
    }


def test_cast_binds_instance_member_not_static(graph: RecordedGraph) -> None:
    for caller in ("st.castChild", "st.angleChild", "st.readonlyChild"):
        assert _module_callees(graph, caller) == {"st.Base.run": "exact"}, caller
    own_callees = _module_callees(graph, "st.castOwn")
    assert own_callees
    assert all(c.startswith("st.Own.run") for c in own_callees)
    assert _module_callees(graph, "st.onClass") == {"st.Child.run": "exact"}
