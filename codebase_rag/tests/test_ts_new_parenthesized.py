"""`new (X)(...)` and `new (X as T)(...)` construct `X`, as `new X(...)` does (#2874)."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

_LINKS = {cs.RelationshipType.CALLS.value, cs.RelationshipType.INSTANTIATES.value}

_M_TS = """\
function Ctor(this: any, def: any) { this.def = def; }
class Klass { run(): number { return 1; } }
class Decoy { run(): number { return 2; } }
namespace ns { export class Inner {} }
function getCtor(): any { return Ctor; }
function A(this: any) {}
function B(this: any) {}

export function plainNew(def: any) { return new Ctor(def); }
export function parenNew(def: any) { return new (Ctor)(def); }
export function castNew(def: any) { return new (Ctor as any)(def); }
export function satisfiesNew(def: any) { return new (Ctor satisfies any)(def); }
export function nonNullNew(def: any) { return new (Ctor!)(def); }
export function nestedNew(def: any) { return new ((Ctor as any))(def); }
export function memberNew() { return new (ns.Inner as any)(); }
export function typedNew() { const k = new (Klass as any)(); return k.run(); }
export function callNew() { return new (getCtor())(); }
export function pickNew(flag: boolean) { return new (flag ? A : B)(); }
"""

_M_JS = """\
function Legacy(def) { this.def = def; }
export function jsParen(def) { return new (Legacy)(def); }
"""


def test_parenthesized_and_cast_new_expressions_construct_target_and_respect_boundaries(
    tmp_path: Path,
) -> None:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.TS not in parsers:
        pytest.skip("typescript parser not available")
    root = tmp_path / "tsnew"
    root.mkdir()
    (root / "m.ts").write_text(_M_TS, encoding="utf-8")
    (root / "legacy.js").write_text(_M_JS, encoding="utf-8")
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="tsnew",
    ).run(force=True)
    edges = {(str(e[1]), str(e[4])) for e in store.keyed_edges if e[2] in _LINKS}

    for caller in (
        "plainNew",
        "parenNew",
        "castNew",
        "satisfiesNew",
        "nonNullNew",
        "nestedNew",
    ):
        assert (f"tsnew.m.{caller}", "tsnew.m.Ctor") in edges, caller

    assert any(t.endswith("Inner") for c, t in edges if c == "tsnew.m.memberNew")
    assert {t for c, t in edges if c == "tsnew.m.typedNew" and t.endswith(".run")} == {
        "tsnew.m.Klass.run"
    }
    assert ("tsnew.legacy.jsParen", "tsnew.legacy.Legacy") in edges
    assert ("tsnew.m.callNew", "tsnew.m.Ctor") not in edges
    assert not {t for c, t in edges if c == "tsnew.m.pickNew"} & {"tsnew.m.flag"}
