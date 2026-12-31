"""TS receivers typed through aliases, `readonly` arrays and element access.

`h: Box` and `h: Box | null` bound `h.size()` exactly, but a type alias
(`type Handler = Box`, `type MaybeBox = Box | undefined`, the generic
`type Maybe<T> = T | null`) and an indexed element (`xs[0].size()` on
`Box[]` / `readonly Box[]`) were bound by name only, `heuristic`, so a
rename refused them; with only the alias imported and another class
defining `size`, there was no edge at all (issue #3276).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_resolver import CallResolver
from codebase_rag.types_defs import FunctionRegistryTrieProtocol
from evals.cgr_graph import _StatefulIngestor

TYPES = (
    "export class Box {\n  size(): number {\n    return 1;\n  }\n}\n\n"
    "export class Bag {\n  size(): number {\n    return 0;\n  }\n}\n\n"
    "export type Handler = Box;\nexport type MaybeBox = Box | undefined;\n"
    "export type Maybe<T> = T | null;\nexport type Pair<A, B> = B;\n"
    "export type Twice = Handler;\n"
)
SHAPES = (
    "export class Base {\n  size(): number {\n    return 0;\n  }\n}\n\n"
    "export class Over extends Base {\n  size(): number {\n    return 1;\n  }\n}\n\n"
    "export class Plain extends Base {}\n\n"
    "export type Overriding = Over;\nexport type Inheriting = Plain;\n"
)
USE = """import { Handler, MaybeBox, Maybe, Pair, Twice, Box } from "./types";

type Local = Box;

export function direct(h: Box): number {
  return h.size();
}

export function viaAlias(h: Handler): number {
  return h.size();
}

export function viaUnionAlias(h: MaybeBox): number {
  return h ? h.size() : 0;
}

export function generic(h: Maybe<Box>): number {
  return h ? h.size() : 0;
}

export function secondArgument(h: Pair<number, Box>): number {
  return h.size();
}

export function chained(h: Twice): number {
  return h.size();
}

export function local(h: Local): number {
  return h.size();
}

export function first(xs: Box[]): number {
  return xs[0].size();
}

export function readonlyFirst(xs: readonly Box[]): number {
  return xs[0].size();
}

export function genericFirst(xs: Array<Box>, i: number): number {
  return xs[i].size();
}
"""


def _index(files: dict[str, str], root: Path) -> tuple[_StatefulIngestor, GraphUpdater]:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )
    updater.run(force=True)
    return store, updater


def _size_calls(files: dict[str, str], root: Path) -> dict[str, set[tuple[str, str]]]:
    return _size_edges(_index(files, root)[0])


def _size_edges(store: _StatefulIngestor) -> dict[str, set[tuple[str, str]]]:
    calls: dict[str, set[tuple[str, str]]] = {}
    for edge, props in store.edge_props.items():
        callee = str(edge[4])
        if edge[2] != cs.RelationshipType.CALLS.value or not callee.endswith(".size"):
            continue
        caller = str(edge[1]).rsplit(cs.SEPARATOR_DOT, 1)[-1]
        calls.setdefault(caller, set()).add(
            (callee.rsplit(cs.SEPARATOR_DOT, 2)[-2], str(props.get(cs.KEY_RESOLUTION)))
        )
    return calls


def test_all_alias_and_element_receivers_bind_exact(temp_repo: Path) -> None:
    calls = _size_calls({"src/types.ts": TYPES, "src/use.ts": USE}, temp_repo / "proj")
    for caller in (
        "direct",
        "viaAlias",
        "viaUnionAlias",
        "generic",
        "secondArgument",
        "chained",
        "local",
        "first",
        "readonlyFirst",
        "genericFirst",
    ):
        assert calls.get(caller) == {("Box", cs.EdgeResolution.EXACT)}, (caller, calls)


@pytest.mark.parametrize(
    ("alias", "call"),
    [
        pytest.param("Box | undefined", "h ? h.size() : 0", id="union-alias"),
        pytest.param("Readonly<Box>", "h.size()", id="readonly-utility"),
        pytest.param("readonly Box[]", "h[0].size()", id="readonly-array"),
    ],
)
def test_only_alias_imported_binds_exact_without_importing_class(
    temp_repo: Path, alias: str, call: str
) -> None:
    types = TYPES + f"export type Wrapped = {alias};\n"
    use = (
        'import { Wrapped } from "./types";\n\n'
        f"export function viaAlias(h: Wrapped): number {{\n  return {call};\n}}\n"
    )
    calls = _size_calls({"src/types.ts": types, "src/use.ts": use}, temp_repo / "proj")
    assert calls.get("viaAlias") == {("Box", cs.EdgeResolution.EXACT)}, calls


def test_an_alias_given_another_class_is_typed_afresh_on_reingest(
    temp_repo: Path,
) -> None:
    root = temp_repo / "proj"
    use = (
        'import { Handler } from "./types";\n\n'
        "export function viaAlias(h: Handler): number {\n  return h.size();\n}\n"
    )
    store, updater = _index({"src/types.ts": TYPES, "src/use.ts": use}, root)
    (root / "src/types.ts").write_text(
        TYPES.replace("export type Handler = Box;", "export type Handler = Bag;"),
        encoding="utf-8",
    )
    updater.reingest(["src/types.ts"])
    assert _size_edges(store).get("viaAlias") == {("Bag", cs.EdgeResolution.EXACT)}


def test_alias_scoping_type_params_and_aliased_arrays(temp_repo: Path) -> None:
    types = (
        TYPES
        + "export type Shadow = Bag;\n"
        + "export type Wrap<Box> = Box;\n"
        + "export type Boxes = Box[];\n"
        + "export type List<T> = readonly T[];\n"
    )
    calls = _size_calls(
        {
            "src/types.ts": types,
            "src/use_shadow.ts": (
                'import { Box, Shadow } from "./types";\n'
                "export function boxed(b: Box): number { return b.size(); }\n"
                "export function shadowed(s: Shadow): number { return s.size(); }\n"
            ),
            "src/use_wrap.ts": (
                'import { Wrap, Bag } from "./types";\n'
                "export function wrapped(h: Wrap<Bag>): number { return h.size(); }\n"
            ),
            "src/use_arr.ts": (
                'import { Boxes, List, Box } from "./types";\n'
                "export function plain(xs: Boxes): number { return xs[0].size(); }\n"
                "export function generic(xs: List<Box>): number { return xs[0].size(); }\n"
            ),
        },
        temp_repo / "proj",
    )
    assert calls.get("boxed") == {("Box", cs.EdgeResolution.EXACT)}
    assert calls.get("shadowed") == {("Bag", cs.EdgeResolution.EXACT)}
    assert calls.get("wrapped") == {("Bag", cs.EdgeResolution.EXACT)}
    assert calls.get("plain") == {("Box", cs.EdgeResolution.EXACT)}
    assert calls.get("generic") == {("Box", cs.EdgeResolution.EXACT)}


def test_negative_non_element_wide_union_and_local_array_shadow(
    temp_repo: Path,
) -> None:
    types = TYPES + "export type Either = Box | Bag;\n"
    use = (
        'import { Box, Either } from "./types";\n\n'
        "interface Other { size(): number; }\n"
        "type Array<T> = { [n: number]: Other };\n"
        "export function shadowedArr(xs: Array<Box>): number { return xs[0].size(); }\n"
        "export function either(h: Either): number { return h.size(); }\n"
        "export function notArray(m: Box): number { return (m as any)[0].size(); }\n"
        "export function ro(xs: readonly Box[]): number { return xs.size(); }\n"
        'export function namedProp(xs: Box[]): number { return xs["length"].size(); }\n'
    )
    calls = _size_calls({"src/types.ts": types, "src/use.ts": use}, temp_repo / "proj")
    for fn in ("shadowedArr", "either", "notArray", "namedProp"):
        assert ("Box", cs.EdgeResolution.EXACT) not in calls.get(fn, set()), fn
    assert "ro" not in calls


_CYCLIC_ALIASES = {
    "src/types.ts": (
        TYPES + "export type W = V | V | V | V;\nexport type V = W | W | W | W;\n"
    ),
    "src/a.ts": 'import * as b from "./b";\nexport type A = b.B;\n',
    "src/b.ts": 'import * as a from "./a";\nexport type B = a.A;\n',
    "src/use.ts": (
        'import { A } from "./a";\nimport { W, Box } from "./types";\n'
        "export function nsLoop(h: A): number { return h.size(); }\n"
        "export function unionLoop(h: W): number { return h.size(); }\n"
        "export function direct(h: Box): number { return h.size(); }\n"
    ),
}


def test_aliases_that_name_each_other_type_no_receiver(temp_repo: Path) -> None:
    calls = _size_calls(_CYCLIC_ALIASES, temp_repo / "proj")

    assert calls.get("nsLoop") == {("Box", cs.EdgeResolution.HEURISTIC)}
    assert calls.get("unionLoop") == {("Box", cs.EdgeResolution.HEURISTIC)}
    assert calls.get("direct") == {("Box", cs.EdgeResolution.EXACT)}


@pytest.mark.index_engine("javascript=python,typescript=python,tsx=python")
def test_recursive_and_union_cycle_aliases_terminate_linearly(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Counted for this run's resolver alone: the `both` engine mode indexes
    # the repository twice more inside the run, with resolvers of its own.
    # The engine's own: `aliases_that_name_each_other_type_nothing_in_time`.
    reads: list[tuple[FunctionRegistryTrieProtocol, str]] = []
    read_alias = CallResolver.ts_type_alias

    def counting(resolver: CallResolver, module_qn: str, name: str) -> Node | None:
        reads.append((resolver.function_registry, name))
        return read_alias(resolver, module_qn, name)

    monkeypatch.setattr(CallResolver, "ts_type_alias", counting)
    _, updater = _index(_CYCLIC_ALIASES, temp_repo / "proj")
    own = [name for registry, name in reads if registry is updater.function_registry]
    assert own
    assert len(own) <= 3 * (cs.TS_ALIAS_MAX_DEPTH + 1), len(own)


def _calls_through_alias(subclass: str, temp_repo: Path) -> set[tuple[str, str]]:
    types = (
        "export class Base {\n  size(): number {\n    return 0;\n  }\n}\n\n"
        f"{subclass}\n\nexport type Handler = Sub;\n"
    )
    use = (
        'import { Base, Handler } from "./types";\n\n'
        "export function viaAlias(h: Handler): number {\n  return h.size();\n}\n"
    )
    calls = _size_calls({"src/types.ts": types, "src/use.ts": use}, temp_repo / "proj")
    return calls.get("viaAlias", set())


@pytest.mark.parametrize(
    ("subclass", "keeps_base"),
    [
        pytest.param(
            "export class Sub extends Base {\n  static size(): number { return 2; }\n}",
            True,
            id="static-method-does-not-hide",
        ),
        pytest.param(
            "export class Sub extends Base {\n  #size(): number { return 2; }\n}",
            True,
            id="private-name-does-not-hide",
        ),
        pytest.param(
            "export abstract class Sub extends Base {\n  abstract size(): number;\n}",
            False,
            id="abstract-hides-base",
        ),
        pytest.param(
            "export class Sub extends Base {\n  size = (): number => 2;\n}",
            False,
            id="arrow-field-hides-base",
        ),
    ],
)
def test_subclass_member_visibility_through_alias(
    temp_repo: Path, subclass: str, keeps_base: bool
) -> None:
    found = _calls_through_alias(subclass, temp_repo)
    if keeps_base:
        assert found == {("Base", cs.EdgeResolution.EXACT)}
    else:
        assert ("Base", cs.EdgeResolution.EXACT) not in found


def test_overriding_class_static_only_and_interface_restatement_through_alias(
    temp_repo: Path,
) -> None:
    use_shapes = (
        'import { Base, Overriding, Inheriting } from "./shapes";\n'
        "export function overriding(h: Overriding): number { return h.size(); }\n"
        "export function inheriting(h: Inheriting): number { return h.size(); }\n"
    )
    calls = _size_calls(
        {"src/shapes.ts": SHAPES, "src/use.ts": use_shapes}, temp_repo / "shapes"
    )
    assert calls.get("overriding") == {("Over", cs.EdgeResolution.EXACT)}
    assert calls.get("inheriting") == {("Base", cs.EdgeResolution.EXACT)}

    iface_types = (
        "export interface IBase { size(): number; }\n"
        "export interface IFoo extends IBase { size(): number; }\n"
        "export interface IKeep extends IBase {}\n"
        "export type Restating = IFoo;\nexport type Keeping = IKeep;\n"
    )
    iface_use = (
        'import { IBase, Restating, Keeping } from "./types";\n'
        "export function restating(h: Restating): number { return h.size(); }\n"
        "export function keeping(h: Keeping): number { return h.size(); }\n"
    )
    icalls = _size_calls(
        {"src/types.ts": iface_types, "src/use.ts": iface_use}, temp_repo / "ifaces"
    )
    assert ("IBase", cs.EdgeResolution.EXACT) not in icalls.get("restating", set())
    assert icalls.get("keeping") == {("IBase", cs.EdgeResolution.EXACT)}
