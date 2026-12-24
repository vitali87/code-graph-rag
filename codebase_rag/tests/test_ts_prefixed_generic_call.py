"""Issue #2930: `await f<T>(x)` and `!f<T>(x)` record the call of `f`."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

LIB = """\
export function isKind<T>(value: unknown): value is T {
\treturn value !== undefined;
}
export function make<T>(): T {
\treturn undefined as T;
}
export class Client {
\tasync call<T>(command: string): Promise<T> {
\t\treturn undefined as T;
\t}
}
"""

APP = """\
import {isKind, make, Client} from './lib';

export function negated(value: unknown) {
\tif (!isKind<string>(value)) { return false; }
\treturn true;
}
export async function awaitedMethod(client: Client) {
\treturn await client.call<number>('version');
}
export function typeOf() { return typeof make<number>(); }
export function voided() { void make<string>(); }
export async function notAwaited(client: Client) { return !await client.call<boolean>('ok'); }
export async function awaitedPlain(client: Client) { return await client.call('version'); }
export function negatedPlain(value: unknown) { return !isKind(value); }
export async function parenthesized(client: Client) { return await (client.call<number>('version')); }
export async function foreignAwaited(remote: Map<string, number>) { return await remote.call<number>('version'); }
export async function foreignPlain(remote: Map<string, number>) { return await remote.call('version'); }
"""


@pytest.fixture(scope="module", params=["app.ts", "app.tsx"])
def graph(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> RecordedGraph:
    root = tmp_path_factory.mktemp("tsawait") / "tsawait"
    _write(root, "src/lib.ts", LIB)
    _write(root, f"src/{request.param}", APP)
    return _index(root, MagicMock())


def _callees(graph: RecordedGraph, caller: str) -> dict[str, str]:
    prefix = f"{graph.project}."
    return {
        dst.removeprefix(prefix): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and src == f"{prefix}src.app.{caller}"
    }


def test_prefixed_generic_and_plain_calls_resolve_exact(graph: RecordedGraph) -> None:
    for caller, callee in (
        ("negated", "src.lib.isKind"),
        ("awaitedMethod", "src.lib.Client.call"),
        ("typeOf", "src.lib.make"),
        ("voided", "src.lib.make"),
        ("notAwaited", "src.lib.Client.call"),
        ("awaitedPlain", "src.lib.Client.call"),
        ("negatedPlain", "src.lib.isKind"),
        ("parenthesized", "src.lib.Client.call"),
    ):
        assert _callees(graph, caller) == {callee: "exact"}, caller


def test_foreign_receiver_binds_nothing(graph: RecordedGraph) -> None:
    assert _callees(graph, "foreignAwaited") == {}
    assert _callees(graph, "foreignPlain") == {}
