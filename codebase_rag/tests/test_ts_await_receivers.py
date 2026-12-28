"""A method on an awaited factory result uses its fulfilled type (#2893)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.test_rename_op import _index, _write


def _edges(root: Path, files: dict[str, str]) -> set[tuple[str, str, str]]:
    for name, text in files.items():
        _write(root, name, text)
    graph = _index(root, MagicMock())
    prefix = f"{graph.project}."
    return {
        (src.removeprefix(prefix), dst.removeprefix(prefix), p["resolution"])
        for src, rel, dst, p in graph.edges
        if rel == "CALLS"
    }


def test_inline_and_local_await_use_factory_module(tmp_path: Path) -> None:
    calls = _edges(
        tmp_path,
        {
            "lib.ts": """class Parent { handle() { return 1; } }
export class Service extends Parent {}
export async function fetchService(): Promise<Service> { return new Service(); }
export function ready(): Promise<Service> { return Promise.resolve(new Service()); }
""",
            "app.ts": """import { fetchService as load, ready } from './lib';
import * as api from './lib';
class Service { handle() { return 2; } }
async function namespaced() { return (await api.fetchService()).handle(); }
async function inline() { return (await load()).handle(); }
async function local() { const s = await load(); return s.handle(); }
async function optional() { return (await (ready()))?.handle(); }
async function unawaited() { return load().handle(); }
async function shadow(load: () => Promise<any>) { return (await load()).handle(); }
""",
        },
    )
    assert {edge for edge in calls if edge[1].endswith(".handle")} == {
        (f"app.{fn}", "lib.Parent.handle", "exact")
        for fn in ("inline", "local", "optional", "namespaced")
    }
    assert ("app.inline", "lib.fetchService", "exact") in calls
    assert ("app.unawaited", "lib.fetchService", "exact") in calls


def test_awaited_inferred_arrow_and_static_factory(tmp_path: Path) -> None:
    calls = _edges(
        tmp_path,
        {
            "m.js": """class Service { handle() {} }
class Other { handle() {} }
class Factory { static async make() { return new Service(); } }
const fromArrow = async () => new Service();
async function arrow() { (await fromArrow()).handle(); }
async function method() { (await Factory.make()).handle(); }
async function stillPromise() { fromArrow().handle(); }
"""
        },
    )
    assert {edge for edge in calls if edge[1].endswith(".handle")} == {
        ("m.arrow", "m.Service.handle", "exact"),
        ("m.method", "m.Service.handle", "exact"),
    }


def test_await_does_not_choose_one_of_several_results(tmp_path: Path) -> None:
    calls = _edges(
        tmp_path,
        {
            "m.ts": """class Service { handle() {} }
class Other { handle() {} }
async function either(ok: boolean): Promise<Service | Other> {
    return ok ? new Service() : new Other();
}
async function all(): Promise<Service[]> { return [new Service()]; }
async function* stream() { yield new Service(); }
async function go() {
    (await either(true)).handle();
    (await all()).handle();
    (await stream()).handle();
}
"""
        },
    )
    assert not any(dst.endswith(".handle") for _, dst, _ in calls)
