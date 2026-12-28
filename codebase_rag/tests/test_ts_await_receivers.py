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


_TWO_CLASSES = """class Service { handle() {} }
class Other { handle() {} }
async function load() { return new Service(); }
function other() { return new Other(); }
"""


def _exact_handles(root: Path, source: str) -> set[tuple[str, str]]:
    return {
        (src.removeprefix("m."), dst.removeprefix("m."))
        for src, dst, resolution in _edges(root, {"m.js": _TWO_CLASSES + source})
        if dst.endswith(".handle") and resolution == "exact"
    }


def test_a_rewritten_local_does_not_keep_its_awaited_class(tmp_path: Path) -> None:
    edges = _exact_handles(
        tmp_path,
        """async function before(cb) { let s = await load(); s = cb(); s.handle(); }
async function known() { let s = await load(); s = other(); s.handle(); }
async function branch(x) { let s = await load(); if (x) s = other(); s.handle(); }
async function loop(xs, cb) {
  let s = await load();
  for (const x of xs) { s.handle(); s = cb(); }
}
async function header() {
  for (let s = await load(); s.handle(); s = other()) { }
}
async function closure(cb) {
  let s = await load();
  const swap = () => { s = cb(); };
  swap(); s.handle();
}
async function apart(cb) {
  const s = await load();
  if (cb) { const s = 1; cb(s); }
  s.handle();
}
""",
    )
    assert edges == {("known", "Other.handle"), ("apart", "Service.handle")}


def test_a_captured_awaited_result_keeps_its_class(tmp_path: Path) -> None:
    assert _exact_handles(
        tmp_path,
        """async function outer() {
  const s = await load();
  function inner() { s.handle(); }
  return inner;
}
async function swapped() {
  let s = await load();
  function late() { s.handle(); }
  s = other();
  return late;
}
async function hidden() {
  const s = await load();
  function taken(s) { s.handle(); }
  return taken;
}
""",
    ) == {("outer.inner", "Service.handle")}


def test_an_awaited_factory_is_the_nearest_one(tmp_path: Path) -> None:
    calls = _edges(
        tmp_path,
        {
            "lib.js": "export class Service { handle() {} }\n"
            "export async function load() { return new Service(); }\n",
            "m.js": """import { load } from './lib';
class Other { handle() {} }
{
  const load = async () => new Other();
  async function run() { (await load()).handle(); }
}
async function nested() {
  async function load() { return new Other(); }
  const s = await load();
  s.handle();
}
async function imported() { (await load()).handle(); }
async function given(load) { (await load()).handle(); }
""",
        },
    )
    assert {edge for edge in calls if edge[1].endswith(".handle")} == {
        ("m.run", "m.Other.handle", "exact"),
        ("m.nested", "m.Other.handle", "exact"),
        ("m.imported", "lib.Service.handle", "exact"),
    }
