# A JS/TS member call whose receiver the resolver cannot type is bound to the
# ONE visible class defining that method (issue #2609), labelled `heuristic`;
# it is `exact` only when the call site's declaration names an owning class,
# and dropped when it names a foreign/builtin type (`Map`, `any`, `unknown`).
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater

EXACT = cs.EdgeResolution.EXACT
HEURISTIC = cs.EdgeResolution.HEURISTIC

MODELS_JS = (
    "class A { count(x) { return 1 } }\n"
    "class B { count(x) { return 2 } }\n"
    "class Payload { encode() { return '' } }\n"
    "module.exports = { A, B, Payload }\n"
)
MODELS_TS = (
    "export class A {\n"
    "  count(x: number): number { return 1 }\n"
    "  static make(): A { return new A() }\n"
    "}\n"
    "export class B { count(x: number): number { return 2 } }\n"
)
CACHE_TS = "export class Cache { get(key: string): string { return key; } }\n"


def _calls(mock: MagicMock, caller_suffix: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for c in mock.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != cs.RelationshipType.CALLS:
            continue
        src = str(c.args[0][2])
        if not src.endswith(caller_suffix):
            continue
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        dst = str(c.args[2][2]).split(".", 1)[1]
        found.setdefault(dst, set()).add(str(props.get(cs.KEY_RESOLUTION)))
    return found


def _index(repo: Path, mock: MagicMock, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        (repo / name).write_text(source)
    create_and_run_updater(repo, mock)


def test_untyped_receivers_fields_this_and_type_params_bind_heuristically(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "models.js": MODELS_JS,
            "svc.js": (
                "const { A, Payload } = require('./models')\n"
                "function handle(xs, payload) { payload.encode(); return xs.count(1) }\n"
                "class Holder { constructor(x) { this.x = x } run() { return this.x.count(1) } }\n"
                "class Other { run() { return this.count(1) } }\n"
                "function load() { return null }\n"
                "function viaLocal() { const xs = load(); return xs.count(1) }\n"
                "function viaCallback(ys) { return ys.map((y) => y.count(1)) }\n"
                "/** @typedef {Object} Counter */\n"
                "/** @param {Counter} c */\n"
                "function viaTypedef(c) { return c.count(1) }\n"
                "/** @template T */\n"
                "class Box { /** @param {T} item */ put(item) { return item.count(1) } }\n"
                "/** @template T\n * @param {T} x */\n"
                "function templated(x) { return x.count(1) }\n"
                "module.exports = { handle, Holder, Other, viaLocal, viaCallback, viaTypedef, Box, templated }\n"
            ),
            "cache.ts": CACHE_TS,
            "models_ts.ts": MODELS_TS,
            "svc_ts.ts": (
                "import { Cache } from './cache'\n"
                "import { A } from './models_ts'\n"
                "export function bare(m) { return m.get('x') }\n"
                "export class Bare { x; run() { return this.x.count(1) } }\n"
                "export class Loose { x: any; run() { return this.x.count(1) } }\n"
                "export function generic<T extends A>(x: T) { return x.count(1) }\n"
            ),
            "py_models.py": "class A:\n    def count(self, x):\n        return 1\n",
            "py_svc.py": "from py_models import A\ndef handle(xs):\n    return xs.count(1)\n",
        },
    )
    assert _calls(mock_ingestor, ".svc.handle")["models.A.count"] == {HEURISTIC}
    assert _calls(mock_ingestor, ".svc.handle")["models.Payload.encode"] == {HEURISTIC}
    for caller in (
        ".svc.Holder.run",
        ".svc.Other.run",
        ".svc.viaLocal",
        ".svc.viaTypedef",
        ".svc.Box.put",
        ".svc.templated",
    ):
        assert _calls(mock_ingestor, caller)["models.A.count"] == {HEURISTIC}, caller
    assert _calls(mock_ingestor, "")["models.A.count"] == {HEURISTIC}

    assert _calls(mock_ingestor, ".svc_ts.bare")["cache.Cache.get"] == {HEURISTIC}
    assert _calls(mock_ingestor, ".svc_ts.Bare.run")["models_ts.A.count"] == {HEURISTIC}
    assert "models_ts.A.count" not in _calls(mock_ingestor, ".svc_ts.Loose.run")
    assert _calls(mock_ingestor, ".svc_ts.generic")["models_ts.A.count"] == {HEURISTIC}
    assert _calls(mock_ingestor, ".py_svc.handle")["py_models.A.count"] == {HEURISTIC}


def test_foreign_builtin_package_generic_and_interface_annotations(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "cache.ts": CACHE_TS,
            "models.ts": MODELS_TS,
            "models_js.js": MODELS_JS,
            "handlers.ts": (
                "import { Cache } from './cache';\n"
                "import { Store, Wrapper } from 'some-lib';\n"
                "export function header(h: Map<string, string>) { return h.get('a'); }\n"
                "export function query(u: URLSearchParams) { return u.get('q'); }\n"
                "export function element(e: HTMLElement) { return e.get('x'); }\n"
                "export function loose(m: any) { return m.get('x'); }\n"
                "export function opaque(m: unknown) { return m.get('x'); }\n"
                "export function listed(m: Cache[]) { return m.get('x'); }\n"
                "export function lib(s: Store) { return s.get('x'); }\n"
                "export function keyed(m: Map<string, Cache>) { return m.get('x'); }\n"
                "export function later(p: Promise<Cache>) { return p.get('x'); }\n"
                "export function wrap(w: Wrapper<Cache>) { return w.get('x'); }\n"
                "export function warm(c: Cache) { return c.get('x'); }\n"
                "export function frozen(r: Readonly<Cache>) { return r.get('x'); }\n"
                "export function boxed(b: Box<Cache>) { return b.get('x'); }\n"
            ),
            "shadowed.ts": (
                "import { Cache } from './cache';\n"
                "import { Readonly } from 'lib';\n"
                "export function frozen(r: Readonly<Cache>) { return r.get('x'); }\n"
            ),
            "utils.ts": (
                "import { A } from './models'\n"
                "export function picked(p: Pick<A, 'other'>) { return p.count(1) }\n"
                "export function omitted(o: Omit<A, 'count'>) { return o.count(1) }\n"
                "export function made(i: InstanceType<typeof A>) { return i.count(1) }\n"
            ),
            "jsdoc_neg.js": (
                "const { A } = require('./models_js')\n"
                "/** @param {Map} m */\nfunction viaMap(m) { return m.count(1) }\n"
                "/** @param {*} m */\nfunction viaAny(m) { return m.count(1) }\n"
                "module.exports = { viaMap, viaAny }\n"
            ),
            "repo.ts": "export interface Repo<T> { find(id: string): T }\n",
            "impls.ts": (
                "import { Repo } from './repo'\n"
                "export class UserRepo implements Repo<string> { find(id: string) { return id } }\n"
                "export class OrderRepo implements Repo<number> { find(id: string) { return 1 } }\n"
            ),
            "use_repo.ts": (
                "import { Repo } from './repo'\n"
                "import { UserRepo } from './impls'\n"
                "type Shape = string\n"
                "export function load(repo: Repo<Shape>) { return repo.find('x') }\n"
            ),
        },
    )
    for caller in (
        "header",
        "query",
        "element",
        "loose",
        "opaque",
        "listed",
        "lib",
        "keyed",
        "later",
        "wrap",
    ):
        assert "cache.Cache.get" not in _calls(mock_ingestor, f".handlers.{caller}"), (
            caller
        )
    assert _calls(mock_ingestor, ".handlers.warm")["cache.Cache.get"] == {EXACT}
    assert _calls(mock_ingestor, ".handlers.frozen")["cache.Cache.get"] == {EXACT}
    assert _calls(mock_ingestor, ".handlers.boxed")["cache.Cache.get"] == {HEURISTIC}
    assert "cache.Cache.get" not in _calls(mock_ingestor, ".shadowed.frozen")
    for caller in ("picked", "omitted", "made"):
        assert _calls(mock_ingestor, f".utils.{caller}")["models.A.count"] == {
            HEURISTIC
        }
    assert "models_js.A.count" not in _calls(mock_ingestor, ".jsdoc_neg.viaMap")
    assert "models_js.A.count" not in _calls(mock_ingestor, ".jsdoc_neg.viaAny")

    repo_calls = _calls(mock_ingestor, ".use_repo.load")
    assert repo_calls["repo.Repo.find"] == {EXACT}
    assert "impls.UserRepo.find" not in repo_calls


def test_static_computed_and_destructured_field_writes_stay_heuristic(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "models.js": MODELS_JS,
            "svc.js": (
                "const { A } = require('./models')\n"
                "class Other {}\n"
                "class Inst { static init() { this.x = new A() } run() { return this.x.count(1) } }\n"
                "class Stat { constructor() { this.x = new A() } static run() { return this.x.count(1) } }\n"
                "class Block { static { this.x = new A() } run() { return this.x.count(1) } }\n"
                "class Literal { constructor() { this.x = new A(); this['x'] = new Other() } run() { return this.x.count(1) } }\n"
                "class Computed { constructor(k) { this.x = new A(); this[k] = new Other() } run() { return this.x.count(1) } }\n"
                "class Destructured { constructor() { this.x = new A(); [this.x] = [new Other()] } run() { return this.x.count(1) } }\n"
                "class Compound { constructor(o) { this.x = new A(); this.x ||= o } run() { return this.x.count(1) } }\n"
                "module.exports = { Inst, Stat, Block, Literal, Computed, Destructured, Compound }\n"
            ),
        },
    )
    for owner in (
        "Inst",
        "Stat",
        "Block",
        "Literal",
        "Computed",
        "Destructured",
        "Compound",
    ):
        assert _calls(mock_ingestor, f".svc.{owner}.run")["models.A.count"] == {
            HEURISTIC
        }, owner


def test_typed_constructed_field_inherited_and_jsdoc_receivers_stay_exact(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "models.ts": MODELS_TS,
            "svc.ts": (
                "import { A } from './models'\n"
                "export function local() { const c = new A(); return c.count(1) }\n"
                "export function stat() { return A.make() }\n"
                "export const shared = new A()\n"
                "export function viaShared() { return shared.count(1) }\n"
                "export function typed(a: A) { return a.count(1) }\n"
                "export function optional(a?: A) { return a!.count(1) }\n"
                "export function nullable(a: A | null) { return a!.count(1) }\n"
                "export const arrow = (a: A) => a.count(1)\n"
                "export function frozen(a: Readonly<A>) { return a.count(1) }\n"
                "export class Annotated { x: A; run() { return this.x.count(1) } }\n"
                "export class Prop { constructor(private readonly x: A) {} run() { return this.x.count(1) } }\n"
                "export class Init { x = new A(); run() { return this.x.count(1) } }\n"
                "export class Ctor { constructor() { this.x = new A() } run() { return this.x.count(1) } }\n"
            ),
            "models_js.js": MODELS_JS,
            "svc_js.js": (
                "const { A } = require('./models_js')\n"
                "class K { constructor() { this.x = new A() } run() { return this.x.count(1) } }\n"
                "class Sub extends A { run() { return this.count(1) } }\n"
                "/** Count. @param {A} xs the counter */\n"
                "function handle(xs) { return xs.count(1) }\n"
                "module.exports = { K, Sub, handle }\n"
            ),
        },
    )
    assert _calls(mock_ingestor, ".svc.stat")["models.A.make"] == {EXACT}
    for caller in (
        ".svc.local",
        ".svc.viaShared",
        ".svc.typed",
        ".svc.optional",
        ".svc.nullable",
        ".svc.arrow",
        ".svc.frozen",
        ".svc.Annotated.run",
        ".svc.Prop.run",
        ".svc.Init.run",
        ".svc.Ctor.run",
    ):
        assert _calls(mock_ingestor, caller)["models.A.count"] == {EXACT}, caller
    for caller in (".svc_js.K.run", ".svc_js.Sub.run", ".svc_js.handle"):
        assert _calls(mock_ingestor, caller)["models_js.A.count"] == {EXACT}, caller


def test_ambiguous_invisible_and_local_builtin_receivers_stay_unbound(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "models.ts": MODELS_TS,
            "cache.ts": CACHE_TS,
            "both.ts": (
                "import { A, B } from './models'\n"
                "export function untyped(xs) { return xs.count(1) }\n"
                "export function typed(a: A) { return a.count(1) }\n"
            ),
            "none.ts": "export function untyped(xs) { return xs.count(1) }\n",
            "local_map.ts": (
                "import { Cache } from './cache';\n"
                "export function local() { const m = new Map(); return m.get('x'); }\n"
            ),
        },
    )
    assert _calls(mock_ingestor, ".both.untyped") == {}
    assert _calls(mock_ingestor, ".both.typed") == {"models.A.count": {EXACT}}
    assert _calls(mock_ingestor, ".none.untyped") == {}
    assert "cache.Cache.get" not in _calls(mock_ingestor, ".local_map.local")


def test_typed_receivers_choose_between_visible_classes(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "models.ts": MODELS_TS,
            "cache.ts": CACHE_TS,
            "use.ts": """import { A, B } from './models'
import { Cache } from './cache'
export function plain(a: A) { return a.count(1) }
export function optional(a?: A) { return a ? a.count(1) : 0 }
export function nullable(a: A | null) { return a!.count(1) }
export const arrow = (b: B) => b.count(1)
export function outer(a: A) {
    function capture() { return a.count(1) }
    function shadow(a: B) { return a.count(1) }
    return { capture, shadow }
}
export class Select {
    private typed: A
    private fromNew = new B()
    constructor(private readonly left: A, private readonly right: B) { this.typed = left }
    param(a: A) { return a.count(1) }
    viaLeft() { return this.left.count(1) }
    viaRight() { return this.right.count(1) }
    assigned() { return this.typed.count(1) }
    initialized() { return this.fromNew.count(1) }
}
export function foreign(m: Map<string,string>) { return m.get('q') }
export function union(u: A | B) { return u.count(1) }
export function ambiguous(a) { return a.count(1) }
""",
            "models_js.js": MODELS_JS,
            "use_js.js": """const { A, B } = require('./models_js')
/** @param {B} b */
function annotated(b) { return b.count(1) }
module.exports = { annotated }
""",
        },
    )
    for caller in (
        "plain",
        "optional",
        "nullable",
        "outer.capture",
        "Select.param",
        "Select.viaLeft",
        "Select.assigned",
    ):
        assert _calls(mock_ingestor, f".use.{caller}") == {"models.A.count": {EXACT}}, (
            caller
        )
    for caller in ("arrow", "outer.shadow", "Select.viaRight", "Select.initialized"):
        assert _calls(mock_ingestor, f".use.{caller}") == {"models.B.count": {EXACT}}, (
            caller
        )
    assert _calls(mock_ingestor, ".use_js.annotated") == {"models_js.B.count": {EXACT}}
    for caller in ("foreign", "union", "ambiguous"):
        assert _calls(mock_ingestor, f".use.{caller}") == {}, caller


def test_factory_must_agree_on_the_concrete_receiver(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "models.ts": MODELS_TS,
            "use.ts": """import { A, B } from './models'
interface Countable { count(x: number): number }
const other = new B()
function mixed(flag: boolean): Countable {
    if (flag) return other
    return new A()
}
function same(flag: boolean): Countable {
    if (flag) return new A()
    return new A()
}
export function uncertain(flag: boolean) { const x = mixed(flag); return x.count(1) }
export function certain(flag: boolean) { const x = same(flag); return x.count(1) }
""",
        },
    )
    assert _calls(mock_ingestor, ".use.uncertain") == {"use.mixed": {EXACT}}
    assert _calls(mock_ingestor, ".use.certain") == {
        "use.same": {EXACT},
        "models.A.count": {EXACT},
    }


def test_property_chains_use_each_declaring_module(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "models.ts": MODELS_TS,
            "fields.ts": """import { A as Counter, B } from './models'
export class Holder {
    typed: Counter = new Counter()
    initialized = new B()
    get client(): Counter { return this.typed }
    static get client(): B { return new B() }
}
export class Child extends Holder {}
export class Injected { constructor(public readonly holder: Holder) {} }
export class Other {
    static typed = new Counter()
    mixed: Counter | B
    method(): Counter { return new Counter() }
}
""",
            "use.ts": """import { Holder, Child, Injected, Other } from './fields'
export function parameter(h: Holder) { return h.typed.count(1) }
export function constructed() { const h = new Holder(); return h.initialized.count(1) }
export function alias(h: Holder) { const a: Holder = h; return a.client.count(1) }
export function inherited(h: Child) { return h.typed.count(1) }
export const Expr = class {
    holder = new Holder()
    read() { return this.holder.typed.count(1) }
}
export function optional(h?: Holder) { return h?.typed!.count(1) }
export class Service {
    constructor(private readonly injected: Injected) {}
    get client(): Holder { return this.injected.holder }
    run() { return this.injected.holder.typed.count(1) }
    getter() { return this.client.initialized.count(1) }
}
export function staticOnly(o: Other) { return o.typed.count(1) }
export function union(o: Other) { return o.mixed.count(1) }
export function notAGetter(o: Other) { return o.method.count(1) }
""",
        },
    )
    for caller in (
        "parameter",
        "alias",
        "inherited",
        "optional",
        "Service.run",
        "Expr.read",
    ):
        assert _calls(mock_ingestor, f".use.{caller}") == {"models.A.count": {EXACT}}, (
            caller
        )
    for caller in ("constructed", "Service.getter"):
        assert _calls(mock_ingestor, f".use.{caller}") == {"models.B.count": {EXACT}}, (
            caller
        )
    for caller in ("staticOnly", "union", "notAGetter"):
        assert not _calls(mock_ingestor, f".use.{caller}"), caller


def test_javascript_property_chains_require_consistent_instance_writes(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "models.js": MODELS_JS,
            "fields.js": """const { A, B } = require('./models')
class Holder {
    /** @type {A} */
    annotated
    constructor(input, other) {
        this.item = new A()
        this.mixed = new A()
        this.annotated = input
        /** @type {B} */
        this.assigned = other
    }
    update() { this.mixed = new B() }
}
module.exports = { Holder }
""",
            "use.js": """const { Holder } = require('./fields')
class Owner {
    constructor() { this.holder = new Holder() }
    run() { return this.holder.item.count(1) }
    mixed() { return this.holder.mixed.count(1) }
    fieldDoc() { return this.holder.annotated.count(1) }
    writeDoc() { return this.holder.assigned.count(1) }
}
/** @param {Holder} holder */
function fromDoc(holder) { return holder.item.count(1) }
module.exports = { Owner, fromDoc }
""",
        },
    )
    for caller in ("Owner.run", "fromDoc", "Owner.fieldDoc"):
        assert _calls(mock_ingestor, f".use.{caller}") == {"models.A.count": {EXACT}}, (
            caller
        )
    assert not _calls(mock_ingestor, ".use.Owner.mixed")
    assert _calls(mock_ingestor, ".use.Owner.writeDoc") == {"models.B.count": {EXACT}}
