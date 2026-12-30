# Two flaws in the re-export walks #2793 extended (follow-up to #2560):
#
# A barrel's own imports are not its exports. `import { Router } from
# './router'` in `barrel.ts` lets the barrel use `Router`; it does not let
# `import * as r from './barrel'` name `r.Router`, and tsc rejects
# `implements r.Router`. The namespace-member lookup followed the barrel's
# import map anyway and recorded IMPLEMENTS (and OVERRIDES) onto the
# first-party `Router`; the call resolver's type lookup did the same for a
# receiver typed by a name the barrel only imports.
#
# A module reached by two `export *` paths was walked only once: the first
# path marked it visited, so when that path ended ambiguous the second could
# not supply the one export it really provides, and `impl.Base` lost its
# INHERITS and CALLS edges.
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.js_ts.commonjs_exports import (
    commonjs_export_bindings,
    is_commonjs_module,
)
from codebase_rag.parsers.js_ts.reexports import JsExport, follow_js_reexports
from codebase_rag.parsers.utils import follow_reexports
from codebase_rag.types_defs import NodeType, PropertyDict, PropertyValue
from codebase_rag.utils.js_ts_ast import is_commonjs

_PROJECT = "proj"
_PREFIX = f"{_PROJECT}{cs.SEPARATOR_DOT}"
_IMPLEMENTS = cs.RelationshipType.IMPLEMENTS.value
_INHERITS = cs.RelationshipType.INHERITS.value
_OVERRIDES = cs.RelationshipType.OVERRIDES.value
_CALLS = cs.RelationshipType.CALLS.value
_CLASS = cs.NodeLabel.CLASS.value
_INTERFACE = cs.NodeLabel.INTERFACE.value
_EXTERNAL = cs.NodeLabel.EXTERNAL_MODULE.value
_EXACT = cs.EdgeResolution.EXACT.value


class _Edge(NamedTuple):
    source: str
    rel: str
    label: str
    target: str
    resolution: PropertyValue


class _Recorder:
    def __init__(self) -> None:
        self.edges: list[_Edge] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.edges.append(
            _Edge(
                str(from_spec[2]).removeprefix(_PREFIX),
                str(rel_type),
                str(to_spec[0]),
                str(to_spec[2]).removeprefix(_PREFIX),
                (properties or {}).get(cs.KEY_RESOLUTION),
            )
        )

    def flush_all(self) -> None:
        return None


def _index(root: Path, files: dict[str, str]) -> list[_Edge]:
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    parsers, queries = load_parsers()
    recorder = _Recorder()
    GraphUpdater(
        ingestor=recorder,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
    ).run(force=True)
    return recorder.edges


def _heritage(edges: list[_Edge], source: str) -> set[tuple[str, str, str]]:
    return {
        (e.rel, e.label, e.target)
        for e in edges
        if e.source == source and e.rel in (_IMPLEMENTS, _INHERITS)
    }


def _exact_calls(edges: list[_Edge], source: str) -> set[str]:
    return {
        e.target
        for e in edges
        if e.source == source and e.rel == _CALLS and e.resolution == _EXACT
    }


def _overrides(edges: list[_Edge], source: str) -> set[str]:
    return {e.target for e in edges if e.source == source and e.rel == _OVERRIDES}


# --- a namespace member names only what the barrel exports ----------------

ROUTER_TS = """\
export interface Router { route(path: string): void }
export class Svc { go(): number { return 1 } }
"""

# Issue scenario: the barrel imports `Router` (and `Svc`) for its own use.
PRIVATE_IMPORT_BARREL_TS = """\
import { Router, Svc } from './router'
export function make(r: Router): Svc { return new Svc() }
"""

NAMESPACE_USER_TS = """\
import * as r from './barrel'
export class X implements r.Router { route(path: string): void {} }
export class Sub extends r.Svc { go(): number { return super.go() } }
"""

_UNEXPORTED_BARRELS = {
    "private-import": {
        "router.ts": ROUTER_TS,
        "barrel.ts": PRIVATE_IMPORT_BARREL_TS,
    },
    # `export *` passes on what `mid` exports; `mid` only imports them.
    "star-of-a-private-import": {
        "router.ts": ROUTER_TS,
        "mid.ts": PRIVATE_IMPORT_BARREL_TS,
        "barrel.ts": "export * from './mid'\n",
    },
    # Declared in the namespace's own module, but never exported.
    "own-private-declaration": {
        "barrel.ts": (
            "interface Router { route(path: string): void }\n"
            "class Svc { go(): number { return 1 } }\n"
            "export function make(r: Router): Svc { return new Svc() }\n"
        ),
    },
}


@pytest.mark.parametrize(
    "files", list(_UNEXPORTED_BARRELS.values()), ids=list(_UNEXPORTED_BARRELS)
)
def test_a_name_the_barrel_does_not_export_is_not_a_namespace_member(
    tmp_path: Path, files: dict[str, str]
) -> None:
    edges = _index(tmp_path, {**files, "user.ts": NAMESPACE_USER_TS})
    assert _heritage(edges, "user.X") == {(_IMPLEMENTS, _EXTERNAL, "r.Router")}, edges
    assert _heritage(edges, "user.Sub") == {(_INHERITS, _EXTERNAL, "r.Svc")}, edges
    # A first-party base would have its methods taken as overridden.
    assert not _overrides(edges, "user.X.route"), edges
    assert not _overrides(edges, "user.Sub.go"), edges


_EXPORTING_BARRELS = {
    "explicit-re-export": "export { Router, Svc } from './router'\n",
    "star": "export * from './router'\n",
}


@pytest.mark.parametrize(
    "barrel", list(_EXPORTING_BARRELS.values()), ids=list(_EXPORTING_BARRELS)
)
def test_a_name_the_barrel_exports_is_still_a_namespace_member(
    tmp_path: Path, barrel: str
) -> None:
    edges = _index(
        tmp_path,
        {"router.ts": ROUTER_TS, "barrel.ts": barrel, "user.ts": NAMESPACE_USER_TS},
    )
    assert _heritage(edges, "user.X") == {(_IMPLEMENTS, _INTERFACE, "router.Router")}, (
        edges
    )
    assert _heritage(edges, "user.Sub") == {(_INHERITS, _CLASS, "router.Svc")}, edges
    assert _overrides(edges, "user.X.route") == {"router.Router.route"}, edges


# The call resolver's type lookup took the same detour: `Svc` imported from a
# barrel that only imports it typed `s`, and `s.go()` bound exactly.
TYPED_USER_TS = """\
import { Svc } from './barrel'
export function use(): number { const s = new Svc(); return s.go() }
"""


def test_a_receiver_typed_by_barrel_export_visibility(tmp_path: Path) -> None:
    unexported = _index(
        tmp_path / "unexported",
        {
            "router.ts": ROUTER_TS,
            "barrel.ts": PRIVATE_IMPORT_BARREL_TS,
            "user.ts": TYPED_USER_TS,
        },
    )
    assert "router.Svc.go" not in _exact_calls(unexported, "user.use"), unexported

    exported = _index(
        tmp_path / "exported",
        {
            "router.ts": ROUTER_TS,
            "barrel.ts": "export { Router, Svc } from './router'\n",
            "user.ts": TYPED_USER_TS,
        },
    )
    assert _exact_calls(exported, "user.use") == {"router.Svc.go"}, exported

    own_decl = _index(
        tmp_path / "own_decl",
        {"barrel.ts": ROUTER_TS, "user.ts": NAMESPACE_USER_TS},
    )
    assert _heritage(own_decl, "user.X") == {(_IMPLEMENTS, _INTERFACE, "barrel.Router")}
    assert _heritage(own_decl, "user.Sub") == {(_INHERITS, _CLASS, "barrel.Svc")}


# A CommonJS barrel's `module.exports = { Svc }` is its export table: the
# walk follows the published name to the binding the barrel `require`s.
COMMONJS_FILES = {
    "svc.js": "class Svc { go() { return 1 } }\nmodule.exports = { Svc }\n",
    "barrel.js": "const { Svc } = require('./svc')\nmodule.exports = { Svc }\n",
    "user.js": (
        "const { Svc } = require('./barrel')\n"
        "const r = require('./barrel')\n"
        "function use() { const s = new Svc(); return s.go() }\n"
        "class Sub extends r.Svc { run() { return this.go() } }\n"
        "module.exports = { use, Sub }\n"
    ),
}

_REQUIRE_SVC = "const { Svc } = require('./svc')\n"

_LOAD_TIME_PUBLICATIONS = {
    "statement": f"{_REQUIRE_SVC}module.exports = {{ Svc }}\n",
    "object-assign": f"{_REQUIRE_SVC}Object.assign(module.exports, {{ Svc }})\n",
    "iife": f"{_REQUIRE_SVC};(function () {{ module.exports = {{ Svc }} }})()\n",
    "exports-reattached": (
        f"{_REQUIRE_SVC}module.exports = {{}}\nexports = module.exports\n"
        "exports.Svc = Svc\n"
    ),
}


@pytest.mark.parametrize(
    "barrel",
    list(_LOAD_TIME_PUBLICATIONS.values()),
    ids=list(_LOAD_TIME_PUBLICATIONS),
)
def test_a_commonjs_barrel_is_still_followed(tmp_path: Path, barrel: str) -> None:
    edges = _index(tmp_path, {**COMMONJS_FILES, "barrel.js": barrel})
    assert _heritage(edges, "user.Sub") == {(_INHERITS, _CLASS, "svc.Svc")}, edges
    assert _exact_calls(edges, "user.use") == {"svc.Svc.go"}, edges


SHADOW_USER_JS = (
    "const r = require('./barrel')\n"
    "const { Public } = require('./barrel')\n"
    "class Sub extends r.Public { run() { return this.go() } }\n"
    "function use() { const p = new Public(); return p.go() }\n"
    "module.exports = { Sub, use }\n"
)

_SHADOWING_BARRELS = {
    "iife-parameter": (
        f"{_REQUIRE_SVC};(function (Svc) {{ exports.Public = Svc }})"
        "(class Other {})\n"
    ),
    "block-const": (
        f"{_REQUIRE_SVC}if (Svc) {{ const Svc = class Other {{}}; "
        "exports.Public = Svc }\n"
    ),
    "shadowed-exports": (
        f"{_REQUIRE_SVC};(function (exports) {{ exports.Public = Svc }})({{}})\n"
    ),
}


@pytest.mark.parametrize(
    "barrel", list(_SHADOWING_BARRELS.values()), ids=list(_SHADOWING_BARRELS)
)
def test_a_name_a_scope_shadows_is_not_the_module_binding(
    tmp_path: Path, barrel: str
) -> None:
    edges = _index(
        tmp_path,
        {
            **COMMONJS_FILES,
            "barrel.js": barrel,
            "user.js": SHADOW_USER_JS,
        },
    )
    assert _heritage(edges, "user.Sub") == {(_INHERITS, _EXTERNAL, "r.Public")}, edges
    assert not _exact_calls(edges, "user.use"), edges


def test_unshadowed_and_unmodelled_commonjs_publications(tmp_path: Path) -> None:
    # A closed block does not shadow an outer require binding.
    unshadowed = _index(
        tmp_path / "unshadowed",
        {
            **COMMONJS_FILES,
            "barrel.js": (
                f"{_REQUIRE_SVC};(() => {{ {{ const Svc = 0; }} "
                "exports.Public = Svc; })();\n"
            ),
            "user.js": SHADOW_USER_JS,
        },
    )
    assert _heritage(unshadowed, "user.Sub") == {(_INHERITS, _CLASS, "svc.Svc")}
    assert _exact_calls(unshadowed, "user.use") == {"svc.Svc.go"}

    # Callback / conditional writes are outside the modelled subset.
    for name, body in (
        (
            "callback",
            f"{_REQUIRE_SVC}setTimeout(() => {{ module.exports = {{ Svc }} }})\n",
        ),
        ("if_branch", f"{_REQUIRE_SVC}if (Svc) {{ module.exports = {{ Svc }} }}\n"),
    ):
        edges = _index(tmp_path / name, {**COMMONJS_FILES, "barrel.js": body})
        assert _heritage(edges, "user.Sub") == {(_INHERITS, _EXTERNAL, "r.Svc")}, name
        assert "svc.Svc.go" not in _exact_calls(edges, "user.use"), name


CJS_LIB_JS = (
    "class Public { go() { return 1 } }\n"
    "class Hidden { go() { return 2 } }\n"
    "module.exports = { Public, Hidden }\n"
)

CJS_PUBLIC_HIDDEN_USER_JS = (
    "const r = require('./barrel')\n"
    "const { Public, Hidden } = require('./barrel')\n"
    "class P extends r.Public { run() { return this.go() } }\n"
    "class H extends r.Hidden { run() { return this.go() } }\n"
    "function usePublic() { const p = new Public(); return p.go() }\n"
    "function useHidden() { const h = new Hidden(); return h.go() }\n"
    "module.exports = { P, H, usePublic, useHidden }\n"
)

_REQUIRE_LIB = "const { Public, Hidden } = require('./lib')\n"

_PUBLISHING_BARRELS = {
    "object-literal": (
        "barrel.js",
        f"{_REQUIRE_LIB}const check = (x) => x instanceof Hidden\n"
        "module.exports = { Public, check }\n",
    ),
    "exports-member-before-a-replacement": (
        "barrel.js",
        f"{_REQUIRE_LIB}exports.Hidden = Hidden\nmodule.exports = {{ Public }}\n",
    ),
    "export-assignment": (
        "barrel.ts",
        "import { Public, Hidden } from './lib'\nexport = { Public }\n",
    ),
}


@pytest.mark.parametrize(
    "barrel", list(_PUBLISHING_BARRELS.values()), ids=list(_PUBLISHING_BARRELS)
)
def test_a_commonjs_barrel_passes_on_only_the_names_it_publishes(
    tmp_path: Path, barrel: tuple[str, str]
) -> None:
    name, body = barrel
    edges = _index(
        tmp_path,
        {"lib.js": CJS_LIB_JS, name: body, "user.js": CJS_PUBLIC_HIDDEN_USER_JS},
    )
    assert _heritage(edges, "user.P") == {(_INHERITS, _CLASS, "lib.Public")}, edges
    assert _exact_calls(edges, "user.usePublic") == {"lib.Public.go"}, edges
    assert _heritage(edges, "user.H") == {(_INHERITS, _EXTERNAL, "r.Hidden")}, edges
    assert "lib.Hidden.go" not in _exact_calls(edges, "user.useHidden"), edges


def test_opaque_and_typescript_commonjs_barrels(tmp_path: Path) -> None:
    # Opaque re-exports publish no per-member binding.
    opaque = _index(
        tmp_path / "opaque",
        {
            "lib.js": CJS_LIB_JS,
            "barrel.js": "module.exports = require('./lib')\n",
            "user.js": CJS_PUBLIC_HIDDEN_USER_JS,
        },
    )
    assert _heritage(opaque, "user.P") == {(_INHERITS, _EXTERNAL, "r.Public")}
    assert _heritage(opaque, "user.H") == {(_INHERITS, _EXTERNAL, "r.Hidden")}

    # TS module with type-only imports/exports and `module.exports` is CJS.
    ts_user = (
        "import * as r from './barrel'\n"
        "import { Svc } from './barrel'\n"
        "export class Sub extends r.Svc { run(): number { return this.go() } }\n"
        "export function use(): number { const s = new Svc(); return s.go() }\n"
    )
    base_ts = {
        "svc.ts": "export class Svc { go(): number { return 1 } }\n",
        "types.ts": "export interface T { x: number }\n",
        "user.ts": ts_user,
    }
    ts_cjs = _index(
        tmp_path / "ts_cjs",
        {
            **base_ts,
            "barrel.ts": (
                "import type { T } from './types'\n"
                "const { Svc } = require('./svc')\nmodule.exports = { Svc }\n"
            ),
        },
    )
    assert _heritage(ts_cjs, "user.Sub") == {(_INHERITS, _CLASS, "svc.Svc")}
    assert _exact_calls(ts_cjs, "user.use") == {"svc.Svc.go"}

    # ES value export beside module.exports keeps ES export table semantics.
    es_mixed = _index(
        tmp_path / "es_mixed",
        {
            **base_ts,
            "barrel.ts": (
                "export const version = 1\nconst { Svc } = require('./svc')\n"
                "module.exports = { Svc }\n"
            ),
        },
    )
    assert _heritage(es_mixed, "user.Sub") == {(_INHERITS, _EXTERNAL, "r.Svc")}
    assert "svc.Svc.go" not in _exact_calls(es_mixed, "user.use")


_PUBLISHED_HEADER = "const { A, B, C, a, b, h, p, r, x, y, S } = require('./m');\n"


def test_commonjs_module_and_binding_analysis_matrix() -> None:
    parser = load_parsers()[0][cs.SupportedLanguage.TS]

    cjs_cases = [
        ("module.exports = { Svc }\n", True),
        ("exports.Svc = Svc\n", True),
        ("Object.assign(module.exports, { Svc })\n", True),
        ("(function () { exports.Svc = Svc }).call(this)\n", True),
        ("export = { Svc }\n", True),
        ("export type { T } from './t'\nmodule.exports = {}\n", True),
        ("setTimeout(() => { module.exports = { Svc } })\n", False),
        ("(function (exports) { exports.Svc = Svc })({})\n", False),
        ("exports = { Svc }\n", False),
        ("console.log('module.exports')\n", False),
        ("export const v = 1\nmodule.exports = {}\n", False),
        ("export { type T, U }\nmodule.exports = {}\n", False),
    ]
    for source, expected in cjs_cases:
        assert (
            is_commonjs_module(parser.parse(source.encode()).root_node) is expected
        ), source
        # The edit tools ask the Rust engine.
        assert is_commonjs(source, cs.SupportedLanguage.TS) is expected, source

    binding_cases = [
        ("module.exports = { A, B: x, 'C': y }\n", {"A": "A", "B": "x", "C": "y"}),
        ("exports.X = y\n", {"X": "y"}),
        (
            "Object.assign(module.exports, { A, B: x }, { C })\n",
            {"A": "A", "B": "x", "C": "C"},
        ),
        ("module.exports = require('./x')\n", {}),
        ("exports.Hidden = h\nmodule.exports = { A }\n", {"A": "A"}),
        ("module.exports = {}\nexports = module.exports\nexports.A = a\n", {"A": "a"}),
        ("exports = {}\nexports.X = x\n", {}),
        ("(function (S) { exports.P = S })(o)\n", {}),
        ("(() => { { const S = 0 } exports.P = S })()\n", {"P": "S"}),
        ("exports.A = a\nif (ok) { exports.B = b }\n", {}),
        ("exports.A = a\ndelete exports.A\n", {}),
        ("exports.A = a\nif (require.main === module) { a() }\n", {"A": "a"}),
    ]
    for source, expected in binding_cases:
        root = parser.parse((_PUBLISHED_HEADER + source).encode()).root_node
        found = commonjs_export_bindings(root)
        assert {name: b.binding for name, b in found.items()} == expected, source

    certainty_cases = [
        ("const { K } = require('./k')\nexports.P = K\n", {"P": ("K", True)}),
        ("class K {}\nexports.P = K\n", {"P": ("K", False)}),
        (
            "class K {}\nfunction later() { const { K } = require('./o') }\n"
            "module.exports = { P: K }\n",
            {},
        ),
        ("var K = 1\nvar K = 2\nexports.P = K\n", {}),
        ("exports.P = undeclared\n", {}),
    ]
    for source, expected in certainty_cases:
        found = commonjs_export_bindings(parser.parse(source.encode()).root_node)
        assert {
            name: (b.binding, b.imported) for name, b in found.items()
        } == expected, source


# --- a module reached by two star paths is walked on each ------------------

BASE_TS = "export class Base { go(): number { return 1 } }\n"

STAR_USER_TS = """\
import { Base } from './index'
import * as r from './index'
export class Sub extends Base { run(): number { return this.go() } }
export class NsSub extends r.Base { run(): number { return this.go() } }
export function use(): number { const b = new Base(); return b.go() }
"""

SHARED_STAR_FILES = {
    "impl.ts": BASE_TS,
    "other.ts": BASE_TS,
    "mid.ts": "export * from './impl'\n",
    "a.ts": "export * from './mid'\nexport * from './other'\n",
    "b.ts": "export * from './mid'\n",
    "index.ts": "export * from './a'\nexport * from './b'\n",
    "user.ts": STAR_USER_TS,
}


def test_a_star_path_through_a_shared_module_keeps_its_export(
    tmp_path: Path,
) -> None:
    edges = _index(tmp_path, SHARED_STAR_FILES)
    for child in ("user.Sub", "user.NsSub"):
        assert _heritage(edges, child) == {(_INHERITS, _CLASS, "impl.Base")}, edges
    for caller in ("user.use", "user.Sub.run", "user.NsSub.run"):
        assert _exact_calls(edges, caller) == {"impl.Base.go"}, (caller, edges)


def _first_party_bases(edges: list[_Edge]) -> set[str]:
    return {
        e.target
        for e in edges
        if e.source in ("user.Sub", "user.NsSub")
        and e.rel == _INHERITS
        and e.label != _EXTERNAL
    }


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(
            {
                "index.ts": "export * from './a'\nexport * from './impl'\n",
                "a.ts": "export * from './index'\n",
            },
            {"impl.Base"},
            id="cycle-still-resolves",
        ),
        pytest.param(
            {
                "index.ts": "export * from './a'\nexport * from './b'\n",
                "a.ts": "export * from './impl'\n",
                "b.ts": "export * from './other'\n",
            },
            set(),
            id="two-exported-targets-stay-ambiguous",
        ),
        pytest.param(
            {
                "index.ts": "export * from './a'\nexport * from './b'\n",
                "a.ts": "export * from './hidden'\nexport * from './mid'\n",
                "b.ts": "export * from './mid'\n",
                "hidden.ts": (
                    "class Base { go(): number { return 3 } }\nexport const z = 1\n"
                ),
                "mid.ts": "export * from './impl'\n",
            },
            {"impl.Base"},
            id="a-private-definition-is-still-ignored",
        ),
    ],
)
def test_star_paths_keep_their_rules(
    tmp_path: Path, files: dict[str, str], expected: set[str]
) -> None:
    edges = _index(
        tmp_path,
        {"impl.ts": BASE_TS, "other.ts": BASE_TS, "user.ts": STAR_USER_TS, **files},
    )
    assert _first_party_bases(edges) == expected, edges


def _stars(*modules: str) -> dict[str, str]:
    return {f"{cs.GLOB_ALL}{module}": module for module in modules}


class _CountingRegistry(FunctionRegistryTrie):
    def __init__(self, *qns: str) -> None:
        super().__init__()
        for qn in qns:
            self[qn] = NodeType.CLASS
        self.lookups = 0

    def __contains__(self, qualified_name: str) -> bool:
        self.lookups += 1
        return super().__contains__(qualified_name)


def test_layered_shared_reexports_memoize_per_module() -> None:
    # Twenty layers of diamond star-exports reach the bottom along 2**20 paths;
    # both language-neutral and JS-specific walks settle each module once.
    layers = 20
    mapping: dict[str, dict[str, str]] = {"p.index": _stars("p.l0a", "p.l0b")}
    for layer in range(layers):
        below = (
            _stars(f"p.l{layer + 1}a", f"p.l{layer + 1}b")
            if layer + 1 < layers
            else _stars("p.impl")
        )
        mapping[f"p.l{layer}a"] = below
        mapping[f"p.l{layer}b"] = below

    reg_generic = _CountingRegistry("p.impl.Base")
    assert follow_reexports("p.index.Base", mapping, reg_generic) == "p.impl.Base"
    assert reg_generic.lookups < 50 * layers

    reg_js = _CountingRegistry("p.impl.Base")
    modules = set(mapping) | {"p.impl"}
    paths = {module: Path(f"{module}.ts") for module in modules}
    assert (
        follow_js_reexports("p.index.Base", mapping, {}, paths, reg_js) == "p.impl.Base"
    )
    assert reg_js.lookups < 50 * layers

    # Published CJS binding resolution vs unexported binding.
    reg_pub = _CountingRegistry("p.impl.Base", "p.impl.Other")
    imports = {"p.index": {"Impl": "p.impl.Base", "Other": "p.impl.Other"}}
    exports = {"p.index": {"Base": JsExport("p.index.Impl", local=True)}}
    pub_paths = {m: Path(f"{m}.ts") for m in ("p.index", "p.impl")}
    assert (
        follow_js_reexports("p.index.Base", imports, exports, pub_paths, reg_pub)
        == "p.impl.Base"
    )
    assert (
        follow_js_reexports("p.index.Other", imports, exports, pub_paths, reg_pub)
        == "p.index.Other"
    )


@pytest.mark.parametrize(
    ("last_layer", "expected"),
    [
        pytest.param(("p.l0",), "p.l0.Base", id="defined_nowhere"),
        pytest.param(("p.l0", "p.impl"), "p.impl.Base", id="defined_below"),
    ],
)
def test_converging_barrels_behind_a_back_edge_are_walked_once_each(
    last_layer: tuple[str, ...], expected: str
) -> None:
    # Each layer stars two barrels that both star the next, and the last
    # layer stars the first again. Every barrel's walk meets `p.l0` on the
    # path, and a walk a cycle cut was never remembered, so each barrel was
    # walked again on each of the 2**layers paths reaching it (review on
    # #4012).
    layers = 16
    imports: dict[str, dict[str, str]] = {}
    for layer in range(layers):
        imports[f"p.l{layer}"] = _stars(f"p.l{layer}a", f"p.l{layer}b")
        imports[f"p.l{layer}a"] = _stars(f"p.l{layer + 1}")
        imports[f"p.l{layer}b"] = _stars(f"p.l{layer + 1}")
    imports[f"p.l{layers}"] = _stars(*last_layer)
    registry = _CountingRegistry("p.impl.Base")
    paths = {module: Path(f"{module}.ts") for module in (*imports, "p.impl")}
    assert follow_js_reexports("p.l0.Base", imports, {}, paths, registry) == expected
    assert registry.lookups < 50 * layers, registry.lookups
