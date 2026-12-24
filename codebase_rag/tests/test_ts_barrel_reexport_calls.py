"""Issue #2464: a call through a TS/JS barrel's re-export binds exactly.

Barrel files (`index.ts`) are how TS/JS libraries expose their API. A call
through a renamed re-export (`export { add as plus } from`) or a default
re-export (`export { default as times } from`) got no CALLS edge, because the
importer's map named the barrel (`lib.plus`), where nothing is registered, and
the name-only fallback found no `plus` anywhere. A plain named re-export
(`export { x } from`), `export *` and a direct default import got only a
`heuristic` edge from that fallback, which `cgr rename` refuses to rewrite
through. The re-export itself names the definition, so each of these binds
`exact` when the chain of barrels leads to exactly one definition.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_query
from codebase_rag.editing.rename import Renamer, RenameRefused, rename
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.tests.test_rename_op import RecordedGraph
from evals.cgr_graph import _StatefulIngestor

EXACT = cs.EdgeResolution.EXACT.value
CALLS = cs.RelationshipType.CALLS.value

# The issue's layout, verbatim.
ISSUE_FILES = {
    "src/lib/math/add.ts": (
        "export function add(a: number, b: number): number {\n  return a + b;\n}\n"
    ),
    "src/lib/math/mul.ts": (
        "export default function mul(a: number, b: number): number {\n"
        "  return a * b;\n}\n"
    ),
    "src/lib/math/index.ts": (
        'export * from "./add";\nexport { default as times } from "./mul";\n'
    ),
    "src/lib/index.ts": (
        'export * as math from "./math";\nexport { add as plus } from "./math/add";\n'
    ),
    "src/app/main.ts": (
        'import { add, times } from "../lib/math";\n'
        'import { math, plus } from "../lib";\n'
        'import mul from "../lib/math/mul";\n'
        "\n"
        "export function run(): number {\n"
        "  return add(1, 2) + times(2, 3) + math.add(4, 5) + plus(6, 7) + mul(8, 9);\n"
        "}\n"
    ),
}
ISSUE_ADD = "barrel.src.lib.math.add.add"
ISSUE_MUL = "barrel.src.lib.math.mul.mul"

# The issue comment's layout: a plain named re-export, and the forms that
# already resolved beside it.
COMMENT_FILES = {
    "src/lib/util.ts": (
        "export function formatPrice(cents: number): string {\n"
        "  return `$${(cents / 100).toFixed(2)}`;\n}\n"
    ),
    "src/lib/index.ts": 'export { formatPrice } from "./util";\n',
    "src/app.ts": (
        'import { formatPrice } from "./lib";\n\n'
        "export function show(): string {\n  return formatPrice(7);\n}\n"
    ),
    "src/alias.ts": (
        'import { formatPrice as fp } from "./lib";\n\n'
        "export function short(): string {\n  return fp(1);\n}\n"
    ),
    "src/cart.ts": (
        'import { formatPrice } from "./lib/util";\n'
        'import * as u from "./lib/util";\n\n'
        "export function total(): string {\n"
        "  return formatPrice(10) + u.formatPrice(2);\n}\n"
    ),
}
FORMAT_PRICE = "shop.src.lib.util.formatPrice"

# Barrels of barrels: an alias of an alias, a default re-exported twice, and
# a star of a star, each three hops from the definition.
CHAIN_FILES = {
    "src/core/scale.ts": (
        "export function scale(n: number): number {\n  return n * 2;\n}\n\n"
        "export default function shift(n: number): number {\n  return n + 1;\n}\n"
    ),
    "src/core/index.ts": (
        'export * from "./scale";\nexport { default as nudge } from "./scale";\n'
    ),
    "src/api/index.ts": (
        'export { scale as resize, nudge } from "../core";\nexport * from "../core";\n'
    ),
    "src/index.ts": (
        'export { resize as grow } from "./api";\nexport { nudge as bump } from "./api";\n'
    ),
    "src/use.ts": (
        'import { grow, bump } from ".";\n'
        'import { scale, resize } from "./api";\n\n'
        "export function use(): number {\n"
        "  return grow(1) + bump(2) + scale(3) + resize(4);\n}\n"
    ),
}
CHAIN_SCALE = "chain.src.core.scale.scale"
CHAIN_SHIFT = "chain.src.core.scale.shift"

# A barrel that imports and then exports (no `from` on the export), and a
# module exporting its own definitions under another name.
LOCAL_FILES = {
    "src/text/pad.ts": (
        "export function pad(s: string): string {\n  return ` ${s}`;\n}\n\n"
        "function trim(s: string): string {\n  return s.trim();\n}\n\n"
        "export { trim as strip };\n\n"
        "function upper(s: string): string {\n  return s.toUpperCase();\n}\n\n"
        "export default upper;\n"
    ),
    "src/text/index.ts": (
        'import { pad } from "./pad";\n'
        'import upper, { strip } from "./pad";\n\n'
        "export { pad as leftPad, strip, upper as shout };\n"
    ),
    "src/main.ts": (
        'import { leftPad, strip, shout } from "./text";\n'
        'import { strip as clean } from "./text/pad";\n\n'
        "export function main(): string {\n"
        '  return leftPad("a") + strip(" b ") + shout("c") + clean("d");\n}\n'
    ),
}
LOCAL_PAD = "local.src.text.pad.pad"
LOCAL_TRIM = "local.src.text.pad.trim"
LOCAL_UPPER = "local.src.text.pad.upper"

# What must stay unbound: two star sources exporting one name, a default a
# star does not carry, and a cycle of stars. `private/index.ts` imports `dup`
# for its own use and exports another `dup` through `export *`.
NEGATIVE_FILES = {
    "src/a.ts": (
        "export function dup(): number {\n  return 1;\n}\n\n"
        "export function onlyA(): number {\n  return 2;\n}\n"
    ),
    "src/b.ts": (
        "export function dup(): number {\n  return 3;\n}\n\n"
        "export default function bdef(): number {\n  return 4;\n}\n"
    ),
    "src/c.ts": "export function other(): number {\n  return 5;\n}\n",
    "src/stars/index.ts": 'export * from "../a";\nexport * from "../b";\n',
    "src/pick/index.ts": (
        'export * from "../a";\nexport { other as dup } from "../c";\n'
    ),
    "src/loop1.ts": 'export * from "./loop2";\n',
    "src/loop2.ts": 'export * from "./loop1";\n',
    "src/d.ts": "export function dup(): number {\n  return 6;\n}\n",
    "src/private/index.ts": (
        'import { dup } from "../a";\n\nexport * from "../d";\n\n'
        "export function viaA(): number {\n  return dup();\n}\n"
    ),
    "src/neg.ts": (
        'import { dup, onlyA } from "./stars";\n'
        'import starDefault from "./stars";\n'
        'import { dup as picked } from "./pick";\n'
        'import { ghost } from "./loop1";\n'
        'import { dup as hidden } from "./private";\n\n'
        "export function neg(): number {\n"
        "  return dup() + onlyA() + starDefault() + picked() + ghost() + hidden();\n}\n"
    ),
}


def _run(root: Path, files: dict[str, str]) -> tuple[GraphUpdater, _StatefulIngestor]:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.TS not in parsers:
        pytest.skip("typescript parser not available")
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=root.name,
    )
    updater.run(force=True)
    return updater, store


# The React barrel shape: a default-exported component re-exported under its
# own name, constructed through the barrel and through a default import.
WIDGET_FILES = {
    "src/widget.ts": (
        "export default class Widget {\n  draw(): number {\n    return 1;\n  }\n}\n"
    ),
    "src/kit/index.ts": 'export { default as Widget } from "../widget";\n',
    "src/app.ts": (
        'import Widget from "./widget";\n\n'
        "export function make() {\n  return new Widget();\n}\n"
    ),
    "src/app2.ts": (
        'import { Widget } from "./kit";\n\n'
        "export function make2() {\n  return new Widget();\n}\n"
    ),
}


def _index(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    return _run(root, files)[1]


def _calls(store: _StatefulIngestor, caller: str) -> dict[int, tuple[str, str]]:
    """The CALLS edges out of `caller`, by call column: (target, resolution)."""
    out: dict[int, tuple[str, str]] = {}
    for edge in store.keyed_edges:
        if edge[1] != caller or edge[2] != CALLS:
            continue
        props = store.props_for(edge)
        col = props.get(cs.KEY_COL)
        assert isinstance(col, int), props
        out[col] = (str(edge[4]), str(props.get(cs.KEY_RESOLUTION)))
    return out


@pytest.fixture(scope="module")
def issue_store(tmp_path_factory: pytest.TempPathFactory) -> _StatefulIngestor:
    return _index(tmp_path_factory.mktemp("issue") / "barrel", ISSUE_FILES)


@pytest.fixture(scope="module")
def comment_store(tmp_path_factory: pytest.TempPathFactory) -> _StatefulIngestor:
    return _index(tmp_path_factory.mktemp("comment") / "shop", COMMENT_FILES)


@pytest.fixture(scope="module")
def chain_store(tmp_path_factory: pytest.TempPathFactory) -> _StatefulIngestor:
    return _index(tmp_path_factory.mktemp("chain") / "chain", CHAIN_FILES)


@pytest.fixture(scope="module")
def local_store(tmp_path_factory: pytest.TempPathFactory) -> _StatefulIngestor:
    return _index(tmp_path_factory.mktemp("local") / "local", LOCAL_FILES)


@pytest.fixture(scope="module")
def negative_store(tmp_path_factory: pytest.TempPathFactory) -> _StatefulIngestor:
    return _index(tmp_path_factory.mktemp("negative") / "neg", NEGATIVE_FILES)


# --- the issue's table ----------------------------------------------------------


def test_issue_barrel_calls_and_importers_bind_exact(
    issue_store: _StatefulIngestor,
) -> None:
    calls = _calls(issue_store, "barrel.src.app.main.run")
    for col, target in (
        (9, ISSUE_ADD),
        (21, ISSUE_MUL),
        (40, ISSUE_ADD),
        (52, ISSUE_ADD),
        (65, ISSUE_MUL),
    ):
        assert calls.get(col) == (target, EXACT), (col, calls)
    assert sorted(col for col, (target, _) in calls.items() if target == ISSUE_MUL) == [
        21,
        65,
    ]


def test_barrel_export_maps_record_bindings_and_skip_unnamed(tmp_path: Path) -> None:
    updater, _store = _run(tmp_path / "maps", {**ISSUE_FILES, **LOCAL_FILES})
    imports = updater.factory.import_processor.import_mapping
    assert imports["maps.src.lib.math.index"] == {
        "*maps.src.lib.math.add": "maps.src.lib.math.add",
        "times": "maps.src.lib.math.mul.default",
    }
    exports = updater.factory.import_processor.js_export_bindings
    assert exports["maps.src.lib.math.index"] == {
        "times": ("maps.src.lib.math.mul.default", False)
    }
    assert exports["maps.src.lib.index"] == {
        "math": ("maps.src.lib.math.index", False),
        "plus": ("maps.src.lib.math.add.add", False),
    }
    assert exports["maps.src.text.pad"] == {
        "pad": ("maps.src.text.pad.pad", True),
        "strip": ("maps.src.text.pad.trim", True),
        "default": ("maps.src.text.pad.upper", True),
    }

    unnamed_files = {
        "src/anon.ts": "export default function () {\n  return 1;\n}\n",
        "src/expr.ts": "const base = 40;\n\nexport default base + 2;\n",
        "src/blank.ts": 'export { gone } from "";\n',
        "src/listed.ts": (
            "function first(): number { return 1; }\n"
            "function last(): number { return 2; }\n"
            "export { first, /* removed */ last as final };\n"
        ),
    }
    u2, _ = _run(tmp_path / "unnamed", unnamed_files)
    ex2 = u2.factory.import_processor.js_export_bindings
    assert "unnamed.src.anon" not in ex2
    assert "unnamed.src.expr" not in ex2
    assert "unnamed.src.blank" not in ex2
    assert ex2["unnamed.src.listed"] == {
        "first": ("unnamed.src.listed.first", True),
        "final": ("unnamed.src.listed.last", True),
    }


def _imports(store: _StatefulIngestor) -> set[tuple[str, str]]:
    return {
        (str(edge[1]), str(edge[4]))
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.IMPORTS.value
    }


def test_named_chain_and_local_reexports_and_star_imports(
    issue_store: _StatefulIngestor,
    comment_store: _StatefulIngestor,
    chain_store: _StatefulIngestor,
    local_store: _StatefulIngestor,
) -> None:
    assert _calls(comment_store, "shop.src.app.show").get(9) == (FORMAT_PRICE, EXACT)
    assert _calls(comment_store, "shop.src.alias.short").get(9) == (FORMAT_PRICE, EXACT)
    cart_calls = _calls(comment_store, "shop.src.cart.total")
    assert cart_calls.get(9) == (FORMAT_PRICE, EXACT)
    assert cart_calls.get(29) == (FORMAT_PRICE, EXACT)

    chain_calls = _calls(chain_store, "chain.src.use.use")
    for col, target in (
        (9, CHAIN_SCALE),
        (19, CHAIN_SHIFT),
        (29, CHAIN_SCALE),
        (40, CHAIN_SCALE),
    ):
        assert chain_calls.get(col) == (target, EXACT), (col, chain_calls)

    local_calls = _calls(local_store, "local.src.main.main")
    for col, target in (
        (9, LOCAL_PAD),
        (24, LOCAL_TRIM),
        (39, LOCAL_UPPER),
        (52, LOCAL_TRIM),
    ):
        assert local_calls.get(col) == (target, EXACT), (col, local_calls)

    assert ("barrel.src.lib.math.index", "barrel.src.lib.math.add") in _imports(
        issue_store
    )
    assert {
        ("chain.src.api.index", "chain.src.core.index"),
        ("chain.src.core.index", "chain.src.core.scale"),
    } <= _imports(chain_store)
    for store in (issue_store, chain_store):
        assert all(s != t for s, t in _imports(store))


def test_negative_star_conflicts_defaults_private_imports_and_cycles(
    negative_store: _StatefulIngestor,
) -> None:
    calls = _calls(negative_store, "neg.src.neg.neg")
    assert calls.get(9, (None, None))[1] != EXACT, calls
    assert calls.get(17) == ("neg.src.a.onlyA", EXACT), calls
    assert 27 not in calls
    assert "neg.src.b.bdef" not in {t for t, _ in calls.values()}
    assert calls.get(43) == ("neg.src.c.other", EXACT), calls
    assert 54 not in calls, calls
    assert calls.get(64) == ("neg.src.d.dup", EXACT), calls
    assert _calls(negative_store, "neg.src.private.index.viaA") == {
        9: ("neg.src.a.dup", EXACT)
    }


def _rename_graph(root: Path, files: dict[str, str], mock: MagicMock) -> RecordedGraph:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    updater = create_and_run_updater(root, mock)
    graph = RecordedGraph(mock, updater.project_name)
    graph.root_path = str(root.resolve())
    return graph


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


def test_a_rename_through_a_named_reexport_needs_no_allow_heuristic(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    graph = _rename_graph(temp_repo, COMMENT_FILES, mock_ingestor)
    report = rename(
        temp_repo,
        graph.fetch_all,
        graph.project,
        f"{graph.project}.src.lib.util.formatPrice",
        "formatMoney",
    )
    assert report.applied, report.message
    assert _read(temp_repo, "src/lib/util.ts").startswith(
        "export function formatMoney(cents: number)"
    )
    assert (
        _read(temp_repo, "src/lib/index.ts")
        == 'export { formatMoney } from "./util";\n'
    )
    assert "return formatMoney(7);" in _read(temp_repo, "src/app.ts")
    alias = _read(temp_repo, "src/alias.ts")
    assert alias.startswith('import { formatMoney as fp } from "./lib";\n')
    assert "return fp(1);" in alias


def test_default_reexport_and_require_bindings_keep_importer_names(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    d1 = temp_repo / "d1"
    g1 = _rename_graph(d1, ISSUE_FILES, MagicMock())
    before_main = _read(d1, "src/app/main.ts")
    r1 = rename(
        d1, g1.fetch_all, g1.project, f"{g1.project}.src.lib.math.mul.mul", "product"
    )
    assert r1.applied, r1.message
    assert _read(d1, "src/lib/math/mul.ts").startswith(
        "export default function product("
    )
    assert _read(d1, "src/app/main.ts") == before_main

    d2 = temp_repo / "d2"
    g2 = _rename_graph(d2, WIDGET_FILES, MagicMock())
    r2 = rename(
        d2, g2.fetch_all, g2.project, f"{g2.project}.src.widget.Widget", "Gadget"
    )
    assert r2.applied, r2.message
    assert _read(d2, "src/widget.ts").startswith("export default class Gadget {")
    assert _read(d2, "src/app2.ts") == WIDGET_FILES["src/app2.ts"]

    d3 = temp_repo / "d3"
    cjs_files = {
        "src/mul.js": "module.exports = function mul(a, b) {\n  return a * b;\n};\n",
        "src/app.js": (
            'const mul = require("./mul");\n\n'
            "function run() {\n  return mul(2, 3);\n}\n\nmodule.exports = { run };\n"
        ),
    }
    g3 = _rename_graph(d3, cjs_files, mock_ingestor)
    r3 = rename(d3, g3.fetch_all, g3.project, f"{g3.project}.src.mul.mul", "product")
    assert r3.applied, r3.message
    assert "function product(a, b)" in _read(d3, "src/mul.js")
    assert _read(d3, "src/app.js") == cjs_files["src/app.js"]


def test_a_call_through_a_star_barrel_refuses_even_with_allow_heuristic(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    graph = _rename_graph(temp_repo, ISSUE_FILES, mock_ingestor)
    before = {rel: _read(temp_repo, rel) for rel in ISSUE_FILES}
    with pytest.raises(RenameRefused) as refused:
        rename(
            temp_repo,
            graph.fetch_all,
            graph.project,
            f"{graph.project}.src.lib.math.add.add",
            "sum",
            allow_heuristic=True,
        )
    assert "src/lib/math/index.ts" in str(refused.value)
    assert [(s.path, s.line, s.col, s.resolution) for s in refused.value.ambiguous] == [
        ("src/app/main.ts", 6, 9, cs.RENAME_SITE_STAR_REEXPORT)
    ]
    assert {rel: _read(temp_repo, rel) for rel in ISSUE_FILES} == before


def _chain_files(c_barrel: str) -> dict[str, str]:
    return {
        "src/a.ts": "export function foo(): number {\n  return 1;\n}\n",
        "src/b/index.ts": 'export { foo } from "../a";\n',
        "src/c/index.ts": c_barrel,
        "src/app.ts": (
            'import { foo } from "./c";\n\n'
            "export function run(): number {\n  return foo();\n}\n"
        ),
    }


def test_named_chain_renames_and_star_after_named_refuses(
    temp_repo: Path,
) -> None:
    d_named = temp_repo / "named"
    g_named = _rename_graph(
        d_named, _chain_files('export { foo } from "../b";\n'), MagicMock()
    )
    report = rename(
        d_named,
        g_named.fetch_all,
        g_named.project,
        f"{g_named.project}.src.a.foo",
        "bar",
    )
    assert report.applied, report.message
    assert _read(d_named, "src/b/index.ts") == 'export { bar } from "../a";\n'
    assert _read(d_named, "src/c/index.ts") == 'export { bar } from "../b";\n'
    assert "return bar();" in _read(d_named, "src/app.ts")

    d_star = temp_repo / "star"
    star_files = _chain_files('export * from "../b";\n')
    g_star = _rename_graph(d_star, star_files, MagicMock())
    with pytest.raises(RenameRefused) as refused:
        rename(
            d_star,
            g_star.fetch_all,
            g_star.project,
            f"{g_star.project}.src.a.foo",
            "bar",
            allow_heuristic=True,
        )
    assert "src/c/index.ts" in str(refused.value)
    assert [(s.path, s.resolution) for s in refused.value.ambiguous] == [
        ("src/app.ts", cs.RENAME_SITE_STAR_REEXPORT)
    ]


def _importer(
    module: str, path: str | None, alias: str | None, imported_name: str | None
) -> graph_query.ImporterRow:
    return graph_query.ImporterRow(
        module=module,
        path=path,
        line=1,
        col=0,
        end_line=1,
        end_col=1,
        alias=alias,
        imported_name=imported_name,
    )


STAR = cs.IMPORTED_NAME_WILDCARD

STAR_WALK_IMPORTERS = {
    "p.a": [
        _importer("p.b", "src/b.ts", None, STAR),
        _importer("p.c", "src/c.ts", None, STAR),
        _importer("p.direct", "src/direct.ts", "foo", "foo"),
    ],
    "p.b": [
        _importer("p.d", "src/d.ts", None, STAR),
        _importer("p.wrong", "src/wrong.ts", "bar", "bar"),
    ],
    "p.c": [
        _importer("p.d", "src/d.ts", None, STAR),
        _importer("p.ghost", None, "foo", "foo"),
        _importer("p.near", "src/near.ts", "foo", "foo"),
    ],
    "p.d": [_importer("p.app", "src/app.ts", "foo", "foo")],
    "p.direct": [_importer("p.e", "src/e.ts", None, STAR)],
    "p.e": [_importer("p.late", "src/late.ts", "foo", "foo")],
    "p.ghost": [_importer("p.haunted", "src/haunted.ts", "foo", "foo")],
    "p.wrong": [_importer("p.astray", "src/astray.ts", "foo", "foo")],
}


def test_the_star_walk_binds_each_consumer_to_its_first_star_barrel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def importers(
        _fetch_all: object, _project: str, source: str
    ) -> list[graph_query.ImporterRow]:
        asked.append(source)
        return STAR_WALK_IMPORTERS.get(source, [])

    monkeypatch.setattr(graph_query, "importers", importers)
    bound = Renamer(tmp_path, MagicMock(), "p")._js_star_bound("p.a", "foo")
    assert bound == {
        "src/near.ts": "src/c.ts",
        "src/app.ts": "src/c.ts",
        "src/late.ts": "src/e.ts",
    }
    assert sorted(asked) == [
        "p.a",
        "p.app",
        "p.b",
        "p.c",
        "p.d",
        "p.direct",
        "p.e",
        "p.late",
        "p.near",
    ]


def _reexport_from_no_module(source: str) -> dict[str, str]:
    return {
        "lib/a.ts": "export function B(): number {\n  return 1;\n}\n",
        "barrel.ts": (
            'import { B as A } from "./lib/a";\n'
            f'export {{ A }} from "{source}";\n\n'
            "export function own(): number {\n  return A();\n}\n"
        ),
        "app.ts": (
            'import { A } from "./barrel";\n\n'
            "export function run(): number {\n  return A();\n}\n"
        ),
    }


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("..", id="climbs-out-of-the-project"),
        pytest.param("", id="empty-specifier"),
    ],
)
def test_a_reexport_from_no_module_does_not_export_the_same_named_import(
    tmp_path: Path, source: str
) -> None:
    updater, store = _run(tmp_path / "shadow", _reexport_from_no_module(source))
    assert _calls(store, "shadow.app.run") == {}
    assert _calls(store, "shadow.barrel.own") == {9: ("shadow.lib.a.B", EXACT)}
    exports = updater.factory.import_processor.js_export_bindings
    assert exports["shadow.barrel"] == {"own": ("shadow.barrel.own", True)}


def test_class_and_factory_receivers_through_named_barrels(tmp_path: Path) -> None:
    files = {
        "flags/hiargs.ts": """export class HiArgs {
    haystackBuilder() { return 0 }
    static create(): HiArgs { return new HiArgs() }
}
export function makeArgs(): HiArgs { return new HiArgs() }
""",
        "flags/index.ts": "export { HiArgs, makeArgs } from './hiargs'",
        "api.ts": "export { HiArgs as Options, makeArgs as build } from './flags'",
    }
    imports = {
        "direct": "{ HiArgs, makeArgs } from './flags/hiargs'",
        "explicit": "{ HiArgs, makeArgs } from './flags/index'",
        "directory": "{ HiArgs, makeArgs } from './flags'",
        "renamed": "{ Options as HiArgs, build as makeArgs } from './api'",
    }
    for module, binding in imports.items():
        files[f"{module}.ts"] = (
            f"import {binding}\n"
            + """
export function staticCall() { return HiArgs.create() }
export function viaParam(a: HiArgs) { return a.haystackBuilder() }
export function viaNew() { const a = new HiArgs(); return a.haystackBuilder() }
export function viaFactory() { const a = makeArgs(); return a.haystackBuilder() }
"""
        )
    store = _index(tmp_path / "proj", files)
    owner = "proj.flags.hiargs.HiArgs"
    member = (f"{owner}.haystackBuilder", EXACT)
    for module in imports:
        prefix = f"proj.{module}"
        assert set(_calls(store, f"{prefix}.staticCall").values()) == {
            (f"{owner}.create", EXACT)
        }
        for caller in ("viaParam", "viaNew"):
            assert set(_calls(store, f"{prefix}.{caller}").values()) == {member}
        assert set(_calls(store, f"{prefix}.viaFactory").values()) == {
            ("proj.flags.hiargs.makeArgs", EXACT),
            member,
        }


def test_js_barrel_class_and_factory_aliases(tmp_path: Path) -> None:
    store = _index(
        tmp_path / "proj",
        {
            "lib/worker.js": """export class Worker {
    static create() { return new Worker() }
    run() { return 2 }
}
export function makeWorker() { return new Worker() }
""",
            "lib/index.js": "export { Worker as Api, makeWorker as build } from './worker'",
            "app.js": """import { Api as Job, build as make } from './lib'
export function start() { return Job.create() }
export function work() { const job = make(); return job.run() }
export function shadowClass(Job) { return Job.create() }
export function shadowFactory(make) { const job = make(); return job.run() }
""",
        },
    )
    assert set(_calls(store, "proj.app.start").values()) == {
        ("proj.lib.worker.Worker.create", EXACT)
    }
    assert set(_calls(store, "proj.app.work").values()) == {
        ("proj.lib.worker.makeWorker", EXACT),
        ("proj.lib.worker.Worker.run", EXACT),
    }
    for caller in ("shadowClass", "shadowFactory"):
        assert not _calls(store, f"proj.app.{caller}")


def test_factory_through_a_barrel_returns_a_prototype_instance(tmp_path: Path) -> None:
    store = _index(
        tmp_path / "proj",
        {
            "lib/worker.js": """function Worker() {}
Worker.prototype.run = function() { return 1 }
export function makeWorker() { return new Worker() }
""",
            "lib/index.js": "export { makeWorker as build } from './worker'",
            "app.js": """import { build } from './lib'
export function work() { const job = build(); return job.run() }
""",
            "other.js": "export class Other { run() { return 2 } }",
        },
    )
    assert set(_calls(store, "proj.app.work").values()) == {
        ("proj.lib.worker.makeWorker", EXACT),
        ("proj.lib.worker.Worker.run", EXACT),
    }


def test_shadowed_destructured_factory_does_not_reach_barrel_export(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4172: a parameter or local binding shadowing a barrel-
    # reexported destructured factory must not attribute `job.run()` to Worker.
    store = _index(
        tmp_path / "proj",
        {
            "lib/worker.js": """export class Worker {
    run() { return 2 }
}
export function makeWorker() { return { job: new Worker() } }
""",
            "lib/index.js": "export { makeWorker as make } from './worker'",
            "app.js": """import { make } from './lib'
export function unshadowed() {
    const { job } = make()
    return job.run()
}
export function shadowParam(make) {
    const { job } = make()
    return job.run()
}
export function shadowLocal() {
    const make = () => ({ job: {} })
    const { job } = make()
    return job.run()
}
""",
        },
    )
    assert set(_calls(store, "proj.app.unshadowed").values()) == {
        ("proj.lib.worker.makeWorker", EXACT),
        ("proj.lib.worker.Worker.run", EXACT),
    }
    assert not _calls(store, "proj.app.shadowParam")
    assert set(_calls(store, "proj.app.shadowLocal").values()) == {
        ("proj.app.shadowLocal.make", EXACT)
    }


def test_module_block_shadow_blocks_barrel_factory_and_destructured_return(
    tmp_path: Path,
) -> None:
    # Codex P2, PR #4172: a module-level block binding shadowing a barrel-
    # imported factory must suppress resolution of both direct and destructured
    # factory returns inside functions nested in that block, while leaving
    # functions outside the block intact.
    store = _index(
        tmp_path / "proj",
        {
            "lib/worker.js": """export class Worker {
    run() { return 2 }
}
export function makeWorker() { return new Worker() }
export function makePair() { return { job: new Worker() } }
""",
            "lib/index.js": (
                "export { makeWorker as make, makePair as pair } from './worker'"
            ),
            "app.js": """import { make, pair } from './lib'
{
    const make = () => ({ run() {} })
    const pair = () => ({ job: { run() {} } })
    function shadowedDirect() {
        const job = make()
        return job.run()
    }
    function shadowedDestructured() {
        const { job } = pair()
        return job.run()
    }
    shadowedDirect()
    shadowedDestructured()
}
export function unshadowedDirect() {
    const job = make()
    return job.run()
}
export function unshadowedDestructured() {
    const { job } = pair()
    return job.run()
}
""",
        },
    )
    assert not any(
        target == "proj.lib.worker.Worker.run" and res == EXACT
        for target, res in _calls(store, "proj.app.shadowedDirect").values()
    )
    assert not any(
        target == "proj.lib.worker.Worker.run" and res == EXACT
        for target, res in _calls(store, "proj.app.shadowedDestructured").values()
    )
    assert set(_calls(store, "proj.app.unshadowedDirect").values()) == {
        ("proj.lib.worker.makeWorker", EXACT),
        ("proj.lib.worker.Worker.run", EXACT),
    }
    assert set(_calls(store, "proj.app.unshadowedDestructured").values()) == {
        ("proj.lib.worker.makePair", EXACT),
        ("proj.lib.worker.Worker.run", EXACT),
    }


def test_barrel_factory_divergent_or_shadowed_returns_do_not_guess(
    tmp_path: Path,
) -> None:
    # CodeRabbit, PR #4172: a barrel-exported factory returning two different
    # classes across branches (`return new A()` / `return new B()` or local
    # variables) or constructing a parameter-shadowed class (`make(Worker)`)
    # must not emit an exact edge to a single class's method.
    store = _index(
        tmp_path / "proj",
        {
            "lib/impl.js": """export class Alpha {
    run() { return 1 }
}
export class Beta {
    run() { return 2 }
}
export function makeEither(flag) {
    if (flag) return new Alpha()
    return new Beta()
}
export function makeEitherLocal(flag) {
    if (flag) {
        const a = new Alpha()
        return a
    }
    const b = new Beta()
    return b
}
export function makeShadowed(Alpha) {
    return new Alpha()
}
export const makeAsyncArrow = async () => new Alpha()
export async function makeAsyncFn() {
    return new Alpha()
}
export function makeNullable(flag) {
    if (!flag) return null
    return new Alpha()
}
""",
            "lib/index.js": (
                "export { makeEither, makeEitherLocal, makeShadowed, makeAsyncArrow, makeAsyncFn, makeNullable } from './impl'"
            ),
            "app.js": """import { makeEither, makeEitherLocal, makeShadowed, makeAsyncArrow, makeAsyncFn, makeNullable } from './lib'
export function useEither(flag) {
    const h = makeEither(flag)
    return h.run()
}
export function useEitherLocal(flag) {
    const h = makeEitherLocal(flag)
    return h.run()
}
export function useShadowed(ctor) {
    const h = makeShadowed(ctor)
    return h.run()
}
export function useAsyncArrow() {
    const h = makeAsyncArrow()
    return h.run()
}
export function useAsyncFn() {
    const h = makeAsyncFn()
    return h.run()
}
export function useNullable(flag) {
    const h = makeNullable(flag)
    return h.run()
}
""",
        },
    )
    for caller in (
        "useEither",
        "useEitherLocal",
        "useShadowed",
        "useAsyncArrow",
        "useAsyncFn",
    ):
        assert not any(
            target.endswith(".run") and res == EXACT
            for target, res in _calls(store, f"proj.app.{caller}").values()
        ), (caller, _calls(store, f"proj.app.{caller}"))
    assert set(_calls(store, "proj.app.useNullable").values()) == {
        ("proj.lib.impl.makeNullable", EXACT),
        ("proj.lib.impl.Alpha.run", EXACT),
    }


def test_barrel_static_call_respects_module_level_shadow_bindings(
    tmp_path: Path,
) -> None:
    # CodeRabbit Minor, PR #4172: a module-level catch, block, or loop binding
    # shadowing an imported class must not resolve Worker.create() as an exact
    # call to the imported static method, while unshadowed top-level calls keep
    # resolving exact.
    store = _index(
        tmp_path / "proj",
        {
            "lib/worker.ts": (
                "export class Worker {\n  static create(): number { return 1 }\n}\n"
            ),
            "lib/index.ts": "export { Worker } from './worker'\n",
            "shadowed_catch.ts": (
                "import { Worker } from './lib'\n"
                "try { throw new Error('x') } catch (Worker) { Worker.create() }\n"
            ),
            "shadowed_block.ts": (
                "import { Worker } from './lib'\n"
                "{ const Worker: any = globalThis; Worker.create() }\n"
            ),
            "shadowed_loop.ts": (
                "import { Worker } from './lib'\n"
                "for (const Worker of ([] as any[])) { Worker.create() }\n"
            ),
            "unshadowed.ts": ("import { Worker } from './lib'\nWorker.create()\n"),
        },
    )
    for mod in ("shadowed_catch", "shadowed_block", "shadowed_loop"):
        assert not any(
            target == "proj.lib.worker.Worker.create" and res == EXACT
            for target, res in _calls(store, f"proj.{mod}").values()
        ), (mod, _calls(store, f"proj.{mod}"))
    assert ("proj.lib.worker.Worker.create", EXACT) in set(
        _calls(store, "proj.unshadowed").values()
    )
