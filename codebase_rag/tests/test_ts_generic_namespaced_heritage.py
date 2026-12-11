# A TypeScript heritage clause produced an edge only when it named a bare
# identifier (issue #2560). `class TrieRouter<T> implements Router<T>` names a
# `generic_type`, `interface CachedStore<K, V> extends Store<K, V>` likewise,
# and `implements r.Plain` after `import * as r` names a
# `nested_type_identifier`: all three were skipped, so the graph held no
# IMPLEMENTS/INHERITS edge for them and `cgr graph implementors` on a generic
# interface (hono's `Router<T>`, six implementors) answered [].
from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _capture, _StatefulIngestor

_PROJECT = "proj"
_IMPLEMENTS = cs.RelationshipType.IMPLEMENTS.value
_INHERITS = cs.RelationshipType.INHERITS.value
_CLASS = cs.NodeLabel.CLASS.value
_INTERFACE = cs.NodeLabel.INTERFACE.value
_EXTERNAL = cs.NodeLabel.EXTERNAL_MODULE.value

ROUTER_TS = """\
export interface Router<T> { add(path: string, handler: T): void }
export interface Plain { run(): void }
export class Base { go(): void {} }
export class GBase<T> { go(): void {} }
"""

TYPE_IMPORT_TS = """\
import type { Router, Plain } from '../router'
export class TypeImportGeneric<T> implements Router<T> { add(p: string, h: T): void {} }
export class TypeImportPlain implements Plain { run(): void {} }
"""

VALUE_IMPORT_TS = """\
import { Router, Plain } from '../router'
export class ValueImportGeneric<T> implements Router<T> { add(p: string, h: T): void {} }
export class ValueImportPlain implements Plain { run(): void {} }
"""

INLINE_TYPE_IMPORT_TS = """\
import { type Router } from '../router'
export class InlineTypeImportGeneric<T> implements Router<T> { add(p: string, h: T): void {} }
"""

NAMESPACE_IMPORT_TS = """\
import * as r from '../router'
export class NamespacedPlain implements r.Plain { run(): void {} }
export class NamespacedGeneric<T> implements r.Router<T> { add(p: string, h: T): void {} }
export class Both<T> implements r.Plain, r.Router<T> { run(): void {} add(p: string, h: T): void {} }
export interface NamespacedChild extends r.Plain { more(): void }
export interface NamespacedGenericChild<T> extends r.Router<T> { more(): void }
export class NsExtends extends r.Base { go(): void {} }
export class NsGenericExtends extends r.GBase<string> { go(): void {} }
"""

BASE_TS = """\
export class Base<T> { describe(): string { return 'base' } }
export class GenericChild extends Base<string> { describe(): string { return 'child' } }
export interface Store<K, V> { get(k: K): V | undefined }
export interface CachedStore<K, V> extends Store<K, V> { clear(): void }
export interface Named { name(): string }
export interface Labeled extends Named { label(): string }
export interface Mixed<K> extends Named, Store<K, string> { mixed(): void }
"""

LOCAL_NAMESPACE_TS = """\
namespace ns {
  export interface Shape { area(): number }
  export interface Box<T> { value(): T }
}
export class Square implements ns.Shape { area(): number { return 1 } }
export class NumberBox implements ns.Box<number> { value(): number { return 1 } }
export interface Solid extends ns.Shape { volume(): number }
"""


def _heritage(root: Path) -> set[tuple[str, str, str, str, str]]:
    # The module-scoped fixtures index through here before the per-test
    # grammar skip hook is installed, so a base install must skip here.
    if cs.SupportedLanguage.TS not in load_parsers()[0]:
        pytest.skip("typescript parser not available")
    prefix = f"{_PROJECT}{cs.SEPARATOR_DOT}"
    return {
        (
            from_label,
            str(from_qn).removeprefix(prefix),
            rel,
            to_label,
            str(to_qn).removeprefix(prefix),
        )
        for from_label, from_qn, rel, to_label, to_qn in _capture(root, _PROJECT).rels
        if rel in (_IMPLEMENTS, _INHERITS)
    }


def _write(root: Path, files: dict[str, str]) -> Path:
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return root


@pytest.fixture(scope="module", params=[".ts", ".tsx"])
def issue_edges(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> set[tuple[str, str, str, str, str]]:
    ext = request.param
    root = _write(
        tmp_path_factory.mktemp("issue2560"),
        {
            f"src/router{ext}": ROUTER_TS,
            f"src/impl/a{ext}": TYPE_IMPORT_TS,
            f"src/impl/b{ext}": VALUE_IMPORT_TS,
            f"src/impl/c{ext}": INLINE_TYPE_IMPORT_TS,
            f"src/impl/d{ext}": NAMESPACE_IMPORT_TS,
            f"src/base{ext}": BASE_TS,
            f"src/shapes{ext}": LOCAL_NAMESPACE_TS,
        },
    )
    return _heritage(root)


def test_generic_and_namespaced_heritage_records_edges(
    issue_edges: set[tuple[str, str, str, str, str]],
) -> None:
    expected = {
        (
            _CLASS,
            "src.impl.a.TypeImportGeneric",
            _IMPLEMENTS,
            _INTERFACE,
            "src.router.Router",
        ),
        (
            _CLASS,
            "src.impl.b.ValueImportGeneric",
            _IMPLEMENTS,
            _INTERFACE,
            "src.router.Router",
        ),
        (
            _CLASS,
            "src.impl.c.InlineTypeImportGeneric",
            _IMPLEMENTS,
            _INTERFACE,
            "src.router.Router",
        ),
        (
            _CLASS,
            "src.impl.a.TypeImportPlain",
            _IMPLEMENTS,
            _INTERFACE,
            "src.router.Plain",
        ),
        (
            _CLASS,
            "src.impl.b.ValueImportPlain",
            _IMPLEMENTS,
            _INTERFACE,
            "src.router.Plain",
        ),
        (
            _CLASS,
            "src.impl.d.NamespacedPlain",
            _IMPLEMENTS,
            _INTERFACE,
            "src.router.Plain",
        ),
        (
            _CLASS,
            "src.impl.d.NamespacedGeneric",
            _IMPLEMENTS,
            _INTERFACE,
            "src.router.Router",
        ),
        (_CLASS, "src.impl.d.Both", _IMPLEMENTS, _INTERFACE, "src.router.Plain"),
        (_CLASS, "src.impl.d.Both", _IMPLEMENTS, _INTERFACE, "src.router.Router"),
        (
            _INTERFACE,
            "src.impl.d.NamespacedChild",
            _INHERITS,
            _INTERFACE,
            "src.router.Plain",
        ),
        (
            _INTERFACE,
            "src.impl.d.NamespacedGenericChild",
            _INHERITS,
            _INTERFACE,
            "src.router.Router",
        ),
        (_CLASS, "src.impl.d.NsExtends", _INHERITS, _CLASS, "src.router.Base"),
        (_CLASS, "src.impl.d.NsGenericExtends", _INHERITS, _CLASS, "src.router.GBase"),
        (_INTERFACE, "src.base.CachedStore", _INHERITS, _INTERFACE, "src.base.Store"),
        (_CLASS, "src.base.GenericChild", _INHERITS, _CLASS, "src.base.Base"),
        (_INTERFACE, "src.base.Labeled", _INHERITS, _INTERFACE, "src.base.Named"),
    }
    assert expected <= issue_edges, sorted(expected - issue_edges)

    mixed = {(to, rel) for _fl, f, rel, _tl, to in issue_edges if f == "src.base.Mixed"}
    assert mixed == {("src.base.Named", _INHERITS), ("src.base.Store", _INHERITS)}

    for child, rel, target in (
        ("src.shapes.Square", _IMPLEMENTS, "src.shapes.ns.Shape"),
        ("src.shapes.NumberBox", _IMPLEMENTS, "src.shapes.ns.Box"),
        ("src.shapes.Solid", _INHERITS, "src.shapes.ns.Shape"),
    ):
        assert {(r, to) for _fl, f, r, _tl, to in issue_edges if f == child} == {
            (rel, target)
        }


TYPE_ARGUMENT_TS = """\
export interface Named { name(): string }
export interface Store<K, V> { get(k: K): V | undefined }
export interface Holder<T> { held(): T }
export class Keeper implements Holder<Named> { held(): Named { return { name: () => '' } } }
export interface Shelf extends Store<string, Named> { shelve(): void }
export class Deep implements Holder<Store<string, Named>> { held(): Store<string, Named> { return { get: () => undefined } } }
"""


def test_type_arguments_are_not_heritage(tmp_path: Path) -> None:
    edges = _heritage(_write(tmp_path, {"t.ts": TYPE_ARGUMENT_TS}))
    assert edges == {
        (_CLASS, "t.Keeper", _IMPLEMENTS, _INTERFACE, "t.Holder"),
        (_INTERFACE, "t.Shelf", _INHERITS, _INTERFACE, "t.Store"),
        (_CLASS, "t.Deep", _IMPLEMENTS, _INTERFACE, "t.Holder"),
    }, sorted(edges)


DECOY_TS = """\
export interface Other { run(): void }
"""

NAMESPACE_MISS_TS = """\
import * as r from './router'
export class Miss implements r.Other { run(): void {} }
export interface MissChild extends r.Other { more(): void }
"""

REACT_TSX = """\
import React from 'react'
export interface CardProps extends React.HTMLAttributes<HTMLDivElement> { title: string }
export class Card extends React.Component<CardProps> { render() { return null } }
"""


def test_missing_namespace_member_and_external_default_heritage(tmp_path: Path) -> None:
    edges = _heritage(
        _write(
            tmp_path,
            {
                "router.ts": ROUTER_TS,
                "decoy.ts": DECOY_TS,
                "miss.ts": NAMESPACE_MISS_TS,
                "card.tsx": REACT_TSX,
            },
        )
    )
    assert not {e for e in edges if e[4] == "decoy.Other"}, sorted(edges)
    assert not {
        e for e in edges if e[3] in (_CLASS, _INTERFACE) and e[1].startswith("miss.")
    }
    assert (_CLASS, "card.Card", _INHERITS, _EXTERNAL, "React.Component") in edges
    assert (
        _INTERFACE,
        "card.CardProps",
        _INHERITS,
        _EXTERNAL,
        "React.HTMLAttributes",
    ) in edges


BARREL_INDEX_TS = """\
export { Router, Plain } from './router'
export { Plain as Basic } from './router'
export { Base } from './api'
"""

BARREL_API_TS = """\
export { Base } from './router'
"""

BARREL_USER_TS = """\
import * as r from '../index'
export class Generic<T> implements r.Router<T> { add(p: string, h: T): void {} }
export class Bare implements r.Plain { run(): void {} }
export class Aliased implements r.Basic { run(): void {} }
export interface Child extends r.Plain { more(): void }
export class Chained extends r.Base { go(): void {} }
"""


def test_namespace_member_of_explicit_barrel_follows_or_stays_external(
    tmp_path: Path,
) -> None:
    barrel_edges = _heritage(
        _write(
            tmp_path / "ok",
            {
                "src/router.ts": ROUTER_TS,
                "src/api.ts": BARREL_API_TS,
                "src/index.ts": BARREL_INDEX_TS,
                "src/impl/user.ts": BARREL_USER_TS,
            },
        )
    )
    for child, rel, target in (
        ("Generic", _IMPLEMENTS, (_INTERFACE, "src.router.Router")),
        ("Bare", _IMPLEMENTS, (_INTERFACE, "src.router.Plain")),
        ("Aliased", _IMPLEMENTS, (_INTERFACE, "src.router.Plain")),
        ("Child", _INHERITS, (_INTERFACE, "src.router.Plain")),
        ("Chained", _INHERITS, (_CLASS, "src.router.Base")),
    ):
        targets = {
            (tl, to)
            for _fl, f, r, tl, to in barrel_edges
            if f == f"src.impl.user.{child}" and r == rel
        }
        assert targets == {target}, (child, sorted(barrel_edges))

    miss_edges = _heritage(
        _write(
            tmp_path / "miss",
            {
                "router.ts": ROUTER_TS,
                "index.ts": "export { Plain } from './router'\n",
                "user.ts": (
                    "import * as r from './index'\n"
                    "export class Missing<T> implements r.Router<T> { add(p: string, h: T): void {} }\n"
                ),
            },
        )
    )
    assert {e for e in miss_edges if e[1] == "user.Missing"} == {
        (_CLASS, "user.Missing", _IMPLEMENTS, _EXTERNAL, "r.Router")
    }


STAR_USER_TS = """\
import * as r from '../index'
export class StarGeneric<T> implements r.Router<T> { add(p: string, h: T): void {} }
export interface StarChild extends r.Plain { more(): void }
export class StarBase extends r.Base { go(): void {} }
"""


def test_namespace_member_of_multi_hop_star_barrel_binds_declaration(
    tmp_path: Path,
) -> None:
    edges = _heritage(
        _write(
            tmp_path,
            {
                "src/router.ts": ROUTER_TS,
                "src/api.ts": "export * from './router'\n",
                "src/index.ts": "export * from './api'\n",
                "src/impl/user.ts": STAR_USER_TS,
            },
        )
    )
    user = {(f, r, tl, to) for _fl, f, r, tl, to in edges if f.startswith("src.impl.")}
    assert user == {
        ("src.impl.user.StarGeneric", _IMPLEMENTS, _INTERFACE, "src.router.Router"),
        ("src.impl.user.StarChild", _INHERITS, _INTERFACE, "src.router.Plain"),
        ("src.impl.user.StarBase", _INHERITS, _CLASS, "src.router.Base"),
    }, sorted(edges)


STAR_MISS_USER_TS = """\
import * as r from './index'
export class Missing<T> implements r.Router<T> { add(p: string, h: T): void {} }
"""


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (
            {
                "router.ts": ROUTER_TS,
                "other.ts": DECOY_TS,
                "index.ts": "export * from './other'\n",
            },
            (_CLASS, "user.Missing", _IMPLEMENTS, _EXTERNAL, "r.Router"),
        ),
        (
            {
                "a.ts": ROUTER_TS,
                "b.ts": ROUTER_TS,
                "index.ts": "export * from './a'\nexport * from './b'\n",
            },
            (_CLASS, "user.Missing", _IMPLEMENTS, _EXTERNAL, "r.Router"),
        ),
        (
            {
                "a.ts": ROUTER_TS,
                "b.ts": ROUTER_TS,
                "index.ts": "export * from './a'\nexport { Router } from './b'\n",
            },
            (_CLASS, "user.Missing", _IMPLEMENTS, _INTERFACE, "b.Router"),
        ),
    ],
    ids=["absent-in-star", "ambiguous-two-stars", "explicit-outranks-star"],
)
def test_star_barrel_conflict_and_precedence_rules(
    tmp_path: Path, files: dict[str, str], expected: tuple[str, str, str, str, str]
) -> None:
    edges = _heritage(_write(tmp_path, {**files, "user.ts": STAR_MISS_USER_TS}))
    assert {e for e in edges if e[1] == "user.Missing"} == {expected}, sorted(edges)


PRIVATE_ROUTER_TS = """\
interface Router<T> { add(path: string, handler: T): void }
class Base { go(): void {} }
export interface Other { run(): void }
"""

EXPORTED_ROUTER_TS = """\
export interface Router<T> { add(path: string, handler: T): void }
class Base { go(): void {} }
export { Base }
"""

PRIVATE_STAR_USER_TS = """\
import * as r from './index'
export class Impl<T> implements r.Router<T> { add(p: string, h: T): void {} }
export class Sub extends r.Base { go(): void {} }
"""

TWO_STARS_INDEX_TS = "export * from './a'\nexport * from './b'\n"


def _user_heritage(edges: set[tuple[str, str, str, str, str]]) -> set[tuple[str, ...]]:
    return {(f, r, tl, to) for _fl, f, r, tl, to in edges if f.startswith("user.")}


_EXPORTED_SOURCE_EDGES = {
    ("user.Impl", _IMPLEMENTS, _INTERFACE, "b.Router"),
    ("user.Sub", _INHERITS, _CLASS, "b.Base"),
}


def test_private_star_declarations_excluded_on_clean_and_incremental_runs(
    tmp_path: Path,
) -> None:
    # Private-only star source exposes nothing first-party.
    private_only = _heritage(
        _write(
            tmp_path / "priv",
            {
                "a.ts": PRIVATE_ROUTER_TS,
                "index.ts": "export * from './a'\n",
                "user.ts": PRIVATE_STAR_USER_TS,
            },
        )
    )
    assert _user_heritage(private_only) == {
        ("user.Impl", _IMPLEMENTS, _EXTERNAL, "r.Router"),
        ("user.Sub", _INHERITS, _EXTERNAL, "r.Base"),
    }

    # Private declaration beside exported star source resolves cleanly on both
    # full and incremental re-index.
    root = _write(
        tmp_path / "inc",
        {
            "a.ts": PRIVATE_ROUTER_TS,
            "b.ts": EXPORTED_ROUTER_TS,
            "index.ts": TWO_STARS_INDEX_TS,
            "user.ts": PRIVATE_STAR_USER_TS,
        },
    )
    store = _StatefulIngestor()
    parsers, queries = load_parsers()

    def run(force: bool) -> None:
        GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
        ).run(force=force)

    run(True)
    prefix = f"{_PROJECT}{cs.SEPARATOR_DOT}"
    clean_edges = {
        (fl, str(f).removeprefix(prefix), r, tl, str(t).removeprefix(prefix))
        for fl, f, r, tl, t in store.edges
        if r in (_IMPLEMENTS, _INHERITS)
    }
    assert _user_heritage(clean_edges) == _EXPORTED_SOURCE_EDGES

    (root / "index.ts").write_text(f"{TWO_STARS_INDEX_TS}// touched\n")
    (root / "user.ts").write_text(f"{PRIVATE_STAR_USER_TS}// touched\n")
    run(False)
    inc_edges = {
        (fl, str(f).removeprefix(prefix), r, tl, str(t).removeprefix(prefix))
        for fl, f, r, tl, t in store.edges
        if r in (_IMPLEMENTS, _INHERITS)
    }
    assert _user_heritage(inc_edges) == _EXPORTED_SOURCE_EDGES
