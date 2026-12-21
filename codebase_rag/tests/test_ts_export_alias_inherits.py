"""Issue #2894: a TS/JS class extending an export-renamed base inherits from it."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

INHERITS = cs.RelationshipType.INHERITS.value
CALLS = cs.RelationshipType.CALLS.value

ISSUE_FILES = {
    "base.ts": (
        'export class Vehicle { move(): string { return "go"; } }\n'
        'class Animal { speak(): string { return "..."; } }\n'
        "export { Animal as AnimalBase };\n"
    ),
    "app.ts": (
        'import { Vehicle } from "./base";\n'
        'import { AnimalBase } from "./base";\n'
        "class Car extends Vehicle { }\n"
        "class Dog extends AnimalBase { }\n"
        "const c = new Car(); c.move();\n"
        "const d = new Dog(); d.speak();\n"
    ),
}

HONO_FILES = {
    "src/hono-base.ts": (
        "class Hono {\n"
        "  onError(handler: string): Hono { return this; }\n"
        "  mount(path: string): Hono { return this; }\n"
        "}\nexport { Hono as HonoBase };\n"
    ),
    "src/hono.ts": 'import { HonoBase } from "./hono-base";\nexport class Hono extends HonoBase { }\n',
    "src/app.ts": (
        'import { Hono } from "./hono";\n'
        'export function build() { const app = new Hono(); app.onError("e"); return app.mount("/v1"); }\n'
    ),
}

CHAIN_FILES = {
    "zoo/base.js": "class Animal { speak() { return 1; } }\nexport { Animal as AnimalBase };\n",
    "zoo/index.js": 'export { AnimalBase as Beast } from "./base.js";\n',
    "cat.js": (
        'import { Beast } from "./zoo/index.js";\n'
        "export class Cat extends Beast { }\n"
        "export function purr() { return new Cat().speak(); }\n"
    ),
}

NEGATIVE_FILES = {
    "lib.ts": (
        "const LIMIT = 3;\nexport { LIMIT as Limit };\n"
        "class Engine { start(): number { return 1; } }\nexport { Engine };\n"
    ),
    "use.ts": (
        'import { Limit, Engine as EngineBase } from "./lib";\n'
        'import { Missing } from "./lib";\n'
        "export class NotAClass extends Limit { }\n"
        "export class Car extends EngineBase { }\n"
        "export class Ghost extends Missing { }\n"
    ),
}


def _index(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.TS not in parsers or cs.SupportedLanguage.JS not in parsers:
        pytest.skip("javascript/typescript parsers not available")
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=root.name,
    ).run(force=True)
    return store


def _edges(store: _StatefulIngestor, rel_type: str) -> set[tuple[str, str]]:
    return {
        (str(edge[1]), str(edge[4]))
        for edge in store.keyed_edges
        if edge[2] == rel_type
    }


def test_export_aliased_base_inherits_and_dispatches_across_hono_and_barrels(
    tmp_path: Path,
) -> None:
    zoo = _index(tmp_path / "zoo", ISSUE_FILES)
    assert {
        ("zoo.app.Dog", "zoo.base.Animal"),
        ("zoo.app.Car", "zoo.base.Vehicle"),
    } <= _edges(zoo, INHERITS)
    assert {
        ("zoo.app", "zoo.base.Animal.speak"),
        ("zoo.app", "zoo.base.Vehicle.move"),
    } <= _edges(zoo, CALLS)

    hono = _index(tmp_path / "hono", HONO_FILES)
    assert ("hono.src.hono.Hono", "hono.src.hono-base.Hono") in _edges(hono, INHERITS)
    hono_calls = _edges(hono, CALLS)
    assert ("hono.src.app.build", "hono.src.hono-base.Hono.onError") in hono_calls
    assert ("hono.src.app.build", "hono.src.hono-base.Hono.mount") in hono_calls

    pets = _index(tmp_path / "pets", CHAIN_FILES)
    assert ("pets.cat.Cat", "pets.zoo.base.Animal") in _edges(pets, INHERITS)
    assert ("pets.cat.purr", "pets.zoo.base.Animal.speak") in _edges(pets, CALLS)


def test_only_a_class_behind_the_alias_is_a_base(tmp_path: Path) -> None:
    inherits = _edges(_index(tmp_path / "neg", NEGATIVE_FILES), INHERITS)
    assert not {
        p for c, p in inherits if c == "neg.use.NotAClass" and p.startswith("neg.")
    }
    assert not {p for c, p in inherits if c == "neg.use.Ghost" and p.startswith("neg.")}
    assert ("neg.use.Car", "neg.lib.Engine") in inherits
