from __future__ import annotations

from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

# Issue #2535: external JSX namespace member tags (`<Prim.Item>`) must not bind
# unrelated first-party symbols or type-only nodes, while first-party namespaces,
# tsconfig aliases, plain/class components, and non-JSX namespace calls keep linking.

REFERENCES = cs.RelationshipType.REFERENCES.value
CALLS = cs.RelationshipType.CALLS.value

UNRELATED = (
    "interface Item { id: number }\n"
    "export interface Thing { a: number }\n"
    "export function Root(): Item { return { id: 1 }; }\n"
    "export function Panel() {}\n"
    "export function Fragment() {}\n"
)


class _Edge(NamedTuple):
    source: str
    rel: str
    target_label: str
    target: str
    resolution: str | None


def _edges(
    tmp_path: Path, name: str, files: dict[str, str], lang_key: str
) -> list[_Edge]:
    parsers, queries = load_parsers()
    if lang_key not in parsers:
        pytest.skip(f"{lang_key} parser not available")
    repo = tmp_path / name / "proj"
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(ingestor=mock, repo_path=repo, parsers=parsers, queries=queries).run()
    edges: list[_Edge] = []
    for call in mock.ensure_relationship_batch.call_args_list:
        props = call.kwargs.get("properties") or {}
        resolution = props.get(cs.KEY_RESOLUTION)
        edges.append(
            _Edge(
                call.args[0][2],
                str(call.args[1]),
                str(call.args[2][0]),
                call.args[2][2],
                str(resolution) if resolution is not None else None,
            )
        )
    return edges


def _refs_from(edges: list[_Edge], source: str) -> list[_Edge]:
    return [e for e in edges if e.rel == REFERENCES and e.source == source]


def test_external_jsx_namespace_and_type_only_tags_bind_nothing(tmp_path: Path) -> None:
    tsx_edges = _edges(
        tmp_path,
        "ext_tsx",
        {
            "src/Menu.tsx": (
                'import * as Prim from "@radix-ui/react-accordion";\n'
                'import Def from "some-lib";\n'
                'import { Dialog } from "@headlessui/react";\n'
                'import * as React from "react";\n'
                'export function Menu() { return <Prim.Root type="s"><Prim.Item value="a">A</Prim.Item></Prim.Root>; }\n'
                "export function DefV() { return <Def.Root />; }\n"
                "export function DlgV() { return <Dialog.Panel />; }\n"
                "export function ReactV() { return <React.Fragment />; }\n"
                "export function TypeOnly() { return <Thing />; }\n"
            ),
            "scripts/report.ts": UNRELATED,
        },
        "tsx",
    )
    for fn in ("Menu", "DefV", "DlgV", "ReactV"):
        assert _refs_from(tsx_edges, f"proj.src.Menu.{fn}") == [], fn
    type_refs = _refs_from(tsx_edges, "proj.src.Menu.TypeOnly")
    assert all(
        e.target_label not in (cs.NodeLabel.INTERFACE, cs.NodeLabel.TYPE)
        for e in type_refs
    )

    jsx_edges = _edges(
        tmp_path,
        "ext_jsx",
        {
            "src/View.jsx": 'const UI = require("ui-lib");\nexport function View() { return <UI.Panel />; }\n',
            "scripts/report.js": "export function Panel() {}\n",
        },
        "javascript",
    )
    assert _refs_from(jsx_edges, "proj.src.View.View") == []


def test_first_party_tsconfig_plain_and_class_jsx_tags_resolve(tmp_path: Path) -> None:
    edges = _edges(
        tmp_path,
        "first_party",
        {
            "tsconfig.json": '{"compilerOptions":{"baseUrl":".","paths":{"@/*":["src/*"]}}}',
            "src/widgets.tsx": "export function Item() { return <li />; }\n",
            "src/components/ui.tsx": "export function Button() { return <b />; }\n",
            "src/card.tsx": "export class Card { render() { return <div>x</div> } }\n",
            "scripts/report.ts": UNRELATED + "export function Item() {}\n",
            "src/View.tsx": (
                'import * as Ns from "./widgets";\n'
                'import { Item } from "./widgets";\n'
                'import * as UI from "@/components/ui";\n'
                'import { Card } from "./card";\n'
                "export function ViaNs() { return <Ns.Item />; }\n"
                "export function ViaAlias() { return <UI.Button />; }\n"
                "export function ViaPlain() { return <Item />; }\n"
                "export function ViaClass() { return <Card />; }\n"
            ),
        },
        "tsx",
    )
    assert [
        (e.target, e.resolution) for e in _refs_from(edges, "proj.src.View.ViaNs")
    ] == [("proj.src.widgets.Item", cs.EdgeResolution.EXACT.value)]
    assert [e.target for e in _refs_from(edges, "proj.src.View.ViaAlias")] == [
        "proj.src.components.ui.Button"
    ]
    assert [
        (e.target, e.resolution) for e in _refs_from(edges, "proj.src.View.ViaPlain")
    ] == [("proj.src.widgets.Item", cs.EdgeResolution.EXACT.value)]
    assert [
        (e.target_label, e.target) for e in _refs_from(edges, "proj.src.View.ViaClass")
    ] == [(cs.NodeLabel.CLASS.value, "proj.src.card.Card")]


def test_namespace_member_calls_keep_todays_behaviour(tmp_path: Path) -> None:
    edges = _edges(
        tmp_path,
        "calls",
        {
            "src/calls.ts": (
                'import * as Prim from "@radix-ui/react-accordion";\n'
                'import * as Ns from "./widgets";\n'
                "export function external() { return Prim.Item(); }\n"
                "export function firstParty() { return Ns.Item(); }\n"
            ),
            "src/widgets.ts": "export function Item() { return 1; }\n",
            "scripts/report.ts": UNRELATED,
        },
        "typescript",
    )
    assert [
        e
        for e in edges
        if e.source == "proj.src.calls.external" and e.rel in (CALLS, REFERENCES)
    ] == []
    assert [
        (e.rel, e.target)
        for e in edges
        if e.source == "proj.src.calls.firstParty" and e.rel == CALLS
    ] == [(CALLS, "proj.src.widgets.Item")]
