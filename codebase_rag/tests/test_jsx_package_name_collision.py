from __future__ import annotations

from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

# Follow-up to issue #2535: a JSX member tag whose head is bound to a bare
# package specifier must not bind a local symbol even when the package name
# matches the project name or a local module stem.

REFERENCES = cs.RelationshipType.REFERENCES.value
LOCAL_FRAGMENT = "export function Fragment() {\n  return null;\n}\n"
BASE_URL_DOT = '{"compilerOptions":{"baseUrl":"."}}'


class _Edge(NamedTuple):
    source: str
    rel: str
    target: str
    resolution: str | None


def _refs_from(
    tmp_path: Path, project: str, files: dict[str, str], lang_key: str, source: str
) -> list[_Edge]:
    parsers, queries = load_parsers()
    if lang_key not in parsers:
        pytest.skip(f"{lang_key} parser not available")
    repo = tmp_path / project
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(ingestor=mock, repo_path=repo, parsers=parsers, queries=queries).run()
    refs: list[_Edge] = []
    for call in mock.ensure_relationship_batch.call_args_list:
        if str(call.args[1]) != REFERENCES or call.args[0][2] != source:
            continue
        props = call.kwargs.get("properties") or {}
        resolution = props.get(cs.KEY_RESOLUTION)
        refs.append(
            _Edge(
                call.args[0][2],
                str(call.args[1]),
                call.args[2][2],
                str(resolution) if resolution is not None else None,
            )
        )
    return refs


def _view(import_line: str, tag: str) -> str:
    return f"{import_line}\nexport function View() {{\n  return <{tag} />;\n}}\n"


def test_external_package_matching_project_or_local_module_binds_nothing(
    tmp_path: Path,
) -> None:
    for idx, (view_file, import_line, tag, lang_key) in enumerate(
        (
            (
                "src/View.tsx",
                'import * as React from "react";',
                "React.Fragment",
                "tsx",
            ),
            (
                "src/View.tsx",
                'import * as Runtime from "react/jsx-runtime";',
                "Runtime.Fragment",
                "tsx",
            ),
            ("src/View.tsx", 'import React from "react";', "React.Fragment", "tsx"),
            (
                "src/View.jsx",
                'const React = require("react");',
                "React.Fragment",
                "javascript",
            ),
        )
    ):
        refs = _refs_from(
            tmp_path / f"proj_{idx}",
            "react",
            {view_file: _view(import_line, tag), "src/frag.tsx": LOCAL_FRAGMENT},
            lang_key,
            "react.src.View.View",
        )
        assert refs == [], (view_file, tag, refs)

    for idx, (import_line, tag) in enumerate(
        (
            ('import * as React from "react";', "React.Fragment"),
            ('import { Fragment as F } from "react";', "F.Fragment"),
        )
    ):
        refs = _refs_from(
            tmp_path / f"mod_{idx}",
            "proj",
            {"src/View.tsx": _view(import_line, tag), "react.tsx": LOCAL_FRAGMENT},
            "tsx",
            "proj.src.View.View",
        )
        assert refs == [], (tag, refs)


def test_relative_workspace_and_tsconfig_alias_imports_still_link(
    tmp_path: Path,
) -> None:
    for idx, (project, files, source, expected) in enumerate(
        (
            (
                "react",
                {
                    "src/View.tsx": _view(
                        'import * as R from "./react";', "R.Fragment"
                    ),
                    "src/react.tsx": LOCAL_FRAGMENT,
                },
                "react.src.View.View",
                "react.src.react.Fragment",
            ),
            (
                "proj",
                {
                    "View.tsx": _view('import * as R from "./react";', "R.Fragment"),
                    "react.tsx": LOCAL_FRAGMENT,
                },
                "proj.View.View",
                "proj.react.Fragment",
            ),
        )
    ):
        refs = _refs_from(tmp_path / f"rel_{idx}", project, files, "tsx", source)
        assert [(e.target, e.resolution) for e in refs] == [
            (expected, cs.EdgeResolution.EXACT.value)
        ]

    ws_refs = _refs_from(
        tmp_path / "ws",
        "proj",
        {
            "packages/react/package.json": '{"name": "react"}',
            "packages/react/src/index.tsx": LOCAL_FRAGMENT,
            "src/View.tsx": _view('import * as React from "react";', "React.Fragment"),
        },
        "tsx",
        "proj.src.View.View",
    )
    assert [e.target for e in ws_refs] == ["proj.packages.react.src.index.Fragment"]

    alias_refs = _refs_from(
        tmp_path / "alias",
        "react",
        {
            "tsconfig.json": '{"compilerOptions":{"paths":{"react/*":["src/lib/*"]}}}',
            "src/lib/ui.tsx": LOCAL_FRAGMENT,
            "src/View.tsx": _view('import * as UI from "react/ui";', "UI.Fragment"),
        },
        "tsx",
        "react.src.View.View",
    )
    assert [e.target for e in alias_refs] == ["react.src.lib.ui.Fragment"]


def test_base_url_resolution_and_tsconfig_scoping(tmp_path: Path) -> None:
    # `baseUrl` resolves project files (even shadowing package names), and keeps missing files external.
    for idx, (files, import_line, tag, expected) in enumerate(
        (
            (
                {"widgets.tsx": "export function Card() {\n  return <b />;\n}\n"},
                'import * as Widgets from "widgets";',
                "Widgets.Card",
                ["proj.widgets.Card"],
            ),
            (
                {"react.tsx": LOCAL_FRAGMENT},
                'import * as React from "react";',
                "React.Fragment",
                ["proj.react.Fragment"],
            ),
        )
    ):
        refs = _refs_from(
            tmp_path / f"base_{idx}",
            "proj",
            {
                "tsconfig.json": BASE_URL_DOT,
                "src/View.tsx": _view(import_line, tag),
                **files,
            },
            "tsx",
            "proj.src.View.View",
        )
        assert [e.target for e in refs] == expected

    for idx, (tsconfig, project) in enumerate(
        (
            (BASE_URL_DOT, "react"),
            ('{"compilerOptions":{"baseUrl":"src"}}', "proj"),
        )
    ):
        refs = _refs_from(
            tmp_path / f"miss_{idx}",
            project,
            {
                "tsconfig.json": tsconfig,
                "src/View.tsx": _view(
                    'import * as React from "react";', "React.Fragment"
                ),
                "src/frag.tsx": LOCAL_FRAGMENT,
            },
            "tsx",
            f"{project}.src.View.View",
        )
        assert refs == []

    # Scoping: sibling app isolation, file under config, nearest config wins, inherited via extends.
    scoping_cases = [
        (
            {
                "apps/a/src/View.tsx": _view(
                    'import * as React from "react";', "React.Fragment"
                ),
                "apps/a/src/frag.tsx": LOCAL_FRAGMENT,
                "apps/b/tsconfig.json": BASE_URL_DOT,
                "apps/b/react.tsx": LOCAL_FRAGMENT,
            },
            "proj.apps.a.src.View.View",
            [],
        ),
        (
            {
                "apps/b/tsconfig.json": BASE_URL_DOT,
                "apps/b/widgets.tsx": "export function Card() {\n  return <b />;\n}\n",
                "apps/b/src/View.tsx": _view(
                    'import * as Widgets from "widgets";', "Widgets.Card"
                ),
            },
            "proj.apps.b.src.View.View",
            ["proj.apps.b.widgets.Card"],
        ),
        (
            {
                "tsconfig.json": BASE_URL_DOT,
                "react.tsx": LOCAL_FRAGMENT,
                "apps/b/tsconfig.json": '{"compilerOptions":{"baseUrl":"src"}}',
                "apps/b/src/View.tsx": _view(
                    'import * as React from "react";', "React.Fragment"
                ),
            },
            "proj.apps.b.src.View.View",
            [],
        ),
        (
            {
                "tsconfig.base.json": BASE_URL_DOT,
                "widgets.tsx": "export function Card() {\n  return <b />;\n}\n",
                "apps/b/tsconfig.json": '{"extends":"../../tsconfig.base.json"}',
                "apps/b/src/View.tsx": _view(
                    'import * as Widgets from "widgets";', "Widgets.Card"
                ),
            },
            "proj.apps.b.src.View.View",
            ["proj.widgets.Card"],
        ),
    ]
    for idx, (files, source, expected) in enumerate(scoping_cases):
        refs = _refs_from(tmp_path / f"scope_{idx}", "proj", files, "tsx", source)
        assert [e.target for e in refs] == expected, idx


def test_require_rebinding_last_binding_wins(tmp_path: Path) -> None:
    widgets = "export function Card() {\n  return <b />;\n}\n"
    to_local = _refs_from(
        tmp_path / "to_local",
        "proj",
        {
            "src/View.jsx": _view(
                'var UI = require("external-ui");\nvar UI = require("./widgets");',
                "UI.Card",
            ),
            "src/widgets.jsx": widgets,
        },
        "javascript",
        "proj.src.View.View",
    )
    assert [e.target for e in to_local] == ["proj.src.widgets.Card"]

    to_pkg = _refs_from(
        tmp_path / "to_pkg",
        "proj",
        {
            "src/View.jsx": _view(
                'var UI = require("./widgets");\nvar UI = require("external-ui");',
                "UI.Card",
            ),
            "src/widgets.jsx": widgets,
        },
        "javascript",
        "proj.src.View.View",
    )
    assert to_pkg == []
