# TypeScript 5's `compilerOptions.customConditions` resolves live-types self-imports
# to source, honours `extends` and manifest key order, and scopes strictly to
# governed directories (issue #2935).
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

_INDEX = "export function object(shape: object) {\n\treturn shape;\n}\n"
_LEGACY = "export function object(shape: object) {\n\treturn [shape];\n}\n"
_CALLER = (
    'import * as z from "mylib/v4";\n\n'
    "export function testObject() {\n\treturn z.object({});\n}\n"
)
_CONDITION = "@mylib/source"
_TEST_MODULE = "repo.packages.mylib.src.v4.tests.object.test"


def _exports(*keys: tuple[str, str]) -> str:
    return json.dumps(
        {"name": "mylib", "type": "module", "exports": {"./v4": dict(keys)}}
    )


_SOURCE_FIRST = _exports(
    (_CONDITION, "./src/v4/index.ts"),
    ("types", "./v4/index.d.ts"),
    ("import", "./v4/index.js"),
    ("require", "./v4/index.cjs"),
)


def _tsconfig(**options: object) -> str:
    return json.dumps(
        {
            "compilerOptions": {
                "module": "nodenext",
                "moduleResolution": "nodenext",
                **options,
            }
        }
    )


def _run(
    tmp_path: Path, name: str, files: dict[str, str]
) -> set[tuple[str, str, str, str]]:
    parsers, queries = load_parsers()
    if "typescript" not in parsers:
        pytest.skip("typescript parser not available")
    root = tmp_path / name / "repo"
    root.mkdir(parents=True)
    all_files = {
        "package.json": json.dumps(
            {"name": "root", "private": True, "workspaces": ["packages/*"]}
        ),
        **files,
    }
    for rel, content in all_files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(ingestor=mock, repo_path=root, parsers=parsers, queries=queries).run()
    return {
        (c.args[0][2], str(c.args[1]), str(c.args[2][0]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
    }


def _calls(rels: set[tuple[str, str, str, str]], caller_suffix: str) -> set[str]:
    return {
        dst
        for src, rel, _label, dst in rels
        if rel == "CALLS" and src.endswith(caller_suffix)
    }


def _imports(rels: set[tuple[str, str, str, str]], src: str) -> set[tuple[str, str]]:
    return {
        (label, dst) for s, rel, label, dst in rels if rel == "IMPORTS" and s == src
    }


def test_custom_condition_direct_extends_and_manifest_order(tmp_path: Path) -> None:
    direct = _run(
        tmp_path,
        "direct",
        {
            "packages/mylib/package.json": _SOURCE_FIRST,
            "packages/mylib/tsconfig.json": _tsconfig(customConditions=[_CONDITION]),
            "packages/mylib/src/v4/index.ts": _INDEX,
            "packages/mylib/src/v4/tests/object.test.ts": _CALLER,
        },
    )
    assert "repo.packages.mylib.src.v4.index.object" in _calls(
        direct, "object.test.testObject"
    )
    imports = _imports(direct, _TEST_MODULE)
    assert ("Module", "repo.packages.mylib.src.v4.index") in imports
    assert not any(label == "ExternalModule" for label, _ in imports)

    extended = _run(
        tmp_path,
        "extends",
        {
            "tsconfig.base.json": _tsconfig(customConditions=[_CONDITION]),
            "packages/mylib/package.json": _SOURCE_FIRST,
            "packages/mylib/tsconfig.json": json.dumps(
                {"extends": "../../tsconfig.base.json"}
            ),
            "packages/mylib/src/v4/index.ts": _INDEX,
            "packages/mylib/src/v4/tests/object.test.ts": _CALLER,
        },
    )
    assert "repo.packages.mylib.src.v4.index.object" in _calls(
        extended, "object.test.testObject"
    )

    ordered = _run(
        tmp_path,
        "order",
        {
            "packages/mylib/package.json": _exports(
                ("import", "./src/v4/legacy.ts"),
                (_CONDITION, "./src/v4/index.ts"),
            ),
            "packages/mylib/tsconfig.json": _tsconfig(customConditions=[_CONDITION]),
            "packages/mylib/src/v4/index.ts": _INDEX,
            "packages/mylib/src/v4/legacy.ts": _LEGACY,
            "packages/mylib/src/v4/tests/object.test.ts": _CALLER,
        },
    )
    ord_calls = _calls(ordered, "object.test.testObject")
    assert "repo.packages.mylib.src.v4.legacy.object" in ord_calls
    assert "repo.packages.mylib.src.v4.index.object" not in ord_calls


def test_custom_condition_scoping_excludes_sibling_packages_files_and_dirs(
    tmp_path: Path,
) -> None:
    rels = _run(
        tmp_path,
        "scoping",
        {
            "packages/mylib/package.json": _SOURCE_FIRST,
            "packages/mylib/tsconfig.json": _tsconfig(customConditions=[_CONDITION]),
            "packages/mylib/src/v4/index.ts": _INDEX,
            "packages/app/package.json": json.dumps({"name": "app"}),
            "packages/app/tsconfig.json": _tsconfig(),
            "packages/app/src/main.ts": _CALLER,
            "packages/mylib.test.ts": _CALLER,
            "packages/mylib.extra/extra.ts": _CALLER,
        },
    )
    for caller in ("main.testObject", "mylib.test.testObject", "extra.testObject"):
        assert "repo.packages.mylib.src.v4.index.object" not in _calls(rels, caller), (
            caller
        )


def test_deep_workspace_config_and_nested_reset(tmp_path: Path) -> None:
    for case, config, expected in (
        ("deep", {}, {"repo.libs.group.mylib.src.v4.index.object"}),
        (
            "reset",
            {"libs/group/mylib/src/tsconfig.json": _tsconfig(customConditions=[])},
            set(),
        ),
    ):
        rels = _run(
            tmp_path,
            case,
            {
                "package.json": '{"private":true,"workspaces":["libs/*/*"]}',
                "libs/group/mylib/package.json": _SOURCE_FIRST,
                "libs/group/mylib/tsconfig.json": _tsconfig(
                    customConditions=[_CONDITION]
                ),
                "libs/group/mylib/src/v4/index.ts": _INDEX,
                "libs/group/mylib/src/v4/tests/object.test.ts": _CALLER,
                **config,
            },
        )
        assert _calls(rels, "object.test.testObject") == expected
        assert (
            ("Module", "repo.libs.group.mylib.src.v4.index")
            in _imports(rels, "repo.libs.group.mylib.src.v4.tests.object.test")
        ) == bool(expected)


def test_workspace_package_supplies_self_import_conditions(tmp_path: Path) -> None:
    rels = _run(
        tmp_path,
        "workspace",
        {
            "packages/config/package.json": '{"name": "@org/tsconfig"}',
            "packages/config/base.json": _tsconfig(customConditions=[_CONDITION]),
            "packages/mylib/package.json": _SOURCE_FIRST,
            "packages/mylib/tsconfig.json": '{"extends":"@org/tsconfig/base.json"}',
            "packages/mylib/src/v4/index.ts": _INDEX,
            "packages/mylib/src/v4/tests/object.test.ts": _CALLER,
        },
    )
    assert ("Module", "repo.packages.mylib.src.v4.index") in _imports(
        rels, _TEST_MODULE
    )
    assert _calls(rels, "object.test.testObject") == {
        "repo.packages.mylib.src.v4.index.object"
    }
