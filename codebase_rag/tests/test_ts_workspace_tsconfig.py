"""TypeScript configs shared by package name inside a workspace (#3576)."""

import json
import posixpath
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.import_paths import ScriptConfigs
from codebase_rag.parsers import import_processor as ip
from codebase_rag.parsers.js_ts import module_paths
from evals.cgr_graph import _capture


def _write(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


@pytest.mark.parametrize(
    ("specifier", "fields", "base"),
    [
        ("@org/config/base.json", {}, "base"),
        ("@org/config/base", {}, "base"),
        ("@org/config", {}, "default"),
        ("@org/config", {"tsconfig": "base.json"}, "base"),
        ("@org/config", {"exports": "./base.json"}, "base"),
        (
            "@org/config",
            {
                "exports": {
                    ".": {"require": "./base.json", "default": "./tsconfig.json"}
                },
                "tsconfig": "tsconfig.json",
            },
            "base",
        ),
        ("@org/config/shared/base", {"exports": {"./shared/*": "./*.json"}}, "base"),
        (
            "@org/config/shared/base.json",
            {"exports": {"./shared/*": "./old/*", "./shared/*.json": "./*.json"}},
            "base",
        ),
        # The longer key wins even where the shorter one names a file.
        (
            "@org/config/shared/base.json",
            {"exports": {"./shared/*": "./*", "./shared/*.json": "./gone/*.json"}},
            None,
        ),
        ("@org/config/nested", {}, "nested"),
        ("@org/config/base", {"exports": {"./base": None}}, None),
        ("@org/config/base", {"exports": "./tsconfig.json"}, None),
        ("@org/config/../other", {}, None),
        ("@org/config", {"tsconfig": "../other.json"}, "default"),
        ("@org/config", {"exports": "./../other.json"}, None),
        ("@org/config-extra/base", {}, None),
        ("@external/config", {}, None),
    ],
)
def test_package_base_resolution(
    tmp_path: Path, specifier: str, fields: dict, base: str | None
) -> None:
    _write(
        tmp_path,
        {
            "packages/settings/package.json": json.dumps(
                {"name": "@org/config", **fields}
            ),
            "packages/settings/base.json": '{"compilerOptions":{"baseUrl":"base"}}',
            "packages/settings/tsconfig.json": '{"compilerOptions":{"baseUrl":"default"}}',
            "packages/settings/nested/tsconfig.json": '{"compilerOptions":{"baseUrl":"../nested"}}',
            "packages/other.json": '{"compilerOptions":{"baseUrl":"other"}}',
            "node_modules/@external/config/package.json": '{"name":"@external/config"}',
            "node_modules/@external/config/tsconfig.json": '{"compilerOptions":{"baseUrl":"external"}}',
            "apps/web/tsconfig.json": json.dumps({"extends": specifier}),
        },
    )
    config = ScriptConfigs(tmp_path).nearest(("apps", "web"))
    assert config is not None
    expected = None if base is None else f"packages/settings/{base}"
    found = config.base_url
    assert (None if found is None else posixpath.normpath(found)) == expected


def test_shared_base_url_and_aliases_survive_chained_and_cyclic_extends(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        {
            "settings/package.json": '{"name":"configs","tsconfig":"base.json"}',
            "settings/base.json": '{"extends":"./alias","compilerOptions":{"baseUrl":"src"}}',
            "settings/alias.json": '{"extends":"configs","compilerOptions":{"paths":{"@/*":["lib/*"]}}}',
            "settings/src/lib/format.ts": "export function format() {}",
            "settings/src/bootstrap.ts": "export function setup() {}",
            "apps/web/tsconfig.json": '{"extends":["./old.json","configs"]}',
            "apps/web/old.json": '{"compilerOptions":{"baseUrl":"ignored"}}',
            "apps/web/page.ts": 'import { setup } from "bootstrap"; import { format } from "@/format"; export function render(){setup(); format();}',
        },
    )
    graph = _capture(tmp_path, "proj")
    assert {
        target
        for _, source, rel, _, target in graph.rels
        if source == "proj.apps.web.page.render" and rel == "CALLS"
    } == {"proj.settings.src.bootstrap.setup", "proj.settings.src.lib.format.format"}


def test_package_config_cannot_follow_links_out_of_the_workspace(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    _write(
        root,
        {
            "settings/package.json": '{"name":"configs"}',
            "web/tsconfig.json": '{"extends":["configs/base.json","configs/linked/base.json"]}',
        },
    )
    outside = tmp_path / "base.json"
    outside.write_text('{"compilerOptions":{"baseUrl":"outside"}}', encoding="utf-8")
    try:
        (root / "settings/base.json").symlink_to(outside)
        (root / "settings/linked").symlink_to(tmp_path, target_is_directory=True)
    except OSError as exc:
        pytest.skip(str(exc))
    rule = ScriptConfigs(root).nearest(("web",))
    assert rule is not None
    assert rule.base_url is None


def test_a_package_named_by_many_entries_has_its_manifest_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each entry read and parsed the package's manifest again: a config of a
    # megabyte naming a package whose manifest holds ten kept an index busy
    # for hours (review of #4066).
    budget = 20
    monkeypatch.setattr(cs, "TSCONFIG_EXTENDS_VISIT_BUDGET", budget)
    entries = [f"@org/config/missing{at}" for at in range(budget * 5)]
    _write(
        tmp_path,
        {
            "config/package.json": '{"name":"@org/config","exports":{"./b":"./b.json"}}',
            "web/tsconfig.json": json.dumps({"extends": entries * 2}),
        },
    )
    parsed: list[str] = []
    matched: list[str] = []
    read, match = module_paths.loads_json, module_paths._exports_matches
    monkeypatch.setattr(
        module_paths, "loads_json", lambda text: parsed.append(text) or read(text)
    )
    monkeypatch.setattr(
        module_paths,
        "_exports_matches",
        lambda exports, subpath, **how: (
            matched.append(subpath) or match(exports, subpath, **how)
        ),
    )

    index = ip.load_tsconfig_index(tmp_path)

    assert len(parsed) == 1
    assert len(matched) == len(set(matched)) == budget
    assert index.extended.cut
