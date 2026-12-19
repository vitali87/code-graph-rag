from pathlib import Path
from unittest.mock import patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.import_paths import ScriptConfigs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import import_processor
from codebase_rag.parsers.import_processor import (
    _find_tsconfig_files,
    _tsconfig_extends,
)
from codebase_rag.tests.conftest import entry_denied, needs_binding_permissions
from evals.cgr_graph import _capture


def _ts_grammar_available() -> bool:
    try:
        parsers, _ = load_parsers()
    except Exception:
        return False
    return cs.SupportedLanguage.TS in parsers


needs_ts_grammar = pytest.mark.skipif(
    not _ts_grammar_available(),
    reason="cgr typescript tree-sitter grammar not installed",
)


def _make(root: Path) -> None:
    # tsconfig `paths` maps the alias `@/*` to `src/*`; a call to a function
    # imported via the alias must resolve to the real first-party file, not be
    # dropped as external. JSONC (comments) is tolerated.
    (root / "tsconfig.json").write_text(
        "{\n"
        "  // project config\n"
        '  "compilerOptions": {\n'
        '    "baseUrl": ".",\n'
        '    "paths": { "@/*": ["src/*"], "~lib": ["src/lib/index.ts"],\n'
        '      "*": ["src/*"] }\n'
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    src = root / "src"
    (src / "lib").mkdir(parents=True, exist_ok=True)
    (src / "util.ts").write_text(
        "export function aliasedHelper(): number { return 1; }\n", encoding="utf-8"
    )
    (src / "lib" / "index.ts").write_text(
        "export function libEntry(): number { return 2; }\n", encoding="utf-8"
    )
    # A first-party function whose name collides with an external package import.
    (src / "collide.ts").write_text(
        "export function pkgCollide(): number { return 9; }\n", encoding="utf-8"
    )
    (root / "a.ts").write_text(
        'import { aliasedHelper } from "@/util";\n'
        'import { libEntry } from "~lib";\n'
        'import { pkgCollide } from "lodash";\n'
        "export function useAliases() { return aliasedHelper() + libEntry(); }\n"
        "export function useExternal() { return pkgCollide(); }\n",
        encoding="utf-8",
    )


@needs_ts_grammar
def test_tsconfig_paths_alias_in_subdirectory_resolves(tmp_path: Path) -> None:
    # The tsconfig lives in a subdirectory (a monorepo `frontend/`), not the
    # indexed repo root. Its `@/* -> ./src/*` alias is relative to that
    # subdirectory, so an `@/util` import must resolve to `frontend/src/util`
    # (the full-stack-fastapi-template layout). Reading only the root tsconfig
    # leaves every `@/` import unresolved and its callees reported as dead.
    fe = tmp_path / "frontend"
    (fe / "src").mkdir(parents=True)
    (fe / "tsconfig.json").write_text(
        '{"compilerOptions":{"baseUrl":".","paths":{"@/*":["./src/*"]}}}',
        encoding="utf-8",
    )
    (fe / "src" / "util.ts").write_text(
        "export function aliasedHelper(): number { return 1; }\n", encoding="utf-8"
    )
    (fe / "src" / "app.ts").write_text(
        'import { aliasedHelper } from "@/util";\n'
        "export function useIt(): number { return aliasedHelper(); }\n",
        encoding="utf-8",
    )
    ingestor = _capture(tmp_path, "proj")
    calls = {
        (str(from_val), str(to_val))
        for _fl, from_val, rel, _tl, to_val in ingestor.rels
        if rel == "CALLS"
    }
    assert (
        "proj.frontend.src.app.useIt",
        "proj.frontend.src.util.aliasedHelper",
    ) in calls


@needs_ts_grammar
def test_tsconfig_paths_alias_calls_resolve_to_first_party_files(
    tmp_path: Path,
) -> None:
    _make(tmp_path)
    ingestor = _capture(tmp_path, "proj")
    calls = {
        (str(from_val), str(to_val))
        for _fl, from_val, rel, _tl, to_val in ingestor.rels
        if rel == "CALLS"
    }
    # wildcard alias `@/*` -> `src/*`
    assert ("proj.a.useAliases", "proj.src.util.aliasedHelper") in calls
    # exact (non-wildcard) alias `~lib` -> `src/lib/index.ts`
    assert ("proj.a.useAliases", "proj.src.lib.index.libEntry") in calls
    # the catch-all `"*": ["src/*"]` maps `lodash` -> `src/lodash`, which has NO
    # first-party file, so the alias must NOT apply and the external `pkgCollide`
    # call must not rebind to the first-party `src/collide.pkgCollide`.
    assert ("proj.a.useExternal", "proj.src.collide.pkgCollide") not in calls


@needs_binding_permissions
def test_the_tsconfig_search_passes_a_folder_cgr_may_not_enter(
    tmp_path: Path,
) -> None:
    # Issue #3748: the search must skip folders the walk may not enter.
    # Path.is_file raised PermissionError on Python 3.12 and 3.13.
    (tmp_path / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked" / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    with entry_denied(tmp_path / "locked"):
        assert _find_tsconfig_files(tmp_path) == [tmp_path / "tsconfig.json"]


@needs_binding_permissions
def test_an_extends_into_a_folder_cgr_may_not_enter_is_not_followed(
    tmp_path: Path,
) -> None:
    base = tmp_path / "locked" / "base.json"
    base.parent.mkdir()
    base.write_text("{}\n", encoding="utf-8")
    cfg = tmp_path / "tsconfig.json"
    data = {"extends": "./locked/base.json"}
    assert _tsconfig_extends(data, cfg, tmp_path) == [base]
    with entry_denied(base.parent):
        assert _tsconfig_extends(data, cfg, tmp_path) == []


@needs_ts_grammar
def test_paths_use_only_the_importers_nearest_config(tmp_path: Path) -> None:
    config = '{"compilerOptions":{"paths":{"@/*":["./src/*"]}}}'
    user = 'import { format } from "@/util"; export function run() { return format(); }'
    for package in ("api", "web"):
        root = tmp_path / "packages" / package
        (root / "src").mkdir(parents=True)
        (root / "tsconfig.json").write_text(config, encoding="utf-8")
        (root / "src/util.ts").write_text(
            "export function format() {}", encoding="utf-8"
        )
        (root / "src/main.ts").write_text(user, encoding="utf-8")
    (tmp_path / "packages/web.test.ts").write_text(user, encoding="utf-8")
    (tmp_path / "packages/web/jsconfig.json").write_text(
        '{"compilerOptions":{"paths":{"@/*":["../api/src/*"]}}}', encoding="utf-8"
    )
    calls = {
        (source, target)
        for _, source, rel, _, target in _capture(tmp_path, "proj").rels
        if rel == "CALLS"
    }
    assert calls == {
        (
            f"proj.packages.{package}.src.main.run",
            f"proj.packages.{package}.src.util.format",
        )
        for package in ("web", "api")
    }


@needs_ts_grammar
def test_paths_follow_extends_and_replace_inherited_mappings(tmp_path: Path) -> None:
    for name, text in {
        "tsconfig.json": '{"compilerOptions":{"paths":{"@/*":["./src/*"]}}}',
        "src/util.ts": "export function format() {}",
        "shared/config.json": '{"compilerOptions":{"paths":{"@/*":["./lib/*"]}}}',
        "shared/lib/util.ts": "export function format() {}",
        "app/tsconfig.json": '{"extends":"../shared/config"}',
        "app/local/tsconfig.json": '{"extends":"../tsconfig", "compilerOptions":{"baseUrl":"."}}',
        "app/local/lib/util.ts": "export function format() {}",
        "app/reset/tsconfig.json": '{"extends":"../tsconfig", "compilerOptions":{"paths":{}}}',
        "isolated/tsconfig.json": "{}",
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for directory in ("src", "app", "app/local", "app/reset", "isolated"):
        (tmp_path / directory / "main.ts").write_text(
            'import { format } from "@/util"; export function run() { return format(); }',
            encoding="utf-8",
        )
    calls = {
        (source, target)
        for _, source, rel, _, target in _capture(tmp_path, "proj").rels
        if rel == "CALLS"
    }
    assert calls == {
        ("proj.src.main.run", "proj.src.util.format"),
        ("proj.app.main.run", "proj.shared.lib.util.format"),
        ("proj.app.local.main.run", "proj.app.local.lib.util.format"),
    }


@needs_ts_grammar
def test_a_deep_jsconfig_governs_paths_and_base_url(tmp_path: Path) -> None:
    root = tmp_path / "libs/group/web/client"
    (root / "src").mkdir(parents=True)
    (root / "jsconfig.json").write_text(
        '{"compilerOptions":{"baseUrl":"src","paths":{"@/*":["lib/*"]}}}',
        encoding="utf-8",
    )
    (root / "src/lib").mkdir()
    (root / "src/lib/util.ts").write_text(
        "export function format() {}", encoding="utf-8"
    )
    (root / "src/tools.ts").write_text("export function setup() {}", encoding="utf-8")
    (root / "app.ts").write_text(
        'import { format } from "@/util"; import { setup } from "tools";'
        "export function run() { setup(); format(); }",
        encoding="utf-8",
    )
    calls = {
        target
        for _, source, rel, _, target in _capture(tmp_path, "proj").rels
        if rel == "CALLS" and source == "proj.libs.group.web.client.app.run"
    }
    assert calls == {
        "proj.libs.group.web.client.src.lib.util.format",
        "proj.libs.group.web.client.src.tools.setup",
    }


def test_deep_discovery_keeps_config_priority_and_prunes_skipped_directories(
    tmp_path: Path,
) -> None:
    root = tmp_path / "app/pkg/src"
    root.mkdir(parents=True)
    expected = [
        tmp_path / "tsconfig.json",
        *(root / name for name in cs.TSCONFIG_FILENAMES),
    ]
    for cfg in reversed(expected):
        cfg.write_text("{}", encoding="utf-8")
    for name in (*cs.TS_ALIAS_SKIP_DIRS, ".fixtures"):
        ignored = root / name / "example"
        ignored.mkdir(parents=True)
        (ignored / "tsconfig.json").write_text("{}", encoding="utf-8")
    assert _find_tsconfig_files(tmp_path) == expected


def test_config_discovery_skips_links_to_files_and_folders(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    cfg = other / "tsconfig.json"
    cfg.write_text("{}", encoding="utf-8")
    try:
        (repo / "tsconfig.json").symlink_to(cfg)
        (repo / "external").symlink_to(other, target_is_directory=True)
    except OSError as exc:
        pytest.skip(str(exc))
    assert _find_tsconfig_files(repo) == []


def test_rename_discovers_configs_once_for_all_specifiers(tmp_path: Path) -> None:
    app = tmp_path / "libs/group/src"
    app.mkdir(parents=True)
    (app / "tsconfig.json").write_text(
        '{"compilerOptions":{"paths":{"@/*":["lib/*"]}}}', encoding="utf-8"
    )
    with patch.object(
        import_processor, "_find_tsconfig_files", wraps=_find_tsconfig_files
    ) as discover:
        scripts = ScriptConfigs(tmp_path)
        rule = scripts.nearest(("libs", "group", "src", "deep"))
        assert rule is not None
        assert rule.aliases == scripts.paths == (("@/", "libs/group/src/lib/", True),)
        assert scripts.nearest(("other",)) is None
        discover.assert_called_once_with(tmp_path)
