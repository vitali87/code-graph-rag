import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing import import_paths
from codebase_rag.editing.import_paths import ScriptConfigs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.js_configs import load_tsconfig_index, tsconfig_inputs
from codebase_rag.tests.conftest import entry_denied, needs_binding_permissions
from codebase_rag.tests.test_symlink_policy import _make_undecodable
from codebase_rag.types_defs import JsonValue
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


def _found(root: Path) -> list[str]:
    return [config.path for config in load_tsconfig_index(root).configs]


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
        assert _found(tmp_path) == ["tsconfig.json"]


@needs_binding_permissions
def test_an_extends_into_a_folder_cgr_may_not_enter_is_not_followed(
    tmp_path: Path,
) -> None:
    base = tmp_path / "locked" / "base.json"
    base.parent.mkdir()
    base.write_text('{"compilerOptions": {"baseUrl": "."}}', encoding="utf-8")
    cfg = tmp_path / "tsconfig.json"
    cfg.write_text('{"extends": "./locked/base.json"}', encoding="utf-8")
    assert load_tsconfig_index(tmp_path).governing[""].base_url == "locked/"
    with entry_denied(base.parent):
        assert load_tsconfig_index(tmp_path).governing[""].base_url is None


def test_an_extends_that_climbs_past_the_root_is_not_followed(
    tmp_path: Path,
) -> None:
    # Enough `..` names the filesystem root, which has no name to add
    # `.json` to: `Path.with_name` raised ValueError and the run ended
    # before the walk began.
    cfg = tmp_path / "tsconfig.json"
    climb = "/".join([cs.PATH_PARENT_DIR] * (len(tmp_path.parts) + 2))
    cfg.write_text(json.dumps({"extends": climb}), encoding="utf-8")

    index = load_tsconfig_index(tmp_path)
    assert index.extended.keys == frozenset()
    (rules,) = index.configs
    assert rules.base_url is None


def test_an_extends_naming_a_file_that_is_not_utf8_is_not_followed(
    tmp_path: Path,
) -> None:
    # The JSON's `\udcff` spells the file `base\xff.json` only through
    # Python's own decoding of the name; the walk leaves such a name out
    # (#3722), and so does the resolver.
    base = _make_undecodable(
        tmp_path, b"base\xff.json", '{"compilerOptions": {"baseUrl": "src"}}'
    )
    _write_configs(tmp_path, {"tsconfig.json": {"extends": f"./{base.name}"}})

    index = load_tsconfig_index(tmp_path)

    assert index.governing[""].base_url is None
    assert index.extended.keys == frozenset()


def test_an_alias_to_a_file_that_is_not_utf8_names_no_module(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    _make_undecodable(tmp_path / "src", b"admin\xff.ts", "export const a = 1;\n")
    (tmp_path / "tsconfig.json").write_text(
        '{"compilerOptions": {"paths": {"@admin": ["./src/admin\\udcff.ts"]}}}',
        encoding="utf-8",
    )
    processor = ImportProcessor(
        repo_path=tmp_path, project_name="proj", ingestor=None, function_registry=None
    )

    assert processor._js_bare_module_rel("@admin", "proj.app", require=False) is None


def _write_configs(root: Path, configs: dict[str, dict[str, JsonValue]]) -> None:
    for rel, value in configs.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")


# How a chain settles `baseUrl` and `customConditions`: the config's own
# value, else its bases', the last-listed first and each with its own bases
# before the next; a base that names its extender back ends there.
_CHAINS = {
    "extension-left-off": (
        {
            "tsconfig.json": {"extends": "./configs/base"},
            "configs/base.json": {
                "compilerOptions": {"baseUrl": "../src", "customConditions": ["dev"]}
            },
        },
        "configs/../src/",
        {"dev"},
        {"configs/base", "configs/base.json"},
    ),
    "last-listed-and-its-bases-first": (
        {
            "tsconfig.json": {"extends": ["./one.json", "./two.json"]},
            "one.json": {
                "compilerOptions": {"baseUrl": "one", "customConditions": ["one"]}
            },
            "two.json": {
                "extends": "./three.json",
                "compilerOptions": {"baseUrl": "two"},
            },
            "three.json": {"compilerOptions": {"customConditions": ["three"]}},
        },
        "two/",
        {"three"},
        {
            "one.json",
            "one.json.json",
            "two.json",
            "two.json.json",
            "three.json",
            "three.json.json",
        },
    ),
    "base-naming-its-extender": (
        {
            "tsconfig.json": {"extends": "./base.json"},
            "base.json": {
                "extends": "./tsconfig.json",
                "compilerOptions": {"baseUrl": "src"},
            },
        },
        "src/",
        set(),
        {"base.json", "base.json.json", "tsconfig.json", "tsconfig.json.json"},
    ),
}


@pytest.mark.parametrize(
    ("configs", "base_url", "conditions", "extended"),
    list(_CHAINS.values()),
    ids=list(_CHAINS),
)
def test_an_extends_chain_settles_the_rules_as_typescript_does(
    tmp_path: Path,
    configs: dict[str, dict[str, JsonValue]],
    base_url: str,
    conditions: set[str],
    extended: set[str],
) -> None:
    _write_configs(tmp_path, configs)

    index = load_tsconfig_index(tmp_path)

    assert index.governing[""].base_url == base_url
    assert index.governing[""].custom_conditions == conditions
    assert index.extended.keys == extended


# More `..` than any temporary folder is deep: normalised, the entry names the
# filesystem root, which has no file name to add `.json` to.
_TO_THE_FILESYSTEM_ROOT = "/".join([os.pardir] * 64)


@pytest.mark.parametrize(
    "outside",
    [_TO_THE_FILESYSTEM_ROOT, "..", "../outside/base"],
    ids=["filesystem-root", "repository-parent", "beside-the-repository"],
)
def test_an_extends_entry_out_of_the_repository_is_dropped_and_an_absent_base_kept(
    tmp_path: Path, outside: str
) -> None:
    # Making `/.json` of the root raised ValueError while the rules were
    # read, so a sync stopped before any import was parsed. An entry out of
    # the repository names no base cgr reads; an absent one in it is still
    # watched, so creating it reads the rules again (#3983 review).
    root = tmp_path / "proj"
    config: dict[str, JsonValue] = {
        "compilerOptions": {"baseUrl": "src"},
        "extends": ["./configs/base", outside],
    }
    web: dict[str, JsonValue] = {
        **config,
        "extends": ["./configs/base", f"{os.pardir}/{outside}"],
    }
    _write_configs(root, {"tsconfig.json": config, "web/tsconfig.json": web})

    index = load_tsconfig_index(root)

    assert {
        directory: (rules.base_url, rules.custom_conditions)
        for directory, rules in index.governing.items()
    } == {"": ("src/", frozenset()), "web/": ("web/src/", frozenset())}
    assert index.extended.keys == {
        "configs/base",
        "configs/base.json",
        "web/configs/base",
        "web/configs/base.json",
    }
    assert set(index.extended.digests.values()) == {""}


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_an_extends_chain_through_folder_links_reads_each_config_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `a` and `b` both link to the root, so `./a/base.json` and
    # `./b/base.json` name one file, which names itself the same two ways.
    # Followed by how each path is spelt, the chain doubled at every level
    # until the system refused to follow more links (#3983 review).
    config: dict[str, JsonValue] = {
        "compilerOptions": {"baseUrl": "src", "customConditions": []},
        "extends": ["./a/base.json", "./b/base.json"],
    }
    _write_configs(tmp_path, {"tsconfig.json": config, "base.json": config})
    for name in ("a", "b"):
        (tmp_path / name).symlink_to(".", target_is_directory=True)
    # The chain reads the base under each of its two spellings, whose own
    # entries end there, being on the way down: two visits and four more.
    monkeypatch.setattr(cs, "TSCONFIG_EXTENDS_VISIT_BUDGET", 6)

    index = load_tsconfig_index(tmp_path)

    assert index.governing[""].base_url == "src/"
    assert index.governing[""].custom_conditions == frozenset()
    assert not index.extended.cut
    # The spellings the root config writes, and the file both resolve to,
    # which a sync compares edits with.
    assert {"a/base.json", "b/base.json", "base.json"} <= index.extended.keys


def _link(root: Path, links: dict[str, str]) -> None:
    for rel, target in links.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_a_config_reached_from_two_folders_names_a_base_in_each(
    tmp_path: Path,
) -> None:
    # `x/base.json` and `y/base.json` link to one file, whose own relative
    # `extends` therefore names `x/common.json` from one and `y/common.json`
    # from the other: the chain reads it once in each folder, and a change
    # to either common file is a change to the rules (#3983 review).
    _write_configs(
        tmp_path,
        {
            "tsconfig.json": {"extends": ["./x/base.json", "./y/base.json"]},
            "templates/base.json": {"extends": "./common.json"},
            "x/common.json": {"compilerOptions": {"customConditions": ["x"]}},
            "y/common.json": {"compilerOptions": {"baseUrl": "src"}},
        },
    )
    _link(
        tmp_path,
        {
            "x/base.json": "../templates/base.json",
            "y/base.json": "../templates/base.json",
        },
    )

    index = load_tsconfig_index(tmp_path)

    assert index.governing[""].base_url == "y/src/"
    assert index.governing[""].custom_conditions == {"x"}
    assert {
        "x/common.json",
        "y/common.json",
        "templates/base.json",
    } <= index.extended.keys


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_a_config_link_whose_file_is_missing_names_that_file(tmp_path: Path) -> None:
    # `web/tsconfig.json` links to `templates/app.json`, which is not there:
    # no config is read from the link, but creating that file, or deleting
    # it once the link was read through, changes the rules, and the search
    # passed the link by unread (#3983 review).
    _link(tmp_path, {"web/tsconfig.json": "../templates/app.json"})

    index = load_tsconfig_index(tmp_path)

    assert index.configs == ()
    assert index.extended.keys == {"templates/app.json"}


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_a_base_reached_under_two_spellings_resolves_its_extends_from_each(
    tmp_path: Path,
) -> None:
    # `x/link` links to `a`, so `./x/link/base.json` and `./a/base.json` are
    # one file, whose `../common.json` TypeScript resolves against each
    # spelling: `x/common.json`, absent, and `common.json`. Read once for the
    # file it resolves to, the second was skipped and its options lost
    # (#3983 review).
    _write_configs(
        tmp_path,
        {
            "tsconfig.json": {"extends": ["./a/base.json", "./x/link/base.json"]},
            "a/base.json": {"extends": "../common.json"},
            "common.json": {
                "compilerOptions": {"baseUrl": "src", "customConditions": ["root"]}
            },
        },
    )
    _link(tmp_path, {"x/link": "../a"})

    index = load_tsconfig_index(tmp_path)

    assert index.governing[""].base_url == "src/"
    assert index.governing[""].custom_conditions == {"root"}
    assert {"common.json", "x/common.json"} <= index.extended.keys


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_a_config_met_again_under_another_spelling_reads_its_bases_from_there(
    tmp_path: Path,
) -> None:
    # `q/d` links to `p/d`, so `q/d/a.json` is `p/d/a.json`, already above
    # it in the chain, and its `./b.json` is `p/d/b.json` again; read from
    # `q/d/`, though, that base's `../config.json` is `q/config.json`. Taken
    # for a cycle because the file and the files its own bases name matched,
    # the walk lost the options `q/config.json` sets (#3983 review).
    _write_configs(
        tmp_path,
        {
            "tsconfig.json": {"extends": "./p/d/a.json"},
            "p/d/a.json": {"extends": "./b.json"},
            "p/d/b.json": {"extends": ["../config.json", "../../q/d/a.json"]},
            "p/config.json": {},
            "q/config.json": {
                "compilerOptions": {"baseUrl": "src", "customConditions": ["q"]}
            },
        },
    )
    _link(tmp_path, {"q/d": "../p/d"})

    index = load_tsconfig_index(tmp_path)

    assert index.governing[""].base_url == "q/src/"
    assert index.governing[""].custom_conditions == {"q"}
    assert "q/config.json" in index.extended.keys
    assert not index.extended.cut


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
@pytest.mark.parametrize(
    ("up", "cut"), [("..", False), ("../..", True)], ids=["in-reach", "above-the-root"]
)
def test_a_branch_ends_at_a_folder_link_back_up_only_while_no_base_climbs_out(
    tmp_path: Path, up: str, cut: bool
) -> None:
    # `a` links to `.`, so `a/base.json`'s `./a/base.json` is itself one
    # folder deeper, where the walk ends the branch. `../x.json` names
    # `x.json` from either spelling; `../../x.json` leaves the repository
    # from `a/`, yet names `x.json` from `a/a/`, which TypeScript reads. The
    # walk cannot tell what the branch it ended holds then, so it says so,
    # and every JSON file counts (#3983 review).
    root = tmp_path / "proj"
    _write_configs(
        root,
        {
            "tsconfig.json": {"extends": "./a/base.json"},
            "base.json": {"extends": ["./a/base.json", f"{up}/x.json"]},
            "x.json": {"compilerOptions": {"customConditions": ["x"]}},
        },
    )
    _link(root, {"a": "."})

    index = load_tsconfig_index(root)

    assert index.extended.cut is cut
    assert ("x" in index.governing[""].custom_conditions) is not cut


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_a_config_met_again_through_a_link_elsewhere_is_read_there(
    tmp_path: Path,
) -> None:
    # `x/d` links to `c`, so `b.json`'s `./x/d/config.json` is the config
    # already above it in the chain; read from `x/d/`, though, its
    # `../b.json` names `x/b.json`, not the root's. Taken for a cycle, the
    # walk lost the options `x/b.json` sets (#3983 review).
    _write_configs(
        tmp_path,
        {
            "tsconfig.json": {"extends": "./c/config.json"},
            "c/config.json": {"extends": "../b.json"},
            "b.json": {"extends": "./x/d/config.json"},
            "x/b.json": {
                "compilerOptions": {"baseUrl": "src", "customConditions": ["dev"]}
            },
        },
    )
    _link(tmp_path, {"x/d": "../c"})

    index = load_tsconfig_index(tmp_path)

    assert index.governing[""].base_url == "x/src/"
    assert index.governing[""].custom_conditions == {"dev"}
    assert "x/b.json" in index.extended.keys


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
        "tsconfig.json",
        *(f"app/pkg/src/{name}" for name in cs.TSCONFIG_FILENAMES),
    ]
    for cfg in reversed(expected):
        (tmp_path / cfg).write_text("{}", encoding="utf-8")
    for name in (*cs.TS_ALIAS_SKIP_DIRS, ".fixtures"):
        ignored = root / name / "example"
        ignored.mkdir(parents=True)
        (ignored / "tsconfig.json").write_text("{}", encoding="utf-8")
    assert _found(tmp_path) == expected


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
    assert _found(repo) == []


def test_rename_discovers_configs_once_for_all_specifiers(tmp_path: Path) -> None:
    app = tmp_path / "libs/group/src"
    app.mkdir(parents=True)
    (app / "tsconfig.json").write_text(
        '{"compilerOptions":{"paths":{"@/*":["lib/*"]}}}', encoding="utf-8"
    )
    with patch.object(
        import_paths, "load_tsconfig_index", wraps=load_tsconfig_index
    ) as discover:
        scripts = ScriptConfigs(tmp_path)
        rule = scripts.nearest(("libs", "group", "src", "deep"))
        assert rule is not None
        assert rule.aliases == scripts.paths == (("@/", "libs/group/src/lib/", True),)
        assert scripts.nearest(("other",)) is None
        discover.assert_called_once_with(tmp_path)


def test_a_repository_named_as_the_current_directory_reads_the_same_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `.` has no name in a normalised path, so a base or a referenced project
    # compared with it as text would seem to lie out of the repository.
    base = {"compilerOptions": {"baseUrl": "src", "paths": {"@/*": ["*"]}}}
    exports = {"name": "shared", "exports": {"./base": "./base.json"}}
    written: dict[str, JsonValue] = {
        "base.json": base,
        "tsconfig.json": {"extends": "./base.json", "references": [{"path": "./lib"}]},
        "lib/tsconfig.json": {"extends": "../base.json"},
        "app/tsconfig.json": {"extends": "shared/base"},
        "package.json": {"name": "demo", "workspaces": ["packages/*"]},
        "packages/shared/package.json": exports,
        "packages/shared/base.json": {"compilerOptions": {"baseUrl": "."}},
        "away/tsconfig.json": {"extends": "../../outside.json"},
    }
    root = tmp_path / "repo"
    for name, data in written.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "outside.json").write_text(json.dumps(base), encoding="utf-8")
    monkeypatch.chdir(root)
    here = Path()

    index = load_tsconfig_index(here)

    assert index == load_tsconfig_index(root)
    assert index.governing[""].base_url == "src/"
    assert index.governing["app/"].base_url == "packages/shared/"
    assert index.governing["away/"].base_url is None
    assert tsconfig_inputs(here, [here / "tsconfig.json"]) == [
        path.relative_to(root)
        for path in tsconfig_inputs(root, [root / "tsconfig.json"])
    ]
