"""JS/TS module resolution on the Rust engine against Python's resolver.

docs/reports/PHASE4_JSTS.md, section 4 and step 5: the engine reads the
project's workspace packages and tsconfigs on every run and resolves each
specifier its files import (`rust/cgr_graph_rs/src/engine/js_ts/resolve`),
where step 4a's bridge asked Python's import processor. These tests hold it
to Python's resolver answer for answer:

- **The differential corpus** (`js_ts_resolution_corpus`): generated
  workspaces, each request `(importer, specifier, require)` answered by
  Python's import processor (`_resolve_js_import_target`, with what the
  import pass notes of it: a relative specifier naming no file, a module a
  specifier written with its extension finds only as a folder's `index`)
  and by the engine (`js_ts_engine.js_ts_resolve`), every answer equal, and
  the project index hand-off's `js_package` and `js_tsconfig` lines the
  engine writes equal to Python's, byte for byte.
- **The corners** Python's own resolution tests and its fixes name: strings
  holding a lone surrogate or a NUL, a manifest nested past Python's
  recursion limit, an `extends` that climbs past the root, names that are
  not UTF-8, links, two configs in one folder.
- **Python's resolution tests' repositories through a run**: indexed
  with the family on Rust, the engine's fold held to Python's run table for
  table and its `index.txt` sections byte for byte
  (`test_js_ts_engine_definition_props._assert_same`).
- **The digest check**: each manifest and tsconfig the engine read comes
  back with the md5 of the bytes read, and one edited between the run's
  walk and that read marks the run's JS/TS files to be read again.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, js_ts_engine
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.handoff import _js_resolution_lines
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.js_configs import workspace_packages
from codebase_rag.tests import (
    test_ts_base_url_imports,
    test_ts_custom_conditions,
    test_ts_workspace_package_imports,
    test_tsconfig_jsonc,
)
from codebase_rag.tests.js_ts_resolution_corpus import Workspace, workspace
from codebase_rag.tests.recorded_answers import JS_TS_ANSWERS
from codebase_rag.tests.test_js_ts_engine_definition_props import Read, _assert_same
from codebase_rag.tests.test_symlink_policy import _make_undecodable
from codebase_rag.types_defs import (
    JsonValue,
    JsProjectIndex,
    JsTsIndexParts,
    JsTsResolved,
)
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "demo"
_SEED = 5005
_WORKSPACES = 160
_REQUESTS = 90
_SHOWN = 20
# The recorded answers' folder, and the names of those held there.
RESOLUTION = "resolution"
_GENERATED = "generated"
RESOLVED = (
    _GENERATED,
    "strings_no_path_holds",
    "nested_manifest",
    "extends_and_base_urls",
    "names_not_utf8",
    "links",
    "two_configs",
    "configs_at_any_depth",
    "components_and_vite",
    "svelte_library",
)
_SELECTION = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
# Deeper than Python's default recursion limit, well within what
# `json.loads` reads.
_DEEPER_THAN_RECURSION = 1500


def _engine_or_skip() -> None:
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_RESOLVE):
        pytest.skip("the extension lacks the engine's module resolution")


def _write(root: Path, files: Mapping[str, str | bytes]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return root


def _python(
    repo: Path, requests: list[tuple[str, str, bool]]
) -> tuple[list[JsTsResolved], list[str]]:
    """What Python's import processor answers for each request, with what
    the import pass notes of it, and the hand-off lines it writes of the
    packages and tsconfigs it read. Each request is made from a module of
    its own, so no note of one stands for another."""
    processor = ImportProcessor(
        repo_path=repo, project_name=_PROJECT, ingestor=None, function_registry=None
    )
    answers = []
    for at, (importer, specifier, require) in enumerate(requests):
        module_qn = f"{_PROJECT}{cs.SEPARATOR_DOT}request{at}"
        # A component's module keeps its extension, which says whose it is.
        if importer.endswith(cs.COMPONENT_EXTENSIONS):
            module_qn += PurePosixPath(importer).suffix
        processor.module_qn_to_file_path[module_qn] = repo / importer
        target = processor._resolve_js_import_target(specifier, module_qn, require)
        processor._note_unresolved_js_specifier(module_qn, specifier, target)
        written_whole = (
            specifier.startswith(cs.PATH_CURRENT_DIR)
            and processor._strip_js_extension(specifier) != specifier
        )
        answers.append(
            JsTsResolved(
                target.module_qn,
                target.is_package,
                specifier in processor.unresolved_specifiers.get(module_qn, ()),
                written_whole
                and target.module_qn in processor._js_missing_file_modules,
            )
        )
    assert workspace_packages(repo) == processor.js_workspace_packages
    js = JsProjectIndex(
        exports={},
        default_exports={},
        commonjs_exports={},
        packages=processor.js_workspace_packages,
        tsconfigs=processor.js_tsconfigs,
        overloads={},
    )
    return answers, sorted(_js_resolution_lines(repo, js))


def _differences(repo: Path, requests: list[tuple[str, str, bool]]) -> list[str]:
    """Every answer and hand-off line the engine gives otherwise than
    Python, for the repository at `repo`."""
    python, python_lines = _python(repo, requests)
    engine = js_ts_engine.js_ts_resolve(repo, _PROJECT, requests)
    differences = [
        f"{request}: - {expected} + {found}"
        for request, expected, found in zip(
            requests, python, engine.answers, strict=True
        )
        if expected != found
    ]
    lines = list(engine.lines)
    differences += [f"line - {line}" for line in python_lines if line not in lines]
    differences += [f"line + {line}" for line in lines if line not in python_lines]
    return differences


def _assert_resolved_alike(repo: Path, requests: list[tuple[str, str, bool]]) -> None:
    differences = _differences(repo, requests)
    assert not differences, (
        f"{len(differences)} differences in {repo.name}, - Python's, + the "
        "engine's:\n" + "\n".join(differences[:_SHOWN])
    )


def _answered(repo: Path, requests: list[tuple[str, str, bool]]) -> list[str]:
    """What the recorded answers hold of `repo`: a line for each request, by
    the workspace's name, the request's place and what it asks, and those of
    the packages and tsconfigs read. Escaped, as a name may hold a lone
    surrogate."""
    if JS_TS_ANSWERS.recording:
        answers, lines = _python(repo, requests)
    else:
        resolved = js_ts_engine.js_ts_resolve(repo, _PROJECT, requests)
        answers, lines = list(resolved.answers), list(resolved.lines)
    return [
        json.dumps([repo.name, *line], separators=(",", ":"))
        for line in (
            *((at, *asked, *answers[at]) for at, asked in enumerate(requests)),
            *((line,) for line in lines),
        )
    ]


def _hold(name: str, found: list[str]) -> None:
    """Holds the answers to those recorded from Python (`js_ts_recorded.py`),
    which were given on Linux: a file system may hold no name that is not
    UTF-8, or no link."""
    if sys.platform == "linux":
        JS_TS_ANSWERS.hold(f"{RESOLUTION}/{name}", found)


def _assert_resolved(
    name: str, repo: Path, requests: list[tuple[str, str, bool]]
) -> None:
    _assert_resolved_alike(repo, requests)
    _hold(name, _answered(repo, requests))


def _every_request(
    files: Mapping[str, str | bytes], specifiers: list[str]
) -> list[tuple[str, str, bool]]:
    """Each specifier asked from each JS/TS file, as an import and as a
    `require`."""
    importers = [rel for rel in files if not rel.endswith(".json")] or ["main.ts"]
    return [
        (importer, specifier, require)
        for importer in importers
        for specifier in specifiers
        for require in (False, True)
    ]


class TestTheEngineResolvesAsPython:
    def test_on_the_generated_corpus(self, tmp_path: Path) -> None:
        _engine_or_skip()
        rng = random.Random(_SEED)
        asked = 0
        answered: list[str] = []
        reached = set()
        for index in range(_WORKSPACES):
            made: Workspace = workspace(rng, _REQUESTS)
            repo = _write(tmp_path / f"w{index:03d}", made.files)
            _assert_resolved_alike(repo, made.requests)
            answered += _answered(repo, made.requests)
            asked += len(made.requests)
            reached.update(
                (found.is_package, found.unresolved, found.missing)
                for found in js_ts_engine.js_ts_resolve(
                    repo, _PROJECT, made.requests
                ).answers
            )

        _hold(_GENERATED, answered)
        # The corpus must not shrink unnoticed, and must reach every kind
        # of answer.
        assert asked == _WORKSPACES * _REQUESTS
        assert reached >= {
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (False, False, True),
        }

    def test_on_strings_no_path_holds(self, tmp_path: Path) -> None:
        # A lone surrogate in a name, a key, a target and a condition, and a
        # NUL: a str to Python, which a target, an alias and an `extends`
        # name no file by, and a condition still selects.
        _engine_or_skip()
        files = {
            "package.json": (
                '{"name": "@acme/\\ud800", "exports": {".": "./src/a.js"}}'
            ),
            "packages/s/package.json": (
                '{"name": "s", "exports": {"./x\\udfff": "./src/a.js", '
                '"./y": {"\\udcff": "./src/a.js", "default": "./src/b.js"}, '
                '"./z": "./src\\u0000/a.js", "./w": "./src/\\ud83d.js"}}'
            ),
            "packages/s/src/a.ts": "export const a = 1;\n",
            "packages/s/src/b.ts": "export const b = 1;\n",
            "tsconfig.json": (
                '{"extends": "./\\udcffbase.json", "compilerOptions": {"paths": '
                '{"@s/*": ["./src/\\ud800*"], "@n": ["./src\\u0000"]}, '
                '"customConditions": ["\\udcff"]}}'
            ),
            "src/a.ts": "export const a = 1;\n",
            "main.ts": "import './src/a';\n",
        }
        repo = _write(tmp_path / "repo", files)
        specifiers = ["s", "s/x", "s/y", "s/z", "s/w", "@s/a", "@n"]

        _assert_resolved(
            "strings_no_path_holds", repo, _every_request(files, specifiers)
        )

    def test_on_a_manifest_nested_past_the_recursion_limit(
        self, tmp_path: Path
    ) -> None:
        _engine_or_skip()
        target: JsonValue = "./src/a.js"
        for _ in range(_DEEPER_THAN_RECURSION):
            target = {"import": target, "require": None}
        files = {
            "packages/s/package.json": json.dumps(
                {"name": "s", "exports": {"./*": target}}
            ),
            "packages/s/src/a.ts": "export const a = 1;\n",
            "main.ts": "import 's/a';\n",
        }
        repo = _write(tmp_path / "repo", files)

        _assert_resolved(
            "nested_manifest", repo, _every_request(files, ["s/a", "s/b", "s"])
        )

    def test_on_an_extends_past_the_root_and_baseurls_of_every_type(
        self, tmp_path: Path
    ) -> None:
        _engine_or_skip()
        climb = "/".join([cs.PATH_PARENT_DIR] * (len(tmp_path.parts) + 3))
        files = {
            "tsconfig.json": json.dumps({"extends": [climb, "./base"]}),
            "base.json": json.dumps({"compilerOptions": {"baseUrl": "src"}}),
            "apps/tsconfig.json": json.dumps(
                {"extends": "../base.json", "compilerOptions": {"baseUrl": 2.5e300}}
            ),
            "apps/web/jsconfig.json": json.dumps(
                {"compilerOptions": {"baseUrl": ["x"]}}
            ),
            "apps/web/tsconfig.json": json.dumps({"compilerOptions": {"baseUrl": "."}}),
            "src/util.ts": "export const u = 1;\n",
            "apps/web/util.ts": "export const u = 1;\n",
            "apps/web/main.ts": "import 'util';\n",
            "apps/main.ts": "import 'util';\n",
            "main.ts": "import 'util';\n",
        }
        repo = _write(tmp_path / "repo", files)

        _assert_resolved(
            "extends_and_base_urls", repo, _every_request(files, ["util", "web/util"])
        )

    def test_on_names_that_are_not_utf8(self, tmp_path: Path) -> None:
        _engine_or_skip()
        files = {
            "packages/s/package.json": json.dumps(
                {"name": "s", "exports": {"./a": "./src/a\udcff.js"}}, ensure_ascii=True
            ),
            "tsconfig.json": json.dumps(
                {"compilerOptions": {"paths": {"@a": ["./src/a\udcff.ts"]}}},
                ensure_ascii=True,
            ),
            "main.ts": "import '@a';\n",
        }
        repo = _write(tmp_path / "repo", files)
        (repo / "src").mkdir()
        (repo / "packages/s/src").mkdir()
        _make_undecodable(repo / "src", b"a\xff.ts", "export const a = 1;\n")
        _make_undecodable(repo / "packages/s/src", b"a\xff.ts", "export const a = 1;\n")
        _make_undecodable(repo, b"pkg\xff")
        (repo / os.fsdecode(b"pkg\xff") / "package.json").write_text(
            '{"name": "hidden"}', encoding="utf-8"
        )

        _assert_resolved(
            "names_not_utf8", repo, _every_request(files, ["@a", "s/a", "hidden"])
        )

    @pytest.mark.skipif(
        sys.platform == cs.PLATFORM_WINDOWS, reason="links need privileges on Windows"
    )
    def test_on_links(self, tmp_path: Path) -> None:
        # Neither walk enters a link to a folder. A manifest that is a link is
        # refused; a config that is one is read where it resolves to, if that
        # is inside the repository, and so is a base.
        _engine_or_skip()
        files = {
            "real/package.json": json.dumps({"name": "real"}),
            "real/index.ts": "export const r = 1;\n",
            "real/tsconfig.json": json.dumps(
                {"compilerOptions": {"paths": {"@r": ["./index.ts"]}}}
            ),
            "other/index.ts": "export const o = 1;\n",
            "main.ts": "import 'real';\n",
            "in/util.ts": "export const u = 1;\n",
            "out/util.ts": "export const u = 1;\n",
            "base/util.ts": "export const u = 1;\n",
            "base/tsconfig.json": json.dumps({"extends": ["./in.json", "./out"]}),
            "shared/here.json": json.dumps({"compilerOptions": {"baseUrl": "."}}),
        }
        repo = _write(tmp_path / "repo", files)
        _write(
            tmp_path,
            {"beside.json": json.dumps({"compilerOptions": {"baseUrl": "."}})},
        )
        for link, target in (
            ("in/tsconfig.json", repo / "shared" / "here.json"),
            ("out/tsconfig.json", tmp_path / "beside.json"),
            ("base/in.json", repo / "shared" / "here.json"),
            ("base/out.json", tmp_path / "beside.json"),
        ):
            (repo / link).symlink_to(target)
        (repo / "linked").symlink_to(repo / "real", target_is_directory=True)
        (repo / "other" / "package.json").symlink_to(repo / "real" / "package.json")

        _assert_resolved(
            "links", repo, _every_request(files, ["real", "@r", "other", "util"])
        )

    def test_two_configs_of_one_folder_the_first_governs(self, tmp_path: Path) -> None:
        _engine_or_skip()
        files = {
            "app/tsconfig.json": json.dumps({"compilerOptions": {"baseUrl": "src"}}),
            "app/jsconfig.json": json.dumps(
                {"compilerOptions": {"baseUrl": "lib", "paths": {"#/*": ["lib/*"]}}}
            ),
            "app/src/util.ts": "export const s = 1;\n",
            "app/lib/util.ts": "export const l = 1;\n",
            "app/main.ts": "import 'util';\n",
        }
        repo = _write(tmp_path / "repo", files)

        _assert_resolved("two_configs", repo, _every_request(files, ["util", "#/util"]))

    def test_on_configs_at_any_depth_and_bases_in_packages(
        self, tmp_path: Path
    ) -> None:
        _engine_or_skip()
        alias = {"@/*": ["./src/*"]}
        files = {
            "config/package.json": json.dumps(
                {
                    "name": "@acme/config",
                    "exports": {
                        "./*": "./src/*",
                        "./*.json": {"types": "./src/*.json"},
                    },
                }
            ),
            "config/src/base.json": json.dumps({"compilerOptions": {"paths": alias}}),
            "config/src/src/util.ts": "export const c = 1;\n",
            "legacy/package.json": json.dumps(
                {"name": "legacy", "tsconfig": "./own.json"}
            ),
            "legacy/own.json": json.dumps(
                {"extends": "@acme/config/base.json", "compilerOptions": {"paths": {}}}
            ),
            "legacy/lib/tsconfig.json": json.dumps(
                {"compilerOptions": {"baseUrl": "."}}
            ),
            "a/b/c/d/tsconfig.json": json.dumps({"extends": "@acme/config/base.json"}),
            "a/b/c/d/src/util.ts": "export const d = 1;\n",
            "a/b/c/tsconfig.json": json.dumps(
                {"extends": ["@acme/config/base.json", "legacy"]}
            ),
            "a/b/tsconfig.json": json.dumps({"extends": ["legacy/lib", "@none/x"]}),
            "a/tsconfig.json": json.dumps({"compilerOptions": {"paths": alias}}),
            "a/src/util.ts": "export const a = 1;\n",
            "a/main.ts": "import '@/util';\n",
            "a/b/main.ts": "import '@/util';\n",
            "a/b/c/main.ts": "import '@/util';\n",
            "a/b/c/d/main.ts": "import '@/util';\n",
            "legacy/lib/x.ts": "export const x = 1;\n",
        }
        repo = _write(tmp_path / "repo", files)

        _assert_resolved(
            "configs_at_any_depth",
            repo,
            _every_request(files, ["@/util", "x", "legacy"]),
        )

        answers, _lines = _python(
            repo,
            [
                (f"{folder}/main.ts", specifier, False)
                for folder in ("a", "a/b", "a/b/c", "a/b/c/d")
                for specifier in ("@/util", "x")
            ],
        )
        # `a` maps the alias itself, `a/b` only inherits a `baseUrl`, `a/b/c`
        # inherits the empty table of the base listed last, and `a/b/c/d` the
        # alias of the package's config, by its longest matching `exports` key.
        assert [answer.module_qn for answer in answers] == [
            f"{_PROJECT}.a.src.util",
            "x",
            "@.util",
            f"{_PROJECT}.legacy.lib.x",
            "@.util",
            "x",
            f"{_PROJECT}.config.src.src.util",
            "x",
        ]

    def test_components_and_the_aliases_of_vite_configs(self, tmp_path: Path) -> None:
        _engine_or_skip()
        config = (
            "import {{ defineConfig }} from 'vite';\n"
            "export default defineConfig({{ resolve: {{ alias: {{\n"
            "  '@': fileURLToPath(new URL('{0}', import.meta.url)),\n"
            "  /* a file */ '@card': path.resolve(__dirname, '{0}/Card.vue'),\n"
            "  'no': process.cwd(), 'abs/': path.join(__dirname, '/etc'),\n"
            "}} }} }});\n"
        )
        files = {
            "vite.config.ts": config.format("./src"),
            "vite.config.cts": config.format("./ignored"),
            "tsconfig.json": '{"compilerOptions": {"paths": {"@/fmt": ["./lib/fmt.ts"]}}}',
            "main.ts": "",
            "lib/fmt.ts": "",
            "src/fmt.ts": "",
            "src/Card.vue": "<script>export default {}</script>",
            "src/Both.ts": "",
            "src/Both.svelte": "",
            "src/pages/index.astro": "",
            "app/main.js": "",
            # A config of its own: the project's above it adds nothing.
            "app/vite.config.js": (
                "const shared = {};\n"
                "export default { resolve: { alias: { '~': resolve(__dirname, 'lib'),"
                " ...shared, '~/': resolve(__dirname, 'web') } } };\n"
            ),
            "app/web/Panel.astro": "",
            "app/lib/x.js": "",
        }
        repo = _write(tmp_path / "repo", files)
        specifiers = [
            *("./src/Card", "./src/Card.vue", "./src/Card.js", "./src/Both"),
            *("./src/Both.svelte", "./src/pages", "./src/pages/index", "./src/No.vue"),
            *("@/fmt", "@/Card", "@/Card.vue", "@/Both", "@card", "@", "no", "abs/x"),
            *("~", "~/Panel", "~/x", "../src/Card", "./web/Panel.astro"),
        ]

        _assert_resolved("components_and_vite", repo, _every_request(files, specifiers))

        answers, _lines = _python(
            repo,
            [
                ("main.ts", specifier, False)
                for specifier in ("./src/Card", "@/fmt", "@/Card", "@card", "@/Both")
            ]
            + [("app/main.js", "~/Panel", False), ("app/main.js", "@/Card", False)],
        )
        assert [answer.module_qn for answer in answers] == [
            f"{_PROJECT}.src.Card.vue",
            f"{_PROJECT}.lib.fmt",
            f"{_PROJECT}.src.Card.vue",
            f"{_PROJECT}.src.Card.vue",
            f"{_PROJECT}.src.Both",
            f"{_PROJECT}.app.web.Panel.astro",
            "@.Card",
        ]

    def test_a_svelte_projects_library(self, tmp_path: Path) -> None:
        _engine_or_skip()
        files = {
            "src/lib/Card.svelte": "",
            "src/lib/util.ts": "",
            "src/lib/index.ts": "",
            "src/routes/+page.svelte": "",
            "src/routes/load.ts": "",
            "apps/web/src/src/lib/util.ts": "",
            "apps/web/src/src/routes/+page.svelte": "",
            # A config's alias is tried first.
            "aliased/tsconfig.json": (
                '{"compilerOptions": {"paths": {"$lib/*": ["./shared/*"]}}}'
            ),
            "aliased/shared/util.ts": "",
            "aliased/src/lib/util.ts": "",
            "aliased/src/lib/only.ts": "",
            "aliased/src/App.svelte": "",
            "outside/App.svelte": "",
        }
        repo = _write(tmp_path / "repo", files)
        specifiers = [
            *("$lib/Card.svelte", "$lib/Card", "$lib/util", "$lib/util.ts", "$lib"),
            *("$lib/", "$lib/index", "$lib/no", "$lib/../routes/load", "$lib/only"),
            "$lib/../../../../x",
        ]

        _assert_resolved("svelte_library", repo, _every_request(files, specifiers))

        answers, _lines = _python(
            repo,
            [
                ("src/routes/+page.svelte", "$lib/util", False),
                ("src/routes/load.ts", "$lib/util", False),
                ("src/routes/load.ts", "$lib/Card.svelte", False),
                ("apps/web/src/src/routes/+page.svelte", "$lib/util", False),
                ("aliased/src/App.svelte", "$lib/util", False),
                ("aliased/src/App.svelte", "$lib/only", False),
                ("outside/App.svelte", "$lib/util", False),
            ],
        )
        assert [answer.module_qn for answer in answers] == [
            f"{_PROJECT}.src.lib.util",
            "$lib.util",
            f"{_PROJECT}.src.lib.Card.svelte",
            f"{_PROJECT}.apps.web.src.src.lib.util",
            f"{_PROJECT}.aliased.shared.util",
            f"{_PROJECT}.aliased.src.lib.only",
            "$lib.util",
        ]

    def test_each_file_read_carries_the_md5_of_its_bytes(self, tmp_path: Path) -> None:
        _engine_or_skip()
        made = workspace(random.Random(_SEED), _REQUESTS)
        repo = _write(tmp_path / "repo", made.files)

        reads = js_ts_engine.js_ts_resolve(repo, _PROJECT, made.requests).reads

        assert reads
        for path, digest in reads:
            assert path.endswith(".json"), path
            data = (repo / path).read_bytes()
            assert digest == hashlib.md5(data, usedforsecurity=False).hexdigest()

    def test_the_constants_are_pythons(self) -> None:
        _engine_or_skip()
        made = engine_frame.engine()
        assert made is not None
        for name, values in made.JS_TS_RESOLUTION_NAMES:
            python = getattr(cs, name)
            if isinstance(python, str):
                assert values == [python], name
            elif isinstance(python, frozenset):
                assert values == sorted(python), name
            else:
                assert values == list(python), name
        builtin = made.JS_TS_RESOLUTION_NAMES
        assert {name for name, _ in builtin} >= {
            "JS_TS_MODULE_EXTENSIONS",
            "JS_EXPORT_CONDITIONS",
            "TSCONFIG_FILENAMES",
        }


# Repositories Python's resolution tests build, each one of their cases.
RESOLUTION_CORNERS: dict[str, dict[str, str]] = {
    "base_url": test_ts_base_url_imports._issue(),
    "base_url_jsconfig": test_ts_base_url_imports._issue("jsconfig.json"),
    "base_url_dot_slash": test_ts_base_url_imports._issue(base="./src"),
    "base_url_nested_parent": {
        **test_ts_base_url_imports._issue(config="app/tsconfig.json", base="../src"),
        "app/main.ts": (
            'import { formatPrice } from "lib/format";\n'
            "export function main() { return formatPrice(1); }\n"
        ),
    },
    "jsonc_alias": {
        "tsconfig.json": test_tsconfig_jsonc._REPRO,
        "components/ui/button.tsx": test_tsconfig_jsonc._BUTTON,
        "app/page.tsx": test_tsconfig_jsonc._PAGE,
    },
    "jsonc_t3_app": {
        "tsconfig.json": test_tsconfig_jsonc._T3_APP,
        "src/util.ts": "export function helper() { return 1; }\n",
        "src/app.ts": 'import { helper } from "~/util";\nhelper();\n',
    },
    "custom_conditions": {
        "package.json": json.dumps({"name": "root", "workspaces": ["packages/*"]}),
        "packages/mylib/package.json": test_ts_custom_conditions._SOURCE_FIRST,
        "packages/mylib/tsconfig.json": test_ts_custom_conditions._tsconfig(
            customConditions=[test_ts_custom_conditions._CONDITION]
        ),
        "packages/mylib/src/v4/index.ts": test_ts_custom_conditions._INDEX,
        "packages/mylib/src/tests/object.test.ts": test_ts_custom_conditions._CALLER,
    },
    "workspace_exports": {
        "packages/sdk/package.json": test_ts_workspace_package_imports._manifest(
            "@acme/sdk",
            exports={"./*": "./dist/*.js", ".": {"import": "./dist/index.js"}},
        ),
        "packages/sdk/src/admin.ts": test_ts_workspace_package_imports.ADMIN_SOURCE,
        "packages/sdk/src/index.ts": "export * from './admin';\n",
        "apps/web/main.ts": test_ts_workspace_package_imports.CALLER_SOURCE.format(
            specifier="@acme/sdk/admin"
        ),
        "apps/web/root.ts": test_ts_workspace_package_imports.CALLER_SOURCE.format(
            specifier="@acme/sdk"
        ),
        "apps/web/legacy.js": "const { AdminClient } = require('@acme/sdk/admin');\n",
    },
}


def _ts_parsers_or_skip() -> None:
    parsers, _queries = load_parsers()
    if not cs.JS_TS_LANGUAGES <= set(parsers):
        pytest.skip("the JS/TS parsers are not available")


class TestPythonsResolutionCasesThroughThePreview:
    @pytest.mark.parametrize("corner", sorted(RESOLUTION_CORNERS))
    def test_on_each_case(self, corner: str, tmp_path: Path) -> None:
        _engine_or_skip()
        repo = _write(tmp_path / "repo", RESOLUTION_CORNERS[corner])

        read = Read(repo, tmp_path)

        assert _assert_same(read) > 0
        kinds = {line.split("\t", 1)[0] for line in read.index.index_text.splitlines()}
        assert cs.HandoffKind.IMPORTS in kinds


def _index(repo: Path, state: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=state,
        index_engine=parse_index_engine(_SELECTION),
    )
    updater.run(force=True)
    return updater


def _hashes(state: Path) -> dict[str, str]:
    return json.loads((state / cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8"))


class TestAManifestEditedBeforeTheReadIsReadAgain:
    _FILES = {
        "tsconfig.json": json.dumps(
            {"compilerOptions": {"paths": {"@/*": ["./src/*"]}}}
        ),
        "package.json": json.dumps({"name": "demo-root"}),
        "src/util.ts": "export function u() { return 1; }\n",
        "main.ts": "import { u } from '@/util';\nexport function m() { return u(); }\n",
        "notes.py": "def f():\n    return 1\n",
    }

    def _run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: str | None
    ) -> dict[str, str]:
        _engine_or_skip()
        _ts_parsers_or_skip()
        repo = _write(tmp_path / "repo", self._FILES)
        read_ahead = GraphUpdater._read_js_ts_ahead

        def editing(updater: GraphUpdater, *args: object) -> None:
            # The same bytes each time: the `both` engine mode's runs of the
            # repository call this too, and must each read what the last
            # left.
            if edit is not None:
                (repo / edit).write_text(f"{self._FILES[edit]}\n", encoding="utf-8")
            read_ahead(updater, *args)

        monkeypatch.setattr(GraphUpdater, "_read_js_ts_ahead", editing)
        read: list[JsTsIndexParts] = []
        check = GraphUpdater._check_js_ts_resolution_reads

        def checking(
            updater: GraphUpdater,
            parts: JsTsIndexParts,
            files: Sequence[tuple[Path, str]],
            hashes: dict[str, str] | None,
        ) -> None:
            read.append(parts)
            check(updater, parts, files, hashes)

        monkeypatch.setattr(GraphUpdater, "_check_js_ts_resolution_reads", checking)
        state = tmp_path / "state"
        updater = _index(repo, state)
        assert updater.js_ts_engine_files is not None
        assert read
        for parts in read:
            reads = dict(parts.resolution_reads)
            assert {"tsconfig.json", "package.json"} <= reads.keys()
        return _hashes(state)

    @pytest.mark.parametrize("edit", ["tsconfig.json", "package.json"])
    def test_its_js_ts_files_are_marked_to_be_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: str
    ) -> None:
        hashes = self._run(tmp_path, monkeypatch, edit)

        assert hashes["main.ts"] == cs.HASH_CACHE_UNREADABLE
        assert hashes["src/util.ts"] == cs.HASH_CACHE_UNREADABLE
        assert hashes["notes.py"] != cs.HASH_CACHE_UNREADABLE

    def test_one_left_alone_marks_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hashes = self._run(tmp_path, monkeypatch, None)

        assert cs.HASH_CACHE_UNREADABLE not in hashes.values()
