"""TS/JS files whose name carries a dot (issue #2565)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_node_names,
    get_relationships,
)

URL_TS = "export function getPath(u: string): string { return u }\n"
URL_CONSUMER = (
    "import { getPath } from './url'\n"
    "export function t1(): string { return getPath('a') }\n"
)

USERS_SERVICE = (
    "export class UsersService { findAll(): string[] { return [] } }\n"
    "export function helper(): number { return 1 }\n"
)
USERS_CONTROLLER = (
    "import { UsersService, helper } from './users.service'\n"
    "export class UsersController {\n"
    "  constructor(private readonly users: UsersService) {}\n"
    "  list(): string[] { helper(); return this.users.findAll() }\n"
    "}\n"
)
USERS_MODULE = (
    "import { UsersController } from './users.controller'\n"
    "import { UsersService } from './users.service'\n"
    "export const providers = [UsersController, UsersService]\n"
)
NEST_MAIN = (
    "import { providers } from './users/users.module'\n"
    "import { UsersService } from './users/users.service'\n"
    "export function boot(): number {\n"
    "  new UsersService().findAll()\n"
    "  return providers.length\n"
    "}\n"
)


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")


def _index(root: Path, files: dict[str, str]) -> tuple[MagicMock, MagicMock]:
    _write(root, files)
    ingestor = MagicMock()
    updater = create_and_run_updater(root, ingestor, skip_if_missing="typescript")
    return ingestor, updater


def _tail(qn: str) -> str:
    return qn.split(cs.SEPARATOR_DOT, 1)[1]


def _imports(ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (_tail(c.args[0][2]), _tail(c.args[2][2]))
        for c in get_relationships(ingestor, cs.RelationshipType.IMPORTS)
        if c.args[2][0] == cs.NodeLabel.MODULE
    }


def _external_imports(ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (_tail(c.args[0][2]), c.args[2][2])
        for c in get_relationships(ingestor, cs.RelationshipType.IMPORTS)
        if c.args[2][0] == cs.NodeLabel.EXTERNAL_MODULE
    }


def _calls(ingestor: MagicMock) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for c in get_relationships(ingestor, cs.RelationshipType.CALLS):
        props = c.kwargs.get("properties") or {}
        out[(_tail(c.args[0][2]), _tail(c.args[2][2]))] = props.get(
            cs.KEY_RESOLUTION, ""
        )
    return out


def _modules(ingestor: MagicMock) -> set[str]:
    return {_tail(qn) for qn in get_node_names(ingestor, cs.NodeLabel.MODULE)}


def test_dotted_importer_siblings_parent_index_and_unresolved(temp_repo: Path) -> None:
    ingestor, updater = _index(
        temp_repo / "tsdot",
        {
            "src/url.ts": URL_TS,
            "src/url.test.ts": URL_CONSUMER,
            "src/url.spec.ts": URL_CONSUMER,
            "src/other.test.ts": URL_CONSUMER,
            "src/consumer.ts": URL_CONSUMER,
        },
    )
    imports = _imports(ingestor)
    calls = _calls(ingestor)
    for importer in ("url.test", "url.spec", "other.test", "consumer"):
        assert (f"src.{importer}", "src.url") in imports
        assert calls.get((f"src.{importer}.t1", "src.url.getPath")) == (
            cs.EdgeResolution.EXACT
        )
    assert not updater.factory.import_processor.unresolved_specifiers

    idx_body = (
        "import { fromIndex } from '.'\n"
        "import { fromLib } from '../lib'\n"
        "export function t1(): number { return fromIndex() + fromLib() }\n"
    )
    idx_ing, _ = _index(
        temp_repo / "tsidx",
        {
            "src/utils/index.ts": "export function fromIndex(): number { return 1 }\n",
            "src/utils/url.ts": URL_TS,
            "src/lib/index.ts": "export function fromLib(): number { return 2 }\n",
            "src/utils/url.test.ts": idx_body,
            "src/utils/plain.ts": idx_body,
        },
    )
    idx_imports = _imports(idx_ing)
    idx_calls = _calls(idx_ing)
    for importer in ("src.utils.url.test", "src.utils.plain"):
        assert (importer, "src.utils.index") in idx_imports
        assert (importer, "src.lib.index") in idx_imports
        assert (importer, "src.utils.url") not in idx_imports
    for callee in ("src.utils.index.fromIndex", "src.lib.index.fromLib"):
        dotted = idx_calls.get(("src.utils.url.test.t1", callee))
        assert dotted is not None and dotted == idx_calls.get(
            ("src.utils.plain.t1", callee)
        )


def test_dotted_targets_nest_layout_esm_reexports_and_tsconfig_alias(
    temp_repo: Path,
) -> None:
    nest_ing, nest_upd = _index(
        temp_repo / "tsnest",
        {
            "src/users/users.service.ts": USERS_SERVICE,
            "src/users/users.controller.ts": USERS_CONTROLLER,
            "src/users/users.module.ts": USERS_MODULE,
            "src/main.ts": NEST_MAIN,
        },
    )
    assert {
        ("src.users.users.controller", "src.users.users.service"),
        ("src.users.users.module", "src.users.users.controller"),
        ("src.users.users.module", "src.users.users.service"),
        ("src.main", "src.users.users.module"),
        ("src.main", "src.users.users.service"),
    } <= _imports(nest_ing)
    nest_calls = _calls(nest_ing)
    list_qn = "src.users.users.controller.UsersController.list"
    assert nest_calls.get((list_qn, "src.users.users.service.helper")) == (
        cs.EdgeResolution.EXACT
    )
    assert (list_qn, "src.users.users.service.UsersService.findAll") in nest_calls
    assert not nest_upd.factory.import_processor.unresolved_specifiers

    # ESM `.js` specifier, barrel re-exports, and tsconfig path alias onto dotted files.
    alias_root = temp_repo / "tsalias"
    alias_ing, _ = _index(
        alias_root,
        {
            "tsconfig.json": json.dumps(
                {"compilerOptions": {"paths": {"@app/*": ["src/*"]}}}
            ),
            "src/hello/hello.module.ts": "export function hello(): number { return 1 }\n",
            "src/app.module.ts": (
                "import { hello } from './hello/hello.module.js'\n"
                "export function boot(): number { return hello() }\n"
            ),
            "src/users/users.service.ts": USERS_SERVICE,
            "src/users/users.dto.ts": "export class UserDto { id = 1 }\n",
            "src/users/index.ts": (
                "export { UsersService } from './users.service'\n"
                "export { UserDto as Dto } from './users.dto'\n"
            ),
            "src/utils/cli-colors.util.ts": "export function yellow(s: string): string { return s }\n",
            "src/main.ts": (
                "import { UsersService } from './users'\n"
                "import { yellow } from '@app/utils/cli-colors.util.js'\n"
                "export function boot(): string { return yellow(String(UsersService)) }\n"
            ),
        },
    )
    imports = _imports(alias_ing)
    assert {
        ("src.app.module", "src.hello.hello.module"),
        ("src.users.index", "src.users.users.service"),
        ("src.users.index", "src.users.users.dto"),
        ("src.main", "src.users.index"),
        ("src.main", "src.utils.cli-colors.util"),
    } <= imports
    assert (
        _calls(alias_ing).get(("src.app.module.boot", "src.hello.hello.module.hello"))
        == cs.EdgeResolution.EXACT
    )


def test_dotted_directories_and_whole_module_namespace_imports(temp_repo: Path) -> None:
    dir_ing, _ = _index(
        temp_repo / "tsdotdir",
        {
            "src/v1.2/b.ts": "export function helper(): number { return 1 }\n",
            "src/v1.2/a.ts": (
                "import { helper } from './b'\n"
                "export function run(): number { return helper() }\n"
            ),
            "src/main.ts": (
                "import { helper } from './v1.2/b'\n"
                "export function boot(): number { return helper() }\n"
            ),
            "src/app.ts": "export const name = 'app'\n",
            "src/app.config.ts": "export const port = 1\n",
            "src/cfg_esm.ts": (
                "import * as config from './app.config'\n"
                "export function boot(): number { return config.port }\n"
            ),
            "src/cfg_cjs.js": (
                "const config = require('./app.config')\n"
                "module.exports = { port: config.port }\n"
            ),
            "src/idx_dir/index.ts": "export const x = 1\n",
            "src/idx_dir/utils.ts": "export function u(): number { return 1 }\n",
            "src/idx_dir/app.ts": (
                "import * as utils from './utils'\n"
                "export function run(): number { return utils.u() }\n"
            ),
        },
    )
    imports = _imports(dir_ing)
    assert {
        ("src.v1.2.a", "src.v1.2.b"),
        ("src.main", "src.v1.2.b"),
        ("src.cfg_esm", "src.app.config"),
        ("src.cfg_cjs", "src.app.config"),
        ("src.idx_dir.app", "src.idx_dir.utils"),
    } <= imports
    assert ("src.cfg_esm", "src.app") not in imports
    assert ("src.cfg_cjs", "src.app") not in imports
    assert ("src.idx_dir.app", "src.idx_dir.index") not in imports

    for ext in (".ts", ".js"):
        ing, _ = _index(
            temp_repo / f"dotteddir_{ext[1:]}",
            {
                f"src/v1/index{ext}": "export function foo() { return 1 }\n",
                f"src/v1.2/index{ext}": "export function bar() { return 2 }\n",
                f"src/v1.3/util{ext}": "export function baz() { return 3 }\n",
                f"src/main{ext}": (
                    "import { foo } from './v1'\n"
                    "import { bar } from './v1.2'\n"
                    "import { baz } from './v1.3'\n"
                    "export function run() { return foo() + bar() + baz() }\n"
                ),
            },
        )
        imp = _imports(ing)
        assert ("src.main", "src.v1.2.index") in imp and (
            "src.main",
            "src.v1.index",
        ) in imp
        assert not any(dst.startswith("src.v1.3") for _s, dst in imp)


def test_commonjs_tsx_jsx_mjs_cjs_dotted_files(temp_repo: Path) -> None:
    ingestor, _ = _index(
        temp_repo / "jsflavours",
        {
            "src/users.service.js": (
                "function helper() { return 1 }\n"
                "function other() { return 2 }\n"
                "module.exports = { helper, other }\n"
            ),
            "src/users.controller.js": (
                "const { helper } = require('./users.service')\n"
                "function list() { return helper() }\nmodule.exports = { list }\n"
            ),
            "src/users.test.js": (
                "const svc = require('./users.service')\n"
                "function t() { return svc.other() }\nmodule.exports = { t }\n"
            ),
            "src/Button.tsx": "export function Button(): string { return 'b' }\n",
            "src/Button.stories.tsx": (
                "import { Button } from './Button'\n"
                "export function Primary(): string { return Button() }\n"
            ),
            "src/Card.jsx": "export function Card() { return 'c' }\n",
            "src/Card.test.jsx": (
                "import { Card } from './Card'\nexport function t() { return Card() }\n"
            ),
            "tools/vite.plugins.mjs": "export function plugins() { return [] }\n",
            "tools/vite.config.mjs": (
                "import { plugins } from './vite.plugins.mjs'\n"
                "export function config() { return plugins() }\n"
            ),
            "tools/jest.setup.cjs": "function setup() { return 1 }\nmodule.exports = { setup }\n",
            "tools/jest.config.cjs": (
                "const { setup } = require('./jest.setup.cjs')\n"
                "function config() { return setup() }\nmodule.exports = { config }\n"
            ),
        },
    )
    assert {
        ("src.users.controller", "src.users.service"),
        ("src.users.test", "src.users.service"),
        ("src.Button.stories", "src.Button"),
        ("src.Card.test", "src.Card"),
        ("tools.vite.config", "tools.vite.plugins"),
        ("tools.jest.config", "tools.jest.setup"),
    } <= _imports(ingestor)
    calls = _calls(ingestor)
    assert ("src.users.controller.list", "src.users.service.helper") in calls
    assert ("src.users.test.t", "src.users.service.other") in calls
    assert calls.get(("src.Button.stories.Primary", "src.Button.Button")) == (
        cs.EdgeResolution.EXACT
    )
    assert calls.get(("src.Card.test.t", "src.Card.Card")) == cs.EdgeResolution.EXACT
    assert ("tools.vite.config.config", "tools.vite.plugins.plugins") in calls
    assert ("tools.jest.config.config", "tools.jest.setup.setup") in calls


def test_dotted_filename_boundaries_and_unchanged_neighbours(temp_repo: Path) -> None:
    # Plain file + dotted QN + named import beside dotted sibling (`{ test } from './url'`).
    ing1, _ = _index(
        temp_repo / "tsplain",
        {
            "src/users.ts": "export function findUser(): number { return 1 }\n",
            "src/url.ts": "export function test(): number { return 1 }\n",
            "src/url.test.ts": "export const x = 1\n",
            "src/main.ts": (
                "import { findUser } from './users'\n"
                "import { test } from './url'\n"
                "export function boot(): number { return findUser() + test() }\n"
            ),
        },
    )
    assert {"src.users", "src.main", "src.url.test"} <= _modules(ing1)
    assert _imports(ing1) == {("src.main", "src.users"), ("src.main", "src.url")}
    assert _calls(ing1) == {
        ("src.main.boot", "src.users.findUser"): cs.EdgeResolution.EXACT,
        ("src.main.boot", "src.url.test"): cs.EdgeResolution.EXACT,
    }

    # Missing dotted target stays unresolved; Python module & npm dotted package not captured.
    ing2, upd2 = _index(
        temp_repo / "tsbounds",
        {
            "src/users.ts": "export const x = 1\n",
            "helpers/__init__.py": "",
            "helpers/v1.py": "def go():\n    return 1\n",
            "src/lodash.debounce.ts": "export default function debounce(): number { return 1 }\n",
            "src/main.ts": (
                "import { UsersService } from './users.service'\n"
                "import { go } from '../helpers.v1'\n"
                "import debounce from 'lodash.debounce'\n"
                "export function boot(): number { return debounce() }\n"
            ),
        },
    )
    assert "helpers.v1" in _modules(ing2)
    assert _imports(ing2) == set()
    assert ("src.main", "lodash.debounce") in _external_imports(ing2)
    assert ("src.main.boot", "src.lodash.debounce.debounce") not in _calls(ing2)
    specifiers = {
        _tail(k): v
        for k, v in upd2.factory.import_processor.unresolved_specifiers.items()
    }
    assert "./users.service" in specifiers["src.main"]
