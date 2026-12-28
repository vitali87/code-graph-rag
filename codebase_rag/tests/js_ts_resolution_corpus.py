"""The JS/TS module resolution corpus: workspaces generated from the pieces
each rule of resolution reads, and the specifiers asked of each
(docs/reports/PHASE4_JSTS.md, section 4).

`test_js_ts_engine_resolution.py` writes each workspace to disk and holds
the Rust engine's answer to every request (`js_ts_engine.js_ts_resolve`) to
what Python's import processor answers. A workspace holds source files in
folders a specifier can reach (an `index` of a folder, a file beside a
folder of its stem, a dotted name, a build output beside its source), the
project's own packages (`package.json` names that are prefixes of each
other, nested and duplicated, unreadable or not objects; `exports` maps of
strings, conditions in any order, `customConditions` among them, patterns
with prefixes and suffixes, `null` blocks, fallback lists; `main`,
`module`, `types`, and `tsconfig`), and tsconfigs and jsconfigs at any
depth, read as JSONC (comments, trailing commas, a BOM), with `paths` of
every shape, an empty table too, a `baseUrl` of any JSON type,
`customConditions` and `extends` chains that are relative, lists, missing
`.json`, cyclic, outside the root or past it, or name a package. The specifiers are relative, aliases,
`baseUrl` names, package names and subpaths, externals and schemes, each
asked from files at every depth, as an import and as a `require`.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import NamedTuple

from codebase_rag.types_defs import JsonValue

FOLDERS = (
    "",
    "src",
    "src/lib",
    "lib",
    "packages",
    "packages/a",
    "packages/a/src",
    "packages/a/dist",
    "packages/b",
    "packages/b/src/utils",
    "apps",
    "apps/web",
    "apps/web/src",
    "apps/web.test",
    "a.b",
    "a/b",
    "shared",
    "deep/er/three",
    "node_modules/dep",
    ".hidden",
    "dist",
    "build/out",
    "fmt",
)
STEMS = (
    "index",
    "util",
    "main",
    "admin",
    "Admin",
    "a.b",
    "fmt",
    "format",
    "x",
    "lodash",
)
SOURCE_EXTENSIONS = (".ts", ".tsx", ".js", ".mjs", ".cjs", ".d.ts", ".jsx", ".mts")
PACKAGE_NAMES = (
    "@acme/sdk",
    "@acme/sdk-extras",
    "@acme/sdk/admin",
    "util",
    "lib",
    "@scope/pkg",
    "demo",
    "react",
    "x",
)
CONDITIONS = (
    "import",
    "require",
    "default",
    "module",
    "types",
    "node",
    "browser",
    "development",
    "source",
    "custom",
)
TARGETS = (
    "./src/admin.js",
    "./src/index.ts",
    "./dist/admin.js",
    "./dist/*.js",
    "./src/*",
    "./*",
    "./lib/*.mjs",
    "./build/*/index.js",
    "../escape.js",
    "/abs.js",
    "./index.d.ts",
    "./util",
    "./out/util.js",
    "./src/utils/*.js",
    "./dist",
    "././src/x.js",
    "./.hidden/x.js",
    "./node_modules/dep/x.js",
    "./x*y.js",
    "",
    "./base.json",
    "./*.json",
    "./*",
    "./tsconfig.json",
    "../../base.json",
)
EXPORT_KEYS = (
    ".",
    "./*",
    "./admin",
    "./utils/*.js",
    "./internal/*",
    "./x*y",
    "./*.js",
    "./a*",
    "./admin*",
    "*",
    "import",
    "./",
    "./base",
    "./base*",
    "./*.json",
    "./b*.json",
)
BASE_URLS: tuple[JsonValue, ...] = (
    ".",
    "src",
    "./src",
    "../shared",
    "/abs",
    "",
    "src/",
    "..",
    1,
    True,
    ["src"],
    None,
)
PATHS_PATTERNS = ("@/*", "~lib", "*", "@app/*", "x*y", "lib/*", "@acme/sdk", "util")
PATHS_TARGETS = (
    "./src/*",
    "src/lib/index.ts",
    "src/*",
    "app/*",
    "./*",
    "../shared/*",
    "lib/*.ts",
    "src/util",
    "/abs/*",
    "..x/*",
    "packages/a/src/*",
)
EXTENDS = (
    "./tsconfig.base.json",
    "../tsconfig.json",
    "./base",
    "./tsconfig.json",
    "@tsconfig/node20",
    "/".join([".."] * 30),
    "../../shared/tsconfig.json",
    "./missing.json",
    ".",
    "@acme/sdk",
    "@acme/sdk/base.json",
    "@acme/sdk/base",
    "@acme/sdk/src",
    "lib",
    "util/tsconfig.base",
    "@scope/pkg/base.json",
    "x/../base",
    "/base.json",
)
CONFIG_FOLDERS = (
    "",
    "apps/web",
    "apps/web/src",
    "packages/a",
    "packages/a/src",
    "packages/b",
    "lib",
    "a.b",
    "a/b",
    "shared",
    "deep/er/three",
    "fmt",
)
CONFIG_NAMES = ("tsconfig.json", "tsconfig.base.json", "jsconfig.json", "base.json")
RELATIVE = (
    "./util",
    "./util.js",
    "../src/util",
    "./fmt.js",
    "./fmt",
    "./fmt/",
    ".",
    "..",
    "../../..",
    "./a.b",
    "./a.b.js",
    "./index",
    "./missing",
    "./Admin",
    "./admin.ts",
    "./x.d.ts",
    "../lib",
    "./.js",
    ".hidden",
    "./src/../src/util.mjs",
)
BARE = (
    "@/util",
    "@/lib/index",
    "~lib",
    "lib/format",
    "util",
    "format",
    "react",
    "lodash",
    "node:fs",
    "npm:left-pad",
    "ext:deno/x",
    "HTTPS://x.y/z.js",
    "data:text/javascript,1",
    "@acme/sdk-extras/admin",
    "@acme",
    "@",
    "",
    "@app/main",
    "xy",
    "x/y",
    "shared/util",
)


class Workspace(NamedTuple):
    """A generated repository, `(path from the root, bytes)` for each file,
    and the requests asked of it, `(importer's path, specifier, require)`."""

    files: dict[str, bytes]
    requests: list[tuple[str, str, bool]]


def _pick[T](rng: random.Random, items: Sequence[T]) -> T:
    return items[rng.randrange(len(items))]


def _joined(folder: str, name: str) -> str:
    return f"{folder}/{name}" if folder else name


def _target(rng: random.Random, depth: int = 0) -> JsonValue:
    roll = rng.random()
    if depth >= 3 or roll < 0.45:
        return _pick(rng, TARGETS)
    if roll < 0.55:
        return None
    if roll < 0.7:
        return [_target(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    keys = rng.sample(CONDITIONS, rng.randint(1, 4))
    return {key: _target(rng, depth + 1) for key in keys}


def _exports(rng: random.Random) -> JsonValue:
    roll = rng.random()
    if roll < 0.2:
        return _pick(rng, TARGETS)
    if roll < 0.35:
        keys = rng.sample(CONDITIONS, rng.randint(0, 3))
        return {key: _target(rng, 1) for key in keys}
    if roll < 0.4:
        return _pick(rng, ([], None, 3, [_pick(rng, TARGETS)]))
    keys = rng.sample(EXPORT_KEYS, rng.randint(1, 5))
    return {key: _target(rng) for key in keys}


def _manifest(rng: random.Random) -> bytes:
    roll = rng.random()
    if roll < 0.04:
        return b"{not json"
    if roll < 0.07:
        return b'["@acme/sdk"]'
    data: dict[str, JsonValue] = {}
    name_roll = rng.random()
    if name_roll < 0.9:
        data["name"] = _pick(rng, PACKAGE_NAMES)
    elif name_roll < 0.95:
        data["name"] = _pick(rng, ("", 7, None))
    if rng.random() < 0.7:
        data["exports"] = _exports(rng)
    for key in ("main", "module", "types"):
        if rng.random() < 0.25:
            data[key] = _pick(rng, (*TARGETS, 1))
    if rng.random() < 0.3:
        data["tsconfig"] = _pick(rng, ("base.json", "./base", "../base.json", 1, ""))
    text = json.dumps(data, indent=rng.choice((None, 2)))
    if rng.random() < 0.1:
        # A duplicated key: a dict keeps its first place and its last value.
        text = text.replace("{", '{"name": "@acme/dup", ', 1)
    encoded = text.encode()
    return b"\xef\xbb\xbf" + encoded if rng.random() < 0.1 else encoded


def _jsonc(rng: random.Random, data: JsonValue) -> bytes:
    text = json.dumps(data, indent=2)
    if rng.random() < 0.4:
        text = text.replace("{\n", "{\n  // a comment with /* and @/*\n", 1)
    if rng.random() < 0.3:
        text = text.replace('"', '/* "x" */ "', 1)
    if rng.random() < 0.4:
        text = text.replace("]", ",]").replace("\n}", ",\n}")
    if rng.random() < 0.1:
        text = text.replace("\n", "\r\n")
    if rng.random() < 0.05:
        text = text + "\n// unterminated /* comment"
    encoded = text.encode()
    return b"\xef\xbb\xbf" + encoded if rng.random() < 0.1 else encoded


def _tsconfig(rng: random.Random) -> bytes:
    options: dict[str, JsonValue] = {}
    if rng.random() < 0.6:
        options["baseUrl"] = _pick(rng, BASE_URLS)
    if rng.random() < 0.6:
        options["paths"] = {
            _pick(rng, PATHS_PATTERNS): rng.choice(
                (
                    [_pick(rng, PATHS_TARGETS)],
                    [_pick(rng, PATHS_TARGETS), _pick(rng, PATHS_TARGETS)],
                    [],
                    _pick(rng, PATHS_TARGETS),
                    [3],
                )
            )
            for _ in range(rng.randint(0, 4))
        }
    if rng.random() < 0.3:
        options["customConditions"] = rng.choice(
            (["source"], ["development", "custom"], [], "source", ["source", 1])
        )
    data: dict[str, JsonValue] = {}
    if rng.random() < 0.9:
        data["compilerOptions"] = options
    if rng.random() < 0.5:
        data["extends"] = (
            _pick(rng, EXTENDS)
            if rng.random() < 0.7
            else [_pick(rng, EXTENDS), _pick(rng, EXTENDS)]
        )
    if rng.random() < 0.03:
        return b'{"compilerOptions": '
    return _jsonc(rng, data)


def workspace(rng: random.Random, requests: int) -> Workspace:
    """One workspace and `requests` requests of it."""
    files: dict[str, bytes] = {}
    for _ in range(rng.randint(8, 30)):
        folder = _pick(rng, FOLDERS)
        name = f"{_pick(rng, STEMS)}{_pick(rng, SOURCE_EXTENSIONS)}"
        files[_joined(folder, name)] = b"export const x = 1;\n"
    for folder in rng.sample(FOLDERS, rng.randint(1, 6)):
        files[_joined(folder, "package.json")] = _manifest(rng)
    for _ in range(rng.randint(0, 9)):
        folder = _pick(rng, CONFIG_FOLDERS)
        files[_joined(folder, _pick(rng, CONFIG_NAMES))] = _tsconfig(rng)
    importers = [path for path in files if not path.endswith(".json")]
    asked = [
        (
            _pick(rng, importers),
            _pick(rng, RELATIVE if rng.random() < 0.4 else BARE + PACKAGE_NAMES)
            + (
                rng.choice(("", "/admin", "/utils/a.js", "/x", "/"))
                if rng.random() < 0.3
                else ""
            ),
            rng.random() < 0.3,
        )
        for _ in range(requests)
    ]
    return Workspace(files, asked)
