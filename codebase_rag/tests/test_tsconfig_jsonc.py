"""tsconfig.json is read as JSONC, the way TypeScript reads it.

Comments were stripped with regexes that knew nothing of string literals, so
the `/*` in `"@/*"` or `"**/*.ts"` opened a "comment" running to the next
`*/`. The result was not JSON and the whole config was dropped without a
word: no `paths`, no `baseUrl`, and every `@/…` import became an external
package (issue #3178; shadcn-ui apps/v4: 0 importers of ui/button, 185 with
the config read).
"""

from __future__ import annotations

import codecs
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.js_configs import load_tsconfig_index
from codebase_rag.tests.conftest import needs_binding_permissions
from codebase_rag.types_defs import TsAlias, TsconfigRules
from evals.cgr_graph import _capture

_REPRO = """\
{
  "compilerOptions": {
    "jsx": "preserve",
    // path aliases
    "paths": { "@/*": ["./*"] }
  },
  "include": ["next-env.d.ts", "**/*.ts", "**/*.tsx"]
}
"""
_T3_APP = """\
{
  "compilerOptions": {
    /* Base Options: */
    "esModuleInterop": true,
    "skipLibCheck": true,

    /* Path Aliases */
    "baseUrl": ".",
    "paths": {
      "~/*": ["./src/*"]
    }
  },
  "include": ["next-env.d.ts", "**/*.ts", "**/*.tsx", "**/*.cjs", "**/*.js"],
  "exclude": ["node_modules"]
}
"""
_TANSTACK_START = """\
{
  "include": ["**/*.ts", "**/*.tsx"],
  "compilerOptions": {
    "target": "ES2022",
    /* Bundler mode */
    "moduleResolution": "bundler",
    "baseUrl": ".",
  }
}
"""
_SCHEMA = """\
{
  "$schema": "https://json.schemastore.org/tsconfig", // the editor schema
  "compilerOptions": { "paths": { "@app/*": ["src/app/*"], }, },
}
"""
_SLASH_STAR_IN_LINE_COMMENT = """\
{
  "compilerOptions": {
    // aliases: "@/*" maps to the root (see /* below)
    "paths": { "@/*": ["./*"] }
  },
  "include": ["**/*.ts"]
}
"""
_STRINGS = [
    "ends with a backslash \\",
    'an escaped " then // and /* inside',
    "a comma before a bracket ,]",
    "*/",
]

_BUTTON = """\
export function Button({ children }: { children?: unknown }) {
  return <button>{children}</button>;
}
"""
_PAGE = """\
import { Button } from "@/components/ui/button";
export default function Page() {
  return <Button>ok</Button>;
}
"""


def _ts_available() -> bool:
    return cs.SupportedLanguage.TSX in load_parsers()[0]


@pytest.fixture
def warnings() -> Iterator[list[str]]:
    seen: list[str] = []
    sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
    yield seen
    logger.remove(sink)


def _load(tmp_path: Path, text: str) -> TsconfigRules:
    (tmp_path / "tsconfig.json").write_text(text, encoding="utf-8")
    return load_tsconfig_index(tmp_path).governing[""]


@pytest.mark.parametrize(
    ("text", "aliases", "base_url"),
    [
        (_REPRO, (("@/", "./", True),), None),
        (_T3_APP, (("~/", "./src/", True),), ""),
        (_TANSTACK_START, (), ""),
        (_SCHEMA, (("@app/", "src/app/", True),), None),
        (_SLASH_STAR_IN_LINE_COMMENT, (("@/", "./", True),), None),
    ],
    ids=["repro", "t3-app", "tanstack-start", "schema-url", "slash-star-in-line"],
)
def test_a_commented_tsconfig_loads_with_its_strings_intact(
    tmp_path: Path,
    warnings: list[str],
    text: str,
    aliases: tuple[TsAlias, ...],
    base_url: str | None,
) -> None:
    rules = _load(tmp_path, text)
    assert rules.aliases == aliases
    assert rules.base_url == base_url
    assert warnings == []


def test_strings_keep_every_comment_and_comma_lookalike(
    tmp_path: Path, warnings: list[str]
) -> None:
    # The comment that makes the file JSONC is what used to send it through
    # the strip; every lookalike inside a string survives it. The conditions
    # are the strings a config's rules keep as they are written.
    options = json.dumps({"compilerOptions": {"customConditions": _STRINGS}})
    rules = _load(tmp_path, f"// x\n{options}")
    assert rules.custom_conditions == frozenset(_STRINGS)
    rules = _load(tmp_path, f"{options[:-1]}, /* c */ // t\n}}")
    assert rules.custom_conditions == frozenset(_STRINGS)
    assert warnings == []


@pytest.mark.skipif(not _ts_available(), reason="tsx grammar not available")
def test_the_alias_import_reaches_the_first_party_module(tmp_path: Path) -> None:
    root = tmp_path / "nextalias"
    (root / "components" / "ui").mkdir(parents=True)
    (root / "app").mkdir()
    (root / "components" / "ui" / "button.tsx").write_text(_BUTTON, encoding="utf-8")
    (root / "app" / "page.tsx").write_text(_PAGE, encoding="utf-8")
    (root / "tsconfig.json").write_text(_REPRO, encoding="utf-8")
    ingestor = _capture(root, "nextalias")
    imports = {
        (str(src), str(dst))
        for _fl, src, rel, _tl, dst in ingestor.rels
        if rel == cs.RelationshipType.IMPORTS
    }
    assert ("nextalias.app.page", "nextalias.components.ui.button") in imports, imports
    externals = {
        str(dst)
        for _fl, _src, rel, label, dst in ingestor.rels
        if rel == cs.RelationshipType.IMPORTS and label == cs.NodeLabel.EXTERNAL_MODULE
    }
    assert not {qn for qn in externals if qn.startswith("@")}, externals


def test_an_unparseable_tsconfig_is_named_once(
    tmp_path: Path, warnings: list[str]
) -> None:
    text = '{"compilerOptions": {"paths": {"@/*": ["./*"]}'
    assert _load(tmp_path, text).aliases == ()
    assert _load(tmp_path, text).aliases == ()
    named = [w for w in warnings if str(tmp_path / "tsconfig.json") in w]
    assert len(named) == 1, warnings


@pytest.mark.parametrize(
    "unreadable",
    ["not-utf-8", pytest.param("permission-denied", marks=needs_binding_permissions)],
)
def test_an_unreadable_tsconfig_is_named_once(
    tmp_path: Path, warnings: list[str], unreadable: str
) -> None:
    # CodeRabbit, PR #3229: a config that is found but cannot be read or
    # decoded loses its `paths` and `baseUrl` all the same (a Latin-1 file
    # crashed the run with UnicodeDecodeError, then was dropped unnamed).
    cfg = tmp_path / "tsconfig.json"
    if unreadable == "permission-denied":
        cfg.write_text(_REPRO, encoding="utf-8")
        cfg.chmod(0)
    else:
        cfg.write_bytes(_REPRO.replace("preserve", "pr\u00e9serve").encode("latin-1"))
    for _ in range(2):
        assert load_tsconfig_index(tmp_path).governing[""].aliases == ()
    assert len([w for w in warnings if str(cfg) in w]) == 1, warnings


def test_a_bom_does_not_lose_the_config(tmp_path: Path, warnings: list[str]) -> None:
    # TypeScript accepts a UTF-8 BOM; the strict parse rejected it.
    bom = codecs.BOM_UTF8.decode("utf-8") + _REPRO
    assert _load(tmp_path, bom).aliases == (("@/", "./", True),)
    assert warnings == []


def test_plain_json_still_loads_quietly(tmp_path: Path, warnings: list[str]) -> None:
    # Negatives: strict JSON is read as before, and a config that is not an
    # object is no config, without a warning either way.
    plain = '{"compilerOptions": {"baseUrl": "src"}}'
    assert _load(tmp_path, plain).base_url == "src/"
    assert _load(tmp_path, "[1, 2]").base_url is None
    assert warnings == []
