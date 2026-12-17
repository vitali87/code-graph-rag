"""A JS/TS import naming a whole module keeps its IMPORTS edge on it (#2934)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater

_FILES = {
    "src/utils/strings.ts": "export function slug(s: string) {\n\treturn s;\n}\n",
    "src/utils/math.ts": (
        "export default function sum(a: number, b: number) {\n\treturn a + b;\n}\n"
        "export const PI = 3;\n"
    ),
    "src/utils/index.ts": (
        'import * as math from "./math";\nexport { math };\nexport const VERSION = "1";\n'
    ),
    "src/app.ts": (
        'import * as strings from "./utils/strings";\n'
        'import * as math from "./utils/math.js";\n\n'
        'export function run() {\n\treturn strings.slug("a") + math.default(1, 2);\n}\n'
    ),
    "src/mixed.ts": (
        'import sum, * as all from "./utils/math";\n'
        "export const b = sum(1, 2) + all.PI;\n"
    ),
    "src/named.ts": 'import { PI } from "./utils/math";\nexport const n = PI;\n',
    "src/dir.ts": 'import * as u from "./utils";\nexport const v = u.VERSION;\n',
    "src/pkg.ts": 'import * as path from "path";\nexport const p = path.join("a");\n',
    "src/req.js": 'const m = require("./utils/math");\nmodule.exports = m.PI;\n',
    "lib/util.ts": "export const x = 1;\n",
    "lib/util/fmt.ts": "export function f() {\n\treturn 1;\n}\n",
    "lib/use.ts": 'import * as fmt from "./util/fmt";\nexport const y = fmt.f();\n',
}


def test_whole_module_namespace_and_named_import_targets_and_calls(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    for rel, text in _FILES.items():
        (temp_repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (temp_repo / rel).write_text(text, encoding="utf-8")
    create_and_run_updater(temp_repo, mock_ingestor)

    prefix = f"{temp_repo.name}."
    imports: set[tuple[str, str, int, str | None]] = set()
    app_calls: set[str] = set()
    for c in mock_ingestor.ensure_relationship_batch.call_args_list:
        rel = c.args[1]
        if rel == cs.RelationshipType.IMPORTS.value:
            props = (
                c.kwargs.get("properties")
                or (c.args[3] if len(c.args) > 3 else {})
                or {}
            )
            imports.add(
                (
                    str(c.args[0][2]).removeprefix(prefix),
                    str(c.args[2][2]).removeprefix(prefix),
                    int(props.get(cs.KEY_LINE, 0)),
                    props.get(cs.KEY_IMPORTED_NAME),
                )
            )
        elif (
            rel == cs.RelationshipType.CALLS.value
            and str(c.args[0][2]).removeprefix(prefix) == "src.app.run"
        ):
            app_calls.add(str(c.args[2][2]).removeprefix(prefix))

    def _from(importer: str) -> set[tuple[str, int, str | None]]:
        return {(to, line, name) for frm, to, line, name in imports if frm == importer}

    for importer, expected in (
        ("src.app", {("src.utils.strings", 1, "*"), ("src.utils.math", 2, "*")}),
        ("src.utils.index", {("src.utils.math", 1, "*")}),
        ("src.mixed", {("src.utils.math", 1, "default"), ("src.utils.math", 1, "*")}),
        ("src.req", {("src.utils.math", 1, None)}),
        ("lib.use", {("lib.util.fmt", 1, "*")}),
        ("src.named", {("src.utils.math", 1, "PI")}),
        ("src.dir", {("src.utils.index", 1, "*")}),
        ("src.pkg", {("path", 1, "*")}),
    ):
        assert _from(importer) == expected, importer

    assert {frm for frm, to, _l, _n in imports if to == "src.utils.index"} == {
        "src.dir"
    }
    assert "src.utils.strings.slug" in app_calls
