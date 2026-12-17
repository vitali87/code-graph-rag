"""JS/TS `hardcoded_secret` sees every way a name is bound to a literal (issues #2866, #2779)."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_ast_grep_analyzer import _fire

pytest.importorskip("ast_grep_py")

HARDCODED_SECRET = "hardcoded_secret"
_FILES = ("app.js", "app.ts", "app.tsx")


def _flagged(tmp_path: Path, file_name: str, src: str) -> list[int]:
    return sorted(
        int(p[cs.KEY_START_LINE])
        for p in _fire(tmp_path, file_name, src)
        if p[cs.KEY_NAME] == HARDCODED_SECRET
    )


def test_hardcoded_secret_alt_forms_and_template_literals_flagged(
    tmp_path: Path,
) -> None:
    forms_src = (
        "// app\n"
        'const password = "s3cr3t_value_long";\n'
        'let api_key = "s3cr3t_value_long";\n'
        "function setup() {\n"
        '  this.token = "s3cr3t_value_long";\n'
        '  globalThis.secret = "s3cr3t_value_long";\n'
        "}\n"
        'const config = { password: "s3cr3t_value_long" };\n'
        'class Client { api_key = "s3cr3t_value_long"; }\n'
        "let db_password;\n"
        'db_password = "s3cr3t_value_long";\n'
        'settings["api_key"] = "s3cr3t_value_long";\n'
        'const headers = { "auth_token": "s3cr3t_value_long" };\n'
        'class K { static secret = "s3cr3t_value_long"; }\n'
        "const secret = `s3cr3t_value_long`;\n"
        "this.token = `s3cr3t_value_long`;\n"
        "const c = { password: `s3cr3t_value_long` };\n"
    )
    expected = [2, 3, 5, 6, 8, 9, 11, 12, 13, 14, 15, 16, 17]
    for file_name in _FILES:
        sub = tmp_path / file_name.replace(".", "_")
        sub.mkdir()
        assert _flagged(sub, file_name, forms_src) == expected, file_name

    ts_sub = tmp_path / "typed_ts"
    ts_sub.mkdir()
    assert _flagged(
        ts_sub,
        "app.ts",
        'class K {\n  private readonly token: string = "s3cr3t_value_long";\n}\n',
    ) == [2]


def test_non_secrets_and_interpolated_templates_stay_clean(tmp_path: Path) -> None:
    clean_src = (
        'this.label = "s3cr3t_value_long";\n'
        'token.value = "s3cr3t_value_long";\n'
        'const a = { password: "" };\n'
        "const b = { password: getPassword() };\n"
        'this.password = "Hello {name}, welcome";\n'
        'class C { secret = "%s and %d"; }\n'
        'const c = { title: "s3cr3t_value_long" };\n'
        "const secret = `${prefix}_value_long`;\n"
        "this.token = `Bearer ${jwt}`;\n"
    )
    for file_name in _FILES:
        sub = tmp_path / file_name.replace(".", "_")
        sub.mkdir()
        assert _flagged(sub, file_name, clean_src) == [], file_name
