"""`hardcoded_secret` needs a credential-named variable, not a substring.

Every language's rule tested the target name with `(password|secret|api_key|
token)` anywhere in it, so `tokenizer = "bert-base-uncased"`, a
`password_prompt` UI string or a `token_count` was reported as a hardcoded
secret (issue #2870). A name holds a credential when the credential word
ends it, optionally followed by key words (`SECRET_KEY`, `secret_key_base`,
`AWS_SECRET_ACCESS_KEY`) and digits.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_ast_grep_analyzer import _fire

pytest.importorskip("ast_grep_py")

HARDCODED_SECRET = "hardcoded_secret"
_VALUE = "sk_live_realcredentialvalue"

# The issue's names: each only contains a credential word.
_NOT_CREDENTIALS = [
    "tokenizer",
    "token_count",
    "password_prompt",
    "secret_santa_name",
    "api_key_header_name",
    "tokenCount",
    "secretary",
]

# Names that hold a credential, in every casing the rules saw before.
_CREDENTIALS = [
    "api_key",
    "db_password",
    "authToken",
    "API_SECRET",
    "SECRET_KEY",
    "secret_key_base",
    "AWS_SECRET_ACCESS_KEY",
    "password2",
    "githubtoken",
]

# file name, text before the lines, one line per name, text after.
_LANGUAGES: dict[str, tuple[str, str, str, str]] = {
    "python": ("s.py", "", '{name} = "{value}"', ""),
    "javascript": ("s.js", "", 'const {name} = "{value}";', ""),
    "typescript": ("s.ts", "", 'const {name} = "{value}";', ""),
    "tsx": ("s.tsx", "", 'const {name} = "{value}";', ""),
    "java": ("S.java", "class S {\n", '  String {name} = "{value}";', "}\n"),
    "csharp": ("S.cs", "class S {\n", '  string {name} = "{value}";', "}\n"),
    "go": ("s.go", "package main\n", 'var {name} = "{value}"', ""),
    "c": ("s.c", "", 'const char *{name} = "{value}";', ""),
    "cpp": ("s.cpp", "", 'const char *{name} = "{value}";', ""),
    "rust": ("s.rs", "fn f() {\n", '    let {name} = "{value}";', "}\n"),
    "php": ("s.php", "<?php\n", '${name} = "{value}";', ""),
    "ruby": ("s.rb", "", '{name} = "{value}"', ""),
    "lua": ("s.lua", "", 'local {name} = "{value}"', ""),
    "dart": ("s.dart", "void f() {\n", '  var {name} = "{value}";', "}\n"),
    "scala": ("S.scala", "object S {\n", '  val {name} = "{value}"', "}\n"),
}


def _flagged_names(tmp_path: Path, language: str, names: list[str]) -> list[str]:
    file_name, head, line, tail = _LANGUAGES[language]
    body = "\n".join(line.format(name=n, value=_VALUE) for n in names)
    first = head.count("\n") + 1
    flagged = {
        int(p[cs.KEY_START_LINE])
        for p in _fire(tmp_path, file_name, f"{head}{body}\n{tail}")
        if p[cs.KEY_NAME] == HARDCODED_SECRET
    }
    return [n for i, n in enumerate(names) if first + i in flagged]


def test_credential_name_boundaries_across_all_languages(tmp_path: Path) -> None:
    for language in sorted(_LANGUAGES):
        lang_dir = tmp_path / language
        lang_dir.mkdir()
        assert _flagged_names(lang_dir, language, _NOT_CREDENTIALS) == [], language
        assert _flagged_names(lang_dir, language, _CREDENTIALS) == _CREDENTIALS, (
            language
        )


def test_js_members_properties_and_fields_take_the_boundary_too(
    tmp_path: Path,
) -> None:
    lines = [
        f'this.tokenizer = "{_VALUE}";',
        f'settings["password_prompt"] = "{_VALUE}";',
        f'const config = {{ token_count: "{_VALUE}" }};',
        f'class C {{ secret_santa_name = "{_VALUE}"; }}',
        f'this.authToken = "{_VALUE}";',
        f'settings["db_password"] = "{_VALUE}";',
        f'const headers = {{ API_SECRET: "{_VALUE}" }};',
        f'class K {{ SECRET_KEY = "{_VALUE}"; }}',
    ]
    for file_name in ("s.js", "s.ts", "s.tsx"):
        flagged = {
            int(p[cs.KEY_START_LINE])
            for p in _fire(tmp_path, file_name, "\n".join(lines) + "\n")
            if p[cs.KEY_NAME] == HARDCODED_SECRET
        }
        assert flagged == {5, 6, 7, 8}, file_name
