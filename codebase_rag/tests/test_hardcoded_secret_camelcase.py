"""Every language's hardcoded_secret rule knows the camelCase credential names.

The credential-word list was copy-pasted per language and broadened only for
Go and C#. The other thirteen packs kept `(password|secret|api_key|token)`,
which has no `apikey` spelling, so `apiKey`, the standard spelling in JS, TS,
Java, Dart and Scala, was flagged in Go and missed everywhere else, and so
were `accessKey` and `passwd` (issue #2779).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from codebase_rag.tests.test_hardcoded_secret_name_boundary import (
    _LANGUAGES,
    _flagged_names,
)

pytest.importorskip("ast_grep_py")

_CAMEL_CREDENTIALS = [
    "apiKey",
    "stripeApiKey",
    "APIKEY",
    "accessKey",
    "awsAccessKey",
    "passwd",
    "dbPasswd",
]

# Each continues past a credential word into a non-credential one.
_NOT_CREDENTIALS = [
    "passwordLabel",
    "passwordHint",
    "tokenizerName",
    "apiKeyHeader",
    "accessKeyId",
]


def test_camel_case_credentials_and_boundaries_across_all_languages(
    tmp_path: Path,
) -> None:
    for language in sorted(_LANGUAGES):
        lang_dir = tmp_path / language
        lang_dir.mkdir()
        assert (
            _flagged_names(lang_dir, language, _CAMEL_CREDENTIALS) == _CAMEL_CREDENTIALS
        ), language
        assert _flagged_names(lang_dir, language, _NOT_CREDENTIALS) == [], language


_RULES_DIR = (
    Path(__file__).resolve().parents[1] / "analyzers" / "ast_grep_rules" / "security"
)
_WORDS = "(?i)(password|passwd|secret|api_?key|access_?key|token)"


def test_every_pack_shares_one_credential_word_list() -> None:
    # The lists drifted apart because each pack carried its own copy; every
    # credential-name regex now starts with the same one.
    regexes = re.findall(r"regex: '(\(\?i\)\(password[^']*)'", _all_rules())
    assert regexes, "no credential-name regex found"
    assert {r[: len(_WORDS)] for r in regexes} == {_WORDS}, regexes


def _all_rules() -> str:
    return "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(_RULES_DIR.glob("*.yaml"))
    )
