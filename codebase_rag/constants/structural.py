# Constants for the ast-grep structural search/replace toolkit (#415).
from __future__ import annotations

import re

from .languages import SupportedLanguage

# cgr language -> ast-grep language id. ast-grep-py parses Scala and Dart
# too, so a search covers them (issue #2783); SQL is absent because the
# binding has no grammar for it and panics on one. Structural-tier languages
# (Ruby, Kotlin, ...) come from their pattern configs' `ast_grep_id`.
AST_GREP_LANGUAGES: dict[SupportedLanguage, str] = {
    SupportedLanguage.PYTHON: "python",
    SupportedLanguage.JS: "javascript",
    SupportedLanguage.TS: "typescript",
    SupportedLanguage.TSX: "tsx",
    SupportedLanguage.RUST: "rust",
    SupportedLanguage.GO: "go",
    SupportedLanguage.JAVA: "java",
    SupportedLanguage.C: "c",
    SupportedLanguage.CPP: "cpp",
    SupportedLanguage.PHP: "php",
    SupportedLanguage.LUA: "lua",
    SupportedLanguage.CSHARP: "csharp",
    SupportedLanguage.SCALA: "scala",
    SupportedLanguage.DART: "dart",
}

# Metavariable tokens in a rewrite template. ast-grep's node.replace() does
# NOT interpolate metavars, so the service does it: $$$NAME (multi),
# $NAME (single). One pattern matched left-to-right in a single pass, so
# text inserted for one metavar is never re-scanned for another.
AST_GREP_METAVAR_RE = re.compile(r"\$\$\$([A-Z_][A-Z0-9_]*)|\$([A-Z_][A-Z0-9_]*)")

# Cap on matches from a single structural search, so an over-broad pattern
# cannot flood the agent context. Truncation is reported, not silent.
AST_GREP_MAX_RESULTS = 200


# User-facing messages.
AST_GREP_NOT_AVAILABLE = (
    "Structural search/replace is not available. Install with: uv sync --extra ast-grep"
)
AST_GREP_NO_MATCHES = "No structural matches for pattern: {pattern}"
AST_GREP_CAUSE = re.compile(r"^\s*\d+: (?P<cause>.+)$")
AST_GREP_TRUNCATED = (
    "Result cap of {limit} reached; narrow the pattern or raise the limit for more."
)
