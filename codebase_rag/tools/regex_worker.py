"""Isolated regex search worker run in a child process with a hard timeout (#3869).

Runs as `python -P -m codebase_rag.tools.regex_worker` from a normal install or
as `<binary> --regex-search-child` in a PyInstaller frozen build, mirroring
`codebase_rag.mgclient_probe`. Request arrives on stdin and matches leave on
stdout as JSON so catastrophic backtracking can be killed by the parent's
subprocess timeout without freezing the MCP server.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import TypedDict


class RegexWorkerRequest(TypedDict):
    pattern: str
    case_sensitive: bool
    max_results: int
    preview_cap: int
    files: list[list[str]]


class RegexWorkerMatch(TypedDict):
    path: str
    line: int
    col: int
    text: str


class RegexWorkerResponse(TypedDict):
    matches: list[RegexWorkerMatch]
    total_matches: int
    files_searched: int
    truncated: bool


def _search_file(
    rel: str,
    abs_path: str,
    compiled: re.Pattern[str],
    preview_cap: int,
    matches: list[RegexWorkerMatch],
    max_results: int,
) -> bool:
    """Append regex matches from one file; return True once `max_results` is hit."""
    try:
        text = Path(abs_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = compiled.search(line)
        if match is None:
            continue
        if len(matches) >= max_results:
            return True
        preview = line[:preview_cap] + "..." if len(line) > preview_cap else line
        matches.append(
            RegexWorkerMatch(path=rel, line=lineno, col=match.start(), text=preview)
        )
    return False


def run(request: RegexWorkerRequest) -> RegexWorkerResponse:
    flags = 0 if request["case_sensitive"] else re.IGNORECASE
    compiled = re.compile(request["pattern"], flags)
    max_results = request["max_results"]
    preview_cap = request["preview_cap"]
    matches: list[RegexWorkerMatch] = []
    files_searched = 0
    truncated = False
    for rel, abs_path in request["files"]:
        files_searched += 1
        if _search_file(rel, abs_path, compiled, preview_cap, matches, max_results):
            truncated = True
            break
    return RegexWorkerResponse(
        matches=matches,
        total_matches=len(matches),
        files_searched=files_searched,
        truncated=truncated,
    )


def main() -> int:
    request: RegexWorkerRequest = json.loads(sys.stdin.read())
    response = run(request)
    sys.stdout.write(json.dumps(response))
    return 0


if __name__ == "__main__":
    sys.exit(main())
