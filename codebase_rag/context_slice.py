"""`context(target, budget_tokens)`: a graph-ranked minimal context slice
(issue #1536).

`semantic_search` plus `get_code_snippet` is grep with embeddings: agents
burn context reading whole files to find the three things that matter.
The graph ranks by structural distance instead and hands back a budgeted
slice: the target's source, its direct callers' call lines and callees'
signatures, the types it accepts and returns, the tests that reach it, and
the documentation sections whose file links to it. Trace hotness
(`dynamic_call_count`) breaks ties among callers; for a free-text task the
embedding similarity of each candidate breaks the rest.

Every piece says why it is there, so an agent (or a human) can see what
the slice is built from and drop what it does not need.
"""

from __future__ import annotations

import json
import re
import textwrap
from collections.abc import Callable, Iterable
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

from . import constants as cs
from . import context_lexical, graph_query
from . import cypher_queries as cq
from . import tool_errors as te
from .graph_query import QueryFn, ReachIndex
from .source_freshness import changed_since_sync
from .types_defs import ResultRow, SemanticSearchResult
from .utils.path_utils import cached_resolve_posix
from .utils.source_extraction import read_source_lines, slice_source_lines
from .utils.token_utils import count_tokens

Searcher = Callable[[str], list[SemanticSearchResult]]

_LOCATION = re.compile(r"^(?P<path>[^:]+):(?P<line>\d+)$")
_IDENTIFIER = r"(?<![\w.])%s(?!\w)"
_DEFINITION_LABELS = frozenset(
    {
        cs.NodeLabel.FUNCTION.value,
        cs.NodeLabel.METHOD.value,
        cs.NodeLabel.CLASS.value,
        cs.NodeLabel.INTERFACE.value,
        cs.NodeLabel.ENUM.value,
        cs.NodeLabel.TYPE.value,
        cs.NodeLabel.UNION.value,
    }
)


class Piece(TypedDict):
    qualified_name: str
    file: str | None
    span: list[int]
    why_included: str
    source: str
    # What the piece costs against the budget as printed: its source and
    # every field beside it (issue #3243).
    tokens: int


class ContextSlice(TypedDict):
    target: str
    resolved: str | None
    resolved_by: str | None
    reason: str | None
    budget_tokens: int
    used_tokens: int
    pieces: list[Piece]
    # The best-ranked candidates that did not fit, at most
    # CONTEXT_OMITTED_SAMPLE of them; `omitted_count` counts them all.
    omitted: list[str]
    omitted_count: int
    truncated: bool
    source_unavailable: bool
    warning: str | None
    candidates: NotRequired[list[str]]


class _Candidate(NamedTuple):
    distance: int
    hotness: int
    similarity: float
    qualified_name: str
    file: str | None
    span: tuple[int, int]
    why: str
    source: str
    # Reads the source when the piece might still fit: a central symbol
    # has thousands of callers and tests, nearly all of them left out.
    loader: Callable[[], str] | None = None

    @property
    def order(self) -> tuple[int, int, float, str]:
        return (self.distance, -self.hotness, -self.similarity, self.qualified_name)


def _prefix(project: str) -> str:
    return f"{project}{cs.SEPARATOR_DOT}"


def _normalise(text: str) -> str:
    r"""Excerpt text with the checkout's line endings folded to "\n".

    Excerpts are compared and displayed, never written back, so they must not
    carry a "\r". Both sources need this and for the SAME reason: the graph
    stores no source, so `graph_query.definition` fills it by calling
    `extract_source_lines` itself, reaching the same disk reader without going
    through `_lines`. Normalising only `_lines` therefore left the path
    `_target_piece` PREFERS still emitting "def scale(a: int) -> int:\r", and
    every Windows unit job failed. Deliberately not done in the shared reader,
    whose byte fidelity other callers rely on.

    Order matters: fold "\r\n" BEFORE a lone "\r", or every CRLF break becomes
    two newlines. Dropping the "\r" instead of folding it would join
    CR-separated lines; both mistakes are pinned by tests.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


@lru_cache(maxsize=cs.CONTEXT_SOURCE_CACHE_FILES)
def _file_lines(path: Path, stamp: tuple[int, int, int, int]) -> tuple[str, ...]:
    # Keyed by modification time and size as well as path, so an edited
    # file is read again; a slice quotes one test file once per test in it.
    # The inode and change time catch an edit or atomic replacement that
    # keeps the old size and modification time.
    return tuple(read_source_lines(path))


def _lines(repo_root: Path | None, path: str | None, start: int, end: int) -> str:
    if repo_root is None or not path or start < 1 or end < start:
        return ""
    # Same containment as graph_query.definition: an indexed path that is a
    # symlink out of the project must not leak its target through a fallback.
    root = repo_root.resolve()
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root):
        return ""
    try:
        stat = candidate.stat()
        lines = _file_lines(
            candidate,
            (stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino),
        )
    except (OSError, ValueError, LookupError):
        return ""
    return _normalise(slice_source_lines(lines, start, end, candidate) or "")


def _line(repo_root: Path | None, path: str | None, line: int | None) -> str:
    if line is None:
        return ""
    return _lines(repo_root, path, line, line).strip("\n")


def _header(
    repo_root: Path | None, path: str | None, start: int | None, end: int | None
) -> str:
    """The first line(s) of a definition up to and including its opener."""
    if start is None:
        return ""
    text = _lines(repo_root, path, start, min(end or start, start + 4))
    header: list[str] = []
    for line in text.split("\n"):
        header.append(line)
        if line.rstrip().endswith((":", "{", ";")) or ")" in line:
            break
    return "\n".join(header).strip("\n")


# --- resolution ---------------------------------------------------------------


def _prefer_definitions(
    rows: list[graph_query.SymbolRow],
) -> list[graph_query.SymbolRow]:
    defs = [r for r in rows if r["label"] in _DEFINITION_LABELS]
    return sorted(defs or rows, key=lambda r: (r["qualified_name"], r["path"] or ""))


def _owner_prefix(qn: str) -> str:
    return graph_query.strip_param_list(qn).rpartition(cs.SEPARATOR_DOT)[0]


def _resolve_graph_name(
    fetch_all: QueryFn, project: str, target: str
) -> tuple[str | None, list[str], bool]:
    """Resolve a symbol name from graph tiers without falling back across classes (#3317).

    Returns `(resolved_qn, candidates, suffix_ambiguous)`.
    """
    exact, suffix, by_name = graph_query.resolve_name_tiers(fetch_all, project, target)
    if exact:
        return _prefer_definitions(exact)[0]["qualified_name"], [], False
    if suffix:
        ranked = _prefer_definitions(suffix)
        if cs.SEPARATOR_DOT in target:
            owners = {_owner_prefix(r["qualified_name"]) for r in ranked}
            if len(owners) > 1:
                return None, [r["qualified_name"] for r in ranked], True
        return ranked[0]["qualified_name"], [], False
    if cs.SEPARATOR_DOT in target:
        # Dotted targets must not silently pick another class's bare-name match.
        return None, [r["qualified_name"] for r in _prefer_definitions(by_name)], False
    if by_name:
        return _prefer_definitions(by_name)[0]["qualified_name"], [], False
    return None, [], False


class _Resolution(NamedTuple):
    qn: str | None
    scores: dict[str, float]
    candidates: list[str]
    resolved_by: str | None
    reason: str | None


def _resolve_graph_or_single(
    fetch_all: QueryFn,
    project: str,
    target: str,
    *,
    is_free_text: bool,
) -> _Resolution | None:
    qn, candidates, suffix_ambiguous = _resolve_graph_name(fetch_all, project, target)
    if qn is not None:
        return _Resolution(qn, {}, candidates, cs.CONTEXT_RESOLVED_BY_NAME, None)
    if (suffix_ambiguous or candidates) and (not is_free_text or "(" in target):
        return _Resolution(None, {}, candidates, None, cs.CONTEXT_REASON_NO_MATCH)
    if not is_free_text and cs.SEPARATOR_DOT in target:
        return _Resolution(None, {}, [], None, cs.CONTEXT_REASON_NO_MATCH)
    return None


def _resolve_target_detail(
    fetch_all: QueryFn,
    project: str,
    target: str,
    search: Searcher | None,
) -> _Resolution:
    if graph_query.parse_location(target) is not None or _LOCATION.match(target):
        rows = graph_query.resolve(fetch_all, project, target)
        rows = [r for r in rows if r["label"] in _DEFINITION_LABELS] or rows
        if rows:
            return _Resolution(
                rows[0]["qualified_name"], {}, [], cs.CONTEXT_RESOLVED_BY_NAME, None
            )
        return _Resolution(None, {}, [], None, cs.CONTEXT_REASON_NO_MATCH)
    stripped = target.strip()
    is_free_text = " " in stripped
    if not is_free_text or cs.SEPARATOR_DOT in stripped or "(" in stripped:
        if (
            resolved := _resolve_graph_or_single(
                fetch_all, project, target, is_free_text=is_free_text
            )
        ) is not None:
            return resolved
    return _resolve_free_text(fetch_all, project, target, search)


def _resolve_free_text(
    fetch_all: QueryFn,
    project: str,
    target: str,
    search: Searcher | None,
) -> _Resolution:
    embed_results = search(target) if search is not None else []
    lexical_ranked, raw_names = context_lexical.lexical_search(
        fetch_all, project, target
    )
    best_qn, scores, resolved_by = context_lexical.fuse_rrf(
        embed_results, lexical_ranked, target, raw_names
    )
    if best_qn is not None:
        return _Resolution(best_qn, scores, [], resolved_by, None)
    reason = (
        cs.CONTEXT_REASON_NO_EMBEDDING if search is None else cs.CONTEXT_REASON_NO_MATCH
    )
    return _Resolution(None, {}, [], None, reason)


# --- candidates -----------------------------------------------------------------


def _hotness(fetch_all: QueryFn, project: str, qn: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in fetch_all(
        cq.CYPHER_CONTEXT_HOTNESS,
        {cs.KEY_PROJECT_PREFIX: _prefix(project), cs.KEY_QN: qn},
    ):
        caller = str(row.get(cs.KEY_QUALIFIED_NAME) or "")
        count = row.get(cs.TRACE_PROP_CALL_COUNT)
        # One row per call site, each carrying the pair's whole observation
        # (issue #2429), so a caller counts once, not once per site (#3532).
        if caller and isinstance(count, int):
            out[caller] = max(out.get(caller, 0), count)
    return out


def _target_piece(
    definition: graph_query.DefinitionRow, repo_root: Path | None
) -> _Candidate:
    # `or 0`, matching `_test_pieces`: a row the graph did not find carries
    # start_line=None, and `_lines` rejects start < 1 and returns "". Defaulting
    # to 1 instead made a missing symbol excerpt LINE 1 of the file and present
    # it as the definition's body.
    start, end = definition["start_line"] or 0, definition["end_line"] or 0
    source = _normalise(definition["source"] or "") or _lines(
        repo_root, definition["path"], start, end
    )
    return _Candidate(
        0,
        0,
        0.0,
        definition["qualified_name"],
        definition["path"],
        (start, end),
        cs.CONTEXT_WHY_TARGET,
        source.rstrip("\n"),
    )


def _caller_pieces(
    fetch_all: QueryFn,
    project: str,
    qn: str,
    repo_root: Path | None,
    hotness: dict[str, int],
) -> list[_Candidate]:
    out: list[_Candidate] = []
    for row in graph_query.callers(fetch_all, project, qn):
        line = row["line"]
        source = ""
        loader: Callable[[], str] | None = partial(_line, repo_root, row["path"], line)
        if line is None:
            definition = graph_query.definition(
                fetch_all, project, row["qualified_name"], repo_root
            )
            line = definition["start_line"]
            source = _header(
                repo_root, row["path"], definition["start_line"], definition["end_line"]
            )
            loader = None
        out.append(
            _Candidate(
                1,
                hotness.get(row["qualified_name"], 0),
                0.0,
                row["qualified_name"],
                row["path"],
                (line or 0, line or 0),
                cs.CONTEXT_WHY_CALLER,
                source,
                loader,
            )
        )
    return out


def _callee_pieces(
    fetch_all: QueryFn, project: str, qn: str, repo_root: Path | None
) -> list[_Candidate]:
    out: list[_Candidate] = []
    seen: set[str] = set()
    for row in graph_query.callees(fetch_all, project, qn):
        callee = row["qualified_name"]
        if callee in seen:
            continue
        seen.add(callee)
        definition = graph_query.definition(fetch_all, project, callee, None)
        start, end = definition["start_line"], definition["end_line"]
        out.append(
            _Candidate(
                1,
                0,
                0.0,
                callee,
                definition["path"],
                (start or 0, start or 0),
                cs.CONTEXT_WHY_CALLEE,
                _header(repo_root, definition["path"], start, end),
            )
        )
    return out


def _type_pieces(
    fetch_all: QueryFn, project: str, qn: str, repo_root: Path | None
) -> list[_Candidate]:
    out: list[_Candidate] = []
    for row in fetch_all(
        cq.CYPHER_CONTEXT_TYPES,
        {cs.KEY_PROJECT_PREFIX: _prefix(project), cs.KEY_QN: qn},
    ):
        type_qn = str(row.get(cs.KEY_QUALIFIED_NAME) or "")
        path = row.get(cs.KEY_PATH)
        start, end = row.get(cs.KEY_START_LINE), row.get(cs.KEY_END_LINE)
        rel = str(row.get(cs.KEY_REL_TYPE) or "")
        why = (
            cs.CONTEXT_WHY_RETURNS
            if rel == cs.RelationshipType.RETURNS.value
            else "type it accepts"
        )
        start_line = start if isinstance(start, int) else 0
        end_line = end if isinstance(end, int) else start_line
        out.append(
            _Candidate(
                1,
                0,
                0.0,
                type_qn,
                path if isinstance(path, str) else None,
                (start_line, start_line),
                why,
                _header(
                    repo_root,
                    path if isinstance(path, str) else None,
                    start_line or None,
                    end_line or None,
                ),
            )
        )
    return out


def _test_pieces(
    fetch_all: QueryFn, project: str, qn: str, repo_root: Path | None
) -> list[_Candidate]:
    out: list[_Candidate] = []
    reach = ReachIndex.build(fetch_all, project, qn)
    for row in reach.tests_reaching(qn):
        # The span is in the reach index already; the source is read only
        # if the test can still fit, never one graph query per test.
        start, end = reach.span(row["qualified_name"])
        out.append(
            _Candidate(
                row["depth"] + 1,
                0,
                0.0,
                row["qualified_name"],
                row["path"],
                (start, end),
                cs.CONTEXT_WHY_TEST.format(depth=row["depth"], through=row["through"]),
                "",
                partial(_lines, repo_root, row["path"], start, end),
            )
        )
    return out


def _doc_pieces(
    fetch_all: QueryFn,
    project: str,
    path: str | None,
    name: str,
    repo_root: Path | None,
    *,
    indexed_root: Path | None = None,
) -> list[_Candidate]:
    if repo_root is None or not path:
        return []
    # The indexer stores absolute_path via `cached_resolve_posix`, i.e. always
    # POSIX-separated. Building the lookup key with `str(...resolve())` matched
    # on Linux and macOS and produced backslashes on Windows, so the query found
    # no doc sections there, no CONTEXT_WHY_DOC candidate was built, and the
    # grouping raised KeyError. Use the same helper the writer uses, anchored at
    # the indexed checkout so a sibling worktree still finds linked docs.
    absolute = (
        cached_resolve_posix(indexed_root / path)
        if indexed_root is not None
        else cached_resolve_posix(repo_root / path)
    )
    out: list[_Candidate] = []
    rows = fetch_all(
        cq.CYPHER_CONTEXT_DOC_SECTIONS,
        {cs.KEY_PROJECT_PREFIX: _prefix(project), cs.KEY_ABSOLUTE_PATH: absolute},
    )
    by_doc: dict[str, list[ResultRow]] = {}
    for row in rows:
        by_doc.setdefault(str(row.get(cs.KEY_FROM_QN) or ""), []).append(row)
    for doc_qn, sections in by_doc.items():
        out.extend(_doc_sections(repo_root, doc_qn, sections, name))
    return out


def _doc_sections(
    repo_root: Path, doc_qn: str, sections: list[ResultRow], name: str
) -> list[_Candidate]:
    # The sections that mention `name`, or the document's first section when
    # none does.
    candidates = [
        candidate
        for row in sorted(
            sections, key=lambda r: int(str(r.get(cs.KEY_START_LINE) or 0))
        )
        if (candidate := _doc_section(repo_root, doc_qn, row)) is not None
    ]
    pattern = _IDENTIFIER % re.escape(name)
    mentioning = [c for c in candidates if re.search(pattern, c.source)]
    return mentioning or candidates[:1]


def _doc_section(repo_root: Path, doc_qn: str, row: ResultRow) -> _Candidate | None:
    section_path = row.get(cs.KEY_PATH)
    start, end = row.get(cs.KEY_START_LINE), row.get(cs.KEY_END_LINE)
    if not isinstance(section_path, str) or not isinstance(start, int):
        return None
    stop = end if isinstance(end, int) else start
    return _Candidate(
        2,
        0,
        0.0,
        str(row.get(cs.KEY_QUALIFIED_NAME) or doc_qn),
        section_path,
        (start, stop),
        cs.CONTEXT_WHY_DOC,
        _lines(repo_root, section_path, start, stop).rstrip("\n"),
    )


# --- the slice ---------------------------------------------------------------------


def _piece_tokens(
    qualified_name: str, file: str | None, span: list[int], why: str, source: str
) -> int:
    """What a piece costs as printed: its source and every field beside it.

    Counting the source alone let a slice of one-line call sites print ten
    times its budget in names, paths and reasons (issue #3243).
    """
    piece = Piece(
        qualified_name=qualified_name,
        file=file,
        span=span,
        why_included=why,
        source=source,
        tokens=0,
    )
    # The piece prints with its own count where it was measured with 0, and
    # a count of four digits takes more tokens than "0" does: measure again
    # with the count in place until it stops growing. It is measured as
    # the slice prints it, every line indented to its depth there: measured
    # flush left, a 10,000 budget printed 10,478 tokens of pieces and fields.
    margin = " " * (cs.CONTEXT_PIECE_DEPTH * cs.MCP_JSON_INDENT)
    while (
        cost := count_tokens(
            textwrap.indent(json.dumps(piece, indent=cs.MCP_JSON_INDENT), margin)
        )
    ) > piece["tokens"]:
        piece["tokens"] = cost
    return piece["tokens"]


class _Fitted(NamedTuple):
    pieces: list[Piece]
    omitted: list[str]
    omitted_count: int
    used: int
    truncated: bool


class _Omitted:
    # The best-ranked candidates that did not fit: a sample to print, and
    # the count of all of them.
    __slots__ = ("count", "sample")

    def __init__(self) -> None:
        self.sample: list[str] = []
        self.count = 0

    def add(self, candidate: _Candidate) -> None:
        self.count += 1
        if len(self.sample) < cs.CONTEXT_OMITTED_SAMPLE:
            self.sample.append(f"{candidate.qualified_name} ({candidate.why})")


def _should_skip_empty(
    source: str,
    allow_empty_source: bool,
    is_target: bool,
    trimmed: bool,
) -> bool:
    return not source and (not allow_empty_source or (is_target and trimmed))


class _Freshness:
    """Which files still hold the text the graph's lines were counted in.

    Asked as a piece's source is used, not for every candidate: a central
    symbol has callers and tests in hundreds of files, nearly all left out.
    """

    __slots__ = ("changed", "indexed_root", "repo_root")

    def __init__(self, repo_root: Path | None, indexed_root: Path | None) -> None:
        self.repo_root = repo_root
        self.indexed_root = indexed_root
        self.changed: set[str] = set()

    def holds(self, path: str | None) -> bool:
        if path is None or self.repo_root is None or self.indexed_root is None:
            return True
        if changed_since_sync(self.indexed_root, path, self.repo_root / path):
            self.changed.add(path)
            return False
        return True

    def warning(self) -> str | None:
        if not self.changed:
            return None
        return te.CODE_CHANGED_SINCE_SYNC.format(
            path=cs.SEPARATOR_COMMA_SPACE.join(sorted(self.changed))
        )


def _fit(
    candidates: Iterable[_Candidate],
    budget: int,
    freshness: _Freshness,
    *,
    allow_empty_source: bool = False,
) -> _Fitted:
    pieces: list[Piece] = []
    omitted = _Omitted()
    used = 0
    truncated = False
    seen: set[tuple[str, str, tuple[int, int]]] = set()
    for candidate in sorted(candidates, key=lambda c: c.order):
        key = (candidate.qualified_name, candidate.why, candidate.span)
        if key in seen:
            continue
        seen.add(key)
        span = [candidate.span[0], candidate.span[1]]
        is_target = candidate.distance == 0 and not pieces
        if (
            sized := _sized(
                candidate,
                span,
                budget - used,
                is_target,
                freshness,
                allow_empty_source=allow_empty_source,
            )
        ) is None:
            omitted.add(candidate)
            continue
        source, tokens, trimmed = sized
        if trimmed:
            truncated = True
        if _should_skip_empty(source, allow_empty_source, is_target, trimmed):
            # A target too big for even its first line (or metadata in graph-only
            # mode) returns nothing, since its neighbours alone would read as
            # context for it (issue #3005). A candidate with no source to quote
            # is skipped when source is expected.
            if trimmed:
                omitted.add(candidate)
                return _Fitted([], omitted.sample, omitted.count, 0, truncated)
            continue
        used += tokens
        pieces.append(
            Piece(
                qualified_name=candidate.qualified_name,
                file=candidate.file,
                span=span,
                why_included=candidate.why,
                source=source,
                tokens=tokens,
            )
        )
    return _Fitted(pieces, omitted.sample, omitted.count, used, truncated)


def _candidate_source(candidate: _Candidate) -> str:
    if candidate.source:
        return candidate.source
    return candidate.loader() if candidate.loader else ""


def _empty_source_sized(
    floor: int, room: int, is_target: bool, allow_empty_source: bool
) -> tuple[str, int, bool] | None:
    if not allow_empty_source:
        return "", 0, False
    if floor <= room:
        return "", floor, False
    return ("", 0, True) if is_target else None


def _sized(
    candidate: _Candidate,
    span: list[int],
    room: int,
    is_target: bool,
    freshness: _Freshness,
    *,
    allow_empty_source: bool = False,
) -> tuple[str, int, bool] | None:
    # (source, tokens, trimmed) of the candidate within `room` tokens, or
    # None when it does not fit or its file changed after the sync, which
    # names it as omitted. Its fields alone are a floor on what it costs:
    # past it, the source is never read.
    floor = _piece_tokens(
        candidate.qualified_name, candidate.file, span, candidate.why, ""
    )
    if floor > room and not is_target:
        return None
    source = _candidate_source(candidate)
    if source and not freshness.holds(candidate.file):
        return None
    if not source:
        return _empty_source_sized(floor, room, is_target, allow_empty_source)
    tokens = _piece_tokens(
        candidate.qualified_name, candidate.file, span, candidate.why, source
    )
    if tokens <= room:
        return source, tokens, False
    if not is_target:
        return None
    # The target itself must fit: keep as many of its lines as the budget
    # allows and say so. A budget too small for even its first line keeps
    # none, and `_fit` then returns no pieces at all.
    source, tokens = _trim(candidate, span, source, room)
    return source, tokens, True


def _trim(
    candidate: _Candidate, span: list[int], source: str, room: int
) -> tuple[str, int]:
    """The longest run of the source's leading lines whose piece fits `room`.

    Bisected on the line count: a few dozen encodes where trimming a line
    at a time re-encoded the whole remaining text once per line, minutes
    for a class of thousands of lines (issue #3243).
    """
    lines = source.split("\n")

    def cost(count: int) -> int:
        return _piece_tokens(
            candidate.qualified_name,
            candidate.file,
            span,
            candidate.why,
            "\n".join(lines[:count]),
        )

    low, high = 0, len(lines)
    while low < high:
        middle = (low + high + 1) // 2
        if cost(middle) <= room:
            low = middle
        else:
            high = middle - 1
    return "\n".join(lines[:low]), cost(low)


def _default_source_warning(
    fetch_all: QueryFn, project: str, source_warning: str | None
) -> str | None:
    if source_warning is not None:
        return source_warning
    stored = graph_query.stored_root_for(fetch_all, project)
    if stored:
        return f"source not read: no local repository root matched {project} ({stored})"
    return None


def _unresolved_slice(
    target: str,
    budget: int,
    res: _Resolution,
    source_unavailable: bool,
    warning: str | None,
) -> ContextSlice:
    empty = ContextSlice(
        target=target,
        resolved=None,
        resolved_by=None,
        reason=res.reason,
        budget_tokens=budget,
        used_tokens=0,
        pieces=[],
        omitted=[],
        omitted_count=0,
        truncated=False,
        source_unavailable=source_unavailable,
        warning=warning,
    )
    if res.candidates:
        empty["candidates"] = res.candidates
    return empty


def _missing_definition_slice(
    target: str,
    budget: int,
    qn: str,
    resolved_by: str | None,
    source_unavailable: bool,
    warning: str | None,
) -> ContextSlice:
    return ContextSlice(
        target=target,
        resolved=qn,
        resolved_by=resolved_by,
        reason=cs.CONTEXT_REASON_NO_MATCH,
        budget_tokens=budget,
        used_tokens=0,
        pieces=[],
        omitted=[],
        omitted_count=0,
        truncated=False,
        source_unavailable=source_unavailable,
        warning=warning,
    )


def _apply_target_freshness(
    target_piece: _Candidate,
    missing_path: str,
    project: str,
    repo_root: Path | None,
    freshness: _Freshness,
    warning: str | None,
) -> tuple[_Candidate, bool, str | None]:
    if not freshness.holds(target_piece.file):
        return target_piece._replace(source=""), True, warning
    if repo_root is None:
        return target_piece, True, warning
    if not target_piece.source:
        warning = (
            warning
            or f"source not read: {missing_path} is missing or unreadable under {repo_root.resolve()} for {project}"
        )
        return target_piece, True, warning
    return target_piece, False, warning


def context(
    fetch_all: QueryFn,
    project: str,
    target: str,
    budget_tokens: int,
    repo_root: Path | None = None,
    search: Searcher | None = None,
    *,
    source_warning: str | None = None,
) -> ContextSlice:
    """The budgeted, graph-ranked slice around `target`."""
    budget = max(int(budget_tokens), 0)
    res = _resolve_target_detail(fetch_all, project, target, search)
    source_unavailable = repo_root is None
    warning = (
        _default_source_warning(fetch_all, project, source_warning)
        if source_unavailable
        else None
    )
    if res.qn is None:
        return _unresolved_slice(target, budget, res, source_unavailable, warning)
    qn = res.qn
    definition = graph_query.definition(fetch_all, project, qn, repo_root)
    if not definition["found"]:
        return _missing_definition_slice(
            target, budget, qn, res.resolved_by, source_unavailable, warning
        )
    hotness = _hotness(fetch_all, project, qn)
    name = definition["name"] or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
    stored_root = (
        graph_query.stored_root_for(fetch_all, project)
        if repo_root is not None
        else None
    )
    indexed_root = Path(stored_root) if stored_root else repo_root
    freshness = _Freshness(repo_root, indexed_root)
    target_piece, source_unavailable, warning = _apply_target_freshness(
        _target_piece(definition, repo_root),
        definition["path"] or qn,
        project,
        repo_root,
        freshness,
        warning,
    )
    candidates = [
        target_piece,
        *_caller_pieces(fetch_all, project, qn, repo_root, hotness),
        *_callee_pieces(fetch_all, project, qn, repo_root),
        *_type_pieces(fetch_all, project, qn, repo_root),
        *_test_pieces(fetch_all, project, qn, repo_root),
        *_doc_pieces(
            fetch_all,
            project,
            definition["path"],
            name,
            repo_root,
            indexed_root=indexed_root,
        ),
    ]
    if res.scores:
        candidates = [
            c._replace(similarity=res.scores.get(c.qualified_name, 0.0))
            for c in candidates
        ]
    fitted = _fit(candidates, budget, freshness, allow_empty_source=source_unavailable)
    return ContextSlice(
        target=target,
        resolved=qn,
        resolved_by=res.resolved_by,
        reason=None,
        budget_tokens=budget,
        used_tokens=fitted.used,
        pieces=fitted.pieces,
        omitted=fitted.omitted,
        omitted_count=fitted.omitted_count,
        truncated=fitted.truncated,
        source_unavailable=source_unavailable,
        warning=warning or freshness.warning(),
    )
