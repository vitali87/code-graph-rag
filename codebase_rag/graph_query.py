"""Deterministic graph queries for agents and the `cgr graph` commands.

"Go to definition" and "find callers" must be exact and repeatable.
Everything here is fixed Cypher scoped to one project plus client-side walks
over the fetched rows, with every result list sorted, so the same graph
always yields the same JSON (issue #1523).

`callers` and `callees` return one row per call SITE: the CALLS edges carry
the site location from issue #1522, so an agent can jump to, check, or
rewrite each call. Edges written without a site (pure-libclang macro uses,
Roslyn facts, trace write-back) return `null` positions. In both directions
`path` is the file the site sits in (its caller's), so `path:line` is always
the call; `callee_path` is where the invoked symbol is defined (issue #2460).

Columns are 0-based UTF-8 byte offsets, as the graph stores them. Given the
project's own checkout, `callers`, `callees` and `importers` also answer each
as `col_char` / `end_col_char`, the same position in characters of the line,
left out where the file cannot tell (issue #3162).
"""

from __future__ import annotations

import difflib
import os
import subprocess
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, NamedTuple, NotRequired, TypedDict

from . import constants as cs
from . import cypher_queries as cq
from . import tool_errors as te
from .dead_code import (
    _as_str_list,
    _is_test_symbol,
    _node_props,
    _NodeId,
    _rust_test_fn_spans,
    _rust_test_modules_from_nodes,
    normalize_decorator_root,
)
from .edge_resolution import passes_resolution
from .project_git import project_git
from .source_freshness import changed_since_sync
from .types_defs import PropertyDict, PropertyParams, ResultRow
from .utils import qn_markers
from .utils.char_columns import CharColumns
from .utils.path_utils import portable_posix, project_roots_from_rows
from .utils.source_extraction import extract_source_lines

if TYPE_CHECKING:
    from .messaging.queries import Topics

QueryFn = Callable[[str, PropertyParams | None], list[ResultRow]]
OwnerCheck = Callable[[str], bool]

_DEFINITION_LABELS = frozenset(
    {
        cs.NodeLabel.FUNCTION.value,
        cs.NodeLabel.METHOD.value,
        cs.NodeLabel.CLASS.value,
        cs.NodeLabel.INTERFACE.value,
        cs.NodeLabel.ENUM.value,
        cs.NodeLabel.TYPE.value,
        cs.NodeLabel.UNION.value,
        cs.NodeLabel.MODULE.value,
    }
)


class SymbolRow(TypedDict):
    label: str
    qualified_name: str
    path: str | None
    start_line: int | None
    end_line: int | None


class DefinitionRow(SymbolRow):
    # Where the definition starts on its line: two definitions can share a
    # line span, and only the column tells them apart (bot review on PR
    # #2895).
    start_col: int | None
    # `start_line` and `source` open at the first decorator, as
    # `inspect.getsource` does; `name_line` is the line of the definition's
    # name, its `def`/`class` line, or the node's own start where the graph
    # records no name position (issue #2428).
    name_line: int | None
    decorators: list[str]
    name: str | None
    docstring: str | None
    source: str | None
    found: bool
    # Why `source` is left out, when the file changed after the sync that
    # recorded these lines.
    warning: NotRequired[str]


class EndpointRow(TypedDict):
    endpoint: str
    kind: str | None
    label: str
    handler: str
    path: str | None
    callers: int


class EndpointCallerRow(TypedDict):
    label: str
    qualified_name: str
    path: str | None
    url: str | None
    direction: str | None
    endpoint: str
    handler: str


class RemoteDependencyRow(TypedDict):
    via: NotRequired[str]
    label: str
    qualified_name: str
    path: str | None
    url: str | None
    direction: str | None
    endpoint: str | None
    handler: str | None
    handler_project: str | None
    # How many handlers take the message, where they are too many to list.
    handlers: NotRequired[int]


class CaptureGap(TypedDict):
    groups: list[str]
    relationships: list[str]
    root_path: str | None


class CallSiteRow(TypedDict):
    label: str
    qualified_name: str
    path: str | None
    callee_path: str | None
    line: int | None
    col: int | None
    col_char: NotRequired[int]
    end_line: int | None
    end_col: int | None
    end_col_char: NotRequired[int]
    arg_count: int | None
    kwarg_names: list[str] | None
    resolution: str | None
    # A call pytest makes, "fixture", which no source line writes, and the
    # name the caller requests the fixture by.
    via: NotRequired[str]
    requested_as: NotRequired[str]
    candidates: NotRequired[int]
    heuristic_kind: NotRequired[str]
    depth: int
    through: str


class RelatedRow(TypedDict):
    label: str
    qualified_name: str
    path: str | None
    relationship: str


class TransitiveRelatedRow(RelatedRow):
    # Hops from the queried name, and the node this row's edge hangs off,
    # as `callers` rows carry them (issue #2624).
    depth: int
    through: str


class ImporterRow(TypedDict):
    module: str
    path: str | None
    line: int | None
    col: int | None
    col_char: NotRequired[int]
    end_line: int | None
    end_col: int | None
    end_col_char: NotRequired[int]
    alias: str | None
    imported_name: str | None


class ReexportImporterRow(ImporterRow):
    # The import statements the row reaches the module through, consumer
    # side first; empty for a direct importer (issue #2573).
    via: list[ImporterRow]


class _SiteSpan(TypedDict):
    # A site's span as the graph stores it, each column followed by its
    # character column when the file could tell (issue #3162).
    line: int | None
    col: int | None
    col_char: NotRequired[int]
    end_line: int | None
    end_col: int | None
    end_col_char: NotRequired[int]


class _ColChar(TypedDict, total=False):
    col_char: int


class _EndColChar(TypedDict, total=False):
    end_col_char: int


class _ReexportEntry(TypedDict):
    # One statement that reached the module, and the names its importer
    # binds from it for the next hop; None is every name (a `*` import).
    row: ImporterRow
    via: list[ImporterRow]
    names: frozenset[str] | None


class TestReachRow(TypedDict):
    label: str
    qualified_name: str
    path: str | None
    depth: int
    through: str


def _build_owner_check(
    rows: list[ResultRow], project_name: str
) -> Callable[[str], bool]:
    prefix = _prefix(project_name)
    names: set[str] = {project_name}
    for row in rows:
        name = row.get(cs.KEY_NAME)
        if isinstance(name, str) and name:
            names.add(name)
    longest_first = sorted(names, key=len, reverse=True)

    def owns(qn: str) -> bool:
        if qn != project_name and not qn.startswith(prefix):
            return False
        for name in longest_first:
            if qn == name or qn.startswith(f"{name}{cs.SEPARATOR_DOT}"):
                return name == project_name
        return True

    return owns


def _owner_check(fetch_all: QueryFn, project_name: str) -> Callable[[str], bool]:
    """Whether `project_name`, and not a longer-named registered project it
    is a dotted prefix of, owns a qualified name (issue #1982).

    Every read here is scoped by `STARTS WITH $project_prefix`, and `foo.`
    selects `foo.bar`'s rows too. The owner is the LONGEST registered
    project name the qn sits under, the way the updater and the gloss
    repair decide it; the project list is read once per call, and a failed
    read keeps the prefix rule rather than dropping every row.
    """
    try:
        rows = fetch_all(cq.CYPHER_LIST_PROJECTS, None)
    except Exception:
        rows = []
    return _build_owner_check(rows, project_name)


def verified_owner_check(
    fetch_all: QueryFn, project_name: str
) -> Callable[[str], bool]:
    """Like `_owner_check`, but propagates project-list read failures."""
    rows = fetch_all(cq.CYPHER_LIST_PROJECTS, None)
    return _build_owner_check(rows, project_name)


def _prefix(project_name: str) -> str:
    return f"{project_name}{cs.SEPARATOR_DOT}"


def _longer_project_prefixes(fetch_all: QueryFn, project_name: str) -> tuple[str, ...]:
    """Return registered project names that can own a longer qualified name."""
    requested_prefix = f"{project_name}{cs.SEPARATOR_DOT}"
    names = {
        name
        for row in fetch_all(cq.CYPHER_LIST_PROJECTS, None)
        if isinstance(name := row.get(cs.KEY_NAME), str)
        and name.startswith(requested_prefix)
    }
    return tuple(sorted(names))


def _text_qn(row: ResultRow) -> str:
    return str(row.get(cs.KEY_QUALIFIED_NAME, ""))


def _opt_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _symbol_row(row: ResultRow) -> SymbolRow:
    return SymbolRow(
        label=str(row.get(cs.KEY_LABEL, "")),
        qualified_name=str(row.get(cs.KEY_QUALIFIED_NAME, "")),
        path=_opt_str(row.get(cs.KEY_PATH)),
        start_line=_opt_int(row.get(cs.KEY_START_LINE)),
        end_line=_opt_int(row.get(cs.KEY_END_LINE)),
    )


def _symbol_key(row: SymbolRow) -> tuple[str, str]:
    return (row["qualified_name"], row["path"] or "")


def _site_span(row: ResultRow, path: str | None, chars: CharColumns) -> _SiteSpan:
    line, col = _opt_int(row.get(cs.KEY_LINE)), _opt_int(row.get(cs.KEY_COL))
    end_line = _opt_int(row.get(cs.KEY_END_LINE))
    end_col = _opt_int(row.get(cs.KEY_END_COL))
    col_char: _ColChar = (
        {} if (n := chars.at(path, line, col)) is None else {cs.KEY_COL_CHAR: n}
    )
    end_col_char: _EndColChar = (
        {}
        if (n := chars.at(path, end_line, end_col)) is None
        else {cs.KEY_END_COL_CHAR: n}
    )
    return _SiteSpan(
        line=line,
        col=col,
        **col_char,
        end_line=end_line,
        end_col=end_col,
        **end_col_char,
    )


class TargetRefusal(TypedDict):
    error: str


class Location(NamedTuple):
    path: str
    line: int


def parse_location(target: str) -> Location | None:
    """`(path, line)` when `target` is a `path:line` location, else None.

    One parser for every tool that accepts a resolve target, so "is this a
    location" is answered the same way by `resolve` and by anything that
    decides differently for a location (a gloss anchors to the innermost
    definition spanning a line, and refuses an ambiguous NAME).
    `path:line:col`, the form compilers, linters and `grep -n` print, is a
    location too; the column cannot change which definitions span the line
    (issue #2611).
    """
    readings = _location_readings(target)
    return readings[0] if readings else None


def _location_readings(target: str) -> list[Location]:
    """Every way `target` reads as a location, the likeliest first.

    A trailing `:<digits>` is the line. When what precedes it also ends in
    `:<digits>` that is a line and a column, but a POSIX file name may
    itself end in `:<digits>`, so the longer path is kept as a second
    reading for `resolve` to try. Any other colon (a Windows drive, one
    inside a directory name) stays part of the path.
    """
    head, sep, last = target.rpartition(cs.CHAR_COLON)
    if not (sep and head and last.isdecimal()):
        return []
    whole = Location(head, int(last))
    path, sep, line = head.rpartition(cs.CHAR_COLON)
    if sep and path and line.isdecimal():
        return [Location(path, int(line)), whole]
    return [whole]


def _is_absolute(path: str) -> bool:
    # A Windows path is absolute wherever the graph is read: the root the
    # project was indexed under may be one.
    return PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute()


def _spellings(path: str) -> list[str]:
    """`path` as written and, when native here, with its symlinks resolved:
    the stored root is resolved at index time, a caller's path may not be
    (`$PWD` through a symlink, `/tmp` on macOS)."""
    forms = [portable_posix(path)]
    native = Path(path)
    if native.is_absolute():
        try:
            forms.append(native.resolve().as_posix())
        except (OSError, RuntimeError):
            pass
    return list(dict.fromkeys(forms))


def _relative_under(path: str, root: str) -> str | None:
    base = root.rstrip(cs.SEPARATOR_SLASH) + cs.SEPARATOR_SLASH
    head, rest = path[: len(base)], path[len(base) :]
    # A Windows drive compares case-insensitively: an editor reports `c:\`
    # for the `C:\` the root was stored under.
    if PureWindowsPath(base).drive:
        head, base = head.casefold(), base.casefold()
    return rest if head == base and rest else None


def _location_paths(path: str, roots: Sequence[str]) -> list[str]:
    """The stored, repo-relative paths `path` may name, likeliest first.

    An absolute path inside a root is made relative to it. One inside no
    root is kept as written: it matches nothing, and a refusal names it
    rather than guessing at a suffix that may be another checkout's file.
    """
    posix = portable_posix(path)
    if not _is_absolute(posix):
        return [posix]
    root_forms = [form for root in roots if root for form in _spellings(root)]
    relative = [
        rest
        for form in _spellings(posix)
        for root in root_forms
        if (rest := _relative_under(form, root)) is not None
    ]
    return list(dict.fromkeys(relative)) or [posix]


def _stored_root(fetch_all: QueryFn, project_name: str) -> str | None:
    """The root the project was indexed from, as its Project node holds it."""
    rows = fetch_all(
        cq.CYPHER_PROJECT_ROOT_PATH,
        {
            cs.KEY_PROJECT_NAME: project_name,
            cs.KEY_PROJECT_PREFIX: _prefix(project_name),
        },
    )
    return _opt_str(rows[0].get(cs.KEY_ROOT_PATH)) if rows else None


def _location_roots(fetch_all: QueryFn, project_name: str) -> list[str]:
    """Where an absolute location path is made relative from: only the root
    the project was indexed from. A caller's checkout is not trusted for it:
    an unrelated checkout holding the same relative file would turn its path
    into this project's symbol, and `annotate` would write on it (bot
    review). The project's own root reached through a symlink still
    matches, since `_spellings` resolves the target as well as the root."""
    stored = _stored_root(fetch_all, project_name)
    return [stored] if stored else []


# --- resolve ------------------------------------------------------------------


def resolve(
    fetch_all: QueryFn,
    project_name: str,
    target: str,
    *,
    owner_check: OwnerCheck | None = None,
) -> list[SymbolRow]:
    """Definitions a name or `path:line` refers to, exact first, then suffix.

    `target` is a qualified name, a bare name (`helper`, `Store.get`), or
    `path:line[:col]` (1-based line; the path relative to the repository
    root, or absolute inside the root the project was indexed from). Names
    match on the node's `name` or as a dotted suffix of its qualified name;
    a location returns the innermost definitions spanning that line, and
    nothing when `resolve_or_refuse` would refuse it.
    """
    if parse_location(target) is not None:
        owns = owner_check or _owner_check(fetch_all, project_name)
        found = _resolve_location(fetch_all, project_name, target, owns)
        return found if isinstance(found, list) else []
    ordered: list[SymbolRow] = []
    for bucket in _resolve_name_tiers(
        fetch_all, project_name, target, owner_check=owner_check
    ):
        ordered.extend(sorted(bucket, key=_symbol_key))
    return ordered


def resolve_one(
    fetch_all: QueryFn,
    project_name: str,
    target: str,
    *,
    strict_ownership: bool = False,
    owner_check: OwnerCheck | None = None,
) -> list[str] | TargetRefusal:
    """The qualified names `target` names most directly, for a query that
    takes one definition (issue #2861).

    A `path:line` names the definitions with the innermost span there, or
    is refused as `resolve_or_refuse` refuses it; a name, the qualified
    names it is a dotted suffix of, else, when it has no dot, the
    definitions it is the name of. A dotted name that is no qualified
    name's suffix names nothing: `app.total` is not `app.shapes.total`,
    however unique its last part. One answer is the definition; several
    mean the name is ambiguous.
    """
    if parse_location(target) is not None:
        owns = owner_check or (
            verified_owner_check(fetch_all, project_name)
            if strict_ownership
            else _owner_check(fetch_all, project_name)
        )
        found = _resolve_location(fetch_all, project_name, target, owns)
        if not isinstance(found, list):
            return found
        tier = [s for s in found if _span_width(s) == _span_width(found[0])]
    else:
        exact, suffix, by_name = _resolve_name_tiers(
            fetch_all,
            project_name,
            target,
            strict_ownership=strict_ownership,
            owner_check=owner_check,
        )
        bare = cs.SEPARATOR_DOT not in target
        tier = exact or suffix or (by_name if bare else [])
    return sorted({s["qualified_name"] for s in tier})


def _span_width(symbol: SymbolRow) -> int:
    return (symbol["end_line"] or 0) - (symbol["start_line"] or 0)


def strip_param_list(qn: str) -> str:
    """Strip a trailing parameter list `(...)` (Java/C# methods) from `qn` (#3317)."""
    if not qn.endswith(")"):
        return qn
    depth = 0
    for index in range(len(qn) - 1, -1, -1):
        ch = qn[index]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                return qn[:index]
    return qn


def _matches_suffix(
    qn: str, target: str, natural: set[str], *, marker_aware: bool = False
) -> bool:
    if qn == target:
        return False
    dot_target = f"{cs.SEPARATOR_DOT}{target}"
    if qn.endswith(dot_target) or qn in natural:
        return True
    if cs.SEPARATOR_DOT not in target or (not marker_aware and "(" in target):
        return False
    # Strip index-generated duplicate/overload markers (`@line`) and parameter
    # lists unless the caller supplied them explicitly, so dotted lookups see
    # every overload on the same class instead of silently picking the first.
    stripped = qn
    if marker_aware:
        if qn_markers.strip_all_markers(target) == target:
            stripped = qn_markers.strip_all_markers(stripped)
        elif qn_markers.strip_dup_marker(target) == target:
            stripped = qn_markers.strip_dup_marker(stripped)
    if "(" not in target:
        stripped = strip_param_list(stripped)
    return stripped == target or stripped.endswith(dot_target)


def resolve_name_tiers(
    fetch_all: QueryFn, project_name: str, target: str
) -> tuple[list[SymbolRow], list[SymbolRow], list[SymbolRow]]:
    """The definitions a name matches: exact, dotted suffix, and bare name."""
    return _resolve_name_tiers(fetch_all, project_name, target)


def _resolve_name_tiers(
    fetch_all: QueryFn,
    project_name: str,
    target: str,
    *,
    strict_ownership: bool = False,
    owner_check: OwnerCheck | None = None,
) -> tuple[list[SymbolRow], list[SymbolRow], list[SymbolRow]]:
    """The definitions a name matches: by qualified name, by dotted suffix,
    and by name alone."""
    prefix = _prefix(project_name)
    owns = owner_check or (
        verified_owner_check(fetch_all, project_name)
        if strict_ownership
        else _owner_check(fetch_all, project_name)
    )
    rows = fetch_all(
        cq.CYPHER_GRAPH_RESOLVE_NAME,
        {
            cs.KEY_PROJECT_PREFIX: prefix,
            cs.KEY_NAME: target.rsplit(cs.SEPARATOR_DOT, 1)[-1],
            cs.KEY_SUFFIX: f"{cs.SEPARATOR_DOT}{target}",
            cs.KEY_QN: target,
        },
    )
    owned = [r for r in rows if owns(_text_qn(r))]
    symbols = [_symbol_row(r) for r in owned]
    # A C# type reached by `<namespace>.<name>` ranks with the dotted-suffix
    # matches: that is the name its qualified name used to end with before
    # the mirrored namespace was left out of it (issue #1629).
    natural = {
        str(r.get(cs.KEY_QUALIFIED_NAME, ""))
        for r in owned
        if r.get(cs.KEY_NAMESPACE)
        and f"{r[cs.KEY_NAMESPACE]}{cs.SEPARATOR_DOT}{r.get(cs.KEY_NAME)}" == target
    }
    exact = [s for s in symbols if s["qualified_name"] == target]
    suffix = [
        s
        for s in symbols
        if _matches_suffix(
            s["qualified_name"], target, natural, marker_aware=strict_ownership
        )
    ]
    by_name = [s for s in symbols if s not in exact and s not in suffix]
    return exact, suffix, by_name


def resolve_or_refuse(
    fetch_all: QueryFn, project_name: str, target: str
) -> list[SymbolRow] | TargetRefusal:
    """`resolve`, or a refusal when `target` is a location the project
    cannot answer for: a file it does not hold, or two held files the target
    could equally name (issue #2611). `cgr graph resolve` and the MCP
    `resolve`, `annotate` and `glosses` tools all answer through this, so a
    target is refused, or not, the same way everywhere."""
    if parse_location(target) is None:
        return resolve(fetch_all, project_name, target)
    owns = _owner_check(fetch_all, project_name)
    return _resolve_location(fetch_all, project_name, target, owns)


def _held_paths(
    fetch_all: QueryFn,
    project_name: str,
    paths: Sequence[str],
    owns: Callable[[str], bool],
) -> set[str]:
    rows = fetch_all(
        cq.CYPHER_GRAPH_LOCATION_FILES,
        {
            cs.KEY_PROJECT_PREFIX: _prefix(project_name),
            cs.CYPHER_PARAM_PATHS: sorted(set(paths)),
        },
    )
    return {
        path
        for row in rows
        if owns(_text_qn(row)) and (path := _opt_str(row.get(cs.KEY_PATH)))
    }


def _definitions_at(
    fetch_all: QueryFn,
    project_name: str,
    location: Location,
    owns: Callable[[str], bool],
) -> list[SymbolRow]:
    if location.line > cs.GRAPH_MAX_SOURCE_LINE:
        # No file has the line, and Bolt could not carry it (#3244).
        return []
    rows = fetch_all(
        cq.CYPHER_GRAPH_RESOLVE_LOCATION,
        {
            cs.KEY_PROJECT_PREFIX: _prefix(project_name),
            cs.KEY_PATH: location.path,
            cs.KEY_LINE: location.line,
        },
    )
    symbols = [_symbol_row(r) for r in rows if owns(_text_qn(r))]
    # Innermost first: the tightest span is what the line "is in".
    symbols.sort(key=lambda s: (_span_width(s), s["qualified_name"]))
    return symbols


def _resolve_location(
    fetch_all: QueryFn,
    project_name: str,
    target: str,
    owns: Callable[[str], bool],
) -> list[SymbolRow] | TargetRefusal:
    readings = _location_readings(target)
    absolute = any(_is_absolute(portable_posix(r.path)) for r in readings)
    roots = _location_roots(fetch_all, project_name) if absolute else []
    spelled = {r: _location_paths(r.path, roots) for r in readings}
    every_path = [path for paths in spelled.values() for path in paths]
    held: set[str] | None = None
    if len(readings) > 1:
        # `x:a:b` is line a of `x` or line b of `x:a`. Only a reading whose
        # file the project holds is tried, and when it holds both neither
        # is: falling through to the second reading when the first line has
        # no definition would answer from the other file (bot review).
        held = _held_paths(fetch_all, project_name, every_path, owns)
        holding = [r for r in readings if held.intersection(spelled[r])]
        if len(holding) > 1:
            first, second = (
                Location(next(p for p in spelled[r] if p in held), r.line)
                for r in holding
            )
            return TargetRefusal(
                error=f"{target!r} is line {first.line} of {first.path!r} or line {second.line} of {second.path!r}, and project {project_name!r} holds both files. Write '{first.path}:{first.line}' for the first or '{second.path}:{second.line}:1' for the second."
            )
        spelled = {r: spelled[r] for r in holding}
    # The spellings of one reading are of one file: the first that names
    # definitions wins.
    for reading, paths in spelled.items():
        for path in paths:
            if symbols := _definitions_at(
                fetch_all, project_name, Location(path, reading.line), owns
            ):
                return symbols
    # Only an empty answer pays for the file lookup when it was not needed
    # above: `[]` for a held file means no definition spans the line.
    if held is None:
        held = _held_paths(fetch_all, project_name, every_path, owns)
    if held:
        return []
    return TargetRefusal(
        error=f"No source file {every_path[0]!r} in project {project_name!r}. A path:line target takes the file's path relative to the root the project was indexed from, or an absolute path inside that root."
    )


# --- definition ---------------------------------------------------------------


def stored_root_for(fetch_all: QueryFn, project_name: str) -> str | None:
    """The stored repository root recorded on `project_name`'s Project node."""
    return _stored_root(fetch_all, project_name)


def _clean_git_env() -> dict[str, str]:
    """Environment without Git repository-routing variables."""
    return {
        key: value
        for key, value in os.environ.items()
        if key not in cs.GIT_LOCATION_ENV_VARS
    }


def _git_repo_identity(
    directory: Path, env: dict[str, str]
) -> tuple[Path, str, str] | None:
    """`(common_git_dir, repo_relative_prefix, head_commit)` for `directory`."""
    if not directory.is_dir():
        return None
    try:
        command, environment = project_git(
            directory,
            "rev-parse",
            "--git-common-dir",
            "--show-prefix",
            "HEAD",
            env=env,
        )
        completed = subprocess.run(
            command,
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            errors=cs.DECODE_ERRORS_REPLACE,
            check=False,
            timeout=cs.GIT_LS_FILES_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    lines = completed.stdout.splitlines()
    if len(lines) < 3 or not lines[0].strip() or not lines[2].strip():
        return None
    common_dir = (directory / lines[0].strip()).resolve()
    prefix = lines[1]
    head_commit = lines[2].strip()
    return common_dir, prefix, head_commit


def _git_clean_worktree(directory: Path, env: dict[str, str]) -> bool:
    """True when tracked files in `directory` match its checked-out `HEAD`."""
    try:
        command, environment = project_git(
            directory, "status", "--porcelain", "--untracked-files=no", env=env
        )
        completed = subprocess.run(
            command,
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            errors=cs.DECODE_ERRORS_REPLACE,
            check=False,
            timeout=cs.GIT_LS_FILES_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0 and not completed.stdout.strip()


def read_source_root_for(
    fetch_all: QueryFn, project_name: str, repo_root: Path
) -> Path | None:
    """`repo_root` for read-only excerpts: exact root or matching clean worktree (#3294).

    Edit operations keep `source_root_for` (exact match only) so a write never
    lands in a sibling checkout. Read-only context slices can read from a
    sibling git worktree only when it shares the same common git directory,
    prefix, and checked-out `HEAD` commit with clean tracked files so indexed
    line spans remain valid.
    """
    stored = _stored_root(fetch_all, project_name)
    if not stored:
        return None
    local = repo_root.resolve()
    indexed = Path(stored).resolve()
    if indexed == local:
        return local
    env = _clean_git_env()
    local_id = _git_repo_identity(local, env)
    if local_id is None:
        return None
    indexed_id = _git_repo_identity(indexed, env)
    if indexed_id is None or local_id != indexed_id:
        return None
    if _git_clean_worktree(local, env) and _git_clean_worktree(indexed, env):
        return local
    return None


def source_root_for(
    fetch_all: QueryFn, project_name: str, repo_root: Path
) -> Path | None:
    """`repo_root` when the graph project was indexed from it, else None.

    A definition of another project carries a relative path that may also
    exist under `repo_root`; reading it there would return the wrong file. A
    matching project name is not enough either: the Project node's stored
    root path must be this repository.
    """
    stored = _stored_root(fetch_all, project_name)
    if not stored:
        return None
    local = repo_root.resolve()
    return local if Path(stored).resolve() == local else None


def _decorated_start(
    row: ResultRow | PropertyDict, own_start: int | None
) -> int | None:
    """The first decorator's line when the node records one above its own
    start, else that start (issue #2428).

    A graph indexed before the property existed has none and keeps the span
    it always answered with; a value that is not a line above the definition
    cannot be a decorator of it and is not trusted.
    """
    decorated = _opt_int(row.get(cs.KEY_DECORATED_START_LINE))
    if decorated is None or own_start is None or not 0 < decorated < own_start:
        return own_start
    return decorated


def definition(
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    repo_root: Path | None,
    *,
    owner_check: OwnerCheck | None = None,
) -> DefinitionRow:
    """File, span, decorators, docstring and source of one definition.

    The span and source include the decorators written above it (issue
    #2428). Source is read from `repo_root` when the node's repo-relative path
    stays inside it; a graph indexed elsewhere still answers with the span.
    So does a file edited since the last sync, with a `warning`: its recorded
    lines may hold another definition by now.
    """
    rows = fetch_all(
        cq.CYPHER_GRAPH_DEFINITION,
        {cs.KEY_PROJECT_PREFIX: _prefix(project_name), cs.KEY_QN: qualified_name},
    )
    owns = owner_check or _owner_check(fetch_all, project_name)
    rows = [r for r in rows if owns(_text_qn(r))]
    if not rows:
        return DefinitionRow(
            label="",
            qualified_name=qualified_name,
            path=None,
            start_line=None,
            end_line=None,
            start_col=None,
            name_line=None,
            decorators=[],
            name=None,
            docstring=None,
            source=None,
            found=False,
        )
    row = rows[0]
    symbol = _symbol_row(row)
    source: str | None = None
    changed = False
    path, own_start, end = symbol["path"], symbol["start_line"], symbol["end_line"]
    start = _decorated_start(row, own_start)
    if repo_root is not None and path and start and end:
        candidate = (repo_root / path).resolve()
        if candidate.is_relative_to(repo_root.resolve()) and candidate.is_file():
            source = extract_source_lines(candidate, start, end)
            changed = changed_since_sync(repo_root, path, candidate)
    answer = DefinitionRow(
        label=symbol["label"],
        qualified_name=symbol["qualified_name"],
        path=path,
        start_line=start,
        end_line=end,
        start_col=_opt_int(row.get(cs.KEY_START_COL)),
        name_line=_opt_int(row.get(cs.KEY_NAME_START_LINE)) or own_start,
        decorators=_as_str_list(row.get(cs.KEY_DECORATORS)),
        name=_opt_str(row.get(cs.KEY_NAME)),
        docstring=_opt_str(row.get(cs.KEY_DOCSTRING)),
        source=None if changed else source,
        found=True,
    )
    if changed:
        answer["warning"] = te.CODE_CHANGED_SINCE_SYNC.format(path=path)
    return answer


# --- callers / callees --------------------------------------------------------


def _site_row(
    row: ResultRow, depth: int, through: str, chars: CharColumns
) -> CallSiteRow:
    kwargs = row.get(cs.KEY_KWARG_NAMES)
    path = _opt_str(row.get(cs.KEY_PATH))
    site = CallSiteRow(
        label=str(row.get(cs.KEY_LABEL, "")),
        qualified_name=str(row.get(cs.KEY_QUALIFIED_NAME, "")),
        path=path,
        callee_path=_opt_str(row.get(cs.KEY_CALLEE_PATH)),
        **_site_span(row, path, chars),
        arg_count=_opt_int(row.get(cs.KEY_ARG_COUNT)),
        kwarg_names=[str(k) for k in kwargs] if isinstance(kwargs, list) else None,
        resolution=_opt_str(row.get(cs.KEY_RESOLUTION)),
        depth=depth,
        through=through,
    )
    if via := _opt_str(row.get(cs.KEY_VIA)):
        site["via"] = via
    if requested_as := _opt_str(row.get(cs.KEY_REQUESTED_AS)):
        site["requested_as"] = requested_as
    if site["resolution"] == cs.EdgeResolution.HEURISTIC:
        if (count := _opt_int(row.get(cs.KEY_CANDIDATES))) is not None and count > 0:
            site["candidates"] = count
        if kind := _opt_str(row.get(cs.KEY_HEURISTIC_KIND)):
            site["heuristic_kind"] = kind
    return site


def _site_sort_key(row: CallSiteRow) -> tuple[int, str, str, int, int]:
    return (
        row["depth"],
        row["through"],
        row["qualified_name"],
        row["line"] if row["line"] is not None else -1,
        row["col"] if row["col"] is not None else -1,
    )


class _CallReads(TypedDict):
    # The start's own read (`$qn`), the read of a whole later level (`$qns`),
    # and that read's column naming the frontier node a row hangs off.
    start: str
    level: str
    through: str


_CALLERS_READS = _CallReads(
    start=cq.CYPHER_GRAPH_CALLERS,
    level=cq.CYPHER_GRAPH_CALLERS_OF,
    through=cs.KEY_TO_QN,
)
_CALLEES_READS = _CallReads(
    start=cq.CYPHER_GRAPH_CALLEES,
    level=cq.CYPHER_GRAPH_CALLEES_OF,
    through=cs.KEY_FROM_QN,
)


def _hops(
    fetch_all: QueryFn,
    prefix: str,
    reads: _CallReads,
    start: str | None,
    frontier: list[str],
) -> list[tuple[str, ResultRow]]:
    """One level of the walk: each row with the endpoint it was read from."""
    if start is not None:
        rows = fetch_all(
            reads["start"], {cs.KEY_PROJECT_PREFIX: prefix, cs.KEY_QN: start}
        )
        return [(start, row) for row in rows]
    rows = fetch_all(
        reads["level"], {cs.KEY_PROJECT_PREFIX: prefix, cs.KEY_QNS: sorted(frontier)}
    )
    return [(str(row.get(reads["through"], "")), row) for row in rows]


def _walk_sites(
    fetch_all: QueryFn,
    project_name: str,
    reads: _CallReads,
    start: str,
    depth: int,
    chars: CharColumns,
    *,
    owner_check: OwnerCheck | None = None,
    min_resolution: str | None = None,
) -> list[CallSiteRow]:
    # Breadth-first over endpoints, one query per LEVEL: one per frontier
    # node was 886 round trips for a depth-2 walk on django (issue #2597).
    # The start is read on its own, so depth 1, the default, is still the one
    # single-node read. A node's sites appear at the depth it was first
    # reached and never again, so a cycle terminates and the output stays a
    # finite, ordered list.
    prefix = _prefix(project_name)
    owns = owner_check or _owner_check(fetch_all, project_name)
    seen: set[str] = {start}
    frontier: list[str] = [start]
    out: list[CallSiteRow] = []
    for level in range(1, max(1, depth) + 1):
        next_frontier: list[str] = []
        origin = start if level == 1 else None
        for through, row in _hops(fetch_all, prefix, reads, origin, frontier):
            # A foreign row is neither reported nor a hop the walk continues
            # through (issue #1982).
            if not owns(_text_qn(row)) or not passes_resolution(row, min_resolution):
                continue
            site = _site_row(row, level, through, chars)
            out.append(site)
            other = site["qualified_name"]
            if other not in seen:
                seen.add(other)
                next_frontier.append(other)
        frontier = next_frontier
        if not frontier:
            break
    return sorted(out, key=_site_sort_key)


def callers(
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    depth: int = 1,
    repo_root: Path | None = None,
    *,
    owner_check: OwnerCheck | None = None,
    min_resolution: str | None = None,
) -> list[CallSiteRow]:
    """Call sites that reach `qualified_name`, one row per site.

    `depth` > 1 follows the callers' callers; `through` names the callee
    each row's site invokes, so a transitive row is still one exact site.
    With `repo_root`, the checkout the project was indexed from
    (`source_root_for`), each column also comes in characters.
    """
    return _walk_sites(
        fetch_all,
        project_name,
        _CALLERS_READS,
        qualified_name,
        depth,
        CharColumns(repo_root),
        owner_check=owner_check,
        min_resolution=min_resolution,
    )


def callees(
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    depth: int = 1,
    repo_root: Path | None = None,
    *,
    min_resolution: str | None = None,
) -> list[CallSiteRow]:
    """Call sites inside `qualified_name`, one row per site (`through` = caller).

    `path` is `through`'s file, where the site is, not the callee's: that
    one is `callee_path`, so a hop past depth 1 still reads as `path:line`.
    `repo_root` adds the character columns, as for `callers`.
    """
    return _walk_sites(
        fetch_all,
        project_name,
        _CALLEES_READS,
        qualified_name,
        depth,
        CharColumns(repo_root),
        min_resolution=min_resolution,
    )


# --- implementors / overrides / importers ---------------------------------------


def _related_rows(
    fetch_all: QueryFn, project_name: str, query: str, qn: str
) -> list[RelatedRow]:
    rows = fetch_all(
        query, {cs.KEY_PROJECT_PREFIX: _prefix(project_name), cs.KEY_QN: qn}
    )
    owns = _owner_check(fetch_all, project_name)
    rows = [r for r in rows if owns(_text_qn(r))]
    out = [
        RelatedRow(
            label=str(r.get(cs.KEY_LABEL, "")),
            qualified_name=str(r.get(cs.KEY_QUALIFIED_NAME, "")),
            path=_opt_str(r.get(cs.KEY_PATH)),
            relationship=str(r.get(cs.KEY_REL_TYPE, "")),
        )
        for r in rows
    ]
    return sorted(out, key=lambda r: (r["qualified_name"], r["relationship"]))


def _walk_related(
    fetch_all: QueryFn,
    project_name: str,
    start: str,
    depth: int,
    hop_queries: tuple[str, ...],
) -> list[TransitiveRelatedRow]:
    """Breadth-first over `hop_queries`, one batched query per hop and query.

    Each query keeps its own frontier, so a direction is only ever followed
    onwards in that same direction. A node is listed at the depth it is
    first reached, once per edge reaching it there (a diamond's two
    parents), and never again, so a cycle ends and the start is never its
    own subtype. A foreign row is neither listed nor a hop (issue #1982).
    """
    prefix = _prefix(project_name)
    owns = _owner_check(fetch_all, project_name)
    reached = {start}
    # One list per query: each frontier is that query's own.
    frontiers = {query: [start] for query in hop_queries}
    out: list[TransitiveRelatedRow] = []
    for level in range(1, depth + 1):
        found: dict[str, set[str]] = {query: set() for query in hop_queries}
        for query, frontier in frontiers.items():
            if not frontier:
                continue
            rows = fetch_all(
                query, {cs.KEY_PROJECT_PREFIX: prefix, cs.KEY_QNS: frontier}
            )
            hop = _first_reached_rows(rows, reached, owns, level)
            out.extend(hop)
            found[query].update(row["qualified_name"] for row in hop)
        for qns in found.values():
            reached.update(qns)
        frontiers = {query: sorted(qns) for query, qns in found.items()}
        if not any(frontiers.values()):
            break
    return sorted(
        out,
        key=lambda r: (
            r["depth"],
            r["through"],
            r["qualified_name"],
            r["relationship"],
        ),
    )


def _first_reached_rows(
    rows: list[ResultRow],
    reached: set[str],
    owns: Callable[[str], bool],
    level: int,
) -> list[TransitiveRelatedRow]:
    # The rows of one hop that reach a project node not reached at an
    # earlier level, listed at `level`.
    return [
        TransitiveRelatedRow(
            label=str(r.get(cs.KEY_LABEL, "")),
            qualified_name=qn,
            path=_opt_str(r.get(cs.KEY_PATH)),
            relationship=str(r.get(cs.KEY_REL_TYPE, "")),
            depth=level,
            through=str(r.get(cs.KEY_THROUGH, "")),
        )
        for r in rows
        if (qn := _text_qn(r)) not in reached and owns(qn)
    ]


def implementors(
    fetch_all: QueryFn, project_name: str, qualified_name: str, depth: int = 1
) -> list[RelatedRow] | list[TransitiveRelatedRow]:
    """Types that INHERIT from or IMPLEMENT `qualified_name`.

    Direct subtypes only by default. `depth` > 1 also follows their own
    subtypes, so every class implementing an interface through an abstract
    base is listed; each row then carries its `depth` and the type it was
    reached `through`.
    """
    if depth > 1:
        return _walk_related(
            fetch_all,
            project_name,
            qualified_name,
            depth,
            (cq.CYPHER_GRAPH_IMPLEMENTORS_OF,),
        )
    return _related_rows(
        fetch_all, project_name, cq.CYPHER_GRAPH_IMPLEMENTORS, qualified_name
    )


def overrides(
    fetch_all: QueryFn, project_name: str, qualified_name: str, depth: int = 1
) -> list[RelatedRow] | list[TransitiveRelatedRow]:
    """Methods that OVERRIDE `qualified_name`, and the method it overrides.

    Direct only by default. `depth` > 1 follows each direction on its own:
    the overriders' overriders, and what the overridden method overrides in
    turn, never a sibling override of the same method.
    """
    if depth > 1:
        return _walk_related(
            fetch_all,
            project_name,
            qualified_name,
            depth,
            (cq.CYPHER_GRAPH_OVERRIDERS_OF, cq.CYPHER_GRAPH_OVERRIDDEN_BY),
        )
    return _related_rows(
        fetch_all, project_name, cq.CYPHER_GRAPH_OVERRIDES, qualified_name
    )


def _importer_row(r: ResultRow, chars: CharColumns) -> ImporterRow:
    path = _opt_str(r.get(cs.KEY_PATH))
    return ImporterRow(
        module=str(r.get(cs.KEY_QUALIFIED_NAME, "")),
        path=path,
        **_site_span(r, path, chars),
        alias=_opt_str(r.get(cs.KEY_ALIAS)),
        imported_name=_opt_str(r.get(cs.KEY_IMPORTED_NAME)),
    )


def _importer_key(r: ImporterRow) -> tuple[str, int, int, str, str]:
    return (
        r["module"],
        r["line"] if r["line"] is not None else -1,
        # `or -1` would fold a real column 0 -- the common case, an import
        # at the start of a line -- into the same key as a missing column,
        # leaving co-located rows in the arbitrary order the graph
        # returned them.
        r["col"] if r["col"] is not None else -1,
        r["alias"] or "",
        r["imported_name"] or "",
    )


def importers(
    fetch_all: QueryFn,
    project_name: str,
    module_qn: str,
    repo_root: Path | None = None,
) -> list[ImporterRow]:
    """Modules importing `module_qn`, with each import statement's location.

    Direct importers only: a module reaching `module_qn` through a package
    facade is answered by `importers_through_reexports`. `repo_root` adds
    the character columns, as for `callers`.
    """
    return _direct_importers(fetch_all, project_name, module_qn, CharColumns(repo_root))


def _direct_importers(
    fetch_all: QueryFn, project_name: str, module_qn: str, chars: CharColumns
) -> list[ImporterRow]:
    rows = fetch_all(
        cq.CYPHER_GRAPH_IMPORTERS,
        {cs.KEY_PROJECT_PREFIX: _prefix(project_name), cs.KEY_QN: module_qn},
    )
    owns = _owner_check(fetch_all, project_name)
    return sorted(
        (_importer_row(r, chars) for r in rows if owns(_text_qn(r))),
        key=_importer_key,
    )


def _binds_whole(row: ImporterRow, imported_qn: str) -> bool:
    """Whether `row` imports all of `imported_qn` rather than one name of it.

    `import pkg` and `const m = require(...)` record no imported name,
    `from pkg import *` and `import * as ns` record `*`, and Rust records
    `use crate::m;` and `pub use crate::m::*;` under the module's own name,
    as Python does `from pkg import m`. A JS/TS named import binds one
    export whatever its name: `import { index } from './index'` is the
    barrel's `index`, not the barrel (#2573 review).
    """
    name = row["imported_name"]
    if name is None or name == cs.IMPORTED_NAME_WILDCARD:
        return True
    if (row["path"] or "").endswith(cs.JS_TS_ALL_EXTENSIONS):
        return False
    return name == imported_qn.rpartition(cs.SEPARATOR_DOT)[2]


def _bound_names(
    row: ImporterRow, imported_qn: str, forwarded: frozenset[str] | None
) -> frozenset[str] | None:
    """The names `row`'s module binds from `imported_qn`: its alias, or,
    for a `*` import (no alias), every name `forwarded` to it."""
    if row["alias"] is None and _binds_whole(row, imported_qn):
        return forwarded
    name = row["alias"] or row["imported_name"]
    return frozenset({name}) if name else frozenset()


def _is_facade(path: str | None) -> bool:
    if not path:
        return False
    return Path(path).name.partition(cs.SEPARATOR_DOT)[0] in cs.REEXPORT_FACADE_STEMS


def _reach(
    row: ImporterRow, imported_qn: str, entries: list[_ReexportEntry]
) -> tuple[_ReexportEntry, frozenset[str] | None] | None:
    """The entry `row` reaches the target through, and the names it binds
    for the next hop; None when it takes nothing the entries carry.

    A name imported from a module proves the module exports it, whatever
    the language. All of a module (`import pkg`, `*`) reaches what it
    imports only when it is a facade: the graph does not record whether an
    import is public (`pub use`, `export ... from`), and a plain module
    that merely uses the target would otherwise pass it on to every module
    importing it.
    """
    if _binds_whole(row, imported_qn):
        matched = entries if _is_facade(entries[0]["row"]["path"]) else []
    else:
        name = row["imported_name"]
        matched = [e for e in entries if e["names"] is None or name in e["names"]]
    if not matched:
        return None
    # A `*` import passes on every name the statements it matched carry.
    forwarded = _union_names(entry["names"] for entry in matched)
    return matched[0], _bound_names(row, imported_qn, forwarded)


def _union_names(
    name_sets: Iterable[frozenset[str] | None],
) -> frozenset[str] | None:
    """Every name in `name_sets`; None (every name) when any of them is."""
    union: frozenset[str] = frozenset()
    for names in name_sets:
        if names is None:
            return None
        union |= names
    return union


def _new_names(
    names: frozenset[str] | None, walked: frozenset[str] | None
) -> frozenset[str] | None:
    """The part of `names` not already in `walked`; None is every name."""
    if walked is None:
        return frozenset()
    if names is None:
        return None
    return names - walked


def _reexport_hops(
    fetch_all: QueryFn,
    project_name: str,
    qns: list[str],
    owns: Callable[[str], bool],
    chars: CharColumns,
) -> list[tuple[str, ImporterRow]]:
    """(imported module, importer row) for every importer of `qns`, in order.

    A foreign importer is neither listed nor a hop (issue #1982).
    """
    rows = fetch_all(
        cq.CYPHER_GRAPH_IMPORTERS_OF,
        {cs.KEY_PROJECT_PREFIX: _prefix(project_name), cs.KEY_QNS: qns},
    )
    return sorted(
        (
            (str(r.get(cs.KEY_TO_QN, "")), _importer_row(r, chars))
            for r in rows
            if owns(_text_qn(r))
        ),
        key=lambda hop: (hop[0], _importer_key(hop[1])),
    )


def _reexport_step(
    hops: list[tuple[str, ImporterRow]],
    frontier: dict[str, list[_ReexportEntry]],
    walked: dict[str, frozenset[str] | None],
    out: list[ReexportImporterRow],
) -> dict[str, list[_ReexportEntry]]:
    """One breadth-first hop: the next frontier, listing new modules in `out`."""
    found: dict[str, list[_ReexportEntry]] = {}
    for imported_qn, row in hops:
        entries = frontier.get(imported_qn)
        reach = _reach(row, imported_qn, entries) if entries else None
        if reach is None:
            continue
        through, names = reach
        module = row["module"]
        via = [through["row"], *through["via"]]
        if module in walked:
            # Listed at an earlier depth: walked on only with what this path
            # brings it that the earlier one did not.
            names = _new_names(names, walked[module])
            if names is not None and not names:
                continue
        else:
            out.append(ReexportImporterRow(**row, via=via))
        found.setdefault(module, []).append(
            _ReexportEntry(row=row, via=via, names=names)
        )
    return found


def importers_through_reexports(
    fetch_all: QueryFn,
    project_name: str,
    module_qn: str,
    repo_root: Path | None = None,
) -> list[ReexportImporterRow]:
    """`importers`, plus the modules reaching `module_qn` through re-exports.

    A facade (`pkg/__init__.py` with `from ._client import Client`, a Rust
    `lib.rs` with `pub use frame::Frame;`, an `index.ts` barrel) is often
    the only direct importer of what it exposes (issue #2573). A module is
    reached through an importer X when it imports from X a name X bound by
    importing it, or when it imports all of X and X is a facade; see
    `_reach`. Each row keeps its own statement and lists in `via` the
    statements it came through, consumer side first.

    Breadth-first, one query per hop: a module is listed at the depth it is
    first reached, with the statements that reach it there, and never again,
    so a direct importer is listed once. A later path bringing it a name it
    did not bind there is still walked on, for that name alone, so a module
    importing the name from it is reached; a module is walked again only
    for names new to it, so a cycle of re-exports ends. `repo_root` adds the
    character columns, as for `callers`, to every row and every `via` entry.
    """
    chars = CharColumns(repo_root)
    direct = _direct_importers(fetch_all, project_name, module_qn, chars)
    out = [ReexportImporterRow(**row, via=[]) for row in direct]
    frontier: dict[str, list[_ReexportEntry]] = {}
    for row in direct:
        names = _bound_names(row, module_qn, None)
        frontier.setdefault(row["module"], []).append(
            _ReexportEntry(row=row, via=[], names=names)
        )
    # The names each module has been walked on with; the target passes
    # nothing back to itself.
    walked: dict[str, frozenset[str] | None] = {module_qn: None}
    for module, entries in frontier.items():
        walked[module] = _union_names(entry["names"] for entry in entries)
    owns = _owner_check(fetch_all, project_name)
    while frontier:
        hops = _reexport_hops(fetch_all, project_name, sorted(frontier), owns, chars)
        found = _reexport_step(hops, frontier, walked, out)
        for module, entries in found.items():
            walked[module] = _union_names(
                [walked.get(module, frozenset()), *(e["names"] for e in entries)]
            )
        frontier = found
    return sorted(out, key=lambda r: (len(r["via"]), *_importer_key(r)))


# --- tests_reaching ------------------------------------------------------------


def _rust_test_inputs(
    fetch_all: QueryFn,
    project_name: str,
    reached: dict[_NodeId, PropertyDict],
    owns: Callable[[str], bool],
) -> dict[_NodeId, PropertyDict]:
    """The unreached nodes that say which Rust code is a test.

    A Rust test is known by the module or the `#[test]` function around it,
    which need not reach the symbol themselves. None are read without Rust.
    """
    paths = sorted(
        {
            path
            for props in reached.values()
            if (path := str(props.get(cs.KEY_PATH) or "")).endswith(cs.EXT_RS)
        }
    )
    if not paths:
        return {}
    scope: PropertyDict = {
        cs.KEY_PROJECT_PREFIX: _prefix(project_name),
        cs.KEY_LONGER_PROJECT_PREFIXES: [],
    }
    rows = [
        *fetch_all(cq.CYPHER_DELTA_RUST_MODULES, scope),
        *fetch_all(
            cq.CYPHER_DELTA_RUST_TEST_FNS, {**scope, cs.CYPHER_PARAM_PATHS: paths}
        ),
    ]
    return {
        key: _node_props(row)
        for row in rows
        if (key := (str(row.get(cs.KEY_LABEL, "")), _text_qn(row))) not in reached
        and owns(key[1])
    }


def requested_fixtures(rows: Iterable[ResultRow]) -> set[str]:
    """What the callers in `CYPHER_DELTA_CALLERS_OF`'s rows request as a
    pytest fixture."""
    return {
        str(row.get(cs.KEY_TO_QN))
        for row in rows
        if row.get(cs.KEY_VIA) == cs.PYTEST_INJECTION
    }


def is_pytest_fixture(props: PropertyDict, requested: bool) -> bool:
    """Whether a reached definition is a pytest fixture: one some caller
    requests (`requested`), or one whose decorator is written as pytest's."""
    if requested:
        return True
    decorators = props.get(cs.KEY_DECORATORS)
    return (
        str(props.get(cs.KEY_PATH) or "").endswith((cs.EXT_PY, cs.EXT_PYI))
        and isinstance(decorators, list)
        and any(
            normalize_decorator_root(str(decorator)) in cs.PYTEST_FIXTURE_DECORATORS
            for decorator in decorators
        )
    )


def _callers_of(
    fetch_all: QueryFn, project_name: str, qualified_names: list[str]
) -> list[ResultRow]:
    """Everything that calls, references or constructs one of the names. The
    reader decides by the project list whose callers they are."""
    return fetch_all(
        cq.CYPHER_DELTA_CALLERS_OF,
        {
            cs.KEY_PROJECT_PREFIX: _prefix(project_name),
            cs.KEY_LONGER_PROJECT_PREFIXES: [],
            cs.KEY_QNS: qualified_names,
        },
    )


def _decorated_python(
    nodes: Mapping[_NodeId, PropertyDict], qualified_names: Collection[str]
) -> list[str]:
    wanted = set(qualified_names)
    return sorted(
        qn
        for (_label, node_qn), props in nodes.items()
        if (qn := str(node_qn)) in wanted
        and props.get(cs.KEY_DECORATORS)
        and str(props.get(cs.KEY_PATH) or "").endswith(cs.EXT_PY)
    )


class ReachIndex:
    """The callers leading to one symbol plus the test classifier's inputs.

    Read one hop at a time, so the cost follows what reaches the symbol and
    not the size of the project.
    """

    def __init__(
        self,
        nodes: dict[_NodeId, PropertyDict],
        reverse: dict[str, set[str]],
        fixtures: Collection[str] = (),
    ) -> None:
        self._by_qn: dict[str, tuple[str, PropertyDict]] = {
            str(qn): (label, props) for (label, qn), props in nodes.items()
        }
        self._reverse = reverse
        # What some caller requests as a pytest fixture.
        self._fixtures = frozenset(fixtures)
        self._rust_modules = _rust_test_modules_from_nodes(nodes)
        self._rust_spans = _rust_test_fn_spans(nodes)

    @classmethod
    def build(
        cls,
        fetch_all: QueryFn,
        project_name: str,
        qualified_name: str,
        max_depth: int | None = None,
        *,
        min_resolution: str | None = None,
    ) -> ReachIndex:
        owns = _owner_check(fetch_all, project_name)
        nodes: dict[_NodeId, PropertyDict] = {}
        reverse: dict[str, set[str]] = {}
        fixtures: set[str] = set()
        seen = {qualified_name}
        frontier = [qualified_name] if owns(qualified_name) else []
        depth = 0
        while frontier and (max_depth is None or depth < max_depth):
            depth += 1
            callers: set[str] = set()
            rows = _callers_of(fetch_all, project_name, frontier)
            fixtures |= requested_fixtures(rows)
            for row in rows:
                if not passes_resolution(row, min_resolution):
                    continue
                caller = _text_qn(row)
                # A foreign caller must neither be reported nor be a hop the
                # walk continues through (issue #1982).
                if not caller or not owns(caller):
                    continue
                nodes[(str(row.get(cs.KEY_LABEL, "")), caller)] = _node_props(row)
                reverse.setdefault(str(row.get(cs.KEY_TO_QN)), set()).add(caller)
                callers.add(caller)
            frontier = sorted(callers - seen)
            seen |= callers
        # What a depth limit stopped at may be a fixture too: one more read
        # says which are requested, for the decorated Python ones alone.
        if decorated := _decorated_python(nodes, frontier):
            fixtures |= requested_fixtures(
                _callers_of(fetch_all, project_name, decorated)
            )
        around = _rust_test_inputs(fetch_all, project_name, nodes, owns)
        return cls({**around, **nodes}, reverse, fixtures)

    def _walk(
        self, qualified_name: str, max_depth: int | None = None
    ) -> tuple[dict[str, int], dict[str, str]]:
        depth_of: dict[str, int] = {qualified_name: 0}
        through_of: dict[str, str] = {qualified_name: qualified_name}
        frontier = [qualified_name]
        depth = 0
        while frontier and (max_depth is None or depth < max_depth):
            depth += 1
            next_frontier: list[str] = []
            for qn in sorted(frontier):
                for caller in sorted(self._reverse.get(qn, ())):
                    if caller in depth_of:
                        continue
                    depth_of[caller] = depth_of[qn] + 1
                    through_of[caller] = qn
                    next_frontier.append(caller)
            frontier = next_frontier
        return depth_of, through_of

    def span(self, qualified_name: str) -> tuple[int, int]:
        """The recorded (start, end) lines of a node, 0 where unknown; the
        start is the first decorator's line, as `definition()` answers."""
        entry = self._by_qn.get(qualified_name)
        if entry is None:
            return 0, 0
        props = entry[1]
        own, end = props.get(cs.KEY_START_LINE), props.get(cs.KEY_END_LINE)
        start = _decorated_start(props, own if isinstance(own, int) else None)
        return (
            start if isinstance(start, int) else 0,
            end if isinstance(end, int) else 0,
        )

    def tests_reaching(
        self, qualified_name: str, max_depth: int | None = None
    ) -> list[TestReachRow]:
        depth_of, through_of = self._walk(qualified_name, max_depth)
        out: list[TestReachRow] = []
        for qn, depth in depth_of.items():
            if qn == qualified_name:
                continue
            entry = self._by_qn.get(qn)
            if entry is None:
                continue
            label, props = entry
            path = str(props.get(cs.KEY_PATH) or "")
            if is_pytest_fixture(props, qn in self._fixtures):
                continue
            if _is_test_symbol(props, qn, path, self._rust_modules, self._rust_spans):
                out.append(
                    TestReachRow(
                        label=label,
                        qualified_name=qn,
                        path=path or None,
                        depth=depth,
                        through=through_of[qn],
                    )
                )
        return sorted(out, key=lambda r: (r["depth"], r["qualified_name"]))


def tests_reaching(
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    max_depth: int | None = None,
    *,
    min_resolution: str | None = None,
) -> list[TestReachRow]:
    """Test symbols from which `qualified_name` is reachable, with distance.

    Walks CALLS / REFERENCES / INSTANTIATES backwards, one query per hop, and
    keeps the reached definitions the dead-code root classifier calls tests,
    so Rust `#[cfg(test)]` modules count exactly as they do there. `max_depth`
    stops the walk that many hops out; None walks the whole closure.
    """
    index = ReachIndex.build(
        fetch_all,
        project_name,
        qualified_name,
        max_depth,
        min_resolution=min_resolution,
    )
    return index.tests_reaching(qualified_name, max_depth)


# --- cross-service edges (issue #1603) ---------------------------------------


def _endpoint_row(row: ResultRow) -> EndpointRow:
    callers = row.get(cs.KEY_CALLERS)
    return EndpointRow(
        endpoint=str(row.get(cs.KEY_ENDPOINT) or ""),
        kind=_opt_str(row.get(cs.KEY_KIND)),
        label=str(row.get(cs.KEY_LABEL) or ""),
        handler=str(row.get(cs.KEY_HANDLER) or ""),
        path=_opt_str(row.get(cs.KEY_PATH)),
        callers=callers if isinstance(callers, int) else 0,
    )


def _endpoint_caller_row(row: ResultRow) -> EndpointCallerRow:
    return EndpointCallerRow(
        label=str(row.get(cs.KEY_LABEL) or ""),
        qualified_name=str(row.get(cs.KEY_QUALIFIED_NAME) or ""),
        path=_opt_str(row.get(cs.KEY_PATH)),
        url=_opt_str(row.get(cs.KEY_URL)),
        direction=_opt_str(row.get(cs.KEY_DIRECTION)),
        endpoint=str(row.get(cs.KEY_ENDPOINT) or ""),
        handler=str(row.get(cs.KEY_HANDLER) or ""),
    )


def capture_gap(
    fetch_all: QueryFn,
    project_name: str,
    required: frozenset[cs.RelationshipType],
) -> CaptureGap | None:
    """What the project's last sync left out of `required`, or None.

    None when every required relationship was captured, and also for a
    graph synced before the capture was recorded: an unknown selection is
    not evidence that a group was off, so it stays silent (issue #2521).
    """
    rows = fetch_all(cq.CYPHER_PROJECT_CAPTURE, {cs.KEY_PROJECT_NAME: project_name})
    recorded = rows[0].get(cs.KEY_CAPTURED_RELATIONSHIPS) if rows else None
    if not isinstance(recorded, list):
        return None
    missing = {rel for rel in required if rel.value not in recorded}
    if not missing:
        return None
    return CaptureGap(
        groups=sorted(
            group.value
            for group, rels in cs.CAPTURE_GROUP_RELS.items()
            if rels & missing
        ),
        relationships=sorted(rel.value for rel in missing),
        root_path=_opt_str(rows[0].get(cs.KEY_ROOT_PATH)),
    )


def endpoints(fetch_all: QueryFn, project_name: str) -> list[EndpointRow]:
    """The endpoints a project exposes, each with its handler and how many
    call sites in the whole graph reach it. Zero callers on a graph that
    holds only this project means "none indexed", not "dead"."""
    params = {cs.KEY_PROJECT_PREFIX: _prefix(project_name)}
    return [_endpoint_row(row) for row in fetch_all(cq.CYPHER_GRAPH_ENDPOINTS, params)]


class UnknownEndpointError(ValueError):
    """An `endpoint_callers` target that names no endpoint the project
    exposes; the message carries the close identities and handlers."""


def endpoint_callers(
    fetch_all: QueryFn, project_name: str, target: str
) -> list[EndpointCallerRow]:
    """Call sites, in any project, that reach the endpoint `target` names:
    the handler's qualified name or the endpoint identity. An identity
    matches in any framework's path-parameter syntax (`GET /users/{id}`,
    `:id`, `<id>`), and a concrete request (`GET /users/42`) matches the
    templates it would be routed to.

    Through a NETWORK resource that RESOLVES_TO the endpoint, or directly for
    the RPC and dispatch kinds, which join without RESOLVES_TO. A target that
    names no endpoint raises `UnknownEndpointError`: an empty answer means
    the endpoint exists and nothing reaches it (issue #3186).
    """
    prefix = _prefix(project_name)
    # `foo.` selects `foo.bar`'s handlers too, and a concrete or re-spelled
    # target would resolve to that project's route: only this project's own
    # endpoints are matched and answered for. The callers stay unscoped, as
    # they are reported from any project.
    owns = _owner_check(fetch_all, project_name)
    exposed = [
        row
        for row in fetch_all(
            cq.CYPHER_GRAPH_EXPOSED_ENDPOINTS, {cs.KEY_PROJECT_PREFIX: prefix}
        )
        if owns(str(row.get(cs.KEY_HANDLER)))
    ]
    keys = _endpoint_keys(exposed, target, project_name)
    if not keys:
        raise UnknownEndpointError(_unknown_endpoint(exposed, project_name, target))
    rows = {
        _endpoint_caller_key(row): row
        for key in keys
        for query in (
            cq.CYPHER_GRAPH_ENDPOINT_CALLERS,
            cq.CYPHER_GRAPH_ENDPOINT_DIRECT_CALLERS,
        )
        for row in map(
            _endpoint_caller_row,
            fetch_all(query, {cs.KEY_PROJECT_PREFIX: prefix, cs.KEY_QN: key}),
        )
        if owns(row["handler"])
    }
    # Every field in the key: a caller that both reads and writes one URL is
    # two rows, and two handlers can share a caller (bot review on PR #1975).
    return [rows[key] for key in sorted(rows)]


def _endpoint_caller_key(row: EndpointCallerRow) -> tuple[str, ...]:
    return (
        row["qualified_name"],
        row["url"] or "",
        row["path"] or "",
        row["direction"] or "",
        row["endpoint"],
        row["handler"],
    )


def _endpoint_keys(
    exposed: list[ResultRow], target: str, project_name: str
) -> list[str]:
    # The handler or stored identities `target` means: itself when the
    # project exposes it as written, else the routes a `METHOD /path`
    # request reaches, by the same rule that links a client's URL to a
    # route. A parameter segment in the target (`{id}`) is a value like any
    # other, so it reaches the route's parameter in whichever syntax that
    # route declares it (`:id`, `<id>`, `<int:id>`).
    from .parsers.endpoint_routes import METHOD_ANY
    from .parsers.endpoints import inferred_route_identities, url_matches_template

    handlers = {str(row.get(cs.KEY_HANDLER)) for row in exposed}
    identities = sorted({str(row.get(cs.KEY_ENDPOINT)) for row in exposed})
    if target in handlers or target in identities:
        return [target]
    method, _, path = target.strip().partition(" ")
    method, path = method.upper(), path.strip()
    if not path.startswith(cs.SEPARATOR_SLASH):
        # An RPC or dispatch identity has no path: it matches as written.
        return []
    served: list[str] = []
    for identity in identities:
        route_method, _, template = identity.partition(" ")
        if route_method.upper() in (method, METHOD_ANY) and url_matches_template(
            path, template.strip()
        ):
            served.append(identity)
    # A client-facing path behind a proxy prefix or a router mount reaches
    # the route the linker inferred for it, so the callers it linked answer.
    return served or inferred_route_identities(path, method, identities, project_name)


def _unknown_endpoint(exposed: list[ResultRow], project_name: str, target: str) -> str:
    names = sorted(
        {str(row.get(cs.KEY_ENDPOINT)) for row in exposed}
        | {str(row.get(cs.KEY_HANDLER)) for row in exposed}
    )
    close = difflib.get_close_matches(
        target, names, n=cs.GRAPH_SUGGESTION_LIMIT, cutoff=cs.GRAPH_SUGGESTION_CUTOFF
    )
    return cs.MCP_UNKNOWN_ENDPOINT.format(target=target, project=project_name) + (
        did_you_mean(close) if close else cs.MCP_UNKNOWN_ENDPOINT_HINT
    )


def _delivered(
    dependency: RemoteDependencyRow, topics: Topics, room: int
) -> list[RemoteDependencyRow]:
    """A publish, once for each function that takes its message."""
    from .messaging.queries import dynamic

    name = dependency["url"] or ""
    handlers = topics.handlers(name) if not dynamic(name) else []
    if not handlers:
        return [dependency]
    if len(handlers) > room:
        dependency["handlers"] = len(handlers)
        return [dependency]
    rows = []
    for handler in handlers:
        row = dependency.copy()
        row["handler"] = handler.caller
        row["handler_project"] = handler.project
        row["endpoint"] = handler.topic
        rows.append(row)
    return rows


def remote_dependencies(
    fetch_all: QueryFn, project_name: str, *, allowed: frozenset[str] | None = None
) -> list[RemoteDependencyRow]:
    """Network requests and publishes, including destinations with no handler.

    Once the publishes fill `MAX_DELIVERIES` rows, each further one is a
    single row that counts its handlers.
    """
    from .messaging.constants import ASYNC_HOP
    from .messaging.queries import MAX_DELIVERIES, Topics

    params = {cs.KEY_PROJECT_PREFIX: _prefix(project_name)}
    result: list[RemoteDependencyRow] = []
    topics: Topics | None = None
    room = MAX_DELIVERIES
    for row in fetch_all(cq.CYPHER_GRAPH_REMOTE_DEPENDENCIES, params):
        dependency = RemoteDependencyRow(
            label=str(row.get(cs.KEY_LABEL) or ""),
            qualified_name=str(row.get(cs.KEY_QUALIFIED_NAME) or ""),
            path=_opt_str(row.get(cs.KEY_PATH)),
            url=_opt_str(row.get(cs.KEY_URL)),
            direction=_opt_str(row.get(cs.KEY_DIRECTION)),
            endpoint=_opt_str(row.get(cs.KEY_ENDPOINT)),
            handler=_opt_str(row.get(cs.KEY_HANDLER)),
            handler_project=_opt_str(row.get(cs.KEY_HANDLER_PROJECT)),
        )
        if dependency["direction"] != cs.RelationshipType.PUBLISHES_TO:
            result.append(dependency)
            continue
        dependency["via"] = ASYNC_HOP
        topics = topics or Topics(fetch_all, allowed)
        delivered = _delivered(dependency, topics, room)
        room = max(0, room - len(delivered))
        result.extend(delivered)
    return result


# --- unknown projects and names (issue #2461) ----------------------------------
#
# Every read above is scoped by a project prefix and walks edges from a name,
# so a project the graph does not hold and a name it never saw both answer
# with nothing -- the same `[]` a definition nobody calls gets. The CLI and
# the MCP tools tell them apart with these, and only once an answer is empty.


def indexed_projects(fetch_all: QueryFn) -> dict[str, str | None]:
    """{project name: the root it was indexed from} for every project."""
    return project_roots_from_rows(fetch_all(cq.CYPHER_LIST_PROJECTS, None))


def close_project_names(project_name: str, known: Iterable[str]) -> list[str]:
    """The indexed projects a mistyped or stale `project_name` most likely
    means, closest spelling first.

    Names are `<dir>__<hash>`: a close spelling catches a typo in the hash,
    and the same `<dir>` part catches a bare directory name, a stale hash or
    another checkout, which a spelling ratio misses once the hash differs.
    """
    names = sorted(set(known))
    close = difflib.get_close_matches(
        project_name,
        names,
        n=cs.GRAPH_SUGGESTION_LIMIT,
        cutoff=cs.GRAPH_SUGGESTION_CUTOFF,
    )
    stem = project_name.split(cs.PROJECT_NAME_DIGEST_MARKER, 1)[0]
    same_dir = [
        name
        for name in names
        if name.split(cs.PROJECT_NAME_DIGEST_MARKER, 1)[0] == stem
    ]
    return list(dict.fromkeys([*close, *same_dir]))[: cs.GRAPH_SUGGESTION_LIMIT]


def projects_rooted_at(roots: dict[str, str | None], repo_root: Path) -> list[str]:
    """The projects indexed from `repo_root`, whatever they were named.

    A repository indexed with a name of its own is not the `<dir>__<hash>`
    its path derives, so a query run from inside it misses it by name alone.
    """
    here = repo_root.resolve()
    return sorted(
        name for name, root in roots.items() if root and Path(root).resolve() == here
    )


def node_exists(fetch_all: QueryFn, qualified_name: str) -> bool:
    """Whether any node, in any project, carries `qualified_name`."""
    return bool(fetch_all(cq.CYPHER_GRAPH_NODE_EXISTS, {cs.KEY_QN: qualified_name}))


def similar_targets(
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    *,
    owner_check: OwnerCheck | None = None,
) -> list[str]:
    """This project's definitions a missing `qualified_name` most likely
    means: close spellings of its last part under the same parent, then the
    definitions that carry that last part as their name, wherever they are.
    """
    owns = owner_check or _owner_check(fetch_all, project_name)
    parent, _, leaf = qualified_name.rpartition(cs.SEPARATOR_DOT)
    close: list[str] = []
    # Under the project root itself the pool would be the whole project.
    if parent.startswith(_prefix(project_name)):
        under = _prefix(parent)
        rows = fetch_all(
            cq.CYPHER_GRAPH_DEFINITIONS_UNDER, {cs.KEY_PROJECT_PREFIX: under}
        )
        # Scored on the part after the parent: the shared prefix would make
        # every sibling look close.
        by_rest = {qn[len(under) :]: qn for r in rows if owns(qn := _text_qn(r))}
        close = [
            by_rest[rest]
            for rest in difflib.get_close_matches(
                leaf,
                sorted(by_rest),
                n=cs.GRAPH_SUGGESTION_LIMIT,
                cutoff=cs.GRAPH_SUGGESTION_CUTOFF,
            )
        ]
    same_name = (
        [
            s["qualified_name"]
            for s in resolve(fetch_all, project_name, leaf, owner_check=owner_check)
        ]
        if leaf
        else []
    )
    named = [qn for qn in same_name if qn.rpartition(cs.SEPARATOR_DOT)[2] == leaf]
    return list(dict.fromkeys([*close, *named]))[: cs.GRAPH_SUGGESTION_LIMIT]


def did_you_mean(names: Sequence[str]) -> str:
    """The " Did you mean: ...?" tail of a refusal, or nothing."""
    if not names:
        return ""
    return f" Did you mean: {cs.SEPARATOR_COMMA_SPACE.join(names)}?"


_FIND_PATH_REL_TYPES = frozenset(
    {
        cs.RelationshipType.CALLS.value,
        cs.RelationshipType.REFERENCES.value,
        cs.RelationshipType.INSTANTIATES.value,
        cs.RelationshipType.IMPORTS.value,
        cs.RelationshipType.INHERITS.value,
        cs.RelationshipType.IMPLEMENTS.value,
        cs.RelationshipType.FLOWS_TO.value,
    }
)
_FIND_PATH_MAX_DEPTH = 10


class PathHop(TypedDict):
    source: str
    target: str
    relationship: str
    path: str | None
    line: int | None
    col: int | None


class PathResult(TypedDict):
    found: bool
    source: str
    sink: str
    length: int
    hops: list[PathHop]
    error: NotRequired[str]


def _resolve_path_endpoint(
    fetch_all: QueryFn, project_name: str, target: str
) -> tuple[str | None, str | None]:
    from .gloss import _is_refusal, resolve_one

    resolved = resolve_one(fetch_all, project_name, target)
    if _is_refusal(resolved):
        return None, str(resolved.get(cs.DICT_KEY_ERROR, ""))
    return resolved["qualified_name"], None


def _edge_sort_key(row: ResultRow) -> tuple[str, str, str, str, int, int]:
    return (
        str(row.get("src") or ""),
        str(row.get("dst") or ""),
        str(row.get(cs.KEY_REL_TYPE) or ""),
        str(row.get(cs.KEY_PATH) or ""),
        int(line) if isinstance(line := row.get(cs.KEY_LINE), int) else -1,
        int(col) if isinstance(col := row.get(cs.KEY_COL), int) else -1,
    )


def _row_to_hop(row: ResultRow) -> PathHop:
    line = row.get(cs.KEY_LINE)
    col = row.get(cs.KEY_COL)
    path = row.get(cs.KEY_PATH)
    return PathHop(
        source=str(row.get("src") or ""),
        target=str(row.get("dst") or ""),
        relationship=str(row.get(cs.KEY_REL_TYPE) or ""),
        path=path if isinstance(path, str) else None,
        line=line if isinstance(line, int) and not isinstance(line, bool) else None,
        col=col if isinstance(col, int) and not isinstance(col, bool) else None,
    )


def _reconstruct_hops(
    parents: dict[str, PathHop], source_qn: str, sink_qn: str
) -> list[PathHop]:
    hops: list[PathHop] = []
    current = sink_qn
    while current != source_qn:
        hop = parents[current]
        hops.append(hop)
        current = hop["source"]
    hops.reverse()
    return hops


def _parse_path_rels(
    rel_types: Sequence[str] | None,
) -> tuple[frozenset[str] | None, str | None]:
    if rel_types is None:
        return _FIND_PATH_REL_TYPES, None
    requested = {r.upper() for r in rel_types if r}
    invalid = sorted(requested - _FIND_PATH_REL_TYPES)
    if invalid:
        return (
            None,
            "Unsupported relationship type(s): {invalid}. Allowed: {allowed}.".format(
                invalid=", ".join(invalid),
                allowed=", ".join(sorted(_FIND_PATH_REL_TYPES)),
            ),
        )
    return (frozenset(requested) if requested else _FIND_PATH_REL_TYPES), None


def _bfs_shortest_path(
    fetch_all: QueryFn,
    project_name: str,
    source_qn: str,
    sink_qn: str,
    depth_limit: int,
    allowed: frozenset[str],
    owns: Callable[[str], bool],
) -> list[PathHop] | None:
    prefix = _prefix(project_name)
    visited = {source_qn}
    frontier = [source_qn]
    parents: dict[str, PathHop] = {}
    for _ in range(depth_limit):
        if not frontier:
            return None
        rows = fetch_all(
            cq.CYPHER_GRAPH_OUTGOING_EDGES,
            {cs.KEY_QNS: frontier, cs.KEY_PROJECT_PREFIX: prefix},
        )
        next_frontier: list[str] = []
        for row in sorted(rows, key=_edge_sort_key):
            rel_type = str(row.get(cs.KEY_REL_TYPE) or "")
            dst = str(row.get("dst") or "")
            if not dst or rel_type not in allowed or dst in visited or not owns(dst):
                continue
            visited.add(dst)
            parents[dst] = _row_to_hop(row)
            if dst == sink_qn:
                return _reconstruct_hops(parents, source_qn, sink_qn)
            next_frontier.append(dst)
        frontier = next_frontier
    return None


def _path_error(source: str, sink: str, error: str) -> PathResult:
    return PathResult(
        found=False,
        source=source,
        sink=sink,
        length=0,
        hops=[],
        error=error,
    )


def find_path(
    fetch_all: QueryFn,
    project_name: str,
    source: str,
    sink: str,
    *,
    max_depth: int = 6,
    rel_types: Sequence[str] | None = None,
) -> PathResult:
    """Find the shortest deterministic directed path from `source` to `sink` (#3869)."""
    allowed, rel_err = _parse_path_rels(rel_types)
    if rel_err is not None or allowed is None:
        return _path_error(source, sink, rel_err or "")

    try:
        owns = verified_owner_check(fetch_all, project_name)
    except Exception as error:
        return _path_error(
            source,
            sink,
            f"Could not verify project ownership for {project_name!r}: {error}",
        )

    source_qn, src_err = _resolve_path_endpoint(fetch_all, project_name, source)
    if src_err is not None or source_qn is None or not owns(source_qn):
        return _path_error(
            source,
            sink,
            src_err or cs.FIND_PATH_UNKNOWN.format(target=source, project=project_name),
        )
    sink_qn, sink_err = _resolve_path_endpoint(fetch_all, project_name, sink)
    if sink_err is not None or sink_qn is None or not owns(sink_qn):
        return _path_error(
            source_qn,
            sink,
            sink_err or cs.FIND_PATH_UNKNOWN.format(target=sink, project=project_name),
        )
    if source_qn == sink_qn:
        return PathResult(found=True, source=source_qn, sink=sink_qn, length=0, hops=[])

    depth_limit = max(1, min(int(max_depth), _FIND_PATH_MAX_DEPTH))
    hops = _bfs_shortest_path(
        fetch_all, project_name, source_qn, sink_qn, depth_limit, allowed, owns
    )
    if hops is None:
        return PathResult(
            found=False, source=source_qn, sink=sink_qn, length=0, hops=[]
        )
    return PathResult(
        found=True, source=source_qn, sink=sink_qn, length=len(hops), hops=hops
    )
