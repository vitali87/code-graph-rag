from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from loguru import logger
from pydantic_ai import Tool
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .. import constants as cs
from .. import exceptions as ex
from ..config import settings
from ..console_marks import status_mark
from ..constants import (
    QUERY_NOT_AVAILABLE,
    QUERY_RESULTS_PANEL_TITLE,
    QUERY_SUMMARY_SUCCESS,
)
from ..schemas import QueryGraphData
from ..services import ReadOnlyQueryProtocol
from ..services.graph_service import is_query_rejection
from ..services.llm import CypherQueryGenerator
from ..types_defs import ResultRow
from ..utils.terminal_console import terminal_aware_console
from ..utils.token_utils import truncate_results_by_tokens
from . import tool_descriptions as td

_IDENT = r"[A-Z_][A-Z0-9_]*"
_MAGNITUDE_FNS = r"COUNT|SUM|AVG|MIN|MAX"
_AGGREGATE_FNS = rf"{_MAGNITUDE_FNS}|COLLECT"

# Projected `<ident>.qualified_name` (rejects bare literals and `AS qualified_name_*`).
_PROJECTED_QUALIFIED_NAME_RE = re.compile(
    rf"{_IDENT}\.{cs.CYPHER_QUALIFIED_NAME_TOKEN}(?![A-Z0-9_])"
)
_PROPERTY_READ_RE = re.compile(rf"\b({_IDENT})\.({_IDENT})\b", re.IGNORECASE | re.ASCII)
_AGGREGATED_ENTITY_RE = re.compile(
    rf"\b(?:{_AGGREGATE_FNS})\s*\(\s*(?:DISTINCT\s+)?({_IDENT})\s*\)",
    re.IGNORECASE | re.ASCII,
)
_AGGREGATED_READ_RE = re.compile(
    rf"\b(?:{_AGGREGATE_FNS})\s*\(\s*(?:DISTINCT\s+)?({_IDENT})(?:\.{_IDENT})?\s*\)",
    re.IGNORECASE | re.ASCII,
)
# Magnitude-only aggregates; excludes COLLECT, which returns entities themselves (#1843).
_MAGNITUDE_AGGREGATED_ENTITY_RE = re.compile(
    rf"\b(?:{_MAGNITUDE_FNS})\s*\(\s*(?:DISTINCT\s+)?({_IDENT})\s*\)",
    re.IGNORECASE | re.ASCII,
)
# DISTINCT is stripped in Python instead of matched beside `[^)]*` to avoid
# super-linear backtracking on overlapping whitespace quantifiers (python:S8786).
_AGGREGATE_OPERAND_RE = re.compile(rf"\b(?:{_AGGREGATE_FNS})\s*\(([^)]*)\)")
_AGGREGATE_CALL_RE = re.compile(rf"\b(?:{_AGGREGATE_FNS})\s*\(", re.IGNORECASE)
_SOLE_AGGREGATE_RE = re.compile(rf"\s*(?:{_AGGREGATE_FNS})\s*\([^)]*\)\s*")

# Plain projection term patterns allowed in a scoped RETURN clause.
_IDENT_RE = re.compile(_IDENT)
_PLAIN_PROPERTY_RE = re.compile(rf"{_IDENT}\.{_IDENT}")
_REL_TYPE_CALL_RE = re.compile(rf"(?:TYPE|LABELS)\(\s*{_IDENT}\s*\)")
_NUMERIC_LITERAL_RE = re.compile(r"-?\d+(?:\.\d+)?", re.ASCII)
_QUOTED_STRING_RE = re.compile(r"""(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""")
# 1-to-1 ASCII uppercasing preserves character offsets for non-ASCII chars like `ß`.
_ASCII_UPPER_TABLE = str.maketrans(
    "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


def _ascii_upper(text: str) -> str:
    return text.translate(_ASCII_UPPER_TABLE)


_LABELS_ENTITY_RE = re.compile(
    rf"\bLABELS\(\s*({_IDENT})\s*\)", re.IGNORECASE | re.ASCII
)
_LEADING_DISTINCT_RE = re.compile(rf"^{cs.CYPHER_DISTINCT_KEYWORD}\s+")
# Single leading whitespace keeps blanked string literals out of the `AS` span.
_ALIAS_SPLIT_RE = re.compile(r"\sAS\s+")
_BINDABLE_OPERAND_RE = re.compile(rf"^{_IDENT}(?:\.{_IDENT})?$")

# Trailing clauses that end a RETURN projection, matching any whitespace (#1494).
_POST_RETURN_RE = re.compile(
    "|".join(
        r"\s+".join(re.escape(word) for word in keyword.split())
        for keyword in cs.CYPHER_POST_RETURN_KEYWORDS
    ).join((r"\s(?:", r")")),
)
_CONJUNCT_RE = re.compile(
    rf"^\s*{_IDENT}\.{_IDENT}\s*(?:STARTS WITH|ENDS WITH|CONTAINS|=~|<>|=|<|>|<=|>=)"
    r"""\s*(?:'[^']*'|"[^"]*"|[A-Z0-9_.$]+)\s*$"""
)
_LABEL_CONJUNCT_RE = re.compile(cs.CYPHER_LABEL_CONJUNCT_PATTERN)
_CONJUNCTION_SEPARATOR_RE = re.compile(r"\bAND\b")
_UNANALYSABLE_RE = re.compile(
    r"\bUNION\b|\bCALL\b|\bUNWIND\b|(?<!STARTS )(?<!ENDS )\bWITH\b"
)
# Strings are alternated before comments so `"http://x"` is never read as a line comment.
_INERT_TEXT_RE = re.compile(
    r"'(?:[^'\\]|\\.)*'"
    r'|"(?:[^"\\]|\\.)*"'
    r"|//[^\n]*"
    r"|/\*.*?\*/",
    re.DOTALL,
)
_PROJECT_LITERAL_RE = re.compile(
    rf"[A-Z0-9_-]+{cs.PROJECT_NAME_DIGEST_MARKER}[0-9A-F]{{{cs.PROJECT_NAME_DIGEST_LEN}}}\.?"
)
# Full `<base>__<8 hex>` shape prevents `__init__` from matching as a project name.
_PROJECT_NAME_RE = re.compile(
    rf".+{cs.PROJECT_NAME_DIGEST_MARKER}[0-9a-f]{{{cs.PROJECT_NAME_DIGEST_LEN}}}"
)
_NODE_ALIAS_RE = re.compile(rf"^\s*({_IDENT})\b", re.IGNORECASE | re.ASCII)
_MATCH_CLAUSE_SPLIT_RE = re.compile(
    r"\b(OPTIONAL\s+MATCH|MATCH|WHERE)\b", re.IGNORECASE
)
_PAGINATION_RE = re.compile(r"\b(?:SKIP|LIMIT)\b", re.IGNORECASE)
_PLAIN_RETURN_TERM_RE = re.compile(
    rf"^\s*({_IDENT})\.({_IDENT})(?:\s+AS\s+({_IDENT}))?\s*$",
    re.IGNORECASE | re.ASCII,
)
_TARGET_QN_TOKEN = "TARGET_QN"


def has_aggregate_call(text: str) -> bool:
    """Whether `text` contains a Cypher aggregate call, allowing whitespace before `(`."""
    return _AGGREGATE_CALL_RE.search(text) is not None


@dataclass(frozen=True)
class EntityAttribution:
    """Columns projected for one entity in a plain RETURN clause."""

    qn_column: str
    target_qn_column: str | None = None
    other_columns: tuple[str, ...] = ()
    optional: bool = False


def _lookup_required_qn_value(
    row: ResultRow,
    lower_map: ResultRow,
    key: str,
    *,
    allow_bare_fallback: bool,
) -> tuple[bool, object]:
    if key in row:
        return True, row[key]
    lookup = key.lower()
    if lookup in lower_map:
        return True, lower_map[lookup]
    if (
        allow_bare_fallback
        and cs.SEPARATOR_DOT in lookup
        and cs.CYPHER_QUALIFIED_NAME_TOKEN.lower() in lower_map
    ):
        return True, lower_map[cs.CYPHER_QUALIFIED_NAME_TOKEN.lower()]
    return False, None


def _row_has_required_project_evidence(
    row: ResultRow,
    project_name: str,
    prefix: str,
    required_qn_keys: tuple[str, ...],
) -> bool:
    """Whether every projected ``qualified_name`` column belongs to ``project_name``.

    Drops rows where a projected ``qualified_name`` is missing, ``None`` (such
    as ``File``/``Folder``/``Project`` nodes or unmatched ``OPTIONAL MATCH``
    entities), non-string, or outside ``project_name`` (including custom
    non-derived project names).
    """
    if not required_qn_keys:
        return True
    lower_map = {str(k).lower(): v for k, v in row.items()}
    allow_bare_fallback = len(required_qn_keys) == 1
    for key in required_qn_keys:
        found, value = _lookup_required_qn_value(
            row, lower_map, key, allow_bare_fallback=allow_bare_fallback
        )
        if not found or not isinstance(value, str):
            return False
        if value != project_name and not value.startswith(prefix):
            return False
    return True


def _keep_scoped_row(
    row: ResultRow,
    prefix: str,
    project_name: str,
    longest_projects: tuple[str, ...],
    *,
    require_positive: bool,
    entity_columns: Sequence[EntityAttribution] | None,
    required_qn_keys: tuple[str, ...],
) -> bool:
    if _row_is_outside(row, prefix, project_name, longest_projects):
        return False
    if entity_columns:
        if not _row_attributes_entities(
            row,
            entity_columns,
            prefix,
            project_name,
            longest_projects,
            require_positive=require_positive,
        ):
            return False
    elif require_positive and (
        not _row_names_project(row, prefix, project_name, longest_projects)
        or _contains_gloss_id(row)
    ):
        return False
    return _row_has_required_project_evidence(
        row, project_name, prefix, required_qn_keys
    )


def scope_rows_to_project(
    rows: list[ResultRow],
    project_name: str | None,
    known_projects: Sequence[str] | None = None,
    *,
    require_positive: bool = False,
    entity_columns: Sequence[EntityAttribution] | None = None,
    required_qn_keys: tuple[str, ...] = (),
) -> list[ResultRow]:
    """Filter `rows` to `project_name`, or return unchanged when none is given.

    Inspects every string recursively across values, sequence/set items, and
    dict keys (regardless of column name) so generated queries cannot bypass
    scoping (#1494). When `required_qn_keys` is supplied, every named column
    must positively belong to `project_name`; rows naming no project at all
    (e.g. `RETURN count(n)`) are kept when `required_qn_keys` is empty.
    """
    if not project_name:
        return rows
    # Dot-terminated prefix prevents a project name from matching a longer
    # derived name sharing the same prefix.
    prefix = f"{project_name}{cs.SEPARATOR_DOT}"
    longest_projects = tuple(
        sorted(set(known_projects or ()) | {project_name}, key=len, reverse=True)
    )
    return [
        row
        for row in rows
        if _keep_scoped_row(
            row,
            prefix,
            project_name,
            longest_projects,
            require_positive=require_positive,
            entity_columns=entity_columns,
            required_qn_keys=required_qn_keys,
        )
    ]


@dataclass(frozen=True)
class ProjectEvidence:
    """Result of `requires_project_evidence`: truthy if scopable, else refusal details."""

    refusal: cs.ScopeRefusal | None = None
    subjects: tuple[str, ...] = ()
    required_qn_keys: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.refusal is None


def _extract_scoped_projection(
    executable: str, restrictable: str
) -> tuple[str, str] | None:
    projection_span = _return_clause_span(executable, trim_source=restrictable)
    if projection_span is None:
        return None
    proj_start, proj_end = projection_span
    projection = _ascii_upper(executable[proj_start:proj_end])
    raw_projection = restrictable[proj_start:proj_end]
    if not raw_projection.strip():
        return None
    if distinct_match := _LEADING_DISTINCT_RE.match(_ascii_upper(raw_projection)):
        offset = distinct_match.end()
        projection = projection[offset:]
        raw_projection = raw_projection[offset:]
    return projection, raw_projection


def requires_project_evidence(
    cypher_query: str, project_name: str | None = None
) -> ProjectEvidence:
    """Check whether `cypher_query` yields results a project filter can scope (#2197).

    Returns a truthy `ProjectEvidence` when every returned entity projects its
    `<alias>.qualified_name` or every aggregated entity is restricted to
    `project_name` in the query itself; otherwise names the failing check.
    """
    executable = _without_inert_text(cypher_query)
    # Strip comments only so quoted project literals stay visible to restriction checks.
    restrictable = _without_comments(cypher_query)
    # Default-deny constructs (`UNION`, `CALL`, `UNWIND`, `WITH`) that bypass plain-RETURN analysis.
    if constructs := sorted(
        {match.group(0) for match in _UNANALYSABLE_RE.finditer(executable.upper())}
    ):
        return ProjectEvidence(cs.ScopeRefusal.UNANALYSABLE, tuple(constructs))
    # Locate RETURN on `executable` (strings/comments blanked) while trimming against `restrictable`.
    extracted = _extract_scoped_projection(executable, restrictable)
    if extracted is None:
        return ProjectEvidence(cs.ScopeRefusal.NO_RETURN)
    projection, raw_projection = extracted
    if not _every_term_is_plain(projection, raw_projection):
        return ProjectEvidence(cs.ScopeRefusal.TRANSFORMED_TERM)
    # Enforce bindability and project restriction on aggregates before the
    # qualified-name branch returns early: grouping does not confine an aggregate's matches (#1494).
    if not _every_aggregate_operand_is_bindable(projection):
        return ProjectEvidence(cs.ScopeRefusal.UNBOUND_AGGREGATE)
    aggregated_only = _entities_only_ever_aggregated(projection)
    if (
        aggregate_refusal := _aggregate_restriction_refusal(
            executable, restrictable, projection, project_name, aggregated_only
        )
    ) is not None:
        return aggregate_refusal
    if _PROJECTED_QUALIFIED_NAME_RE.search(projection):
        # Match exact-case aliases against the raw RETURN clause so `a` and `A`
        # each require their own qualified_name; `aggregated_only` is already proven confined.
        if unattributed := _unattributed_entities(
            _raw_return_clause(executable), aggregated_only
        ):
            return ProjectEvidence(
                cs.ScopeRefusal.UNATTRIBUTED_ENTITY,
                tuple(unattributed),
            )
        required_keys = _projected_qualified_name_keys(projection, raw_projection)
        return ProjectEvidence(required_qn_keys=required_keys)
    terms = [term.strip() for term in projection.split(cs.CHAR_COMMA)]
    if not (terms and all(has_aggregate_call(term) for term in terms)):
        return ProjectEvidence(cs.ScopeRefusal.NO_QUALIFIED_NAME)
    counted = set(_AGGREGATED_ENTITY_RE.findall(projection))
    if not counted:
        return ProjectEvidence(cs.ScopeRefusal.UNBOUND_AGGREGATE)
    if unrestricted := _unrestricted_aliases(restrictable, project_name, counted):
        return ProjectEvidence(
            cs.ScopeRefusal.UNRESTRICTED_AGGREGATE,
            _as_written(executable, unrestricted),
        )
    return ProjectEvidence()


def unscopeable_message(evidence: ProjectEvidence, project_name: str) -> str:
    """Format the refusal reason and suggested fix for a scoped caller (#2197)."""
    reason = evidence.refusal or cs.ScopeRefusal.NO_QUALIFIED_NAME
    subjects = cs.QUERY_SCOPE_LIST_SEPARATOR.join(
        f"`{name}`" for name in evidence.subjects
    )
    predicates = " AND ".join(
        f"`{name}.qualified_name STARTS WITH '{project_name}.'`"
        for name in evidence.subjects
    )
    qualified_names = cs.QUERY_SCOPE_LIST_SEPARATOR.join(
        f"`{name}.qualified_name`" for name in evidence.subjects
    )
    return (
        f"This query cannot be scoped to project {project_name!r}: "
        + cs.QUERY_SUMMARY_UNSCOPEABLE_REASONS[reason].format(
            project=project_name,
            subjects=subjects,
            predicates=predicates,
            qualified_names=qualified_names,
        )
    )


def _unrestricted_aliases(
    cypher_query: str, project_name: str | None, aliases: set[str]
) -> list[str]:
    """Return `aliases` not individually proven confined to `project_name`."""
    return sorted(
        alias
        for alias in aliases
        if not _restricts_to_project(cypher_query, project_name, {alias})
    )


def _as_written(cypher_query: str, names: list[str]) -> tuple[str, ...]:
    """Restore original query casing for uppercased identifier `names`."""
    spelled: list[str] = []
    for name in names:
        match = re.search(rf"\b{re.escape(name)}\b", cypher_query, re.IGNORECASE)
        spelled.append(match.group(0) if match else name)
    return tuple(spelled)


def _blank_inert(cypher_query: str, *, keep_strings: bool) -> str:
    # Preserves offsets and newlines; keeps backticks verbatim and blanks quotes
    # wholly when `keep_strings=False` (unlike `cypher_guard.mask_literals_and_comments`).
    def _blank(match: re.Match[str]) -> str:
        text = match.group(0)
        if keep_strings and text[:1] in ("'", '"'):
            return text
        return "".join("\n" if ch == "\n" else " " for ch in text)

    return _INERT_TEXT_RE.sub(_blank, cypher_query)


def _without_comments(cypher_query: str) -> str:
    """Blank comments while keeping quoted literals for project-prefix checks."""
    return _blank_inert(cypher_query, keep_strings=True)


def _without_inert_text(cypher_query: str) -> str:
    """Blank quoted literals and comments while preserving character offsets and newlines."""
    return _blank_inert(cypher_query, keep_strings=False)


def _projection_term_spans(projection: str) -> list[tuple[int, int]]:
    """Comma-separated ``(start, end)`` spans inside a blanked projection."""
    spans: list[tuple[int, int]] = []
    start = 0
    for idx, ch in enumerate(projection):
        if ch == cs.CHAR_COMMA:
            spans.append((start, idx))
            start = idx + 1
    spans.append((start, len(projection)))
    return spans


def _projected_qualified_name_keys(
    projection: str, raw_projection: str
) -> tuple[str, ...]:
    """Result dict column key(s) carrying plain ``<entity>.qualified_name``."""
    keys: list[str] = []
    for start, end in _projection_term_spans(projection):
        term = projection[start:end]
        raw_term = raw_projection[start:end]
        if alias_match := _ALIAS_SPLIT_RE.search(term):
            bare = term[: alias_match.start()].strip()
            col_key = raw_term[alias_match.end() :].strip()
        else:
            bare = term.strip()
            col_key = raw_term.strip()
        if has_aggregate_call(term):
            continue
        if match := _PLAIN_PROPERTY_RE.fullmatch(bare):
            _entity, prop = match.group(0).split(cs.SEPARATOR_DOT, 1)
            if prop == cs.CYPHER_QUALIFIED_NAME_TOKEN and col_key:
                keys.append(col_key)
    return tuple(keys)


def _is_plain_projection_term(term: str, raw_term: str) -> bool:
    if alias_match := _ALIAS_SPLIT_RE.search(term):
        bare = term[: alias_match.start()].strip()
        raw_bare = raw_term[: alias_match.start()].strip()
        alias = term[alias_match.end() :].strip()
        if not _IDENT_RE.fullmatch(alias):
            return False
    else:
        bare = term.strip()
        raw_bare = raw_term.strip()
    if not bare:
        # Blanked to empty only when the raw term was a single quoted literal.
        return bool(_QUOTED_STRING_RE.fullmatch(raw_bare))
    if has_aggregate_call(bare):
        # An aggregate excuses ITSELF, not whatever shares its term.
        return bool(_SOLE_AGGREGATE_RE.fullmatch(bare))
    return bool(
        _PLAIN_PROPERTY_RE.fullmatch(bare)
        or _REL_TYPE_CALL_RE.fullmatch(bare)
        or _NUMERIC_LITERAL_RE.fullmatch(bare)
        or bare in cs.CYPHER_LITERAL_OPERANDS
    )


def _every_term_is_plain(projection: str, raw_projection: str | None = None) -> bool:
    """Whether every returned term is a plain property read, sole aggregate, or literal.

    Rejects map projections (`b { .name }`), subscripts (`b['name']`),
    backtick-escaped properties, comprehensions, bare entity returns, and
    function calls (`left(b.qualified_name, 3)`, `properties(b)`).
    """
    if any(ch in cs.CYPHER_DISALLOWED_PROJECTION_CHARS for ch in projection):
        return False
    source_raw = projection if raw_projection is None else raw_projection
    return all(
        _is_plain_projection_term(projection[start:end], source_raw[start:end])
        for start, end in _projection_term_spans(projection)
    )


def _every_aggregate_operand_is_bindable(projection: str) -> bool:
    """Whether every aggregate targets a bindable alias (rejects `*`, literals, expressions; #1494)."""
    for operand in _AGGREGATE_OPERAND_RE.findall(projection):
        candidate = operand.strip()
        if candidate.startswith(cs.CYPHER_DISTINCT_KEYWORD):
            candidate = candidate[len(cs.CYPHER_DISTINCT_KEYWORD) :].strip()
        if not _BINDABLE_OPERAND_RE.match(candidate):
            return False
        if candidate in cs.CYPHER_LITERAL_OPERANDS:
            return False
    return True


def _raw_return_clause(executable: str) -> str:
    """Case-preserving text of the final RETURN clause, post-RETURN clauses and `;` stripped."""
    span = _return_clause_span(executable)
    if span is None:
        return ""
    start, end = span
    raw = executable[start:end]
    if distinct_match := _LEADING_DISTINCT_RE.match(_ascii_upper(raw)):
        raw = raw[distinct_match.end() :]
    return raw


def _plain_qn_aliases_exact(raw_projection: str) -> set[str]:
    """Case-sensitive aliases projected as `<alias>.qualified_name` outside aggregates."""
    plain: set[str] = set()
    for term in raw_projection.split(cs.CHAR_COMMA):
        if has_aggregate_call(term):
            continue
        for entity, prop in _PROPERTY_READ_RE.findall(term):
            if prop.upper() == cs.CYPHER_QUALIFIED_NAME_TOKEN:
                plain.add(entity)
    return plain


def _has_case_colliding_aliases(aliases: set[str]) -> bool:
    """True when distinct Cypher aliases fold to the same uppercase identifier."""
    return len({alias.upper() for alias in aliases}) != len(aliases)


def _strip_nested_delimiters(
    text: str, open_ch: str, close_ch: str
) -> tuple[str, bool]:
    """Blank balanced `{...}` or `[...]` spans; return `False` if unbalanced."""
    out: list[str] = []
    depth = 0
    for ch in text:
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth < 0:
                return "", False
        elif depth == 0:
            out.append(ch)
    return ("".join(out), depth == 0)


def _aggregate_restriction_refusal(
    executable: str,
    restrictable: str,
    projection: str,
    project_name: str | None,
    aggregated_only: set[str],
) -> ProjectEvidence | None:
    aliases_to_restrict = set(aggregated_only)
    if has_aggregate_call(projection):
        matched_aliases, has_anonymous = _match_node_aliases(executable)
        if has_anonymous or _has_case_colliding_aliases(matched_aliases):
            return ProjectEvidence(cs.ScopeRefusal.UNBOUND_AGGREGATE)
        plain_exact = _plain_qn_aliases_exact(_raw_return_clause(executable))
        aliases_to_restrict |= {
            alias.upper() for alias in matched_aliases - plain_exact
        }
    if unrestricted := _unrestricted_aliases(
        restrictable, project_name, aliases_to_restrict
    ):
        return ProjectEvidence(
            cs.ScopeRefusal.UNRESTRICTED_AGGREGATE,
            _as_written(executable, unrestricted),
        )
    return None


def _extract_paren_groups(cleaned: str) -> tuple[list[str], bool]:
    groups: list[str] = []
    depth = 0
    start = -1
    for idx, ch in enumerate(cleaned):
        if ch == "(":
            if depth == 0:
                start = idx + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return [], False
            if depth == 0:
                groups.append(cleaned[start:idx])
    return (groups, depth == 0)


def _scan_match_node_patterns(clause: str) -> tuple[set[str], bool]:
    """Return `(aliases, has_anonymous_or_unbalanced)` for one MATCH clause."""
    cleaned, ok_braces = _strip_nested_delimiters(clause, "{", "}")
    if not ok_braces:
        return set(), True
    cleaned, ok_brackets = _strip_nested_delimiters(cleaned, "[", "]")
    if not ok_brackets:
        return set(), True
    groups, ok_parens = _extract_paren_groups(cleaned)
    if not ok_parens:
        return set(), True
    aliases: set[str] = set()
    has_anonymous = False
    for inner in groups:
        if match := _NODE_ALIAS_RE.match(inner):
            aliases.add(match.group(1))
        else:
            has_anonymous = True
    return aliases, has_anonymous


def _match_node_aliases_split(
    executable: str,
) -> tuple[set[str], set[str], bool]:
    """Return case-sensitive `(mandatory_aliases, optional_aliases, has_anonymous)`."""
    upper = executable.upper()
    marker = upper.rfind(cs.CYPHER_RETURN_KEYWORD)
    pre_return = executable if marker < 0 else executable[:marker]
    parts = _MATCH_CLAUSE_SPLIT_RE.split(pre_return)
    mandatory: set[str] = set()
    optional: set[str] = set()
    has_anonymous = False
    for idx in range(1, len(parts) - 1, 2):
        keyword = parts[idx].upper()
        if keyword == "WHERE":
            continue
        clause_aliases, clause_anon = _scan_match_node_patterns(parts[idx + 1])
        if keyword.startswith("OPTIONAL"):
            optional.update(clause_aliases)
        else:
            mandatory.update(clause_aliases)
        if clause_anon:
            has_anonymous = True
    return mandatory, optional, has_anonymous


def _match_node_aliases(executable: str) -> tuple[set[str], bool]:
    """Return `(matched_node_aliases, has_anonymous)` across every MATCH clause."""
    mandatory, optional, has_anonymous = _match_node_aliases_split(executable)
    return mandatory | optional, has_anonymous


def _matched_aliases_or_none(executable: str) -> set[str] | None:
    matched, has_anon = _match_node_aliases(executable)
    if has_anon or not matched or _has_case_colliding_aliases(matched):
        return None
    return matched


def has_cypher_pagination(cypher_query: str) -> bool:
    """Whether `cypher_query` uses Cypher `SKIP` or `LIMIT`."""
    return _PAGINATION_RE.search(_without_inert_text(cypher_query)) is not None


def aggregate_is_grouped_by_all_matches(cypher_query: str) -> bool:
    """Whether every matched node in an aggregate query is a plain qn grouping key."""
    executable = _without_inert_text(cypher_query)
    matched = _matched_aliases_or_none(executable)
    if matched is None:
        return False
    return matched.issubset(_plain_qn_aliases_exact(_raw_return_clause(executable)))


def every_matched_entity_restricted(cypher_query: str, project_name: str) -> bool:
    """Whether every matched node pattern is proven restricted to `project_name`."""
    matched = _matched_aliases_or_none(_without_inert_text(cypher_query))
    if matched is None:
        return False
    restrictable = _without_comments(cypher_query)
    return not _unrestricted_aliases(
        restrictable, project_name, {alias.upper() for alias in matched}
    )


_AS_KEYWORDS = frozenset({"as", "AS", "As", "aS"})


def _extract_term_alias(term: str) -> str | None:
    tokens = term.rstrip().split()
    if len(tokens) < 2:
        return None
    if len(tokens) == 2 and not term[0].isspace():
        return None
    keyword, alias = tokens[-2], tokens[-1]
    if keyword not in _AS_KEYWORDS:
        return None
    if not (alias.isascii() and alias.isidentifier()):
        return None
    return alias


def _record_aggregate_columns(term: str, other_cols: dict[str, list[str]]) -> None:
    alias = _extract_term_alias(term)
    col = alias if alias is not None else term.strip()
    for ent in _AGGREGATED_READ_RE.findall(term):
        other_cols.setdefault(ent, []).append(col)


def _return_term_column_name(term: str, raw_term: str) -> str:
    matches = list(_ALIAS_SPLIT_RE.finditer(term))
    col = raw_term[matches[-1].end() :] if matches else raw_term
    return col.strip().strip("`").casefold()


def has_duplicate_return_columns(cypher_query: str) -> bool:
    """Whether two RETURN terms map to the same output column name."""
    extracted = _extract_scoped_projection(
        _without_inert_text(cypher_query),
        _without_comments(cypher_query),
    )
    if extracted is None:
        return False
    projection, raw_projection = extracted
    seen: set[str] = set()
    for start, end in _projection_term_spans(projection):
        col = _return_term_column_name(projection[start:end], raw_projection[start:end])
        if not col:
            continue
        if col in seen:
            return True
        seen.add(col)
    return False


def projected_entity_attribution(
    cypher_query: str,
) -> tuple[EntityAttribution, ...]:
    """Return attribution column metadata for each plain entity in RETURN."""
    executable = _without_inert_text(cypher_query)
    raw_projection = _raw_return_clause(executable)
    if not raw_projection:
        return ()
    mandatory, optional, _ = _match_node_aliases_split(executable)
    optional_only = optional - mandatory
    qn_cols: dict[str, str] = {}
    target_qn_cols: dict[str, str] = {}
    other_cols: dict[str, list[str]] = {}
    for term in raw_projection.split(cs.CHAR_COMMA):
        if has_aggregate_call(term):
            _record_aggregate_columns(term, other_cols)
            continue
        match = _PLAIN_RETURN_TERM_RE.match(term)
        if match is None:
            continue
        entity, prop, alias = match.group(1), match.group(2), match.group(3)
        col = alias or f"{entity}.{prop}"
        prop_upper = prop.upper()
        if prop_upper == cs.CYPHER_QUALIFIED_NAME_TOKEN:
            qn_cols[entity] = col
        elif prop_upper == _TARGET_QN_TOKEN:
            target_qn_cols[entity] = col
        else:
            other_cols.setdefault(entity, []).append(col)
    return tuple(
        EntityAttribution(
            qn_column=col,
            target_qn_column=target_qn_cols.get(ent),
            other_columns=tuple(other_cols.get(ent, ())),
            optional=ent in optional_only,
        )
        for ent, col in qn_cols.items()
    )


def _entities_only_ever_aggregated(projection: str) -> set[str]:
    """Entities measured by an aggregate without a plain `<entity>.qualified_name` column (#1494)."""
    plain: set[str] = set()
    aggregated: set[str] = set()
    for term in projection.split(cs.CHAR_COMMA):
        if has_aggregate_call(term):
            aggregated.update(_AGGREGATED_READ_RE.findall(term))
            continue
        for entity, prop in _PROPERTY_READ_RE.findall(term):
            # Only a plain `qualified_name` column lets the row filter judge groups.
            if prop == cs.CYPHER_QUALIFIED_NAME_TOKEN:
                plain.add(entity)
    return aggregated - plain


def _unattributed_entities(
    projection: str,
    restricted: set[str] | None = None,
) -> list[str]:
    """Entities exposed in `projection` without projecting their own `qualified_name`.

    Aliases in `restricted` (already proven confined to the project) are exempt
    only when they read no properties and appear solely in magnitude aggregates
    (`count`/`sum`/`avg`/`min`/`max`, never `collect`, which returns nodes; #1843).
    """
    reads: dict[str, set[str]] = {}
    for entity, prop in _PROPERTY_READ_RE.findall(projection):
        reads.setdefault(entity, set()).add(prop.upper())
    for entity in _AGGREGATED_ENTITY_RE.findall(projection):
        reads.setdefault(entity, set())
    for entity in _LABELS_ENTITY_RE.findall(projection):
        reads.setdefault(entity, set())
    measured = set(_MAGNITUDE_AGGREGATED_ENTITY_RE.findall(projection))
    restricted_upper = {alias.upper() for alias in restricted or ()}
    vouched = {
        entity
        for entity in reads
        if entity.upper() in restricted_upper
        and not reads[entity]
        and entity in measured
    }
    return sorted(
        entity
        for entity, props in reads.items()
        if entity not in vouched and cs.CYPHER_QUALIFIED_NAME_TOKEN not in props
    )


def _where_is_a_plain_conjunction(body: str) -> bool:
    """Whitelist: `body`'s WHERE must consist solely of ANDed plain comparisons or label checks."""
    marker = body.find(cs.CYPHER_WHERE_KEYWORD)
    if marker < 0:
        return False
    clause = body[marker + len(cs.CYPHER_WHERE_KEYWORD) :]
    conjuncts = _CONJUNCTION_SEPARATOR_RE.split(clause)
    return all(
        _CONJUNCT_RE.match(conjunct) or _LABEL_CONJUNCT_RE.match(conjunct)
        for conjunct in conjuncts
    )


def _restricts_to_project(
    cypher_query: str, project_name: str | None, counted: set[str] | None = None
) -> bool:
    """Whether `cypher_query` confines every alias in `counted` to `project_name` via literals."""
    upper = cypher_query.upper()
    marker = upper.rfind(cs.CYPHER_RETURN_KEYWORD)
    body = upper if marker < 0 else upper[:marker]
    if (
        not any(op in body for op in cs.CYPHER_PREFIX_PREDICATES)
        or _PROJECTED_QUALIFIED_NAME_RE.search(body) is None
    ):
        return False
    if not project_name:
        return False
    # Whitelist AND-only comparisons so OR/NOT/CASE cannot make the filter vacuous (#1494).
    if not _where_is_a_plain_conjunction(body):
        return False
    # Require literal project names (parameter values cannot be verified statically).
    literals = _PROJECT_LITERAL_RE.findall(body)
    if not literals:
        return False
    if not all(
        literal.rstrip(cs.SEPARATOR_DOT) == project_name.upper() for literal in literals
    ):
        return False
    return all(
        _alias_is_restricted(body, alias, project_name.upper())
        for alias in counted or ()
    )


def _alias_is_restricted(body: str, alias: str, project_upper: str) -> bool:
    """Whether `body` binds `<alias>.qualified_name` to `project_upper` without regex (`=~`)."""
    # Exclude `=~`: a pattern like `"alpha__aaaa1111|.*"` starts with the project yet matches all (#1494).
    operators = "|".join(
        re.escape(op.strip())
        for op in cs.CYPHER_PREFIX_PREDICATES
        if op.strip() != "=~"
    )
    pattern = re.compile(
        rf"\b{re.escape(alias)}\.{cs.CYPHER_QUALIFIED_NAME_TOKEN}\s*"
        rf"(?:{operators})\s*['\"]{re.escape(project_upper)}"
    )
    return pattern.search(body) is not None


def _return_clause_span(
    cypher_query: str, *, trim_source: str | None = None
) -> tuple[int, int] | None:
    """The ``(start, end)`` slice of the RETURN projection, stripped of whitespace and `;`."""
    # ASCII-only uppercasing keeps offsets 1-to-1 with `cypher_query` and
    # `trim_source` even when non-ASCII characters like `ß` appear before RETURN.
    upper = _ascii_upper(cypher_query)
    marker = upper.rfind(cs.CYPHER_RETURN_KEYWORD)
    if marker < 0:
        return None
    start = marker + len(cs.CYPHER_RETURN_KEYWORD)
    end = len(upper)
    if cut := _POST_RETURN_RE.search(upper[start:end]):
        end = start + cut.start()
    trim_text = upper if trim_source is None else trim_source
    while start < end and trim_text[start].isspace():
        start += 1
    while end > start and (trim_text[end - 1].isspace() or trim_text[end - 1] == ";"):
        end -= 1
    return start, end


def _return_clause(cypher_query: str) -> str:
    """The uppercased RETURN projection, without trailing ORDER BY / LIMIT."""
    span = _return_clause_span(cypher_query)
    if span is None:
        return ""
    start, end = span
    return cypher_query[start:end].upper()


def _looks_like_a_qualified_name(value: str) -> bool:
    """Whether `value`'s leading segment has `<base>__<8 hex>` shape (excludes `__init__`)."""
    head = value.split(cs.SEPARATOR_DOT, 1)[0]
    return _PROJECT_NAME_RE.fullmatch(head) is not None


def _foreign_known_project(
    value: str, project_name: str, longest_projects: tuple[str, ...]
) -> bool:
    for name in longest_projects:
        if value.startswith(f"{name}{cs.SEPARATOR_DOT}") or (
            cs.SEPARATOR_DOT in name and value == name
        ):
            return name != project_name
    return False


def _any_nested_string(value: object, predicate: Callable[[str], bool]) -> bool:
    if isinstance(value, str):
        return predicate(value)
    if isinstance(value, dict):
        return any(
            _any_nested_string(item, predicate)
            for pair in value.items()
            for item in pair
        )
    if isinstance(value, list | tuple | set | frozenset):
        return any(_any_nested_string(item, predicate) for item in value)
    return False


def _value_names_project(
    value: object,
    prefix: str,
    project_name: str,
    longest_projects: tuple[str, ...],
) -> bool:
    def _matches(text: str) -> bool:
        return text.startswith(prefix) and not (
            longest_projects
            and _foreign_known_project(text, project_name, longest_projects)
        )

    return _any_nested_string(value, _matches)


def _lookup_row_column(row: ResultRow, column: str) -> tuple[bool, object]:
    if column in row:
        return True, row[column]
    target = column.casefold()
    for key, value in row.items():
        if key.casefold() == target:
            return True, value
    return False, None


def _contains_gloss_id(value: object) -> bool:
    return _any_nested_string(value, lambda text: text.startswith(cs.GLOSS_ID_PREFIX))


def _is_empty_optional_value(value: object) -> bool:
    if value is None or value == []:
        return True
    return type(value) is int and value == 0


def _optional_entity_is_empty(row: ResultRow, entity: EntityAttribution) -> bool:
    if not entity.optional:
        return False
    extra = (
        (*entity.other_columns, entity.target_qn_column)
        if entity.target_qn_column is not None
        else entity.other_columns
    )
    for col in extra:
        found, val = _lookup_row_column(row, col)
        if found and not _is_empty_optional_value(val):
            return False
    return True


def _entity_attribution_status(
    row: ResultRow,
    entity: EntityAttribution,
    prefix: str,
    project_name: str,
    longest_projects: tuple[str, ...],
) -> int:
    """1 = owned by project, 0 = unmatched optional null, -1 = unattributed."""
    found, qn_val = _lookup_row_column(row, entity.qn_column)
    if not found:
        return -1
    if qn_val is None:
        return 0 if _optional_entity_is_empty(row, entity) else -1
    if _value_names_project(qn_val, prefix, project_name, longest_projects):
        return 1
    if (
        isinstance(qn_val, str)
        and qn_val.startswith(cs.GLOSS_ID_PREFIX)
        and entity.target_qn_column is not None
    ):
        t_found, t_val = _lookup_row_column(row, entity.target_qn_column)
        return (
            1
            if t_found
            and _value_names_project(t_val, prefix, project_name, longest_projects)
            else -1
        )
    return -1


def _row_attributes_entities(
    row: ResultRow,
    entity_columns: Sequence[EntityAttribution],
    prefix: str,
    project_name: str,
    longest_projects: tuple[str, ...],
    *,
    require_positive: bool,
) -> bool:
    any_attributed = False
    for entity in entity_columns:
        status = _entity_attribution_status(
            row, entity, prefix, project_name, longest_projects
        )
        if status < 0:
            return False
        if status > 0:
            any_attributed = True
    return any_attributed or not require_positive


def _row_names_project(
    row: ResultRow,
    prefix: str,
    project_name: str,
    longest_projects: tuple[str, ...],
) -> bool:
    return any(
        _value_names_project(value, prefix, project_name, longest_projects)
        for value in row.values()
    )


def _row_is_outside(
    row: ResultRow,
    prefix: str,
    project_name: str = "",
    longest_projects: tuple[str, ...] = (),
) -> bool:
    """Whether any value in `row` names a project outside `prefix` (rows naming none are kept)."""
    return any(
        _names_another_project(value, prefix, project_name, longest_projects)
        for value in row.values()
    )


def _names_another_project(
    value: object,
    prefix: str,
    project_name: str = "",
    longest_projects: tuple[str, ...] = (),
) -> bool:
    """Whether `value` recursively carries a foreign qualified name (fails closed on unknown objects)."""
    if isinstance(value, str):
        if longest_projects and _foreign_known_project(
            value, project_name, longest_projects
        ):
            return True
        return _looks_like_a_qualified_name(value) and not value.startswith(prefix)
    if isinstance(value, dict):
        # Inspect keys as well as values for qualified-name-keyed map projections.
        return any(
            _names_another_project(item, prefix, project_name, longest_projects)
            for pair in value.items()
            for item in pair
        )
    if isinstance(value, list | tuple | set | frozenset):
        return any(
            _names_another_project(item, prefix, project_name, longest_projects)
            for item in value
        )
    if value is None or isinstance(value, bool | int | float):
        return False
    # Fail closed on unreadable driver objects (Node, Relationship, Path; #1494).
    return True


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _plain_cell(value: str) -> Text:
    """Render graph text verbatim without Rich markup interpretation or control escapes (#2260)."""
    return Text(_CONTROL_CHARS.sub(lambda m: f"\\x{ord(m.group()):02x}", value))


def _row_cells(row: ResultRow, encoding: str) -> list[Text]:
    cells: list[Text] = []
    for value in row.values():
        if value is None:
            cells.append(Text())
        elif isinstance(value, bool):
            cells.append(Text(status_mark(value, encoding)))
        else:
            cells.append(_plain_cell(str(value)))
    return cells


def _print_results_table(results: list[ResultRow], console: Console) -> None:
    table = Table(
        show_header=True,
        header_style="bold magenta",
    )
    for header in results[0].keys():
        table.add_column(_plain_cell(str(header)))
    for row in results:
        table.add_row(*_row_cells(row, console.encoding))
    console.print(
        Panel(
            table,
            title=QUERY_RESULTS_PANEL_TITLE,
            expand=False,
        )
    )


def _query_summary(
    results: list[ResultRow],
    total_count: int,
    tokens_used: int,
    *,
    was_truncated: bool,
) -> str:
    if was_truncated or total_count > len(results):
        return f"Results truncated: showing {len(results)} of {total_count} items (~{tokens_used} tokens, limit {settings.QUERY_RESULT_MAX_TOKENS}). Refine your query for more specific results."
    return QUERY_SUMMARY_SUCCESS.format(count=len(results))


def _error_result(query: str, message: str) -> QueryGraphData:
    # Populate both `error` and `summary` so MCP callers distinguish refusals from empty results.
    return QueryGraphData(query_used=query, results=[], summary=message, error=message)


def _scope_refusal(
    cypher_query: str, project_name: str | None
) -> QueryGraphData | None:
    # Check before execution so unscopable queries never read across projects.
    if project_name is None:
        return None
    if has_duplicate_return_columns(cypher_query):
        return _error_result(cypher_query, cs.MCP_RUN_CYPHER_DUPLICATE_COLUMN)
    if evidence := requires_project_evidence(cypher_query, project_name):
        return None
    return _error_result(cypher_query, unscopeable_message(evidence, project_name))


async def _fetch(ingestor: ReadOnlyQueryProtocol, cypher_query: str) -> list[ResultRow]:
    return await asyncio.wait_for(
        asyncio.to_thread(ingestor.fetch_read_only, cypher_query),
        timeout=settings.QUERY_TIMEOUT_S,
    )


@dataclass
class _QueryAttempt:
    """The query currently being tried, for the caller's error reports."""

    query: str = QUERY_NOT_AVAILABLE


async def _run_query(
    ingestor: ReadOnlyQueryProtocol,
    cypher_gen: CypherQueryGenerator,
    question: str,
    project_name: str | None,
    attempt: _QueryAttempt,
) -> list[ResultRow] | QueryGraphData:
    attempt.query = await cypher_gen.generate(question)
    if refusal := _scope_refusal(attempt.query, project_name):
        return refusal
    try:
        return await _fetch(ingestor, attempt.query)
    except Exception as e:
        # Retry once with the engine's rejection message; let transport/timeout errors propagate (#2361).
        if not is_query_rejection(e):
            raise
        rejection = str(e)
    logger.warning(
        f"[Tool:QueryGraph] The database rejected the query ({rejection}); asking for a corrected one"
    )
    attempt.query = await cypher_gen.repair(question, attempt.query, rejection)
    if refusal := _scope_refusal(attempt.query, project_name):
        return refusal
    return await _fetch(ingestor, attempt.query)


def _scope_query_results(
    outcome: list[ResultRow], cypher_query: str, project_name: str | None
) -> list[ResultRow]:
    if project_name is None:
        return outcome
    required_qn_keys = requires_project_evidence(
        cypher_query, project_name
    ).required_qn_keys
    return scope_rows_to_project(
        outcome, project_name, required_qn_keys=required_qn_keys
    )


def create_query_tool(
    ingestor: ReadOnlyQueryProtocol,
    cypher_gen: CypherQueryGenerator,
    console: Console | None = None,
    project_name: str | None = None,
) -> Tool:
    if console is None:
        console = terminal_aware_console(stderr=True)

    async def query_codebase_knowledge_graph(
        natural_language_query: str,
    ) -> QueryGraphData:
        logger.info(f"[Tool:QueryGraph] Received NL query: '{natural_language_query}'")
        attempt = _QueryAttempt()
        try:
            outcome = await _run_query(
                ingestor, cypher_gen, natural_language_query, project_name, attempt
            )
            if isinstance(outcome, QueryGraphData):
                return outcome
            cypher_query = attempt.query

            # Scope before row-capping and token truncation so foreign rows never consume budget.
            results = _scope_query_results(outcome, cypher_query, project_name)

            total_count = len(results)
            if total_count > settings.QUERY_RESULT_ROW_CAP:
                results = results[: settings.QUERY_RESULT_ROW_CAP]

            results, tokens_used, was_truncated = truncate_results_by_tokens(
                results,
                max_tokens=settings.QUERY_RESULT_MAX_TOKENS,
                original_total=total_count,
            )

            if results:
                _print_results_table(results, console)

            summary = _query_summary(
                results, total_count, tokens_used, was_truncated=was_truncated
            )
            return QueryGraphData(
                query_used=cypher_query, results=results, summary=summary
            )
        except ex.CypherModelUnavailableError as e:
            return _error_result(QUERY_NOT_AVAILABLE, str(e))
        except ex.LLMGenerationError as e:
            return QueryGraphData(
                query_used=QUERY_NOT_AVAILABLE,
                results=[],
                summary=f"I couldn't translate your request into a database query. Error: {e}",
            )
        except TimeoutError:
            logger.warning(
                f"[Tool:QueryGraph] Query exceeded {settings.QUERY_TIMEOUT_S:.1f}s and was cancelled: {attempt.query}"
            )
            return QueryGraphData(
                query_used=attempt.query,
                results=[],
                summary=f"Query exceeded the {settings.QUERY_TIMEOUT_S:.1f}s timeout and was cancelled. Avoid unbounded traversals; add depth bounds or use a graph-algorithm procedure.",
            )
        except Exception as e:
            logger.exception(f"[Tool:QueryGraph] Error during query execution: {e}")
            return QueryGraphData(
                query_used=attempt.query,
                results=[],
                summary=f"There was an error querying the database: {e}",
            )

    return Tool(
        function=query_codebase_knowledge_graph,
        name=td.AgenticToolName.QUERY_GRAPH,
        description=td.CODEBASE_QUERY,
    )
