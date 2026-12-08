from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass

from loguru import logger
from pydantic_ai import Tool
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .. import constants as cs
from .. import exceptions as ex
from .. import logs as ls
from ..config import settings
from ..console_marks import status_mark
from ..constants import (
    QUERY_CELL_CONTROL_CHARS,
    QUERY_CELL_CONTROL_ESCAPE,
    QUERY_NOT_AVAILABLE,
    QUERY_RESULTS_PANEL_TITLE,
    QUERY_SUMMARY_DB_ERROR,
    QUERY_SUMMARY_SUCCESS,
    QUERY_SUMMARY_TIMEOUT,
    QUERY_SUMMARY_TRANSLATION_FAILED,
    QUERY_SUMMARY_TRUNCATED,
)
from ..schemas import QueryGraphData
from ..services import ReadOnlyQueryProtocol
from ..services.graph_service import is_query_rejection
from ..services.llm import CypherQueryGenerator
from ..types_defs import ResultRow
from ..utils.terminal_console import terminal_aware_console
from ..utils.token_utils import truncate_results_by_tokens
from . import tool_descriptions as td

# A PROJECTED PROPERTY: `n.qualified_name`, with nothing appended. The
# trailing boundary is what rejects `AS qualified_name_of_thing`, and the
# required `<identifier>.` prefix is what rejects a bare string literal.
_PROJECTED_QUALIFIED_NAME_RE = re.compile(
    rf"[A-Z_][A-Z0-9_]*\.{cs.CYPHER_QUALIFIED_NAME_TOKEN}(?![A-Z0-9_])"
)

# A Cypher property read, `<entity>.<property>`. Grouping a projection by
# the entity half says which entities a row exposes, so an entity that
# contributes properties without its qualified name can be spotted.
_PROPERTY_READ_RE = re.compile(r"\b([A-Z_][A-Z0-9_]*)\.([A-Z_][A-Z0-9_]*)")

# A bare entity inside an aggregate, `count(b)`. Such an entity is
# MEASURED without any property being read, so it needs attributing too.
# `count(b.name)` is caught by the property-read pattern instead.
_AGGREGATED_ENTITY_RE = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX|COLLECT)\s*\(\s*(?:DISTINCT\s+)?([A-Z_][A-Z0-9_]*)\s*\)"
)

# Any entity MEASURED by an aggregate, in either spelling: `count(b)` and
# `count(b.qualified_name)` both report on `b`. The property suffix is an
# optional tail on one pattern rather than a second alternative, so the two
# forms cannot drift apart and the captured group is the entity either way.
_AGGREGATED_READ_RE = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX|COLLECT)\s*\(\s*(?:DISTINCT\s+)?"
    r"([A-Z_][A-Z0-9_]*)(?:\.[A-Z_][A-Z0-9_]*)?\s*\)"
)

# An entity aggregated into a MAGNITUDE -- a number that names nobody.
# `COLLECT` is deliberately absent: it returns the matched entities
# themselves, so the restriction that bounds a count does not make a
# collect safe to exempt (issue #1843).
_MAGNITUDE_AGGREGATED_ENTITY_RE = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(\s*(?:DISTINCT\s+)?([A-Z_][A-Z0-9_]*)\s*\)"
)

# Every aggregate and whatever it is applied to, so the operand can be
# judged rather than pattern-matched against known-bad spellings. Listing the
# constant forms was the wrong shape: it caught `*` and digits and missed a
# QUOTED string, which binds no alias just as thoroughly (issue #1494).
# `DISTINCT` is stripped from the captured text rather than matched here.
# Writing it as `\(\s*(?:DISTINCT\s+)?([^)]*)\)` put `\s*` beside `[^)]*`,
# and both consume whitespace -- overlapping quantifiers whose failure path
# backtracks super-linearly (python:S8786). The capture already contains any
# DISTINCT, so removing the prefix removes the ambiguity rather than tuning
# around it. The sibling patterns do not share the defect: their captures are
# `[A-Z_][A-Z0-9_]*`, which cannot match whitespace, so nothing overlaps.
_AGGREGATE_OPERAND_RE = re.compile(r"\b(?:COUNT|SUM|AVG|MIN|MAX|COLLECT)\s*\(([^)]*)\)")

# Plain projection term patterns: every comma-separated term in a scoped
# RETURN clause must match one of these or a sole aggregate call.
_IDENT_RE = re.compile(cs.CYPHER_IDENT_PATTERN)
_PLAIN_PROPERTY_RE = re.compile(cs.CYPHER_PLAIN_PROPERTY_PATTERN)
_REL_TYPE_CALL_RE = re.compile(cs.CYPHER_REL_TYPE_CALL_PATTERN)
_NUMERIC_LITERAL_RE = re.compile(cs.CYPHER_NUMERIC_LITERAL_PATTERN)
_QUOTED_STRING_RE = re.compile(cs.CYPHER_QUOTED_STRING_PATTERN)
# 1-to-1 ASCII uppercasing table: guaranteed to preserve exact string length
# for every Unicode character (unlike `str.upper()`, where `'ß'.upper() == 'SS'`
# shifts character offsets across the query).
_ASCII_UPPER_TABLE = str.maketrans(
    "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


def _ascii_upper(text: str) -> str:
    return text.translate(_ASCII_UPPER_TABLE)


# Node bindings in MATCH patterns: `(alias:Label1|Label2 ...)` so entities
# bound exclusively to labels that never carry `qualified_name` (`File`,
# `Folder`, `Project`, etc.) can be refused up front.
_NODE_LABELS_RE = re.compile(
    r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*(:[A-Za-z_][A-Za-z0-9_]*(?:[:|][A-Za-z_][A-Za-z0-9_]*)*)"
)
_LEADING_DISTINCT_RE = re.compile(rf"^{cs.CYPHER_DISTINCT_KEYWORD}\s+")
# Match a single whitespace character before `AS` so leading blanked string
# literals in `projection` are not consumed into the `AS` separator span.
_ALIAS_SPLIT_RE = re.compile(rf"\s{re.escape(cs.CYPHER_ALIAS_KEYWORD.strip())}\s+")

# A term that is NOTHING BUT one aggregate call, alias already stripped. Used
# to reject an aggregate sharing its term with anything else.
_SOLE_AGGREGATE_RE = re.compile(r"\s*(?:COUNT|SUM|AVG|MIN|MAX|COLLECT)\s*\([^)]*\)\s*")

# What an operand must BE for its contributors to be checkable: an alias this
# analysis can bind, optionally with one property. Cypher's boolean and null
# literals uppercase into that same shape, so they are excluded by name --
# sound because the language defines exactly three of them.
_BINDABLE_OPERAND_RE = re.compile(r"^[A-Z_][A-Z0-9_]*(?:\.[A-Z_][A-Z0-9_]*)?$")

# The trailing clauses that end a projection, matched on ANY whitespace.
# Built from the same constants rather than spelled again, so the two cannot
# drift. Matching them as literal single-spaced strings meant a NEWLINE
# before `ORDER BY` defeated the cut and left the sort key inside the parsed
# projection, where its `n.qualified_name` read as projected evidence for a
# query returning only `n.name` (issue #1494).
_POST_RETURN_RE = re.compile(
    "|".join(
        r"\s+".join(re.escape(word) for word in keyword.split())
        for keyword in cs.CYPHER_POST_RETURN_KEYWORDS
    ).join((r"\s(?:", r")")),
)

# One allowed conjunct, and the AND that joins them. Word-boundary split so
# tabs and newlines separate as Cypher treats them, and so an identifier
# containing "and" is not mistaken for the operator.
_CONJUNCT_RE = re.compile(cs.CYPHER_CONJUNCT_PATTERN)
_LABEL_CONJUNCT_RE = re.compile(cs.CYPHER_LABEL_CONJUNCT_PATTERN)
_CONJUNCTION_SEPARATOR_RE = re.compile(cs.CYPHER_CONJUNCTION_SEPARATOR)

# Constructs a scoped query may not use, matched as whole words.
_UNANALYSABLE_RE = re.compile(cs.CYPHER_UNANALYSABLE_PATTERN)

# Text that returns nothing: quoted strings (a constant, not a read) and
# comments (not executed). Blanked before textual analysis so neither is
# mistaken for a property read.
_INERT_TEXT_RE = re.compile(
    r"'(?:[^'\\]|\\.)*'"
    r'|"(?:[^"\\]|\\.)*"'
    r"|//[^\n]*"
    r"|/\*.*?\*/",
    re.DOTALL,
)

# A project name appearing as a LITERAL in the query text, uppercased by the
# caller. Used to check that an aggregate's restriction names the requested
# project rather than some other one.
_PROJECT_LITERAL_RE = re.compile(
    rf"[A-Z0-9_-]+{cs.PROJECT_NAME_DIGEST_MARKER}[0-9A-F]{{{cs.PROJECT_NAME_DIGEST_LEN}}}\.?"
)

# `derive_project_name` builds "<base>__<8 hex digits>". Requiring the whole
# shape, not just the "__" marker, is what stops `__init__` being read as a
# project-qualified name.
_PROJECT_NAME_RE = re.compile(
    rf".+{cs.PROJECT_NAME_DIGEST_MARKER}[0-9a-f]{{{cs.PROJECT_NAME_DIGEST_LEN}}}"
)

_NODE_ALIAS_RE = re.compile(r"^\s*([A-Za-z_]\w*)\b", re.ASCII)
_MATCH_CLAUSE_SPLIT_RE = re.compile(
    r"\b(OPTIONAL\s+MATCH|MATCH|WHERE)\b", re.IGNORECASE
)
_AGGREGATE_CALL_RE = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX|COLLECT)\s*\(", re.IGNORECASE
)
_AGGREGATED_READ_CI_RE = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX|COLLECT)\s*\(\s*(?:DISTINCT\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)(?:\.[A-Za-z_][A-Za-z0-9_]*)?\s*\)",
    re.IGNORECASE,
)
_AGGREGATED_ENTITY_CI_RE = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX|COLLECT)\s*\(\s*(?:DISTINCT\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\)",
    re.IGNORECASE,
)
_MAGNITUDE_AGGREGATED_ENTITY_CI_RE = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(\s*(?:DISTINCT\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\)",
    re.IGNORECASE,
)


def has_aggregate_call(text: str) -> bool:
    """Whether `text` contains a Cypher aggregate call, allowing whitespace before `(`."""
    return _AGGREGATE_CALL_RE.search(text) is not None


_PROPERTY_READ_CI_RE = re.compile(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b", re.ASCII)
_PAGINATION_RE = re.compile(r"\b(?:SKIP|LIMIT)\b", re.IGNORECASE)
_POST_RETURN_CI_RE = re.compile(_POST_RETURN_RE.pattern, re.IGNORECASE)
_PLAIN_RETURN_TERM_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s+[Aa][Ss]\s+([A-Za-z_][A-Za-z0-9_]*))?\s*$"
)
_TARGET_QN_TOKEN = "TARGET_QN"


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


def scope_rows_to_project(
    rows: list[ResultRow],
    project_name: str | None,
    known_projects: Sequence[str] | None = None,
    *,
    require_positive: bool = False,
    entity_columns: Sequence[EntityAttribution] | None = None,
    required_qn_keys: tuple[str, ...] = (),
) -> list[ResultRow]:
    """`rows` restricted to one project, or unchanged when none is given.

    Enforced HERE rather than in the generated Cypher, because the model
    writes that query and may omit the filter -- which is precisely what
    made the reported cross-project bleed intermittent (issue #1494). A
    code-level filter is always-or-never.

    Every string in the row is inspected -- values, list and tuple and set
    members, and dict KEYS as well as dict values, at any depth. Not a
    fixed list of column names: the repo's own queries return
    `from_qn`/`to_qn`, and a generated query may label a column anything,
    so keying on known names failed open for exactly the shapes that leak.

    Enumerated rather than asserted. An earlier version of this sentence
    said "every string VALUE", written while describing the recursion, and
    dict keys were genuinely unreachable by it.

    When `required_qn_keys` is supplied (from `requires_project_evidence`),
    every named `qualified_name` column must ALSO positively belong to
    `project_name` (non-null string matching `project_name` or starting with
    `f"{project_name}."`), closing leaks from `File`/`Folder`/`Project` nodes
    whose `qualified_name` is `None` and from custom non-derived project names.

    A row naming no project at all is kept when `required_qn_keys` is empty:
    `RETURN count(n)` identifies nobody, and discarding it would turn scoping
    into silent data loss.
    """
    if not project_name:
        return rows
    # The separator makes this a COMPONENT-boundary match, so one project
    # cannot swallow another whose name extends it. Reachable: a directory
    # named after an existing project's derived name derives again, giving
    # `alpha__11912daa` and `alpha__11912daa_extra__f71503af` -- a genuine
    # strict prefix, both in the generator's own shape.
    prefix = f"{project_name}{cs.SEPARATOR_DOT}"
    longest_projects = tuple(
        sorted(set(known_projects or ()) | {project_name}, key=len, reverse=True)
    )
    kept: list[ResultRow] = []
    for row in rows:
        if _row_is_outside(row, prefix, project_name, longest_projects):
            continue
        if entity_columns:
            if not _row_attributes_entities(
                row,
                entity_columns,
                prefix,
                project_name,
                longest_projects,
                require_positive=require_positive,
            ):
                continue
        elif require_positive and (
            not _row_names_project(row, prefix, project_name, longest_projects)
            or _contains_gloss_id(row)
        ):
            continue
        if not _row_has_required_project_evidence(
            row, project_name, prefix, required_qn_keys
        ):
            continue
        kept.append(row)
    return kept


@dataclass(frozen=True)
class ProjectEvidence:
    """What `requires_project_evidence` found: truthy when the query can be
    scoped, otherwise the check that refused it and the variables or
    constructs it refused."""

    refusal: cs.ScopeRefusal | None = None
    subjects: tuple[str, ...] = ()
    required_qn_keys: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.refusal is None


def _extract_scoped_projection(
    executable: str, restrictable: str
) -> tuple[int, str, str] | None:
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
    return proj_start, projection, raw_projection


def requires_project_evidence(
    cypher_query: str, project_name: str | None = None
) -> ProjectEvidence:
    """Whether `cypher_query` returns something a project filter can judge.

    The result is truthy when it does. When it does not, it names the check
    that refused the query and the variables or constructs concerned, so the
    refusal can say what would satisfy it (issue #2197).

    `scope_rows_to_project` decides per row, from the values it is given. A
    query like `RETURN n.name, n.path` hands it rows with no project
    evidence at all, so it cannot tell one project's rows from another's --
    and it keeps them, since it cannot prove them foreign either.

    That gap is closed here rather than there: a SCOPED request whose query
    projects no qualified name is refused, so the caller learns the scope
    could not be honoured instead of silently receiving every project.

    Evidence means a projected PROPERTY (`n.qualified_name`), not the token
    appearing somewhere: an alias like `AS qualified_name_of_thing` returns
    no qualified name at all.

    An aggregate counts only when the query ITSELF restricts by qualified
    name. `RETURN count(n)` exposes no names but does expose a MAGNITUDE
    spanning every indexed project, so a scoped caller would learn the size
    of projects they never asked about. Restricting the match keeps
    counting usable without that leak.
    """
    executable = _without_inert_text(cypher_query)
    # The restriction check needs comments gone but quoted strings kept: a
    # predicate inside a comment restricts nothing, while the project literal
    # it looks for lives inside quotes (issue #1494).
    restrictable = _without_comments(cypher_query)
    # DEFAULT-DENY ON STRUCTURE. Four review rounds found four ways to
    # satisfy a textual evidence check while returning unattributable data,
    # and two more used UNION so only the final branch was inspected.
    # Enumerating bypasses is endless -- every construct not yet considered
    # is a candidate -- so a scoped query must have the shape the prompt
    # already mandates ("MATCH, WHERE, RETURN, LIMIT" with plain aliased
    # property reads) and anything else is refused rather than analysed.
    if constructs := sorted(
        {match.group(0) for match in _UNANALYSABLE_RE.finditer(executable.upper())}
    ):
        return ProjectEvidence(cs.ScopeRefusal.UNANALYSABLE, tuple(constructs))
    # Locate the RETURN projection on `executable` (both comments and quoted
    # literals blanked, same offsets) so strings like `'return value'` or
    # `'a LIMIT clause'` are never misread as clause boundaries, while trimming
    # outer whitespace against `restrictable` so leading/trailing string
    # literals are preserved.
    extracted = _extract_scoped_projection(executable, restrictable)
    if extracted is None:
        return ProjectEvidence(cs.ScopeRefusal.NO_RETURN)
    proj_start, projection, raw_projection = extracted
    # A projection term must be a bare property read, a sole aggregate, or a
    # plain constant literal. Map projections (`b { .name }`), subscripts
    # (`b['name']`), backtick properties, bare entities, and function calls
    # cannot be attributed by the row filter.
    if not _every_term_is_plain(projection, raw_projection):
        return ProjectEvidence(cs.ScopeRefusal.TRANSFORMED_TERM)
    # EVERY AGGREGATED ENTITY MUST BE RESTRICTED, checked BEFORE the
    # attributability branch below, which returns early and would make this
    # unreachable for exactly the queries that need it.
    #
    # Attributability and restriction answer different questions, and only the
    # second is the right one for an aggregate. Attributability asks "does this
    # row say who it is about"; restriction asks "is this entity confined to my
    # project". For a projection of NAMES those coincide. An aggregate returns
    # no names, so `count(b.qualified_name)` satisfies attributability
    # trivially -- `b` does project its own qualified name -- while the
    # MAGNITUDE still counts every `b` in every indexed project. `collect` is
    # worse again: it returns the other projects' names themselves.
    # A WILDCARD aggregate binds no alias, so its contributors cannot be
    # enumerated and none of them can be shown restricted. Grouping does not
    # rescue it: `MATCH (a)-[:CALLS]->(b) WHERE a…alpha RETURN
    # a.qualified_name, count(*)` returns an ALPHA-labelled row whose total
    # counts beta callees, so the label passes the row filter and carries a
    # foreign magnitude past it. Refused wherever it appears in a scoped
    # projection, not only in an all-aggregate one (issue #1494).
    if not _every_aggregate_operand_is_bindable(projection):
        return ProjectEvidence(cs.ScopeRefusal.UNBOUND_AGGREGATE)
    aggregated_only = _entities_only_ever_aggregated(projection)
    if (
        aggregate_refusal := _aggregate_restriction_refusal(
            executable, restrictable, projection, project_name, aggregated_only
        )
    ) is not None:
        return aggregate_refusal
    # A PROJECTED PROPERTY (`x.qualified_name`), not the bare token: an
    # ALIAS containing it -- `RETURN n.name AS qualified_name_of_thing` --
    # returns no qualified name at all, yet satisfied a substring match.
    #
    # And EVERY entity whose properties are returned must carry its own,
    # not just one of them: `RETURN a.qualified_name, b.name, b.path`
    # yields a row that is partly in-project, where `b`'s name and path
    # belong to an entity nothing attributes. One entity's qualified name
    # does not vouch for another's properties.
    if _PROJECTED_QUALIFIED_NAME_RE.search(projection):
        unqualified_aliases = _unqualified_label_aliases(executable[:proj_start])
        # `aggregated_only` reaches here only when `_restricts_to_project`
        # above returned True for it, so these aliases are proven confined.
        # Check exact-case aliases against the raw RETURN clause so distinct
        # variables differing only in case (`a` vs `A`) each require their own
        # qualified_name attribution.
        if unattributed := _unattributed_entities(
            _raw_return_clause(executable), aggregated_only, unqualified_aliases
        ):
            return ProjectEvidence(
                cs.ScopeRefusal.UNATTRIBUTED_ENTITY,
                tuple(unattributed),
            )
        required_keys = _projected_qualified_name_keys(projection, raw_projection)
        return ProjectEvidence(required_qn_keys=required_keys)
    # An aggregate exposes no NAMES but does expose a MAGNITUDE: a scoped
    # caller receiving `count(n)` over every indexed project learns the
    # size of projects they did not ask about. So it counts as evidence
    # only when the QUERY ITSELF restricts by qualified name -- then the
    # number is attributable and counting stays usable when scoped.
    terms = [term.strip() for term in projection.split(cs.CHAR_COMMA)]
    all_aggregates = bool(terms) and all(has_aggregate_call(term) for term in terms)
    if not all_aggregates:
        return ProjectEvidence(cs.ScopeRefusal.NO_QUALIFIED_NAME)
    # The restriction must constrain the alias being COUNTED, not merely
    # exist. `MATCH (a),(b) WHERE a.qualified_name STARTS WITH "alpha."
    # RETURN count(b)` restricts `a` and counts `b`, which nothing bounds.
    counted = set(_AGGREGATED_ENTITY_RE.findall(projection))
    # `count(*)` binds no alias, so `counted` is EMPTY and the per-alias
    # check below is vacuously true -- an all-aggregate projection then
    # passed while measuring every node in every project. An aggregate this
    # analysis cannot bind to an entity cannot be shown restricted, so it is
    # refused (issue #1494). `RETURN n.qualified_name, count(*)` is a
    # different shape and is unaffected: it is not all-aggregates, and its
    # count is grouped by a column the row filter can judge.
    if not counted:
        return ProjectEvidence(cs.ScopeRefusal.UNBOUND_AGGREGATE)
    if unrestricted := _unrestricted_aliases(restrictable, project_name, counted):
        return ProjectEvidence(
            cs.ScopeRefusal.UNRESTRICTED_AGGREGATE,
            _as_written(executable, unrestricted),
        )
    return ProjectEvidence()


def unscopeable_message(evidence: ProjectEvidence, project_name: str) -> str:
    """The refusal a scoped caller receives: the check that fired, and what
    would satisfy it, named for the variables it concerns (issue #2197)."""
    reason = evidence.refusal or cs.ScopeRefusal.NO_QUALIFIED_NAME
    subjects = cs.QUERY_SCOPE_LIST_SEPARATOR.join(
        cs.QUERY_SCOPE_SUBJECT.format(name=name) for name in evidence.subjects
    )
    predicates = cs.QUERY_SCOPE_AND_SEPARATOR.join(
        cs.QUERY_SCOPE_RESTRICTION.format(name=name, project=project_name)
        for name in evidence.subjects
    )
    qualified_names = cs.QUERY_SCOPE_LIST_SEPARATOR.join(
        cs.QUERY_SCOPE_QUALIFIED_NAME.format(name=name) for name in evidence.subjects
    )
    return cs.QUERY_SUMMARY_UNSCOPEABLE_PREFIX.format(
        project=project_name
    ) + cs.QUERY_SUMMARY_UNSCOPEABLE_REASONS[reason].format(
        project=project_name,
        subjects=subjects,
        predicates=predicates,
        qualified_names=qualified_names,
    )


def _unrestricted_aliases(
    cypher_query: str, project_name: str | None, aliases: set[str]
) -> list[str]:
    """The `aliases` `_restricts_to_project` does not find confined to the
    project, each judged alone so the refusal can name them."""
    return sorted(
        alias
        for alias in aliases
        if not _restricts_to_project(cypher_query, project_name, {alias})
    )


def _as_written(cypher_query: str, names: list[str]) -> tuple[str, ...]:
    """`names`, found uppercased by the analysis, spelled as in the query."""
    spelled: list[str] = []
    for name in names:
        match = re.search(rf"\b{re.escape(name)}\b", cypher_query, re.IGNORECASE)
        spelled.append(match.group(0) if match else name)
    return tuple(spelled)


def _without_comments(cypher_query: str) -> str:
    """`cypher_query` with COMMENTS blanked and quoted strings kept.

    What the restriction check needs, and distinct from
    `_without_inert_text`. A comment is not executed, so a project predicate
    written inside one restricts nothing -- but a quoted string IS the
    project literal the check looks for, so it has to survive.

    Reuses `_INERT_TEXT_RE` rather than adding a second pattern: it already
    alternates quoted strings BEFORE comments, so a string is consumed as a
    string and `"http://x"` is never read as a line comment. Only the
    decision differs, so it belongs in the callback, not in a new regex.
    """

    def _blank(match: re.Match[str]) -> str:
        text = match.group(0)
        if text[:1] in ("'", '"'):
            return text
        return "".join("\n" if ch == "\n" else " " for ch in text)

    return _INERT_TEXT_RE.sub(_blank, cypher_query)


def _without_inert_text(cypher_query: str) -> str:
    """`cypher_query` with quoted spans and comments blanked, same length.

    Neither returns anything. A property read inside quotes is a CONSTANT
    (`RETURN "n.qualified_name" AS lit` projects a string), and one inside
    a comment is not executed at all -- but textual matching saw both as
    reads. A trailing `// n.qualified_name` was the sharper case, since the
    projection is taken from the text after the last RETURN and the comment
    sits inside it.

    Blanking rather than deleting keeps offsets stable, so the RETURN
    marker still falls where it does in the original. Newlines are
    preserved so a `//` comment does not swallow the line after it.

    Deliberately NOT applied when looking for a literal PROJECT NAME,
    which legitimately lives inside quotes.
    """

    def _blank(match: re.Match[str]) -> str:
        return "".join("\n" if ch == "\n" else " " for ch in match.group(0))

    return _INERT_TEXT_RE.sub(_blank, cypher_query)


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


def _unqualified_label_aliases(body: str) -> set[str]:
    """Aliases bound solely to node labels that never hold ``qualified_name``."""
    unqualified: set[str] = set()
    for match in _NODE_LABELS_RE.finditer(body):
        alias = match.group(1)
        raw_labels = match.group(2)
        labels = {
            part.upper()
            for seg in raw_labels.split(":")
            for part in seg.split("|")
            if part
        }
        if labels and labels.issubset(cs.CYPHER_UNQUALIFIED_NODE_LABELS):
            unqualified.add(alias)
    return unqualified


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
    """Whether every aggregate applies to an alias this analysis can check.

    `count(*)`, `count(1)`, `count('x')` and `count(true)` all bind nothing,
    so their contributors cannot be enumerated and none of them can be shown
    restricted. Grouping does not rescue them: the grouping key bounds which
    ROWS survive the filter, while the aggregate ranges over MATCHES, so an
    in-project label can carry a foreign magnitude past the row filter.

    Asked as "is the operand an alias" rather than "is it one of the constant
    forms I thought of". The first version listed `*` and digits and missed a
    quoted string (issue #1494).
    """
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
    """Case-preserving text of the final RETURN clause, post-RETURN clauses stripped."""
    upper = executable.upper()
    marker = upper.rfind(cs.CYPHER_RETURN_KEYWORD)
    if marker < 0:
        return ""
    raw = executable[marker + len(cs.CYPHER_RETURN_KEYWORD) :]
    if cut := _POST_RETURN_CI_RE.search(raw):
        raw = raw[: cut.start()]
    return raw


def _plain_qn_aliases_exact(raw_projection: str) -> set[str]:
    """Case-sensitive aliases projected as `<alias>.qualified_name` outside aggregates."""
    plain: set[str] = set()
    for term in raw_projection.split(cs.CHAR_COMMA):
        if has_aggregate_call(term):
            continue
        for entity, prop in _PROPERTY_READ_CI_RE.findall(term):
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


def has_cypher_pagination(cypher_query: str) -> bool:
    """Whether `cypher_query` uses Cypher `SKIP` or `LIMIT`."""
    return _PAGINATION_RE.search(_without_inert_text(cypher_query)) is not None


def aggregate_is_grouped_by_all_matches(cypher_query: str) -> bool:
    """Whether every matched node in an aggregate query is a plain qn grouping key."""
    executable = _without_inert_text(cypher_query)
    matched, has_anon = _match_node_aliases(executable)
    if has_anon or not matched or _has_case_colliding_aliases(matched):
        return False
    return matched.issubset(_plain_qn_aliases_exact(_raw_return_clause(executable)))


def every_matched_entity_restricted(cypher_query: str, project_name: str) -> bool:
    """Whether every matched node pattern is proven restricted to `project_name`."""
    executable = _without_inert_text(cypher_query)
    matched, has_anon = _match_node_aliases(executable)
    if has_anon or not matched or _has_case_colliding_aliases(matched):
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
    for ent in _AGGREGATED_READ_CI_RE.findall(term):
        other_cols.setdefault(ent, []).append(col)


def has_duplicate_return_columns(cypher_query: str) -> bool:
    """Whether two RETURN terms map to the same output column name."""
    raw_projection = _raw_return_clause(_without_inert_text(cypher_query))
    if not raw_projection:
        return False
    seen: set[str] = set()
    for term in raw_projection.split(cs.CHAR_COMMA):
        stripped = term.strip()
        if not stripped:
            continue
        alias = _extract_term_alias(stripped)
        col = (alias if alias is not None else stripped).strip("`").casefold()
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
    """Entities the projection MEASURES but never returns a plain value for.

    The distinction decides whether the row filter can do its job. An entity
    also projected as a plain property (`RETURN a.qualified_name, count(a)`)
    groups the aggregate by a value the filter judges per row, so a foreign
    group is dropped whole. An entity appearing ONLY inside aggregates
    contributes no such column, so its magnitude is computed across every
    indexed project and arrives as a number nothing can attribute.

    Both aggregate spellings count as measuring: `count(b)` and
    `count(b.qualified_name)` report on `b` alike. That the second one also
    mentions a qualified name is what made it look attributable -- the value
    is consumed by the aggregate, not returned.
    """
    plain: set[str] = set()
    aggregated: set[str] = set()
    for term in projection.split(cs.CHAR_COMMA):
        if has_aggregate_call(term):
            aggregated.update(_AGGREGATED_READ_RE.findall(term))
            continue
        for entity, prop in _PROPERTY_READ_RE.findall(term):
            # Only the QUALIFIED NAME excuses an aggregate. Any other plain
            # property is a grouping column the row filter cannot judge:
            # `RETURN n.name, count(n.qualified_name)` returns a name and a
            # number, neither attributable, while the count still spans every
            # project. An earlier version of this accepted any plain read
            # (issue #1494).
            if prop == cs.CYPHER_QUALIFIED_NAME_TOKEN:
                plain.add(entity)
    return aggregated - plain


def _unattributed_entities(
    projection: str,
    restricted: set[str] | None = None,
    unqualified_aliases: set[str] | None = None,
) -> list[str]:
    """The entities read in `projection` that do not also project their qn.

    Cypher property reads are `<entity>.<property>`, so grouping the
    projection by entity identifier says which entities the row exposes.
    An entity contributing properties WITHOUT its qualified name cannot be
    attributed to a project, and the row filter -- which judges a row as a
    whole -- will keep the row on the strength of some other entity's
    qualified name.

    Entities reading only their qualified name are fine, and so are
    literals, which name no entity at all.

    An AGGREGATED entity counts too. `RETURN a.qualified_name, count(b)`
    was accepted because `b` appears as a bare identifier inside the
    aggregate and never as a property read -- so it never entered this
    map, while the count reported how many `b` exist across every project.
    An aggregate names nobody but it still MEASURES someone.

    `restricted` names the aggregated-only aliases the CALLER has already
    proven confined to this project via `_restricts_to_project`. They are
    exempt, and only they. Attributability asks "does this row say who it
    is about"; the leak it defends against is a MAGNITUDE spanning projects
    the caller never asked for. Once restriction has established that an
    alias cannot range outside the requested project, that magnitude is
    bounded, and refusing anyway costs `RETURN f.qualified_name,
    count(c)` -- "how many callers does this function have" -- for no leak
    prevented (issue #1843).

    The exemption is narrow on purpose. It covers only aliases the caller
    passes in, which are only ever `_entities_only_ever_aggregated` that
    `_restricts_to_project` returned True for; an alias whose properties
    are READ still needs its own qualified name, because that row names an
    entity and the row filter must be able to judge it.
    """
    reads: dict[str, set[str]] = {}
    for entity, prop in _PROPERTY_READ_CI_RE.findall(projection):
        reads.setdefault(entity, set()).add(prop.upper())
    for entity in _AGGREGATED_ENTITY_CI_RE.findall(projection):
        reads.setdefault(entity, set())
    # Only an alias that reads NO properties may be exempted: one appearing
    # both as `c.name` and inside `count(c)` exposes a name that still has to
    # be attributable, so restriction alone does not settle it.
    # Only an alias aggregated into a MAGNITUDE may be exempted. `collect(c)`
    # returns the entities themselves, so restriction does not make it
    # attributable -- and the row filter, which cannot inspect a driver Node,
    # drops the whole row, turning a valid query into an empty result rather
    # than a refusal (issue #1843).
    measured = set(_MAGNITUDE_AGGREGATED_ENTITY_CI_RE.findall(projection))
    restricted_upper = {alias.upper() for alias in restricted or ()}
    vouched = {
        entity
        for entity in reads
        if entity.upper() in restricted_upper
        and not reads[entity]
        and entity in measured
    }
    unqualified = unqualified_aliases or set()
    return sorted(
        entity
        for entity, props in reads.items()
        if entity not in vouched
        and (cs.CYPHER_QUALIFIED_NAME_TOKEN not in props or entity in unqualified)
    )


def _where_is_a_plain_conjunction(body: str) -> bool:
    """Whether `body`'s WHERE clause is only ANDed plain comparisons.

    A WHITELIST, because the alternative cannot work. Blacklisting the
    operators known to widen or invert a predicate answers "does this
    contain a known-bad spelling", while the contract is "does the
    restriction bind" -- and Cypher can break the binding without any of
    those spellings, via `CASE`, `coalesce`, or any function returning a
    boolean.

    Everything the system prompt actually mandates is a conjunction of
    `<entity>.<property> <op> <value>`, so refusing anything else costs
    nothing the model should be emitting and closes the class rather than
    enumerating members of it.
    """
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
    """Whether the query narrows `counted`'s rows to `project_name`.

    Restricting by *a* qualified name is not restricting to *yours*: a query
    filtering on another project's prefix would otherwise pass and return
    that project's count to a scoped caller -- the magnitude leak again, one
    level deeper.

    So the LITERAL project name is required. A parameter's value is
    invisible here, so treating "no literal" as "safely parameterised"
    accepted a restriction to ANY project -- and, for
    `n.qualified_name = m.qualified_name`, to another matched entity.

    Nothing useful is lost: the caller knows their own project name and
    the prompt already instructs the model to emit it, so the one shape
    this can verify is also the one it should get. Interpolation is not
    a concern here because the name is validated against `list_projects`
    before it reaches the query.
    """
    upper = cypher_query.upper()
    marker = upper.rfind(cs.CYPHER_RETURN_KEYWORD)
    body = upper if marker < 0 else upper[:marker]
    # A RESTRICTIVE predicate, not merely a mention. `WHERE
    # n.qualified_name IS NOT NULL` matches every indexed node in every
    # project, so a count over it spans them all -- yet it satisfied a
    # check that only looked for the property appearing before RETURN.
    if (
        not any(op in body for op in cs.CYPHER_PREFIX_PREDICATES)
        or _PROJECTED_QUALIFIED_NAME_RE.search(body) is None
    ):
        return False
    if not project_name:
        return False
    # The WHERE clause must BE a conjunction of plain comparisons, not
    # merely lack known-bad operators. Every other check here SEARCHES the
    # text for a predicate, which cannot tell "the restriction binds" from
    # "the restriction appears": `OR TRUE` makes it optional, `NOT (...)`
    # inverts it, and `CASE WHEN <pred> THEN true ELSE true END` contains
    # neither token while evaluating true for every row (issue #1494).
    if not _where_is_a_plain_conjunction(body):
        return False
    # The LITERAL project name is required. "No literal" was read as
    # "safely parameterised", but a parameter's VALUE is invisible here,
    # so that accepted a restriction to any project at all -- and, for
    # `n.qualified_name = m.qualified_name`, to another matched entity.
    literals = _PROJECT_LITERAL_RE.findall(body)
    if not literals:
        return False
    if not all(
        literal.rstrip(cs.SEPARATOR_DOT) == project_name.upper() for literal in literals
    ):
        return False
    # Every COUNTED alias must itself be restricted. A restriction on `a`
    # says nothing about `count(b)`, and the two differ whenever the query
    # matches more than one entity.
    return all(
        _alias_is_restricted(body, alias, project_name.upper())
        for alias in counted or ()
    )


def _alias_is_restricted(body: str, alias: str, project_upper: str) -> bool:
    """Whether `body` binds `alias`'s qualified name to THIS project's prefix.

    The operand is required, not just the operator. Checking only that
    `<alias>.qualified_name` was followed by a prefix predicate accepted a
    VACUOUS one -- `STARTS WITH ''` -- and the separate literal check was
    satisfied by the project name appearing anywhere, including in a
    tautology like `'proj' = 'proj'`. Together those two half-checks passed
    a query whose aggregate spanned every project (issue #1494).
    """
    # A REGEX cannot authorise a scoped aggregate. The operand check requires
    # the value to begin with the project name, which is sound for a literal
    # but not for a pattern: `=~ "alpha__aaaa1111|.*"` starts with the project
    # and matches every foreign qualified name, satisfying the same textual
    # test. Deciding whether an arbitrary pattern is prefix-limited is a
    # language question this module cannot answer, so the whole operator is
    # refused here rather than inspected (issue #1494).
    operators = "|".join(
        re.escape(op.strip())
        for op in cs.CYPHER_PREFIX_PREDICATES
        if op.strip() != cs.CYPHER_REGEX_PREDICATE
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
    while end > start and (
        trim_text[end - 1].isspace()
        or trim_text[end - 1] == cs.CYPHER_STATEMENT_TERMINATOR
    ):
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
    """Whether `value` is a project-qualified name rather than free text.

    `derive_project_name` produces `<base>__<8 hex digits>`, and the FULL
    shape is required -- not merely the `__` marker. `__init__` contains
    that marker, so a marker-only test discarded every row carrying
    Python's most common method name: the too-aggressive direction, which
    fails as badly as leaking.

    Matching on dots alone would be worse still, since a docstring or a
    path may contain them.
    """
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


def _value_names_project(
    value: object,
    prefix: str,
    project_name: str,
    longest_projects: tuple[str, ...],
) -> bool:
    if isinstance(value, str):
        if not value.startswith(prefix):
            return False
        return not (
            longest_projects
            and _foreign_known_project(value, project_name, longest_projects)
        )
    if isinstance(value, dict):
        return any(
            _value_names_project(item, prefix, project_name, longest_projects)
            for pair in value.items()
            for item in pair
        )
    if isinstance(value, list | tuple | set | frozenset):
        return any(
            _value_names_project(item, prefix, project_name, longest_projects)
            for item in value
        )
    return False


def _lookup_row_column(row: ResultRow, column: str) -> tuple[bool, object]:
    if column in row:
        return True, row[column]
    target = column.casefold()
    for key, value in row.items():
        if key.casefold() == target:
            return True, value
    return False, None


def _contains_gloss_id(value: object) -> bool:
    if isinstance(value, str):
        return value.startswith(cs.GLOSS_ID_PREFIX)
    if isinstance(value, dict):
        return any(_contains_gloss_id(item) for pair in value.items() for item in pair)
    if isinstance(value, list | tuple | set | frozenset):
        return any(_contains_gloss_id(item) for item in value)
    return False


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
    """Whether `row` names any project other than the one `prefix` selects.

    Every string VALUE is inspected, not a fixed list of key names. The
    repo's own queries return `from_qn`/`to_qn`/`caller_qualified_name`,
    and a generated query may label a column anything at all, so keying on
    known names would fail open for precisely the shapes that leak.

    A row naming no project at all -- `RETURN count(n)` -- is kept, since
    it identifies nothing belonging to anyone else.
    """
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
    """Whether `value`, at any depth, carries a foreign qualified name.

    Cypher returns lists and maps -- `collect(m.qualified_name)`, a map
    projection -- so inspecting only top-level strings let a whole list of
    another project's names ride through untouched.
    """
    if isinstance(value, str):
        if longest_projects and _foreign_known_project(
            value, project_name, longest_projects
        ):
            return True
        return _looks_like_a_qualified_name(value) and not value.startswith(prefix)
    if isinstance(value, dict):
        # KEYS as well as values: a map projection keyed BY qualified name
        # carries foreign names in a position `.values()` never reaches.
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
    # Scalars carry no name and are safe to keep -- `RETURN count(n)` must
    # survive scoping, and a number identifies nobody.
    if value is None or isinstance(value, bool | int | float):
        return False
    # ANYTHING ELSE FAILS CLOSED. A graph driver's Node, Relationship or Path
    # is neither a string nor a built-in container, so it fell through to a
    # permissive `return False` and rode through the filter -- then rendered
    # with `str()`, printing another project's properties under an active
    # scope. Unreadable means unattributable, which is the same rule this
    # module applies to unanalysable QUERIES; applying it to values too keeps
    # the two halves consistent (issue #1494).
    return True


_CONTROL_CHARS = re.compile(QUERY_CELL_CONTROL_CHARS)


def _plain_cell(value: str) -> Text:
    """A result cell that prints exactly what the graph holds (#2260).

    Values come from the indexed code and from MCP `annotate` glosses, so
    neither Rich markup (`list[int]` lost its subscript, `[/]` raised, a
    `[link=...]` became a live hyperlink) nor terminal control sequences
    may take effect. `Text` is never parsed as markup; control characters
    are shown as `\\xNN` escapes.
    """
    return Text(
        _CONTROL_CHARS.sub(
            lambda m: QUERY_CELL_CONTROL_ESCAPE.format(code=ord(m.group())), value
        )
    )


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
        return QUERY_SUMMARY_TRUNCATED.format(
            kept=len(results),
            total=total_count,
            tokens=tokens_used,
            max_tokens=settings.QUERY_RESULT_MAX_TOKENS,
        )
    return QUERY_SUMMARY_SUCCESS.format(count=len(results))


def _scope_refusal(
    cypher_query: str, project_name: str | None
) -> QueryGraphData | None:
    # BEFORE execution. A query returning no qualified name yields rows the
    # filter cannot attribute, so it keeps them, and answering a SCOPED
    # request with those would ignore the scope silently. The guard reads
    # only the generated Cypher, so nothing required it to wait for results
    # -- and running first meant an unscopable request still performed a
    # cross-project read against the shared graph. The rows never reached
    # the caller, but the database served them, which is the part a caller
    # can neither see nor undo.
    if project_name is None or (
        evidence := requires_project_evidence(cypher_query, project_name)
    ):
        return None
    message = unscopeable_message(evidence, project_name)
    # `error` as well as `summary`: MCP callers distinguish a refusal from a
    # genuine empty result by the error key.
    return QueryGraphData(
        query_used=cypher_query,
        results=[],
        summary=message,
        error=message,
    )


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
        # One regeneration, fed the engine's own error, for a query the
        # engine refused (issue #2361). Anything else, such as a timeout or
        # a lost connection, is not the query's fault.
        if not is_query_rejection(e):
            raise
        rejection = str(e)
    logger.warning(ls.TOOL_QUERY_REPAIRING.format(error=rejection))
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
        logger.info(ls.TOOL_QUERY_RECEIVED.format(query=natural_language_query))
        attempt = _QueryAttempt()
        try:
            outcome = await _run_query(
                ingestor, cypher_gen, natural_language_query, project_name, attempt
            )
            if isinstance(outcome, QueryGraphData):
                return outcome
            cypher_query = attempt.query

            # Before the row cap and the token truncation, so a scoped query
            # spends its budget on rows the caller can actually use rather
            # than on another project's rows that are about to be dropped.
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
            # Not a translation that went wrong: the request could not be
            # served at all, which a caller must be able to tell from an
            # empty answer, so it carries `error` like a scope refusal.
            message = str(e)
            return QueryGraphData(
                query_used=QUERY_NOT_AVAILABLE,
                results=[],
                summary=message,
                error=message,
            )
        except ex.LLMGenerationError as e:
            return QueryGraphData(
                query_used=QUERY_NOT_AVAILABLE,
                results=[],
                summary=QUERY_SUMMARY_TRANSLATION_FAILED.format(error=e),
            )
        except TimeoutError:
            logger.warning(
                ls.TOOL_QUERY_TIMEOUT.format(
                    timeout=settings.QUERY_TIMEOUT_S, query=attempt.query
                )
            )
            return QueryGraphData(
                query_used=attempt.query,
                results=[],
                summary=QUERY_SUMMARY_TIMEOUT.format(timeout=settings.QUERY_TIMEOUT_S),
            )
        except Exception as e:
            logger.exception(ls.TOOL_QUERY_ERROR.format(error=e))
            return QueryGraphData(
                query_used=attempt.query,
                results=[],
                summary=QUERY_SUMMARY_DB_ERROR.format(error=e),
            )

    return Tool(
        function=query_codebase_knowledge_graph,
        name=td.AgenticToolName.QUERY_GRAPH,
        description=td.CODEBASE_QUERY,
    )
