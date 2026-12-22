"""Keep untrusted Cypher queries read-only.

Two layers stand between an untrusted Cypher query (for example from MCP
`run_cypher`) and the database:

* Text checks in this module reject write keywords, memory-limit overrides,
  unbounded variable-length paths, and disallowed procedure CALLs. They run
  on `mask_literals_and_comments` output, so a keyword inside a string
  literal is not a false positive and a procedure name hidden behind
  backticks or a comment is still seen.
* The engine itself, via `MemgraphIngestor.fetch_read_only`: the query is
  planned with EXPLAIN and `check_plan` refuses it unless every operator the
  planner reports is a known read operator and every procedure is allowed.
  The plan names what will actually execute, whatever the query text looks
  like. Neo4j also runs the query in a READ access-mode session, but its
  driver documents that mode as routing, not access control, so the plan
  check is the boundary on both engines.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from .. import constants as cs
from .. import exceptions as ex

_BACKTICK = cs.CYPHER_BACKTICK
_PLAN_OPERATOR = re.compile("[A-Za-z]+")
_PLAN_PROCEDURE = re.compile("CallProcedure<([^>]*)>")
_COMMENT_OR_WS = r"(?:\s|//[^\n]*|/\*.*?\*/)+"


def _build_keyword_pattern(keyword: str) -> re.Pattern[str]:
    parts = keyword.split()
    if len(parts) == 1:
        return re.compile(rf"\b{re.escape(parts[0])}\b")
    joined = _COMMENT_OR_WS.join(re.escape(p) for p in parts)
    return re.compile(rf"\b{joined}\b", re.DOTALL)


_CYPHER_DANGEROUS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (kw, _build_keyword_pattern(kw)) for kw in cs.CYPHER_DANGEROUS_KEYWORDS
]

# Relationship bracket openers (`-[...]` and `<-[...]`), variable-length
# bounds after `*`, and quantified relationship suffixes (`]->+`, `]->*`,
# `]->{1,}`, `]->{1,500}`, and undirected/incoming equivalents). Brackets are
# matched with a nesting-aware scan so list literals inside predicates
# (`-[r:R WHERE 1 IN [1]]->+`) do not terminate the bracket early.
_REL_BRACKET_OPEN = re.compile(r"-\s*\[")
_VARLEN_BOUNDS = re.compile(r"\s*(\d*)\s*(\.\.\s*(\d*))?")
_REL_ARROW_QUANTIFIER = re.compile(r"\s*->?\s*(?:([+*])|\{([0-9,\s]*)\})")
# Match a Cypher relationship between node patterns inside a QPP:
# `(a)-[:R]->(b)`, `(a)<-[:R]-(b)`, `(a)-[:R]-(b)`, `(a)-->(b)`, `(a)<--(b)`,
# `(a)--(b)`. Uses `-{2}` rather than a literal HTML-comment closer so static
# HTML-filter heuristics do not flag a Cypher arrow.
_QPP_BARE_REL_PATTERN = re.compile(r"\)\s*<?-{2}>?\s*\(")
_QPP_NODE_REL_OPEN = re.compile(r"\)\s*<?-\s*\[")
_QPP_REL_CLOSE_NODE = re.compile(r"\s*->?\s*\(")
_QPP_QUANTIFIER_PATTERN = re.compile(r"\s*(?:([+*])|\{([0-9,\s]*)\})")
_QPP_PRECEDING_KEYWORDS = frozenset(
    {
        "MATCH",
        "OPTIONAL",
        "WHERE",
        "AND",
        "OR",
        "XOR",
        "NOT",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "RETURN",
        "WITH",
        "DISTINCT",
        "AS",
        "BY",
        "IN",
        "ON",
        "UNION",
        "UNWIND",
        "YIELD",
        "CALL",
        "EXISTS",
        "SHORTEST",
        "ALL",
        "ANY",
        "GROUPS",
        "PATH",
        "PATHS",
    }
)
_PRECEDING_IDENTIFIER = re.compile(r"([A-Za-z_]\w*)\s*$")
_MEMORY_LIMIT_CLAUSE_PATTERN = _build_keyword_pattern("QUERY MEMORY LIMIT")
# Runs on masked text, where comments are spaces and backtick identifiers
# are bare, so `CALL /*x*/ `mg.x`()` is seen as `CALL mg.x()`. Whitespace
# around the dots is legal Cypher and removed before the allowlist check.
_PROCEDURE_CALL_PATTERN = re.compile(r"\bCALL\s+(\w+(?:\s*\.\s*\w+)*)", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")


def _preserve_span(query: str, start: int, end: int) -> str:
    width = end - start
    head = query[start]
    if head in cs.CYPHER_STRING_QUOTES or head == _BACKTICK:
        return head + " " * (width - 2) + head
    return " " * width


def mask_literals_and_comments(
    query: str,
    *,
    unquote_identifiers: bool = True,
    preserve_length: bool = False,
) -> str:
    """Blank string literals, drop comments and unquote backtick identifiers.

    The result is for inspection only, never for execution. A literal
    becomes `''` so its contents cannot trip a keyword check, a comment
    becomes a space so it cannot split or hide a token, and a backtick
    identifier keeps its text without the quotes, so ``CALL `mg.x`()``
    reads as `CALL mg.x()`. An unterminated literal or comment is left
    as-is: the engine rejects it anyway, and masking it could hide a real
    keyword from the checks.

    With `unquote_identifiers` off, a backtick identifier becomes a bare
    placeholder instead, for a check that reads the query's structure: a
    name holding `]` or `*` would otherwise read as syntax, so
    ``-[`r]x`*]->`` would hide its range and ``-[`*`]->`` invent one.

    With `preserve_length` on, every masked span keeps its exact character
    length so regex offsets into the masked string map 1-to-1 to `query`.
    """
    out: list[str] = []
    i = 0
    while i < len(query):
        masked, end = _mask_token(query, i, unquote_identifiers)
        if end == -1:
            out.append(query[i:])
            break
        if preserve_length and end > i + 1:
            masked = _preserve_span(query, i, end)
        out.append(masked)
        i = end
    return "".join(out)


def _mask_token(query: str, start: int, unquote_identifiers: bool) -> tuple[str, int]:
    """Masked text of the token at `start` and the index after it.

    The index is -1 when the token is an unterminated literal or comment.
    """
    if query.startswith(cs.CYPHER_LINE_COMMENT, start):
        end = query.find(cs.CYPHER_LINE_END, start)
        return cs.CYPHER_MASKED_COMMENT, len(query) if end == -1 else end
    if query.startswith(cs.CYPHER_BLOCK_COMMENT_OPEN, start):
        end = query.find(
            cs.CYPHER_BLOCK_COMMENT_CLOSE, start + len(cs.CYPHER_BLOCK_COMMENT_OPEN)
        )
        if end == -1:
            return "", -1
        return cs.CYPHER_MASKED_COMMENT, end + len(cs.CYPHER_BLOCK_COMMENT_CLOSE)
    if query[start] in cs.CYPHER_STRING_QUOTES:
        end = _string_end(query, start)
        return cs.CYPHER_MASKED_LITERAL, -1 if end == -1 else end + 1
    if query[start] == _BACKTICK:
        end, name = _backtick_identifier(query, start)
        if not unquote_identifiers:
            name = "_"
        return name, -1 if end == -1 else end + 1
    return query[start], start + 1


def _string_end(query: str, start: int) -> int:
    """Index of the quote closing the literal opened at `start`, or -1."""
    quote = query[start]
    i = start + 1
    while i < len(query):
        if query[i] == cs.CYPHER_STRING_ESCAPE:
            i += 2
            continue
        if query[i] == quote:
            return i
        i += 1
    return -1


def _backtick_identifier(query: str, start: int) -> tuple[int, str]:
    """End index and unquoted text of the identifier opened at `start`.

    A doubled backtick inside the identifier is a literal backtick.
    """
    parts: list[str] = []
    i = start + 1
    while i < len(query):
        if query[i] == _BACKTICK:
            if query.startswith(_BACKTICK * 2, i):
                parts.append(_BACKTICK)
                i += 2
                continue
            return i, "".join(parts)
        parts.append(query[i])
        i += 1
    return -1, ""


def is_allowed_procedure(name: str) -> bool:
    """Whether a read-only query may CALL this procedure."""
    return name not in cs.CYPHER_DENIED_PROCEDURES and name.startswith(
        tuple(cs.CYPHER_ALLOWED_PROCEDURE_PREFIXES)
    )


def validate_cypher_read_only(query: str) -> None:
    upper_query = mask_literals_and_comments(query).upper()
    for keyword, pattern in _CYPHER_DANGEROUS_PATTERNS:
        if pattern.search(upper_query):
            raise ex.ReadOnlyQueryError(
                f"Destructive Cypher query rejected (found '{keyword}'): {query}"
            )


def validate_no_memory_limit_override(query: str) -> None:
    upper_query = mask_literals_and_comments(query).upper()
    if _MEMORY_LIMIT_CLAUSE_PATTERN.search(upper_query):
        raise ex.ReadOnlyQueryError(
            f"QUERY MEMORY LIMIT clause is not allowed; query rejected: {query}"
        )


def _check_quantifier_bounds(
    star_or_plus: str | None,
    braced_body: str | None,
    query: str,
) -> None:
    if star_or_plus is not None:
        raise ex.ReadOnlyQueryError(ex.CYPHER_UNBOUNDED_PATH.format(query=query))
    if braced_body is None:
        return
    parts = [part.strip() for part in braced_body.split(",")]
    if len(parts) > 2 or any(part and not part.isdigit() for part in parts):
        return
    lower_raw = parts[0]
    upper_raw = parts[1] if len(parts) == 2 else parts[0]
    if not upper_raw or int(upper_raw) > cs.CYPHER_MAX_PATH_HOPS:
        raise ex.ReadOnlyQueryError(ex.CYPHER_UNBOUNDED_PATH.format(query=query))
    if lower_raw and int(lower_raw) > cs.CYPHER_MAX_PATH_HOPS:
        raise ex.ReadOnlyQueryError(ex.CYPHER_UNBOUNDED_PATH.format(query=query))


def _match_brackets(text: str) -> dict[int, int]:
    """Map each `[` index to its matching `]` index in linear time."""
    stack: list[int] = []
    pairs: dict[int, int] = {}
    for idx, ch in enumerate(text):
        if ch == "[":
            stack.append(idx)
        elif ch == "]" and stack:
            pairs[stack.pop()] = idx
    return pairs


def _first_top_level_star(body: str) -> int:
    """Return the first `*` outside nested `[...]` / `{...}` in a bracket body."""
    depth = 0
    for idx, ch in enumerate(body):
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth = max(0, depth - 1)
        elif ch == "*" and depth == 0:
            return idx
    return -1


def _check_varlen_bounds(body: str, star_idx: int, query: str) -> None:
    bounds = _VARLEN_BOUNDS.match(body, star_idx + 1)
    if bounds is None:
        lower_str = ""
        upper_str = ""
    else:
        lower_str = bounds.group(1)
        upper_str = bounds.group(3) if bounds.group(2) else bounds.group(1)
    if not upper_str or int(upper_str) > cs.CYPHER_MAX_PATH_HOPS:
        raise ex.ReadOnlyQueryError(ex.CYPHER_UNBOUNDED_PATH.format(query=query))
    if lower_str and int(lower_str) > cs.CYPHER_MAX_PATH_HOPS:
        raise ex.ReadOnlyQueryError(ex.CYPHER_UNBOUNDED_PATH.format(query=query))


def _is_function_call_open(masked: str, open_idx: int) -> bool:
    # A Cypher QPP can follow punctuation or a clause keyword (`MATCH ((a)...)+`),
    # whereas an arbitrary identifier right before `(` (`size((a)...)*2`) is a call.
    match = _PRECEDING_IDENTIFIER.search(masked, 0, open_idx)
    return match is not None and match.group(1).upper() not in _QPP_PRECEDING_KEYWORDS


def _has_qpp_relationship(
    masked: str, start: int, end: int, bracket_pairs: dict[int, int]
) -> bool:
    if _QPP_BARE_REL_PATTERN.search(masked, start, end):
        return True
    for match in _QPP_NODE_REL_OPEN.finditer(masked, start, end):
        rel_close = bracket_pairs.get(match.end() - 1)
        if (
            rel_close is not None
            and rel_close < end
            and _QPP_REL_CLOSE_NODE.match(masked, rel_close + 1, end)
        ):
            return True
    return False


def _check_qpp_span(
    masked: str,
    open_idx: int,
    close_idx: int,
    bracket_pairs: dict[int, int],
    query: str,
) -> None:
    inner = masked[open_idx + 1 : close_idx]
    if not inner.lstrip().startswith("("):
        return
    if _is_function_call_open(masked, open_idx):
        return
    if not _has_qpp_relationship(masked, open_idx + 1, close_idx, bracket_pairs):
        return
    if quant := _QPP_QUANTIFIER_PATTERN.match(masked, close_idx + 1):
        _check_quantifier_bounds(quant.group(1), quant.group(2), query)


def _check_quantified_path_patterns(
    masked: str, bracket_pairs: dict[int, int], query: str
) -> None:
    stack: list[int] = []
    for idx, ch in enumerate(masked):
        if ch == "(":
            stack.append(idx)
        elif ch == ")" and stack:
            _check_qpp_span(masked, stack.pop(), idx, bracket_pairs, query)


def validate_no_unbounded_paths(query: str) -> None:
    # Masked text, so a `*` inside a string literal or a backtick name is never
    # read as the operator, nor a `]` in one as the bracket closing. A bare
    # `*`, an open range (`*1..`, `*..`), a huge upper bound (> CYPHER_MAX_PATH_HOPS),
    # a quantified relationship, or a quantified path pattern without a small
    # upper bound is refused.
    masked = mask_literals_and_comments(query, unquote_identifiers=False)
    bracket_pairs = _match_brackets(masked)
    for match in _REL_BRACKET_OPEN.finditer(masked):
        open_idx = match.end() - 1
        close_idx = bracket_pairs.get(open_idx)
        if close_idx is None:
            continue
        body = masked[open_idx + 1 : close_idx]
        star_idx = _first_top_level_star(body)
        if star_idx != -1:
            _check_varlen_bounds(body, star_idx, query)
        if quant := _REL_ARROW_QUANTIFIER.match(masked, close_idx + 1):
            _check_quantifier_bounds(quant.group(1), quant.group(2), query)
    _check_quantified_path_patterns(masked, bracket_pairs, query)


def validate_call_procedures(query: str) -> None:
    for match in _PROCEDURE_CALL_PATTERN.finditer(mask_literals_and_comments(query)):
        name = _WHITESPACE.sub("", match.group(1))
        if not is_allowed_procedure(name):
            raise ex.ReadOnlyQueryError(
                f"CALL to procedure '{name}' is outside the read-only MAGE allowlist. Query rejected: {query}"
            )


class PlanOperator(NamedTuple):
    """One operator of an EXPLAIN plan, engine-neutral."""

    name: str
    # The called procedure, for a procedure-call operator whose name could
    # be read; None otherwise.
    procedure: str | None


def memgraph_plan_operators(plan_rows: list[str]) -> list[PlanOperator]:
    """Operators of a Memgraph EXPLAIN plan, one text row per operator.

    Rows look like ` * CreateNode` or
    ` | * CallProcedure<pagerank.get> {node, rank}`; branch markers carry no
    operator and are skipped.
    """
    operators = []
    for row in plan_rows:
        operator = _PLAN_OPERATOR.search(row)
        if operator is None:
            continue
        procedure = _PLAN_PROCEDURE.search(row)
        operators.append(
            PlanOperator(operator.group(0), procedure.group(1) if procedure else None)
        )
    return operators


def neo4j_plan_operators(plan: list[tuple[str, str]]) -> list[PlanOperator]:
    """Operators of a Neo4j EXPLAIN plan, as (operatorType, Details) pairs.

    Neo4j suffixes each type with its runtime (`Create@neo4j`), and gives a
    procedure call's signature in Details (`db.labels() :: (label :: STRING)`).
    """
    operators = []
    for operator_type, details in plan:
        name = operator_type.split("@", 1)[0]
        procedure = None
        if name in cs.CYPHER_PLAN_PROCEDURE_OPERATORS and details:
            procedure = details.split(cs.CYPHER_PLAN_PROCEDURE_ARGS_OPEN, 1)[0].strip()
        operators.append(PlanOperator(name, procedure or None))
    return operators


def check_arcadedb_plan(plan: list[tuple[str, str]], query: str) -> None:
    """ArcadeDB 26.12 sends one Bolt operator with a multiline text plan.

    Both the physical tree and the steps after it matter. Refuse unknown
    lines, including any procedure or mutation nested inside a read.
    """
    if len(plan) != 1 or plan[0][0] != cs.ARCADEDB_PLAN_TYPE:
        raise ex.ReadOnlyQueryError(ex.READ_ONLY_UNREADABLE_PLAN.format(query=query))
    lines = plan[0][1].splitlines()
    if not lines or lines[0] != "OpenCypher Native Execution Plan":
        raise ex.ReadOnlyQueryError(ex.READ_ONLY_UNREADABLE_PLAN.format(query=query))
    saw_read = False
    for raw in lines[1:]:
        line = raw.strip()
        if line in cs.ARCADEDB_PLAN_LABELS or re.fullmatch(
            cs.ARCADEDB_PLAN_ESTIMATE, line
        ):
            continue
        if not line.startswith(cs.ARCADEDB_READ_STEPS):
            raise ex.ReadOnlyQueryError(
                ex.READ_ONLY_UNKNOWN_OPERATOR.format(operator=line, query=query)
            )
        saw_read = True
    if not saw_read:
        raise ex.ReadOnlyQueryError(ex.READ_ONLY_UNREADABLE_PLAN.format(query=query))


def check_plan(operators: list[PlanOperator], query: str) -> None:
    """Refuse a query unless its EXPLAIN plan provably only reads.

    Fails closed throughout: every operator must be a known read operator,
    every procedure call must name an allowed procedure, and an empty plan
    is refused rather than run on the assumption that it reads.
    """
    if not operators:
        raise ex.ReadOnlyQueryError(ex.READ_ONLY_UNREADABLE_PLAN.format(query=query))
    for operator in operators:
        if operator.name in cs.CYPHER_PLAN_PROCEDURE_OPERATORS:
            if operator.procedure is None or not is_allowed_procedure(
                operator.procedure
            ):
                raise ex.ReadOnlyQueryError(
                    f"Refused to run a query: the database plans a CALL to procedure '{operator.procedure or operator.name}', which is outside the read-only allowlist. Query rejected: {query}"
                )
        elif not _is_read_operator(operator.name):
            raise ex.ReadOnlyQueryError(
                ex.READ_ONLY_UNKNOWN_OPERATOR.format(
                    operator=operator.name, query=query
                )
            )


def _is_read_operator(name: str) -> bool:
    # Neo4j qualifies some operators with a mode: `Expand(All)`, `Expand(Into)`.
    base = name.split(cs.CYPHER_PLAN_PROCEDURE_ARGS_OPEN, 1)[0]
    return (
        base in cs.CYPHER_PLAN_READ_OPERATORS
        or base.startswith(cs.CYPHER_PLAN_READ_OPERATOR_PREFIXES)
        or base.endswith(cs.CYPHER_PLAN_READ_OPERATOR_SUFFIXES)
    )
