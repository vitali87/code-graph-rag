"""Branch-aware module-level runtime export evaluator for Python.

Tracks the names a Python module binds into its own namespace at import time,
in source order, across assignments, deletions, definitions, `TYPE_CHECKING`
guards, and control-flow branches (`if`, `try`, `with`, loops, `match`).

An entry maps an exported name to its definite target qualified name, a
wildcard key (`*<module_qn>`) to its source module, or the empty-string
tombstone `_UNKNOWN` when a later write, deletion, or disagreeing branch
invalidates the binding (so an earlier wildcard import cannot resurrect it).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from tree_sitter import Node

from .. import constants as cs
from .utils import safe_decode_text, unparenthesized

_UNKNOWN = ""
_SCOPED_NODES = frozenset(
    {
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_PY_LAMBDA,
    }
)
_TARGET_CONTAINERS = frozenset(
    {
        cs.TS_PARENTHESIZED_EXPRESSION,
        cs.TS_PY_TUPLE,
        cs.TS_PY_LIST,
        cs.TS_PY_PATTERN_LIST,
        cs.TS_PY_EXPRESSION_LIST,
        cs.TS_PY_TUPLE_PATTERN,
        cs.TS_PY_LIST_PATTERN,
        cs.TS_PY_LIST_SPLAT_PATTERN,
        cs.TS_PY_DICTIONARY_SPLAT_PATTERN,
        cs.TS_PY_AS_PATTERN_TARGET,
    }
)


@dataclass(frozen=True, slots=True)
class _EvalCtx:
    imports_by_start: Mapping[tuple[int, int], Sequence[tuple[str, str]]]
    is_type_checking: Callable[[Node | None], bool]
    is_negated_type_checking: Callable[[Node | None], bool]


def eval_python_runtime_exports(
    root_node: Node,
    imports_by_start: Mapping[tuple[int, int], Sequence[tuple[str, str]]],
    is_type_checking: Callable[[Node | None], bool],
    is_negated_type_checking: Callable[[Node | None], bool],
) -> dict[str, str]:
    """Compute the module-namespace runtime bindings of `root_node`."""
    ctx = _EvalCtx(imports_by_start, is_type_checking, is_negated_type_checking)
    state: dict[str, str] = {}
    _eval_statements(root_node.named_children, state, ctx)
    return state


def _bind(state: dict[str, str], key: str, target: str) -> None:
    state.pop(key, None)
    state[key] = target


def _tombstone(state: dict[str, str], name: str | None) -> None:
    if name:
        _bind(state, name, _UNKNOWN)


def _child_block(node: Node | None) -> Node | None:
    if node is None:
        return None
    if body := node.child_by_field_name(cs.FIELD_BODY):
        return body
    return next(
        (child for child in node.named_children if child.type == cs.TS_PY_BLOCK),
        None,
    )


def _eval_block(block: Node | None, state: dict[str, str], ctx: _EvalCtx) -> None:
    if block is not None:
        _eval_statements(block.named_children, state, ctx)


def _eval_statements(
    statements: Sequence[Node], state: dict[str, str], ctx: _EvalCtx
) -> None:
    for stmt in statements:
        _eval_statement(stmt, state, ctx)
        if _stmt_diverges(stmt):
            break


def _eval_statement(stmt: Node, state: dict[str, str], ctx: _EvalCtx) -> None:
    stmt_type = stmt.type
    if stmt_type in (cs.TS_PY_IMPORT_STATEMENT, cs.TS_PY_IMPORT_FROM_STATEMENT):
        start = (stmt.start_point[0] + 1, stmt.start_point[1])
        for key, target in ctx.imports_by_start.get(start, ()):
            _bind(state, key, target)
        return
    if stmt_type in (
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_PY_DECORATED_DEFINITION,
    ):
        _eval_definition(stmt, state)
        return
    if stmt_type == cs.TS_PY_EXPRESSION_STATEMENT:
        _eval_expression_statement(stmt, state)
        return
    if stmt_type == cs.TS_PY_DELETE_STATEMENT:
        for child in stmt.named_children:
            _tombstone_target_names(child, state)
        return
    if stmt_type == cs.TS_PY_TYPE_ALIAS_STATEMENT:
        _tombstone_target_names(stmt.child_by_field_name(cs.TS_FIELD_LEFT), state)
        return
    _eval_compound_statement(stmt, state, ctx)


def _eval_compound_statement(stmt: Node, state: dict[str, str], ctx: _EvalCtx) -> None:
    handler = _COMPOUND_HANDLERS.get(stmt.type)
    if handler is not None:
        handler(stmt, state, ctx)
    else:
        _tombstone_walrus(stmt, state)


def _eval_definition(stmt: Node, state: dict[str, str]) -> None:
    definition = stmt
    if stmt.type == cs.TS_PY_DECORATED_DEFINITION:
        for child in stmt.named_children:
            if child.type == cs.TS_PY_DECORATOR:
                _tombstone_walrus(child, state)
        definition = stmt.child_by_field_name(cs.FIELD_DEFINITION) or stmt
    _tombstone(
        state, safe_decode_text(definition.child_by_field_name(cs.TS_FIELD_NAME))
    )


def _eval_expression_statement(stmt: Node, state: dict[str, str]) -> None:
    for child in stmt.named_children:
        if child.type == cs.TS_PY_ASSIGNMENT:
            _eval_assignment(child, state)
        elif child.type == cs.TS_PY_AUGMENTED_ASSIGNMENT:
            _tombstone_walrus(child.child_by_field_name(cs.TS_FIELD_RIGHT), state)
            _tombstone_target_names(child.child_by_field_name(cs.TS_FIELD_LEFT), state)
        else:
            _tombstone_walrus(child, state)


def _unwrap_chained_assignment(assignment: Node) -> tuple[list[Node], Node | None]:
    targets: list[Node] = []
    rhs: Node | None = assignment
    while rhs is not None and rhs.type == cs.TS_PY_ASSIGNMENT:
        left = rhs.child_by_field_name(cs.TS_FIELD_LEFT)
        nxt = rhs.child_by_field_name(cs.TS_FIELD_RIGHT)
        if nxt is None:
            # Pure type annotation without `=` (`run: Callable`) does not bind.
            return [], None
        if left is not None:
            targets.append(left)
        rhs = nxt
    return targets, rhs


def _bind_or_tombstone_target(
    target: Node, resolved: str | None, state: dict[str, str]
) -> None:
    unwrapped = unparenthesized(target)
    if (
        resolved
        and unwrapped is not None
        and unwrapped.type == cs.TS_PY_IDENTIFIER
        and (name := safe_decode_text(unwrapped))
    ):
        _bind(state, name, resolved)
        return
    _tombstone_target_names(target, state)


def _eval_assignment(assignment: Node, state: dict[str, str]) -> None:
    targets, rhs = _unwrap_chained_assignment(assignment)
    if not targets or rhs is None:
        return
    _tombstone_walrus(rhs, state)
    if len(targets) == 1 and targets[0].type in cs.PY_UNPACKING_TARGET_TYPES:
        _eval_unpacking_assignment(targets[0], rhs, state)
        return
    resolved = _resolve_alias_rhs(rhs, state)
    for target in targets:
        _bind_or_tombstone_target(target, resolved, state)


def _eval_unpacking_assignment(left: Node, rhs: Node, state: dict[str, str]) -> None:
    val = unparenthesized(rhs)
    left_items = left.named_children
    if (
        val is None
        or val.type not in cs.PY_UNPACKING_VALUE_TYPES
        or len(val.named_children) != len(left_items)
        or any(item.type == cs.TS_PY_LIST_SPLAT_PATTERN for item in left_items)
    ):
        _tombstone_target_names(left, state)
        return
    resolved_values = [_resolve_alias_rhs(item, state) for item in val.named_children]
    for target, resolved in zip(left_items, resolved_values, strict=True):
        _bind_or_tombstone_target(target, resolved, state)


def _resolve_alias_rhs(rhs: Node | None, state: Mapping[str, str]) -> str | None:
    val = unparenthesized(rhs)
    if val is None:
        return None
    if val.type == cs.TS_PY_IDENTIFIER:
        name = safe_decode_text(val)
        return state.get(name) or None if name else None
    if val.type != cs.TS_PY_ATTRIBUTE:
        return None
    obj = unparenthesized(val.child_by_field_name(cs.FIELD_OBJECT))
    attr = safe_decode_text(val.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE))
    if obj is None or obj.type != cs.TS_PY_IDENTIFIER or not attr:
        return None
    obj_name = safe_decode_text(obj)
    base = state.get(obj_name) if obj_name else None
    return f"{base}{cs.SEPARATOR_DOT}{attr}" if base else None


def _tombstone_target_names(node: Node | None, state: dict[str, str]) -> None:
    if node is None:
        return
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_IDENTIFIER:
            _tombstone(state, safe_decode_text(current))
        elif current.type in _TARGET_CONTAINERS:
            stack.extend(current.named_children)


def _tombstone_walrus(node: Node | None, state: dict[str, str]) -> None:
    if node is None:
        return
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type in _SCOPED_NODES:
            continue
        if current.type == cs.TS_PY_NAMED_EXPRESSION:
            _tombstone(
                state, safe_decode_text(current.child_by_field_name(cs.TS_FIELD_NAME))
            )
        stack.extend(current.named_children)


def _if_arms(stmt: Node) -> list[tuple[Node | None, Node | None]]:
    arms: list[tuple[Node | None, Node | None]] = [
        (
            stmt.child_by_field_name(cs.TS_FIELD_CONDITION),
            stmt.child_by_field_name(cs.TS_FIELD_CONSEQUENCE),
        )
    ]
    for child in stmt.named_children:
        if child.type == cs.TS_PY_ELIF_CLAUSE:
            arms.append(
                (
                    child.child_by_field_name(cs.TS_FIELD_CONDITION),
                    child.child_by_field_name(cs.TS_FIELD_CONSEQUENCE),
                )
            )
        elif child.type == cs.TS_PY_ELSE_CLAUSE:
            arms.append((None, child.child_by_field_name(cs.FIELD_BODY)))
    return arms


def _runtime_if_arms(
    stmt: Node, ctx: _EvalCtx
) -> list[tuple[Node | None, Node | None, bool]]:
    arms: list[tuple[Node | None, Node | None, bool]] = []
    for cond, body in _if_arms(stmt):
        if cond is not None and ctx.is_type_checking(cond):
            continue
        is_guaranteed = cond is None or ctx.is_negated_type_checking(cond)
        arms.append((cond, body, is_guaranteed))
        if is_guaranteed:
            break
    return arms


def _eval_if_statement(stmt: Node, state: dict[str, str], ctx: _EvalCtx) -> None:
    arms = _runtime_if_arms(stmt, ctx)
    if not arms:
        return
    if len(arms) == 1 and arms[0][2]:
        _eval_block(arms[0][1], state, ctx)
        return
    before = dict(state)
    outcomes: list[tuple[dict[str, str], bool]] = []
    for cond, body, is_guaranteed in arms:
        if not is_guaranteed:
            _tombstone_walrus(cond, before)
        outcomes.append(_eval_branch_block(body, before, ctx))
    if not arms[-1][2]:
        outcomes.append((dict(before), False))
    _replace_state(state, _join_outcomes(outcomes, before))


def _eval_branch_block(
    body: Node | None, before: dict[str, str], ctx: _EvalCtx
) -> tuple[dict[str, str], bool]:
    arm_state = dict(before)
    _eval_block(body, arm_state, ctx)
    return arm_state, _block_diverges(body)


def _eval_try_statement(stmt: Node, state: dict[str, str], ctx: _EvalCtx) -> None:
    before = dict(state)
    body = stmt.child_by_field_name(cs.FIELD_BODY)
    excepts = [ch for ch in stmt.named_children if ch.type == cs.TS_PY_EXCEPT_CLAUSE]
    else_clause = next(
        (ch for ch in stmt.named_children if ch.type == cs.TS_PY_ELSE_CLAUSE), None
    )
    finally_clause = next(
        (ch for ch in stmt.named_children if ch.type == cs.TS_PY_FINALLY_CLAUSE), None
    )

    try_state = dict(before)
    _eval_block(body, try_state, ctx)
    exc_entry = _join_states([before, try_state])

    outcomes: list[tuple[dict[str, str], bool]] = []
    if not _block_diverges(body):
        else_body = (
            else_clause.child_by_field_name(cs.FIELD_BODY)
            if else_clause is not None
            else None
        )
        _eval_block(else_body, try_state, ctx)
        outcomes.append((try_state, _block_diverges(else_body)))

    for clause in excepts:
        exc_state = dict(exc_entry)
        _tombstone_except_alias(clause, exc_state)
        exc_body = _child_block(clause)
        _eval_block(exc_body, exc_state, ctx)
        outcomes.append((exc_state, _block_diverges(exc_body)))

    joined = _join_outcomes(outcomes, before)
    _eval_block(_child_block(finally_clause), joined, ctx)
    _replace_state(state, joined)


def _tombstone_except_alias(clause: Node, state: dict[str, str]) -> None:
    value = clause.child_by_field_name(cs.FIELD_VALUE)
    if value is not None and value.type == cs.TS_PY_AS_PATTERN:
        _tombstone_target_names(value.child_by_field_name(cs.FIELD_ALIAS), state)


def _eval_with_statement(stmt: Node, state: dict[str, str], ctx: _EvalCtx) -> None:
    for child in stmt.named_children:
        if child.type == cs.TS_PY_BLOCK:
            continue
        _tombstone_walrus(child, state)
        _tombstone_with_aliases(child, state)
    _eval_block(stmt.child_by_field_name(cs.FIELD_BODY), state, ctx)


def _tombstone_with_aliases(node: Node, state: dict[str, str]) -> None:
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_AS_PATTERN:
            _tombstone_target_names(current.child_by_field_name(cs.FIELD_ALIAS), state)
        elif current.type not in _SCOPED_NODES:
            stack.extend(current.named_children)


def _eval_loop_statement(stmt: Node, state: dict[str, str], ctx: _EvalCtx) -> None:
    if stmt.type == cs.TS_PY_FOR_STATEMENT:
        _tombstone_walrus(stmt.child_by_field_name(cs.TS_FIELD_RIGHT), state)
    else:
        _tombstone_walrus(stmt.child_by_field_name(cs.TS_FIELD_CONDITION), state)
    before = dict(state)
    loop_state = dict(before)
    if stmt.type == cs.TS_PY_FOR_STATEMENT:
        _tombstone_target_names(stmt.child_by_field_name(cs.TS_FIELD_LEFT), loop_state)
    _eval_block(stmt.child_by_field_name(cs.FIELD_BODY), loop_state, ctx)
    outcomes: list[tuple[dict[str, str], bool]] = [
        (dict(before), False),
        (loop_state, False),
    ]
    else_clause = next(
        (ch for ch in stmt.named_children if ch.type == cs.TS_PY_ELSE_CLAUSE), None
    )
    if else_clause is not None:
        else_body = else_clause.child_by_field_name(cs.FIELD_BODY)
        outcomes.append(_eval_branch_block(else_body, before, ctx))
        outcomes.append(_eval_branch_block(else_body, loop_state, ctx))
    _replace_state(state, _join_outcomes(outcomes, before))


def _eval_match_statement(stmt: Node, state: dict[str, str], ctx: _EvalCtx) -> None:
    from .py.patterns import case_always_matches

    _tombstone_walrus(stmt.child_by_field_name(cs.FIELD_SUBJECT), state)
    body = stmt.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return
    before = dict(state)
    outcomes: list[tuple[dict[str, str], bool]] = []
    exhaustive = False
    for arm in body.named_children:
        if arm.type != cs.TS_PY_CASE_CLAUSE:
            continue
        arm_state = dict(before)
        _tombstone_case_captures(arm, arm_state)
        consequence = arm.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)
        _eval_block(consequence, arm_state, ctx)
        outcomes.append((arm_state, _block_diverges(consequence)))
        if case_always_matches(arm):
            exhaustive = True
            break
    if not exhaustive:
        outcomes.append((dict(before), False))
    _replace_state(state, _join_outcomes(outcomes, before))


def _tombstone_case_captures(arm: Node, state: dict[str, str]) -> None:
    stack = [
        child for child in arm.named_children if child.type == cs.TS_PY_CASE_PATTERN
    ]
    while stack:
        _step_case_pattern_node(stack.pop(), state, stack)


def _step_case_pattern_node(
    current: Node, state: dict[str, str], stack: list[Node]
) -> None:
    if current.type == cs.TS_PY_DOTTED_NAME:
        if current.named_child_count == 1:
            _tombstone(state, safe_decode_text(current))
        return
    if current.type == cs.TS_PY_AS_PATTERN:
        _tombstone(state, safe_decode_text(current.child_by_field_name(cs.FIELD_ALIAS)))
        stack.extend(current.named_children)
        return
    if current.type == "class_pattern":
        stack.extend(
            ch for ch in current.named_children if ch.type == cs.TS_PY_CASE_PATTERN
        )
        return
    if current.type == cs.TS_PY_SPLAT_PATTERN:
        _tombstone(state, safe_decode_text(next(iter(current.named_children), None)))
        return
    stack.extend(current.named_children)


def _block_diverges(block: Node | None) -> bool:
    if block is None or not block.named_children:
        return False
    return any(_stmt_diverges(stmt) for stmt in block.named_children)


def _stmt_diverges(stmt: Node) -> bool:
    return stmt.type == cs.TS_PY_RAISE_STATEMENT


def _join_outcomes(
    outcomes: Sequence[tuple[dict[str, str], bool]], fallback: dict[str, str]
) -> dict[str, str]:
    live = [state for state, diverges in outcomes if not diverges]
    if not live:
        return dict(fallback)
    return _join_states(live)


def _latest_key_order(states: Sequence[dict[str, str]]) -> list[str]:
    # Order keys by their latest position across branches so a key written
    # after a wildcard import in any branch stays after that wildcard.
    last_pos: dict[str, int] = {}
    for branch in states:
        for idx, key in enumerate(branch):
            last_pos[key] = max(idx, last_pos.get(key, -1))
    return sorted(last_pos, key=lambda key: last_pos[key])


def _joined_binding(key: str, states: Sequence[dict[str, str]]) -> str | None:
    first = states[0].get(key)
    if first and all(branch.get(key) == first for branch in states[1:]):
        return first
    return None if key.startswith(cs.GLOB_ALL) else _UNKNOWN


def _join_states(states: Sequence[dict[str, str]]) -> dict[str, str]:
    if len(states) == 1:
        return dict(states[0])
    joined: dict[str, str] = {}
    for key in _latest_key_order(states):
        if (value := _joined_binding(key, states)) is not None:
            joined[key] = value
    return joined


def _replace_state(state: dict[str, str], updated: dict[str, str]) -> None:
    state.clear()
    state.update(updated)


_COMPOUND_HANDLERS: Mapping[str, Callable[[Node, dict[str, str], _EvalCtx], None]] = {
    cs.TS_PY_IF_STATEMENT: _eval_if_statement,
    cs.TS_PY_TRY_STATEMENT: _eval_try_statement,
    cs.TS_PY_WITH_STATEMENT: _eval_with_statement,
    cs.TS_PY_FOR_STATEMENT: _eval_loop_statement,
    cs.TS_PY_WHILE_STATEMENT: _eval_loop_statement,
    cs.TS_PY_MATCH_STATEMENT: _eval_match_statement,
}
