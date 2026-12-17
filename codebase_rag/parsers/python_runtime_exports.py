"""Branch-aware module-level runtime export evaluator for Python.

Tracks the names a Python module binds into its own namespace at import time,
in source order, across assignments, deletions, definitions, `TYPE_CHECKING`
guards, `contextlib.suppress(...)` blocks, and control-flow branches (`if`,
`try`, `with`, loops, `match`).

Each live execution path maps an exported name to:
- its definite target qualified name (`str`),
- the empty-string tombstone `_UNKNOWN` when a later write, deletion, or
  disagreeing branch invalidates the binding (so an earlier wildcard import
  cannot resurrect it), or
- a `DeferredRuntimeBinding` when an alias assignment (`run = impl` or
  `run = mod.attr`) reads a name that a preceding wildcard import may have
  replaced (resolved against that snapshot once all modules' `__all__` and
  definitions are known).

Wildcard keys (`*<module_qn>`) preserve source order on each live path, and
live paths with distinct wildcard sequences or pre-star key epochs stay
separate so conditional or reordered wildcards retain uncertainty instead of
dropping a branch and making an earlier binding look exact.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from tree_sitter import Node

from .. import constants as cs
from .utils import safe_decode_text, unparenthesized

_UNKNOWN = ""
OPAQUE_STAR = f"{cs.GLOB_ALL}?"
_MAX_LIVE_PATHS = 16
_CONTEXTLIB_SUPPRESS = "contextlib.suppress"
_CONTEXTLIB_STAR = f"{cs.GLOB_ALL}contextlib"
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
class DeferredRuntimeBinding:
    """An alias evaluated while an earlier wildcard could have bound `name`."""

    snapshot: tuple[tuple[str, RuntimeBindingValue], ...]
    name: str
    attr: str | None = None


RuntimeBindingValue = str | DeferredRuntimeBinding
RuntimePath = dict[str, RuntimeBindingValue]


@dataclass(frozen=True, slots=True)
class PythonRuntimeExports:
    """Module-level runtime namespace summary across live execution paths."""

    paths: tuple[RuntimePath, ...]

    @classmethod
    def from_flat(cls, mapping: Mapping[str, str]) -> PythonRuntimeExports:
        return cls((dict(mapping),))

    def flat_bindings(self) -> dict[str, str]:
        """Single-map projection for callers that only need definite targets."""
        if len(self.paths) == 1 and OPAQUE_STAR not in self.paths[0]:
            return {
                key: value if isinstance(value, str) else _UNKNOWN
                for key, value in self.paths[0].items()
            }
        collapsed = _collapse_conservative(self.paths)
        return {
            key: value
            for key, value in collapsed.items()
            if isinstance(value, str) and key != OPAQUE_STAR
        }

    def all_target_bindings(self) -> list[tuple[str, str]]:
        """Every `(key, target_qn)` dependency reachable on any live path."""
        seen: set[tuple[str, str]] = set()
        for path in self.paths:
            for key, value in path.items():
                if key == OPAQUE_STAR:
                    continue
                _collect_binding_deps(key, value, seen)
        return sorted(seen)

    def may_bind_name(self, name: str) -> bool:
        """Whether any live path writes, deletes, or opaquely star-imports `name`."""
        return any(name in path or OPAQUE_STAR in path for path in self.paths)

    def repoint(self, repoint_fn: Callable[[str], str]) -> PythonRuntimeExports:
        """Apply `repoint_fn` to every target string in all paths and snapshots."""
        updated = tuple(_repoint_path(path, repoint_fn) for path in self.paths)
        return PythonRuntimeExports(updated)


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
) -> PythonRuntimeExports:
    """Compute the module-namespace runtime bindings of `root_node`."""
    ctx = _EvalCtx(imports_by_start, is_type_checking, is_negated_type_checking)
    initial: list[RuntimePath] = [{}]
    live = _eval_statements(root_node.named_children, initial, ctx, None)
    if not live:
        return PythonRuntimeExports(({},))
    return PythonRuntimeExports(tuple(live))


def _collect_binding_deps(
    key: str,
    value: RuntimeBindingValue,
    out: set[tuple[str, str]],
) -> None:
    if isinstance(value, str):
        if value:
            out.add((key, value))
        return
    _collect_deferred_deps(key, value, out)


def _collect_deferred_deps(
    alias_key: str,
    binding: DeferredRuntimeBinding,
    out: set[tuple[str, str]],
) -> None:
    for snap_key, snap_val in reversed(binding.snapshot):
        if snap_key == OPAQUE_STAR:
            return
        if snap_key == binding.name:
            _collect_deferred_base_dep(alias_key, snap_val, binding.attr, out)
            return
        if snap_key.startswith(cs.GLOB_ALL) and isinstance(snap_val, str) and snap_val:
            out.add((alias_key, f"{snap_val}{cs.SEPARATOR_DOT}{binding.name}"))


def _collect_deferred_base_dep(
    alias_key: str,
    snap_val: RuntimeBindingValue,
    attr: str | None,
    out: set[tuple[str, str]],
) -> None:
    if isinstance(snap_val, str):
        if not snap_val:
            return
        target = f"{snap_val}{cs.SEPARATOR_DOT}{attr}" if attr else snap_val
        out.add((alias_key, target))
        return
    _collect_deferred_deps(alias_key, snap_val, out)


def _repoint_value(
    value: RuntimeBindingValue, repoint_fn: Callable[[str], str]
) -> RuntimeBindingValue:
    if isinstance(value, str):
        return repoint_fn(value) if value else value
    repointed_snap = tuple(
        (snap_key, _repoint_value(snap_val, repoint_fn))
        for snap_key, snap_val in value.snapshot
    )
    return DeferredRuntimeBinding(repointed_snap, value.name, value.attr)


def _repoint_path(path: RuntimePath, repoint_fn: Callable[[str], str]) -> RuntimePath:
    updated: RuntimePath = {}
    for key, value in path.items():
        if key == OPAQUE_STAR:
            updated[key] = value
            continue
        new_value = _repoint_value(value, repoint_fn)
        if key.startswith(cs.GLOB_ALL) and isinstance(new_value, str) and new_value:
            updated[f"{cs.GLOB_ALL}{new_value}"] = new_value
        else:
            updated[key] = new_value
    return updated


def _clone_paths(paths: Sequence[RuntimePath]) -> list[RuntimePath]:
    return [dict(path) for path in paths]


def _bind(state: RuntimePath, key: str, target: RuntimeBindingValue) -> None:
    state.pop(key, None)
    state[key] = target


def _tombstone(state: RuntimePath, name: str | None) -> None:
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


def _eval_block(
    block: Node | None,
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    if block is None or not paths:
        return paths
    return _eval_statements(block.named_children, paths, ctx, aborts)


def _eval_statements(
    statements: Sequence[Node],
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    current = paths
    for stmt in statements:
        if not current:
            break
        if aborts is not None:
            aborts.extend(_clone_paths(current))
        current = _eval_statement(stmt, current, ctx, aborts)
    return current


def _eval_statement(
    stmt: Node,
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    stmt_type = stmt.type
    if stmt_type == cs.TS_PY_RAISE_STATEMENT:
        return []
    if stmt_type in (cs.TS_PY_IMPORT_STATEMENT, cs.TS_PY_IMPORT_FROM_STATEMENT):
        start = (stmt.start_point[0] + 1, stmt.start_point[1])
        entries = ctx.imports_by_start.get(start, ())
        for path in paths:
            for key, target in entries:
                _bind(path, key, target)
        return paths
    if stmt_type in (
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_PY_DECORATED_DEFINITION,
    ):
        for path in paths:
            _eval_definition(stmt, path)
        return paths
    if stmt_type == cs.TS_PY_EXPRESSION_STATEMENT:
        for path in paths:
            _eval_expression_statement(stmt, path)
        return paths
    if stmt_type == cs.TS_PY_DELETE_STATEMENT:
        for path in paths:
            for child in stmt.named_children:
                _tombstone_target_names(child, path)
        return paths
    if stmt_type == cs.TS_PY_TYPE_ALIAS_STATEMENT:
        left = stmt.child_by_field_name(cs.TS_FIELD_LEFT)
        for path in paths:
            _tombstone_target_names(left, path)
        return paths
    return _eval_compound_statement(stmt, paths, ctx, aborts)


def _eval_compound_statement(
    stmt: Node,
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    handler = _COMPOUND_HANDLERS.get(stmt.type)
    if handler is not None:
        return handler(stmt, paths, ctx, aborts)
    for path in paths:
        _tombstone_walrus(stmt, path)
    return paths


def _eval_definition(stmt: Node, state: RuntimePath) -> None:
    definition = stmt
    if stmt.type == cs.TS_PY_DECORATED_DEFINITION:
        for child in stmt.named_children:
            if child.type == cs.TS_PY_DECORATOR:
                _tombstone_walrus(child, state)
        definition = stmt.child_by_field_name(cs.FIELD_DEFINITION) or stmt
    _tombstone(
        state, safe_decode_text(definition.child_by_field_name(cs.TS_FIELD_NAME))
    )


def _eval_expression_statement(stmt: Node, state: RuntimePath) -> None:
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
    target: Node, resolved: RuntimeBindingValue | None, state: RuntimePath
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


def _eval_assignment(assignment: Node, state: RuntimePath) -> None:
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


def _eval_unpacking_assignment(left: Node, rhs: Node, state: RuntimePath) -> None:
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


def _wildcard_after_name(
    name: str, state: Mapping[str, RuntimeBindingValue]
) -> tuple[bool, bool]:
    """Return `(has_star_after, has_opaque_star_after)` for `name` in `state`."""
    seen_name = False
    name_present = name in state
    has_star = False
    has_opaque = False
    for key in state:
        if key == name:
            seen_name = True
            has_star = False
            has_opaque = False
            continue
        if (seen_name or not name_present) and key.startswith(cs.GLOB_ALL):
            has_star = True
            if key == OPAQUE_STAR:
                has_opaque = True
    return has_star, has_opaque


def _resolve_identifier_rhs(
    name: str, state: Mapping[str, RuntimeBindingValue]
) -> RuntimeBindingValue | None:
    has_star, has_opaque = _wildcard_after_name(name, state)
    if has_opaque:
        return None
    if has_star:
        return DeferredRuntimeBinding(tuple(state.items()), name)
    return state.get(name) or None


def _resolve_attribute_rhs(
    obj_name: str, attr: str, state: Mapping[str, RuntimeBindingValue]
) -> RuntimeBindingValue | None:
    base = _resolve_identifier_rhs(obj_name, state)
    if not base:
        return None
    if isinstance(base, str):
        return f"{base}{cs.SEPARATOR_DOT}{attr}"
    chained_attr = f"{base.attr}{cs.SEPARATOR_DOT}{attr}" if base.attr else attr
    return DeferredRuntimeBinding(base.snapshot, base.name, chained_attr)


def _resolve_alias_rhs(
    rhs: Node | None, state: Mapping[str, RuntimeBindingValue]
) -> RuntimeBindingValue | None:
    val = unparenthesized(rhs)
    if val is None:
        return None
    if val.type == cs.TS_PY_IDENTIFIER:
        name = safe_decode_text(val)
        return _resolve_identifier_rhs(name, state) if name else None
    if val.type != cs.TS_PY_ATTRIBUTE:
        return None
    obj = unparenthesized(val.child_by_field_name(cs.FIELD_OBJECT))
    attr = safe_decode_text(val.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE))
    if obj is None or obj.type != cs.TS_PY_IDENTIFIER or not attr:
        return None
    obj_name = safe_decode_text(obj)
    return _resolve_attribute_rhs(obj_name, attr, state) if obj_name else None


def _tombstone_target_names(node: Node | None, state: RuntimePath) -> None:
    if node is None:
        return
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_IDENTIFIER:
            _tombstone(state, safe_decode_text(current))
        elif current.type in _TARGET_CONTAINERS:
            stack.extend(current.named_children)


def _tombstone_walrus(node: Node | None, state: RuntimePath) -> None:
    if node is None or node.named_child_count == 0:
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


def _eval_if_statement(
    stmt: Node,
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    arms = _runtime_if_arms(stmt, ctx)
    if not arms:
        return paths
    if len(arms) == 1 and arms[0][2]:
        return _eval_block(arms[0][1], paths, ctx, aborts)
    before = _clone_paths(paths)
    outcomes: list[RuntimePath] = []
    for cond, body, is_guaranteed in arms:
        if not is_guaranteed:
            for path in before:
                _tombstone_walrus(cond, path)
        outcomes.extend(_eval_block(body, _clone_paths(before), ctx, aborts))
    if not arms[-1][2]:
        outcomes.extend(_clone_paths(before))
    return _merge_paths(outcomes)


def _eval_try_statement(
    stmt: Node,
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    before = _clone_paths(paths)
    body = stmt.child_by_field_name(cs.FIELD_BODY)
    excepts = [ch for ch in stmt.named_children if ch.type == cs.TS_PY_EXCEPT_CLAUSE]
    else_clause = next(
        (ch for ch in stmt.named_children if ch.type == cs.TS_PY_ELSE_CLAUSE), None
    )
    finally_clause = next(
        (ch for ch in stmt.named_children if ch.type == cs.TS_PY_FINALLY_CLAUSE), None
    )

    try_aborts: list[RuntimePath] = []
    normal_paths = _eval_block(body, _clone_paths(before), ctx, try_aborts)
    exc_entry = _merge_paths(try_aborts or before)

    outcomes: list[RuntimePath] = []
    if normal_paths:
        else_body = _child_block(else_clause)
        outcomes.extend(_eval_block(else_body, normal_paths, ctx, aborts))

    for clause in excepts:
        exc_paths = _clone_paths(exc_entry)
        for path in exc_paths:
            _tombstone_except_alias(clause, path)
        outcomes.extend(_eval_block(_child_block(clause), exc_paths, ctx, aborts))

    if not excepts and aborts is not None:
        aborts.extend(_clone_paths(exc_entry))

    joined = _merge_paths(outcomes)
    return _eval_block(_child_block(finally_clause), joined, ctx, aborts)


def _tombstone_except_alias(clause: Node, state: RuntimePath) -> None:
    value = clause.child_by_field_name(cs.FIELD_VALUE)
    if value is not None and value.type == cs.TS_PY_AS_PATTERN:
        _tombstone_target_names(value.child_by_field_name(cs.FIELD_ALIAS), state)


def _with_item_expr(item: Node) -> Node | None:
    value = item.child_by_field_name(cs.FIELD_VALUE)
    if value is None:
        return None
    if value.type == cs.TS_PY_AS_PATTERN:
        return next(
            (
                child
                for child in value.named_children
                if child.type != cs.TS_PY_AS_PATTERN_TARGET
            ),
            None,
        )
    return value


def _is_suppress_call(
    expr: Node | None, state: Mapping[str, RuntimeBindingValue]
) -> bool:
    unwrapped = unparenthesized(expr)
    if unwrapped is None or unwrapped.type != cs.TS_PY_CALL:
        return False
    args = unwrapped.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or not args.named_children:
        return False
    target = _resolve_alias_rhs(unwrapped.child_by_field_name(cs.FIELD_FUNCTION), state)
    if target == _CONTEXTLIB_SUPPRESS:
        return True
    if not isinstance(target, DeferredRuntimeBinding):
        return False
    return (
        target.name == "suppress"
        and target.attr is None
        and any(key == _CONTEXTLIB_STAR for key, _ in target.snapshot)
    )


def _eval_with_header(stmt: Node, path: RuntimePath) -> bool:
    """Apply walrus/as-alias effects of `stmt`'s header; True if `contextlib.suppress`."""
    suppresses = False
    for child in stmt.named_children:
        if child.type == cs.TS_PY_BLOCK:
            continue
        items = (
            [node for node in child.named_children if node.type == "with_item"]
            if child.type == "with_clause"
            else [child]
        )
        for item in items:
            _tombstone_walrus(item, path)
            if _is_suppress_call(_with_item_expr(item), path):
                suppresses = True
            _tombstone_with_aliases(item, path)
    return suppresses


def _eval_with_statement(
    stmt: Node,
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    body = stmt.child_by_field_name(cs.FIELD_BODY)
    plain: list[RuntimePath] = []
    suppressing: list[RuntimePath] = []
    for path in paths:
        if _eval_with_header(stmt, path):
            suppressing.append(path)
        else:
            plain.append(path)

    outcomes: list[RuntimePath] = []
    if plain:
        outcomes.extend(_eval_block(body, plain, ctx, aborts))
    if suppressing:
        suppress_aborts: list[RuntimePath] = []
        normal = _eval_block(body, _clone_paths(suppressing), ctx, suppress_aborts)
        if aborts is not None:
            aborts.extend(_clone_paths(suppress_aborts))
        outcomes.extend(normal)
        outcomes.extend(suppress_aborts or suppressing)
    return _merge_paths(outcomes)


def _tombstone_with_aliases(node: Node, state: RuntimePath) -> None:
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_AS_PATTERN:
            _tombstone_target_names(current.child_by_field_name(cs.FIELD_ALIAS), state)
        elif current.type not in _SCOPED_NODES:
            stack.extend(current.named_children)


def _eval_loop_statement(
    stmt: Node,
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    header = (
        stmt.child_by_field_name(cs.TS_FIELD_RIGHT)
        if stmt.type == cs.TS_PY_FOR_STATEMENT
        else stmt.child_by_field_name(cs.TS_FIELD_CONDITION)
    )
    for path in paths:
        _tombstone_walrus(header, path)
    before = _clone_paths(paths)
    loop_paths = _clone_paths(before)
    if stmt.type == cs.TS_PY_FOR_STATEMENT:
        target = stmt.child_by_field_name(cs.TS_FIELD_LEFT)
        for path in loop_paths:
            _tombstone_target_names(target, path)
    loop_paths = _eval_block(
        stmt.child_by_field_name(cs.FIELD_BODY), loop_paths, ctx, aborts
    )
    outcomes = [*_clone_paths(before), *loop_paths]
    else_clause = next(
        (ch for ch in stmt.named_children if ch.type == cs.TS_PY_ELSE_CLAUSE), None
    )
    if else_clause is not None:
        else_body = else_clause.child_by_field_name(cs.FIELD_BODY)
        outcomes.extend(_eval_block(else_body, _clone_paths(before), ctx, aborts))
        outcomes.extend(_eval_block(else_body, _clone_paths(loop_paths), ctx, aborts))
    return _merge_paths(outcomes)


def _eval_match_statement(
    stmt: Node,
    paths: list[RuntimePath],
    ctx: _EvalCtx,
    aborts: list[RuntimePath] | None,
) -> list[RuntimePath]:
    from .py.patterns import case_always_matches

    subject = stmt.child_by_field_name(cs.FIELD_SUBJECT)
    for path in paths:
        _tombstone_walrus(subject, path)
    body = stmt.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return paths
    before = _clone_paths(paths)
    outcomes: list[RuntimePath] = []
    exhaustive = False
    for arm in body.named_children:
        if arm.type != cs.TS_PY_CASE_CLAUSE:
            continue
        arm_paths = _clone_paths(before)
        for path in arm_paths:
            _tombstone_case_captures(arm, path)
        consequence = arm.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)
        outcomes.extend(_eval_block(consequence, arm_paths, ctx, aborts))
        if case_always_matches(arm):
            exhaustive = True
            break
    if not exhaustive:
        outcomes.extend(_clone_paths(before))
    return _merge_paths(outcomes)


def _tombstone_case_captures(arm: Node, state: RuntimePath) -> None:
    stack = [
        child for child in arm.named_children if child.type == cs.TS_PY_CASE_PATTERN
    ]
    while stack:
        _step_case_pattern_node(stack.pop(), state, stack)


def _step_case_pattern_node(
    current: Node, state: RuntimePath, stack: list[Node]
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


_PathSignature = tuple[tuple[str, ...], tuple[tuple[str, int], ...]]


def _path_signature(path: RuntimePath) -> _PathSignature:
    stars = tuple(key for key in path if key.startswith(cs.GLOB_ALL))
    if not stars:
        return (), ()
    epoch = 0
    pre_star: list[tuple[str, int]] = []
    for key in path:
        if key.startswith(cs.GLOB_ALL):
            epoch += 1
        elif epoch < len(stars):
            pre_star.append((key, epoch))
    pre_star.sort()
    return stars, tuple(pre_star)


def _joined_binding(key: str, states: Sequence[RuntimePath]) -> RuntimeBindingValue:
    first = states[0].get(key)
    if first and all(branch.get(key) == first for branch in states[1:]):
        return first
    return _UNKNOWN


def _join_same_signature(
    sig: _PathSignature, states: Sequence[RuntimePath]
) -> RuntimePath:
    if len(states) == 1:
        return dict(states[0])
    stars, pre_star = sig
    if not stars:
        keys = sorted({key for state in states for key in state})
        return {key: _joined_binding(key, states) for key in keys}

    by_epoch: list[list[str]] = [[] for _ in range(len(stars) + 1)]
    for key, epoch in pre_star:
        by_epoch[epoch].append(key)
    pre_keys = {key for key, _ in pre_star}
    star_set = set(stars)
    post_keys = sorted(
        {
            key
            for state in states
            for key in state
            if key not in star_set and key not in pre_keys
        }
    )
    by_epoch[len(stars)].extend(post_keys)

    joined: RuntimePath = {}
    for idx, star_key in enumerate(stars):
        for key in by_epoch[idx]:
            joined[key] = _joined_binding(key, states)
        joined[star_key] = states[0][star_key]
    for key in by_epoch[len(stars)]:
        joined[key] = _joined_binding(key, states)
    return joined


def _post_star_keys(path: RuntimePath) -> set[str]:
    post: list[str] = []
    for key in path:
        if key.startswith(cs.GLOB_ALL):
            post.clear()
        else:
            post.append(key)
    return set(post)


def _collapse_conservative(paths: Sequence[RuntimePath]) -> RuntimePath:
    """Sound single-path fallback when path count exceeds `_MAX_LIVE_PATHS`."""
    all_keys = sorted(
        {key for path in paths for key in path if not key.startswith(cs.GLOB_ALL)}
    )
    shared_post = (
        set.intersection(*(_post_star_keys(path) for path in paths)) if paths else set()
    )
    has_any_star = any(key.startswith(cs.GLOB_ALL) for path in paths for key in path)
    collapsed: RuntimePath = {}
    if has_any_star:
        collapsed[OPAQUE_STAR] = _UNKNOWN
    for key in all_keys:
        if key in shared_post:
            collapsed[key] = _joined_binding(key, paths)
        else:
            collapsed[key] = _UNKNOWN
    return collapsed


def _merge_paths(paths: Sequence[RuntimePath]) -> list[RuntimePath]:
    if not paths:
        return []
    if len(paths) == 1:
        return [paths[0]]
    if len(paths) == 2 and paths[0] == paths[1] and tuple(paths[0]) == tuple(paths[1]):
        return [paths[0]]
    grouped: dict[_PathSignature, list[RuntimePath]] = {}
    for path in paths:
        grouped.setdefault(_path_signature(path), []).append(path)
    merged = [_join_same_signature(sig, group) for sig, group in grouped.items()]
    if len(merged) > _MAX_LIVE_PATHS:
        return [_collapse_conservative(merged)]
    return merged


_COMPOUND_HANDLERS: Mapping[
    str,
    Callable[
        [Node, list[RuntimePath], _EvalCtx, list[RuntimePath] | None],
        list[RuntimePath],
    ],
] = {
    cs.TS_PY_IF_STATEMENT: _eval_if_statement,
    cs.TS_PY_TRY_STATEMENT: _eval_try_statement,
    cs.TS_PY_WITH_STATEMENT: _eval_with_statement,
    cs.TS_PY_FOR_STATEMENT: _eval_loop_statement,
    cs.TS_PY_WHILE_STATEMENT: _eval_loop_statement,
    cs.TS_PY_MATCH_STATEMENT: _eval_match_statement,
}
