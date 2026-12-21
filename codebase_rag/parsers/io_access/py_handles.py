"""Python resource handles: which names hold a file, database or socket
handle, and what a method called on one does to its resource.

Shared by the I/O walk (READS_FROM / WRITES_TO) and the flow walk (FLOWS_TO),
so a handle the one sees is the handle the other sees (issue #2751).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from .constants import (
    DYNAMIC_TARGET,
    PY_SCOPE_BOUNDARIES,
    SQL_READ_KEYWORDS,
    SQL_WRITE_KEYWORDS,
    IODirection,
    ResourceKind,
)
from .descriptor import LanguageDescriptor
from .extract import (
    call_name,
    keyword_value,
    literal_target,
    python_locally_assigned_names,
    python_name_shadowed_at,
    registry_match,
    scope_seed_nodes,
)
from .models import HandleBinding, HandleConstructor, IOSink
from .registry import IO_HANDLE_DERIVES, IO_HANDLE_METHODS, PY_STD_STREAMS

# The branches of an if statement: its own block, each elif, the else.
_PY_IF_BRANCHES = frozenset(
    {cs.TS_PY_BLOCK, cs.TS_PY_ELIF_CLAUSE, cs.TS_PY_ELSE_CLAUSE}
)
# Statements whose body may not run, so a rebinding inside one leaves the
# name's earlier binding possibly in place.
_PY_BRANCHING = frozenset(
    {
        cs.TS_PY_IF_STATEMENT,
        cs.TS_PY_FOR_STATEMENT,
        cs.TS_PY_WHILE_STATEMENT,
        cs.TS_PY_TRY_STATEMENT,
        cs.TS_PY_MATCH_STATEMENT,
    }
)
PY_COMPREHENSIONS = frozenset(
    {
        cs.TS_PY_LIST_COMPREHENSION,
        cs.TS_PY_SET_COMPREHENSION,
        cs.TS_PY_DICTIONARY_COMPREHENSION,
        cs.TS_PY_GENERATOR_EXPRESSION,
    }
)
# Where the expression a walrus sits in ends: a statement, or a body.
PY_WALRUS_SCOPE_STOPS = frozenset(
    {
        cs.TS_PY_EXPRESSION_STATEMENT,
        cs.TS_PY_IF_STATEMENT,
        cs.TS_PY_ELIF_CLAUSE,
        cs.TS_PY_WHILE_STATEMENT,
        cs.TS_PY_FOR_STATEMENT,
        cs.TS_PY_RETURN_STATEMENT,
        cs.TS_PY_BLOCK,
        cs.TS_PY_MODULE,
    }
)


def python_walrus_may_not_run(node: Node) -> bool:
    """Whether a walrus expression sits inside an operand that may be skipped."""
    # A walrus in the right operand of `and`/`or`, an arm of `x if c else
    # y`, a comprehension, a chained comparison past its first link or an
    # assert runs only on some paths of its statement.
    child, parent = node, node.parent
    while parent is not None and parent.type not in PY_WALRUS_SCOPE_STOPS:
        if _py_may_skip_operand(parent, child):
            return True
        child, parent = parent, parent.parent
    return False


def _py_may_skip_operand(parent: Node, child: Node) -> bool:
    if parent.type in PY_COMPREHENSIONS or parent.type == cs.TS_PY_ASSERT_STATEMENT:
        # An assert's message runs only when its test fails, and `python -O`
        # drops the whole statement.
        return True
    if parent.type == cs.TS_PY_BOOLEAN_OPERATOR:
        right = parent.child_by_field_name(cs.TS_FIELD_RIGHT)
        return right is not None and right.id == child.id
    if parent.type == cs.TS_PY_CONDITIONAL_EXPRESSION:
        # Named children are [consequence, condition, alternative].
        values = parent.named_children
        return len(values) > 1 and values[1].id != child.id
    if parent.type == cs.TS_PY_COMPARISON_OPERATOR:
        # `a < b < (t := c)` stops at the first false link, so only the
        # first two operands always run.
        links = parent.children_by_field_name(cs.TS_FIELD_OPERATORS)
        return sum(op.start_byte < child.start_byte for op in links) > 1
    return False


def python_in_lambda_body(node: Node) -> bool:
    """Whether `node` sits inside a lambda body (its own scope) rather than defaults."""
    # A lambda's body runs, with names of its own, only when the lambda is
    # called; its defaults run where it is defined.
    child, parent = node, node.parent
    while parent is not None and parent.type not in PY_WALRUS_SCOPE_STOPS:
        if parent.type == cs.TS_PY_LAMBDA:
            body = parent.child_by_field_name(cs.FIELD_BODY)
            if body is not None and body.id == child.id:
                return True
        child, parent = parent, parent.parent
    return False


def python_bound_target(node: Node) -> Node | None:
    """The target of an assignment, a walrus or a `with ... as f` alias."""
    if node.type == cs.TS_PY_NAMED_EXPRESSION:
        return node.child_by_field_name(cs.TS_FIELD_NAME)
    if node.type == cs.TS_PY_ASSIGNMENT:
        return node.child_by_field_name(cs.TS_FIELD_LEFT)
    if node.type == cs.TS_PY_AS_PATTERN:
        alias = next(
            (c for c in node.children if c.type == cs.TS_PY_AS_PATTERN_TARGET),
            None,
        )
        return alias.children[0] if alias and alias.children else None
    return None


def _py_binding_pair(node: Node) -> tuple[str, Node] | None:
    if node.type == cs.TS_PY_ASSIGNMENT:
        call = node.child_by_field_name(cs.TS_FIELD_RIGHT)
    elif node.type == cs.TS_PY_NAMED_EXPRESSION:
        call = node.child_by_field_name(cs.FIELD_VALUE)
    elif node.type == cs.TS_PY_AS_PATTERN:
        call = next((c for c in node.children if c.type == cs.TS_PY_CALL), None)
    else:
        return None
    target = python_bound_target(node)
    if (
        target is None
        or call is None
        or target.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE)
        or call.type != cs.TS_PY_CALL
        or target.text is None
    ):
        return None
    return target.text.decode(cs.ENCODING_UTF8), call


def python_binding_from_node(
    node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
    handles: dict[str, HandleBinding],
) -> tuple[str, HandleBinding] | None:
    # Bind both `f = open(...)` and `with open(...) as f:`; attribute targets
    # keep their dotted key (`self.f`) so `self.f.write(...)` resolves.
    pair = _py_binding_pair(node)
    if pair is None:
        return None
    return _python_call_binding(
        pair, call_name(pair[1]), import_map, ctor_by_name, handles
    )


def _python_call_binding(
    pair: tuple[str, Node],
    raw: str | None,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
    handles: dict[str, HandleBinding] | None = None,
) -> tuple[str, HandleBinding] | None:
    target_name, call = pair
    ctor = registry_match(ctor_by_name, raw, import_map)
    if ctor is None:
        if not handles:
            return None
        derived = _derived_python_binding(raw, handles)
        return None if derived is None else (target_name, derived)
    identity = literal_target(call, ctor.target_arg, ctor.target_kw)
    return target_name, HandleBinding(kind=ctor.kind, identity=identity)


def inline_python_handle(
    call_node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
) -> HandleBinding | None:
    # The handle a method is called on when the receiver is the constructor
    # call itself (`Path("/x").read_text()`, `open(p).read()`, issue #2778):
    # the binding the bound form `p = Path("/x")` would have made.
    fn = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if fn is None or fn.type != cs.TS_PY_ATTRIBUTE:
        return None
    receiver = fn.child_by_field_name(cs.FIELD_OBJECT)
    if receiver is None or receiver.type != cs.TS_PY_CALL:
        return None
    ctor = registry_match(ctor_by_name, call_name(receiver), import_map)
    if ctor is None:
        return None
    identity = literal_target(receiver, ctor.target_arg, ctor.target_kw)
    return HandleBinding(kind=ctor.kind, identity=identity)


def _derived_python_binding(
    raw: str | None, handles: dict[str, HandleBinding]
) -> HandleBinding | None:
    if raw is None:
        return None
    receiver, sep, method = raw.rpartition(cs.SEPARATOR_DOT)
    if not sep:
        return None
    parent = handles.get(receiver)
    if parent is None or method not in IO_HANDLE_DERIVES.get(parent.kind, frozenset()):
        return None
    return parent


def python_bindings_from_node(
    node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
    handles: Mapping[str, Collection[HandleBinding]],
) -> tuple[str, frozenset[HandleBinding]] | None:
    pair = _py_binding_pair(node)
    if pair is None:
        return None
    target_name, call = pair
    raw = call_name(call)
    # Reuse constructor bindings, including client-specific metadata. Only
    # a derived handle can have multiple parents after two branches meet.
    if direct := _python_call_binding(pair, raw, import_map, ctor_by_name):
        name, binding = direct
        return name, frozenset({binding})
    if raw is None:
        return None
    receiver, sep, method = raw.rpartition(cs.SEPARATOR_DOT)
    if not sep:
        return None
    derived = frozenset(
        parent
        for parent in handles.get(receiver, ())
        if method in IO_HANDLE_DERIVES.get(parent.kind, frozenset())
    )
    return None if not derived else (target_name, derived)


def _collect_inherited_python_handles(
    caller_node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
) -> dict[str, dict[HandleBinding, None]]:
    # Walk enclosing scopes innermost-first so nearer bindings shadow outer ones.
    # Nearest class contributes `self.<attr>` handles; enclosing functions/module
    # contribute own-body bindings (nested scopes pruned).
    handles: dict[str, dict[HandleBinding, None]] = {}
    shadowed: set[str] = set()
    class_scanned = False
    node = caller_node.parent
    while node is not None:
        if node.type == cs.TS_PY_CLASS_DEFINITION:
            if not class_scanned:
                class_scanned = True
                _collect_self_attr_handles(node, import_map, ctor_by_name, handles)
        elif node.type in (cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_MODULE):
            _collect_scope_var_handles(
                node, import_map, ctor_by_name, handles, shadowed
            )
            if node.type == cs.TS_PY_FUNCTION_DEFINITION:
                shadowed |= python_locally_assigned_names(node)
        node = node.parent
    return handles


def inherited_python_handle_sets(
    caller_node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
) -> dict[str, frozenset[HandleBinding]]:
    return {
        name: frozenset(bindings)
        for name, bindings in _collect_inherited_python_handles(
            caller_node, import_map, ctor_by_name
        ).items()
        if bindings
    }


def inherited_python_handles(
    caller_node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
) -> dict[str, HandleBinding]:
    return {
        name: next(iter(bindings))
        for name, bindings in _collect_inherited_python_handles(
            caller_node, import_map, ctor_by_name
        ).items()
        if bindings
    }


def _collect_scope_var_handles(
    scope_node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
    handles: dict[str, dict[HandleBinding, None]],
    shadowed: set[str],
) -> None:
    # Reverse source-order own-body walk so an unconditional binding decides
    # each name: an unconditional non-handle rebind (`f = None`) kills an
    # earlier handle, whereas a branched or skippable walrus binding keeps
    # earlier bindings alive alongside any new handle it may install.
    decided: set[str] = set()
    stack = list(scope_seed_nodes(scope_node))
    while stack:
        node = stack.pop()
        if node.type in PY_SCOPE_BOUNDARIES:
            continue
        if node.type == cs.TS_PY_LAMBDA:
            if (params := node.child_by_field_name(cs.FIELD_PARAMETERS)) is not None:
                stack.append(params)
            continue
        stack.extend(node.children)
        target = python_bound_target(node)
        if target is None or target.text is None or _annotates_only(node):
            continue
        name = target.text.decode(cs.ENCODING_UTF8)
        if name in decided or name in shadowed:
            continue
        bound = python_bindings_from_node(node, import_map, ctor_by_name, handles)
        if bound is not None:
            handles.setdefault(name, {}).update(dict.fromkeys(bound[1]))
        if not python_binding_is_conditional(node, scope_node):
            decided.add(name)


def _annotates_only(node: Node) -> bool:
    # Bare annotations (`f: TextIO`) bind nothing, leaving any held handle intact.
    return (
        node.type == cs.TS_PY_ASSIGNMENT
        and node.child_by_field_name(cs.TS_FIELD_RIGHT) is None
    )


_PY_BRANCH_HEADERS: dict[str, str] = {
    cs.TS_PY_IF_STATEMENT: cs.TS_FIELD_CONDITION,
    cs.TS_PY_WHILE_STATEMENT: cs.TS_FIELD_CONDITION,
    cs.TS_PY_FOR_STATEMENT: cs.TS_FIELD_RIGHT,
    cs.TS_PY_MATCH_STATEMENT: cs.FIELD_SUBJECT,
}


def python_binding_is_conditional(node: Node, scope_node: Node) -> bool:
    if node.type == cs.TS_PY_NAMED_EXPRESSION and python_walrus_may_not_run(node):
        return True
    child, parent = node, node.parent
    while parent is not None and parent != scope_node:
        if parent.type in _PY_BRANCHING:
            if (
                parent.type == cs.TS_PY_TRY_STATEMENT
                and child.type == cs.TS_PY_FINALLY_CLAUSE
            ):
                child, parent = parent, parent.parent
                continue
            header_field = _PY_BRANCH_HEADERS.get(parent.type)
            header = (
                parent.child_by_field_name(header_field)
                if header_field is not None
                else None
            )
            if header is None or header.id != child.id:
                return True
        child, parent = parent, parent.parent
    return False


def _collect_self_attr_handles(
    class_node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
    handles: dict[str, dict[HandleBinding, None]],
) -> None:
    # `self.<attr> = <constructor>()` bindings anywhere in the class body
    # (descending method bodies, since __init__ is the usual site); nested
    # classes are skipped because their `self` is a different object.
    stack = list(scope_seed_nodes(class_node))
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_CLASS_DEFINITION:
            continue
        bound = python_bindings_from_node(node, import_map, ctor_by_name, handles)
        if bound is not None and bound[0].startswith(cs.PY_SELF_PREFIX):
            handles.setdefault(bound[0], dict.fromkeys(bound[1]))
        stack.extend(node.children)


def _python_scope(node: Node) -> Node | None:
    scope = node.parent
    while scope is not None and scope.type not in (
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_MODULE,
    ):
        scope = scope.parent
    return scope


_TS_PY_EXCEPT_GROUP_CLAUSE = "except_group_clause"
_PY_EXCEPT_CLAUSES = frozenset({cs.TS_PY_EXCEPT_CLAUSE, _TS_PY_EXCEPT_GROUP_CLAUSE})


def _is_py_except_group(node: Node) -> bool:
    return node.type == _TS_PY_EXCEPT_GROUP_CLAUSE or any(
        child.type == "*" for child in node.children
    )


class _StreamWalkCtx(NamedTuple):
    target: Node
    import_map: dict[str, str]
    ctor_by_name: dict[str, HandleConstructor]


class _StreamState(NamedTuple):
    handles: dict[str, frozenset[HandleBinding]]
    unset: set[str]

    def copy(self) -> _StreamState:
        return _StreamState(dict(self.handles), set(self.unset))


def _merge_stream_states(target: _StreamState, branches: list[_StreamState]) -> None:
    keys = {name for branch in branches for name in branch.handles}
    merged_handles = {
        name: merged
        for name in keys
        if (
            merged := frozenset[HandleBinding]().union(
                *(branch.handles.get(name, frozenset()) for branch in branches)
            )
        )
    }
    merged_unset = set[str]().union(*(branch.unset for branch in branches))
    target.handles.clear()
    target.handles.update(merged_handles)
    target.unset.clear()
    target.unset.update(merged_unset)


def _apply_stream_node(current: Node, ctx: _StreamWalkCtx, state: _StreamState) -> None:
    bound = python_bindings_from_node(
        current, ctx.import_map, ctx.ctor_by_name, state.handles
    )
    if bound is not None:
        name, bindings = bound
        if current.type == cs.TS_PY_NAMED_EXPRESSION and python_walrus_may_not_run(
            current
        ):
            state.handles[name] = state.handles.get(name, frozenset()) | bindings
        else:
            state.handles[name] = bindings
            state.unset.discard(name)
        return
    if (rebound := _rebound_name(current)) is not None:
        name, to_none = rebound
        state.handles.pop(name, None)
        if to_none:
            state.unset.add(name)
        else:
            state.unset.discard(name)


def _walk_stream_if(if_node: Node, ctx: _StreamWalkCtx, state: _StreamState) -> None:
    if (cond := if_node.child_by_field_name(cs.TS_FIELD_CONDITION)) is not None:
        _walk_stream_nodes([cond], ctx, state)
    fallthrough = state.copy()
    arms: list[_StreamState] = []
    if (body := if_node.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)) is not None:
        arm = fallthrough.copy()
        _walk_stream_nodes([body], ctx, arm)
        arms.append(arm)
    has_else = False
    for child in if_node.named_children:
        if child.type == cs.TS_PY_ELIF_CLAUSE:
            if (ec := child.child_by_field_name(cs.TS_FIELD_CONDITION)) is not None:
                _walk_stream_nodes([ec], ctx, fallthrough)
            arm = fallthrough.copy()
            if (eb := child.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)) is not None:
                _walk_stream_nodes([eb], ctx, arm)
            arms.append(arm)
        elif child.type == cs.TS_PY_ELSE_CLAUSE:
            has_else = True
            arm = fallthrough.copy()
            _walk_stream_nodes([child], ctx, arm)
            arms.append(arm)
    if not has_else:
        arms.append(fallthrough)
    _merge_stream_states(state, arms)


def _walk_stream_try(
    try_node: Node,
    ctx: _StreamWalkCtx,
    state: _StreamState,
    *,
    run_finally: bool = True,
) -> None:
    before = state.copy()
    try_end = before.copy()
    if (body := try_node.child_by_field_name(cs.FIELD_BODY)) is not None:
        _walk_stream_nodes([body], ctx, try_end)
    except_entry = _StreamState({}, set())
    _merge_stream_states(except_entry, [before, try_end])
    normal_exit = try_end.copy()
    except_arms: list[_StreamState] = []
    finally_clause: Node | None = None
    for child in try_node.named_children:
        if child.type == cs.TS_PY_ELSE_CLAUSE:
            _walk_stream_nodes([child], ctx, normal_exit)
        elif child.type in _PY_EXCEPT_CLAUSES:
            arm = except_entry.copy()
            _walk_stream_nodes([child], ctx, arm)
            except_arms.append(arm)
            if _is_py_except_group(child):
                _merge_stream_states(except_entry, [except_entry, arm])
        elif child.type == cs.TS_PY_FINALLY_CLAUSE:
            finally_clause = child
    _merge_stream_states(state, [normal_exit, *except_arms])
    if run_finally and finally_clause is not None:
        _walk_stream_nodes([finally_clause], ctx, state)


def _walk_stream_enclosing_try(
    try_node: Node, ctx: _StreamWalkCtx, state: _StreamState
) -> None:
    target_byte = ctx.target.start_byte
    enclosing = next(
        (
            c
            for c in try_node.named_children
            if c.start_byte <= target_byte < c.end_byte
        ),
        None,
    )
    if enclosing is None:
        return
    if enclosing.type == cs.TS_PY_FINALLY_CLAUSE:
        _walk_stream_try(try_node, ctx, state, run_finally=False)
        _walk_stream_nodes([enclosing], ctx, state)
        return
    if enclosing.type in _PY_EXCEPT_CLAUSES:
        before = state.copy()
        try_end = before.copy()
        if (body := try_node.child_by_field_name(cs.FIELD_BODY)) is not None:
            _walk_stream_nodes([body], ctx, try_end)
        _merge_stream_states(state, [before, try_end])
        _walk_stream_nodes([enclosing], ctx, state)
        return
    if (body := try_node.child_by_field_name(cs.FIELD_BODY)) is not None:
        _walk_stream_nodes([body], ctx, state)
    if enclosing.type == cs.TS_PY_ELSE_CLAUSE:
        _walk_stream_nodes([enclosing], ctx, state)


def _is_irrefutable_case(case_node: Node) -> bool:
    if any(c.type == cs.TS_PY_IF_CLAUSE for c in case_node.named_children):
        return False
    patterns = [c for c in case_node.named_children if c.type == cs.TS_PY_CASE_PATTERN]
    if len(patterns) != 1:
        return False
    pat = patterns[0]
    if not pat.named_children:
        return pat.text == b"_"
    if len(pat.named_children) == 1:
        child = pat.named_children[0]
        return child.type == cs.TS_PY_DOTTED_NAME and len(child.named_children) == 1
    return False


def _walk_stream_match(
    match_node: Node, ctx: _StreamWalkCtx, state: _StreamState
) -> None:
    if (subject := match_node.child_by_field_name(cs.FIELD_SUBJECT)) is not None:
        _walk_stream_nodes([subject], ctx, state)
    before = state.copy()
    body = match_node.child_by_field_name(cs.FIELD_BODY)
    cases = (
        [c for c in body.named_children if c.type == cs.TS_PY_CASE_CLAUSE]
        if body is not None
        else []
    )
    arms: list[_StreamState] = []
    exhaustive = False
    for case in cases:
        arm = before.copy()
        _walk_stream_nodes([case], ctx, arm)
        arms.append(arm)
        if _is_irrefutable_case(case):
            exhaustive = True
    if not exhaustive:
        arms.append(before)
    _merge_stream_states(state, arms)


def _walk_stream_branch(node: Node, ctx: _StreamWalkCtx, state: _StreamState) -> None:
    if node.type == cs.TS_PY_IF_STATEMENT:
        _walk_stream_if(node, ctx, state)
        return
    if node.type == cs.TS_PY_TRY_STATEMENT:
        _walk_stream_try(node, ctx, state)
        return
    if node.type == cs.TS_PY_MATCH_STATEMENT:
        _walk_stream_match(node, ctx, state)
        return
    header_field = _PY_BRANCH_HEADERS.get(node.type)
    header = (
        node.child_by_field_name(header_field) if header_field is not None else None
    )
    if header is not None:
        _walk_stream_nodes([header], ctx, state)
    before = state.copy()
    arm = before.copy()
    rest = [c for c in node.children if header is None or c.id != header.id]
    _walk_stream_nodes(rest, ctx, arm)
    _merge_stream_states(state, [before, arm])


def _walk_stream_nodes(
    seeds: list[Node], ctx: _StreamWalkCtx, state: _StreamState
) -> None:
    # Walk the scope's own body up to `ctx.target.start_byte` in source order.
    # Completed branching statements merge each branch's exit bindings so
    # full-branch replacements drop prior handles; enclosing branches skip
    # sibling arms that cannot reach `ctx.target`.
    target_byte = ctx.target.start_byte
    stack: list[tuple[bool, Node]] = [(False, n) for n in reversed(seeds)]
    while stack:
        apply_after, current = stack.pop()
        if apply_after:
            _apply_stream_node(current, ctx, state)
            continue
        if current.type in PY_SCOPE_BOUNDARIES or current.start_byte >= target_byte:
            continue
        if current.type == cs.TS_PY_LAMBDA and current.end_byte <= target_byte:
            if (params := current.child_by_field_name(cs.FIELD_PARAMETERS)) is not None:
                stack.append((False, params))
            continue
        if current.end_byte <= target_byte:
            if current.type in _PY_BRANCHING:
                _walk_stream_branch(current, ctx, state)
                continue
            stack.append((True, current))
            children = current.children
        elif current.type == cs.TS_PY_TRY_STATEMENT:
            _walk_stream_enclosing_try(current, ctx, state)
            continue
        else:
            children = [
                c
                for c in current.children
                if not _sibling_branch(current, c, ctx.target)
            ]
        stack.extend((False, c) for c in reversed(children))


def _python_handles_before(
    scope: Node,
    node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
) -> tuple[dict[str, frozenset[HandleBinding]], set[str]]:
    # The handle bindings visible at `node`: the scope's own bindings that end
    # before `node`, in source order with branch-aware merges, over the
    # inherited ones, plus names rebound to `None`. A plain name assigned
    # anywhere in the scope is local to all of it, so its inherited binding is
    # dropped, as in the I/O walk. Rebinding a name to anything but a handle
    # drops its handle (`f = None` after `f = open(...)`).
    handles = inherited_python_handle_sets(scope, import_map, ctor_by_name)
    for name in python_locally_assigned_names(scope):
        if cs.SEPARATOR_DOT not in name:
            handles.pop(name, None)
    state = _StreamState(handles, set())
    ctx = _StreamWalkCtx(node, import_map, ctor_by_name)
    _walk_stream_nodes(scope_seed_nodes(scope), ctx, state)
    return state.handles, state.unset


def _sibling_branch(parent: Node, child: Node, node: Node) -> bool:
    # Whether `child` is a branch of `parent` (which holds `node`) other than
    # the one holding `node`.
    if child.start_byte <= node.start_byte < child.end_byte:
        return False
    if parent.type == cs.TS_PY_IF_STATEMENT:
        return child.type in _PY_IF_BRANCHES
    grand = parent.parent
    return (
        parent.type == cs.TS_PY_BLOCK
        and grand is not None
        and grand.type == cs.TS_PY_MATCH_STATEMENT
        and child.type == cs.TS_PY_CASE_CLAUSE
    )


def _rebound_name(node: Node) -> tuple[str, bool] | None:
    # The name or attribute an assignment or `with ... as` rebinds, and
    # whether it is rebound to `None`.
    if node.type == cs.TS_PY_ASSIGNMENT:
        target = node.child_by_field_name(cs.TS_FIELD_LEFT)
        value = node.child_by_field_name(cs.TS_FIELD_RIGHT)
    elif node.type == cs.TS_PY_AS_PATTERN:
        alias = next(
            (c for c in node.children if c.type == cs.TS_PY_AS_PATTERN_TARGET),
            None,
        )
        target = alias.children[0] if alias and alias.children else None
        value = None
    else:
        return None
    if (
        target is None
        or target.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE)
        or target.text is None
    ):
        return None
    to_none = value is not None and value.type == cs.TS_PY_NONE
    return target.text.decode(cs.ENCODING_UTF8), to_none


def python_stream_targets(
    call_node: Node,
    sink: IOSink,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
) -> tuple[tuple[ResourceKind, str], ...]:
    # Where a stream-parameterised sink writes (issue #2776): `print(x)` and
    # `print(x, file=None)` go to the sink's own stream, `file=sys.stderr` to
    # stderr, and `file=f` to every handle `f` may hold. A stream the walk
    # cannot name (a parameter, an attribute of an unknown object) yields ():
    # the write is real, but claiming stdout for it would be wrong. The
    # bindings are read only when the stream is not a standard one.
    default = sink.kind, literal_target(call_node, sink.target_arg, sink.target_kw)
    args = call_node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    stream = (
        None
        if args is None or sink.stream_kw is None
        else keyword_value(args, sink.stream_kw)
    )
    if stream is None or stream.type == cs.TS_PY_NONE:
        return (default,)
    scope = _python_scope(call_node)
    if stream.text is None or scope is None:
        return ()
    name = stream.text.decode(cs.ENCODING_UTF8)
    # A local of the same name (`err = open(...)` after `from sys import
    # stderr as err`) is not the standard stream.
    head = name.split(cs.SEPARATOR_DOT, 1)[0]
    std = registry_match(PY_STD_STREAMS, name, import_map)
    if std is not None and not python_name_shadowed_at(
        scope, head, call_node.start_byte
    ):
        return ((std, DYNAMIC_TARGET),)
    handles, unset = _python_handles_before(scope, call_node, import_map, ctor_by_name)
    targets = [
        (b.kind, b.identity)
        for b in sorted(
            handles.get(name, frozenset()),
            key=lambda b: (b.kind.value, b.identity),
        )
    ]
    if name in unset and default not in targets:
        targets.append(default)
    return tuple(targets)


def python_stream_target(
    call_node: Node,
    sink: IOSink,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
) -> tuple[ResourceKind, str] | None:
    targets = python_stream_targets(call_node, sink, import_map, ctor_by_name)
    return targets[0] if targets else None


def python_handle_access(
    call_node: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
    handles: dict[str, HandleBinding],
) -> tuple[HandleBinding, IODirection] | None:
    """The handle a method call acts on, and the direction of the call. The
    receiver is a bound handle (`f.read()`, `self.conn.execute(..)`), a
    constructor called inline (`open(p).read()`), or another access on a
    handle (`conn.execute("SELECT ..").fetchall()` reads the database)."""
    func = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if func is None or func.type != cs.TS_PY_ATTRIBUTE:
        return None
    method_node = func.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
    receiver = func.child_by_field_name(cs.FIELD_OBJECT)
    if method_node is None or method_node.text is None or receiver is None:
        return None
    binding = _receiver_binding(receiver, import_map, ctor_by_name, handles)
    if binding is None:
        return None
    method = method_node.text.decode(cs.ENCODING_UTF8)
    direction = IO_HANDLE_METHODS.get(binding.kind, {}).get(method)
    if direction is None:
        return None
    if binding.kind == ResourceKind.DATABASE and method.startswith("execute"):
        direction = sql_direction(call_node, direction)
    return binding, direction


def sql_direction(
    call_node: Node,
    fallback: IODirection,
    descriptor: LanguageDescriptor | None = None,
) -> IODirection:
    """The direction an `execute(sql)` call implies from its SQL verb."""
    # ponytail: first-keyword heuristic only; a full SQL parse is the
    # upgrade path if execute() direction precision ever matters.
    sql = literal_target(call_node, 0, descriptor=descriptor)
    if sql == DYNAMIC_TARGET:
        return fallback
    head = sql.strip().split(maxsplit=1)[0].upper() if sql.strip() else ""
    if head in SQL_READ_KEYWORDS:
        return IODirection.READ
    if head in SQL_WRITE_KEYWORDS:
        return IODirection.WRITE
    return fallback


def _receiver_binding(
    receiver: Node,
    import_map: dict[str, str],
    ctor_by_name: dict[str, HandleConstructor],
    handles: dict[str, HandleBinding],
) -> HandleBinding | None:
    if receiver.type in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
        if receiver.text is None:
            return None
        return handles.get(receiver.text.decode(cs.ENCODING_UTF8))
    if receiver.type != cs.TS_PY_CALL:
        return None
    ctor = registry_match(ctor_by_name, call_name(receiver), import_map)
    if ctor is not None:
        identity = literal_target(receiver, ctor.target_arg, ctor.target_kw)
        return HandleBinding(kind=ctor.kind, identity=identity)
    inner = python_handle_access(receiver, import_map, ctor_by_name, handles)
    return inner[0] if inner is not None else None
