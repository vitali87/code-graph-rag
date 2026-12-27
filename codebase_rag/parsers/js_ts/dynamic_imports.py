"""Lexical uses of a dynamic module namespace (#3161)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from .utils import js_ts_pattern_names

_WRITES = frozenset(
    {
        cs.TS_JS_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_UPDATE_EXPRESSION,
        cs.TS_JS_FOR_IN_STATEMENT,
    }
)
_RUNS_AGAIN = frozenset(
    {
        *cs.JS_TS_FUNCTION_NODES,
        cs.TS_JS_FOR_STATEMENT,
        cs.TS_JS_FOR_IN_STATEMENT,
        cs.TS_JS_WHILE_STATEMENT,
        cs.TS_DO_STATEMENT,
    }
)
# The functions holding the variables of the file being read, nested ones too.
_WRITE_INDEX_CACHE_SIZE = 64

Introduction = Callable[[Node, str], tuple[str, Node | None] | None]


class Access(NamedTuple):
    module: str | None
    export: str
    method: str | None


def _first(node: Node) -> Node | None:
    return next((n for n in node.named_children if n.type != cs.TS_COMMENT), None)


def _field(node: Node, field: str) -> str | None:
    value = node.child_by_field_name(field)
    return safe_decode_text(value) if value is not None else None


def _then(scope: Node) -> tuple[Node, Node] | None:
    args = scope.parent
    if args is None or args.type != cs.TS_ARGUMENTS or _first(args) != scope:
        return None
    call = args.parent
    if not call or not (member := call.child_by_field_name(cs.FIELD_FUNCTION)):
        return None
    if (
        member.type != cs.TS_MEMBER_EXPRESSION
        or _field(member, cs.FIELD_PROPERTY) != "then"
    ):
        return None
    receiver = member.child_by_field_name(cs.FIELD_OBJECT)
    param = scope.child_by_field_name(cs.FIELD_PARAMETER)
    if param is None and (params := scope.child_by_field_name(cs.FIELD_PARAMETERS)):
        param = _first(params)
    if param is not None and param.type in cs.JS_TS_TYPED_PARAMETER_TYPES:
        param = param.child_by_field_name(cs.FIELD_PATTERN)
    return (receiver, param) if receiver and param else None


def _export(pattern: Node, name: str, member: str | None) -> str | None:
    if pattern.type == cs.TS_IDENTIFIER and safe_decode_text(pattern) == name:
        return member
    if pattern.type != cs.TS_OBJECT_PATTERN or member is not None:
        return None
    for child in pattern.named_children:
        if (
            child.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN
            and safe_decode_text(child) == name
        ):
            return name
        if child.type == cs.TS_PAIR_PATTERN and _field(child, cs.FIELD_VALUE) == name:
            return _field(child, cs.FIELD_KEY)
    return None


def _owner(node: Node) -> Node:
    """The function `node` is, or runs in; the module's root for one in none."""
    while node.type not in cs.JS_TS_FUNCTION_NODES and node.parent is not None:
        node = node.parent
    return node


def _written_target(write: Node) -> Node | None:
    if write.type == cs.TS_JS_UPDATE_EXPRESSION:
        return write.child_by_field_name(cs.TS_JS_FIELD_ARGUMENT)
    if (
        write.type == cs.TS_JS_FOR_IN_STATEMENT
        and write.child_by_field_name(cs.FIELD_KIND) is not None
    ):
        return None
    return write.child_by_field_name(cs.FIELD_LEFT)


@lru_cache(maxsize=_WRITE_INDEX_CACHE_SIZE)
def _writes(owner: Node) -> Mapping[str, tuple[Node, ...]]:
    """The targets `owner` and the functions in it write each name through,
    in source order."""
    found: defaultdict[str, list[Node]] = defaultdict(list)
    stack = [owner]
    while stack:
        node = stack.pop()
        if node.type in _WRITES and (target := _written_target(node)) is not None:
            for name in js_ts_pattern_names(target):
                found[name].append(target)
        stack.extend(node.named_children)
    return {
        name: tuple(sorted(targets, key=lambda target: target.start_byte))
        for name, targets in found.items()
    }


def _always_ran(target: Node, around: set[int]) -> bool:
    """Whether `target = value` is a statement of a block in `around`."""
    write = target.parent
    return (
        write is not None
        and write.type == cs.TS_JS_ASSIGNMENT_EXPRESSION
        and target.type == cs.TS_IDENTIFIER
        and (statement := write.parent) is not None
        and statement.type == cs.TS_EXPRESSION_STATEMENT
        and statement.parent is not None
        and statement.parent.id in around
    )


def _held_at(
    read: Node, name: str, value: Node, introduction: Introduction
) -> tuple[Node, Node | None] | None:
    """The value `name`, declared with `value`, holds at `read`, and the
    target it was written through if not by its declaration.

    None where another write may have come between: one under a condition, or
    one that a loop or a function between the declaration and `read` can let
    run first."""
    owner = _owner(value)
    writes = [
        target
        for target in _writes(owner).get(name, ())
        if (found := introduction(target, name)) is not None and found[1] == value
    ]
    if not writes:
        return value, None
    if any(_owner(target).id != owner.id for target in writes):
        return None
    declared_in = value if value.id == owner.id else _block_of(value)
    around: set[int] = set()
    node = read.parent
    while node is not None and node.id != declared_in.id:
        if node.type in _RUNS_AGAIN:
            return None
        around.add(node.id)
        node = node.parent
    around.add(declared_in.id)
    before = [target for target in writes if target.start_byte < read.start_byte]
    if not before:
        return value, None
    last = before[-1]
    if not all(_always_ran(target, around) for target in before):
        return None
    held = last.parent.child_by_field_name(cs.FIELD_RIGHT) if last.parent else None
    return (held, last) if held is not None else None


def _block_of(value: Node) -> Node:
    """The block, or module, whose statement declares a variable as `value`."""
    declaration = value.parent.parent if value.parent else None
    holder = declaration.parent if declaration else None
    return holder if holder is not None else value


def _callee(call: Node) -> tuple[Node | None, str | None]:
    """What `call` calls, and the method it calls on an instance built from
    that (`new m.Chart().draw()`)."""
    if call.type == cs.TS_NEW_EXPRESSION:
        return call.child_by_field_name(cs.FIELD_CONSTRUCTOR), None
    callee = call.child_by_field_name(cs.FIELD_FUNCTION)
    if callee is not None and callee.type == cs.TS_MEMBER_EXPRESSION:
        receiver = callee.child_by_field_name(cs.FIELD_OBJECT)
        if receiver is not None and receiver.type == cs.TS_NEW_EXPRESSION:
            method = _field(callee, cs.FIELD_PROPERTY)
            return receiver.child_by_field_name(cs.FIELD_CONSTRUCTOR), method
    return callee, None


def _import_behind(
    value: Node, target: Node | None, read: Node
) -> tuple[Node, Node] | None:
    """The expression whose module `value` holds at `read`, and the pattern
    binding it: the declaration's own unless a write bound it at `target`."""
    if value.type in cs.JS_TS_FUNCTION_NODES:
        return _then(value)
    if value.type != cs.TS_AWAIT_EXPRESSION or value.parent is None:
        return None
    source = _first(value)
    pattern = target or value.parent.child_by_field_name(cs.FIELD_NAME)
    if source is None or pattern is None or source.end_byte > read.start_byte:
        return None
    return source, pattern


def _is_import(source: Node) -> bool:
    # `import('./a').then(...)` starts where its `import('./a')` does.
    callee = source.child_by_field_name(cs.FIELD_FUNCTION)
    return callee is not None and callee.type == cs.TS_JS_DYNAMIC_IMPORT


def access(
    call: Node,
    targets: Mapping[int, str | None],
    introduction: Introduction,
) -> Access | None:
    """Use the nearest declaration at this site. In particular two callbacks
    or two lazy branches can read different modules through the same name.
    """
    callee, method = _callee(call)
    member = None
    if callee is not None and callee.type == cs.TS_MEMBER_EXPRESSION:
        member = _field(callee, cs.FIELD_PROPERTY)
        callee = callee.child_by_field_name(cs.FIELD_OBJECT)
    if (
        callee is None
        or callee.type != cs.TS_IDENTIFIER
        or not (name := safe_decode_text(callee))
    ):
        return None
    intro = introduction(callee, name)
    if intro is None or intro[1] is None:
        return None
    held = _held_at(callee, name, intro[1], introduction)
    found = _import_behind(*held, callee) if held is not None else None
    if found is None:
        return None
    source, pattern = found
    if not _is_import(source) or source.start_byte not in targets:
        return None
    if not (export := _export(pattern, name, member)):
        return None
    return Access(targets[source.start_byte], export, method)
