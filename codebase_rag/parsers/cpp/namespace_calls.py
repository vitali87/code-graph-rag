"""Namespace paths a C++ call can name at its point of use."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from .utils import extract_namespace_path


class _Binding(NamedTuple):
    scope: tuple[str, ...]
    start: int
    end: int
    name: str | None  # A using-directive brings in a namespace, not a name.
    target: str


class Lookup(NamedTuple):
    name: str
    direct: tuple[str, ...]
    directives: tuple[tuple[str, ...], ...]
    qualified: bool
    missing_scope: bool


@lru_cache(maxsize=1)
def _bindings(root: Node) -> tuple[_Binding, ...]:
    # Keep only the current tree. A namespace can be reopened later in the
    # file, whereas a block declaration ends at its closing brace.
    found: list[_Binding] = []
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type not in (
            cs.TS_CPP_NAMESPACE_ALIAS_DEFINITION,
            cs.TS_CPP_USING_DECLARATION,
        ):
            pending.extend(node.named_children)
            continue
        parent = node.parent
        while parent is not None and parent.type not in (
            cs.CppNodeType.COMPOUND_STATEMENT,
            cs.CppNodeType.FIELD_DECLARATION_LIST,
        ):
            parent = parent.parent
        if parent is not None and parent.type == cs.CppNodeType.FIELD_DECLARATION_LIST:
            continue
        if not node.named_child_count:
            continue
        target = "".join((safe_decode_text(node.named_children[-1]) or "").split())
        if not target:
            continue
        name: str | None
        if node.type == cs.TS_CPP_NAMESPACE_ALIAS_DEFINITION:
            name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
            if not name:
                continue
        elif any(child.type == cs.CPP_KEYWORD_NAMESPACE for child in node.children):
            name = None
        else:
            name = target.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1]
        found.append(
            _Binding(
                tuple(extract_namespace_path(node)),
                node.end_byte,
                (parent or root).end_byte,
                name,
                target,
            )
        )
    return tuple(sorted(found, key=lambda b: (len(b.scope), b.start), reverse=True))


def _paths(
    written: str, scope: tuple[str, ...], position: int, bindings: tuple[_Binding, ...]
) -> tuple[str, ...]:
    # Each hop starts at the alias declaration. A later block-local alias
    # cannot change what an earlier alias meant.
    for _ in range(cs.CPP_MAX_ALIAS_HOPS):
        if written.startswith(cs.SEPARATOR_DOUBLE_COLON):
            scope = ()
            written = written.removeprefix(cs.SEPARATOR_DOUBLE_COLON)
        first, sep, rest = written.partition(cs.SEPARATOR_DOUBLE_COLON)
        binding = next(
            (
                b
                for b in bindings
                if b.name == first
                and b.start <= position < b.end
                and scope[: len(b.scope)] == b.scope
            ),
            None,
        )
        if binding is None:
            break
        written = binding.target + sep + rest
        scope, position = binding.scope, binding.start - 1
    name = written.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
    return tuple(
        cs.SEPARATOR_DOT.join((*scope[:depth], name))
        for depth in range(len(scope), -1, -1)
    )


def namespace_lookup(call: Node) -> Lookup | None:
    func = call.child_by_field_name(cs.FIELD_FUNCTION)
    if func is None:
        return None
    qualified = func.type == cs.CppNodeType.QUALIFIED_IDENTIFIER
    if not qualified and func.type not in (
        cs.TS_CPP_IDENTIFIER,
        cs.TS_CPP_TEMPLATE_FUNCTION,
    ):
        return None
    root = call
    while root.parent is not None:
        root = root.parent
    bindings = _bindings(root)
    if not qualified and not bindings:
        return None
    written = "".join((safe_decode_text(func) or "").split())
    if cs.CHAR_ANGLE_OPEN in written:
        # A template class qualifier is a member lookup.
        if cs.SEPARATOR_DOUBLE_COLON in written.partition(cs.CHAR_ANGLE_OPEN)[2]:
            return None
        written = written.partition(cs.CHAR_ANGLE_OPEN)[0]
    name = written.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1]
    scope = tuple(extract_namespace_path(call))
    visible = [
        b
        for b in bindings
        if b.start <= call.start_byte < b.end
        and scope[: len(b.scope)] == b.scope
        and (b.name is None or b.name == name)
    ]
    if not qualified and not visible:
        return None
    explicit = qualified or any(b.name == name for b in visible)
    direct = _paths(written, scope, call.start_byte, bindings)
    directives = (
        ()
        if written.startswith(cs.SEPARATOR_DOUBLE_COLON)
        else tuple(
            _paths(
                b.target + cs.SEPARATOR_DOUBLE_COLON + written,
                b.scope,
                b.start - 1,
                bindings,
            )
            for b in visible
            if b.name is None
        )
    )
    missing_scope = (
        qualified
        and not scope
        and root.has_error
        and not written.startswith(cs.SEPARATOR_DOUBLE_COLON)
    )
    return Lookup(name, direct, directives, explicit, missing_scope)
