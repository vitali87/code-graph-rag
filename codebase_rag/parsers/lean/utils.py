"""Names and scopes of Lean 4 declarations.

Two things in Lean's syntax are not in the tree where the other languages
keep them, and every Lean pass reads them through here so that the
definition and call passes agree on a name:

- A file is one flat run of commands. `namespace A` and `end A` are siblings
  of the declarations between them, so a declaration's namespace is whatever
  is open where it stands (`lean_scope_at`), not an ancestor.
- The grammar's identifier is narrower than Lean's: it has no subscripts
  (`h₁`) and few letter-like symbols (`𝒜`), and reads `beq_nil₂` as
  `beq_nil` and an error. A name is therefore read from the source text
  with Lean's own identifier rule, at the place the tree says a name is
  (`lean_name_at`).
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import decode_node_text

_DOTTED_NAME = re.compile(rf"\s*({cs.LEAN_DOTTED_NAME_PATTERN})")
# How far past a keyword a name is looked for: a name is on the keyword's
# line or the next, never a screen away.
_NAME_WINDOW = 512

# The keyword tokens a declaration opens with; its name follows the last.
_DECLARATION_KEYWORDS = frozenset(
    {
        cs.TS_LEAN_KW_DEF,
        cs.TS_LEAN_KW_THEOREM,
        cs.TS_LEAN_KW_LEMMA,
        cs.TS_LEAN_KW_ABBREV,
        cs.TS_LEAN_KW_INSTANCE,
        cs.TS_LEAN_KW_STRUCTURE,
        cs.TS_LEAN_KW_CLASS,
        cs.TS_LEAN_INDUCTIVE,
        cs.TS_LEAN_OPAQUE,
        cs.TS_LEAN_AXIOM,
        cs.TS_LEAN_CONSTANT,
    }
)
_DECLARATION_TYPES = frozenset(
    {*cs.LEAN_FUNCTION_DEFINITION_TYPES, *cs.LEAN_TYPE_DEFINITION_TYPES}
)
# The nodes a scope command can sit under besides the file itself: an error
# the parser recovered from, and the command an `open ... in` wraps.
_SCOPE_CONTAINERS = frozenset({cs.TS_ERROR, cs.TS_LEAN_OPEN})
_SCOPE_CACHE_SIZE = 8
# The leaves a name is made of.
_NAME_LEAVES = frozenset({cs.TS_LEAN_IDENTIFIER, cs.TS_LEAN_ESCAPED_IDENTIFIER})
_DOT_BYTE = b"."


class LeanScope(NamedTuple):
    """What is in scope at one place in a Lean file."""

    # The open namespaces, outermost first, each as its dotted parts.
    namespace: tuple[str, ...]
    # Namespaces opened whole (`open Foo`), in the order they were opened.
    opened: tuple[str, ...]
    # Names opened one at a time (`open Foo (a b)`): the short name and what
    # it stands for.
    opened_names: dict[str, str]
    # What an `open Foo hiding a b` leaves out of `Foo`.
    hidden: dict[str, frozenset[str]]


class _Frame(NamedTuple):
    is_namespace: bool
    name: str | None
    opened: list[str]
    opened_names: dict[str, str]
    hidden: dict[str, frozenset[str]]


class _Snapshot(NamedTuple):
    start_byte: int
    scope: LeanScope


class _LocalOpen(NamedTuple):
    # An `open ... in <command>`: what it opens, over that command alone.
    start_byte: int
    end_byte: int
    opened: tuple[str, ...]
    opened_names: dict[str, str]
    hidden: dict[str, frozenset[str]]


class _ScopeIndex(NamedTuple):
    # Kept with the index: while the root is referenced its tree is alive, so
    # no other tree can be given the same node id.
    root: Node
    snapshots: list[_Snapshot]
    local_opens: list[_LocalOpen]


class _ThreadScopes(threading.local):
    def __init__(self) -> None:
        self.by_root: OrderedDict[int, _ScopeIndex] = OrderedDict()


_SCOPES = _ThreadScopes()
_EMPTY_SCOPE = LeanScope((), (), {}, {})


def lean_name_at(node: Node, offset: int) -> str | None:
    """The dotted Lean name written in `node`'s text from `offset` on.

    Read with Lean's identifier rule, not the grammar's, so a name keeps the
    subscripts and letter-like symbols the grammar splits it at.
    """
    raw = node.text
    if raw is None or offset < 0:
        return None
    window = decode_node_text(raw[offset : offset + _NAME_WINDOW])
    found = _DOTTED_NAME.match(window)
    return found.group(1) if found else None


def lean_node_name(node: Node) -> str | None:
    """The dotted Lean name that starts where `node` does.

    For an identifier, an escaped identifier or a dotted reference: the text
    the grammar gave the node, extended over what Lean reads as part of the
    same name.
    """
    parent = node.parent
    if parent is None:
        return lean_name_at(node, 0)
    return lean_name_at(parent, node.start_byte - parent.start_byte)


def _name_offset(node: Node) -> int | None:
    # The end of the keyword run a declaration opens with (`class inductive`
    # is two keywords), as an offset into the declaration's own text.
    end: int | None = None
    for child in node.children:
        if child.is_named or child.type not in _DECLARATION_KEYWORDS:
            if end is not None or child.is_named:
                break
            continue
        end = child.end_byte
    return None if end is None else end - node.start_byte


def _declared_name(node: Node) -> str | None:
    offset = _name_offset(node)
    return None if offset is None else lean_name_at(node, offset)


def _is_instance(node: Node) -> bool:
    return node.type == cs.TS_LEAN_DEFINITION and any(
        not child.is_named and child.type == cs.TS_LEAN_KW_INSTANCE
        for child in node.children
    )


def lean_names_in(node: Node) -> list[tuple[int, str]]:
    """Every dotted name written under `node`, in source order, each with the
    byte it starts at.

    A dotted name is one name by Lean's lexical rule, wherever the grammar
    puts the dot: it reads `f A.b` as `(f A).b`, and a subscript as the end
    of an identifier. A name that follows a dot (`(f x).y`, `.inl`) is a
    member of something that is not a name, and is left out.
    """
    raw = node.text
    if raw is None:
        return []
    base = node.start_byte
    found: list[tuple[int, str]] = []
    covered = base
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type not in _NAME_LEAVES:
            stack.extend(reversed(current.children))
            continue
        start = current.start_byte
        if start < covered:
            continue
        name = lean_name_at(node, start - base)
        if name is None:
            continue
        covered = start + len(name.encode(cs.ENCODING_UTF8))
        if raw[start - base - 1 : start - base] == _DOT_BYTE and start > base:
            continue
        found.append((start, name))
    return found


def _instance_type_names(node: Node | None) -> list[str]:
    # The capitalised names of an instance's type, in source order, each by
    # its last dotted part: `ToString (Option α)` is `ToString`, `Option`.
    if node is None:
        return []
    names = [name.rsplit(cs.SEPARATOR_DOT, 1)[-1] for _, name in lean_names_in(node)]
    return [name for name in names if name[:1].isupper()]


def lean_instance_name(node: Node) -> str | None:
    """The name Lean gives an anonymous `instance`: `inst` and the
    capitalised names of its type (`instance : Add Point` is `instAddPoint`).

    Lean also appends the classes an instance assumes (`...OfMonad`); those
    are left out, and two instances this names alike are told apart by line.
    """
    type_names = _instance_type_names(node.child_by_field_name(cs.LEAN_FIELD_TYPE))
    if not type_names:
        return None
    return cs.LEAN_INSTANCE_NAME_PREFIX + "".join(type_names)


def lean_local_name(node: Node) -> str | None:
    """A declaration's own name as written, without its namespace."""
    # A keyword token has its keyword as its type (`structure` is both the
    # declaration and the word that opens it); only the declaration is named.
    if not node.is_named or node.type not in _DECLARATION_TYPES:
        return None
    if _is_instance(node):
        if node.child_by_field_name(cs.LEAN_FIELD_NAME) is None:
            written = _declared_name(node)
            # `instance : T` and `instance [C a] : T` have no name: what
            # follows the keyword is the type's colon or a binder.
            return written or lean_instance_name(node)
    return _declared_name(node)


def lean_declaration_name(node: Node) -> str | None:
    """A declaration's full dotted name: its namespace, then its own name.

    `_root_.A.b` is `A.b` whatever is open. None for a node that declares
    nothing, or whose name the source does not give.
    """
    local = lean_local_name(node)
    if not local:
        return None
    root_prefix = cs.LEAN_ROOT_NAMESPACE + cs.SEPARATOR_DOT
    if local.startswith(root_prefix):
        return local.removeprefix(root_prefix) or None
    namespace = lean_scope_at(node).namespace
    return cs.SEPARATOR_DOT.join((*namespace, local))


def _field_names(node: Node, field: str) -> list[str]:
    # The dotted names written under one field. A dotted name is several
    # children of the field (`A`, `.`, `B`); a new name starts at a child
    # that does not follow a dot.
    names: list[str] = []
    after_dot = False
    for child in node.children_by_field_name(field):
        if not child.is_named:
            after_dot = child.type == cs.SEPARATOR_DOT
            continue
        if not after_dot:
            name = lean_node_name(child)
            if name:
                names.append(name)
        after_dot = False
    return names


def _open_parts(
    node: Node,
) -> tuple[tuple[str, ...], dict[str, str], dict[str, frozenset[str]]]:
    namespaces = _field_names(node, cs.LEAN_FIELD_NAMESPACE)
    only = _field_names(node, cs.LEAN_FIELD_ONLY)
    hiding = _field_names(node, cs.LEAN_FIELD_HIDING)
    if only:
        # `open Foo (a b)`: the listed names alone, each from `Foo`.
        return (
            (),
            {
                name: cs.SEPARATOR_DOT.join((namespace, name))
                for namespace in namespaces
                for name in only
            },
            {},
        )
    hidden = (
        {namespace: frozenset(hiding) for namespace in namespaces} if hiding else {}
    )
    return tuple(namespaces), {}, hidden


def _wrapped_command(open_node: Node) -> Node | None:
    # The command an `open ... in` applies to: the one named child that is
    # not part of the open's own name lists.
    for index, child in enumerate(open_node.children):
        if child.is_named and open_node.field_name_for_child(index) is None:
            return child
    return None


def _close(frames: list[_Frame], name: str | None) -> None:
    # `end A` closes the innermost scope named `A`, and those inside it. A
    # bare `end` closes an anonymous section; a namespace is closed by name,
    # so a bare `end` under one belongs to something the grammar does not
    # know (a `mutual` block) and closes nothing.
    if name is None:
        if len(frames) > 1 and frames[-1].name is None:
            frames.pop()
        return
    for index in range(len(frames) - 1, 0, -1):
        if frames[index].name == name:
            del frames[index:]
            return


def _scope_of(frames: list[_Frame]) -> LeanScope:
    namespace: list[str] = []
    opened: list[str] = []
    opened_names: dict[str, str] = {}
    hidden: dict[str, frozenset[str]] = {}
    for frame in frames:
        if frame.is_namespace and frame.name:
            namespace.extend(frame.name.split(cs.SEPARATOR_DOT))
        opened.extend(name for name in frame.opened if name not in opened)
        opened_names.update(frame.opened_names)
        for name, names in frame.hidden.items():
            hidden[name] = hidden.get(name, frozenset()) | names
    return LeanScope(tuple(namespace), tuple(opened), opened_names, hidden)


def _scope_commands(root: Node) -> list[Node]:
    # The scope commands of a file in source order, found where a command
    # can be: at the top, in a recovered error, or wrapped by `open ... in`.
    commands: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        for child in reversed(node.children):
            if not child.is_named:
                continue
            if child.type in (
                cs.TS_LEAN_NAMESPACE,
                cs.TS_LEAN_SECTION,
                cs.TS_LEAN_END,
                cs.TS_LEAN_OPEN,
            ):
                commands.append(child)
            if child.type in _SCOPE_CONTAINERS:
                stack.append(child)
    commands.sort(key=lambda node: (node.start_byte, -node.end_byte))
    return commands


def _build_index(root: Node) -> _ScopeIndex:
    frames = [_Frame(False, None, [], {}, {})]
    snapshots = [_Snapshot(0, _EMPTY_SCOPE)]
    local_opens: list[_LocalOpen] = []
    for command in _scope_commands(root):
        match command.type:
            case cs.TS_LEAN_NAMESPACE:
                names = _field_names(command, cs.LEAN_FIELD_NAME)
                if not names:
                    continue
                frames.append(_Frame(True, names[0], [], {}, {}))
            case cs.TS_LEAN_SECTION:
                names = _field_names(command, cs.LEAN_FIELD_NAME)
                frames.append(_Frame(False, names[0] if names else None, [], {}, {}))
            case cs.TS_LEAN_END:
                names = _field_names(command, cs.LEAN_FIELD_NAME)
                _close(frames, names[0] if names else None)
            case _:
                opened, opened_names, hidden = _open_parts(command)
                wrapped = _wrapped_command(command)
                if wrapped is not None:
                    local_opens.append(
                        _LocalOpen(
                            wrapped.start_byte,
                            wrapped.end_byte,
                            opened,
                            opened_names,
                            hidden,
                        )
                    )
                    continue
                top = frames[-1]
                top.opened.extend(opened)
                top.opened_names.update(opened_names)
                top.hidden.update(hidden)
        # A wrapped command starts inside its `open`, so the open's own
        # snapshot would hide it; an open that wraps nothing ends its line.
        snapshots.append(_Snapshot(command.end_byte, _scope_of(frames)))
    return _ScopeIndex(root, snapshots, local_opens)


def _root_of(node: Node) -> Node:
    current = node
    while (parent := current.parent) is not None:
        current = parent
    return current


def _index_for(root: Node) -> _ScopeIndex:
    cache = _SCOPES.by_root
    index = cache.get(root.id)
    if index is None:
        index = _build_index(root)
        cache[root.id] = index
        if len(cache) > _SCOPE_CACHE_SIZE:
            cache.popitem(last=False)
    else:
        cache.move_to_end(root.id)
    return index


def lean_scope_at(node: Node) -> LeanScope:
    """The namespaces open, and the names opened, where `node` starts."""
    index = _index_for(_root_of(node))
    position = node.start_byte
    scope = _EMPTY_SCOPE
    low, high = 0, len(index.snapshots)
    while low < high:
        middle = (low + high) // 2
        if index.snapshots[middle].start_byte <= position:
            low = middle + 1
        else:
            high = middle
    if low:
        scope = index.snapshots[low - 1].scope
    covering = [
        local
        for local in index.local_opens
        if local.start_byte <= position < local.end_byte
    ]
    if not covering:
        return scope
    opened = list(scope.opened)
    opened_names = dict(scope.opened_names)
    hidden = dict(scope.hidden)
    for local in covering:
        opened.extend(name for name in local.opened if name not in opened)
        opened_names.update(local.opened_names)
        for name, names in local.hidden.items():
            hidden[name] = hidden.get(name, frozenset()) | names
    return LeanScope(scope.namespace, tuple(opened), opened_names, hidden)
