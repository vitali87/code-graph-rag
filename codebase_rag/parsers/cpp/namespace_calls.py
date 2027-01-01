"""Namespace paths a C++ call can name at its point of use."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from functools import lru_cache
from itertools import chain
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from .utils import callee_name, extract_namespace_path

_Path = tuple[str, ...]


class NamespaceBinding(NamedTuple):
    """A namespace alias, a using-declaration or a using-directive."""

    scope: _Path
    start: int
    end: int
    name: str | None  # A using-directive brings in a namespace, not a name.
    target: str
    # A block-local one: no part of the namespace the block stands in.
    local: bool
    alias: bool


# The bindings of one file or of several, by the name each one binds.
BindingsByName = Mapping[str | None, tuple[NamespaceBinding, ...]]


class Level(NamedTuple):
    """The functions one scope offers, found together or not at all."""

    # Each entry is one declaration's target. A relative one may start in any
    # enclosing namespace, innermost first, and names the first that exists.
    targets: tuple[tuple[str, ...], ...]
    # The scope declares the name, so the search ends here even when the
    # project does not define what it stands for (`using std::swap;`).
    closed: bool


class Lookup(NamedTuple):
    name: str
    written: str
    levels: tuple[Level, ...]
    # The call names its scope, or a declaration names the function: no
    # function outside `levels` can be the one called.
    explicit: bool
    missing_scope: bool


# What can hold a namespace outside a function.
_NAMESPACE_CONTAINERS = frozenset(
    {
        cs.CppNodeType.TRANSLATION_UNIT,
        cs.TS_CPP_DECLARATION_LIST,
        cs.TS_CPP_LINKAGE_SPECIFICATION,
        *cs.CPP_PREPROC_CONDITIONAL_TYPES,
    }
)

_WRITTEN_BINDINGS = frozenset(
    {cs.TS_CPP_NAMESPACE_ALIAS_DEFINITION, cs.TS_CPP_USING_DECLARATION}
)
_BINDING_WORD = re.compile(rb"\b(?:using|namespace)\b")


def _joined(path: _Path) -> str:
    return cs.SEPARATOR_DOT.join(path)


def _split(written: str) -> _Path:
    return tuple(part for part in written.split(cs.SEPARATOR_DOUBLE_COLON) if part)


@lru_cache(maxsize=1)
def _file_bindings(root: Node) -> BindingsByName:
    # Keep only the current tree.
    return bindings_by_name(namespace_bindings(root))


def bindings_by_name(bindings: Iterable[NamespaceBinding]) -> BindingsByName:
    """Index bindings by name, the latest and innermost of each first."""
    ordered = sorted(bindings, key=lambda b: (len(b.scope), b.start), reverse=True)
    found: dict[str | None, list[NamespaceBinding]] = {}
    for binding in ordered:
        found.setdefault(binding.name, []).append(binding)
    return {name: tuple(named) for name, named in found.items()}


def namespace_bindings(root: Node) -> tuple[NamespaceBinding, ...]:
    """Every binding the file makes."""
    # A namespace can be reopened later in the file, whereas a block
    # declaration ends at its closing brace.
    found: dict[int, NamespaceBinding | None] = {}
    for node in _binding_nodes(root):
        if node.id in found:
            continue
        if node.type == cs.CppNodeType.NAMESPACE_DEFINITION:
            found[node.id] = _inline_namespace(node, root)
        elif node.type in _WRITTEN_BINDINGS:
            found[node.id] = _written_binding(node, root)
    return tuple(binding for binding in found.values() if binding is not None)


def _binding_nodes(root: Node) -> Iterator[Node]:
    """What holds each `using` and `namespace` of the file. Walking down to
    them would visit every statement of every function."""
    for word in _BINDING_WORD.finditer(root.text or b""):
        token = root.descendant_for_byte_range(
            root.start_byte + word.start(), root.start_byte + word.end()
        )
        if token is not None and token.parent is not None:
            yield token.parent


def _opened(root: Node) -> Iterator[tuple[_Path, Node | None]]:
    """Each namespace the file opens, and the block that holds its members."""
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type != cs.CppNodeType.NAMESPACE_DEFINITION:
            if node.type in _NAMESPACE_CONTAINERS:
                pending.extend(node.named_children)
            continue
        name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME)) or ""
        body = node.child_by_field_name(cs.FIELD_BODY)
        yield (*extract_namespace_path(node), *_split(name)), body
        if body:
            pending.extend(body.named_children)


def _only_announces(member: Node) -> bool:
    # `class Item;` names a class that another file defines.
    if member.type in (cs.TS_COMMENT, cs.CppNodeType.NAMESPACE_DEFINITION):
        return True
    if member.type == cs.CppNodeType.TEMPLATE_DECLARATION and member.named_children:
        member = member.named_children[-1]
    return member.type in cs.CPP_COMPOUND_TYPES and (
        member.child_by_field_name(cs.FIELD_BODY) is None
    )


def defining_namespaces(root: Node) -> frozenset[str]:
    """The namespaces the file adds members of its own to."""
    return frozenset(
        _joined(path)
        for path, body in _opened(root)
        if path and body and not all(map(_only_announces, body.named_children))
    )


def reachable_namespaces(root: Node) -> frozenset[str]:
    """The namespaces whose types the file can write without a qualifier.

    Those are the global one, each one the file opens with those around it,
    and each one a using-directive brings in.
    """
    found: set[_Path] = {()}
    for opened, _ in _opened(root):
        found.update(opened[:depth] for depth in range(1, len(opened) + 1))
    for directive in _file_bindings(root).get(None, ()):
        # `using namespace b;` inside `a` may name `a::b` or `b`.
        absolute = directive.target.startswith(cs.SEPARATOR_DOUBLE_COLON)
        for depth in range(1 if absolute else len(directive.scope) + 1):
            found.add((*directive.scope[:depth], *_split(directive.target)))
    return frozenset(map(_joined, found))


def _inline_namespace(node: Node, root: Node) -> NamespaceBinding | None:
    # The members of `inline namespace v1` are members of the namespace
    # around it too, which is what a using-directive there does for a call.
    name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
    if not name or all(child.type != "inline" for child in node.children):
        return None
    scope = tuple(extract_namespace_path(node))
    target = cs.SEPARATOR_DOUBLE_COLON.join(("", *scope, name))
    return NamespaceBinding(
        scope, node.start_byte, root.end_byte, None, target, False, False
    )


def _written_binding(node: Node, root: Node) -> NamespaceBinding | None:
    parent = node.parent
    while parent is not None and parent.type not in (
        cs.CppNodeType.COMPOUND_STATEMENT,
        cs.CppNodeType.FIELD_DECLARATION_LIST,
    ):
        parent = parent.parent
    if parent is not None and parent.type == cs.CppNodeType.FIELD_DECLARATION_LIST:
        return None
    if not node.named_child_count:
        return None
    target = "".join((safe_decode_text(node.named_children[-1]) or "").split())
    if not target:
        return None
    name: str | None
    alias = node.type == cs.TS_CPP_NAMESPACE_ALIAS_DEFINITION
    if alias:
        name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
        if not name:
            return None
    elif any(child.type == cs.CPP_KEYWORD_NAMESPACE for child in node.children):
        name = None
    else:
        name = target.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1]
    return NamespaceBinding(
        tuple(extract_namespace_path(node)),
        node.end_byte,
        (parent or root).end_byte,
        name,
        target,
        parent is not None,
        alias,
    )


class _Scope(NamedTuple):
    """A point of a file and the bindings that may reach it."""

    path: _Path
    position: int
    # This file's, then those of the headers it includes.
    bindings: tuple[BindingsByName, ...]

    def _named(self, name: str | None) -> Iterator[NamespaceBinding]:
        return chain.from_iterable(found.get(name, ()) for found in self.bindings)

    def visible(self, name: str | None) -> Iterator[NamespaceBinding]:
        return (
            b
            for b in self._named(name)
            if b.start <= self.position < b.end and self.path[: len(b.scope)] == b.scope
        )

    def absolute(self, written: str) -> tuple[_Path, ...]:
        """The paths from the root `written` may name, innermost first."""
        scope = self
        for _ in range(cs.CPP_MAX_ALIAS_HOPS):
            rooted = written.startswith(cs.SEPARATOR_DOUBLE_COLON)
            first, sep, rest = written.removeprefix(
                cs.SEPARATOR_DOUBLE_COLON
            ).partition(cs.SEPARATOR_DOUBLE_COLON)
            binding = next(
                (
                    b
                    for b in scope.visible(first)
                    if not (rooted and (b.local or b.scope))
                ),
                None,
            )
            if binding is None:
                break
            written = binding.target + sep + rest
            scope = scope._at(binding)
        path = _split(written)
        if written.startswith(cs.SEPARATOR_DOUBLE_COLON):
            return (path,)
        return tuple(
            (*scope.path[:depth], *path) for depth in range(len(scope.path), -1, -1)
        )

    def _at(self, binding: NamespaceBinding) -> _Scope:
        # What a binding's own target means is settled where it stands: a
        # later block-local alias cannot change what an earlier one meant.
        # Those of a header all stand before the file, in no known order.
        return _Scope(binding.scope, max(binding.start - 1, -1), self.bindings)

    def targets(self, binding: NamespaceBinding) -> tuple[_Path, ...]:
        return self._at(binding).absolute(binding.target)

    def target_names(self, binding: NamespaceBinding) -> tuple[str, ...]:
        return tuple(map(_joined, self.targets(binding)))

    def nominated(self) -> list[tuple[NamespaceBinding, _Path]]:
        """The namespaces the using-directives in scope name, chains included."""
        found: dict[_Path, NamespaceBinding] = {}
        pending = list(self.visible(None))
        while pending:
            binding = pending.pop()
            for path in self.targets(binding):
                if path not in found:
                    found[path] = binding
                    pending.extend(self._inside(path, None))
        return [(binding, path) for path, binding in found.items()]

    def _inside(self, namespace: _Path, name: str | None) -> Iterator[NamespaceBinding]:
        return (
            b
            for b in self._named(name)
            if b.scope == namespace and not b.local and b.start <= self.position
        )

    def members(self, namespace: _Path, name: str) -> list[Level]:
        """Where a call qualified with `namespace` looks for `name`."""
        # What a namespace declares itself hides what its using-directives
        # bring in. Those may name one another, so visit each once.
        levels: list[Level] = []
        seen = {namespace}
        current = [namespace]
        while current:
            declared = [
                b for path in current for b in self._inside(path, name) if not b.alias
            ]
            direct = [(_joined((*path, name)),) for path in current]
            levels.append(
                Level((*direct, *map(self.target_names, declared)), bool(declared))
            )
            following = dict.fromkeys(
                target
                for path in current
                for directive in self._inside(path, None)
                for target in self.targets(directive)
                if target not in seen
            )
            seen.update(following)
            current = list(following)
        return levels


def _shared_depth(left: _Path, right: _Path) -> int:
    depth = 0
    for one, other in zip(left, right, strict=False):
        if one != other:
            break
        depth += 1
    return depth


def _bare_levels(name: str, scope: _Scope) -> tuple[list[Level], bool]:
    """Where a call that names no scope looks, and if a declaration names it."""
    declared = [b for b in scope.visible(name) if not b.alias]
    if local := [b for b in declared if b.local]:
        # Using-declarations of one block form one overload set, and hide
        # every function outside the block.
        end = min(b.end for b in local)
        innermost = (b for b in local if b.end == end)
        return [Level(tuple(map(scope.target_names, innermost)), True)], True
    nominated = scope.nominated()
    if not declared and not nominated:
        return [], False
    levels: list[Level] = []
    for depth in range(len(scope.path), -1, -1):
        here = [b for b in declared if len(b.scope) == depth]
        # A directive's namespace is searched as part of the innermost
        # namespace around both it and the directive.
        brought = [
            (_joined((*path, name)),)
            for binding, path in nominated
            if _shared_depth(binding.scope, path) == depth
        ]
        direct = (_joined((*scope.path[:depth], name)),)
        levels.append(
            Level((direct, *map(scope.target_names, here), *brought), bool(here))
        )
    return levels, bool(declared)


def _qualified_levels(written: str, scope: _Scope) -> list[Level]:
    qualifier, _, name = written.rpartition(cs.SEPARATOR_DOUBLE_COLON)
    if not qualifier:
        return scope.members((), name)
    namespaces = list(scope.absolute(qualifier))
    if not qualifier.startswith(cs.SEPARATOR_DOUBLE_COLON):
        namespaces += [
            (*path, *_split(qualifier)) for _binding, path in scope.nominated()
        ]
    return [
        level
        for namespace in dict.fromkeys(namespaces)
        for level in scope.members(namespace, name)
    ]


def _written_callee(func: Node) -> str | None:
    written = "".join((callee_name(func) or "").split())
    name, _, arguments = written.partition(cs.CHAR_ANGLE_OPEN)
    # A template class qualifier is a member lookup.
    return None if cs.SEPARATOR_DOUBLE_COLON in arguments else name


def namespace_lookup(
    call: Node, included: BindingsByName | None = None
) -> Lookup | None:
    """The scopes a call searches; `included` are its headers' bindings."""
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
    bindings = _file_bindings(root)
    if not qualified and not bindings:
        return None
    if (written := _written_callee(func)) is None:
        return None
    name = written.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1]
    scope = _Scope(
        tuple(extract_namespace_path(call)),
        call.start_byte,
        (bindings, included) if included else (bindings,),
    )
    if qualified:
        levels, explicit = _qualified_levels(written, scope), True
    else:
        levels, explicit = _bare_levels(name, scope)
        if not levels:
            return None
    missing_scope = (
        qualified
        and not scope.path
        and root.has_error
        and not written.startswith(cs.SEPARATOR_DOUBLE_COLON)
    )
    return Lookup(
        name, _joined(_split(written)), tuple(levels), explicit, missing_scope
    )
