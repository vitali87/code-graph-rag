"""Resolve module-local router mounts before emitting endpoint templates.

A router can be mounted after its handlers, and at several paths. Use the
lexical binding of the receiver, including callback parameters, as its key.
An unmounted router has one empty prefix. An unresolved mount has none.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .. import constants as cs
from ..constants import router_mounts as rm
from . import endpoint_routes as er
from .endpoint_prefixes import UNKNOWN_LEAD, _decode

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tree_sitter import Node

    _Key = tuple[Node, str]

# The prefixes of a receiver no router mounts: only the empty one. A receiver
# whose mounts cannot be read has none, so its routes are left out.
_UNMOUNTED: tuple[str, ...] = ("",)
_UNRESOLVED: tuple[str, ...] = ()


def _parameters(function: Node) -> Iterator[Node]:
    single = function.child_by_field_name(cs.TS_FIELD_PARAMETER)
    if single is not None:
        yield single
    params = function.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return
    for arg in params.named_children:
        if arg.type == cs.TS_COMMENT:
            continue
        if arg.type in cs.JS_TS_TYPED_PARAMETER_TYPES:
            arg = arg.child_by_field_name(cs.TS_FIELD_PATTERN) or arg
        elif arg.type == cs.TS_GO_PARAMETER_DECLARATION:
            arg = arg.child_by_field_name(cs.TS_FIELD_NAME) or arg
        yield arg


def _scopes(node: Node) -> Iterator[Node]:
    while node.parent is not None:
        node = node.parent
        if node.type in rm.SCOPES or node.parent is None:
            yield node


def _member(call: Node) -> tuple[Node | None, str | None]:
    fn = call.child_by_field_name(cs.FIELD_FUNCTION)
    if fn is None:
        return None, None
    if fn.type == cs.TS_GO_SELECTOR_EXPRESSION:
        return fn.child_by_field_name(cs.FIELD_OPERAND), _decode(
            fn.child_by_field_name(cs.FIELD_FIELD)
        )
    if fn.type == cs.TS_MEMBER_EXPRESSION:
        return fn.child_by_field_name(cs.TS_FIELD_OBJECT), _decode(
            fn.child_by_field_name(cs.FIELD_PROPERTY)
        )
    return None, None


def _prefix(arg: Node | None, go: bool) -> str | None:
    # An empty mount inherits the parent. Empty endpoint paths are still
    # rejected by the registration parser.
    if (
        arg is not None
        and arg.end_byte - arg.start_byte == 2
        and _decode(arg) in ('""', "''", "``")
    ):
        return ""
    value = er._literal_path(arg, er._GO_PATH_LITERALS if go else er._JS_PATH_LITERALS)
    if value is None or (value and not value.startswith("/")):
        return None
    return value.rstrip("/")


def _plugin_prefix(opts: Node | None) -> str | None:
    if opts is None:
        return ""
    if opts.type != cs.TS_OBJECT or any(
        child.type == cs.TS_SPREAD_ELEMENT for child in opts.named_children
    ):
        return None
    path = er._object_entries(opts).get(rm.PREFIX)
    return _prefix(path, False) if path is not None else ""


class RouterMounts:
    def __init__(self, go: bool) -> None:
        self._go = go
        self._bindings: dict[_Key, Node | None] = {}
        self._mounts: dict[_Key, list[tuple[Node, str | None]]] = {}
        self._pending: list[tuple[Node, str, list[Node]]] = []
        self._cache: dict[tuple[_Key, int], tuple[str, ...]] = {}
        self._declarations: list[Node] = []
        self._groups = False
        self._assignments: dict[_Key, list[Node]] = {}

    def observe(self, node: Node) -> None:
        if node.type == cs.TS_CALL_EXPRESSION:
            receiver, member = _member(node)
            if receiver and member in (rm.GO_MOUNTS if self._go else rm.JS_MOUNTS):
                self._pending.append((receiver, member, er._call_args(node)))
            elif self._go and member == rm.GROUP:
                self._groups = True
        elif node.type in rm.DECLARATIONS or (
            not self._go and node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION
        ):
            self._declarations.append(node)

    def _declare(self, node: Node) -> None:
        scope = next(_scopes(node), node)
        if node.type in rm.FUNCTIONS:
            self._declare_function(node, scope)
        elif node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
            name = er._handler_identifier(
                node.child_by_field_name(cs.TS_FIELD_LEFT), cs.TS_PY_IDENTIFIER
            )
            if name:
                self._assignments.setdefault((scope, name), []).append(node)
                self._bindings[node, name] = node.child_by_field_name(cs.TS_FIELD_RIGHT)
        elif node.type == cs.TS_VARIABLE_DECLARATOR:
            name = er._handler_identifier(
                node.child_by_field_name(cs.TS_FIELD_NAME), cs.TS_PY_IDENTIFIER
            )
            if name:
                self._bindings[scope, name] = node.child_by_field_name(cs.FIELD_VALUE)
        elif node.type in (cs.TS_GO_SHORT_VAR_DECLARATION, cs.TS_GO_VAR_SPEC):
            self._declare_go(node, scope)

    def _declare_function(self, node: Node, scope: Node) -> None:
        if node.type == cs.TS_FUNCTION_DECLARATION:
            if name := _decode(node.child_by_field_name(cs.TS_FIELD_NAME)):
                self._bindings[scope, name] = node
        for param in _parameters(node):
            if param.type == cs.TS_PY_IDENTIFIER and (name := _decode(param)):
                self._bindings[node, name] = None

    def _declare_go(self, node: Node, scope: Node) -> None:
        names, value = er._go_bound_names_and_value(node)
        for name in names:
            self._bindings[scope, name] = value
        if len(names) == 1 and value and value.type == cs.TS_GO_CALL_EXPRESSION:
            receiver, method = _member(value)
            if receiver and method == rm.GROUP:
                args = er._call_args(value)
                prefix = _prefix(args[0] if args else None, True)
                self._mounts[scope, names[0]] = [(receiver, prefix)]

    def _key(self, ident: Node) -> _Key:
        name = _decode(ident) or ""
        for scope in _scopes(ident):
            key = scope, name
            # A new JS router assigned to the same name starts a separate
            # set of routes and mounts. The RHS still sees the old value.
            for write in self._assignments.get(key, ()):
                if write.end_byte <= ident.start_byte:
                    return write, name
            # In a Go short declaration the new binding starts *after*
            # its initializer: sub := sub.Group("/more") reads the outer sub.
            value = self._bindings.get(key)
            if (
                self._go
                and value
                and value.start_byte <= ident.start_byte < value.end_byte
            ):
                continue
            if key in self._bindings or scope.parent is None:
                return key
        return ident, name

    def _middleware(self, arg: Node) -> bool:
        if arg.type == cs.TS_PY_IDENTIFIER:
            binding = self._bindings.get(self._key(arg))
            return binding is not None and self._middleware_value(binding)
        return self._middleware_value(arg)

    def _middleware_value(self, value: Node) -> bool:
        # A router is itself middleware, so `use(first, second)` has no path.
        if value.type in rm.FUNCTIONS:
            return True
        factory = er._factory_callee(value)
        return factory in er._JS_FRAMEWORK_FACTORIES or factory in (
            rm.MIDDLEWARE_FACTORIES
        )

    def finish(self) -> None:
        # Most modules contain no mount. Only resolve declarations for
        # modules that actually need the name-to-receiver map.
        if self._pending or self._groups:
            for writes in self._assignments.values():
                writes.sort(key=lambda write: write.end_byte, reverse=True)
            for node in self._declarations:
                self._declare(node)
        self._declarations.clear()
        for receiver, method, args in self._pending:
            if not args:
                continue
            if method in (rm.REGISTER, rm.ROUTE):
                self._mount_callback(receiver, method, args)
            else:
                self._mount_children(receiver, args)

    def _mount(self, node: Node, receiver: Node, path: str | None) -> None:
        self._mounts.setdefault(self._key(node), []).append((receiver, path))

    def _mount_callback(self, receiver: Node, method: str, args: list[Node]) -> None:
        """Mount the router a callback takes as its first parameter."""
        if method == rm.ROUTE and len(args) != 2:
            return
        callback: Node | None = args[0] if method == rm.REGISTER else args[1]
        if callback is not None and callback.type == cs.TS_PY_IDENTIFIER:
            callback = self._bindings.get(self._key(callback))
        if callback is None or callback.type not in rm.FUNCTIONS:
            return
        param = next(_parameters(callback), None)
        if param is None or param.type != cs.TS_PY_IDENTIFIER:
            return
        options = args[1] if len(args) > 1 else None
        path = _prefix(args[0], True) if self._go else _plugin_prefix(options)
        self._mount(param, receiver, path)

    def _mount_children(self, receiver: Node, args: list[Node]) -> None:
        # Express permits middleware between the prefix and sub-router.
        # A known middleware function is not a computed path.
        has_path = len(args) > 1 and (self._go or not self._middleware(args[0]))
        path = _prefix(args[0], self._go) if has_path else ""
        for child in args[1:] if has_path else args:
            if child.type == cs.TS_PY_IDENTIFIER:
                self._mount(child, receiver, path)

    def mounted(self, receiver: Node) -> bool:
        if receiver.type == cs.TS_GO_CALL_EXPRESSION and self._go:
            return _member(receiver)[1] == rm.GROUP
        return (
            bool(self._mounts)
            and receiver.type == cs.TS_PY_IDENTIFIER
            and self._key(receiver) in self._mounts
        )

    def _prefixes(
        self, receiver: Node | None, seen: frozenset[_Key] = frozenset(), depth: int = 0
    ) -> tuple[str, ...]:
        if depth > er._CHAIN_DEPTH_LIMIT:
            return _UNRESOLVED
        if receiver is None:
            return _UNMOUNTED
        if receiver.type == cs.TS_CALL_EXPRESSION:
            return self._call_prefixes(receiver, seen, depth)
        if receiver.type != cs.TS_PY_IDENTIFIER or not self._mounts:
            return _UNMOUNTED
        key = self._key(receiver)
        if key not in self._mounts:
            return _UNMOUNTED
        if key in seen:
            return _UNRESOLVED
        if (key, depth) not in self._cache:
            self._cache[key, depth] = self._mounted_prefixes(key, seen, depth)
        return self._cache[key, depth]

    def _call_prefixes(
        self, call: Node, seen: frozenset[_Key], depth: int
    ) -> tuple[str, ...]:
        parent, member = _member(call)
        if not self._go:
            chained = member == er._JS_ROUTE_CHAIN or member in er._JS_VERBS
            return self._prefixes(parent, seen, depth + 1) if chained else _UNMOUNTED
        if member != rm.GROUP:
            return _UNMOUNTED
        args = er._call_args(call)
        prefix = _prefix(args[0] if args else None, True)
        if prefix is None:
            return _UNRESOLVED
        return tuple(p + prefix for p in self._prefixes(parent, seen, depth + 1))

    def _mounted_prefixes(
        self, key: _Key, seen: frozenset[_Key], depth: int
    ) -> tuple[str, ...]:
        paths: dict[str, None] = {}
        for parent, path in self._mounts[key]:
            if path is None:
                continue
            for prefix in self._prefixes(parent, seen | {key}, depth + 1):
                paths[prefix + path] = None
                if len(paths) > rm.MAX_PREFIXES:
                    return ()
        return tuple(paths)

    def apply(
        self, call: Node, routes: list[er.RouteRegistration]
    ) -> Iterator[er.RouteRegistration]:
        if not routes:
            return
        receiver, _ = _member(call)
        for prefix in self._prefixes(receiver):
            for route in routes:
                if not prefix:
                    yield route
                elif not route.path.startswith(UNKNOWN_LEAD):
                    yield replace(route, path=prefix + route.path)
