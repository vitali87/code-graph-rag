"""Literal PHP HTTP registrations and the project handlers they expose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ... import constants as cs
from ..endpoint_prefixes import _decode
from ..endpoint_routes import METHOD_ANY, RouteRegistration
from .callables import callable_array, class_const_scope, php_literal_text, string_class
from .class_names import ascii_fold
from .references import _classes_for_fqcn, _compile_class_name, _method_qn

if TYPE_CHECKING:
    from pathlib import Path

    from tree_sitter import Node

    from ..call_resolver import CallResolver

_FACADE = "illuminate.support.facades.route"
_SYMFONY = frozenset(
    {
        "symfony.component.routing.annotation.route",
        "symfony.component.routing.attribute.route",
    }
)
_APPLICATIONS = frozenset(
    {"slim.app", "laravel.lumen.application", "mezzio.application"}
)
_APP_FACTORY = "slim.factory.appfactory"
_LEGACY = "App.Http.Controllers."
_VERBS = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD", METHOD_ANY}
)
_CLOSURES = frozenset({cs.TS_PHP_ANONYMOUS_FUNCTION, cs.TS_PHP_ARROW_FUNCTION})
_CALLS = frozenset({cs.TS_PHP_SCOPED_CALL_EXPRESSION, cs.TS_PHP_MEMBER_CALL_EXPRESSION})
_RESOURCES = frozenset({"resource", "apiresource"})
_GROUP_MODIFIERS = frozenset({"name", "middleware", "prefix", "domain", "where"})
_INVOKE = "__invoke"
_REGISTRATIONS = (
    frozenset(verb.lower() for verb in _VERBS)
    | _RESOURCES
    | {
        "group",
        "match",
        "map",
    }
)


def _class_name(name: Node | None) -> str:
    return ascii_fold(_compile_class_name(name) or "") if name is not None else ""


def _arguments(call: Node) -> list[Node]:
    field = (
        cs.FIELD_PARAMETERS if call.type == cs.TS_PHP_ATTRIBUTE else cs.FIELD_ARGUMENTS
    )
    args = call.child_by_field_name(field)
    return (
        [c for c in args.named_children if c.type == cs.TS_PHP_ARGUMENT] if args else []
    )


def _value(arg: Node) -> Node:
    return next(
        (c for c in reversed(arg.named_children) if c.type != cs.TS_COMMENT), arg
    )


def _literals(node: Node) -> list[str]:
    if node.type != cs.TS_PHP_ARRAY_CREATION_EXPRESSION:
        return []
    result = []
    for entry in node.named_children:
        if entry.type == cs.TS_COMMENT:
            continue
        verb = php_literal_text(_value(entry))
        if not verb or verb.upper() not in _VERBS:
            return []
        result.append(verb.upper())
    return result


def _path(prefix: str, path: str) -> str:
    return "/" + "/".join(part for part in (prefix.strip("/"), path.strip("/")) if part)


def _controller(node: Node) -> str | None:
    scope = class_const_scope(node)
    return _compile_class_name(scope) if scope is not None else string_class(node)


def _method(resolver: CallResolver, controller: str, method: str) -> str | None:
    classes = _classes_for_fqcn(resolver, controller)
    return _method_qn(resolver, classes[0], method) if len(classes) == 1 else None


def _handler(resolver: CallResolver, handler: Node) -> str | None:
    if pair := callable_array(handler):
        target, method = pair
        controller = _controller(target)
    elif (literal := php_literal_text(handler)) and "@" in literal:
        name, _, method = literal.partition("@")
        controller = name.lstrip(cs.PHP_NAMESPACE_SEPARATOR).replace(
            cs.PHP_NAMESPACE_SEPARATOR, cs.SEPARATOR_DOT
        )
        if cs.SEPARATOR_DOT not in controller:
            controller = _LEGACY + controller
    else:
        controller, method = _controller(handler), _INVOKE
    return _method(resolver, controller, method) if controller and method else None


def _resources(
    resolver: CallResolver, path: str, target: Node, api: bool
) -> list[RouteRegistration]:
    controller = _controller(target)
    name = path.rpartition("/")[2]
    if not controller or not name.isidentifier():
        return []
    singular = name[:-3] + "y" if name.endswith("ies") else name.removesuffix("s")
    member = f"{path}/{{{singular}}}"
    routes = [
        ("GET", path, "index"),
        ("POST", path, "store"),
        ("GET", member, "show"),
        ("PUT", member, "update"),
        ("DELETE", member, "destroy"),
    ]
    if not api:
        routes.extend(
            [("GET", f"{path}/create", "create"), ("GET", f"{member}/edit", "edit")]
        )
    return [
        RouteRegistration(verb, template, None, "", handler_qn=qn)
        for verb, template, action in routes
        if (qn := _method(resolver, controller, action))
    ]


def _registration(
    resolver: CallResolver, call: Node, name: str, prefix: str, laravel: bool
) -> list[RouteRegistration]:
    args = [_value(arg) for arg in _arguments(call)]
    if name in ("match", "map") and len(args) == 3:
        methods = _literals(args.pop(0))
    elif name.upper() in _VERBS:
        methods = [name.upper()]
    elif laravel and name in _RESOURCES:
        # Chained filters (only, except, parameters, ...) change the expansion.
        if (
            call.parent is not None
            and call.parent.type == cs.TS_PHP_MEMBER_CALL_EXPRESSION
        ):
            return []
        methods = []
    else:
        return []
    if len(args) != 2 or (path := php_literal_text(args[0])) is None:
        return []
    template = _path(prefix, path)
    handler = args[1]
    if name in _RESOURCES:
        return _resources(resolver, template, handler, name == "apiresource")
    if handler.type in _CLOSURES:
        start = (handler.start_point.row, handler.start_point.column)
        return [RouteRegistration(verb, template, None, "", start) for verb in methods]
    if qn := _handler(resolver, handler):
        return [
            RouteRegistration(verb, template, None, "", handler_qn=qn)
            for verb in methods
        ]
    return []


def _attributes(node: Node) -> list[Node]:
    return [
        attr
        for group in node.named_children
        if group.type == cs.TS_PHP_ATTRIBUTE_LIST
        for attrs in group.named_children
        for attr in attrs.named_children
        if attr.type == cs.TS_PHP_ATTRIBUTE
        if _class_name(next(iter(attr.named_children), None)) in _SYMFONY
    ]


def _attribute(attr: Node) -> tuple[str | None, list[str]]:
    path: str | None = ""
    methods = [METHOD_ANY]
    for index, arg in enumerate(_arguments(attr)):
        name = _decode(arg.child_by_field_name(cs.FIELD_NAME))
        if name == "path" or (index == 0 and name is None):
            path = php_literal_text(_value(arg))
        elif name == "methods":
            methods = _literals(_value(arg))
    return path, methods


def _symfony(resolver: CallResolver, declaration: Node) -> list[RouteRegistration]:
    body = declaration.child_by_field_name(cs.FIELD_BODY)
    owner = declaration.child_by_field_name(cs.FIELD_NAME)
    if body is None or owner is None:
        return []
    prefixes = [_attribute(attr) for attr in _attributes(declaration)] or [
        ("", [METHOD_ANY])
    ]
    routes: list[RouteRegistration] = []
    for member in body.named_children:
        if member.type != cs.TS_PHP_METHOD_DECLARATION:
            continue
        for attr in _attributes(member):
            method = _decode(member.child_by_field_name(cs.FIELD_NAME))
            path, methods = _attribute(attr)
            if (
                not method
                or path is None
                or not (qn := _method(resolver, _class_name(owner), method))
            ):
                continue
            for prefix, defaults in prefixes:
                if prefix is None or not (prefix or path):
                    continue
                for verb in defaults if methods == [METHOD_ANY] else methods:
                    routes.append(
                        RouteRegistration(
                            verb, _path(prefix, path), None, "", handler_qn=qn
                        )
                    )
    return routes


def _app_factory(node: Node | None) -> bool:
    if node is None:
        return False
    if node.type == cs.TS_PHP_OBJECT_CREATION_EXPRESSION:
        return _class_name(next(iter(node.named_children), None)) in _APPLICATIONS
    return (
        node.type == cs.TS_PHP_SCOPED_CALL_EXPRESSION
        and _class_name(node.child_by_field_name(cs.FIELD_SCOPE)) == _APP_FACTORY
        and _decode(node.child_by_field_name(cs.FIELD_NAME)) == "create"
    )


def _binding(assignment: Node, apps: set[str]) -> None:
    left = assignment.child_by_field_name(cs.FIELD_LEFT)
    if (
        left is None
        or left.type != cs.TS_PHP_VARIABLE_NAME
        or not (name := _decode(left))
    ):
        return
    if _app_factory(assignment.child_by_field_name(cs.FIELD_RIGHT)):
        apps.add(name)
    else:
        apps.discard(name)


def _group_prefix(options: Node) -> str | None:
    if options.type != cs.TS_PHP_ARRAY_CREATION_EXPRESSION:
        return php_literal_text(options)
    for element in options.named_children:
        if element.type == cs.TS_COMMENT:
            continue
        pair = element.named_children
        if len(pair) != 2 or (key := php_literal_text(pair[0])) is None:
            return None
        if key == "prefix":
            return php_literal_text(pair[1])
    return ""


def _group_param(closure: Node) -> str | None:
    params = closure.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None or not params.named_child_count:
        return None
    return _decode(params.named_children[0].child_by_field_name(cs.FIELD_NAME))


@dataclass(frozen=True)
class _Router:
    laravel: bool
    prefix: str | None


def _router(call: Node, apps: set[str], in_routes: bool) -> _Router | None:
    # Follow only the Laravel group builder, never an arbitrary fluent call.
    prefix: str | None = ""
    while call.type == cs.TS_PHP_MEMBER_CALL_EXPRESSION:
        obj = call.child_by_field_name(cs.FIELD_OBJECT)
        if obj is None:
            return None
        if obj.type == cs.TS_PHP_VARIABLE_NAME and _decode(obj) in apps:
            return _Router(False, "")
        if obj.type not in _CALLS:
            return None
        name = _decode(obj.child_by_field_name(cs.FIELD_NAME))
        if name not in _GROUP_MODIFIERS:
            return None
        if name == "prefix":
            args = _arguments(obj)
            part = php_literal_text(_value(args[0])) if args else None
            prefix = (
                _path(part, prefix) if part is not None and prefix is not None else None
            )
        call = obj
    scope = _class_name(call.child_by_field_name(cs.FIELD_SCOPE))
    if scope == _FACADE or (scope == "route" and in_routes):
        return _Router(True, prefix)
    return None


def _group(
    call: Node, router: _Router, prefix: str
) -> tuple[Node, str, set[str]] | None:
    args = [_value(arg) for arg in _arguments(call)]
    if not args or args[-1].type not in _CLOSURES or router.prefix is None:
        return None
    closure = args[-1]
    part = _group_prefix(args[0]) if len(args) == 2 else ""
    body = closure.child_by_field_name(cs.FIELD_BODY)
    if body is None or part is None or len(args) > 2:
        return None
    param = _group_param(closure)
    return body, _path(_path(prefix, router.prefix), part), {param} if param else set()


def collect_php_routes(
    root: Node, path: Path, resolver: CallResolver
) -> list[RouteRegistration]:
    """Only a facade, an app binding or a framework attribute can create a route."""
    in_routes = "routes" in path.parts[:-1]
    initial = "/api" if path.parts[-2:] == ("routes", "api.php") else ""
    stack: list[tuple[Node, str, set[str]]] = [(root, initial, set())]
    routes: list[RouteRegistration] = []
    while stack:
        node, prefix, apps = stack.pop()
        if node.type == cs.TS_CLASS_DECLARATION:
            routes.extend(_symfony(resolver, node))
        elif node.type in cs.FQN_PHP_FUNCTION_TYPES:
            # Only a proven group callback inherits its parent route prefix.
            prefix, apps = initial, set()
        elif node.type == cs.TS_PHP_ASSIGNMENT_EXPRESSION:
            _binding(node, apps)
        elif node.type in _CALLS:
            name = ascii_fold(_decode(node.child_by_field_name(cs.FIELD_NAME)) or "")
            if name in _REGISTRATIONS and (router := _router(node, apps, in_routes)):
                if name == "group":
                    if group := _group(node, router, prefix):
                        stack.append(group)
                    continue
                if router.prefix is not None:
                    routes.extend(
                        _registration(
                            resolver,
                            node,
                            name,
                            _path(prefix, router.prefix),
                            router.laravel,
                        )
                    )
        stack.extend((child, prefix, apps) for child in reversed(node.named_children))
    return routes
