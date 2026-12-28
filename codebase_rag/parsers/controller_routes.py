"""Compose static controller prefixes and method routes on declaration nodes."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .. import constants as cs
from ..constants import controller_routes as cr
from .endpoint_prefixes import _decode
from .endpoint_routes import METHOD_ANY, RouteRegistration, _object_entries

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ast_grep_py import SgNode
    from tree_sitter import Node


class _Annotation(NamedTuple):
    name: str
    args: tuple[str, ...]

    def argument(self, *keys: str) -> str | None:
        for arg in self.args:
            if match := cr.NAMED_ARGUMENT.fullmatch(arg):
                if match[1] in keys:
                    return match[2]
            elif cr.PATH in keys:
                return arg
        return None


def _items(raw: str) -> list[str]:
    if raw and cr.ARRAYS.get(raw[0]) == raw[-1]:
        return [
            part.strip() for part in raw[1:-1].rstrip().removesuffix(",").split(",")
        ]
    return [raw]


def _paths(ann: _Annotation) -> list[str]:
    raw = ann.argument(cr.PATH, cr.VALUE)
    if raw is None:
        return [""]
    return [
        item[1:-1]
        for item in _items(raw)
        if cr.QUOTED.fullmatch(item) and "$" not in item
    ]


def _join(prefix: str, path: str) -> str:
    return "/" + "/".join(p for part in (prefix, path) if (p := part.strip("/")))


def _spring_methods(ann: _Annotation, default: list[str]) -> list[str]:
    raw = ann.argument(cr.METHOD)
    if raw is None:
        return default
    return [
        match[1]
        for token in _items(raw)
        if (match := cr.REQUEST_METHOD.fullmatch(token))
    ]


def _spring_routes(
    annotations: list[_Annotation], inherited: list[str]
) -> Iterator[tuple[str, str]]:
    for ann in annotations:
        if ann.name == cr.REQUEST_MAPPING:
            methods = _spring_methods(ann, inherited)
        elif ann.name in cr.SPRING_METHODS:
            methods = [cr.SPRING_METHODS[ann.name]]
        else:
            continue
        for path in _paths(ann):
            for method in methods:
                yield method, path


def _spring_controller(annotations: list[_Annotation]) -> tuple[list[str], list[str]]:
    if not any(ann.name in cr.SPRING_CONTROLLERS for ann in annotations):
        return [], []
    for ann in annotations:
        if ann.name == cr.REQUEST_MAPPING:
            return _paths(ann), _spring_methods(ann, [METHOD_ANY])
    return [""], [METHOD_ANY]


_ATTRIBUTES = (cs.TS_ATTRIBUTE, cs.TS_ANNOTATION, cr.MARKER_ANNOTATION)


def _attributes(node: Node, dotnet: bool) -> list[_Annotation]:
    return [
        _annotation(attribute, dotnet)
        for group in node.named_children
        if group.type in (cs.TS_MODIFIERS, cr.ATTRIBUTE_LIST)
        for attribute in group.named_children
        if attribute.type in _ATTRIBUTES
    ]


def _annotation(attribute: Node, dotnet: bool) -> _Annotation:
    written = _decode(attribute.child_by_field_name(cs.TS_FIELD_NAME)) or ""
    name = written.split(".")[-1]
    if dotnet:
        name = name.removesuffix(cr.ATTRIBUTE_SUFFIX)
        parts = attribute.named_children
        args = next(
            (part for part in parts if part.type == cr.ATTRIBUTE_ARGUMENTS), None
        )
    else:
        args = attribute.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    values = args.named_children if args else ()
    return _Annotation(name, tuple(_decode(child) or "" for child in values))


def _public_action(method: Node) -> bool:
    modifiers = set()
    for child in method.named_children:
        if child.type == cs.TS_CSHARP_TYPE_PARAMETER_LIST:
            return False
        if child.type == cs.TS_CSHARP_MODIFIER:
            modifiers.add(_decode(child))
    return "public" in modifiers and not modifiers.intersection(
        {cs.TS_CSHARP_MODIFIER_STATIC, "abstract"}
    )


def _dotnet_routes(
    annotations: list[_Annotation], method: Node, class_route: bool
) -> Iterator[tuple[str, str]]:
    if any(ann.name == cr.NON_ACTION for ann in annotations):
        return
    # A template-free HttpDelete etc. constrains a separate [Route] on
    # the action. Verbs with their own templates are independent selectors.
    selectors = [
        (verb, ann) for ann in annotations if (verb := cr.DOTNET_METHODS.get(ann.name))
    ]
    explicit = [item for item in selectors if item[1].argument(cr.PATH) is not None]
    verbs = [verb for verb, ann in selectors if ann.argument(cr.PATH) is None]
    for verb, ann in explicit:
        for path in _paths(ann):
            yield verb, path
    templates = [ann for ann in annotations if ann.name == cr.ROUTE]
    if templates:
        yield from (
            (verb, path)
            for ann in templates
            for path in _paths(ann)
            for verb in verbs or [METHOD_ANY]
        )
    elif not explicit:
        if not verbs and class_route and _public_action(method):
            yield METHOD_ANY, ""
        for verb in verbs:
            yield verb, ""


def _dotnet_paths(
    prefixes: list[str], path: str, controller: str, action: str
) -> Iterator[str]:
    if path.startswith(("/", cr.ABSOLUTE_PREFIX)):
        prefixes = [""]
        path = path.removeprefix(cr.ABSOLUTE_PREFIX)
    for prefix in prefixes:
        template = cr.CONTROLLER_TOKEN.sub(
            controller.removesuffix(cr.CONTROLLER).lower(), _join(prefix, path)
        )
        template = cr.ACTION_TOKEN.sub(action, template)
        yield cr.ROUTE_CONSTRAINT.sub(r"{\1}", template)


def _annotated_class(
    cls: Node, body: Node, dotnet: bool
) -> Iterator[RouteRegistration]:
    annotations = _attributes(cls, dotnet)
    actions = [
        method
        for method in body.named_children
        if method.type == cs.TS_METHOD_DECLARATION
    ]
    if dotnet:
        yield from _dotnet_class(cls, annotations, actions)
        return
    prefixes, inherited = _spring_controller(annotations)
    for method in actions if prefixes else ():
        for verb, path in _spring_routes(_attributes(method, dotnet), inherited):
            for prefix in prefixes:
                yield RouteRegistration(
                    verb, _join(prefix, path), None, "", method.start_point
                )


def _dotnet_class(
    cls: Node, annotations: list[_Annotation], actions: list[Node]
) -> Iterator[RouteRegistration]:
    name = _decode(cls.child_by_field_name(cs.TS_FIELD_NAME)) or ""
    names = {ann.name for ann in annotations}
    controller = name.endswith(cr.CONTROLLER) or names & cr.DOTNET_CONTROLLERS
    if cr.NON_CONTROLLER in names or not controller:
        return
    class_route = cr.ROUTE in names
    routes = [ann for ann in annotations if ann.name == cr.ROUTE]
    prefixes = [path for ann in routes for path in _paths(ann)] if routes else [""]
    for method in actions:
        action = _decode(method.child_by_field_name(cs.TS_FIELD_NAME)) or ""
        attrs = _attributes(method, True)
        for verb, path in _dotnet_routes(attrs, method, class_route):
            for template in _dotnet_paths(prefixes, path, name, action):
                yield RouteRegistration(verb, template, None, "", method.start_point)


def _decorators(node: Node) -> Iterator[Node]:
    # A decorator before 'export' belongs to the export. Class-body
    # decorators are consecutive siblings of their method in TypeScript.
    if (
        node.type == cs.TS_CLASS_DECLARATION
        and node.parent
        and node.parent.type == cs.TS_EXPORT_STATEMENT
    ):
        yield from _decorators(node.parent)
    yield from (child for child in node.named_children if child.type == cs.TS_DECORATOR)
    sibling = node.prev_named_sibling
    while sibling and sibling.type in (cs.TS_DECORATOR, cs.TS_COMMENT):
        if sibling.type == cs.TS_DECORATOR:
            yield sibling
        sibling = sibling.prev_named_sibling


def _nest_decorators(node: Node) -> Iterator[_Annotation]:
    for decorator in _decorators(node):
        call = next(iter(decorator.named_children), None)
        if not call or call.type != cs.TS_CALL_EXPRESSION:
            continue
        name = _decode(call.child_by_field_name(cs.FIELD_FUNCTION))
        args = call.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
        if name and args and (values := _nest_path(name, args)) is not None:
            yield _Annotation(name, values)


def _nest_path(name: str, args: Node) -> tuple[str, ...] | None:
    """The written path, if any; None when the call may hide one."""
    values = args.named_children
    arg = next((value for value in values if value.type != cs.TS_COMMENT), None)
    if arg and arg.type == cs.TS_OBJECT:
        options = arg
        arg = _object_entries(options).get(cr.PATH)
        if arg is None and (name != cr.CONTROLLER or _may_hide_path(options)):
            return None
    return (_decode(arg) or "",) if arg else ()


def _may_hide_path(options: Node) -> bool:
    """Whether a spread or a computed key could give the path."""
    for item in options.named_children:
        key = item.child_by_field_name(cs.FIELD_KEY)
        if item.type == cs.TS_SPREAD_ELEMENT or (
            key and key.type == cs.TS_JS_COMPUTED_PROPERTY_NAME
        ):
            return True
    return False


def _nest_actions(method: Node) -> Iterator[tuple[str, str]]:
    for ann in _nest_decorators(method):
        if verb := cr.NEST_METHODS.get(ann.name):
            for path in _paths(ann):
                yield verb, path


def nest_routes(cls: Node) -> Iterator[RouteRegistration]:
    body = cls.child_by_field_name(cs.TS_FIELD_BODY)
    if body is None:
        return
    prefixes = [
        path
        for ann in _nest_decorators(cls)
        if ann.name == cr.CONTROLLER
        for path in _paths(ann)
    ]
    if not prefixes:
        return
    for method in body.named_children:
        if method.type == cs.TS_METHOD_DEFINITION:
            for verb, path in _nest_actions(method):
                for prefix in prefixes:
                    yield RouteRegistration(
                        verb, _join(prefix, path), None, "", method.start_point
                    )


def controller_routes(
    root: Node, language: cs.SupportedLanguage
) -> Iterator[RouteRegistration]:
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_CLASS_DECLARATION:
            if body := node.child_by_field_name(cs.TS_FIELD_BODY):
                yield from _annotated_class(
                    node, body, language == cs.SupportedLanguage.CSHARP
                )
        if node.type not in (cs.TS_METHOD_DECLARATION, cs.TS_METHOD_DEFINITION):
            stack.extend(node.named_children)


def _kotlin_annotations(node: SgNode) -> list[_Annotation]:
    return [
        _kotlin_annotation(parts)
        for group in _of_kind(node, cs.TS_MODIFIERS)
        for ann in _of_kind(group, cs.TS_ANNOTATION)
        for child in ann.children()
        if child.is_named() and (parts := _annotation_parts(child))
    ]


def _of_kind(node: SgNode, kind: str) -> Iterator[SgNode]:
    return (child for child in node.children() if child.kind() == kind)


def _annotation_parts(node: SgNode) -> list[SgNode]:
    """A name, and its arguments where they are written."""
    return node.children() if node.kind() == cr.CONSTRUCTOR_INVOCATION else [node]


def _kotlin_annotation(parts: list[SgNode]) -> _Annotation:
    values = parts[1].children() if len(parts) > 1 else []
    return _Annotation(
        parts[0].text().split(".")[-1],
        tuple(item.text() for item in values if item.is_named()),
    )


def kotlin_routes(root: SgNode) -> Iterator[tuple[int, str]]:
    """Yield identities keyed by the declaration offset used by ast-grep."""
    for cls in root.find_all(kind=cs.TS_CLASS_DECLARATION):
        prefixes, inherited = _spring_controller(_kotlin_annotations(cls))
        methods = (
            method
            for body in _of_kind(cls, cs.TS_CLASS_BODY)
            for method in _of_kind(body, cr.KOTLIN_FUNCTION)
        )
        for method in methods if prefixes else ():
            offset = method.range().start.index
            for verb, path in _spring_routes(_kotlin_annotations(method), inherited):
                for prefix in prefixes:
                    yield offset, f"{verb} {_join(prefix, path)}"
