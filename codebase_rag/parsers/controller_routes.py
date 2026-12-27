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


def _attributes(node: Node, dotnet: bool) -> list[_Annotation]:
    result: list[_Annotation] = []
    for group in node.named_children:
        if group.type not in (cs.TS_MODIFIERS, cr.ATTRIBUTE_LIST):
            continue
        for attribute in group.named_children:
            if attribute.type not in (
                cs.TS_ATTRIBUTE,
                cs.TS_ANNOTATION,
                cr.MARKER_ANNOTATION,
            ):
                continue
            name = (
                _decode(attribute.child_by_field_name(cs.TS_FIELD_NAME)) or ""
            ).split(".")[-1]
            if dotnet:
                name = name.removesuffix(cr.ATTRIBUTE_SUFFIX)
            args = (
                next(
                    (
                        part
                        for part in attribute.named_children
                        if part.type == cr.ATTRIBUTE_ARGUMENTS
                    ),
                    None,
                )
                if dotnet
                else attribute.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
            )
            result.append(
                _Annotation(
                    name,
                    tuple(_decode(child) or "" for child in args.named_children)
                    if args
                    else (),
                )
            )
    return result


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
    templates = [ann for ann in annotations if ann.name == cr.ROUTE]
    verbs = []
    explicit = False
    for ann in annotations:
        if verb := cr.DOTNET_METHODS.get(ann.name):
            if ann.argument(cr.PATH) is None:
                verbs.append(verb)
            else:
                explicit = True
                for path in _paths(ann):
                    yield verb, path
    if templates:
        for ann in templates:
            for path in _paths(ann):
                for verb in verbs or [METHOD_ANY]:
                    yield verb, path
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
    name = _decode(cls.child_by_field_name(cs.TS_FIELD_NAME)) or ""
    class_route = False
    inherited: list[str] = []
    if dotnet:
        names = {ann.name for ann in annotations}
        class_route = cr.ROUTE in names
        if cr.NON_CONTROLLER in names or not (
            name.endswith(cr.CONTROLLER) or names & cr.DOTNET_CONTROLLERS
        ):
            return
        prefixes = (
            [
                path
                for ann in annotations
                if ann.name == cr.ROUTE
                for path in _paths(ann)
            ]
            if class_route
            else [""]
        )
    else:
        prefixes, inherited = _spring_controller(annotations)
        if not prefixes:
            return
    for method in body.named_children:
        if method.type != cs.TS_METHOD_DECLARATION:
            continue
        attrs = _attributes(method, dotnet)
        action = _decode(method.child_by_field_name(cs.TS_FIELD_NAME)) or ""
        for verb, path in (
            _dotnet_routes(attrs, method, class_route)
            if dotnet
            else _spring_routes(attrs, inherited)
        ):
            paths = (
                _dotnet_paths(prefixes, path, name, action)
                if dotnet
                else (_join(p, path) for p in prefixes)
            )
            for template in paths:
                yield RouteRegistration(verb, template, None, "", method.start_point)


def _nest_decorators(node: Node) -> Iterator[_Annotation]:
    # A decorator before 'export' belongs to the export. Class-body
    # decorators are consecutive siblings of their method in TypeScript.
    if (
        node.type == cs.TS_CLASS_DECLARATION
        and node.parent
        and node.parent.type == cs.TS_EXPORT_STATEMENT
    ):
        yield from _nest_decorators(node.parent)
    sibling = node.prev_named_sibling
    decorators = [
        child for child in node.named_children if child.type == cs.TS_DECORATOR
    ]
    while sibling and sibling.type in (cs.TS_DECORATOR, cs.TS_COMMENT):
        if sibling.type == cs.TS_DECORATOR:
            decorators.append(sibling)
        sibling = sibling.prev_named_sibling
    for decorator in decorators:
        call = next(iter(decorator.named_children), None)
        if not call or call.type != cs.TS_CALL_EXPRESSION:
            continue
        name = _decode(call.child_by_field_name(cs.FIELD_FUNCTION))
        args = call.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
        if not name or not args:
            continue
        arg = next(
            (value for value in args.named_children if value.type != cs.TS_COMMENT),
            None,
        )
        if arg and arg.type == cs.TS_OBJECT:
            options = arg
            arg = _object_entries(options).get(cr.PATH)
            if arg is None and (
                name != cr.CONTROLLER
                or any(
                    item.type == cs.TS_SPREAD_ELEMENT
                    or (
                        (key := item.child_by_field_name(cs.FIELD_KEY))
                        and key.type == cs.TS_JS_COMPUTED_PROPERTY_NAME
                    )
                    for item in options.named_children
                )
            ):
                continue
        yield _Annotation(name, (_decode(arg) or "",) if arg else ())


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
        if method.type != cs.TS_METHOD_DEFINITION:
            continue
        for ann in _nest_decorators(method):
            if verb := cr.NEST_METHODS.get(ann.name):
                for path in _paths(ann):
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
    result: list[_Annotation] = []
    for group in node.children():
        if group.kind() != cs.TS_MODIFIERS:
            continue
        for ann in group.children():
            if ann.kind() != cs.TS_ANNOTATION:
                continue
            for child in ann.children():
                if not child.is_named():
                    continue
                parts = (
                    child.children()
                    if child.kind() == cr.CONSTRUCTOR_INVOCATION
                    else [child]
                )
                if not parts:
                    continue
                args = (
                    tuple(
                        item.text() for item in parts[1].children() if item.is_named()
                    )
                    if len(parts) > 1
                    else ()
                )
                result.append(_Annotation(parts[0].text().split(".")[-1], args))
    return result


def kotlin_routes(root: SgNode) -> Iterator[tuple[int, str]]:
    """Yield identities keyed by the declaration offset used by ast-grep."""
    for cls in root.find_all(kind=cs.TS_CLASS_DECLARATION):
        prefixes, inherited = _spring_controller(_kotlin_annotations(cls))
        if not prefixes:
            continue
        for body in cls.children():
            if body.kind() != cs.TS_CLASS_BODY:
                continue
            for method in body.children():
                if method.kind() != cr.KOTLIN_FUNCTION:
                    continue
                for verb, path in _spring_routes(
                    _kotlin_annotations(method), inherited
                ):
                    for prefix in prefixes:
                        yield (
                            method.range().start.index,
                            f"{verb} {_join(prefix, path)}",
                        )
