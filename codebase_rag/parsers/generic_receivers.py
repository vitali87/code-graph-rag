"""Substitute a class's type parameters at a receiver, never at its declaration."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from tree_sitter import Node

from .. import constants as cs
from ..types_defs import NodeType
from .utils import module_qn_for_entity, safe_decode_text

if TYPE_CHECKING:
    from .call_resolver import CallResolver


LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.PYTHON,
        cs.SupportedLanguage.TS,
        cs.SupportedLanguage.TSX,
        cs.SupportedLanguage.JAVA,
        cs.SupportedLanguage.CSHARP,
        cs.SupportedLanguage.DART,
        cs.SupportedLanguage.RUST,
        cs.SupportedLanguage.GO,
    }
)
_CLASSES = frozenset(
    {
        cs.TS_CLASS_DECLARATION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_GO_TYPE_SPEC,
        cs.TS_RS_STRUCT_ITEM,
        cs.TS_RS_IMPL_ITEM,
    }
)
_METHODS = frozenset(
    {
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_METHOD_DEFINITION,
        cs.TS_METHOD_DECLARATION,
        cs.TS_RS_FUNCTION_ITEM,
        cs.TS_FUNCTION_SIGNATURE,
        cs.TS_METHOD_SIGNATURE,
    }
)
_LOCALS = frozenset(
    {
        cs.TS_VARIABLE_DECLARATOR,
        cs.TS_ASSIGNMENT_EXPRESSION,
        cs.TS_RS_LET_DECLARATION,
        cs.TS_PY_ASSIGNMENT,
        cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION,
        cs.TS_GO_SHORT_VAR_DECLARATION,
    }
)
_BASES = frozenset({cs.TS_CLASS_HERITAGE, cs.FIELD_SUPERCLASS, cs.TS_CSHARP_BASE_LIST})
_PARAMETER_LISTS = frozenset(
    {
        cs.TS_CSHARP_PARAMETER_LIST,
        cs.TS_JAVA_FORMAL_PARAMETERS,
        cs.TS_DART_FORMAL_PARAMETER_LIST,
        cs.FIELD_PARAMETERS,
    }
)
# Match simple type applications only. Nested or partial argument lists
# cannot be zipped safely with the declaration's parameters.
_APPLIED = re.compile(r"([\w.]+)(?:<([\w.,\s]+)>|\[([\w.,\s]+)\])")
_NAME = re.compile(r"[A-Za-z_]\w*")
_RESULT = re.compile(r"(\w+)\s*\.\s*(\w+)\s*\([^()]*\)")
_PY_GENERIC = frozenset({"Generic", "Protocol"})
_BORROW = re.compile(r"^&(?:'\w+\s+)?(?:mut\s+)?")
_DECLARATION_PARAMS = frozenset(
    {cs.TS_FIELD_TYPE_PARAMETERS, cs.TS_CSHARP_TYPE_PARAMETER_LIST}
)


@dataclass(slots=True)
class _Shape:
    parameters: tuple[str, ...] = ()
    protocol: bool = False
    bases: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    returns: dict[str, str] = field(default_factory=dict)


def _text(node: Node | None) -> str:
    return (safe_decode_text(node) or "").strip() if node is not None else ""


def _type_text(text: str) -> str:
    return _BORROW.sub("", text.lstrip(":* ").strip("'\""))


def _applied(text: str) -> tuple[str, tuple[str, ...]] | None:
    match = _APPLIED.fullmatch(_type_text(text))
    if not match:
        return None
    args = tuple(arg.strip() for arg in (match[2] or match[3]).split(cs.CHAR_COMMA))
    if not all(args):
        return None
    return match[1], args


def _parameters(node: Node) -> tuple[str, ...]:
    params = node.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS) or next(
        (n for n in node.named_children if n.type in _DECLARATION_PARAMS), None
    )
    if not params:
        return ()
    return tuple(
        name for param in params.named_children for name in _parameter_names(param)
    )


def _parameter_names(param: Node) -> Iterator[str]:
    if param.type == cs.TS_GO_TYPE_PARAMETER_DECLARATION:
        for name in param.children_by_field_name(cs.FIELD_NAME):
            yield _text(name)
    elif match := _NAME.match(_text(param)):
        yield match[0]


def _base_types(node: Node) -> Iterator[tuple[str, tuple[str, ...]]]:
    for part in node.named_children:
        if part.type in _BASES or part == node.child_by_field_name(
            cs.FIELD_SUPERCLASSES
        ):
            for match in _APPLIED.finditer(_text(part)):
                if base := _applied(match[0]):
                    yield base


def _record_return(shape: _Shape, method: Node) -> None:
    if method.type == cs.TS_DART_METHOD_SIGNATURE and method.named_children:
        method = method.named_children[0]
    name = _text(method.child_by_field_name(cs.FIELD_NAME))
    result = (
        method.child_by_field_name(cs.FIELD_RETURN_TYPE)
        or method.child_by_field_name(cs.FIELD_TYPE)
        or method.child_by_field_name(cs.TS_CSHARP_FIELD_RETURNS)
        or method.child_by_field_name(cs.FIELD_RESULT)
    )
    if method.type == cs.TS_FUNCTION_SIGNATURE and method.named_children:
        result = method.named_children[0]
    token = _type_text(_text(result))
    if token in _parameters(method):
        token = ""
    if receiver := method.child_by_field_name(cs.FIELD_RECEIVER):
        # Go binds the receiver's parameters by position, so a method on
        # Box[V] can use another name than the one on type Box[T any].
        if match := _APPLIED.search(_text(receiver)):
            args = _applied(match[0])
            if args and len(args[1]) == len(shape.parameters):
                token = dict(zip(args[1], shape.parameters, strict=True)).get(
                    token, token
                )
    # An overload set with different return types has no single answer.
    if name:
        previous = shape.returns.setdefault(name, token)
        if previous != token:
            shape.returns[name] = ""


def _class_shape(node: Node, shapes: dict[str, _Shape]) -> None:
    name = _text(node.child_by_field_name(cs.FIELD_NAME))
    if node.type == cs.TS_RS_IMPL_ITEM:
        applied = _applied(_text(node.child_by_field_name(cs.FIELD_TYPE)))
        if not applied:
            return
        name = applied[0]
    if not name:
        return
    shape = shapes.setdefault(name, _Shape())
    shape.parameters = _parameters(node) or shape.parameters
    for base, args in _base_types(node):
        if base.split(cs.SEPARATOR_DOT)[-1] in _PY_GENERIC:
            shape.parameters = args
            shape.protocol = base.split(cs.SEPARATOR_DOT)[-1] == "Protocol"
        else:
            shape.bases.append((base, args))
    if shape.parameters and (body := node.child_by_field_name(cs.FIELD_BODY)):
        for member in body.named_children:
            if member.type in _METHODS:
                _record_return(shape, member)


def _module_shapes(root: Node) -> dict[str, _Shape]:
    shapes: dict[str, _Shape] = {}
    go_methods: list[tuple[str, Node]] = []
    stack = list(reversed(root.named_children))
    while stack:
        node = stack.pop()
        if node.type in _CLASSES:
            _class_shape(node, shapes)
        elif node.type == cs.TS_GO_METHOD_DECLARATION and (
            receiver := node.child_by_field_name(cs.FIELD_RECEIVER)
        ):
            if match := _APPLIED.search(_text(receiver)):
                go_methods.append((match[1], node))
        elif node.type not in _METHODS and node.type not in (
            cs.TS_FUNCTION_DECLARATION,
            cs.TS_DART_FUNCTION_BODY,
        ):
            stack.extend(reversed(node.named_children))
    for owner, method in go_methods:
        if owner in shapes:
            _record_return(shapes[owner], method)
    return shapes


@dataclass(slots=True)
class _Receiver:
    owner: str
    results: dict[str, str]


class GenericTypes:
    """Read each requested module's generic signatures once per syntax tree."""

    __slots__ = ("resolver", "modules")

    def __init__(self, resolver: CallResolver) -> None:
        self.resolver = resolver
        self.modules: dict[str, tuple[int, dict[str, _Shape]]] = {}

    def _shape(self, owner: str) -> tuple[str, _Shape] | None:
        module = module_qn_for_entity(
            owner, self.resolver.type_inference.module_qn_to_file_path
        )
        if not module or not (root := self.resolver._cached_module_root(module)):
            return None
        cached = self.modules.get(module)
        if not cached or cached[0] != root.id:
            cached = root.id, _module_shapes(root)
            self.modules[module] = cached
        leaf = owner.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        return (module, shape) if (shape := cached[1].get(leaf)) else None

    def _class(self, name: str, module: str) -> str | None:
        direct = f"{module}{cs.SEPARATOR_DOT}{name}"
        if self.resolver.function_registry.get(direct) == NodeType.CLASS:
            return direct
        qn = self.resolver._chain_class_qn(name, module)
        return qn if self.resolver.function_registry.get(qn) == NodeType.CLASS else None

    def receiver(self, spelling: str, module: str) -> _Receiver | None:
        applied = _applied(spelling)
        if not applied and not _NAME.fullmatch(spelling):
            return None
        name, args = applied or (spelling, ())
        owner = self._class(name, module)
        if not owner or not (applied or self.resolver.class_inheritance.get(owner)):
            return None
        info = self._shape(owner)
        if not info:
            return None
        defining_module, shape = info
        if not applied:
            if len(shape.bases) != 1:
                return None
            base, args = shape.bases[0]
            parent = self._class(base, defining_module)
            if not parent or parent not in self.resolver.class_inheritance.get(
                owner, ()
            ):
                return None
            info = self._shape(parent)
            if not info:
                return None
            module, shape = defining_module, info[1]
        if not shape.parameters or len(shape.parameters) != len(args):
            return None
        values = {
            param: self._class(arg, module) or ""
            for param, arg in zip(shape.parameters, args, strict=True)
        }
        if shape.protocol and not any(values.values()):
            return None
        return _Receiver(
            owner,
            {
                key: values[result]
                for key, result in shape.returns.items()
                if result in values
            },
        )


def _typed_params(caller: Node) -> Iterator[tuple[str, str]]:
    params = next(
        (c for c in caller.named_children if c.type in _PARAMETER_LISTS), None
    )
    if not params:
        return
    for param in params.named_children:
        name = param.child_by_field_name(cs.FIELD_NAME) or param.child_by_field_name(
            cs.TS_FIELD_PATTERN
        )
        annotation = _text(param.child_by_field_name(cs.FIELD_TYPE))
        if param.type in (cs.TS_PY_TYPED_PARAMETER, cs.TS_PY_TYPED_DEFAULT_PARAMETER):
            name = param.named_children[0]
        if name and not annotation and param.type == cs.TS_DART_FORMAL_PARAMETER:
            annotation = _text(param).removesuffix(_text(name)).strip()
        if name and annotation:
            yield _text(name), _type_text(annotation)


def _local_nodes(body: Node) -> Iterator[tuple[Node, int]]:
    stack = [(body, body.end_byte)]
    while stack:
        node, end = stack.pop()
        if node.type in _LOCALS:
            yield node, end
        elif node.type not in _METHODS and node.type != cs.TS_FUNCTION_DECLARATION:
            if node.type in (cs.TS_STATEMENT_BLOCK, cs.TS_RS_BLOCK):
                end = node.end_byte
            stack.extend((child, end) for child in reversed(node.named_children))


@dataclass(slots=True)
class _Binding:
    start: int
    end: int
    receiver: _Receiver | None
    result: str | None = None


@dataclass(slots=True)
class CallerGenerics:
    bindings: dict[str, list[_Binding]] = field(default_factory=dict)

    def _visible(self, name: str, pos: int) -> _Binding | None:
        for binding in reversed(self.bindings.get(name, ())):
            if binding.start <= pos < binding.end:
                return binding
        return None

    def receiver(self, name: str, pos: int) -> _Receiver | None:
        bound = self._visible(name, pos)
        return bound.receiver if bound else None

    def result(self, expression: str, pos: int) -> str | None:
        if local := self._visible(expression, pos):
            return local.result
        call = _RESULT.fullmatch(expression)
        if call and (receiver := self.receiver(call[1], pos)):
            return receiver.results.get(call[2])
        return None


def _local_receiver(
    types: GenericTypes, local: Node, module: str, language: cs.SupportedLanguage
) -> _Receiver | None:
    annotation = local.child_by_field_name(cs.FIELD_TYPE)
    if not annotation and local.type == cs.TS_VARIABLE_DECLARATOR and local.parent:
        annotation = local.parent.child_by_field_name(cs.FIELD_TYPE)
    if annotation and _applied(text := _text(annotation)):
        return types.receiver(text, module)
    if language == cs.SupportedLanguage.PYTHON and (
        value := local.child_by_field_name(cs.FIELD_RIGHT)
    ):
        func = value.child_by_field_name(cs.FIELD_FUNCTION)
        if func and func.type == cs.TS_PY_SUBSCRIPT:
            return types.receiver(_text(func), module)
    return None


def caller_generics(
    types: GenericTypes, caller: Node, module: str, language: cs.SupportedLanguage
) -> CallerGenerics:
    result = CallerGenerics()
    body = caller.child_by_field_name(cs.FIELD_BODY)
    if language == cs.SupportedLanguage.DART:
        body = caller.next_named_sibling
    if not body:
        return result
    for name, annotation in _typed_params(caller):
        if receiver := types.receiver(annotation, module):
            result.bindings[name] = [_Binding(body.start_byte, body.end_byte, receiver)]
    if not result.bindings:
        # Most bodies have no type application. Avoid another tree walk.
        marker = b"[" if language == cs.SupportedLanguage.PYTHON else b"<"
        if marker not in (body.text or b""):
            return result
    for local, end in _local_nodes(body):
        name = _text(
            local.child_by_field_name(cs.FIELD_NAME)
            or local.child_by_field_name(cs.TS_FIELD_PATTERN)
            or local.child_by_field_name(cs.FIELD_LEFT)
        )
        if not name or not name.isidentifier():
            continue
        receiver = _local_receiver(types, local, module, language)
        value = (
            _text(local)
            .partition(cs.CHAR_EQUALS)[2]
            .strip()
            .removesuffix(cs.CHAR_SEMICOLON)
            .strip()
        )
        target = result.result(value, local.start_byte)
        if receiver or target is not None or name in result.bindings:
            result.bindings.setdefault(name, []).append(
                _Binding(local.end_byte, end, receiver, target)
            )
    return result
