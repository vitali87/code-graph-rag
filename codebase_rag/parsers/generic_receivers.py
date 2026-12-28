"""Substitute a class's type parameters at a receiver, never at its declaration."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..types_defs import NodeType
from . import receiver_scopes as rs
from .utils import module_qn_for_entity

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
        cs.TS_ABSTRACT_CLASS_DECLARATION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_GO_TYPE_SPEC,
        cs.TS_RS_STRUCT_ITEM,
    }
)
# Their names stand in the qualified name of a class they hold.
_NAMESPACES = frozenset(
    {
        cs.TS_CSHARP_NAMESPACE_DECLARATION,
        cs.TS_INTERNAL_MODULE,
        cs.TS_RS_MOD_ITEM,
    }
)
# Methods written outside the class: each names the class's type parameters
# in its own words, `impl<A, B> Pair<B, A>` or `func (p *Pair[B, A])`.
_PARTS = frozenset({cs.TS_RS_IMPL_ITEM, cs.TS_GO_METHOD_DECLARATION})
_BODIES = rs.METHODS | {cs.TS_FUNCTION_DECLARATION, cs.TS_DART_FUNCTION_BODY}
# A bare class name in a method of these reads the classes around it first.
_NESTED_CLASS_SCOPE = frozenset(
    {cs.SupportedLanguage.JAVA, cs.SupportedLanguage.CSHARP}
)
_BASES = frozenset({cs.TS_CLASS_HERITAGE, cs.FIELD_SUPERCLASS, cs.TS_CSHARP_BASE_LIST})
_RESULT = re.compile(r"(\w+)\s*\.\s*(\w+)\s*\([^()]*\)")
_PY_GENERIC = frozenset({"Generic", "Protocol"})
# Files whose generic classes are held at once.
_SHAPES_CACHE_SIZE = 64


@dataclass(slots=True)
class _Shape:
    parameters: tuple[str, ...] = ()
    protocol: bool = False
    bases: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    returns: dict[str, str] = field(default_factory=dict)


def _applied(written: str) -> tuple[str, tuple[str, ...]] | None:
    token = rs.type_text(written)
    match = next(rs.applied(token), None)
    if not match or match.text != token:
        return None
    args = tuple(arg.strip() for arg in match.arguments.split(cs.CHAR_COMMA))
    if not all(args):
        return None
    return match.name, args


def _base_types(node: Node) -> Iterator[tuple[str, tuple[str, ...]]]:
    for part in node.named_children:
        if part.type in _BASES or part == node.child_by_field_name(
            cs.FIELD_SUPERCLASSES
        ):
            for match in rs.applied(rs.text(part)):
                if base := _applied(match.text):
                    yield base


def _written_result(method: Node) -> str:
    if method.type == cs.TS_FUNCTION_SIGNATURE and method.named_children:
        return rs.text(method.named_children[0])
    return rs.text(
        method.child_by_field_name(cs.FIELD_RETURN_TYPE)
        or method.child_by_field_name(cs.FIELD_TYPE)
        or method.child_by_field_name(cs.TS_CSHARP_FIELD_RETURNS)
        or method.child_by_field_name(cs.FIELD_RESULT)
    )


def _record_return(
    shape: _Shape, method: Node, names: Mapping[str, str] | None = None
) -> None:
    """`names` turns what the method calls a type parameter into the class's
    own name for it, when it is written outside the class."""
    if method.type == cs.TS_DART_METHOD_SIGNATURE and method.named_children:
        method = method.named_children[0]
    name = rs.text(method.child_by_field_name(cs.FIELD_NAME))
    if not name:
        return
    token = rs.type_text(_written_result(method))
    if token in rs.type_parameters(method):
        token = ""
    if names is not None:
        token = names.get(token, "")
    # An overload set with different return types has no single answer.
    if shape.returns.setdefault(name, token) != token:
        shape.returns[name] = ""


def _record_class(node: Node, shape: _Shape) -> None:
    shape.parameters = rs.type_parameters(node) or shape.parameters
    for base, args in _base_types(node):
        leaf = base.rpartition(cs.SEPARATOR_DOT)[2]
        if leaf in _PY_GENERIC:
            shape.parameters = args
            shape.protocol = leaf == "Protocol"
        else:
            shape.bases.append((base, args))
    body = node.child_by_field_name(cs.FIELD_BODY) if shape.parameters else None
    for member in body.named_children if body else ():
        if member.type in rs.METHODS:
            _record_return(shape, member)


def _record_part(part: Node, prefix: str, shapes: Mapping[str, _Shape]) -> None:
    receiver = part.child_by_field_name(cs.FIELD_RECEIVER)
    if receiver:
        written = next(rs.applied(rs.text(receiver)), None)
        applied = _applied(written.text) if written else None
    else:
        applied = _applied(rs.text(part.child_by_field_name(cs.FIELD_TYPE)))
    shape = shapes.get(f"{prefix}{applied[0]}") if applied else None
    if not applied or not shape or len(applied[1]) != len(shape.parameters):
        return
    # An `impl` for one concrete type says nothing of the others.
    own = applied[1] if receiver else rs.type_parameters(part)
    names = {
        arg: parameter
        for arg, parameter in zip(applied[1], shape.parameters, strict=True)
        if arg in own and applied[1].count(arg) == 1
    }
    if receiver:
        _record_return(shape, part, names)
        return
    body = part.child_by_field_name(cs.FIELD_BODY)
    for member in body.named_children if body else ():
        if member.type in rs.METHODS:
            _record_return(shape, member, names)


@lru_cache(maxsize=_SHAPES_CACHE_SIZE)
def _module_shapes(root: Node) -> Mapping[str, _Shape]:
    """A file's classes by their qualified names below its module, but for
    those a function holds. Keyed on the root node, which tree-sitter compares
    by tree: a bare node id can come back for another file's tree."""
    shapes: dict[str, _Shape] = {}
    parts: list[tuple[Node, str]] = []
    file_scope = next(
        (
            f"{rs.text(node.child_by_field_name(cs.FIELD_NAME))}{cs.SEPARATOR_DOT}"
            for node in root.named_children
            if node.type == cs.TS_CSHARP_FILE_SCOPED_NAMESPACE_DECLARATION
        ),
        "",
    )
    stack = [(node, file_scope) for node in reversed(root.named_children)]
    while stack:
        node, prefix = stack.pop()
        if node.type in _PARTS:
            parts.append((node, prefix))
            continue
        if node.type in _BODIES:
            continue
        if node.type in _CLASSES or node.type in _NAMESPACES:
            name = f"{prefix}{rs.text(node.child_by_field_name(cs.FIELD_NAME))}"
            prefix = f"{name}{cs.SEPARATOR_DOT}"
            if node.type in _CLASSES:
                _record_class(node, shapes.setdefault(name, _Shape()))
        stack.extend((child, prefix) for child in reversed(node.named_children))
    for node, prefix in parts:
        _record_part(node, prefix, shapes)
    return shapes


@dataclass(slots=True)
class _Receiver:
    owner: str
    results: dict[str, str]


class Reader(NamedTuple):
    """Where a type is written: the module, the class around it if the
    language looks there first, and the type parameters that hide classes."""

    module: str
    enclosing: str = ""
    hidden: frozenset[str] = frozenset()


class GenericTypes:
    """Read each requested module's generic signatures once per syntax tree."""

    __slots__ = ("resolver",)

    def __init__(self, resolver: CallResolver) -> None:
        self.resolver = resolver

    def _shape(self, owner: str) -> tuple[str, _Shape] | None:
        module = module_qn_for_entity(
            owner, self.resolver.type_inference.module_qn_to_file_path
        )
        if not module or not (root := self.resolver._cached_module_root(module)):
            return None
        shape = _module_shapes(root).get(owner[len(module) + 1 :])
        return (module, shape) if shape else None

    def _class(self, name: str, reader: Reader) -> str | None:
        if name in reader.hidden:
            return None
        registry = self.resolver.function_registry
        scope = reader.enclosing or reader.module
        while len(scope) >= len(reader.module):
            if registry.get(held := f"{scope}{cs.SEPARATOR_DOT}{name}") == (
                NodeType.CLASS
            ):
                return held
            scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
        qn = self.resolver._chain_class_qn(name, reader.module)
        return qn if registry.get(qn) == NodeType.CLASS else None

    def _only_base(self, owner: str) -> tuple[_Shape, tuple[str, ...], Reader] | None:
        """The one generic class `owner` extends, with the arguments its
        header gives it."""
        parents = self.resolver.class_inheritance.get(owner)
        info = self._shape(owner) if parents else None
        if not parents or not info or len(info[1].bases) != 1:
            return None
        module, shape = info
        base, args = shape.bases[0]
        reader = Reader(module, hidden=frozenset(shape.parameters))
        parent = self._class(base, reader)
        found = self._shape(parent) if parent and parent in parents else None
        return (found[1], args, reader) if found else None

    def receiver(self, spelling: str, reader: Reader) -> _Receiver | None:
        applied = _applied(spelling)
        if not applied and not rs.NAME.fullmatch(spelling):
            return None
        owner = self._class(applied[0] if applied else spelling, reader)
        if not owner:
            return None
        if applied:
            info = self._shape(owner)
            generic = (info[1], applied[1], reader) if info else None
        else:
            generic = self._only_base(owner)
        return self._specialized(owner, *generic) if generic else None

    def _specialized(
        self, owner: str, shape: _Shape, args: Sequence[str], reader: Reader
    ) -> _Receiver | None:
        if not shape.parameters or len(shape.parameters) != len(args):
            return None
        values = {
            param: self._class(arg, reader) or ""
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


@dataclass(slots=True)
class _Binding:
    start: int
    end: int
    sure: int
    receiver: _Receiver | None
    result: str | None = None


@dataclass(slots=True)
class CallerGenerics:
    bindings: dict[str, list[_Binding]] = field(default_factory=dict)

    def visible(self, name: str, pos: int) -> _Binding | None:
        for binding in reversed(self.bindings.get(name, ())):
            if binding.start <= pos < binding.end:
                return binding
        return None

    def _held(self, name: str, pos: int) -> _Binding | None:
        # Past the branch a write stands in, the name may hold either value.
        bound = self.visible(name, pos)
        return bound if bound and pos < bound.sure else None

    def receiver(self, name: str, pos: int) -> _Receiver | None:
        bound = self._held(name, pos)
        return bound.receiver if bound else None

    def result(self, expression: str, pos: int) -> str | None:
        if self.visible(expression, pos):
            held = self._held(expression, pos)
            return held.result if held else None
        call = _RESULT.fullmatch(expression)
        if call and (receiver := self.receiver(call[1], pos)):
            return receiver.results.get(call[2])
        return None


def _local_receiver(
    types: GenericTypes, local: Node, reader: Reader, language: cs.SupportedLanguage
) -> _Receiver | None:
    annotation = local.child_by_field_name(cs.FIELD_TYPE)
    if not annotation and local.type == cs.TS_VARIABLE_DECLARATOR and local.parent:
        annotation = local.parent.child_by_field_name(cs.FIELD_TYPE)
    if annotation and _applied(written := rs.text(annotation)):
        return types.receiver(written, reader)
    if language == cs.SupportedLanguage.PYTHON and (
        value := local.child_by_field_name(cs.FIELD_RIGHT)
    ):
        func = value.child_by_field_name(cs.FIELD_FUNCTION)
        if func and func.type == cs.TS_PY_SUBSCRIPT:
            return types.receiver(rs.text(func), reader)
    return None


def _written_value(local: Node) -> str:
    value = rs.text(local).partition(cs.CHAR_EQUALS)[2].strip()
    return value.removesuffix(cs.CHAR_SEMICOLON).strip()


def _reader(
    caller: Node, module: str, language: cs.SupportedLanguage, class_qn: str | None
) -> Reader:
    nested = language in _NESTED_CLASS_SCOPE and class_qn
    return Reader(
        module, class_qn if nested else "", rs.visible_type_parameters(caller)
    )


def _applies_types(body: Node, language: cs.SupportedLanguage) -> bool:
    # Most bodies have no type application. Avoid another tree walk.
    marker = b"[" if language == cs.SupportedLanguage.PYTHON else b"<"
    return marker in (body.text or b"")


def caller_generics(
    types: GenericTypes,
    caller: Node,
    module: str,
    language: cs.SupportedLanguage,
    class_qn: str | None = None,
) -> CallerGenerics:
    result = CallerGenerics()
    body = rs.body_of(caller, language)
    if not body:
        return result
    reader = _reader(caller, module, language, class_qn)
    end = body.end_byte
    for name, annotation in rs.typed_params(caller):
        if receiver := types.receiver(annotation, reader):
            result.bindings[name] = [_Binding(body.start_byte, end, end, receiver)]
    if not result.bindings and not _applies_types(body, language):
        return result
    for local in rs.caller_locals(body, language):
        receiver = target = None
        if local.node is not None:
            receiver = _local_receiver(types, local.node, reader, language)
            target = result.result(_written_value(local.node), local.node.start_byte)
        if receiver or target is not None or local.name in result.bindings:
            result.bindings.setdefault(local.name, []).append(
                _Binding(local.start, local.end, local.sure, receiver, target)
            )
    return result
