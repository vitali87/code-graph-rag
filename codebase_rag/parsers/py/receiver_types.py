"""Receiver types supplied by Python tests, casts and container operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text as _text
from .flow_bindings import BindingKind, FlowBindings
from .utils import reduce_optional_annotation
from .variable_analyzer import _container_element_type, _split_top_level


def _type_name(text: str | None) -> str | None:
    if not text:
        return None
    name = reduce_optional_annotation(text.strip())
    return (
        name
        if all(part.isidentifier() for part in name.split(cs.SEPARATOR_DOT))
        else None
    )


def _arguments(call: Node) -> list[Node]:
    node = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    return node.named_children if node else []


def _mapping(annotation: str) -> tuple[str, str] | None:
    base, _, args = annotation.partition(cs.PY_ANNOTATION_ARGS_OPEN)
    name = base.rsplit(cs.SEPARATOR_DOT, 1)[-1]
    if name not in cs.PY_MAPPING_ANNOTATIONS or not args.endswith("]"):
        return None
    parts = _split_top_level(args[:-1], cs.CHAR_COMMA)
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else None


def _annotation(expr: Node | None, types: Mapping[str, str]) -> str:
    return types.get(_text(expr) or "", "")


def _target_index(target: Node, name: str) -> int | None:
    if target.type == cs.TS_PY_IDENTIFIER:
        return 0 if _text(target) == name else None
    if target.type not in cs.PY_UNPACKING_TARGET_TYPES:
        return None
    for index, part in enumerate(target.named_children):
        if part.type == cs.TS_PY_LIST_SPLAT_PATTERN:
            return None
        if _text(part) == name:
            return index
    return None


class ReceiverTypes(NamedTuple):
    imports: Mapping[str, str]
    shadowed: frozenset[str]
    needs_flow: bool

    @classmethod
    def for_caller(
        cls, caller: Node, imports: Mapping[str, str], shadowed: frozenset[str]
    ) -> ReceiverTypes:
        # Avoid a flow walk just for ordinary attribute calls. An alias can
        # hide the spelling of cast but always has an import entry.
        source = _text(caller) or ""
        needs_flow = any(
            marker in source
            for marker in (
                cs.PY_ANNOTATION_ARGS_OPEN,
                cs.PY_BUILTIN_ISINSTANCE,
                cs.PY_BUILTIN_ENUMERATE,
                cs.PY_BUILTIN_ZIP,
                cs.PY_BUILTIN_NEXT,
                cs.PY_MAPPING_ITEMS,
                cs.PY_MAPPING_VALUES,
            )
        ) or any(
            value in cs.PY_CAST_FUNCTIONS
            or (value in cs.PY_CAST_MODULES and cs.PY_CAST_NAME in source)
            for value in imports.values()
        )
        return cls(imports, shadowed, needs_flow)

    def _builtin(self, name: str) -> bool:
        return name not in self.shadowed and name not in self.imports

    def _element(self, expr: Node, types: Mapping[str, str]) -> str | None:
        annotation = _annotation(expr, types)
        if pair := _mapping(annotation):
            return _type_name(pair[0])
        return _container_element_type(annotation)

    def _iteration(
        self, clause: Node, name: str, types: Mapping[str, str]
    ) -> str | None:
        target = clause.child_by_field_name(cs.TS_FIELD_LEFT)
        source = clause.child_by_field_name(cs.TS_FIELD_RIGHT)
        if target is None or source is None or source.type != cs.TS_PY_CALL:
            return None
        index = _target_index(target, name)
        func = source.child_by_field_name(cs.FIELD_FUNCTION)
        if index is None or func is None:
            return None
        args = _arguments(source)
        if func.type == cs.TS_PY_ATTRIBUTE:
            if args or not (
                pair := _mapping(
                    _annotation(func.child_by_field_name(cs.FIELD_OBJECT), types)
                )
            ):
                return None
            method = _text(func.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE))
            if method == cs.PY_MAPPING_VALUES and target.type == cs.TS_PY_IDENTIFIER:
                return _type_name(pair[1])
            if method == cs.PY_MAPPING_ITEMS and target.named_child_count == 2:
                return _type_name(pair[index])
            return None
        callee = _text(func)
        if (
            not callee
            or not self._builtin(callee)
            or target.type == cs.TS_PY_IDENTIFIER
        ):
            return None
        if callee == cs.PY_BUILTIN_ENUMERATE and args and target.named_child_count == 2:
            return cs.PY_TYPE_INT if index == 0 else self._element(args[0], types)
        if callee == cs.PY_BUILTIN_ZIP:
            values = [arg for arg in args if arg.type != cs.TS_PY_KEYWORD_ARGUMENT]
            if len(values) == target.named_child_count:
                return self._element(values[index], types)
        return None

    def _expression(self, value: Node, types: Mapping[str, str]) -> str | None:
        if value.type == cs.TS_PY_SUBSCRIPT:
            if value.named_child_count != 2 or any(
                child.type == cs.TS_PY_SLICE for child in value.named_children
            ):
                return None
            annotation = _annotation(value.child_by_field_name(cs.FIELD_VALUE), types)
            if pair := _mapping(annotation):
                return _type_name(pair[1])
            base = annotation.partition(cs.PY_ANNOTATION_ARGS_OPEN)[0]
            if base.rsplit(cs.SEPARATOR_DOT, 1)[-1] in cs.PY_INDEXABLE_ANNOTATIONS:
                return _container_element_type(annotation)
            return None
        if value.type != cs.TS_PY_CALL:
            return None
        name = _text(value.child_by_field_name(cs.FIELD_FUNCTION))
        if not name:
            return None
        head, dot, tail = name.partition(cs.SEPARATOR_DOT)
        args = _arguments(value)
        if head in self.shadowed or not args:
            return None
        imported = self.imports.get(head)
        if (
            imported
            and imported + dot + tail in cs.PY_CAST_FUNCTIONS
            and len(args) == 2
        ):
            return _type_name(_text(args[0]))
        if (
            name == cs.PY_BUILTIN_NEXT
            and self._builtin(name)
            and len(args) == 1
            and args[0].type == cs.TS_PY_CALL
            and _text(args[0].child_by_field_name(cs.FIELD_FUNCTION))
            == cs.PY_BUILTIN_ITER
            and self._builtin(cs.PY_BUILTIN_ITER)
            and len(inner := _arguments(args[0])) == 1
        ):
            return self._element(inner[0], types)
        return None

    def at(
        self,
        call: Node,
        receiver: Node,
        types: Mapping[str, str],
        flow: FlowBindings | None,
    ) -> str | None:
        if receiver.type != cs.TS_PY_IDENTIFIER:
            return self._expression(receiver, types)
        if not flow or not (name := _text(receiver)):
            return None
        bindings = flow.at(call)
        if not bindings:
            parent = call.parent
            while parent is not None and parent.type not in cs.PY_NESTED_SCOPE_TYPES:
                if parent.type in cs.PY_COMPREHENSION_TYPES:
                    for clause in parent.named_children:
                        if clause.type == cs.TS_PY_FOR_IN_CLAUSE:
                            if item := self._iteration(clause, name, types):
                                return item
                parent = parent.parent
            return None
        guards = {binding.narrowed for binding in bindings}
        if (
            len(guards) == 1
            and (guard := next(iter(guards))) is not None
            and self._builtin(cs.PY_BUILTIN_ISINSTANCE)
        ):
            return _type_name(_text(guard))
        if len(bindings) != 1:
            return None
        binding = next(iter(bindings))
        if binding.value is None:
            return None
        if binding.kind == BindingKind.OPAQUE:
            return self._iteration(binding.value, name, types)
        if binding.kind == BindingKind.ASSIGN:
            return self._expression(binding.value, types)
        return None
