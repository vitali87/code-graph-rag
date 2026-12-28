"""Receiver types supplied by Python tests, casts and container operations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text as _text
from .flow_bindings import ENTRY, Binding, BindingKind, FlowBindings
from .module_vars import Holds, ModuleName
from .utils import binds_around_call, reduce_optional_annotation
from .variable_analyzer import _split_top_level

# How many plain copies (`rows = items`) a container is followed through.
_MAX_COPIES = 8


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


def _root_name(expr: Node) -> str:
    return (_text(expr) or "").partition(cs.SEPARATOR_DOT)[0]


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


def _written_annotation(value: Node) -> str:
    """The annotation of the assignment that gives a name this value."""
    parent = value.parent
    if parent is None or parent.type != cs.TS_PY_ASSIGNMENT:
        return ""
    return (_text(parent.child_by_field_name(cs.TS_FIELD_TYPE)) or "").strip()


def needs_flow(caller: Node, imports: Mapping[str, str]) -> bool:
    """Whether a caller's text holds anything that can type a local receiver.

    Avoids a flow walk for ordinary attribute calls. An alias can hide the
    spelling of cast but always has an import entry.
    """
    source = _text(caller) or ""
    return any(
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


class _Site(NamedTuple):
    """Where an expression is read: the locals' types, and the comprehension
    clauses and lambdas around it."""

    types: Mapping[str, str]
    binders: tuple[Node, ...]

    def rebinds(self, name: str) -> bool:
        return any(binds_around_call(binder, name) for binder in self.binders)


class ReceiverTypes(NamedTuple):
    imports: Mapping[str, str]
    # The names the caller binds itself, its parameters included.
    shadowed: frozenset[str]
    params: frozenset[str]
    # What each name the module binds holds, and the functions and classes
    # the module defines under a builtin's name.
    module_names: Mapping[str, ModuleName]
    needs_flow: bool
    flow: Callable[[], FlowBindings]
    # The type one binding of a local gives it.
    binding_type: Callable[[Binding, str, Mapping[str, str]], str | None]
    # What a standard container's annotation says it iterates, and whether
    # an annotation's head names a standard container at all.
    element_type: Callable[[str], str | None]
    is_standard: Callable[[str], bool]

    def _builtin(self, name: str) -> bool:
        return not (
            name in self.shadowed or name in self.imports or name in self.module_names
        )

    def _imported(self, name: str) -> str | None:
        """What an import binds `name` to, unless the caller or the module
        gives the name another value."""
        if name in self.shadowed:
            return None
        held = self.module_names.get(name)
        if held is not None and held.holds is not Holds.IMPORT:
            return None
        return self.imports.get(name)

    def _class_name(self, expr: Node) -> str | None:
        """The class a test or cast names, if the name still means it here."""
        name = _type_name(_text(expr))
        if not name:
            return None
        head = name.partition(cs.SEPARATOR_DOT)[0]
        held = self.module_names.get(head)
        if head in self.shadowed or (held and held.holds is Holds.UNKNOWN):
            return None
        return name

    def replaced(self, written: str, binders: tuple[Node, ...]) -> bool:
        """Whether the container `written` starts with a name that holds
        another value on some path, so its one type for the whole caller may
        not be the one a read sees."""
        root = written.partition(cs.SEPARATOR_DOT)[0]
        if _Site({}, binders).rebinds(root):
            return True
        flow = self.flow()
        return root in flow.rebound or (root in self.params and root in flow.tracked)

    # Containers -----------------------------------------------------------

    def _container(self, expr: Node | None, site: _Site, copies: int = 0) -> str:
        """The annotation a container has where `expr` reads it."""
        if expr is None or not (name := _text(expr)):
            return ""
        if site.rebinds(_root_name(expr)):
            return ""
        if expr.type != cs.TS_PY_IDENTIFIER:
            rebound = _root_name(expr) in self.flow().rebound
            return "" if rebound else site.types.get(name, "")
        if name not in self.flow().tracked:
            return site.types.get(name, "")
        bindings = self.flow().reads(expr)
        if bindings and name not in self.params and len(bindings) > 1:
            # A local read before it is bound raises: no value reaches it.
            bindings -= {ENTRY}
        held = {
            self._bound_container(binding, name, site, copies)
            for binding in bindings or ()
        }
        return held.pop() if len(held) == 1 else ""

    def _bound_container(
        self, binding: Binding, name: str, site: _Site, copies: int
    ) -> str:
        value = binding.value if binding.kind == BindingKind.ASSIGN else None
        if value is not None:
            if annotation := _written_annotation(value):
                return annotation
            if value.type == cs.TS_PY_IDENTIFIER:
                if copies >= _MAX_COPIES:
                    return ""
                return self._container(value, site, copies + 1)
        if name not in self.flow().rebound and name not in self.params:
            # One binding: the map's passes typed the local from it.
            return site.types.get(name, "")
        return self.binding_type(binding, name, site.types) or ""

    def _mapping(self, expr: Node | None, site: _Site) -> tuple[str, str] | None:
        """The key and value types of a standard mapping."""
        annotation = self._container(expr, site)
        base, _, args = annotation.partition(cs.PY_ANNOTATION_ARGS_OPEN)
        name = base.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if (
            name not in cs.PY_MAPPING_ANNOTATIONS
            or not args.endswith(cs.PY_ANNOTATION_ARGS_CLOSE)
            or not self.is_standard(base)
        ):
            return None
        parts = _split_top_level(args[:-1], cs.CHAR_COMMA)
        return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else None

    def _element(self, expr: Node, site: _Site) -> str | None:
        if pair := self._mapping(expr, site):
            return _type_name(pair[0])
        return self.element_type(self._container(expr, site))

    # Loops ----------------------------------------------------------------

    def _iteration(self, clause: Node, name: str, site: _Site) -> str | None:
        """What a `for` clause over a call gives the target `name`."""
        target = clause.child_by_field_name(cs.TS_FIELD_LEFT)
        source = clause.child_by_field_name(cs.TS_FIELD_RIGHT)
        if target is None or source is None or source.type != cs.TS_PY_CALL:
            return None
        index = _target_index(target, name)
        func = source.child_by_field_name(cs.FIELD_FUNCTION)
        if index is None or func is None:
            return None
        if func.type == cs.TS_PY_ATTRIBUTE:
            return self._mapping_view(func, target, index, _arguments(source), site)
        return self._builtin_view(func, target, index, _arguments(source), site)

    def _mapping_view(
        self, func: Node, target: Node, index: int, args: list[Node], site: _Site
    ) -> str | None:
        """`for value in m.values()`, `for key, value in m.items()`."""
        method = _text(func.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE))
        if method == cs.PY_MAPPING_VALUES:
            index, fits = 1, target.type == cs.TS_PY_IDENTIFIER
        else:
            fits = method == cs.PY_MAPPING_ITEMS and target.named_child_count == 2
        if args or not fits:
            return None
        pair = self._mapping(func.child_by_field_name(cs.FIELD_OBJECT), site)
        return _type_name(pair[index]) if pair else None

    def _builtin_view(
        self, func: Node, target: Node, index: int, args: list[Node], site: _Site
    ) -> str | None:
        """`for i, item in enumerate(items)`, `for a, b in zip(xs, ys)`."""
        callee = _text(func)
        if (
            not callee
            or not self._builtin(callee)
            or target.type == cs.TS_PY_IDENTIFIER
        ):
            return None
        if callee == cs.PY_BUILTIN_ENUMERATE and args and target.named_child_count == 2:
            return cs.PY_TYPE_INT if index == 0 else self._element(args[0], site)
        if callee == cs.PY_BUILTIN_ZIP:
            values = [arg for arg in args if arg.type != cs.TS_PY_KEYWORD_ARGUMENT]
            if len(values) == target.named_child_count:
                return self._element(values[index], site)
        return None

    # Values ---------------------------------------------------------------

    def _expression(self, value: Node, site: _Site) -> str | None:
        if value.type == cs.TS_PY_SUBSCRIPT:
            return self._item(value, site)
        if value.type != cs.TS_PY_CALL:
            return None
        return self._cast(value) or self._next_element(value, site)

    def _item(self, subscript: Node, site: _Site) -> str | None:
        """`items[0]`, `by_name[key]`."""
        if subscript.named_child_count != 2 or any(
            child.type == cs.TS_PY_SLICE for child in subscript.named_children
        ):
            return None
        container = subscript.child_by_field_name(cs.FIELD_VALUE)
        if pair := self._mapping(container, site):
            return _type_name(pair[1])
        annotation = self._container(container, site)
        base = annotation.partition(cs.PY_ANNOTATION_ARGS_OPEN)[0]
        if base.rsplit(cs.SEPARATOR_DOT, 1)[-1] in cs.PY_INDEXABLE_ANNOTATIONS:
            return self.element_type(annotation)
        return None

    def _cast(self, call: Node) -> str | None:
        """`cast(Store, value)`, under whatever name the module imports it."""
        name = _text(call.child_by_field_name(cs.FIELD_FUNCTION)) or ""
        head, dot, tail = name.partition(cs.SEPARATOR_DOT)
        imported = self._imported(head)
        args = _arguments(call)
        if (
            not imported
            or f"{imported}{dot}{tail}" not in cs.PY_CAST_FUNCTIONS
            or len(args) != 2
        ):
            return None
        return self._class_name(args[0])

    def _next_element(self, call: Node, site: _Site) -> str | None:
        """`next(iter(items))`."""
        for builtin in (cs.PY_BUILTIN_NEXT, cs.PY_BUILTIN_ITER):
            if (
                call.type != cs.TS_PY_CALL
                or _text(call.child_by_field_name(cs.FIELD_FUNCTION)) != builtin
                or not self._builtin(builtin)
                or len(args := _arguments(call)) != 1
            ):
                return None
            call = args[0]
        return self._element(call, site)

    def _bound(
        self, bindings: frozenset[Binding], name: str, site: _Site
    ) -> str | None:
        """What the bindings that reach a call through a local make it."""
        guards = {binding.narrowed for binding in bindings}
        if (
            len(guards) == 1
            and (guard := next(iter(guards))) is not None
            and self._builtin(cs.PY_BUILTIN_ISINSTANCE)
            and (tested := self._class_name(guard))
        ):
            return tested
        if len(bindings) != 1:
            return None
        binding = next(iter(bindings))
        if binding.value is None:
            return None
        if binding.kind == BindingKind.OPAQUE:
            return self._iteration(binding.value, name, site)
        if binding.kind == BindingKind.ASSIGN:
            return self._expression(binding.value, site)
        return None

    def at(
        self,
        call: Node,
        receiver: Node,
        types: Mapping[str, str],
        binders: tuple[Node, ...],
    ) -> str | None:
        """The type of `receiver` at `call`, None when nothing here gives it
        one. `binders`: the comprehension clauses and lambdas around the call,
        outermost first."""
        if receiver.type != cs.TS_PY_IDENTIFIER:
            return self._expression(receiver, _Site(types, binders))
        if not self.needs_flow or not (name := _text(receiver)):
            return None
        for position in range(len(binders) - 1, -1, -1):
            # The innermost clause or lambda that binds the name decides it.
            if binds_around_call(binder := binders[position], name):
                if binder.type == cs.TS_PY_LAMBDA:
                    return None
                return self._iteration(binder, name, _Site(types, binders[:position]))
        if bindings := self.flow().at(call):
            return self._bound(bindings, name, _Site(types, binders))
        return None
