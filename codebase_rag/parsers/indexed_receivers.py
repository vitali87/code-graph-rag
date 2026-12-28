"""Resolve a method on one element, keeping the container's own type intact."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

from .. import constants as cs
from ..constants import indexed_receivers as ir
from . import receiver_scopes as rs
from .generic_receivers import LANGUAGES
from .receiver_scopes import text as _text

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from tree_sitter import Node


_LANGUAGES = LANGUAGES | {cs.SupportedLanguage.CPP, cs.SupportedLanguage.JS}
_CLASSES = frozenset(
    {
        cs.TS_CLASS_DECLARATION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_GO_TYPE_SPEC,
        cs.TS_RS_STRUCT_ITEM,
        cs.TS_ABSTRACT_CLASS_DECLARATION,
    }
)
_SUBSCRIPTS = frozenset(
    {
        cs.TS_SUBSCRIPT_EXPRESSION,
        cs.TS_PY_SUBSCRIPT,
        cs.TS_GO_INDEX_EXPRESSION,
        cs.TS_JAVA_ARRAY_ACCESS,
        cs.TS_CSHARP_ELEMENT_ACCESS_EXPRESSION,
    }
)
_CALLS = frozenset(
    {
        cs.TS_CALL_EXPRESSION,
        cs.TS_PY_CALL,
        cs.TS_JAVA_METHOD_INVOCATION,
        cs.TS_CSHARP_INVOCATION_EXPRESSION,
    }
)


class Access(NamedTuple):
    container: str
    member: str
    is_slice: bool = False


def dart_access(call: Node) -> Access | None:
    # Dart's selectors are siblings: children, [i], .render, ().
    method = call.prev_named_sibling
    index = method.prev_named_sibling if method else None
    base = index.prev_named_sibling if index else None
    if not base or not _text(index).startswith("["):
        return None
    name = _text(method).removeprefix(".")
    return Access(_text(base), name) if name.isidentifier() else None


def _receiver_and_member(
    call: Node, language: cs.SupportedLanguage
) -> tuple[Node | None, Node | None]:
    if language == cs.SupportedLanguage.JAVA:
        return (
            call.child_by_field_name(cs.FIELD_OBJECT),
            call.child_by_field_name(cs.FIELD_NAME),
        )
    function = call.child_by_field_name(cs.FIELD_FUNCTION)
    if not function or function.named_child_count < 2:
        return None, None
    return function.named_child(0), function.named_child(function.named_child_count - 1)


def access(call: Node, language: cs.SupportedLanguage) -> Access | None:
    if language not in _LANGUAGES:
        return None
    if language == cs.SupportedLanguage.DART and call.type == cs.TS_DART_SELECTOR:
        return dart_access(call)
    if call.type not in _CALLS:
        return None
    receiver, member = _receiver_and_member(call, language)
    if (
        not receiver
        or receiver.type not in _SUBSCRIPTS
        or not receiver.named_child_count
    ):
        return None
    if language in cs.JS_TS_LANGUAGES:
        index = receiver.child_by_field_name(cs.TS_FIELD_INDEX)
        if not index or index.type in cs.TS_PROPERTY_NAME_INDEX_TYPES:
            return None
    is_slice = language == cs.SupportedLanguage.PYTHON and any(
        child.type == cs.TS_PY_SLICE for child in receiver.named_children
    )
    return Access(_text(receiver.named_child(0)), _text(member), is_slice)


def _element(spelling: str, language: cs.SupportedLanguage) -> str | None:
    if language == cs.SupportedLanguage.GO:
        match = ir.GO_ARRAY.fullmatch(spelling)
    elif language == cs.SupportedLanguage.PYTHON:
        match = ir.PY_LIST.fullmatch(spelling)
    elif language == cs.SupportedLanguage.RUST:
        match = ir.RUST_TRAIT.fullmatch(spelling) or ir.SEQUENCE.fullmatch(spelling)
    else:
        match = ir.ARRAY.fullmatch(spelling) or ir.SEQUENCE.fullmatch(spelling)
    return match[1] if match else None


def _java_element(resolved: str) -> str | None:
    element = resolved.removesuffix(cs.JAVA_ARRAY_SUFFIX)
    nested = element.endswith(cs.JAVA_ARRAY_SUFFIX)
    return None if nested or element == resolved else element


def _dart_fields(node: Node) -> Iterator[tuple[str, str]]:
    children = node.named_children
    for idx, child in enumerate(children):
        if child.type == cs.TS_DART_INITIALIZED_IDENTIFIER_LIST and idx >= 2:
            spelling = _text(children[idx - 2]) + _text(children[idx - 1])
            for item in child.named_children:
                yield _text(item).partition("=")[0].strip(), spelling


def _typed_fields(node: Node) -> Iterator[tuple[str, str]]:
    spelling = _text(node.child_by_field_name(cs.FIELD_TYPE)).lstrip(": ")
    if not spelling:
        return
    if name := node.child_by_field_name(cs.FIELD_NAME):
        yield _text(name), spelling
    for declared in node.named_children:
        if declared.type == cs.TS_VARIABLE_DECLARATOR:
            yield _text(declared.child_by_field_name(cs.FIELD_NAME)), spelling


def _declared_fields(
    node: Node, language: cs.SupportedLanguage
) -> Iterator[tuple[str, str]]:
    if node.type == cs.TS_PY_ASSIGNMENT:
        left = _text(node.child_by_field_name(cs.FIELD_LEFT))
        if left.startswith("self."):
            yield left.partition(".")[2], _text(node.child_by_field_name(cs.FIELD_TYPE))
    elif language == cs.SupportedLanguage.DART and node.type == cs.TS_DART_DECLARATION:
        yield from _dart_fields(node)
    elif node.type in (cs.TS_FIELD_DECLARATION, cs.TS_PUBLIC_FIELD_DEFINITION):
        yield from _typed_fields(node)


# Callers of one file come together, so one file's fields are enough.
@lru_cache(maxsize=1)
def _field_index(
    root: Node, language: cs.SupportedLanguage
) -> Mapping[str, dict[str, str]]:
    """The written types of each class's fields, by the names of the classes
    around it. Keyed on the root node, which tree-sitter compares by tree: a
    bare node id can come back for another file's tree."""
    classes: dict[str, dict[str, str]] = {}
    stack = [(root, "")]
    while stack:
        node, owner = stack.pop()
        if node.type in _CLASSES:
            name = _text(node.child_by_field_name(cs.FIELD_NAME))
            owner = f"{owner}{cs.SEPARATOR_DOT}{name}" if owner else name
            classes.setdefault(owner, {})
        elif owner:
            fields = classes[owner]
            for name, spelling in _declared_fields(node, language):
                if fields.setdefault(name, spelling) != spelling:
                    fields[name] = ""
        stack.extend((child, owner) for child in node.named_children)
    return classes


def _field_type(
    caller: Node, class_qn: str, name: str, language: cs.SupportedLanguage
) -> str:
    root = caller
    while root.parent:
        root = root.parent
    classes = _field_index(root, language)
    path = class_qn
    while path:
        if path in classes:
            return classes[path].get(name, "")
        path = path.partition(cs.SEPARATOR_DOT)[2]
    return ""


class _Locals(NamedTuple):
    """One caller's parameters, the names its body binds, and the type
    parameters that no class stands behind."""

    caller: Node
    parameters: dict[str, str]
    names: frozenset[str]
    written: dict[str, list[rs.Local]]
    hidden: frozenset[str]


# A bare name can be a field of `this`.
_IMPLICIT_THIS = frozenset({cs.SupportedLanguage.JAVA, cs.SupportedLanguage.DART})


class Elements:
    def __init__(self) -> None:
        self.locals: _Locals | None = None

    def _caller_locals(self, caller: Node, language: cs.SupportedLanguage) -> _Locals:
        if self.locals is None or self.locals.caller != caller:
            written: dict[str, list[rs.Local]] = {}
            if body := rs.body_of(caller, language):
                for local in rs.caller_locals(body, language):
                    written.setdefault(local.name, []).append(local)
            self.locals = _Locals(
                caller,
                dict(rs.typed_params(caller)),
                rs.parameter_names(caller),
                written,
                rs.visible_type_parameters(caller),
            )
        return self.locals

    def element(
        self,
        selection: Access,
        call: Node,
        caller: Node,
        class_qn: str | None,
        language: cs.SupportedLanguage,
        locals_: Mapping[str, str],
    ) -> str | None:
        # These frontends resolve pointer and indexer overloads on the original call.
        if selection.is_slice or language in (
            cs.SupportedLanguage.CSHARP,
            cs.SupportedLanguage.CPP,
        ):
            return None
        match = ir.RECEIVER.fullmatch(selection.container)
        if not match:
            return None
        prefix, name = match.groups()
        scope = self._caller_locals(caller, language)
        if not prefix:
            rebound = rs.visible(scope.written.get(name, ()), call.start_byte)
            element = self._bare(name, scope, rebound, language, locals_)
            hidden = rebound or name in scope.names
            if element is None and not hidden and language in _IMPLICIT_THIS:
                prefix = cs.TS_THIS
        else:
            element = None
        if prefix and class_qn and self._is_receiver(prefix, caller, language):
            element = _element(_field_type(caller, class_qn, name, language), language)
        return None if element in scope.hidden else element

    @staticmethod
    def _is_receiver(prefix: str, caller: Node, language: cs.SupportedLanguage) -> bool:
        if language != cs.SupportedLanguage.GO:
            return prefix in ir.SELF
        receiver = caller.child_by_field_name(cs.FIELD_RECEIVER)
        return bool(receiver and receiver.named_child_count) and prefix == _text(
            receiver.named_children[0].child_by_field_name(cs.FIELD_NAME)
        )

    @staticmethod
    def _bare(
        name: str,
        scope: _Locals,
        rebound: rs.Local | None,
        language: cs.SupportedLanguage,
        locals_: Mapping[str, str],
    ) -> str | None:
        if rebound and rebound.node is None:
            # A closure's own parameter, which the caller's types leave out.
            return None
        resolved = locals_.get(name, "")
        if language in cs.JS_TS_LANGUAGES:
            # Use the same marker as for-of. It records homogeneous
            # literals and excludes locally shadowed Array constructors.
            marked = resolved.removeprefix(cs.JS_LIST_TYPE_PREFIX)
            if marked != resolved and marked.endswith("]"):
                return marked[:-1]
        written = None if rebound else scope.parameters.get(name)
        if language == cs.SupportedLanguage.JAVA and not written:
            # Already the class's full name, which starts with the project's:
            # `commons-lang` and the like are no identifiers.
            return _java_element(resolved)
        if written is None:
            return _element(resolved, language)
        if language in cs.JS_TS_LANGUAGES and not written.endswith("[]"):
            return None
        return _element(written, language)
