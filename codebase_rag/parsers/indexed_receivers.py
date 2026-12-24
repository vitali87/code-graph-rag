"""Resolve a method on one element, keeping the container's own type intact."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .. import constants as cs
from ..constants import indexed_receivers as ir
from .generic_receivers import LANGUAGES, _text, _typed_params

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
        ir.ABSTRACT_CLASS,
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


def access(call: Node, language: cs.SupportedLanguage) -> Access | None:
    if language not in _LANGUAGES:
        return None
    if language == cs.SupportedLanguage.DART and call.type == cs.TS_DART_SELECTOR:
        return dart_access(call)
    if call.type not in _CALLS:
        return None
    if language == cs.SupportedLanguage.JAVA:
        receiver = call.child_by_field_name(cs.FIELD_OBJECT)
        member = call.child_by_field_name(cs.FIELD_NAME)
    else:
        function = call.child_by_field_name(cs.FIELD_FUNCTION)
        if not function or function.named_child_count < 2:
            return None
        receiver = function.named_child(0)
        member = function.named_child(function.named_child_count - 1)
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


def _declared_fields(
    node: Node, language: cs.SupportedLanguage
) -> Iterator[tuple[str, str]]:
    if node.type == cs.TS_PY_ASSIGNMENT:
        left = _text(node.child_by_field_name(cs.FIELD_LEFT))
        if left.startswith("self."):
            yield left.partition(".")[2], _text(node.child_by_field_name(cs.FIELD_TYPE))
    elif language == cs.SupportedLanguage.DART and node.type == cs.TS_DART_DECLARATION:
        children = node.named_children
        for idx, child in enumerate(children):
            if child.type == cs.TS_DART_INITIALIZED_IDENTIFIER_LIST and idx >= 2:
                spelling = _text(children[idx - 2]) + _text(children[idx - 1])
                for item in child.named_children:
                    yield _text(item).partition("=")[0].strip(), spelling
    elif node.type in (cs.TS_FIELD_DECLARATION, cs.TS_PUBLIC_FIELD_DEFINITION):
        spelling = _text(node.child_by_field_name(cs.FIELD_TYPE)).lstrip(": ")
        if not spelling:
            return
        if name := node.child_by_field_name(cs.FIELD_NAME):
            yield _text(name), spelling
        for decl in node.named_children:
            if decl.type == cs.TS_VARIABLE_DECLARATOR:
                yield _text(decl.child_by_field_name(cs.FIELD_NAME)), spelling


def _field_index(
    root: Node, language: cs.SupportedLanguage
) -> dict[tuple[str, str], str]:
    fields: dict[tuple[str, str], str] = {}
    stack = [(root, "")]
    while stack:
        node, owner = stack.pop()
        if node.type in _CLASSES:
            owner = _text(node.child_by_field_name(cs.FIELD_NAME))
        elif owner:
            for name, spelling in _declared_fields(node, language):
                key = owner, name
                if fields.setdefault(key, spelling) != spelling:
                    fields[key] = ""
        stack.extend((child, owner) for child in node.named_children)
    return fields


class Elements:
    def __init__(self) -> None:
        self.fields: dict[int, dict[tuple[str, str], str]] = {}

    def element(
        self,
        selection: Access,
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
        if prefix and prefix not in ir.SELF and language != cs.SupportedLanguage.GO:
            return None
        resolved = locals_.get(selection.container, locals_.get(name, ""))
        if prefix and language == cs.SupportedLanguage.GO:
            receiver = caller.child_by_field_name(cs.FIELD_RECEIVER)
            if (
                not receiver
                or not receiver.named_child_count
                or prefix
                != _text(receiver.named_children[0].child_by_field_name(cs.FIELD_NAME))
            ):
                return None
        if not prefix:
            written = dict(_typed_params(caller)).get(name)
            if language in cs.JS_TS_LANGUAGES:
                # Use the same marker as for-of. It records homogeneous
                # literals and excludes locally shadowed Array constructors.
                if resolved.startswith(cs.JS_LIST_TYPE_PREFIX) and resolved.endswith(
                    "]"
                ):
                    return resolved[len(cs.JS_LIST_TYPE_PREFIX) : -1]
                if written and not written.endswith("[]"):
                    return None
            if written:
                return _element(written, language)
            if element := _element(resolved, language):
                return element
        if not class_qn:
            return None
        root = caller
        while root.parent:
            root = root.parent
        if root.id not in self.fields:
            self.fields[root.id] = _field_index(root, language)
        owner = class_qn.rsplit(".", 1)[-1]
        spelling = self.fields[root.id].get((owner, name), "")
        return _element(spelling, language)
