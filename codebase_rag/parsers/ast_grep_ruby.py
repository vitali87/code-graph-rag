"""Names for Ruby constants and methods in the structural tier."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import constants as cs
from .ast_grep_scope import Declaration, DeclKind

if TYPE_CHECKING:
    from ast_grep_py import SgNode

LANGUAGE = "ruby"
_SINGLETON_METHOD = "singleton_method"
_SINGLETON_CLASS = "singleton_class"
_SELF = "self"
_CONSTANTS = frozenset({"scope_resolution", "constant"})
_SCOPE_BOUNDARIES = frozenset({"class", "module", "method", _SINGLETON_METHOD})


def _singleton_object(node: SgNode) -> SgNode | None:
    if node.kind() == _SINGLETON_METHOD:
        return node.field(cs.FIELD_OBJECT)
    # `class << self` changes the receiver of methods in its body, up
    # to the next enclosing class or module. It declares no new type.
    for ancestor in node.ancestors():
        kind = ancestor.kind()
        if kind == _SINGLETON_CLASS:
            return ancestor.field(cs.FIELD_VALUE)
        if kind in _SCOPE_BOUNDARIES:
            break
    return None


def scoped(decl: Declaration, node: SgNode) -> Declaration:
    if decl.kind == DeclKind.TYPE:
        *parents, name = decl.name.removeprefix(cs.SEPARATOR_DOUBLE_COLON).split(
            cs.SEPARATOR_DOUBLE_COLON
        )
        return decl._replace(
            name=name,
            binding_path=tuple(parents),
            absolute=decl.name.startswith(cs.SEPARATOR_DOUBLE_COLON),
        )
    if (target := _singleton_object(node)) is None:
        return decl
    if target.kind() in _CONSTANTS:
        receiver = (
            target.text()
            .removeprefix(cs.SEPARATOR_DOUBLE_COLON)
            .replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        )
        return decl._replace(
            receiver=receiver,
            binding_path=(_SELF,),
            absolute=target.text().startswith(cs.SEPARATOR_DOUBLE_COLON),
        )
    if target.kind() == _SELF:
        return decl._replace(binding_path=(_SELF,))
    return decl
