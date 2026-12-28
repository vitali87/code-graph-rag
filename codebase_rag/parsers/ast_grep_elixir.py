"""Read Elixir definition heads without depending on the body spelling."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import constants as cs

if TYPE_CHECKING:
    from ast_grep_py import SgNode


_TARGET = "target"
_WHEN = "when"
_KEYWORDS = "keywords"
_DO = "do:"
_UNQUOTE = "unquote"

_OPERATOR_ARITY = {cs.TS_PY_BINARY_OPERATOR: 2, cs.TS_PY_UNARY_OPERATOR: 1}


def _arguments(node: SgNode) -> list[SgNode]:
    for child in node.children():
        if child.kind() == cs.TS_ARGUMENTS:
            return [
                arg
                for arg in child.children()
                if arg.is_named() and arg.kind() != cs.TS_COMMENT
            ]
    return []


def definition_head(node: SgNode, macros: tuple[str, ...]) -> tuple[str, int] | None:
    target = node.field(_TARGET)
    if not target or target.kind() != cs.TS_IDENTIFIER or target.text() not in macros:
        return None
    args = _arguments(node)
    if not args:
        return None
    head = args[0]
    while (operator := head.field(cs.FIELD_OPERATOR)) and operator.text() == _WHEN:
        if (left := head.field(cs.FIELD_LEFT)) is None:
            return None
        head = left
    if head.kind() == cs.TS_IDENTIFIER:
        return head.text(), 0
    if operator and (arity := _OPERATOR_ARITY.get(head.kind())):
        return operator.text(), arity
    name = head.field(_TARGET)
    if not name or name.kind() != cs.TS_IDENTIFIER or name.text() == _UNQUOTE:
        return None
    params = _arguments(head)
    # In `def add x, y, do: x + y` the keyword body belongs to
    # the inner call's arguments. Tuple patterns and defaults each count once.
    if params and params[-1].kind() == _KEYWORDS and params[-1].text().startswith(_DO):
        params.pop()
    return name.text(), len(params)
