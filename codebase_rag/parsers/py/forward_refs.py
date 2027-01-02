"""Read a Python annotation's forward references as the names they quote.

`n: "Node"` annotates `n` exactly as `n: Node` does: a type checker evaluates
the string as the expression it spells (PEP 484 forward references). The
annotation text as written keeps the quotes, and `"Node"` names no class, so
a quoted parameter was left untyped (issue #2837).

The text is read with the grammar cgr reads Python's files with, not with the
interpreter that runs cgr: `ast` is another parser with each release of it, and
the Rust engine, which reads annotations the same way, has none (issue #3629).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from functools import lru_cache

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from ... import constants as cs


@lru_cache(maxsize=1)
def _parser() -> Parser:
    return Parser(Language(tree_sitter_python.language()))


def _expression(source: bytes) -> Node | None:
    """The one expression `source` spells, or None when it spells none."""
    root = _parser().parse(source).root_node
    if root.has_error:
        return None
    statements = [
        child for child in root.named_children if child.type != cs.TS_COMMENT
    ]
    if len(statements) != 1 or statements[0].type != cs.TS_PY_EXPRESSION_STATEMENT:
        return None
    statement = statements[0]
    if any(child.type in cs.PY_NO_EXPRESSION_TYPES for child in statement.children):
        return None
    return statement


def _types_within(node: Node) -> list[Node]:
    """The parts of `node` a forward reference can stand in, in order."""
    if node.type != cs.TS_PY_SUBSCRIPT:
        return node.children
    match _head_name(node.child_by_field_name(cs.FIELD_VALUE)):
        case cs.PY_LITERAL_TYPE:
            # `Literal["a"]` holds values, not types.
            return []
        case cs.PY_ANNOTATED_TYPE:
            # `Annotated[T, metadata]`: only `T` is a type.
            return node.children_by_field_name(cs.TS_PY_FIELD_SUBSCRIPT)[:1]
        case _:
            return node.children


def _head_name(node: Node | None) -> str | None:
    # `Literal` and `typing.Literal` alike.
    if node is not None and node.type == cs.TS_PY_ATTRIBUTE:
        node = node.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
    if node is None or node.type != cs.TS_PY_IDENTIFIER or node.text is None:
        return None
    return node.text.decode(cs.ENCODING_UTF8)


def _string_value(node: Node) -> str | None:
    """What a string holds; None for bytes, an f-string or a broken escape."""
    if node.text is None:
        return None
    try:
        value = ast.literal_eval(node.text.decode(cs.ENCODING_UTF8))
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, str) else None


def _references(expression: Node) -> Iterator[tuple[Node, bytes]]:
    """Each string of `expression` that spells an expression, and that one."""
    pending = [expression]
    while pending:
        node = pending.pop()
        if node.type not in cs.PY_STRING_LITERAL_TYPES:
            pending.extend(reversed(_types_within(node)))
            continue
        value = _string_value(node)
        # `"a node"`: a string that spells no type stays a string.
        if value is not None and (spelled := _spelled(value)) is not None:
            yield node, spelled


def _spelled(text: str) -> bytes | None:
    """The expression `text` spells, its forward references read as well: one
    may itself quote one, as `"Optional['Node']"` does."""
    try:
        source = text.strip().encode(cs.ENCODING_UTF8)
    except UnicodeEncodeError:
        # A lone surrogate (`"\ud800"`), which no name holds.
        return None
    expression = _expression(source)
    if expression is None:
        return None
    parts: list[bytes] = []
    at = expression.start_byte
    for node, spelled in _references(expression):
        parts += (source[at : node.start_byte], spelled)
        at = node.end_byte
    parts.append(source[at : expression.end_byte])
    return b"".join(parts)


def unquote_forward_refs(annotation: str) -> str:
    """The annotation with each forward reference read as the name it quotes.

    `"Node"` -> `Node`, `Dict[str, "Node"]` -> `Dict[str, Node]`. Everything
    around a forward reference stays as it is written, and so does text with
    none (no quotes, only `Literal` values, a string that is not a type
    expression, or text that does not parse).
    """
    if '"' not in annotation and "'" not in annotation:
        return annotation
    spelled = _spelled(annotation)
    return annotation if spelled is None else spelled.decode(cs.ENCODING_UTF8)
