"""`use` declarations inside macros that only wrap items.

`cfg_rt! { mod runtime; pub use runtime::Runtime; }` parses as one macro call
over loose tokens, so the re-export it holds was never read, and a path through
the module led nowhere.
"""

from collections.abc import Iterator

from tree_sitter import Node, Parser

from ... import constants as cs

# Wrappers can nest (`cfg_net! { cfg_unix! { ... } }`); real ones stay shallow.
_MAX_NESTING = 4
_USE = b"use "

type _Span = tuple[tuple[int, int], tuple[int, int]]


def _wrapped_items(container: Node) -> Iterator[tuple[Node, Node]]:
    """Each macro call at item level whose braces hold a `use`, with them."""
    for item in container.named_children:
        if item.type == cs.TS_RS_MOD_ITEM:
            if (body := item.child_by_field_name(cs.FIELD_BODY)) is not None:
                yield from _wrapped_items(body)
        elif item.type == cs.TS_RS_MACRO_INVOCATION:
            tokens = item.named_children[-1]
            if (
                tokens.type == cs.TS_RS_TOKEN_TREE
                and (text := tokens.text) is not None
                and text.startswith(b"{")
                and _USE in text
            ):
                yield item, tokens


def _unwrapped(source: bytes, base: int, calls: list[tuple[Node, Node]]) -> bytes:
    # Blanks keep every item at its line and column.
    text = bytearray(source)
    for call, tokens in calls:
        for start, end in (
            (call.start_byte, tokens.start_byte + 1),
            (tokens.end_byte - 1, tokens.end_byte),
        ):
            for at in range(start - base, end - base):
                if text[at] not in b"\r\n":
                    text[at] = ord(" ")
    return bytes(text)


def _use_declarations(container: Node) -> Iterator[Node]:
    for item in container.named_children:
        if item.type == cs.TS_USE_DECLARATION:
            yield item
        elif (
            item.type == cs.TS_RS_MOD_ITEM
            and (body := item.child_by_field_name(cs.FIELD_BODY)) is not None
        ):
            yield from _use_declarations(body)


def macro_wrapped_uses(root: Node, parser: Parser) -> list[Node]:
    """The module-level `use` declarations written inside item macros, read
    from a copy of the file with the macro calls around them taken away."""
    spans: list[_Span] = []
    for _ in range(_MAX_NESTING):
        calls = list(_wrapped_items(root))
        source = root.text
        if not calls or source is None:
            break
        if not spans:
            spans = [(tokens.start_point, tokens.end_point) for _, tokens in calls]
            # The root starts at its first item: keep the lines before it.
            row, column = root.start_point
            prefix = b"\n" * row + b" " * column
        else:
            prefix = b""
        base = root.start_byte
        root = parser.parse(prefix + _unwrapped(source, base, calls)).root_node
    return [
        use
        for use in _use_declarations(root)
        if any(start <= use.start_point < end for start, end in spans)
    ]
