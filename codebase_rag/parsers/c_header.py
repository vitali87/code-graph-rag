"""Identify .h files with C declarations that preclude a C++ parse (#2696)."""

import re

from tree_sitter import Node, Parser

from .. import constants as cs
from .cpp.preproc_recovery import parse_with_preproc_recovery

_CPP_ARGUMENT_KEYWORDS = re.compile(rb"\b(?:new|delete|requires)\b")


def c_header_root(parser: Parser, source: bytes) -> Node | None:
    """Recover a C header whose declared names hide calls in the C++ tree.

    Even a fault-free C++ tree can read `link_node(new);` as a declaration.
    A comment, string or actual C++ expression is insufficient evidence. The
    C grammar must accept the header and see a declaration of the name.
    """
    if not _CPP_ARGUMENT_KEYWORDS.search(source):
        return None
    root = parse_with_preproc_recovery(parser, source, cs.SupportedLanguage.C).root_node
    if root.has_error:
        return None
    for match in _CPP_ARGUMENT_KEYWORDS.finditer(source):
        node = root.descendant_for_byte_range(*match.span())
        if (
            node is not None
            and node.type == cs.TS_IDENTIFIER
            and (node.start_byte, node.end_byte) == match.span()
            and node.parent is not None
            and node.parent.child_by_field_name(cs.FIELD_DECLARATOR) == node
        ):
            return root
    return None
