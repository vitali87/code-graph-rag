from __future__ import annotations

from typing import TYPE_CHECKING

from ... import constants as cs
from ..utils import safe_decode_text
from .base import BaseLanguageHandler

if TYPE_CHECKING:
    from ...types_defs import ASTNode


class PhpHandler(BaseLanguageHandler):
    __slots__ = ()

    def extract_function_name(self, node: ASTNode) -> str | None:
        if node.type == cs.TS_PHP_ANONYMOUS_FUNCTION:
            return f"anonymous_{node.start_point[0]}_{node.start_point[1]}"
        if node.type == cs.TS_PHP_ARROW_FUNCTION:
            return f"arrow_{node.start_point[0]}_{node.start_point[1]}"
        name_node = node.child_by_field_name(cs.TS_FIELD_NAME)
        if name_node and name_node.text:
            return safe_decode_text(name_node)
        return None

    def is_function_exported(self, node: ASTNode) -> bool:
        if node.type != cs.TS_PHP_METHOD_DECLARATION:
            return True
        for child in node.children:
            if child.type == cs.TS_PHP_VISIBILITY_MODIFIER:
                text = safe_decode_text(child)
                return text == "public"
        return True

    def extract_decorators(self, node: ASTNode) -> list[str]:
        # `#[A, B] #[C]`: attribute_list > attribute_group > attribute.
        return [
            text
            for child in node.children
            if child.type == "attribute_list"
            for group in child.children
            if group.type == "attribute_group"
            for attr in group.children
            if attr.type == "attribute" and (text := safe_decode_text(attr))
        ]
