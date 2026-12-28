from __future__ import annotations

from typing import TYPE_CHECKING

from ... import constants as cs
from .base import BaseLanguageHandler

if TYPE_CHECKING:
    from ...types_defs import ASTNode


class ScalaHandler(BaseLanguageHandler):
    __slots__ = ()

    def is_class_method(self, node: ASTNode) -> bool:
        # An extension group and a given's with-template wrap their methods.
        # A local def belongs to the enclosing function first.
        parent = node.parent
        while parent is not None:
            if parent.type in cs.SPEC_SCALA_FUNCTION_TYPES:
                return False
            if parent.type in cs.SPEC_SCALA_CLASS_TYPES:
                return True
            parent = parent.parent
        return False
