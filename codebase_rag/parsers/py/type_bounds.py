"""Python type parameter declarations that supply a single receiver class."""

from collections.abc import Mapping

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from .definition_index import PythonDefinitionIndex


def _declared_bound(decl: Node) -> tuple[str | None, str | None]:
    """The name of a type parameter and the bound it is written with."""
    # `[T,,]` leaves one of no children, which `named_child(0)` raises for.
    inner = next(iter(decl.named_children), None)
    if inner is not None and inner.type == "constrained_type":
        bound = safe_decode_text(inner.named_child(1))
        return safe_decode_text(inner.named_child(0)), bound
    return safe_decode_text(decl), None


def inline_bounds(caller: Node) -> tuple[Node, dict[str, str | None]]:
    """Collect PEP 695 names from the inside out, including unbounded shadows."""
    bounds: dict[str, str | None] = {}
    node = caller
    while node.parent is not None:
        if params := node.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS):
            for name, bound in map(_declared_bound, params.named_children):
                if name:
                    bounds.setdefault(name, bound)
        node = node.parent
    return node, bounds


def typevar_bound(
    call: Node, imports: Mapping[str, str], definitions: PythonDefinitionIndex
) -> str | None:
    """Only a typing TypeVar's bound keyword supplies an upper bound."""
    func = safe_decode_text(call.child_by_field_name(cs.TS_FIELD_FUNCTION))
    args = call.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    if not func or args is None:
        return None
    head, dot, tail = func.partition(cs.SEPARATOR_DOT)
    if definitions.redefines_import(head):
        return None
    if imports.get(head, head) + dot + tail not in cs.PY_TYPEVAR_QNS:
        return None
    for arg in args.named_children:
        if (
            arg.type == cs.TS_PY_KEYWORD_ARGUMENT
            and safe_decode_text(arg.child_by_field_name(cs.FIELD_NAME))
            == cs.PY_TYPEVAR_BOUND
        ):
            if bound := safe_decode_text(arg.child_by_field_name(cs.FIELD_VALUE)):
                return bound.strip(cs.PY_ANNOTATION_QUOTES)
    return None
