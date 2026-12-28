"""The same constructor slots for callable flow and its incremental readers."""

from tree_sitter import Node

from ... import constants as cs
from ..utils import python_parameter_names, safe_decode_text

_NESTED_SCOPES = frozenset(
    {
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_PY_DECORATED_DEFINITION,
    }
)


def constructor_fields(body: Node) -> tuple[tuple[str, ...], dict[str, str]]:
    if init := _find_init_method(body):
        params = tuple(python_parameter_names(init))
        return params, _param_attrs(init, set(params))
    return _annotated_field_names(body), {}


def has_init_method(body: Node) -> bool:
    return _find_init_method(body) is not None


def invoked_constructor_slots(
    body: Node, params: tuple[str, ...], attrs: dict[str, str]
) -> frozenset[int]:
    """A wrapper forwarding a callback into Job(fn) also seeds Job.run
    when it calls self._fn(). Bring both files back for a changed callback."""
    if not params:
        return frozenset()
    calls: set[str] = set()
    stack = list(body.named_children)
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_CLASS_DEFINITION:
            continue
        if (
            node.type == cs.TS_PY_CALL
            and (fn := node.child_by_field_name(cs.FIELD_FUNCTION))
            and fn.type == cs.TS_PY_ATTRIBUTE
            and (name := safe_decode_text(fn))
            and name.startswith(cs.PY_SELF_PREFIX)
        ):
            calls.add(name[len(cs.PY_SELF_PREFIX) :])
        stack.extend(node.named_children)
    return frozenset(
        i for i, param in enumerate(params) if attrs.get(param, param) in calls
    )


def _find_init_method(class_body: Node) -> Node | None:
    for child in class_body.children:
        candidate = child
        if candidate.type == cs.TS_PY_DECORATED_DEFINITION:
            candidate = candidate.child_by_field_name(cs.FIELD_DEFINITION) or candidate
        if candidate.type != cs.TS_PY_FUNCTION_DEFINITION:
            continue
        name_node = candidate.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and safe_decode_text(name_node) == (cs.PY_METHOD_INIT):
            return candidate
    return None


def _param_attrs(init_node: Node, params: set[str]) -> dict[str, str]:
    attrs: dict[str, str] = {}
    # `self.ctx_factory = create_context` stores the param under a
    # DIFFERENT name; the field invocation goes through the attribute.
    body = init_node.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return attrs
    stack: list[Node] = list(body.children)
    while stack:
        node = stack.pop()
        # A `self.x = param` inside a nested helper (def later():
        # self.cb = handler) is that helper's store, not a constructor
        # rename; descending would let it override the real __init__
        # store, so stop at nested scopes.
        if node.type in _NESTED_SCOPES:
            continue
        if node.type == cs.TS_PY_ASSIGNMENT:
            left = node.child_by_field_name(cs.TS_FIELD_LEFT)
            right = node.child_by_field_name(cs.TS_FIELD_RIGHT)
            if (
                left is not None
                and right is not None
                and left.type == cs.TS_PY_ATTRIBUTE
                and right.type == cs.TS_PY_IDENTIFIER
                and (left_text := safe_decode_text(left))
                and left_text.startswith(cs.PY_SELF_PREFIX)
                and (param := safe_decode_text(right)) in params
            ):
                attr = left_text[len(cs.PY_SELF_PREFIX) :]
                if attr != param:
                    attrs[param] = attr
        stack.extend(node.children)
    return attrs


def _annotated_field_names(class_body: Node) -> tuple[str, ...]:
    # NamedTuple/dataclass field order = annotated class-body assignments
    # (`fetch_name: Callable`, `other: int = 3`) in declaration order.
    names: list[str] = []
    for child in class_body.children:
        if child.type != cs.TS_PY_EXPRESSION_STATEMENT or not child.named_children:
            continue
        stmt = child.named_children[0]
        if stmt.type != cs.TS_PY_ASSIGNMENT:
            continue
        left = stmt.child_by_field_name(cs.TS_FIELD_LEFT)
        has_type = stmt.child_by_field_name(cs.FIELD_TYPE) is not None
        if (
            left is not None
            and left.type == cs.TS_PY_IDENTIFIER
            and has_type
            and (name := safe_decode_text(left))
        ):
            names.append(name)
    return tuple(names)
