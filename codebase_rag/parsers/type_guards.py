"""Source regions in which a successful type check establishes a binding."""

from collections.abc import Iterator

from tree_sitter import Node

from .. import constants as cs
from ..types_defs import SpanBinding
from .dart.utils import dart_binding_spans
from .utils import safe_decode_text

_BRANCHES = frozenset(
    {cs.TS_GUARD_IF, cs.TS_JS_TERNARY_EXPRESSION, "conditional_expression"}
)
_JAVA_PATTERN_OWNERS = frozenset(
    {
        cs.TS_JAVA_SWITCH_RULE,
        cs.TS_JAVA_SWITCH_BLOCK_STATEMENT_GROUP,
        cs.TS_JAVA_INSTANCEOF,
    }
)
_BLOCKS = frozenset({cs.TS_STATEMENT_BLOCK, cs.TS_JAVA_BLOCK})


def _exits(branch: Node) -> bool:
    if branch.type in _BLOCKS and branch.named_children:
        branch = branch.named_children[-1]
    return branch.type in (cs.TS_RETURN_STATEMENT, "throw_statement")


def _keeps_truth(parent: Node, positive: bool) -> bool:
    """Whether the tested operand must hold wherever `parent` takes the branch."""
    if parent.type == cs.TS_BINARY_EXPRESSION:
        expected = cs.JS_OPERATOR_LOGICAL_AND if positive else cs.JS_OPERATOR_LOGICAL_OR
        operator = parent.child_by_field_name(cs.FIELD_OPERATOR)
        return safe_decode_text(operator) == expected
    if parent.type == "logical_and_expression":
        return positive
    return parent.type == cs.TS_PARENTHESIZED_EXPRESSION


def _tested_operand(parent: Node, current: Node) -> tuple[int, int] | None:
    """What `parent` evaluates only after `current` passed."""
    if parent.type == cs.TS_PARENTHESIZED_EXPRESSION or (
        parent.type == cs.TS_BINARY_EXPRESSION
        and current != parent.child_by_field_name(cs.FIELD_LEFT)
    ):
        return None
    return current.end_byte, parent.end_byte


def guarded_regions(test: Node, positive: bool = True) -> Iterator[tuple[int, int]]:
    """Follow a test only while its truth is required to take the branch."""
    current = test
    while (parent := current.parent) is not None:
        if parent.type in _BRANCHES:
            yield from _branch_regions(parent, current, positive)
            return
        if parent.type == cs.TS_JS_UNARY_EXPRESSION and parent.children[0].type == "!":
            positive = not positive
        elif not _keeps_truth(parent, positive):
            return
        elif region := _tested_operand(parent, current):
            yield region
        current = parent


def _branch_regions(
    parent: Node, test: Node, positive: bool
) -> Iterator[tuple[int, int]]:
    # A test in an arm is not the condition. Dart does not label its
    # condition, and spreads a single expression over several siblings.
    condition = parent.child_by_field_name(cs.TS_FIELD_CONDITION)
    consequence = parent.child_by_field_name(cs.FIELD_CONSEQUENCE)
    if (
        consequence is None
        or test.end_byte > consequence.start_byte
        or (condition is not None and condition != test)
    ):
        return
    chosen = cs.FIELD_CONSEQUENCE if positive else cs.FIELD_ALTERNATIVE
    parts = parent.children_by_field_name(chosen)
    if parts:
        yield parts[0].start_byte, parts[-1].end_byte
    if (
        not positive
        and _exits(consequence)
        and (block := parent.parent)
        and block.type in _BLOCKS
    ):
        yield parent.end_byte, block.end_byte


def _java_binding(node: Node) -> tuple[Node | None, Node | None, Node | None]:
    """A pattern's name, its type, and the test or switch rule it is part of."""
    if node.type == cs.TS_JAVA_INSTANCEOF:
        name = node.child_by_field_name(cs.FIELD_NAME)
        return name, node.child_by_field_name(cs.FIELD_RIGHT), node
    children = node.named_children
    if len(children) < 2 or children[-1].type != cs.TS_IDENTIFIER:
        return None, None, None
    owner = node.parent
    while owner is not None and owner.type not in _JAVA_PATTERN_OWNERS:
        owner = owner.parent
    return children[-1], children[0], owner


def java_pattern(node: Node) -> Iterator[SpanBinding]:
    """A Java pattern binds in the matching rule, including its when guard."""
    bound, typed, owner = _java_binding(node)
    name, written = safe_decode_text(bound), safe_decode_text(typed)
    if owner is None or not name or not written:
        return
    if owner.type != cs.TS_JAVA_INSTANCEOF:
        yield node.end_byte, owner.end_byte, name, written
        return
    for start, end in guarded_regions(owner):
        yield start, end, name, written


def _dart_bindings(root: Node) -> tuple[list[SpanBinding], dict[str, list[int]]]:
    """Every pattern's binding, and where each name is assigned."""
    bindings: list[SpanBinding] = []
    writes: dict[str, list[int]] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "variable_pattern":
            bindings.extend(_dart_pattern(node))
        elif node.type == "type_test_expression":
            bindings.extend(_dart_promotion(node))
        elif node.type == cs.TS_DART_ASSIGNMENT_EXPRESSION and (
            target := safe_decode_text(node.child_by_field_name(cs.FIELD_LEFT))
        ):
            writes.setdefault(target, []).append(node.start_byte)
        stack.extend(child for child in node.named_children if child.named_child_count)
    return bindings, writes


def dart_patterns(root: Node) -> Iterator[SpanBinding]:
    bindings, writes = _dart_bindings(root)
    shadows = dart_binding_spans(root, frozenset(binding[2] for binding in bindings))
    for start, end, name, written in bindings:
        for pos in writes.get(name, ()):
            if start <= pos < end:
                end = pos
        yield start, end, name, written
        for left, right in shadows.get(name, ()):
            if start < left and right <= end:
                yield left, right, name, cs.UNTYPED_SPAN_BINDING


def _dart_pattern(node: Node) -> Iterator[SpanBinding]:
    parts = node.named_children
    if len(parts) < 2 or parts[0].type != cs.TS_DART_TYPE_IDENTIFIER:
        return
    name, written = safe_decode_text(parts[-1]), safe_decode_text(parts[0])
    if not name or not written:
        return
    owner = node.parent
    while owner and owner.type.endswith(cs.DART_PATTERN_NODE_SUFFIX):
        owner = owner.parent
    if owner is None:
        return
    if owner.type in (
        "switch_expression_case",
        cs.TS_DART_SWITCH_STATEMENT_CASE,
    ):
        yield node.end_byte, owner.end_byte, name, written
    elif owner.type == cs.TS_GUARD_IF and (
        body := owner.child_by_field_name(cs.FIELD_CONSEQUENCE)
    ):
        yield node.end_byte, body.end_byte, name, written


def _dart_promotion(node: Node) -> Iterator[SpanBinding]:
    parts = node.named_children
    if len(parts) != 2 or parts[0].type != cs.TS_DART_IDENTIFIER:
        return
    tested = parts[1].named_children
    if len(tested) < 2:
        return
    name, written = safe_decode_text(parts[0]), safe_decode_text(tested[1])
    if name and written:
        positive = safe_decode_text(tested[0]) != "is!"
        for start, end in guarded_regions(node, positive):
            yield start, end, name, written
