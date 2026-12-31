from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterator, Mapping
from enum import Enum, auto
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger
from tree_sitter import QueryCursor

from ... import constants as cs
from ...types_defs import (
    AliasRules,
    ASTNode,
    FunctionRegistryTrieProtocol,
    LanguageQueries,
    NativeAlias,
    NodeType,
)
from .. import native_trees
from .. import utils as parser_utils
from ..class_ingest.utils import bfs_mro, c3_linearize
from ..import_processor import ImportProcessor
from ..utils import get_cached_query, safe_decode_text, sorted_captures
from . import utils
from .ast_analyzer import _homogeneous_element
from .descriptors import property_decorator
from .forward_refs import unquote_forward_refs
from .utils import (
    AssignmentScope,
    annotation_text,
    assignment_scope,
    python_literal_type,
    reduce_optional_annotation,
    resolve_class_name,
    resolve_dotted_class,
)

# Deepest operand chain `_value_leaves` will walk. Each term of `a or b or c`
# or `x + y + z` is one level. Measured over every assignment in this repo the
# deepest chain is 6, so hand-written code never gets near this and only
# generated source reaches it. The cap exists because a RecursionError here is
# SILENT: the caller runs inside a broad `except Exception` that would drop the
# enclosing function's whole type map, which is the very defect #1868 fixes.
_MAX_ALIAS_DEPTH = 32
_UNKNOWN_CANDIDATE_TYPE = "<unknown>"


class _Alias(NamedTuple):
    """What a local variable was assigned, reduced to what it can evaluate to.

    `candidates` are the leaf expressions the right-hand side can take the
    value of, in preference order: names and attributes read the type map, a
    constructor call infers its own. For an operator expression they are the
    LEFT operand's leaves, `dunder` is the forward method (`__truediv__`) and
    `reflected` holds the right operand's leaves, consulted for the reflected
    method (`__rtruediv__`) when no left type supplies the forward one --
    which is Python's own dispatch order.
    """

    candidates: list[ASTNode]
    dunder: str | None
    reflected: list[ASTNode]


# Scopes whose assignments bind their own locals, not the enclosing body's.
_ALIAS_BOUNDARIES = frozenset({cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION})
_EXIT_SCOPE_BOUNDARIES = _ALIAS_BOUNDARIES | {cs.TS_PY_LAMBDA}
_EXIT_STATEMENT_TYPES = frozenset(
    {cs.TS_PY_RETURN_STATEMENT, cs.TS_PY_RAISE_STATEMENT, cs.TS_PY_YIELD}
)
# Sentinel marking a conflicting or untyped attribute write so neither sibling
# methods nor base classes can re-introduce a stale type (Greptile P1s, #4128).
_UNKNOWN_MEMBER_TYPE = ""


_PY_LOOP_TYPES = frozenset({cs.TS_PY_FOR_STATEMENT, cs.TS_PY_WHILE_STATEMENT})
_TARGET_WRAPPERS = frozenset(
    {
        "pattern_list",
        "tuple_pattern",
        "list_pattern",
        "list_splat_pattern",
        "as_pattern_target",
    }
)


class _MethodWriteContext(NamedTuple):
    parameters: dict[str, str]
    param_rebinds: dict[str, list[tuple[int, frozenset[int]]]]
    shadowed: frozenset[str]
    enclosing_shadowed: frozenset[str]
    enclosing_func: ASTNode | None
    body: ASTNode
    module_qn: str
    rebound: set[str]
    prefix: str
    types: dict[str, set[str]]
    pinned: set[str]


def _enclosing_function(node: ASTNode) -> ASTNode | None:
    parent = node.parent
    while parent is not None:
        if parent.type == cs.TS_PY_FUNCTION_DEFINITION:
            return parent
        parent = parent.parent
    return None


def _statement_may_exit(statement: ASTNode) -> bool:
    """Whether `statement` contains a return, raise, or yield outside nested scopes."""
    stack: list[ASTNode] = [statement]
    while stack:
        current = stack.pop()
        if current.type in _EXIT_STATEMENT_TYPES:
            return True
        if current.type in _EXIT_SCOPE_BOUNDARIES:
            continue
        stack.extend(current.named_children)
    return False


def _body_statement_for(node: ASTNode, body: ASTNode) -> ASTNode | None:
    current = node.parent
    while current is not None and current.parent != body:
        current = current.parent
    return current


class _TypeOrigin(Enum):
    METHOD = auto()
    ENCLOSING = auto()
    EXTERNAL = auto()


def _member_type_origin(
    assignment: ASTNode, type_name: str, value: ASTNode | None = None
) -> _TypeOrigin:
    if assignment.child_by_field_name(cs.TS_FIELD_TYPE) is not None:
        return _TypeOrigin.ENCLOSING
    if value is None:
        value = assignment.child_by_field_name(cs.TS_FIELD_RIGHT)
    if value is not None and value.type == cs.TS_PY_IDENTIFIER:
        return _TypeOrigin.ENCLOSING
    while value is not None and value.type == cs.TS_PY_LIST_COMPREHENSION:
        value = value.child_by_field_name(cs.TS_FIELD_BODY)
    if value is not None and value.type == cs.TS_PY_CALL:
        func = value.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if func is not None and safe_decode_text(func) == type_name:
            return _TypeOrigin.METHOD
    return _TypeOrigin.EXTERNAL


def _callee_is_shadowed(
    assignment: ASTNode, ctx: _MethodWriteContext, value: ASTNode | None = None
) -> bool:
    """Whether an unannotated assignment's call expression invokes a callee
    bound locally in the method or an enclosing def (CodeRabbit Major, #4128).

    `value` is the assigned value when the assignment's own right-hand side
    is not it (an unpacking target's element)."""
    if assignment.child_by_field_name(cs.TS_FIELD_TYPE) is not None:
        return False
    if value is None:
        value = assignment.child_by_field_name(cs.TS_FIELD_RIGHT)
    while value is not None and value.type == cs.TS_PY_LIST_COMPREHENSION:
        value = value.child_by_field_name(cs.TS_FIELD_BODY)
    if value is None or value.type != cs.TS_PY_CALL:
        return False
    func = value.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if func is None:
        return False
    if func.type == cs.TS_PY_IDENTIFIER:
        return (safe_decode_text(func) or "") in ctx.shadowed
    if func.type == cs.TS_PY_ATTRIBUTE:
        head = (safe_decode_text(func) or "").partition(cs.SEPARATOR_DOT)[0]
        receiver = ctx.prefix.rstrip(cs.SEPARATOR_DOT)
        return bool(head) and head != receiver and head in ctx.shadowed
    return False


def _is_splat(item: ASTNode) -> bool:
    return item.type in (cs.TS_PY_LIST_SPLAT, cs.TS_PY_LIST_SPLAT_PATTERN)


def _is_starred_target(node: ASTNode) -> bool:
    """Whether a target is starred at this level: `*name`, `*self.rest`, or
    the tree-sitter `*self.rest` spelling whose attribute object is the
    splat."""
    if _is_splat(node):
        return True
    if node.type != cs.TS_PY_ATTRIBUTE:
        return False
    obj = node.child_by_field_name(cs.FIELD_OBJECT)
    return obj is not None and obj.type == cs.TS_PY_LIST_SPLAT


def _direct_attribute_name(node: ASTNode, receiver: str) -> str | None:
    """The attribute name when `node` is a DIRECT attribute of the receiver
    identifier (`self.r`, `cls.w`), else None. A nested target
    (`self.pipe.r`) belongs to another object whose type is unknown here, so
    it is not a member of this class."""
    if node.type != cs.TS_PY_ATTRIBUTE:
        return None
    obj = node.child_by_field_name(cs.FIELD_OBJECT)
    attr = node.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
    if obj is None or attr is None:
        return None
    if obj.type == cs.TS_PY_LIST_SPLAT and obj.named_children:
        obj = obj.named_children[0]
    if obj.type != cs.TS_PY_IDENTIFIER or safe_decode_text(obj) != receiver:
        return None
    attr_local = safe_decode_text(attr)
    return f"{receiver}{cs.SEPARATOR_DOT}{attr_local}" if attr_local else None


def _target_attribute_name(target: ASTNode, receiver: str) -> str | None:
    """The direct receiver attribute a target writes, also when the target is
    starred (`*self.rest`) or wrapped in a starred pattern."""
    if target.type == cs.TS_PY_LIST_SPLAT_PATTERN and target.named_children:
        target = target.named_children[0]
    return _direct_attribute_name(target, receiver)


def _is_direct_self_attribute(node: ASTNode) -> bool:
    return (
        _direct_attribute_name(node, cs.PY_KEYWORD_SELF) is not None
        or _direct_attribute_name(node, cs.PY_KEYWORD_CLS) is not None
    )


def _pair_unpacking_targets(
    targets: list[ASTNode], values: list[ASTNode]
) -> list[ASTNode | None]:
    """The value each unpacking target receives, None where positions do not
    correspond: no star and a different count, a splat in the values, more
    than one star, or too few values. A starred target also pairs None, since
    it collects a list no single value is; the targets before and after the
    star keep their leading and trailing values."""
    stars = [i for i, target in enumerate(targets) if _is_starred_target(target)]
    if any(
        node.type in (cs.TS_PY_LIST_SPLAT, cs.TS_PY_DICTIONARY_SPLAT)
        for value in values
        for node in (value, *value.named_children)
    ):
        return [None] * len(targets)
    if not stars:
        if len(values) != len(targets):
            return [None] * len(targets)
        return list(values)
    if len(stars) > 1:
        return [None] * len(targets)
    star = stars[0]
    tail = len(targets) - star - 1
    if len(values) < len(targets) - 1:
        return [None] * len(targets)
    trailing = list(values[len(values) - tail :]) if tail else []
    return [*values[:star], None, *trailing]


def _self_assignment_pairs(
    assignment: ASTNode, prefix: str
) -> list[tuple[str, ASTNode | None]]:
    """(attribute name, value node or None when unpaired) for each direct
    `<receiver>.<name>` target of an assignment: a single attribute, or the
    direct attributes an unpacking writes (`self.r, self.w = Reader(),
    Writer()`, issue #4369).

    A target nested in another attribute (`self.pipe.r`) is another object's
    member here and pairs nothing. Unpacking positions that do not correspond
    (a splat, a count mismatch, a non-literal right-hand side) pair None, so
    the caller records the write as unknown rather than dropping it."""
    left = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
    right = assignment.child_by_field_name(cs.TS_FIELD_RIGHT)
    if left is None:
        return []
    receiver = prefix.removesuffix(cs.SEPARATOR_DOT)
    if left.type == cs.TS_PY_ATTRIBUTE:
        attr_name = _direct_attribute_name(left, receiver)
        return [(attr_name, right)] if attr_name else []
    if left.type not in cs.PY_UNPACKING_TARGET_TYPES:
        return []
    targets = [target for target in left.named_children if target.type != cs.TS_COMMENT]
    if right is None or right.type not in cs.PY_UNPACKING_VALUE_TYPES:
        values: list[ASTNode] = []
    else:
        values = [
            value for value in right.named_children if value.type != cs.TS_COMMENT
        ]
    paired = _pair_unpacking_targets(targets, values)
    pairs: list[tuple[str, ASTNode | None]] = []
    for target, value in zip(targets, paired, strict=True):
        attr_name = _target_attribute_name(target, receiver)
        if attr_name:
            pairs.append((attr_name, None if _is_starred_target(target) else value))
    return pairs


def _assigns_by_unpacking(assignment: ASTNode) -> bool:
    """Whether the assignment's left-hand side is an unpacking target
    (`a, b = ...`), so a value of None is an unpaired position rather than
    the right-hand side itself."""
    left = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
    return left is not None and left.type in cs.PY_UNPACKING_TARGET_TYPES


def _writes_a_self_attribute(left: ASTNode) -> bool:
    """Whether an assignment's left-hand side writes a direct receiver
    attribute: a single attribute, or an unpacking target holding one
    (`self.a, self.b = ...`, issue #4369). A nested attribute or a write on
    another object is not this class's member."""
    if left.type == cs.TS_PY_ATTRIBUTE:
        return _is_direct_self_attribute(left)
    if left.type not in cs.PY_UNPACKING_TARGET_TYPES:
        return False
    return any(
        _target_attribute_name(target, cs.PY_KEYWORD_SELF) is not None
        or _target_attribute_name(target, cs.PY_KEYWORD_CLS) is not None
        for target in left.named_children
        if target.type != cs.TS_COMMENT
    )


def _bound_target_names(node: ASTNode | None) -> Iterator[str]:
    if node is None:
        return
    if node.type == cs.TS_PY_IDENTIFIER:
        if text := safe_decode_text(node):
            yield text
        return
    if node.type in _TARGET_WRAPPERS:
        for child in node.named_children:
            yield from _bound_target_names(child)


def _binding_target_nodes(node: ASTNode) -> list[ASTNode]:
    ntype = node.type
    if ntype in (
        cs.TS_PY_ASSIGNMENT,
        cs.TS_PY_AUGMENTED_ASSIGNMENT,
        cs.TS_PY_FOR_STATEMENT,
    ):
        target = node.child_by_field_name(cs.TS_FIELD_LEFT)
        return [target] if target is not None else []
    if ntype in (_ALIAS_BOUNDARIES | {"named_expression"}):
        target = node.child_by_field_name(cs.FIELD_NAME)
        return [target] if target is not None else []
    if ntype == "as_pattern":
        target = node.child_by_field_name(cs.FIELD_ALIAS)
        return [target] if target is not None else []
    if ntype == "delete_statement":
        return list(node.named_children)
    return []


def _record_target_rebinds(
    node: ASTNode,
    params: Collection[str],
    loop_ids: frozenset[int],
    rebinds: dict[str, list[tuple[int, frozenset[int]]]],
) -> None:
    for target in _binding_target_nodes(node):
        for name in _bound_target_names(target):
            if name in params:
                rebinds.setdefault(name, []).append((target.start_byte, loop_ids))


def _collect_parameter_rebinds(
    body: ASTNode, params: Collection[str]
) -> dict[str, list[tuple[int, frozenset[int]]]]:
    if not params:
        return {}
    rebinds: dict[str, list[tuple[int, frozenset[int]]]] = {}
    stack: list[tuple[ASTNode, frozenset[int]]] = [(body, frozenset())]
    while stack:
        node, loop_ids = stack.pop()
        _record_target_rebinds(node, params, loop_ids, rebinds)
        if node.type in _EXIT_SCOPE_BOUNDARIES:
            continue
        next_loops = loop_ids | {node.id} if node.type in _PY_LOOP_TYPES else loop_ids
        stack.extend((child, next_loops) for child in node.named_children)
    return rebinds


def _enclosing_loop_ids(node: ASTNode, body: ASTNode) -> frozenset[int]:
    loops: set[int] = set()
    current = node.parent
    while current is not None and current != body:
        if current.type in _PY_LOOP_TYPES:
            loops.add(current.id)
        current = current.parent
    return frozenset(loops)


def _live_parameters(assignment: ASTNode, ctx: _MethodWriteContext) -> dict[str, str]:
    if not ctx.param_rebinds:
        return ctx.parameters.copy()
    assign_loops = _enclosing_loop_ids(assignment, ctx.body)
    return {
        name: param_type
        for name, param_type in ctx.parameters.items()
        if not any(
            start < assignment.start_byte or (loops & assign_loops)
            for start, loops in ctx.param_rebinds.get(name, ())
        )
    }


def local_aliases(caller_node: ASTNode) -> dict[str, _Alias]:
    """What each local of the caller was assigned (`resolver =
    self._resolver`, `resolved = target or Path("x")`), so its type
    propagates from what it can evaluate to. The Rust tree bridge walks the
    body when it can; `python_local_aliases` is its twin and the reference."""
    if (bridge := native_trees.alias_bridge()) is not None:
        try:
            return aliases_from_native(caller_node, bridge.local_aliases(caller_node))
        except native_trees.NotBorrowed:
            pass
    return python_local_aliases(caller_node)


def aliases_from_native(
    caller_node: ASTNode, native: list[NativeAlias]
) -> dict[str, _Alias]:
    """The bridge's aliases, each leaf (a descendant index under the caller)
    turned back into the node the twin returns."""
    cursor = caller_node.walk()

    def leaves(indices: list[int]) -> list[ASTNode]:
        nodes: list[ASTNode] = []
        for index in indices:
            cursor.goto_descendant(index)
            if (node := cursor.node) is None:
                raise native_trees.NotBorrowed(f"no node at descendant index {index}")
            nodes.append(node)
        return nodes

    return {
        local: _Alias(leaves(candidates), dunder, leaves(reflected))
        for local, candidates, dunder, reflected in native
    }


def python_local_aliases(caller_node: ASTNode) -> dict[str, _Alias]:
    """`local_aliases` walked in Python. Nested scopes are skipped; a local
    keeps the first alias this walk meets, which pops the last child first."""
    aliases: dict[str, _Alias] = {}
    stack: list[ASTNode] = list(caller_node.children)
    while stack:
        node = stack.pop()
        if node.type in _ALIAS_BOUNDARIES:
            continue
        if node.type == cs.TS_PY_ASSIGNMENT:
            left = node.child_by_field_name(cs.TS_FIELD_LEFT)
            right = node.child_by_field_name(cs.TS_FIELD_RIGHT)
            if (
                left is not None
                and left.type == cs.TS_PY_IDENTIFIER
                and right is not None
                and (local := safe_decode_text(left))
                and local not in aliases
                and (alias := assignment_alias(right)) is not None
            ):
                aliases[local] = alias
        stack.extend(node.children)
    return aliases


def assignment_alias(right: ASTNode) -> _Alias | None:
    """Reduce an assignment's rhs to an `_Alias`, or None if it types nothing.

    A bare call (`x = Engine()`) is left to `_traverse_single_pass`, which
    already types it. An operator whose dunder is not in the table makes
    no claim: its result type is unknown, and untyped is the safe answer.
    """
    if right.type == cs.TS_PY_CALL:
        return None
    dunder: str | None = None
    reflected: list[ASTNode] = []
    if right.type == cs.TS_PY_BINARY_OPERATOR:
        operator = right.child_by_field_name(cs.FIELD_OPERATOR)
        token = safe_decode_text(operator) if operator is not None else None
        dunder = cs.PY_BINARY_OPERATOR_DUNDERS.get(token or "")
        if dunder is None:
            return None
        left = right.child_by_field_name(cs.TS_FIELD_LEFT)
        right_operand = right.child_by_field_name(cs.TS_FIELD_RIGHT)
        candidates = _value_leaves(left, 1) if left is not None else []
        if right_operand is not None:
            reflected = _value_leaves(right_operand, 1)
    else:
        candidates = _value_leaves(right, 0)
    if not candidates and not reflected:
        return None
    return _Alias(candidates, dunder, reflected)


def _value_leaves(node: ASTNode, depth: int) -> list[ASTNode]:
    """The leaf expressions an rhs can evaluate to, in preference order.

    Without this a variable assigned from any expression got NO type, and a
    later `var.method()` fell back to matching the bare method name against
    every class that defines it (issue #1868): `resolved = target or
    Path("x")` followed by `resolved.resolve()` emitted a CALLS edge to every
    `resolve` method in the project.

    `depth` bounds the descent: a RecursionError here would not surface --
    this runs inside the broad `except Exception` in `type_inference.py`,
    which would discard the whole function's type map and revert every
    receiver in it to bare-name matching, reintroducing #1868 from an
    unrelated statement elsewhere in the same function.
    """
    if depth > _MAX_ALIAS_DEPTH:
        return []
    if node.type in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE, cs.TS_PY_CALL):
        return [node]
    if node.type == cs.TS_PY_BOOLEAN_OPERATOR:
        picks = _boolean_value_operands(node)
    elif node.type == cs.TS_PY_CONDITIONAL_EXPRESSION:
        # `a if cond else b`: the VALUE operands are the first and last
        # named children; the middle one is the condition, whose type is
        # irrelevant. None of the three carries a field name.
        kids = node.named_children
        picks = [kids[0], kids[-1]] if kids else []
    elif node.type == cs.TS_PY_BINARY_OPERATOR:
        # Nested under another expression (`(a / b) or c`): the left
        # operand is the value's origin and the operator is not tracked
        # this deep -- an approximation that is right for path idioms.
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        picks = [left] if left is not None else []
    elif node.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        picks = list(node.named_children[:1])
    else:
        return []
    return [leaf for pick in picks for leaf in _value_leaves(pick, depth + 1)]


def _boolean_value_operands(node: ASTNode) -> list[ASTNode]:
    """The operands `a or b` / `a and b` can evaluate to.

    `or` yields whichever operand is truthy first, so both are candidates,
    left preferred. `and` yields the RIGHT operand whenever the left is
    truthy, and a falsy left otherwise -- never something a method is then
    called on -- so only the right operand is a receiver candidate. Taking
    the left would type `flag and Engine()` as bool and drop the call.
    """
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    is_and = operator is not None and safe_decode_text(operator) == cs.PY_OP_AND
    fields = [cs.TS_FIELD_RIGHT] if is_and else [cs.TS_FIELD_LEFT, cs.TS_FIELD_RIGHT]
    return [
        operand
        for field in fields
        if (operand := node.child_by_field_name(field)) is not None
    ]


def alias_rules() -> AliasRules:
    """The constants the alias walk reads, as the tree bridge's `aliases`
    rules, so the two walks cannot drift apart on them."""
    return AliasRules(
        boundaries=sorted(_ALIAS_BOUNDARIES),
        assignment=cs.TS_PY_ASSIGNMENT,
        identifier=cs.TS_PY_IDENTIFIER,
        attribute=cs.TS_PY_ATTRIBUTE,
        call=cs.TS_PY_CALL,
        binary_operator=cs.TS_PY_BINARY_OPERATOR,
        boolean_operator=cs.TS_PY_BOOLEAN_OPERATOR,
        conditional_expression=cs.TS_PY_CONDITIONAL_EXPRESSION,
        parenthesized_expression=cs.TS_PY_PARENTHESIZED_EXPRESSION,
        left_field=cs.TS_FIELD_LEFT,
        right_field=cs.TS_FIELD_RIGHT,
        operator_field=cs.FIELD_OPERATOR,
        and_operator=cs.PY_OP_AND,
        dunders=dict(cs.PY_BINARY_OPERATOR_DUNDERS),
        max_depth=_MAX_ALIAS_DEPTH,
    )


if TYPE_CHECKING:
    # A plain class, not a Protocol: a protocol's stub methods count as
    # abstract, and this base sits ahead of the mixins that implement them in
    # the engine's MRO. It exists for the checker only.
    class _VariableAnalyzerDeps:
        _self_assignment_cache: dict[AssignmentScope, dict[str, str] | None]

        @classmethod
        def _receiver_parameter_names(cls, caller_node: ASTNode) -> list[str]: ...

        @classmethod
        def receiver_is_the_class(cls, caller_node: ASTNode) -> bool: ...

        def _literal_type(self, value: ASTNode, module_qn: str) -> str | None: ...

        def _literal_element_type(
            self, literal: ASTNode, module_qn: str
        ) -> str | None: ...

        def shadowed_import_names(
            self, caller: ASTNode, module_qn: str
        ) -> frozenset[str]: ...

        def shadowed_local_names(
            self, caller: ASTNode, module_qn: str
        ) -> frozenset[str]: ...

        def own_class_rebinds_import(
            self, module_qn: str, name: str, scope: ASTNode | None = None
        ) -> bool: ...

        def _infer_type_from_expression(
            self, node: ASTNode, module_qn: str, scope: ASTNode | None = None
        ) -> str | None: ...

        def _type_of_annotated_name(self, text: str, module_qn: str) -> str | None: ...

        def _find_class_node(self, class_qn: str) -> ASTNode | None: ...

        def _find_method_ast_node(self, method_qn: str) -> ASTNode | None: ...

        def _find_class_in_scope(
            self, class_name: str, module_qn: str
        ) -> str | None: ...

        def _infer_method_call_return_type(
            self,
            method_call: str,
            module_qn: str,
            local_var_types: dict[str, str] | None = None,
            scope: ASTNode | None = None,
        ) -> str | None: ...

        def enum_class(self, owner: ASTNode, module_qn: str) -> str | None: ...

        def _get_method_return_type_from_ast(self, method_qn: str) -> str | None: ...

        def _apply_parameter_bounds(
            self, caller: ASTNode, module_qn: str, types: dict[str, str]
        ) -> None: ...

        def _qualify_rebound_annotations(
            self, caller: ASTNode, module_qn: str, types: dict[str, str]
        ) -> None: ...

        def name_typed_parameters(
            self, caller_node: ASTNode, module_qn: str
        ) -> dict[str, str]: ...

    _VarBase: type = _VariableAnalyzerDeps
else:
    _VarBase = object


_DOTTED_NAME = re.compile(r"\w+(?:\.\w+)+")
_UNION_WRAPPER_RE = re.compile(r"^(?:[\w.]+\.)?(?:Union|Optional)\[(.+)\]$")


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split `text` on `sep` only outside `[...]` / `(...)` nesting."""
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts


def _strip_outer_parens(text: str) -> str:
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        balanced = True
        for idx, ch in enumerate(text[:-1]):
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
                if depth == 0:
                    balanced = False
                    break
        if not balanced:
            break
        text = text[1:-1].strip()
    return text


def _collect_union_parts(text: str, out: list[str]) -> None:
    cleaned = _strip_outer_parens(text.strip())
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = _strip_outer_parens(cleaned[1:-1].strip())
    if not cleaned or cleaned == cs.PY_NONE:
        return
    pipe_parts = _split_top_level(cleaned, cs.PY_UNION_SEPARATOR)
    if len(pipe_parts) > 1:
        for part in pipe_parts:
            _collect_union_parts(part, out)
        return
    if match := _UNION_WRAPPER_RE.match(cleaned):
        for part in _split_top_level(match.group(1), ","):
            _collect_union_parts(part, out)
        return
    if cleaned not in out:
        out.append(cleaned)


def python_union_members(type_str: str) -> list[str]:
    """Non-None members of a Python union annotation, preserving order (#3639).

    Handles PEP 604 `A | B`, `A | None`, `Union[A, B]`, `typing.Union[A, B]`,
    `Optional[A | B]`, quoted forward refs, and nested generics without
    splitting inside brackets.
    """
    out: list[str] = []
    _collect_union_parts(type_str, out)
    return out


def _union_members(type_str: str) -> list[str]:
    """The non-None members of a type as written, in order: `A | None | B` -> [A, B]."""
    return python_union_members(type_str)


def _non_none_members(type_str: str) -> frozenset[str]:
    """`Widget | None` and `Widget` name the same receiver; compare them as such."""
    return frozenset(_union_members(type_str))


def _attribute_annotation_type(annotation: str) -> str | None:
    """The type a class-level annotation gives `self.<name>`: a class name,
    or the `list[<element>]` marker loop-variable inference reads for a
    homogeneous container. `Optional[Repo]`, `Repo | None` and `"Repo"` are
    a `Repo`; left untyped, a call on the attribute fell back to a guess by
    method name and bound to an unrelated class (issue #2742)."""
    text = reduce_optional_annotation(annotation)
    if container := re.match(cs.PY_ITERATION_CONTAINER_PATTERN, text):
        element = _homogeneous_element(
            container.group("name"), container.group("inner")
        )
        if element is None:
            return None
        element = reduce_optional_annotation(element)
        return (
            cs.PY_LIST_TYPE_FORMAT.format(element=element)
            if element.isidentifier()
            else None
        )
    return text if text.isidentifier() else None


class _DunderLookup(NamedTuple):
    """Where an operator method was found up a class's bases, and what it returns."""

    owner: str | None  # the class that defines it, None when nothing does
    returned: str | None


def _reflected_dunder(dunder: str) -> str:
    """`__truediv__` -> `__rtruediv__`: the method the RIGHT operand supplies."""
    return f"__r{dunder[2:]}"


def _name_spelling(name: str) -> str:
    """`user_repo`, `UserRepo` and `_UserRepo` all spell `userrepo`."""
    return name.replace(cs.CHAR_UNDERSCORE, "").lower()


def _optional_member(annotation: ASTNode) -> ASTNode | None:
    """The one type an optional annotation allows besides None (`X` of
    `X | None`, `None | X`, `Optional[X]`), the annotation itself when it is
    no union, or None for any other union."""
    node = annotation
    if node.type == cs.TS_PY_TYPE and node.named_children:
        node = node.named_children[0]
    if node.type == cs.TS_PY_BINARY_OPERATOR:
        members = [
            node.child_by_field_name(cs.TS_FIELD_LEFT),
            node.child_by_field_name(cs.TS_FIELD_RIGHT),
        ]
        others = [m for m in members if m is not None and m.type != cs.TS_PY_NONE]
        return others[0] if len(others) == 1 and None not in members else None
    if node.type == cs.TS_PY_GENERIC_TYPE:
        head = next(iter(node.named_children), None)
        params = next(
            (c for c in node.named_children if c.type == cs.TS_PY_TYPE_PARAMETER), None
        )
        if (
            head is None
            or safe_decode_text(head) != cs.PY_TYPING_OPTIONAL
            or params is None
        ):
            return node
        return params.named_children[0] if len(params.named_children) == 1 else None
    return node


def _builtin_annotation(annotation: ASTNode) -> str | None:
    """The builtin an attribute annotation names (`dict`, `list[int]`, and
    `dict | None` or `Optional[dict]`: the value is that builtin whenever it
    is not None), or None for any other type."""
    member = _optional_member(annotation)
    if member is None:
        return None
    text = (safe_decode_text(member) or "").split("[", 1)[0]
    name = text.strip()
    return name if name in cs.PY_BUILTIN_VALUE_TYPES else None


def _attributes_bound_to_non_literals(assignments: list[ASTNode]) -> set[str]:
    """The `self.` attributes the assignments give anything but a literal
    (`self.cache = Bag()`, `self.cache = load()`, and each position of
    `self.a, self.b = Bag(), {}`)."""
    names: set[str] = set()
    for assignment in assignments:
        for attr_name, value in _self_assignment_pairs(assignment, cs.PY_SELF_PREFIX):
            if value is None or python_literal_type(value) is None:
                names.add(attr_name)
    return names


class PythonVariableAnalyzerMixin(_VarBase):
    __slots__ = ()
    import_processor: ImportProcessor
    function_registry: FunctionRegistryTrieProtocol
    queries: Mapping[cs.SupportedLanguage, LanguageQueries]
    _available_classes_cache: dict[str, list[str]]
    _class_member_type_cache: dict[str, dict[str, str]]
    class_inheritance: dict[str, list[str]]

    def annotated_parameter_types(self, caller_node: ASTNode) -> dict[str, str]:
        """Declared parameter annotations on `caller_node` (excluding name guesses)."""
        params_node = caller_node.child_by_field_name(cs.TS_FIELD_PARAMETERS)
        if not params_node:
            return {}
        declared: dict[str, str] = {}
        for param in params_node.children:
            self._process_parameter(param, declared)
        return declared

    def _infer_parameter_types(
        self, caller_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        params_node = caller_node.child_by_field_name(cs.TS_FIELD_PARAMETERS)
        if not params_node:
            return

        for param in params_node.children:
            self._process_parameter(param, local_var_types)
        self._apply_parameter_bounds(caller_node, module_qn, local_var_types)
        self._qualify_rebound_annotations(caller_node, module_qn, local_var_types)
        self._qualify_dotted_annotations(caller_node, module_qn, local_var_types)
        # An untyped parameter's name guess comes from the one list the call
        # resolver labels heuristic, so no guess binds a call exactly (#2608).
        guessed = self.name_typed_parameters(caller_node, module_qn)
        for param_name, class_name in guessed.items():
            local_var_types[param_name] = class_name
            logger.debug(
                "Inferred parameter type: {param} -> {type}",
                param=param_name,
                type=class_name,
            )

    def _qualify_dotted_annotations(
        self, caller_node: ASTNode, module_qn: str, local_var_types: dict[str, str]
    ) -> None:
        """Store a first-party class a parameter's dotted annotation names by
        its qn. `x: shapes.Square` under `import shapes` was kept as written,
        which names no registry entry, so a call on `x` fell to the bare-name
        fallback and bound to the first class with such a method (#4359). A
        head the def binds itself is a local, not the import, and keeps the
        text as written."""
        shadowed: frozenset[str] | None = None
        for name, annotation in local_var_types.items():
            if not _DOTTED_NAME.fullmatch(annotation):
                continue
            head = annotation.partition(cs.SEPARATOR_DOT)[0]
            if head in local_var_types or not (
                class_qn := resolve_dotted_class(
                    annotation,
                    module_qn,
                    self.import_processor,
                    self.function_registry,
                    self.own_class_rebinds_import(module_qn, head, caller_node),
                )
            ):
                continue
            if shadowed is None:
                shadowed = self.shadowed_import_names(caller_node, module_qn)
            if head not in shadowed:
                local_var_types[name] = class_qn

    def _process_parameter(
        self, param: ASTNode, local_var_types: dict[str, str]
    ) -> None:
        match param.type:
            case cs.TS_PY_TYPED_PARAMETER:
                self._process_typed_parameter(param, local_var_types)
            case cs.TS_PY_TYPED_DEFAULT_PARAMETER:
                self._process_typed_default_parameter(param, local_var_types)

    def _process_typed_parameter(
        self, param: ASTNode, local_var_types: dict[str, str]
    ) -> None:
        param_name_node = next(
            (c for c in param.children if c.type == cs.TS_PY_IDENTIFIER), None
        )
        param_type_node = param.child_by_field_name(cs.TS_FIELD_TYPE)
        if not (
            param_name_node
            and param_type_node
            and param_name_node.text
            and param_type_node.text
            and (param_name := safe_decode_text(param_name_node))
            and (param_type := annotation_text(param_type_node))
        ):
            return
        # `Optional[Repo]` and `"Repo"` type the parameter as `Repo`, as the
        # return-annotation reader already does; stored verbatim they name no
        # class and the call on the parameter got no edge (issue #2646). Forward
        # references are read first (#2837), so `Dict[str, "Repo"]` unquotes too.
        local_var_types[param_name] = reduce_optional_annotation(
            unquote_forward_refs(param_type)
        )

    def _process_typed_default_parameter(
        self, param: ASTNode, local_var_types: dict[str, str]
    ) -> None:
        param_name_node = param.child_by_field_name(cs.TS_FIELD_NAME)
        param_type_node = param.child_by_field_name(cs.TS_FIELD_TYPE)
        if not (
            param_name_node
            and param_type_node
            and param_name_node.text
            and param_type_node.text
            and (param_name := safe_decode_text(param_name_node))
            and (param_type := annotation_text(param_type_node))
        ):
            return
        # `Optional[Repo]` and `"Repo"` type the parameter as `Repo`, as the
        # return-annotation reader already does; stored verbatim they name no
        # class and the call on the parameter got no edge (issue #2646). Forward
        # references are read first (#2837), so `Dict[str, "Repo"]` unquotes too.
        local_var_types[param_name] = reduce_optional_annotation(
            unquote_forward_refs(param_type)
        )

    def _infer_type_from_parameter_name(
        self, param_name: str, module_qn: str
    ) -> str | None:
        # `self` / `cls` ARE the enclosing class, which the type-map builder
        # seeds from the class itself; matched by name, an imported `F`
        # ("self".endswith("f")) took every receiver in the module (#2608).
        if param_name in cs.PY_RECEIVER_PARAM_NAMES:
            return None
        logger.debug(
            "Attempting to infer type for parameter '{param}' in module '{module}'",
            param=param_name,
            module=module_qn,
        )
        available_class_names = self._collect_available_classes(module_qn)
        logger.debug(
            "Available classes in scope: {classes}", classes=available_class_names
        )
        return self._find_best_class_match(param_name, available_class_names)

    def _collect_available_classes(self, module_qn: str) -> list[str]:
        if module_qn in self._available_classes_cache:
            return self._available_classes_cache[module_qn]
        available_class_names: list[str] = []
        for qn, node_type in self.function_registry.find_with_prefix(module_qn):
            if node_type != NodeType.CLASS:
                continue
            if cs.SEPARATOR_DOT.join(qn.split(cs.SEPARATOR_DOT)[:-1]) == module_qn:
                available_class_names.append(qn.split(cs.SEPARATOR_DOT)[-1])

        if module_qn not in self.import_processor.import_mapping:
            self._available_classes_cache[module_qn] = available_class_names
            return available_class_names

        for local_name, imported_qn in self.import_processor.import_mapping[
            module_qn
        ].items():
            if self.function_registry.get(imported_qn) == NodeType.CLASS:
                available_class_names.append(local_name)

        self._available_classes_cache[module_qn] = available_class_names
        return available_class_names

    def _find_best_class_match(
        self, param_name: str, available_class_names: list[str]
    ) -> str | None:
        # Only the parameter's WHOLE name spelling a class names it: `payload`
        # a `Payload`, `user_repo` a `UserRepo`. A suffix or substring does not
        # (`data` is no `A`, `user` no `AppUser`), nor does a class name too
        # short to tell from an ordinary variable, and two classes spelled
        # alike leave the parameter untyped rather than pick one (#2608).
        spelled = _name_spelling(param_name)
        matches = {
            class_name
            for class_name in available_class_names
            if len(class_spelling := _name_spelling(class_name))
            >= cs.PY_PARAM_NAME_MIN_CLASS_LEN
            and class_spelling == spelled
        }
        match = next(iter(matches)) if len(matches) == 1 else None
        logger.debug(
            "Class named by parameter '{param}': {match}", param=param_name, match=match
        )
        return match

    def container_types(
        self, module_qn: str
    ) -> tuple[Callable[[str], str | None], Callable[[str], bool]]:
        """How an annotation of the module reads: what a standard container
        iterates, and whether its head names a standard container."""
        return (
            partial(self._container_element_type, module_qn=module_qn),
            partial(self._is_standard_container, module_qn=module_qn),
        )

    def _container_element_type(
        self, type_str: str | None, module_qn: str
    ) -> str | None:
        """What a homogeneous standard container's type says it iterates,
        read as the return annotation pass reads it."""
        if not type_str or not (
            container := re.fullmatch(cs.PY_ITERATION_CONTAINER_PATTERN, type_str)
        ):
            return None
        head = type_str.partition(cs.PY_ANNOTATION_ARGS_OPEN)[0]
        if not self._is_standard_container(head, module_qn):
            return None
        element = _homogeneous_element(
            container.group("name"), container.group("inner")
        )
        if not element:
            return None
        name = reduce_optional_annotation(element)
        # An element already resolved carries its folders' names, and `my-shop`
        # is no identifier; the class being indexed says it is a name (#4360).
        return (
            name
            if name in self.function_registry
            or all(part.isidentifier() for part in name.split(cs.SEPARATOR_DOT))
            else None
        )

    def _is_standard_container(self, head: str, module_qn: str) -> bool:
        """Whether `head`, in an annotation of the module, is Python's own
        container and not one the project defines under its name."""
        if head == cs.TYPE_INFERENCE_LIST:
            # The marker the inference itself writes, as well.
            return True
        imports = self.import_processor.import_mapping.get(module_qn, {})
        resolved = utils.annotated_name_qn(head, imports)
        module, dotted, _ = resolved.rpartition(cs.SEPARATOR_DOT)
        if dotted:
            return module in cs.PY_STANDARD_CONTAINER_MODULES
        # A builtin, or a name a star import brings in.
        return f"{module_qn}{cs.SEPARATOR_DOT}{head}" not in self.function_registry

    def comprehension_receiver(
        self,
        binders: tuple[ASTNode, ...],
        call_name: str,
        types: dict[str, str],
        module_qn: str,
    ) -> dict[str, str]:
        """Apply the comprehension clauses and lambdas around a call to it
        alone, for the name its receiver starts with."""
        name, _, member = call_name.partition(cs.SEPARATOR_DOT)
        if not any(utils.binds_around_call(binder, name) for binder in binders):
            return types
        view = types.copy()
        for binder in binders:
            if utils.binds_around_call(binder, name):
                self._rebind_receiver(binder, name, view, module_qn)
            elif binder.type != cs.TS_PY_LAMBDA:
                self._analyze_for_clause(binder, view, module_qn)
        if name in view and cs.SEPARATOR_DOT in member:
            # `w.child.render()` reads the type of `w.child`.
            members = {name: view[name]}
            self._expand_chained_attribute_types(members, module_qn)
            view.update(members)
        return view

    def _rebind_receiver(
        self, binder: ASTNode, name: str, view: dict[str, str], module_qn: str
    ) -> None:
        """Give `name` what the clause or lambda binds it to. What the view
        holds of its members belongs to another binding of the name."""
        bound = self._type_bound_around_call(binder, name, view, module_qn)
        prefix = f"{name}{cs.SEPARATOR_DOT}"
        for key in [key for key in view if key == name or key.startswith(prefix)]:
            del view[key]
        if bound:
            view[name] = bound

    def _type_bound_around_call(
        self, binder: ASTNode, name: str, view: dict[str, str], module_qn: str
    ) -> str | None:
        if binder.type == cs.TS_PY_LAMBDA:
            # `lambda w=w: w.render()` keeps the value the name had.
            parameter = utils.lambda_parameter(binder, name)
            default = parameter and parameter.child_by_field_name(cs.FIELD_VALUE)
            return view.get(safe_decode_text(default) or "") if default else None
        target = binder.child_by_field_name(cs.FIELD_LEFT)
        source = binder.child_by_field_name(cs.FIELD_RIGHT)
        if target is None or source is None or target.type != cs.TS_PY_IDENTIFIER:
            return None
        return self._infer_iterable_element_type(source, view, module_qn)

    def _analyze_comprehension(
        self, comp_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        for child in comp_node.children:
            if child.type == cs.TS_PY_FOR_IN_CLAUSE:
                self._analyze_for_clause(child, local_var_types, module_qn)

    def _analyze_for_loop(
        self, for_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        self._analyze_for_clause(for_node, local_var_types, module_qn)

    def _analyze_for_clause(
        self, node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        if (left_node := node.child_by_field_name(cs.TS_FIELD_LEFT)) and (
            right_node := node.child_by_field_name(cs.TS_FIELD_RIGHT)
        ):
            self._infer_loop_var_from_iterable(
                left_node, right_node, local_var_types, module_qn
            )

    def _infer_loop_var_from_iterable(
        self,
        left_node: ASTNode,
        right_node: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        if not (loop_var := self._extract_variable_name(left_node)):
            return

        if element_type := self._infer_iterable_element_type(
            right_node, local_var_types, module_qn
        ):
            local_var_types[loop_var] = element_type
            logger.debug(
                "Inferred loop variable type: {var} -> {type}",
                var=loop_var,
                type=element_type,
            )

    def _infer_iterable_element_type(
        self, iterable_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> str | None:
        if iterable_node.type in cs.PY_ITERABLE_LITERALS:
            return self._literal_element_type(iterable_node, module_qn)

        if iterable_node.type == cs.TS_PY_CALL:
            # `for w in load_widgets():` types through the callee's container
            # return annotation (`-> list[Widget]`); a scalar return is not an
            # element type, so only the container marker unwraps. A
            # `self.load_more()` iterable falls back to the enclosing class's
            # own method.
            call_text = safe_decode_text(iterable_node)
            if not call_text:
                return None
            return self._container_element_type(
                self._infer_method_call_return_type(
                    call_text, module_qn, local_var_types, iterable_node
                )
                or self._self_method_element_type(iterable_node, module_qn),
                module_qn,
            )

        if iterable_node.type == cs.TS_PY_ATTRIBUTE:
            # `for w in self.widgets:` reads the attribute's already-inferred
            # container type (keyed as `self.widgets` by the self-assignment
            # pass).
            attr_text = safe_decode_text(iterable_node)
            if not attr_text:
                return None
            return self._container_element_type(
                local_var_types.get(attr_text), module_qn
            )

        if (
            iterable_node.type != cs.TS_PY_IDENTIFIER
            or iterable_node.text is None
            or (var_name := safe_decode_text(iterable_node)) is None
        ):
            return None
        if enum := self.enum_class(iterable_node, module_qn):
            return enum
        return self._infer_variable_element_type(var_name, local_var_types, module_qn)

    def _infer_instance_variable_types_from_assignments(
        self,
        assignments: list[ASTNode],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        rebound = _attributes_bound_to_non_literals(assignments)
        for assignment in assignments:
            self._process_self_assignment(
                assignment, local_var_types, module_qn, rebound
            )

    def _process_self_assignment(
        self,
        assignment: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
        rebound: set[str] | None = None,
        prefix: str = cs.PY_SELF_PREFIX,
    ) -> None:
        """`rebound`: the `self.` attributes some assignment among those read
        gives a value other than a literal, which a literal does not type.
        A direct target of an unpacking whose position pairs no value (a
        splat, a count mismatch, a non-literal right-hand side) is not typed
        from this assignment (issue #4369)."""
        annotation_node = assignment.child_by_field_name(cs.TS_FIELD_TYPE)
        for attr_name, right_node in _self_assignment_pairs(assignment, prefix):
            if annotation_node is not None:
                if typed := self._annotated_attribute_type(annotation_node, module_qn):
                    local_var_types[attr_name] = typed
                else:
                    local_var_types.pop(attr_name, None)
                continue
            if right_node is None:
                continue
            assigned_type = self._assigned_attribute_type(
                attr_name, right_node, assignment, local_var_types, module_qn, rebound
            )
            if assigned_type:
                local_var_types[attr_name] = assigned_type
                logger.debug(
                    "Inferred instance variable: {attr} -> {type}",
                    attr=attr_name,
                    type=assigned_type,
                )

    def _assigned_attribute_type(
        self,
        attr_name: str,
        value: ASTNode,
        assignment: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
        rebound: set[str] | None,
    ) -> str | None:
        """The type `value` gives the attribute `assignment` writes it to,
        without an annotation; `rebound` as in `_process_self_assignment`."""
        # Read without its body's type map (a whole module's self-assignments,
        # or `__init__`'s for another method), so the assignment goes along:
        # `self.client = pkg.Client()` under a parameter `pkg` is not the
        # imported package's class.
        assigned_type = self._infer_type_from_expression(value, module_qn, assignment)
        if not assigned_type and value.type == cs.TS_PY_IDENTIFIER:
            # self.x = param: a bare identifier carries the type of the matching
            # (already-seeded) parameter or local, so flow it onto the attribute.
            ident = safe_decode_text(value)
            assigned_type = local_var_types.get(ident) if ident else None
        if not assigned_type and (rebound is None or attr_name not in rebound):
            # `self.cache = {}`: the builtin, so `self.cache.get(k)` is
            # `dict.get` (issue #2859). An annotated assignment never gets
            # here: its annotation decided the type already. As for a local, a
            # literal types the attribute only when every assignment to it
            # is one: the map is flat, so `self.cache = Bag()`, a call, then
            # `self.cache = {}` must not let the literal decide that call
            # (Greptile, PR #2912).
            assigned_type = self._literal_type(value, module_qn)
        return assigned_type

    def _annotated_attribute_type(
        self, annotation_node: ASTNode, module_qn: str
    ) -> str | None:
        # Through any `Annotated[T, ...]` to `T`, as the other annotation
        # readers are (issue #2873).
        annotation = annotation_text(annotation_node)
        if annotation:
            annotation = unquote_forward_refs(annotation)
            # The shared normalizer accepts optional pipe unions, but not
            # their typing.Union spelling.
            if union := re.fullmatch(
                r"(?:typing\.)?Union\[([^,\[\]]+),\s*None\]", annotation
            ):
                annotation = f"{union.group(1)} | None"
        assigned_type = (
            self._type_of_annotated_name(annotation, module_qn) if annotation else None
        )
        if element := self._container_element_type(
            assigned_type or annotation, module_qn
        ):
            # Keep the marker intact. Only the element can name a project class.
            item = self._get_project_class_qn(element, module_qn) or element
            return cs.PY_LIST_TYPE_FORMAT.format(element=item)
        if (
            assigned_type
            and cs.SEPARATOR_DOT in assigned_type
            and not self._get_project_class_qn(assigned_type, module_qn)
        ):
            # `models.Store` / `m.Store` names the class through the
            # module's imports; the registry only knows `proj.models.Store`.
            assigned_type = resolve_dotted_class(
                assigned_type,
                module_qn,
                self.import_processor,
                self.function_registry,
            )
        if assigned_type and self._get_project_class_qn(assigned_type, module_qn):
            return assigned_type
        # `self.cache: dict = {}` is the builtin its annotation names,
        # so `self.cache.get(k)` is `dict.get` (issue #2859, CodeRabbit
        # on PR #2912).
        return _builtin_annotation(annotation_node)

    def _analyze_self_assignments(
        self, node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        self._infer_instance_variable_types_from_assignments(
            self._assignment_nodes(node), local_var_types, module_qn
        )

    def _assignment_nodes(self, node: ASTNode) -> list[ASTNode]:
        py_lang_queries = self.queries.get(cs.SupportedLanguage.PYTHON)
        py_lang_obj = py_lang_queries["language"] if py_lang_queries else None
        if py_lang_obj is not None:
            try:
                q = get_cached_query(py_lang_obj, "(assignment) @assignment")
                cursor = QueryCursor(q)
                captures = sorted_captures(cursor, node)
                return captures.get("assignment", [])
            except Exception:  # noqa: S110 - a failed query falls back to the walk below
                pass
        walked: list[ASTNode] = []
        stack: list[ASTNode] = [node]
        while stack:
            current = stack.pop()
            if current.type == cs.TS_PY_ASSIGNMENT:
                walked.append(current)
            stack.extend(reversed(current.children))
        return walked

    def _self_method_element_type(
        self, call_node: ASTNode, module_qn: str
    ) -> str | None:
        """The return type of a ``self.m()`` call, resolved on the enclosing
        class.

        Deliberately scoped to iterable position: a general ``self`` receiver
        must stay override-aware (an abstract stub's concrete sibling wins),
        but an iterated call only needs the visible method's container
        annotation.
        """
        func_node = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if func_node is None or func_node.type != cs.TS_PY_ATTRIBUTE:
            return None
        text = safe_decode_text(func_node)
        if not text or not text.startswith(cs.PY_SELF_PREFIX):
            return None
        parts = text.split(cs.SEPARATOR_DOT)
        if len(parts) != 2:
            return None
        if (class_node := self._enclosing_class_node(call_node)) is None:
            return None
        name_node = class_node.child_by_field_name(cs.FIELD_NAME)
        if name_node is None or not (class_name := safe_decode_text(name_node)):
            return None
        class_qn = self._find_class_in_scope(class_name, module_qn) or class_name
        if cs.SEPARATOR_DOT not in class_qn:
            # A same-module class resolves to its bare name; the method lookup
            # needs the full module.Class.method shape.
            class_qn = f"{module_qn}{cs.SEPARATOR_DOT}{class_qn}"
        return self._get_method_return_type_from_ast(
            f"{class_qn}{cs.SEPARATOR_DOT}{parts[1]}"
        )

    def _enclosing_class_node(self, node: ASTNode) -> ASTNode | None:
        current = node.parent
        while current is not None:
            if current.type == cs.TS_PY_CLASS_DEFINITION:
                return current
            current = current.parent
        return None

    @staticmethod
    def _direct_method_of_class(
        assignment: ASTNode, class_node: ASTNode
    ) -> ASTNode | None:
        left = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
        if left is None or not _writes_a_self_attribute(left):
            return None
        method = assignment.parent
        while method is not None and method.type not in _ALIAS_BOUNDARIES:
            method = method.parent
        if method is None or method.type != cs.TS_PY_FUNCTION_DEFINITION:
            return None
        parent = method.parent
        if parent is not None and parent.type == cs.TS_PY_DECORATED_DEFINITION:
            parent = parent.parent
        return method if parent is not None and parent.parent == class_node else None

    def _assigned_member_types(
        self, class_node: ASTNode, module_qn: str
    ) -> dict[str, str]:
        # Group only writes in the direct methods of this class. An inner
        # function, nested class or staticmethod can bind its own self.
        key = assignment_scope(class_node, module_qn)
        if key in self._self_assignment_cache:
            return self._self_assignment_cache[key] or {}
        self._self_assignment_cache[key] = None
        writes: dict[ASTNode, list[ASTNode]] = {}
        for assignment in self._assignment_nodes(class_node):
            if (
                method := self._direct_method_of_class(assignment, class_node)
            ) is not None:
                writes.setdefault(method, []).append(assignment)

        types: dict[str, set[str]] = {}
        for method, assignments in writes.items():
            for member, values in self._method_member_types(
                method, assignments, module_qn
            ).items():
                types.setdefault(member, set()).update(values)
        # No invocation order is implied by the order of methods in the
        # class. A local write in the caller still takes precedence. Keep
        # rejected/untyped members under _UNKNOWN_MEMBER_TYPE so base classes
        # cannot fill them back in (Greptile P1, #4128).
        result = {
            name: next(iter(values)) if len(values) == 1 else _UNKNOWN_MEMBER_TYPE
            for name, values in types.items()
        }
        self._self_assignment_cache[key] = result
        return result

    def _method_member_types(
        self, method: ASTNode, assignments: list[ASTNode], module_qn: str
    ) -> dict[str, set[str]]:
        receiver = self._receiver_parameter_names(method)
        if not receiver:
            return {}
        if receiver[0] == cs.PY_KEYWORD_CLS and not self.receiver_is_the_class(method):
            return {}
        body = method.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return {}
        parameters = self.annotated_parameter_types(method)
        enclosing = _enclosing_function(method)
        ctx = _MethodWriteContext(
            parameters=parameters,
            param_rebinds=_collect_parameter_rebinds(body, parameters),
            shadowed=self.shadowed_local_names(method, module_qn),
            enclosing_shadowed=(
                self.shadowed_local_names(enclosing, module_qn)
                if enclosing is not None
                else frozenset()
            ),
            enclosing_func=enclosing,
            body=body,
            module_qn=module_qn,
            rebound=_attributes_bound_to_non_literals(assignments),
            prefix=receiver[0] + cs.SEPARATOR_DOT,
            types={},
            pinned=set(),
        )
        by_stmt: dict[int, list[ASTNode]] = {}
        for assignment in assignments:
            if (stmt := _body_statement_for(assignment, body)) is not None:
                by_stmt.setdefault(stmt.id, []).append(assignment)
        for stmt in body.named_children:
            for assignment in by_stmt.get(stmt.id, ()):
                self._record_method_assignment(assignment, stmt, ctx)
            if ctx.types and _statement_may_exit(stmt):
                ctx.pinned.update(ctx.types)
        return ctx.types

    def _record_method_assignment(
        self, assignment: ASTNode, stmt: ASTNode, ctx: _MethodWriteContext
    ) -> None:
        for resolved in self._assignment_member_types(assignment, ctx):
            member, assigned = resolved
            # A later top-level write replaces an earlier one only when no
            # earlier statement after a write could have returned, raised, or
            # yielded (Greptile P1, #4128).
            if assignment.parent == stmt and member not in ctx.pinned:
                ctx.types[member] = {assigned}
            else:
                ctx.types.setdefault(member, set()).add(assigned)

    def _normalize_dotted_member_type(
        self,
        type_name: str,
        head: str,
        ctx: _MethodWriteContext,
        scope: ASTNode | None,
    ) -> str:
        rebinds = self.own_class_rebinds_import(ctx.module_qn, head, scope)
        resolved = resolve_dotted_class(
            type_name,
            ctx.module_qn,
            self.import_processor,
            self.function_registry,
            rebinds,
        )
        if resolved is not None:
            return resolved
        if rebinds:
            return _UNKNOWN_MEMBER_TYPE
        return type_name

    def _normalize_member_type(
        self,
        type_name: str,
        ctx: _MethodWriteContext,
        assignment: ASTNode,
        local: dict[str, str],
        value: ASTNode | None = None,
    ) -> str:
        # Resolve equivalent spellings (`Store`, `models.Store`, alias imports)
        # to one canonical class QN so sibling writes agree (Codex P2, #4128).
        # Constructor names evaluated in the method body honor method-scoped
        # shadows, while declared annotations ignore the method body itself
        # but still honor enclosing function shadows (Greptile P1, #4128).
        if not type_name or type_name in self.function_registry:
            return type_name
        head = type_name.partition(cs.SEPARATOR_DOT)[0]
        origin = _member_type_origin(assignment, type_name, value)
        if origin is _TypeOrigin.METHOD:
            shadowed = ctx.shadowed
            scope: ASTNode | None = assignment
        elif origin is _TypeOrigin.ENCLOSING:
            shadowed = ctx.enclosing_shadowed
            scope = ctx.enclosing_func
        else:
            shadowed = frozenset()
            scope = None
        if head in shadowed or (
            origin is _TypeOrigin.METHOD
            and cs.SEPARATOR_DOT in type_name
            and head in local
        ):
            return _UNKNOWN_MEMBER_TYPE
        if cs.SEPARATOR_DOT in type_name:
            return self._normalize_dotted_member_type(type_name, head, ctx, scope)
        return (
            resolve_class_name(
                type_name,
                ctx.module_qn,
                self.import_processor,
                self.function_registry,
            )
            or type_name
        )

    def _assignment_member_types(
        self, assignment: ASTNode, ctx: _MethodWriteContext
    ) -> list[tuple[str, str]]:
        """(member name, member type) for each direct `<receiver>.<name>`
        target of one assignment: one for a plain attribute target, and one
        per attribute an unpacking writes (`self.r, self.w = Reader(),
        Writer()`, issue #4369).

        A write whose value cannot be paired records `_UNKNOWN_MEMBER_TYPE`
        so an earlier or sibling method's type does not look certain. An
        unannotated `self.x = None` placeholder records nothing."""
        unpacking = _assigns_by_unpacking(assignment)
        annotation = assignment.child_by_field_name(cs.TS_FIELD_TYPE)
        local = _live_parameters(assignment, ctx)
        self._process_self_assignment(
            assignment, local, ctx.module_qn, ctx.rebound, ctx.prefix
        )
        resolved: list[tuple[str, str]] = []
        for attr_name, value in _self_assignment_pairs(assignment, ctx.prefix):
            member = cs.PY_SELF_PREFIX + attr_name[len(ctx.prefix) :]
            if value is not None and _callee_is_shadowed(assignment, ctx, value):
                resolved.append((member, _UNKNOWN_MEMBER_TYPE))
                continue
            if attr_name in local:
                resolved.append(
                    (
                        member,
                        self._normalize_member_type(
                            local[attr_name], ctx, assignment, local, value
                        ),
                    )
                )
                continue
            # Untyped writes (other than unannotated `self.x = None`
            # placeholders) record an unknown sentinel so an earlier or sibling
            # method's type cannot look certain (Greptile P1, #4128). A target
            # of an unpacking whose position pairs no value (a splat, a count
            # mismatch, a non-literal right-hand side) has no known type and
            # records the sentinel too (CodeRabbit, PR #4374).
            if annotation is None and (
                (value is not None and value.type == cs.TS_PY_NONE)
                or (value is None and not unpacking)
            ):
                continue
            resolved.append((member, _UNKNOWN_MEMBER_TYPE))
        return resolved

    def _infer_instance_attributes(
        self, caller_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        if (class_node := self._enclosing_class_node(caller_node)) is None:
            return
        if cs.PY_KEYWORD_SELF not in self._receiver_parameter_names(caller_node):
            return
        for attr, attr_type in self._assigned_member_types(
            class_node, module_qn
        ).items():
            if attr_type:
                local_var_types.setdefault(attr, attr_type)

    def _has_property_decorator(self, decorated_node: ASTNode, module_qn: str) -> bool:
        return any(
            property_decorator(
                name,
                module_qn,
                self.import_processor,
                self.function_registry,
                self.class_inheritance,
            )
            for child in decorated_node.children
            if child.type == cs.TS_PY_DECORATOR and (name := safe_decode_text(child))
        )

    def _infer_property_return_types(
        self, caller_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        # self.prop where prop is an @property carries the property's declared
        # return type, so a chained self.prop.method() resolves against the
        # returned class rather than an ambiguous same-named method elsewhere.
        if (class_node := self._enclosing_class_node(caller_node)) is None:
            return
        self._collect_property_return_types(class_node, local_var_types, module_qn)

    def _collect_property_return_types(
        self, class_node: ASTNode, out: dict[str, str], module_qn: str
    ) -> None:
        body = class_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return
        for child in body.children:
            if child.type != cs.TS_PY_DECORATED_DEFINITION:
                continue
            if not self._has_property_decorator(child, module_qn):
                continue
            func = next(
                (c for c in child.children if c.type == cs.TS_PY_FUNCTION_DEFINITION),
                None,
            )
            if func is None:
                continue
            name_node = func.child_by_field_name(cs.FIELD_NAME)
            return_node = func.child_by_field_name(cs.FIELD_RETURN_TYPE)
            if not (
                name_node
                and (name_text := name_node.text)
                and return_node
                and (return_type := annotation_text(return_node))
            ):
                continue
            # The return_type field wraps a type node; only a bare class name (not
            # a union, subscripted generic, or string forward ref) seeds a type.
            if return_type.isidentifier():
                out.setdefault(
                    f"{cs.PY_SELF_PREFIX}{name_text.decode(cs.ENCODING_UTF8)}",
                    return_type,
                )

    def _infer_class_annotation_types(
        self, caller_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        # A class-level annotation (_handler: LanguageHandler) declares an instance
        # attribute's type even when it is assigned from a factory call whose return
        # type cannot be inferred, so seed self.<name> from the annotation.
        if (class_node := self._enclosing_class_node(caller_node)) is None:
            return
        self._collect_class_annotation_types(class_node, local_var_types)

    def _collect_class_annotation_types(
        self, class_node: ASTNode, out: dict[str, str]
    ) -> None:
        body = class_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return
        for child in body.children:
            if child.type != cs.TS_PY_EXPRESSION_STATEMENT:
                continue
            assignment = child.children[0] if child.children else None
            if assignment is None or assignment.type != cs.TS_PY_ASSIGNMENT:
                continue
            left_node = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
            type_node = assignment.child_by_field_name(cs.TS_FIELD_TYPE)
            if not (
                left_node
                and left_node.type == cs.TS_PY_IDENTIFIER
                and type_node
                and (name := safe_decode_text(left_node))
                and (raw_type := annotation_text(type_node))
                and (type_text := _attribute_annotation_type(raw_type))
            ):
                continue
            out.setdefault(f"{cs.PY_SELF_PREFIX}{name}", type_text)

    def _expand_chained_attribute_types(
        self,
        local_var_types: dict[str, str],
        module_qn: str,
        aliases: dict[str, _Alias] | None = None,
        max_depth: int = 4,
    ) -> None:
        # A chained reference a.b.c needs the type of a.b (member b on a's class).
        # Each pass: (1) propagate local aliases (x = ref) from the referent's type,
        # (2) for every typed ref, seed ref.member -> member type (full QN), so
        # deeper chains and aliases resolve next pass until a fixpoint.
        aliases = aliases or {}
        for _ in range(max_depth):
            # Both passes run every round; stop at the fixpoint.
            aliased = self._propagate_alias_types(aliases, local_var_types, module_qn)
            seeded = self._seed_member_types(local_var_types, module_qn)
            if not (aliased or seeded):
                break

    def _propagate_alias_types(
        self,
        aliases: dict[str, _Alias],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> bool:
        added = False
        for local, alias in aliases.items():
            if local not in local_var_types and (
                alias_type := self._get_alias_type(alias, local_var_types, module_qn)
            ):
                local_var_types[local] = alias_type
                added = True
        return added

    def _seed_member_types(
        self, local_var_types: dict[str, str], module_qn: str
    ) -> bool:
        added = False
        for ref, type_name in list(local_var_types.items()):
            class_qn = self._class_qn_of_type(type_name, module_qn)
            if not class_qn:
                continue
            for member, member_type in self._class_member_types_by_qn(class_qn).items():
                key = f"{ref}{cs.SEPARATOR_DOT}{member}"
                if key not in local_var_types:
                    local_var_types[key] = member_type
                    added = True
        return added

    def _get_alias_type(
        self, alias: _Alias, local_var_types: dict[str, str], module_qn: str
    ) -> str | None:
        """The type an alias gives the variable, after any operator.

        Candidates of different types -- `widget if flag else engine` -- become
        the union an annotation would spell (`Widget | Engine`), so the resolver
        applies the one policy it already has for a genuine multi-type union
        (`_strip_optional`: it "stays unresolved"). Typing only the first branch
        drops the other's call, and leaving the receiver untyped hands it to the
        bare-name fallback, which picks one of the two arbitrarily. Only `| None`
        is ignored when comparing: an Optional and its bare type are the same
        receiver.
        """
        left = self._get_candidate_types(alias.candidates, local_var_types, module_qn)
        if alias.dunder is None:
            return left
        right = self._get_candidate_types(alias.reflected, local_var_types, module_qn)
        return self._get_operator_result_type(left, alias.dunder, right, module_qn)

    def _get_candidate_types(
        self,
        candidates: list[ASTNode],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> str | None:
        found: dict[frozenset[str], str] = {}
        has_unknown_call = False
        for node in candidates:
            if node.type == cs.TS_PY_CALL:
                inferred = self._infer_type_from_expression(node, module_qn, node)
                if inferred is None:
                    has_unknown_call = True
            else:
                inferred = local_var_types.get(safe_decode_text(node) or "")
            if inferred:
                found.setdefault(_non_none_members(inferred), inferred)
        if not found:
            return None
        if has_unknown_call:
            found.setdefault(
                frozenset({_UNKNOWN_CANDIDATE_TYPE}), _UNKNOWN_CANDIDATE_TYPE
            )
        return f" {cs.PY_UNION_SEPARATOR} ".join(found.values())

    def _get_operator_result_type(
        self, left: str | None, dunder: str, right: str | None, module_qn: str
    ) -> str | None:
        """What `left <op> right` evaluates to, following Python's dispatch.

        Each member of the left type is tried first: a project class answers
        with the return type of the operator method found anywhere up its
        bases (`Sub / cfg` where `Base.__truediv__ -> Product` is a Product);
        a type outside the project -- `pathlib.Path`, `str` -- keeps its own
        type, which is right for `Path / "sub"`. A right operand whose class
        is a strict subclass of the left's and provides its OWN reflected
        method goes before the left's forward one. A project class that
        defines the method nowhere hands the operation to the right operand's
        reflected method, exactly as the interpreter would; if that answers
        nothing either the receiver stays untyped rather than guessing.
        """
        right_methods = self._reflected_operator_methods(right, dunder, module_qn)
        results: dict[str, None] = {}
        left_members = _union_members(left) if left else []
        if not left_members:
            results.update(
                dict.fromkeys(
                    method.returned
                    for method in right_methods.values()
                    if method.returned
                )
            )
        for member in left_members:
            if joined := self._joined_container(member, dunder, right, module_qn):
                results.setdefault(joined, None)
                continue
            left_qn = self._get_project_class_qn(member, module_qn)
            for right_qn, method in right_methods.items():
                if returned := self._operator_pair_result(
                    member, left_qn, dunder, right_qn, method
                ):
                    results.setdefault(returned, None)
        return f" {cs.PY_UNION_SEPARATOR} ".join(results) or None

    def _joined_container(
        self, left: str, dunder: str, right: str | None, module_qn: str
    ) -> str | None:
        """What joining a container of known elements with `right` gives:
        itself when both hold the same, else its plain builtin, since
        `[Widget()] + others` also iterates what `others` holds. None where
        `left` is no such container, or the operator keeps its elements."""
        if dunder not in cs.PY_JOINING_DUNDERS:
            return None
        element = self._container_element_type(left, module_qn)
        if element is None:
            return None
        others = _union_members(right) if right else []
        if others and all(
            self._container_element_type(other, module_qn) == element
            for other in others
        ):
            return left
        builtin = left.partition(cs.PY_ANNOTATION_ARGS_OPEN)[0]
        return builtin if builtin in cs.PY_BUILTIN_VALUE_TYPES else None

    def _reflected_operator_methods(
        self, right: str | None, dunder: str, module_qn: str
    ) -> dict[str | None, _DunderLookup]:
        # A non-project member still takes part in dispatch. In particular,
        # `str % (Template | str)` has a str branch even when Template
        # overrides __rmod__. All external right types share that lookup.
        right_classes = dict.fromkeys(
            self._get_project_class_qn(member, module_qn)
            for member in (_union_members(right) if right else [])
        )
        reflected = _reflected_dunder(dunder)
        return {
            qn: self._get_dunder_return_type(qn, reflected)
            if qn is not None
            else _DunderLookup(None, None)
            for qn in right_classes or [None]
        }

    def _operator_pair_result(
        self,
        member: str,
        left_qn: str | None,
        dunder: str,
        right_qn: str | None,
        reflected: _DunderLookup,
    ) -> str | None:
        if left_qn is None:
            if member not in cs.PY_BUILTIN_VALUE_TYPES or right_qn is None:
                return member
            # A builtin generally leaves a project operand to its reflected
            # method. A total operator like str.__mod__ only yields to a
            # subclass that supplies an override.
            if dunder in cs.PY_BUILTIN_TOTAL_OPERATORS.get(member, frozenset()) and (
                reflected.owner is None or member not in self._get_mro(right_qn)
            ):
                return member
            return reflected.returned

        if (
            right_qn is not None
            and right_qn != left_qn
            and reflected.owner is not None
            and left_qn in self._get_mro(right_qn)
            and reflected.owner
            != self._get_dunder_return_type(left_qn, _reflected_dunder(dunder)).owner
        ):
            return reflected.returned
        forward = self._get_dunder_return_type(left_qn, dunder)
        if forward.owner is None:
            return reflected.returned
        return forward.returned

    def _get_project_class_qn(self, type_name: str, module_qn: str) -> str | None:
        """The registry qn of a class THIS project defines, else None.

        `_class_qn_of_type` also answers for an imported external class
        (`pathlib.Path`), spelled as a dotted name that no AST backs. Treating
        that as a project class whose operator is "missing" would hand
        `Path / "sub"` to reflected dispatch and then leave it untyped; the
        registry is what separates a class we can read from one we cannot.
        """
        class_qn = self._class_qn_of_type(type_name, module_qn)
        if not class_qn or self.function_registry.get(class_qn) != NodeType.CLASS:
            return None
        return class_qn

    def _get_dunder_return_type(self, class_qn: str, dunder: str) -> _DunderLookup:
        """The first class up the bases that defines `dunder`, and its return type."""
        for cls in self._get_mro(class_qn):
            method_qn = f"{cls}{cs.SEPARATOR_DOT}{dunder}"
            if self._find_method_ast_node(method_qn) is not None:
                return _DunderLookup(
                    cls, self._get_method_return_type_from_ast(method_qn)
                )
        return _DunderLookup(None, None)

    def _get_mro(self, class_qn: str) -> list[str]:
        """Python's method resolution order for a project class.

        C3 linearisation over `class_inheritance`, which keeps each class's
        bases in declaration order, so `Child(A, B)` with `A(X)` resolves
        `Child, A, X, B` -- the order the interpreter uses -- rather than the
        breadth-first `Child, A, B, X` that put a base's operator ahead of a
        grandparent's. As in the call resolver, cycles and inconsistent
        bases fall back to breadth-first. Type inference also limits depth.
        """
        return c3_linearize(
            class_qn,
            lambda cls: list(self.class_inheritance.get(cls, ())),
            max_depth=_MAX_ALIAS_DEPTH,
        ) or bfs_mro(class_qn, self.class_inheritance)

    def _get_assignment_alias(self, right: ASTNode) -> _Alias | None:
        return assignment_alias(right)

    def _collect_local_aliases(self, caller_node: ASTNode) -> dict[str, _Alias]:
        return local_aliases(caller_node)

    def _class_qn_of_type(self, type_name: str, module_qn: str) -> str | None:
        if cs.SEPARATOR_DOT in type_name:
            return type_name
        return resolve_class_name(
            type_name, module_qn, self.import_processor, self.function_registry
        )

    def _class_member_types_by_qn(self, class_qn: str) -> dict[str, str]:
        if class_qn in self._class_member_type_cache:
            return self._class_member_type_cache[class_qn]
        members: dict[str, str] = {}
        self._class_member_type_cache[class_qn] = members
        blocked: set[str] = set()
        for owner in self._get_mro(class_qn):
            self._merge_owner_member_types(owner, members, blocked)
        return members

    def _merge_owner_member_types(
        self,
        class_qn: str,
        members: dict[str, str],
        blocked: set[str],
    ) -> None:
        class_node = self._find_class_node(class_qn)
        if class_node is not None:
            # A nested class's enclosing function contributes to its name,
            # but has no import map of its own.
            class_module_qn = (
                parser_utils.module_qn_for_entity(
                    class_qn, self.import_processor.module_qn_to_file_path
                )
                or class_qn.rpartition(cs.SEPARATOR_DOT)[0]
            )
            raw: dict[str, str] = {}
            self._collect_property_return_types(class_node, raw, class_module_qn)
            self._collect_class_annotation_types(class_node, raw)
            self._merge_assigned_member_types(class_node, class_module_qn, raw, blocked)
            for attr, attr_type in raw.items():
                if not attr.startswith(cs.PY_SELF_PREFIX):
                    continue
                member = attr[len(cs.PY_SELF_PREFIX) :]
                if member in blocked:
                    continue
                resolved = self._class_qn_of_type(attr_type, class_module_qn)
                members.setdefault(member, resolved or attr_type)

    def _merge_assigned_member_types(
        self,
        class_node: ASTNode,
        class_module_qn: str,
        raw: dict[str, str],
        blocked: set[str],
    ) -> None:
        for attr, attr_type in self._assigned_member_types(
            class_node, class_module_qn
        ).items():
            if not attr.startswith(cs.PY_SELF_PREFIX):
                continue
            if not attr_type:
                if attr not in raw:
                    blocked.add(attr[len(cs.PY_SELF_PREFIX) :])
            else:
                raw.setdefault(attr, attr_type)

    def _infer_variable_element_type(
        self, var_name: str, local_var_types: dict[str, str], module_qn: str
    ) -> str | None:
        if local_var_types.get(var_name) == cs.PY_TYPE_STR:
            # A string iterates as one-character strings (CodeRabbit, PR #2912).
            return cs.PY_TYPE_STR
        if (
            var_name in local_var_types
            and (var_type := local_var_types[var_name])
            # A builtin value (`d = {}`) does not iterate as itself.
            and var_type not in cs.PY_BUILTIN_VALUE_TYPES
        ):
            # A container-marked variable (`widgets = load_widgets()` with a
            # `-> list[Widget]` annotation) iterates as its element type.
            return self._container_element_type(var_type, module_qn)
        return self._infer_method_return_element_type(var_name, module_qn)

    def _infer_method_return_element_type(
        self, var_name: str, module_qn: str
    ) -> str | None:
        if "all_" in var_name or var_name.endswith("s"):
            return self._analyze_repository_item_type(module_qn)
        return None

    def _analyze_repository_item_type(self, module_qn: str) -> str | None:
        repo_qn_patterns = [
            f"{module_qn.split(cs.SEPARATOR_DOT, maxsplit=1)[0]}{'.models.base.'}{cs.PY_CLASS_REPOSITORY}",
            cs.PY_CLASS_REPOSITORY,
        ]

        for repo_qn in repo_qn_patterns:
            create_method = f"{repo_qn}{cs.SEPARATOR_DOT}{'create'}"
            if create_method in self.function_registry:
                return "BaseModel"

        return None

    def _extract_variable_name(self, node: ASTNode) -> str | None:
        if node.type != cs.TS_PY_IDENTIFIER or node.text is None:
            return None
        return safe_decode_text(node) or None
