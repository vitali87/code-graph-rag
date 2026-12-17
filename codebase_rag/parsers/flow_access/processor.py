from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

if TYPE_CHECKING:
    from ...types_defs import FunctionLocation, FunctionSpanKey

from ... import constants as cs
from ...capture import CaptureSelection
from ...services import IngestorProtocol
from ..call_resolver import CallResolver
from ..dart.utils import (
    dart_arguments,
    dart_binding_name_and_rhs,
    dart_body_node,
    dart_call_name,
    dart_first_string_arg,
    dart_member_read_name,
    dart_named_arg,
    dart_string_literal,
)
from ..import_processor import ImportProcessor
from ..io_access import (
    DYNAMIC_TARGET,
    IO_HANDLE_CONSTRUCTORS,
    IO_MACRO_SINKS,
    IO_MEMBER_READS,
    IO_SINKS,
    IO_STREAM_SINKS,
    LANGUAGE_DESCRIPTORS,
    PY_SCOPE_BOUNDARIES,
    ArgHandleSink,
    HandleBinding,
    HandleConstructor,
    IODirection,
    IOSink,
    LanguageDescriptor,
    ResourceKind,
    binding_targets_values,
    call_name,
    definition_header_nodes,
    first_token_arg_string,
    head_is_genuine_module,
    is_inline_callback,
    is_require_alias,
    iter_token_tree_calls,
    lean_binding_targets,
    lean_definition_header_nodes,
    literal_target,
    match_normalised,
    mode_direction,
    normalise,
    positional_arg_node,
    python_locally_assigned_names,
    python_name_binding_sites,
    python_name_shadowed_at,
    python_stream_target,
    registry_match,
    rust_unwrap_result,
    scope_seed_nodes,
    string_literal,
    unwrap_argument,
)
from ..io_access.env_bindings import (
    EnvAliases,
    destructured_pattern,
    env_mapping_kind,
    object_pattern_reads,
)
from ..io_access.py_handles import (
    inherited_python_handles,
    python_binding_from_node,
    python_bound_target,
    python_handle_access,
)
from ..io_access.registry import (
    IO_ARG_HANDLE_SINKS,
    IO_IDENTITY_UNWRAP_CALLS,
    IO_IDENTITY_UNWRAP_NEW_TYPES,
    IO_LEAN_HANDLE_CONSTRUCTORS,
    IO_LEAN_HANDLE_METHODS,
    IO_NEW_HANDLE_CONSTRUCTORS,
    IO_NEW_HANDLE_WRAPPERS,
    IO_TYPE_HANDLE_CONSTRUCTORS,
    LIBC_STD_STREAMS,
)
from ..io_access.resource_names import resource_qn
from ..py.ast_analyzer import under_type_checking
from ..py.patterns import case_always_matches
from ..semantic_call_join import call_site_key
from ..utils import (
    c_positional_parameter_slots,
    cpp_declarator_name,
    cpp_positional_parameter_slots,
    csharp_positional_parameter_slots,
    dart_positional_parameter_slots,
    function_span_key,
    go_positional_parameter_slots,
    java_positional_parameter_slots,
    js_ts_positional_parameter_slots,
    lua_positional_parameter_slots,
    php_positional_parameter_slots,
    python_free_variable_names,
    python_parameter_names,
    rust_positional_parameter_slots,
    safe_decode_text,
    scala_positional_parameter_slots,
)
from .constants import (
    KEY_KIND,
    KEY_SCOPE,
    KEY_THROUGH,
    KEY_VIA,
    VIA_ARG_FORMAT,
    VIA_KW_FORMAT,
    VIA_RETURN,
    FlowKind,
)

_BUILTIN_QN_PREFIX = f"{cs.BUILTIN_PREFIX}{cs.SEPARATOR_DOT}"
# The Dart `=` assignment token node type (no dedicated constant); the flow walk
# splits a Dart binding on it (issue #1173).


# The `kind` half of an argument `via` tag (VIA_ARG_FORMAT / VIA_KW_FORMAT),
# used to map a call-site argument back to the callee's parameter (issue #1142).
_VIA_SEPARATOR = ":"
_VIA_ARG_KIND = VIA_ARG_FORMAT.split(_VIA_SEPARATOR, 1)[0]
_VIA_KW_KIND = VIA_KW_FORMAT.split(_VIA_SEPARATOR, 1)[0]

# A per-call-site pending key for the pass-through taint a call's RESULT carries
# (issue #1168). Folding an argument's taint into this token, rather than into
# the shared callee summary, keeps the composition specific to THIS call so a
# sibling call of the same helper with a clean argument is never contaminated.
# The NUL bytes keep it distinct from any real dotted qualified name.
_PASSTHROUGH_TOKEN_PREFIX = "\x00passthrough\x00"


def _passthrough_result_token(caller_qn: str, call_node: Node) -> str:
    return f"{_PASSTHROUGH_TOKEN_PREFIX}{caller_qn}\x00{call_node.start_byte}"


# Python parameter node types a positional argument can bind to, in order.
_PY_POSITIONAL_PARAM_TYPES = frozenset(
    {
        cs.TS_PY_IDENTIFIER,
        cs.TS_PY_TYPED_PARAMETER,
        cs.TS_PY_DEFAULT_PARAMETER,
        cs.TS_PY_TYPED_DEFAULT_PARAMETER,
    }
)


def _py_positional_param_name(node: Node) -> str | None:
    if node.type == cs.TS_PY_IDENTIFIER:
        return safe_decode_text(node)
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    if name_node is not None and name_node.type == cs.TS_PY_IDENTIFIER:
        return safe_decode_text(name_node)
    if node.type == cs.TS_PY_TYPED_PARAMETER:
        for child in node.children:
            if child.type == cs.TS_PY_IDENTIFIER:
                return safe_decode_text(child)
    return None


def _py_positional_param_names(func_node: Node) -> list[str | None]:
    # Parameter names a positional argument can bind to, in order, STOPPING at
    # the first `*args`/`**kwargs`/bare-`*` boundary: positional arguments past
    # that point are absorbed by the variadic or are keyword-only, so mapping
    # arg:<index> into the full (variadic-dropping) name list would bind to the
    # wrong parameter (issue #1142, Greptile review on PR #1167). A leading
    # self/cls is dropped so positions line up with call-site arguments.
    params_node = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params_node is None:
        return []
    names: list[str | None] = []
    for child in params_node.named_children:
        # A comment or the `/` positional-only marker sits between parameters
        # without consuming a position; skip them and keep collecting.
        if child.type in (cs.TS_COMMENT, cs.TS_PY_POSITIONAL_SEPARATOR):
            continue
        if child.type not in _PY_POSITIONAL_PARAM_TYPES:
            # `*`, `*args`, `**kwargs` (or anything unexpected): everything after
            # is variadic-absorbed or keyword-only, so positional mapping stops.
            break
        name = _py_positional_param_name(child)
        if name is None:
            break
        names.append(name)
    if names and names[0] in (cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS):
        names = names[1:]
    return names


def _lean_parameter_slots(
    func_node: Node, language: str
) -> tuple[list[str | None], int | None]:
    # Position-aligned parameter slots for a lean-walk function, used to seed
    # parameter-taint summaries (issue #1169). Returns one entry per formal
    # positional slot (None where the slot binds no simple name) plus the index
    # of a variadic/rest slot, so arg:<index> maps to the right parameter even
    # when some parameters are unnamed, destructured, or variadic -- the shift
    # a compacting extractor would cause is what produces false source-to-sink
    # edges. Lean languages have no keyword-call syntax, so this table is the
    # only mapping needed (mirrors the Python _py_positional_param_names role).
    if language == cs.SupportedLanguage.GO:
        return go_positional_parameter_slots(func_node)
    if language in cs.JS_TS_LANGUAGES:
        return js_ts_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.CPP:
        return cpp_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.JAVA:
        return java_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.CSHARP:
        return csharp_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.RUST:
        return rust_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.C:
        return c_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.PHP:
        return php_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.DART:
        return dart_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.LUA:
        return lua_positional_parameter_slots(func_node)
    if language == cs.SupportedLanguage.SCALA:
        return scala_positional_parameter_slots(func_node)
    return [], None


# A Rust block's final child is the function's value only when it is an
# expression: a statement or declaration yields `()` and returns nothing.
_RUST_NON_VALUE_TAIL = frozenset({cs.TS_EXPRESSION_STATEMENT, cs.TS_RS_LET_DECLARATION})


# A Scala block yields its final expression; a definition yields Unit.
_SCALA_NON_VALUE_TAIL = frozenset(
    {cs.TS_SCALA_VAL_DEFINITION, cs.TS_SCALA_VAR_DEFINITION}
)


def _scala_returns_unit(func_node: Node) -> bool:
    # The spellings of scala.Unit are enumerable, so match them exactly rather
    # than by trailing segment: a user-defined `example.Unit` is an ordinary
    # type whose returned value DOES matter, and suppressing it would drop a
    # real flow.
    return_type = func_node.child_by_field_name(cs.FIELD_RETURN_TYPE)
    if return_type is None or return_type.text is None:
        return False
    return return_type.text.decode(cs.ENCODING_UTF8).strip() in cs.SCALA_UNIT_TYPES


def _scala_body_value(func_node: Node) -> Node | None:
    # Scala has no return keyword in idiomatic code: a def's BODY is its value,
    # whether that is a bare expression (`def f(v: String) = v`), a call, or a
    # block whose final expression is the result (issue #1365).
    #
    # A def DECLARED `Unit` is the exception: its body's value is discarded, so
    # summarising it would invent a return the caller can never observe and a
    # sink consuming `f()` would report a flow that does not exist. Only an
    # explicit annotation is trusted here; an inferred type is unknown to the
    # walk and left alone.
    if _scala_returns_unit(func_node):
        return None
    body = func_node.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return None
    # Scala 3 significant indentation spells the same block `indented_block`.
    if body.type not in (cs.TS_SCALA_BLOCK, cs.TS_SCALA_INDENTED_BLOCK):
        return body
    children = [c for c in body.named_children if c.type != cs.TS_COMMENT]
    if not children:
        return None
    tail = children[-1]
    return None if tail.type in _SCALA_NON_VALUE_TAIL else tail


def _rust_tail_expression(func_node: Node) -> Node | None:
    # The value a Rust body yields with no `return` keyword and no trailing
    # semicolon -- the idiomatic form, which carries no return node at all and
    # so reaches none of the return branches in the walk (issue #1365).
    body = func_node.child_by_field_name(cs.FIELD_BODY)
    if body is None or body.type != cs.TS_RS_BLOCK:
        return None
    children = [c for c in body.named_children if c.type != cs.TS_COMMENT]
    if not children:
        return None
    tail = children[-1]
    return None if tail.type in _RUST_NON_VALUE_TAIL else tail


class PriorResourceFlow(NamedTuple):
    """A resource-to-resource flow as the graph held it, with its owner and
    the functions it was composed through (none for a direct one)."""

    scope: str
    src: str
    src_name: str
    src_kind: str
    dst: str
    dst_name: str
    dst_kind: str
    through: tuple[str, ...] = ()


@dataclass
class _ComposedFlow:
    """A resource flow derived through other functions' summaries, gathered
    so one edge carries every function it came through."""

    src: tuple[str, str, str]
    dst: tuple[str, str, str]
    scope: str
    through: set[str]


class Taint(NamedTuple):
    # What is tainting a variable: resolved resource origins plus the set of
    # callee QNs whose (possibly not-yet-processed) return value it carries. A
    # variable is present in the taint map iff it is tainted; a purely-pending
    # taint is only really tainted once finalize resolves a pending callee to a
    # tainted return -- how forward/cross-file return-taint is recovered (712).
    origins: frozenset[HandleBinding]
    pending: frozenset[str]
    # Names of the enclosing function's own parameters this value carries, so a
    # tainted argument passed at a call site connects to a sink reached inside
    # the callee body (forward parameter taint, issue #1142). Seeded only in the
    # Python walk today; empty everywhere else, leaving other walks unchanged.
    params: frozenset[str] = frozenset()


_EMPTY_TAINT = Taint(frozenset(), frozenset())


def _merge_taint(a: Taint, b: Taint) -> Taint:
    return Taint(a.origins | b.origins, a.pending | b.pending, a.params | b.params)


# Live taint state threaded through the walk: variable -> its Taint.
type _TaintMap = dict[str, Taint]
# The Python walk keeps the resource handles a name may hold in its taint map,
# under a key no identifier can spell, with the handles as the origins: every
# branch copy and MAY join the walk makes then carries them too, so a name
# bound to `/tmp/a` on one path and `/tmp/b` on another writes to either at a
# later `f.write(x)` (bot review on PR #2770).
_PY_HANDLE_KEY = "<handle>"


def _py_handle_key(name: str) -> str:
    return f"{_PY_HANDLE_KEY}{name}"


def _py_hide_handles(clause: Node, state: _TaintMap, hidden: _TaintMap) -> None:
    # Move the handle each loop variable of a comprehension's `for` clause
    # would read from an outer name out of `state`, into `hidden`.
    for name in _py_target_names(clause.child_by_field_name(cs.TS_FIELD_LEFT)):
        key = _py_handle_key(name)
        if (held := state.pop(key, None)) is not None:
            hidden.setdefault(key, held)


def _py_pattern_names(target: Node) -> list[str]:
    # The names and `self.<attr>` targets an unpacking target binds
    # (`f, (g, *rest) = ...`); a subscript target binds no name.
    names: list[str] = []
    pending = [target]
    while pending:
        node = pending.pop()
        if node.type in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
            if node.text is not None:
                names.append(node.text.decode(cs.ENCODING_UTF8))
        elif node.type != cs.TS_PY_SUBSCRIPT:
            pending.extend(node.named_children)
    return names


# Live handle bindings threaded through the lean walk: variable -> the resource
# handles it may hold. Set-valued so a name bound to different handles on
# different branches writes to ALL of them at a later method call (issue #1204).
type _HandleMap = dict[str, frozenset[HandleBinding]]
# (function, parameter) -> every (callee, via) the parameter is handed to.
type _HandoffIndex = dict[tuple[str, str], list[tuple[str, str]]]
# An `if` walked a step at a time: each yield asks for one sub-walk (a node and
# the state it starts from) and is sent the state that walk ends in; it returns
# the state after the whole `if`.
type _IfSteps[S] = Generator[tuple[Node, S], S, S]
# The walks an `if` paused, innermost last: what each still had to walk, and
# the `if` that paused it.
type _PausedWalks[S] = list[tuple[list[Node], _IfSteps[S]]]


class _UndecidedCall(NamedTuple):
    """A call this run cannot finish deriving flows for: the unwalked
    functions it goes through, and the known end of what it may carry
    (None: any)."""

    through: frozenset[str]
    sources: frozenset[str] | None
    sinks: frozenset[str] | None

    def may_carry(self, flow: PriorResourceFlow) -> bool:
        """Whether `flow` may still run through this call: it was composed
        through one of the call's unwalked functions, and its ends match
        the ones the call knows."""
        return (
            bool(self.through & set(flow.through))
            and (self.sources is None or flow.src in self.sources)
            and (self.sinks is None or flow.dst in self.sinks)
        )


def _always_own_pass(_node: Node) -> bool:
    return True


class _LeanState(NamedTuple):
    # Path-sensitive state threaded through the lean (non-Python) walk: the taint
    # map plus the resource-handle map, copied at branch entry and MAY-unioned at
    # the join exactly as the taint map alone was (issue #1204). Bundling the two
    # keeps every `state = self._walk_x(...)` call site unchanged.
    taint: _TaintMap
    handles: _HandleMap

    def copy(self) -> _LeanState:
        # frozensets are immutable, so a shallow copy of each dict is a full copy.
        return _LeanState(dict(self.taint), dict(self.handles))


# Return wrappers whose taint lives in their elements: `return (x)`,
# `return a, b`, `return [x]`. Unwrapped so a tainted identifier/call inside
# them is still seen as a returned tainted value.
_RETURN_UNWRAP = (
    cs.TS_PY_PARENTHESIZED_EXPRESSION,
    cs.TS_PY_EXPRESSION_LIST,
    cs.TS_PY_TUPLE,
    cs.TS_PY_LIST,
)


def _return_value_nodes(return_node: Node) -> list[Node]:
    # Left-to-right leaf value nodes of a return statement, unwrapping the
    # parenthesis/tuple/list wrappers above.
    out: list[Node] = []
    queue = list(return_node.named_children)
    while queue:
        child = queue.pop(0)
        if child.type in _RETURN_UNWRAP:
            queue[:0] = list(child.named_children)
        else:
            out.append(child)
    return out


def _py_unpacked_names(target: Node) -> list[str]:
    # Every name a tuple/list target binds, through nesting and `*rest`.
    if target.type == cs.TS_PY_IDENTIFIER and target.text is not None:
        return [target.text.decode(cs.ENCODING_UTF8)]
    if (
        target.type in cs.PY_UNPACKING_TARGET_TYPES
        or target.type == cs.TS_PY_LIST_SPLAT_PATTERN
    ):
        return [name for c in target.named_children for name in _py_unpacked_names(c)]
    return []


def _py_unpacking_pairs(
    target: Node, value: Node
) -> list[tuple[Node, list[Node]]] | None:
    # Each sub-target of a tuple/list target with the value elements it
    # receives: one element, or a starred target's leftovers. None when the
    # value is not a literal sequence whose elements can be counted (a name,
    # a call, a `*xs` element), or the counts cannot match.
    if value.type not in cs.PY_UNPACKING_VALUE_TYPES:
        return None
    elements = [c for c in value.named_children if c.type != cs.TS_COMMENT]
    if any(e.type == cs.TS_PY_LIST_SPLAT for e in elements):
        return None
    targets = [c for c in target.named_children if c.type != cs.TS_COMMENT]
    stars = [i for i, t in enumerate(targets) if t.type == cs.TS_PY_LIST_SPLAT_PATTERN]
    if not stars:
        if len(targets) != len(elements):
            return None
        return [(t, [e]) for t, e in zip(targets, elements, strict=True)]
    star = stars[0]
    after = len(targets) - star - 1
    if len(stars) > 1 or len(elements) < star + after:
        return None
    rest_end = len(elements) - after
    return (
        [(t, [e]) for t, e in zip(targets[:star], elements[:star], strict=True)]
        + [(targets[star], elements[star:rest_end])]
        + [
            (t, [e])
            for t, e in zip(targets[star + 1 :], elements[rest_end:], strict=True)
        ]
    )


def _py_target_bindings(
    target: Node, value: Node, taints: dict[int, Taint | None]
) -> list[tuple[str, Taint | None]]:
    # The names an assignment target binds, each with the taint of the part
    # of `value` it receives (issue #2754), from the taints recorded as the
    # value was evaluated. A tuple or list target pairs with a literal
    # sequence value by position, and a starred target takes the union of
    # the elements left over; any other value (`a, b = pair`) MAY put its
    # taint in any target, so each gets all of it. An attribute or subscript
    # target binds no name.
    if target.type == cs.TS_PY_IDENTIFIER and target.text is not None:
        return [(target.text.decode(cs.ENCODING_UTF8), taints.get(value.id))]
    if target.type not in cs.PY_UNPACKING_TARGET_TYPES:
        return []
    pairs = _py_unpacking_pairs(target, value)
    if pairs is None:
        taint = taints.get(value.id)
        return [(name, taint) for name in _py_unpacked_names(target)]
    bindings: list[tuple[str, Taint | None]] = []
    for sub_target, sub_values in pairs:
        if sub_target.type == cs.TS_PY_LIST_SPLAT_PATTERN:
            taint = None
            for element in sub_values:
                taint = _merge_optional_taints(taint, taints.get(element.id))
            bindings += [(name, taint) for name in _py_unpacked_names(sub_target)]
        else:
            bindings += _py_target_bindings(sub_target, sub_values[0], taints)
    return bindings


class _PyAssignmentChain(NamedTuple):
    # `a = b = value` nests each further assignment as the value of the one
    # before; `value` is None for `x: int`, which binds nothing.
    targets: list[Node]
    annotations: list[Node]
    value: Node | None


def _py_assignment_chain(node: Node) -> _PyAssignmentChain:
    targets: list[Node] = []
    annotations: list[Node] = []
    value: Node | None = node
    while value is not None and value.type == cs.TS_PY_ASSIGNMENT:
        if (left := value.child_by_field_name(cs.TS_FIELD_LEFT)) is not None:
            targets.append(left)
        if (annotation := value.child_by_field_name(cs.FIELD_TYPE)) is not None:
            annotations.append(annotation)
        value = value.child_by_field_name(cs.TS_FIELD_RIGHT)
    return _PyAssignmentChain(targets, annotations, value)


def _py_chain_assignments(node: Node) -> list[Node]:
    # `a = b = value`: the outer assignment and each one nested as a value.
    assignments: list[Node] = []
    current: Node | None = node
    while current is not None and current.type == cs.TS_PY_ASSIGNMENT:
        assignments.append(current)
        current = current.child_by_field_name(cs.TS_FIELD_RIGHT)
    return assignments


def _py_bind_names(state: _TaintMap, bindings: list[tuple[str, Taint | None]]) -> None:
    for name, taint in bindings:
        if taint is not None:
            state[name] = taint
        else:
            state.pop(name, None)


def _py_walrus_may_not_run(node: Node) -> bool:
    # A walrus in the right operand of `and`/`or`, an arm of `x if c else
    # y`, a comprehension, a chained comparison past its first link or an
    # assert runs only on some paths of its statement.
    child, parent = node, node.parent
    while parent is not None and parent.type not in _PY_WALRUS_SCOPE_STOPS:
        if _py_may_skip_operand(parent, child):
            return True
        child, parent = parent, parent.parent
    return False


def _py_may_skip_operand(parent: Node, child: Node) -> bool:
    if parent.type in _PY_COMPREHENSIONS or parent.type == cs.TS_PY_ASSERT_STATEMENT:
        # An assert's message runs only when its test fails, and `python -O`
        # drops the whole statement.
        return True
    if parent.type == cs.TS_PY_BOOLEAN_OPERATOR:
        right = parent.child_by_field_name(cs.TS_FIELD_RIGHT)
        return right is not None and right.id == child.id
    if parent.type == cs.TS_PY_CONDITIONAL_EXPRESSION:
        # Named children are [consequence, condition, alternative].
        values = parent.named_children
        return len(values) > 1 and values[1].id != child.id
    if parent.type == cs.TS_PY_COMPARISON_OPERATOR:
        # `a < b < (t := c)` stops at the first false link, so only the
        # first two operands always run.
        links = parent.children_by_field_name(cs.TS_FIELD_OPERATORS)
        return sum(op.start_byte < child.start_byte for op in links) > 1
    return False


def _py_annotation_runs(annotation: Node, deferred: bool) -> bool:
    # Whether an annotation (a `type` node) may run where it stands (bot
    # review on PR #2764). None does in a module that defers annotations
    # (PEP 563) or under `if TYPE_CHECKING:`, a `type X = ...` alias is
    # evaluated lazily (PEP 695), and a variable's annotation in a function
    # body never runs (PEP 526). Any other one runs on the spot before
    # Python 3.14 and when the annotations are first read from 3.14 on, so
    # it may.
    parent = annotation.parent
    if (
        deferred
        or parent is None
        or parent.type == cs.TS_PY_TYPE_ALIAS_STATEMENT
        or under_type_checking(annotation)
    ):
        return False
    if parent.type != cs.TS_PY_ASSIGNMENT:
        return True
    scope = parent.parent
    while scope is not None:
        if scope.type == cs.TS_PY_FUNCTION_DEFINITION:
            return False
        if scope.type in (cs.TS_PY_CLASS_DEFINITION, cs.TS_PY_MODULE):
            return True
        scope = scope.parent
    return True


def _py_defers_annotations(node: Node) -> bool:
    # Whether `node`'s module opens with `from __future__ import
    # annotations`; Python accepts a future import only before every other
    # statement but the docstring.
    root = node
    while root.parent is not None:
        root = root.parent
    for statement in root.named_children:
        if statement.type == cs.TS_COMMENT or _py_is_docstring(statement):
            continue
        if statement.type != cs.TS_PY_FUTURE_IMPORT_STATEMENT:
            return False
        if cs.PY_FUTURE_ANNOTATIONS in _py_future_features(statement):
            return True
    return False


def _py_is_docstring(statement: Node) -> bool:
    return statement.type == cs.TS_PY_EXPRESSION_STATEMENT and [
        c.type for c in statement.named_children
    ] == [cs.TS_PY_STRING]


def _py_future_features(statement: Node) -> list[str]:
    # The features a `from __future__ import ...` names, `as` aliases
    # included.
    features: list[str] = []
    for feature in statement.children_by_field_name(cs.TS_FIELD_NAME):
        name = (
            feature.child_by_field_name(cs.TS_FIELD_NAME)
            if feature.type == cs.TS_PY_ALIASED_IMPORT
            else feature
        )
        if name is not None and name.text is not None:
            features.append(name.text.decode(cs.ENCODING_UTF8))
    return features


def _py_in_lambda_body(node: Node) -> bool:
    # A lambda's body runs, with names of its own, only when the lambda is
    # called; its defaults run where it is defined.
    child, parent = node, node.parent
    while parent is not None and parent.type not in _PY_WALRUS_SCOPE_STOPS:
        if parent.type == cs.TS_PY_LAMBDA:
            body = parent.child_by_field_name(cs.FIELD_BODY)
            if body is not None and body.id == child.id:
                return True
        child, parent = parent, parent.parent
    return False


# Python values built out of every element they hold (issue #2588): string
# pieces, container elements and dict keys and values, splats, the awaited
# value. The result carries the union of their taints.
_PY_ELEMENTWISE_TRANSFORMS = frozenset(
    {
        cs.TS_PY_CONCATENATED_STRING,
        cs.TS_PY_LIST,
        cs.TS_PY_TUPLE,
        cs.TS_PY_SET,
        cs.TS_PY_EXPRESSION_LIST,
        cs.TS_PY_DICTIONARY,
        cs.TS_PY_PAIR,
        cs.TS_PY_LIST_SPLAT,
        cs.TS_PY_DICTIONARY_SPLAT,
        cs.TS_PY_AWAIT,
    }
)
# Python values built from named fields only: the operands, or the value an
# attribute or subscript reads out of. The attribute name and the subscript
# index select from that value rather than become it. `a or b` yields one
# of its operands, so it carries both.
_PY_FIELD_TRANSFORMS: dict[str, tuple[str, ...]] = {
    cs.TS_PY_BOOLEAN_OPERATOR: (cs.TS_FIELD_LEFT, cs.TS_FIELD_RIGHT),
    cs.TS_PY_BINARY_OPERATOR: (cs.TS_FIELD_LEFT, cs.TS_FIELD_RIGHT),
    cs.TS_PY_UNARY_OPERATOR: (cs.TS_FIELD_ARGUMENT,),
    cs.TS_PY_ATTRIBUTE: (cs.FIELD_OBJECT,),
    cs.TS_PY_SUBSCRIPT: (cs.FIELD_VALUE,),
}
_PY_COMPREHENSIONS = frozenset(
    {
        cs.TS_PY_LIST_COMPREHENSION,
        cs.TS_PY_SET_COMPREHENSION,
        cs.TS_PY_DICTIONARY_COMPREHENSION,
        cs.TS_PY_GENERATOR_EXPRESSION,
    }
)
# Where the expression a walrus sits in ends: a statement, or a body.
_PY_WALRUS_SCOPE_STOPS = frozenset(
    {
        cs.TS_PY_EXPRESSION_STATEMENT,
        cs.TS_PY_IF_STATEMENT,
        cs.TS_PY_ELIF_CLAUSE,
        cs.TS_PY_WHILE_STATEMENT,
        cs.TS_PY_FOR_STATEMENT,
        cs.TS_PY_RETURN_STATEMENT,
        cs.TS_PY_BLOCK,
        cs.TS_PY_MODULE,
    }
)
# What uses its operands' values only after every operand ran.
_PY_USES_AFTER_OPERANDS = frozenset(
    {cs.TS_PY_CALL, cs.TS_PY_RETURN_STATEMENT, cs.TS_PY_AUGMENTED_ASSIGNMENT}
)
# A string and a format spec hold replacement fields (`{t:{w}}`); each
# field's value and its own format spec reach the text.
_PY_FORMATTED_TEXT = frozenset({cs.TS_PY_STRING, cs.TS_PY_FORMAT_SPECIFIER})
_PY_REPLACEMENT_FIELDS = frozenset({cs.TS_PY_INTERPOLATION, cs.TS_PY_FORMAT_EXPRESSION})
_PY_REPLACEMENT_FIELD_PARTS = (
    cs.TS_PY_FIELD_EXPRESSION,
    cs.TS_PY_FIELD_FORMAT_SPECIFIER,
)
# Registry-shaped, so a taint-clearing call matches through the same import
# normalisation as the source/sink registry: `from hashlib import sha256`
# still clears, while a `len` imported from project code does not.
_PY_TAINT_CLEARING_CALLS = dict.fromkeys(cs.PY_TAINT_CLEARING_CALLS, True)


def _py_value_operands(node: Node) -> list[Node] | None:
    # The sub-expressions whose taint a Python value carries, or None for a
    # leaf the caller evaluates itself (a name, a call, a comprehension). A
    # value-selection form MAY yield either operand, but its condition never
    # becomes the value; a comparison or `not` yields a bool, never an
    # operand, so neither is listed.
    node_type = node.type
    if node_type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        inner = next(iter(node.named_children), None)
        return [inner] if inner is not None else []
    if node_type == cs.TS_PY_NAMED_EXPRESSION:
        # `print(t := secret())`: a walrus evaluates to the value it binds.
        value = node.child_by_field_name(cs.FIELD_VALUE)
        return [value] if value is not None else []
    if node_type == cs.TS_PY_CONDITIONAL_EXPRESSION:
        # Named children are [consequence, condition, alternative].
        values = node.named_children
        return [values[0], values[2]] if len(values) == 3 else []
    if node_type in _PY_FORMATTED_TEXT:
        # An f-string's interpolated values reach its text, and so does a
        # dynamic format spec: `f"{'':{fill}>8}"` pads with `fill` itself, as
        # `"{:{}>8}".format("", fill)` does through its arguments. A spec's
        # own `{...}` may nest one more spec, expanded the same way.
        return [
            operand
            for child in node.named_children
            if child.type in _PY_REPLACEMENT_FIELDS
            for field in _PY_REPLACEMENT_FIELD_PARTS
            if (operand := child.child_by_field_name(field)) is not None
        ]
    if node_type in _PY_ELEMENTWISE_TRANSFORMS:
        return [c for c in node.named_children if c.type != cs.TS_COMMENT]
    fields = _PY_FIELD_TRANSFORMS.get(node_type)
    if fields is None:
        return None
    return [
        child
        for field in fields
        if (child := node.child_by_field_name(field)) is not None
    ]


def _py_target_names(target: Node | None) -> list[str]:
    # The names a comprehension's `for` target binds: the identifier itself,
    # or each identifier of a destructuring target (`for k, *rest in rows`).
    return _py_unpacked_names(target) if target is not None else []


def _py_call_arguments(call_node: Node) -> list[Node]:
    # A Python call's arguments in order, comments left out. `f(x for x in
    # xs)` has no argument list: the bare generator is its only argument.
    args = call_node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    if args is None:
        return []
    if args.type != cs.TS_ARGUMENT_LIST:
        return [args]
    return [c for c in args.named_children if c.type != cs.TS_COMMENT]


def _py_argument_values(call_node: Node) -> list[Node]:
    # The value each argument passes: a keyword argument's value, any other
    # argument as written.
    values: list[Node] = []
    for child in _py_call_arguments(call_node):
        if child.type != cs.TS_PY_KEYWORD_ARGUMENT:
            values.append(child)
        elif (value := child.child_by_field_name(cs.FIELD_VALUE)) is not None:
            values.append(value)
    return values


def _py_method_name(func: Node) -> str | None:
    # The method an attribute callee names: `t.strip` -> `strip`.
    method = func.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
    return safe_decode_text(method) if method is not None else None


_PY_STRING_LITERALS = frozenset({cs.TS_PY_STRING, cs.TS_PY_CONCATENATED_STRING})
_PY_SCOPE_TYPES = frozenset(
    {cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION, cs.TS_PY_MODULE}
)
# Expressions that bind names of their own (lambda parameters, comprehension
# targets) that the scope's binding scan does not see.
_PY_INNER_BINDERS = frozenset({*_PY_COMPREHENSIONS, cs.TS_PY_LAMBDA})
_PY_IMPORTS = frozenset({cs.TS_PY_IMPORT_STATEMENT, cs.TS_PY_IMPORT_FROM_STATEMENT})


def _py_binding_scope(node: Node) -> Node | None:
    # The scope whose bindings decide what a name holds, or None when a lambda
    # or comprehension in between may rebind it.
    scope = node.parent
    while scope is not None and scope.type not in _PY_SCOPE_TYPES:
        if scope.type in _PY_INNER_BINDERS:
            return None
        scope = scope.parent
    return scope


class _FlowCtx(NamedTuple):
    # Per-caller constants threaded through the source-ordered walk.
    caller_spec: tuple[str, str, str]
    caller_qn: str
    module_qn: str
    class_context: str | None
    language: cs.SupportedLanguage
    import_map: dict[str, str]
    read_sinks: dict[str, IOSink]
    write_sinks: dict[str, IOSink]
    # Write sinks reached NOT by a plain call: Rust `println!` (macro) and C++
    # `std::cout << x` (stream insertion). Empty for languages without them.
    macro_sinks: dict[str, IOSink]
    stream_sinks: dict[str, IOSink]
    # The caller's local receiver types (same map the CALLS pipeline used):
    # callee resolution for taint edges must honor typed receivers, or an
    # external-typed `cl.Get` unique-binds back to the enclosing method and
    # fabricates a FLOWS_TO self edge (viper's Get -> Get).
    local_var_types: dict[str, str] | None
    # Whether the caller's Python module opens with `from __future__ import
    # annotations`, so no annotation in it runs.
    py_annotations_deferred: bool = False
    # The caller's positional parameter slots and variadic slot when the Rust
    # engine read them (engine_io_view.py); None reads them from the tree.
    parameter_slots: tuple[list[str | None], int | None] | None = None


# Languages whose local declarations hoist to the whole function scope (JS/TS
# const/let are in the temporal dead zone before their line, so using the name
# earlier is a ReferenceError; treating it as shadowed function-wide is safe).
# Go has no hoisting: a `:=`/`var` shadow only applies from its point forward, so
# its names are added to the live shadow set during the source-order walk instead.
_HOISTED_DECL_LANGS = frozenset(
    {cs.SupportedLanguage.JS, cs.SupportedLanguage.TS, cs.SupportedLanguage.TSX}
)

# Branch-and-merge node types for the non-hoisted flat walk (issue #714
# follow-up): each grammar spells its conditionals/loops/try with these type
# names, and the sets are unions across Go/Java/Rust/C++ (a type absent from
# one grammar simply never appears in its trees).
_FLAT_IF_TYPES = frozenset({cs.TS_JS_IF_STATEMENT, cs.TS_RS_IF_EXPRESSION})
# What an `else if` sits in with nothing beside it; each walks as a plain
# node, with no leaf effect of its own.
_ELSE_WRAPPERS = frozenset(
    {cs.TS_JS_ELSE_CLAUSE, cs.TS_LUA_ELSE_STATEMENT, cs.TS_LUA_BLOCK}
)
_FLAT_LOOP_TYPES = frozenset(
    {
        cs.TS_JS_FOR_STATEMENT,
        cs.TS_JS_WHILE_STATEMENT,
        cs.TS_ENHANCED_FOR_STATEMENT,
        cs.TS_CPP_FOR_RANGE_LOOP,
        cs.TS_RS_FOR_EXPRESSION,
        cs.TS_RS_WHILE_EXPRESSION,
        cs.TS_PHP_FOREACH_STATEMENT,
    }
)
# Loops whose body ALWAYS runs at least once (do-while, Rust `loop`): no
# zero-iteration skip path in the exit merge.
_FLAT_MANDATORY_LOOP_TYPES = frozenset({cs.TS_DO_STATEMENT, cs.TS_RS_LOOP_EXPRESSION})


def _is_lua_do_block(node_type: str, language: cs.SupportedLanguage) -> bool:
    # Lua names a plain lexical `do ... end` block `do_statement`, not a
    # do-while loop, so walking it as a loop doubles work per nesting level
    # and fabricates loop-carried flows (issue #3832).
    return node_type == cs.TS_DO_STATEMENT and language == cs.SupportedLanguage.LUA


_FLAT_TRY_TYPES = frozenset(
    {cs.TS_JS_TRY_STATEMENT, cs.TS_TRY_WITH_RESOURCES_STATEMENT}
)
# Switch-family statements routed to the shared branch-and-merge walker.
# C++'s "switch_statement" string is shared with JS, but the flat walk only
# ever sees C++ trees (JS routes through its own walk).
_FLAT_SWITCH_TYPES = frozenset(
    {
        cs.TS_GO_EXPRESSION_SWITCH_STATEMENT,
        cs.TS_GO_TYPE_SWITCH_STATEMENT,
        cs.TS_GO_SELECT_STATEMENT,
        cs.TS_JAVA_SWITCH_EXPRESSION,
        cs.TS_CPP_SWITCH_STATEMENT,
    }
)
# Every case-arm node type across the grammars; arms NOT in the
# fallthrough subset are exclusive (entered only from the switch header).
_SWITCH_ARM_TYPES = frozenset(
    {
        cs.TS_GO_EXPRESSION_CASE,
        cs.TS_GO_TYPE_CASE,
        cs.TS_GO_COMMUNICATION_CASE,
        cs.TS_GO_DEFAULT_CASE,
        cs.TS_JAVA_SWITCH_RULE,
        cs.TS_JAVA_SWITCH_BLOCK_STATEMENT_GROUP,
        cs.TS_CPP_CASE_STATEMENT,
        cs.TS_JS_SWITCH_CASE,
        cs.TS_JS_SWITCH_DEFAULT,
        cs.TS_PHP_DEFAULT_STATEMENT,
        cs.TS_DART_SWITCH_STATEMENT_CASE,
        cs.TS_DART_SWITCH_STATEMENT_DEFAULT,
    }
)
# Arms a previous case can fall INTO (no break modeling: the entry unions
# the previous arm's exit). Go cases and Java arrow rules never fall
# through, so they enter only from the header state. PHP `case`/`default`
# and Dart `switch_statement_case`/`_default` fall through C-style.
_FALLTHROUGH_ARM_TYPES = frozenset(
    {
        cs.TS_JAVA_SWITCH_BLOCK_STATEMENT_GROUP,
        cs.TS_CPP_CASE_STATEMENT,
        cs.TS_JS_SWITCH_CASE,
        cs.TS_JS_SWITCH_DEFAULT,
        cs.TS_PHP_DEFAULT_STATEMENT,
        cs.TS_DART_SWITCH_STATEMENT_CASE,
        cs.TS_DART_SWITCH_STATEMENT_DEFAULT,
    }
)

# Arm node types spelled `default` explicitly (Go default_case, JS
# switch_default, PHP default_statement, Dart switch_statement_default); the
# other grammars mark default structurally.
_EXPLICIT_DEFAULT_ARM_TYPES = frozenset(
    {
        cs.TS_GO_DEFAULT_CASE,
        cs.TS_JS_SWITCH_DEFAULT,
        cs.TS_PHP_DEFAULT_STATEMENT,
        cs.TS_DART_SWITCH_STATEMENT_DEFAULT,
    }
)


_JAVA_SWITCH_ARM_TYPES = frozenset(
    {cs.TS_JAVA_SWITCH_RULE, cs.TS_JAVA_SWITCH_BLOCK_STATEMENT_GROUP}
)


def _last_arm_statement(arm: Node) -> Node | None:
    # The arm's last top-level statement; Go nests arm statements inside a
    # statement_list, the C-family grammars keep them flat.
    last = arm.named_children[-1] if arm.named_children else None
    if last is not None and last.type == cs.TS_GO_STATEMENT_LIST:
        return last.named_children[-1] if last.named_children else None
    return last


def _arm_falls_into_next(arm: Node) -> bool:
    # Whether control can leave this arm by entering the NEXT one: a
    # C-family arm falls through unless its last statement is a plain
    # break (the break snapshot already carried that path out); a Go arm
    # falls only via the explicit trailing `fallthrough` keyword.
    last = _last_arm_statement(arm)
    if arm.type in _FALLTHROUGH_ARM_TYPES:
        return last is None or last.type != cs.TS_BREAK_STATEMENT
    return last is not None and last.type == cs.TS_GO_FALLTHROUGH_STATEMENT


def _py_clause_block(clause: Node) -> Node | None:
    # The `block` body of an except/finally clause.
    return next((c for c in clause.children if c.type == cs.TS_PY_BLOCK), None)


def _is_plain_identifier(name: str) -> bool:
    return bool(name) and (
        (name[0].isalpha() or name[0] == "_")
        and all(c.isalnum() or c == "_" for c in name)
    )


def _taint_transparent_receiver(call: Node, d: LanguageDescriptor) -> Node | None:
    # A method chain: the receiver passes through ONLY a taint-transparent
    # method -- Rust Result unwrapping (`std::env::var("X").unwrap()`) or a
    # value-preserving conversion (`s.as_bytes()`). A terminal method that
    # returns an unrelated value (`s.as_bytes().len()`, `.count()`) must not
    # propagate the receiver's taint (issue #1204). Languages with no such
    # methods (empty set) never recurse a chain here.
    if not d.taint_transparent_methods:
        return None
    func = call.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if func is None or func.type != d.member_expression_type:
        return None
    method = func.child_by_field_name(d.property_field)
    receiver = func.child_by_field_name(d.object_field)
    if (
        receiver is None
        or method is None
        or method.text is None
        or method.text.decode(cs.ENCODING_UTF8) not in d.taint_transparent_methods
    ):
        return None
    return receiver


def _dart_formal_parameter_name(node: Node) -> str | None:
    # A typed parameter's NAME is its last identifier (`String data`).
    idents = [
        c for c in node.named_children if c.type == cs.TS_DART_IDENTIFIER and c.text
    ]
    if not idents or idents[-1].text is None:
        return None
    return idents[-1].text.decode(cs.ENCODING_UTF8)


def _merge_optional_taints(left: Taint | None, right: Taint | None) -> Taint | None:
    if left is None:
        return right
    if right is None:
        return left
    return _merge_taint(left, right)


def _keyword_argument(node: Node) -> tuple[str, Node] | None:
    # A Python `name=value` argument as (name, value), or None when either
    # half is missing.
    key = node.child_by_field_name(cs.TS_FIELD_NAME)
    value = node.child_by_field_name(cs.FIELD_VALUE)
    if key is None or key.text is None or value is None:
        return None
    return key.text.decode(cs.ENCODING_UTF8), value


def _arg_handle_targets(
    handle_text: str | None, handles: _HandleMap
) -> list[tuple[ResourceKind, str]]:
    bindings = handles.get(handle_text) if handle_text is not None else None
    if bindings:
        return [(b.kind, b.identity) for b in bindings]
    if handle_text in LIBC_STD_STREAMS:
        return [(LIBC_STD_STREAMS[handle_text], DYNAMIC_TARGET)]
    return [(ResourceKind.FILE, DYNAMIC_TARGET)]


def _is_short_circuit(node: Node) -> bool:
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    return (
        operator is not None
        and operator.text is not None
        and operator.text.decode(cs.ENCODING_UTF8) in cs.JS_SHORT_CIRCUIT_OPERATORS
    )


def _else_if(alternative: Node) -> Node | None:
    # The `if` an else branch is and nothing more (`else if`): the
    # alternative itself (Go, Java, C#, Scala), the one statement of its
    # `else` clause (C, C++, Rust, JS, TS, PHP), or of the block of Lua's
    # `else`. None for any other else.
    node = alternative
    while node.type in _ELSE_WRAPPERS and node.named_child_count == 1:
        node = node.named_children[0]
    return node if node.type in _FLAT_IF_TYPES else None


def _resume_if[S](paused: _PausedWalks[S], sent: S | None) -> tuple[list[Node], S]:
    # Run the innermost paused `if` on, sent the state its last sub-walk ended
    # in (None to start it). Returns what the walk takes off its stack next:
    # the `if`'s next sub-walk, or once it is done the rest of the walk it
    # paused, with the state each starts from.
    pending, steps = paused[-1]
    try:
        node, state = next(steps) if sent is None else steps.send(sent)
    except StopIteration as done:
        paused.pop()
        return pending, done.value
    return [node], state


def _switch_arm_is_default(arm: Node) -> bool:
    # C++ default is a case_statement without a `value` field; a Java
    # default arm's switch_label has no named children (a case label
    # carries its pattern/expression there).
    if arm.type in _EXPLICIT_DEFAULT_ARM_TYPES:
        return True
    if arm.type == cs.TS_CPP_CASE_STATEMENT:
        return arm.child_by_field_name(cs.FIELD_VALUE) is None
    if arm.type in _JAVA_SWITCH_ARM_TYPES:
        # A group can stack labels (`case 1: default:`), so ANY empty
        # label marks the arm as the default target.
        return any(
            child.type == cs.TS_JAVA_SWITCH_LABEL and child.named_child_count == 0
            for child in arm.named_children
        )
    return False


class _JsCtx(NamedTuple):
    # Per-caller constants for the lean non-Python flow walk (issue #714).
    flow: _FlowCtx
    descriptor: LanguageDescriptor
    member_reads: tuple[tuple[str, ResourceKind], ...]
    # Names that shadow a same-named builtin source/sink (a local `const fetch`, a
    # parameter, a Go `os := ...`). MUTABLE: seeded with parameters (+ hoisted
    # declarations for JS/TS) and grown with each Go binding as the walk reaches
    # it, so a later Go shadow never suppresses an earlier valid source read.
    local_names: set[str]
    # Handle-based writes (issue #1204): a local bound to a resource handle
    # (`f := os.Create("out")`) so a tainted write through it (`f.Write(secret)`)
    # emits a flow edge to the handle's resource. The live bindings ride the
    # path-sensitive _LeanState (branch-merged like taint); these are the constant
    # per-language registry views. Empty tables (no handle support) => inert.
    handle_ctors: dict[str, HandleConstructor]
    handle_methods: dict[ResourceKind, dict[str, IODirection]]
    # `new`-shaped handle constructors (Java `new FileWriter("x")`, C#
    # `new StreamWriter("x")`) plus the wrapper types that delegate their resource
    # to arg0 (`new BufferedWriter(new FileWriter(..))`) and the identity-carrier
    # types/calls reached at a target position (`new PrintWriter(new File("x"))`,
    # `Files.newBufferedWriter(Path.of("cfg"))`). Empty for languages whose handles
    # are only call-shaped (issue #1204).
    new_handle_ctors: dict[str, HandleConstructor]
    new_wrappers: frozenset[str]
    identity_calls: frozenset[str]
    identity_new_types: dict[str, ResourceKind]
    # Arg-shaped handle sinks (C/C++ libc `fwrite(data, 1, n, f)`,
    # `fprintf(f, fmt, x)`): the handle rides an ARGUMENT, not a receiver, so a
    # tainted non-handle arg flows to the handle's resource (issue #1204). Empty for
    # languages without the libc FILE* API.
    arg_handle_sinks: dict[str, ArgHandleSink]
    # Type-declaration handle constructors (C++ `std::ofstream out("x")`): a
    # declaration whose written type is one of these binds a FILE handle on its
    # declarator, so a later `out << x` / `out.write(..)` routes to that file
    # (issue #1220). Empty for languages without type-declaration stream handles.
    type_ctors: dict[str, ResourceKind]
    # Resolves a name standing for an env mapping (`const env = process.env`),
    # so `env.KEY` is a source like `process.env.KEY` (issue #2753).
    env_aliases: EnvAliases | None


@dataclass
class _PendingCapture:
    """A nested def whose captured-cell composition is deferred until the walk
    learns HOW the closure is used (issue #1211)."""

    nested_qn: str
    def_node: Node
    caller_qn: str
    free_vars: tuple[str, ...]
    snapshot: dict[str, Taint]
    called: bool = False
    escaped: bool = False


def _propagate_summaries(
    base: dict[str, frozenset[HandleBinding]], pend: dict[str, set[str]]
) -> tuple[dict[str, frozenset[HandleBinding]], dict[str, bool]]:
    """Worklist fixpoint: fold each pending callee's origins and taint in.

    Origins and taintedness only grow, so this converges through recursion;
    only a changed callee's callers are re-queued, keeping it O(V + E).
    """
    resolved = dict(base)
    is_tainted = {qn: bool(origins) for qn, origins in base.items()}
    callers_of: dict[str, set[str]] = defaultdict(set)
    for qn, callees in pend.items():
        for callee_qn in callees:
            callers_of[callee_qn].add(qn)
    worklist = deque(qn for qn in base if pend[qn])
    queued = set(worklist)
    while worklist:
        qn = worklist.popleft()
        queued.discard(qn)
        new_origins = base[qn].union(
            *(resolved.get(callee_qn, frozenset()) for callee_qn in pend[qn])
        )
        new_tainted = bool(base[qn]) or any(
            is_tainted.get(callee_qn, False) for callee_qn in pend[qn]
        )
        if new_origins == resolved[qn] and new_tainted == is_tainted[qn]:
            continue
        resolved[qn] = new_origins
        is_tainted[qn] = new_tainted
        fresh = callers_of[qn] - queued
        worklist.extend(fresh)
        queued |= fresh
    return resolved, is_tainted


class FlowProcessor:
    """Detects intra-procedural value flow in a function body and emits FLOWS_TO
    edges: resource->resource (a read source reaches a write sink), caller->callee
    (a tainted value is passed as an argument), and callee->caller (a callee whose
    return value is tainted)."""

    def __init__(
        self,
        ingestor: IngestorProtocol,
        import_processor: ImportProcessor,
        resolver: CallResolver,
        selection: CaptureSelection,
        function_locations: dict[FunctionSpanKey, FunctionLocation] | None = None,
        project_name: str | None = None,
    ) -> None:
        self.ingestor = ingestor
        self._import_processor = import_processor
        # Scopes a same-origin URL's resource exactly as the I/O pass does, so
        # a flow reaches the node the request reads or writes.
        self._project_name = project_name
        self._resolver = resolver
        self._selection = selection
        # Span-key -> registered FunctionLocation, so a nested def's capture record
        # uses the SAME (suffix-aware) qn the definition pass assigned, matching the
        # qn its own walk is keyed under; without it a duplicate-named nested def
        # would record under a reconstructed unsuffixed qn that never composes.
        # Held as given: an empty map is still filled after this processor is
        # built (issue #3818).
        self._function_locations = (
            function_locations if function_locations is not None else {}
        )
        self._enabled = selection.rel_enabled(cs.RelationshipType.FLOWS_TO)
        # Per-function return-taint SUMMARY collected during the walk: caller QN
        # -> the Taint it returns (resolved origins + pending callee QNs whose
        # return it forwards). Resolved to a fixpoint in finalize(), so a callee
        # defined/processed AFTER its caller (forward or cross-file) is still
        # accounted for (issue #712). Only plain data crosses the walk boundary,
        # never a tree-sitter Node (the AST cache evicts trees).
        self._summaries: dict[str, Taint] = {}
        # Python resource handles (`f = open(p)`, `with open(p) as f`,
        # `self.conn`) ride the walk's taint map, in source order like the I/O
        # walk, so `f.read()` starts a flow and `f.write(x)` ends one (issue
        # #2751).
        self._py_handle_ctors: dict[str, HandleConstructor] = {
            c.callee: c
            for c in IO_HANDLE_CONSTRUCTORS.get(cs.SupportedLanguage.PYTHON, ())
        }
        # Deferred emission facts, drained once in finalize() when every summary
        # is in and the fixpoint is known. Each carries only serialized data:
        # return-edge candidates (callee_type, callee_qn, caller_spec) emit a
        # return edge iff the callee turns out to return taint; resource flows
        # (pending callee QNs, sink kind, sink identity) emit origin -> sink for
        # each pending callee's resolved origins; arg edges (pending QNs,
        # caller_spec, callee_type, callee_qn, via) emit iff a pending callee
        # resolves to a tainted return.
        self._return_edge_candidates: list[tuple[str, str, tuple[str, str, str]]] = []
        # Break-exit collectors: the top list captures the taint state AT
        # each `break` inside the switch arm being walked (a break exits
        # the switch with the state it saw THEN, not the arm's end state).
        # Loop walkers push None to shield the collector: a break in a
        # nested loop targets that loop, not the enclosing switch.
        self._break_exit_stack: list[list[_LeanState] | None] = []
        # (pending callees, sink kind, sink identity, scope): the scope is the
        # function whose body wrote the sink, the flow's owner.
        self._deferred_resource_flows: list[
            tuple[frozenset[str], ResourceKind, str, str]
        ] = []
        self._deferred_arg_edges: list[
            tuple[frozenset[str], tuple[str, str, str], str, str, str]
        ] = []
        # Per-caller scratch for the return-taint summary, accumulated across
        # every branch of the structured walk (a return on ANY path contributes).
        # Reset at the top of each process_flow_for_caller; not reentrant (the
        # call processor drives one caller at a time).
        self._acc_returns_taint = False
        self._acc_return_taint = _EMPTY_TAINT
        # Whether a nested inline callable gets a caller pass of its own, set
        # per caller, and how deep the walk is inside callbacks it walks inline
        # (a `return` there leaves the callback, not the caller; issue #2772).
        self._has_own_pass: Callable[[Node], bool] = _always_own_pass
        self._inline_callback_depth = 0
        # Forward parameter-taint (issue #1142). A function's parameter is seeded
        # as a pseudo-origin during the walk; where it reaches a write sink or is
        # handed to another callee we record it here and compose at finalize, so
        # `secret = getenv(); log_it(secret)` with `log_it(m): logger.info(m)`
        # connects ENV -> STDOUT even though the source and the sink live in
        # different bodies. Only resolved callees participate.
        # (function_qn, parameter_name) -> the write sinks that parameter reaches.
        self._param_sinks: dict[tuple[str, str], set[tuple[ResourceKind, str]]] = (
            defaultdict(set)
        )
        # Transitive hand-off: function F's parameter P is passed as argument
        # `via` into resolved callee C, so C's reached sinks flow back to (F, P)
        # while the closure is computed (wrapper-of-a-wrapper).
        self._param_flow_edges: list[tuple[str, str, str, str]] = []
        # Return-direction hand-off (issue #1168): function F's parameter P is
        # passed as `via` into callee C AND F returns C's return value
        # (`return redact(x)`), so if C's matched parameter reaches C's return,
        # P reaches F's return too. The return analog of _param_flow_edges.
        self._return_param_edges: list[tuple[str, str, str, str]] = []
        # Concrete call sites: an argument carrying resolved origins or pending
        # callee returns enters resolved callee C as argument `via`; the fourth
        # element is the per-call-site pass-through token (issue #1168). Composed
        # against the parameter-sink closure in finalize to emit origin -> sink.
        # The fifth element is the calling function, which owns the flow.
        self._param_call_sites: list[tuple[Taint, str, str, str, str]] = []
        # The callers walked this run, and the resource flows the graph held
        # for the re-parsed modules before their delete, by owning scope. A
        # flow composed through a callee this run does not walk (an unchanged
        # file's) cannot be rebuilt here, so finalize puts the prior one back
        # while its scope still makes the call (review of PR #2759).
        self._walked: set[str] = set()
        self._prior_flows: dict[str, set[PriorResourceFlow]] = defaultdict(set)
        self._composed: dict[tuple[str, str, str], _ComposedFlow] = {}
        # Per pass-through call token, the pending callees its argument
        # carries, for the run's finalize (issue #1168).
        self._token_pending: dict[str, set[str]] = {}
        self._pending_captures: dict[str, _PendingCapture] = {}
        # Per-function positional parameter slots so a call site's arg:<index>
        # resolves to the right callee parameter. The Python path truncates at
        # the first variadic/keyword-only boundary (self/cls dropped) and has no
        # None entries; the lean path (issue #1169) keeps one entry per formal
        # slot, using None where a slot binds no simple name, so unnamed or
        # destructured parameters do not shift later indices.
        self._positional_params: dict[str, list[str | None]] = {}
        # Index of a lean callee's variadic/rest slot, if any: every argument at
        # or after it maps to that parameter (issue #1169). The Python path
        # never records this because it truncates positional names at the first
        # variadic boundary.
        self._variadic_params: dict[str, int] = {}
        # Binding sites of a name in a Python scope, keyed by the scope's span
        # and the name; reset per caller, whose tree the spans belong to.
        self._py_binding_sites: dict[tuple[int, int, str], list[Node] | None] = {}
        # Whether a name in a Python scope is known to be a string, under the
        # same keys and reset with them.
        self._py_str_names: dict[tuple[int, int, str], bool] = {}
        # What each identifier held when the walk reached it, by node id,
        # while a Python value is evaluated in order; None otherwise.
        self._py_reads: dict[int, Taint | None] | None = None
        # The comprehension loop variables in scope where a value is read,
        # whose reads come from the comprehension's scope, not that record.
        self._py_shadowed: frozenset[str] = frozenset()
        # The handles each comprehension being walked hides from its clauses
        # and body behind its loop variables, outermost first: its first
        # iterable, which a walrus inside re-reads, still sees them.
        self._py_hidden_handles: list[_TaintMap] = []

    def process_flow_for_caller(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        class_context: str | None,
        local_var_types: dict[str, str] | None = None,
        has_own_pass: Callable[[Node], bool] | None = None,
        parameter_slots: tuple[list[str | None], int | None] | None = None,
    ) -> None:
        if not self._enabled:
            return
        self._walked.add(caller_qn)
        sinks = IO_SINKS.get(language, ())
        if not sinks:
            return
        self._has_own_pass = has_own_pass or _always_own_pass
        ctx = _FlowCtx(
            caller_spec=caller_spec,
            caller_qn=caller_qn,
            module_qn=module_qn,
            class_context=class_context,
            language=language,
            import_map=self._import_processor.import_mapping.get(module_qn, {}),
            # A READ_WRITE sink (PHP `curl_exec`/`fsockopen`, verb-agnostic like a DB
            # execute) is BOTH a read source and a write sink, so it enters both maps
            # -- otherwise it would fall out of both and emit nothing (CodeRabbit, #1174).
            read_sinks={
                s.callee: s
                for s in sinks
                if s.direction in (IODirection.READ, IODirection.READ_WRITE)
            },
            write_sinks={
                s.callee: s
                for s in sinks
                if s.direction in (IODirection.WRITE, IODirection.READ_WRITE)
            },
            macro_sinks=IO_MACRO_SINKS.get(language, {}),
            stream_sinks=IO_STREAM_SINKS.get(language, {}),
            local_var_types=local_var_types,
            py_annotations_deferred=language == cs.SupportedLanguage.PYTHON
            and _py_defers_annotations(caller_node),
            parameter_slots=parameter_slots,
        )
        # Non-Python languages take the lean flow walk (issue #714): taint
        # from a read source (process.env, fetch, fs.readFile) reaching a
        # write sink emits a resource->resource flow, a tainted value passed
        # to a callee emits an arg edge, and a returned tainted value feeds
        # the shared return-taint fixpoint. The walk is path-sensitive to
        # Python's level: if/loops/try branch-and-merge, plus each
        # language's own branching forms (Rust match, the switch family,
        # Go select, do-while). Python keeps its original walk below.
        if language != cs.SupportedLanguage.PYTHON:
            descriptor = LANGUAGE_DESCRIPTORS.get(language)
            if descriptor is not None:
                self._process_lean_flow(
                    caller_node, ctx, descriptor, IO_MEMBER_READS.get(language, ())
                )
            return

        # Path-sensitive MAY walk (issue #713): taint is threaded statement by
        # statement, but each if/elif/else, try/except and loop is evaluated
        # per branch against a COPY of the incoming state and unioned at the
        # merge point. So taint that survives on ANY path survives the join, and
        # a variable is killed only when reassigned to an untainted value on
        # EVERY path. Straight-line code still behaves exactly as the old flat
        # walk (single path, no branches to merge).
        self._acc_returns_taint = False
        self._acc_return_taint = _EMPTY_TAINT
        # Seed from the caller's own scope; on a nested def descend into its
        # header only (default args/decorators/bases run in THIS scope, its
        # body is a separate caller). Same scoping as io_access.
        tainted: _TaintMap = self._py_inherited_handles(caller_node, ctx)
        # Seed each parameter as a pseudo-origin so a sink or callee hand-off it
        # reaches becomes a parameter-taint summary composed at finalize (#1142).
        # Every parameter (including keyword-only) is seeded so it can be matched
        # by keyword; positional matching uses the truncated list recorded below.
        for pname in python_parameter_names(caller_node):
            tainted[pname] = Taint(frozenset(), frozenset(), frozenset({pname}))
        positional = _py_positional_param_names(caller_node)
        if positional:
            self._positional_params[caller_qn] = positional
        # Seed each free variable as a capture pseudo-origin so a sink it reaches
        # becomes a capture summary composed at finalize against the enclosing
        # definition site (issue #1197). A free var matches only kw:<name>, so it
        # records no positional slot; a free var that is never a tainted capture
        # records a summary no call site composes, so it stays inert.
        for fv in python_free_variable_names(caller_node):
            if fv not in tainted:
                tainted[fv] = Taint(frozenset(), frozenset(), frozenset({fv}))
        self._pending_captures.clear()
        self._py_binding_sites.clear()
        self._py_str_names.clear()
        for node in scope_seed_nodes(caller_node):
            tainted = self._walk_stmt(node, tainted, ctx)
        self._flush_pending_captures()

        if self._acc_returns_taint:
            self._summaries[caller_qn] = self._acc_return_taint

    # Lean non-Python path-sensitive flow (issue #714) below.
    def _process_lean_flow(
        self,
        caller_node: Node,
        ctx: _FlowCtx,
        descriptor: LanguageDescriptor,
        member_reads: tuple[tuple[str, ResourceKind], ...],
    ) -> None:
        self._acc_returns_taint = False
        self._acc_return_taint = _EMPTY_TAINT
        jc = _JsCtx(
            flow=ctx,
            descriptor=descriptor,
            member_reads=member_reads,
            local_names=self._js_local_names(caller_node, descriptor, ctx.language),
            handle_ctors={
                c.callee: c for c in IO_LEAN_HANDLE_CONSTRUCTORS.get(ctx.language, ())
            },
            handle_methods=IO_LEAN_HANDLE_METHODS.get(ctx.language, {}),
            new_handle_ctors=IO_NEW_HANDLE_CONSTRUCTORS.get(ctx.language, {}),
            new_wrappers=IO_NEW_HANDLE_WRAPPERS.get(ctx.language, frozenset()),
            identity_calls=IO_IDENTITY_UNWRAP_CALLS.get(ctx.language, frozenset()),
            identity_new_types=IO_IDENTITY_UNWRAP_NEW_TYPES.get(ctx.language, {}),
            arg_handle_sinks=IO_ARG_HANDLE_SINKS.get(ctx.language, {}),
            type_ctors=IO_TYPE_HANDLE_CONSTRUCTORS.get(ctx.language, {}),
            env_aliases=None,
        )
        jc = jc._replace(
            env_aliases=EnvAliases(
                caller_node,
                descriptor,
                member_reads,
                lambda head: not self._js_import_shadowed(head, jc),
            )
        )
        statements = self._lean_body_statements(caller_node, ctx, descriptor)
        state = _LeanState(taint={}, handles={})
        self._seed_lean_parameters(caller_node, ctx, state)
        self._seed_env_destructured_parameters(caller_node, state, jc)
        if ctx.language in _HOISTED_DECL_LANGS:
            # Path-sensitive MAY walk (issue #714 follow-up): each JS/TS if/else,
            # loop, and try branch is evaluated against a COPY of the incoming
            # state and unioned at the merge, so taint surviving on ANY path
            # survives and a kill counts only when it happens on EVERY path.
            for node in statements:
                state = self._walk_js_stmt(node, state, jc)
        else:
            # Flat-language path-sensitive MAY walk (issue #714 follow-up):
            # if/loop/try/switch/match nodes branch-and-merge like the JS walk
            # (zero-or-more loops union the skip path and re-walk once for
            # loop-carried taint -- do-while/Rust `loop` bodies always run, so
            # their pre-state stays out of the merge -- and try seeds each
            # handler with union(pre, body_exit)), and
            # the live shadow set is snapshotted per branch and restored at the
            # merge, so a block-scoped Go/Java declaration inside a branch does
            # not leak its shadow past the join.
            for node in statements:
                state = self._walk_flat_stmt(node, state, jc)
        if ctx.language in (cs.SupportedLanguage.RUST, cs.SupportedLanguage.SCALA):
            self._accumulate_lean_tail_return(caller_node, ctx, state, jc)
        if self._acc_returns_taint:
            self._summaries[ctx.caller_qn] = self._acc_return_taint

    def _lean_body_statements(
        self, caller_node: Node, ctx: _FlowCtx, descriptor: LanguageDescriptor
    ) -> list[Node]:
        if ctx.language == cs.SupportedLanguage.DART:
            # Dart's body is a SIBLING `function_body` of the captured signature,
            # not a `body` field (issue #1173).
            return self._dart_body_statements(caller_node)
        body = caller_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return list(caller_node.named_children)
        if body.type == descriptor.block_scope_type:
            return list(body.named_children)
        return [body]

    def _seed_lean_parameters(
        self, caller_node: Node, ctx: _FlowCtx, state: _LeanState
    ) -> None:
        # Seed each parameter as a pseudo-origin so a sink or callee hand-off it
        # reaches becomes a parameter-taint summary composed at finalize, exactly
        # as the Python walk does (issue #1169 extends #1142/#1168 to the lean
        # walk). The composition machinery in finalize is language-agnostic; only
        # languages with a parameter-name extractor (Go/JS/TS/C++/Java/C#/Rust/C)
        # get names, so the rest are seeded with nothing and are unaffected.
        lean_names, lean_variadic = (
            _lean_parameter_slots(caller_node, ctx.language)
            if ctx.parameter_slots is None
            else ctx.parameter_slots
        )
        for pname in lean_names:
            if pname is not None:
                state.taint[pname] = Taint(frozenset(), frozenset(), frozenset({pname}))
        if not lean_names:
            return
        self._positional_params[ctx.caller_qn] = lean_names
        if lean_variadic is not None:
            self._variadic_params[ctx.caller_qn] = lean_variadic

    def _seed_env_destructured_parameters(
        self, caller_node: Node, state: _LeanState, jc: _JsCtx
    ) -> None:
        # `function f({ PORT } = process.env)`: each destructured local holds
        # the env value it names when the default applies (issue #2753).
        params = caller_node.child_by_field_name(jc.descriptor.params_field)
        if params is None or not jc.member_reads:
            return
        for param in params.named_children:
            for slot in param.named_children:
                for local, binding in self._js_env_destructure(slot, jc):
                    state.taint[local] = Taint(frozenset({binding}), frozenset())

    def _js_env_destructure(
        self, value: Node, jc: _JsCtx
    ) -> list[tuple[str, HandleBinding]]:
        # The (local, env read) pairs of `const { PORT, DB: url } = process.env`
        # when `value` is the destructured env mapping; empty otherwise.
        pattern = destructured_pattern(value)
        if pattern is None:
            return []
        kind = env_mapping_kind(
            value, jc.member_reads, lambda head: self._js_head_is_live(head, jc)
        )
        if kind is None:
            return []
        return [
            (local, HandleBinding(kind=kind, identity=key))
            for local, key in object_pattern_reads(pattern)
            if local is not None
        ]

    def _js_head_is_live(self, head: str, jc: _JsCtx) -> bool:
        return head not in jc.local_names and not self._js_import_shadowed(head, jc)

    def _accumulate_lean_tail_return(
        self, caller_node: Node, ctx: _FlowCtx, state: _LeanState, jc: _JsCtx
    ) -> None:
        tail = (
            _rust_tail_expression(caller_node)
            if ctx.language == cs.SupportedLanguage.RUST
            else _scala_body_value(caller_node)
        )
        if tail is None:
            return
        # A keyword-less return is still a return: the chain hand-off has to be
        # recorded here as well, or Scala and Rust wrappers stop one hop in
        # (issue #1363).
        self._record_lean_return_handoff(tail, state.taint, jc)
        returned = self._js_expr_taint(tail, state.taint, jc)
        if returned is not None:
            self._acc_returns_taint = True
            self._acc_return_taint = _merge_taint(self._acc_return_taint, returned)

    def _walk_inline_callback(
        self,
        node: Node,
        state: _LeanState,
        jc: _JsCtx,
        walk: Callable[[Node, _LeanState, _JsCtx], _LeanState],
    ) -> None:
        # An inline callback no caller pass walks alone (`items.forEach(x =>
        # console.log(secret))`, issue #2772) runs as part of this caller, as a
        # Python lambda does: what it reads from the enclosing scope flows into
        # its sinks and callees. It runs zero or more times, possibly later, so
        # it gets a copy of the state with its own parameters untainted, and its
        # bindings are dropped afterwards. A `return` in it leaves the callback,
        # so it adds nothing to this caller's return summary.
        params = self._inline_callback_params(node, jc.descriptor)
        inner = state.copy()
        for name in params:
            inner.taint.pop(name, None)
            inner.handles.pop(name, None)
        shadows = set(jc.local_names)
        jc.local_names.update(params)
        # A JS/TS callback's own declarations shadow throughout it, as a
        # caller's do (`const console = {...}` in it is not the console); the
        # caller's seed skipped the callback's body as a nested scope.
        jc.local_names.update(
            self._js_local_names(node, jc.descriptor, jc.flow.language)
        )
        # Its own env aliases (`const env = process.env` in the callback)
        # are candidates only from where it starts (bot review on PR #2767).
        if jc.env_aliases is not None:
            jc = jc._replace(env_aliases=jc.env_aliases.for_scope(node))
        self._inline_callback_depth += 1
        try:
            for stmt in self._lean_body_statements(node, jc.flow, jc.descriptor):
                inner = walk(stmt, inner, jc)
        finally:
            self._inline_callback_depth -= 1
            self._restore_shadows(shadows, jc)

    def _inline_callback_params(
        self, node: Node, descriptor: LanguageDescriptor
    ) -> set[str]:
        # A callback's parameters: a list (`(a, b) =>`, `|a, b|`, Go's
        # parameter_list) or a lone one (`x =>`, Java `x ->`, C# `x =>`).
        names: set[str] = set()
        params = node.child_by_field_name(descriptor.params_field)
        if params is not None and params.type in (
            descriptor.identifier_type,
            cs.TS_CSHARP_IMPLICIT_PARAMETER,
        ):
            if params.text:
                names.add(params.text.decode(cs.ENCODING_UTF8))
        elif params is not None:
            for child in params.named_children:
                for target in self._callback_param_targets(child):
                    self._js_binding_names(target, descriptor, names)
        if (single := node.child_by_field_name(cs.TS_FIELD_PARAMETER)) is not None:
            self._js_binding_names(single, descriptor, names)
        return names

    @staticmethod
    def _callback_param_targets(param: Node) -> list[Node]:
        # What one entry of a callback's parameter list binds: its `pattern`
        # (TS `(x: T) =>`, Rust `|x: T|`), else EVERY `name` (Go groups `a, b
        # string` into one declaration; Java `String x`, C# `int x` have one),
        # else the entry itself (`(x) =>`).
        if (pattern := param.child_by_field_name(cs.TS_FIELD_PATTERN)) is not None:
            return [pattern]
        return param.children_by_field_name(cs.TS_FIELD_NAME) or [param]

    def _walk_flat_stmt(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        # Structured walk for the non-hoisted flat languages (Go, Java, Rust,
        # C++): if/loop/try/match nodes branch-and-merge (issue #714 follow-up);
        # every other node applies its leaf effect and threads state through its
        # children in source order (so a nested call in an argument is seen).
        # Those children go on an explicit stack, not one frame each: a
        # generated `||` condition nests one node per term (issue #3819). An
        # `if` pauses the walk there too, and its branches are walked on the
        # same stack, so ifs nested in ifs take no frame each either.
        pending = [node]
        paused: _PausedWalks[_LeanState] = []
        while True:
            while pending:
                current = pending.pop()
                node_type = current.type
                if node_type in _FLAT_IF_TYPES:
                    paused.append((pending, self._flat_if_steps(current, state, jc)))
                    pending, state = _resume_if(paused, None)
                elif _is_lua_do_block(node_type, jc.flow.language):
                    paused.append((pending, self._flat_do_steps(current, state, jc)))
                    pending, state = _resume_if(paused, None)
                elif (
                    walked := self._walk_flat_construct(current, node_type, state, jc)
                ) is not None:
                    state = walked
                else:
                    self._apply_js_leaf(current, state.taint, state.handles, jc)
                    pending.extend(reversed(current.named_children))
            if not paused:
                return state
            pending, state = _resume_if(paused, state)

    def _flat_do_steps(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _IfSteps[_LeanState]:
        # A Lua `do ... end` block walks its body once on the shared iterative
        # stack and restores block-local shadows on exit (issue #3832).
        pre_shadows = set(jc.local_names)
        for child in node.named_children:
            state = yield child, state
        self._restore_shadows(pre_shadows, jc)
        return state

    def _walk_flat_construct(
        self, node: Node, node_type: str, state: _LeanState, jc: _JsCtx
    ) -> _LeanState | None:
        # The state after a node other than an `if` the flat walk scopes,
        # breaks or branches on; None for any other node, which the caller
        # walks as a plain one.
        if node_type in jc.descriptor.nested_scope_types:
            # Definition-time header expressions (TS parameter decorators) run in
            # THIS scope; walk them, then leave the body to its own caller pass.
            for header in lean_definition_header_nodes(node, jc.descriptor):
                state = self._walk_flat_stmt(header, state, jc)
            if is_inline_callback(node, jc.descriptor, self._has_own_pass):
                self._walk_inline_callback(node, state, jc, self._walk_flat_stmt)
            return state
        if node_type == cs.TS_BREAK_STATEMENT:
            self._record_break_exit(state)
            return state
        if node_type in _FLAT_LOOP_TYPES:
            return self._walk_flat_loop(node, state, jc)
        if node_type in _FLAT_MANDATORY_LOOP_TYPES:
            return self._walk_flat_mandatory_loop(node, state, jc)
        if node_type in _FLAT_TRY_TYPES:
            return self._walk_flat_try(node, state, jc)
        if node_type in _FLAT_SWITCH_TYPES:
            return self._walk_switch(node, state, jc, self._walk_flat_stmt)
        if node_type == cs.TS_RS_MATCH_EXPRESSION:
            return self._walk_flat_match(node, state, jc)
        return None

    def _walk_flat_loop(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        # Loop shield: a break inside the body targets THIS loop, never an
        # enclosing switch arm's collector.
        self._shield_breaks()
        try:
            return self._walk_flat_loop_inner(node, state, jc)
        finally:
            self._unshield_breaks()

    def _walk_flat_loop_inner(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _LeanState:
        # The body runs zero or more times: union the skip path with one pass,
        # then re-walk once from that merge so taint carried from a later
        # iteration into an earlier statement is caught (same two-pass
        # approximation as the JS/Python loop walks; edges are
        # MERGE-idempotent so the re-walk never duplicates them). Header
        # declarations (a Go `for i := 0` / range var) stay shadowed for both
        # body passes; body-local shadows reset between passes and the whole
        # loop's shadows reset on exit. A Java enhanced-for is ITSELF the
        # binding node (extra_declarator_types), so its leaf effect (binding
        # the loop var to the iterable's taint) runs before the body.
        pre_loop_shadows = set(jc.local_names)
        if node.type in jc.descriptor.extra_declarator_types:
            self._apply_js_leaf(node, state.taint, state.handles, jc)
        body = node.child_by_field_name(cs.FIELD_BODY)
        state, update = self._walk_loop_header(node, state, jc, body)
        if body is None:
            self._restore_shadows(pre_loop_shadows, jc)
            return state
        header_shadows = set(jc.local_names)
        once = self._walk_flat_stmt(body, state.copy(), jc)
        if update is not None:
            once = self._walk_flat_stmt(update, once, jc)
        self._restore_shadows(header_shadows, jc)
        merged = self._merge_lean([state, once])
        twice = self._walk_flat_stmt(body, merged.copy(), jc)
        if update is not None:
            twice = self._walk_flat_stmt(update, twice, jc)
        self._restore_shadows(pre_loop_shadows, jc)
        return self._merge_lean([state, twice])

    def _walk_loop_header(
        self, node: Node, state: _LeanState, jc: _JsCtx, body: Node | None
    ) -> tuple[_LeanState, Node | None]:
        # Walk the pre-body header children and return the update clause
        # unwalked: a C-style for's update runs only AFTER a completed body
        # iteration, never on the zero-iteration path and never before the
        # first body pass, so the caller walks it after each body pass.
        # Java/C++ hold it in an `update` field on the loop node; Go nests
        # it inside the for_clause.
        update = node.child_by_field_name(cs.FIELD_UPDATE)
        for child in node.named_children:
            if body is not None and child.id == body.id:
                continue
            if update is not None and child.id == update.id:
                continue
            if child.type == cs.TS_GO_FOR_CLAUSE and update is None:
                update = child.child_by_field_name(cs.FIELD_UPDATE)
                state = self._walk_go_for_clause(child, update, state, jc)
                continue
            state = self._walk_flat_stmt(child, state, jc)
        return state, update

    def _walk_go_for_clause(
        self, clause: Node, update: Node | None, state: _LeanState, jc: _JsCtx
    ) -> _LeanState:
        # Go's init;cond;post for_clause: walk everything but the post
        # (update) statement, which the loop walk defers past the body.
        for part in clause.named_children:
            if update is None or part.id != update.id:
                state = self._walk_flat_stmt(part, state, jc)
        return state

    def _walk_flat_mandatory_loop(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _LeanState:
        # A do-while / Rust `loop` body ALWAYS runs at least once, so the
        # pre-loop state is NOT part of the exit merge (a kill in the body
        # kills on every straight-line path), and a do-while condition runs
        # AFTER each body pass, so a sink there sees the body's taint
        # (Rust `loop` has no condition field). Exit = merge(one iteration,
        # two iterations); the second pass catches loop-carried taint
        # exactly like _walk_flat_loop. `break` is not modelled: a kill
        # below a conditional break still counts, the accepted flat-walk
        # approximation.
        return self._walk_mandatory_loop(node, state, jc, self._walk_flat_stmt)

    def _walk_mandatory_loop(
        self,
        node: Node,
        state: _LeanState,
        jc: _JsCtx,
        walk: Callable[[Node, _LeanState, _JsCtx], _LeanState],
    ) -> _LeanState:
        # Loop shield: a break inside the body targets THIS loop, never an
        # enclosing switch arm's collector.
        self._shield_breaks()
        try:
            return self._walk_mandatory_loop_inner(node, state, jc, walk)
        finally:
            self._unshield_breaks()

    def _walk_mandatory_loop_inner(
        self,
        node: Node,
        state: _LeanState,
        jc: _JsCtx,
        walk: Callable[[Node, _LeanState, _JsCtx], _LeanState],
    ) -> _LeanState:
        body = node.child_by_field_name(cs.FIELD_BODY)
        condition = node.child_by_field_name(cs.TS_FIELD_CONDITION)
        pre_shadows = set(jc.local_names)
        once = state.copy()
        if body is not None:
            once = walk(body, once, jc)
        if condition is not None:
            once = walk(condition, once, jc)
        self._restore_shadows(pre_shadows, jc)
        twice = once.copy()
        if body is not None:
            twice = walk(body, twice, jc)
        if condition is not None:
            twice = walk(condition, twice, jc)
        self._restore_shadows(pre_shadows, jc)
        return self._merge_lean([once, twice])

    def _walk_flat_try(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        # The try body may run fully (no-throw path) or partially before a
        # catch, so each handler is seeded with union(pre, body_exit): taint
        # killed inside the body still reaches the handler, since the throw
        # may precede the kill. A finally runs on the merged state.
        pre_shadows = set(jc.local_names)
        body = node.child_by_field_name(cs.FIELD_BODY)
        # try-with-resources: the resource declarations run before the body
        # on EVERY path (a throwing body still ran them), so the non-body,
        # non-handler children (the resource_specification) walk into the
        # pre-body state that also seeds each catch. The catch/finally node
        # type strings are shared verbatim by the JS, Java, and C++ grammars.
        for child in node.named_children:
            if child.type in (cs.TS_JS_CATCH_CLAUSE, cs.TS_JS_FINALLY_CLAUSE):
                continue
            if body is not None and child.id == body.id:
                continue
            state = self._walk_flat_stmt(child, state, jc)
        body_exit = (
            self._walk_flat_stmt(body, state.copy(), jc)
            if body is not None
            else state.copy()
        )
        self._restore_shadows(pre_shadows, jc)
        branch_exits: list[_LeanState] = [body_exit]
        finally_clause: Node | None = None
        for child in node.named_children:
            if child.type == cs.TS_JS_CATCH_CLAUSE:
                branch_exits.append(
                    self._walk_flat_stmt(
                        child, self._merge_lean([state, body_exit]), jc
                    )
                )
                self._restore_shadows(pre_shadows, jc)
            elif child.type == cs.TS_JS_FINALLY_CLAUSE:
                finally_clause = child
        merged = self._merge_lean(branch_exits)
        if finally_clause is not None:
            merged = self._walk_flat_stmt(finally_clause, merged, jc)
            self._restore_shadows(pre_shadows, jc)
        return merged

    def _walk_switch(
        self,
        node: Node,
        state: _LeanState,
        jc: _JsCtx,
        walk: Callable[[Node, _LeanState, _JsCtx], _LeanState],
    ) -> _LeanState:
        # Shared switch-family branch-and-merge (Go switch/type-switch/
        # select, Java switch, C++ switch, JS/TS switch). The header
        # (initializer, switched value, condition) runs on all paths; each
        # arm walks against a copy and the exits union (MAY join). An
        # exclusive arm (Go, Java arrow rule) enters from the header state
        # only; a fallthrough-capable arm also unions the previous arm's
        # fall-through state. Without a default arm the implicit no-match
        # path joins the exit merge; with one, some arm always runs, so a
        # kill on EVERY arm kills.
        body = node.child_by_field_name(cs.FIELD_BODY)
        arm_container = body if body is not None else node
        arms = [
            child
            for child in arm_container.named_children
            if child.type in _SWITCH_ARM_TYPES
        ]
        arm_ids = {arm.id for arm in arms}
        if body is not None:
            arm_ids.add(body.id)
        pre_switch_shadows = set(jc.local_names)
        for child in node.named_children:
            if child.id not in arm_ids:
                state = walk(child, state, jc)
        if not arms:
            self._restore_shadows(pre_switch_shadows, jc)
            return state
        exits, has_default = self._walk_switch_arms(arms, state, jc, walk)
        if not has_default:
            exits.append(state.copy())
        self._restore_shadows(pre_switch_shadows, jc)
        return self._merge_lean(exits)

    def _walk_switch_arms(
        self,
        arms: list[Node],
        state: _LeanState,
        jc: _JsCtx,
        walk: Callable[[Node, _LeanState, _JsCtx], _LeanState],
    ) -> tuple[list[_LeanState], bool]:
        pre_arm_shadows = set(jc.local_names)
        exits: list[_LeanState] = []
        fall_in: _LeanState | None = None
        has_default = False
        for index, arm in enumerate(arms):
            has_default = has_default or _switch_arm_is_default(arm)
            entry = state.copy()
            # fall_in is non-None exactly when the PREVIOUS arm can fall
            # into this one (C-family arm without a trailing break, or a Go
            # arm ending in the explicit `fallthrough` keyword).
            if fall_in is not None:
                entry = self._merge_lean([entry, fall_in])
            # Each break inside the arm exits the switch with the state it
            # saw THEN (a conditional break before a later kill carries the
            # live taint out), captured by the arm's own collector.
            self._break_exit_stack.append([])
            try:
                arm_exit = walk(arm, entry, jc)
            finally:
                break_exits = self._break_exit_stack.pop() or []
            self._restore_shadows(pre_arm_shadows, jc)
            exits.extend(break_exits)
            falls = index < len(arms) - 1 and _arm_falls_into_next(arm)
            # An arm's END state exits the switch directly only when it
            # does NOT continue into the next arm (a falling arm's state
            # reaches the merge THROUGH that arm instead; a stacked
            # `case 1: default:` label's empty group falls straight
            # through).
            if not falls:
                exits.append(arm_exit)
            fall_in = arm_exit if falls else None
        return exits, has_default

    def _walk_flat_match(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        # Rust match: the scrutinee runs on all paths; each arm is walked
        # against a copy and unioned (MAY join). Arms are exhaustive, so the
        # merge is over the arms only (no implicit skip path).
        value = node.child_by_field_name(cs.FIELD_VALUE)
        if value is not None:
            state = self._walk_flat_stmt(value, state, jc)
        body = node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return state
        pre_shadows = set(jc.local_names)
        arm_exits: list[_LeanState] = []
        for arm in body.named_children:
            if arm.type != cs.TS_RS_MATCH_ARM:
                continue
            arm_exits.append(self._walk_flat_stmt(arm, state.copy(), jc))
            self._restore_shadows(pre_shadows, jc)
        return self._merge_lean(arm_exits) if arm_exits else state

    def _flat_if_steps(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _IfSteps[_LeanState]:
        # The header (any initializer + condition) runs on all paths; each of the
        # then / else(-if) / implicit skip paths is walked against a copy and
        # unioned (MAY join). Two shadow scopes are restored: a branch grows the
        # live shadow set with its own block-scoped declarations (restored between
        # branches), and a Go `if` initializer (`if x := f(); cond {}`) is scoped
        # to the whole if statement (restored on exit), so neither shadows a
        # source/sink past its scope. An `else if` is the next link of the same
        # chain, walked in this frame, not a nested one: its header runs on the
        # paths that reach it and its branches join this if's, as a nested
        # walk's merge gave, and a generated chain is as deep as it is long
        # (issue #3819). Each walk of a header part or branch is a step
        # _walk_flat_stmt takes on its own stack.
        pre_if_shadows = set(jc.local_names)
        branch_exits: list[_LeanState] = []
        link: Node | None = node
        while link is not None:
            state, link = yield from self._flat_if_link_steps(
                link, state, jc, branch_exits
            )
        self._restore_shadows(pre_if_shadows, jc)
        return self._merge_lean(branch_exits)

    def _flat_if_link_steps(
        self,
        node: Node,
        state: _LeanState,
        jc: _JsCtx,
        branch_exits: list[_LeanState],
    ) -> Generator[tuple[Node, _LeanState], _LeanState, tuple[_LeanState, Node | None]]:
        # One `if` of a chain: its header advances the state, its branches add
        # their exits. Returns the state and the `else if` to walk next, or
        # None once the chain ends.
        consequence = node.child_by_field_name(jc.descriptor.if_consequence_field)
        # Most grammars carry a single `alternative` (else block or nested else-if);
        # PHP emits the whole chain as several sibling `alternative` children
        # (`else_if_clause`* then an optional `else_clause`), so gather them all
        # (issue #1174). For Go/Java/C++/Rust this list is 0 or 1 element -> unchanged.
        alternatives = node.children_by_field_name(cs.FIELD_ALTERNATIVE)
        skip = {n.id for n in (consequence, *alternatives) if n is not None}
        for child in node.named_children:
            if child.id not in skip:
                state = yield child, state
        pre_shadows = set(jc.local_names)
        if consequence is not None:
            branch_exits.append((yield consequence, state.copy()))
            self._restore_shadows(pre_shadows, jc)
        following = _else_if(alternatives[-1]) if alternatives else None
        for alternative in alternatives if following is None else alternatives[:-1]:
            # Any other else (Go/Java/…) or a PHP else-if/else clause; each is walked
            # in its own branch copy and merged (a MAY over-approximation for
            # the mutually-exclusive elseif arms).
            branch_exits.append((yield alternative, state.copy()))
            self._restore_shadows(pre_shadows, jc)
        if following is not None:
            return state.copy(), following
        # An implicit skip path (condition false, nothing runs) survives unless the
        # chain ends in a TERMINAL else: one plain alternative (else block / nested
        # if) is terminal; a PHP chain ending in `else_if_clause` is not.
        if not alternatives or alternatives[-1].type == cs.TS_PHP_ELSE_IF_CLAUSE:
            branch_exits.append(state.copy())
        return state, None

    def _record_break_exit(self, state: _LeanState) -> None:
        # Snapshot the live state at a `break` for the enclosing switch
        # arm's collector. None on top = a loop shield (the break targets
        # that loop); empty stack = no enclosing switch at all. A labeled
        # break targeting a farther construct still records here: the
        # extra state only widens the MAY join, the sound direction.
        if self._break_exit_stack and self._break_exit_stack[-1] is not None:
            self._break_exit_stack[-1].append(state.copy())

    def _shield_breaks(self) -> None:
        self._break_exit_stack.append(None)

    def _unshield_breaks(self) -> None:
        self._break_exit_stack.pop()

    @staticmethod
    def _restore_shadows(pre_shadows: set[str], jc: _JsCtx) -> None:
        # Reset the mutable live shadow set to a pre-branch snapshot in place (jc is
        # a NamedTuple, so the set object is shared; mutate, do not rebind).
        jc.local_names.clear()
        jc.local_names.update(pre_shadows)

    def _walk_js_stmt(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        # Path-sensitive walk for JS/TS: control-flow nodes branch-and-merge, every
        # other node applies its leaf effect and threads state through its children
        # in source order (so a nested call in an argument is still seen), off an
        # explicit stack that an `if` pauses, as the flat walk's (issue #3819).
        pending = [node]
        paused: _PausedWalks[_LeanState] = []
        while True:
            while pending:
                current = pending.pop()
                node_type = current.type
                if node_type == cs.TS_JS_IF_STATEMENT:
                    paused.append((pending, self._js_if_steps(current, state)))
                    pending, state = _resume_if(paused, None)
                elif (
                    walked := self._walk_js_construct(current, node_type, state, jc)
                ) is not None:
                    state = walked
                else:
                    self._apply_js_leaf(current, state.taint, state.handles, jc)
                    pending.extend(reversed(current.named_children))
            if not paused:
                return state
            pending, state = _resume_if(paused, state)

    def _walk_js_construct(
        self, node: Node, node_type: str, state: _LeanState, jc: _JsCtx
    ) -> _LeanState | None:
        # As _walk_flat_construct, for the JS/TS walk's own constructs.
        if node_type in jc.descriptor.nested_scope_types:
            # Definition-time header expressions (TS parameter decorators) run in
            # THIS scope; walk them, then leave the body to its own caller pass.
            for header in lean_definition_header_nodes(node, jc.descriptor):
                state = self._walk_js_stmt(header, state, jc)
            if is_inline_callback(node, jc.descriptor, self._has_own_pass):
                self._walk_inline_callback(node, state, jc, self._walk_js_stmt)
            return state
        if node_type == cs.TS_BREAK_STATEMENT:
            self._record_break_exit(state)
            return state
        if node_type in (
            cs.TS_JS_WHILE_STATEMENT,
            cs.TS_JS_FOR_STATEMENT,
            cs.TS_JS_FOR_IN_STATEMENT,
        ):
            return self._walk_js_loop(node, state, jc)
        if node_type == cs.TS_JS_TRY_STATEMENT:
            return self._walk_js_try(node, state, jc)
        if node_type == cs.TS_JS_SWITCH_STATEMENT:
            return self._walk_switch(node, state, jc, self._walk_js_stmt)
        if node_type == cs.TS_DO_STATEMENT:
            # do-while: the body always runs once and the condition runs
            # AFTER it, so this is the mandatory-loop shape, not the
            # zero-or-more loop walk.
            return self._walk_mandatory_loop(node, state, jc, self._walk_js_stmt)
        return None

    def _js_if_steps(self, node: Node, state: _LeanState) -> _IfSteps[_LeanState]:
        # The condition runs on all paths; each of the then / else(-if) / implicit
        # skip paths is walked against a copy and unioned (MAY join). An `else
        # if` continues the chain, as in _flat_if_steps (#3819), and each walk
        # is a step _walk_js_stmt takes on its own stack.
        branch_exits: list[_LeanState] = []
        link: Node | None = node
        while link is not None:
            cond = link.child_by_field_name(cs.TS_FIELD_CONDITION)
            if cond is not None:
                state = yield cond, state
            consequence = link.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)
            if consequence is not None:
                branch_exits.append((yield consequence, state.copy()))
            alternative = link.child_by_field_name(cs.FIELD_ALTERNATIVE)
            link = _else_if(alternative) if alternative is not None else None
            if link is not None:
                state = state.copy()
            elif alternative is not None:
                # Any other else is one more branch.
                branch_exits.append((yield alternative, state.copy()))
            else:
                # No else: the skip path preserves the incoming state.
                branch_exits.append(state.copy())
        return self._merge_lean(branch_exits)

    def _walk_js_loop(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        # Loop shield: a break inside the body targets THIS loop, never an
        # enclosing switch arm's collector.
        self._shield_breaks()
        try:
            return self._walk_js_loop_inner(node, state, jc)
        finally:
            self._unshield_breaks()

    def _walk_js_loop_inner(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _LeanState:
        # The initializer/condition/iterable runs before the body; the body runs
        # zero or more times, so union the skip path with one pass, then re-walk
        # once from that merge to catch taint carried from a later iteration into
        # an earlier statement. ponytail: two passes, not a full fixpoint; edges
        # are MERGE-idempotent so the re-walk never duplicates them.
        body = node.child_by_field_name(cs.FIELD_BODY)
        # A C-style for's `increment` runs AFTER the body each iteration, not in
        # the header, so skip it below and walk it after each body pass instead.
        increment = (
            node.child_by_field_name(cs.FIELD_INCREMENT)
            if node.type == cs.TS_JS_FOR_STATEMENT
            else None
        )
        skip_ids = {n.id for n in (body, increment) if n is not None}
        for child in node.named_children:
            if child.id in skip_ids:
                continue
            state = self._walk_js_stmt(child, state, jc)
        if body is not None:
            once = self._walk_js_stmt(body, state.copy(), jc)
            if increment is not None:
                once = self._walk_js_stmt(increment, once, jc)
            merged = self._merge_lean([state, once])
            twice = self._walk_js_stmt(body, merged.copy(), jc)
            if increment is not None:
                twice = self._walk_js_stmt(increment, twice, jc)
            state = self._merge_lean([state, twice])
        return state

    def _walk_js_try(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        # The try body may run fully (no-throw path) or partially before a catch;
        # seed the handler with union(pre, body_exit) so taint introduced before a
        # throw still reaches it. A finally runs on the merged state of both.
        body = node.child_by_field_name(cs.FIELD_BODY)
        body_exit = (
            self._walk_js_stmt(body, state.copy(), jc)
            if body is not None
            else state.copy()
        )
        branch_exits: list[_LeanState] = [body_exit]
        handler = node.child_by_field_name(cs.FIELD_HANDLER)
        if handler is not None:
            branch_exits.append(
                self._walk_js_stmt(handler, self._merge_lean([state, body_exit]), jc)
            )
        merged = self._merge_lean(branch_exits)
        finalizer = node.child_by_field_name(cs.FIELD_FINALIZER)
        if finalizer is not None:
            merged = self._walk_js_stmt(finalizer, merged, jc)
        return merged

    def _apply_js_leaf(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        # The leaf effect of one node on the taint map: bind (JS/Go), Go range
        # kill, a call's sink/arg edges, or a return's contribution to the summary.
        if jc.flow.language == cs.SupportedLanguage.DART:
            # Dart's sibling-chain grammar takes a dedicated leaf path (issue #1173).
            self._apply_dart_leaf(node, tainted, handles, jc)
            return
        node_type = node.type
        d = jc.descriptor
        if jc.type_ctors and node_type == cs.TS_CPP_DECLARATION:
            # C++ `std::ofstream out("x")`: bind the declarator as a FILE handle. The
            # walk still recurses into the child init_declarator, which the guard
            # below skips so it is not re-bound to no handle (issue #1220).
            self._bind_lean_type_decl(node, handles, jc)
            return
        if d.pattern_test_type is not None and node_type == d.pattern_test_type:
            # Bind, then fall THROUGH to the normal traversal: the tested
            # subject can be a call (`Forward(secret) is string s`), whose own
            # argument and parameter-to-sink flows are emitted by walking it.
            self._bind_pattern_test(node, tainted, jc)
        self._apply_js_leaf_kind(node, node_type, tainted, handles, jc)

    def _apply_js_leaf_kind(
        self,
        node: Node,
        node_type: str,
        tainted: _TaintMap,
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> None:
        # The per-node-kind leaf effect: bind/kill, call, macro, stream or
        # keyword write, or a return's contribution to the summary.
        d = jc.descriptor
        # A node's type is never None, so the optional descriptor slots below
        # compare directly: an unset slot simply never matches.
        if node_type in (
            d.declarator_type,
            cs.TS_ASSIGNMENT_EXPRESSION,
            cs.TS_GO_ASSIGNMENT_STATEMENT,
        ):
            if not (jc.type_ctors and self._decl_type_is_handle(node.parent, jc)):
                self._lean_bind(node, tainted, handles, jc)
        elif node_type in d.extra_declarator_types:
            bind_or_kill = (
                self._lean_kill
                if node_type == cs.TS_GO_RANGE_CLAUSE
                else self._lean_bind
            )
            bind_or_kill(node, tainted, handles, jc)
        elif node_type == d.call_type:
            self._js_call(node, tainted, handles, jc)
        elif node_type == d.macro_type:
            self._flow_macro(node, tainted, jc)
        elif node_type == d.stream_sink_type:
            self._flow_stream(node, tainted, handles, jc)
        elif node_type in (d.keyword_stdout_write_types or ()):
            self._flow_keyword_write(node, tainted, jc)
        elif (
            node_type in (cs.TS_RETURN_STATEMENT, cs.TS_RS_RETURN_EXPRESSION)
            and not self._inline_callback_depth
        ):
            # Rust names this node return_expression, so matching only
            # return_statement dropped every Rust return summary (issue #1365).
            self._accumulate_return_taint(self._js_return_taint(node, tainted, jc))

    def _accumulate_return_taint(self, returned: Taint | None) -> None:
        if returned is not None:
            self._acc_returns_taint = True
            self._acc_return_taint = _merge_taint(self._acc_return_taint, returned)

    def _bind_pattern_test(self, node: Node, tainted: _TaintMap, jc: _JsCtx) -> None:
        # `o is string s` binds `s` to the SUBJECT's value, so the bound name
        # inherits the subject's taint. The name is only in scope where the test
        # held, so binding it here needs no branch tracking.
        d = jc.descriptor
        subject = node.named_children[0] if node.named_children else None
        pattern = next(
            (
                child
                for child in node.named_children
                if child.type == d.pattern_declaration_type
            ),
            None,
        )
        if subject is None or pattern is None:
            return
        name_node = pattern.named_children[-1] if pattern.named_children else None
        if name_node is None or name_node.type != d.identifier_type:
            return
        name = name_node.text.decode(cs.ENCODING_UTF8) if name_node.text else None
        if not name:
            return
        taint = self._js_expr_taint(subject, tainted, jc)
        if taint is not None:
            tainted[name] = taint
        else:
            tainted.pop(name, None)

    def _lean_bind(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        # Bind LHS name(s) to their RHS taint across the grammars: JS uses a single
        # `name`/`value` (declarator) or `left`/`right` (assignment); Go uses `left`/
        # `right` expression_lists (`:=`, `=`) or `name`/`value` (`var`/`const`).
        # Shared (LHS names, RHS values) extraction with the I/O handle walk.
        value = node.child_by_field_name(cs.FIELD_VALUE) or node.child_by_field_name(
            cs.FIELD_RIGHT
        )
        if value is not None and (env_reads := self._js_env_destructure(value, jc)):
            # `const { PORT } = process.env` binds each local to its env key,
            # and no longer to a handle it held (bot review on PR #2767).
            for local, binding in env_reads:
                tainted[local] = Taint(frozenset({binding}), frozenset())
                handles.pop(local, None)
            return
        targets, values = binding_targets_values(node, jc.descriptor)
        # `resp, err := http.Get(u)`: one RHS call feeding several LHS taints them
        # all (a tuple return can't be split statically, over-approximating err).
        spread = len(values) == 1 and len(targets) > 1
        # Go assigns in parallel: every RHS is evaluated against the PRE-assignment
        # map before any LHS is updated, so `a, b = b, a` swaps correctly. Compute
        # all taints first, then apply, or an earlier LHS update would corrupt a
        # later RHS read of the same name.
        computed: list[tuple[str, Taint | None, Node | None]] = []
        for index, name in enumerate(targets):
            if name is None:
                continue
            if spread:
                rhs = values[0]
            elif index < len(values):
                rhs = values[index]
            else:
                rhs = None
            computed.append(
                (name, self._lean_binding_taint(node, name, rhs, tainted, jc), rhs)
            )
        for name, taint, rhs in computed:
            self._apply_lean_binding(name, taint, rhs, tainted, handles, jc)
        # Register the bound names AFTER reading the RHS (which still saw the
        # pre-declaration scope): a Go shadow applies only from here forward.
        self._register_shadows(targets, jc)

    def _lean_binding_taint(
        self,
        node: Node,
        name: str,
        rhs: Node | None,
        tainted: _TaintMap,
        jc: _JsCtx,
    ) -> Taint | None:
        taint = self._js_expr_taint(rhs, tainted, jc)
        # Roslyn proved which locals reach this initializer (issue #1187): union
        # their taint so a value the syntactic reader cannot thread (builder
        # chain, cast, conditional) still taints the binding.
        for symbol in self._csharp_bind_symbols(node, name, jc):
            taint = _merge_optional_taints(taint, tainted.get(symbol))
        return taint

    def _apply_lean_binding(
        self,
        name: str,
        taint: Taint | None,
        rhs: Node | None,
        tainted: _TaintMap,
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> None:
        if taint is not None:
            tainted[name] = taint
        else:
            tainted.pop(name, None)
        # Track (or kill) the resource handle bound to this name, so a later
        # tainted write through it emits a flow edge (issue #1204). A binding is
        # a STRONG update (replaces the set), so straight-line reassignment
        # redirects the handle; only a branch join widens a name to multiple.
        if not (jc.handle_ctors or jc.new_handle_ctors):
            return
        if bindings := self._lean_handle_binding(rhs, handles, jc):
            handles[name] = bindings
        else:
            handles.pop(name, None)

    def _lean_kill(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        left = node.child_by_field_name(cs.FIELD_LEFT)
        if left is None:
            return
        names = lean_binding_targets(left, jc.descriptor)
        for name in names:
            if name is not None:
                tainted.pop(name, None)
                handles.pop(name, None)
        self._register_shadows(names, jc)

    @staticmethod
    def _register_shadows(names: list[str | None], jc: _JsCtx) -> None:
        # Non-hoisted (Go) declarations grow the live shadow set as the walk
        # reaches them; JS/TS names are already seeded function-wide (and a
        # require-alias must never be registered, so skip hoisted languages).
        if jc.flow.language in _HOISTED_DECL_LANGS:
            return
        for name in names:
            if name is not None:
                jc.local_names.add(name)

    def _js_expr_taint(
        self, node: Node | None, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        # The Taint an expression carries: an identifier propagates the map; a
        # member/subscript may be an env source; a call may be a read source or a
        # function whose return is deferred (pending) to the fixpoint. A wrapper
        # carries its operand's taint and a value-selection form the union of
        # its operands', expanded on an explicit stack: a generated `a || b ||
        # ...` nests one node per term (issue #3819).
        result: Taint | None = None
        pending = [node]
        while pending:
            current = pending.pop()
            if current is None:
                continue
            if (operands := self._js_value_operands(current, jc)) is not None:
                pending.extend(reversed(operands))
                continue
            result = _merge_optional_taints(
                result, self._js_leaf_taint(current, tainted, jc)
            )
        return result

    def _js_value_operands(self, node: Node, jc: _JsCtx) -> list[Node | None] | None:
        # The operands whose taint `node` carries, or None for a leaf.
        node_type = node.type
        if node_type in (cs.TS_AWAIT_EXPRESSION, cs.TS_PARENTHESIZED_EXPRESSION):
            # Unwrap `await expr` and `(expr)` to the inner source expression.
            return [self._js_first_expr(node)]
        if node_type == cs.TS_GO_TYPE_CONVERSION_EXPRESSION:
            # Go `[]byte(s)` / `string(b)`: value-preserving, taint carries.
            return [node.child_by_field_name(cs.TS_GO_FIELD_OPERAND)]
        if node_type == cs.TS_RS_REFERENCE_EXPRESSION:
            # Rust `&s` / `&mut s`: a borrow of a tainted value is tainted.
            return [node.child_by_field_name(cs.FIELD_VALUE)]
        if node_type in (cs.TS_JS_TERNARY_EXPRESSION, cs.TS_PY_CONDITIONAL_EXPRESSION):
            # `c ? a : b` (Java shares ternary_expression, C++ spells it
            # conditional_expression): the value MAY be either branch, so
            # their taints union; the condition never becomes the value.
            return [
                node.child_by_field_name(cs.TS_FIELD_CONSEQUENCE),
                node.child_by_field_name(cs.FIELD_ALTERNATIVE),
            ]
        if (
            node_type == cs.TS_BINARY_EXPRESSION
            and jc.flow.language in _HOISTED_DECL_LANGS
            and _is_short_circuit(node)
        ):
            # JS-ONLY: `env || 'fallback'` / `??` / `&&` yield one OPERAND
            # as the result, so the taints of both union (MAY). In
            # Go/Java/C++/Rust these operators produce a boolean, never an
            # operand, so the value stays clean there.
            return [
                node.child_by_field_name(cs.TS_FIELD_LEFT),
                node.child_by_field_name(cs.TS_FIELD_RIGHT),
            ]
        return None

    def _js_leaf_taint(
        self, node: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        # The taint one node of _js_expr_taint's walk carries itself.
        d = jc.descriptor
        node_type = node.type
        if node_type == d.identifier_type:
            return (
                tainted.get(node.text.decode(cs.ENCODING_UTF8)) if node.text else None
            )
        if node_type in (d.member_expression_type, d.subscript_type):
            if (binding := self._js_member_source(node, jc)) is not None:
                return Taint(frozenset({binding}), frozenset())
            return None
        if node_type == d.call_type:
            return self._js_call_expr_taint(node, tainted, jc)
        return None

    def _js_call_expr_taint(
        self, node: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        raw = call_name(node)
        if raw is None:
            return None
        if (binding := self._js_read_source(node, raw, jc)) is not None:
            return Taint(frozenset({binding}), frozenset())
        callee = self._resolve(
            raw,
            jc.flow.module_qn,
            jc.flow.class_context,
            jc.flow.caller_qn,
            jc.flow.language,
            jc.flow.local_var_types,
            call_node=node,
        )
        if callee is not None:
            self._return_edge_candidates.append(
                (callee[0], callee[1], jc.flow.caller_spec)
            )
            # The result also carries a per-call-site pass-through token so a
            # tainted argument to a return-parameter reaches THIS call's
            # consumers only (issue #1363, mirroring the Python path from
            # #1168); it resolves to nothing when the callee is not a
            # pass-through, so non-pass-through calls are unaffected.
            token = _passthrough_result_token(jc.flow.caller_qn, node)
            return Taint(frozenset(), frozenset({callee[1], token}))
        receiver = _taint_transparent_receiver(node, jc.descriptor)
        return (
            self._js_expr_taint(receiver, tainted, jc) if receiver is not None else None
        )

    def _js_call(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        raw = call_name(node)
        if raw is None:
            return
        args = self._js_arg_taints(node, tainted, jc)
        if not args:
            return
        self._apply_csharp_out_writes(node, args, tainted, jc)
        if (sink := self._js_match_sink(raw, jc.flow.write_sinks, jc)) is not None:
            self._js_emit_sink_flows(node, sink, args, jc)
            return
        # A tainted write through a bound resource handle (issue #1204).
        if handles and self._emit_handle_write(raw, args, handles, jc):
            return
        callee = self._resolve(
            raw,
            jc.flow.module_qn,
            jc.flow.class_context,
            jc.flow.caller_qn,
            jc.flow.language,
            jc.flow.local_var_types,
            call_node=node,
        )
        if callee is None:
            # An UNRESOLVED call may still be a libc arg-shaped handle write
            # (`fwrite(x, 1, n, f)`, `fprintf(f, fmt, x)`). A call that DOES resolve to
            # a project function of the same name is analysed as that function above
            # -- not assumed to be libc (Greptile review, #1204).
            if jc.arg_handle_sinks:
                self._emit_arg_handle_write(raw, node, args, handles, jc)
            return
        self._js_emit_arg_edges(node, callee, args, jc)

    def _js_emit_sink_flows(
        self,
        node: Node,
        sink: IOSink,
        args: list[tuple[str, Taint | None]],
        jc: _JsCtx,
    ) -> None:
        dst_identity = literal_target(
            node,
            sink.target_arg,
            sink.target_kw,
            string_type=jc.descriptor.string_type,
            content_type=jc.descriptor.string_content_type,
            keyword_arg_type=jc.descriptor.keyword_arg_type,
            wrapper_type=jc.descriptor.argument_wrapper_type,
            template_type=jc.descriptor.template_string_type,
            substitution_type=jc.descriptor.template_substitution_type,
        )
        for _via, taint in args:
            if taint is None:
                continue
            for origin in taint.origins:
                self._emit_resource_flow(
                    origin, sink.kind, dst_identity, jc.flow.caller_qn
                )
            if taint.pending:
                self._deferred_resource_flows.append(
                    (taint.pending, sink.kind, dst_identity, jc.flow.caller_qn)
                )
            # A parameter reaching this sink is a parameter-to-sink summary
            # (issue #1169), composed at finalize against every call site
            # passing a tainted argument into this parameter.
            for pname in taint.params:
                self._param_sinks[(jc.flow.caller_qn, pname)].add(
                    (sink.kind, dst_identity)
                )

    def _js_emit_arg_edges(
        self,
        node: Node,
        callee: tuple[str, str],
        args: list[tuple[str, Taint | None]],
        jc: _JsCtx,
    ) -> None:
        for via, taint in args:
            if taint is not None:
                self._flow_arg_into_callee(taint, via, callee, node, jc.flow)

    def _lean_handle_binding(
        self, rhs: Node | None, handles: _HandleMap, jc: _JsCtx
    ) -> frozenset[HandleBinding]:
        # The resource handle(s) an RHS expression binds (issue #1204), threaded
        # set-valued so a wrapper around a branch-merged variable inherits every
        # handle it may hold. A Rust ctor arrives Result-wrapped (`File::create(p)?`,
        # `.unwrap()`); peel those (inert elsewhere). Resolves call-shaped ctors
        # (`os.Create`, `Files.newBufferedWriter`), `new`-shaped ctors with their
        # wrappers/identity-carriers (Java/C#), and a plain handle alias (`g = f`).
        if rhs is None:
            return frozenset()
        node = rust_unwrap_result(rhs)
        d = jc.descriptor
        if node.type == d.call_type:
            return self._lean_handle_from_call(node, jc)
        if d.new_expression_type is not None and node.type == d.new_expression_type:
            return self._lean_handle_from_new(node, handles, jc)
        if node.type == d.identifier_type and node.text is not None:
            # `g = f` aliases f's handle(s).
            return handles.get(node.text.decode(cs.ENCODING_UTF8), frozenset())
        return frozenset()

    def _lean_handle_from_call(
        self, node: Node, jc: _JsCtx
    ) -> frozenset[HandleBinding]:
        # A call-shaped ctor (`os.Create("out")`), shadow-aware and import-
        # normalised exactly like sink matching. A READ-only handle (`os.Open`) is
        # never a write sink, so it does not bind and a later `f.Write` emits nothing.
        raw = call_name(node)
        if raw is None:
            return frozenset()
        ctor = self._js_match_sink(raw, jc.handle_ctors, jc)
        if ctor is None or ctor.direction == IODirection.READ:
            return frozenset()
        return frozenset(
            {HandleBinding(ctor.kind, self._lean_ctor_identity(node, ctor, jc))}
        )

    def _lean_handle_from_new(
        self, node: Node, handles: _HandleMap, jc: _JsCtx
    ) -> frozenset[HandleBinding]:
        # A `new`-shaped handle (Java `new FileWriter("x")`, C# `new StreamWriter`).
        # A wrapper type delegates to arg0 (a nested ctor or a bound handle var);
        # a non-ctor identity-carrier (`new File("x")`) designates the resource under
        # a wrapper; a `handle_arg` ctor (`new SqlCommand(sql, conn)`) inherits the
        # bound handle at that argument. A READ-only handle never binds as a sink.
        d = jc.descriptor
        type_node = node.child_by_field_name(cs.TS_FIELD_TYPE)
        if type_node is None or type_node.text is None:
            return frozenset()
        type_name = type_node.text.decode(cs.ENCODING_UTF8)
        if type_name in jc.new_wrappers:
            inner = self._lean_handle_binding(
                positional_arg_node(node, 0, None), handles, jc
            )
            if inner:
                return inner
        ctor = jc.new_handle_ctors.get(type_name)
        if ctor is None:
            kind = jc.identity_new_types.get(type_name)
            if kind is None:
                return frozenset()
            return frozenset({HandleBinding(kind, self._lean_literal_arg0(node, jc))})
        if ctor.direction == IODirection.READ:
            return frozenset()
        if ctor.handle_arg is not None:
            inner = positional_arg_node(node, ctor.handle_arg, d.argument_wrapper_type)
            parent = self._lean_handle_binding(inner, handles, jc)
            # The bound handle at handle_arg may itself hold several resources after a
            # branch merge; inherit ALL of their identities (one edge each), not an
            # order-dependent single pick. <dynamic> when the argument is untracked.
            if not parent:
                return frozenset({HandleBinding(ctor.kind, DYNAMIC_TARGET)})
            return frozenset(HandleBinding(ctor.kind, p.identity) for p in parent)
        return frozenset(
            {HandleBinding(ctor.kind, self._lean_ctor_identity(node, ctor, jc))}
        )

    def _lean_ctor_identity(
        self, node: Node, ctor: HandleConstructor, jc: _JsCtx
    ) -> str:
        """Resolve the handle's resource identity: the constructor's literal
        target, or -- when that is a factory call / `new` identity-carrier one
        level down (`Files.newBufferedWriter(Path.of("cfg"))`,
        `new PrintWriter(new File("x"))`) -- the literal it carries."""
        d = jc.descriptor
        identity = literal_target(
            node,
            ctor.target_arg,
            ctor.target_kw,
            string_type=d.string_type,
            content_type=d.string_content_type,
            keyword_arg_type=d.keyword_arg_type,
            wrapper_type=d.argument_wrapper_type,
            template_type=d.template_string_type,
            substitution_type=d.template_substitution_type,
        )
        if identity != DYNAMIC_TARGET or ctor.target_arg != 0:
            return identity
        arg = positional_arg_node(node, 0, None)
        if arg is None:
            return identity
        if jc.identity_calls and arg.type == d.call_type:
            raw = call_name(arg)
            # A static import (`import static java.nio.file.Path.of`) spells the
            # factory bare (`of("cfg")`); resolve it through the import map to its
            # qualified form before the identity-call check, so the literal is still
            # recovered (Greptile review, #1204).
            # Membership is NOT shadow-aware (#1216, accepted limitation): a
            # same-class/inherited `of(..)` or a local nested `Path` class still
            # matches, mis-attributing a literal identity where `<dynamic>` would
            # be correct. Fixing it needs the full call resolver in this
            # deliberately lightweight path, for triggers that are valid but
            # uncommon Java (a shadowed static import, or a local nested class
            # reusing a well-known name).
            if raw is not None and (
                raw in jc.identity_calls
                or jc.flow.import_map.get(raw) in jc.identity_calls
            ):
                return self._lean_literal_arg0(arg, jc)
        if (
            jc.identity_new_types
            and d.new_expression_type is not None
            and arg.type == d.new_expression_type
        ):
            inner_type = arg.child_by_field_name(cs.TS_FIELD_TYPE)
            if (
                inner_type is not None
                and inner_type.text is not None
                and inner_type.text.decode(cs.ENCODING_UTF8) in jc.identity_new_types
            ):
                return self._lean_literal_arg0(arg, jc)
        return identity

    @staticmethod
    def _lean_literal_arg0(node: Node, jc: _JsCtx) -> str:
        d = jc.descriptor
        return literal_target(
            node,
            0,
            None,
            string_type=d.string_type,
            content_type=d.string_content_type,
            keyword_arg_type=d.keyword_arg_type,
            wrapper_type=d.argument_wrapper_type,
            template_type=d.template_string_type,
            substitution_type=d.template_substitution_type,
        )

    def _emit_handle_write(
        self,
        raw: str,
        args: list[tuple[str, Taint | None]],
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> bool:
        # A tainted write through a bound handle (`f.Write(secret)`) is a flow to
        # the handle's resource (issue #1204). Split the callee into receiver +
        # method; for EACH handle the receiver may hold (a name can hold different
        # handles on different branches), if the method WRITES (or is read/write
        # like a DB execute), route each tainted arg to that resource. Pure READ
        # methods are not sinks; untainted args emit nothing.
        recv, sep, method = raw.rpartition(jc.descriptor.handle_method_separator)
        if not sep:
            return False
        bindings = handles.get(recv)
        if not bindings:
            return False
        emitted = False
        for binding in bindings:
            direction = jc.handle_methods.get(binding.kind, {}).get(method)
            if direction is None or direction == IODirection.READ:
                continue
            emitted = True
            for _via, taint in args:
                if taint is not None:
                    self._emit_taint_to_sink(
                        taint, binding.kind, binding.identity, jc.flow.caller_qn
                    )
        return emitted

    def _emit_arg_handle_write(
        self,
        raw: str,
        node: Node,
        args: list[tuple[str, Taint | None]],
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> bool:
        # libc FILE* write: the handle rides an ARGUMENT (`fwrite(data, 1, n, f)`,
        # `fprintf(f, fmt, secret)`), not a receiver. Route the taint of every
        # NON-handle arg to the handle's resource. Only WRITE arg sinks are taint
        # destinations -- fread/fgets READ into a buffer, not a resource write.
        # Match through _js_match_sink so this path honours the SAME shadowing /
        # import rules as every other sink -- a local named `fwrite` is not the libc
        # symbol (CodeRabbit review, #1204).
        sink = self._js_match_sink(raw, jc.arg_handle_sinks, jc)
        if sink is None or sink.direction == IODirection.READ:
            return False
        arguments = node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
        arg_nodes = self._named_no_comments(arguments) if arguments is not None else []
        handle_text = (
            safe_decode_text(arg_nodes[sink.handle_arg])
            if sink.handle_arg < len(arg_nodes)
            else None
        )
        # The handle argument resolves to its resource(s): a bound handle (possibly
        # several after a branch merge), a pre-bound std stream (`fprintf(stderr,..)`),
        # or an untracked FILE* known only by signature (<dynamic>).
        targets = _arg_handle_targets(handle_text, handles)
        for index, (_via, taint) in enumerate(args):
            # Only the DATA payload flows to the file: `fwrite(buf, size, n, f)`
            # writes arg 0, so a tainted `size`/`n` is control metadata, not a leak.
            # data_args=None means every non-handle arg is payload (fprintf's format +
            # varargs).
            is_payload = (
                index in sink.data_args
                if sink.data_args is not None
                else index != sink.handle_arg
            )
            if not is_payload or taint is None:
                continue
            for kind, identity in targets:
                self._emit_taint_to_sink(taint, kind, identity, jc.flow.caller_qn)
        return True

    def _bind_lean_type_decl(self, node: Node, handles: _HandleMap, jc: _JsCtx) -> None:
        # C++ type-declaration handles: `std::ofstream out("x.txt")` (init_declarator
        # with an argument_list value) and the most-vexing-parse `std::ofstream
        # dyn(path)` (a function_declarator), each binding a FILE handle -- <dynamic>
        # when the identity is not a string literal (issue #1220). Mirrors io_access's
        # _bind_type_decl_handle, but writes the set-valued path-sensitive map.
        type_node = node.child_by_field_name(cs.TS_FIELD_TYPE)
        if type_node is None or type_node.text is None:
            return
        kind = jc.type_ctors.get(type_node.text.decode(cs.ENCODING_UTF8))
        if kind is None:
            return
        for child in node.named_children:
            if child.type == cs.TS_CPP_INIT_DECLARATOR:
                name = cpp_declarator_name(
                    child.child_by_field_name(cs.FIELD_DECLARATOR)
                )
                identity = self._first_string_arg(
                    child.child_by_field_name(cs.FIELD_VALUE), jc
                )
            elif child.type == cs.TS_CPP_FUNCTION_DECLARATOR:
                name = cpp_declarator_name(
                    child.child_by_field_name(cs.FIELD_DECLARATOR)
                )
                identity = DYNAMIC_TARGET
            else:
                continue
            if name is not None:
                handles[name] = frozenset({HandleBinding(kind, identity)})

    @staticmethod
    def _decl_type_is_handle(decl: Node | None, jc: _JsCtx) -> bool:
        # True when `decl` is a C++ declaration whose written type is a stream handle
        # constructor -- its init_declarator is bound by _bind_lean_type_decl, so the
        # normal declarator binding must skip it rather than pop the handle (#1220).
        if decl is None or decl.type != cs.TS_CPP_DECLARATION:
            return False
        type_node = decl.child_by_field_name(cs.TS_FIELD_TYPE)
        return (
            type_node is not None
            and type_node.text is not None
            and type_node.text.decode(cs.ENCODING_UTF8) in jc.type_ctors
        )

    @staticmethod
    def _first_string_arg(args: Node | None, jc: _JsCtx) -> str:
        # The first string-literal argument of a constructor's argument_list
        # (`std::ofstream in("x.txt", std::ios::binary)` -> x.txt).
        if args is None:
            return DYNAMIC_TARGET
        d = jc.descriptor
        for child in args.named_children:
            if child.type == d.string_type:
                return string_literal(child, d.string_type, d.string_content_type)
        return DYNAMIC_TARGET

    # --- Dart lean walk (issue #1173). Dart has no call-expression node: calls,
    # member reads and bindings are flat sibling `selector` chains, so it takes a
    # dedicated leaf path reusing the dart/utils.py reconstructors. ---

    def _dart_body_statements(self, caller_node: Node) -> list[Node]:
        # The captured Dart signature's sibling `function_body` -> its `block`'s
        # statements. A `program` (module-level) caller has no function body.
        body = dart_body_node(caller_node)
        if body is None:
            return []
        block = next(
            (c for c in body.named_children if c.type == cs.TS_DART_BLOCK), None
        )
        if block is not None:
            return list(block.named_children)
        # An expression-bodied declaration `=> expr` (function/method/getter) has no
        # block: the whole `function_body` is walked for the expression's call
        # effects and evaluated as the implicit return value (Greptile review, #1173).
        return [body]

    @staticmethod
    def _dart_selector_is_call(node: Node) -> bool:
        return node.type == cs.TS_DART_SELECTOR and any(
            c.type == cs.TS_DART_ARGUMENT_PART for c in node.named_children
        )

    def _apply_dart_leaf(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        # Dart leaf effects: a `var x = <chain>` / `x = <chain>` binding, a call
        # (a `selector` holding an `argument_part`), or a return.
        node_type = node.type
        if node_type in (
            cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION,
            cs.TS_DART_ASSIGNMENT_EXPRESSION,
        ):
            self._dart_bind(node, tainted, handles, jc)
        elif self._dart_selector_is_call(node):
            self._dart_call(node, tainted, handles, jc)
        elif node_type in (cs.TS_RETURN_STATEMENT, cs.TS_DART_FUNCTION_BODY):
            # `return expr;` and an arrow body `=> expr` both contribute the
            # expression's taint to the return summary (issue #1173).
            returned = self._dart_return_taint(node, tainted, jc)
            if returned is not None:
                self._acc_returns_taint = True
                self._acc_return_taint = _merge_taint(self._acc_return_taint, returned)

    def _dart_bind(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        name, rhs = dart_binding_name_and_rhs(node)
        if name is None:
            return
        taint, bindings = self._dart_rhs(rhs, tainted, handles, jc)
        if taint is not None:
            tainted[name] = taint
        else:
            tainted.pop(name, None)
        if bindings:
            handles[name] = bindings
        else:
            handles.pop(name, None)

    def _dart_rhs(
        self,
        rhs: list[Node],
        tainted: _TaintMap,
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> tuple[Taint | None, frozenset[HandleBinding]]:
        # The taint and/or handle a Dart binding RHS yields: a `Platform.environment`
        # member source, a `File(path)` handle constructor, a read-source call, a
        # project-callee return (pending), or a plain identifier alias.
        if not rhs:
            return None, frozenset()
        if len(rhs) == 1 and rhs[0].type in (
            cs.TS_DART_UNARY_EXPRESSION,
            cs.TS_DART_AWAIT_EXPRESSION,
        ):
            # `await Socket.connect(...)` wraps the chain one node deep per
            # level; the awaited (or negated) value carries the chain's taint
            # and handle, so unwrap and re-evaluate (issue #1224).
            inner = [c for c in rhs[0].named_children if c.type != cs.TS_COMMENT]
            return self._dart_rhs(inner, tainted, handles, jc)
        source = self._dart_member_source(rhs, jc)
        if source is not None:
            return Taint(frozenset({source}), frozenset()), frozenset()
        call_sel = next((n for n in rhs if self._dart_selector_is_call(n)), None)
        if call_sel is not None:
            raw = dart_call_name(call_sel)
            if raw is not None:
                return self._dart_call_rhs(call_sel, raw, handles, jc)
            return None, frozenset()
        if len(rhs) == 1:
            return self._dart_single_rhs(rhs[0], tainted, handles, jc)
        return None, frozenset()

    def _dart_single_rhs(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> tuple[Taint | None, frozenset[HandleBinding]]:
        if node.type == cs.TS_DART_IDENTIFIER and node.text:
            alias = node.text.decode(cs.ENCODING_UTF8)
            return tainted.get(alias), handles.get(alias, frozenset())
        if node.type == cs.TS_DART_STRING_LITERAL:
            return self._dart_interpolation_taint(node, tainted, jc), frozenset()
        return None, frozenset()

    def _dart_call_rhs(
        self, call_sel: Node, raw: str, handles: _HandleMap, jc: _JsCtx
    ) -> tuple[Taint | None, frozenset[HandleBinding]]:
        ctor = self._js_match_sink(raw, jc.handle_ctors, jc)
        if ctor is not None and ctor.direction != IODirection.READ:
            identity = dart_first_string_arg(call_sel, DYNAMIC_TARGET)
            return None, frozenset({HandleBinding(ctor.kind, identity)})
        read = self._js_match_sink(raw, jc.flow.read_sinks, jc)
        if read is not None:
            identity = (
                dart_first_string_arg(call_sel, DYNAMIC_TARGET)
                if read.target_arg == 0
                else DYNAMIC_TARGET
            )
            return (
                Taint(frozenset({HandleBinding(read.kind, identity)}), frozenset()),
                frozenset(),
            )
        handle_read = self._dart_handle_read_taint(raw, handles, jc)
        if handle_read is not None:
            return handle_read, frozenset()
        callee = self._resolve(
            raw,
            jc.flow.module_qn,
            jc.flow.class_context,
            jc.flow.caller_qn,
            jc.flow.language,
            jc.flow.local_var_types,
        )
        if callee is not None:
            self._return_edge_candidates.append(
                (callee[0], callee[1], jc.flow.caller_spec)
            )
            # Dart resolves a call's value here rather than through
            # _js_expr_taint, so it needs the same per-call pass-through
            # token to compose a helper's returned parameter (#1363).
            token = _passthrough_result_token(jc.flow.caller_qn, call_sel)
            return (
                Taint(frozenset(), frozenset({callee[1], token})),
                frozenset(),
            )
        return None, frozenset()

    def _dart_interpolation_taint(
        self, literal: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        # `'$k'` and `'${a.b}'` embed expressions inside the literal; shell
        # payloads are routinely built this way, so each substitution is
        # evaluated and the taints merged (issue #1224 review). The bare
        # `$k` form parses its name as identifier_dollar_escaped, which the
        # alias path does not recognise, so it is looked up by text.
        merged: Taint | None = None
        for child in literal.named_children:
            if child.type != cs.TS_DART_TEMPLATE_SUBSTITUTION:
                continue
            inner = [c for c in child.named_children if c.type != cs.TS_COMMENT]
            if (
                len(inner) == 1
                and inner[0].type == cs.TS_DART_IDENTIFIER_DOLLAR_ESCAPED
                and inner[0].text
            ):
                taint = tainted.get(inner[0].text.decode(cs.ENCODING_UTF8))
            else:
                taint, _ = self._dart_rhs(inner, tainted, {}, jc)
            if taint is not None:
                merged = taint if merged is None else _merge_taint(merged, taint)
        return merged

    def _dart_walk_read_callbacks(
        self,
        raw: str,
        selector: Node,
        tainted: _TaintMap,
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> None:
        # `s.listen((data) { ... })` delivers data FROM the handle's resource
        # into the callback parameter. The lean walk skips nested callable
        # bodies by design, so the callback block is walked here with a COPY
        # of the state whose parameters are seeded by the handle's bindings
        # (issue #1316); the copy keeps the seeding scoped to the lambda.
        recv, sep, method = raw.rpartition(jc.descriptor.handle_method_separator)
        if not sep:
            return
        origins = {
            binding
            for binding in handles.get(recv, frozenset())
            if jc.handle_methods.get(binding.kind, {}).get(method) == IODirection.READ
        }
        if not origins:
            return
        arguments = dart_arguments(selector)
        if arguments is None:
            return
        seed = Taint(frozenset(origins), frozenset())
        for arg in arguments.named_children:
            if arg.type != cs.TS_DART_ARGUMENT:
                continue
            fn = next(
                (
                    c
                    for c in arg.named_children
                    if c.type == cs.TS_DART_FUNCTION_EXPRESSION
                ),
                None,
            )
            if fn is not None:
                self._dart_walk_seeded_lambda(fn, seed, tainted, handles, jc)

    def _dart_walk_seeded_lambda(
        self,
        fn: Node,
        seed: Taint,
        tainted: _TaintMap,
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> None:
        names = self._dart_lambda_param_names(fn)
        inner = dict(tainted)
        inner_handles = dict(handles)
        added_locals = [n for n in names if n not in jc.local_names]
        for name in names:
            # The parameter SHADOWS every outer meaning of the name: a
            # same-named outer handle must not receive the callback's
            # calls, and a parameter named after a builtin sink must not
            # match it (review on #1317).
            inner[name] = seed
            inner_handles.pop(name, None)
            jc.local_names.add(name)
        try:
            state = _LeanState(taint=inner, handles=inner_handles)
            for stmt in self._dart_lambda_body_statements(fn):
                state = self._walk_flat_stmt(stmt, state, jc)
        finally:
            for name in added_locals:
                jc.local_names.discard(name)

    @staticmethod
    def _dart_lambda_param_names(fn: Node) -> list[str]:
        plist = next(
            (
                c
                for c in fn.named_children
                if c.type == cs.TS_DART_FORMAL_PARAMETER_LIST
            ),
            None,
        )
        if plist is None:
            return []
        # Optional-positional (`[data]`) and named (`{data}`) parameters sit
        # under wrapper nodes, so the list is walked recursively; a typed
        # parameter's NAME is its last identifier (`String data`), never the
        # type (review on #1317).
        names: list[str] = []
        stack = list(plist.named_children)
        while stack:
            node = stack.pop()
            if node.type == cs.TS_DART_FORMAL_PARAMETER:
                if (name := _dart_formal_parameter_name(node)) is not None:
                    names.append(name)
            elif node.type == cs.TS_DART_IDENTIFIER and node.text:
                names.append(node.text.decode(cs.ENCODING_UTF8))
            else:
                stack.extend(node.named_children)
        return names

    @staticmethod
    def _dart_lambda_body_statements(fn: Node) -> list[Node]:
        body = next(
            (
                c
                for c in fn.named_children
                if c.type == cs.TS_DART_FUNCTION_EXPRESSION_BODY
            ),
            None,
        )
        if body is None:
            return []
        block = next(
            (c for c in body.named_children if c.type == cs.TS_DART_BLOCK), None
        )
        if block is not None:
            return list(block.named_children)
        return [body]

    def _dart_handle_read_taint(
        self, raw: str, handles: _HandleMap, jc: _JsCtx
    ) -> Taint | None:
        # A read METHOD on a bound handle yields data FROM the resource
        # (`var d = f.readAsString()`), the read mirror of
        # `_emit_handle_write` (issue #1316). READ_WRITE methods count: a DB
        # execute's result is resource data too.
        recv, sep, method = raw.rpartition(jc.descriptor.handle_method_separator)
        if not sep:
            return None
        origins = {
            binding
            for binding in handles.get(recv, frozenset())
            if jc.handle_methods.get(binding.kind, {}).get(method)
            in (IODirection.READ, IODirection.READ_WRITE)
        }
        if not origins:
            return None
        return Taint(frozenset(origins), frozenset())

    def _dart_member_source(
        self, nodes: list[Node], jc: _JsCtx
    ) -> HandleBinding | None:
        # `Platform.environment['K']`: a bound member read. `dart_member_read_name`
        # on the `.environment` selector yields the prefix; the key comes from a
        # trailing `index_selector`'s string literal.
        for index, node in enumerate(nodes):
            if node.type != cs.TS_DART_SELECTOR:
                continue
            name = dart_member_read_name(node)
            if name is None:
                continue
            for prefix, kind in jc.member_reads:
                if name == prefix:
                    identity = self._dart_index_key(nodes[index + 1 :])
                    return HandleBinding(kind=kind, identity=identity)
        return None

    def _dart_index_key(self, following: list[Node]) -> str:
        # The string key inside a trailing `index_selector` (`['K']` -> `K`).
        for node in following:
            index_sel = self._find_dart_index_selector(node)
            if index_sel is not None:
                for child in index_sel.named_children:
                    if child.type == cs.TS_DART_STRING_LITERAL:
                        return dart_string_literal(child, DYNAMIC_TARGET)
        return DYNAMIC_TARGET

    @staticmethod
    def _find_dart_index_selector(node: Node) -> Node | None:
        if node.type == cs.TS_DART_INDEX_SELECTOR:
            return node
        for child in node.named_children:
            if child.type == cs.TS_DART_INDEX_SELECTOR:
                return child
            nested = FlowProcessor._find_dart_index_selector(child)
            if nested is not None:
                return nested
        return None

    def _dart_call(
        self, selector: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        raw = dart_call_name(selector)
        if raw is None:
            return
        args = self._dart_arg_taints(selector, tainted, jc)
        if (sink := self._js_match_sink(raw, jc.flow.write_sinks, jc)) is not None:
            dst = (
                dart_first_string_arg(selector, DYNAMIC_TARGET)
                if sink.target_arg == 0
                else DYNAMIC_TARGET
            )
            for taint in (t for _via, t in args if t is not None):
                self._emit_taint_to_sink(taint, sink.kind, dst, jc.flow.caller_qn)
            return
        if handles and self._emit_handle_write(raw, args, handles, jc):
            return
        self._dart_walk_read_callbacks(raw, selector, tainted, handles, jc)
        callee = self._resolve(
            raw,
            jc.flow.module_qn,
            jc.flow.class_context,
            jc.flow.caller_qn,
            jc.flow.language,
            jc.flow.local_var_types,
        )
        if callee is None:
            return
        for via, taint in args:
            if taint is not None:
                self._flow_arg_into_callee(taint, via, callee, selector, jc.flow)

    def _dart_arg_taints(
        self, selector: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> list[tuple[str, Taint | None]]:
        # A Dart call's arguments: positional `argument` wrappers (via `arg:<index>`)
        # and `named_argument` values (`sink(message: x)`, via `kw:<name>`). Each
        # argument is a full expression CHAIN (a bare identifier, a
        # `Platform.environment['K']` source, or a `src()` call), evaluated via
        # `_dart_rhs` so inline sources reach the sink too (issue #1173).
        arguments = dart_arguments(selector)
        if arguments is None:
            return []
        out: list[tuple[str, Taint | None]] = []
        positional = 0
        for arg in arguments.named_children:
            entry = self._dart_arg_via_chain(arg, positional)
            if arg.type == cs.TS_DART_ARGUMENT:
                positional += 1
            if entry is None:
                continue
            via, chain = entry
            taint, _ = self._dart_rhs(chain, tainted, {}, jc)
            if (
                taint is None
                and len(chain) == 1
                and chain[0].type == cs.TS_DART_LIST_LITERAL
            ):
                taint = self._dart_list_literal_taint(chain[0], tainted, jc)
            out.append((via, taint))
        return out

    def _dart_arg_via_chain(
        self, arg: Node, positional: int
    ) -> tuple[str, list[Node]] | None:
        if arg.type == cs.TS_DART_ARGUMENT:
            chain = [c for c in arg.named_children if c.type != cs.TS_COMMENT]
            return VIA_ARG_FORMAT.format(index=positional), chain
        if arg.type == cs.TS_DART_NAMED_ARGUMENT:
            name, chain = dart_named_arg(arg)
            if name is None:
                return None
            return VIA_KW_FORMAT.format(name=name), chain
        return None

    def _dart_list_literal_taint(
        self, literal: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        # A `Process.run('sh', ['-c', k])`-style call carries its payload
        # INSIDE a list literal; each element expression is evaluated on its
        # own so a tainted element taints the argument (issue #1224).
        merged: Taint | None = None
        for element in literal.named_children:
            if element.type == cs.TS_COMMENT:
                continue
            taint, _ = self._dart_rhs([element], tainted, {}, jc)
            if taint is not None:
                merged = taint if merged is None else _merge_taint(merged, taint)
        return merged

    def _dart_return_taint(
        self, node: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        # A Dart `return <chain>;` contributes the chain's taint to the summary.
        rhs = [c for c in node.named_children if c.type != cs.TS_COMMENT]
        # Dart spells a call as a SELECTOR chain, not the descriptor's call
        # node, so the shared hand-off recorder cannot recognise it; do the same
        # job with the Dart accessors (issue #1363).
        self._record_dart_return_handoff(rhs, tainted, jc)
        taint, _ = self._dart_rhs(rhs, tainted, {}, jc)
        return taint

    def _record_dart_return_handoff(
        self, rhs: list[Node], tainted: _TaintMap, jc: _JsCtx
    ) -> None:
        # `return inner(p);`: record which of this function's parameters the
        # returned call forwards, so the finalize closure can follow the chain.
        call_sel = next((n for n in rhs if self._dart_selector_is_call(n)), None)
        if call_sel is None:
            return
        raw = dart_call_name(call_sel)
        if raw is None:
            return
        callee = self._resolve(
            raw,
            jc.flow.module_qn,
            jc.flow.class_context,
            jc.flow.caller_qn,
            jc.flow.language,
            jc.flow.local_var_types,
        )
        if callee is None:
            return
        for via, taint in self._dart_arg_taints(call_sel, tainted, jc):
            if taint is None:
                continue
            for pname in taint.params:
                self._return_param_edges.append(
                    (jc.flow.caller_qn, pname, callee[1], via)
                )

    def _emit_taint_to_sink(
        self, taint: Taint, kind: ResourceKind, identity: str, caller_qn: str
    ) -> None:
        # A tainted value reaching a write sink: emit resolved origins now, defer
        # pending callee returns to the fixpoint (mirrors the _js_call write branch).
        for origin in taint.origins:
            self._emit_resource_flow(origin, kind, identity, caller_qn)
        if taint.pending:
            self._deferred_resource_flows.append(
                (taint.pending, kind, identity, caller_qn)
            )
        # A parameter reaching this macro/stream sink is a parameter-to-sink
        # summary (issue #1169), composed at finalize like the _js_call branch.
        for pname in taint.params:
            self._param_sinks[(caller_qn, pname)].add((kind, identity))

    def _flow_macro(self, node: Node, tainted: _TaintMap, jc: _JsCtx) -> None:
        # A Rust macro sink (`println!(secret)`) writes STDOUT (identity <dynamic>,
        # the arg is a format template). tree-sitter flattens the macro body to raw
        # tokens, so taint reaches it two ways: a tainted local as a bare identifier
        # token, or a read source inlined as a scoped call in the token stream.
        macro = node.child_by_field_name(cs.TS_RS_FIELD_MACRO)
        if macro is None or macro.text is None:
            return
        sink = self._js_match_sink(
            macro.text.decode(cs.ENCODING_UTF8), jc.flow.macro_sinks, jc
        )
        if sink is None:
            return
        for child in node.named_children:
            if child.type == cs.TS_RS_TOKEN_TREE:
                for taint in self._macro_arg_taints(child, tainted, jc):
                    self._emit_taint_to_sink(
                        taint, sink.kind, DYNAMIC_TARGET, jc.flow.caller_qn
                    )

    def _macro_arg_taints(
        self, token_tree: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> list[Taint]:
        out: list[Taint] = []
        # A tainted local reaching the macro args by name: either a bare identifier
        # token (`println!("{}", secret)`) or an inline format capture inside the
        # template string (`println!("{secret}")`, Rust 2021+), which has no
        # separate identifier token.
        named = self._bare_arg_identifiers(
            token_tree, jc.descriptor.identifier_type, cs.TS_RS_TOKEN_SCOPE
        ) | self._macro_format_captures(token_tree, jc)
        for name in named:
            taint = tainted.get(name)
            if taint is not None:
                out.append(taint)
        # A read source inlined as a scoped call (`std::env::var("X")`).
        for raw, args in iter_token_tree_calls(
            token_tree,
            cs.TS_RS_TOKEN_SCOPE,
            jc.descriptor.identifier_type,
            cs.TS_RS_TOKEN_TREE,
        ):
            sink = self._js_match_sink(raw, jc.flow.read_sinks, jc)
            if sink is None:
                continue
            identity = DYNAMIC_TARGET
            if sink.target_arg == 0:
                identity = first_token_arg_string(
                    args, jc.descriptor.string_type, jc.descriptor.string_content_type
                )
            out.append(
                Taint(
                    frozenset({HandleBinding(kind=sink.kind, identity=identity)}),
                    frozenset(),
                )
            )
        return out

    def _macro_format_captures(self, token_tree: Node, jc: _JsCtx) -> set[str]:
        # Names captured inline by the format template (the FIRST string literal in
        # the macro args), e.g. `println!("{secret} {x:?}")`. Only the first string
        # is the template; later string args are values, not templates.
        for child in token_tree.children:
            if child.type == jc.descriptor.string_type:
                content = string_literal(
                    child, jc.descriptor.string_type, jc.descriptor.string_content_type
                )
                if content == DYNAMIC_TARGET:
                    return set()
                return self._format_capture_names(content)
        return set()

    @staticmethod
    def _format_capture_names(template: str) -> set[str]:
        # Identifier names in `{name}` / `{name:spec}` placeholders of a Rust format
        # template. `{{`/`}}` are escaped braces; positional (`{}`, `{0}`) captures
        # reference no local, so only alphanumeric-identifier names are returned.
        out: set[str] = set()
        i, n = 0, len(template)
        while i < n:
            if template.startswith(("{{", "}}"), i):
                i += 2
                continue
            if template[i] != "{":
                i += 1
                continue
            close = template.find("}", i + 1)
            if close == -1:
                break
            name = template[i + 1 : close].split(":", 1)[0].strip()
            if _is_plain_identifier(name):
                out.add(name)
            i = close + 1
        return out

    @staticmethod
    def _bare_arg_identifiers(
        token_tree: Node, identifier_type: str, scope_separator: str
    ) -> set[str]:
        # Identifiers in a flattened macro body that are NOT a segment of a scoped
        # path: a path segment (`std`/`env`/`var` in `std::env::var`) is adjacent to
        # a `::` token, so it is excluded and a tainted local that happens to share a
        # segment name (a local `env`) is not confused with the path (over-taint P1).
        out: set[str] = set()
        stack = [token_tree]
        while stack:
            current = stack.pop()
            kids = current.children
            for i, child in enumerate(kids):
                if child.type == identifier_type and child.text:
                    prev_sep = i > 0 and kids[i - 1].type == scope_separator
                    next_sep = i + 1 < len(kids) and kids[i + 1].type == scope_separator
                    if not prev_sep and not next_sep:
                        out.add(child.text.decode(cs.ENCODING_UTF8))
                elif child.type == cs.TS_RS_TOKEN_TREE:
                    stack.append(child)
        return out

    def _flow_keyword_write(self, node: Node, tainted: _TaintMap, jc: _JsCtx) -> None:
        # A keyword output construct (PHP `echo $a, $b;` / `print $x`) writes each
        # operand to STDOUT with no callee name (issue #1174). `echo` takes several
        # operands wrapped in a `sequence_expression`; `print` a single operand.
        for child in node.named_children:
            if child.type == cs.TS_COMMENT:
                continue
            operands = (
                child.named_children
                if child.type == cs.TS_PHP_SEQUENCE_EXPRESSION
                else (child,)
            )
            for operand in operands:
                taint = self._js_expr_taint(operand, tainted, jc)
                if taint is not None:
                    self._emit_taint_to_sink(
                        taint, ResourceKind.STDOUT, DYNAMIC_TARGET, jc.flow.caller_qn
                    )

    def _flow_stream(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        # A C++ stream sink (`std::cout << a << b`) nests left-associatively. Act
        # only at the TOP of the `<<` chain, walk the `left` spine to the base
        # operand; if it is a stream sink (cout/cerr) OR a bound file handle
        # (`out << x` on a std::ofstream, issue #1220), flow the taint of every
        # inserted operand to that resource. A non-stream base (arithmetic `x << 2`)
        # misses.
        d = jc.descriptor
        if not self._is_stream_insertion(node, d):
            return
        parent = node.parent
        if parent is not None and self._is_stream_insertion(parent, d):
            return
        chain = self._stream_chain(node, d)
        if chain is None:
            return
        base_text, operands = chain
        targets = self._stream_targets(base_text, handles, jc)
        if not targets:
            return
        for operand in operands:
            taint = self._js_expr_taint(operand, tainted, jc)
            if taint is not None:
                for kind, identity in targets:
                    self._emit_taint_to_sink(taint, kind, identity, jc.flow.caller_qn)

    def _stream_chain(
        self, node: Node, descriptor: LanguageDescriptor
    ) -> tuple[str, list[Node]] | None:
        # Walk the `<<` chain's left spine: (base operand text, the inserted
        # operands); None when the spine breaks or the base has no text.
        operands: list[Node] = []
        base = node
        while self._is_stream_insertion(base, descriptor):
            right = base.child_by_field_name(cs.FIELD_RIGHT)
            if right is not None:
                operands.append(right)
            left = base.child_by_field_name(cs.FIELD_LEFT)
            if left is None:
                return None
            base = left
        if base.text is None:
            return None
        return base.text.decode(cs.ENCODING_UTF8), operands

    def _stream_targets(
        self, base_text: str, handles: _HandleMap, jc: _JsCtx
    ) -> list[tuple[ResourceKind, str]]:
        # cout/cerr write STDOUT/STDERR with no concrete resource; a bound handle
        # base carries its file's identity (possibly several after a branch merge).
        sink = self._js_match_sink(base_text, jc.flow.stream_sinks, jc)
        if sink is not None:
            return [(sink.kind, DYNAMIC_TARGET)]
        return [(b.kind, b.identity) for b in handles.get(base_text, ())]

    @staticmethod
    def _is_stream_insertion(node: Node, descriptor: LanguageDescriptor) -> bool:
        # A binary_expression whose `operator` field is the stream-insertion token.
        if (
            descriptor.stream_sink_type is None
            or node.type != descriptor.stream_sink_type
        ):
            return False
        operator = node.child_by_field_name(cs.FIELD_OPERATOR)
        return (
            operator is not None
            and operator.text is not None
            and operator.text.decode(cs.ENCODING_UTF8)
            == descriptor.stream_sink_operator
        )

    def _js_arg_taints(
        self, node: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> list[tuple[str, Taint | None]]:
        args = node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
        if args is None:
            return []
        out: list[tuple[str, Taint | None]] = []
        # Comments are named children; exclude them so arg positions stay correct.
        # C# wraps each arg in an `argument` node, so unwrap to the real
        # expression before reading its taint (no-op for the bare-arg grammars).
        wrapper = jc.descriptor.argument_wrapper_type
        semantic = self._csharp_arg_symbols(node, jc)
        for index, child in enumerate(self._named_no_comments(args)):
            taint = self._js_expr_taint(unwrap_argument(child, wrapper), tainted, jc)
            # Roslyn proved which locals reach this argument (issue #1187):
            # union their taint with the syntactic reading, so a builder
            # chain, cast, or conditional the walker cannot thread still
            # propagates. Additive only -- never removes a lexical edge.
            for symbol in semantic.get(index, ()):  # type: ignore[union-attr]
                taint = _merge_optional_taints(taint, tainted.get(symbol))
            out.append((VIA_ARG_FORMAT.format(index=index), taint))
        return out

    def _csharp_bind_symbols(self, node: Node, name: str, jc: _JsCtx) -> frozenset[str]:
        # The bind-flow fact for THIS declarator, matched on its name token;
        # empty for every other language and whenever the frontend is off.
        flows = self._resolver.type_inference.csharp_bind_flows
        if not flows or jc.flow.language != cs.SupportedLanguage.CSHARP:
            return frozenset()
        name_node = self._csharp_declarator_name_node(node, name)
        if name_node is None:
            return frozenset()
        key = call_site_key(
            name_node,
            name,
            jc.flow.module_qn,
            self._resolver.type_inference.module_qn_to_file_path,
            self._resolver.type_inference.repo_path,
        )
        return flows.get(key, frozenset()) if key is not None else frozenset()

    @staticmethod
    def _csharp_declarator_name_node(node: Node, name: str) -> Node | None:
        candidate = node.child_by_field_name(cs.TS_FIELD_NAME)
        if (
            candidate is not None
            and candidate.text
            and candidate.text.decode(cs.ENCODING_UTF8) == name
        ):
            return candidate
        for child in node.named_children:
            if (
                child.type == cs.TS_CSHARP_IDENTIFIER
                and child.text
                and child.text.decode(cs.ENCODING_UTF8) == name
            ):
                return child
        return None

    def _apply_csharp_out_writes(
        self,
        node: Node,
        args: list[tuple[str, Taint | None]],
        tainted: _TaintMap,
        jc: _JsCtx,
    ) -> None:
        # Roslyn proved the callee writes these locals through `out`/`ref`
        # parameters (issue #1187), so each receives what the call was GIVEN:
        # `TryParse(raw, out var n)` makes n carry raw's taint. Without this the
        # written variable looks untouched and a sink fed from it has no edge.
        # Additive only, and the written argument's own prior taint is excluded
        # so a variable cannot reinforce itself.
        writes = self._csharp_out_write_symbols(node, jc)
        if not writes:
            return
        inputs: Taint | None = None
        for index, (_via, taint) in enumerate(args):
            if index in writes:
                continue
            inputs = _merge_optional_taints(inputs, taint)
        # An extension method called in receiver style (`token.Fill(ref sink)`)
        # takes its source from the RECEIVER, which is not in the argument list
        # at all; for an ordinary instance call the receiver is usually clean
        # and contributes nothing.
        inputs = _merge_optional_taints(
            inputs, self._js_receiver_taint(node, tainted, jc)
        )
        if inputs is None:
            return
        for symbol in writes.values():
            if (
                merged := _merge_optional_taints(tainted.get(symbol), inputs)
            ) is not None:
                tainted[symbol] = merged

    def _js_receiver_taint(
        self, node: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        func = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if func is None:
            return None
        receiver = func.child_by_field_name(jc.descriptor.object_field)
        return None if receiver is None else self._js_expr_taint(receiver, tainted, jc)

    def _csharp_out_write_symbols(self, node: Node, jc: _JsCtx) -> dict[int, str]:
        writes = self._resolver.type_inference.csharp_out_writes
        if not writes or jc.flow.language != cs.SupportedLanguage.CSHARP:
            return {}
        name_node = self._csharp_callee_name_node(node)
        if name_node is None or not name_node.text:
            return {}
        key = call_site_key(
            name_node,
            name_node.text.decode(cs.ENCODING_UTF8),
            jc.flow.module_qn,
            self._resolver.type_inference.module_qn_to_file_path,
            self._resolver.type_inference.repo_path,
        )
        return writes.get(key, {}) if key is not None else {}

    def _csharp_arg_symbols(self, node: Node, jc: _JsCtx) -> dict[int, frozenset[str]]:
        # The Roslyn argument-flow facts for THIS call site, keyed exactly
        # like the call facts; empty for every other language and whenever
        # the frontend is off.
        flows = self._resolver.type_inference.csharp_arg_flows
        if not flows or jc.flow.language != cs.SupportedLanguage.CSHARP:
            return {}
        name_node = self._csharp_callee_name_node(node)
        if name_node is None or not name_node.text:
            return {}
        key = call_site_key(
            name_node,
            name_node.text.decode(cs.ENCODING_UTF8),
            jc.flow.module_qn,
            self._resolver.type_inference.module_qn_to_file_path,
            self._resolver.type_inference.repo_path,
        )
        return flows.get(key, {}) if key is not None else {}

    @classmethod
    def _csharp_callee_name_node(cls, call_node: Node) -> Node | None:
        # The callee NAME token, mirroring the Roslyn tool's CalleeNameToken
        # arm for arm: member access and member binding (`c?.Handle(x)`) take
        # their `name`, and a generic name (`Method<T>(x)`) reduces to its
        # bare identifier -- otherwise the keys would never match and those
        # call sites would silently lose their facts.
        return cls._csharp_name_token(
            call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        )

    @classmethod
    def _csharp_name_token(cls, node: Node | None) -> Node | None:
        if node is None:
            return None
        if node.type in (
            cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION,
            cs.TS_CSHARP_MEMBER_BINDING_EXPRESSION,
        ):
            named = node.child_by_field_name(cs.TS_CSHARP_FIELD_NAME)
            if named is None:
                # member_binding_expression exposes its name as the sole
                # named child in some grammar versions.
                named = next(iter(node.named_children), None)
            return cls._csharp_name_token(named)
        if node.type == cs.TS_CSHARP_CONDITIONAL_ACCESS_EXPRESSION:
            # `c?.Handle(x)`: the invoked name lives in the trailing
            # member_binding_expression, not in a named field.
            return cls._csharp_name_token(
                next(
                    (
                        child
                        for child in node.named_children
                        if child.type == cs.TS_CSHARP_MEMBER_BINDING_EXPRESSION
                    ),
                    None,
                )
            )
        if node.type == cs.TS_CSHARP_GENERIC_NAME:
            return next(
                (
                    child
                    for child in node.named_children
                    if child.type == cs.TS_CSHARP_IDENTIFIER
                ),
                None,
            )
        return node

    def _js_return_taint(
        self, node: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        # A return carries the taint of any returned value: JS `return expr` is a
        # direct child, Go `return expr` wraps it in an expression_list (and
        # `return a, b` several); union the taint over every returned value.
        result: Taint | None = None
        for expr in self._lean_return_values(node):
            self._record_lean_return_handoff(expr, tainted, jc)
            taint = self._js_expr_taint(expr, tainted, jc)
            if taint is not None:
                result = taint if result is None else _merge_taint(result, taint)
        return result

    def _record_lean_return_handoff(
        self, expr: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> None:
        # `return other(p)`: record that each of THIS function's parameters
        # appearing in the returned call reaches its return through that callee,
        # so a wrapper of a wrapper resolves (issue #1363). The Python walk has
        # recorded this hand-off since #1168; without it the lean closure had
        # only direct `return v` and every chain ended one hop in.
        #
        # Params-only, never the deferred-candidate lists: the VALUE side of the
        # returned call is already handled by _js_expr_taint on the same node.
        # `return (inner(p))` and `return await inner(p)` are the same hand-off
        # wearing a wrapper, so unwrap exactly what _js_expr_taint unwraps
        # before testing for a call; otherwise the chain silently stops at a
        # pair of parentheses.
        while expr.type in (
            cs.TS_AWAIT_EXPRESSION,
            cs.TS_PARENTHESIZED_EXPRESSION,
        ):
            inner = self._js_first_expr(expr)
            if inner is None:
                return
            expr = inner
        if expr.type != jc.descriptor.call_type:
            return
        raw = call_name(expr)
        if raw is None:
            return
        callee = self._resolve(
            raw,
            jc.flow.module_qn,
            jc.flow.class_context,
            jc.flow.caller_qn,
            jc.flow.language,
            jc.flow.local_var_types,
            call_node=expr,
        )
        if callee is None:
            return
        for via, taint in self._js_arg_taints(expr, tainted, jc):
            if taint is None:
                continue
            for pname in taint.params:
                self._return_param_edges.append(
                    (jc.flow.caller_qn, pname, callee[1], via)
                )

    @staticmethod
    def _lean_return_values(node: Node) -> list[Node]:
        out: list[Node] = []
        for child in node.named_children:
            if child.type == cs.TS_COMMENT:
                continue
            if child.type == cs.TS_GO_EXPRESSION_LIST:
                out.extend(c for c in child.named_children if c.type != cs.TS_COMMENT)
            else:
                out.append(child)
        return out

    @staticmethod
    def _named_no_comments(node: Node) -> list[Node]:
        return [c for c in node.named_children if c.type != cs.TS_COMMENT]

    @staticmethod
    def _js_first_expr(node: Node) -> Node | None:
        # The first meaningful sub-expression, skipping comment named children.
        for child in node.named_children:
            if child.type != cs.TS_COMMENT:
                return child
        return None

    def _js_member_source(self, node: Node, jc: _JsCtx) -> HandleBinding | None:
        obj = node.child_by_field_name(jc.descriptor.object_field)
        if obj is None and node.type == jc.descriptor.subscript_type:
            # PHP `$_ENV["K"]` is a FIELDLESS subscript: the indexed object is the
            # first named child (issue #1174). Guarded so field-based grammars
            # (JS/Java/…) never take this path.
            obj = next(
                (c for c in node.named_children if c.type != cs.TS_COMMENT), None
            )
        if obj is None or obj.text is None:
            return None
        obj_text = obj.text.decode(cs.ENCODING_UTF8)
        if (
            jc.env_aliases is not None
            and (alias_kind := jc.env_aliases.kind_of(obj)) is not None
        ):
            # `env.KEY` where `const env = process.env` (issue #2753).
            return HandleBinding(
                kind=alias_kind, identity=self._js_member_identity(node, jc)
            )
        for prefix, kind in jc.member_reads:
            if obj_text != prefix:
                continue
            head = prefix.partition(cs.SEPARATOR_DOT)[0]
            if head in jc.local_names or self._js_import_shadowed(head, jc):
                return None
            return HandleBinding(kind=kind, identity=self._js_member_identity(node, jc))
        return None

    def _js_member_identity(self, node: Node, jc: _JsCtx) -> str:
        d = jc.descriptor
        if node.type == d.member_expression_type:
            prop = node.child_by_field_name(d.property_field)
            if prop is not None and prop.text is not None:
                return prop.text.decode(cs.ENCODING_UTF8)
            return DYNAMIC_TARGET
        index = node.child_by_field_name(d.subscript_index_field)
        if index is None:
            # Fieldless subscript (PHP `$_ENV["K"]`): the key is the first
            # string-literal child.
            index = next(
                (c for c in node.named_children if c.type == d.string_type), None
            )
        if index is not None and index.type == d.string_type:
            return string_literal(index, d.string_type, d.string_content_type)
        return DYNAMIC_TARGET

    def _js_read_source(self, node: Node, raw: str, jc: _JsCtx) -> HandleBinding | None:
        sink = self._js_match_sink(raw, jc.flow.read_sinks, jc)
        if sink is None:
            return None
        # `fsp.open(p, "w")` opens for writing only, so nothing is read from
        # the file to flow on (#2775 review).
        if (
            sink.mode_arg is not None
            and mode_direction(node, sink, jc.descriptor) == IODirection.WRITE
        ):
            return None
        identity = literal_target(
            node,
            sink.target_arg,
            sink.target_kw,
            string_type=jc.descriptor.string_type,
            content_type=jc.descriptor.string_content_type,
            keyword_arg_type=jc.descriptor.keyword_arg_type,
            wrapper_type=jc.descriptor.argument_wrapper_type,
            template_type=jc.descriptor.template_string_type,
            substitution_type=jc.descriptor.template_substitution_type,
        )
        return HandleBinding(kind=sink.kind, identity=identity)

    @staticmethod
    def _js_match_sink[T](raw: str, sink_map: dict[str, T], jc: _JsCtx) -> T | None:
        # Same shadow-aware matching as io_access: a locally-bound name is not
        # the builtin; the import-normalised name matches first (so an aliased
        # builtin resolves), then the raw dotted name only when its head resolves
        # to the genuine module (node:/require/ESM), never a shadowing local module.
        # Rust (scope_separator="::") keys sinks under the full `std::` form: expand
        # the head through the import map on `::` (`use std::env; env::var` ->
        # `std::env::var`; a fully-qualified `std::env::var` has an unimported `std`
        # head and stays as-is); a head bound to a local name is shadowed.
        if jc.descriptor.case_insensitive_call_names:
            # PHP function names are case-insensitive (`GETENV` == `getenv`); the
            # registry keys are lowercase (issue #1174).
            raw = raw.lower()
        scope_sep = jc.descriptor.scope_separator
        if scope_sep is not None:
            scoped_head, _, scoped_rest = raw.partition(scope_sep)
            if scoped_head in jc.local_names:
                return None
            base = jc.flow.import_map.get(scoped_head)
            if base is not None:
                raw = f"{base}{scope_sep}{scoped_rest}" if scoped_rest else base
            return sink_map.get(raw)
        head, sep, _ = raw.partition(cs.SEPARATOR_DOT)
        if (head if sep else raw) in jc.local_names:
            return None
        if (sink := match_normalised(raw, jc.flow.import_map, sink_map)) is not None:
            return sink
        if not sep or not head_is_genuine_module(jc.flow.import_map.get(head), head):
            return None
        return sink_map.get(raw)

    @staticmethod
    def _js_import_shadowed(head: str, jc: _JsCtx) -> bool:
        return not head_is_genuine_module(jc.flow.import_map.get(head), head)

    def _js_local_names(
        self,
        caller_node: Node,
        descriptor: LanguageDescriptor,
        language: cs.SupportedLanguage,
    ) -> set[str]:
        # The shadow set seed: always the caller's parameters (in scope for the
        # whole body in every grammar). For hoisted-declaration languages (JS/TS)
        # also every declarator/function name in the body up front, since those
        # shadow function-wide. Go declarations are NOT hoisted, so they are added
        # to the live set during the walk (see _lean_bind) rather than seeded here.
        # A `const fs = require('fs')` declarator is an import alias (the genuine
        # module), so it is NOT a shadow; a local `const fs = {}` IS one.
        names: set[str] = set()
        params = caller_node.child_by_field_name(descriptor.params_field)
        if params is not None:
            for child in params.named_children:
                self._js_binding_names(child, descriptor, names)
        if language not in _HOISTED_DECL_LANGS:
            return names
        body = caller_node.child_by_field_name(cs.FIELD_BODY)
        stack = list((body or caller_node).named_children)
        while stack:
            node = stack.pop()
            if node.type in descriptor.nested_scope_types:
                name = node.child_by_field_name(cs.TS_FIELD_NAME)
                if name is not None and name.text:
                    names.add(name.text.decode(cs.ENCODING_UTF8))
                continue
            if (
                node.type == descriptor.declarator_type
                and not is_require_alias(node, descriptor.call_type)
                and (name := node.child_by_field_name(cs.TS_FIELD_NAME)) is not None
            ):
                self._js_binding_names(name, descriptor, names)
            stack.extend(node.named_children)
        return names

    def _js_binding_names(
        self, node: Node, descriptor: LanguageDescriptor, out: set[str]
    ) -> None:
        # The names a binding target introduces: a plain identifier, a TS
        # required/optional parameter wrapper (its `pattern`), a default
        # (assignment_pattern left), a destructuring pattern's leaves, or a Go
        # expression_list / `parameter_declaration` (`os Config`).
        if node.type in (
            descriptor.identifier_type,
            cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN,
        ):
            if node.text:
                out.add(node.text.decode(cs.ENCODING_UTF8))
            return
        for child in self._js_binding_children(node):
            self._js_binding_names(child, descriptor, out)

    def _js_binding_children(self, node: Node) -> list[Node]:
        # The sub-targets a non-identifier binding target delegates to.
        node_type = node.type
        if node_type == cs.TS_PAIR_PATTERN:
            value = node.child_by_field_name(cs.FIELD_VALUE)
            return [value] if value is not None else []
        if node_type in (cs.TS_REQUIRED_PARAMETER, cs.TS_OPTIONAL_PARAMETER):
            pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
            return [pattern] if pattern is not None else []
        if node_type == cs.TS_ASSIGNMENT_PATTERN:
            left = node.child_by_field_name(cs.FIELD_LEFT) or self._js_first_expr(node)
            return [left] if left is not None else []
        if node_type == cs.TS_GO_PARAMETER_DECLARATION:
            return list(node.children_by_field_name(cs.TS_FIELD_NAME))
        if node_type in (
            cs.TS_OBJECT_PATTERN,
            cs.TS_ARRAY_PATTERN,
            cs.TS_REST_PATTERN,
            cs.TS_GO_EXPRESSION_LIST,
        ):
            return list(node.named_children)
        return []

    @staticmethod
    def _merge(states: list[_TaintMap]) -> _TaintMap:
        # MAY union across branches: a variable is tainted after the join if it
        # is tainted on ANY incoming path; its origins/pending are the union of
        # those from the paths where it is tainted. A variable absent from every
        # branch (killed/never tainted on all paths) stays absent.
        out: _TaintMap = {}
        for state in states:
            for var, taint in state.items():
                existing = out.get(var)
                out[var] = _merge_taint(existing, taint) if existing else taint
        return out

    @staticmethod
    def _merge_lean(states: list[_LeanState]) -> _LeanState:
        # MAY union of both maps across branches (issue #1204). Taint reuses
        # _merge; handles union per name, so a variable that may hold either of
        # two handles on different paths writes to BOTH at a later method call.
        handles: _HandleMap = {}
        for s in states:
            for name, bindings in s.handles.items():
                existing = handles.get(name)
                handles[name] = existing | bindings if existing else bindings
        return _LeanState(FlowProcessor._merge([s.taint for s in states]), handles)

    def _walk_stmt(self, node: Node, state: _TaintMap, ctx: _FlowCtx) -> _TaintMap:
        # Any node but the constructs _walk_py_construct takes descends into
        # its children in source order, off an explicit stack: a generated
        # `a or b or ...` nests one node per term (issue #3819). An `if`, and a
        # conditional expression, pauses the walk there, as in
        # _walk_flat_stmt, so nested ifs and a chain of `a if c else b` take
        # no frame each either (PR #3827 review).
        pending = [node]
        paused: _PausedWalks[_TaintMap] = []
        while True:
            while pending:
                current = pending.pop()
                node_type = current.type
                if node_type == cs.TS_PY_IF_STATEMENT:
                    paused.append((pending, self._py_if_steps(current, state)))
                    pending, state = _resume_if(paused, None)
                elif node_type == cs.TS_PY_CONDITIONAL_EXPRESSION:
                    steps = self._py_conditional_steps(current, state)
                    paused.append((pending, steps))
                    pending, state = _resume_if(paused, None)
                elif (
                    walked := self._walk_py_construct(current, node_type, state, ctx)
                ) is not None:
                    state = walked
                else:
                    pending.extend(reversed(current.children))
            if not paused:
                return state
            pending, state = _resume_if(paused, state)

    def _walk_py_construct(
        self, node: Node, node_type: str, state: _TaintMap, ctx: _FlowCtx
    ) -> _TaintMap | None:
        # The state after a node other than an `if` the Python walk handles
        # itself; None for any other node, whose children the caller walks.
        if node_type in PY_SCOPE_BOUNDARIES:
            return self._walk_py_definition_header(node, state, ctx)
        if node_type in (cs.TS_PY_FOR_STATEMENT, cs.TS_PY_WHILE_STATEMENT):
            return self._walk_loop(node, state, ctx)
        if node_type == cs.TS_PY_TRY_STATEMENT:
            return self._walk_try(node, state, ctx)
        if node_type == cs.TS_PY_MATCH_STATEMENT:
            return self._walk_py_match(node, state, ctx)
        if node_type == cs.TS_PY_ASSIGNMENT:
            return self._walk_py_assignment(node, state, ctx)
        if node_type == cs.TS_PY_AS_PATTERN:
            return self._walk_py_as_pattern(node, state, ctx)
        if node_type == cs.TS_PY_NAMED_EXPRESSION:
            return self._walk_py_named_expression(node, state, ctx)
        if node_type in _PY_COMPREHENSIONS:
            return self._walk_py_comprehension(node, state, ctx)
        if node_type == cs.TS_PY_IDENTIFIER:
            return self._record_py_read(node, state)
        if node_type == cs.TS_PY_TYPE:
            return self._walk_py_annotation(node, state, ctx)
        if node_type in _PY_USES_AFTER_OPERANDS:
            return self._walk_py_use(node, state, ctx)
        return None

    def _walk_py_as_pattern(
        self, node: Node, state: _TaintMap, ctx: _FlowCtx
    ) -> _TaintMap:
        # `with open(p) as f:` binds `f` to the handle once the call ran
        # (issue #2751).
        for child in node.children:
            state = self._walk_stmt(child, state, ctx)
        self._bind_py_handle(node, state, ctx)
        return state

    def _walk_py_definition_header(
        self, node: Node, state: _TaintMap, ctx: _FlowCtx
    ) -> _TaintMap:
        # Nested def/class: only its header executes in this scope. Record any
        # enclosing taint its body captures BEFORE walking the header, using
        # the def-site state (issue #1197); the body is left to its own pass.
        self._record_captures(node, state, ctx)
        for header in definition_header_nodes(node):
            state = self._walk_stmt(header, state, ctx)
        return state

    def _record_py_read(self, node: Node, state: _TaintMap) -> _TaintMap:
        if self._py_reads is not None and node.text is not None:
            self._py_reads[node.id] = state.get(node.text.decode(cs.ENCODING_UTF8))
        return state

    def _walk_py_annotation(
        self, node: Node, state: _TaintMap, ctx: _FlowCtx
    ) -> _TaintMap:
        if not _py_annotation_runs(node, ctx.py_annotations_deferred):
            return state
        for child in node.children:
            state = self._walk_stmt(child, state, ctx)
        return state

    def _py_begin_reads(self) -> bool:
        # Start recording what each name holds as the walk reaches it, unless
        # an enclosing value already does; True when this caller must stop it.
        if self._py_reads is not None:
            return False
        self._py_reads = {}
        return True

    def _walk_py_use(self, node: Node, state: _TaintMap, ctx: _FlowCtx) -> _TaintMap:
        # A call, a return and `x += value` use their operands only after all
        # of them ran, nested calls and walrus bindings included (bot review
        # on PR #2764): `print(len(t := secret()), t)` prints the secret and
        # `print((t := "safe"), t)` does not.
        owner = self._py_begin_reads()
        try:
            for child in node.children:
                state = self._walk_stmt(child, state, ctx)
            if node.type == cs.TS_PY_CALL:
                self._apply_call(node, state, ctx)
            elif node.type == cs.TS_PY_AUGMENTED_ASSIGNMENT:
                self._apply_augmented_assignment(node, state, ctx)
            else:
                self._apply_return(node, state, ctx)
        finally:
            if owner:
                self._py_reads = None
        return state

    def _apply_return(self, node: Node, state: _TaintMap, ctx: _FlowCtx) -> None:
        # Process every return: each `return callee()` emits its own
        # callee->caller edge, and the body's returned-source set is the
        # UNION over all returns (any branch), so branches returning
        # DIFFERENT tainted sources each carry to callers of this function.
        returned = self._return_taint_source(node, state, ctx)
        if returned is not None:
            self._acc_returns_taint = True
            self._acc_return_taint = _merge_taint(self._acc_return_taint, returned)

    def _py_conditional_steps(
        self, node: Node, state: _TaintMap
    ) -> _IfSteps[_TaintMap]:
        # `a if c else b` runs `c` first and then one arm (bot review on PR
        # #2764): the result of `t if (t := secret()) else ""` reads what the
        # condition bound. Each arm is walked from a copy and the two are
        # merged; each walk is a step _walk_stmt takes on its own stack.
        values = [c for c in node.named_children if c.type != cs.TS_COMMENT]
        if len(values) != 3:
            for child in node.children:
                state = yield child, state
            return state
        consequence, condition, alternative = values
        state = yield condition, state
        consequence_exit = yield consequence, dict(state)
        alternative_exit = yield alternative, dict(state)
        return self._merge([consequence_exit, alternative_exit])

    def _walk_py_comprehension(
        self, node: Node, state: _TaintMap, ctx: _FlowCtx
    ) -> _TaintMap:
        # A comprehension runs its clauses before its body, which reads what
        # they bound (`[t for c in s if (t := c)]`).
        body = node.child_by_field_name(cs.FIELD_BODY)
        # Its `for f in buffers` hides the handle an outer `f` holds from
        # what runs after that clause (Greptile, PR #2770).
        hidden: _TaintMap = {}
        self._py_hidden_handles.append(hidden)
        try:
            for child in node.children:
                if body is None or child.id != body.id:
                    state = self._walk_stmt(child, state, ctx)
                if child.type == cs.TS_PY_FOR_IN_CLAUSE:
                    _py_hide_handles(child, state, hidden)
            if body is not None:
                state = self._walk_stmt(body, state, ctx)
        finally:
            self._py_hidden_handles.pop()
        state.update(hidden)
        return state

    def _py_read(self, node: Node, name: str, tainted: _TaintMap) -> Taint | None:
        # What the identifier `node` holds where Python reads it: what the
        # walk recorded while evaluating its value in order, else `tainted`.
        reads = self._py_reads
        if reads is not None and name not in self._py_shadowed and node.id in reads:
            return reads[node.id]
        return tainted.get(name)

    @contextmanager
    def _py_comprehension_locals(self, names: frozenset[str]) -> Generator[None]:
        # A comprehension's loop variables are its own, so their reads come
        # from its scope; every other name keeps what the walk recorded where
        # the comprehension runs (bot review on PR #2764): in `out, _ = [c
        # for c in s], (s := "")` the iterable still reads the secret.
        shadowed = self._py_shadowed
        self._py_shadowed = shadowed | names
        try:
            yield
        finally:
            self._py_shadowed = shadowed

    def _walk_py_match(self, node: Node, state: _TaintMap, ctx: _FlowCtx) -> _TaintMap:
        # match arms are EXCLUSIVE: each case_clause walks against a copy
        # of the state reaching it and the exits union (MAY join), same
        # semantics as the lean walk's switch family. The implicit
        # no-match path joins unless an UNGUARDED `case _` (empty
        # case_pattern, no guard) always matches.
        subject = node.child_by_field_name(cs.FIELD_SUBJECT)
        if subject is not None:
            state = self._walk_stmt(subject, state, ctx)
        body = node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return state
        arm_exits: list[_TaintMap] = []
        has_wildcard = False
        for arm in body.named_children:
            if arm.type != cs.TS_PY_CASE_CLAUSE:
                continue
            has_wildcard = has_wildcard or case_always_matches(arm)
            arm_exits.append(self._walk_stmt(arm, dict(state), ctx))
            if (guard := arm.child_by_field_name(cs.TS_PY_FIELD_GUARD)) is not None:
                # A guard that runs and fails leaves what it bound to the
                # arms after it and to the no-match path (bot review on PR
                # #2764): `case 0 if (t := secret()) == ""` then `case _:
                # print(t)` prints the secret.
                state = self._merge([state, self._walk_stmt(guard, dict(state), ctx)])
        if not arm_exits:
            return state
        if not has_wildcard:
            arm_exits.append(dict(state))
        return self._merge(arm_exits)

    def _py_if_steps(self, node: Node, state: _TaintMap) -> _IfSteps[_TaintMap]:
        # The if-condition runs on all paths; process it in the incoming state.
        # Each walk is a step _walk_stmt takes on its own stack.
        cond = node.child_by_field_name(cs.TS_FIELD_CONDITION)
        if cond is not None:
            state = yield cond, state
        branch_exits: list[_TaintMap] = []
        consequence = node.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)
        if consequence is not None:
            branch_exits.append((yield consequence, dict(state)))
        has_else = False
        for clause in node.children:
            if clause.type == cs.TS_PY_ELIF_CLAUSE:
                # An elif condition runs on every path that reaches it, so it
                # advances the shared state; its body is one more exclusive
                # branch.
                elif_cond = clause.child_by_field_name(cs.TS_FIELD_CONDITION)
                if elif_cond is not None:
                    state = yield elif_cond, state
                body = clause.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)
            elif clause.type == cs.TS_PY_ELSE_CLAUSE:
                has_else = True
                body = clause.child_by_field_name(cs.FIELD_BODY)
            else:
                continue
            if body is not None:
                branch_exits.append((yield body, dict(state)))
        # No else means the skip path preserves the incoming state.
        if not has_else:
            branch_exits.append(dict(state))
        return self._merge(branch_exits) if branch_exits else state

    def _walk_branch(
        self,
        body: Node | None,
        state: _TaintMap,
        ctx: _FlowCtx,
        branch_exits: list[_TaintMap],
    ) -> None:
        if body is not None:
            branch_exits.append(self._walk_stmt(body, dict(state), ctx))

    def _walk_loop(self, node: Node, state: _TaintMap, ctx: _FlowCtx) -> _TaintMap:
        # The while-condition / for-iterable runs before the body.
        for field in (cs.TS_FIELD_CONDITION, cs.TS_FIELD_RIGHT):
            part = node.child_by_field_name(field)
            if part is not None:
                state = self._walk_stmt(part, state, ctx)
        body = node.child_by_field_name(cs.FIELD_BODY)
        if body is not None:
            # The body runs zero or more times: union the skip path with one
            # pass, then re-run the body once from that merge so taint carried
            # from a later iteration into an earlier statement is caught.
            # ponytail: two passes, not a full fixpoint; iterate to stability
            # only if deeper loop-carried taint chains ever matter. Edges are
            # MERGE-idempotent, so the re-walk never duplicates graph edges.
            # A for target rebinds on every iteration, including the
            # second pass. Leave the zero-iteration path untouched (#3664).
            target = node.child_by_field_name(cs.TS_FIELD_LEFT)
            keys = (
                [_py_handle_key(name) for name in _py_pattern_names(target)]
                if target is not None
                else []
            )

            def iteration(incoming: _TaintMap) -> _TaintMap:
                local = dict(incoming)
                for key in keys:
                    local.pop(key, None)
                return self._walk_stmt(body, local, ctx)

            once = iteration(state)
            twice = iteration(self._merge([state, once]))
            state = self._merge([state, twice])
        for clause in node.children:
            if clause.type == cs.TS_PY_ELSE_CLAUSE:
                else_body = clause.child_by_field_name(cs.FIELD_BODY)
                if else_body is not None:
                    state = self._walk_stmt(else_body, state, ctx)
        return state

    def _walk_try(self, node: Node, state: _TaintMap, ctx: _FlowCtx) -> _TaintMap:
        body = node.child_by_field_name(cs.FIELD_BODY)
        body_exit = (
            self._walk_stmt(body, dict(state), ctx) if body is not None else dict(state)
        )
        branch_exits: list[_TaintMap] = []
        has_else = False
        for clause in node.children:
            if clause.type == cs.TS_PY_EXCEPT_CLAUSE:
                # An except handler can run after the try body partially
                # executed, so seed it with union(pre, body_exit); taint
                # introduced before the raise must still reach the handler.
                self._walk_branch(
                    _py_clause_block(clause),
                    self._merge([state, body_exit]),
                    ctx,
                    branch_exits,
                )
            elif clause.type == cs.TS_PY_ELSE_CLAUSE:
                has_else = True
                self._walk_branch(
                    clause.child_by_field_name(cs.FIELD_BODY),
                    body_exit,
                    ctx,
                    branch_exits,
                )
        # The try body completing normally (no else) is itself a path.
        if not has_else:
            branch_exits.append(body_exit)
        merged = self._merge(branch_exits) if branch_exits else body_exit
        for clause in node.children:
            if clause.type != cs.TS_PY_FINALLY_CLAUSE:
                continue
            if (block := _py_clause_block(clause)) is not None:
                # finally runs on every path: apply it to the merged state.
                merged = self._walk_stmt(block, merged, ctx)
        return merged

    def _walk_py_assignment(
        self, node: Node, state: _TaintMap, ctx: _FlowCtx
    ) -> _TaintMap:
        # A closure carried ANYWHERE in the RHS (holder.callback = send,
        # d[k] = (send), x = send if c else other) escapes, even when the
        # non-identifier target makes the assignment otherwise untrackable
        # (issue #1211 review); direct-call callees are exempt.
        self._note_capture_escapes_in(node.child_by_field_name(cs.TS_FIELD_RIGHT))
        # `a = b = value` nests the second assignment as the first one's
        # value. Python evaluates the final value once, left to right with
        # its calls and walrus bindings, then binds each target of the chain
        # in turn (bot review on PR #2764): every element is read before any
        # target is bound (`a, b = b, a` swaps, and so does `a, b = b, a =
        # b, a`), and `x = print(x)` prints what `x` held. A name bound to a
        # value with no taint (a literal, an unresolved call) is clean from
        # here on.
        chain = _py_assignment_chain(node)
        value = chain.value
        if value is None:
            # `x: int` declares without binding a value, but `d[f()]: int`
            # still runs its target's parts.
            for target in chain.targets:
                state = self._walk_stmt(target, state, ctx)
        else:
            taints: dict[int, Taint | None] = {}
            state = self._py_eval_in_order(value, state, ctx, taints)
            for target in chain.targets:
                # A subscript or attribute target's own parts run after the
                # value.
                state = self._walk_stmt(target, state, ctx)
                _py_bind_names(state, _py_target_bindings(target, value, taints))
            # The handle a name holds changes only once the right side ran:
            # `rows = rows.execute(..)` reads through the handle `rows` held,
            # and every target of a chain takes what its final value is (bot
            # review on PR #2770). A bare annotation (`f: TextIO`) binds
            # nothing, so the handle stays.
            assignments = _py_chain_assignments(node)
            for assignment in assignments:
                self._bind_py_handle(assignment, state, ctx, assignments[-1])
        # The annotation comes last, after the target is bound (bot review on
        # PR #2764): `x: print(x) = secret()` prints the secret where the
        # annotation runs at all, which the walk of a `type` node decides.
        for annotation in chain.annotations:
            state = self._walk_stmt(annotation, state, ctx)
        return state

    def _py_eval_in_order(
        self,
        value: Node,
        state: _TaintMap,
        ctx: _FlowCtx,
        taints: dict[int, Taint | None],
    ) -> _TaintMap:
        # Walk `value` as Python evaluates it, calls and walrus bindings
        # included, recording what each name holds where it is read, then
        # record the taint of `value` (and of each element, when it is a
        # literal sequence) from those reads (bot review on PR #2764): `x, y
        # = (t := secret()), t` gives `y` the secret, `x = str(len(t :=
        # secret())) + t` gives `x` the secret, and `x = (t := "safe") + t`
        # leaves `x` clean.
        owner = self._py_begin_reads()
        try:
            state = self._walk_stmt(value, state, ctx)
            self._py_record_taints(value, state, ctx, taints)
        finally:
            if owner:
                self._py_reads = None
        return state

    def _py_record_taints(
        self,
        value: Node,
        state: _TaintMap,
        ctx: _FlowCtx,
        taints: dict[int, Taint | None],
    ) -> None:
        if value.type not in cs.PY_UNPACKING_VALUE_TYPES:
            taints[value.id] = self._py_value_taint(value, state, ctx)
            return
        merged: Taint | None = None
        for element in value.named_children:
            if element.type == cs.TS_COMMENT:
                continue
            self._py_record_taints(element, state, ctx, taints)
            merged = _merge_optional_taints(merged, taints[element.id])
        taints[value.id] = merged

    def _walk_py_named_expression(
        self, node: Node, state: _TaintMap, ctx: _FlowCtx
    ) -> _TaintMap:
        # `(tok := os.getenv("K"))` binds `tok` like `tok = os.getenv("K")`,
        # after its value ran (`(x := print(x))` prints what `x` held). The
        # if/while walks visit the condition before the body, so the binding
        # is in place for the code the condition guards (#2754).
        name = node.child_by_field_name(cs.TS_FIELD_NAME)
        value = node.child_by_field_name(cs.FIELD_VALUE)
        self._note_capture_escapes_in(value)
        if value is None:
            return state
        if _py_in_lambda_body(node):
            # It binds the lambda's own name when the lambda runs, never this
            # scope's (bot review on PR #2764).
            return self._walk_stmt(value, state, ctx)
        taints: dict[int, Taint | None] = {}
        state = self._py_eval_in_order(value, state, ctx, taints)
        if name is None or name.text is None:
            return state
        bound = name.text.decode(cs.ENCODING_UTF8)
        taint = taints[value.id]
        if (found := self._py_comprehension_scope(node, state, ctx)) is not None:
            # A walrus in a comprehension reads its loop variables and binds
            # in the enclosing scope: after `[(last := c) for c in secret]`,
            # `last` holds part of the secret (bot review on PR #2764).
            scope, local = found
            with self._py_comprehension_locals(local):
                taint = self._py_value_taint(value, scope, ctx)
        key = _py_handle_key(bound)
        previous = state.get(key)
        self._bind_py_handle(node, state, ctx)
        if _py_walrus_may_not_run(node):
            if previous is not None:
                state[key] = (
                    _merge_taint(previous, state[key]) if key in state else previous
                )
            # Only the path that runs it rebinds the name (bot review on PR
            # #2764): after `flag and (t := "safe")`, `t` may still hold
            # what it held.
            taint = _merge_optional_taints(state.get(bound), taint)
        if taint is not None:
            state[bound] = taint
        else:
            state.pop(bound, None)
        return state

    def _apply_augmented_assignment(
        self, node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> None:
        # `s += t` builds the new value from BOTH operands, so the target keeps
        # its own taint and gains the right side's; it can never clean it.
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        right = node.child_by_field_name(cs.TS_FIELD_RIGHT)
        self._note_capture_escapes_in(right)
        if (
            left is None
            or right is None
            or left.type != cs.TS_PY_IDENTIFIER
            or left.text is None
        ):
            return
        lhs = left.text.decode(cs.ENCODING_UTF8)
        merged = _merge_optional_taints(
            self._py_read(left, lhs, tainted), self._py_value_taint(right, tainted, ctx)
        )
        if merged is not None:
            tainted[lhs] = merged

    def _py_value_taint(
        self, node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> Taint | None:
        # The Taint a Python value expression carries: identifiers
        # propagate the map, calls seed a source or defer on the callee's
        # return, and value-selection forms (`a if c else b`, `a or b`,
        # `a and b`) union their operands (the result MAY be either).
        # A value BUILT from operands (f-string, `%`, `+`, a container, an
        # attribute or slice of a value, a call the walk cannot see into)
        # carries the union of theirs, so a transformed secret is still the
        # secret (issue #2588). Operands expand on an explicit stack: a
        # generated `a + b + ...` or method chain is as deep as it is long,
        # and one frame per level would overflow the interpreter stack and
        # drop the whole file's call processing.
        result: Taint | None = None
        stack = [node]
        while stack:
            operands, taint = self._py_value_step(stack.pop(), tainted, ctx)
            stack.extend(operands)
            result = _merge_optional_taints(result, taint)
        return result

    def _py_value_step(
        self, node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> tuple[list[Node], Taint | None]:
        # One node of the value walk: the operands to expand next, and the
        # taint this node itself contributes as a leaf.
        if node.type == cs.TS_PY_IDENTIFIER and node.text is not None:
            text = node.text.decode(cs.ENCODING_UTF8)
            # A VALUE use of a locally-defined closure name escapes it: it may
            # be stored/passed/returned and run later with any cell value, so
            # its capture falls back to the def-site MAY snapshot (#1211).
            self._note_capture_escape(text)
            return [], self._py_read(node, text, tainted)
        if node.type == cs.TS_PY_SUBSCRIPT and (
            seed := self._py_env_member_seed(node, ctx)
        ):
            # `os.environ["K"]` is a subscript read of a process-env mapping:
            # a source like `os.getenv("K")` / `os.environ.get("K")`, only
            # shaped as an indexed object (issue #1324).
            return [], Taint(frozenset({seed}), frozenset())
        if node.type == cs.TS_PY_CALL and (raw := call_name(node)) is not None:
            return self._py_call_step(node, raw, tainted, ctx)
        if node.type in _PY_COMPREHENSIONS:
            return [], self._py_comprehension_taint(node, tainted, ctx)
        return _py_value_operands(node) or [], None

    def _py_union_taint(
        self, nodes: list[Node], tainted: _TaintMap, ctx: _FlowCtx
    ) -> Taint | None:
        result: Taint | None = None
        for operand in nodes:
            result = _merge_optional_taints(
                result, self._py_value_taint(operand, tainted, ctx)
            )
        return result

    def _py_comprehension_taint(
        self, node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> Taint | None:
        # Each `for` target takes its iterable's taint in a scope of its own,
        # so `''.join(c for c in secret)` carries the secret while
        # `[len(c) for c in secret]` does not; an `if` filter only decides
        # which elements survive and never becomes one.
        scope = dict(tainted)
        local = self._py_bind_comprehension_targets(node, scope, ctx)
        body = node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return None
        with self._py_comprehension_locals(local):
            return self._py_value_taint(body, scope, ctx)

    def _py_bind_comprehension_targets(
        self, node: Node, scope: _TaintMap, ctx: _FlowCtx, before: int | None = None
    ) -> frozenset[str]:
        # The first iterable runs where the comprehension stands; each later
        # one reads the loop variables bound before it.
        local: frozenset[str] = frozenset()
        for clause in node.named_children:
            if clause.type != cs.TS_PY_FOR_IN_CLAUSE:
                continue
            if before is not None and clause.start_byte >= before:
                break
            iterable = clause.child_by_field_name(cs.TS_FIELD_RIGHT)
            with self._py_comprehension_locals(local):
                taint = (
                    self._py_value_taint(iterable, scope, ctx)
                    if iterable is not None
                    else None
                )
            names = _py_target_names(clause.child_by_field_name(cs.TS_FIELD_LEFT))
            for name in names:
                if taint is None:
                    scope.pop(name, None)
                else:
                    scope[name] = taint
                # The loop variable is not the handle an outer `f` holds
                # (Greptile, PR #2770).
                scope.pop(_py_handle_key(name), None)
            local |= frozenset(names)
        return local

    def _py_comprehension_scope(
        self, node: Node, state: _TaintMap, ctx: _FlowCtx
    ) -> tuple[_TaintMap, frozenset[str]] | None:
        # What `node` reads inside the comprehensions around it: each one's
        # `for` targets, outermost first, over `state`, and their names. None
        # outside any.
        comprehensions: list[Node] = []
        parent = node.parent
        while parent is not None and parent.type not in _PY_WALRUS_SCOPE_STOPS:
            if parent.type in _PY_COMPREHENSIONS:
                comprehensions.append(parent)
            parent = parent.parent
        if not comprehensions:
            return None
        # The first iterable runs where the outermost comprehension stands,
        # so it reads the handles its loop variables hide (Greptile, PR
        # #2770): `[(last := cur) for cur in cur.fetchall()]`.
        scope = dict(state)
        for hidden in self._py_hidden_handles:
            for key, held in hidden.items():
                scope.setdefault(key, held)
        local: frozenset[str] = frozenset()
        for comprehension in reversed(comprehensions):
            # The body runs after every clause, but a filter or a later
            # iterable sees only the clauses before it (bot review on PR
            # #2764): in `[0 for c in [s] if (t := c) for c in [1]]`, `t`
            # holds `s`.
            body = comprehension.child_by_field_name(cs.FIELD_BODY)
            in_body = (
                body is not None and body.start_byte <= node.start_byte < body.end_byte
            )
            with self._py_comprehension_locals(local):
                local |= self._py_bind_comprehension_targets(
                    comprehension, scope, ctx, None if in_body else node.start_byte
                )
        return scope, local

    def _py_call_step(
        self, node: Node, raw: str, tainted: _TaintMap, ctx: _FlowCtx
    ) -> tuple[list[Node], Taint | None]:
        # A call seeds a source, defers on the resolved callee's return, or,
        # for code the walk cannot see into, expands to its operands.
        if accesses := self._py_handle_accesses(node, tainted, ctx):
            # `f.read()`, `conn.execute("SELECT ..").fetchall()`: a read
            # through a handle yields the handle's resource (issue #2751).
            reads = frozenset(
                binding
                for binding, direction in accesses
                if direction in (IODirection.READ, IODirection.READ_WRITE)
            )
            return [], Taint(reads, frozenset()) if reads else None
        if seed := self._source_binding(node, raw, ctx.import_map, ctx.read_sinks):
            return [], Taint(frozenset({seed}), frozenset())
        callee = self._resolve(
            raw,
            ctx.module_qn,
            ctx.class_context,
            ctx.caller_qn,
            ctx.language,
            ctx.local_var_types,
        )
        if callee is None:
            return self._py_unresolved_call_operands(node, raw, ctx), None
        # Defer: mark the value pending on the callee's return and record a
        # candidate return edge. finalize() decides whether the callee really
        # returns taint, so a callee processed later still counts.
        self._return_edge_candidates.append((callee[0], callee[1], ctx.caller_spec))
        # The result also carries a per-call-site pass-through token so a
        # tainted argument to a return-parameter reaches THIS call's consumers
        # only (issue #1168); it resolves to nothing when the callee is not a
        # pass-through, so non-pass-through calls are unaffected.
        token = _passthrough_result_token(ctx.caller_qn, node)
        return [], Taint(frozenset(), frozenset({callee[1], token}))

    def _py_unresolved_call_operands(
        self, node: Node, raw: str, ctx: _FlowCtx
    ) -> list[Node]:
        # A builtin, a method on a value, or any library call is code the walk
        # cannot see into, so -- the usual default for unknown functions in a
        # taint engine -- its result carries its receiver's and arguments'
        # taint (issue #2588). A first-party callee never gets here: it keeps
        # its return summary. A write sink returns nothing of its payload and a
        # taint-clearing call nothing of its input, so both yield no operands.
        # A command runner returns the command's output, which can echo its
        # arguments back (`print(check_output(["echo", token]))`), so it keeps
        # them (Greptile review of PR 3108).
        write_sink = registry_match(ctx.write_sinks, raw, ctx.import_map)
        if (write_sink is not None and not write_sink.returns_output) or registry_match(
            _PY_TAINT_CLEARING_CALLS, raw, ctx.import_map
        ) is not None:
            return []
        operands: list[Node] = []
        func = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if func is not None and func.type == cs.TS_PY_ATTRIBUTE:
            receiver = func.child_by_field_name(cs.FIELD_OBJECT)
            # A str predicate or lookup reveals nothing of its receiver or its
            # arguments, but only on a receiver known to be a string is it the
            # str method: another object's `find` may return its own data or
            # its argument.
            clears = _py_method_name(func) in cs.PY_TAINT_CLEARING_METHODS
            if clears and self._py_is_str_value(receiver, ctx):
                return []
            if receiver is not None:
                operands.append(receiver)
        operands.extend(_py_argument_values(node))
        return operands

    def _py_is_str_value(self, node: Node | None, ctx: _FlowCtx) -> bool:
        # Whether a value is known to be a string (or bytes): a literal or
        # f-string, an env read, a call that always returns one, or a name
        # every binding of which is one.
        if node is None:
            return False
        if node.type in _PY_STRING_LITERALS:
            return True
        if node.type == cs.TS_PY_IDENTIFIER:
            return self._py_is_str_name(node, ctx)
        if node.type == cs.TS_PY_SUBSCRIPT:
            return self._py_env_member_seed(node, ctx) is not None
        return node.type == cs.TS_PY_CALL and self._py_is_str_call(node, ctx)

    def _py_is_str_call(self, node: Node, ctx: _FlowCtx) -> bool:
        # `t.strip()` on a string, the `str` / `repr` / `input` builtins, or
        # an env read (`os.getenv`, `os.environ.get`) whose default, if any,
        # is a string too.
        func = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if (
            func is not None
            and func.type == cs.TS_PY_ATTRIBUTE
            and _py_method_name(func) in cs.PY_STR_RESULT_METHODS
        ):
            return self._py_is_str_value(func.child_by_field_name(cs.FIELD_OBJECT), ctx)
        raw = call_name(node)
        if raw is None:
            return False
        if normalise(raw, ctx.import_map) in cs.PY_STR_RESULT_CALLS:
            return self._py_builtin_is_visible(node, raw, ctx)
        source = self._source_binding(node, raw, ctx.import_map, ctx.read_sinks)
        return (
            source is not None
            and source.kind == ResourceKind.ENV
            and self._py_env_default_is_str(node, ctx)
        )

    def _py_env_default_is_str(self, node: Node, ctx: _FlowCtx) -> bool:
        # `os.getenv("K", client)` returns the client when K is unset, so an
        # env read is a string only when its default, if any, is one. A splat
        # may pass any default.
        for index, arg in enumerate(_py_call_arguments(node)):
            if arg.type in (cs.TS_PY_LIST_SPLAT, cs.TS_PY_DICTIONARY_SPLAT):
                return False
            value: Node | None = arg
            if arg.type == cs.TS_PY_KEYWORD_ARGUMENT:
                keyword = arg.child_by_field_name(cs.FIELD_NAME)
                if safe_decode_text(keyword) != cs.PY_ENV_DEFAULT_KEYWORD:
                    continue
                value = arg.child_by_field_name(cs.FIELD_VALUE)
            elif index == 0:
                continue
            if not self._py_is_str_value(value, ctx):
                return False
        return True

    def _py_builtin_is_visible(self, node: Node, raw: str, ctx: _FlowCtx) -> bool:
        # `str(x)` is the builtin only when no scope the call can see binds
        # `str`: its own, each enclosing function, and the module (an import
        # there is already normalised away by the import map). A class body
        # is visible only to code directly in it, and a lambda or
        # comprehension in between may bind the name itself. For
        # `builtins.str(x)` the module's binding of `builtins` must be the
        # import the import map resolved to the real module.
        head, dot, _ = raw.partition(cs.SEPARATOR_DOT)
        module_import_ok = bool(dot) and (
            ctx.import_map.get(head) == cs.PY_BUILTINS_MODULE
        )
        innermost = True
        scope = node.parent
        while scope is not None:
            if scope.type in _PY_INNER_BINDERS:
                return False
            if scope.type in _PY_SCOPE_TYPES and (
                innermost or scope.type != cs.TS_PY_CLASS_DEFINITION
            ):
                if self._py_scope_binds(scope, head, module_import_ok):
                    return False
                innermost = False
            scope = scope.parent
        return True

    def _py_scope_binds(self, scope: Node, name: str, module_import_ok: bool) -> bool:
        sites = self._py_name_sites(scope, name)
        if sites is None:
            return True
        if module_import_ok and scope.type == cs.TS_PY_MODULE:
            return any(site.type not in _PY_IMPORTS for site in sites)
        return bool(sites)

    def _py_name_sites(self, scope: Node, name: str) -> list[Node] | None:
        key = (scope.start_byte, scope.end_byte, name)
        if key not in self._py_binding_sites:
            self._py_binding_sites[key] = python_name_binding_sites(scope, name)
        return self._py_binding_sites[key]

    def _py_is_str_name(self, node: Node, ctx: _FlowCtx) -> bool:
        # A name is a string when EVERY binding of it in its scope makes it
        # one, so a `str` parameter rebound to a client is not; a name with no
        # binding in the scope, or one the scan cannot judge, is unknown. The
        # answer is kept for the rest of the caller, so a chain of aliases
        # costs one pass per name, and it reads unknown while it is being
        # worked out, so a cycle (`t = t.strip()`) never proves itself.
        name = safe_decode_text(node)
        scope = _py_binding_scope(node)
        if not name or scope is None:
            return False
        key = (scope.start_byte, scope.end_byte, name)
        known = self._py_str_names.get(key)
        if known is not None:
            return known
        self._py_str_names[key] = False
        sites = self._py_name_sites(scope, name)
        result = bool(sites) and all(
            self._py_binds_str(site, ctx) for site in sites or ()
        )
        self._py_str_names[key] = result
        return result

    def _py_binds_str(self, site: Node, ctx: _FlowCtx) -> bool:
        # One binding site: a `str`-annotated parameter or assignment, or a
        # plain `name = <string>`. An import, or an unannotated parameter,
        # leaves the name unknown.
        annotation = site.child_by_field_name(cs.TS_FIELD_TYPE)
        if annotation is not None:
            return safe_decode_text(annotation) == cs.PY_TYPE_STR
        return site.type == cs.TS_PY_ASSIGNMENT and self._py_is_str_value(
            site.child_by_field_name(cs.TS_FIELD_RIGHT), ctx
        )

    def _py_env_member_seed(self, node: Node, ctx: _FlowCtx) -> HandleBinding | None:
        # A Python subscript read of a process-env mapping: `os.environ["K"]`
        # is ENV source K, the index-object form of the `os.environ.get("K")`
        # call sink (issue #1324). The object's dotted text is import-normalised
        # so an aliased import (`import os as os_` -> `os_.environ["K"]`) still
        # reads `os.environ`, then matched against the shared member-read
        # catalog; a non-string index keeps the <dynamic> identity, exactly
        # like the lean member walks. The written receiver head must be an
        # imported name (an unimported `os` is a local or a NameError, never
        # the stdlib module), and a name assigned anywhere in the enclosing
        # Python scope is local for the whole scope, shadowing the import --
        # except a `global`-declared name, whose rebinding only shadows reads
        # AFTER the rebind in source order (reads before it still see the
        # imported module).
        obj = node.child_by_field_name(cs.FIELD_VALUE)
        if obj is None or obj.text is None:
            return None
        obj_text = obj.text.decode(cs.ENCODING_UTF8)
        raw_head, _, _ = obj_text.partition(cs.SEPARATOR_DOT)
        if ctx.import_map.get(raw_head) is None:
            return None
        scope = self._py_scope_of(node)
        if scope is not None and python_name_shadowed_at(
            scope, raw_head, node.start_byte or 0
        ):
            return None
        normalised = normalise(obj_text, ctx.import_map)
        if normalised is None:
            return None
        for prefix, kind in IO_MEMBER_READS.get(ctx.language, ()):
            if normalised != prefix:
                continue
            index = node.child_by_field_name(cs.TS_PY_FIELD_SUBSCRIPT)
            identity = (
                string_literal(index, cs.TS_PY_STRING, cs.TS_PY_STRING_CONTENT)
                if index is not None and index.type == cs.TS_PY_STRING
                else DYNAMIC_TARGET
            )
            return HandleBinding(kind=kind, identity=identity)
        return None

    @staticmethod
    def _py_scope_of(node: Node) -> Node | None:
        # The innermost Python scope containing a node: a def/class body (the
        # assignment locality rule is whole-body) or the module.
        scope = node.parent
        while scope is not None:
            if scope.type in (
                cs.TS_PY_FUNCTION_DEFINITION,
                cs.TS_PY_CLASS_DEFINITION,
                cs.TS_PY_MODULE,
            ):
                return scope
            scope = scope.parent
        return None

    def _apply_call(self, node: Node, tainted: _TaintMap, ctx: _FlowCtx) -> None:
        raw = call_name(node)
        if raw is None:
            return
        # BEFORE the no-args early return: a zero-arg `send()` is exactly the
        # direct closure invocation whose cell state matters (issue #1211).
        self._note_capture_call(raw, tainted)
        # Evaluate every argument through the value-taint evaluator, so a source
        # or tainted callee written inline -- log_it(os.getenv("K")) -- is seen,
        # not only a bare tainted identifier (CodeRabbit review on PR #1167).
        arg_taints = self._arg_taints(node, tainted, ctx)
        if not arg_taints:
            return
        sink = registry_match(ctx.write_sinks, raw, ctx.import_map)
        if sink is not None:
            dst = self._write_sink_target(node, sink, ctx)
            if dst is None:
                return
            kind, dst_identity = dst
            # The stream argument is where the data goes, not data itself.
            stream_via = (
                None
                if sink.stream_kw is None
                else VIA_KW_FORMAT.format(name=sink.stream_kw)
            )
            for taint, via in arg_taints:
                if via != stream_via:
                    self._flow_taint_into_sink(taint, kind, dst_identity, ctx)
            return
        if self._flow_into_py_handles(node, tainted, arg_taints, ctx):
            return
        callee = self._resolve(
            raw,
            ctx.module_qn,
            ctx.class_context,
            ctx.caller_qn,
            ctx.language,
            ctx.local_var_types,
        )
        if callee is None:
            return
        for taint, via in arg_taints:
            self._flow_arg_into_callee(taint, via, callee, node, ctx)

    def _flow_into_py_handles(
        self,
        node: Node,
        tainted: _TaintMap,
        arg_taints: list[tuple[Taint, str]],
        ctx: _FlowCtx,
    ) -> bool:
        # `f.write(token)`, `sock.send(data)`: what the handle method is given
        # is written to each resource the handle may be (#2751). Whether the
        # call writes through a handle at all.
        writes = [
            binding
            for binding, direction in self._py_handle_accesses(node, tainted, ctx)
            if direction in (IODirection.WRITE, IODirection.READ_WRITE)
        ]
        for binding in writes:
            for taint, _via in arg_taints:
                self._flow_taint_into_sink(taint, binding.kind, binding.identity, ctx)
        return bool(writes)

    def _py_inherited_handles(self, caller_node: Node, ctx: _FlowCtx) -> _TaintMap:
        # Handles bound in enclosing scopes (`self.conn` set in __init__, a
        # module-level `f`) are visible here unless this body rebinds the
        # plain name, which makes it local for the whole body (as io_access).
        local_names = python_locally_assigned_names(caller_node)
        return {
            _py_handle_key(name): Taint(frozenset({binding}), frozenset())
            for name, binding in inherited_python_handles(
                caller_node, ctx.import_map, self._py_handle_ctors
            ).items()
            if name not in local_names
        }

    def _bind_py_handle(
        self,
        node: Node,
        tainted: _TaintMap,
        ctx: _FlowCtx,
        value_node: Node | None = None,
    ) -> None:
        # Track the handles a name may hold, in source order. A name assigned
        # anything else (an `as` alias included) no longer holds the handle it
        # held before. `value_node` is the assignment whose right side gives
        # the value, for each target of a chain `a = b = open(p)`.
        target = python_bound_target(node)
        if target is None or target.text is None:
            return
        if target.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
            # `f, other = io.StringIO(), None` binds each name to an element,
            # which no handle constructor returned here, so every name it
            # binds drops the handle it held (bot review on PR #2770).
            for name in _py_pattern_names(target):
                tainted.pop(_py_handle_key(name), None)
            return
        key = _py_handle_key(target.text.decode(cs.ENCODING_UTF8))
        bound = frozenset(
            found[1]
            for handles in self._py_handle_views(tainted)
            if (
                found := python_binding_from_node(
                    value_node or node, ctx.import_map, self._py_handle_ctors, handles
                )
            )
            is not None
        )
        if bound:
            tainted[key] = Taint(bound, frozenset())
        else:
            tainted.pop(key, None)

    def _py_handle_accesses(
        self, node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> set[tuple[HandleBinding, IODirection]]:
        return {
            access
            for handles in self._py_handle_views(tainted)
            if (
                access := python_handle_access(
                    node, ctx.import_map, self._py_handle_ctors, handles
                )
            )
            is not None
        }

    @staticmethod
    def _py_handle_views(tainted: _TaintMap) -> list[dict[str, HandleBinding]]:
        # One single-handle map per alternative: a name that may hold either
        # of two handles has each in turn, and a call consults one name's
        # handle, so every handle a call may act on is seen.
        held = {
            key.removeprefix(_PY_HANDLE_KEY): tuple(taint.origins)
            for key, taint in tainted.items()
            if key.startswith(_PY_HANDLE_KEY)
        }
        width = max((len(bindings) for bindings in held.values()), default=1)
        return [
            {name: b[min(i, len(b) - 1)] for name, b in held.items()}
            for i in range(width)
        ]

    @staticmethod
    def _write_sink_target(
        node: Node, sink: IOSink, ctx: _FlowCtx
    ) -> tuple[ResourceKind, str] | None:
        if sink.stream_kw is None:
            return sink.kind, literal_target(node, sink.target_arg, sink.target_kw)
        # `print(x, file=...)` writes where `file=` says (issue #2776); a
        # named stream's binding is looked up in the enclosing scope.
        ctor_by_name = {
            c.callee: c for c in IO_HANDLE_CONSTRUCTORS.get(ctx.language, ())
        }
        return python_stream_target(node, sink, ctx.import_map, ctor_by_name)

    def _flow_taint_into_sink(
        self, taint: Taint, kind: ResourceKind, dst_identity: str, ctx: _FlowCtx
    ) -> None:
        # Resolved origins emit resource flows now; pending callees defer to
        # finalize, when the (possibly forward) callee's origins resolve.
        for source in taint.origins:
            self._emit_resource_flow(source, kind, dst_identity, ctx.caller_qn)
        if taint.pending:
            self._deferred_resource_flows.append(
                (taint.pending, kind, dst_identity, ctx.caller_qn)
            )
        # A parameter reaching this sink is a parameter-to-sink summary (issue
        # #1142): composed at finalize against every call site that passes a
        # tainted argument into this parameter.
        for pname in taint.params:
            self._param_sinks[(ctx.caller_qn, pname)].add((kind, dst_identity))

    def _flow_arg_into_callee(
        self,
        taint: Taint,
        via: str,
        callee: tuple[str, str],
        node: Node,
        ctx: _FlowCtx,
    ) -> None:
        callee_type, callee_qn = callee
        if taint.origins:
            # Definitely tainted arg: emit the caller->callee arg edge now.
            self.ingestor.ensure_relationship_batch(
                ctx.caller_spec,
                cs.RelationshipType.FLOWS_TO,
                (callee_type, cs.KEY_QUALIFIED_NAME, callee_qn),
                properties={KEY_VIA: via, KEY_KIND: FlowKind.ARG.value},
            )
        elif taint.pending:
            # Tainted only via a pending callee: defer, so no arg edge is
            # emitted if that callee turns out to return nothing tainted.
            self._deferred_arg_edges.append(
                (taint.pending, ctx.caller_spec, callee_type, callee_qn, via)
            )
        # Forward parameter-taint (issues #1142, #1169), orthogonal to the arg
        # edge: a concrete argument records a call site to compose against the
        # callee's parameter-sink closure; an argument that IS one of this
        # function's parameters records a transitive hand-off so a wrapper of a
        # wrapper still resolves. The token ties a pass-through composition to
        # this exact call so it is not shared across calls (issue #1168).
        if taint.origins or taint.pending:
            token = _passthrough_result_token(ctx.caller_qn, node)
            self._param_call_sites.append((taint, callee_qn, via, token, ctx.caller_qn))
        for pname in taint.params:
            self._param_flow_edges.append((ctx.caller_qn, pname, callee_qn, via))

    def _arg_taints(
        self, call_node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> list[tuple[Taint, str]]:
        # The Taint each argument carries, tagged with its `via` channel. Unlike
        # the identifier-only reading, this evaluates the full argument
        # expression, so an inline source or tainted call is tracked; positional
        # index counts positional args only (keywords never advance it), keeping
        # arg:<i> aligned with the callee's parameter order.
        out: list[tuple[Taint, str]] = []
        index = 0
        # Comments are left out, so they neither consume a positional index
        # nor get evaluated as a value.
        for child in _py_call_arguments(call_node):
            if child.type == cs.TS_PY_KEYWORD_ARGUMENT:
                if (keyword := _keyword_argument(child)) is not None:
                    name, value = keyword
                    taint = self._py_value_taint(value, tainted, ctx)
                    if taint is not None:
                        out.append((taint, VIA_KW_FORMAT.format(name=name)))
                continue
            taint = self._py_value_taint(child, tainted, ctx)
            if taint is not None:
                out.append((taint, VIA_ARG_FORMAT.format(index=index)))
            index += 1
        return out

    def _return_taint_source(
        self, node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> Taint | None:
        # The Taint this return yields, or None if it returns nothing tainted.
        # `return a, b` unwraps to several value nodes; their taints union. A
        # directly-returned callee is deferred (pending) exactly like an
        # assigned one, so finalize() resolves it after every summary is in.
        result = _EMPTY_TAINT
        tainted_here = False
        for child in _return_value_nodes(node):
            # Any returned expression may hand the closure to the caller
            # (`return send`, `return send if c else other`): it escapes.
            self._note_capture_escapes_in(child)
            if (taint := self._return_child_taint(child, tainted, ctx)) is not None:
                tainted_here = True
                result = _merge_taint(result, taint)
        return result if tainted_here else None

    def _return_child_taint(
        self, child: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> Taint | None:
        # The Taint one returned value node contributes, or None if it adds none.
        # A returned call keeps its own path (it records the pass-through
        # hand-off); every other form -- a name, `os.environ["K"]` (issue
        # #1324), a value built from a tainted one (issue #2588) -- carries
        # what it would carry anywhere else.
        if child.type == cs.TS_PY_CALL and (raw := call_name(child)) is not None:
            return self._return_call_taint(child, raw, tainted, ctx)
        return self._py_value_taint(child, tainted, ctx)

    def _return_call_taint(
        self, child: Node, raw: str, tainted: _TaintMap, ctx: _FlowCtx
    ) -> Taint | None:
        if seed := self._source_binding(child, raw, ctx.import_map, ctx.read_sinks):
            return Taint(frozenset({seed}), frozenset())
        callee = self._resolve(
            raw,
            ctx.module_qn,
            ctx.class_context,
            ctx.caller_qn,
            ctx.language,
            ctx.local_var_types,
        )
        if callee is None:
            return self._py_union_taint(
                self._py_unresolved_call_operands(child, raw, ctx), tainted, ctx
            )
        self._return_edge_candidates.append((callee[0], callee[1], ctx.caller_spec))
        # `return redact(x)`: record that each of this function's
        # parameters appearing in the returned call reaches its return
        # through the callee, so a pass-through chain resolves (#1168).
        for pnames, via in self._returned_arg_params(child, tainted, ctx):
            for pname in pnames:
                self._return_param_edges.append((ctx.caller_qn, pname, callee[1], via))
        return Taint(frozenset(), frozenset({callee[1]}))

    def _returned_arg_params(
        self, call_node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> list[tuple[frozenset[str], str]]:
        # The enclosing function's parameters each argument of a returned call
        # carries, tagged with the argument's `via`. Params-only (never touches
        # the deferred-candidate lists), because the value/return-edge side of the
        # returned call is already handled by the walk's descent into it.
        out: list[tuple[frozenset[str], str]] = []
        index = 0
        for child in _py_call_arguments(call_node):
            if child.type == cs.TS_PY_KEYWORD_ARGUMENT:
                if (keyword := _keyword_argument(child)) is not None:
                    name, value = keyword
                    params = self._value_params(value, tainted, ctx)
                    if params:
                        out.append((params, VIA_KW_FORMAT.format(name=name)))
                continue
            params = self._value_params(child, tainted, ctx)
            if params:
                out.append((params, VIA_ARG_FORMAT.format(index=index)))
            index += 1
        return out

    def _value_params(
        self, node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> frozenset[str]:
        # The parameter names a value expression carries, following the same
        # selection and transform forms _py_value_taint threads but reading
        # only the seeded `params` field, so `return redact(p.strip())` still
        # hands `p` to redact. Side-effect free: the walk's own descent records
        # the return-edge candidates of any call inside. Iterative for the same
        # stack-depth reason as _py_value_taint.
        params: frozenset[str] = frozenset()
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == cs.TS_PY_IDENTIFIER and current.text is not None:
                taint = self._py_read(
                    current, current.text.decode(cs.ENCODING_UTF8), tainted
                )
                if taint is not None:
                    params |= taint.params
            elif current.type == cs.TS_PY_CALL:
                stack.extend(self._py_param_call_operands(current, ctx))
            elif current.type in _PY_COMPREHENSIONS:
                params |= self._py_comprehension_params(current, tainted, ctx)
            else:
                stack.extend(_py_value_operands(current) or [])
        return params

    def _py_comprehension_params(
        self, node: Node, tainted: _TaintMap, ctx: _FlowCtx
    ) -> frozenset[str]:
        # _py_comprehension_taint's scoping, reading only `params`: each `for`
        # target carries the parameters its iterable does, so `return
        # redact([c for c in p])` still hands `p` to redact.
        scope = dict(tainted)
        local: frozenset[str] = frozenset()
        for clause in node.named_children:
            if clause.type != cs.TS_PY_FOR_IN_CLAUSE:
                continue
            iterable = clause.child_by_field_name(cs.TS_FIELD_RIGHT)
            with self._py_comprehension_locals(local):
                params = (
                    self._value_params(iterable, scope, ctx)
                    if iterable is not None
                    else frozenset()
                )
            names = _py_target_names(clause.child_by_field_name(cs.TS_FIELD_LEFT))
            for name in names:
                if params:
                    scope[name] = Taint(frozenset(), frozenset(), params)
                else:
                    scope.pop(name, None)
            local |= frozenset(names)
        body = node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return frozenset()
        with self._py_comprehension_locals(local):
            return self._value_params(body, scope, ctx)

    def _py_param_call_operands(self, node: Node, ctx: _FlowCtx) -> list[Node]:
        # A source or a resolved callee hands no parameter through its result
        # here (a resolved one is followed by the return-parameter closure);
        # only a call the walk cannot see into carries its operands.
        raw = call_name(node)
        if raw is None or self._source_binding(
            node, raw, ctx.import_map, ctx.read_sinks
        ):
            return []
        if (
            self._resolve(
                raw,
                ctx.module_qn,
                ctx.class_context,
                ctx.caller_qn,
                ctx.language,
                ctx.local_var_types,
            )
            is not None
        ):
            return []
        return self._py_unresolved_call_operands(node, raw, ctx)

    def _emit_return_edge(
        self, callee: tuple[str, str], caller_spec: tuple[str, str, str]
    ) -> None:
        callee_type, callee_qn = callee
        self.ingestor.ensure_relationship_batch(
            (callee_type, cs.KEY_QUALIFIED_NAME, callee_qn),
            cs.RelationshipType.FLOWS_TO,
            caller_spec,
            properties={KEY_VIA: VIA_RETURN, KEY_KIND: FlowKind.RETURN.value},
        )

    def finalize(self) -> None:
        # Called once after every function has been walked (issue #712): resolve
        # the per-function return-taint summaries to a fixpoint, then drain the
        # deferred facts. A callee processed AFTER its caller is now known, so a
        # forward/cross-file return edge and the resource flow it carries appear.
        # All emitted edges are MERGE-idempotent, so re-emitting an edge the
        # inline walk already produced (backward case) is harmless.
        if not self._enabled:
            return
        # Forward parameter-to-return (issue #1168): fold each call site whose
        # argument enters a pass-through parameter (one that reaches the callee's
        # return) into that callee's return summary, so a caller consuming the
        # callee's return resolves through to the argument's origins.
        return_params = self._resolve_return_params()
        extra_origins, extra_pending = self._pass_through_extras(return_params)
        self._token_pending = extra_pending
        resolved, is_tainted = self._resolve_summaries(extra_origins, extra_pending)
        for callee_type, callee_qn, caller_spec in self._return_edge_candidates:
            if is_tainted.get(callee_qn):
                self._emit_return_edge((callee_type, callee_qn), caller_spec)
        self._emit_deferred_resource_flows(resolved)
        self._emit_deferred_arg_edges(is_tainted)
        # Forward parameter-taint (issue #1142): close the parameter-sink map
        # over transitive hand-offs, then for each concrete call site emit a
        # resource flow from every origin the argument resolves to (its own plus
        # any pending callee's return origins) into every sink the matched
        # parameter reaches.
        handoffs = self._handoff_index()
        self._emit_param_call_site_flows(resolved, handoffs)
        self._restore_undecided_prior_flows(handoffs)
        self._flush_composed_flows()
        # One-shot per run: clear so a reused processor never re-emits.
        self._walked.clear()
        self._prior_flows.clear()
        self._composed.clear()
        self._token_pending = {}
        self._return_edge_candidates.clear()
        self._deferred_resource_flows.clear()
        self._deferred_arg_edges.clear()
        self._param_sinks.clear()
        self._param_flow_edges.clear()
        self._return_param_edges.clear()
        self._param_call_sites.clear()
        self._positional_params.clear()
        self._variadic_params.clear()

    def remember_prior_flows(self, flows: list[PriorResourceFlow]) -> None:
        """Hold the resource flows a re-parsed module owned before its delete."""
        if self._enabled:
            for flow in flows:
                self._prior_flows[flow.scope].add(flow)

    def _restore_undecided_prior_flows(self, handoffs: _HandoffIndex) -> None:
        # A walked caller's flow through a function this run did not walk is
        # neither re-derived nor known gone: `log(os.getenv("K"))` whose `log`
        # prints sits in an unchanged file. A prior flow comes back when its
        # scope still makes a call that goes through an unwalked function it
        # was composed through, and its known end still matches (the
        # argument's origin, or the sink a pending return reaches). A direct
        # flow, or one through a call the edit removed, does not come back.
        if not self._prior_flows:
            return
        patterns = self._undecided_calls(handoffs)
        walked = self._walked
        for scope, flows in self._prior_flows.items():
            if scope not in walked or not (scope_patterns := patterns.get(scope)):
                continue
            for flow in sorted(flows):
                if any(call.may_carry(flow) for call in scope_patterns):
                    self._add_composed(
                        (flow.src, flow.src_name, flow.src_kind),
                        (flow.dst, flow.dst_name, flow.dst_kind),
                        flow.scope,
                        set(flow.through),
                    )

    def _undecided_calls(
        self, handoffs: _HandoffIndex
    ) -> dict[str, list[_UndecidedCall]]:
        """Per scope, the calls this run made that go through a function it
        did not walk: a parameter hand-off or a pending return."""
        patterns: dict[str, list[_UndecidedCall]] = defaultdict(list)
        walked = self._walked
        for taint, callee_qn, via, _token, scope in self._param_call_sites:
            returned = self._return_chain(taint.pending)
            chain = self._param_chain(callee_qn, via, handoffs) | returned
            if not (unwalked := chain - walked):
                continue
            sources = (
                None
                if returned - walked
                else frozenset(self._resource_qn(o) for o in taint.origins)
            )
            patterns[scope].append(_UndecidedCall(frozenset(unwalked), sources, None))
        for pending, kind, identity, scope in self._deferred_resource_flows:
            if unwalked := self._return_chain(pending) - walked:
                sink = resource_qn(kind, identity, self._project_name)
                patterns[scope].append(
                    _UndecidedCall(frozenset(unwalked), None, frozenset({sink}))
                )
        return patterns

    def _resource_qn(self, binding: HandleBinding) -> str:
        return resource_qn(binding.kind, binding.identity, self._project_name)

    def _handoff_index(self) -> _HandoffIndex:
        index: _HandoffIndex = defaultdict(list)
        for f_qn, p_name, c_qn, via in self._param_flow_edges:
            index[(f_qn, p_name)].append((c_qn, via))
        return index

    def _param_chain(
        self, callee_qn: str, via: str, handoffs: _HandoffIndex
    ) -> set[str]:
        """The callee and every function its parameter is handed on to."""
        chain = {callee_qn}
        pname = self._param_name_for_via(callee_qn, via)
        stack = [(callee_qn, pname)] if pname is not None else []
        seen = set(stack)
        while stack:
            for c_qn, c_via in handoffs.get(stack.pop(), ()):
                chain.add(c_qn)
                param = self._param_name_for_via(c_qn, c_via)
                if param is not None and (c_qn, param) not in seen:
                    seen.add((c_qn, param))
                    stack.append((c_qn, param))
        return chain

    def _return_chain(self, pending: frozenset[str]) -> set[str]:
        """The pending callees and every callee whose return they forward.

        A pass-through call's token (`identity(fetch())`) is no function: it
        stands for its argument, so the chain follows what the argument is
        pending on (`fetch`) instead, and the token, whose byte offset any
        edit above it shifts, is left out.
        """
        chain: set[str] = set()
        seen: set[str] = set()
        stack = list(pending)
        while stack:
            item = stack.pop()
            if item in seen:
                continue
            seen.add(item)
            if item.startswith(_PASSTHROUGH_TOKEN_PREFIX):
                stack.extend(self._token_pending.get(item, ()))
                continue
            chain.add(item)
            summary = self._summaries.get(item)
            stack.extend(summary.pending if summary is not None else ())
        return chain

    def _compose_flow(
        self,
        source: HandleBinding,
        dst_kind: ResourceKind,
        dst_identity: str,
        scope: str,
        through: set[str],
    ) -> None:
        self._add_composed(
            (self._resource_qn(source), source.identity, source.kind.value),
            (
                resource_qn(dst_kind, dst_identity, self._project_name),
                dst_identity,
                dst_kind.value,
            ),
            scope,
            through,
        )

    def _add_composed(
        self,
        src: tuple[str, str, str],
        dst: tuple[str, str, str],
        scope: str,
        through: set[str],
    ) -> None:
        key = (src[0], dst[0], scope)
        if (flow := self._composed.get(key)) is None:
            self._composed[key] = _ComposedFlow(src, dst, scope, set(through))
        else:
            flow.through |= through

    def _flush_composed_flows(self) -> None:
        for _key, flow in sorted(self._composed.items()):
            for qn, name, kind in (flow.src, flow.dst):
                self.ingestor.ensure_node_batch(
                    cs.NodeLabel.RESOURCE,
                    {cs.KEY_QUALIFIED_NAME: qn, cs.KEY_NAME: name, KEY_KIND: kind},
                )
            self.ingestor.ensure_relationship_batch(
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, flow.src[0]),
                cs.RelationshipType.FLOWS_TO,
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, flow.dst[0]),
                properties={
                    KEY_KIND: FlowKind.RESOURCE.value,
                    KEY_SCOPE: flow.scope,
                    KEY_THROUGH: sorted(flow.through),
                },
            )

    def _pass_through_extras(
        self, return_params: set[tuple[str, str]]
    ) -> tuple[dict[str, set[HandleBinding]], dict[str, set[str]]]:
        extra_origins: dict[str, set[HandleBinding]] = defaultdict(set)
        extra_pending: dict[str, set[str]] = defaultdict(set)
        for arg_taint, callee_qn, via, token, _scope in self._param_call_sites:
            pname = self._param_name_for_via(callee_qn, via)
            if pname is None or (callee_qn, pname) not in return_params:
                continue
            # Keyed by the per-call token (not the callee) so this call's result
            # carries only its own argument's taint (issue #1168).
            extra_origins[token] |= arg_taint.origins
            extra_pending[token] |= arg_taint.pending
        return extra_origins, extra_pending

    def _emit_deferred_resource_flows(
        self, resolved: dict[str, frozenset[HandleBinding]]
    ) -> None:
        for pending, sink_kind, sink_identity, scope in self._deferred_resource_flows:
            # Union origins across pending callees first so a shared origin is
            # emitted once, not per callee.
            origins: set[HandleBinding] = set()
            for callee_qn in pending:
                origins |= resolved.get(callee_qn, frozenset())
            through = self._return_chain(pending) if origins else set()
            for origin in origins:
                self._compose_flow(origin, sink_kind, sink_identity, scope, through)

    def _emit_deferred_arg_edges(self, is_tainted: dict[str, bool]) -> None:
        for (
            pending,
            caller_spec,
            callee_type,
            callee_qn,
            via,
        ) in self._deferred_arg_edges:
            if any(is_tainted.get(p) for p in pending):
                self.ingestor.ensure_relationship_batch(
                    caller_spec,
                    cs.RelationshipType.FLOWS_TO,
                    (callee_type, cs.KEY_QUALIFIED_NAME, callee_qn),
                    properties={KEY_VIA: via, KEY_KIND: FlowKind.ARG.value},
                )

    def _emit_param_call_site_flows(
        self, resolved: dict[str, frozenset[HandleBinding]], handoffs: _HandoffIndex
    ) -> None:
        param_sink_closure = self._resolve_param_sinks()
        for arg_taint, callee_qn, via, _token, scope in self._param_call_sites:
            pname = self._param_name_for_via(callee_qn, via)
            if pname is None:
                continue
            reached = param_sink_closure.get((callee_qn, pname))
            if not reached:
                continue
            origins = set(arg_taint.origins)
            for p in arg_taint.pending:
                origins |= resolved.get(p, frozenset())
            through = self._param_chain(callee_qn, via, handoffs) | self._return_chain(
                arg_taint.pending
            )
            for origin in origins:
                for sink_kind, sink_identity in reached:
                    self._compose_flow(origin, sink_kind, sink_identity, scope, through)

    def _resolve_summaries(
        self,
        extra_origins: dict[str, set[HandleBinding]] | None = None,
        extra_pending: dict[str, set[str]] | None = None,
    ) -> tuple[dict[str, frozenset[HandleBinding]], dict[str, bool]]:
        # Worklist fixpoint over the serialized summaries: a function's resolved
        # origins are its own plus every pending callee's, and it is tainted if
        # it has an origin or any pending callee is tainted. Origins/taintedness
        # only grow, so this converges through recursion. Re-queue only a
        # callee's callers when it changes, keeping the whole pass O(V + E).
        # extra_origins/extra_pending inject pass-through argument taint into a
        # callee's return summary (issue #1168); a callee may appear only there.
        extra_origins = extra_origins or {}
        extra_pending = extra_pending or {}
        all_qns = set(self._summaries) | set(extra_origins) | set(extra_pending)
        base: dict[str, frozenset[HandleBinding]] = {}
        pend: dict[str, set[str]] = {}
        for qn in all_qns:
            summary = self._summaries.get(qn)
            own_origins = summary.origins if summary is not None else frozenset()
            own_pending = summary.pending if summary is not None else frozenset()
            base[qn] = own_origins | frozenset(extra_origins.get(qn, ()))
            pend[qn] = set(own_pending) | set(extra_pending.get(qn, ()))
        return _propagate_summaries(base, pend)

    def _resolve_return_params(self) -> set[tuple[str, str]]:
        # The (function, parameter) pairs whose value reaches the function's
        # return: directly (`return p`, captured in the summary's params field)
        # or transitively (`return other(p)` and pass-through chains). Monotone
        # growth over a finite pair universe, so the closure terminates (mirrors
        # _resolve_param_sinks); all facts are global once every body is walked.
        rp: set[tuple[str, str]] = set()
        for qn, summary in self._summaries.items():
            for pname in summary.params:
                rp.add((qn, pname))
        changed = True
        while changed:
            changed = False
            for f_qn, p_name, c_qn, via in self._return_param_edges:
                callee_param = self._param_name_for_via(c_qn, via)
                if callee_param is None:
                    continue
                if (c_qn, callee_param) in rp and (f_qn, p_name) not in rp:
                    rp.add((f_qn, p_name))
                    changed = True
        return rp

    def _resolve_param_sinks(
        self,
    ) -> dict[tuple[str, str], set[tuple[ResourceKind, str]]]:
        # Close the (function, parameter) -> sinks map over transitive hand-offs:
        # if F's parameter P is passed into callee C's parameter Q, every sink Q
        # reaches is also reached by P. Monotone growth, so the naive fixpoint
        # converges and recursion/cycles terminate (mirrors the return fixpoint).
        closure: dict[tuple[str, str], set[tuple[ResourceKind, str]]] = {
            key: set(sinks) for key, sinks in self._param_sinks.items()
        }
        changed = True
        while changed:
            changed = False
            for f_qn, p_name, c_qn, via in self._param_flow_edges:
                callee_param = self._param_name_for_via(c_qn, via)
                if callee_param is None:
                    continue
                src = closure.get((c_qn, callee_param))
                if not src:
                    continue
                dst = closure.setdefault((f_qn, p_name), set())
                if not src.issubset(dst):
                    dst |= src
                    changed = True
        return closure

    @staticmethod
    def _nested_def_name(def_node: Node) -> tuple[str, Node] | None:
        # The bound name and function_definition node of a nested def, unwrapping a
        # decorated_definition. None for a nested CLASS (its methods' qns are
        # class-nested, out of scope) or an unnamed def.
        inner = def_node
        if def_node.type == cs.TS_PY_DECORATED_DEFINITION:
            inner = next(
                (
                    c
                    for c in def_node.children
                    if c.type
                    in (cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION)
                ),
                def_node,
            )
        if inner.type != cs.TS_PY_FUNCTION_DEFINITION:
            return None
        name_node = inner.child_by_field_name(cs.FIELD_NAME)
        name = safe_decode_text(name_node) if name_node is not None else None
        return (name, inner) if name else None

    def _record_captures(self, def_node: Node, state: _TaintMap, ctx: _FlowCtx) -> None:
        # A nested function may capture tainted enclosing-scope variables through
        # its environment. A closure captures a CELL, not a value, so the state
        # that matters is the cell's value when the closure RUNS (issue #1211):
        # a direct same-scope call commits the capture from the state AT that
        # call, while a closure that escapes (stored, passed, returned) or is
        # never called locally keeps the def-site MAY snapshot of #1197 -- the
        # walk cannot know when an escaped closure runs, so the safe
        # over-approximation stands. Redefinition commits the old record first.
        resolved = self._nested_def_name(def_node)
        if resolved is None:
            return
        name, inner = resolved
        # Use the qn the definition pass registered for this exact node (it carries
        # the duplicate-name suffix a manual reconstruction would miss); fall back to
        # the reconstructed name only when the node was not registered.
        loc = self._function_locations.get(function_span_key(ctx.module_qn, inner))
        nested_qn = (
            loc.qualified_name
            if loc is not None
            else f"{ctx.caller_qn}{cs.SEPARATOR_DOT}{name}"
        )
        free_vars = tuple(python_free_variable_names(inner))
        if not free_vars:
            return
        if (previous := self._pending_captures.pop(name, None)) is not None:
            self._commit_pending_capture(previous)
        snapshot = {
            fv: taint for fv in free_vars if (taint := state.get(fv)) is not None
        }
        self._pending_captures[name] = _PendingCapture(
            nested_qn=nested_qn,
            def_node=def_node,
            caller_qn=ctx.caller_qn,
            free_vars=free_vars,
            snapshot=snapshot,
        )

    def _commit_capture_state(
        self, record: _PendingCapture, cell_state: dict[str, Taint]
    ) -> None:
        # Keyed by the nested function's qn and via kw:<name>, so the existing
        # parameter-summary finalize composes it exactly as a keyword argument
        # would (issue #1197). A capture carrying concrete origins/pending is a
        # resolvable call site; one carrying only the enclosing function's own
        # parameters records a transitive flow edge, so a variable captured
        # through two nested levels still composes.
        for fv in record.free_vars:
            taint = cell_state.get(fv)
            if taint is None:
                continue
            via = VIA_KW_FORMAT.format(name=fv)
            if taint.origins or taint.pending:
                token = _passthrough_result_token(record.caller_qn, record.def_node)
                self._param_call_sites.append(
                    (taint, record.nested_qn, via, token, record.caller_qn)
                )
            for pname in taint.params:
                self._param_flow_edges.append(
                    (record.caller_qn, pname, record.nested_qn, via)
                )

    def _commit_pending_capture(self, record: _PendingCapture) -> None:
        self._commit_capture_state(record, record.snapshot)

    def _note_capture_call(self, raw: str, state: _TaintMap) -> None:
        # A direct call of a locally-defined closure: the cell holds the
        # CURRENT threaded state, so this invocation composes with it -- the
        # path-sensitive branch copies make a partially-cleaned merge stay MAY.
        record = self._pending_captures.get(raw)
        if record is None:
            return
        record.called = True
        cell_state = {
            fv: taint for fv in record.free_vars if (taint := state.get(fv)) is not None
        }
        self._commit_capture_state(record, cell_state)

    def _note_capture_escape(self, name: str) -> None:
        record = self._pending_captures.get(name)
        if record is not None:
            record.escaped = True

    def _note_capture_escapes_in(self, expr: Node | None) -> None:
        # Every identifier VALUE anywhere in this expression escapes its
        # closure: wrappers, conditionals, containers, and call ARGUMENTS all
        # hand the function object onward. The one exception is a call's
        # callee position -- `send()` is the direct invocation the
        # call-relative path handles -- so calls expand into arguments only.
        # Over-marking is conservative-safe (escape means the def-site MAY
        # snapshot), never a lost flow. Expanded on an explicit stack: a
        # generated `a or b or ...` nests one node per term (issue #3819).
        pending = [expr]
        while pending:
            current = pending.pop()
            if current is None:
                continue
            if current.type == cs.TS_PY_CALL:
                pending.append(current.child_by_field_name(cs.TS_FIELD_ARGUMENTS))
            elif current.type == cs.TS_PY_IDENTIFIER and current.text is not None:
                self._note_capture_escape(current.text.decode(cs.ENCODING_UTF8))
            elif current.type == cs.TS_PY_KEYWORD_ARGUMENT:
                # `other(send=None)`: the label names a PARAMETER, not the
                # closure; only the value can carry it onward.
                pending.append(current.child_by_field_name(cs.FIELD_VALUE))
            else:
                pending.extend(current.named_children)

    def _flush_pending_captures(self) -> None:
        # Scope end: an escaped closure may run at ANY time with any cell
        # value, and a never-called one may still be reached through its qn,
        # so both keep the def-site MAY snapshot (#1197 semantics). A closure
        # only ever called directly already committed per-invocation states.
        for record in self._pending_captures.values():
            if record.escaped or not record.called:
                self._commit_pending_capture(record)
        self._pending_captures.clear()

    def _param_name_for_via(self, callee_qn: str, via: str) -> str | None:
        # Map an argument's `via` tag to the callee's parameter name: `kw:<name>`
        # names the parameter directly (so keyword-only parameters still match);
        # `arg:<index>` resolves through the callee's positional parameter names,
        # which stop at the first variadic/keyword-only boundary so a positional
        # argument never binds to a keyword-only parameter. A callee with no
        # recorded positional names yields None.
        kind, _, rest = via.partition(_VIA_SEPARATOR)
        if kind == _VIA_KW_KIND:
            return rest or None
        if kind == _VIA_ARG_KIND:
            names = self._positional_params.get(callee_qn)
            if names is None:
                return None
            try:
                index = int(rest)
            except ValueError:
                return None
            # Every argument at or after a variadic/rest slot binds to that one
            # parameter (issue #1169); the Python path records no variadic index.
            variadic = self._variadic_params.get(callee_qn)
            if variadic is not None and index >= variadic:
                index = variadic
            if 0 <= index < len(names):
                # None marks a slot that binds no simple name (unnamed C++/Go
                # parameter, JS/TS destructuring): no parameter to compose, so
                # no edge -- never a shifted (wrong) name.
                return names[index]
        return None

    @staticmethod
    def _source_binding(
        call_node: Node,
        raw_name: str,
        import_map: dict[str, str],
        read_sinks: dict[str, IOSink],
    ) -> HandleBinding | None:
        sink = registry_match(read_sinks, raw_name, import_map)
        if sink is None:
            return None
        identity = literal_target(call_node, sink.target_arg, sink.target_kw)
        return HandleBinding(kind=sink.kind, identity=identity)

    def _emit_resource_flow(
        self,
        source: HandleBinding,
        dst_kind: ResourceKind,
        dst_identity: str,
        scope: str,
    ) -> None:
        src_qn = self._ensure_resource(source.kind, source.identity)
        dst_qn = self._ensure_resource(dst_kind, dst_identity)
        self.ingestor.ensure_relationship_batch(
            (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, src_qn),
            cs.RelationshipType.FLOWS_TO,
            (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, dst_qn),
            properties={KEY_KIND: FlowKind.RESOURCE.value, KEY_SCOPE: scope},
        )

    def _ensure_resource(self, kind: ResourceKind, identity: str) -> str:
        qn = resource_qn(kind, identity, self._project_name)
        self.ingestor.ensure_node_batch(
            cs.NodeLabel.RESOURCE,
            {
                cs.KEY_QUALIFIED_NAME: qn,
                cs.KEY_NAME: identity,
                KEY_KIND: kind.value,
            },
        )
        return qn

    def _resolve(
        self,
        raw_name: str,
        module_qn: str,
        class_context: str | None,
        caller_qn: str,
        language: cs.SupportedLanguage,
        local_var_types: dict[str, str] | None = None,
        call_node: Node | None = None,
    ) -> tuple[str, str] | None:
        # The call itself, by which a Go call's callee is read from the Rust
        # engine when it walks Go's calls (engine_io_view.py).
        info = self._resolver.resolve_function_call(
            raw_name,
            module_qn,
            local_var_types,
            class_context,
            caller_qn,
            language,
            call_node=call_node,
        )
        if info is None or info[1].startswith(_BUILTIN_QN_PREFIX):
            return None
        return self._own_family_definition(info)

    def _own_family_definition(self, callee: tuple[str, str]) -> tuple[str, str]:
        # A name resolves to whatever holds it, and another language's
        # definition can hold the natural name of the caller's own: Go's
        # `Helper()` beside a C# class `Helper` of `namespace Util` binds the
        # class, whose `@line` variant Go's function is (issue #3954). The
        # call means its own family's definitions, and the flow is read under
        # one definition, so it binds the first of them with its label, as
        # the call pass reads one (`CallProcessor._defined_qn`).
        registry = self._resolver.function_registry
        own = registry.variants(callee[1])
        if callee[1] in own or (kind := registry.get(own[0])) is None:
            return callee
        return cs.NodeLabel(kind.value), own[0]
