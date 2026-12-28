from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

if TYPE_CHECKING:
    from ...messaging.facts import TaskArguments
    from ...messaging.plan import Payload
    from ...messaging.plan import Plan as MessagePlan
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
    mode_direction,
    normalise,
    python_locally_assigned_names,
    python_name_binding_sites,
    python_name_shadowed_at,
    python_stream_targets,
    registry_match,
    scope_seed_nodes,
    string_literal,
    unwrap_argument,
)
from ..io_access.constants import HTTP_VERB_DIRECTIONS
from ..io_access.env_bindings import (
    EnvAliases,
    destructured_pattern,
    env_mapping_kind,
    object_pattern_reads,
)
from ..io_access.handles import (
    HandleResolveEnv,
    LeanHandleTables,
    decl_type_is_handle,
    lean_handle_tables,
    resolve_lean_handles,
    type_decl_handle_bindings,
)
from ..io_access.models import PYTHON_URL_GRAMMAR
from ..io_access.py_handles import (
    PY_COMPREHENSIONS as _PY_COMPREHENSIONS,
)
from ..io_access.py_handles import (
    PY_WALRUS_SCOPE_STOPS as _PY_WALRUS_SCOPE_STOPS,
)
from ..io_access.py_handles import (
    inherited_python_handle_sets,
    python_binding_from_node,
    python_bound_target,
    python_handle_access,
    python_http_method,
)
from ..io_access.py_handles import (
    python_in_lambda_body as _py_in_lambda_body,
)
from ..io_access.py_handles import (
    python_walrus_may_not_run as _py_walrus_may_not_run,
)
from ..io_access.registry import LIBC_STD_STREAMS
from ..io_access.resource_names import resource_qn
from ..io_access.shared import (
    binding_pattern_names,
    callable_param_names,
    dart_index_key,
    dart_selector_is_call,
    dart_unwrap_rhs,
    match_member_read,
    match_py_env_subscript,
    resolve_sink,
    stream_chain,
)
from ..io_access.url_resolution import RequestUrls
from ..py.ast_analyzer import under_type_checking
from ..py.patterns import case_always_matches
from ..semantic_call_join import call_site_key
from ..utils import (
    c_positional_parameter_slots,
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
from .http_body import body_channel, request_body_parameter, sent_request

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


_OUTPUT_PREFIX = "\x00out\x00"


def _output_token(callee_qn: str, ordinal: int) -> str:
    return f"{_OUTPUT_PREFIX}{ordinal}\x00{callee_qn}"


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
    # Positional parameter names in order, stopping at `*args`/`**kwargs`/bare `*`
    # so `arg:<index>` never misbinds to variadic or keyword-only params; drops leading self/cls.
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
    via: str = ""


@dataclass
class _ComposedFlow:
    """A resource flow derived through other functions' summaries, gathered
    so one edge carries every function it came through."""

    src: tuple[str, str, str]
    dst: tuple[str, str, str]
    scope: str
    through: set[str]
    via: str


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
# (function, parameter) -> what its value reaches: the sink's kind and
# identity, the channel it enters by (`body:PUT`) and the verb of the request
# that carries it, in its body or not. Either of the last two may be "".
type _ParamSinks = dict[tuple[str, str], set[tuple[ResourceKind, str, str, str]]]
# Python handle bindings ride the taint map under a non-identifier prefix so
# branch copies and MAY joins preserve path-sensitive handles automatically.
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
    (None: any). `via` is how the value reaches the sink, None when only the
    unwalked callee knows."""

    through: frozenset[str]
    sources: frozenset[str] | None
    sinks: frozenset[str] | None
    via: str | None = None

    def may_carry(self, flow: PriorResourceFlow) -> bool:
        """Whether `flow` may still run through this call: it was composed
        through one of the call's unwalked functions, and its ends match
        the ones the call knows."""
        return (
            bool(self.through & set(flow.through))
            and (self.sources is None or flow.src in self.sources)
            and (self.sinks is None or flow.dst in self.sinks)
        )

    def via_of(self, flow: PriorResourceFlow) -> str:
        """How the restored `flow` reaches its sink."""
        return flow.via if self.via is None else self.via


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


def _named_non_comments(node: Node) -> list[Node]:
    return [c for c in node.named_children if c.type != cs.TS_COMMENT]


def _zip_single(
    targets: list[Node], elements: list[Node]
) -> list[tuple[Node, list[Node]]]:
    return [(t, [e]) for t, e in zip(targets, elements, strict=True)]


def _py_unpacking_pairs(
    target: Node, value: Node
) -> list[tuple[Node, list[Node]]] | None:
    # Pair each sub-target of a tuple/list target with the elements it receives
    # (one element, or a starred target's leftovers); None if shapes cannot match.
    if value.type not in cs.PY_UNPACKING_VALUE_TYPES:
        return None
    elements = _named_non_comments(value)
    if any(e.type == cs.TS_PY_LIST_SPLAT for e in elements):
        return None
    targets = _named_non_comments(target)
    stars = [i for i, t in enumerate(targets) if t.type == cs.TS_PY_LIST_SPLAT_PATTERN]
    if not stars:
        return _zip_single(targets, elements) if len(targets) == len(elements) else None
    star = stars[0]
    after = len(targets) - star - 1
    if len(stars) > 1 or len(elements) < star + after:
        return None
    rest_end = len(elements) - after
    return (
        _zip_single(targets[:star], elements[:star])
        + [(targets[star], elements[star:rest_end])]
        + _zip_single(targets[star + 1 :], elements[rest_end:])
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


def _py_annotation_runs(annotation: Node, deferred: bool) -> bool:
    # Annotations never evaluate at runtime under PEP 563, `if TYPE_CHECKING:`,
    # PEP 695 type aliases, or function-body variable annotations (PEP 526).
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
        if statement.type != "future_import_statement":
            return False
        if "annotations" in _py_future_features(statement):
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
# What uses its operands' values only after every operand ran.
_PY_USES_AFTER_OPERANDS = frozenset(
    {cs.TS_PY_CALL, cs.TS_PY_RETURN_STATEMENT, cs.TS_PY_AUGMENTED_ASSIGNMENT}
)
# A string and a format spec hold replacement fields (`{t:{w}}`); each
# field's value and its own format spec reach the text.
_PY_FORMATTED_TEXT = frozenset({cs.TS_PY_STRING, "format_specifier"})
_PY_REPLACEMENT_FIELDS = frozenset({cs.TS_PY_INTERPOLATION, cs.TS_PY_FORMAT_EXPRESSION})
_PY_REPLACEMENT_FIELD_PARTS = (
    cs.TS_PY_FIELD_EXPRESSION,
    "format_specifier",
)
# Registry-shaped, so a taint-clearing call matches through the same import
# normalisation as the source/sink registry: `from hashlib import sha256`
# still clears, while a `len` imported from project code does not.
_PY_TAINT_CLEARING_CALLS = dict.fromkeys(cs.PY_TAINT_CLEARING_CALLS, True)


def _py_formatted_operands(node: Node) -> list[Node]:
    # Interpolated values and dynamic format specs (`f"{'':{fill}>8}"`) both
    # reach an f-string's text.
    out: list[Node] = []
    for child in node.named_children:
        if child.type not in _PY_REPLACEMENT_FIELDS:
            continue
        for field in _PY_REPLACEMENT_FIELD_PARTS:
            if (operand := child.child_by_field_name(field)) is not None:
                out.append(operand)
    return out


def _py_field_operands(node: Node, fields: tuple[str, ...]) -> list[Node]:
    return [
        child
        for field in fields
        if (child := node.child_by_field_name(field)) is not None
    ]


def _py_value_operands(node: Node) -> list[Node] | None:
    # Sub-expressions whose taint a Python value carries, or None for a leaf
    # evaluated directly (name, call, comprehension). Comparisons/`not` yield
    # bools, and ternary conditions never become the value.
    node_type = node.type
    if node_type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        inner = next(iter(node.named_children), None)
        return [inner] if inner is not None else []
    if node_type == cs.TS_PY_NAMED_EXPRESSION:
        value = node.child_by_field_name(cs.FIELD_VALUE)
        return [value] if value is not None else []
    if node_type == cs.TS_PY_CONDITIONAL_EXPRESSION:
        values = node.named_children
        return [values[0], values[2]] if len(values) == 3 else []
    if node_type in _PY_FORMATTED_TEXT:
        return _py_formatted_operands(node)
    if node_type in _PY_ELEMENTWISE_TRANSFORMS:
        return _named_non_comments(node)
    fields = _PY_FIELD_TRANSFORMS.get(node_type)
    return None if fields is None else _py_field_operands(node, fields)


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


# Control-flow node types for the unified lean path-sensitive MAY walk.
_FLAT_IF_TYPES = frozenset({cs.TS_JS_IF_STATEMENT, "if_expression"})
_ELSE_WRAPPERS = frozenset({"else_clause", "else_statement", cs.TS_LUA_BLOCK})
_FLAT_LOOP_TYPES = frozenset(
    {
        cs.TS_JS_FOR_STATEMENT,
        cs.TS_JS_FOR_IN_STATEMENT,
        cs.TS_JS_WHILE_STATEMENT,
        cs.TS_ENHANCED_FOR_STATEMENT,
        cs.TS_CPP_FOR_RANGE_LOOP,
        cs.TS_RS_FOR_EXPRESSION,
        "while_expression",
        "foreach_statement",
    }
)
# Loops whose body always runs at least once (no zero-iteration skip path).
_FLAT_MANDATORY_LOOP_TYPES = frozenset({cs.TS_DO_STATEMENT, "loop_expression"})


def _is_lua_do_block(node_type: str, language: cs.SupportedLanguage) -> bool:
    # Lua's `do ... end` is a lexical block, not a do-while loop.
    return node_type == cs.TS_DO_STATEMENT and language == cs.SupportedLanguage.LUA


_FLAT_TRY_TYPES = frozenset({cs.TS_JS_TRY_STATEMENT, "try_with_resources_statement"})
_FLAT_SWITCH_TYPES = frozenset(
    {
        cs.TS_GO_EXPRESSION_SWITCH_STATEMENT,
        cs.TS_GO_TYPE_SWITCH_STATEMENT,
        cs.TS_GO_SELECT_STATEMENT,
        "switch_expression",
        cs.TS_CPP_SWITCH_STATEMENT,
    }
)
_SWITCH_ARM_TYPES = frozenset(
    {
        cs.TS_GO_EXPRESSION_CASE,
        cs.TS_GO_TYPE_CASE,
        cs.TS_GO_COMMUNICATION_CASE,
        cs.TS_GO_DEFAULT_CASE,
        cs.TS_JAVA_SWITCH_RULE,
        cs.TS_CSHARP_SWITCH_SECTION,
        cs.TS_JAVA_SWITCH_BLOCK_STATEMENT_GROUP,
        cs.TS_CPP_CASE_STATEMENT,
        cs.TS_JS_SWITCH_CASE,
        cs.TS_JS_SWITCH_DEFAULT,
        cs.TS_PHP_DEFAULT_STATEMENT,
        cs.TS_DART_SWITCH_STATEMENT_CASE,
        cs.TS_DART_SWITCH_STATEMENT_DEFAULT,
    }
)
# Arms a previous arm can fall through into (Go cases and Java arrow rules never fall through).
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
    last = arm.named_children[-1] if arm.named_children else None
    if last is not None and last.type == cs.TS_GO_STATEMENT_LIST:
        return last.named_children[-1] if last.named_children else None
    return last


def _arm_falls_into_next(arm: Node) -> bool:
    last = _last_arm_statement(arm)
    if arm.type in _FALLTHROUGH_ARM_TYPES:
        return last is None or last.type != cs.TS_BREAK_STATEMENT
    return last is not None and last.type == cs.TS_GO_FALLTHROUGH_STATEMENT


def _py_clause_block(clause: Node) -> Node | None:
    return next((c for c in clause.children if c.type == cs.TS_PY_BLOCK), None)


def _is_plain_identifier(name: str) -> bool:
    return bool(name) and (
        (name[0].isalpha() or name[0] == "_")
        and all(c.isalnum() or c == "_" for c in name)
    )


def _taint_transparent_receiver(call: Node, d: LanguageDescriptor) -> Node | None:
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


def _numbered(nodes: Iterable[Node]) -> Iterator[tuple[str, Node]]:
    """Positional arguments by place; one after a `*items` can be any."""
    known = True
    for index, node in enumerate(n for n in nodes if n.type != cs.TS_COMMENT):
        known = known and node.type != cs.TS_PY_LIST_SPLAT
        yield VIA_ARG_FORMAT.format(index=index) if known else "", node


def _string_content(node: Node) -> str | None:
    """The text of a plain string literal."""
    if node.type != cs.TS_PY_STRING:
        return None
    # An f-string holds its names and values between the quotes as well.
    parts = node.named_children[1:-1]
    if len(parts) != 1 or parts[0].type != cs.TS_PY_STRING_CONTENT:
        return None
    return safe_decode_text(parts[0])


def _keyed(node: Node) -> Iterator[tuple[str, Node]]:
    """The entries of a literal mapping by key, or the whole mapping."""
    if node.type != cs.TS_PY_DICTIONARY:
        yield "", node
        return
    for item in node.named_children:
        key, value = item.child_by_field_name("key"), item.child_by_field_name("value")
        name = _string_content(key) if key is not None else None
        yield VIA_KW_FORMAT.format(name=name) if name else "", value or item


def _task_arguments(call: Node, arguments: TaskArguments) -> Iterator[tuple[str, Node]]:
    """Each argument a call sends a task, by the place or the name it arrives
    in. One whose place the call leaves open has none."""
    given = _py_call_arguments(call)
    positional = [node for node in given if node.type != cs.TS_PY_KEYWORD_ARGUMENT]
    placed = list(_numbered(positional))
    for node in given:
        if (keyword := _keyword_argument(node)) is not None:
            placed.append((VIA_KW_FORMAT.format(name=keyword[0]), keyword[1]))
        elif node.type == cs.TS_PY_DICTIONARY_SPLAT:
            placed.append(("", node))
    for via, node in placed:
        if arguments.every:
            yield via, node
        elif via in arguments.positional:
            listed = node.type in (cs.TS_PY_LIST, cs.TS_PY_TUPLE)
            yield from _numbered(node.named_children) if listed else (("", node),)
        elif via in arguments.named:
            yield from _keyed(node)


def _body_taints(
    payload: Payload, args: list[tuple[Taint, str]], tainted: _TaintMap
) -> Iterator[tuple[Taint, str]]:
    # For SDK objects, examine only their body fields. The whole request also
    # contains the address, credentials and headers.
    for value, via in args:
        if via.replace("_", "").lower() in payload.channels:
            yield value, ""
    if payload.channels:
        return
    for field in payload.nested:
        if field.env:
            source = HandleBinding(ResourceKind.ENV, field.env)
            yield Taint(frozenset((source,)), frozenset()), ""
        elif value := tainted.get(field.reference.partition(".")[0]):
            yield value, ""


def _simple_name(qn: str) -> str:
    """A function's own name, without its parameter list or `@line` mark."""
    return re.split(r"[(@]", qn, maxsplit=1)[0].rpartition(cs.SEPARATOR_DOT)[2]


def _keyword_argument(node: Node) -> tuple[str, Node] | None:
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
    node = alternative
    while node.type in _ELSE_WRAPPERS and node.named_child_count == 1:
        node = node.named_children[0]
    return node if node.type in _FLAT_IF_TYPES else None


def _resume_if[S](paused: _PausedWalks[S], sent: S | None) -> tuple[list[Node], S]:
    pending, steps = paused[-1]
    try:
        node, state = next(steps) if sent is None else steps.send(sent)
    except StopIteration as done:
        paused.pop()
        return pending, done.value
    return [node], state


def _unbind(names: list[str], state: _LeanState, outer: _LeanState) -> None:
    """Give the names back the meaning they have outside of their scope."""
    for name in names:
        state.taint.pop(name, None)
        if name in outer.taint:
            state.taint[name] = outer.taint[name]


def _switch_arm_is_default(arm: Node) -> bool:
    if arm.type in _EXPLICIT_DEFAULT_ARM_TYPES:
        return True
    if arm.type == cs.TS_CPP_CASE_STATEMENT:
        return arm.child_by_field_name(cs.FIELD_VALUE) is None
    if arm.type in _JAVA_SWITCH_ARM_TYPES:
        return any(
            child.type == "switch_label" and child.named_child_count == 0
            for child in arm.named_children
        )
    return False


class _JsCtx(NamedTuple):
    """Per-caller context for the lean non-Python flow walk."""

    flow: _FlowCtx
    descriptor: LanguageDescriptor
    member_reads: tuple[tuple[str, ResourceKind], ...]
    # Mutable shadow set: seeded with parameters (+ hoisted JS/TS declarations)
    # and grown in source order for declare-at-point languages.
    local_names: set[str]
    handles: LeanHandleTables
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
        urls: RequestUrls | None = None,
    ) -> None:
        self._urls = urls or RequestUrls({}, None)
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
        self.messages: MessagePlan | None = None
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
        # (pending callees, sink kind, sink identity, scope, via): the scope is the
        # function whose body wrote the sink, the flow's owner.
        self._deferred_resource_flows: list[
            tuple[frozenset[str], ResourceKind, str, str, str]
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
        # The same for a C# method's `out` and `ref` parameters, by place and
        # name.
        self._acc_outputs: dict[tuple[int, str], Taint] = {}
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
        self._param_sinks: _ParamSinks = defaultdict(set)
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
        # Callers walked this run and prior resource flows for re-parsed modules,
        # so finalize can restore flows through unchanged callees still called.
        self._walked: dict[str, str] = {}
        self._request_bodies: dict[tuple[str, str], tuple[str, str, str]] = {}
        self._prior_flows: dict[str, set[PriorResourceFlow]] = defaultdict(set)
        self._composed: dict[tuple[str, str, str, str], _ComposedFlow] = {}
        # Per pass-through call token, the pending callees its argument
        # carries, for the run's finalize (issue #1168).
        self._token_pending: dict[str, set[str]] = {}
        self._pending_captures: dict[str, _PendingCapture] = {}
        # Per-function positional parameter slots so `arg:<index>` resolves to
        # the right callee parameter (Python truncates at variadic/kw-only;
        # lean keeps None placeholders for destructured/unnamed slots).
        self._positional_params: dict[str, list[str | None]] = {}
        # Index of a lean callee's variadic/rest slot, if any.
        self._variadic_params: dict[str, int] = {}
        # Per-caller caches keyed by (scope start_byte, end_byte, name).
        self._py_binding_sites: dict[tuple[int, int, str], list[Node] | None] = {}
        self._py_str_names: dict[tuple[int, int, str], bool] = {}
        # Identifier reads recorded by node id while evaluating a Python value.
        self._py_reads: dict[int, Taint | None] | None = None
        # Comprehension loop variables shadowing `_py_reads` in the active scope.
        self._py_shadowed: frozenset[str] = frozenset()
        # Outer handles hidden by active comprehension loop variables, outermost first.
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
        self._walked[caller_qn] = module_qn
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
            # READ_WRITE sinks (e.g. PHP `curl_exec`/`fsockopen`) act as both
            # read sources and write sinks, so they belong in both maps.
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
        if language != cs.SupportedLanguage.PYTHON:
            descriptor = LANGUAGE_DESCRIPTORS.get(language)
            if descriptor is not None:
                self._process_lean_flow(
                    caller_node, ctx, descriptor, IO_MEMBER_READS.get(language, ())
                )
            return
        self._process_py_flow(caller_node, ctx)

    def _process_py_flow(self, caller_node: Node, ctx: _FlowCtx) -> None:
        # Path-sensitive MAY walk: branches copy state and union at merge points
        # so taint survives on any path and clears only when killed on all paths.
        self._acc_returns_taint = False
        self._acc_return_taint = _EMPTY_TAINT
        tainted: _TaintMap = self._py_inherited_handles(caller_node, ctx)
        for pname in python_parameter_names(caller_node):
            tainted[pname] = Taint(frozenset(), frozenset(), frozenset({pname}))
        positional = _py_positional_param_names(caller_node)
        if positional:
            self._positional_params[ctx.caller_qn] = positional
        # Free variables seed capture pseudo-origins composed via `kw:<name>`.
        for fv in python_free_variable_names(caller_node):
            if fv not in tainted:
                tainted[fv] = Taint(frozenset(), frozenset(), frozenset({fv}))
        self._pending_captures.clear()
        self._py_binding_sites.clear()
        self._py_str_names.clear()
        for node in scope_seed_nodes(caller_node):
            tainted = self._walk_stmt(node, tainted, ctx)
        self._flush_pending_captures()

        if name := request_body_parameter(caller_node, ctx.import_map):
            self._request_bodies[(ctx.caller_qn, name)] = ctx.caller_spec

        if self._acc_returns_taint:
            self._summaries[ctx.caller_qn] = self._acc_return_taint

    def _process_lean_flow(
        self,
        caller_node: Node,
        ctx: _FlowCtx,
        descriptor: LanguageDescriptor,
        member_reads: tuple[tuple[str, ResourceKind], ...],
    ) -> None:
        self._acc_returns_taint = False
        self._acc_return_taint = _EMPTY_TAINT
        self._acc_outputs = dict.fromkeys(self._csharp_output_names(ctx), _EMPTY_TAINT)
        jc = _JsCtx(
            flow=ctx,
            descriptor=descriptor,
            member_reads=member_reads,
            local_names=self._js_local_names(caller_node, descriptor),
            handles=lean_handle_tables(ctx.language),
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
        for node in statements:
            state = self._walk_flat_stmt(node, state, jc)
        if ctx.language in (cs.SupportedLanguage.RUST, cs.SupportedLanguage.SCALA):
            self._accumulate_lean_tail_return(caller_node, ctx, state, jc)
        if self._acc_returns_taint:
            self._summaries[ctx.caller_qn] = self._acc_return_taint

        # A helper can acquire a resource itself. Store each output
        # independently of its ordinary return and the other outputs.
        self._accumulate_outputs(state.taint)
        for (ordinal, _name), value in self._acc_outputs.items():
            if value.origins or value.pending:
                self._summaries[_output_token(ctx.caller_qn, ordinal)] = value

    def _csharp_output_names(self, ctx: _FlowCtx) -> list[tuple[int, str]]:
        """The `out` and `ref` parameters of a C# method, with their places."""
        inference = self._resolver.type_inference
        if (
            ctx.language != cs.SupportedLanguage.CSHARP
            or not inference.csharp_out_writes
            or not (shape := inference.csharp_call_shapes.get(ctx.caller_qn))
        ):
            return []
        return [
            (ordinal, name)
            for ordinal, (mode, name) in enumerate(
                zip(shape.modes, shape.names, strict=False)
            )
            if mode in (cs.CSHARP_MODE_OUT, cs.CSHARP_MODE_REF)
        ]

    def _accumulate_outputs(self, tainted: _TaintMap) -> None:
        # The caller sees what an output holds where the method LEAVES, so
        # each `return` counts and not only the end: the walk goes on past an
        # early one, and a later assignment replaces what it gave back.
        for output, held in self._acc_outputs.items():
            if value := tainted.get(output[1]):
                self._acc_outputs[output] = _merge_taint(held, value)

    def _lean_body_statements(
        self, caller_node: Node, ctx: _FlowCtx, descriptor: LanguageDescriptor
    ) -> list[Node]:
        if ctx.language == cs.SupportedLanguage.DART:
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
        self._record_lean_return_handoff(tail, state.taint, jc)
        self._accumulate_return_taint(self._js_expr_taint(tail, state.taint, jc))

    def _walk_inline_callback(self, node: Node, state: _LeanState, jc: _JsCtx) -> None:
        # Walk an inline callback with a copy of enclosing state (its own params
        # untainted/unbound); suppress caller return accumulation inside it.
        params = callable_param_names(node, jc.descriptor)
        inner = state.copy()
        for name in params:
            inner.taint.pop(name, None)
            inner.handles.pop(name, None)
        shadows = set(jc.local_names)
        jc.local_names.update(params)
        jc.local_names.update(self._js_local_names(node, jc.descriptor))
        if jc.env_aliases is not None:
            jc = jc._replace(env_aliases=jc.env_aliases.for_scope(node))
        self._inline_callback_depth += 1
        try:
            self._seed_env_destructured_parameters(node, inner, jc)
            for stmt in self._lean_body_statements(node, jc.flow, jc.descriptor):
                inner = self._walk_flat_stmt(stmt, inner, jc)
        finally:
            self._inline_callback_depth -= 1
            self._restore_shadows(shadows, jc)

    def _walk_flat_stmt(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        # Path-sensitive MAY walk over all lean (non-Python) languages.
        # Uses an explicit stack + paused `if` generators so long `||`/`else if`
        # chains do not exhaust Python's recursion limit.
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
        pre_shadows = set(jc.local_names)
        for child in node.named_children:
            state = yield child, state
        self._restore_shadows(pre_shadows, jc)
        return state

    def _walk_flat_construct(
        self, node: Node, node_type: str, state: _LeanState, jc: _JsCtx
    ) -> _LeanState | None:
        if node_type in jc.descriptor.nested_scope_types:
            for header in lean_definition_header_nodes(node, jc.descriptor):
                state = self._walk_flat_stmt(header, state, jc)
            if is_inline_callback(node, jc.descriptor, self._has_own_pass):
                self._walk_inline_callback(node, state, jc)
            return state
        if node_type == cs.TS_BREAK_STATEMENT:
            self._record_break_exit(state)
            return state
        if node_type in _FLAT_LOOP_TYPES:
            return self._walk_flat_loop(node, state, jc)
        if node_type in _FLAT_MANDATORY_LOOP_TYPES:
            return self._walk_mandatory_loop(node, state, jc)
        if node_type in _FLAT_TRY_TYPES:
            return self._walk_flat_try(node, state, jc)
        if node_type in _FLAT_SWITCH_TYPES:
            return self._walk_switch(node, state, jc)
        if node_type == "match_expression":
            return self._walk_flat_match(node, state, jc)
        return None

    def _walk_flat_loop(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        self._shield_breaks()
        try:
            if (
                jc.flow.language == cs.SupportedLanguage.CSHARP
                and node.type == cs.TS_CSHARP_FOREACH_STATEMENT
            ):
                return self._walk_csharp_iteration(node, state, jc)
            return self._walk_flat_loop_inner(node, state, jc)
        finally:
            self._unshield_breaks()

    def _walk_csharp_iteration(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _LeanState:
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        if left is None or left.type != cs.TS_CSHARP_IDENTIFIER or not left.text:
            return self._walk_flat_loop_inner(node, state, jc)
        name = left.text.decode(cs.ENCODING_UTF8)
        # Only the body sees the iteration variable. Successive loops may
        # bind the same spelling to elements from unrelated projections.
        body = state.copy()
        if not self._bind_csharp_value(node, name, body.taint, jc):
            return self._walk_flat_loop_inner(node, state, jc)
        result = self._walk_flat_loop_inner(node, body, jc)
        result.taint.pop(name, None)
        if name in state.taint:
            result.taint[name] = state.taint[name]
        return result

    def _bind_csharp_value(
        self, node: Node, name: str, tainted: _TaintMap, jc: _JsCtx
    ) -> bool:
        symbols = self._csharp_bind_symbols(node, name, jc)
        if not symbols:
            return False
        sources: Taint | None = None
        for symbol in symbols:
            sources = _merge_optional_taints(sources, tainted.get(symbol))
        if sources:
            tainted[name] = sources
        else:
            tainted.pop(name, None)
        return True

    def _walk_flat_loop_inner(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _LeanState:
        # Two-pass loop approximation: skip path merged with pass 1, then pass 2
        # catches loop-carried taint. Header shadows persist across passes; body
        # shadows reset between passes and on exit.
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
        # Defer the C-style for update (`update` / JS `increment`) until after each body pass.
        update = node.child_by_field_name(jc.descriptor.loop_update_field)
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
        for part in clause.named_children:
            if update is None or part.id != update.id:
                state = self._walk_flat_stmt(part, state, jc)
        return state

    def _walk_mandatory_loop(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _LeanState:
        self._shield_breaks()
        try:
            return self._walk_mandatory_loop_inner(node, state, jc)
        finally:
            self._unshield_breaks()

    def _walk_mandatory_loop_inner(
        self, node: Node, state: _LeanState, jc: _JsCtx
    ) -> _LeanState:
        # do-while / Rust `loop`: body runs at least once, so pre-state is excluded.
        body = node.child_by_field_name(cs.FIELD_BODY)
        condition = node.child_by_field_name(cs.TS_FIELD_CONDITION)
        pre_shadows = set(jc.local_names)
        once = state.copy()
        if body is not None:
            once = self._walk_flat_stmt(body, once, jc)
        if condition is not None:
            once = self._walk_flat_stmt(condition, once, jc)
        self._restore_shadows(pre_shadows, jc)
        twice = once.copy()
        if body is not None:
            twice = self._walk_flat_stmt(body, twice, jc)
        if condition is not None:
            twice = self._walk_flat_stmt(condition, twice, jc)
        self._restore_shadows(pre_shadows, jc)
        return self._merge_lean([once, twice])

    def _walk_flat_try(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
        pre_shadows = set(jc.local_names)
        body = node.child_by_field_name(cs.FIELD_BODY)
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

    def _walk_switch(self, node: Node, state: _LeanState, jc: _JsCtx) -> _LeanState:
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
                state = self._walk_flat_stmt(child, state, jc)
        if not arms:
            self._restore_shadows(pre_switch_shadows, jc)
            return state
        exits, has_default = self._walk_switch_arms(arms, state, jc)
        if not has_default:
            exits.append(state.copy())
        self._restore_shadows(pre_switch_shadows, jc)
        return self._merge_lean(exits)

    def _bind_csharp_section(
        self, arm: Node, entry: _LeanState, jc: _JsCtx
    ) -> list[str]:
        """The names a C# switch section's patterns bind for its body."""
        if arm.type != cs.TS_CSHARP_SWITCH_SECTION:
            return []
        bound: list[str] = []
        for pattern in arm.named_children:
            name = safe_decode_text(pattern.child_by_field_name(cs.TS_FIELD_NAME))
            if name and self._bind_csharp_value(pattern, name, entry.taint, jc):
                bound.append(name)
        return bound

    def _walk_switch_arms(
        self, arms: list[Node], state: _LeanState, jc: _JsCtx
    ) -> tuple[list[_LeanState], bool]:
        pre_arm_shadows = set(jc.local_names)
        exits: list[_LeanState] = []
        fall_in: _LeanState | None = None
        has_default = False
        for index, arm in enumerate(arms):
            has_default = has_default or _switch_arm_is_default(arm)
            entry = state.copy()
            if fall_in is not None:
                entry = self._merge_lean([entry, fall_in])
            bound = self._bind_csharp_section(arm, entry, jc)
            # Each break inside the arm exits the switch with the state it
            # saw THEN (a conditional break before a later kill carries the
            # live taint out), captured by the arm's own collector.
            self._break_exit_stack.append([])
            try:
                arm_exit = self._walk_flat_stmt(arm, entry, jc)
            finally:
                break_exits = self._break_exit_stack.pop() or []
            self._restore_shadows(pre_arm_shadows, jc)
            for path in (arm_exit, *break_exits):
                _unbind(bound, path, state)
            exits.extend(break_exits)
            falls = index < len(arms) - 1 and _arm_falls_into_next(arm)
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
        if not alternatives or alternatives[-1].type == "else_if_clause":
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

    def _apply_js_leaf(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        if jc.flow.language == cs.SupportedLanguage.DART:
            self._apply_dart_leaf(node, tainted, handles, jc)
            return
        node_type = node.type
        d = jc.descriptor
        if jc.handles.type_ctors and node_type == cs.TS_CPP_DECLARATION:
            for name, binding in type_decl_handle_bindings(
                node, d, jc.handles.type_ctors
            ):
                handles[name] = frozenset({binding})
            return
        if d.pattern_test_type is not None and node_type == d.pattern_test_type:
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
        d = jc.descriptor
        if node_type in (
            d.declarator_type,
            cs.TS_ASSIGNMENT_EXPRESSION,
            cs.TS_GO_ASSIGNMENT_STATEMENT,
        ):
            if not (
                jc.handles.type_ctors
                and decl_type_is_handle(node.parent, jc.handles.type_ctors)
            ):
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
            node_type in (cs.TS_RETURN_STATEMENT, "return_expression")
            and not self._inline_callback_depth
        ):
            self._accumulate_return_taint(self._js_return_taint(node, tainted, jc))
            self._accumulate_outputs(tainted)

    def _accumulate_return_taint(self, returned: Taint | None) -> None:
        if returned is not None:
            self._acc_returns_taint = True
            self._acc_return_taint = _merge_taint(self._acc_return_taint, returned)

    def _bind_pattern_test(self, node: Node, tainted: _TaintMap, jc: _JsCtx) -> None:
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
        value = node.child_by_field_name(cs.FIELD_VALUE) or node.child_by_field_name(
            cs.FIELD_RIGHT
        )
        if value is not None and (env_reads := self._js_env_destructure(value, jc)):
            for local, binding in env_reads:
                tainted[local] = Taint(frozenset({binding}), frozenset())
                handles.pop(local, None)
            return
        targets, values = binding_targets_values(node, jc.descriptor)
        spread = len(values) == 1 and len(targets) > 1
        # Evaluate all RHS expressions against pre-assignment state (handles `a, b = b, a`).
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
        if not (jc.handles.ctors or jc.handles.new_ctors):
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
        if jc.descriptor.hoisted_declarations:
            return
        for name in names:
            if name is not None:
                jc.local_names.add(name)

    def _js_expr_taint(
        self, node: Node | None, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        # Iterative operand expansion prevents stack overflow on long `a || b || ...` chains.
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
        node_type = node.type
        if node_type in (cs.TS_AWAIT_EXPRESSION, cs.TS_PARENTHESIZED_EXPRESSION):
            return [self._js_first_expr(node)]
        if node_type == cs.TS_GO_TYPE_CONVERSION_EXPRESSION:
            return [node.child_by_field_name(cs.TS_GO_FIELD_OPERAND)]
        if node_type == cs.TS_RS_REFERENCE_EXPRESSION:
            return [node.child_by_field_name(cs.FIELD_VALUE)]
        if node_type in (cs.TS_JS_TERNARY_EXPRESSION, cs.TS_PY_CONDITIONAL_EXPRESSION):
            return [
                node.child_by_field_name(cs.TS_FIELD_CONSEQUENCE),
                node.child_by_field_name(cs.FIELD_ALTERNATIVE),
            ]
        if (
            node_type == cs.TS_BINARY_EXPRESSION
            and jc.descriptor.hoisted_declarations
            and _is_short_circuit(node)
        ):
            # JS/TS `||`/`??`/`&&` yield an operand rather than a boolean.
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
        callee = self._resolve(raw, jc.flow, call_node=node)
        if callee is not None:
            self._return_edge_candidates.append(
                (callee[0], callee[1], jc.flow.caller_spec)
            )
            token = _passthrough_result_token(jc.flow.caller_qn, node)
            return Taint(frozenset(), frozenset({callee[1], token}))
        receiver = _taint_transparent_receiver(node, jc.descriptor)
        return (
            self._js_expr_taint(receiver, tainted, jc) if receiver is not None else None
        )

    def _js_request(
        self, node: Node, raw: str, args: list[tuple[str, Taint | None]], jc: _JsCtx
    ) -> bool:
        """Send the arguments of a call through an HTTP client to its URL."""
        request = self._urls.client_request(
            node, raw, jc.descriptor.url_grammar, jc.flow.import_map
        )
        if not request:
            return False
        direction, identity, _ = request
        sent = args if direction != IODirection.READ else []
        for taint in filter(None, (taint for _, taint in sent)):
            self._emit_taint_to_sink(
                taint, ResourceKind.NETWORK, identity, jc.flow.caller_qn
            )
        return True

    def _js_call(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        raw = call_name(node)
        if raw is None:
            return
        args = self._js_arg_taints(node, tainted, jc)
        if not args:
            return
        if self.messages and self.messages.in_file:
            self._message_payloads(
                node, tainted, [(taint, via) for via, taint in args if taint], jc.flow
            )
        self._apply_csharp_out_writes(node, args, tainted, jc)
        if self._js_request(node, raw, args, jc):
            return
        if (sink := self._js_match_sink(raw, jc.flow.write_sinks, jc)) is not None:
            self._js_emit_sink_flows(node, sink, args, jc)
            return
        # A tainted write through a bound resource handle (issue #1204).
        if handles and self._emit_handle_write(node, raw, args, handles, jc):
            return
        callee = self._resolve(raw, jc.flow, call_node=node)
        if callee is None:
            # Only unresolved calls match libc arg-handle sinks (`fwrite`/`fprintf`)
            # so a project function of the same name is analysed as a callee above.
            if jc.handles.arg_sinks:
                self._emit_arg_handle_write(raw, node, args, handles, jc)
            return
        if jc.flow.language == cs.SupportedLanguage.CSHARP:
            self._apply_csharp_output_summaries(node, callee[1], tainted, jc)
        self._js_emit_arg_edges(node, callee, args, jc)

    def _js_target(self, node: Node, sink: IOSink, jc: _JsCtx) -> str:
        return self._urls.target_identity(node, sink, jc.descriptor, jc.flow.import_map)

    def _js_emit_sink_flows(
        self,
        node: Node,
        sink: IOSink,
        args: list[tuple[str, Taint | None]],
        jc: _JsCtx,
    ) -> None:
        dst_identity = self._js_target(node, sink, jc)
        for _via, taint in args:
            if taint is not None:
                self._emit_taint_to_sink(
                    taint, sink.kind, dst_identity, jc.flow.caller_qn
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
        env = HandleResolveEnv(
            urls=self._urls,
            descriptor=jc.descriptor,
            tables=jc.handles,
            import_map=jc.flow.import_map,
            local_names=jc.local_names,
            lookup=lambda name: handles.get(name, frozenset()),
            skip_read_only=True,
            case_insensitive=jc.descriptor.case_insensitive_call_names,
        )
        return resolve_lean_handles(rhs, env)

    def _emit_bound_value(
        self, node: Node, binding: HandleBinding, taint: Taint, scope: str
    ) -> None:
        # Direct origins can be matched to a SQL bind at this exact call.
        # Pending and parameter summaries still only prove a database sink.
        if taint.pending or taint.params:
            self._emit_taint_to_sink(
                taint._replace(origins=frozenset()),
                binding.kind,
                binding.identity,
                scope,
            )
        for origin in taint.origins:
            self.ingestor.ensure_relationship_batch(
                (
                    cs.NodeLabel.RESOURCE,
                    cs.KEY_QUALIFIED_NAME,
                    self._ensure_resource(origin.kind, origin.identity),
                ),
                cs.RelationshipType.FLOWS_TO,
                (
                    cs.NodeLabel.RESOURCE,
                    cs.KEY_QUALIFIED_NAME,
                    self._ensure_resource(binding.kind, binding.identity),
                ),
                properties={
                    KEY_KIND: FlowKind.RESOURCE.value,
                    KEY_SCOPE: scope,
                    KEY_VIA: cs.SQL_BIND_SITE.format(
                        line=node.start_point.row + 1, col=node.start_point.column
                    ),
                },
            )

    def _emit_handle_write(
        self,
        node: Node,
        raw: str,
        args: list[tuple[str, Taint | None]],
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> bool:
        recv, sep, method = raw.rpartition(jc.descriptor.handle_method_separator)
        if not sep:
            return False
        bindings = handles.get(recv) or ()
        written = [
            binding
            for binding in bindings
            if jc.handles.methods.get(binding.kind, {}).get(method)
            not in (None, IODirection.READ)
        ]
        taints = [taint for _via, taint in args if taint is not None]
        to_columns = len(bindings) == 1 and self._selection.rel_enabled(
            cs.RelationshipType.WRITES_COLUMN
        )
        caller = jc.flow.caller_qn
        for binding in written:
            if to_columns and binding.kind == ResourceKind.DATABASE:
                for taint in taints:
                    self._emit_bound_value(node, binding, taint, caller)
            elif taints:
                identity = self._urls.handle_identity(
                    node, binding, jc.descriptor, method
                )
                for taint in taints:
                    self._emit_taint_to_sink(taint, binding.kind, identity, caller)
        return bool(written)

    def _emit_arg_handle_write(
        self,
        raw: str,
        node: Node,
        args: list[tuple[str, Taint | None]],
        handles: _HandleMap,
        jc: _JsCtx,
    ) -> bool:
        sink = self._js_match_sink(raw, jc.handles.arg_sinks, jc)
        if sink is None or sink.direction == IODirection.READ:
            return False
        arguments = node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
        handle_text: str | None = None
        if arguments is not None:
            arg_nodes = self._named_no_comments(arguments)
            if 0 <= sink.handle_arg < len(arg_nodes):
                handle_text = safe_decode_text(arg_nodes[sink.handle_arg])
        targets = _arg_handle_targets(handle_text, handles)
        for index, (_via, taint) in enumerate(args):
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
        # Expression-bodied declarations (`=> expr`) have no block; walk the
        # `function_body` for both call effects and implicit return value.
        return [body]

    def _apply_dart_leaf(
        self, node: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        node_type = node.type
        if node_type in (
            cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION,
            cs.TS_DART_ASSIGNMENT_EXPRESSION,
        ):
            self._dart_bind(node, tainted, handles, jc)
        elif dart_selector_is_call(node):
            self._dart_call(node, tainted, handles, jc)
        elif node_type in (cs.TS_RETURN_STATEMENT, cs.TS_DART_FUNCTION_BODY):
            # Both `return expr;` and arrow body `=> expr` feed the return summary.
            self._accumulate_return_taint(self._dart_return_taint(node, tainted, jc))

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
        rhs = dart_unwrap_rhs(rhs)
        if not rhs:
            return None, frozenset()
        source = self._dart_member_source(rhs, jc)
        if source is not None:
            return Taint(frozenset({source}), frozenset()), frozenset()
        call_sel = next((n for n in rhs if dart_selector_is_call(n)), None)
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
        ctor = self._js_match_sink(raw, jc.handles.ctors, jc)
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
        callee = self._resolve(raw, jc.flow)
        if callee is not None:
            self._return_edge_candidates.append(
                (callee[0], callee[1], jc.flow.caller_spec)
            )
            token = _passthrough_result_token(jc.flow.caller_qn, call_sel)
            return (
                Taint(frozenset(), frozenset({callee[1], token})),
                frozenset(),
            )
        return None, frozenset()

    def _dart_interpolation_taint(
        self, literal: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        merged: Taint | None = None
        for child in literal.named_children:
            if child.type != cs.TS_DART_TEMPLATE_SUBSTITUTION:
                continue
            inner = [c for c in child.named_children if c.type != cs.TS_COMMENT]
            if (
                len(inner) == 1
                and inner[0].type == "identifier_dollar_escaped"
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
        # `s.listen((data) { ... })` seeds the callback parameter with the handle's resource.
        recv, sep, method = raw.rpartition(jc.descriptor.handle_method_separator)
        if not sep:
            return
        origins = {
            binding
            for binding in handles.get(recv, frozenset())
            if jc.handles.methods.get(binding.kind, {}).get(method) == IODirection.READ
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
        recv, sep, method = raw.rpartition(jc.descriptor.handle_method_separator)
        if not sep:
            return None
        origins = {
            binding
            for binding in handles.get(recv, frozenset())
            if jc.handles.methods.get(binding.kind, {}).get(method)
            in (IODirection.READ, IODirection.READ_WRITE)
        }
        if not origins:
            return None
        return Taint(frozenset(origins), frozenset())

    def _dart_member_source(
        self, nodes: list[Node], jc: _JsCtx
    ) -> HandleBinding | None:
        for index, node in enumerate(nodes):
            if node.type != cs.TS_DART_SELECTOR:
                continue
            name = dart_member_read_name(node)
            if name is None:
                continue
            for prefix, kind in jc.member_reads:
                if name == prefix:
                    return HandleBinding(
                        kind=kind, identity=dart_index_key(nodes[index + 1 :])
                    )
        return None

    def _emit_dart_sink_args(
        self,
        selector: Node,
        sink: IOSink,
        args: list[tuple[str, Taint | None]],
        caller_qn: str,
    ) -> None:
        dst = (
            dart_first_string_arg(selector, DYNAMIC_TARGET)
            if sink.target_arg == 0
            else DYNAMIC_TARGET
        )
        for _via, taint in args:
            if taint is not None:
                self._emit_taint_to_sink(taint, sink.kind, dst, caller_qn)

    def _dart_call(
        self, selector: Node, tainted: _TaintMap, handles: _HandleMap, jc: _JsCtx
    ) -> None:
        raw = dart_call_name(selector)
        if raw is None:
            return
        args = self._dart_arg_taints(selector, tainted, jc)
        if (sink := self._js_match_sink(raw, jc.flow.write_sinks, jc)) is not None:
            self._emit_dart_sink_args(selector, sink, args, jc.flow.caller_qn)
            return
        if handles and self._emit_handle_write(selector, raw, args, handles, jc):
            return
        self._dart_walk_read_callbacks(raw, selector, tainted, handles, jc)
        callee = self._resolve(raw, jc.flow)
        if callee is None:
            return
        for via, taint in args:
            if taint is not None:
                self._flow_arg_into_callee(taint, via, callee, selector, jc.flow)

    def _dart_arg_taints(
        self, selector: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> list[tuple[str, Taint | None]]:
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
        rhs = [c for c in node.named_children if c.type != cs.TS_COMMENT]
        self._record_dart_return_handoff(rhs, tainted, jc)
        taint, _ = self._dart_rhs(rhs, tainted, {}, jc)
        return taint

    def _record_dart_return_handoff(
        self, rhs: list[Node], tainted: _TaintMap, jc: _JsCtx
    ) -> None:
        call_sel = next((n for n in rhs if dart_selector_is_call(n)), None)
        if call_sel is None:
            return
        raw = dart_call_name(call_sel)
        if raw is None:
            return
        callee = self._resolve(raw, jc.flow)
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
        self,
        taint: Taint,
        kind: ResourceKind,
        identity: str,
        caller_qn: str,
        via: str = "",
        verb: str | None = None,
    ) -> None:
        # A tainted value reaching a write sink: emit resolved origins now, defer
        # pending callee returns to the fixpoint.
        for origin in taint.origins:
            self._emit_resource_flow(origin, kind, identity, caller_qn, via)
        if taint.pending:
            self._deferred_resource_flows.append(
                (taint.pending, kind, identity, caller_qn, via)
            )
        # A parameter reaching the sink is a parameter-to-sink
        # summary (issue #1169), composed at finalize like the _js_call branch.
        for pname in taint.params:
            self._param_sinks[(caller_qn, pname)].add((kind, identity, via, verb or ""))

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
                if child.type == "sequence_expression"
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
        chain = stream_chain(node, jc.descriptor)
        if chain is None:
            return
        _op, base_text, operands = chain
        targets = self._stream_targets(base_text, handles, jc)
        if not targets:
            return
        for operand in operands:
            taint = self._js_expr_taint(operand, tainted, jc)
            if taint is not None:
                for kind, identity in targets:
                    self._emit_taint_to_sink(taint, kind, identity, jc.flow.caller_qn)

    def _stream_targets(
        self, base_text: str, handles: _HandleMap, jc: _JsCtx
    ) -> list[tuple[ResourceKind, str]]:
        sink = self._js_match_sink(base_text, jc.flow.stream_sinks, jc)
        if sink is not None:
            return [(sink.kind, DYNAMIC_TARGET)]
        return [(b.kind, b.identity) for b in handles.get(base_text, ())]

    def _js_arg_taints(
        self, node: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> list[tuple[str, Taint | None]]:
        args = node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
        if args is None:
            return []
        out: list[tuple[str, Taint | None]] = []
        wrapper = jc.descriptor.argument_wrapper_type
        semantic = self._csharp_arg_symbols(node, jc)
        for index, child in enumerate(self._named_no_comments(args)):
            taint = self._js_expr_taint(unwrap_argument(child, wrapper), tainted, jc)
            for symbol in semantic.get(index, ()):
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
        if not (writes := self._csharp_out_write_symbols(node, jc)):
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
        if inputs is not None:
            for symbol in writes.values():
                tainted[symbol] = _merge_taint(
                    tainted.get(symbol, _EMPTY_TAINT), inputs
                )

    def _apply_csharp_output_summaries(
        self, node: Node, callee_qn: str, tainted: _TaintMap, jc: _JsCtx
    ) -> None:
        inference = self._resolver.type_inference
        if (
            not inference.csharp_out_writes
            or (key := self._csharp_call_site_key(node, jc)) is None
            or not (writes := inference.csharp_out_writes.get(key))
            or not (site := inference.csharp_call_sites.get(key))
        ):
            return
        for index, ordinal in enumerate(site.output_ordinals):
            if ordinal < 0 or not (symbol := writes.get(index)):
                continue
            token = _output_token(callee_qn, ordinal)
            tainted[symbol] = _merge_taint(
                tainted.get(symbol, _EMPTY_TAINT),
                Taint(frozenset(), frozenset({token})),
            )

    def _js_receiver_taint(
        self, node: Node, tainted: _TaintMap, jc: _JsCtx
    ) -> Taint | None:
        func = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if func is None:
            return None
        receiver = func.child_by_field_name(jc.descriptor.object_field)
        return None if receiver is None else self._js_expr_taint(receiver, tainted, jc)

    def _csharp_call_site_key(
        self, node: Node, jc: _JsCtx
    ) -> tuple[str, int, int, str] | None:
        name_node = self._csharp_callee_name_node(node)
        if name_node is None or not name_node.text:
            return None
        return call_site_key(
            name_node,
            name_node.text.decode(cs.ENCODING_UTF8),
            jc.flow.module_qn,
            self._resolver.type_inference.module_qn_to_file_path,
            self._resolver.type_inference.repo_path,
        )

    def _csharp_out_write_symbols(self, node: Node, jc: _JsCtx) -> dict[int, str]:
        writes = self._resolver.type_inference.csharp_out_writes
        if not writes or jc.flow.language != cs.SupportedLanguage.CSHARP:
            return {}
        key = self._csharp_call_site_key(node, jc)
        return writes.get(key, {}) if key is not None else {}

    def _csharp_arg_symbols(self, node: Node, jc: _JsCtx) -> dict[int, frozenset[str]]:
        flows = self._resolver.type_inference.csharp_arg_flows
        if not flows or jc.flow.language != cs.SupportedLanguage.CSHARP:
            return {}
        key = self._csharp_call_site_key(node, jc)
        return flows.get(key, {}) if key is not None else {}

    @classmethod
    def _csharp_callee_name_node(cls, call_node: Node) -> Node | None:
        # Mirrors the Roslyn tool's CalleeNameToken so call-site keys match.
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
                named = next(iter(node.named_children), None)
            return cls._csharp_name_token(named)
        if node.type == cs.TS_CSHARP_CONDITIONAL_ACCESS_EXPRESSION:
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
        # `return other(p)` (under parens/await): record parameter-to-return hand-off.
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
        callee = self._resolve(raw, jc.flow, call_node=expr)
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
        alias_kind = jc.env_aliases.kind_of if jc.env_aliases is not None else None
        hit = match_member_read(
            node,
            jc.member_reads,
            jc.descriptor,
            alias_kind,
            lambda head: self._js_head_is_live(head, jc),
        )
        return HandleBinding(kind=hit[0], identity=hit[1]) if hit is not None else None

    def _js_read_source(self, node: Node, raw: str, jc: _JsCtx) -> HandleBinding | None:
        if request := self._urls.client_request(
            node, raw, jc.descriptor.url_grammar, jc.flow.import_map
        ):
            direction, identity, _ = request
            return (
                HandleBinding(ResourceKind.NETWORK, identity)
                if direction != IODirection.WRITE
                else None
            )
        sink = self._js_match_sink(raw, jc.flow.read_sinks, jc)
        if sink is None:
            return None
        # `fsp.open(p, "w")` opens for writing only, so nothing is read to flow on.
        if (
            sink.mode_arg is not None
            and mode_direction(node, sink, jc.descriptor) == IODirection.WRITE
        ):
            return None
        identity = self._js_target(node, sink, jc)
        return HandleBinding(kind=sink.kind, identity=identity)

    @staticmethod
    def _js_match_sink[T](raw: str, sink_map: dict[str, T], jc: _JsCtx) -> T | None:
        return resolve_sink(
            raw,
            jc.flow.import_map,
            sink_map,
            jc.local_names,
            scope_separator=jc.descriptor.scope_separator,
            case_insensitive=jc.descriptor.case_insensitive_call_names,
        )

    @staticmethod
    def _js_import_shadowed(head: str, jc: _JsCtx) -> bool:
        return not head_is_genuine_module(jc.flow.import_map.get(head), head)

    @staticmethod
    def _js_local_names(
        caller_node: Node,
        descriptor: LanguageDescriptor,
    ) -> set[str]:
        # Seed with parameters; for hoisted-declaration languages (JS/TS), also
        # add body declarators/function names up front (excluding `require` aliases).
        names = callable_param_names(caller_node, descriptor)
        if not descriptor.hoisted_declarations:
            return names
        body = caller_node.child_by_field_name(cs.FIELD_BODY)
        stack = list((body or caller_node).named_children)
        while stack:
            node = stack.pop()
            if node.type in descriptor.nested_scope_types:
                if name := safe_decode_text(node.child_by_field_name(cs.TS_FIELD_NAME)):
                    names.add(name)
                continue
            if (
                node.type == descriptor.declarator_type
                and not is_require_alias(node, descriptor.call_type)
                and (target := node.child_by_field_name(cs.TS_FIELD_NAME)) is not None
            ):
                binding_pattern_names(target, descriptor, names)
            stack.extend(node.named_children)
        return names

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
        # Iterative DFS over statements/expressions with paused generator steps
        # for `if` and conditional expressions so deeply chained forms never
        # exhaust the Python call stack.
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
        # Evaluate all children (including nested calls/walrus) before applying
        # the call, return, or augmented assignment.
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
        self._accumulate_return_taint(self._return_taint_source(node, state, ctx))

    def _py_conditional_steps(
        self, node: Node, state: _TaintMap
    ) -> _IfSteps[_TaintMap]:
        # `a if c else b` runs `c` first, then branches into `a` and `b` and merges.
        values = _named_non_comments(node)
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
        # Run clauses before body; hide outer handles shadowed by `for` loop vars.
        body = node.child_by_field_name(cs.FIELD_BODY)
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
        reads = self._py_reads
        if reads is not None and name not in self._py_shadowed and node.id in reads:
            return reads[node.id]
        return tainted.get(name)

    @contextmanager
    def _py_comprehension_locals(self, names: frozenset[str]) -> Generator[None]:
        # Loop variables read from comprehension scope; outer names keep `_py_reads`.
        shadowed = self._py_shadowed
        self._py_shadowed = shadowed | names
        try:
            yield
        finally:
            self._py_shadowed = shadowed

    def _walk_py_match(self, node: Node, state: _TaintMap, ctx: _FlowCtx) -> _TaintMap:
        # Exclusive case arms MAY-joined; unguarded wildcard suppresses no-match path.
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
                # A failing guard's walrus bindings remain visible to later arms/no-match.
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
        # Any closure on the RHS escapes (direct-call callees are exempt).
        self._note_capture_escapes_in(node.child_by_field_name(cs.TS_FIELD_RIGHT))
        # Evaluate the final RHS once left-to-right (recording reads/walrus),
        # then bind each target of a chain (`a = b = value`) and update handles.
        chain = _py_assignment_chain(node)
        value = chain.value
        if value is None:
            for target in chain.targets:
                state = self._walk_stmt(target, state, ctx)
        else:
            taints: dict[int, Taint | None] = {}
            state = self._py_eval_in_order(value, state, ctx, taints)
            for target in chain.targets:
                state = self._walk_stmt(target, state, ctx)
                _py_bind_names(state, _py_target_bindings(target, value, taints))
            assignments = _py_chain_assignments(node)
            for assignment in assignments:
                self._bind_py_handle(assignment, state, ctx, assignments[-1])
        # Annotations evaluate after targets are bound (when runtime-evaluated).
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
        # Walk `value` in evaluation order recording identifier reads, then
        # compute taint of `value` (and literal sequence elements) from them.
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
        # `(tok := expr)` evaluates `expr` first, then binds `tok` in the
        # enclosing scope (except inside a lambda body).
        name = node.child_by_field_name(cs.TS_FIELD_NAME)
        value = node.child_by_field_name(cs.FIELD_VALUE)
        self._note_capture_escapes_in(value)
        if value is None:
            return state
        if _py_in_lambda_body(node):
            return self._walk_stmt(value, state, ctx)
        taints: dict[int, Taint | None] = {}
        state = self._py_eval_in_order(value, state, ctx, taints)
        if name is None or name.text is None:
            return state
        bound = name.text.decode(cs.ENCODING_UTF8)
        taint = taints[value.id]
        if (found := self._py_comprehension_scope(node, state, ctx)) is not None:
            # Walrus inside a comprehension reads its loop vars but binds in enclosing scope.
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
            # Short-circuited walrus MAY leave the previous binding intact.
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
                # Loop variable shadows any outer handle with the same name.
                scope.pop(_py_handle_key(name), None)
            local |= frozenset(names)
        return local

    def _py_comprehension_scope(
        self, node: Node, state: _TaintMap, ctx: _FlowCtx
    ) -> tuple[_TaintMap, frozenset[str]] | None:
        # Comprehension loop-variable bindings visible to `node`, outermost first.
        comprehensions: list[Node] = []
        parent = node.parent
        while parent is not None and parent.type not in _PY_WALRUS_SCOPE_STOPS:
            if parent.type in _PY_COMPREHENSIONS:
                comprehensions.append(parent)
            parent = parent.parent
        if not comprehensions:
            return None
        # Restore outer handles hidden by active loop vars for the first iterable.
        scope = dict(state)
        for hidden in self._py_hidden_handles:
            for key, held in hidden.items():
                scope.setdefault(key, held)
        local: frozenset[str] = frozenset()
        for comprehension in reversed(comprehensions):
            # Body sees all clauses; filters and later iterables see only earlier ones.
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
            reads = frozenset(
                binding
                for binding, direction in accesses
                if direction in (IODirection.READ, IODirection.READ_WRITE)
            )
            return [], Taint(reads, frozenset()) if reads else None
        if seed := self._source_binding(node, raw, ctx.import_map, ctx.read_sinks):
            return [], Taint(frozenset({seed}), frozenset())
        callee = self._resolve(raw, ctx)
        if callee is None:
            return self._py_unresolved_call_operands(node, raw, ctx), None
        self._return_edge_candidates.append((callee[0], callee[1], ctx.caller_spec))
        token = _passthrough_result_token(ctx.caller_qn, node)
        return [], Taint(frozenset(), frozenset({callee[1], token}))

    def _py_unresolved_call_operands(
        self, node: Node, raw: str, ctx: _FlowCtx
    ) -> list[Node]:
        # Unresolved calls propagate taint from receiver and arguments unless
        # they are a non-output write sink or a taint-clearing call.
        # Command runners (`returns_output=True`) keep their operands.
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
                if safe_decode_text(keyword) != "default":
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
        # `os.environ["K"]` seeds ENV::K when `os` is imported and unshadowed.
        scope = self._py_scope_of(node)
        at_byte = node.start_byte or 0
        return match_py_env_subscript(
            node,
            ctx.import_map,
            IO_MEMBER_READS.get(ctx.language, ()),
            is_shadowed=lambda head: (
                scope is not None and python_name_shadowed_at(scope, head, at_byte)
            ),
        )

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

    def _message_payloads(
        self,
        node: Node,
        tainted: _TaintMap,
        args: list[tuple[Taint, str]],
        ctx: _FlowCtx,
    ) -> None:
        if not self.messages:
            return
        start = node.start_point
        for payload in self.messages.in_file.get((start.row + 1, start.column), ()):
            values = (
                _body_taints(payload, args, tainted)
                if payload.arguments is None
                else self._task_taints(node, payload.arguments, tainted, ctx)
            )
            for value, sent in values:
                self._emit_taint_to_sink(
                    value, ResourceKind.TOPIC, payload.identity, ctx.caller_qn, sent
                )
                if value.params:
                    self.ingestor.ensure_relationship_batch(
                        ctx.caller_spec,
                        cs.RelationshipType.FLOWS_TO,
                        (
                            cs.NodeLabel.RESOURCE,
                            cs.KEY_QUALIFIED_NAME,
                            self._ensure_resource(ResourceKind.TOPIC, payload.identity),
                        ),
                        properties={
                            KEY_KIND: FlowKind.ARG.value,
                            KEY_VIA: sent or "payload",
                        },
                    )

    def _task_taints(
        self,
        call: Node,
        arguments: TaskArguments,
        tainted: _TaintMap,
        ctx: _FlowCtx,
    ) -> Iterator[tuple[Taint, str]]:
        """What each argument of a task carries, and which argument it is."""
        for sent, node in _task_arguments(call, arguments):
            if (taint := self._py_value_taint(node, tainted, ctx)) is not None:
                yield taint, sent

    def _apply_call(self, node: Node, tainted: _TaintMap, ctx: _FlowCtx) -> None:
        raw = call_name(node)
        if raw is None:
            return
        # Before the no-args early return: zero-arg `send()` commits closure cell state.
        self._note_capture_call(raw, tainted)
        arg_taints = self._arg_taints(node, tainted, ctx)
        if self.messages and self.messages.in_file:
            self._message_payloads(node, tainted, arg_taints, ctx)
        if not arg_taints:
            return
        sink = registry_match(ctx.write_sinks, raw, ctx.import_map)
        if sink is not None:
            verb = python_http_method(node, sink.kind, sink.callee)
            if verb and HTTP_VERB_DIRECTIONS[verb] == IODirection.READ:
                return
            self._emit_write_sink(node, sink, arg_taints, ctx, verb)
            return
        if self._flow_into_py_handles(node, tainted, arg_taints, ctx):
            return
        callee = self._resolve(raw, ctx)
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
        writes = [
            binding
            for binding, direction in self._py_handle_accesses(node, tainted, ctx)
            if direction in (IODirection.WRITE, IODirection.READ_WRITE)
        ]
        if (
            len(writes) == 1
            and writes[0].kind == ResourceKind.DATABASE
            and self._selection.rel_enabled(cs.RelationshipType.WRITES_COLUMN)
        ):
            for taint, _ in arg_taints:
                self._emit_bound_value(node, writes[0], taint, ctx.caller_qn)
            return True
        for binding in writes:
            verb = python_http_method(node, binding.kind, call_name(node) or "")
            for taint, via in arg_taints:
                self._emit_taint_to_sink(
                    taint,
                    binding.kind,
                    binding.identity,
                    ctx.caller_qn,
                    body_channel(verb, via),
                    verb,
                )
        return bool(writes)

    def _py_inherited_handles(self, caller_node: Node, ctx: _FlowCtx) -> _TaintMap:
        # Enclosing-scope handles (`self.conn`, module `f`) unless rebound locally.
        local_names = python_locally_assigned_names(caller_node)
        return {
            _py_handle_key(name): Taint(bindings, frozenset())
            for name, bindings in inherited_python_handle_sets(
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
        # Track handles per name in source order; rebinding to non-handle drops
        # the prior handle. `value_node` gives the final RHS for chained assigns.
        target = python_bound_target(node)
        if target is None or target.text is None:
            return
        if target.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
            # Destructured targets receive elements rather than a constructor handle.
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
                    node, ctx.import_map, self._py_handle_ctors, handles, self._urls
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

    def _emit_write_sink(
        self,
        node: Node,
        sink: IOSink,
        arg_taints: list[tuple[Taint, str]],
        ctx: _FlowCtx,
        verb: str | None,
    ) -> None:
        targets = self._write_sink_targets(node, sink, ctx)
        if not targets:
            return
        # The stream argument is where the data goes, not data itself.
        stream_via = (
            None
            if sink.stream_kw is None
            else VIA_KW_FORMAT.format(name=sink.stream_kw)
        )
        data_taints = [
            (taint, body_channel(verb, via))
            for taint, via in arg_taints
            if via != stream_via
        ]
        for kind, dst_identity in targets:
            for taint, channel in data_taints:
                self._emit_taint_to_sink(
                    taint, kind, dst_identity, ctx.caller_qn, channel, verb
                )

    def _write_sink_targets(
        self, node: Node, sink: IOSink, ctx: _FlowCtx
    ) -> tuple[tuple[ResourceKind, str], ...]:
        if sink.stream_kw is None:
            identity = self._urls.network_identity(
                node, sink, PYTHON_URL_GRAMMAR, ctx.import_map
            )
            if identity is None:
                identity = literal_target(node, sink.target_arg, sink.target_kw)
            return ((sink.kind, identity),)
        # `print(x, file=...)` writes where `file=` says (issue #2776); a
        # named stream's binding is looked up in the enclosing scope.
        ctor_by_name = {
            c.callee: c for c in IO_HANDLE_CONSTRUCTORS.get(ctx.language, ())
        }
        return python_stream_targets(node, sink, ctx.import_map, ctor_by_name)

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
        callee = self._resolve(raw, ctx)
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
        if self._resolve(raw, ctx) is not None:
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
        self._emit_request_flows(handoffs)
        self._emit_param_call_site_flows(resolved, handoffs)
        self._restore_undecided_prior_flows(handoffs)
        self._flush_composed_flows()
        # One-shot per run: clear so a reused processor never re-emits.
        self._walked.clear()
        self._request_bodies.clear()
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
        walked = self._walked.keys()
        for scope, flows in self._prior_flows.items():
            if scope not in walked or not (scope_patterns := patterns.get(scope)):
                continue
            for flow in sorted(flows):
                for call in scope_patterns:
                    if not call.may_carry(flow):
                        continue
                    self._add_composed(
                        (flow.src, flow.src_name, flow.src_kind),
                        (flow.dst, flow.dst_name, flow.dst_kind),
                        flow.scope,
                        set(flow.through),
                        call.via_of(flow),
                    )

    def _undecided_calls(
        self, handoffs: _HandoffIndex
    ) -> dict[str, list[_UndecidedCall]]:
        """Per scope, the calls this run made that go through a function it
        did not walk: a parameter hand-off or a pending return."""
        patterns: dict[str, list[_UndecidedCall]] = defaultdict(list)
        walked = self._walked.keys()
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
        for pending, kind, identity, scope, via in self._deferred_resource_flows:
            if unwalked := self._return_chain(pending) - walked:
                sink = resource_qn(kind, identity, self._project_name)
                patterns[scope].append(
                    _UndecidedCall(frozenset(unwalked), None, frozenset({sink}), via)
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
        name = self._param_name_for_via(callee_qn, via)
        return {qn for qn, _ in self._param_walk(callee_qn, name, handoffs)}

    def _param_walk(
        self,
        caller: str,
        name: str | None,
        handoffs: _HandoffIndex,
        module: str | None = None,
    ) -> Iterator[tuple[str, str | None]]:
        yield caller, name
        stack = [(caller, name)] if name is not None else []
        seen = set(stack)
        while stack:
            for callee, via in handoffs.get(stack.pop(), ()):
                if module is not None and self._walked.get(callee) != module:
                    continue
                param = self._param_name_for_via(callee, via)
                if param is None:
                    yield callee, None
                elif (callee, param) not in seen:
                    seen.add((callee, param))
                    stack.append((callee, param))
                    yield callee, param

    def _emit_request_flows(self, handoffs: _HandoffIndex) -> None:
        # A request edge is owned by its handler. A helper in the same
        # module is always refreshed with it, even in an incremental run.
        for (handler, name), caller_spec in self._request_bodies.items():
            sinks = {
                sink
                for qn, param in self._param_walk(
                    handler, name, handoffs, self._walked[handler]
                )
                if param is not None
                for sink in self._param_sinks.get((qn, param), ())
            }
            # One edge per request, whether the value is in its body, beside
            # it or both.
            in_body: dict[tuple[ResourceKind, str, str], bool] = {}
            for kind, identity, channel, verb in sorted(sinks):
                sent = (kind, identity, verb)
                in_body[sent] = in_body.get(sent, False) or bool(channel)
            for (kind, identity, verb), sends_body in in_body.items():
                dst = self._ensure_resource(kind, identity)
                self.ingestor.ensure_relationship_batch(
                    caller_spec,
                    cs.RelationshipType.FLOWS_TO,
                    (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, dst),
                    properties={
                        KEY_KIND: FlowKind.REQUEST.value,
                        KEY_VIA: name,
                        **sent_request(verb, sends_body),
                    },
                )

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
            if item.startswith(_OUTPUT_PREFIX):
                chain.add(item.rsplit("\x00", 1)[-1])
            else:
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
        via: str = "",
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
            via,
        )

    def _add_composed(
        self,
        src: tuple[str, str, str],
        dst: tuple[str, str, str],
        scope: str,
        through: set[str],
        via: str,
    ) -> None:
        key = (src[0], dst[0], scope, via)
        if (flow := self._composed.get(key)) is None:
            self._composed[key] = _ComposedFlow(src, dst, scope, set(through), via)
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
                    **({KEY_VIA: flow.via} if flow.via else {}),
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
        for (
            pending,
            sink_kind,
            sink_identity,
            scope,
            via,
        ) in self._deferred_resource_flows:
            # Union origins across pending callees first so a shared origin is
            # emitted once, not per callee.
            origins: set[HandleBinding] = set()
            for callee_qn in pending:
                origins |= resolved.get(callee_qn, frozenset())
            through = self._return_chain(pending) if origins else set()
            for origin in origins:
                self._compose_flow(
                    origin, sink_kind, sink_identity, scope, through, via
                )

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
        if self.messages:
            self._summarize_messages(self.messages, param_sink_closure, handoffs)
            self.messages = None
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
            entered = {
                (kind, identity, channel) for kind, identity, channel, _ in reached
            }
            for origin in origins:
                for sink_kind, sink_identity, channel in entered:
                    self._compose_flow(
                        origin, sink_kind, sink_identity, scope, through, channel
                    )

    def _summarize_messages(
        self, plan: MessagePlan, sinks: _ParamSinks, handoffs: _HandoffIndex
    ) -> None:
        """Tell the message plan where its handlers' parameters go on to."""
        from ...messaging.plan import Summaries, prior_delivery

        handlers = {
            qn: names
            for qn, names in self._positional_params.items()
            if _simple_name(qn) in plan.handlers
        }
        prior = {
            qn: frozenset(
                filter(
                    None,
                    (
                        prior_delivery(
                            {
                                "src": flow.src,
                                "kind": flow.dst_kind,
                                "name": flow.dst_name,
                                KEY_VIA: flow.via,
                                KEY_THROUGH: flow.through,
                            }
                        )
                        for flow in self._prior_flows.get(qn, ())
                    ),
                )
            )
            for qn in handlers
        }
        plan.summarize(
            Summaries(
                walked=frozenset(self._walked),
                params=handlers,
                sinks={key: set(sinks[key]) for key in sinks if key[0] in handlers},
                chains={
                    (qn, name): frozenset(
                        callee for callee, _ in self._param_walk(qn, name, handoffs)
                    )
                    for qn, names in handlers.items()
                    for name in names
                    if name is not None
                },
                prior=prior,
            )
        )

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
    ) -> _ParamSinks:
        # Close the (function, parameter) -> sinks map over transitive hand-offs:
        # if F's parameter P is passed into callee C's parameter Q, every sink Q
        # reaches is also reached by P. Monotone growth, so the naive fixpoint
        # converges and recursion/cycles terminate (mirrors the return fixpoint).
        closure: _ParamSinks = {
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

    def _source_binding(
        self,
        call_node: Node,
        raw_name: str,
        import_map: dict[str, str],
        read_sinks: dict[str, IOSink],
    ) -> HandleBinding | None:
        sink = registry_match(read_sinks, raw_name, import_map)
        if sink is None:
            return None
        verb = python_http_method(call_node, sink.kind, sink.callee)
        if verb and HTTP_VERB_DIRECTIONS[verb] == IODirection.WRITE:
            return None
        identity = self._urls.network_identity(
            call_node, sink, PYTHON_URL_GRAMMAR, import_map
        )
        if identity is None:
            identity = literal_target(call_node, sink.target_arg, sink.target_kw)
        return HandleBinding(kind=sink.kind, identity=identity)

    def _emit_resource_flow(
        self,
        source: HandleBinding,
        dst_kind: ResourceKind,
        dst_identity: str,
        scope: str,
        via: str,
    ) -> None:
        src_qn = self._ensure_resource(source.kind, source.identity)
        dst_qn = self._ensure_resource(dst_kind, dst_identity)
        self.ingestor.ensure_relationship_batch(
            (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, src_qn),
            cs.RelationshipType.FLOWS_TO,
            (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, dst_qn),
            properties={
                KEY_KIND: FlowKind.RESOURCE.value,
                KEY_SCOPE: scope,
                **({KEY_VIA: via} if via else {}),
            },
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
        ctx: _FlowCtx,
        call_node: Node | None = None,
    ) -> tuple[str, str] | None:
        info = self._resolver.resolve_function_call(
            raw_name,
            ctx.module_qn,
            ctx.local_var_types,
            ctx.class_context,
            ctx.caller_qn,
            ctx.language,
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
