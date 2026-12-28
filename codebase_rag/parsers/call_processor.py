from __future__ import annotations

import dataclasses
import re
from bisect import bisect_left, bisect_right, insort_left
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import lru_cache, partial, wraps
from heapq import heappop, heappush
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Concatenate, NamedTuple

if TYPE_CHECKING:
    from ..messaging.plan import Plan as MessagePlan

from loguru import logger
from tree_sitter import Node, Query, QueryCursor

from .. import constants as cs
from .. import logs as ls
from ..capture import ALL_ENABLED, CaptureSelection
from ..language_spec import (
    LANGUAGE_FQN_SPECS,
    LanguageSpec,
    decode_node_text,
    module_directory_qn,
    sql_object_reference_name,
)
from ..parser_loader import COMBINED_FUNC_CLASS_QUERIES
from ..services import IngestorProtocol
from ..types_defs import (
    ASTCacheProtocol,
    FunctionLocation,
    FunctionLocations,
    FunctionRegistryTrieProtocol,
    FunctionSpanKey,
    GoCaller,
    LanguageQueries,
    NodeType,
    PropertyDict,
    ScalaBinding,
    SpanBinding,
)
from ..utils import qn_markers
from ..utils.fqn_resolver import scoped_name_parts
from ..utils.path_utils import cached_relative_path
from . import cpp_calls, generic_receivers, indexed_receivers
from .call_resolver import (
    PY_EXTERNAL_TARGET,
    CallResolver,
    CallVerdict,
    NameMatch,
    PythonFunctionScope,
    resolution_label,
)
from .class_ingest.identity import build_nested_qualified_name_for_class
from .cpp import local_types as cpp_local_types
from .cpp import utils as cpp_utils
from .cpp.function_values import (
    CFileScope,
    c_file_scope,
    c_function_value_identifiers,
    local_enumerator_names,
)
from .cpp.included_tables import TableReader
from .cpp.macros import argument_names
from .cpp.pointer_calls import PointerCalls, PointerFile
from .cpp.receiver_types import projected_receiver
from .cpp.type_inference import CppTypeInferenceEngine
from .csharp import type_inference as csharp_ti
from .csharp import utils as csharp_utils
from .dart import utils as dart_utils
from .dart.factory_results import factory_bindings as dart_factory_bindings
from .dart.loop_elements import loop_bindings as dart_loop_bindings
from .definition_docstring import extract_definition_docstring
from .dispatch_registry import DispatchRegistryProcessor
from .engine_io_view import find_caller
from .field_nodes import declared_fields
from .flow_access import FlowProcessor, PriorResourceFlow
from .go import type_inference as go_ti
from .go import utils as go_utils
from .go.link_state import GoLinkState
from .import_processor import ImportProcessor, js_declared_value
from .io_access import IOAccessProcessor
from .java import type_inference as java_ti
from .java import utils as java_utils
from .java.method_resolver import java_signature_accepts
from .js_ts import dynamic_imports
from .js_ts import utils as js_ts_utils
from .js_ts.type_inference import module_factory_constants, returned_local_function
from .julia import utils as julia_utils
from .lean import calls as lean_calls
from .lean import utils as lean_utils
from .lua import utils as lua_utils
from .overload_arity import Arity, call_arity, declared_arity
from .php import class_names as php_class_names
from .php import expression_types as php_expression_types
from .php import references as php_references
from .php import utils as php_utils
from .php.callables import declared_receiver as php_declared_receiver
from .py import utils as py_utils
from .py.ast_analyzer import (
    class_method_at,
    module_instance_class,
    scope_facts,
    type_scope_depth,
)
from .py.class_aliases import scan_class_body_aliases
from .py.constructor_fields import constructor_fields
from .py.flow_bindings import Binding, BindingKind, FlowBindings, call_base
from .py.receiver_rebinding import (
    ReceiverRebinding,
    annotates_receiver,
    bound_receiver,
    receiver_annotation,
    receiver_hidden_spans,
    receiver_rebinding,
)
from .py.receiver_types import ReceiverTypes
from .py.receiver_types import needs_flow as needs_receiver_flow
from .py.type_inference import PythonTypeInferenceEngine
from .py.variable_analyzer import python_union_members
from .rpc_exposure import RpcProcessor
from .rs import utils as rs_utils
from .scala import utils as scala_utils
from .sql_ddl import ddl_routine_references
from .string_call import load_string_call_specs, string_call_target
from .type_guards import dart_patterns
from .type_inference import TypeInferenceEngine
from .utils import (
    NameBinding,
    NameBindings,
    call_site_start,
    callable_parameter_invocations,
    cpp_parameter_names,
    enclosing_class_node,
    function_span_key,
    get_function_captures,
    go_instantiated_callee,
    go_instantiated_value,
    go_parameter_names,
    js_ts_parameter_names,
    module_qn_for_entity,
    names_a_value,
    node_site_properties,
    python_parameter_names,
    safe_decode_text,
    sorted_captures,
    unparenthesized,
    written_simple_name,
)


class _CallableFlowArg(NamedTuple):
    # One call-site argument that may carry a callable: bound to a concrete
    # function (source_concrete) or to a caller parameter (source_caller +
    # source_param), keyed to the callee parameter by position or keyword.
    callee_qn: str
    position: int
    keyword: str
    source_concrete: str
    source_caller: str
    source_param: str
    source_resolution: str = cs.EdgeResolution.EXACT


class _CallableFlowSite(NamedTuple):
    callee_qn: str
    position: int
    keyword: str
    node: Node


class _FactoryCall(NamedTuple):
    # A call `x(args)` where x was bound by `x = factory(...)`. Each returned
    # closure of factory receives args, so a callback argument flows into that
    # closure's callable parameter. Resolved in finalize once every function's
    # returned callables are known.
    scope_qn: str
    factory_qn: str
    positional: tuple[str, ...]
    keyword: tuple[tuple[str, str], ...]
    # How many calls deep the alias sits: `factory()()` calls what factory
    # returns (1), `factory()()()` what that in turn returns (2).
    depth: int = 1


class _PassedCallback(NamedTuple):
    # A callback one call site hands to a callable parameter, resolved there.
    # Its edge is written in finalize at the receiver's own invocations of the
    # parameter, whose file the walk may not have reached yet (issue #2459).
    source_spec: tuple[str, str, str]
    param_name: str
    rel_type: str
    target_spec: tuple[str, str, str]
    resolution: CallVerdict


class _ParamInvocation(NamedTuple):
    # The parameter's binding scope and the caller that invokes it can differ
    # when a named JS/TS closure captures an enclosing parameter.
    owner_qn: str
    site: PropertyDict


class _FieldInvocation(NamedTuple):
    caller: tuple[str, str, str]
    field: str
    receivers: tuple[str | None, ...]
    incomplete: bool
    site: PropertyDict


class _FileCallableFlow:
    # One file's callable-flow records. Kept per file because the processor
    # outlives a pass: a re-walk must replace only that file's records, while
    # a file the pass leaves alone still seeds slots finalize resolves.
    __slots__ = (
        "args",
        "field_calls",
        "returned_callables",
        "returned_calls",
        "factory_calls",
        "invocations",
        "passed",
        "param_callers",
        "capture_reassigned",
    )

    def __init__(self) -> None:
        self.args: list[_CallableFlowArg] = []
        self.field_calls: list[_FieldInvocation] = []
        self.returned_callables: dict[str, set[str]] = {}
        # Functions whose call result a function returns (`return make()`):
        # it returns whatever they do, known only once every file is walked.
        self.returned_calls: dict[str, set[str]] = {}
        self.factory_calls: list[_FactoryCall] = []
        # (function, parameter) -> the edge site of each place this file's
        # function invokes that parameter: where a callback it receives runs.
        self.invocations: dict[tuple[str, str], tuple[_ParamInvocation, ...]] = {}
        self.capture_reassigned: dict[str, set[str]] = {}
        self.passed: list[_PassedCallback] = []
        # The callers whose parameter list this file's walk recorded in the
        # processor's shared table, which a deleted file must leave.
        self.param_callers: set[str] = set()


class _RefEmitScope(NamedTuple):
    # The caller-side context a reference walk hands every edge it emits
    # through _emit_callback_edge.
    caller_spec: tuple[str, str, str]
    module_qn: str
    local_var_types: dict[str, str] | None
    class_context: str | None
    caller_qn: str | None
    resolve_func: Callable[..., tuple[str, str] | None]
    ensure_rel: Callable[..., None]
    language: cs.SupportedLanguage | None
    caller_node: Node | None = None


class _GoValueReceiverCallee(NamedTuple):
    # What a Go method call on a call result or a composite literal binds to.
    # `decided` False leaves the call to the name-based resolver; True means
    # `callee` is the answer, and None there is a known non-edge.
    decided: bool
    callee: tuple[str, str] | None


class _GoPackageFunctionLookup(NamedTuple):
    # A Go chain root that calls a package's function: the function's name
    # and the (package, is the caller's own) pairs to look it up in, in
    # order. No packages means a call owned here that types nothing.
    name: str
    packages: tuple[tuple[str, bool], ...]


class _FrontendAnswer(NamedTuple):
    # What a compiler frontend says a call reaches: None when it is outside
    # the project. `placed`: it named this one definition by its position.
    target: tuple[str, str] | None
    placed: bool


class _ScalaCallee(NamedTuple):
    # What a Scala call binds to through the compiler's lookup. `decided`
    # False leaves the call to the name-based resolver; True means `callee`
    # is the answer, and None there is a known non-edge.
    decided: bool
    callee: tuple[str, str] | None


class _PhpClassCallee(NamedTuple):
    # What a PHP call whose class the site shows binds to. `decided` False
    # leaves the call to the name-based resolver; True means `callee` is the
    # answer, and None there is a known non-edge.
    decided: bool
    callee: tuple[str, str] | None


def _cpp_member_access(call_node: Node) -> Node | None:
    """The `receiver.member` or `receiver->member` a C++ call is made on."""
    func = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if func is None or func.type != cs.TS_CPP_FIELD_EXPRESSION:
        return None
    return func


def _scala_operation(node: Node) -> tuple[str | None, Node | None]:
    """The member an infix operation or a call runs, and what it runs on."""
    if node.type != cs.TS_SCALA_INFIX_EXPRESSION:
        return cs.SCALA_APPLY, node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    member = safe_decode_text(node.child_by_field_name(cs.FIELD_OPERATOR)) or ""
    # A colon-ending infix name selects the operand on the right.
    field = cs.FIELD_RIGHT if member.endswith(cs.CHAR_COLON) else cs.FIELD_LEFT
    return member, node.child_by_field_name(field)


def _hides_function(ident: Node, name: str, cpp: bool) -> bool:
    """Whether a parameter, a local or a local enumerator takes the name."""
    if cpp and ident.type != cs.TS_CPP_IDENTIFIER:
        return False
    return name in cpp_utils.cpp_enclosing_function_value_names(
        ident, exclude_functions=not cpp
    ) or name in local_enumerator_names(ident)


def _python_run_calls(
    caller: Node, calls: list[Node], queries: LanguageQueries
) -> list[Node]:
    # A call in the caller's own annotations runs when its `def` does,
    # and one in a local's annotation never runs: neither is a call
    # the caller makes (issue #2873).
    spans = py_utils.unrun_annotation_spans(caller, queries[cs.QUERY_LANGUAGE])
    if not spans:
        return calls
    return [
        node
        for node in calls
        if not any(
            start <= node.start_byte and node.end_byte <= end for start, end in spans
        )
    ]


@dataclass(slots=True)
class _CallScanContext:
    # Per-invocation state _ingest_function_calls hands every call node it
    # scans: the caller, its language flags and bound resolvers, and the
    # lazily-built alias maps shared across the caller's call nodes.
    caller_node: Node
    caller_qn: str
    caller_spec: tuple[str, str, str]
    module_qn: str
    language: cs.SupportedLanguage
    queries: Mapping[cs.SupportedLanguage, LanguageQueries]
    class_context: str | None
    call_name_cache: dict[int, str | None] | None
    local_var_types: dict[str, str] | None
    span_bindings: list[tuple[int, int, str, str]]
    caller_params: frozenset[str]
    is_java: bool
    is_csharp: bool
    is_js_ts: bool
    is_cpp: bool
    is_python: bool
    is_flow_lang: bool
    is_arg_ref_lang: bool
    cpp_template_params: frozenset[str]
    resolve_func: Callable[..., tuple[str, str] | None]
    resolve_builtin: Callable[[str], tuple[str, str] | None] | None
    resolve_cpp_op: Callable[[str, str], tuple[str, str] | None] | None
    ensure_rel: Callable[..., None]
    scala_bindings: dict[str, list[ScalaBinding]] | None = None
    # The names each scope's own declarations bind, read when first asked for.
    callback_bindings: dict[Node, NameBindings] = dataclasses.field(
        default_factory=dict
    )
    alias_map: dict[str, str] | None = None
    # local -> (factory qn, whether the factory resolved exactly)
    factory_aliases: dict[str, tuple[str, bool]] | None = None
    cpp_local_lambdas: dict[str, list[tuple[int, int, Node | None]]] | None = None
    cpp_local_aliases: dict[str, list[tuple[str, int, int]]] | None = None
    php_properties: dict[Node, dict[str, Node]] | None = None
    php_scope_classes: php_class_names.ScopeCache | None = None
    rust_bounds: dict[str, list[str]] | None = None
    cpp_indirection: dict[str, int] | None = None
    cpp_receivers: _CppReceivers | None = None
    generics: generic_receivers.CallerGenerics | None = None
    py_flow: FlowBindings | None = None
    py_comprehensions: dict[int, tuple[Node, ...]] | None = None
    py_receiver_types: ReceiverTypes | None = None
    py_param_types: dict[str, str] | None = None
    py_class_bindings: dict[int, dict[str, list[Node]]] = dataclass_field(
        default_factory=dict
    )
    span_bindings_by_name: dict[str, list[tuple[int, int, str]]] | None = None
    dart_bindings: dict[str, list[tuple[int, int]]] | None = None

    @property
    def py_caller(self) -> Node | None:
        # The body the Python-only flow analysis reads; None elsewhere.
        return self.caller_node if self.is_python else None


class _FlowTargets(NamedTuple):
    # What the bindings reaching a Python call decide: the callables a bare
    # call through a rebound local goes to, or one type view per type a
    # rebound receiver can hold there. Either is the whole answer. Each
    # callee carries the resolver's verdict on the binding that names it.
    callees: tuple[tuple[str, str, CallVerdict], ...]
    views: tuple[dict[str, str], ...]
    incomplete: bool = False


# A binding a bare call goes through names something callable.
_FLOW_CALLABLE_LABELS = frozenset({NodeType.FUNCTION, NodeType.METHOD, NodeType.CLASS})
# The receiver name a with statement's manager is resolved through. Not a
# Python identifier, so it can never collide with a real local.
_WITH_MANAGER_PROBE = "with-manager"


# Bodies of their own: a `with` inside one is that body's, not its parent's.
_PY_OWN_SCOPES = frozenset(
    {cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION, cs.TS_PY_LAMBDA}
)


def _python_with_managers(caller: Node) -> list[tuple[Node, Node, bool]]:
    """Each context manager expression a body enters, with its `with` item
    and whether its statement is `async`; nested defs and classes are their
    own callers."""
    found: list[tuple[Node, Node, bool]] = []
    for statement in _python_with_statements(caller):
        is_async = any(c.type == cs.TS_PY_ASYNC for c in statement.children)
        found.extend(
            (item, manager, is_async) for item, manager in _with_managers(statement)
        )
    return found


def _python_with_statements(caller: Node) -> Iterator[Node]:
    stack = list(caller.children)
    while stack:
        node = stack.pop()
        if node.type in _PY_OWN_SCOPES:
            continue
        if node.type == cs.TS_PY_WITH_STATEMENT:
            yield node
        stack.extend(node.children)


def _with_managers(statement: Node) -> list[tuple[Node, Node]]:
    # A parenthesized item list nests its items one level down.
    found: list[tuple[Node, Node]] = []
    items = [n for n in statement.named_children if n.type != cs.TS_PY_BLOCK]
    while items:
        item = items.pop()
        if item.type != cs.TS_PY_WITH_ITEM:
            items.extend(item.named_children)
        elif (manager := _with_item_manager(item)) is not None:
            found.append((item, manager))
    return found


def _with_item_manager(item: Node) -> Node | None:
    # `with m as x:` enters m.
    value = item.child_by_field_name(cs.FIELD_VALUE)
    if value is not None and value.type == cs.TS_PY_AS_PATTERN:
        return value.named_children[0] if value.named_children else None
    return value


_TYPED_LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.PYTHON,
        cs.SupportedLanguage.JS,
        cs.SupportedLanguage.TS,
        cs.SupportedLanguage.TSX,
        cs.SupportedLanguage.JAVA,
        cs.SupportedLanguage.CSHARP,
        cs.SupportedLanguage.LUA,
        cs.SupportedLanguage.GO,
        cs.SupportedLanguage.CPP,
        cs.SupportedLanguage.RUST,
        cs.SupportedLanguage.DART,
    }
)

# C and C++ share the function_definition/declarator shape, so the callee
# name lives in a nested declarator (no `name` field), needing the libclang
# declarator-aware extractor rather than a plain child_by_field_name("name").
_C_FAMILY_LANGUAGES = frozenset({cs.SupportedLanguage.C, cs.SupportedLanguage.CPP})
# The node kinds a C++ type written in a function body registers as.
_CPP_LOCAL_TYPE_NODE_TYPES = frozenset({NodeType.CLASS, NodeType.UNION, NodeType.ENUM})
_JS_TS_LANGUAGES = cs.JS_TS_LANGUAGES
_JS_TS_LOOP_AND_CATCH_NODES = frozenset(
    {cs.TS_JS_FOR_STATEMENT, cs.TS_JS_FOR_IN_STATEMENT, cs.TS_JS_CATCH_CLAUSE}
)
# Python callers whose own bindings shadow module and class names for the
# whole body (issue #2666); a class body or module is excluded on purpose.
_PY_LOCAL_SCOPE_CALLERS = frozenset({cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_LAMBDA})
# The receivers a test, a cast or a container can give a type to.
_PY_TYPED_RECEIVERS = frozenset(
    {cs.TS_PY_IDENTIFIER, cs.TS_PY_SUBSCRIPT, cs.TS_PY_CALL}
)
# A callee written as a name or attribute may be a typed instance; one written
# as a call (`Dispatcher()(1)`) is typed by what that call returns.
_PY_INSTANCE_CALLEE_TYPES = frozenset(
    {cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE, cs.TS_PY_CALL}
)

# Declarator kinds for the symbol-index value chase (issue #989). OPAQUE
# marks an introduction whose value cannot be known statically (a loop or
# catch binding, an uninitialised declarator): it wins scoping and refuses
# typing. PARAM is a parameter, carried with its callable so a declared type
# (annotation or JSDoc) can be read; the value chase refuses it like OPAQUE.
_JS_DECL_PLAIN = "plain"
_JS_DECL_DESTRUCTURED = "destructured"
_JS_DECL_OPAQUE = "opaque"
_JS_DECL_PARAM = "param"
# Every class shape whose body a `this.f` read can belong to.
_JS_TS_ANY_CLASS_NODES = frozenset(
    {*cs.JS_TS_CLASS_NODES, cs.TS_ABSTRACT_CLASS_DECLARATION}
)
# The class members whose `static` keyword decides what `this` is inside.
_JS_CLASS_MEMBER_TYPES = frozenset(
    {cs.TS_METHOD_DEFINITION, cs.TS_PUBLIC_FIELD_DEFINITION, cs.TS_JS_FIELD_DEFINITION}
)
# Expressions that write their target.
_JS_FIELD_WRITE_TYPES = frozenset(
    {
        cs.TS_JS_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_UPDATE_EXPRESSION,
    }
)
# Languages whose instance field initializers run at construction time, so
# their calls belong to the enclosing class's constructor (issue #3339).
_FIELD_INITIALIZER_LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.JS,
        cs.SupportedLanguage.TS,
        cs.SupportedLanguage.TSX,
        cs.SupportedLanguage.JAVA,
        cs.SupportedLanguage.CSHARP,
    }
)
# Languages where a class may be declared inside a function/method body
# (a JS/TS function, a Java method-local class): the definition pass
# registers such a class under its enclosing function's scope
# (`module.make.Svc`), so the call pass must build its qn with the same
# scope builder or every edge from it dangles off a phantom `module.Svc`
# (issue #3339; Greptile P1 on #3526). C# cannot declare a class inside a
# method, so it never needs this fallback.
_FUNCTION_SCOPED_CLASS_LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.JS,
        cs.SupportedLanguage.TS,
        cs.SupportedLanguage.TSX,
        cs.SupportedLanguage.JAVA,
    }
)
# Callable-valued expressions whose bodies run when invoked, not at
# construction: a Java/C# lambda or a C# anonymous method assigned to a
# field. They are not in those languages' `function_node_types`, so the
# initializer-value walk must name them explicitly, or their bodies'
# calls would be attributed to the constructor (Greptile review).
_INITIALIZER_DEFERRED_NODE_TYPES = frozenset(
    {
        cs.TS_JAVA_LAMBDA_EXPRESSION,
        cs.TS_CSHARP_LAMBDA_EXPRESSION,
        cs.TS_CSHARP_ANONYMOUS_METHOD_EXPRESSION,
    }
)
# The class-body member type holding a field initializer, per language.
_JS_TS_FIELD_NODE_TYPES = frozenset(
    {cs.TS_PUBLIC_FIELD_DEFINITION, cs.TS_JS_FIELD_DEFINITION}
)


class _TsTypeArg(NamedTuple):
    """A type argument of an alias reference, read where it was written."""

    node: Node
    module_qn: str
    scope: _TsTypeScope


class _TsTypeScope(NamedTuple):
    """Type parameters bound while reading through aliases (issue #3276).

    `Maybe<Box>` against `type Maybe<T> = T | null` reads `T | null` with
    `T` bound to `Box`; `depth` counts the aliases followed, so a chain that
    refers back to itself is abandoned.
    """

    bindings: Mapping[str, _TsTypeArg]
    depth: int


_NO_TS_SCOPE = _TsTypeScope({}, 0)


def _ts_type_reference_name(node: Node) -> str | None:
    # `Box`, or the `Array` of `Array<Box>`.
    name_node = (
        node.child_by_field_name(cs.FIELD_NAME)
        if node.type == cs.TS_GENERIC_TYPE
        else node
    )
    return safe_decode_text(name_node) if name_node is not None else None


class _JsValueContext(NamedTuple):
    module_qn: str
    language: cs.SupportedLanguage
    class_context: str | None


class _ReceiverDeclaration(NamedTuple):
    """What a JS/TS call site declares its receiver to be (issue #2609).

    `foreign` means the declaration names a type the project does not define
    (a built-in, a library type, `any`); otherwise `qn` is the first-party
    type whose inheritance chain may confirm a method binding.
    """

    qn: str
    foreign: bool
    from_chain: bool = False


# Ancestors bounding a `let`/`const` declaration's scope (mirrors the
# type-inference engine's set).
_JS_SCOPE_CONTAINER_TYPES = frozenset(
    {
        "statement_block",
        "switch_body",
        "for_statement",
        "for_in_statement",
    }
)


# Languages with argument-REFERENCE edges but no interprocedural
# callable-param flow: passing a function keeps it reachable (REFERENCES),
# while invocation edges stay with the flow languages.
_ARG_REF_ONLY_LANGUAGES = frozenset(
    {
        cs.SupportedLanguage.CSHARP,
        cs.SupportedLanguage.DART,
        cs.SupportedLanguage.PHP,
        cs.SupportedLanguage.LUA,
    }
)
_DART_VALUE_WRAPPER_TYPES = frozenset(
    {cs.TS_DART_LIST_LITERAL, cs.TS_DART_SET_OR_MAP_LITERAL, cs.TS_DART_ARGUMENT}
)
# Scopes that bound a Dart local/parameter declaration for getter-read
# shadowing; a declaration hides a same-name getter only inside them. A loop
# variable scopes its for_statement, a catch parameter its try_statement.
_DART_SHADOW_SCOPE_TYPES = frozenset(
    {
        cs.TS_DART_BLOCK,
        cs.TS_DART_FUNCTION_EXPRESSION,
        cs.TS_DART_LOCAL_FUNCTION_DECLARATION,
        cs.TS_DART_FOR_STATEMENT,
        cs.TS_DART_TRY_STATEMENT,
    }
)
_DART_LOCAL_DECLARATION_TYPES = frozenset(
    {
        cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION,
        cs.TS_DART_INITIALIZED_IDENTIFIER,
    }
)
# Statement scopes whose binder is live only AFTER its declaration: the
# for-in iterable and the try body precede theirs and read the getter. A
# block-scoped local needs no such split: Dart scopes it to the whole block
# and rejects reads before the declaration at compile time.
_DART_STATEMENT_SCOPE_TYPES = frozenset(
    {cs.TS_DART_FOR_STATEMENT, cs.TS_DART_TRY_STATEMENT}
)
# Parents whose direct identifier is never a value read: member/cascade
# selectors carry the chain passes' members, a label names a parameter,
# catch parameters only BIND names, and a signature's identifier is the
# DECLARED name (the module pass walks class bodies for field initializers,
# so signatures are in view there).
_DART_NON_READ_PARENT_TYPES = (
    frozenset(
        {
            cs.TS_DART_LABEL,
            cs.TS_DART_FORMAL_PARAMETER,
            cs.TS_DART_UNCONDITIONAL_ASSIGNABLE_SELECTOR,
            cs.TS_DART_CONDITIONAL_ASSIGNABLE_SELECTOR,
            cs.TS_DART_CASCADE_SELECTOR,
            cs.TS_DART_CATCH_PARAMETERS,
        }
    )
    | cs.DART_SIGNATURE_TYPES
)


# Nodes walked down a call's left spine before giving up on counting calls:
# a long operator chain (`(a + b + ... ).m()`) is not a receiver chain.
_CHAIN_SPINE_WALK_LIMIT = cs.MAX_RECEIVER_CHAIN_HOPS * 8


def _cpp_without_parentheses(operand: Node | None) -> Node | None:
    """`(a)` and `((a))` as `a`."""
    while operand is not None and operand.type == cs.TS_PARENTHESIZED_EXPRESSION:
        operand = operand.named_children[0] if operand.named_children else None
    return operand


def _is_cpp_dereference(operand: Node) -> bool:
    """Whether `operand` is `*p`, as opposed to another pointer expression (`&a`)."""
    return (
        operand.type == cs.TS_CPP_POINTER_EXPRESSION
        and safe_decode_text(operand.child_by_field_name(cs.FIELD_OPERATOR)) == "*"
    )


def _calls_through_this(language: cs.SupportedLanguage | None, call_node: Node) -> bool:
    """Whether a call with a receiver makes it on the caller's own object:
    `this->label()`, `(*this).label()`, `$this->label()`.

    PHP and C++ name a call on any other receiver by its bare method too
    (`$other->label()`, `a.b.label()`), so only the call's shape tells the
    resolver which ones may reach an inherited method. A Dart call's name
    keeps every receiver but `this` / `super`, so each one its name leaves
    bare is on the caller's own object, unless a parameter or local of the
    name hides it.
    """
    match language:
        case cs.SupportedLanguage.DART:
            return True
        case cs.SupportedLanguage.PHP:
            receiver = call_node.child_by_field_name(cs.FIELD_OBJECT)
            return (
                call_node.type in cs.PHP_MEMBER_CALL_TYPES
                and receiver is not None
                and receiver.type == cs.TS_PHP_VARIABLE_NAME
                and safe_decode_text(receiver) == cs.PHP_THIS
            )
        case cs.SupportedLanguage.CPP:
            callee = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
            return (
                callee is not None
                and callee.type == cs.TS_CPP_FIELD_EXPRESSION
                and _is_this_receiver(callee)
            )
    return False


def _dart_through_this(call_node: Node) -> bool:
    # Whether a Dart call selector's chain starts at `this` (`this.label()`):
    # the call's name drops the receiver, but a local of the name cannot
    # hide a member reached through it (Greptile on PR #3240).
    start = _dart_chain_start(call_node)
    return start is not None and start.type == cs.TS_DART_THIS


def _dart_chain_start(call_node: Node) -> Node | None:
    # What a Dart call selector's chain starts at: the node before its
    # selectors (`make` in `make().label()`, `this` in `this.label()`).
    prev = call_node.prev_named_sibling
    while prev is not None and prev.type == cs.TS_DART_SELECTOR:
        prev = prev.prev_named_sibling
    return prev


def _chain_root_call(
    language: cs.SupportedLanguage | None, call_node: Node
) -> tuple[Node, str] | None:
    """The first call of the receiver chain `call_node` ends, and the name
    it calls: `make()` in `make()->label()`. In Dart that is the selector
    right after the chain's first name; in C++ the innermost call of the
    call's own type down its left spine."""
    if language == cs.SupportedLanguage.DART:
        return _dart_chain_root_call(call_node)
    return _cpp_chain_root_call(call_node)


def _dart_chain_root_call(call_node: Node) -> tuple[Node, str] | None:
    # The selector right after the chain's first name, and that name.
    start = _dart_chain_start(call_node)
    root = start.next_named_sibling if start is not None else None
    if root is None or root.type != cs.TS_DART_SELECTOR:
        return None
    return root, safe_decode_text(start) or ""


def _cpp_chain_root_call(call_node: Node) -> tuple[Node, str] | None:
    # The innermost call of the call's own type down its left spine, and
    # the name it calls.
    root = None
    node = call_node
    for _ in range(_CHAIN_SPINE_WALK_LIMIT):
        # `child(0)` raises on a leaf rather than returning None.
        if node.child_count == 0 or (node := node.child(0)) is None:
            break
        if node.type == call_node.type:
            root = node
    if root is None:
        return None
    callee = root.child_by_field_name(cs.TS_FIELD_FUNCTION)
    return root, safe_decode_text(_cpp_bare_callee(callee) or callee) or ""


def _cpp_bare_callee(callee: Node | None) -> Node | None:
    # The name a bare C++ call names: `make` in `make()` and in `make<int>()`,
    # whose template arguments do not change which `make` is found (Greptile
    # on PR #3240).
    if callee is not None and callee.type == cs.TS_CPP_TEMPLATE_FUNCTION:
        callee = callee.child_by_field_name(cs.FIELD_NAME)
    return callee if callee is not None and callee.type == cs.TS_IDENTIFIER else None


def _is_this_receiver(member: Node) -> bool:
    """Whether a C++ member access is `this->m` or `(*this).m`."""
    receiver = _cpp_without_parentheses(
        member.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    )
    if receiver is not None and _is_cpp_dereference(receiver):
        receiver = receiver.child_by_field_name(cs.TS_FIELD_ARGUMENT)
    return receiver is not None and receiver.type == cs.CppNodeType.THIS


def _exceeds_receiver_chain_cap(call_node: Node) -> bool:
    """Whether `call_node` ends a receiver chain of too many calls (#2262).

    Every call in an n-hop chain (`a.m().m()...`) is resolved on its own
    text, which holds the whole receiver, so each pass over it made one long
    chain O(n^2). Walking the leftmost spine and counting nodes of the
    call's own type measures the chain in O(cap) without reading its text.
    """
    call_type = call_node.type
    calls = 0
    node = call_node
    for _ in range(_CHAIN_SPINE_WALK_LIMIT):
        # `child(0)` raises on a leaf rather than returning None.
        if node.child_count == 0:
            return False
        node = node.child(0)
        if node is None:
            return False
        if node.type == call_type:
            calls += 1
            if calls >= cs.MAX_RECEIVER_CHAIN_HOPS:
                return True
    return False


def _in_member_initializer(call_node: Node) -> bool:
    # Whether a C++ call initializes a member: in a constructor's
    # member-initializer list, or as a default member initializer
    # (`int next_ = Start();`, Greptile on PR #2948). Both run in the
    # class's scope though the module's calls read them.
    node = call_node.parent
    while node is not None and node.type not in cs.CPP_NESTED_SCOPE_NODE_TYPES:
        if node.type == cs.CppNodeType.FIELD_INITIALIZER_LIST or (
            node.type == cs.CppNodeType.FIELD_DECLARATION
            and node.parent is not None
            and node.parent.type == cs.TS_CPP_FIELD_DECLARATION_LIST
        ):
            return True
        node = node.parent
    return False


def _has_no_receiver(call_node: Node, language: cs.SupportedLanguage) -> bool:
    # PHP and C/C++ name a member call by its bare method name too
    # (`$bag->count()` and `count($xs)` both read `count`; `a.b.max()` reads
    # `max`), so only the call's shape tells that it has no receiver and so
    # names no method of another class (issue #2575). A C++ template call
    # (`make<int>()`) is as bare as `make()` (PR #3240).
    if language == cs.SupportedLanguage.PHP:
        return call_node.type == cs.TS_PHP_FUNCTION_CALL_EXPRESSION
    if language in _C_FAMILY_LANGUAGES:
        return (
            _cpp_bare_callee(call_node.child_by_field_name(cs.TS_FIELD_FUNCTION))
            is not None
        )
    return False


def _class_qn_for_calls(
    class_node: Node,
    module_qn: str,
    class_name: str,
    language: cs.SupportedLanguage,
    queries: Mapping[cs.SupportedLanguage, LanguageQueries],
) -> str:
    # A C++ class inside a namespace, or a NESTED class (Outer.Inner), is bound
    # by the definition pass through its enclosing scope (qn `module.ns.Class`
    # / `module.Outer.Inner`); the bare `module.class_name` join drops those
    # ancestors, dangling every inline method's CALLS source off a phantom
    # node. Use the SAME builders the definition pass uses so the qns agree.
    if language == cs.SupportedLanguage.SCALA:
        parts = scoped_name_parts(
            class_node, LANGUAGE_FQN_SPECS[language], module_qn, None
        )
        if parts:
            return cs.SEPARATOR_DOT.join([module_qn, *parts])
    if language == cs.SupportedLanguage.CPP:
        return cpp_utils.build_qualified_name(class_node, module_qn, class_name)
    if language == cs.SupportedLanguage.PHP and (
        anonymous_qn := php_utils.anonymous_class_qn(class_node, module_qn)
    ):
        return anonymous_qn
    if language in _FUNCTION_SCOPED_CLASS_LANGUAGES:
        # The definition pass's scope builder subsumes the nested build
        # below (an enclosing class is a scope too) and also covers a
        # class declared inside a function/method, whose segment the
        # nested build and the bare `module.class_name` join both drop:
        # a local class's calls must attribute to the registered
        # `module.make.Svc`, not to a phantom `module.Svc`
        # (issue #3339; Greptile P1 on #3526).
        if scoped_qn := _scoped_class_qn_for_calls(
            class_node, module_qn, class_name, language
        ):
            return scoped_qn
    return (
        build_nested_qualified_name_for_class(
            class_node, module_qn, class_name, queries[language][cs.QUERY_CONFIG]
        )
        or f"{module_qn}{cs.SEPARATOR_DOT}{class_name}"
    )


def _scoped_class_qn_for_calls(
    class_node: Node,
    module_qn: str,
    class_name: str,
    language: cs.SupportedLanguage,
) -> str | None:
    # The definition pass's qualified name for the class: the FQN spec's
    # scope walk over the class's ancestors, so an enclosing function or
    # method contributes its segment exactly as the registered node has
    # it. No file path is available in the call pass; the C# namespace
    # fold that needs it is not attempted here, which is safe because
    # C# cannot declare a class inside a method.
    fqn_config = LANGUAGE_FQN_SPECS.get(language)
    if fqn_config is None:
        return None
    parts = scoped_name_parts(class_node.parent, fqn_config, module_qn, None)
    if not parts:
        return None
    return (
        f"{module_qn}{cs.SEPARATOR_DOT}"
        f"{cs.SEPARATOR_DOT.join(parts)}{cs.SEPARATOR_DOT}{class_name}"
    )


def _cpp_scoped_bindings(
    scopes: list[tuple[int, int, str, bool]],
    name: str,
    type_name: str,
    local_qn: str,
) -> list[tuple[int, int, str, str]]:
    # Each C++ declaration of `name` as a span binding, widest first: a
    # qualified one keeps the bare type name, which the module-wide lookup
    # resolves to the class the qualifier names; an unqualified one binds
    # the local type.
    bindings = [
        (start, end, name, type_name if qualified else local_qn)
        for start, end, scope_name, qualified in scopes
        if scope_name == name
    ]
    bindings.sort(key=lambda binding: binding[0] - binding[1])
    return bindings


class _CppTypeWindow:
    """The type map as each C++ use sees it, moved from one use to the next.

    A spanned name is bound by the narrowest of its declarations whose window
    holds the use. One map is updated in place, so a function with thousands
    of locals and calls costs their sum and not their product.
    """

    def __init__(
        self, declared: dict[str, str], spans: list[tuple[int, int, str, str]]
    ) -> None:
        self._declared = declared
        self._opening = sorted(spans, key=lambda span: span[0])
        self._start()

    def _start(self) -> None:
        self.types = dict(self._declared)
        self._point = self._next = 0
        self._closing: list[tuple[int, str]] = []
        # Each name's open windows, the narrowest last.
        self._open: dict[str, list[tuple[int, int, str]]] = {}

    def at(self, point: int) -> dict[str, str]:
        if point < self._point:
            self._start()
        self._point = point
        changed: set[str] = set()
        while self._next < len(self._opening) and self._opening[self._next][0] <= point:
            start, end, name, bound = self._opening[self._next]
            self._next += 1
            if end > point:
                insort_left(
                    self._open.setdefault(name, []),
                    (start - end, end, bound),
                    key=lambda window: window[0],
                )
                heappush(self._closing, (end, name))
                changed.add(name)
        while self._closing and self._closing[0][0] <= point:
            changed.add(heappop(self._closing)[1])
        for name in changed:
            windows = self._open[name]
            while windows and windows[-1][1] <= point:
                windows.pop()
            if windows:
                self.types[name] = windows[-1][2]
            elif name in self._declared:
                self.types[name] = self._declared[name]
            else:
                self.types.pop(name, None)
        return self.types


@dataclass(slots=True, frozen=True)
class _CppReceivers:
    """What the project declares about a receiver used in one scope."""

    resolver: CallResolver
    module_qn: str
    class_context: str | None
    # Whether an overload takes the arguments of a call.
    takes: Callable[[Node, str], bool]
    # The names declared through a pointer or as an array.
    indirect: Callable[[], Mapping[str, int]]

    def factory(self, call: Node) -> str | None:
        return self.resolver.cpp_factory_result(
            call, self.module_qn, self.class_context, partial(self.takes, call)
        )

    def field(self, owner: str | None, name: str) -> str | None:
        if (owner := owner or self.class_context) is None:
            return None
        return self.resolver.cpp_field_type(owner, name, self.module_qn)

    def method(self, owner: str | None, name: str, call: Node) -> str | None:
        if (owner := owner or self.class_context) is None:
            return None
        return self.resolver.cpp_method_result(
            owner, name, self.module_qn, partial(self.takes, call)
        )

    def indexed(self, collection: str, base: Node) -> str | None:
        operator = cs.CPP_OPERATOR_SUBSCRIPT_NAME
        if (
            base.type == cs.TS_IDENTIFIER and safe_decode_text(base) in self.indirect()
        ) or not self.resolver.cpp_declares_member(
            collection, operator, self.module_qn
        ):
            # An element of an array of `collection`.
            return collection
        return self.resolver.cpp_method_result(
            collection, operator, self.module_qn, lambda _: True
        )

    def unaliased(self, type_name: str | None) -> str | None:
        written = type_name and self.resolver.cpp_unaliased_wrapper(type_name)
        if (
            written
            and self.class_context
            and written.startswith(cs.CPP_STD_NAMESPACE + cs.SEPARATOR_DOT)
        ):
            # What a wrapper holds may be a type of the class around the call.
            scoped = self.resolver.cpp_type_in_scope(written, self.class_context)
            return scoped or written
        return written


def _dart_scope_span(decl: Node, walk_root: Node) -> tuple[int, int]:
    # The byte span a declaration shadows: its nearest enclosing scope, with
    # statement scopes (for/try) starting at the declaration END because the
    # for-in iterable and the try body precede their binder. No scope
    # ancestor (a signature parameter) falls through to the whole body.
    anc = decl.parent
    while anc is not None and anc is not walk_root:
        if anc.type in _DART_SHADOW_SCOPE_TYPES:
            if anc.type in _DART_STATEMENT_SCOPE_TYPES:
                return (decl.end_byte, anc.end_byte)
            return (anc.start_byte, anc.end_byte)
        anc = anc.parent
    return (walk_root.start_byte, walk_root.end_byte)


def _dart_is_owned_function_body(node: Node) -> bool:
    # A function_body belonging to a top-level function or class member has
    # its OWN caller pass; a closure's or local function's body does not (a
    # Dart lambda's reads attribute to the enclosing scope), so only bodies
    # NOT under a nested-scope node are skipped by the module walks.
    return (
        node.type == cs.TS_DART_FUNCTION_BODY
        and (parent := node.parent) is not None
        and parent.type not in cs.DART_NESTED_SCOPE_NODE_TYPES
    )


def _go_literal_element_inner(element: Node) -> Node | None:
    # {keyed_element(value=literal_element) | literal_element}: the element
    # wraps the bare value one level down.
    value = (
        element.child_by_field_name(cs.FIELD_VALUE)
        if element.type == cs.TS_GO_KEYED_ELEMENT
        else element
    )
    if value is None or value.type != cs.TS_GO_LITERAL_ELEMENT:
        return None
    return value.named_children[0] if value.named_children else None


def _dart_declared_names(node: Node) -> list[str]:
    # The name(s) a parameter, local declaration, loop variable, catch
    # parameter, or pattern binding binds; anything else declares nothing.
    node_type = node.type
    if node_type in (cs.TS_DART_FORMAL_PARAMETER, cs.TS_DART_CATCH_PARAMETERS):
        return [
            name
            for child in node.named_children
            if child.type == cs.TS_DART_IDENTIFIER and (name := safe_decode_text(child))
        ]
    if (
        node_type in _DART_LOCAL_DECLARATION_TYPES
        or node_type == cs.TS_DART_FOR_LOOP_PARTS
    ):
        # `for (final total in xs)`: the FIRST identifier is the loop
        # variable, the second the iterable expression.
        first = next(
            (
                child
                for child in node.named_children
                if child.type == cs.TS_DART_IDENTIFIER
            ),
            None,
        )
        name = safe_decode_text(first) if first is not None else None
        return [name] if name else []
    if node_type == cs.TS_DART_PATTERN_VARIABLE_DECLARATION:
        return _dart_pattern_bound_names(node)
    return []


def _dart_pattern_bound_names(node: Node) -> list[str]:
    # `var (alpha, beta) = rhs` binds every identifier inside the *_pattern
    # subtree; the RHS expression binds nothing.
    names: list[str] = []
    stack = [
        child
        for child in node.named_children
        if child.type.endswith(cs.DART_PATTERN_NODE_SUFFIX)
    ]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_DART_IDENTIFIER and (
            name := safe_decode_text(current)
        ):
            names.append(name)
        stack.extend(current.named_children)
    return names


def _dart_is_bare_read(node: Node) -> bool:
    # A bare-identifier getter read, INCLUDING a receiver-position chain head:
    # `_wonders.length` reads the `_wonders` getter even though the member
    # pass only emits for the final member (issue #873). Only a head invoked
    # directly (`f(x)` = identifier + selector(argument_part)) belongs to the
    # call pass; a label's identifier names a parameter, and a selector's
    # own identifier is the member the chain pass already handled.
    following = node.next_named_sibling
    if following is not None and (
        following.type == cs.TS_DART_ARGUMENT_PART
        or (
            following.type == cs.TS_DART_SELECTOR
            and any(
                child.type == cs.TS_DART_ARGUMENT_PART
                for child in following.named_children
            )
        )
    ):
        return False
    parent = node.parent
    if parent is None or parent.type in _DART_NON_READ_PARENT_TYPES:
        return False
    if (
        parent.type == cs.TS_DART_ASSIGNABLE_EXPRESSION
        and parent.named_child_count == 1
    ):
        return False
    if parent.type == cs.TS_DART_FOR_LOOP_PARTS:
        # The FIRST identifier of a for-in is the loop BINDER, not a read;
        # the iterable position after it reads normally.
        first = next(
            (
                child
                for child in parent.named_children
                if child.type == cs.TS_DART_IDENTIFIER
            ),
            None,
        )
        if first is not None and first.start_byte == node.start_byte:
            return False
    return True


_PY_PROPERTY_TARGETS = cs.PY_ATTRIBUTE_TARGET_CONTAINERS | cs.PY_UNPACKING_VALUE_TYPES
_PY_SETTER_STATEMENTS = frozenset(
    {cs.TS_PY_ASSIGNMENT, cs.TS_PY_FOR_STATEMENT, cs.TS_PY_FOR_IN_CLAUSE}
)
# The property accessors an expression runs, by what its place does to it.
_PY_READS: tuple[str, ...] = (cs.PY_PROPERTY_GETTER,)
_PY_WRITES: tuple[str, ...] = (cs.PY_PROPERTY_SETTER,)
_PY_DELETES: tuple[str, ...] = (cs.PY_PROPERTY_DELETER,)
_PY_READS_AND_WRITES: tuple[str, ...] = _PY_READS + _PY_WRITES
_PY_NEITHER: tuple[str, ...] = ()


def _python_target_roles(parent: Node, target: Node) -> tuple[str, ...] | None:
    """The accessors `target` runs as a target of `parent`, or None where
    `parent` does not write or delete it."""
    if parent.type == cs.TS_PY_DELETE_STATEMENT:
        return _PY_DELETES
    if parent.type == cs.TS_PY_AS_PATTERN_TARGET:
        return _PY_WRITES
    if parent.child_by_field_name(cs.TS_FIELD_LEFT) != target:
        return None
    if parent.type == cs.TS_PY_AUGMENTED_ASSIGNMENT:
        return _PY_READS_AND_WRITES
    if parent.type not in _PY_SETTER_STATEMENTS:
        return None
    if (
        parent.type == cs.TS_PY_ASSIGNMENT
        and parent.child_by_field_name(cs.TS_FIELD_RIGHT) is None
    ):
        return _PY_NEITHER
    return _PY_WRITES


# Python nested-scope boundaries and sequence-literal node types used when
# scanning a scope for dispatch tables of function references.
_PY_SCOPE_BOUNDARY_TYPES = frozenset(
    {
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_PY_DECORATED_DEFINITION,
    }
)
_PY_SEQUENCE_LITERAL_TYPES = frozenset({cs.TS_PY_LIST, cs.TS_PY_SET, cs.TS_PY_TUPLE})
# Dispatch-table literals whose values may name handler functions: Python dict
# and JS/TS object (key/value pairs), Python list/set/tuple and JS/TS array
# (positional elements). All use the `pair`/named-child shapes handled below.
_DICT_LIKE_COLLECTION_TYPES = frozenset({cs.TS_PY_DICTIONARY, cs.TS_OBJECT})
_SEQUENCE_LIKE_COLLECTION_TYPES = _PY_SEQUENCE_LITERAL_TYPES | frozenset({cs.TS_ARRAY})
# Python nodes that transparently wrap first-class values one level down:
# sequence literals, a bare multi-value return (expression_list), and
# parentheses. Dict pairs and ternaries need field-aware handling, matched
# separately in _expand_py_first_class_values.
_PY_VALUE_WRAPPER_TYPES = _PY_SEQUENCE_LITERAL_TYPES | frozenset(
    {cs.TS_PY_EXPRESSION_LIST, cs.TS_PARENTHESIZED_EXPRESSION}
)
# A Java/C# object creation: its call name is the constructed TYPE, so the
# resolver must not offer a same-named method or function (issue #1629).
_OBJECT_CREATION_NODE_TYPES = frozenset(
    {
        cs.TS_OBJECT_CREATION_EXPRESSION,
        cs.TS_CSHARP_IMPLICIT_OBJECT_CREATION_EXPRESSION,
        cs.TS_SCALA_INSTANCE_EXPRESSION,
    }
)
# Languages whose `new X(...)` names a TYPE, never a method or function.
_NEW_CONSTRUCTS_LANGUAGES = frozenset(
    {cs.SupportedLanguage.JAVA, cs.SupportedLanguage.CSHARP, cs.SupportedLanguage.SCALA}
)
# What `x = f(); x()` can call through: f's returns are recorded for
# functions and methods only (a class call returns an instance).
_FLOW_PRODUCER_LABELS = (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)

_CALLABLE_NODE_LABELS = (
    cs.NodeLabel.FUNCTION,
    cs.NodeLabel.METHOD,
    cs.NodeLabel.CLASS,
)
# Node types of a call argument that may name a callable: a bare identifier
# (Python/Go/JS/TS), a Python attribute (self.method), a Go selector (x.Method),
# or a JS/TS member expression (obj.method).
_FLOW_ARG_REF_TYPES = frozenset(
    {
        cs.TS_PY_IDENTIFIER,
        cs.TS_PY_ATTRIBUTE,
        cs.TS_SELECTOR_EXPRESSION,
        cs.TS_MEMBER_EXPRESSION,
    }
)
# Node types of a value that hands a callable over BY NAME, in every language
# the argument-reference path serves: the flow-arg names above, a C# member
# access or generic method group, a Dart tear-off's `.name` selector (its
# argument unwraps to the last selector), a C++ qualified, template or field
# name, and a JS shorthand property. (C++ address-of is checked on its own in
# `_names_a_callable`.) An operator expression is absent on purpose: it
# computes a value, and its text resolved as a name against a builtin receiver
# gave `builtin.Array.prototype.length - start` (issue #2438).
_CALLBACK_REF_TYPES = _FLOW_ARG_REF_TYPES | frozenset(
    {
        cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION,
        cs.TS_CSHARP_GENERIC_NAME,
        cs.TS_DART_SELECTOR,
        cs.TS_CPP_QUALIFIED_IDENTIFIER,
        cs.TS_CPP_TEMPLATE_FUNCTION,
        cs.TS_CPP_FIELD_EXPRESSION,
        cs.TS_SHORTHAND_PROPERTY_IDENTIFIER,
    }
)
# Qualified-name prefix marking a resolved callee as a builtin rather than a
# first-party function whose body the call chain can be followed into.
_BUILTIN_QN_PREFIX = f"{cs.BUILTIN_PREFIX}{cs.SEPARATOR_DOT}"
# C/C++ expression nodes whose call name is a synthesized operator_*, the
# ones whose operand type may direct or suppress the binding.
_CPP_OPERATOR_EXPRESSION_TYPES = frozenset(
    {
        cs.TS_CPP_BINARY_EXPRESSION,
        cs.TS_CPP_UNARY_EXPRESSION,
        cs.TS_CPP_UPDATE_EXPRESSION,
    }
)
# Transparent wrappers a bound arrow may sit behind in its declarator:
# parens and TS casts (`const f = ((x) => ...) as T`). Climbed when
# recovering the arrow's binding name so it is not treated as anonymous.
_TS_BINDING_WRAPPER_TYPES = cs.TS_CAST_WRAPPER_TYPES | {cs.TS_PARENTHESIZED_EXPRESSION}
# Assignment node type -> RHS field, per language family: Python `assignment`
# and JS/TS `assignment_expression` (client.post = fn) carry the RHS in
# `right`; a JS/TS `variable_declarator` (const cb = handler) carries it in
# `value`. Go binds a func value the same way; its RHS sits behind an
# expression_list, unwrapped in the walker.
_ASSIGNMENT_RHS_FIELDS = {
    cs.TS_PY_ASSIGNMENT: cs.TS_FIELD_RIGHT,
    cs.TS_ASSIGNMENT_EXPRESSION: cs.TS_FIELD_RIGHT,
    # A JS/TS logical-assign default (`obj.when ??= (p) => {...}`, `x ||= fn`)
    # stores the RHS function for later dynamic dispatch, exactly like a plain
    # assignment, so its RHS is scanned the same way (same `right` field). Only a
    # callable RHS (an inline arrow or a name resolving to a function) yields an
    # edge; a data RHS (`count += 1`) resolves to nothing and adds none.
    cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION: cs.TS_FIELD_RIGHT,
    # A JS/TS class field can store a named function or an inline method.
    cs.TS_JS_FIELD_DEFINITION: cs.FIELD_VALUE,
    cs.TS_PUBLIC_FIELD_DEFINITION: cs.FIELD_VALUE,
    cs.TS_VARIABLE_DECLARATOR: cs.FIELD_VALUE,
    cs.TS_GO_VAR_SPEC: cs.FIELD_VALUE,
    cs.TS_GO_SHORT_VAR_DECLARATION: cs.TS_FIELD_RIGHT,
    cs.TS_GO_ASSIGNMENT_STATEMENT: cs.TS_FIELD_RIGHT,
}
# RHS node types that name a callable value: a bare identifier, a Python
# attribute (mod.fn), a JS/TS member expression (handlers.run), or a Go
# selector (pkg.Fn).
_ASSIGNMENT_RHS_REF_TYPES = frozenset(
    {
        cs.TS_PY_IDENTIFIER,
        cs.TS_PY_ATTRIBUTE,
        cs.TS_MEMBER_EXPRESSION,
        cs.TS_GO_SELECTOR_EXPRESSION,
    }
)
# JSX nodes that carry a component name (self-closing and opening; a
# closing element repeats the name, so a paired element emits once).
_JSX_NAMED_ELEMENT_TYPES = frozenset(
    {"jsx_self_closing_element", cs.TS_JSX_OPENING_ELEMENT}
)
# What a JSX tag can render: a function or class component (an arrow bound to
# a const registers as a Function). An Interface/Type/Enum of the same name is
# never renderable, so a tag resolving to one is a name collision (issue #2535).
_JSX_COMPONENT_TARGET_TYPES = frozenset(
    {cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD, cs.NodeLabel.CLASS}
)
# Inline function values in an object literal (`{ onSuccess: () => {} }`): the
# JS/TS definition pass registers these as their own nodes named by the key
# (scope.onSuccess), so a passed object of callbacks must reference each or
# every TanStack-style callback reports as dead.
# Generator expressions are inline function values like the other two
# (issue #994): a registered node with no reference path is an orphan.
_INLINE_FUNC_VALUE_TYPES = frozenset(
    {
        cs.TS_ARROW_FUNCTION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_GENERATOR_FUNCTION,
        # PHP closures use their own node. The arrow form shares the JS
        # `arrow_function` name, so it was already in this set (issue #3117).
        cs.TS_PHP_ANONYMOUS_FUNCTION,
    }
)
# JS/TS scopes that bind their own parameters (and, for a named function
# expression, their own name) for the lexical receiver resolution of #988.
_JS_LEXICAL_CALLABLE_SCOPES = frozenset(
    {
        cs.TS_ARROW_FUNCTION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_METHOD_DEFINITION,
    }
)
# Declarations hoisted to function/module scope.
_JS_LEXICAL_HOISTED_DECLARATIONS = frozenset(
    {cs.TS_FUNCTION_DECLARATION, cs.TS_GENERATOR_FUNCTION_DECLARATION}
)
_JS_LOOPS = frozenset(
    {
        cs.TS_JS_FOR_STATEMENT,
        cs.TS_JS_FOR_IN_STATEMENT,
        cs.TS_JS_WHILE_STATEMENT,
        cs.TS_DO_STATEMENT,
    }
)
_JS_DECLARATION_PARTS = frozenset(
    {
        cs.TS_VARIABLE_DECLARATOR,
        cs.TS_LEXICAL_DECLARATION,
        cs.TS_VARIABLE_DECLARATION,
    }
)
# Inline values that ARE callables when held by a declarator; generators
# included (a `const gen = function* () {...}` receiver is invocable).
_JS_INLINE_CALLABLE_VALUE_TYPES = _INLINE_FUNC_VALUE_TYPES | {cs.TS_GENERATOR_FUNCTION}
# A call of these with an identifier for its function names no receiver.
_BARE_CALL_TYPES = {
    cs.SupportedLanguage.CSHARP: cs.TS_CSHARP_INVOCATION_EXPRESSION,
    cs.SupportedLanguage.RUST: cs.TS_RS_CALL_EXPRESSION,
}
# A PHP closure and a Lua function expression are inline function values
# only in their own language: the same node type names a DECLARATION in
# Python, C++ and Scala, which can never sit in argument position.
_LANG_INLINE_FUNC_VALUE_TYPES: dict[cs.SupportedLanguage, frozenset[str]] = {
    cs.SupportedLanguage.PHP: frozenset({cs.TS_PHP_ANONYMOUS_FUNCTION}),
    cs.SupportedLanguage.LUA: frozenset({cs.TS_LUA_FUNCTION_DEFINITION}),
}
# Declarations that bind a VALUE name for the receiver index: classes, TS
# enums (compiled to vars) and namespaces/modules (compiled to objects).
# What stands between a declaration and the block that sees it: `export`, and
# a `case`, which shares its scope with the whole switch body.
_JS_TRANSPARENT_HOLDERS = frozenset(
    {cs.TS_EXPORT_STATEMENT, cs.TS_JS_SWITCH_CASE, cs.TS_JS_SWITCH_DEFAULT}
)
_JS_VALUE_TYPE_DECLARATIONS = frozenset(
    {
        cs.TS_CLASS_DECLARATION,
        cs.TS_CLASS_EXPRESSION,
        cs.TS_ENUM_DECLARATION,
        cs.TS_INTERNAL_MODULE,
        cs.TS_MODULE,
    }
)
# JS/TS function scopes that REBIND `this` per call (a plain function /
# generator / function expression), as opposed to an arrow_function (inherits
# `this` lexically) or a method_definition / class-field arrow (binds `this` to
# the instance). Used to tell whether a `this.M()` call site lexically refers to
# the enclosing class instance.
_JS_THIS_REBINDING_FUNC_TYPES: frozenset[str] = frozenset(
    t
    for t in cs.JS_TS_FUNCTION_NODES
    if t not in (cs.TS_ARROW_FUNCTION, cs.TS_METHOD_DEFINITION)
)


def _scope_qn_candidates(scope_qn: str) -> list[str]:
    # The scope itself plus its duplicate-variant-stripped form (`useStore@27`
    # -> `useStore`): the def pass registers nested/anon members under the
    # NATURAL qn while the caller may carry the variant suffix. Registry-guarded,
    # so a scope without a twin adds nothing.
    # Compare against the STRIPPED form rather than testing for the marker
    # character: a C# verbatim identifier (`@event`) contains it without
    # carrying a marker, and would otherwise add a duplicate candidate that
    # is merely the scope again (issue #2017).
    natural = qn_markers.natural_qn(scope_qn)
    if natural == scope_qn:
        return [scope_qn]
    return [scope_qn, natural]


def _scoped_candidates(scope_qn: str, names: Iterable[str]) -> set[str]:
    # Every reference path that names a member of the caller's scope must try
    # the variant-stripped scope too; building the candidates in one place
    # keeps a new path from repeating the object-literal gap, where only the
    # inline-argument path tried it.
    return {
        f"{scope}{cs.SEPARATOR_DOT}{name}"
        for scope in _scope_qn_candidates(scope_qn)
        for name in names
    }


def _names_a_callable(node: Node) -> bool:
    # C/C++ also hands a function over by its address (`run(&Cls::m)`), the
    # one operator expression that names rather than computes; a dereference
    # (`*p`) or any other operator does not.
    if node.type == cs.TS_CPP_POINTER_EXPRESSION:
        operator = node.child_by_field_name(cs.FIELD_OPERATOR)
        return operator is not None and safe_decode_text(operator) == "&"
    return node.type in _CALLBACK_REF_TYPES


def _is_inline_func_value(node: Node, language: cs.SupportedLanguage | None) -> bool:
    return node.type in _INLINE_FUNC_VALUE_TYPES or (
        language is not None
        and node.type in _LANG_INLINE_FUNC_VALUE_TYPES.get(language, frozenset())
    )


def _csharp_binding_scope(caller: Node, call: Node) -> Node:
    """The node whose declarations a bare call in `caller` can read."""
    if caller.type in cs.TS_CSHARP_NESTED_SCOPE_TYPES:
        # A local function can capture its declaring method's delegate.
        scope, holder = caller, caller.parent
        while holder is not None:
            if holder.type in cs.CSHARP_LOCAL_FN_HOST_TYPES:
                scope = holder
            holder = holder.parent
        return scope
    # A field's initializer runs for the file or its type, whose other
    # members bind nothing here: read the field alone.
    node = call
    while node != caller and node.parent is not None:
        if node.parent.type == cs.TS_CSHARP_DECLARATION_LIST:
            return node
        node = node.parent
    return caller


def _csharp_declared_value(node: Node, scope: Node) -> str | None:
    """The name of the local, parameter or pattern variable `node` declares."""
    if node.type == cs.TS_CSHARP_IMPLICIT_PARAMETER:
        return safe_decode_text(node)
    if node.type == cs.TS_CSHARP_FOREACH_STATEMENT:
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        is_name = left is not None and left.type == cs.TS_CSHARP_IDENTIFIER
        return safe_decode_text(left) if is_name else None
    if node.type not in cs.CSHARP_VALUE_DECLARATIONS or (
        scope.type in cs.CSHARP_FIELD_DECLARATIONS
        and node.parent is not None
        and node.parent.parent == scope
    ):
        return None
    return safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))


def _csharp_declaring_scope(decl: Node, root: Node) -> tuple[int, int]:
    scope = decl
    while scope != root and scope.type not in cs.CSHARP_LOCAL_SCOPE_TYPES:
        if scope.parent is None:
            break
        scope = scope.parent
    return scope.start_byte, scope.end_byte


def _callback_reference(
    node: Node, language: cs.SupportedLanguage | None
) -> tuple[Node | None, str | None]:
    """The function a callback instantiates in Go (`run(apply[int])`), and
    the name the callback is found by."""
    if language == cs.SupportedLanguage.GO and (base := go_instantiated_value(node)):
        return base, safe_decode_text(base)
    name = _callback_arg_name(node, language)
    if name and language == cs.SupportedLanguage.CSHARP:
        # `Callback<int>` passes the method group with explicit type
        # arguments; methods register generic-free, so strip them.
        name = name.split(cs.CHAR_ANGLE_OPEN, 1)[0]
    return None, name


def _flow_arg_name(
    node: Node, language: cs.SupportedLanguage
) -> tuple[Node | None, str | None]:
    """The function an argument instantiates in Go (`run(apply[int])`), and
    the name the argument flows by; no name when it is no reference."""
    base = go_instantiated_value(node) if language == cs.SupportedLanguage.GO else None
    if base is None and node.type not in _FLOW_ARG_REF_TYPES:
        return None, None
    return base, safe_decode_text(base or node)


def _callback_arg_name(node: Node, language: cs.SupportedLanguage | None) -> str | None:
    # Only a name can hand a callable over. The whole source text of any
    # other argument (`items.length - start`, `-x`, `xs[0]`) was resolved
    # as if it were one (issue #2438).
    if not _names_a_callable(node):
        return None
    # A Lua local or parameter hides a same-name function, which the
    # name-based resolver cannot see: `show(view)` with a local `view`
    # string would reference the module's `view` function.
    if (
        language == cs.SupportedLanguage.LUA
        and node.type == cs.TS_LUA_IDENTIFIER
        and lua_utils.is_local_value(node)
    ):
        return None
    return safe_decode_text(node)


def _first_class_value_children(
    node: Node, is_dart: bool, is_js_ts: bool = False
) -> list[Node] | None:
    # The wrapped value nodes a container/branch node hands onward, or None
    # for a leaf that IS the first-class value.
    if node.type in _PY_VALUE_WRAPPER_TYPES:
        return list(node.named_children)
    if is_dart and node.type in _DART_VALUE_WRAPPER_TYPES:
        return _dart_collection_values(node)
    if node.type == cs.TS_PY_DICTIONARY:
        return _py_dict_values(node)
    if node.type in (cs.TS_PY_CONDITIONAL_EXPRESSION, cs.TS_JS_TERNARY_EXPRESSION):
        return _conditional_result_operands(node, is_dart)
    # A TS cast (`(() => {}) as any`, `fn satisfies T`, `cb!`) is transparent for
    # first-class-value resolution: the wrapped value is the first named child.
    if node.type in cs.TS_CAST_WRAPPER_TYPES and node.named_children:
        return [node.named_children[0]]
    # A JS/TS short-circuit operator (`fn ?? (() => {})`, `a || cb`) binds one of
    # its OPERANDS as the value, exactly like Python's boolean_operator; JS/TS
    # spells it `binary_expression`. Gated to JS/TS: Go and C also use
    # `binary_expression` with `||`/`&&`, where a bare-name operand resolves to a
    # boolean, not a callable, and expanding it would fabricate a phantom edge.
    if (
        is_js_ts
        and node.type == cs.TS_BINARY_EXPRESSION
        and (operator := node.child_by_field_name(cs.FIELD_OPERATOR)) is not None
        and safe_decode_text(operator) in cs.JS_SHORT_CIRCUIT_OPERATORS
    ):
        return list(node.named_children)
    if (
        is_dart
        and node.type.endswith("_expression")
        # A scope-opening node (function_expression) IS the first-class
        # value; only flat operator nodes hand a swallowed ternary onward.
        and node.type not in cs.DART_NESTED_SCOPE_NODE_TYPES
        and (kids := node.named_children)
        and kids[-1].type == cs.TS_PY_CONDITIONAL_EXPRESSION
    ):
        # tree-sitter-dart parses low-precedence operators OVER the ternary
        # (`a + b > 0 ? f : null` -> additive_expression(a, +,
        # conditional_expression(...))), swallowing the conditional as the
        # LAST child of the operator node; its result operands are still the
        # handed-over values (issue #873).
        return [kids[-1]]
    if node.type == cs.TS_PY_BOOLEAN_OPERATOR:
        return [
            operand
            for operand in (
                node.child_by_field_name(cs.TS_FIELD_LEFT),
                node.child_by_field_name(cs.TS_FIELD_RIGHT),
            )
            if operand is not None
        ]
    return None


def _dart_collection_values(node: Node) -> list[Node]:
    # A Dart MAP stores each value inside a `pair` node's value field
    # (`{"tap": onTap}`); a set exposes its elements directly; a typed
    # literal's `type_arguments` child carries types, never values.
    children: list[Node] = []
    for child in node.named_children:
        if child.type == cs.TS_DART_TYPE_ARGUMENTS:
            continue
        if child.type == cs.TS_DART_PAIR:
            if (pair_value := child.child_by_field_name(cs.FIELD_VALUE)) is not None:
                children.append(pair_value)
            continue
        children.append(child)
    return children


def _python_collection_owns_value(node: Node) -> bool:
    """Whether the collection walk of the scope around `node` reaches it."""
    if node.type != cs.TS_PY_DICTIONARY and node.type not in _PY_SEQUENCE_LITERAL_TYPES:
        return False
    # A decorator, a default or a base executes in the enclosing scope, whose
    # collection walk stops at the definition: let the call argument supply
    # the site. The module's walk reads class bodies, a function's does not.
    inner, holder = node, node.parent
    in_class = False
    while holder is not None:
        if holder.type in (cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION):
            if inner.type != cs.TS_PY_BLOCK:
                return False
            if holder.type == cs.TS_PY_FUNCTION_DEFINITION:
                return not in_class
            in_class = True
        elif inner.type == cs.TS_PY_DECORATOR:
            return False
        inner, holder = holder, holder.parent
    return True


def _decorated_class(node: Node, boundary_types: frozenset[str]) -> Node | None:
    """The class a decorator wraps, where the walk reads class bodies. The
    decorator's own arguments belong to its call."""
    if node.type != cs.TS_PY_DECORATED_DEFINITION:
        return None
    definition = node.child_by_field_name(cs.FIELD_DEFINITION)
    if (
        definition is None
        or definition.type != cs.TS_PY_CLASS_DEFINITION
        or definition.type in boundary_types
    ):
        return None
    return definition


def _py_dict_values(node: Node) -> list[Node]:
    return [
        pair_value
        for pair in node.named_children
        if pair.type == cs.TS_PY_PAIR
        and (pair_value := pair.child_by_field_name(cs.FIELD_VALUE)) is not None
    ]


def _conditional_result_operands(node: Node, is_dart: bool) -> list[Node]:
    # tree-sitter-python exposes NO field names on conditional_expression
    # (child_by_field_name returns None for every operand), so the result
    # operands are positional: [body, condition, alternative]. A shape that
    # is not exactly three named operands falls back to all of them,
    # over-referencing rather than dropping a branch.
    operands = list(node.named_children)
    if len(operands) != 3:
        return operands
    # Dart and JS/TS (`ternary_expression`) order [condition, consequence,
    # alternative]; Python (`conditional_expression`) orders [body, condition,
    # alternative]. Pick the two result operands, never the truthiness-tested one.
    condition_first = is_dart or node.type == cs.TS_JS_TERNARY_EXPRESSION
    return [operands[1], operands[2]] if condition_first else [operands[0], operands[2]]


def _js_symbol_member_call_parts(call_node: Node) -> tuple[str, str] | None:
    # `recv[kSym].method(...)` -> ("kSym", "method"); None for other shapes.
    func = call_node.child_by_field_name(cs.FIELD_FUNCTION)
    if func is None or func.type != cs.TS_MEMBER_EXPRESSION:
        return None
    obj = func.child_by_field_name(cs.FIELD_OBJECT)
    prop = func.child_by_field_name(cs.FIELD_PROPERTY)
    if obj is None or prop is None or obj.type != cs.TS_SUBSCRIPT_EXPRESSION:
        return None
    index = obj.child_by_field_name(cs.TS_FIELD_INDEX)
    if index is None or index.type != cs.TS_IDENTIFIER:
        return None
    sym_name = safe_decode_text(index)
    method = safe_decode_text(prop)
    if not sym_name or not method:
        return None
    return sym_name, method


def _iife_wrapper_inner(target: Node) -> Node | None:
    # One value-transparent wrapper layer: parens and casts wrap their
    # operand, the comma operator yields its LAST operand. None stops the
    # peel (no wrapper, or an empty one).
    if target.type == cs.TS_PARENTHESIZED_EXPRESSION:
        return next(
            (child for child in target.named_children if child.type != cs.TS_COMMENT),
            None,
        )
    if target.type == cs.TS_JS_SEQUENCE_EXPRESSION:
        return target.named_children[-1] if target.named_children else None
    if target.type in cs.TS_CAST_WRAPPER_TYPES:
        return next(iter(target.named_children), None)
    return None


def _body_function_nodes(
    body_node: Node,
    function_query: Query | None,
    sorted_func_nodes: list[Node] | None,
    func_node_starts: list[int] | None,
) -> list[Node] | None:
    # The function nodes inside a class body: sliced from the pre-sorted
    # capture list when the caller has one, else queried directly. None when
    # the language has no function query at all.
    if sorted_func_nodes is not None and func_node_starts is not None:
        body_end = body_node.end_byte
        lo = bisect_left(func_node_starts, body_node.start_byte)
        hi = bisect_right(func_node_starts, body_end)
        return [n for n in sorted_func_nodes[lo:hi] if n.end_byte <= body_end]
    if not function_query:
        return None
    captures = sorted_captures(QueryCursor(function_query), body_node)
    return captures.get(cs.CAPTURE_FUNCTION, [])


def _in_rust_macro_definition(ident: Node) -> bool:
    parent = ident.parent
    while parent:
        if parent.type == cs.TS_RS_MACRO_DEFINITION:
            return True
        if parent.type in (cs.TS_RS_IMPL_ITEM, cs.TS_RS_TRAIT_ITEM):
            return False
        parent = parent.parent
    return False


def _find_call_arguments_node(call_node: Node) -> Node | None:
    if call_node.type == cs.TS_GO_TYPE_CONVERSION_EXPRESSION and go_instantiated_callee(
        call_node
    ):
        return call_node
    args_node = call_node.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args_node is not None:
        return args_node
    # C# target-typed `new(...)` and PHP constructors (including `new self`
    # and `new static`) expose their argument list as an unfielded child.
    # A closure passed here needs its REFERENCES edge too (#3655).
    args_node = next(
        (
            child
            for child in call_node.named_children
            if child.type == cs.TS_CSHARP_ARGUMENT_LIST
            or (
                call_node.type == cs.TS_PHP_OBJECT_CREATION_EXPRESSION
                and child.type == cs.TS_ARGUMENTS
            )
        ),
        None,
    )
    if args_node is not None:
        return args_node
    return _dart_call_arguments_node(call_node)


def _dart_call_arguments_node(call_node: Node) -> Node | None:
    if (
        call_node.type in cs.DART_CONSTRUCTION_NODE_TYPES
        or call_node.type in cs.DART_CONSTRUCTOR_DELEGATION_TYPES
    ):
        # `new X(...)`, `const X(...)`, `X<T>.named(...)` and a constructor's
        # `: this(...)` / `: super(...)` clause hold their `arguments` node
        # directly.
        return next(
            (
                child
                for child in call_node.named_children
                if child.type == cs.TS_DART_ARGUMENTS
            ),
            None,
        )
    if call_node.type == cs.TS_DART_RELATIONAL_EXPRESSION:
        # `X<T>(arg)` mis-parsed as a chained comparison (issue #2010): the
        # one argument is the parenthesised operand after the outer `>`.
        return dart_utils.generic_call_argument(call_node)
    # Dart has no call-expression node: a selector/cascade_section wraps its
    # arguments in an argument_part holding the real `arguments` node one
    # level down.
    for part in call_node.named_children:
        if part.type == cs.TS_DART_ARGUMENT_PART:
            return next(
                (
                    grand
                    for grand in part.named_children
                    if grand.type == cs.TS_DART_ARGUMENTS
                ),
                None,
            )
    return None


def _add_dart_named_argument(child: Node, keyword: dict[str, Node]) -> None:
    # A named value is a `named_argument` whose label child names it and
    # whose last named child is the expression.
    label = next(
        (grand for grand in child.named_children if grand.type == cs.TS_DART_LABEL),
        None,
    )
    value_node = child.named_children[-1] if child.named_children else None
    name_node = (
        label.named_children[0] if label is not None and label.named_children else None
    )
    if (
        name_node is not None
        and value_node is not None
        and value_node is not label
        and (name := safe_decode_text(name_node)) is not None
    ):
        keyword[name] = value_node


def _add_py_keyword_argument(child: Node, keyword: dict[str, Node]) -> None:
    name_node = child.child_by_field_name(cs.FIELD_NAME)
    value_node = child.child_by_field_name(cs.FIELD_VALUE)
    if (
        name_node is not None
        and value_node is not None
        and (name := safe_decode_text(name_node)) is not None
    ):
        keyword[name] = value_node


def _split_call_arguments(args_node: Node) -> tuple[list[Node], dict[str, Node]]:
    if args_node.type == cs.TS_GO_TYPE_CONVERSION_EXPRESSION:
        operand = args_node.child_by_field_name(cs.TS_GO_FIELD_OPERAND)
        return ([operand] if operand else []), {}
    positional: list[Node] = []
    keyword: dict[str, Node] = {}
    for child in args_node.named_children:
        # C# wraps every argument expression in an `argument` node (which
        # may carry a ref/out modifier or a name: colon); Dart wraps
        # positional values the same way. Unwrap to the expression itself,
        # its LAST named child, so downstream reference-type checks see
        # the identifier, not the wrapper.
        if (
            child.type in (cs.TS_CSHARP_ARGUMENT, cs.TS_DART_ARGUMENT)
            and child.named_children
        ):
            child = child.named_children[-1]
        if child.type == cs.TS_DART_NAMED_ARGUMENT:
            _add_dart_named_argument(child, keyword)
        elif child.type == cs.TS_PY_KEYWORD_ARGUMENT:
            _add_py_keyword_argument(child, keyword)
        else:
            positional.append(child)
    return positional, keyword


_PY_UNPACKING_FLAGS = {
    cs.TS_PY_LIST_SPLAT: cs.KEY_STAR_ARGS,
    cs.TS_PY_DICTIONARY_SPLAT: cs.KEY_STAR_KWARGS,
}


def call_site_properties(node: Node) -> PropertyDict:
    """Edge-site properties for the expression that produced an edge (#1522).

    Every site carries its span; a node with an argument list (a call, a
    constructor invocation) also carries `arg_count` and the keyword names
    it passes, so a consumer can check arity at the site without re-parsing.
    A reference site (a bare function value, an attribute read) has no
    argument list and carries the span alone.

    A Python `*rest` or `**opts` passes an unknown number of arguments, so
    it is flagged instead of counted. Counted as one positional, it made
    `send(req, **opts)` pass two positionals to `def send(request,
    **kwargs)`, a `too_many` that failed `cgr check` on code that runs
    (issue #2635). The split itself keeps the unpacking in `positional`:
    the callback passes read argument slots from it.
    """
    props = node_site_properties(node)
    if node.type == cs.TS_DART_SELECTOR:
        # A Dart call node is the argument-list selector alone; the site
        # starts at the callee so a rename finds the name in it (#2769).
        row, col = dart_utils.dart_call_site_start(node).start_point
    else:
        # A member call's node spans its receiver, so every hop of a chain
        # began where the chain begins: callers showed the wrong line for a
        # multi-line chain, and two `.put(...)` hops of one chain merged into
        # one edge on their shared (line, col) (issue #3166). The site starts
        # at the name.
        row, col = call_site_start(node)
    props[cs.KEY_LINE] = row + 1
    props[cs.KEY_COL] = col
    args_node = _find_call_arguments_node(node)
    if args_node is not None:
        positional, keyword = _split_call_arguments(args_node)
        written = 0
        for argument in positional:
            if (flag := _PY_UNPACKING_FLAGS.get(argument.type)) is not None:
                props[flag] = True
            else:
                written += 1
        props[cs.KEY_ARG_COUNT] = written + len(keyword)
        props[cs.KEY_KWARG_NAMES] = list(keyword)
        if _count_unknown(args_node, positional):
            props[cs.KEY_SPREAD_ARGS] = True
        if (qualifier := _call_qualifier(node)) is not None:
            props[cs.KEY_CALL_QUALIFIER] = qualifier
    return props


def _count_unknown(args_node: Node, positional: list[Node]) -> bool:
    """Whether the call passes a number of values its arguments do not show.

    Counted as one argument, `f(...args)` would read as too few for
    `f(a, b)` on a call that type-checks (issue #2517). A tagged template
    passes its strings array and one value per substitution, not the
    fragments its node holds.
    """
    if args_node.type == cs.TS_TEMPLATE_STRING:
        return True
    return any(
        argument.type in _SPREAD_ARGUMENTS for argument in positional
    ) or _passes_every_result(args_node, positional)


def _passes_every_result(args_node: Node, positional: list[Node]) -> bool:
    """Go's `f(pair())`: a lone call argument passes all of `pair`'s results.

    Go is the one grammar with an `argument_list` under a `source_file` root
    (Rust's list is `arguments`, C's root a `translation_unit`), and only
    this shape is walked up to its root.
    """
    if (
        args_node.type not in (cs.TS_ARGUMENT_LIST, cs.TS_GO_TYPE_CONVERSION_EXPRESSION)
        or len(positional) != 1
        or positional[0].type != cs.TS_GO_CALL_EXPRESSION
    ):
        return False
    root = args_node
    while root.parent is not None:
        root = root.parent
    return root.type == cs.TS_GO_SOURCE_FILE


# Arguments passing an unknown number of values. PHP's `argument` wrapper is
# unwrapped with C#'s, which shares its node type, so the unpacking is seen.
_SPREAD_ARGUMENTS = frozenset(
    {
        cs.TS_SPREAD_ELEMENT,
        cs.TS_GO_VARIADIC_ARGUMENT,
        cs.TS_PHP_VARIADIC_UNPACKING,
    }
)


def _call_qualifier(node: Node) -> str | None:
    """What a Rust or C# call is written through, for receiver counting.

    `S::m(s, 1)` passes the receiver that `s.m(1)` leaves implicit, and so
    does C#'s `Util.Ext(s, 1)` against `s.Ext(1)` (issue #2517). A path, or
    a C# name that binds no value at the call, records its last segment
    (`S`, `Self`, `Util`); a value records "": every Rust `.` call, and a
    C# call through a local, parameter, field or property, `this`, a
    literal or `s?.Ext(1)`. A bare call records nothing.
    """
    function = node.child_by_field_name(cs.FIELD_FUNCTION)
    if function is None:
        return None
    if node.type == cs.TS_CSHARP_INVOCATION_EXPRESSION:
        return _csharp_call_qualifier(node, function)
    if node.type != cs.TS_RS_CALL_EXPRESSION:
        return None
    if function.type == cs.TS_GENERIC_FUNCTION:
        # `S::m::<u8>(s)`: the turbofish wraps the path.
        function = function.child_by_field_name(cs.FIELD_FUNCTION)
    if function is None:
        return None
    if function.type == cs.TS_SCOPED_IDENTIFIER:
        path = function.child_by_field_name(cs.TS_RS_FIELD_PATH)
        return (_last_name(path) or None) if path is not None else None
    # C++ shares the node type; only Rust's carries a `value` field.
    if (
        function.type == cs.TS_RS_FIELD_EXPRESSION
        and function.child_by_field_name(cs.FIELD_VALUE) is not None
    ):
        return ""
    return None


# A bare C# callee: `Ext(s, 1)` under `using static`, receiver as argument.
_CSHARP_BARE_CALLEES = frozenset({cs.TS_CSHARP_IDENTIFIER, cs.TS_CSHARP_GENERIC_NAME})


def _csharp_call_qualifier(call: Node, function: Node) -> str | None:
    if function.type in _CSHARP_BARE_CALLEES:
        return None
    if function.type != cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION:
        # `s?.Ext(1)` and every other non-member form take it from a value.
        return ""
    left = function.child_by_field_name(cs.TS_CSHARP_FIELD_EXPRESSION)
    head = left
    while head is not None and head.type == cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION:
        head = head.child_by_field_name(cs.TS_CSHARP_FIELD_EXPRESSION)
    if head is None:
        return ""
    if head.type == cs.TS_CSHARP_IDENTIFIER:
        # A string named `Util` makes `Util.Ext(1, 2)` an instance call
        # even where an extension class `Util` exists (Greptile, #2832).
        name = safe_decode_text(head)
        if not name or csharp_utils.binds_value(call, name):
            return ""
    elif head.type != cs.TS_CSHARP_ALIAS_QUALIFIED_NAME:
        # `this.Util`, `Make().Util`, a literal: a value.
        return ""
    return _last_name(left)


def _last_name(node: Node | None) -> str:
    """The last segment of a plain or dotted name, "" for anything else."""
    if node is None:
        return ""
    if node.type == cs.TS_IDENTIFIER:
        return safe_decode_text(node) or ""
    if node.type in (
        cs.TS_SCOPED_IDENTIFIER,
        cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION,
        cs.TS_CSHARP_ALIAS_QUALIFIED_NAME,
    ):
        return _last_name(node.child_by_field_name(cs.FIELD_NAME))
    # Rust `<S as Trait>` and other non-name paths still name a type.
    if node.type == "bracketed_type":
        return " ".join((safe_decode_text(node) or "").split())
    return ""


# What a file can define twice under one name.
_TWIN_LABELS = frozenset({cs.NodeLabel.FUNCTION, cs.NodeLabel.CLASS})


def _preserves_verdict[**P, R](
    fn: Callable[Concatenate[CallProcessor, P], R],
) -> Callable[Concatenate[CallProcessor, P], R]:
    # The resolver's verdict belongs to the call node being emitted; the
    # passes that resolve a call's ARGUMENTS (callable flow, function
    # references, callable parameters) go through the resolver too and would
    # otherwise overwrite it before the edge reads it back (issue #1526).
    @wraps(fn)
    def wrapper(self: CallProcessor, *args: P.args, **kwargs: P.kwargs) -> R:
        saved = self._resolver.last_verdict
        saved_member = self._resolver.last_bound_member
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._resolver.last_verdict = saved
            self._resolver.last_bound_member = saved_member

    return wrapper


def _site_scoped[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Restore the processor's current edge-site node when the pass returns.

    A pass sets `_site_node` as it visits nodes so every edge it emits picks
    up that site; restoring the previous value on exit keeps a nested pass
    from leaking its last node into the edges its caller emits afterwards.
    """

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        self = args[0]
        assert isinstance(self, CallProcessor)
        prev = self._site_node
        prev_resolution = self._resolution
        try:
            return fn(*args, **kwargs)
        finally:
            self._site_node = prev
            self._resolution = prev_resolution

    return wrapper


_GO_SCOPE_TYPES = frozenset(
    {
        cs.TS_GO_FUNCTION_DECLARATION,
        cs.TS_GO_METHOD_DECLARATION,
        cs.TS_GO_FUNC_LITERAL,
    }
)
# Each is an implicit block for a declaration inside it: a `case` clause's
# body is its own scope without braces, so a type declared under `case 0:`
# is invisible to the `default:` arm (#1747 review).
_GO_BLOCK_TYPES = frozenset(
    {
        cs.TS_GO_BLOCK,
        cs.TS_GO_EXPRESSION_CASE,
        cs.TS_GO_TYPE_CASE,
        cs.TS_GO_COMMUNICATION_CASE,
        cs.TS_GO_DEFAULT_CASE,
    }
)
_Point = tuple[int, int]
_Span = tuple[_Point, _Point]


def _go_innermost_block_end(node: Node, block_end: _Point | None) -> _Point | None:
    """The innermost block end in force below `node`: its own end for a
    function, or for a block-like node already inside one; else inherited."""
    if node.type in _GO_SCOPE_TYPES or (
        block_end is not None and node.type in _GO_BLOCK_TYPES
    ):
        return (node.end_point[0], node.end_point[1])
    return block_end


def _go_type_declarations_by_name(
    root: Node,
) -> dict[str, list[tuple[int, _Span | None]]]:
    """(1-based line, visible span or None) per `type` declaration, by name.

    One walk answers every name in the file. Each composite literal of a
    shadowed type used to walk the whole file for its own name, which cost
    O(literals x file size) per file (issue #2393). Sorted by line, the
    order the definition pass registered the variants in.
    """
    found: dict[str, list[tuple[int, _Span | None]]] = {}
    # The second item is the end point of the innermost block, or None above
    # every function.
    stack: list[tuple[Node, _Point | None]] = [(root, None)]
    while stack:
        node, block_end = stack.pop()
        block_end = _go_innermost_block_end(node, block_end)
        if node.type == cs.TS_GO_TYPE_SPEC and (
            name := safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
        ):
            start: _Point = (node.start_point[0], node.start_point[1])
            found.setdefault(name, []).append(
                (start[0] + 1, None if block_end is None else (start, block_end))
            )
        stack.extend((child, block_end) for child in node.children)
    for declarations in found.values():
        declarations.sort(key=lambda item: item[0])
    return found


def _go_variant_spans(
    variants: list[str], declarations: list[tuple[int, _Span | None]]
) -> list[_Span | None] | None:
    """One visible span (None for package level) per registry variant.

    The natural qn is the first declaration in document order; a `@line`
    variant names its declaration by line. None when the two cannot be put
    in correspondence, which keeps the caller's fan-out.
    """
    if len(declarations) != len(variants):
        return None
    by_line = dict(declarations)
    spans: list[_Span | None] = []
    for index, variant in enumerate(variants):
        marker = variant.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        # The LAST `@`, not the first: a C# verbatim identifier opens with
        # one that is part of the name, so `@event@12` names line 12 while
        # a first-`@` split reads `event@12` and gives up (issue #2017).
        # The no-marker branch tests the stripped form for the same reason.
        if qn_markers.strip_dup_marker(marker) == marker:
            if index != 0:
                return None
            spans.append(declarations[0][1])
            continue
        line = qn_markers.marker_line(marker)
        if line is None or line not in by_line:
            return None
        spans.append(by_line[line])
    return spans


def _go_composite_type_name(type_node: Node | None) -> str | None:
    """The type a Go composite literal constructs, as written: `Error`, `pkg.Error`.

    A `generic_type` (`Box[int]{...}`) constructs its base type. Anything
    else -- a slice, map, array or struct type literal -- is a container or
    an anonymous type and has no class to instantiate.
    """
    if type_node is None:
        return None
    if type_node.type == cs.TS_GO_GENERIC_TYPE:
        return _go_composite_type_name(type_node.child_by_field_name(cs.FIELD_TYPE))
    if type_node.type == cs.TS_GO_TYPE_IDENTIFIER:
        return safe_decode_text(type_node)
    if type_node.type == cs.TS_GO_QUALIFIED_TYPE:
        package = type_node.child_by_field_name(cs.FIELD_GO_PACKAGE)
        name = type_node.child_by_field_name(cs.FIELD_NAME)
        if package is None or name is None:
            return None
        return f"{safe_decode_text(package)}{cs.SEPARATOR_DOT}{safe_decode_text(name)}"
    return None


class _JsBareFile(NamedTuple):
    """What the ranges of a file's bare names are read from (#3127)."""

    root: Node
    module_qn: str
    language: cs.SupportedLanguage
    aliases: dict[str, str]
    imported: Mapping[str, str]
    declarators: Mapping[str, list[tuple[Node, Node]]]


def _js_block_holder(declaration: Node) -> Node | None:
    """The block that sees a `let`, `const` or `class` declaration."""
    parent = declaration.parent
    if parent is not None and parent.type in _JS_TRANSPARENT_HOLDERS:
        return parent.parent
    return parent


def _js_binding_varies(
    entries: list[tuple[Node | None, Node | None]],
    classes: Sequence[tuple[Node, Node]],
    root: Node,
    imported: bool,
) -> bool:
    # A name some inner scope binds reads differently from site to site, once
    # an import, a function or a class stands behind it somewhere. A name with
    # one declaration has nothing to be told from.
    if classes and len(entries) == 1:
        return False
    inner = any(scope not in (None, root, fn) for fn, scope in entries) or any(
        holder != root for holder, _ in classes
    )
    return inner and (
        imported
        or bool(classes)
        or any(fn is not None and fn != scope for fn, scope in entries)
    )


class _JsFileBindingCollector:
    """Whole-file binding index for the #988 receiver resolution.

    One pass over a JS/TS file: name -> introductions as (function node or
    None, container node or None for file-wide). Non-function introductions
    are OVER-collected on purpose (destructuring, import aliases,
    reassignment targets): each can only suppress. A `with` block makes every
    name dynamic, so the whole file collapses to an empty index and nothing
    ever resolves.

    TS declaration merging: every block of one namespace shares one scope for
    EXPORTED direct members, so those members gain one introduction per
    SIBLING block afterwards; that is exactly where merging makes them
    visible, and nowhere else. Merge groups key on (nearest NON-namespace
    container id, dotted namespace path): `A { N }` in either A block and
    `A.N` at top level all key to (program, "A.N") and merge, while a
    top-level `N` keys to (program, "N") and stays distinct. Node identity
    uses tree-sitter's stable `.id` (fresh Python wrappers over the same tree
    node compare unequal with `is`).
    """

    __slots__ = (
        "_bindings",
        "classes",
        "declarators",
        "_namespace_blocks",
        "_namespace_group_of",
        "_ns_exported",
        "_poisoned",
        "_unwrap_ts_value",
    )

    def __init__(self, unwrap_ts_value: Callable[[Node], Node]) -> None:
        self._unwrap_ts_value = unwrap_ts_value
        self._bindings: dict[str, list[tuple[Node | None, Node | None]]] = {}
        # name -> each variable declarator binding it, after its container.
        self.declarators: dict[str, list[tuple[Node, Node]]] = {}
        # name -> each class declared under it, after the block that sees it.
        self.classes: dict[str, list[tuple[Node, Node]]] = {}
        self._namespace_blocks: dict[tuple[int, str], list[Node]] = {}
        self._namespace_group_of: dict[int, tuple[int, str]] = {}
        self._ns_exported: list[tuple[str, Node | None, Node]] = []
        self._poisoned = False

    def collect(self, root: Node) -> dict[str, list[tuple[Node | None, Node | None]]]:
        stack: list[tuple[Node, Node, int, tuple[str, ...]]] = [
            (root, root, root.id, ())
        ]
        while stack:
            node, fn_container, ns_anchor, ns_path = stack.pop()
            descend, frame = self._visit(node, fn_container, ns_anchor, ns_path)
            if self._poisoned:
                return {}
            if descend:
                for child in node.named_children:
                    stack.append((child, *frame))
        self._replicate_merged_members()
        return self._bindings

    def _visit(
        self, node: Node, fn_container: Node, ns_anchor: int, ns_path: tuple[str, ...]
    ) -> tuple[bool, tuple[Node, int, tuple[str, ...]]]:
        node_type = node.type
        frame = (fn_container, ns_anchor, ns_path)
        if node_type in _JS_LEXICAL_CALLABLE_SCOPES:
            return True, self._visit_callable(node, fn_container)
        if node_type == cs.TS_CLASS_STATIC_BLOCK:
            # A static block is its own `var` scope.
            return True, (node, node.id, ())
        if node_type == cs.TS_JS_WITH_STATEMENT:
            # Dynamic scoping: no receiver in this file can be trusted.
            self._poisoned = True
            return False, frame
        if node_type == cs.TS_VARIABLE_DECLARATOR:
            self._visit_declarator(node, fn_container)
        elif node_type == cs.TS_JS_FOR_IN_STATEMENT:
            self._visit_for_in(node, fn_container)
        elif node_type == cs.TS_JS_CATCH_CLAUSE:
            param = node.child_by_field_name(cs.FIELD_PARAMETER)
            if param is not None:
                self._add_pattern(param, node)
        elif node_type in _JS_VALUE_TYPE_DECLARATIONS:
            return True, self._visit_type_binding(node, frame)
        elif node_type in ("import_alias", cs.TS_IMPORT_STATEMENT):
            # Either import form binds every identifier it contains: the
            # default/named/namespace clauses, the TS `import x =
            # require(...)` clause, and the namespace alias `import x =
            # Other.thing` (whose aliased path identifiers over-collect,
            # which can only suppress). The module path is a string.
            self._add_imported_names(node)
            return False, frame
        elif node_type in (
            cs.TS_JS_ASSIGNMENT_EXPRESSION,
            cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
        ):
            self._visit_assignment(node)
        elif node_type == cs.TS_FUNCTION_SIGNATURE:
            self._visit_function_signature(node, fn_container)
        return True, frame

    def _visit_for_in(self, node: Node, fn_container: Node) -> None:
        # Lexical loop bindings stop at the loop. A var declaration
        # or a write to an existing binding can still affect later reads.
        left = node.child_by_field_name(cs.FIELD_LEFT)
        if left is None:
            return
        kind = node.child_by_field_name(cs.FIELD_KIND)
        lexical = kind is not None and kind.type != cs.TS_JS_VAR_KIND
        self._add_pattern(left, node if lexical else fn_container)

    def _visit_function_signature(self, node: Node, fn_container: Node) -> None:
        # An ambient namespace member (`declare namespace N { export function
        # helper(): number }`) is a function_signature, yet declaration
        # merging makes it a real introduction in every sibling block of the
        # same namespace: a call there that TS resolves to the merged member
        # must not fall through to a same-named file-level function (issue
        # #996). Count-only (no function node) so it can only suppress, and
        # replicated across the merge group like other exported members;
        # file-level overload signatures stay uncollected — they denote the
        # same function as their implementation. Ambient members are exported
        # whether or not they carry the keyword, so every namespace-level
        # signature replicates.
        if fn_container.type not in (cs.TS_INTERNAL_MODULE, cs.TS_MODULE):
            return
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node is None or not (sig_name := safe_decode_text(name_node)):
            return
        if self._sibling_implementation_exists(node, sig_name):
            # An overload signature beside its implementation in the same
            # block denotes THAT implementation, not a distinct introduction;
            # counting it would discard correct resolutions to the
            # implementation. Only declaration-only signatures participate.
            return
        self._add(sig_name, None, fn_container)
        self._ns_exported.append((sig_name, None, fn_container))

    @staticmethod
    def _sibling_implementation_exists(node: Node, sig_name: str) -> bool:
        block = node.parent
        if block is not None and block.type == cs.TS_EXPORT_STATEMENT:
            block = block.parent
        if block is None:
            return False
        for sibling in block.named_children:
            candidate: Node | None = sibling
            if sibling.type == cs.TS_EXPORT_STATEMENT:
                candidate = next(iter(sibling.named_children), None)
            if candidate is None or candidate.type not in (
                cs.TS_FUNCTION_DECLARATION,
                cs.TS_GENERATOR_FUNCTION_DECLARATION,
            ):
                continue
            impl_name = candidate.child_by_field_name(cs.FIELD_NAME)
            if impl_name is not None and safe_decode_text(impl_name) == sig_name:
                return True
        return False

    def _visit_callable(
        self, node: Node, fn_container: Node
    ) -> tuple[Node, int, tuple[str, ...]]:
        params = node.child_by_field_name(cs.FIELD_PARAMETERS)
        if params is not None:
            self._add_pattern(params, node)
        elif (single := node.child_by_field_name(cs.FIELD_PARAMETER)) is not None:
            self._add_pattern(single, node)
        node_type = node.type
        if node_type in (cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION):
            # A named function expression binds its own name in its body only.
            name_node = node.child_by_field_name(cs.FIELD_NAME)
            if name_node is not None:
                self._add(safe_decode_text(name_node), node, node)
        elif node_type in _JS_LEXICAL_HOISTED_DECLARATIONS:
            self._visit_hoisted_declaration(node, fn_container)
        # A method_definition name is a property, never a binding.
        body = node.child_by_field_name(cs.FIELD_BODY) or node
        return body, body.id, ()

    def _visit_hoisted_declaration(self, node: Node, fn_container: Node) -> None:
        # Function declarations hoist; Annex B makes even a block-level one
        # function-scoped in sloppy mode, and one under a switch case is live
        # across the whole switch body, so the enclosing callable body (or
        # module) is the only container that never understates the binding's
        # reach. In strict-mode block cases this over-widens, which can only
        # suppress.
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node is None:
            return
        decl_name = safe_decode_text(name_node)
        self._add(decl_name, node, fn_container)
        if (
            decl_name
            and fn_container.type in (cs.TS_INTERNAL_MODULE, cs.TS_MODULE)
            and node.parent is not None
            and node.parent.type == cs.TS_EXPORT_STATEMENT
        ):
            self._ns_exported.append((decl_name, node, fn_container))

    def _visit_declarator(self, node: Node, fn_container: Node) -> None:
        target = node.child_by_field_name(cs.FIELD_NAME)
        declaration = node.parent
        if target is None or declaration is None:
            return
        container = self._declarator_container(declaration, fn_container)
        if container is not None:
            for bound in js_ts_utils.js_ts_pattern_names(target):
                self.declarators.setdefault(bound, []).append((container, node))
        if target.type != cs.TS_IDENTIFIER:
            self._add_pattern(target, container)
            return
        value = node.child_by_field_name(cs.FIELD_VALUE)
        fn_value: Node | None = None
        if value is not None:
            value = self._unwrap_ts_value(value)
            if value.type in _JS_INLINE_CALLABLE_VALUE_TYPES:
                fn_value = value
        target_name = safe_decode_text(target)
        self._add(target_name, fn_value, container)
        wrapper = declaration.parent
        if (
            target_name
            and wrapper is not None
            and wrapper.type == cs.TS_EXPORT_STATEMENT
            and (body := wrapper.parent) is not None
            and (ns := body.parent) is not None
            and ns.type in (cs.TS_INTERNAL_MODULE, cs.TS_MODULE)
        ):
            self._ns_exported.append((target_name, fn_value, ns))

    def _visit_type_binding(
        self, node: Node, frame: tuple[Node, int, tuple[str, ...]]
    ) -> tuple[Node, int, tuple[str, ...]]:
        # Classes, TS enums and namespaces all bind VALUE names (an enum
        # compiles to a var, a namespace to an object). A namespace/module
        # body is additionally its own scope: its members are invisible
        # outside it.
        _fn_container, ns_anchor, ns_path = frame
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None:
            bound = safe_decode_text(name_node)
            self._add(bound, None, None)
            holder = _js_block_holder(node)
            if bound and holder and node.type == cs.TS_CLASS_DECLARATION:
                self.classes.setdefault(bound, []).append((holder, node))
        if node.type not in (cs.TS_INTERNAL_MODULE, cs.TS_MODULE):
            return frame
        if name_node is not None and (ns_name := safe_decode_text(name_node)):
            ns_path = ns_path + tuple(ns_name.split(cs.SEPARATOR_DOT))
            group = (ns_anchor, cs.SEPARATOR_DOT.join(ns_path))
            self._namespace_blocks.setdefault(group, []).append(node)
            self._namespace_group_of[node.id] = group
        return node, ns_anchor, ns_path

    def _visit_assignment(self, node: Node) -> None:
        # A reassignment rebinds a name declared SOMEWHERE to an arbitrary
        # value; file-wide relevance is the safe reading.
        left = node.child_by_field_name(cs.FIELD_LEFT)
        if left is None:
            return
        if left.type == cs.TS_IDENTIFIER:
            self._add(safe_decode_text(left), None, None)
        elif left.type in (cs.TS_OBJECT_PATTERN, cs.TS_ARRAY_PATTERN):
            self._add_pattern(left, None)

    def _add(
        self, name: str | None, fn_node: Node | None, container: Node | None
    ) -> None:
        if name:
            self._bindings.setdefault(name, []).append((fn_node, container))

    def _add_pattern(self, pattern: Node, container: Node | None) -> None:
        # Binding-side only: a default value, a computed key or a type
        # annotation READS names, it does not introduce them.
        for name in sorted(js_ts_utils.js_ts_pattern_names(pattern)):
            self._add(name, None, container)

    def _add_imported_names(self, node: Node) -> None:
        stack = [node]
        while stack:
            part = stack.pop()
            if part.type == cs.TS_IDENTIFIER:
                self._add(safe_decode_text(part), None, None)
            stack.extend(part.named_children)

    @staticmethod
    def _declarator_container(declaration: Node, fn_container: Node) -> Node | None:
        # `var` hoists to the enclosing callable body; `let`/`const` scope to
        # the declaration's parent, peeling an export_statement wrapper and
        # widening a switch-case slot to the shared switch body.
        if declaration.type != cs.TS_LEXICAL_DECLARATION or declaration.parent is None:
            return fn_container
        return _js_block_holder(declaration)

    def _replicate_merged_members(self) -> None:
        for member_name, fn_node, block in self._ns_exported:
            group = self._namespace_group_of.get(block.id)
            if group is None:
                continue
            blocks = self._namespace_blocks.get(group, [])
            if len(blocks) < 2:
                continue
            for sibling in blocks:
                if sibling.id != block.id:
                    self._add(member_name, fn_node, sibling)


# One implied dunder call: (operand, dunder, reflected) steps in the order
# Python tries them, falling back from `a.__add__(b)` to `b.__radd__(a)` when
# a method returns NotImplemented. Which method returns it is not in the graph,
# so every step that resolves is a call Python may make, and each is recorded.
# A `reflected` step is the exception: Python never tries `b.__radd__(a)` when
# both operands have one type, and the reflection of `a == b` is then the
# method already recorded (Greptile, PR #3080).
type _DunderDispatch = list[tuple[Node | None, str, bool]]


def _reflected(dunder: str) -> str:
    """`__add__` -> `__radd__`: the method the RIGHT operand supplies."""
    return dunder.replace(cs.PY_DUNDER_MARK, "__r", 1)


def _inplace(dunder: str) -> str:
    """`__add__` -> `__iadd__`: what `+=` tries before `__add__`."""
    return dunder.replace(cs.PY_DUNDER_MARK, "__i", 1)


def _is_async(node: Node) -> bool:
    return any(child.type == cs.TS_PY_ASYNC for child in node.children)


def _returns_only_self(method: Node) -> bool:
    """Whether every `return` of a method's own body returns `self`."""
    returns: list[Node] = []
    stack = list(method.children)
    while stack:
        node = stack.pop()
        if node.type in (
            cs.TS_PY_FUNCTION_DEFINITION,
            cs.TS_PY_CLASS_DEFINITION,
            cs.TS_PY_LAMBDA,
        ):
            continue
        if node.type == cs.TS_PY_RETURN_STATEMENT:
            returns.append(node)
            continue
        stack.extend(node.children)
    return bool(returns) and all(
        len(values := ret.named_children) == 1
        and values[0].type == cs.TS_PY_IDENTIFIER
        and safe_decode_text(values[0]) == cs.PY_KEYWORD_SELF
        for ret in returns
    )


def _one_known_type(left: set[str], right: set[str]) -> bool:
    """Whether both operands hold one known type, the same, at their site."""
    return len(left) == 1 and left == right


def _operator_dunder_dispatches(node: Node) -> list[_DunderDispatch]:
    """The dunder calls a Python operator or protocol node implies.

    `x[k]` is `__getitem__` (or `__setitem__` as an assignment target),
    `k in x` is `x.__contains__` and `len(x)` is `x.__len__`. Arithmetic,
    comparison, unary and augmented operators and `for` over an object
    dispatch to their dunders too (issue #2852). A `with` statement's are
    `_ingest_python_with_protocol`'s, which follows the manager's bindings.
    """
    match node.type:
        case cs.TS_PY_SUBSCRIPT:
            return _subscript_dispatches(node)
        case cs.TS_PY_COMPARISON_OPERATOR:
            return _comparison_dispatches(node)
        case cs.TS_PY_CALL:
            return _call_dispatches(node)
        case cs.TS_PY_BINARY_OPERATOR:
            return _binary_dispatches(node)
        case cs.TS_PY_AUGMENTED_ASSIGNMENT:
            return _augmented_dispatches(node)
        case cs.TS_PY_UNARY_OPERATOR:
            return _unary_dispatches(node)
        case cs.TS_PY_FOR_STATEMENT | cs.TS_PY_FOR_IN_CLAUSE:
            return _iteration_dispatches(node)
    return []


def _iteration_protocol(node: Node) -> tuple[str, str]:
    """The dunder that makes a loop's iterator, and the one that advances it."""
    if _is_async(node):
        return "__aiter__", "__anext__"
    return "__iter__", "__next__"


def _iteration_dispatches(node: Node) -> list[_DunderDispatch]:
    # `__iter__` is called on the iterable. `__next__` is called on what it
    # returned, not on the iterable: `_emit_iterator_advance` resolves that.
    iterable = node.child_by_field_name(cs.TS_FIELD_RIGHT)
    return [[(iterable, _iteration_protocol(node)[0], False)]]


def _subscript_dispatches(node: Node) -> list[_DunderDispatch]:
    # `x[k] = v` is `__setitem__`; every other `x[k]` is `__getitem__`.
    parent = node.parent
    left = (
        parent.child_by_field_name(cs.TS_FIELD_LEFT)
        if parent is not None and parent.type == cs.TS_PY_ASSIGNMENT
        else None
    )
    is_write = left is not None and left.id == node.id
    return [
        [
            (
                node.child_by_field_name(cs.FIELD_VALUE),
                "__setitem__" if is_write else "__getitem__",
                False,
            )
        ]
    ]


def _binary_dispatches(node: Node) -> list[_DunderDispatch]:
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    dunder = cs.PY_BINARY_OPERATOR_DUNDERS.get(
        safe_decode_text(operator) or "" if operator is not None else ""
    )
    if dunder is None:
        return []
    left = node.child_by_field_name(cs.TS_FIELD_LEFT)
    right = node.child_by_field_name(cs.TS_FIELD_RIGHT)
    return [[(left, dunder, False), (right, _reflected(dunder), True)]]


def _augmented_dispatches(node: Node) -> list[_DunderDispatch]:
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    text = safe_decode_text(operator) if operator is not None else None
    dunder = cs.PY_BINARY_OPERATOR_DUNDERS.get((text or "").removesuffix("="))
    if dunder is None:
        return []
    left = node.child_by_field_name(cs.TS_FIELD_LEFT)
    right = node.child_by_field_name(cs.TS_FIELD_RIGHT)
    return [
        [
            (left, _inplace(dunder), False),
            (left, dunder, False),
            (right, _reflected(dunder), True),
        ]
    ]


def _unary_dispatches(node: Node) -> list[_DunderDispatch]:
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    dunder = cs.PY_UNARY_OPERATOR_DUNDERS.get(
        safe_decode_text(operator) or "" if operator is not None else ""
    )
    if dunder is None:
        return []
    return [[(node.child_by_field_name(cs.TS_FIELD_ARGUMENT), dunder, False)]]


def _comparison_dispatches(node: Node) -> list[_DunderDispatch]:
    # `a < b < c` is `a < b and b < c`: each adjacent pair is one comparison.
    operators = node.children_by_field_name(cs.TS_FIELD_OPERATORS)
    operator_ids = {op.id for op in operators}
    # A comment between operands is a named child too (`key in  # note`).
    operands = [
        c
        for c in node.named_children
        if c.id not in operator_ids and c.type != cs.TS_COMMENT
    ]
    if len(operands) != len(operators) + 1:
        return []
    dispatches: list[_DunderDispatch] = []
    for left, operator, right in zip(operands, operators, operands[1:]):
        text = safe_decode_text(operator) or ""
        if "in" in text.split():
            dispatches.append([(right, "__contains__", False)])
        elif pair := cs.PY_COMPARISON_DUNDERS.get(text):
            # `a < b` falls back to `b.__gt__(a)` whatever the types, so only
            # a reflection that is the same method (`==`, `!=`) is `reflected`.
            dispatches.append(
                [(left, pair[0], False), (right, pair[1], pair[0] == pair[1])]
            )
    return dispatches


def _call_dispatches(node: Node) -> list[_DunderDispatch]:
    func = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if func is None:
        return []
    args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
    if (
        safe_decode_text(func) == "len"
        and args is not None
        and len(args.named_children) == 1
    ):
        return [[(args.named_children[0], cs.PY_DUNDER_LEN, False)]]
    # Calling an object (`obj(...)`) is `_emit_instance_call`'s: it also types
    # a call result and follows a `__call__` alias (issue #2620).
    return []


def _truthiness_operands(node: Node) -> list[Node | None]:
    """The operands a Python node tests for truthiness (`__bool__`)."""
    match node.type:
        case cs.TS_PY_BOOLEAN_OPERATOR:
            return [
                node.child_by_field_name(cs.TS_FIELD_LEFT),
                node.child_by_field_name(cs.TS_FIELD_RIGHT),
            ]
        case cs.TS_PY_NOT_OPERATOR:
            return [node.child_by_field_name(cs.TS_FIELD_ARGUMENT)]
        case (
            cs.TS_PY_IF_STATEMENT
            | cs.TS_PY_WHILE_STATEMENT
            | cs.TS_PY_ELIF_CLAUSE
            | cs.TS_PY_CONDITIONAL_EXPRESSION
        ):
            # A bare object as a condition is tested for truthiness; nested
            # boolean/not operators are handled when the walk reaches them.
            return [node.child_by_field_name(cs.TS_FIELD_CONDITION)]
    return []


def _go_written_type(value: Node) -> Node | None:
    # The type a composite literal (`Box{}`) or a type assertion (`a.(*Dog)`)
    # writes for its value. An asserted pointer is peeled to its pointee,
    # whose methods a call on it binds.
    type_node = value.child_by_field_name(cs.FIELD_TYPE)
    if value.type != cs.TS_GO_TYPE_ASSERTION_EXPRESSION:
        return type_node
    while type_node is not None and type_node.type == cs.TS_GO_POINTER_TYPE:
        type_node = type_node.named_child(0)
    return type_node


def _go_asserted_receiver_call_name(selector: Node) -> str | None:
    # `a.(Dog).Fetch()` and `x.(*Cat).Purr()` name the receiver's concrete
    # type at the call site, so the call is `Dog.Fetch`, which the resolver
    # binds as it binds a typed receiver (and as it already did once the
    # assertion was hoisted into a local); the selector's own text was a call
    # name it could not read (issue #2891).
    operand = selector.child_by_field_name(cs.FIELD_OPERAND)
    method = selector.child_by_field_name(cs.FIELD_FIELD)
    while operand is not None and operand.type == cs.TS_PARENTHESIZED_EXPRESSION:
        operand = operand.named_child(0)
    if (
        operand is None
        or operand.type != cs.TS_GO_TYPE_ASSERTION_EXPRESSION
        or method is None
        or method.text is None
    ):
        return None
    type_node = _go_written_type(operand)
    if type_node is None:
        return None
    # `other.Dog` keeps its package: read as `Dog` alone it named the
    # caller's own `Dog` (Greptile, PR #2961).
    type_name = (
        decode_node_text(type_node.text)
        if type_node.type == cs.TS_GO_QUALIFIED_TYPE and type_node.text
        else go_utils.type_identifier_text(type_node)
    )
    if not type_name:
        return None
    return f"{type_name}{cs.SEPARATOR_DOT}{decode_node_text(method.text)}"


def _ts_cast_target(member: Node) -> tuple[Node, str] | None:
    # The type a cast receiver is cast to and the method called on it:
    # `(s as Service).handle()` and `(<Service>s).handle()` (issue #2890).
    receiver = member.child_by_field_name(cs.FIELD_OBJECT)
    method = member.child_by_field_name(cs.FIELD_PROPERTY)
    receiver = js_ts_utils.receiver_operand(receiver)
    if receiver is None or method is None or method.text is None:
        return None
    target: Node | None = None
    if receiver.type == cs.TS_AS_EXPRESSION and receiver.named_children:
        target = receiver.named_children[-1]
    elif receiver.type == cs.TS_TYPE_ASSERTION and (
        (arguments := receiver.named_child(0)) is not None
        and arguments.type == cs.TS_TYPE_ARGUMENTS
    ):
        target = arguments.named_child(0)
    if target is None:
        return None
    return target, decode_node_text(method.text)


def _ts_named_type_text(target: Node) -> str | None:
    # `Service`, `ns.Service`, or the generic `Box<number>`'s `Box`; a cast
    # to no named type (`any`, a union, an object type) names no class.
    named: Node | None = target
    if named.type == cs.TS_GENERIC_TYPE:
        named = named.named_child(0)
    if (
        named is None
        or named.type not in (cs.TS_TYPE_IDENTIFIER, cs.TS_NESTED_TYPE_IDENTIFIER)
        or named.text is None
    ):
        return None
    return decode_node_text(named.text)


def _ts_names_scoped_type(anchor: Node, name: str) -> bool:
    # Whether the nearest scope around `anchor` that declares the type `name`
    # is not the module: a type parameter (`function f<Service>()`) names the
    # constraint's members, and a class a function declares is that local
    # class, so neither is the module class the bare name would bind
    # (CodeRabbit and Greptile, PR #2959).
    current = anchor.parent
    while current is not None:
        params = current.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS)
        if params is not None and any(
            safe_decode_text(param.child_by_field_name(cs.FIELD_NAME)) == name
            for param in params.named_children
        ):
            return True
        for child in current.named_children:
            declaration = (
                child.child_by_field_name(cs.TS_DECLARATION)
                if child.type == cs.TS_EXPORT_STATEMENT
                else child
            )
            if (
                declaration is not None
                and declaration.type in cs.TS_TYPE_DECLARATION_NODES
                and safe_decode_text(declaration.child_by_field_name(cs.FIELD_NAME))
                == name
            ):
                return not _ts_is_module_level(current)
        current = current.parent
    return False


def _ts_is_module_level(scope: Node) -> bool:
    # The module itself, or a module-level `export` statement holding the
    # declaration (`export class Service`), which is no nested scope
    # (Greptile, PR #2959).
    if scope.parent is None:
        return True
    return scope.type == cs.TS_EXPORT_STATEMENT and scope.parent.parent is None


def _js_awaited_receiver(member: Node) -> Node | None:
    """The `await x` that `(await x).member` reads its member from."""
    if member.type != cs.TS_MEMBER_EXPRESSION:
        return None
    receiver = js_ts_utils.receiver_operand(member.child_by_field_name(cs.FIELD_OBJECT))
    if receiver is None or receiver.type != cs.TS_AWAIT_EXPRESSION:
        return None
    return receiver


def _ts_cast_receiver_call_name(member: Node) -> str | None:
    # `(s as Service).handle()` and `(<Service>s).handle()` name the
    # receiver's type at the call site, so the call is `Service.handle`, which
    # the resolver binds as it binds a typed receiver; the cast's own text was
    # a call name it could not read (issue #2890). A cast to a type parameter
    # or to a function's own class names no module class (PR #2959 review).
    if (cast := _ts_cast_target(member)) is None:
        return None
    target, method = cast
    if (type_name := _ts_named_type_text(target)) is None:
        return None
    if _ts_names_scoped_type(target, type_name.partition(cs.SEPARATOR_DOT)[0]):
        return None
    return f"{type_name}{cs.SEPARATOR_DOT}{method}"


def _with_cast_receiver_type(
    call_node: Node,
    language: cs.SupportedLanguage | None,
    call_name: str,
    var_types: dict[str, str] | None,
) -> dict[str, str] | None:
    # `(s as Real).run()` is named `Real.run`, where `Real` is a TYPE: a local
    # value of that name (`const Real = new Fake()`) lives in TypeScript's
    # other namespace, so it must not type the receiver (Greptile, PR #2959).
    if language not in _JS_TS_LANGUAGES:
        return var_types
    member = call_node.child_by_field_name(cs.FIELD_FUNCTION)
    if member is None or member.type != cs.TS_MEMBER_EXPRESSION:
        return var_types
    if _ts_cast_receiver_call_name(member) is None:
        return var_types
    # The call name's root is the type the cast named, read through a
    # utility (`as Readonly<Real>` is named `Real.run`).
    type_name = call_name.rpartition(cs.SEPARATOR_DOT)[0]
    if cs.SEPARATOR_DOT not in type_name:
        # The cast's value is an INSTANCE of the type, so the receiver is
        # typed by it, as `s: Real` types it: the instance lookup then skips
        # a static member, which no prototype chain holds, where the call on
        # the class itself would bind it (Greptile, PR #2959; issue #3672).
        return {**(var_types or {}), type_name: type_name}
    type_root = type_name.split(cs.SEPARATOR_DOT, 1)[0]
    if not var_types or type_root not in var_types:
        return var_types
    return {name: kind for name, kind in var_types.items() if name != type_root}


def _peel_ts_getter_receiver(recv: Node | None) -> tuple[Node | None, str | None]:
    """Peel type-transparent wrappers off a getter read's receiver.

    Parens, `x!`, and `x satisfies T` keep the operand's type, so they are
    peeled; an `as` cast ASSERTS a type, so the receiver resolves from that
    target type directly (`(box as Base).thing` links even when box is
    untyped). Returns (receiver, None), or (None, cast type text) for a cast,
    with "" when the cast's type has no text.
    """
    while recv is not None:
        if recv.type in (
            cs.TS_PARENTHESIZED_EXPRESSION,
            cs.TS_NON_NULL_EXPRESSION,
            cs.TS_SATISFIES_EXPRESSION,
        ):
            recv = recv.named_child(0)
        elif recv.type == cs.TS_AS_EXPRESSION:
            type_node = recv.named_children[-1] if recv.named_children else None
            return None, (safe_decode_text(type_node) or "") if type_node else ""
        else:
            break
    return recv, None


class _FieldInitCtx(NamedTuple):
    caller_qn: str
    caller_label: str
    module_qn: str
    language: cs.SupportedLanguage
    queries: Mapping[cs.SupportedLanguage, LanguageQueries]
    class_context: str | None
    lang_config: LanguageSpec
    call_name_cache: dict[int, str | None] | None


class _JsTsAccessorWalkCtx(NamedTuple):
    caller_spec: tuple[str, str, str]
    caller_qn: str | None
    module_qn: str
    local_var_types: dict[str, str] | None
    outer_names: set[str]
    lang_config: LanguageSpec
    prop_names: set[str]


class _JsTsAccessorScope(NamedTuple):
    var_types: dict[str, str]
    type_params: set[str]
    class_ctx: str | None
    reassigned: frozenset[str] = frozenset()
    var_target: dict[str, str] | None = None
    own_lexical: frozenset[str] = frozenset()
    enclosing_blocks: tuple[tuple[frozenset[str], dict[str, str]], ...] = ()
    visible_names: frozenset[str] = frozenset()


class _JsTsDeclCtx(NamedTuple):
    module_qn: str
    caller_local_types: dict[str, str] | None
    outer_names: set[str]
    visible_names: set[str]
    type_params: set[str]
    reassigned: frozenset[str]
    is_program: bool


@dataclass(slots=True)
class _JsTsProgramScan:
    # What the call pass reads off one module's top level, each part worked
    # out on first use and kept for every later caller in the module.
    module_qn: str
    program: Node
    env: dict[str, str] | None = None
    reassigned: frozenset[str] | None = None

    def holds(self, program: Node, module_qn: str) -> bool:
        # `==`, not `is`: py-tree-sitter builds a new Node for every
        # `.parent`, so the program each caller climbs to is a new object; an
        # identity test never matched, and every caller replayed the module's
        # top level again. Node equality compares the tree and the node
        # within it, and this entry keeps the program, and so its tree,
        # alive: a re-parse of the same module is another tree and never
        # matches.
        return self.module_qn == module_qn and self.program == program


class _JsTsReassignedKey(NamedTuple):
    root: Node
    function_types: tuple[str, ...]
    class_types: tuple[str, ...]
    include_invoked: bool


class _JsWalkNode(NamedTuple):
    node: Node
    scope: _JsTsAccessorScope


class _JsAfterDecl(NamedTuple):
    decl: Node
    dctx: _JsTsDeclCtx
    block_types: dict[str, str]
    var_target: dict[str, str] | None


class _JsAfterStmt(NamedTuple):
    stmt: Node
    dctx: _JsTsDeclCtx
    block_types: dict[str, str]


class _JsAfterAssign(NamedTuple):
    expr: Node
    scope: _JsTsAccessorScope


class _JsAfterBranch(NamedTuple):
    node: Node
    scope: _JsTsAccessorScope


class _JsWalkBranch(NamedTuple):
    node: Node
    scope: _JsTsAccessorScope


class _JsClearNames(NamedTuple):
    names: frozenset[str]
    var_types: dict[str, str]


_JsWalkFrame = (
    _JsWalkNode
    | _JsWalkBranch
    | _JsAfterDecl
    | _JsAfterStmt
    | _JsAfterAssign
    | _JsAfterBranch
    | _JsClearNames
)
_JS_BRANCH_STMT_TYPES = frozenset({"if_statement", "switch_statement", "try_statement"})


def _start_byte(node: Node) -> int:
    return node.start_byte


# One introduction of a name: the byte span of the scope it governs, its kind,
# and the value it binds (the callable itself for a parameter).
_JsIntroduction = tuple[int, int, str, Node | None]

# Scopes whose introductions stay indexed. A receiver lookup walks out from
# the call through every enclosing callable to the module, so the scopes in
# use at once are the current file's nesting chain plus the factory modules
# it reads; bounded because every entry keeps its parse tree alive.
_JS_SCOPE_INDEX_CACHE_SIZE = 64
_JS_BINDING_SCOPES = (*cs.JS_TS_FUNCTION_NODES, cs.TS_CLASS_STATIC_BLOCK)
# Trees whose named functions stay indexed: the file being processed and the
# few modules its factories live in.
_JS_FUNCTION_INDEX_CACHE_SIZE = 8


def _dart_element_call_name(call_node: Node) -> str | None:
    """`children[].render` for `children[0].render()`."""
    if call_node.type != cs.TS_DART_SELECTOR:
        return None
    selected = indexed_receivers.dart_access(call_node)
    return f"{selected.container}[].{selected.member}" if selected else None


def _js_module_binding_rewritten(function: Node, function_qn: str) -> bool:
    """Whether the module gives the name of its own `function` another value
    (`function build() {} build = other`)."""
    root = function
    while root.parent is not None:
        root = root.parent
    name = function_qn.rpartition(cs.SEPARATOR_DOT)[2]
    return any(
        js_ts_utils.enclosing_value_declaration(target, name) is None
        for target in js_ts_utils.js_ts_writes(root).get(name, ())
    )


def _js_declarator_annotation(value: Node) -> Node | None:
    declarator = value.parent
    if declarator is None or declarator.type != cs.TS_VARIABLE_DECLARATOR:
        return None
    return declarator.child_by_field_name(cs.FIELD_TYPE)


def _js_may_run_before(write: Node, read: Node, declared: Node) -> bool:
    """Whether `write` may run before `read`, both of the name `declared`
    initialises. A later one does in a function of its own, which may run at
    any time, and in a loop the read is in, unless each round declares the
    name again."""
    if write.start_byte < read.start_byte:
        return True
    function = _js_nearest_function(read)
    if (
        _js_nearest_function(write) != function
        or _js_nearest_function(declared.parent) != function
    ):
        return True
    node = read.parent
    while node is not None and node.start_byte > declared.start_byte:
        if node.type in _JS_LOOPS and node.end_byte >= write.end_byte:
            return True
        node = node.parent
    # `for (let s = first(); s.ok(); s = next())` declares it once.
    header = declared.parent
    while header is not None and header.type in _JS_DECLARATION_PARTS:
        header = header.parent
    return (
        header is not None
        and header.type == cs.TS_JS_FOR_STATEMENT
        and header.end_byte >= write.end_byte
    )


def _js_nearest_function(node: Node | None) -> Node | None:
    while node is not None and node.type not in cs.JS_TS_FUNCTION_NODES:
        node = node.parent
    return node


def _is_plain_function_this(receiver: Node | None) -> bool:
    """Whether `receiver` is the `this` of a function no class or object
    literal holds."""
    if receiver is None or receiver.type != cs.TS_THIS:
        return False
    owner = receiver.parent
    while owner is not None and (
        owner.type not in cs.JS_TS_FUNCTION_NODES or owner.type == cs.TS_ARROW_FUNCTION
    ):
        if owner.type in _JS_TS_ANY_CLASS_NODES:
            return False
        owner = owner.parent
    return (
        owner is not None
        and owner.type != cs.TS_METHOD_DEFINITION
        and (owner.parent is None or owner.parent.type != cs.TS_PAIR)
    )


def _js_member_chain(receiver: Node | None) -> tuple[Node, list[str]] | None:
    """What a member chain (`h.store.client`) starts from and its fields, the
    last one written first; None when a part has no plain name."""
    fields: list[str] = []
    receiver = js_ts_utils.receiver_operand(receiver)
    while receiver is not None and receiver.type == cs.TS_MEMBER_EXPRESSION:
        prop = receiver.child_by_field_name(cs.FIELD_PROPERTY)
        if prop is None or not (field := safe_decode_text(prop)):
            return None
        fields.append(field)
        receiver = js_ts_utils.receiver_operand(
            receiver.child_by_field_name(cs.FIELD_OBJECT)
        )
    return None if receiver is None else (receiver, fields)


def _js_getter(body: Node, field: str) -> Node | None:
    """The instance getter named `field` a class body declares."""
    for member in body.named_children:
        if (
            member.type == cs.TS_METHOD_DEFINITION
            and (name := member.child_by_field_name(cs.FIELD_NAME)) is not None
            and safe_decode_text(name) == field
            and not js_ts_utils.is_static_member(member)
            and any(c.type == cs.TS_GET_ACCESSOR_KEYWORD for c in member.children)
        ):
            return member
    return None


def _js_expression_names_itself(node: Node, name: str) -> bool:
    """Whether `node` is a class or function expression that binds `name` to
    itself for the code in it: `return class r { ... }`."""
    return node.type in (
        cs.TS_CLASS_EXPRESSION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_GENERATOR_FUNCTION,
    ) and name == safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))


def _js_own_named_class(receiver: Node, name: str) -> Node | None:
    """The class expression around `receiver` binding `name` to the class the
    module knows by that name: `const Api = class Api { ... }` at top level."""
    node = receiver.parent
    while node is not None and not (
        node.type == cs.TS_CLASS_EXPRESSION
        and safe_decode_text(node.child_by_field_name(cs.FIELD_NAME)) == name
    ):
        node = node.parent
    if node is None or (declarator := node.parent) is None:
        return None
    if (
        declarator.type != cs.TS_VARIABLE_DECLARATOR
        or safe_decode_text(declarator.child_by_field_name(cs.FIELD_NAME)) != name
    ):
        return None
    holder = declarator.parent.parent if declarator.parent else None
    if holder is not None and holder.type == cs.TS_EXPORT_STATEMENT:
        holder = holder.parent
    return node if holder is not None and holder.parent is None else None


@lru_cache(maxsize=_JS_SCOPE_INDEX_CACHE_SIZE)
def _js_scope_introductions(
    scope: Node,
) -> Mapping[str, tuple[_JsIntroduction, ...]]:
    """Declarations owned by this function, static block or module, by name.

    Each with the byte span of the scope it governs; nested callables own
    their locals and are skipped. Built once per scope: answering one name
    per receiver rescanned the scope's whole body at every call site, and for
    a module-level receiver that is the module, or in a bundle the namespace
    IIFE around everything (issue #2453). Keyed on the scope node, which
    tree-sitter compares by tree, so a re-parsed file builds its own.
    """
    intros: defaultdict[str, list[_JsIntroduction]] = defaultdict(list)
    if scope.type in cs.JS_TS_FUNCTION_NODES:
        param = (scope.start_byte, scope.end_byte, _JS_DECL_PARAM, scope)
        for name in _js_param_names(scope):
            intros[name].append(param)
    stack: list[Node] = list(scope.children)
    while stack:
        node = stack.pop()
        if node.type in _JS_BINDING_SCOPES:
            continue
        if node.type == cs.TS_VARIABLE_DECLARATOR:
            _js_declarator_introduction(node, scope, intros)
        elif node.type == cs.TS_JS_FOR_IN_STATEMENT:
            _js_loop_introduction(node, scope, intros)
        elif node.type == cs.TS_JS_CATCH_CLAUSE:
            _js_catch_introduction(node, intros)
        stack.extend(node.children)
    return MappingProxyType({name: tuple(found) for name, found in intros.items()})


def _js_enclosing_introductions(caller_node: Node) -> js_ts_utils.JsLocalIntros:
    """Every introduction by `caller_node` or a function around it, by name.

    A module-level caller has none: the module's own bindings are what the
    object-binding probe resolves through.
    """
    found: defaultdict[str, list[js_ts_utils.JsLocalIntro]] = defaultdict(list)
    scope: Node | None = caller_node
    while scope is not None:
        if scope.type in _JS_BINDING_SCOPES:
            for name, intros in _js_scope_introductions(scope).items():
                found[name].extend(
                    js_ts_utils.JsLocalIntro(
                        start,
                        end,
                        kind == _JS_DECL_PLAIN
                        and js_ts_utils.binds_object_literal(value),
                        scope.start_byte,
                    )
                    for start, end, kind, value in intros
                )
            _js_nested_callable_introductions(scope, scope is caller_node, found)
        scope = scope.parent
    return {name: tuple(intros) for name, intros in found.items()}


def _js_nested_callable_introductions(
    scope: Node,
    is_caller: bool,
    found: defaultdict[str, list[js_ts_utils.JsLocalIntro]],
) -> None:
    """What the callables nested in `scope` introduce for `api.run()` (#2763
    review): a `function api() {}` declared there shadows a module `api` in
    the block that holds it, and inside the caller, an inline callback's
    parameter (`api => api.run()`, walked as part of the caller) shadows it
    in that callback. Neither is an object literal."""
    stack: list[Node] = list(scope.children)
    while stack:
        node = stack.pop()
        if node.type not in cs.JS_TS_FUNCTION_NODES:
            stack.extend(node.children)
            continue
        holder = node.parent
        name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
        if node.type == cs.TS_FUNCTION_DECLARATION and name and holder is not None:
            found[name].append(
                js_ts_utils.JsLocalIntro(
                    holder.start_byte, holder.end_byte, False, scope.start_byte
                )
            )
        if is_caller:
            for param in _js_param_names(node):
                found[param].append(
                    js_ts_utils.JsLocalIntro(
                        node.start_byte, node.end_byte, False, node.start_byte
                    )
                )
            # The callback's own `const api = ...` shadows an outer `api`
            # inside it; its literal's members register under no binding
            # this caller's lookup reads, so it is no object literal here
            # (bot review on PR #3118).
            for local, intros in _js_scope_introductions(node).items():
                found[local].extend(
                    js_ts_utils.JsLocalIntro(start, end, False, node.start_byte)
                    for start, end, _kind, _value in intros
                )
            stack.extend(node.children)


def _js_innermost_enclosing(
    intros: tuple[_JsIntroduction, ...], pos: int
) -> tuple[bool, tuple[str, Node | None] | None]:
    """Whether one scope's introductions decide the name read at `pos`, and how.

    Undecided when none of them encloses `pos`, so the next scope out is
    asked; decided with no answer when the innermost enclosing ones tie.
    """
    enclosing = [e for e in intros if e[0] <= pos < e[1]]
    if not enclosing:
        return False, None
    best_start = max(e[0] for e in enclosing)
    best = [e for e in enclosing if e[0] == best_start]
    if len(best) != 1:
        return True, None
    return True, (best[0][2], best[0][3])


def _js_loop_introduction(
    node: Node, scope: Node, intros: defaultdict[str, list[_JsIntroduction]]
) -> None:
    left = node.child_by_field_name(cs.FIELD_LEFT)
    kind_node = node.child_by_field_name(cs.FIELD_KIND)
    if left is None or kind_node is None:
        return
    # `for (var x of xs)` hoists x to the FUNCTION; a read after the loop
    # still reads the loop variable.
    span_node = scope if kind_node.type == cs.TS_JS_VAR_KIND else node
    intro = (span_node.start_byte, span_node.end_byte, _JS_DECL_OPAQUE, None)
    for name in _js_binding_names(left):
        intros[name].append(intro)


def _js_catch_introduction(
    node: Node, intros: defaultdict[str, list[_JsIntroduction]]
) -> None:
    param = node.child_by_field_name(cs.FIELD_PARAMETER)
    if param is None:
        return
    intro = (node.start_byte, node.end_byte, _JS_DECL_OPAQUE, None)
    for name in _js_binding_names(param):
        intros[name].append(intro)


def _js_declarator_introduction(
    node: Node, scope: Node, intros: defaultdict[str, list[_JsIntroduction]]
) -> None:
    target = node.child_by_field_name(cs.FIELD_NAME)
    if target is None:
        return
    if target.type == cs.TS_IDENTIFIER:
        text = safe_decode_text(target)
        names = [text] if text else []
        kind = _JS_DECL_PLAIN
    else:
        names = _js_binding_names(target)
        kind = _JS_DECL_DESTRUCTURED
    if not names:
        return
    value = node.child_by_field_name(cs.FIELD_VALUE)
    if value is None:
        kind = _JS_DECL_OPAQUE
    span_node = _js_declarator_span(node, scope)
    intro = (span_node.start_byte, span_node.end_byte, kind, value)
    for name in names:
        intros[name].append(intro)


def _js_declarator_span(node: Node, scope: Node) -> Node:
    # A `let`/`const` binds to the nearest block-like container below the
    # scope; a `var` to the whole scope.
    is_lexical = (
        node.parent is not None and node.parent.type == cs.TS_LEXICAL_DECLARATION
    )
    if not is_lexical:
        return scope
    current = node.parent
    while current is not None and current.id != scope.id:
        if current.type in _JS_SCOPE_CONTAINER_TYPES:
            return current
        current = current.parent
    return scope


def _js_param_names(scope: Node) -> list[str]:
    names: dict[str, None] = {}
    for field in (cs.FIELD_PARAMETERS, cs.FIELD_PARAMETER):
        params = scope.child_by_field_name(field)
        if params is not None:
            names.update(dict.fromkeys(_js_binding_names(params)))
    return list(names)


_JS_BINDING_NAME_TYPES = frozenset(
    {cs.TS_IDENTIFIER, cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN}
)
# The one field of each wrapper that holds its binding. A default (`a = f`,
# a TS parameter's `value`) and a pair's key read the enclosing scope: a TS
# parameter wraps its binding in `pattern` and keeps its default beside it, so
# `run(cb = pad)` binds `cb`, not `pad` (#3252 review).
_JS_BINDING_FIELDS = {
    cs.TS_ASSIGNMENT_PATTERN: cs.FIELD_LEFT,
    cs.TS_OBJECT_ASSIGNMENT_PATTERN: cs.FIELD_LEFT,
    cs.TS_PAIR_PATTERN: cs.FIELD_VALUE,
    cs.TS_REQUIRED_PARAMETER: cs.TS_FIELD_PATTERN,
    cs.TS_OPTIONAL_PARAMETER: cs.TS_FIELD_PATTERN,
}
_JS_BINDING_CONTAINERS = frozenset(
    {
        cs.TS_OBJECT_PATTERN,
        cs.TS_ARRAY_PATTERN,
        cs.TS_REST_PATTERN,
        cs.TS_JS_FORMAL_PARAMETERS,
    }
)


def _js_binding_parts(node: Node) -> list[Node]:
    """The children of `node` in a binding position."""
    if (field := _JS_BINDING_FIELDS.get(node.type)) is not None:
        child = node.child_by_field_name(field)
        return [] if child is None else [child]
    if node.type in _JS_BINDING_CONTAINERS:
        return list(node.named_children)
    return []


def _js_binding_names(target: Node) -> list[str]:
    """Each name `target` binds, once, in the order the walk meets them.

    BINDING positions only: pattern defaults' right sides, computed keys and
    pair keys are reads of the enclosing scope.
    """
    names: dict[str, None] = {}
    stack: list[Node] = [target]
    while stack:
        node = stack.pop()
        if node.type not in _JS_BINDING_NAME_TYPES:
            stack.extend(_js_binding_parts(node))
        elif name := safe_decode_text(node):
            names[name] = None
    return list(names)


@lru_cache(maxsize=_JS_FUNCTION_INDEX_CACHE_SIZE)
def _js_named_functions(root: Node) -> Mapping[str, Node]:
    """The first function each name declares in one tree, as the walk meets it.

    A function declaration, or the callable a declarator binds. Locating a
    factory by its qn walked the whole module tree at every call-result
    receiver it typed (issue #2453); the walk now runs once per tree, keyed
    on the root node, which tree-sitter compares by tree.
    """
    first: dict[str, Node] = {}
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if (named := _js_named_function(node)) is not None:
            first.setdefault(*named)
        stack.extend(node.children)
    return MappingProxyType(first)


def _js_named_function(node: Node) -> tuple[str, Node] | None:
    if node.type == cs.TS_FUNCTION_DECLARATION:
        name = node.child_by_field_name(cs.FIELD_NAME)
        text = safe_decode_text(name) if name is not None else None
        return (text, node) if text else None
    if node.type != cs.TS_VARIABLE_DECLARATOR:
        return None
    name = node.child_by_field_name(cs.FIELD_NAME)
    value = node.child_by_field_name(cs.FIELD_VALUE)
    if name is None or value is None or value.type not in cs.JS_TS_FUNCTION_NODES:
        return None
    text = safe_decode_text(name)
    return (text, value) if text else None


def _lean_use_properties(
    use: lean_calls.LeanUse, callee: lean_calls.LeanCallee
) -> PropertyDict:
    row, col = use.node.start_point
    resolution = (
        cs.EdgeResolution.EXACT if callee.exact else cs.EdgeResolution.HEURISTIC
    )
    properties: PropertyDict = {
        cs.KEY_LINE: row + 1,
        cs.KEY_COL: col,
        cs.KEY_END_LINE: row + 1,
        cs.KEY_END_COL: col + len(use.name.encode(cs.ENCODING_UTF8)),
        cs.KEY_RESOLUTION: resolution,
    }
    if not callee.exact:
        properties[cs.KEY_HEURISTIC_KIND] = cs.HeuristicKind.UNIMPORTED
    if callee.arg_count is not None:
        properties[cs.KEY_ARG_COUNT] = callee.arg_count
        properties[cs.KEY_KWARG_NAMES] = []
    return properties


class CallProcessor:
    __slots__ = (
        "_generic_types",
        "_elements",
        "ingestor",
        "_note_unresolved",
        "_site_node",
        "_resolution",
        "_site_cache",
        "_py_flow_cache",
        "_py_assign_cache",
        "_js_ts_program_env_cache",
        "_js_ts_reassigned_cache",
        "_php_types",
        "repo_path",
        "project_name",
        "module_qn_to_file_path",
        "_path_to_module_qn",
        "_package_index",
        "_package_index_size",
        "_go_package_names",
        "_go_file_vars",
        "_sql_sources",
        "cpp_calls",
        "_cpp_sites",
        "cpp_out_of_class_methods",
        "function_locations",
        "macro_qns",
        "_resolver",
        "_string_call_specs",
        "_flow_param_names",
        "_go_type_declarations",
        "_callable_flow",
        "_flow_bucket",
        "_field_call_names",
        "_ctor_classes_by_file",
        "_constructor_fields",
        "failed_call_files",
        "_call_file",
        "_io_processor",
        "_flow_processor",
        "_rpc_exposure",
        "_dispatch_registry",
        "_js_file_receiver_bindings",
        "js_symbol_constants",
        "_js_symbol_assignments",
        "js_symbol_member_types",
        "_js_proto_evidence_cache",
        "_overload_arities",
        "_pointer_calls",
        "_c_file_scopes",
        "_c_include_closures",
        "_js_property_types",
        "_js_factory_classes",
        "_js_factory_constants",
        "_js_factory_functions",
    )

    def __init__(
        self,
        ingestor: IngestorProtocol,
        repo_path: Path,
        project_name: str,
        function_registry: FunctionRegistryTrieProtocol,
        import_processor: ImportProcessor,
        type_inference: TypeInferenceEngine,
        class_inheritance: dict[str, list[str]],
        type_aliases: dict[str, str] | None = None,
        interface_implementers: dict[str, set[str]] | None = None,
        capture: CaptureSelection | None = None,
        module_qn_to_file_path: dict[str, Path] | None = None,
        cpp_out_of_class_methods: dict[tuple[str, int], tuple[str, str]] | None = None,
        function_locations: dict[FunctionSpanKey, FunctionLocation] | None = None,
        macro_qns: set[str] | None = None,
        cpp_callable_fields: dict[str, set[str]] | None = None,
        ast_cache: ASTCacheProtocol | None = None,
        go_package_names: Mapping[str, str] | None = None,
        sql_sources: Mapping[Path, bytes] | None = None,
        rehydrated_definition_paths: dict[str, str] | None = None,
        rust_function_modules: dict[str, str] | None = None,
        declared_module_qns: set[str] | None = None,
        rehydrated_interface_implementers: dict[str, set[str]] | None = None,
        go_links: GoLinkState | None = None,
    ) -> None:
        self.ingestor = ingestor
        # The tree-sitter node whose span every edge emitted right now records
        # as its site (issue #1522); each pass sets it per visited node and
        # `_site_scoped` restores it on exit. The cache keeps the variant
        # fan-out of one site from re-deriving the same property dict.
        self.cpp_calls: cpp_calls.Bindings = {}
        self._cpp_sites = cpp_calls.FileCalls()
        self._site_node: Node | None = None
        # Confidence of the edges emitted next (issue #1526); the main call
        # loop sets it from the resolver, fan-outs mark overloads.
        self._resolution: CallVerdict = cs.EdgeResolution.EXACT
        # Keyed by the node OBJECT, not Node.id: tree-sitter recycles ids
        # across trees, and holding the node keeps its id from being reused.
        self._site_cache: tuple[Node, PropertyDict] | None = None
        # One flow analysis per Python body, shared by the passes that read
        # through a rebound local (calls, property reads, passed references);
        # keyed by the node object for the same reason as the site cache.
        self._py_flow_cache: tuple[Node, FlowBindings] | None = None
        # How often each name is assigned in that body, as its text shows:
        # the test that decides whether the analysis can help at all.
        self._py_assign_cache: tuple[Node, dict[str, int]] | None = None
        # Single-file cache for module-level JS/TS accessor scope summaries
        # (declarations + reassignments), avoiding O(N^2) program scans across
        # top-level functions in the same file.
        self._js_ts_program_env_cache: _JsTsProgramScan | None = None
        # `_js_ts_reassigned_names` for the file being processed. Every caller
        # asks again for the blocks around it, and a test file's one `describe`
        # block holds hundreds of callers. A key holds its node, and so its
        # tree, so an answer never passes to another tree's node.
        self._js_ts_reassigned_cache: dict[_JsTsReassignedKey, frozenset[str]] = {}
        # The class each receiver of the current PHP file holds, by the class
        # the caller is in.
        self._php_types: dict[str | None, php_expression_types.ExpressionTypes] = {}
        self.repo_path = repo_path
        self.project_name = project_name
        # Dispatchers that name their callee in a string argument, declared in
        # the repository's .cgr.toml. Empty unless the project opts in.
        self._string_call_specs = load_string_call_specs(repo_path)
        # The run's maps are held as given, never replaced by an empty copy:
        # the passes fill them after this processor may exist (a sync with
        # FLOWS_TO captured builds it during the deletes, before the
        # definition pass), and a private copy would miss those writes
        # (issue #3818).
        self.module_qn_to_file_path = (
            module_qn_to_file_path if module_qn_to_file_path is not None else {}
        )
        self._path_to_module_qn: dict[Path, str] | None = None
        # Package-prefix index over module_qn_to_file_path (issue #930),
        # rebuilt lazily whenever the underlying map grows.
        self._package_index: dict[Path, list[str]] = {}
        self._package_index_size = -1
        self._go_file_vars: dict[str, str] = {}
        self._go_package_names: Mapping[str, str] = (
            go_package_names if go_package_names is not None else {}
        )
        self._sql_sources: Mapping[Path, bytes] = (
            sql_sources if sql_sources is not None else {}
        )
        self.cpp_out_of_class_methods = (
            cpp_out_of_class_methods if cpp_out_of_class_methods is not None else {}
        )
        self.function_locations = (
            function_locations if function_locations is not None else {}
        )
        self.macro_qns = macro_qns if macro_qns is not None else set()
        # Per-module map of identifier -> introductions as (function node,
        # container) for the #988 lexical receiver resolution; built once per
        # file on first use.
        self._js_file_receiver_bindings: dict[
            str, dict[str, list[tuple[Node | None, Node | None]]]
        ] = {}
        # Symbol-keyed member dispatch (issue #989): qns of symbol CONSTANTS
        # (`kX = Symbol(...)`, `kX: Symbol(...)`), raw `[kX]: value` /
        # `obj[kX] = value` records as (module_qn, symbol_name, class_qn),
        # and the finalised symbol qn -> assigned class qns map. Strings
        # only: holding Node values would pin whole trees.
        self.js_symbol_constants: set[str] = set()
        self._js_symbol_assignments: list[tuple[str, str, str]] = []
        self.js_symbol_member_types: dict[str, set[str]] = {}
        self._js_proto_evidence_cache: dict[tuple[str, str | None], bool] = {}
        self._overload_arities: dict[str, Arity | None] = {}
        # What each C/C++ source declares at file scope, read when a bare
        # function name in C resolves outside its own file (issue #2529).
        self._c_file_scopes: dict[str, CFileScope] = {}
        self._pointer_calls = PointerCalls(self._c_include_closure)
        # The repo headers each C/C++ file includes, directly or through
        # another header (#2593 review).
        self._c_include_closures: dict[str, frozenset[str]] = {}
        # factory qn -> the class its returns construct, read once per pass
        # (issue #2453). Strings only, so no tree is pinned.
        self._js_factory_classes: dict[str, str | None] = {}
        self._js_factory_constants: dict[str, dict[str, str]] = {}
        self._js_factory_functions: dict[str, str | None] = {}
        self._js_property_types: dict[tuple[str, str], _ReceiverDeclaration | None] = {}

        # The import processor owns the record (#1568); every pass notes
        # through it so the empty-name guard lives in one place.
        self._note_unresolved = import_processor.note_unresolved
        self._resolver = CallResolver(
            function_registry=function_registry,
            import_processor=import_processor,
            type_inference=type_inference,
            class_inheritance=class_inheritance,
            type_aliases=type_aliases,
            interface_implementers=interface_implementers,
            rehydrated_definition_paths=rehydrated_definition_paths,
            rust_function_modules=rust_function_modules,
            declared_module_qns=declared_module_qns,
            rehydrated_interface_implementers=rehydrated_interface_implementers,
            go_package_names=self._go_package_names,
            go_links=go_links,
            cpp_callable_fields=cpp_callable_fields,
        )
        self._generic_types = generic_receivers.GenericTypes(self._resolver)
        self._elements = indexed_receivers.Elements()
        # Inter-procedural callable-parameter flow: ordered params per function and
        # the per-call-site argument bindings, resolved to a fixpoint in finalize.
        self._flow_param_names: dict[str, list[str]] = {}
        self._go_type_declarations: (
            tuple[Node, dict[str, list[tuple[int, _Span | None]]]] | None
        ) = None
        # Return-value / factory tracing rides along: functions each function
        # may return (nested closures), and call sites `x = factory(...); x(cb)`
        # where cb flows into the returned closure's callable parameter.
        # Resolved to a fixpoint in finalize, so factory and call site may be
        # in any order. Keyed by the file whose walk recorded them, and the
        # file being walked writes into `_flow_bucket`.
        self._callable_flow: dict[Path, _FileCallableFlow] = {}
        self._flow_bucket = _FileCallableFlow()
        # The field names each file calls and the constructor classes it
        # defines, for the next sync's flow closure.
        self._field_call_names: dict[Path, set[str]] = {}
        self._ctor_classes_by_file: dict[Path, set[str]] = {}
        self._constructor_fields: set[str] = set()
        # Files whose call pass failed this run, whole or in one caller, for
        # the sync summary (issue #3173); `_call_file` is the file being walked.
        self.failed_call_files: set[Path] = set()
        self._call_file: Path | None = None
        selection = capture if capture is not None else ALL_ENABLED
        self._io_processor = IOAccessProcessor(
            ingestor,
            import_processor,
            selection=selection,
            module_paths=self.module_qn_to_file_path,
            ast_cache=ast_cache,
            go_package_names=self._go_package_names,
            project_name=project_name,
        )
        self._dispatch_registry = DispatchRegistryProcessor(
            ingestor=ingestor,
            selection=selection,
            function_registry=function_registry,
        )
        self._rpc_exposure = RpcProcessor(
            ingestor=ingestor,
            import_processor=import_processor,
            selection=selection,
            function_registry=function_registry,
            simple_name_lookup=type_inference.simple_name_lookup,
            module_paths=self.module_qn_to_file_path,
            go_package_names=self._go_package_names,
            go_function_return_types=type_inference.go_function_return_types,
            ast_cache=ast_cache,
        )
        self._flow_processor = FlowProcessor(
            ingestor,
            import_processor,
            self._resolver,
            selection=selection,
            function_locations=self.function_locations,
            project_name=project_name,
            urls=self._io_processor.urls,
        )

    @_site_scoped
    def _emit_implicit_cpp_calls(self) -> None:
        self._resolution = cs.EdgeResolution.EXACT
        for call in self._cpp_sites.implicit:
            if target := call.binding.target:
                self._site_node = call.site
                self._emit_rel(
                    (
                        call.caller.label,
                        cs.KEY_QUALIFIED_NAME,
                        call.caller.qualified_name,
                    ),
                    cs.RelationshipType.CALLS,
                    (target[0], cs.KEY_QUALIFIED_NAME, target[1]),
                    {**call.binding.properties(), cs.KEY_IMPLICIT: True},
                )

    def _at_site(self, properties: PropertyDict | None) -> PropertyDict | None:
        """An edge's properties with those of the site being read."""
        site = self._site_node
        if site is None:
            return properties
        cached = self._site_cache
        if cached is None or cached[0] is not site:
            cached = (site, call_site_properties(site))
            self._site_cache = cached
        return {**cached[1], **properties} if properties else dict(cached[1])

    def _is_dispatched(
        self, caller: str, callee: str, properties: PropertyDict | None
    ) -> bool:
        """The generic callback pass can also find a C++ std::function
        argument. Keep the pointer site's non-exact verdict there."""
        if not properties or cs.KEY_VIA_PARAM not in properties:
            return False
        line, col = properties.get(cs.KEY_LINE), properties.get(cs.KEY_COL)
        return (
            isinstance(line, int)
            and isinstance(col, int)
            and (caller, callee, line, col) in self._pointer_calls.dispatched
        )

    def _add_evidence(self, properties: PropertyDict, target: str) -> None:
        """Say what a guessed edge rests on."""
        match = self._resolution
        kind = cs.HeuristicKind.OTHER
        if isinstance(match, NameMatch) and match.target == target:
            properties[cs.KEY_CANDIDATES] = match.candidates
            single = match.candidates == 1
            kind = cs.HeuristicKind.UNIQUE_NAME if single else cs.HeuristicKind.RANKED
        elif isinstance(match, NameMatch):
            kind = cs.HeuristicKind.REDIRECTED
        elif isinstance(match, cs.HeuristicKind):
            kind = match
        properties[cs.KEY_HEURISTIC_KIND] = kind

    def _emit_rel(
        self,
        from_spec: tuple[str, str, str],
        rel_type: str,
        to_spec: tuple[str, str, str],
        properties: PropertyDict | None = None,
    ) -> None:
        # Every CALLS/REFERENCES/INSTANTIATES edge this processor emits goes
        # through here so the current site (line/col/arg shape of the
        # producing expression) rides along as edge properties (#1522).
        to_spec = self._variant_spec(to_spec)
        # Invoking a class constructs it. A direct `Config()` is written as
        # INSTANTIATES, and a class reached through a callable parameter
        # (`ensure(Config)` running `obj_type()`) is the same fact; as CALLS it
        # was an edge type the schema does not have (issue #2394).
        if rel_type == cs.RelationshipType.CALLS and to_spec[0] == cs.NodeLabel.CLASS:
            rel_type = cs.RelationshipType.INSTANTIATES
        properties = self._at_site(properties)
        if self._is_dispatched(from_spec[2], to_spec[2], properties):
            return
        if rel_type in cs.RESOLUTION_RELATIONSHIPS:
            label = resolution_label(self._resolution)
            properties = {**(properties or {}), cs.KEY_RESOLUTION: label}
            if label == cs.EdgeResolution.HEURISTIC:
                self._add_evidence(properties, to_spec[2])
        if properties:
            self.ingestor.ensure_relationship_batch(
                from_spec, rel_type, to_spec, properties=properties
            )
        else:
            self.ingestor.ensure_relationship_batch(from_spec, rel_type, to_spec)

    def _variant_spec(self, spec: tuple[str, str, str]) -> tuple[str, str, str]:
        """The target under its own label: one test file can have a class
        `Component` and a function `Component`, and the lookup names the
        label of the first. The graph drops a link to a label it has not."""
        label, key, qn = spec
        if cs.DUP_QN_MARKER not in qn or label not in _TWIN_LABELS:
            return spec
        kind = self._resolver.function_registry.get(qn)
        return (kind.value, key, qn) if kind in _TWIN_LABELS else spec

    def _get_node_name(self, node: Node, field: str = cs.FIELD_NAME) -> str | None:
        name_node = node.child_by_field_name(field)
        if not name_node:
            return None
        text = name_node.text
        # Replacement decode, not strict: one undecodable byte in this file
        # must not abort the whole call pass and strand the file's CALLS
        # edges (issue #1797). This is NOT the call pass's only name funnel
        # -- `_get_call_target_name` decodes call targets separately and is
        # routed through the same helper.
        return None if text is None else decode_node_text(text)

    def _collect_all_call_nodes(
        self,
        root_node: Node,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> tuple[list[Node], list[int]]:
        calls_query = queries[language].get(cs.QUERY_CALLS)
        if not calls_query:
            return [], []
        cursor = QueryCursor(calls_query)
        captures = sorted_captures(cursor, root_node)
        call_nodes = captures.get(cs.CAPTURE_CALL, [])
        call_starts = [n.start_byte for n in call_nodes]
        return call_nodes, call_starts

    def _filtered_calls_for(
        self,
        func_node: Node,
        language: cs.SupportedLanguage,
        all_call_nodes: list[Node] | None,
        call_starts: list[int] | None,
        owned_func_nodes: list[Node],
    ) -> list[Node] | None:
        # A nested function with a caller of its own, including a Lua
        # callback, owns the calls in its body.
        if all_call_nodes is None or call_starts is None:
            return None
        if language in _JS_TS_LANGUAGES or language in (
            cs.SupportedLanguage.PYTHON,
            cs.SupportedLanguage.RUST,
            cs.SupportedLanguage.JULIA,
            cs.SupportedLanguage.LUA,
        ):
            return self._calls_owned_by(
                func_node, owned_func_nodes, all_call_nodes, call_starts, language
            )
        calls = self._filter_calls_in_node(all_call_nodes, call_starts, func_node)
        if language == cs.SupportedLanguage.CPP:
            # A nested local method or lambda has its own caller node.
            return [
                call
                for call in calls
                if not cpp_local_types.in_nested_callable(call, func_node)
            ]
        return calls

    def _filter_calls_in_node(
        self,
        all_call_nodes: list[Node],
        call_starts: list[int],
        container: Node,
    ) -> list[Node]:
        start = container.start_byte
        end = container.end_byte
        # A Dart definition is a signature node whose body is a SIBLING;
        # widen to the body's end or every body call escapes its caller.
        if container.type in cs.DART_SIGNATURE_TYPES:
            end = dart_utils.dart_definition_end_byte(container)
        lo = bisect_left(call_starts, start)
        hi = bisect_right(call_starts, end)
        return [n for n in all_call_nodes[lo:hi] if n.end_byte <= end]

    def _filter_top_level_calls(
        self,
        all_call_nodes: list[Node],
        call_starts: list[int],
        func_nodes: list[Node],
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> list[Node]:
        # Calls inside a function's BODY belong to that function, not the
        # module; only genuine top-level calls are module-attributed. The body
        # (not the whole node) is the boundary so def-time calls in the
        # signature (default args like `def f(x=make_default())` and
        # decorators) run at module load and stay module-attributed. A node
        # with no body is not a real function scope (e.g. a file-scope
        # declaration `int x = top();` captured as a function); its calls run
        # at load time, so it excludes nothing.
        nested_starts = {
            call.start_byte
            for func_node in func_nodes
            for part in self._deferred_parts(func_node, module_qn, language)
            for call in self._filter_calls_in_node(all_call_nodes, call_starts, part)
        }
        return [c for c in all_call_nodes if c.start_byte not in nested_starts]

    def _deferred_parts(
        self, func_node: Node, module_qn: str, language: cs.SupportedLanguage
    ) -> list[Node]:
        # The parts of a definition that run when it is called.
        # A Dart constructor's `: this(...)` / `: super(...)` / field
        # initializer clauses run with it, outside its body (issue #2482).
        parts = dart_utils.dart_constructor_clauses(func_node)
        body = self._definition_body(func_node)
        if body is None and func_node.type in (
            cs.TS_JULIA_FUNCTION_DEFINITION,
            cs.TS_JULIA_MACRO_DEFINITION,
        ):
            # No body field: the body is everything after the signature.
            # A head the naming pass refuses owns no body: its calls
            # bubble to the module (issue #1882 review).
            if julia_utils.julia_function_head_name(func_node):
                parts.extend(func_node.named_children[1:])
            return parts
        if body is None:
            body = self._julia_assigned_body(func_node, module_qn)
        if body is None:
            return parts
        if language in _JS_TS_LANGUAGES and (
            parameters := func_node.child_by_field_name(cs.FIELD_PARAMETERS)
        ):
            # JS defaults run when invoked, not when declared (#2688).
            parts.append(parameters)
        parts.append(body)
        return parts

    @staticmethod
    def _definition_body(func_node: Node) -> Node | None:
        body = func_node.child_by_field_name(cs.FIELD_BODY)
        if body is None and func_node.type == cs.TS_SQL_CREATE_FUNCTION:
            # a SQL routine's body is an unnamed `function_body` child;
            # missing it kept every body call module-attributed as well
            body = next(
                (
                    child
                    for child in func_node.named_children
                    if child.type == "function_body"
                ),
                None,
            )
        # a Dart body is a SIBLING of its signature, not a field
        return body if body is not None else dart_utils.dart_body_node(func_node)

    def _julia_assigned_body(self, func_node: Node, module_qn: str) -> Node | None:
        # The RHS is the body; an anonymous arrow's calls stay
        # module-attributed or they drop entirely.
        if (
            func_node.type
            not in (cs.TS_JULIA_ASSIGNMENT, cs.TS_JULIA_ARROW_FUNCTION_EXPRESSION)
            or len(func_node.named_children) < 2
            or self._julia_caller_name(func_node, module_qn) is None
        ):
            return None
        return func_node.named_children[-1]

    def _sibling_qn_in_macro_namespace(self, qn: str, want_macro: bool) -> str | None:
        # A same-named function/macro pair collides on one natural name;
        # the needed twin is the other bucket member.
        natural = qn.rsplit(cs.DUP_QN_MARKER, 1)[0] if cs.DUP_QN_MARKER in qn else qn
        registry = self._resolver.function_registry
        bucket = registry.variants(natural)
        if len(bucket) < 2:
            return None
        matches = [
            candidate
            for candidate in bucket
            if registry.get(candidate) is not None
            and (candidate in self.macro_qns) == want_macro
        ]
        return matches[0] if len(matches) == 1 else None

    def _julia_caller_name(self, func_node: Node, module_qn: str) -> str | None:
        # The name the definition pass registers for this node, or None
        # while it stays anonymous; every caller pass derives attribution
        # through this helper so both passes name a node identically.
        name = julia_utils.julia_function_head_name(
            func_node
        ) or julia_utils.julia_arrow_assigned_name(func_node)
        if name:
            return name
        if (
            recorded := self._recorded_caller(func_node, module_qn)
        ) is not None and recorded.is_named:
            return recorded.qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        return None

    def _bare_decorator_name(self, decorator_node: Node) -> str | None:
        # A bare decorator `@task` / `@pkg.deco` (no call parens) is not a
        # `call` node, so the normal call pass misses it even though applying
        # it runs `task(func)` at module load. A call decorator `@deco(...)`
        # IS already captured, so skip it here.
        named = decorator_node.named_children
        if not named:
            return None
        expr = named[0]
        if expr.type in (cs.TS_IDENTIFIER, cs.TS_ATTRIBUTE) and expr.text is not None:
            return expr.text.decode(cs.ENCODING_UTF8)
        return None

    def _runs_at_module_load(self, node: Node) -> bool:
        # A definition runs at module load only at module or class-body scope;
        # nested inside a function body it runs at that function's call time,
        # so its decorator is not a module-load call.
        ancestor = node.parent
        while ancestor is not None:
            if ancestor.type == cs.TS_PY_FUNCTION_DEFINITION:
                return False
            ancestor = ancestor.parent
        return True

    @_site_scoped
    def _ingest_decorator_calls(
        self,
        nodes: list[Node],
        module_qn: str,
        root_node: Node,
        lang_config: LanguageSpec,
    ) -> None:
        # Emit `(Module)->decorator` CALLS for bare decorators on functions,
        # methods, AND classes: the decoration executes at module-load time,
        # so the module is the caller. Only first-party callables get an edge.
        module_spec = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn)
        alias_map: dict[str, str] | None = None
        for node in nodes:
            parent = node.parent
            if parent is None or parent.type != cs.TS_PY_DECORATED_DEFINITION:
                continue
            if not self._runs_at_module_load(parent):
                continue
            alias_map = self._emit_decorator_calls_on(
                parent, module_spec, module_qn, root_node, lang_config, alias_map
            )

    def _emit_decorator_calls_on(
        self,
        parent: Node,
        module_spec: tuple[str, str, str],
        module_qn: str,
        root_node: Node,
        lang_config: LanguageSpec,
        alias_map: dict[str, str] | None,
    ) -> dict[str, str] | None:
        # One decorated definition's bare decorators, each a module-load CALLS
        # edge; returns the (lazily built) local-alias map for the next one.
        decorator_labels = (
            cs.NodeLabel.FUNCTION,
            cs.NodeLabel.METHOD,
            cs.NodeLabel.CLASS,
        )
        for child in parent.children:
            if child.type != cs.TS_PY_DECORATOR:
                continue
            self._site_node = child
            name = self._bare_decorator_name(child)
            if not name:
                continue
            callee, alias_map = self._resolve_decorator_callee(
                name, module_qn, root_node, lang_config, alias_map
            )
            if callee and callee[0] in decorator_labels:
                self._emit_bare_decorator_targets(module_spec, *callee)
        return alias_map

    def _emit_bare_decorator_targets(
        self, module_spec: tuple[str, str, str], callee_type: str, callee_qn: str
    ) -> None:
        # `@deco` runs `deco(func)`, so it binds as that call does: each
        # same-named definition is a candidate, and a class is constructed.
        # networkx's `@nx._dispatchable` is a class with a same-named docs
        # shim; skipping classes left its decorator sites on the shim alone
        # (issue #2621).
        registry = self._resolver.function_registry
        variants = registry.variants(callee_qn)
        prev_resolution = self._resolution
        if len(variants) > 1:
            self._resolution = cs.EdgeResolution.OVERLOAD
        try:
            for variant in variants:
                targets: list[tuple[str, str]] = []
                match registry.get(variant):
                    case NodeType.FUNCTION | NodeType.METHOD as kind:
                        targets.append((cs.NodeLabel(kind.value), variant))
                    case NodeType.CLASS:
                        # `_emit_rel` writes a CALLS to a Class as INSTANTIATES.
                        targets.append((cs.NodeLabel.CLASS, variant))
                        init_qn = f"{variant}{cs.SEPARATOR_DOT}{cs.PY_METHOD_INIT}"
                        if init_qn in registry:
                            targets.append((cs.NodeLabel.METHOD, init_qn))
                    case None if callee_type != cs.NodeLabel.CLASS:
                        targets.append((callee_type, variant))
                for label, target_qn in targets:
                    self._emit_rel(
                        module_spec,
                        cs.RelationshipType.CALLS,
                        (label, cs.KEY_QUALIFIED_NAME, target_qn),
                    )
        finally:
            self._resolution = prev_resolution

    def _resolve_decorator_callee(
        self,
        name: str,
        module_qn: str,
        root_node: Node,
        lang_config: LanguageSpec,
        alias_map: dict[str, str] | None,
    ) -> tuple[tuple[str, str] | None, dict[str, str] | None]:
        resolver = self._resolver
        callee = resolver.resolve_function_call(name, module_qn)
        if not callee and cs.SEPARATOR_DOT not in name:
            # `@alias` where `alias = task` still calls task at load;
            # reuse the local-alias fallback the call pass uses.
            if alias_map is None:
                alias_map = self._build_local_alias_map(
                    root_node, lang_config, module_qn
                )
            if (rhs := alias_map.get(name)) is not None:
                callee = resolver.resolve_function_call(rhs, module_qn)
        return callee, alias_map

    def _module_qn(self, file_path: Path, relative_path: Path) -> str:
        # The definition pass is the single source of truth for module qns:
        # same-stem siblings (Aggregator.cpp / Aggregator.h) get a
        # collision-disambiguated qn there, and recomputing from the path
        # here attributed every caller inside such a header to a module qn
        # with no node, silently dropping its CALLS (issue #652).
        if self._path_to_module_qn is None:
            self._path_to_module_qn = {
                path: qn for qn, path in self.module_qn_to_file_path.items()
            }
        if registered := self._path_to_module_qn.get(file_path):
            return registered
        file_name = file_path.name
        if file_name in (*cs.PY_PACKAGE_INIT_FILES, cs.MOD_RS):
            return cs.SEPARATOR_DOT.join(
                [self.project_name] + list(relative_path.parent.parts)
            )
        return cs.SEPARATOR_DOT.join(
            [self.project_name] + list(relative_path.with_suffix("").parts)
        )

    def collect_callable_field_bindings(
        self,
        file_path: Path,
        root_node: Node,
        language: cs.SupportedLanguage,
        table_reader: TableReader | None = None,
    ) -> None:
        # Python needs just the field names before the walk. The ordinary
        # argument pass sees the caller's bindings, unlike a module-wide
        # second resolution of every constructor argument (#3054).
        if (
            language != cs.SupportedLanguage.PYTHON
            and language not in _C_FAMILY_LANGUAGES
        ):
            return
        try:
            module_qn = self._module_qn(
                file_path, cached_relative_path(file_path, self.repo_path)
            )
            if language in _C_FAMILY_LANGUAGES:
                self._pointer_calls.collect(module_qn, root_node, table_reader)
                return
            self._ctor_classes_by_file[file_path] = set()
            self._collect_ctor_field_metadata(root_node, module_qn, file_path)
        except Exception as e:
            self.failed_call_files.add(file_path)
            logger.error(ls.CALL_PROCESSING_FAILED, path=file_path, error=e)

    def finalize_callable_field_bindings(self) -> None:
        self._pointer_calls.bind(self._c_function_value_targets, self._function_at)
        self._constructor_fields = self._resolver.constructor_field_names()

    def _function_at(self, module_qn: str, line: int, column: int) -> str | None:
        location = self.function_locations.get((module_qn, line, column))
        return location.qualified_name if location else None

    def pointer_files(self) -> tuple[dict[str, PointerFile], dict[str, str]]:
        """What the next sync needs of each C and C++ module, and the module
        including each table fragment."""
        units = self._pointer_calls.units
        return (
            self._pointer_calls.files(),
            {key: module for module, unit in units.items() for key in unit.fragments},
        )

    def _collect_ctor_field_metadata(
        self, root_node: Node, module_qn: str, file_path: Path
    ) -> None:
        # For every class in this file, record the ordered ctor param names
        # (__init__ params, or annotated class-body fields for
        # NamedTuple/dataclass classes without __init__) and the
        # param -> attribute renames from `self.attr = param` statements.
        # The stack carries each node's ENCLOSING class qn so a nested class
        # (Inner inside Outer) resolves to module.Outer.Inner: a bare
        # resolve_function_call("Inner", module_qn) would miss it. A class
        # inside a FUNCTION is skipped (qn is caller-scoped), so
        # nested-in-method classes never reach here.
        stack: list[tuple[Node, str | None]] = [
            (child, None) for child in root_node.children
        ]
        while stack:
            node, enclosing_qn = stack.pop()
            if node.type == cs.TS_PY_FUNCTION_DEFINITION:
                continue
            if node.type == cs.TS_PY_CLASS_DEFINITION:
                self._visit_ctor_class(node, enclosing_qn, module_qn, file_path, stack)
            else:
                stack.extend((c, enclosing_qn) for c in node.children)

    def _visit_ctor_class(
        self,
        node: Node,
        enclosing_qn: str | None,
        module_qn: str,
        file_path: Path,
        stack: list[tuple[Node, str | None]],
    ) -> None:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        class_name = safe_decode_text(name_node) if name_node else None
        body = node.child_by_field_name(cs.FIELD_BODY)
        if not class_name or body is None:
            return
        class_qn = self._ctor_class_qn(class_name, enclosing_qn, module_qn)
        # Descend into the body with THIS class as the enclosing scope so
        # its nested classes resolve; skip metadata when unresolved.
        stack.extend((c, class_qn) for c in body.children)
        if class_qn is not None:
            self._ctor_classes_by_file.setdefault(file_path, set()).add(class_qn)
            self._record_class_ctor_metadata(body, class_qn)

    def _ctor_class_qn(
        self, class_name: str, enclosing_qn: str | None, module_qn: str
    ) -> str | None:
        resolver = self._resolver
        if enclosing_qn is not None:
            candidate_qn = f"{enclosing_qn}{cs.SEPARATOR_DOT}{class_name}"
            if resolver.function_registry.get(candidate_qn) == cs.NodeLabel.CLASS:
                return candidate_qn
            return None
        resolved = resolver.resolve_function_call(class_name, module_qn)
        return resolved[1] if resolved and resolved[0] == cs.NodeLabel.CLASS else None

    def _record_class_ctor_metadata(self, body: Node, class_qn: str) -> None:
        params, attrs = constructor_fields(body)
        self._resolver.record_ctor_params(class_qn, params)
        for param, attr in attrs.items():
            self._resolver.record_ctor_param_attr(class_qn, param, attr)

    @property
    def declares_string_calls(self) -> bool:
        """Whether the repository declares `[[string_calls]]` dispatchers,
        whose edges only this pass emits."""
        return bool(self._string_call_specs)

    def reset_resolution_caches(self) -> None:
        self._resolver.reset_resolution_caches()
        self._rpc_exposure.reset()
        self._resolver.type_inference.reset_semantic_join_memos()
        # Both indexes are derived from module_qn_to_file_path and rebuilt
        # lazily: the package index only when the map's SIZE changes, the
        # path index never. A deleted module removed from the map and a new
        # one added in the same run leave the size unchanged, so a stale
        # entry would survive into Pass 3 and raise on lookup.
        self._package_index = {}
        self._package_index_size = -1
        self._path_to_module_qn = None
        self._overload_arities.clear()
        self._c_file_scopes = {}
        self._c_include_closures = {}
        self._js_property_types.clear()
        # A re-parsed factory may construct something else now.
        self._js_factory_classes = {}
        self._js_factory_constants = {}
        self._js_factory_functions = {}
        self._js_ts_program_env_cache = None
        self._js_ts_reassigned_cache = {}
        # The C# per-class member index (issue #2453) is read off the
        # registry, which a re-parse just changed.
        if (csharp := self._resolver.type_inference._csharp_type_inference) is not None:
            csharp.reset_member_index()

    def process_calls_in_file(
        self,
        file_path: Path,
        root_node: Node,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        func_class_captures_cache: dict[Path, dict] | None = None,
    ) -> None:
        # A callee fans out only over the same-named definitions of the
        # caller's own language family: a Go `Helper()` never runs the Python
        # method that took `Helper@2` beside it (issue #3954).
        with self._resolver.function_registry.in_language(language):
            self._process_calls_in_file(
                file_path, root_node, language, queries, func_class_captures_cache
            )

    def _process_calls_in_file(
        self,
        file_path: Path,
        root_node: Node,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        func_class_captures_cache: dict[Path, dict] | None,
    ) -> None:
        relative_path = cached_relative_path(file_path, self.repo_path)
        logger.debug("Processing calls in cached AST for: {path}", path=relative_path)
        # A re-walk describes the file's current source; appending to the old
        # records kept a removed call site's callback edge alive forever.
        self._flow_bucket = self._callable_flow[file_path] = _FileCallableFlow()
        self._field_call_names[file_path] = set()
        self._call_file = file_path
        self._js_ts_program_env_cache = None
        self._js_ts_reassigned_cache = {}
        self._php_types = {}

        module_qn: str | None = None
        try:
            module_qn = self._module_qn(file_path, relative_path)

            if language in _C_FAMILY_LANGUAGES:
                sites = self.cpp_calls.pop(relative_path.as_posix(), {})
                self._cpp_sites = cpp_calls.for_tree(
                    sites, root_node, module_qn, self.function_locations
                )
                self._emit_implicit_cpp_calls()
            self._dispatch_registry.process_file(root_node, module_qn, language)
            if language == cs.SupportedLanguage.GO:
                inference = self._resolver.type_inference
                self._go_file_vars = {
                    name: result
                    for name, segments in inference.go_type_inference.package_call_bindings(
                        root_node
                    )
                    if (
                        result := inference._infer_go_call_return_type(
                            segments, module_qn, {}
                        )
                    )
                }

            if language == cs.SupportedLanguage.LEAN:
                # Lean has no call syntax to capture: a use is a name
                # written where an expression can be, found by Lean's rule
                # for names (parsers.lean.calls).
                self._process_lean_calls(root_node, module_qn)
                return

            call_name_cache: dict[int, str | None] = {}

            combined_captures = self._file_combined_captures(
                file_path, root_node, language, func_class_captures_cache
            )

            all_call_nodes, call_starts, func_node_starts = self._file_call_nodes(
                combined_captures, root_node, language, queries
            )
            if language == cs.SupportedLanguage.SYSTEMVERILOG:
                from .systemverilog.calls import emit_calls

                emit_calls(
                    all_call_nodes,
                    module_qn,
                    self._resolver.import_processor.systemverilog,
                    self._resolver.function_registry,
                    self.ingestor,
                )
                return
            sorted_func_nodes = combined_captures.get(cs.CAPTURE_FUNCTION)
            if language in _JS_TS_LANGUAGES:
                self._resolver.js_bare_bindings = (
                    module_qn,
                    self._js_bare_bindings(root_node, module_qn, language),
                )

            self._process_calls_in_functions(
                root_node,
                module_qn,
                language,
                queries,
                all_call_nodes,
                call_starts,
                call_name_cache=call_name_cache,
                combined_captures=combined_captures or None,
            )
            # Bare decorators (`@task`) are not call nodes; emit their
            # module-load CALLS before the empty-`all_call_nodes` early return,
            # since a file may have decorators but no other calls. Classes can
            # be decorated too, so include captured class nodes.
            # A dispatch table (HANDLERS = {"k": fn}) at module scope keeps its
            # entries reachable; scan before the no-calls early return so a file
            # that only defines functions and a table is still covered. Runs for
            # every flow language with an object/array/dict literal form.
            self._ingest_module_scope_references(
                root_node,
                module_qn,
                language,
                queries,
                combined_captures,
                sorted_func_nodes,
            )
            has_python_property_reads = (
                language == cs.SupportedLanguage.PYTHON
                and bool(self._resolver.function_registry.property_names())
            )
            has_grpc_subclass = self._rpc_exposure.may_expose_subclass(
                root_node, module_qn, language
            )
            if (
                not all_call_nodes
                and language
                not in (
                    cs.SupportedLanguage.CSHARP,
                    cs.SupportedLanguage.CPP,
                    cs.SupportedLanguage.DART,
                    cs.SupportedLanguage.PHP,
                    cs.SupportedLanguage.RUST,
                )
                and language not in _JS_TS_LANGUAGES
                and not has_python_property_reads
                and not has_grpc_subclass
            ):
                # A file with no call expressions has nothing further to
                # process, except in C#, where a class can still READ
                # properties (`return Size;`), C++, where a ctor's
                # member initializer list (`: buffer(g, 0)`) runs base
                # ctors without any call_expression node, Dart, where
                # a getter body can read another getter (`=> _wonders.length`,
                # issue #873), JS/TS, where a method's inline callback
                # (`run() { return () => 1; }`) gets its REFERENCES edge only
                # when the class pass runs (issue #970), and PHP, where a
                # method can store `[$this, 'm']` or a closure without any
                # call node (issue #3117). Rust impl methods may also store
                # fn items without calling anything (#3076).
                return
            field_initializer_starts = self._process_calls_in_classes(
                root_node,
                module_qn,
                language,
                queries,
                all_call_nodes,
                call_starts,
                call_name_cache=call_name_cache,
                combined_captures=combined_captures,
                sorted_func_nodes=sorted_func_nodes,
                func_node_starts=func_node_starts,
            )
            module_calls = self._module_level_calls(
                all_call_nodes, call_starts, sorted_func_nodes, language, module_qn
            )
            if field_initializer_starts:
                # Field-initializer calls already attributed to a
                # constructor/class must not also reach the Module.
                module_calls = [
                    call
                    for call in module_calls
                    if call.start_byte not in field_initializer_starts
                ]
            self._ingest_function_calls(
                root_node,
                module_qn,
                cs.NodeLabel.MODULE,
                module_qn,
                language,
                queries,
                call_nodes=module_calls,
                call_name_cache=call_name_cache,
            )

        except Exception as e:
            self.failed_call_files.add(file_path)
            logger.error(ls.CALL_PROCESSING_FAILED, path=file_path, error=e)
        finally:
            self._call_file = None
            if language in _C_FAMILY_LANGUAGES:
                self._cpp_sites = cpp_calls.FileCalls()
            # The receiver binding index is only ever consulted by sites in
            # the SAME file; evicting here (errors and early returns
            # included) keeps the map from retaining one parse tree per
            # JS/TS module for the rest of the pass.
            if module_qn is not None:
                self._js_file_receiver_bindings.pop(module_qn, None)

    def walk_engine_callers(
        self,
        file_path: Path,
        root_node: Node,
        module_qn: str,
        callers: Sequence[GoCaller],
    ) -> int:
        """The I/O group's walks over a Go file whose calls the Rust engine
        walked (engine_io_view.py): each caller it listed, found in this
        tree by its span, walked as `_ingest_function_calls` walks one, with
        the engine's local types and parameter slots, and the callee of each
        call answered from the engine's table for it. A caller whose walk
        fails costs its own edges, as in the call pass (#3173). Its calls
        resolve among Go's own definitions, as Go's call pass resolves them
        (issue #3954). Returns how many callers the tree holds no node for:
        a tree of other bytes than the engine read, whose edges are missing."""
        self._call_file = file_path
        missed = 0
        try:
            with self._resolver.function_registry.in_language(cs.SupportedLanguage.GO):
                for caller in callers:
                    node = find_caller(root_node, caller)
                    if node is None:
                        missed += 1
                        continue
                    try:
                        self._walk_engine_caller(node, caller, module_qn)
                    except Exception as e:
                        self._record_caller_failure(
                            ls.CALLER_CALLS_FAILED, caller.qualified_name, e
                        )
        finally:
            self._call_file = None
        return missed

    def _walk_engine_caller(
        self, caller_node: Node, caller: GoCaller, module_qn: str
    ) -> None:
        language = cs.SupportedLanguage.GO
        caller_spec = (
            cs.NodeLabel(caller.label),
            cs.KEY_QUALIFIED_NAME,
            caller.qualified_name,
        )

        def has_own_pass(node: Node) -> bool:
            return self._caller_func_name(node, language, module_qn) is not None

        self._io_processor.process_io_for_caller(
            caller_node, caller_spec, module_qn, language, has_own_pass=has_own_pass
        )
        self._rpc_exposure.process_caller(
            caller_node, module_qn, language, caller_spec, has_own_pass
        )
        self._resolver.go_engine_callees = caller.callees
        try:
            self._flow_processor.process_flow_for_caller(
                caller_node,
                caller_spec,
                caller.qualified_name,
                module_qn,
                language,
                caller.class_context,
                dict(caller.local_types),
                has_own_pass=has_own_pass,
                parameter_slots=caller.parameter_slots,
            )
        finally:
            self._resolver.go_engine_callees = None

    def _process_lean_calls(self, root_node: Node, module_qn: str) -> None:
        """CALLS from each Lean declaration, or from the file for what is
        outside one, to every project function it uses."""
        module_spec = (cs.NodeLabel.MODULE.value, cs.KEY_QUALIFIED_NAME, module_qn)
        functions, others = lean_calls.lean_callers(root_node)
        for node in functions:
            recorded = self._recorded_caller(node, module_qn)
            caller_spec = (
                module_spec
                if recorded is None
                else (recorded.label, cs.KEY_QUALIFIED_NAME, recorded.qualified_name)
            )
            self._emit_lean_uses(
                node,
                caller_spec,
                module_qn,
                lean_calls.lean_caller_scope(node),
                lean_calls.lean_signature_end(node),
            )
        for node in others:
            self._emit_lean_uses(
                node, module_spec, module_qn, lean_utils.lean_scope_at(node), 0
            )

    def _emit_lean_uses(
        self,
        node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        scope: lean_utils.LeanScope,
        signature_end: int,
    ) -> None:
        resolver = self._resolver
        names = resolver.import_processor.lean_names
        registry = resolver.function_registry
        collected = lean_calls.lean_uses(node)
        bound = lean_calls.lean_bindings_in_scope(collected.bound, scope, node)
        for use in collected.uses:
            callee = lean_calls.resolve_lean_use(
                use,
                bound,
                scope,
                module_qn,
                names,
                resolver.class_inheritance,
            )
            if callee is None:
                # A declaration a file not indexed yet may make: what that
                # file is matched by when it comes (issue #1568).
                if waited := lean_calls.lean_awaited_name(
                    use, bound, scope, module_qn, names
                ):
                    self._note_unresolved(module_qn, waited)
                continue
            if (
                callee.qualified_name == caller_spec[2]
                and use.node.start_byte < signature_end
            ):
                # In its own signature a declaration's name is not yet one.
                continue
            kind = registry.get(callee.qualified_name)
            if kind is None:
                continue
            self.ingestor.ensure_relationship_batch(
                caller_spec,
                cs.RelationshipType.CALLS,
                (kind.value, cs.KEY_QUALIFIED_NAME, callee.qualified_name),
                properties=_lean_use_properties(use, callee),
            )

    @staticmethod
    def _file_combined_captures(
        file_path: Path,
        root_node: Node,
        language: cs.SupportedLanguage,
        func_class_captures_cache: dict[Path, dict] | None,
    ) -> dict[str, list[Node]]:
        if (
            func_class_captures_cache is not None
            and file_path in func_class_captures_cache
        ):
            return func_class_captures_cache[file_path]
        combined_query = COMBINED_FUNC_CLASS_QUERIES.get(language)
        if combined_query:
            cursor = QueryCursor(combined_query)
            return sorted_captures(cursor, root_node)
        return {}

    def _file_call_nodes(
        self,
        combined_captures: dict[str, list[Node]],
        root_node: Node,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> tuple[list[Node], list[int] | None, list[int] | None]:
        # The file's call nodes plus the call/function start offsets the
        # per-scope filters bisect; both offset lists stay None when the file
        # captured no function or class to filter by.
        cached_calls = combined_captures.get(cs.CAPTURE_CALL)
        if cached_calls is not None:
            all_call_nodes = cached_calls
            call_starts: list[int] | None = None
        else:
            all_call_nodes, call_starts = self._collect_all_call_nodes(
                root_node, language, queries
            )

        sorted_func_nodes = combined_captures.get(cs.CAPTURE_FUNCTION)
        if sorted_func_nodes or combined_captures.get(cs.CAPTURE_CLASS):
            if cached_calls is not None:
                call_starts = [n.start_byte for n in all_call_nodes]
            func_node_starts = (
                [n.start_byte for n in sorted_func_nodes] if sorted_func_nodes else None
            )
        else:
            call_starts = None
            func_node_starts = None
        return all_call_nodes, call_starts, func_node_starts

    def _ingest_module_scope_references(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        combined_captures: dict[str, list[Node]],
        sorted_func_nodes: list[Node] | None,
    ) -> None:
        if language == cs.SupportedLanguage.DART:
            self._ingest_dart_module_initializer_reads(
                root_node,
                module_qn,
                queries[language][cs.QUERY_CONFIG],
                self._resolver.function_registry.property_names()
                | self._resolver.function_registry.setter_names(),
            )
        if language == cs.SupportedLanguage.PYTHON or language in _JS_TS_LANGUAGES:
            self._ingest_py_js_module_references(
                root_node, module_qn, language, queries
            )
        if language == cs.SupportedLanguage.GO:
            self._ingest_go_module_references(root_node, module_qn, language, queries)
        if language in _C_FAMILY_LANGUAGES:
            self._ingest_table_references(module_qn)
            # A file-scope ops table or hook struct (`static hooks_t h = {
            # my_alloc, my_free };`) is wired when the program loads, often in
            # a file that makes no call at all.
            self._ingest_c_function_value_references(
                root_node,
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
                module_qn,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
                cpp=language == cs.SupportedLanguage.CPP,
            )
        if language in _JS_TS_LANGUAGES:
            # A module-scope JSX element (export default <App />) can sit
            # in a file with no call expressions; scan before the early
            # return like the assignment pass.
            self._ingest_jsx_component_references(
                root_node,
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
                module_qn,
                None,
                None,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
                language=language,
            )
        if language == cs.SupportedLanguage.PYTHON:
            self._ingest_module_decorator_calls(
                root_node,
                module_qn,
                language,
                queries,
                combined_captures,
                sorted_func_nodes,
            )
            self._ingest_class_alias_references(
                module_qn, combined_captures.get(cs.CAPTURE_CLASS) or []
            )
        if language == cs.SupportedLanguage.JAVA:
            # A constant runs its enum's constructor without any call
            # expression, so a file holding only an enum has to be covered
            # before the no-calls early return (issue #2547).
            self._ingest_java_enum_constant_ctor_calls(
                module_qn, combined_captures.get(cs.CAPTURE_CLASS) or [], queries
            )
            # `this(...)` runs a sibling constructor and is no call node
            # either (issue #2703).
            self._ingest_java_this_ctor_calls(
                module_qn, combined_captures.get(cs.CAPTURE_CLASS) or []
            )
        if language == cs.SupportedLanguage.SQL:
            # A trigger, aggregate, cast, type or handler clause runs the
            # routine it names without an `invocation`; a schema file often
            # holds no call at all (issue #3181).
            self._ingest_sql_ddl_references(root_node, module_qn)

    @_site_scoped
    def _ingest_java_this_ctor_calls(
        self, module_qn: str, class_nodes: list[Node]
    ) -> None:
        # `Range(int only) { this(only, only); }` runs the class's own
        # constructor that takes two arguments: a CALLS edge from the
        # delegating constructor to each sibling its argument count admits
        # (JLS 15.12.2.1), `exact` for one, `overload` for several.
        for class_node in class_nodes:
            ctors = java_utils.class_constructors(class_node)
            for ctor in ctors:
                self._emit_java_this_ctor_call(ctor, ctors, module_qn)

    def _emit_java_this_ctor_call(
        self, ctor: Node, ctors: list[Node], module_qn: str
    ) -> None:
        # The CALLS edges of one constructor's `this(...)`, if it has one;
        # `ctors` are its class's constructors. Runs inside the @_site_scoped
        # pass above, which restores the site and resolution it sets.
        invocation = java_utils.this_constructor_invocation(ctor)
        caller = (
            self._recorded_caller(ctor, module_qn) if invocation is not None else None
        )
        if invocation is None or caller is None:
            return
        arg_count = java_utils.argument_count(invocation)
        targets = [
            loc
            for target in ctors
            if target.id != ctor.id
            and java_utils.accepts_argument_count(target, arg_count)
            and (loc := self._recorded_caller(target, module_qn)) is not None
        ]
        self._site_node = invocation
        self._resolution = (
            cs.EdgeResolution.EXACT if len(targets) == 1 else cs.EdgeResolution.OVERLOAD
        )
        for target in targets:
            self._emit_rel(
                (caller.label, cs.KEY_QUALIFIED_NAME, caller.qualified_name),
                cs.RelationshipType.CALLS,
                (target.label, cs.KEY_QUALIFIED_NAME, target.qualified_name),
                {cs.KEY_ARG_COUNT: arg_count, cs.KEY_KWARG_NAMES: []},
            )

    @_site_scoped
    def _ingest_sql_ddl_references(self, root_node: Node, module_qn: str) -> None:
        # The module runs the DDL, so it is the caller, as for a CHECK
        # constraint's `invocation`. The site is the routine's name in the
        # clause; no node spans it when the statement did not parse.
        text, row, col = self._sql_source_as_written(root_node)
        if not text:
            return
        self._site_node = None
        module_spec = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn)
        for reference in ddl_routine_references(text, row, col):
            self._resolution = cs.EdgeResolution.EXACT
            self._link_sql_routine(
                module_qn, module_spec, reference.name, reference.site
            )

    def _sql_source_as_written(self, root_node: Node) -> tuple[bytes | None, int, int]:
        # The text to scan and the point it starts at. The tree's own text can
        # be the statement-isolated re-parse's copy, which blanks every
        # statement the grammar cannot read on its own (#3180), and most DDL
        # that names a routine is such a statement. The bytes that tree was
        # parsed from hold them, whole: a blanked statement that opens or
        # closes the file lies outside the root's span.
        path = self._call_file
        source = self._sql_sources.get(path) if path is not None else None
        if source is None:
            row, col = root_node.start_point
            return root_node.text, row, col
        return source, 0, 0

    @_site_scoped
    def _ingest_java_enum_constant_ctor_calls(
        self,
        module_qn: str,
        class_nodes: list[Node],
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        # Outside its own constructors, `CLASS("c")` is the only thing that runs
        # a Java enum constructor (`new` on an enum is a compile error), and no
        # call node names it, so every parameterised enum constructor looked
        # dead. Each constant CALLS the constructors its argument count admits;
        # one candidate is the compiler's choice, several (same arity) fan out
        # as `overload`, the way `new X(...)` does. No INSTANTIATES: that edge
        # only targets Class.
        for enum_node in class_nodes:
            if enum_node.type != cs.TS_ENUM_DECLARATION:
                continue
            constants = java_utils.enum_constants(enum_node)
            if not constants:
                continue
            ctors = [
                (ctor, target)
                for ctor in java_utils.enum_constructors(enum_node)
                if (
                    target := self._java_enum_ctor_target(
                        ctor, enum_node, module_qn, queries
                    )
                )
                is not None
            ]
            if not ctors:
                continue
            caller_spec = self._java_enum_initializer(enum_node, module_qn)
            for constant in constants:
                arg_count = java_utils.argument_count(constant)
                targets = [
                    target
                    for ctor, target in ctors
                    if java_utils.accepts_argument_count(ctor, arg_count)
                ]
                self._site_node = constant
                self._resolution = (
                    cs.EdgeResolution.EXACT
                    if len(targets) == 1
                    else cs.EdgeResolution.OVERLOAD
                )
                for target_label, target_qn in targets:
                    # A bare `NONE` has no argument list for the site to
                    # count, yet it is a zero-argument invocation all the same.
                    self._emit_rel(
                        caller_spec,
                        cs.RelationshipType.CALLS,
                        (target_label, cs.KEY_QUALIFIED_NAME, target_qn),
                        {cs.KEY_ARG_COUNT: arg_count, cs.KEY_KWARG_NAMES: []},
                    )

    def _java_enum_ctor_target(
        self,
        ctor_node: Node,
        enum_node: Node,
        module_qn: str,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> tuple[str, str] | None:
        if loc := self._recorded_caller(ctor_node, module_qn):
            return loc.label, loc.qualified_name
        # The class pass's own derivation, for a run that did not re-record
        # this file's definitions.
        enum_name = self._get_node_name(enum_node)
        ctor_name = self._get_node_name(ctor_node)
        if not enum_name or not ctor_name:
            return None
        language = cs.SupportedLanguage.JAVA
        target_qn, target_label = self._class_member_qn_and_label(
            ctor_node,
            _class_qn_for_calls(enum_node, module_qn, enum_name, language, queries),
            ctor_name,
            queries[language][cs.QUERY_CONFIG],
            language,
        )
        if target_qn not in self._resolver.function_registry:
            return None
        return target_label, target_qn

    def _java_enum_initializer(
        self, enum_node: Node, module_qn: str
    ) -> tuple[str, str, str]:
        # A local enum initialises when its method first uses it, so that
        # method runs the constructors: a dead method keeps them dead. Any
        # other enum initialises at class load, which the graph attributes to
        # the module, as it does a static field initializer.
        current = enum_node.parent
        while current is not None:
            if current.type in cs.JAVA_METHOD_NODE_TYPES:
                if loc := self._recorded_caller(current, module_qn):
                    return (loc.label, cs.KEY_QUALIFIED_NAME, loc.qualified_name)
                break
            current = current.parent
        return (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn)

    def _ingest_dart_module_initializer_reads(
        self,
        root_node: Node,
        module_qn: str,
        dart_config: LanguageSpec,
        dart_prop_names: set[str],
    ) -> None:
        # Field initializers execute at construction time even in a
        # file holding nothing but classes (no module caller pass
        # runs there), so each class subtree is scanned at FILE
        # level, before the no-calls early return.
        module_spec = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn)
        for child in root_node.named_children:
            if child.type in dart_config.class_node_types:
                self._ingest_dart_class_initializer_reads(
                    child,
                    module_spec,
                    module_qn,
                    module_qn,
                    None,
                    dart_config,
                    dart_prop_names,
                )

    def _ingest_py_js_module_references(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        collection_boundaries = self._flow_scope_boundaries(
            queries[language][cs.QUERY_CONFIG]
        )
        if language == cs.SupportedLanguage.PYTHON or language in _JS_TS_LANGUAGES:
            # A Python class body (import time) or a JS/TS class-field
            # initializer (construction time) can store a dispatch table
            # as a class ATTRIBUTE (django's `data_types = {"CharField":
            # _get_varchar_...}`; a JS `opts = { retryStrategy }`), which
            # is construction-load wiring like a module-level table; the
            # scan descends through classes, decorated ones too, but still
            # stops at function scopes.
            collection_boundaries = collection_boundaries - frozenset(
                queries[language][cs.QUERY_CONFIG].class_node_types
            )
        self._ingest_collection_function_references(
            root_node,
            (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
            module_qn,
            None,
            None,
            collection_boundaries,
            language,
        )
        # A module-scope first-class assignment (registry_handler =
        # handle_event, module.exports.run = run) references its target
        # even in a file with no calls, so scan before the no-calls
        # early return.
        assignment_boundaries = self._flow_scope_boundaries(
            queries[language][cs.QUERY_CONFIG]
        )
        if language in _JS_TS_LANGUAGES:
            # A JS/TS class-field initializer (`log = noop`) runs at
            # construction, so descend into class bodies to reference the
            # function it binds; the scan still stops at method/function
            # scopes, so a local assignment inside a method stays theirs.
            assignment_boundaries = assignment_boundaries - frozenset(
                queries[language][cs.QUERY_CONFIG].class_node_types
            )
        self._ingest_assignment_function_references(
            root_node,
            (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
            module_qn,
            None,
            None,
            assignment_boundaries,
            language=language,
        )

    def _ingest_go_module_references(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        # A module-scope Go func map/slice (var funcMap = map[...]{...})
        # keeps its function entries reachable; scan before the no-calls
        # early return so a file defining only funcs and a table counts.
        self._ingest_go_composite_function_references(
            root_node,
            (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
            module_qn,
            None,
            None,
            self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
            language,
        )
        # A module-scope `var e = &Error{}` constructs too (issue #1642).
        self._ingest_go_composite_literal_instantiations(
            root_node,
            (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
            module_qn,
            self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
        )
        # A module-scope Go var bound to a bare function value
        # (var preExecHookFn = preExecHook) references it even in a file
        # with no calls, so scan before the no-calls early return.
        self._ingest_assignment_function_references(
            root_node,
            (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
            module_qn,
            None,
            None,
            self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
            language=language,
        )

    def _ingest_module_decorator_calls(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        combined_captures: dict[str, list[Node]],
        sorted_func_nodes: list[Node] | None,
    ) -> None:
        decorator_targets = list(sorted_func_nodes or [])
        if combined_captures and (
            class_nodes := combined_captures.get(cs.CAPTURE_CLASS)
        ):
            decorator_targets.extend(class_nodes)
        if decorator_targets:
            self._ingest_decorator_calls(
                decorator_targets,
                module_qn,
                root_node,
                queries[language][cs.QUERY_CONFIG],
            )

    @_site_scoped
    def _ingest_class_alias_references(
        self, module_qn: str, class_nodes: list[Node]
    ) -> None:
        # `run = _plain` in a class body uses the method when the body runs
        # (issue #2620): at import for a top-level class, so from the module,
        # the way a call written there (`prop = property(_get, _set)`) is
        # already attributed; for a class inside a function, from that
        # function, so a dead factory keeps its class's implementation dead.
        module_spec = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn)
        self._resolution = cs.EdgeResolution.EXACT
        for class_node in class_nodes:
            body = class_node.child_by_field_name(cs.FIELD_BODY)
            if body is None:
                continue
            references = scan_class_body_aliases(body).references
            if not references:
                continue
            scope = self._class_body_scope(class_node, module_qn, module_spec)
            if scope is None:
                continue
            for site, method in references:
                if (target := self._recorded_caller(method, module_qn)) is None:
                    continue
                self._site_node = site
                self._emit_rel(
                    scope,
                    cs.RelationshipType.REFERENCES,
                    (target.label, cs.KEY_QUALIFIED_NAME, target.qualified_name),
                )

    def _class_body_scope(
        self,
        class_node: Node,
        module_qn: str,
        module_spec: tuple[str, str, str],
    ) -> tuple[str, str, str] | None:
        ancestor = class_node.parent
        while ancestor is not None:
            if ancestor.type == cs.TS_PY_FUNCTION_DEFINITION:
                owner = self._recorded_caller(ancestor, module_qn)
                if owner is None:
                    return None
                return (owner.label, cs.KEY_QUALIFIED_NAME, owner.qualified_name)
            ancestor = ancestor.parent
        return module_spec

    def _js_bare_bindings(
        self, root: Node, module_qn: str, language: cs.SupportedLanguage
    ) -> js_ts_utils.JsBareBindings:
        # Reuse the .call/.apply index. Two anonymous callbacks can share a
        # caller and their helpers an @line group. The byte range, not the
        # caller's qualified name, selects the binding.
        collector = _JsFileBindingCollector(self._unwrap_ts_value)
        collected = collector.collect(root)
        self._js_file_receiver_bindings[module_qn] = collected
        file = _JsBareFile(
            root,
            module_qn,
            language,
            self._js_import_aliases(root, module_qn, language),
            self._resolver.import_processor.import_mapping.get(module_qn, {}),
            collector.declarators,
        )
        bindings: js_ts_utils.JsBareBindings = {}
        for name, entries in collected.items():
            classes = collector.classes.get(name, ())
            if name not in file.aliases and not _js_binding_varies(
                entries, classes, root, name in file.imported
            ):
                continue
            found = [
                binding
                for fn, scope in entries
                if (binding := self._js_bare_binding(file, name, fn, scope)) is not None
            ]
            found.extend(
                js_ts_utils.JsBareBinding(
                    holder.start_byte,
                    holder.end_byte,
                    qn,
                    may_be_cut_off=root.has_error,
                )
                for holder, node in classes
                if (qn := self._js_class_qn(node, module_qn, name, language))
            )
            if found:
                bindings[name] = found
        return bindings

    def _js_class_qn(
        self,
        node: Node,
        module_qn: str,
        name: str,
        language: cs.SupportedLanguage,
    ) -> str | None:
        """The class recorded for this declaration. The definitions of one
        name are told apart by their line; the first keeps the plain name."""
        registry = self._resolver.function_registry
        natural = _scoped_class_qn_for_calls(node, module_qn, name, language) or (
            f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        )
        line, col = node.start_point[0] + 1, node.start_point[1]
        variant = f"{natural}{cs.DUP_QN_MARKER}{line}"
        qn = next(
            (
                known
                for known in (f"{variant}{cs.DUP_QN_COLUMN_MARKER}{col}", variant)
                if known in registry
            ),
            natural,
        )
        return qn if registry.get(qn) == NodeType.CLASS else None

    def _js_bare_binding(
        self, file: _JsBareFile, name: str, fn: Node | None, scope: Node | None
    ) -> js_ts_utils.JsBareBinding | None:
        if scope is None or fn == scope:
            return None
        if fn is not None:
            if not (record := self._recorded_caller(fn, file.module_qn)):
                return None
            js = self._resolver.type_inference.js_type_inference
            span = js.function_binding_span(fn, scope, file.root, file.language)
            return js_ts_utils.JsBareBinding(
                *span, record.qualified_name, may_be_cut_off=file.root.has_error
            )
        target = None
        if scope == file.root:
            if name in file.imported:
                return None
            target = file.aliases.get(name)
        return js_ts_utils.JsBareBinding(
            scope.start_byte,
            scope.end_byte,
            target,
            self._js_declares_import(file, name, scope),
        )

    def _js_declares_import(self, file: _JsBareFile, name: str, scope: Node) -> bool:
        # `const { helper } = require('./helpers')` in a function binds what
        # the import table holds for `helper`: the last declaration's import,
        # so another one counts only when it takes the same from the same.
        if name not in file.imported:
            return False
        imports = self._resolver.import_processor
        site = imports.js_import_site_start(file.module_qn, name)
        declared = file.declarators.get(name, ())
        bound = next(
            (
                js_declared_value(declarator, name)
                for _, declarator in declared
                if (statement := declarator.parent) is not None
                and (statement.start_point[0] + 1, statement.start_point[1]) == site
            ),
            None,
        )
        return bound is not None and any(
            holder == scope and js_declared_value(declarator, name) == bound
            for holder, declarator in declared
        )

    def _js_import_aliases(
        self, root: Node, module_qn: str, language: cs.SupportedLanguage
    ) -> dict[str, str]:
        # A top-level `const $ = dom.$` or `const Tabs = TabsView as unknown
        # as FC` names what the file imports. Resolve it even if another
        # module exports a `$`.
        if not (
            imported := self._resolver.import_processor.import_mapping.get(module_qn)
        ):
            return {}
        aliases: dict[str, str] = {}
        for declaration in root.named_children:
            if (
                declaration.type != cs.TS_LEXICAL_DECLARATION
                or safe_decode_text(declaration.child_by_field_name(cs.FIELD_KIND))
                != cs.JS_CONST_KEYWORD
            ):
                continue
            for node in declaration.named_children:
                alias = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
                value = node.child_by_field_name(cs.FIELD_VALUE)
                if (
                    alias
                    and value is not None
                    and (
                        target := self._js_imported_value(
                            self._unwrap_ts_value(value), imported, module_qn, language
                        )
                    )
                ):
                    aliases[alias] = target
        return aliases

    def _js_imported_value(
        self,
        value: Node,
        imported: Mapping[str, str],
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> str | None:
        """The definition an imported name, or a member of an imported
        namespace, stands for."""
        if value.type == cs.TS_IDENTIFIER:
            name = safe_decode_text(value)
            if name is None or name not in imported:
                return None
            result = self._resolver._try_resolve_via_imports(
                name, module_qn, None, language
            )
            return result[1] if result else None
        if value.type != cs.TS_MEMBER_EXPRESSION:
            return None
        receiver = safe_decode_text(value.child_by_field_name(cs.FIELD_OBJECT))
        member = safe_decode_text(value.child_by_field_name(cs.FIELD_PROPERTY))
        if (
            member is None
            or receiver is None
            or receiver not in imported
            or not self._resolver.import_processor.binds_js_whole_module(
                module_qn, receiver
            )
        ):
            return None
        result = self._resolver._try_resolve_js_namespace_member(
            imported[receiver], member, language
        )
        return result[1] if result else None

    def _module_level_calls(
        self,
        all_call_nodes: list[Node],
        call_starts: list[int] | None,
        sorted_func_nodes: list[Node] | None,
        language: cs.SupportedLanguage,
        module_qn: str,
    ) -> list[Node]:
        if sorted_func_nodes and call_starts is not None:
            # JS/TS: exclude only calls owned by ATTRIBUTABLE functions, so a
            # call nested purely in anonymous scopes (`create((set) => ({
            # inc: () => set((state) => ...) }))`, zustand's store shape) is
            # processed at module scope instead of by nobody: an anon arrow
            # gets no caller pass, and a call inside a NAMED function is
            # still excluded because that function's flat filter owns it. So
            # with a PHP file's closures (`usort($xs, fn ($a) => rank($a))`).
            exclusion_nodes = (
                self._attributable_func_nodes(sorted_func_nodes, language, module_qn)
                if language in _JS_TS_LANGUAGES or language == cs.SupportedLanguage.PHP
                else sorted_func_nodes
            )
            return self._filter_top_level_calls(
                all_call_nodes, call_starts, exclusion_nodes, module_qn, language
            )
        return all_call_nodes

    def _process_calls_in_functions(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        all_call_nodes: list[Node] | None = None,
        call_starts: list[int] | None = None,
        call_name_cache: dict[int, str | None] | None = None,
        combined_captures: dict[str, list[Node]] | None = None,
    ) -> None:
        if combined_captures is not None:
            lang_config = queries[language][cs.QUERY_CONFIG]
            func_nodes = combined_captures.get(cs.CAPTURE_FUNCTION, [])
            has_classes = bool(combined_captures.get(cs.CAPTURE_CLASS))
        else:
            result = get_function_captures(root_node, language, queries)
            if not result:
                return
            lang_config, captures = result
            func_nodes = captures.get(cs.CAPTURE_FUNCTION, [])
            has_classes = bool(captures.get(cs.CAPTURE_CLASS))
        owned_func_nodes = self._attributable_func_nodes(
            func_nodes, language, module_qn
        )
        for func_node in func_nodes:
            # Anything scoped inside a class body -- a method, and a function
            # nested in a method -- is walked by _process_methods_in_class
            # with the class context set. Walking it here too emitted every
            # call edge twice, and once the class pass could type `self`
            # the second copy was a false bare-name edge (issue #1903).
            # Skip only what that pass will actually walk: it drops a class
            # it cannot name (a JS mixin's `(Base) => class extends Base`),
            # and those nested functions would otherwise lose every edge.
            if has_classes and self._class_pass_owns(func_node, lang_config, language):
                continue

            func_name = self._caller_func_name(func_node, language, module_qn)
            if func_name is None:
                continue
            try:
                self._ingest_func_node_calls(
                    func_node,
                    func_name,
                    module_qn,
                    language,
                    queries,
                    lang_config,
                    all_call_nodes,
                    call_starts,
                    owned_func_nodes,
                    call_name_cache,
                )
            except Exception as e:
                # One pathological function costs its own edges, not every
                # other function's in the file (issue #3173).
                loc = self._recorded_caller(func_node, module_qn)
                caller = (
                    loc.qualified_name
                    if loc is not None
                    else f"{module_qn}{cs.SEPARATOR_DOT}{func_name}"
                )
                self._record_caller_failure(ls.CALLER_CALLS_FAILED, caller, e)

    def _caller_func_name(
        self, func_node: Node, language: cs.SupportedLanguage, module_qn: str
    ) -> str | None:
        # The caller name a function node's body calls are attributed under;
        # None means the node gets no caller pass and is skipped.
        # A Dart mixin has no body field, so the file walk handles its
        # methods. Use the class walk's synthesized names in both passes.
        if language in (cs.SupportedLanguage.DART, cs.SupportedLanguage.CSHARP):
            return self._class_method_name(func_node, language, module_qn)
        if language in _C_FAMILY_LANGUAGES:
            return self._c_family_caller_func_name(func_node, language, module_qn)
        if language in _JS_TS_LANGUAGES and (
            bound := js_ts_utils.named_expression_binding(func_node)
        ):
            return bound
        if func_name := self._get_node_name(func_node):
            return func_name
        return self._unnamed_caller_name(func_node, language, module_qn)

    def _unnamed_caller_name(
        self, func_node: Node, language: cs.SupportedLanguage, module_qn: str
    ) -> str | None:
        # The name of a function node that has no `name` field.
        if language in _JS_TS_LANGUAGES:
            return self._js_ts_arrow_binding_name(
                func_node
            ) or self._js_recorded_func_name(func_node, module_qn)
        if language == cs.SupportedLanguage.SQL:
            # `create_function` has no `name` field either; without its name
            # the routine got no caller pass and its body's calls went to the
            # module (issue #2449).
            return sql_object_reference_name(func_node) or None
        if (
            language == cs.SupportedLanguage.LUA
            and func_node.type == cs.TS_LUA_FUNCTION_DEFINITION
        ):
            # A function expression bound to a variable or table field
            # (`local f = function()`, `M.f = function()`) has no name field;
            # the definition pass names it after its assignment target, so
            # recover the same name here or the whole body is skipped. A
            # table-constructor field value is named by its key path first
            # (issue #1631), through the SAME helper the definition pass
            # uses: a returned or passed table has no assignment target at
            # all, and without this the body's calls were dropped or
            # credited to the enclosing function (#1631 review).
            return lua_utils.function_value_name(func_node)
        if language == cs.SupportedLanguage.JULIA:
            # Julia definition nodes carry no `name` field; recover it
            # here or the body is skipped.
            return (
                julia_utils.julia_function_head_name(func_node)
                or julia_utils.julia_arrow_assigned_name(func_node)
                or None
            )
        return None

    def _js_recorded_func_name(self, func_node: Node, module_qn: str) -> str | None:
        # A nameless JS/TS function expression that a NAMED pass
        # registered (`exports.f = function`, `x: function`) has a
        # real node; its body's calls belong to that node, not the
        # module, so adopt the record's simple name (the recorded caller
        # then reuses the registered qn). A GENERATED record (anonymous
        # callback, IIFE) keeps the historical bubble-to-module attribution.
        recorded = self._recorded_caller(func_node, module_qn)
        if recorded is None or not recorded.is_named:
            return None
        return recorded.qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]

    def _c_family_caller_func_name(
        self, func_node: Node, language: cs.SupportedLanguage, module_qn: str
    ) -> str | None:
        if func_node.type == cs.TS_CPP_LAMBDA_EXPRESSION:
            if loc := self._recorded_caller(func_node, module_qn):
                return loc.qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            return None
        # A macro-invocation artifact the ingest pass declined to register
        # (no class bears its name) must not become a call target either;
        # mirror ingest's decision via the recorded locations so the two
        # passes never diverge.
        if language == cs.SupportedLanguage.CPP and self._is_unowned_macro_body(
            func_node, module_qn
        ):
            return None
        func_name = cpp_utils.extract_function_name(func_node)
        # The definition pass names a macro-split C definition from its
        # `type` field (issue #2528); without the same name here its body is
        # skipped and every call in it is lost.
        if not func_name and language == cs.SupportedLanguage.C:
            func_name = cpp_utils.c_macro_split_function_name(func_node)
        return func_name or None

    def _is_unowned_macro_body(self, func_node: Node, module_qn: str) -> bool:
        return (
            cpp_utils.is_macro_invocation_artifact(func_node)
            and self._recorded_caller(func_node, module_qn) is None
        )

    def _bound_method_caller(
        self,
        func_node: Node,
        func_name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> tuple[str, str] | None:
        if language == cs.SupportedLanguage.CPP:
            return self._cpp_out_of_class_method_caller(func_node, func_name, module_qn)
        if language == cs.SupportedLanguage.GO:
            return self._go_receiver_method_caller(func_node, func_name, module_qn)
        return None

    def _ingest_func_node_calls(
        self,
        func_node: Node,
        func_name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        lang_config: LanguageSpec,
        all_call_nodes: list[Node] | None,
        call_starts: list[int] | None,
        owned_func_nodes: list[Node],
        call_name_cache: dict[int, str | None] | None,
    ) -> None:
        # Prefer the recorded definition-pass caller identity (issue #652),
        # then out-of-line C++ methods, Go receiver methods, and namespace/nested QNs.
        caller_qn: str | None
        caller_label: str
        container_qn: str | None = None
        if loc := self._recorded_caller(func_node, module_qn):
            caller_qn, caller_label, container_qn = (
                loc.qualified_name,
                loc.label,
                loc.container_qn,
            )
        elif bound := self._bound_method_caller(
            func_node, func_name, module_qn, language
        ):
            caller_qn, container_qn = bound
            caller_label = cs.NodeLabel.METHOD
        else:
            caller_qn = (
                cpp_utils.build_qualified_name(func_node, module_qn, func_name)
                if language == cs.SupportedLanguage.CPP
                else self._build_nested_qualified_name(
                    func_node, module_qn, func_name, lang_config
                )
            )
            caller_label = cs.NodeLabel.FUNCTION
        if not caller_qn:
            return
        filtered = self._filtered_calls_for(
            func_node, language, all_call_nodes, call_starts, owned_func_nodes
        )
        self._ingest_function_calls(
            func_node,
            caller_qn,
            caller_label,
            module_qn,
            language,
            queries,
            container_qn,
            call_nodes=filtered,
            call_name_cache=call_name_cache,
        )

    def _go_receiver_method_caller(
        self, func_node: Node, method_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        # Resolve a Go receiver method to its (method_qn, container_qn),
        # mirroring the definition pass's receiver-type binding. The receiver
        # type resolves to its node qn (same or sibling file in the package),
        # and the registry check ensures the method node exists before
        # overriding the default attribution.
        if not go_utils.is_receiver_method(func_node):
            return None
        receiver_type = go_utils.extract_receiver_type_name(func_node)
        if not receiver_type:
            return None
        # The receiver struct is by Go definition in the METHOD'S OWN
        # package; same-package siblings outrank the global class-name
        # resolver, whose leaf lookup collides across packages on common
        # names like `Server` and dangles every edge (issue #930).
        package_hit = self._go_package_receiver_qn(
            receiver_type, method_name, module_qn
        )
        if package_hit is not None:
            return package_hit
        container_qn = self._resolver._resolve_class_name(receiver_type, module_qn) or (
            f"{module_qn}{cs.SEPARATOR_DOT}{receiver_type}"
        )
        caller_qn = f"{container_qn}{cs.SEPARATOR_DOT}{method_name}"
        if caller_qn in self._resolver.function_registry:
            return caller_qn, container_qn
        return None

    def _go_package_receiver_qn(
        self, receiver_type: str, method_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        # A unique registered `<package sibling>.<ReceiverType>.<method>` is
        # the definition pass's own binding; ambiguity falls back. Go package
        # membership is (directory, `package` clause), and a `_test.go`
        # sibling is additionally compiled only under `go test`, so it only
        # counts for test requesters.
        requester = self.module_qn_to_file_path.get(module_qn)
        requester_is_test = requester is not None and requester.stem.endswith(
            cs.GO_TEST_FILE_SUFFIX
        )
        requester_package = self._go_package_names.get(module_qn)
        hits: list[tuple[str, str]] = []
        for sibling_qn in self._package_modules(module_qn):
            sibling_path = self.module_qn_to_file_path[sibling_qn]
            if not requester_is_test and sibling_path.stem.endswith(
                cs.GO_TEST_FILE_SUFFIX
            ):
                continue
            if (
                requester_package is not None
                and self._go_package_names.get(sibling_qn) != requester_package
            ):
                continue
            container_qn = f"{sibling_qn}{cs.SEPARATOR_DOT}{receiver_type}"
            caller_qn = f"{container_qn}{cs.SEPARATOR_DOT}{method_name}"
            if caller_qn in self._resolver.function_registry:
                hits.append((caller_qn, container_qn))
        return hits[0] if len(hits) == 1 else None

    def _package_modules(self, module_qn: str) -> list[str]:
        # Lazily indexed from module_qn_to_file_path by the file's PARENT
        # DIRECTORY (extension disambiguation makes qn-prefix grouping split
        # `pkg.service.go` from its package); rebuilt when the map grew
        # (incremental runs register modules as they parse).
        requester = self.module_qn_to_file_path.get(module_qn)
        if requester is None:
            return []
        size = len(self.module_qn_to_file_path)
        if self._package_index_size != size:
            index: dict[Path, list[str]] = {}
            for qn, path in self.module_qn_to_file_path.items():
                index.setdefault(path.parent, []).append(qn)
            self._package_index = index
            self._package_index_size = size
        return self._package_index.get(requester.parent, [])

    def _recorded_caller(
        self, func_node: Node, module_qn: str
    ) -> FunctionLocation | None:
        # The registry membership check guards incremental runs, where an
        # unchanged file's locations were not re-recorded this run.
        loc = self.function_locations.get(function_span_key(module_qn, func_node))
        if loc is None or loc.qualified_name not in self._resolver.function_registry:
            return None
        return loc

    def _cpp_out_of_class_method_caller(
        self, func_node: Node, method_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        # Resolve an out-of-line C++ method definition to its (method_qn,
        # class_qn), mirroring the definition pass's class binding. The leaf
        # class name resolves the class across files (header-declared classes);
        # `endswith(normalized)` guards against a leaf collision binding to the
        # wrong class, and the registry check ensures the method node exists
        # before overriding the default attribution.
        if not cpp_utils.is_out_of_class_method_definition(func_node):
            return None
        # The definition pass already bound this exact definition (keyed by
        # module + start line); reuse its decision so the caller qn matches
        # the registered Method node by construction.
        recorded = self.cpp_out_of_class_methods.get(
            (module_qn, func_node.start_point[0] + 1)
        )
        if recorded is not None:
            method_qn, class_qn = recorded
            if method_qn in self._resolver.function_registry:
                return method_qn, class_qn
        class_name = cpp_utils.extract_class_name_from_out_of_class_method(func_node)
        if not class_name:
            return None
        normalized = class_name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        leaf = normalized.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        class_qn = self._resolver._resolve_class_name(leaf, module_qn)
        if not class_qn or not class_qn.endswith(normalized):
            return None
        caller_qn = f"{class_qn}{cs.SEPARATOR_DOT}{method_name}"
        if caller_qn in self._resolver.function_registry:
            return caller_qn, class_qn
        return None

    def _get_rust_impl_class_name(self, class_node: Node) -> str | None:
        # Use the same bare-type extraction as the definition pass
        # (rs_utils.extract_impl_target), which strips generic arguments
        # (`Chars<'a>` -> `Chars`). _get_node_name returns the full generic
        # text, so a call inside a generic impl block was attributed to a caller
        # qn bearing the generics (crate.lib.Chars<'a>.go) matching no
        # registered node, silently dropping the CALLS edge.
        return rs_utils.extract_impl_target(class_node)

    def _get_class_name_for_node(
        self, class_node: Node, language: cs.SupportedLanguage
    ) -> str | None:
        if language == cs.SupportedLanguage.RUST and class_node.type == cs.TS_IMPL_ITEM:
            return self._get_rust_impl_class_name(class_node)
        if language == cs.SupportedLanguage.PHP and (
            anonymous_name := php_utils.anonymous_class_name(class_node)
        ):
            # Named as the definition pass names it, so its methods get a
            # class pass and the module pass leaves them alone (issue #2538).
            return anonymous_name
        if language == cs.SupportedLanguage.CPP and (
            name_node := class_node.child_by_field_name(cs.FIELD_NAME)
        ):
            # A specialization is spelled as the definition pass spells it,
            # so a caller qn built from it names the same class (issue #2434).
            return cpp_utils.type_name_text(name_node)
        return self._get_node_name(class_node)

    def _class_method_name(
        self, method_node: Node, language: cs.SupportedLanguage, module_qn: str
    ) -> str | None:
        if language in _C_FAMILY_LANGUAGES:
            if method_node.type == cs.TS_CPP_LAMBDA_EXPRESSION:
                return self._c_family_caller_func_name(method_node, language, module_qn)
            method_name = cpp_utils.extract_function_name(method_node)
        elif language == cs.SupportedLanguage.CSHARP:
            # Operators and indexers have no name field. Use the same
            # synthesized member name as the definition pass.
            method_name = csharp_utils.synthesize_method_name(method_node)
        elif language == cs.SupportedLanguage.DART:
            # A factory_constructor_signature has no `name` field at all, so
            # the field lookup skipped every factory and its body was never
            # scanned (issue #2482); the definition pass names it this way.
            method_name = dart_utils.dart_get_name(method_node)
        elif language in _JS_TS_LANGUAGES:
            method_name = js_ts_utils.named_expression_binding(
                method_node
            ) or self._get_node_name(method_node)
        else:
            method_name = self._get_node_name(method_node)
        if method_name or language not in _JS_TS_LANGUAGES:
            return method_name
        if method_name := self._js_ts_arrow_binding_name(method_node):
            return method_name
        # A nameless function expression the definition pass registered
        # under a name (`x: function () {}` in a method's object literal,
        # `this.h = function () {}` in a constructor) has a real node:
        # adopt the record's simple name, as the module pass does. Since
        # #1903 handed every class-scoped function to this pass, skipping it
        # here would leave that node with no outgoing edge.
        recorded = self._recorded_caller(method_node, module_qn)
        if recorded is not None and recorded.is_named:
            return recorded.qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        return None

    def _process_methods_in_class(
        self,
        body_node: Node,
        class_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        all_call_nodes: list[Node] | None = None,
        call_starts: list[int] | None = None,
        call_name_cache: dict[int, str | None] | None = None,
        sorted_func_nodes: list[Node] | None = None,
        func_node_starts: list[int] | None = None,
    ) -> None:
        method_nodes = _body_function_nodes(
            body_node,
            queries[language][cs.QUERY_FUNCTIONS],
            sorted_func_nodes,
            func_node_starts,
        )
        if method_nodes is None:
            return
        lang_config = queries[language][cs.QUERY_CONFIG]
        # Only functions that get their own caller node exclude their calls from
        # the enclosing scope; anonymous arrows (skipped below) must not, so
        # their calls bubble up instead of dropping.
        owned_func_nodes = self._attributable_func_nodes(
            method_nodes, language, module_qn
        )
        for method_node in method_nodes:
            # The body byte-range slice also captures functions of a NESTED
            # class (Outer body contains Inner.run); those belong to the
            # nested class and are processed when it is iterated, so skip any
            # whose nearest enclosing class is not this one (else run also
            # emits as the phantom Outer.run).
            if not self._method_in_class_body(method_node, body_node, lang_config):
                continue
            method_name = self._class_method_name(method_node, language, module_qn)
            if not method_name and language == cs.SupportedLanguage.JULIA:
                # Same name recovery as the module pass, else the inner
                # constructor's body is skipped (issue #1882 review).
                method_name = self._julia_caller_name(method_node, module_qn)
            if not method_name:
                continue
            # method_nodes includes functions nested inside methods. Build the
            # qn through the enclosing-function chain (Class.method.nested, not
            # the method-dropping Class.nested) and label a nested function
            # FUNCTION, so the CALLS edge joins the real node.
            class_context = class_qn
            if loc := self._recorded_caller(method_node, module_qn):
                # Reuse the definition pass's recorded qn/label; the class
                # walk's structural derivation diverges from it on
                # preprocessor-distorted C++ class bodies and on TS
                # declaration merging (issue #652).
                caller_qn, caller_label = loc.qualified_name, loc.label
                class_context = loc.container_qn or class_qn
            else:
                caller_qn, caller_label = self._class_member_qn_and_label(
                    method_node, class_qn, method_name, lang_config, language
                )
            filtered = (
                self._calls_owned_by(
                    method_node, owned_func_nodes, all_call_nodes, call_starts, language
                )
                if all_call_nodes is not None and call_starts is not None
                else None
            )
            try:
                self._ingest_function_calls(
                    method_node,
                    caller_qn,
                    caller_label,
                    module_qn,
                    language,
                    queries,
                    class_context,
                    call_nodes=filtered,
                    call_name_cache=call_name_cache,
                )
            except Exception as e:
                # Contained to this method, as for a free function (#3173).
                self._record_caller_failure(ls.CALLER_CALLS_FAILED, caller_qn, e)

    def _class_member_qn_and_label(
        self,
        func_node: Node,
        class_qn: str,
        func_name: str,
        lang_config: LanguageSpec,
        language: str,
    ) -> tuple[str, str]:
        # Build a class-body function's qn through the chain of enclosing
        # functions up to the class: a direct method is Class.method (METHOD);
        # a function nested in a method is Class.method.nested (FUNCTION).
        path_parts: list[str] = []
        current = func_node.parent
        while current and current.type not in lang_config.class_node_types:
            if (
                current.type in lang_config.function_node_types
                and (name_node := current.child_by_field_name(cs.FIELD_NAME))
                and name_node.text is not None
            ):
                path_parts.append(name_node.text.decode(cs.ENCODING_UTF8))
            current = current.parent
        path_parts.reverse()
        if path_parts:
            joined = cs.SEPARATOR_DOT.join([*path_parts, func_name])
            return f"{class_qn}{cs.SEPARATOR_DOT}{joined}", cs.NodeLabel.FUNCTION
        member = self._java_method_member(func_node, func_name, language)
        return f"{class_qn}{cs.SEPARATOR_DOT}{member}", cs.NodeLabel.METHOD

    def _java_method_member(
        self, func_node: Node, func_name: str, language: str
    ) -> str:
        # A Java Method node is registered with its parameter signature
        # (definition pass: class_qn.name(params)), so the caller endpoint of a
        # CALLS edge must carry the same signature to join that node. Mirrors
        # class_ingest.mixin's method-qn build exactly.
        if language != cs.SupportedLanguage.JAVA:
            return func_name
        info = java_utils.extract_method_info(func_node)
        name = info.get(cs.KEY_NAME) or func_name
        parameters = info.get(cs.KEY_PARAMETERS, [])
        param_sig = f"({','.join(parameters)})" if parameters else cs.EMPTY_PARENS
        return f"{name}{param_sig}"

    @staticmethod
    def _js_this_is_class_instance(call_node: Node) -> bool:
        # True when `this` at this JS/TS call site lexically refers to the
        # enclosing class instance: walk up treating an arrow_function as
        # transparent (it inherits `this`), stopping at the first scope that
        # BINDS `this` -- a method_definition or the class itself (a class-field
        # arrow) means the instance (True); a plain function / generator /
        # function expression rebinds `this` per call, so `this` is NOT the
        # instance (False). Prevents a false self-dispatch edge for `this.M()`
        # inside a plain nested `function(){}` (adversarial review of issue #971).
        current = call_node.parent
        while current is not None:
            node_type = current.type
            if (
                node_type == cs.TS_METHOD_DEFINITION
                or node_type in cs.JS_TS_CLASS_NODES
            ):
                return True
            if node_type in _JS_THIS_REBINDING_FUNC_TYPES:
                return False
            current = current.parent
        return False

    @staticmethod
    def _method_in_class_body(
        method_node: Node, class_body: Node, lang_config: LanguageSpec
    ) -> bool:
        # True when method_node's nearest enclosing class is the one whose
        # body is class_body: walk up, and the first class ancestor's body
        # must be this body (compared by byte span). A method with no enclosing
        # class (out-of-class C++ definition captured elsewhere) returns True
        # so existing handling is unaffected.
        current = method_node.parent
        while current is not None:
            if current.type in lang_config.class_node_types:
                body = current.child_by_field_name(cs.FIELD_BODY)
                return body is not None and (
                    body.start_byte == class_body.start_byte
                    and body.end_byte == class_body.end_byte
                )
            current = current.parent
        return True

    def _calls_owned_by(
        self,
        func_node: Node,
        sibling_func_nodes: list[Node],
        all_call_nodes: list[Node],
        call_starts: list[int],
        language: cs.SupportedLanguage,
    ) -> list[Node]:
        # Python evaluates defaults in the surrounding scope, whereas JS
        # evaluates them as part of the call. Keep each site with its owner.
        container = func_node
        if language == cs.SupportedLanguage.PYTHON:
            container = func_node.child_by_field_name(cs.FIELD_BODY) or func_node
        own = self._filter_calls_in_node(all_call_nodes, call_starts, container)
        if not own:
            return own
        # The siblings come sorted by (start, end) (`sorted_captures`), so the
        # ones starting inside func_node are one slice. Scanning them all for
        # every function made a class of N methods cost O(N^2) (issue #2453).
        start, end = func_node.start_byte, func_node.end_byte
        lo = bisect_left(sibling_func_nodes, start, key=_start_byte)
        hi = bisect_right(sibling_func_nodes, end, lo=lo, key=_start_byte)
        descendant_bodies = [
            span
            for n in sibling_func_nodes[lo:hi]
            if n is not func_node
            and n.end_byte <= end
            and (span := self._func_body_span(n, language)) is not None
        ]
        if not descendant_bodies:
            return own
        # Both lists are in source order. Sweep the bodies once rather
        # than testing every call against every sibling in a large module.
        descendant_bodies.sort()
        nested_end = -1
        index = 0
        kept: list[Node] = []
        for call in own:
            while (
                index < len(descendant_bodies)
                and descendant_bodies[index][0] <= call.start_byte
            ):
                nested_end = max(nested_end, descendant_bodies[index][1])
                index += 1
            if call.end_byte > nested_end:
                kept.append(call)
        return kept

    @staticmethod
    def _func_body_span(
        func_node: Node, language: cs.SupportedLanguage
    ) -> tuple[int, int] | None:
        body = func_node.child_by_field_name(cs.FIELD_BODY)
        if body is not None:
            if language in _JS_TS_LANGUAGES and (
                parameters := func_node.child_by_field_name(cs.FIELD_PARAMETERS)
            ):
                return parameters.start_byte, body.end_byte
            return body.start_byte, body.end_byte
        return CallProcessor._julia_body_span(func_node)

    @staticmethod
    def _julia_body_span(func_node: Node) -> tuple[int, int] | None:
        # No body field: the body is the span between the signature and the
        # trailing `end` (an arrow's body is its last named child).
        if func_node.type == cs.TS_JULIA_FUNCTION_DEFINITION:
            named = func_node.named_children
            if named and named[0].type == cs.TS_JULIA_SIGNATURE:
                end_token = next(
                    (c for c in func_node.children if c.type == "end"),
                    None,
                )
                if end_token is not None:
                    return named[0].end_byte, end_token.start_byte
        if func_node.type == cs.TS_JULIA_ARROW_FUNCTION_EXPRESSION:
            # An arrow has two named children (parameter, body); the body is last.
            named = func_node.named_children
            if len(named) >= 2:
                body = named[-1]
                return body.start_byte, body.end_byte
        if (
            func_node.type == cs.TS_JULIA_ASSIGNMENT
            and func_node.named_children
            and julia_utils.julia_function_head_name(func_node) is not None
        ):
            # A concise method `f(x) = ...` (also `f(x)::Int`,
            # `f(x) where T`): the right side is the body.
            body = func_node.named_children[-1]
            return body.start_byte, body.end_byte
        return None

    def _process_calls_in_classes(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        all_call_nodes: list[Node] | None = None,
        call_starts: list[int] | None = None,
        call_name_cache: dict[int, str | None] | None = None,
        combined_captures: dict[str, list] | None = None,
        sorted_func_nodes: list[Node] | None = None,
        func_node_starts: list[int] | None = None,
    ) -> set[int]:
        # Returns the start bytes of the field-initializer calls attributed
        # to a constructor/class below, so the module pass does not also
        # attribute them to the file's Module (issue #3339).
        attributed: set[int] = set()
        if combined_captures is not None:
            class_nodes = combined_captures.get(cs.CAPTURE_CLASS, [])
        else:
            query = queries[language][cs.QUERY_CLASSES]
            if not query:
                return attributed
            cursor = QueryCursor(query)
            captures = sorted_captures(cursor, root_node)
            class_nodes = captures.get(cs.CAPTURE_CLASS, [])

        for class_node in class_nodes:
            class_name = self._get_class_name_for_node(class_node, language)
            if not class_name and language in _JS_TS_LANGUAGES:
                # An anonymous class expression (`static Proxy = class {...}`)
                # has no `name`; recover its field/declarator binding name so
                # its methods get a caller pass (issue #970). Matches the qn the
                # definition pass builds via _js_get_name.
                class_name = js_ts_utils.class_binding_name(class_node)
            if not class_name:
                continue
            class_qn = _class_qn_for_calls(
                class_node, module_qn, class_name, language, queries
            )
            if body_node := class_node.child_by_field_name(cs.FIELD_BODY):
                self._process_methods_in_class(
                    body_node,
                    class_qn,
                    module_qn,
                    language,
                    queries,
                    all_call_nodes,
                    call_starts,
                    call_name_cache=call_name_cache,
                    sorted_func_nodes=sorted_func_nodes,
                    func_node_starts=func_node_starts,
                )
                attributed.update(
                    self._process_field_initializers_in_class(
                        body_node,
                        class_node,
                        class_name,
                        class_qn,
                        module_qn,
                        language,
                        queries,
                        all_call_nodes,
                        call_starts,
                        call_name_cache=call_name_cache,
                    )
                )
        return attributed

    def _process_single_field_initializer(
        self,
        field_node: Node,
        fctx: _FieldInitCtx,
        all_call_nodes: list[Node],
        call_starts: list[int],
    ) -> set[int]:
        field_attributed: set[int] = set()
        for value_node in self._field_initializer_values(field_node, fctx.language):
            calls = self._initializer_calls(
                value_node, all_call_nodes, call_starts, fctx.lang_config
            )
            if not calls:
                continue
            field_attributed.update(call.start_byte for call in calls)
            try:
                self._ingest_function_calls(
                    field_node,
                    fctx.caller_qn,
                    fctx.caller_label,
                    fctx.module_qn,
                    fctx.language,
                    fctx.queries,
                    fctx.class_context,
                    call_nodes=calls,
                    call_name_cache=fctx.call_name_cache,
                )
            except Exception as e:
                # Contained to this field, as for a single method (#3173).
                self._record_caller_failure(ls.CALLER_CALLS_FAILED, fctx.caller_qn, e)
        return field_attributed

    def _process_field_initializers_in_class(
        self,
        body_node: Node,
        class_node: Node,
        class_name: str,
        class_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        all_call_nodes: list[Node] | None = None,
        call_starts: list[int] | None = None,
        call_name_cache: dict[int, str | None] | None = None,
    ) -> set[int]:
        # An instance field initializer runs when an object is constructed,
        # so its calls/instantiations belong to the constructor (or the
        # class node when there is no single constructor to own them), not
        # to the file's Module (issue #3339). A static initializer runs at
        # definition time and stays module-attributed, so it is skipped
        # here and left for the module pass. Only the initializer VALUE is
        # walked: a decorator or computed key on the field runs at
        # definition time too, and calls inside a nested function (an
        # arrow-valued field) belong to that function, which already gets
        # its own caller pass. Returns the attributed calls' start bytes.
        if language not in _FIELD_INITIALIZER_LANGUAGES:
            return set()
        lang_config = queries[language][cs.QUERY_CONFIG]
        target = self._field_initializer_target(
            body_node,
            class_node,
            class_name,
            class_qn,
            module_qn,
            language,
            lang_config,
        )
        caller_qn, caller_label, class_context = target
        fctx = _FieldInitCtx(
            caller_qn=caller_qn,
            caller_label=caller_label,
            module_qn=module_qn,
            language=language,
            queries=queries,
            class_context=class_context,
            lang_config=lang_config,
            call_name_cache=call_name_cache,
        )
        attributed: set[int] = set()
        ingested_fields: set[int] = set()
        if all_call_nodes is not None and call_starts is not None:
            for field_node in body_node.children:
                if not self._is_instance_field_node(field_node, language):
                    continue
                if field_hits := self._process_single_field_initializer(
                    field_node, fctx, all_call_nodes, call_starts
                ):
                    attributed.update(field_hits)
                    ingested_fields.add(field_node.start_byte)
        if language in _JS_TS_LANGUAGES:
            self._ingest_js_ts_field_accessor_refs(
                body_node,
                (caller_label, cs.KEY_QUALIFIED_NAME, caller_qn),
                module_qn,
                class_context,
                lang_config,
                ingested_fields,
            )
        return attributed

    def _ingest_js_ts_field_accessor_refs(
        self,
        body_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        class_context: str,
        lang_config: LanguageSpec,
        ingested_fields: set[int],
    ) -> None:
        # Emit per-site REFERENCES edges for JS/TS getter/setter accesses inside
        # class field initializers (instance or static) that did not already run
        # through `_ingest_function_calls` (#3888).
        registry = self._resolver.function_registry
        if not (registry.property_names() or registry.setter_names()):
            return
        module_spec = (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn)
        for field_node in body_node.children:
            if (
                field_node.type not in _JS_TS_FIELD_NODE_TYPES
                or field_node.start_byte in ingested_fields
            ):
                continue
            is_instance = not any(
                child.type == cs.TS_STATIC for child in field_node.children
            )
            spec = caller_spec if is_instance else module_spec
            value_node = field_node.child_by_field_name(cs.FIELD_VALUE)
            if value_node is not None:
                self._ingest_js_ts_getter_reads(
                    value_node,
                    spec,
                    module_qn,
                    None,
                    class_context,
                    lang_config,
                    include_root=True,
                )

    def _field_initializer_target(
        self,
        body_node: Node,
        class_node: Node,
        class_name: str,
        class_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
    ) -> tuple[str, str, str]:
        # (caller qn, caller label, class-context qn). The class-context
        # qn is the scope bare calls resolve in: for C# it is the
        # registered class qn, not the structural one, because the
        # structural build drops the namespace and bare-call scoping
        # against it finds no registered member (a bare `Helper()` in a
        # no-constructor class would otherwise be swallowed: filtered
        # out of the module pass but unresolvable in the class pass).
        # One explicit constructor owns the initializers. Overloads
        # attribute to their single non-delegating sink only: a
        # `this(...)`-chained constructor performs none of the field
        # initializations (JLS 12.5 steps 2-4; C# ECMA-334 17.10.2),
        # so the initializers run exactly once, in the sink, however
        # long the chain — counting non-delegators needs no target
        # resolution. Overloads with no single sink (no non-delegator,
        # or several independent ones, or a delegation cycle, which is
        # a compile error) fall back to the class node rather than
        # guessing one of them, and fanning one source site out over
        # every overload would duplicate it. The class qn is the
        # definition pass's registered one: the structural build drops
        # a C# namespace, which would dangle the edge off a phantom node.
        class_target = (
            self._registered_class_qn(class_node, class_name, class_qn, module_qn)
            if language == cs.SupportedLanguage.CSHARP
            else class_qn
        )
        ctor_nodes = self._class_constructor_nodes(body_node, language)
        if len(ctor_nodes) == 1:
            ctor_node = ctor_nodes[0]
        elif ctor_nodes:
            sinks = [
                node
                for node in ctor_nodes
                if not self._constructor_delegates(node, language)
            ]
            if len(sinks) != 1:
                return class_target, cs.NodeLabel.CLASS, class_target
            ctor_node = sinks[0]
        else:
            return class_target, cs.NodeLabel.CLASS, class_target
        if loc := self._recorded_caller(ctor_node, module_qn):
            return loc.qualified_name, loc.label, class_target
        if language == cs.SupportedLanguage.CSHARP:
            # A C# constructor's registered qn carries its parameter
            # signature; rebuilding it here risks a phantom caller, so an
            # unrecorded constructor falls back to the class node.
            return class_target, cs.NodeLabel.CLASS, class_target
        ctor_name = (
            cs.KEYWORD_CONSTRUCTOR
            if language in _JS_TS_LANGUAGES
            else self._get_node_name(ctor_node)
        )
        if not ctor_name:
            return class_target, cs.NodeLabel.CLASS, class_target
        member_qn, member_label = self._class_member_qn_and_label(
            ctor_node, class_qn, ctor_name, lang_config, language
        )
        return member_qn, member_label, class_target

    def _registered_class_qn(
        self, class_node: Node, class_name: str, class_qn: str, module_qn: str
    ) -> str:
        # A C# class's registered qn inserts its namespace (and any
        # enclosing types) between the module and the class name, which
        # the structural build omits. Rebuild from the declaration's
        # namespace-qualified name and accept it only when the
        # definition pass registered exactly that qn as a Class, so a
        # misread can never invent a caller. When the directory already
        # spells the namespace the registered qn drops it (issue #1629),
        # so the candidate misses; the folded form below is then tried
        # before the structural qn, which is only correct for a
        # non-generic class: for a generic twin it names the
        # non-generic twin instead (Greptile P1 on #3526).
        # The own name carries its CLR arity spelling when the file
        # declares the name at another arity too (issue #2579): a plain
        # candidate would match the non-generic twin and misattribute a
        # generic twin's initializers to it, or dangle when there is no
        # non-generic twin at all. Every enclosing type segment carries
        # its own arity spelling too, for the same reason: qualifying
        # the leaf alone resolves a nested type inside a generic twin
        # to its non-generic namesake.
        qualified = csharp_utils.arity_qualified_path(class_node)
        if qualified is None:
            return class_qn
        candidate = f"{module_qn}{cs.SEPARATOR_DOT}{qualified}"
        if self._resolver.function_registry.get(candidate) == cs.NodeLabel.CLASS:
            return candidate
        if (namespace := csharp_utils.declared_namespace(class_node)) is not None:
            prefix = f"{namespace}{cs.SEPARATOR_DOT}"
            if qualified.startswith(prefix):
                # The definition pass folds the namespace run out of the
                # registered qn exactly when the module's directory
                # already spells it (`_csharp_fold_scopes`); retry the
                # same arity-qualified path without that run.
                directory = module_directory_qn(
                    module_qn, self.module_qn_to_file_path.get(module_qn)
                )
                if directory.endswith(f"{cs.SEPARATOR_DOT}{namespace}"):
                    folded = f"{module_qn}{cs.SEPARATOR_DOT}{qualified[len(prefix) :]}"
                    if (
                        self._resolver.function_registry.get(folded)
                        == cs.NodeLabel.CLASS
                    ):
                        return folded
        return class_qn

    @staticmethod
    def _class_constructor_nodes(
        body_node: Node, language: cs.SupportedLanguage
    ) -> list[Node]:
        # Only direct members count: a nested class's constructors belong
        # to that class and are collected when it is iterated. A TS
        # overload signature (`method_signature`) is not an implementation
        # and never owns the initializer.
        if language in _JS_TS_LANGUAGES:
            return [
                child
                for child in body_node.children
                if child.type == cs.TS_METHOD_DEFINITION
                and safe_decode_text(child.child_by_field_name(cs.FIELD_NAME))
                == cs.KEYWORD_CONSTRUCTOR
            ]
        if language == cs.SupportedLanguage.JAVA:
            return [
                child
                for child in body_node.children
                if child.type == cs.TS_CONSTRUCTOR_DECLARATION
            ]
        if language == cs.SupportedLanguage.CSHARP:
            # A static constructor runs once at type load, not per
            # instance, so it never owns instance field initializers:
            # exclude it, or a static-only class would attribute to it
            # and a class with both would fall back to the class node
            # instead of the instance constructor (Greptile/CodeRabbit
            # review). The `static` modifier is a direct `modifier`
            # child, as for fields in `_is_instance_field_node`.
            return [
                child
                for child in body_node.children
                if child.type == cs.TS_CSHARP_CONSTRUCTOR_DECLARATION
                and not any(
                    grandchild.type == cs.TS_CSHARP_MODIFIER
                    and safe_decode_text(grandchild) == cs.TS_STATIC
                    for grandchild in child.children
                )
            ]
        return []

    @staticmethod
    def _constructor_delegates(ctor_node: Node, language: cs.SupportedLanguage) -> bool:
        # True when this constructor hands construction to a sibling via
        # `this(...)`: Java's explicit constructor invocation as the first
        # statement, or C#'s `: this(...)` initializer. A `super(...)` /
        # `: base(...)` call constructs the base, not a sibling, so the
        # constructor still runs its own field initializers.
        if language == cs.SupportedLanguage.JAVA:
            body = ctor_node.child_by_field_name(cs.FIELD_BODY)
            if body is None or not body.named_children:
                return False
            # Comments are named children in tree-sitter-java, so a
            # leading comment must not hide the invocation behind it.
            statements = [
                child
                for child in body.named_children
                if child.type not in (cs.TS_LINE_COMMENT, cs.TS_BLOCK_COMMENT)
            ]
            if not statements:
                return False
            first = statements[0]
            if first.type != cs.TS_EXPLICIT_CONSTRUCTOR_INVOCATION:
                return False
            return any(
                safe_decode_text(child) == cs.TS_THIS for child in first.children
            )
        if language == cs.SupportedLanguage.CSHARP:
            for child in ctor_node.children:
                if child.type != "constructor_initializer":
                    continue
                return any(
                    grandchild.type == cs.TS_CSHARP_THIS
                    for grandchild in child.children
                )
            return False
        return False

    def _is_instance_field_node(
        self, node: Node, language: cs.SupportedLanguage
    ) -> bool:
        if language in _JS_TS_LANGUAGES:
            if node.type not in _JS_TS_FIELD_NODE_TYPES:
                return False
            # `static` is a direct keyword child of the field node.
            return not any(child.type == cs.TS_STATIC for child in node.children)
        if language == cs.SupportedLanguage.JAVA:
            if node.type != cs.TS_FIELD_DECLARATION:
                return False
            for child in node.children:
                if child.type == cs.TS_MODIFIERS:
                    return not any(
                        safe_decode_text(grandchild) == cs.TS_STATIC
                        for grandchild in child.children
                    )
            return True
        if language == cs.SupportedLanguage.CSHARP:
            if node.type != cs.TS_CSHARP_FIELD_DECLARATION:
                return False
            return not any(
                child.type == cs.TS_CSHARP_MODIFIER
                and safe_decode_text(child) == cs.TS_STATIC
                for child in node.children
            )
        return False

    @staticmethod
    def _field_initializer_values(
        field_node: Node, language: cs.SupportedLanguage
    ) -> list[Node]:
        if language in _JS_TS_LANGUAGES:
            value = field_node.child_by_field_name(cs.FIELD_VALUE)
            return [value] if value is not None else []
        if language == cs.SupportedLanguage.JAVA:
            values: list[Node] = []
            for declarator in field_node.children_by_field_name(cs.FIELD_DECLARATOR):
                value = declarator.child_by_field_name(cs.FIELD_VALUE)
                if value is not None:
                    values.append(value)
            return values
        # C#: a variable_declarator carries no `value` field; its value is
        # the named child after the `=` token.
        values = []
        for child in field_node.children:
            if child.type != cs.TS_CSHARP_VARIABLE_DECLARATION:
                continue
            for declarator in child.children:
                if declarator.type != cs.TS_CSHARP_VARIABLE_DECLARATOR:
                    continue
                seen_equals = False
                for part in declarator.children:
                    if part.type == cs.CHAR_EQUALS:
                        seen_equals = True
                    elif seen_equals and part.is_named:
                        values.append(part)
                        break
        return values

    def _initializer_calls(
        self,
        value_node: Node,
        all_call_nodes: list[Node],
        call_starts: list[int],
        lang_config: LanguageSpec,
    ) -> list[Node]:
        calls = self._filter_calls_in_node(all_call_nodes, call_starts, value_node)
        if not calls:
            return calls
        # Calls owned by a function or class nested inside the value (an
        # arrow-valued field, an anonymous class's method) run when that
        # nested callable runs, not at construction; they already get
        # their own caller pass. A call that CONTAINS the nested node (an
        # immediately-invoked arrow) still runs at construction time.
        nested_spans: list[tuple[int, int]] = []
        stack = [value_node]
        while stack:
            node = stack.pop()
            if (
                node.type in lang_config.function_node_types
                or node.type in lang_config.class_node_types
                or node.type in _INITIALIZER_DEFERRED_NODE_TYPES
            ):
                nested_spans.append((node.start_byte, node.end_byte))
            stack.extend(node.children)
        if not nested_spans:
            return calls
        return [
            call
            for call in calls
            if not any(
                start <= call.start_byte
                and call.end_byte <= end
                and (call.start_byte > start or call.end_byte < end)
                for start, end in nested_spans
            )
        ]

    def _span_bindings(
        self,
        caller_node: Node,
        module_qn: str,
        class_context: str | None,
        language: cs.SupportedLanguage,
        local_var_types: dict[str, str] | None,
    ) -> list[SpanBinding]:
        if local_var_types is None:
            return []
        type_inference = self._resolver.type_inference
        if language == cs.SupportedLanguage.DART:
            return dart_loop_bindings(
                caller_node, module_qn, local_var_types, self._resolver
            ) + dart_factory_bindings(
                caller_node, module_qn, class_context, self._resolver
            )
        if language == cs.SupportedLanguage.RUST:
            return type_inference.collect_rust_span_bindings(
                caller_node, module_qn, class_context
            )
        if language == cs.SupportedLanguage.GO:
            # A `for k, v := range xs` variable is the loop's own, so it holds
            # the element type inside the loop and nowhere else (issue #2483),
            # and a local declared again in an inner block is another
            # variable (issue #3332).
            return type_inference.collect_go_span_bindings(
                caller_node, module_qn, local_var_types
            )
        # A `const op` in each `switch` case, `s` in each arm of an
        # `if`/`else`: one name, a variable per block (issue #3332).
        if language in _JS_TS_LANGUAGES:
            return type_inference.js_type_inference.collect_scoped_declarations(
                caller_node, module_qn, language, local_var_types
            )
        if language == cs.SupportedLanguage.JAVA:
            java = type_inference.java_type_inference
            return java.collect_scoped_declarations(
                caller_node, module_qn, local_var_types
            ) + java.lambda_bindings(caller_node, module_qn)
        return []

    @staticmethod
    def _group_span_bindings(
        span_bindings: list[SpanBinding],
    ) -> dict[str, list[tuple[int, int, str]]]:
        grouped: dict[str, list[tuple[int, int, str]]] = {}
        for start, end, name, bound_type in span_bindings:
            grouped.setdefault(name, []).append((start, end, bound_type))
        return grouped

    @staticmethod
    def _narrowest_span_binding(
        base: str,
        pos: int,
        span_bindings: list[SpanBinding],
        by_name: dict[str, list[tuple[int, int, str]]] | None,
    ) -> str | None:
        candidates = (
            by_name.get(base, ())
            if by_name is not None
            else (
                (start, end, bound_type)
                for start, end, name, bound_type in span_bindings
                if name == base
            )
        )
        best: tuple[int, str] | None = None
        for start, end, bound_type in candidates:
            if start <= pos < end:
                span = end - start
                if best is None or span < best[0]:
                    best = (span, bound_type)
        return None if best is None else best[1]

    def _overlay_span_binding(
        self,
        call_name: str,
        call_node: Node,
        local_var_types: dict[str, str] | None,
        span_bindings: list[SpanBinding],
        by_name: dict[str, list[tuple[int, int, str]]] | None = None,
    ) -> dict[str, str] | None:
        # If the call's receiver base is a span-scoped binding (match-arm
        # variant, adaptor-closure parameter, a local declared in several
        # blocks) whose range contains this call, overlay that binding's
        # type, shadowing the flat map's value. The innermost (smallest)
        # containing span wins for nested scopes.
        if local_var_types is None or cs.SEPARATOR_DOT not in call_name:
            return local_var_types
        # `nodes[0].render()` reads the binding of `nodes`.
        base = call_name.partition(cs.SEPARATOR_DOT)[0].partition("[")[0]
        bound_type = self._narrowest_span_binding(
            base, call_node.start_byte, span_bindings, by_name
        )
        if bound_type is None or local_var_types.get(base) == bound_type:
            return local_var_types
        if bound_type == cs.UNTYPED_SPAN_BINDING:
            # A local nothing can type: the name is untyped here, not the type
            # another declaration of it has (issues #2483, #3332).
            return {
                name: type_name
                for name, type_name in local_var_types.items()
                if name != base
            }
        return {**local_var_types, base: bound_type}

    def _cpp_operator_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        var_types: dict[str, str] | None,
    ) -> tuple[str, str] | None:
        # The left operand (the sole one of a unary/update op) selects a
        # member or a free overload. The right one selects only a free
        # overload (`os << v`, `2 * v`): a member operator takes its own
        # class on the left. A free overload takes every operand as a
        # parameter, plus the dummy `int` that marks a postfix `v++`.
        if call_node.type == cs.TS_CPP_BINARY_EXPRESSION:
            operands = (
                call_node.child_by_field_name(cs.FIELD_LEFT),
                call_node.child_by_field_name(cs.FIELD_RIGHT),
            )
            arity = 2
        else:
            argument = call_node.child_by_field_name(cs.TS_FIELD_ARGUMENT)
            operator = call_node.child_by_field_name(cs.FIELD_OPERATOR)
            operands = (argument,)
            arity = (
                2
                if argument is not None
                and operator is not None
                and operator.start_byte > argument.start_byte
                else 1
            )
        resolver = self._resolver
        for position, operand in enumerate(operands):
            if (class_qn := self._cpp_operand_class(ctx, operand, var_types)) is None:
                continue
            if position == 0 and (
                member := resolver.cpp_member_operator(call_name, class_qn)
            ):
                return member
            if free := resolver.cpp_free_operator_for_type(
                call_name, class_qn, position, arity
            ):
                return free
        return None

    def _cpp_operand_class(
        self,
        ctx: _CallScanContext,
        operand: Node | None,
        var_types: dict[str, str] | None,
    ) -> str | None:
        # The registered class an operand is a value of: a local or
        # parameter of that type (not a pointer or array of it), `*p` on a
        # single pointer to it, or `*this`. A field, a call result or a
        # literal is never typed here, so it selects no overload.
        operand = _cpp_without_parentheses(operand)
        depth = 0
        if operand is not None and _is_cpp_dereference(operand):
            operand = operand.child_by_field_name(cs.TS_FIELD_ARGUMENT)
            depth = 1
            if operand is not None and operand.type == cs.CppNodeType.THIS:
                return self._cpp_this_class(ctx)
        if operand is None or operand.type != cs.TS_IDENTIFIER:
            return None
        return self._cpp_variable_class(ctx, operand, depth, var_types)

    def _cpp_this_class(self, ctx: _CallScanContext) -> str | None:
        # `*this`: the enclosing class, when it is a registered one.
        class_qn = ctx.class_context
        if class_qn and class_qn in self._resolver.function_registry:
            return class_qn
        return None

    def _cpp_variable_class(
        self,
        ctx: _CallScanContext,
        identifier: Node,
        depth: int,
        var_types: dict[str, str] | None,
    ) -> str | None:
        # A variable's class, when it is reached through exactly `depth`
        # pointers: `a` for a value, `*p` for a single pointer.
        name = safe_decode_text(identifier)
        if ctx.cpp_indirection is None:
            ctx.cpp_indirection = CppTypeInferenceEngine().build_indirection_map(
                ctx.caller_node
            )
        if name is None or ctx.cpp_indirection.get(name, 0) != depth:
            return None
        return self._resolver.cpp_operand_class_qn(name, var_types, ctx.module_qn)

    def _macro_call_name(self, ident: Node) -> str | None:
        # Rebuild the callee a macro token stream spells, walking the method
        # identifier's preceding siblings, into the name the same call gets
        # outside a macro: `server . run` -> "server.run", `Config :: load` ->
        # "Config::load", `Circle :: new ( 2.0 ) . area` ->
        # "Circle::new(2.0).area". Stopping at `::` dropped `Type::assoc()` and
        # anything chained on it, since a bare method name never binds (issue
        # #2698). A method with no preceding `.` or `::` stays bare.
        if not (method := ident.text.decode(cs.ENCODING_UTF8) if ident.text else None):
            return None
        parts = [method]
        cur = ident.prev_sibling
        while cur is not None and cur.type in cs.RS_MACRO_CHAIN_SEPARATORS:
            if (receiver := self._macro_receiver(cur)) is None:
                break
            text, head = receiver
            parts += [cur.type, text]
            cur = head.prev_sibling
        parts.reverse()
        return "".join(parts)

    @staticmethod
    def _macro_receiver(sep: Node) -> tuple[str, Node] | None:
        # The receiver token(s) just before a `.` / `::` in a macro token
        # stream, as (text, first token): a path segment (`Config`, `Self`,
        # `crate`, `super`) before `::`; before `.`, an identifier or `self`,
        # or a call result `new ( 2.0 )` (callee plus its argument group).
        if (recv := sep.prev_sibling) is None or not recv.text:
            return None
        if sep.type == cs.TS_RS_TOKEN_SCOPE:
            if recv.type not in cs.RS_MACRO_PATH_SEGMENT_TYPES:
                return None
            return recv.text.decode(cs.ENCODING_UTF8), recv
        if recv.type in cs.RS_MACRO_RECEIVER_TYPES:
            return recv.text.decode(cs.ENCODING_UTF8), recv
        if (
            recv.type == cs.TS_RS_TOKEN_TREE
            and recv.child_count > 0
            and recv.children[0].type == cs.CHAR_PAREN_OPEN
            and (callee := recv.prev_sibling) is not None
            and callee.type == cs.TS_IDENTIFIER
            and callee.text
        ):
            return (
                callee.text.decode(cs.ENCODING_UTF8)
                + recv.text.decode(cs.ENCODING_UTF8),
                callee,
            )
        return None

    def _macro_token_call_name(self, ident: Node) -> str | None:
        # Attribute arguments share the token_tree shape (`skip(self)` in
        # `#[instrument(skip(self))]`) but name no function; binding them
        # by bare name invented module-level CALLS (issue #2541).
        if rs_utils.in_attribute_arguments(ident):
            return None
        # The query matches any name before a group, past the tokens between
        # them, so `start: (0, 0)`, `matches!(x)` and `fn f()` reach here too.
        if not rs_utils.is_macro_call(ident):
            return None
        name = self._macro_call_name(ident)
        if (
            name
            and name.startswith(cs.RS_SELF_TYPE + cs.SEPARATOR_DOUBLE_COLON)
            and _in_rust_macro_definition(ident)
        ):
            # Self in a macro definition depends on the expansion site.
            # It cannot name a nearby tuple or array implementation (#3107).
            return None
        return name

    def _get_call_target_name(
        self, call_node: Node, language: cs.SupportedLanguage | None = None
    ) -> str | None:
        # A macro-internal call (Rust `name(args)` inside a token_tree) is
        # captured as the bare identifier node; its text is the callee name. A
        # macro tokenizes `server.run()` into loose tokens (`server . run ( )`),
        # dropping the field_expression, so reconstruct any `<recv>.method`
        # receiver chain from the preceding sibling tokens; else the bare method
        # mis-resolves (`server.run()` in tokio::select! to the same-module free
        # fn `run` instead of Listener.run).
        if call_node.type == cs.TS_IDENTIFIER and call_node.text is not None:
            return self._macro_token_call_name(call_node)
        # A SQL `invocation` names its routine through an unnamed
        # `object_reference` child (no `function` or `name` field), so every
        # SQL call site fell through nameless and was dropped (issue #2449).
        # Normalized like the definition, so `TAX(x)` reaches `tax`.
        if language == cs.SupportedLanguage.SQL:
            return sql_object_reference_name(call_node)
        if language == cs.SupportedLanguage.GO and (
            base := go_instantiated_callee(call_node)
        ):
            return safe_decode_text(base)
        # A Dart call node is a selector/cascade_section holding the
        # argument_part; the target name lives in the PRECEDING sibling
        # chain, not inside the node.
        if language == cs.SupportedLanguage.DART:
            return dart_utils.dart_call_name(call_node)
        if language == cs.SupportedLanguage.JULIA:
            # A definition's own head IS a call_expression; drop heads
            # here (no query negation to exclude them at capture time).
            if julia_utils.julia_is_signature_head(call_node):
                return None
            return julia_utils.julia_call_name(call_node)
        if func_child := call_node.child_by_field_name(cs.TS_FIELD_FUNCTION):
            match func_child.type:
                case cs.TS_PARENTHESIZED_EXPRESSION:
                    return self._get_iife_target_name(func_child)
                case cs.TS_FUNCTION_EXPRESSION | cs.TS_GENERATOR_FUNCTION if (
                    language in _JS_TS_LANGUAGES
                ):
                    # An unparenthesised direct IIFE (`const x = function ()
                    # {...}()`) has the function itself as the callee. A NAMED
                    # one registers under its own name (possibly a duplicate
                    # variant), so only the span-resolved path may emit its
                    # edge; a positional name here is for the anonymous form.
                    if self._js_iife_callee_name(func_child):
                        return None
                    return (
                        f"{cs.PREFIX_IIFE_DIRECT}"
                        f"{func_child.start_point[0]}_{func_child.start_point[1]}"
                    )
            if (
                name := self._function_field_call_name(func_child, language)
            ) is not None:
                return name
        return self._node_shaped_call_name(call_node, language)

    @staticmethod
    def _prefixed_generic_callee(func_child: Node) -> Node | None:
        # `await client.call<number>(x)` and `!isKind<string>(v)` parse as a
        # call of `await client.call` / `!isKind`: the grammar binds the
        # operator tighter than a call with type arguments, and the call is
        # what the operator applies to (issue #2930). Only that misparse puts
        # an operator in the `function` field, so the call must carry type
        # arguments; the operand is the callee, possibly under another
        # operator (`!await f<T>()`).
        call = func_child.parent
        if call is None or call.child_by_field_name("type_arguments") is None:
            return None
        operand: Node | None = func_child
        while operand is not None and operand.type in cs.TS_JS_PREFIXED_CALLEES:
            operand = (
                operand.child_by_field_name(cs.TS_JS_FIELD_ARGUMENT)
                if operand.type == cs.TS_JS_UNARY_EXPRESSION
                else next(reversed(operand.named_children), None)
            )
        return operand

    def _prefixed_generic_call_name(
        self, func_child: Node, language: cs.SupportedLanguage | None
    ) -> str | None:
        operand = self._prefixed_generic_callee(func_child)
        if operand is None:
            return None
        return self._function_field_call_name(operand, language)

    def _function_field_call_name(
        self, func_child: Node, language: cs.SupportedLanguage | None
    ) -> str | None:
        # The callee name a call's `function` field spells; None means no case
        # named it and the caller falls back to the call node's own shape.
        match func_child.type:
            case cs.TS_PHP_QUALIFIED_NAME | cs.TS_PHP_RELATIVE_NAME if (
                language == cs.SupportedLanguage.PHP
            ):
                return safe_decode_text(func_child)
            case cs.TS_SELECTOR_EXPRESSION if language == cs.SupportedLanguage.GO and (
                asserted_call := _go_asserted_receiver_call_name(func_child)
            ):
                return asserted_call
            case cs.TS_MEMBER_EXPRESSION if language in _JS_TS_LANGUAGES:
                return _ts_cast_receiver_call_name(
                    func_child
                ) or js_ts_utils.extract_method_call(func_child)
            case (
                cs.TS_IDENTIFIER
                | cs.TS_ATTRIBUTE
                | cs.TS_MEMBER_EXPRESSION
                | cs.CppNodeType.QUALIFIED_IDENTIFIER
                | cs.TS_SCOPED_IDENTIFIER
                | cs.TS_SELECTOR_EXPRESSION
                | cs.TS_PHP_NAME
            ):
                if func_child.text is not None:
                    return decode_node_text(func_child.text)
            case cs.TS_GENERIC_FUNCTION:
                # turbofish: unwrap to the underlying callee identifier
                inner = func_child.child_by_field_name(cs.TS_FIELD_FUNCTION)
                if inner and inner.text:
                    return decode_node_text(inner.text)
            case cs.TS_RS_FIELD_EXPRESSION if language == cs.SupportedLanguage.RUST:
                # Rust member call `a.b.method()`: use the full dotted receiver
                # chain as the call name so the resolver can map the receiver to
                # its inferred type (`self.shutdown.is_shutdown`, `cmd.apply`). A
                # chain containing a call (`x.f().g`) is left to the chained-call
                # path; a paren-free chain ends at the bare-method trie fallback
                # when the receiver type is unknown.
                if (text := func_child.text) is not None:
                    return decode_node_text(text)
            case cs.TS_SCALA_FIELD_EXPRESSION if language == cs.SupportedLanguage.SCALA:
                # Scala stores the receiver in value, C++ in argument (#3030).
                return safe_decode_text(func_child)
            case cs.TS_CPP_FIELD_EXPRESSION:
                return self._cpp_field_call_name(func_child)
            case cs.TS_CSHARP_GENERIC_NAME if language == cs.SupportedLanguage.CSHARP:
                # Bare generic call `Handle<TException>(...)`: the callee
                # name is the identifier without its type arguments
                # (methods register generic-free). Leaving the `<...>` on
                # yielded no call name, so the call site vanished from the
                # graph (Polly's parameterless HandleInner overload
                # delegating to its Func sibling).
                if func_child.text is not None:
                    full = decode_node_text(func_child.text)
                    return full.split(cs.CHAR_ANGLE_OPEN, 1)[0]
            case (
                cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION
                | cs.TS_CSHARP_MEMBER_BINDING_EXPRESSION
            ) if language == cs.SupportedLanguage.CSHARP:
                # C# member call `recv.Method(...)` or `recv?.Method(...)`:
                # emit the `recv.Method`
                # chain so the resolver can type `recv` and bind the method on
                # it; an unknown-type receiver falls back to the bare
                # method-name trie. `name` is the method, `expression` the
                # receiver.
                return self._csharp_member_access_call_name(func_child)
            case callee_type if (
                callee_type in cs.TS_JS_PREFIXED_CALLEES
                and language in _JS_TS_LANGUAGES
            ):
                return self._prefixed_generic_call_name(func_child, language)
            case cs.TS_CALL_EXPRESSION if language in _JS_TS_LANGUAGES:
                # A bound function that is itself invoked (`fn.bind(ctx)()`)
                # has a nested `fn.bind(ctx)` call_expression as its callee, so
                # no earlier case names it. Resolve to fn so the invocation
                # links to fn, not the Function.prototype builtin (issue:
                # JoinAttribute.relation's local getValue called as
                # getValue.bind(this)()). Guard on _unwrap_bound_function so a
                # plain call-of-a-call (`getFactory()()`) stays unnamed, then
                # peel to a fixpoint for chained binds / interleaved casts.
                return self._bound_function_call_name(func_child)
        return None

    @staticmethod
    def _cpp_field_call_name(func_child: Node) -> str | None:
        field_node = func_child.child_by_field_name(cs.FIELD_FIELD)
        if field_node and field_node.text:
            method = decode_node_text(field_node.text)
            # Prepend a simple-identifier receiver (`obj->m`/`obj.m`
            # -> `obj.m`) so the resolver can map obj to its type and
            # bind the correct class method; a `.`-joined two-part name
            # falls back to the bare method-name trie when the receiver
            # type is unknown. Complex receivers (chains, calls, `this`)
            # keep the bare method name.
            arg = func_child.child_by_field_name(cs.TS_FIELD_ARGUMENT)
            if arg is not None and arg.type == cs.TS_IDENTIFIER and arg.text:
                receiver = decode_node_text(arg.text)
                return f"{receiver}{cs.SEPARATOR_DOT}{method}"
            # A factory-call receiver (`parser(ia, cb).parse(...)`,
            # nlohmann's basic_json::parse) is a call_expression on a
            # bare identifier: emit the chain form so the resolver can
            # type the factory's return and bind the method on it. A
            # template/qualified callee (`Reader<T>(...)`,
            # `detail::Reader<T>(...)`) is a CONSTRUCTOR TEMPORARY: the
            # callee names the receiver's class directly. Deeper receiver
            # chains keep the bare method-name trie fallback.
            if (
                arg is not None
                and arg.type == cs.TS_CPP_CALL_EXPRESSION
                and (callee := arg.child_by_field_name(cs.TS_FIELD_FUNCTION))
                is not None
                and callee.type
                in (
                    cs.TS_IDENTIFIER,
                    cs.TS_CPP_TEMPLATE_FUNCTION,
                    cs.TS_CPP_QUALIFIED_IDENTIFIER,
                )
                and arg.text
            ):
                receiver = decode_node_text(arg.text)
                return f"{receiver}{cs.SEPARATOR_DOT}{method}"
            return method
        return None

    @staticmethod
    def _csharp_member_access_call_name(func_child: Node) -> str | None:
        name_node = func_child.child_by_field_name(cs.FIELD_NAME)
        expr_node = csharp_utils.member_owner(func_child)
        if name_node and name_node.text:
            method = decode_node_text(name_node.text)
            # A generic member (`recv.Handle<T>`) registers
            # generic-free; strip the type arguments so the
            # name-keyed fallbacks can match.
            method = method.split(cs.CHAR_ANGLE_OPEN, 1)[0]
            if expr_node and (receiver := csharp_utils.access_text(expr_node)):
                return f"{receiver}{cs.SEPARATOR_DOT}{method}"
            return method
        return None

    def _bound_function_call_name(self, func_child: Node) -> str | None:
        if self._unwrap_bound_function(func_child) is not None:
            peeled = self._peel_bound_callable(func_child)
            if peeled.text is not None:
                return decode_node_text(peeled.text)
        return None

    def _node_shaped_call_name(
        self, call_node: Node, language: cs.SupportedLanguage | None
    ) -> str | None:
        # The callee name of a call node with no `function` field (or whose
        # `function` field named nothing): construction, operator, method
        # invocation and macro shapes, then the node's own `name` field.
        match call_node.type:
            case cs.TS_NEW_EXPRESSION if language == cs.SupportedLanguage.CPP:
                # C++ `new Foo(...)` names the class via the `type` field (no
                # `function` field), so it fell through nameless and heap
                # construction emitted nothing (issue #896, the singleton
                # `new WindowClassRegistrar()`). Returning the type name routes
                # it through the normal resolve loop: the class gets
                # INSTANTIATES and its constructor CALLS. The type reduces
                # STRUCTURALLY to its dotted class path (`new Foo<int>()` ->
                # Foo, `new Outer<int>::Inner()` -> Outer.Inner; a textual cut
                # at `<` would drop the nested suffix); a primitive type
                # reduces to nothing and stays silent.
                type_node = call_node.child_by_field_name(cs.FIELD_TYPE)
                if type_node is not None:
                    if cpp_utils.builds_pointers(call_node):
                        return None
                    return cpp_utils.new_expression_class_path(type_node)
            case cs.TS_CSHARP_IMPLICIT_OBJECT_CREATION_EXPRESSION if (
                language == cs.SupportedLanguage.CSHARP
            ):
                # C# 9 target-typed `new()` has no `type` field; the
                # constructed type is named by the enclosing declaration
                # (issue #773).
                return self._csharp_target_typed_new_name(call_node)
        if (name := self._construction_call_name(call_node, language)) is not None:
            return name
        if (name := self._operator_call_name(call_node, language)) is not None:
            return name

        if name_node := call_node.child_by_field_name(cs.FIELD_NAME):
            if language == cs.SupportedLanguage.LUA and (
                name := lua_utils.table_call_name(name_node)
            ):
                return name
            if name_node.text is not None:
                return decode_node_text(name_node.text)

        return None

    @staticmethod
    def _construction_call_name(
        call_node: Node, language: cs.SupportedLanguage | None
    ) -> str | None:
        match call_node.type:
            case cs.TS_SCALA_INSTANCE_EXPRESSION if (
                language == cs.SupportedLanguage.SCALA
            ):
                # Scala `new C(...)` holds its type as an unnamed child, so
                # it fell through nameless and emitted nothing (issue #2450).
                return scala_utils.scala_instance_type_name(call_node)
            case cs.TS_NEW_EXPRESSION if language in _JS_TS_LANGUAGES:
                # JS/TS `new Foo(...)` names the class via the `constructor` field
                # (no `function` field). Returning the constructor name routes
                # construction through the normal resolve loop: a first-party class
                # gets INSTANTIATES (+ CALLS to its constructor), and an inline
                # callback argument (`new CancelablePromise(cb)`) is referenced so
                # it is not reported as dead.
                ctor = js_ts_utils.constructor_of(call_node)
                if ctor is not None and ctor.text is not None:
                    return decode_node_text(ctor.text)
            case cs.TS_OBJECT_CREATION_EXPRESSION if language in (
                cs.SupportedLanguage.JAVA,
                cs.SupportedLanguage.CSHARP,
            ):
                # Java/C# `new Foo(...)` names the class via the `type` field (no
                # `function` field). Returning the base type name routes construction
                # through the normal resolve loop: the class gets INSTANTIATES and its
                # constructor(s) get CALLS. Strip generic args (`new ArrayList<T>()`
                # -> ArrayList); a scoped name (`Outer.Inner`) is left for the resolver.
                type_node = call_node.child_by_field_name(cs.FIELD_TYPE)
                if type_node is not None and type_node.text is not None:
                    return decode_node_text(type_node.text).split(
                        cs.CHAR_ANGLE_OPEN, 1
                    )[0]
            case cs.TS_PHP_OBJECT_CREATION_EXPRESSION if (
                language == cs.SupportedLanguage.PHP
            ):
                # PHP `new Box(...)` writes the class as an unfielded child, so
                # no case above named it and construction emitted nothing
                # (issue #2466). The class's own simple name, after `use`
                # aliases, is what a file added later would define; the
                # resolver reads the full namespace path off the node.
                if path := php_class_names.new_expression_class_path(call_node):
                    return path[-1]
        return None

    def _operator_call_name(
        self, call_node: Node, language: cs.SupportedLanguage | None
    ) -> str | None:
        match call_node.type:
            case (
                cs.TS_CPP_BINARY_EXPRESSION
                | cs.TS_CPP_UNARY_EXPRESSION
                | cs.TS_CPP_UPDATE_EXPRESSION
            ):
                operator_node = call_node.child_by_field_name(cs.FIELD_OPERATOR)
                if operator_node and operator_node.text:
                    operator_text = decode_node_text(operator_node.text)
                    return cpp_utils.convert_operator_symbol_to_name(operator_text)
            case cs.TS_METHOD_INVOCATION:
                return self._method_invocation_call_name(call_node)
            # Scala infix operator call (`a ~> b`, `xs map f`): the callee is the
            # `operator` field's method name. tree-sitter has no `function` field
            # here, so it is unreachable above. Gated to Scala since the node type
            # string is Scala-specific and the guard keeps other languages inert.
            # Infix is unambiguously a method call; a bare `field_expression`
            # (`obj.done` with no parens) is deliberately NOT named here because
            # Scala's uniform access makes a nullary call and a `val` read
            # syntactically identical, so resolving it by simple name would turn a
            # same-named field read into a spurious CALLS edge.
            case cs.TS_SCALA_INFIX_EXPRESSION if language == cs.SupportedLanguage.SCALA:
                operator_node = call_node.child_by_field_name(cs.FIELD_OPERATOR)
                if operator_node and operator_node.text:
                    return decode_node_text(operator_node.text)
            # Rust `square!(3)`: the callee lives in the `macro` field (no
            # `function`/`name` field), so the invocation was captured as a
            # call but dropped nameless here; unresolvable even now that
            # macro_rules! definitions register as Function nodes.
            case cs.TS_RS_MACRO_INVOCATION if language == cs.SupportedLanguage.RUST:
                macro_node = call_node.child_by_field_name("macro")
                if macro_node is not None and macro_node.text is not None:
                    return decode_node_text(macro_node.text)
        return None

    @staticmethod
    def _method_invocation_call_name(call_node: Node) -> str | None:
        object_node = call_node.child_by_field_name(cs.FIELD_OBJECT)
        name_node = call_node.child_by_field_name(cs.FIELD_NAME)
        if name_node and name_node.text:
            method_name = decode_node_text(name_node.text)
            if not object_node or not object_node.text:
                return method_name
            object_text = decode_node_text(object_node.text)
            return f"{object_text}{cs.SEPARATOR_DOT}{method_name}"
        return None

    def _csharp_target_typed_new_name(self, creation_node: Node) -> str | None:
        type_node = self._csharp_target_type_node(creation_node)
        if type_node is None or type_node.text is None:
            return None
        return type_node.text.decode(cs.ENCODING_UTF8).split(cs.CHAR_ANGLE_OPEN, 1)[0]

    def _csharp_target_type_node(self, creation_node: Node) -> Node | None:
        # The target type of a bare `new()` is named by the enclosing
        # declaration: a local/field `T x = new()` (initializer hangs directly
        # off the variable_declarator), a property initializer
        # `public T P { get; } = new()`, or a return position (`return new();`
        # / `=> new()`) typed by the enclosing member. Any other position (an
        # argument, an operand) needs overload resolution tree-sitter cannot
        # do: bail rather than guess.
        node = creation_node.parent
        while node is not None and node.type in (
            cs.TS_CSHARP_VARIABLE_DECLARATOR,
            cs.TS_CSHARP_EQUALS_VALUE_CLAUSE,
            cs.TS_PARENTHESIZED_EXPRESSION,
        ):
            node = node.parent
        if node is None:
            return None
        if node.type in (
            cs.TS_CSHARP_VARIABLE_DECLARATION,
            cs.TS_CSHARP_PROPERTY_DECLARATION,
        ):
            type_node = node.child_by_field_name(cs.FIELD_TYPE)
        elif node.type in (
            cs.TS_RETURN_STATEMENT,
            "arrow_expression_clause",
        ):
            type_node = self._csharp_enclosing_return_type(node)
        else:
            return None
        if (
            type_node is None
            or type_node.text is None
            # `var x = new();` is ill-formed C# (no target type); if it
            # appears anyway, "var" is not a class name.
            or type_node.type == cs.TS_CSHARP_IMPLICIT_TYPE
        ):
            return None
        return type_node

    def _csharp_enclosing_return_type(self, node: Node) -> Node | None:
        # A return position is typed by the nearest enclosing callable:
        # methods and local functions name it in `returns`, a property or
        # indexer (or their accessor bodies) in `type`. A lambda/anonymous
        # method carries no syntactic return type, so a `new()` returned from
        # one is unresolvable.
        ancestor = node.parent
        while ancestor is not None:
            if ancestor.type in (
                cs.TS_CSHARP_METHOD_DECLARATION,
                cs.TS_CSHARP_LOCAL_FUNCTION_STATEMENT,
            ):
                return ancestor.child_by_field_name(cs.TS_CSHARP_FIELD_RETURNS)
            if ancestor.type in (
                cs.TS_CSHARP_PROPERTY_DECLARATION,
                cs.TS_CSHARP_INDEXER_DECLARATION,
            ):
                return ancestor.child_by_field_name(cs.FIELD_TYPE)
            if ancestor.type in cs.TS_CSHARP_NESTED_SCOPE_TYPES:
                return None
            ancestor = ancestor.parent
        return None

    def _get_iife_target_name(self, parenthesized_expr: Node) -> str | None:
        for child in parenthesized_expr.children:
            match child.type:
                case cs.TS_FUNCTION_EXPRESSION | cs.TS_GENERATOR_FUNCTION:
                    # A named IIFE registers under its own name, not the
                    # positional iife_* name; its edge comes from the
                    # span-resolved path, never a bare-name lookup (a
                    # same-named sibling would capture it).
                    if self._js_iife_callee_name(child):
                        return None
                    return f"{cs.IIFE_FUNC_PREFIX}{child.start_point[0]}_{child.start_point[1]}"
                case cs.TS_ARROW_FUNCTION:
                    return f"{cs.IIFE_ARROW_PREFIX}{child.start_point[0]}_{child.start_point[1]}"
        return None

    @staticmethod
    def _js_iife_callee_name(func_node: Node) -> str | None:
        name_node = func_node.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and name_node.text is not None:
            return name_node.text.decode(cs.ENCODING_UTF8)
        return None

    def _js_named_iife_callee(
        self, call_node: Node, module_qn: str
    ) -> FunctionLocation | None:
        # A NAMED IIFE (`(function build () {...})()`, `function build ()
        # {...}()`) registers under its own name, minted as a duplicate
        # variant when a sibling shares it; a sequence IIFE
        # (`(0, function () {...})()`, the indirect-this idiom) registers as
        # an anonymous node. Neither the positional iife_* names nor
        # bare-name resolution can reach them safely, so resolve the callee
        # NODE by its own source span to the exact minted qn. The plain
        # anonymous parenthesised/direct forms keep their positional names
        # and are excluded here.
        func_child = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if func_child is None:
            return None
        target, paren_peels, other_peels = self._peel_iife_callee_wrappers(func_child)
        if target.type not in (cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION):
            return None
        # The plain anonymous forms (bare callee, or exactly one paren) keep
        # their positional iife_direct_/iife_func_ names; everything else
        # registers under its own name or as an anonymous node and resolves
        # only by span.
        if (
            other_peels == 0
            and paren_peels <= 1
            and not self._js_iife_callee_name(target)
        ):
            return None
        return self._recorded_caller(target, module_qn)

    @staticmethod
    def _peel_iife_callee_wrappers(func_child: Node) -> tuple[Node, int, int]:
        # Peel to a FIXPOINT (wrappers nest: `((fn))()`, `(0, (fn))()`, cast
        # forms), the same discipline as _peel_bound_callable. Parens and
        # casts are value-transparent; the comma operator yields its LAST
        # operand. Anything else (ternary, logicals) has no single static
        # callee and stops the peel.
        target = func_child
        paren_peels = 0
        other_peels = 0
        while (inner := _iife_wrapper_inner(target)) is not None:
            if target.type == cs.TS_PARENTHESIZED_EXPRESSION:
                paren_peels += 1
            else:
                other_peels += 1
            target = inner
        return target, paren_peels, other_peels

    def _js_branch_callee_functions(
        self, call_node: Node, module_qn: str
    ) -> list[FunctionLocation]:
        # A BRANCH-valued callee (`(c ? f : g)()`, `(f || g)()`) may invoke
        # ANY of its inline function operands, and no single node can be the
        # span-resolved callee. Reference each operand so a function whose
        # only use is such a call (and everything only it calls) stays live:
        # a sound liveness over-approximation (issue #1002's family).
        func_child = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if func_child is None:
            return []
        locations: list[FunctionLocation] = []
        branched = False
        stack: list[Node] = [func_child]
        while stack:
            node = stack.pop()
            node_type = node.type
            if (
                node_type
                in (
                    cs.TS_FUNCTION_EXPRESSION,
                    cs.TS_GENERATOR_FUNCTION,
                    cs.TS_ARROW_FUNCTION,
                )
                and (loc := self._recorded_caller(node, module_qn)) is not None
            ):
                locations.append(loc)
            elif self._js_branch_operands(node, stack):
                branched = True
        return locations if branched else []

    @staticmethod
    def _js_wrapper_operands(node: Node, stack: list[Node]) -> bool:
        # Value-transparent wrappers: push what they yield; True when handled.
        node_type = node.type
        if (
            node_type == cs.TS_PARENTHESIZED_EXPRESSION
            or node_type in cs.TS_CAST_WRAPPER_TYPES
        ):
            stack.extend(
                child for child in node.named_children if child.type != cs.TS_COMMENT
            )
            return True
        if node_type == cs.TS_JS_SEQUENCE_EXPRESSION:
            if node.named_children:
                stack.append(node.named_children[-1])
            return True
        return False

    def _js_branch_operands(self, node: Node, stack: list[Node]) -> bool:
        # Push a branch expression's candidate operands; True only for a
        # genuine BRANCH (ternary / short-circuit), which is what licenses
        # the candidate-set references.
        if self._js_wrapper_operands(node, stack):
            return False
        node_type = node.type
        if node_type == cs.TS_JS_TERNARY_EXPRESSION:
            for field in (cs.FIELD_CONSEQUENCE, cs.FIELD_ALTERNATIVE):
                if (child := node.child_by_field_name(field)) is not None:
                    stack.append(child)
            return True
        if node_type == cs.TS_BINARY_EXPRESSION and self._js_is_logical_binary(node):
            for field in (cs.FIELD_LEFT, cs.FIELD_RIGHT):
                if (child := node.child_by_field_name(field)) is not None:
                    stack.append(child)
            return True
        return False

    def _cpp_lambda_class(self, lambda_node: Node, module_qn: str) -> str | None:
        # The lexical class supplies static methods even for [].
        # Instance fields still need a path to the enclosing object.
        owner = lambda_node.parent
        while owner is not None and owner.type != cs.CppNodeType.FUNCTION_DEFINITION:
            owner = owner.parent
        loc = self._recorded_caller(owner, module_qn) if owner is not None else None
        return loc.container_qn if loc is not None else None

    def _record_local_names(
        self,
        caller_node: Node,
        caller_qn: str,
        caller_type: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        if language == cs.SupportedLanguage.PYTHON:
            self._record_python_shadowed_imports(caller_node, caller_qn, module_qn)
        elif language == cs.SupportedLanguage.GO:
            self._record_go_local_names(caller_node, caller_qn, caller_type)
        elif language == cs.SupportedLanguage.CPP:
            self._record_cpp_local_names(caller_node, caller_qn, caller_type)
        elif language in _JS_TS_LANGUAGES:
            self._record_js_parameter_names(caller_node, caller_qn)
            self._record_js_local_names(caller_node, caller_qn)

    @_site_scoped
    def _ingest_function_calls(
        self,
        caller_node: Node,
        caller_qn: str,
        caller_type: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        class_context: str | None = None,
        call_nodes: list[Node] | None = None,
        call_name_cache: dict[int, str | None] | None = None,
    ) -> None:
        if (
            language == cs.SupportedLanguage.CPP
            and caller_node.type == cs.TS_CPP_LAMBDA_EXPRESSION
        ):
            class_context = self._cpp_lambda_class(caller_node, module_qn)
            # Capture initializers run where the lambda is created.
            body = caller_node.child_by_field_name(cs.FIELD_BODY)
            if call_nodes is not None and body is not None:
                call_nodes = [
                    call for call in call_nodes if call.start_byte >= body.start_byte
                ]
        local_var_types, span_bindings, cpp_spans = self._caller_local_types(
            caller_node, caller_qn, module_qn, language, class_context
        )
        self._record_local_names(
            caller_node, caller_qn, caller_type, module_qn, language
        )

        caller_spec = (caller_type, cs.KEY_QUALIFIED_NAME, caller_qn)

        if language == cs.SupportedLanguage.PYTHON:
            self._emit_fixture_requests(caller_node, caller_spec, module_qn)

        # A nested inline callback (`items.forEach(x => console.log(x))`) that
        # gets no caller pass of its own is walked as part of this caller by
        # the I/O and flow walks, as its CALLS already are (issue #2772).
        def has_own_pass(node: Node) -> bool:
            return self._caller_func_name(node, language, module_qn) is not None

        self._io_processor.process_io_for_caller(
            caller_node, caller_spec, module_qn, language, has_own_pass=has_own_pass
        )
        self._rpc_exposure.process_caller(
            caller_node, module_qn, language, caller_spec, has_own_pass
        )
        self._flow_processor.process_flow_for_caller(
            caller_node,
            caller_spec,
            caller_qn,
            module_qn,
            language,
            class_context,
            local_var_types,
            has_own_pass=has_own_pass,
        )

        caller_params = self._record_caller_flow_params(
            caller_node,
            caller_qn,
            module_qn,
            language,
            queries,
            class_context,
            local_var_types,
        )
        self._ingest_caller_property_reads(
            caller_node,
            caller_spec,
            caller_qn,
            module_qn,
            language,
            queries,
            class_context,
            local_var_types,
        )
        self._ingest_caller_references(
            caller_node,
            caller_spec,
            caller_qn,
            caller_type,
            module_qn,
            language,
            queries,
            class_context,
            local_var_types,
        )

        if call_nodes is None:
            calls_query = queries[language].get(cs.QUERY_CALLS)
            if not calls_query:
                return
            cursor = QueryCursor(calls_query)
            captures = sorted_captures(cursor, caller_node)
            call_nodes = captures.get(cs.CAPTURE_CALL, [])

        if language == cs.SupportedLanguage.PYTHON:
            call_nodes = _python_run_calls(caller_node, call_nodes, queries[language])
        if not call_nodes:
            return

        ctx = self._call_scan_context(
            caller_node,
            caller_qn,
            caller_spec,
            module_qn,
            language,
            queries,
            class_context,
            call_name_cache,
            local_var_types,
            span_bindings,
            caller_params,
        )
        self._ingest_call_nodes(ctx, call_nodes, cpp_spans)
        if ctx.is_python:
            self._ingest_python_with_protocol(ctx)
        # Edges the later passes emit (decorators, property reads, operator
        # dispatch) are exact bindings; they must not carry the verdict the
        # last call node of this loop left behind.
        self._resolution = cs.EdgeResolution.EXACT

    def _ingest_python_with_protocol(self, ctx: _CallScanContext) -> None:
        """`with m:` calls `type(m).__enter__` on entry and `__exit__` on the
        way out (`__aenter__` / `__aexit__` under `async with`).

        No call node spells either, so a manager's dunders had no caller and
        read as dead code, and the body that enters it showed no edge to
        them. JARVIS models the protocol; the dunders resolve through the
        manager's class and its bases like any method call on it.
        """
        if b"with" not in (ctx.caller_node.text or b""):
            # Most bodies enter no manager; the bytes test spares them the walk.
            return
        engine = self._resolver.type_inference.python_type_inference
        local_types = ctx.local_var_types or {}
        for item, manager, is_async in _python_with_managers(ctx.caller_node):
            # The edge's site is the `with` item, not the call before it.
            self._site_node = item
            for manager_type in self._python_manager_types(
                ctx, manager, local_types, engine
            ):
                self._ingest_python_manager(ctx, manager, is_async, manager_type)

    def _python_manager_types(
        self,
        ctx: _CallScanContext,
        manager: Node,
        local_types: dict[str, str],
        engine: PythonTypeInferenceEngine,
    ) -> list[str]:
        if manager.type != cs.TS_PY_IDENTIFIER:
            bound = engine.expression_type(manager, ctx.module_qn, local_types)
            return [bound] if bound else []
        # `m = A(); with m: ...; m = B()`: the manager is what `m` holds at
        # the `with`, not the binding the flat map kept for the whole body.
        if views := self._python_name_views(
            ctx.caller_node, manager, local_types, ctx.module_qn
        ):
            name = safe_decode_text(manager) or ""
            return [view[name] for view in views]
        bound = local_types.get(safe_decode_text(manager) or "")
        return [bound] if bound else []

    def _ingest_python_manager(
        self,
        ctx: _CallScanContext,
        manager: Node,
        is_async: bool,
        manager_type: str,
    ) -> None:
        local_types = ctx.local_var_types or {}
        view = {**local_types, _WITH_MANAGER_PROBE: manager_type}
        dunders = (
            (cs.PY_DUNDER_AENTER, cs.PY_DUNDER_AEXIT)
            if is_async
            else (cs.PY_DUNDER_ENTER, cs.PY_DUNDER_EXIT)
        )
        for dunder in dunders:
            call_name = f"{_WITH_MANAGER_PROBE}{cs.SEPARATOR_DOT}{dunder}"
            callee = ctx.resolve_func(
                call_name,
                ctx.module_qn,
                view,
                ctx.class_context,
                ctx.caller_qn,
                ctx.language,
                call_point=manager.start_byte,
            )
            # Only a dunder the project defines: one inherited from the
            # stdlib (contextlib's) has no node to reach.
            if callee is not None and callee[1] in self._resolver.function_registry:
                self._ingest_resolved_call(ctx, manager, call_name, callee)

    def _cpp_typed_locals(
        self,
        caller_node: Node,
        module_qn: str,
        class_context: str | None,
        types: dict[str, str],
    ) -> tuple[dict[str, str], list[tuple[int, int, str, str]]]:
        if caller_node.type == cs.TS_CPP_LAMBDA_EXPRESSION:
            captured = CppTypeInferenceEngine().captured_object_types(caller_node)
            types = {**captured, **types}
        if class_context:
            types = {
                key: self._resolver.cpp_member_alias(value, class_context)
                for key, value in types.items()
            }
        spans = (
            self._bind_cpp_local_types(caller_node, module_qn, types) if types else []
        )
        engine = self._resolver.type_inference.cpp_type_inference
        spans.extend(
            engine.receiver_bindings(
                caller_node,
                types,
                self._cpp_receivers(caller_node, module_qn, class_context),
            )
        )
        return types, spans

    def _dart_pattern_types(
        self, caller_node: Node, module_qn: str
    ) -> Iterator[tuple[int, int, str, str]]:
        body = dart_utils.dart_body_node(caller_node) or caller_node
        for start, end, name, written in dart_patterns(body):
            typed = (
                self._resolver.resolve_dart_written_type(written, module_qn)
                if written != cs.UNTYPED_SPAN_BINDING
                else written
            )
            yield start, end, name, typed

    def _emit_fixture_requests(
        self, caller_node: Node, caller_spec: tuple[str, str, str], module_qn: str
    ) -> None:
        """The CALLS edges pytest makes: to each fixture it runs for a caller."""
        fixtures = self._resolver.type_inference.python_type_inference.fixtures
        for target, name in fixtures.requested(caller_node, module_qn).items():
            if (kind := self._resolver.function_registry.get(target)) is None:
                continue
            self.ingestor.ensure_relationship_batch(
                caller_spec,
                cs.RelationshipType.CALLS,
                (kind.value, cs.KEY_QUALIFIED_NAME, target),
                properties={
                    cs.KEY_VIA: cs.PYTEST_INJECTION,
                    cs.KEY_REQUESTED_AS: name,
                    cs.KEY_RESOLUTION: cs.EdgeResolution.EXACT,
                },
            )

    def _caller_local_types(
        self,
        caller_node: Node,
        caller_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        class_context: str | None,
    ) -> tuple[
        dict[str, str] | None,
        list[tuple[int, int, str, str]],
        list[tuple[int, int, str, str]],
    ]:
        """The caller's local types, its span-scoped bindings and its C++
        declaration windows."""
        if language not in _TYPED_LANGUAGES:
            return None, [], []
        if (
            language == cs.SupportedLanguage.CPP
            and caller_node.type == cs.TS_CPP_LAMBDA_EXPRESSION
            and cpp_utils.lambda_this_owner(caller_node) is None
        ):
            class_context = None
        try:
            local_var_types = (
                self._resolver.type_inference.build_local_variable_type_map(
                    caller_node, module_qn, language, class_context
                )
            )
            cpp_spans: list[tuple[int, int, str, str]] = []
            if language == cs.SupportedLanguage.CPP:
                local_var_types, cpp_spans = self._cpp_typed_locals(
                    caller_node, module_qn, class_context, local_var_types
                )
            # Rust match arms and iterator-adaptor closures both reuse one
            # binding name for different types at different byte ranges (`cmd`
            # per arm; `|x|` per collection); the flat map keeps only one. These
            # span-scoped bindings let each call resolve against the binding
            # containing it.
            span_bindings = self._span_bindings(
                caller_node,
                module_qn,
                class_context,
                language,
                local_var_types,
            )
            if language == cs.SupportedLanguage.DART:
                span_bindings.extend(self._dart_pattern_types(caller_node, module_qn))
            if language == cs.SupportedLanguage.PYTHON and local_var_types:
                local_var_types = self._py_function_local_class_types(
                    caller_node, local_var_types, caller_qn, module_qn
                )
        except Exception as e:
            # A walk that still fails on some shape costs this caller its local
            # types, not the file its calls: they resolve untyped (#3173).
            self._record_caller_failure(
                "Failed to infer local types in {caller} ({path}); its calls resolve untyped: {error}",
                caller_qn,
                e,
            )
            return {}, [], []
        return local_var_types, span_bindings, cpp_spans

    def _py_function_local_class_types(
        self,
        caller_node: Node,
        local_var_types: dict[str, str],
        caller_qn: str,
        module_qn: str,
    ) -> dict[str, str]:
        """`local_var_types` with each bare type name that a class defined in
        the caller, or in a function around it, binds replaced by that class.

        The later lookup of a bare name knows the module but not the caller,
        so two functions that each define a class `Item` both got the first
        one's methods (issue #4349). A class body is no scope for the
        functions in it, so a class segment of `caller_qn` is skipped.
        """
        registry = self._resolver.function_registry
        scopes: list[str] = []
        scope = caller_qn
        while scope.startswith(f"{module_qn}{cs.SEPARATOR_DOT}"):
            if registry.get(scope) != NodeType.CLASS:
                scopes.append(scope)
            scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
        if not scopes:
            return local_var_types
        resolved = dict(local_var_types)
        for var, type_name in local_var_types.items():
            if not type_name.isidentifier():
                continue
            candidates = [f"{scope}{cs.SEPARATOR_DOT}{type_name}" for scope in scopes]
            if not any(registry.get(qn) == NodeType.CLASS for qn in candidates):
                continue
            # A parameter's annotation and a captured variable name their
            # class from further out, where the caller's own `Item` is not
            # the one meant.
            start = type_scope_depth(caller_node, var.partition(cs.SEPARATOR_DOT)[0])
            for qn in candidates[start:]:
                if registry.get(qn) == NodeType.CLASS:
                    resolved[var] = qn
                    break
        return resolved

    def _record_caller_failure(
        self, message: str, caller: str, error: Exception
    ) -> None:
        path = self._call_file
        rel_path = None
        if path is not None:
            self.failed_call_files.add(path)
            # POSIX on every OS, like the other paths the logs name.
            rel_path = cached_relative_path(path, self.repo_path).as_posix()
        logger.error(message, caller=caller, path=rel_path, error=error)

    def _ingest_call_nodes(
        self,
        ctx: _CallScanContext,
        call_nodes: list[Node],
        cpp_spans: list[tuple[int, int, str, str]],
    ) -> None:
        # A C++ name whose declarations disagree (a block local `B b` hiding
        # a `::B b` field) is typed per call by the declaration in force
        # there, for every use the call makes of it: a receiver, a functor
        # called (`b(1)`) or handed over (`keep(b)`), an operator operand.
        flat_types = ctx.local_var_types
        if not cpp_spans or flat_types is None:
            for call_node in call_nodes:
                self._ingest_call_node(ctx, call_node)
            return
        window = _CppTypeWindow(flat_types, cpp_spans)
        for call_node in call_nodes:
            ctx.local_var_types = window.at(call_node.start_byte)
            self._ingest_call_node(ctx, call_node)

    def _record_python_shadowed_imports(
        self, caller_node: Node, caller_qn: str, module_qn: str
    ) -> None:
        # Names this caller binds that also name an import: the resolver
        # refuses to read the import map for them (issue #1907).
        python_inference = self._resolver.type_inference.python_type_inference
        shadowed = python_inference.shadowed_import_names(caller_node, module_qn)
        if shadowed:
            self._resolver.python_shadowed_imports[caller_qn] = shadowed
        else:
            self._resolver.python_shadowed_imports.pop(caller_qn, None)
        # Every name a function binds itself: a bare use of one never resolves
        # to the module function or method it shadows (issue #2666). Only a
        # function or lambda body: in a class body `alias = run` does read the
        # class's own `run`, and a module's bindings are its definitions.
        local = (
            python_inference.locally_bound_names(caller_node, module_qn)
            if caller_node.type in _PY_LOCAL_SCOPE_CALLERS
            else frozenset()
        )
        if caller_node.type in _PY_LOCAL_SCOPE_CALLERS and (
            body := caller_node.child_by_field_name(cs.FIELD_BODY)
        ):
            facts = scope_facts(caller_node)
            self._resolver.python_function_scopes[caller_qn] = PythonFunctionScope(
                body.start_byte,
                own=frozenset(facts.params) | (facts.bound - facts.declared),
                module_names=facts.declared - facts.nonlocals,
            )
        else:
            self._resolver.python_function_scopes.pop(caller_qn, None)
        if local:
            self._resolver.python_local_names[caller_qn] = local
        else:
            self._resolver.python_local_names.pop(caller_qn, None)
        # A receiver the body assigns anew keeps `self.m()` off the exact
        # enclosing-class answer (CodeRabbit, PR #2908).
        rebound = (
            python_inference.rebound_receivers(caller_node)
            if caller_node.type in _PY_LOCAL_SCOPE_CALLERS
            else frozenset()
        )
        if rebound:
            self._resolver.python_rebound_receivers[caller_qn] = rebound
        else:
            self._resolver.python_rebound_receivers.pop(caller_qn, None)
        # The method's bound receiver, if any: a static method binds none,
        # and `cls` in `def run(self, cls)` is a plain parameter.
        # Where a nested def or lambda takes a parameter of its name, the
        # receiver is that parameter instead (`(lambda self: self.name)`).
        if receiver := bound_receiver(caller_node):
            self._resolver.python_bound_receivers[caller_qn] = receiver
            hidden = receiver_hidden_spans(caller_node, receiver)
        else:
            self._resolver.python_bound_receivers.pop(caller_qn, None)
            hidden = ()
        if hidden:
            self._resolver.python_hidden_receiver_spans[caller_qn] = hidden
        else:
            self._resolver.python_hidden_receiver_spans.pop(caller_qn, None)
        self._record_python_name_typed_params(caller_node, caller_qn, module_qn)

    def _record_python_name_typed_params(
        self, caller_node: Node, caller_qn: str, module_qn: str
    ) -> None:
        # Parameters whose class only their name spells: a call through one
        # is labelled heuristic (issue #2608).
        python_inference = self._resolver.type_inference.python_type_inference
        guessed = python_inference.name_typed_parameters(caller_node, module_qn)
        if guessed:
            self._resolver.python_name_typed_params[caller_qn] = frozenset(guessed)
        else:
            self._resolver.python_name_typed_params.pop(caller_qn, None)

    def _record_js_parameter_names(self, caller_node: Node, caller_qn: str) -> None:
        # A parameter hides the file-wide import or module function of its
        # name for the whole body, so `function run(pad) { pad("x") }` calls
        # the argument, not the `pad` the file imports (#3252 review). Every
        # name a parameter binds counts (`{ pad }`, `pad = f`, `...pad`), and
        # so does an enclosing function's parameter, which a nested function
        # captures: `function run(pad) { function go() { pad() } }`.
        names: set[str] = set()
        scope: Node | None = caller_node
        while scope is not None:
            if scope.type in cs.JS_TS_FUNCTION_NODES:
                names.update(_js_param_names(scope))
            scope = scope.parent
        params = frozenset(names)
        if params:
            self._resolver.js_parameter_names[caller_qn] = params
        else:
            self._resolver.js_parameter_names.pop(caller_qn, None)

    def _record_go_local_names(
        self, caller_node: Node, caller_qn: str, caller_type: str
    ) -> None:
        # A file's package-level names cannot collide with its functions'
        # (the compiler rejects it), so only a function or method binds
        # names a bare call might mean instead of the package's (#2571),
        # and only where each is in scope (#2616 review).
        scopes = (
            {}
            if caller_type == cs.NodeLabel.MODULE
            else go_utils.local_binding_scopes(caller_node)
        )
        if scopes:
            self._resolver.go_local_scopes[caller_qn] = scopes
        else:
            self._resolver.go_local_scopes.pop(caller_qn, None)

    def _record_cpp_local_names(
        self, caller_node: Node, caller_qn: str, caller_type: str
    ) -> None:
        # Only a member function's bare call can find a base's member, and a
        # parameter or local of that name hides it where in scope (PR #2948).
        # The class's fields are left out: that walk also meets the
        # parameters of the class's other member declarations.
        scopes: dict[str, list[tuple[int, int]]] = {}
        if caller_node.type == cs.TS_CPP_LAMBDA_EXPRESSION and (
            body := caller_node.child_by_field_name(cs.FIELD_BODY)
        ):
            for name in cpp_utils.cpp_enclosing_function_value_names(body):
                scopes.setdefault(name, []).append((body.start_byte, body.end_byte))
        if (
            caller_type == cs.NodeLabel.METHOD
            or caller_node.type == cs.TS_CPP_LAMBDA_EXPRESSION
        ):
            engine = CppTypeInferenceEngine()
            for start, end, name, _ in engine.declaration_scopes(
                caller_node, fields=False
            ):
                scopes.setdefault(name, []).append((start, end))
            for start, end, name in (
                *engine.range_for_bindings(caller_node),
                *engine.structured_bindings(caller_node),
                *engine.using_declarations(caller_node),
            ):
                scopes.setdefault(name, []).append((start, end))
        if scopes:
            self._resolver.cpp_local_scopes[caller_qn] = {
                name: tuple(spans) for name, spans in scopes.items()
            }
        else:
            self._resolver.cpp_local_scopes.pop(caller_qn, None)

    def _record_js_local_names(self, caller_node: Node, caller_qn: str) -> None:
        # What the caller and each function around it introduce: `api.run()`
        # on a parameter or local named `api` is that value's, never the
        # module's or an import's object literal (#2763 review).
        intros = (
            _js_enclosing_introductions(caller_node)
            if self._resolver.function_registry.has_object_bindings()
            else {}
        )
        if intros:
            self._resolver.js_local_scopes[caller_qn] = intros
        else:
            self._resolver.js_local_scopes.pop(caller_qn, None)

    def _record_caller_flow_params(
        self,
        caller_node: Node,
        caller_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        class_context: str | None,
        local_var_types: dict[str, str] | None,
    ) -> frozenset[str]:
        caller_params: frozenset[str] = frozenset()
        ordered_params: list[str] | None = None
        if language == cs.SupportedLanguage.PYTHON:
            ordered_params = python_parameter_names(caller_node)
        elif language == cs.SupportedLanguage.GO:
            ordered_params = go_parameter_names(caller_node)
        elif language in _JS_TS_LANGUAGES:
            ordered_params = js_ts_parameter_names(caller_node)
        elif language in _C_FAMILY_LANGUAGES:
            ordered_params = cpp_parameter_names(caller_node)
        if ordered_params is not None:
            # Every flow-traced language records its callable params and the
            # closures it returns, so a later `x = factory(); x(cb)` alias call can
            # flow cb into the returned closure regardless of source language.
            self._flow_param_names[caller_qn] = ordered_params
            self._flow_bucket.param_callers.add(caller_qn)
            caller_params = frozenset(ordered_params)
            self._record_param_invocations(caller_node, caller_qn, module_qn, language)
            self._collect_returned_callables(
                caller_node,
                caller_qn,
                module_qn,
                local_var_types,
                class_context,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
                language,
            )
        return caller_params

    def _ingest_caller_property_reads(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        class_context: str | None,
        local_var_types: dict[str, str] | None,
    ) -> None:
        # Runs independently of call_nodes: a getter access is an attribute, not
        # a call, so callers that read a property but make no other call must
        # still reach this pass before the early return below.
        if language == cs.SupportedLanguage.PYTHON and (
            prop_names := self._resolver.function_registry.property_names()
        ):
            self._ingest_property_accesses(
                caller_node,
                caller_spec,
                caller_qn,
                module_qn,
                local_var_types,
                class_context,
                queries[language][cs.QUERY_CONFIG],
                prop_names,
            )

        # Same need as the Python pass above, C# shape: a property getter
        # access is a member_access_expression (usually in RECEIVER position),
        # never an invocation, so callers that only READ a property emit no
        # edge to it and dead-code flags it (Polly's Context.WrappedDictionary,
        # ResiliencePipeline<T>.Pipeline).
        if language == cs.SupportedLanguage.CSHARP and (
            csharp_prop_names := self._resolver.function_registry.property_names()
        ):
            self._ingest_csharp_property_reads(
                caller_node,
                caller_spec,
                caller_qn,
                module_qn,
                local_var_types,
                queries[language][cs.QUERY_CONFIG],
                csharp_prop_names,
            )

        # Same need again, Dart shape (issue #869): a getter access is a bare
        # identifier or a member selector, never an invocation, so callers
        # that only READ a getter emit nothing and dead-code flags it
        # (wonderous' _enableVideo/startYr family).
        if language == cs.SupportedLanguage.DART and (
            dart_prop_names := self._resolver.function_registry.property_names()
            | self._resolver.function_registry.setter_names()
        ):
            self._ingest_dart_accesses(
                caller_node,
                caller_spec,
                caller_qn,
                module_qn,
                local_var_types,
                class_context,
                queries[language][cs.QUERY_CONFIG],
                dart_prop_names,
            )

        # Same need again, JS/TS shape (issue #984): a getter read is a
        # member_expression (`this.relation`, `loadMap.mainLoadMapItem`), never
        # an invocation. The return/assignment reference passes only inspect the
        # direct value, so a getter read nested in a ternary, member chain, `if`
        # condition, or binary expression emitted nothing and dead-code flagged
        # it (TypeORM's JoinAttribute.relation, LoadMap.mainLoadMapItem).
        if language in _JS_TS_LANGUAGES and (
            self._resolver.function_registry.property_names()
            or self._resolver.function_registry.setter_names()
        ):
            self._ingest_js_ts_getter_reads(
                caller_node,
                caller_spec,
                module_qn,
                local_var_types,
                class_context,
                queries[language][cs.QUERY_CONFIG],
            )

    def _ingest_caller_references(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        caller_type: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        class_context: str | None,
        local_var_types: dict[str, str] | None,
    ) -> None:
        # Operator syntax (k in r, r[k], r[k]=v, len(r)) dispatches to dunder
        # methods; emit those edges when the operand is a first-party type.
        if language == cs.SupportedLanguage.PYTHON:
            self._ingest_operator_dispatch_calls(
                caller_node, caller_spec, module_qn, local_var_types
            )
        if language in _JS_TS_LANGUAGES or language in (
            cs.SupportedLanguage.PYTHON,
            cs.SupportedLanguage.GO,
            cs.SupportedLanguage.PHP,
            cs.SupportedLanguage.CSHARP,
            cs.SupportedLanguage.RUST,
        ):
            # A PHP closure is registered, but it gets no caller pass. Keep
            # walking through it so a function stored inside it is still
            # referenced from the enclosing method (issue #3117).
            boundaries = self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG])
            if language == cs.SupportedLanguage.PHP:
                boundaries = frozenset(boundaries - cs.PHP_CLOSURES)
            self._ingest_assignment_function_references(
                caller_node,
                caller_spec,
                module_qn,
                local_var_types,
                class_context,
                boundaries,
                caller_qn,
                language=language,
            )
        if language == cs.SupportedLanguage.PHP:
            php_references.ingest_php_callable_values(
                self, caller_node, caller_spec, class_context
            )
        if language in _JS_TS_LANGUAGES:
            self._ingest_jsx_component_references(
                caller_node,
                caller_spec,
                module_qn,
                local_var_types,
                class_context,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
                caller_qn,
                language,
            )
        if language in _JS_TS_LANGUAGES or language == cs.SupportedLanguage.PYTHON:
            # A DEFAULT PARAMETER value naming a function (`useStore(api,
            # selector = identity as any)`, zustand; Python's
            # `def run(self, conv=_via_default)`, issue #2838) references it:
            # the default is invoked through the parameter when the caller
            # omits the argument, never by a visible call.
            self._ingest_default_param_references(
                caller_node,
                caller_spec,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language,
            )
        # A function handed back bare (`return defaultUsageFunc`) is a first-class
        # value invoked by whoever receives it, never by a visible call; Go leans
        # on this for factories/getters (cobra's getUsageFunc), Python on returned
        # bound methods (django GEOSCoordSeq `return self._get_point_2d`). A Lua
        # closure owns its body's calls, so its factory needs the edge too; what
        # a chunk returns is its API, which nothing in the file uses.
        # Reference it so the returned function is reachable. These languages share
        # the `return_statement` node type, and the emit path resolves bare names
        # and self-attributes alike.
        if (
            language in _JS_TS_LANGUAGES
            or language
            in (
                cs.SupportedLanguage.GO,
                cs.SupportedLanguage.PYTHON,
            )
            or (
                language == cs.SupportedLanguage.LUA
                and caller_type != cs.NodeLabel.MODULE
            )
        ):
            self._ingest_returned_function_references(
                caller_node,
                caller_spec,
                module_qn,
                local_var_types,
                class_context,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
                caller_qn,
                language,
            )
        # Dispatch-table handler references, for every flow language. Module-scope
        # literals are scanned explicitly in process_calls_in_file (before the
        # no-calls early return), so only nested scopes here.
        if (
            language == cs.SupportedLanguage.PYTHON or language in _JS_TS_LANGUAGES
        ) and caller_type != cs.NodeLabel.MODULE:
            self._ingest_collection_function_references(
                caller_node,
                caller_spec,
                module_qn,
                local_var_types,
                class_context,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
                language,
            )
        self._ingest_compiled_caller_references(
            caller_node,
            caller_spec,
            caller_qn,
            caller_type,
            module_qn,
            language,
            queries,
            class_context,
            local_var_types,
        )

    def _ingest_compiled_caller_references(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        caller_type: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        class_context: str | None,
        local_var_types: dict[str, str] | None,
    ) -> None:
        # The Go, C, C++ and Dart reference passes: composite-literal and
        # function-value references, and constructor calls no call expression
        # spells out.
        if language == cs.SupportedLanguage.GO and caller_type != cs.NodeLabel.MODULE:
            self._ingest_go_composite_function_references(
                caller_node,
                caller_spec,
                module_qn,
                local_var_types,
                class_context,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
                language,
            )
            self._ingest_go_composite_literal_instantiations(
                caller_node,
                caller_spec,
                module_qn,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
            )
        if language in _C_FAMILY_LANGUAGES and caller_type != cs.NodeLabel.MODULE:
            self._ingest_c_function_value_references(
                caller_node,
                caller_spec,
                module_qn,
                self._flow_scope_boundaries(queries[language][cs.QUERY_CONFIG]),
                cpp=language == cs.SupportedLanguage.CPP,
                class_context=class_context,
            )
        if language == cs.SupportedLanguage.CPP:
            self._ingest_cpp_braced_return_instantiations(
                caller_node, caller_spec, caller_qn, module_qn
            )
            self._ingest_cpp_member_init_ctor_calls(caller_node, caller_spec, module_qn)
            self._ingest_cpp_implicit_base_lifecycle_calls(
                caller_node, caller_spec, caller_qn, module_qn
            )
            self._ingest_cpp_declaration_ctor_calls(caller_node, caller_spec, module_qn)
        if language == cs.SupportedLanguage.DART:
            self._ingest_dart_tearoffs(
                caller_node, caller_spec, module_qn, local_var_types, class_context
            )
            if class_context:
                self._ingest_dart_constructor_delegations(
                    caller_node, caller_spec, class_context, module_qn
                )

    @_site_scoped
    def _ingest_dart_tearoffs(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
    ) -> None:
        registry = self._resolver.function_registry
        for site, name in self._dart_open_tearoffs(caller_node, caller_spec):
            own = class_context is not None and cs.SEPARATOR_DOT not in name
            resolved = self._resolver.resolve_function_call(
                name,
                module_qn,
                local_var_types,
                class_context,
                caller_spec[2],
                cs.SupportedLanguage.DART,
                call_point=site.start_byte,
                require_bound_receiver=True,
                receiver=cs.CallReceiver.SELF if own else cs.CallReceiver.OTHER,
            )
            if not resolved:
                continue
            kind, target = resolved
            if (
                kind not in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
                or target not in registry
                or self._is_accessor_variant(target)
            ):
                continue
            self._site_node = site
            self._emit_callback_targets(
                caller_spec,
                kind,
                target,
                cs.RelationshipType.REFERENCES,
                self._emit_rel,
                module_qn,
                cs.SupportedLanguage.DART,
            )

    def _dart_tearoff_shadows(
        self, caller_node: Node, body: Node | None, caller_spec: tuple[str, str, str]
    ) -> dict[str, list[tuple[int, int]]]:
        spans = self._dart_shadow_spans(
            caller_node,
            body or caller_node,
            skip_owned_members=caller_spec[0] == cs.NodeLabel.MODULE,
        )
        if (wrapper := caller_node.parent) and dart_utils.dart_constructor_clauses(
            caller_node
        ):
            # A constructor's parameters are in scope in its initializers too,
            # which its body does not hold.
            for name, found in self._dart_shadow_spans(caller_node, wrapper).items():
                spans.setdefault(name, []).extend(found)
            for name in dart_utils.dart_super_parameter_names(caller_node):
                spans.setdefault(name, []).append(
                    (wrapper.start_byte, wrapper.end_byte)
                )
        return spans

    @_site_scoped
    def _ingest_dart_constructor_delegations(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        class_qn: str,
        module_qn: str,
    ) -> None:
        # `: this(...)` and `: super(...)` run another constructor without
        # any call node, so a constructor reached only through a redirect or
        # a subclass's super initializer reported dead (issue #2482). An
        # unnamed constructor is registered under its class's simple name.
        resolver = self._resolver
        registry = resolver.function_registry
        constructors = resolver.type_inference.dart_constructor_qns
        for delegation in dart_utils.dart_constructor_delegations(caller_node):
            owner_qn = class_qn
            if delegation.to_super:
                # `super` is the `extends` class ONLY, as written in this
                # file: a `with` mixin's same-named METHOD, an `implements`
                # interface's constructor, or anything at all for a class
                # with no `extends` is never what runs (Greptile, PR #2804).
                written = dart_utils.dart_superclass_type(caller_node)
                if written is None:
                    continue
                owner_qn = resolver._follow_reexports(
                    resolver.resolve_dart_written_type(written, module_qn)
                )
            simple = qn_markers.strip_dup_marker(
                owner_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            )
            target_qn = f"{owner_qn}{cs.SEPARATOR_DOT}{delegation.name or simple}"
            if (
                registry.get(target_qn) != NodeType.METHOD
                or target_qn not in constructors
            ):
                continue
            self._site_node = delegation.site
            self._resolution = cs.EdgeResolution.EXACT
            self._emit_rel(
                caller_spec,
                cs.RelationshipType.CALLS,
                (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target_qn),
            )

    def _call_scan_context(
        self,
        caller_node: Node,
        caller_qn: str,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        class_context: str | None,
        call_name_cache: dict[int, str | None] | None,
        local_var_types: dict[str, str] | None,
        span_bindings: list[tuple[int, int, str, str]],
        caller_params: frozenset[str],
    ) -> _CallScanContext:
        is_java = language == cs.SupportedLanguage.JAVA
        is_csharp = language == cs.SupportedLanguage.CSHARP
        is_js_ts = language in _JS_TS_LANGUAGES
        is_cpp = language == cs.SupportedLanguage.CPP
        # Template type-parameter names in scope at this caller (`template<typename
        # SAX>` -> {"SAX"}): a receiver typed to one has no concrete type here, so the
        # dispatch fan-out treats it like an untyped receiver rather than an external.
        cpp_template_params = (
            self._resolver.type_inference.cpp_type_inference.collect_template_param_names(
                caller_node
            )
            if is_cpp
            else frozenset()
        )
        resolver = self._resolver
        resolve_func = resolver.resolve_function_call
        resolve_builtin = resolver.resolve_builtin_call if is_js_ts else None
        resolve_cpp_op = resolver.resolve_cpp_operator_call if is_cpp else None
        is_python = language == cs.SupportedLanguage.PYTHON
        # Languages with interprocedural callable-parameter flow enabled: a
        # callback passed to a first-party function whose parameter is invoked
        # (directly or in a nested closure) is traced to the concrete callback.
        is_flow_lang = (
            is_python
            or language == cs.SupportedLanguage.GO
            or language in _JS_TS_LANGUAGES
            or language in _C_FAMILY_LANGUAGES
        )
        # C# and Dart get the argument-REFERENCE half only (a method group or
        # tear-off passed as an argument keeps its target reachable, Polly's
        # EmptyHandler family, Flutter's `onPressed: _handleTap` callbacks)
        # without the interprocedural callable-param flow, which is untuned
        # for them.
        is_arg_ref_lang = is_flow_lang or language in _ARG_REF_ONLY_LANGUAGES
        return _CallScanContext(
            caller_node=caller_node,
            caller_qn=caller_qn,
            caller_spec=caller_spec,
            module_qn=module_qn,
            language=language,
            queries=queries,
            class_context=class_context,
            call_name_cache=call_name_cache,
            local_var_types=local_var_types,
            span_bindings=span_bindings,
            caller_params=caller_params,
            is_java=is_java,
            is_csharp=is_csharp,
            is_js_ts=is_js_ts,
            is_cpp=is_cpp,
            is_python=is_python,
            is_flow_lang=is_flow_lang,
            is_arg_ref_lang=is_arg_ref_lang,
            cpp_template_params=cpp_template_params,
            resolve_func=resolve_func,
            resolve_builtin=resolve_builtin,
            resolve_cpp_op=resolve_cpp_op,
            ensure_rel=self._emit_rel,
        )

    def _ingest_operator(self, ctx: _CallScanContext, node: Node) -> bool:
        """Consume operator syntax even when it invokes no method.

        Built-in and unresolved operations must never fall through to a
        project-wide guess by the symbol's method name.
        """
        if ctx.language == cs.SupportedLanguage.SCALA and node.type in (
            cs.TS_SCALA_INFIX_EXPRESSION,
            cs.TS_SCALA_CALL_EXPRESSION,
        ):
            return self._ingest_scala_operator(ctx, node)
        if ctx.is_cpp and node.type == cs.TS_CPP_SUBSCRIPT_EXPRESSION:
            name = cs.CPP_OPERATOR_SUBSCRIPT_NAME
            method = self._cpp_subscript_operator(ctx, node)
        elif ctx.is_csharp and node.type in cs.CSHARP_OPERATOR_EXPRESSIONS:
            engine = self._resolver.type_inference.csharp_type_inference
            target = engine.operator_target(
                node, ctx.module_qn, ctx.local_var_types or {}, ctx.caller_qn
            )
            name = (target or "").rpartition(cs.SEPARATOR_DOT)[2]
            method = (cs.NodeLabel.METHOD, target) if target else None
        elif (
            ctx.language == cs.SupportedLanguage.RUST
            and node.type in cs.RS_OPERATOR_EXPRESSIONS
        ):
            name, method = self._rust_operator(ctx, node)
        else:
            return False
        if method:
            self._ingest_resolved_call(ctx, node, name, method)
        return True

    def _cpp_subscript_operator(
        self, ctx: _CallScanContext, node: Node
    ) -> tuple[str, str] | None:
        argument = node.child_by_field_name(cs.TS_FIELD_ARGUMENT)
        owner = self._cpp_operand_class(ctx, argument, ctx.local_var_types)
        if not owner:
            return None
        return self._resolver.cpp_member_operator(cs.CPP_OPERATOR_SUBSCRIPT_NAME, owner)

    def _rust_operator(
        self, ctx: _CallScanContext, node: Node
    ) -> tuple[str, tuple[str, str] | None]:
        """The method name a Rust operator stands for, and what it calls."""
        operator = rs_utils.operator_receiver(node)
        if operator is None:
            return "", None
        receiver, trait, method_name = operator
        local = self._call_var_types_for_node(ctx, node, receiver) or {}
        if not (typed := local.get(receiver)):
            return method_name, None
        return method_name, self._resolver.rust_operator_method(
            typed,
            trait,
            method_name,
            ctx.module_qn,
            node.child_by_field_name(cs.FIELD_RIGHT),
        )

    def _ingest_lua_closure_call(self, ctx: _CallScanContext, call_node: Node) -> bool:
        """Bind `(function() ... end)()` to the closure it runs."""
        if (
            ctx.language != cs.SupportedLanguage.LUA
            or (closure := lua_utils.called_closure(call_node)) is None
            or (owner := self._recorded_caller(closure, ctx.module_qn)) is None
        ):
            return False
        self._emit_callee_target(ctx, owner.label, owner.qualified_name)
        self._reference_arguments(ctx, call_node)
        return True

    def _ingest_nameless_call(self, ctx: _CallScanContext, call_node: Node) -> bool:
        """Bind a call the name lookup must not see; True when it was bound."""
        if ctx.is_java and call_node.type == cs.TS_JAVA_METHOD_REFERENCE:
            self._ingest_java_method_reference(ctx, call_node)
            return True
        # `new self` has no name field, and `self::m()` is not a bare method.
        # Handled here so the trie never binds the keyword (issue #3117).
        if not php_references.ingest_php_call(self, ctx, call_node):
            return False
        # Only the name lookup is replaced. A closure handed to
        # `self::accept(...)` or `new static(...)` still reaches the callee,
        # so the argument scan of issue #2925 runs as for any call.
        self._ingest_argument_function_references(
            call_node,
            ctx.caller_spec,
            ctx.module_qn,
            ctx.local_var_types,
            ctx.class_context,
            ctx.resolve_func,
            ctx.ensure_rel,
            ctx.caller_qn,
            ctx.language,
        )
        return True

    def _ingest_compiler_call(self, ctx: _CallScanContext, call_node: Node) -> bool:
        """Link a C or C++ call to the definition the compiler selected for it."""
        if ctx.language not in _C_FAMILY_LANGUAGES:
            return False
        site = cpp_calls.extent(call_node)
        constructed = self._cpp_sites.constructions.get(site)
        binding = constructed or self._cpp_sites.direct.get(site)
        if binding is None:
            return False
        if (target := binding.target) is None:
            # A function from outside the repository can still keep what it is
            # handed: `subscribe(callback)`.
            self._reference_arguments(ctx, call_node)
            return True
        owner, _, own_name = target[1].rpartition(cs.SEPARATOR_DOT)
        if constructed:
            # `X(1)` and `new X(1)` name the class, and the written name can
            # reach another one of the caller's own. The constructor is picked
            # further down.
            target = (cs.NodeLabel.CLASS, owner)
        name = self._scan_call_name(ctx, call_node) or own_name
        self._ingest_resolved_call(ctx, call_node, name, target)
        return True

    def _ingest_pointer_call(self, ctx: _CallScanContext, call_node: Node) -> bool:
        """Link a C or C++ call through a function pointer to its targets."""
        if (
            ctx.language not in _C_FAMILY_LANGUAGES
            or call_node.type != cs.TS_CPP_CALL_EXPRESSION
        ):
            return False
        targets = self._pointer_calls.targets.get(
            (ctx.module_qn, call_node.start_byte, call_node.end_byte)
        )
        if not targets:
            return False
        self._resolution = cs.HeuristicKind.POINTER
        row, col = call_node.start_point
        for target in targets:
            self._pointer_calls.dispatched.add((ctx.caller_qn, target, row + 1, col))
            self._emit_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, target),
            )
        if ctx.is_cpp:
            # What the call passes on is referenced as in any other call.
            self._reference_arguments(ctx, call_node)
        return True

    def _ingest_unnamed_callee(self, ctx: _CallScanContext, call_node: Node) -> None:
        # A callee that is itself a call (`wraps(view_func)(_view_wrapper)`)
        # or otherwise yields no name still consumes its arguments through
        # whatever callable it produced; reference first-party functions
        # passed to it or dead-code flags every django-style view
        # decorator wrapper.
        if ctx.is_arg_ref_lang:
            self._reference_arguments(ctx, call_node, ctx.py_caller)
        self._record_python_chained_call(ctx, call_node)

    def _ingest_functor_call(self, ctx: _CallScanContext, call_node: Node) -> bool:
        # `enter_state(n)` on a functor local, `Cmp{}(a, b)` on a temporary:
        # a call on an object of class type runs that type's operator(),
        # which no name lookup of the callee text reaches (issue #2555).
        if call_node.type != cs.TS_CPP_CALL_EXPRESSION:
            return False
        callee = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        functor = callee and self._cpp_functor_operator(
            callee, ctx.module_qn, ctx.local_var_types
        )
        if not functor:
            return False
        self._ingest_resolved_call(ctx, call_node, cs.CPP_OPERATOR_CALL_NAME, functor)
        return True

    def _reference_arguments(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        caller_node: Node | None = None,
    ) -> None:
        self._ingest_argument_function_references(
            call_node,
            ctx.caller_spec,
            ctx.module_qn,
            ctx.local_var_types,
            ctx.class_context,
            ctx.resolve_func,
            ctx.ensure_rel,
            ctx.caller_qn,
            ctx.language,
            caller_node=caller_node,
        )

    def _ingest_call_node(self, ctx: _CallScanContext, call_node: Node) -> None:
        if _exceeds_receiver_chain_cap(call_node):
            # Left unresolved: resolving it would re-read the whole chain.
            return
        self._site_node = call_node
        self._resolution = cs.EdgeResolution.EXACT
        # A callee bound by a language frontend (Jedi, the Java and C#
        # engines, the Go frontend, a typed C++ operator) never enters
        # resolve_function_call, which is where the resolver resets its
        # verdict; without this reset such an edge would inherit the
        # label the previous call node left behind (issue #1526).
        self._resolver.last_verdict = cs.EdgeResolution.EXACT
        self._resolver.last_bound_member = None
        if self._ingest_call_without_name(ctx, call_node):
            return
        call_name = self._scan_call_name(ctx, call_node)
        # A declared dispatcher (`callSp('usp_x')`) names its real callee in
        # a string, which no parser resolves as a call: without this the
        # edge stops at the dispatcher and the routine looks unreachable.
        # The dispatcher's own edge still emits below; this only ADDS the
        # one the syntax hides.
        if self._string_call_specs and call_name:
            self._emit_string_call_edges(ctx, call_node, call_name)
        if ctx.is_cpp and self._ingest_functor_call(ctx, call_node):
            return
        # An inline function ARGUMENT is handed to the callee regardless of
        # whether the callee resolves: an external/param callee
        # (`create((set) => ...)` passing `set((state) => ...)`, zustand) or a
        # cast-wrapped one (`;(set as NamedSet)((state) => reducer(...))`)
        # still consumes it. Reference each inline arg from this scope, BEFORE
        # the no-name bail (a cast-wrapped callee yields no call name).
        # Registry-guarded and idempotent with the callable-params path.
        if ctx.is_js_ts and call_node.type == cs.TS_CALL_EXPRESSION:
            call_name = self._ingest_js_call_site(ctx, call_node, call_name)
        if self._ingest_frontend_call(ctx, call_node, call_name):
            return
        if ctx.is_js_ts and self._ingest_dynamic_import_call(ctx, call_node, call_name):
            return
        self._ingest_call_by_name(ctx, call_node, call_name)

    def _ingest_call_without_name(self, ctx: _CallScanContext, call_node: Node) -> bool:
        """The calls whose target no written callee name decides."""
        if (
            self._ingest_compiler_call(ctx, call_node)
            or self._ingest_pointer_call(ctx, call_node)
            or self._ingest_semanticdb_call(ctx, call_node)
            or self._ingest_operator(ctx, call_node)
            or self._ingest_nameless_call(ctx, call_node)
            or self._ingest_lua_closure_call(ctx, call_node)
        ):
            return True
        if (
            ctx.language == cs.SupportedLanguage.SCALA
            and call_node.type == cs.TS_SCALA_FIELD_EXPRESSION
        ):
            self._ingest_scala_selection(ctx, call_node)
            return True
        return False

    def _ingest_frontend_call(
        self, ctx: _CallScanContext, call_node: Node, call_name: str | None
    ) -> bool:
        """Take the answer an opt-in compiler frontend has for this call."""
        answer = self._frontend_answer(ctx, call_node)
        if answer is None:
            return False
        target = answer.target
        if target is None:
            # Keep callback references, but an external proof rules
            # out the unresolved this.method() fallback.
            self._ingest_unresolved_call(ctx, call_node, "")
            return True
        self._ingest_ts_member_call(ctx, call_node, call_name or target[1], True)
        if answer.placed:
            # Not every method of the name: another trait can give the
            # type one too (PR #4237 review).
            self._resolver.last_bound_member = target[1]
        self._ingest_resolved_call(ctx, call_node, call_name or target[1], target)
        # A prototype assignment may register both a method and a
        # named function at exactly this declaration.
        if ctx.is_js_ts and call_name and cs.SEPARATOR_DOT in call_name:
            self._emit_js_member_twins(ctx, target[1])
            self._emit_ts_runtime_member(ctx, call_node, target[1])
        return True

    def _frontend_answer(
        self, ctx: _CallScanContext, call_node: Node
    ) -> _FrontendAnswer | None:
        imports = self._resolver.import_processor
        if ctx.language == cs.SupportedLanguage.LUA:
            inference = self._resolver.type_inference.lua_type_inference
            lua = inference.annotated_call(ctx.module_qn, call_node)
            return _FrontendAnswer(lua.target, lua.placed) if lua else None
        if ctx.is_js_ts:
            found = imports.ts_bindings.call(ctx.module_qn, call_node)
        elif ctx.language == cs.SupportedLanguage.DART:
            found = imports.dart_analyzer.call(ctx.module_qn, call_node)
        elif ctx.language == cs.SupportedLanguage.RUST:
            found = imports.rust_scip.call(ctx.module_qn, call_node)
        else:
            return None
        return _FrontendAnswer(found.target, True) if found is not None else None

    def _ingest_call_by_name(
        self, ctx: _CallScanContext, call_node: Node, call_name: str | None
    ) -> None:
        if not call_name:
            self._ingest_unnamed_callee(ctx, call_node)
        elif ctx.language == cs.SupportedLanguage.SQL:
            self._ingest_sql_routine_call(ctx, call_name)
        elif (
            ctx.language != cs.SupportedLanguage.RUST
            or not self._ingest_rust_associated_call(ctx, call_node, call_name)
        ):
            self._ingest_named_call(ctx, call_node, call_name)

    def _ingest_rust_associated_call(
        self, ctx: _CallScanContext, node: Node, call_name: str
    ) -> bool:
        if not (path := rs_utils.associated_call(node, call_name)):
            return False
        if ctx.rust_bounds is None:
            inference = self._resolver.type_inference.rust_type_inference
            ctx.rust_bounds = inference.collect_generic_bounds(ctx.caller_node)
        targets = self._resolver.rust_associated_targets(
            *path, ctx.rust_bounds, ctx.module_qn, ctx.caller_qn, ctx.class_context
        )
        if targets is None:
            return False
        if len(targets) > 1:
            self._resolution = cs.EdgeResolution.OVERLOAD
        for target in targets:
            self._emit_callee_target(ctx, cs.NodeLabel.METHOD, target)
        return True

    def _ingest_sql_routine_call(self, ctx: _CallScanContext, call_name: str) -> None:
        self._link_sql_routine(ctx.module_qn, ctx.caller_spec, call_name)

    def _link_sql_routine(
        self,
        module_qn: str,
        caller_spec: tuple[str, str, str],
        call_name: str,
        site: PropertyDict | None = None,
    ) -> None:
        # A SQL routine call has no receiver, import or type to resolve
        # through. The generic resolver reads `billing.fee` as a receiver and
        # a method, drops the receiver and binds `fee` by bare name, so a
        # schema-qualified call landed on whichever schema's `fee` came first.
        #
        # The name is recorded as a waiter even when it resolves: with no
        # imports its target set stays open, and a routine of that name added
        # in ANOTHER file (a second schema for `fee`, a second `billing.fee`
        # overload) is one more target a clean index links. No edge leads from
        # that file to this caller, so only the waiter list (issue #1568) can
        # send it back for a re-parse. The whole normalized name is recorded:
        # `billing.fee` waits on that routine only, never on `audit.fee`.
        self._note_unresolved(module_qn, call_name)
        targets = self._resolver.sql_routine_targets(call_name)
        if not targets:
            # A builtin (`count`, `now`) or a routine no indexed file defines.
            return
        if len({qn_markers.natural_qn(qn) for qn in targets}) > 1:
            # Several routines answer to the name: other schemas for an
            # unqualified one, other files defining a qualified one.
            self._resolution = cs.HeuristicKind.SCHEMA_FAN_OUT
            site = {**(site or {}), cs.KEY_CANDIDATES: len(targets)}
        elif len(targets) > 1:
            # One routine with overloads the call site's types would choose.
            self._resolution = cs.EdgeResolution.OVERLOAD
        for target_qn in targets:
            self._emit_rel(
                caller_spec,
                cs.RelationshipType.CALLS,
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, target_qn),
                site,
            )

    def _scan_call_name(self, ctx: _CallScanContext, call_node: Node) -> str | None:
        cache = ctx.call_name_cache
        if cache is None:
            return self._read_call_name(ctx, call_node)
        node_id = id(call_node)
        if node_id not in cache:
            cache[node_id] = self._read_call_name(ctx, call_node)
        return cache[node_id]

    def _read_call_name(self, ctx: _CallScanContext, call_node: Node) -> str | None:
        call_name = self._get_call_target_name(call_node, ctx.language)
        if not call_name and ctx.is_python:
            return self._python_parameterized_name(ctx, call_node) or call_name
        if ctx.language == cs.SupportedLanguage.DART:
            return call_name or _dart_element_call_name(call_node) or call_name
        if call_name is not None and ctx.is_js_ts:
            return self._ts_utility_cast_call_name(ctx, call_node, call_name)
        if (
            call_name is None
            and ctx.is_csharp
            and call_node.type == cs.TS_CSHARP_IMPLICIT_OBJECT_CREATION_EXPRESSION
        ):
            return self._csharp_argument_target_name(ctx, call_node)
        return call_name

    def _python_parameterized_name(
        self, ctx: _CallScanContext, call_node: Node
    ) -> str | None:
        # `Box[Widget](...)` constructs the generic class `Box`.
        func = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None or func.type != cs.TS_PY_SUBSCRIPT:
            return None
        spelling = safe_decode_text(func)
        reader = generic_receivers.Reader(ctx.module_qn)
        if not spelling or not self._generic_types.receiver(spelling, reader):
            return None
        base = func.child_by_field_name(cs.FIELD_VALUE)
        return safe_decode_text(base) if base else None

    def _ts_utility_cast_call_name(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> str:
        # `(s as Readonly<Service>).handle()` calls `Service.handle`: the
        # member-preserving utilities keep their argument's members. A
        # `Readonly` the module declares, aliases or imports is that type
        # instead, as `_ts_generic_declaration` reads it (CodeRabbit, PR #2959).
        head = call_name.partition(cs.SEPARATOR_DOT)[0]
        if head not in cs.TS_MEMBER_PRESERVING_UTILITY_TYPES:
            return call_name
        member = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if member is None or member.type != cs.TS_MEMBER_EXPRESSION:
            return call_name
        if (cast := _ts_cast_target(member)) is None:
            return call_name
        target, method = cast
        if (target := self._ts_peel_utility_types(ctx, target)) is None:
            return call_name
        type_name = _ts_named_type_text(target)
        if type_name is None or _ts_names_scoped_type(
            target, type_name.partition(cs.SEPARATOR_DOT)[0]
        ):
            return call_name
        return f"{type_name}{cs.SEPARATOR_DOT}{method}"

    def _ts_peel_utility_types(
        self, ctx: _CallScanContext, target: Node
    ) -> Node | None:
        # The type a cast's member-preserving utilities wrap (`Service` in
        # `Readonly<Partial<Service>>`), or None when one is given no type.
        while target.type == cs.TS_GENERIC_TYPE:
            name = _ts_named_type_text(target)
            if name is None or name not in cs.TS_MEMBER_PRESERVING_UTILITY_TYPES:
                break
            arguments = target.child_by_field_name(cs.TS_FIELD_TYPE_ARGUMENTS)
            # Any declaration of the name in scope, a function's own `class
            # Readonly<T>` or a type parameter included, is not the utility
            # (Greptile, PR #2959).
            if (
                self._ts_lexical_type(target, name) is not None
                or self._ts_type_name_declaration(
                    name, target, ctx.module_qn, arguments
                )
                is not None
            ):
                break
            first = next(iter(arguments.named_children), None) if arguments else None
            if first is None:
                return None
            target = first
        return target

    def _csharp_argument_target_name(
        self, ctx: _CallScanContext, creation_node: Node
    ) -> str | None:
        # `Use(new(4))`: an argument's `new(...)` constructs the type of the
        # parameter it binds, which only the resolved callee can say
        # (issue #2579).
        argument = creation_node.parent
        while argument is not None and argument.type == cs.TS_PARENTHESIZED_EXPRESSION:
            argument = argument.parent
        if argument is None or argument.type != cs.TS_CSHARP_ARGUMENT:
            return None
        engine = self._resolver.type_inference.csharp_type_inference
        return engine.argument_parameter_type(
            argument, ctx.local_var_types, ctx.module_qn, ctx.caller_qn
        )

    def _emit_string_call_edges(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> None:
        target_name = string_call_target(call_node, call_name, self._string_call_specs)
        if target_name:
            # A qualified target (`app.usp_x`) matches through the
            # dotted-suffix scan (#513) and so reaches ONLY routines
            # carrying that schema in their FQN; an unqualified one
            # goes through the last-segment index and legitimately
            # fans onto every schema's candidate, mirroring what a
            # runtime search_path could pick.
            for target_qn in self._resolver.function_registry.find_ending_with(
                target_name
            ):
                # find_ending_with indexes classes too; only a
                # callable takes the edge, under its OWN label — a
                # mislabeled edge is a phantom the database drops.
                target_type = self._resolver.function_registry.get(target_qn)
                if target_type not in (NodeType.FUNCTION, NodeType.METHOD):
                    continue
                target_label = (
                    cs.NodeLabel.METHOD
                    if target_type == NodeType.METHOD
                    else cs.NodeLabel.FUNCTION
                )
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (target_label, cs.KEY_QUALIFIED_NAME, target_qn),
                )

    def _ingest_scala_operator(self, ctx: _CallScanContext, node: Node) -> bool:
        infix = node.type == cs.TS_SCALA_INFIX_EXPRESSION
        member, operand = _scala_operation(node)
        if not member or operand is None:
            return infix
        if ctx.scala_bindings is None:
            ctx.scala_bindings = scala_utils.scala_bindings(ctx.caller_node)
        method = None
        if operand.type == cs.TS_SCALA_IDENTIFIER and (
            receiver := safe_decode_text(operand)
        ):
            # A bare name can be a def or a companion factory. Leave those
            # to ordinary call resolution, including construction edges.
            if infix or scala_utils.scala_binding_at(
                ctx.scala_bindings, receiver, node.start_byte
            ):
                method = self._scala_named_selection(ctx, node, receiver, member)
        elif infix and (owner := self._scala_operand_class(ctx, operand)):
            method = self._resolver.scala_member(owner, member)
        if not method:
            return infix
        if infix and (result := self._scala_result_type(method[1])):
            scala_utils.bind_infix_result(node, ctx.scala_bindings, result)
        self._ingest_resolved_call(ctx, node, member, method)
        return True

    def _scala_result_type(self, method_qn: str) -> str | None:
        declaring = module_qn_for_entity(method_qn, self.module_qn_to_file_path)
        if not declaring:
            return None
        return self._resolver.import_processor.scala_method_result(declaring, method_qn)

    def _scala_operand_class(self, ctx: _CallScanContext, operand: Node) -> str | None:
        # In `factory[A](x) op y` the annotation on factory owns the result
        # type, even if another method named op is visible in the caller.
        if operand.type != cs.TS_SCALA_CALL_EXPRESSION or not ctx.class_context:
            return None
        callee = operand.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if callee and callee.type == cs.TS_SCALA_GENERIC_FUNCTION:
            callee = callee.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if (
            not callee
            or callee.type != cs.TS_SCALA_IDENTIFIER
            or not (name := safe_decode_text(callee))
            or scala_utils.scala_local_def(operand, name)
            or (
                ctx.scala_bindings
                and scala_utils.scala_binding_at(
                    ctx.scala_bindings, name, operand.start_byte
                )
            )
        ):
            return None
        factory = self._resolver.scala_member(ctx.class_context, name)
        return self._scala_result_type(factory[1]) if factory else None

    def _ingest_semanticdb_call(self, ctx: _CallScanContext, node: Node) -> bool:
        binding = self._resolver.import_processor.scala_semanticdb.call(
            ctx.module_qn, node
        )
        if binding is None:
            return False
        if target := binding.target:
            # The compiler already chose one overload, including when it
            # is the unsuffixed first definition in the registry.
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (target[0], cs.KEY_QUALIFIED_NAME, target[1]),
            )
        return True

    def _ingest_scala_selection(self, ctx: _CallScanContext, node: Node) -> None:
        # `c.size` with no parentheses: a parameterless method call, or a
        # field read spelled the same way. It binds only through a receiver
        # whose class is known (issue #2450); the selection that is a call's
        # callee is left to the call node, which names it with its args.
        selection = scala_utils.scala_selection(node)
        if selection is None:
            return
        if self._ingest_semanticdb_call(ctx, node):
            return
        receiver, member = selection
        callee_info = self._scala_named_selection(ctx, node, receiver, member)
        if callee_info is None:
            return
        call_name = f"{receiver}{cs.SEPARATOR_DOT}{member}"
        self._ingest_resolved_call(ctx, node, call_name, callee_info)

    def _emit_scala_auxiliary_ctor_calls(
        self, ctx: _CallScanContext, class_variants: list[str]
    ) -> None:
        # A Scala class's primary constructor is its body, which has no node
        # of its own; an auxiliary `def this(...)` is a method, and any of
        # them may be the one `new C(...)` runs.
        registry = self._resolver.function_registry
        for class_variant in class_variants:
            ctor_qn = (
                f"{class_variant}{cs.SEPARATOR_DOT}{cs.SCALA_AUXILIARY_CONSTRUCTOR}"
            )
            if registry.get(ctor_qn) != NodeType.METHOD:
                continue
            for variant in registry.variants(ctor_qn):
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, variant),
                )

    def _ingest_dynamic_import_call(
        self, ctx: _CallScanContext, node: Node, name: str | None
    ) -> bool:
        targets = self._resolver.import_processor.js_dynamic_imports.get(ctx.module_qn)
        if not targets or not (
            access := dynamic_imports.access(
                node, targets, self._js_innermost_introduction
            )
        ):
            return False
        result = (
            self._resolver._try_resolve_js_namespace_member(
                access.module, access.export, ctx.language
            )
            if access.module
            else None
        )
        if result and access.method:
            qn = result[1] + cs.SEPARATOR_DOT + access.method
            kind = self._resolver.function_registry.get(qn)
            result = (kind, qn) if kind else None
        if result:
            self._resolution = cs.EdgeResolution.EXACT
            self._ingest_resolved_call(ctx, node, name or access.export, result)
        else:
            self._ingest_unresolved_call(ctx, node, name or access.export)
        # Even an external module owns its member. Never fall through to
        # an unrelated project-wide match for the same local spelling.
        return True

    def _ingest_js_call_site(
        self, ctx: _CallScanContext, call_node: Node, call_name: str | None
    ) -> str | None:
        self._ingest_inline_call_arg_references(
            call_node, ctx.caller_spec, ctx.ensure_rel, ctx.caller_qn, ctx.module_qn
        )
        if call_name and (
            recursive := self._js_expression_alias(call_node, call_name, ctx.module_qn)
        ):
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (recursive.label, cs.KEY_QUALIFIED_NAME, recursive.qualified_name),
            )
            return None
        # `fn.call(this, ...)` / `fn.apply(this, ...)` invokes fn, but
        # the callee names Function.prototype.call, so the resolve
        # below fails (or, cast-wrapped, never even names the site)
        # and a function invoked ONLY this way in statement position
        # reports dead (issue #988; value positions link through the
        # bound-callable peel). The receiver is resolved by LEXICAL
        # BINDING, never by name lookup: only a binding that IS a
        # function (a hoisted declaration or a declarator holding an
        # inline function) emits, resolved by its own source span.
        # Everything else about the site (name resolution, builtin
        # handling, argument references) proceeds unchanged below.
        if (
            loc := self._js_fn_call_receiver_binding(call_node, ctx.module_qn)
        ) is not None:
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (loc.label, cs.KEY_QUALIFIED_NAME, loc.qualified_name),
            )
        # A NAMED IIFE yields no call name (a bare-name lookup would
        # bind a same-named sibling); its edge is emitted here from
        # the callee node's own span.
        if (
            iife_loc := self._js_named_iife_callee(call_node, ctx.module_qn)
        ) is not None:
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (iife_loc.label, cs.KEY_QUALIFIED_NAME, iife_loc.qualified_name),
            )
        for branch_loc in self._js_branch_callee_functions(call_node, ctx.module_qn):
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.REFERENCES,
                (branch_loc.label, cs.KEY_QUALIFIED_NAME, branch_loc.qualified_name),
            )
        # `recv[kSym].method(...)`: the callee text contains brackets
        # and resolves nowhere useful; the symbol index carries the
        # edges, and the generic path (with its phantom-prone
        # bare-name fallback) is suppressed for the recognised shape.
        if (
            sym_targets := self._js_symbol_member_targets(call_node, ctx.module_qn)
        ) is not None:
            targets, unique = sym_targets
            sym_rel = (
                cs.RelationshipType.CALLS if unique else cs.RelationshipType.REFERENCES
            )
            for sym_label, sym_qn_target in targets:
                for variant in self._resolver.function_registry.variants(sym_qn_target):
                    ctx.ensure_rel(
                        ctx.caller_spec,
                        sym_rel,
                        (sym_label, cs.KEY_QUALIFIED_NAME, variant),
                    )
            call_name = None
        return call_name

    def _call_var_types_for_node(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> dict[str, str] | None:
        call_var_types = ctx.local_var_types
        if ctx.span_bindings:
            if ctx.span_bindings_by_name is None:
                ctx.span_bindings_by_name = self._group_span_bindings(ctx.span_bindings)
            call_var_types = self._overlay_span_binding(
                call_name,
                call_node,
                ctx.local_var_types,
                ctx.span_bindings,
                ctx.span_bindings_by_name,
            )
        receiver = call_name.partition(cs.SEPARATOR_DOT)[0]
        if (
            ctx.language == cs.SupportedLanguage.PYTHON
            and call_var_types is not None
            and cs.SEPARATOR_DOT in call_name
        ):
            if clauses := self._python_binders(ctx, call_node):
                engine = self._resolver.type_inference.python_type_inference
                call_var_types = engine.comprehension_receiver(
                    clauses, call_name, call_var_types, ctx.module_qn
                )
        if (
            call_var_types
            and (rebinding := self._receiver_rebinding_at(ctx, call_node, call_name))
            and not rebinding.sometimes
            # An annotated `self: Other` holds from the def's entry, so no
            # rebinding is needed for the map's type to apply. Unless the body
            # rebinds the receiver too: the map's one entry may then be the
            # later assignment's type (CodeRabbit, PR #2908).
            and not (
                annotates_receiver(call_node, receiver)
                and receiver
                not in self._resolver.python_rebound_receivers.get(
                    ctx.caller_qn, frozenset()
                )
            )
        ):
            # No `self = Other()` can run before this call, so the method-wide
            # type of `self` does not apply to it (issue #2620).
            call_var_types = {
                name: var_type
                for name, var_type in call_var_types.items()
                if name != receiver
            }
        return _with_cast_receiver_type(
            call_node, ctx.language, call_name, call_var_types
        )

    def _generic_call_types(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> dict[str, str] | None:
        """Read the caller's generic receivers, and give a Python call the
        class its receiver applies."""
        if ctx.generics is None:
            ctx.generics = generic_receivers.caller_generics(
                self._generic_types,
                ctx.caller_node,
                ctx.module_qn,
                ctx.language,
                ctx.class_context,
            )
        base = call_name.partition(cs.SEPARATOR_DOT)[0]
        if ctx.is_python and (
            generic := ctx.generics.receiver(base, call_node.start_byte)
        ):
            return {**(call_var_types or {}), base: generic.owner}
        return call_var_types

    @staticmethod
    def _python_binders(ctx: _CallScanContext, call_node: Node) -> tuple[Node, ...]:
        """The comprehension clauses and lambdas around a call, outermost
        first."""
        if ctx.py_comprehensions is None:
            ctx.py_comprehensions = py_utils.comprehension_clauses(ctx.caller_node)
        return ctx.py_comprehensions.get(call_node.id, ())

    def _python_receiver_types(self, ctx: _CallScanContext) -> ReceiverTypes:
        if ctx.py_receiver_types is not None:
            return ctx.py_receiver_types
        engine = self._resolver.type_inference.python_type_inference
        imports = self._resolver.import_processor.import_mapping.get(ctx.module_qn, {})
        element_type, is_standard = engine.container_types(ctx.module_qn)
        ctx.py_receiver_types = ReceiverTypes(
            imports=imports,
            shadowed=ctx.caller_params
            | self._resolver.python_local_names.get(ctx.caller_qn, frozenset()),
            params=ctx.caller_params,
            module_names=self._resolver.python_module_names(ctx.module_qn),
            needs_flow=needs_receiver_flow(ctx.caller_node, imports),
            flow=partial(self._python_flow, ctx.caller_node),
            binding_type=partial(self._binding_type, ctx),
            element_type=element_type,
            is_standard=is_standard,
        )
        return ctx.py_receiver_types

    def _python_receiver_class(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        receiver: Node,
        types: dict[str, str],
    ) -> tuple[bool, str | None]:
        """Whether a test, a cast, a container or an imported constructor gives
        a call's receiver a type, and the indexed class that type is."""
        written = self._python_receiver_types(ctx).at(
            call_node, receiver, types, self._python_binders(ctx, call_node)
        )
        if written:
            if self._resolver.function_registry.get(written) == NodeType.CLASS:
                # A field's element type can already be fully qualified.
                return True, written
            return True, self._resolver.python_class_at(
                ctx.module_qn, written, ctx.caller_qn, call_node.start_byte
            )
        if receiver.type != cs.TS_PY_CALL:
            return False, None
        engine = self._resolver.type_inference.python_type_inference
        created = engine.imported_call_type(
            receiver,
            ctx.module_qn,
            types,
            partial(
                self._resolver.python_import_at,
                ctx.module_qn,
                caller_qn=ctx.caller_qn,
                call_point=call_node.start_byte,
            ),
        )
        return created is not None, created

    def _ingest_python_typed_receiver(
        self, ctx: _CallScanContext, node: Node, name: str, types: dict[str, str] | None
    ) -> bool:
        """Bind a call by the type its receiver has where it stands; whether
        one was found."""
        function = node.child_by_field_name(cs.FIELD_FUNCTION)
        if function is None or function.type != cs.TS_PY_ATTRIBUTE:
            return False
        receiver = function.child_by_field_name(cs.FIELD_OBJECT)
        if receiver is None or receiver.type not in _PY_TYPED_RECEIVERS:
            return False
        typed, owner = self._python_receiver_class(ctx, node, receiver, types or {})
        if not typed or self._has_compiler_target(ctx, node):
            return False
        spelled, _, method = name.rpartition(cs.SEPARATOR_DOT)
        if owner and (target := self._resolver.python_instance_method(owner, method)):
            self._resolver.last_verdict = cs.EdgeResolution.EXACT
            self._ingest_resolved_call(ctx, node, name, target)
            return True
        if owner:
            # The class may keep a callback under the name (`self.handler`).
            self._record_field_call(ctx, node, name, ({spelled: owner},))
        self._ingest_unresolved_call(ctx, node, name)
        return True

    def _ingest_named_call(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> None:
        call_var_types = self._call_var_types_for_node(ctx, call_node, call_name)
        if ctx.is_python and self._ingest_python_typed_receiver(
            ctx, call_node, call_name, call_var_types
        ):
            return
        if (
            ctx.language in generic_receivers.LANGUAGES
            and cs.SEPARATOR_DOT in call_name
        ):
            call_var_types = self._generic_call_types(
                ctx, call_node, call_name, call_var_types
            )

        if ctx.is_cpp:
            self._emit_cpp_template_dispatch(ctx, call_name, call_var_types)

        if (
            ctx.is_cpp
            and call_node.type in _CPP_OPERATOR_EXPRESSION_TYPES
            and call_name.startswith(cs.OPERATOR_PREFIX)
        ):
            # An operator expression calls an overload only through an
            # operand of class type; on built-in or unknown operands it is
            # the language's own operation. Resolving its synthesized name
            # like a call bound `int + int` to any project operator+, and,
            # in the class defining one, its own `x + o.x` field arithmetic
            # to itself (issue #2554). A miss notes no unresolved name:
            # most C++ projects define some operator_plus, so every file
            # using `+` would re-parse whenever another one is added.
            if callee_info := self._cpp_operator_callee(
                ctx, call_node, call_name, call_var_types
            ):
                self._ingest_resolved_call(ctx, call_node, call_name, callee_info)
            return
        if ctx.is_python and self._ingest_python_flow_call(
            ctx, call_node, call_name, call_var_types
        ):
            return
        if self._ingest_python_ambiguous_import_call(ctx, call_node, call_name):
            return
        self._ingest_call_with_types(ctx, call_node, call_name, call_var_types)

    def _ingest_python_flow_call(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> bool:
        """Bind a call by what its callee or receiver can hold where it stands;
        whether that decided it."""
        if flow := self._python_flow_targets(ctx, call_node, call_name, call_var_types):
            # The bindings that reach this call decide it, not the one the
            # flat map settled on for the whole body.
            for label, qn, verdict in flow.callees:
                # The edge reads the verdict of whichever resolution ran
                # last; give it the one on the binding that named this callee.
                self._resolver.last_verdict = verdict
                self._ingest_resolved_call(ctx, call_node, call_name, (label, qn))
            if flow.views:
                self._ingest_python_multi_view_call(
                    ctx, call_node, call_name, flow.views, incomplete=flow.incomplete
                )
            return True
        if union_views := self._python_union_receiver_views(call_name, call_var_types):
            self._ingest_python_multi_view_call(
                ctx, call_node, call_name, union_views, incomplete=False
            )
            return True
        return False

    def _ingest_python_ambiguous_import_call(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> bool:
        if (
            not ctx.is_python
            or cs.SEPARATOR_DOT in call_name
            or self._resolver.resolve_python_call_site(call_node, ctx.module_qn)
            is not None
        ):
            return False
        ambiguous = self._resolver.python_ambiguous_import_targets(
            call_name, ctx.module_qn, ctx.caller_qn, call_point=call_node.start_byte
        )
        if not ambiguous:
            return False
        for label, qn in ambiguous:
            self._resolver.last_verdict = cs.EdgeResolution.HEURISTIC
            self._ingest_resolved_call(ctx, call_node, call_name, (label, qn))
        return True

    def _python_union_receiver_views(
        self, call_name: str, call_var_types: dict[str, str] | None
    ) -> tuple[dict[str, str], ...] | None:
        """Per-member type views when a Python receiver holds a union annotation
        (`s: Circle | Square`, `Union[Circle, Square]`, ternary union) (#3639)."""
        if not call_var_types or cs.SEPARATOR_DOT not in call_name:
            return None
        parts = call_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 3 and parts[0] == cs.PY_KEYWORD_SELF:
            attr_key = f"{parts[0]}{cs.SEPARATOR_DOT}{parts[1]}"
            if attr_key in call_var_types:
                key = attr_key
            else:
                key = parts[0]
        else:
            key = parts[0]
        raw = call_var_types.get(key)
        if not raw:
            return None
        members = python_union_members(raw)
        if len(members) >= 2:
            return tuple({**call_var_types, key: member} for member in members)
        if len(members) == 1 and members[0] != raw:
            return ({**call_var_types, key: members[0]},)
        return None

    def _ingest_python_multi_view_call(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        views: tuple[dict[str, str], ...],
        *,
        incomplete: bool,
    ) -> None:
        """Resolve each receiver type, deferring field invocations until
        every constructor's arguments are known."""
        resolved: dict[tuple[str, str], CallVerdict] = {}
        missing: list[dict[str, str]] = []
        for var_types in views:
            callee = self._resolve_call_callee(ctx, call_node, call_name, var_types)
            if callee is None:
                missing.append(var_types)
                continue
            verdict = self._resolver.last_verdict
            if callee not in resolved or verdict == cs.EdgeResolution.EXACT:
                resolved[callee] = verdict
        if missing:
            self._record_field_call(
                ctx, call_node, call_name, missing, incomplete or bool(resolved)
            )
        if not resolved:
            self._ingest_unresolved_call(ctx, call_node, call_name)
            return
        ambiguous = incomplete or len(resolved) > 1 or bool(missing)
        for callee, verdict in resolved.items():
            self._resolver.last_verdict = (
                cs.EdgeResolution.OVERLOAD
                if ambiguous and verdict == cs.EdgeResolution.EXACT
                else verdict
            )
            self._ingest_resolved_call(ctx, call_node, call_name, callee)

    def _has_compiler_target(self, ctx: _CallScanContext, node: Node) -> bool:
        # A semantic frontend's external sentinel is conclusive too.
        if ctx.is_java:
            return (
                self._resolver.resolve_java_call_site(node, ctx.module_qn) is not None
            )
        if ctx.is_python:
            return (
                self._resolver.resolve_python_call_site(node, ctx.module_qn) is not None
            )
        if ctx.language == cs.SupportedLanguage.GO:
            return self._resolver.resolve_go_call_site(node, ctx.module_qn) is not None
        return (
            ctx.is_csharp
            and self._resolver.type_inference.csharp_type_inference.semantic_fact_resolved(
                node, ctx.module_qn
            )
        )

    def _generic_member(
        self,
        ctx: _CallScanContext,
        node: Node,
        local_types: dict[str, str] | None,
        target: str,
        member: str,
    ) -> tuple[str, str] | None:
        if not target:
            return None
        if ctx.is_java:
            engine = self._resolver.type_inference.java_type_inference
            args = engine._infer_arg_types(node, local_types or {}, ctx.module_qn)
            return engine._resolve_instance_method(
                target, member, ctx.module_qn, len(args), args
            )
        qn = f"{target}{cs.SEPARATOR_DOT}{member}"
        if self._resolver.function_registry.get(qn) == NodeType.METHOD:
            return cs.NodeLabel.METHOD.value, qn
        return None

    def _element_owner(self, ctx: _CallScanContext, name: str, call_node: Node) -> str:
        if ctx.is_java:
            # A class can name its own member types, and three of a package's
            # test classes can each have a `TestObject`.
            engine = self._resolver.type_inference.java_type_inference
            return engine._resolve_java_type_name(name, ctx.module_qn, call_node)
        namespace = (
            ctx.class_context.rpartition(".")[0] if ctx.class_context else ctx.module_qn
        )
        for qn in (f"{namespace}.{name}", f"{ctx.module_qn}.{name}"):
            if self._resolver.function_registry.get(qn) in (
                NodeType.CLASS,
                NodeType.INTERFACE,
            ):
                return qn
        return self._resolver._chain_class_qn(name, ctx.module_qn)

    def _exact_go_function(self, resolved: tuple[str, str] | None) -> bool:
        # An index or conversion can also be an instantiation. A bare-name
        # guess (e.g. a local TypeFor for reflect.TypeFor[T]) is insufficient.
        return (
            resolved is not None
            and resolved[0] == cs.NodeLabel.FUNCTION
            and self._resolver.last_resolution == cs.EdgeResolution.EXACT
        )

    def _element_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        """`children[0].render()` calls the element type's method, not the
        one of whatever holds the children."""
        if "[" not in call_name and not ctx.is_cpp:
            return callee_info
        selection = indexed_receivers.access(call_node, ctx.language)
        if not selection or self._has_compiler_target(ctx, call_node):
            return callee_info
        element = (
            # `items = caches` before `items[0].get()`: where the bindings of
            # `items` disagree, its declared type is no answer.
            None
            if ctx.is_python
            and self._python_receiver_types(ctx).replaced(
                selection.container, self._python_binders(ctx, call_node)
            )
            else self._elements.element(
                selection,
                call_node,
                ctx.caller_node,
                ctx.class_context,
                ctx.language,
                call_var_types or {},
            )
        )
        if element:
            return self._exact_member(
                ctx,
                call_node,
                call_var_types,
                self._element_owner(ctx, element, call_node),
                selection.member,
            )
        if (
            callee_info
            and (ctx.is_python or callee_info[1] == ctx.caller_qn)
            and self._resolver.last_resolution == cs.EdgeResolution.HEURISTIC
        ):
            return None
        return callee_info

    def _generic_result_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        """`b.get().render()` on a `Box<Widget>` calls `Widget.render`."""
        if ctx.generics is None or (
            callee_info
            and self._resolver.last_resolution != cs.EdgeResolution.HEURISTIC
        ):
            return callee_info
        receiver, _, member = call_name.rpartition(cs.SEPARATOR_DOT)
        target = ctx.generics.result(receiver, call_node.start_byte)
        if target is None or self._has_compiler_target(ctx, call_node):
            return callee_info
        return self._exact_member(ctx, call_node, call_var_types, target, member)

    def _exact_member(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_var_types: dict[str, str] | None,
        target: str,
        member: str,
    ) -> tuple[str, str] | None:
        callee_info = self._generic_member(
            ctx, call_node, call_var_types, target, member
        )
        if callee_info:
            self._resolver.last_verdict = cs.EdgeResolution.EXACT
        return callee_info

    def _ingest_call_with_types(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> None:
        if ctx.is_js_ts and (
            factory := self._js_module_factory(ctx, call_node, call_name)
        ):
            # A known factory result can only reach what the factory returned.
            # The name fallback could pick any nested namesake (#3604).
            callee_info = self._js_factory_return_function(factory)
        else:
            callee_info = self._resolve_call_callee(
                ctx, call_node, call_name, call_var_types
            )
            callee_info = self._fallback_callee(ctx, call_node, call_name, callee_info)

        if (
            ctx.language == cs.SupportedLanguage.GO
            and go_instantiated_callee(call_node)
            and not self._exact_go_function(callee_info)
        ):
            # `slices.SortFunc[[]int](xs, compare)`: what it calls is unknown,
            # what it is given is not.
            self._ingest_unnamed_callee(ctx, call_node)
            return

        callee_info = self._element_callee(
            ctx, call_node, call_name, call_var_types, callee_info
        )
        callee_info = self._generic_result_callee(
            ctx, call_node, call_name, call_var_types, callee_info
        )

        if not callee_info and ctx.is_python and cs.SEPARATOR_DOT in call_name:
            self._record_field_call(ctx, call_node, call_name, (call_var_types,))

        declared = bool(callee_info) and (
            self._resolver.last_resolution != cs.EdgeResolution.HEURISTIC
        )
        found = self._ingest_ts_member_call(ctx, call_node, call_name, declared)
        if found and not declared:
            return
        if not callee_info:
            self._ingest_unresolved_call(ctx, call_node, call_name)
            return
        self._ingest_resolved_call(ctx, call_node, call_name, callee_info)

    @_preserves_verdict
    def _ingest_ts_member_call(
        self, ctx: _CallScanContext, call_node: Node, call_name: str, declared: bool
    ) -> bool:
        """Link a call through a member a type only declares to the functions
        the TypeScript checker saw that member hold. Where the call has an edge
        to the declaration, `declared`, a class's method is found from there."""
        if not ctx.is_js_ts:
            return False
        bindings = self._resolver.import_processor.ts_bindings
        functions = [
            function
            for function in bindings.member_functions(ctx.module_qn, call_node)
            if not declared or function[0] == cs.NodeLabel.FUNCTION
        ]
        if not functions:
            return False
        # The name chose one namesake, or none. A file that assigns the member
        # another function is no dependent of this one, so the name waits for it.
        self._note_unresolved(ctx.module_qn, call_name)
        for function in functions:
            self._resolver.last_verdict = cs.EdgeResolution.OVERLOAD
            # This one, not each function of its name in the file.
            self._resolver.last_bound_member = function[1]
            self._ingest_resolved_call(ctx, call_node, call_name, function)
        return True

    def _python_flow_targets(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> _FlowTargets | None:
        """What the bindings reaching a call through a rebound local decide.

        A bare `a()` goes to each callable a reaching binding names; a
        receiver call `c.m()` is resolved once per type a reaching binding
        gives `c`. Every reaching binding must be one this can follow (an
        assignment or a def in this body): when one is a parameter, an
        import, a loop target or anything else untyped here, the call is
        left to the flat map exactly as before, so a body that never
        rebinds a name resolves as it always did.
        """
        base, dot, _rest = call_name.partition(cs.SEPARATOR_DOT)
        if not self._flow_may_decide(ctx, base, bool(dot), call_var_types):
            return None
        if ctx.py_flow is None:
            ctx.py_flow = self._python_flow(ctx.caller_node)
        bindings = ctx.py_flow.at(call_node)
        if not bindings or base != call_base(call_node):
            return None
        if not dot:
            callees = self._flow_callees(ctx, bindings, set())
            return _FlowTargets(tuple(callees), ()) if callees else None
        if base not in ctx.py_flow.rebound and base not in ctx.caller_params:
            # One binding: the flat map's passes type it from annotations and
            # with-targets too, which a lone value expression cannot.
            return None
        views, incomplete = self._flow_call_views(
            ctx, bindings, base, call_var_types or {}
        )
        return _FlowTargets((), views, incomplete) if views else None

    def _assignments(self, caller_node: Node, name: str) -> int:
        """How many times the body's text assigns `name` (`name = `, `a,
        name = `, `name: T = `, `(name := `), counted on its text.

        The analysis decides a name only through what is assigned to it, so
        a body that never assigns the name (or, for a receiver, assigns it
        once) is not analysed for it. Over-counting is harmless; an
        assignment through a parenthesized target split across lines is
        missed, which leaves that use to the flat map.
        """
        cached = self._py_assign_cache
        if cached is None or cached[0] is not caller_node:
            cached = (caller_node, {})
            self._py_assign_cache = cached
        counts = cached[1]
        if (count := counts.get(name)) is None:
            pattern = f"\\b{re.escape(name)}\\b[^=\\n;]*=".encode()
            count = counts[name] = len(re.findall(pattern, caller_node.text or b""))
        return count

    def _flow_may_decide(
        self,
        ctx: _CallScanContext,
        base: str,
        receiver: bool,
        call_var_types: dict[str, str] | None,
    ) -> bool:
        """Gates that need no analysis, so a body is walked only when one of
        its calls goes through a local that can be decided: a receiver the
        flat map typed at all (every binding of an untyped one is untyped
        too) and assigned twice, or a bare name the function binds itself
        and assigns (a nested def resolves without the analysis)."""
        if receiver:
            if base not in (call_var_types or {}):
                return False
            assigns = self._assignments(ctx.caller_node, base)
            return assigns >= 2 or (base in ctx.caller_params and assigns >= 1)
        if ctx.caller_node.type != cs.TS_PY_MODULE and (
            base not in self._resolver.python_local_names.get(ctx.caller_qn, ())
        ):
            return False
        return self._assignments(ctx.caller_node, base) >= 1

    def _python_flow(self, caller_node: Node) -> FlowBindings:
        cached = self._py_flow_cache
        if cached is None or cached[0] is not caller_node:
            cached = (caller_node, FlowBindings.of(caller_node))
            self._py_flow_cache = cached
        return cached[1]

    def _caller_param_type(self, ctx: _CallScanContext, name: str) -> str | None:
        if ctx.py_param_types is None:
            engine = self._resolver.type_inference.python_type_inference
            ctx.py_param_types = engine.annotated_parameter_types(ctx.caller_node)
        return ctx.py_param_types.get(name)

    def _binding_type(
        self,
        ctx: _CallScanContext,
        binding: Binding,
        name: str,
        flat: Mapping[str, str],
    ) -> str | None:
        if binding.kind == BindingKind.ENTRY:
            return self._caller_param_type(ctx, name)
        if binding.kind == BindingKind.ASSIGN and binding.value is not None:
            engine = self._resolver.type_inference.python_type_inference
            return engine.expression_type(binding.value, ctx.module_qn, dict(flat))
        return None

    @staticmethod
    def _append_union_members(types: list[str], type_str: str) -> None:
        for member in python_union_members(type_str):
            if member not in types:
                types.append(member)

    def _flow_call_views(
        self,
        ctx: _CallScanContext,
        bindings: frozenset[Binding],
        name: str,
        var_types: dict[str, str],
    ) -> tuple[tuple[dict[str, str], ...], bool]:
        """Per-type views for a Python receiver call from its reaching bindings.

        Expands declared parameter annotations on `ENTRY` and union types on
        assignments, and flags `incomplete=True` when another reaching binding
        cannot be typed (so emitted edges are marked `overload`, never `exact`).
        """
        types: list[str] = []
        has_unknown = False
        flat = {k: v for k, v in var_types.items() if k != name}
        for binding in sorted(bindings, key=lambda b: b.site):
            bound = self._binding_type(ctx, binding, name, flat)
            if not bound:
                has_unknown = True
                continue
            self._append_union_members(types, bound)
        if not types:
            return (), False
        if has_unknown and (fallback := var_types.get(name)):
            self._append_union_members(types, fallback)
        if not has_unknown and types == [var_types.get(name)]:
            return (), False
        return tuple({**flat, name: t} for t in types), has_unknown

    def _flow_views(
        self,
        bindings: frozenset[Binding],
        name: str,
        var_types: dict[str, str],
        module_qn: str,
    ) -> tuple[dict[str, str], ...] | None:
        """The flat map once per type the reaching bindings give `name`.

        None when one binding is not an assignment this can type (a
        parameter, a loop target, an import), or when every one gives the
        type the flat map already holds: the flat map decides those.
        """
        types: list[str] = []
        flat = {k: v for k, v in var_types.items() if k != name}
        engine = self._resolver.type_inference.python_type_inference
        for binding in bindings:
            if binding.kind != BindingKind.ASSIGN or binding.value is None:
                return None
            bound = engine.expression_type(binding.value, module_qn, flat)
            if not bound:
                return None
            if bound not in types:
                types.append(bound)
        if types == [var_types.get(name)]:
            return None
        return tuple({**flat, name: t} for t in types)

    def _python_read_views(
        self,
        caller_node: Node | None,
        node: Node,
        var_types: dict[str, str] | None,
        module_qn: str,
    ) -> tuple[dict[str, str], ...] | None:
        """Views for a member read `x.attr` through a local rebound in the
        caller.

        A property read or a passed bound method is an attribute, not a
        call, so `_python_flow_targets` never sees it: `res.content` read
        after `res = HttpResponse()` went to the class of whichever binding
        the flat map kept (a later `res = StreamingHttpResponse()`).
        """
        if node.type != cs.TS_PY_ATTRIBUTE:
            return None
        return self._python_name_views(
            caller_node, node.child_by_field_name(cs.FIELD_OBJECT), var_types, module_qn
        )

    def _python_name_views(
        self,
        caller_node: Node | None,
        name_node: Node | None,
        var_types: dict[str, str] | None,
        module_qn: str,
    ) -> tuple[dict[str, str], ...] | None:
        """The flat map once per type the bindings reaching this read of a
        rebound local give it; None when the flat map decides it."""
        if (
            caller_node is None
            or not var_types
            or name_node is None
            or name_node.type != cs.TS_PY_IDENTIFIER
        ):
            return None
        # Checked before the body is analysed: an untyped name has no
        # binding this could type either, and one assigned once is the flat
        # map's.
        if (name := safe_decode_text(name_node)) not in var_types or (
            self._assignments(caller_node, name) < 2
        ):
            return None
        flow = self._python_flow(caller_node)
        if name not in flow.rebound or not (bindings := flow.name_at(name_node)):
            return None
        return self._flow_views(bindings, name, var_types, module_qn)

    def _flow_passed_callables(
        self, ctx: _CallScanContext, arg_node: Node, name: str
    ) -> list[tuple[str, str]] | None:
        """The functions a local passed as an argument holds where it is
        passed (`b = handler; run(b)`), followed the way a bare call through
        it is; None leaves the argument to the name lookup, as before."""
        if (
            not ctx.is_python
            or arg_node.type != cs.TS_PY_IDENTIFIER
            or (
                ctx.caller_node.type != cs.TS_PY_MODULE
                and name not in self._resolver.python_local_names.get(ctx.caller_qn, ())
            )
            or not self._assignments(ctx.caller_node, name)
        ):
            return None
        if ctx.py_flow is None:
            ctx.py_flow = self._python_flow(ctx.caller_node)
        if not (bindings := ctx.py_flow.name_at(arg_node)):
            return None
        callees = self._flow_callees(ctx, bindings, set())
        # The callback reaches its receiver in finalize, which keeps no
        # verdict per argument: only one the resolver is sure of.
        if not callees or any(v != cs.EdgeResolution.EXACT for *_, v in callees):
            return None
        return [(label, qn) for label, qn, _ in callees]

    def _flow_callees(
        self, ctx: _CallScanContext, bindings: frozenset[Binding], seen: set[int]
    ) -> list[tuple[str, str, CallVerdict]] | None:
        callees: list[tuple[str, str, CallVerdict]] = []
        for binding in sorted(bindings, key=lambda b: b.site):
            if binding.site in seen:
                continue
            seen.add(binding.site)
            found = self._flow_binding_callees(ctx, binding, seen)
            if found is None:
                return None
            known = {(label, qn) for label, qn, _ in callees}
            callees += [c for c in found if c[:2] not in known]
        return callees

    def _flow_binding_callees(
        self, ctx: _CallScanContext, binding: Binding, seen: set[int]
    ) -> list[tuple[str, str, CallVerdict]] | None:
        if binding.kind == BindingKind.DEFINITION and binding.definition is not None:
            return self._flow_definition_callee(ctx, binding.definition)
        value = binding.value
        if binding.kind != BindingKind.ASSIGN or value is None:
            return None
        if (
            value.type == cs.TS_PY_IDENTIFIER
            and ctx.py_flow is not None
            and (upstream := ctx.py_flow.name_at(value)) is not None
        ):
            # A copy (`v2 = v1`): what v1 holds there, unless a binding of
            # it comes from outside the body.
            if any(b.kind == BindingKind.ENTRY for b in upstream):
                return None
            return self._flow_callees(ctx, upstream, seen)
        return self._flow_value_callee(ctx, value)

    def _flow_definition_callee(
        self, ctx: _CallScanContext, definition: Node
    ) -> list[tuple[str, str, CallVerdict]] | None:
        registry = self._resolver.function_registry
        name = safe_decode_text(definition.child_by_field_name(cs.FIELD_NAME))
        qn = f"{ctx.caller_qn}{cs.SEPARATOR_DOT}{name}"
        if not name or qn not in registry:
            return None
        return [(registry[qn], qn, cs.EdgeResolution.EXACT)]

    def _flow_value_callee(
        self, ctx: _CallScanContext, value: Node
    ) -> list[tuple[str, str, CallVerdict]] | None:
        if value.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
            return None
        text = safe_decode_text(value)
        if not text:
            return None
        callee = ctx.resolve_func(
            text,
            ctx.module_qn,
            # `h = obj.method` needs obj's type; a bare name is resolved as a
            # name, never as the instance the flat map may type it as.
            ctx.local_var_types if value.type == cs.TS_PY_ATTRIBUTE else None,
            ctx.class_context,
            ctx.caller_qn,
            ctx.language,
            call_point=value.start_byte,
        )
        if callee is None or callee[0] not in _FLOW_CALLABLE_LABELS:
            return None
        # The verdict on this binding, which the edge carries: a name only a
        # wildcard import supplies stays heuristic through the alias.
        return [(callee[0], callee[1], self._resolver.last_verdict)]

    def _emit_cpp_template_dispatch(
        self,
        ctx: _CallScanContext,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> None:
        # A C++ member call through a template-parameter receiver has no
        # concrete type, so precise resolution fails and the external-receiver
        # guard drops the edge, orphaning every structural interface
        # implementer (json_sax_* visitors dispatched via `sax->start_object()`).
        # Fan such a call out to the method on every class defining it. Runs
        # before the primary resolution/continue below so it fires even when
        # that edge is dropped; a concretely-typed receiver is skipped inside
        # the resolver. sorted(): the target label is a hash-randomized
        # StrEnum, so sort for deterministic output.
        for target_type, target_qn in sorted(
            self._resolver.cpp_dispatch_targets(
                call_name, call_var_types, ctx.cpp_template_params
            )
        ):
            for variant in self._resolver.function_registry.variants(target_qn):
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (target_type, cs.KEY_QUALIFIED_NAME, variant),
                )

    def _resolve_language_specific_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> tuple[bool, tuple[str, str] | None]:
        if ctx.is_java and call_node.type == cs.TS_METHOD_INVOCATION:
            return True, self._resolve_java_callee(ctx, call_node, call_var_types)
        if ctx.language == cs.SupportedLanguage.LUA:
            return self._resolver.resolve_lua_call(
                call_node, ctx.module_qn, call_name, call_var_types
            )
        if ctx.is_csharp and call_node.type == cs.TS_CSHARP_INVOCATION_EXPRESSION:
            return True, self._resolve_csharp_callee(
                ctx, call_node, call_name, call_var_types
            )
        if (
            ctx.language == cs.SupportedLanguage.PYTHON
            and call_node.type == cs.TS_PY_CALL
        ):
            return True, self._resolve_python_callee(
                ctx, call_node, call_name, call_var_types
            )
        if (
            ctx.language == cs.SupportedLanguage.GO
            and call_node.type == cs.TS_GO_CALL_EXPRESSION
        ):
            return True, self._resolve_go_callee(
                ctx, call_node, call_name, call_var_types
            )
        return False, None

    def _resolve_call_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> tuple[str, str] | None:
        handled, result = self._resolve_by_syntax(
            ctx, call_node, call_name, call_var_types
        )
        if handled:
            return result
        callee_info = ctx.resolve_func(
            call_name,
            ctx.module_qn,
            call_var_types,
            ctx.class_context,
            ctx.caller_qn,
            ctx.language,
            call_point=call_node.start_byte,
            # A Java/C#/Scala `new X(...)` names a type, never a method.
            constructing=ctx.language in _NEW_CONSTRUCTS_LANGUAGES
            and call_node.type in _OBJECT_CREATION_NODE_TYPES,
            # PHP and C/C++ name `$bag->count()`, `count($xs)` and
            # `$this->count()` all `count`: what the call is made on decides
            # whether it may reach a method its class inherits, or none.
            receiver=self._call_receiver(ctx, call_node, call_name),
        )
        if ctx.language == cs.SupportedLanguage.CPP:
            return self._settle_cpp_callee(ctx, call_node, callee_info)
        return self._judge_resolved_callee(ctx, call_node, call_name, callee_info)

    def _resolve_by_syntax(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> tuple[bool, tuple[str, str] | None]:
        """Whether the call's own syntax decides its callee, and the callee."""
        if ctx.is_cpp and (
            callback := self._cpp_local_lambda(ctx, call_node, call_name)
        ):
            return True, callback
        if (
            ctx.language == cs.SupportedLanguage.DART
            and cs.SEPARATOR_DOT not in call_name
            and not _dart_through_this(call_node)
            and self._resolver._dart_prefix_is_shadowed(
                call_name, ctx.module_qn, call_node.start_byte
            )
        ):
            return True, None
        if self._is_callback_value(ctx, call_node, call_name):
            return True, None
        if ctx.is_java and (
            created := self._java_created_class(ctx, call_node, call_name)
        ):
            self._resolver.last_verdict = cs.EdgeResolution.EXACT
            return True, created
        if ctx.language == cs.SupportedLanguage.SCALA:
            scala = self._resolve_scala_callee(ctx, call_node, call_name)
            if scala.decided:
                return scala
        handled, result = self._resolve_language_specific_callee(
            ctx, call_node, call_name, call_var_types
        )
        if handled:
            return True, result
        if ctx.language == cs.SupportedLanguage.PHP:
            return self._resolve_php_class_callee(ctx, call_node, call_name)
        if ctx.is_cpp:
            return self._resolve_cpp_projection(ctx, call_node, call_var_types)
        return False, None

    def _java_created_class(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> tuple[str, str] | None:
        """The class a Java creation constructs, read where it is written."""
        if call_node.type != cs.TS_OBJECT_CREATION_EXPRESSION:
            return None
        java = self._resolver.type_inference.java_type_inference
        qualified = java.construction_type_qn(call_node, call_name, ctx.module_qn)
        if (
            not qualified
            or self._resolver.function_registry.get(qualified) != NodeType.CLASS
        ):
            return None
        return NodeType.CLASS, qualified

    def _resolve_cpp_projection(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_var_types: dict[str, str] | None,
    ) -> tuple[bool, tuple[str, str] | None]:
        """The member a C++ call names on an element, a smart pointer's
        object or a factory's result."""
        member = _cpp_member_access(call_node)
        method = member and safe_decode_text(member.child_by_field_name(cs.FIELD_FIELD))
        if member is None or not method:
            return False, None
        owner = projected_receiver(
            member, call_var_types or {}, self._receivers_of(ctx)
        )
        if not owner:
            return False, None
        projected = self._resolver.cpp_projected_member(owner, method, ctx.module_qn)
        # A function-pointer field still uses callable-field lookup.
        decided = projected or method not in self._resolver.cpp_callable_fields
        return bool(decided), projected

    def _settle_cpp_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        member = _cpp_member_access(call_node)
        name = member and safe_decode_text(member.child_by_field_name(cs.FIELD_FIELD))
        if callee_info and member and name and self._is_cpp_name_guess(callee_info):
            return self._resolver.cpp_member_callee(
                name,
                ctx.module_qn,
                call_node.start_byte,
                callee_info,
                self._cpp_this_class(ctx) if _is_this_receiver(member) else None,
            )
        return self._resolver.cpp_namespace_callee(
            call_node,
            ctx.module_qn,
            callee_info,
            partial(self._any_overload_accepts, ctx, call_node),
        )

    def _is_cpp_name_guess(self, callee_info: tuple[str, str]) -> bool:
        # Bound by its name alone: a free function, or a method no receiver
        # type named.
        label, callee_qn = callee_info
        return label == cs.NodeLabel.FUNCTION or (
            label == cs.NodeLabel.METHOD
            and self._resolver.cpp_typed_member != callee_qn
            and self._resolver.last_resolution == cs.EdgeResolution.HEURISTIC
        )

    @staticmethod
    def _call_receiver(
        ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> cs.CallReceiver:
        # A chain (`make()->label()`) is typed from its first call's callee,
        # so it is flagged as that call is: an inherited `make` may start it
        # only where `make()` alone may reach one, not where a parameter or
        # local `make` is the callable it starts from (Greptile on PR #3240).
        if cs.CHAR_PAREN_OPEN in call_name and cs.SEPARATOR_DOT in call_name:
            root = _chain_root_call(ctx.language, call_node)
            if root is None:
                return cs.CallReceiver.OTHER
            call_node, call_name = root
        if _has_no_receiver(call_node, ctx.language):
            # A C++ constructor's member initializer (`head_(NewNode(0))`)
            # is read with its module's calls, though it runs in the
            # constructor and names the class's own members there; with no
            # class to look in, that call keeps the name fallback
            # (leveldb's `SkipList::NewNode`, `PosixWritableFile::Dirname`).
            # A default member initializer is read the same way. Any other
            # module-level call is not (CodeRabbit, PR #2948).
            if (
                ctx.is_cpp
                and ctx.caller_spec[0] == cs.NodeLabel.MODULE
                and _in_member_initializer(call_node)
            ):
                return cs.CallReceiver.OTHER
            return cs.CallReceiver.NONE
        if not _calls_through_this(
            ctx.language, call_node
        ) or CallProcessor._dart_bare_name_hidden(ctx, call_node, call_name):
            return cs.CallReceiver.OTHER
        return cs.CallReceiver.SELF

    @staticmethod
    def _dart_bare_name_hidden(
        ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> bool:
        # A Dart call its name leaves bare, with a parameter or local of the
        # name in scope there: `String run(String Function() label) =>
        # label();` calls the parameter, not an inherited `label` (Greptile
        # and CodeRabbit on PR #3240). Through `this` nothing hides it. A
        # C++ name is hidden by what `cpp_local_scopes` records for its
        # caller, which the resolver reads (PR #2948).
        if (
            ctx.language != cs.SupportedLanguage.DART
            or cs.SEPARATOR_DOT in call_name
            or _dart_through_this(call_node)
        ):
            return False
        point = call_node.start_byte
        if ctx.dart_bindings is None:
            ctx.dart_bindings = dart_utils.dart_binding_spans(ctx.caller_node)
        return any(
            start <= point < end for start, end in ctx.dart_bindings.get(call_name, ())
        )

    def _judge_resolved_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        # What the name lookup found, checked against what the call site says.
        if ctx.is_js_ts:
            return self._judge_js_callee(ctx, call_node, call_name, callee_info)
        if ctx.is_csharp and call_node.type in _OBJECT_CREATION_NODE_TYPES:
            return self._csharp_construction_by_arity(call_node, call_name, callee_info)
        if callee_info is None:
            return None
        # Both PHP member operators supply just the bare method name to
        # lookup. Even an exact lexical function is unreachable through them.
        if (
            ctx.language == cs.SupportedLanguage.PHP
            and call_node.type in cs.PHP_MEMBER_CALL_TYPES
            and (
                callee_info[0] != cs.NodeLabel.METHOD
                or (
                    ctx.class_context == callee_info[1].rpartition(cs.SEPARATOR_DOT)[0]
                    and not _calls_through_this(ctx.language, call_node)
                )
            )
        ):
            return None
        if (
            ctx.language == cs.SupportedLanguage.LUA
            and self._resolver.last_resolution == cs.EdgeResolution.HEURISTIC
            and self._lua_guess_is_out_of_reach(
                ctx, call_node, call_name, callee_info[1]
            )
        ):
            return None
        return callee_info

    def _judge_js_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        dots = call_name.count(cs.SEPARATOR_DOT)
        member = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if dots >= 2 and member is not None and _ts_cast_receiver_call_name(member):
            # A namespace-qualified cast names the instance type. A
            # plain `ns.Child.run()` still names the class.
            name, _, method = call_name.rpartition(cs.SEPARATOR_DOT)
            if owner := self._js_qualified_class(name, ctx.module_qn):
                self._resolver.last_verdict = cs.EdgeResolution.EXACT
                return self._resolver._js_instance_member(owner, method)
        if member is not None and (awaited := _js_awaited_receiver(member)):
            owner = self._js_awaited_class(ctx, awaited)
            return self._js_declared_instance_member(owner, member) if owner else None
        if dots == 1 and self._js_hidden_class_receiver(
            ctx, call_node, call_name, callee_info[1] if callee_info else None
        ):
            # `Api?.load()` and `Api.load()` both read the nearer value, so
            # the class of that name is a guess until its declaration says
            # what it holds.
            self._resolver.last_verdict = cs.HeuristicKind.RECEIVER_NAME
        if self._resolver.last_resolution == cs.EdgeResolution.HEURISTIC:
            return self._judge_js_member_pick(ctx, call_node, call_name, callee_info)
        return callee_info

    def _lua_guess_is_out_of_reach(
        self, ctx: _CallScanContext, call_node: Node, call_name: str, target: str
    ) -> bool:
        # Moving a callback under its actual owner must not make a
        # same-named local or library call jump to a different closure.
        callee = call_node.child_by_field_name(cs.FIELD_NAME)
        if callee is not None and callee.type == cs.TS_LUA_IDENTIFIER:
            if lua_utils.is_callback_value(callee):
                return True
            parent = target.rpartition(cs.SEPARATOR_DOT)[0]
            if self._lua_local_owner(ctx, callee) == parent:
                # `function _M.get()` inside `new` calls a local of `new`,
                # though its own name does not say where it is written.
                self._resolver.last_verdict = cs.EdgeResolution.EXACT
                return False
            if (
                self._resolver.function_registry.get(parent) == cs.NodeLabel.FUNCTION
                and ctx.caller_qn != parent
                and not ctx.caller_qn.startswith(f"{parent}{cs.SEPARATOR_DOT}")
            ):
                return True
        parts = lua_utils.split_member_call(call_name)
        return parts is not None and parts[2] in cs.LUA_STDLIB_MEMBERS.get(parts[0], ())

    def _lua_local_owner(self, ctx: _CallScanContext, callee: Node) -> str | None:
        owner = lua_utils.local_owner(callee)
        recorded = self._recorded_caller(owner, ctx.module_qn) if owner else None
        return recorded.qualified_name if recorded else None

    def _js_hidden_class_receiver(
        self, ctx: _CallScanContext, call: Node, call_name: str, target: str | None
    ) -> bool:
        name, dot, _ = call_name.partition(cs.SEPARATOR_DOT)
        imports = self._resolver.import_processor.import_mapping.get(ctx.module_qn, {})
        owner = imports.get(name, f"{ctx.module_qn}{dot}{name}")
        if target is None:
            # A parameter can already have vetoed the import. Its declared
            # instance type still gets a chance to answer the member.
            if name not in imports or name not in self._resolver.js_parameter_names.get(
                ctx.caller_qn, ()
            ):
                return False
        elif owner != target.rpartition(cs.SEPARATOR_DOT)[0]:
            return False
        if self._resolver.function_registry.get(owner) != NodeType.CLASS:
            return False
        func = call.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None or func.type != cs.TS_MEMBER_EXPRESSION:
            return False
        receiver = js_ts_utils.receiver_operand(
            func.child_by_field_name(cs.FIELD_OBJECT)
        )
        js = self._resolver.type_inference.js_type_inference
        return (
            receiver is not None
            and receiver.type == cs.TS_IDENTIFIER
            and js._js_bound_by_enclosing_callable(
                receiver, name, ctx.language, _js_own_named_class(receiver, name)
            )
        )

    def _csharp_construction_by_arity(
        self,
        creation_node: Node,
        call_name: str,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        # The name lookup ignores type arguments, so `new PB<int>(...)` and
        # `new PB(...)` land on one of the twins `PB` and `PB<TResult>`; the
        # written arity moves it to the type C# constructs (issue #2579).
        if callee_info is None or callee_info[0] != cs.NodeLabel.CLASS:
            return callee_info
        engine = self._resolver.type_inference.csharp_type_inference
        if creation_node.type == cs.TS_OBJECT_CREATION_EXPRESSION:
            type_node = creation_node.child_by_field_name(cs.FIELD_TYPE)
        elif (type_node := self._csharp_target_type_node(creation_node)) is None:
            # An argument's `new(...)`, typed by a parameter whose signature
            # spells no arity: a name with a twin of another arity stays
            # unresolved rather than guessed.
            if engine.arity_index().has_twin(callee_info[1]):
                return None
            return callee_info
        if type_node is None or not (written := safe_decode_text(type_node)):
            return callee_info
        # Only a written path the call name spells whole: `new Outer<int>.Inner()`
        # is looked up as `Outer`, whose arity the text does not give.
        if csharp_utils.normalize_csharp_type_name(type_node) != call_name:
            return callee_info
        arity = csharp_utils.generic_arity_of_type_text(written)
        return callee_info[0], engine.arity_twin(callee_info[1], arity)

    def _judge_js_member_pick(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        # The resolver binds `recv.m()` on a receiver it could not type to the
        # one visible class defining `m`, and calls that a heuristic (issue
        # #2609); with several visible, or none, it binds nothing. What the
        # receiver is declared as here can settle the call. A concrete
        # first-party class selects its own instance method, even with
        # several visible candidates (#3050). A library or built-in type
        # cannot be the first-party class a name lookup picked.
        if (func := self._js_member_callee(call_node)) is None:
            return callee_info
        receiver = func.child_by_field_name(cs.FIELD_OBJECT)
        if self._is_js_global_member(ctx, call_name, receiver):
            return None
        declared = self._js_receiver_declaration(ctx, receiver)
        if declared is None:
            if target := self._js_imported_static_target(ctx, receiver, func):
                self._resolver.last_verdict = cs.EdgeResolution.EXACT
                return target
            return callee_info
        if declared.foreign:
            return None
        class_qn = self._resolver._follow_reexports(declared.qn)
        if declared.from_chain and (target := self._js_chained_member(class_qn, func)):
            self._resolver.last_verdict = cs.EdgeResolution.EXACT
            return target
        if callee_info is None or not self._js_class_owns(class_qn, callee_info):
            if target := self._js_declared_instance_member(class_qn, func):
                return target
            # The declaration brings its class into view for this receiver,
            # as importing the class would: an imported alias may be all that
            # names it here (`h: Handler` for `type Handler = Box`), and
            # adding it to the whole module made every other receiver's call
            # ambiguous (issue #3276). A class already in view changes
            # nothing.
            callee_info = self._resolver._resolve_js_member_call_unique(
                call_name, ctx.module_qn, class_qn
            )
        if callee_info is not None and self._js_class_owns(class_qn, callee_info):
            self._resolver.last_verdict = cs.EdgeResolution.EXACT
        return callee_info

    def _is_js_global_member(
        self, ctx: _CallScanContext, call_name: str, receiver: Node | None
    ) -> bool:
        """Whether a call's receiver is a built-in value spelled through the
        global object (`globalThis.console`), and not a property the project
        itself adds to it."""
        if (
            receiver is None
            or receiver.type != cs.TS_MEMBER_EXPRESSION
            or not call_name.startswith(f"{cs.JS_GLOBAL_THIS}.")
        ):
            return False
        root = receiver.child_by_field_name(cs.FIELD_OBJECT)
        member = safe_decode_text(receiver.child_by_field_name(cs.FIELD_PROPERTY))
        if (
            root is None
            or root.type != cs.TS_IDENTIFIER
            or member not in cs.JS_GLOBAL_VALUE_NAMES
        ):
            return False
        namespace = self._js_identifier_declaration(ctx, root)
        return namespace is not None and namespace.foreign

    def _js_member_callee(self, call_node: Node) -> Node | None:
        func = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if func is not None and func.type in cs.TS_JS_PREFIXED_CALLEES:
            # `await recv.m<T>(x)`: the receiver sits under the operator.
            func = self._prefixed_generic_callee(func)
        if func is None or func.type != cs.TS_MEMBER_EXPRESSION:
            return None
        return func

    def _js_chained_member(self, class_qn: str, func: Node) -> tuple[str, str] | None:
        member = safe_decode_text(func.child_by_field_name(cs.FIELD_PROPERTY))
        target = (
            self._resolver._try_resolve_method(class_qn, member) if member else None
        )
        return target if target and self._js_class_owns(class_qn, target) else None

    def _js_imported_static_target(
        self, ctx: _CallScanContext, receiver: Node | None, func: Node
    ) -> tuple[str, str] | None:
        # A barrel re-exports the class, not each static method. Resolve
        # its name at the receiver so a local binding still wins (#3008).
        if receiver is None or receiver.type != cs.TS_IDENTIFIER:
            return None
        name = safe_decode_text(receiver)
        imports = self._resolver.import_processor
        if (
            not name
            or name not in imports.import_mapping.get(ctx.module_qn, {})
            or imports.binds_js_whole_module(ctx.module_qn, name)
            or self._js_factory_is_shadowed(receiver, name)
            or self._js_innermost_introduction(receiver, name) is not None
        ):
            return None
        owner = self._resolver._named_class(
            name, ctx.module_qn, ctx.language, receiver.start_byte
        )
        prop = func.child_by_field_name(cs.FIELD_PROPERTY)
        if not owner or prop is None or not (method := safe_decode_text(prop)):
            return None
        return self._resolver._js_static_member_target(owner, method)

    def _js_class_owns(self, class_qn: str, callee_info: tuple[str, str]) -> bool:
        # The callee is what the class's instances run: an instance member of
        # the class, or of a base that no class nearer in the chain hides. A
        # pick of `Base.size` on a `Box` overriding `size` names the wrong
        # method, and so does a static `size`, which no instance reaches
        # (issue #3276).
        owner_qn, _, method = callee_info[1].rpartition(cs.SEPARATOR_DOT)
        for ancestor in self._resolver._mro(class_qn):
            if ancestor == owner_qn:
                return not self._js_declares_static_member(owner_qn, method)
            if self._js_hides_instance_member(ancestor, method):
                return False
        return False

    def _js_hides_instance_member(self, class_qn: str, method: str) -> bool:
        # Whether the class declares `method` for its instances, hiding a
        # base's: as a method, accessor, field, overload or abstract
        # signature, all of which TypeScript reads as the class's own member
        # (an abstract one is what each concrete subclass supplies). A static
        # member belongs to the class, not its instances, so it hides nothing.
        registered = (
            f"{class_qn}{cs.SEPARATOR_DOT}{method}" in self._resolver.function_registry
        )
        sides = self._resolver.type_inference.js_member_sides(class_qn, method)
        if sides is None:
            # No class body to read (an interface, a constructor function):
            # a member registered under it is the nearer declaration, as an
            # `interface IFoo extends IBase` restating `size` is IFoo's.
            return registered
        instance, static = sides
        # A member registered with no declaration in the body comes from
        # outside it: a merged `interface` (a mixin's), a prototype write.
        return instance or (registered and not static)

    def _js_declares_static_member(self, class_qn: str, method: str) -> bool:
        # The pick may be the class's static `method`, which no instance
        # reaches. Beside an instance member of the name, a static field
        # registers nothing, so the pick is the instance one; a static method
        # may be the pick.
        sides = self._resolver.type_inference.js_member_sides(class_qn, method)
        if sides is None or not sides[1]:
            return False
        return (
            not sides[0]
            or self._resolver._js_static_member_target(class_qn, method) is not None
        )

    def _js_declared_instance_member(
        self, class_qn: str, member: Node
    ) -> tuple[str, str] | None:
        if (
            self._resolver.function_registry.get(class_qn)
            in (NodeType.CLASS, NodeType.FUNCTION)
            and (prop := member.child_by_field_name(cs.FIELD_PROPERTY))
            and (method := safe_decode_text(prop))
            and (target := self._resolver._js_instance_member(class_qn, method))
            and self._js_member_is_exposed(
                target[1].rpartition(cs.SEPARATOR_DOT)[0], method
            )
        ):
            self._resolver.last_verdict = cs.EdgeResolution.EXACT
            return target
        return None

    def _js_awaited_class(self, ctx: _CallScanContext, expression: Node) -> str | None:
        """Read the fulfilled type of an awaited call in its factory's module."""
        inner = next(
            (n for n in expression.named_children if n.type != cs.TS_COMMENT), None
        )
        call = js_ts_utils.receiver_operand(inner)
        if not call or call.type != cs.TS_CALL_EXPRESSION:
            return None
        func = js_ts_utils.receiver_operand(call.child_by_field_name(cs.FIELD_FUNCTION))
        if not func or func.type not in (cs.TS_IDENTIFIER, cs.TS_MEMBER_EXPRESSION):
            return None
        name = (
            js_ts_utils.extract_method_call(func)
            if func.type == cs.TS_MEMBER_EXPRESSION
            else safe_decode_text(func)
        )
        if not name:
            return None
        head, _, method = name.partition(cs.SEPARATOR_DOT)
        js = self._resolver.type_inference.js_type_inference
        if js._js_bound_by_enclosing_scope(func, head, ctx.language):
            # Not the module's binding, but a nearer one.
            nearer = None if method else self._js_nearer_function(ctx, func, head)
            if nearer is None or ctx.language is None:
                return None
            return self._resolver.js_returned_class(
                js._chain_return_type(nearer, ctx.module_qn, ctx.language, awaited=True)
            )
        factory = self._js_awaited_factory(ctx, head, method)
        if factory is None:
            return None
        target, static = factory
        return self._resolver._js_return_class(target, static=static, awaited=True)

    def _js_awaited_factory(
        self, ctx: _CallScanContext, head: str, method: str
    ) -> tuple[str, bool] | None:
        """(what the module's own `head()` or `head.method()` runs, whether
        that is a class's static method)."""
        resolver = self._resolver
        target = self._js_module_binding(ctx.module_qn, head)
        if target is not None:
            if not method:
                return target, False
            found = resolver._js_static_member_target(target, method)
            return (found[1], True) if found else None
        # A namespace import binds the module itself, so the awaited
        # call is a free function reached through its exports.
        modules = resolver.import_processor.import_mapping
        namespace = modules.get(ctx.module_qn, {}).get(head)
        if not namespace or not method:
            return None
        exported = resolver._try_resolve_js_namespace_member(
            namespace, method, ctx.language
        )
        if not exported or exported[0] != NodeType.FUNCTION:
            return None
        return exported[1], False

    def _js_nearer_function(
        self, ctx: _CallScanContext, func: Node, name: str
    ) -> Node | None:
        """The function a block or a callable around `func` gives `name`."""
        declared = js_ts_utils.enclosing_value_declaration(func, name)
        if declared is None:
            return None
        if declared.type == cs.TS_VARIABLE_DECLARATOR:
            value = js_ts_utils.receiver_operand(
                declared.child_by_field_name(cs.FIELD_VALUE)
            )
            if value is None or self._js_may_be_rewritten(func, name, value):
                return None
            declared = value
        if (
            declared.type not in cs.JS_TS_FUNCTION_NODES
            or (owner := self._recorded_caller(declared, ctx.module_qn)) is None
        ):
            return None
        # A parameter or a loop's name can be nearer still, which the lookup
        # of the call itself knows.
        resolver = self._resolver
        judged = resolver.last_verdict
        try:
            found = resolver.resolve_function_call(
                name,
                ctx.module_qn,
                ctx.local_var_types,
                ctx.class_context,
                ctx.caller_qn,
                ctx.language,
                call_point=func.start_byte,
            )
        finally:
            resolver.last_verdict = judged
        return declared if found and found[1] == owner.qualified_name else None

    def _js_receiver_declaration(
        self, ctx: _CallScanContext | _JsValueContext, receiver: Node | None
    ) -> _ReceiverDeclaration | None:
        # Read h.store.client from the inside out, looking up each field
        # in its declaring module. A chain can be arbitrarily long (#3003).
        if (chain := _js_member_chain(receiver)) is None:
            return None
        root, fields = chain
        found, declared = (
            self._js_this_property_type(ctx, root, fields[-1])
            if fields
            else (False, None)
        )
        if found:
            fields.pop()
        else:
            declared = self._js_receiver_root(ctx, root)
        for field in reversed(fields):
            if declared is None or declared.foreign:
                return None
            class_qn = self._resolver._follow_reexports(declared.qn)
            key = (class_qn, field)
            if key not in self._js_property_types:
                self._js_property_types[key] = self._js_property_type(class_qn, field)
            declared = self._js_property_types[key]
        return declared

    def _js_this_property_type(
        self, ctx: _CallScanContext | _JsValueContext, receiver: Node, field: str
    ) -> tuple[bool, _ReceiverDeclaration | None]:
        # At `this` the syntax gives the class directly, even in a
        # class expression or anonymous default export with no qn path.
        if not self._js_instance_this(receiver):
            return False, None
        node = receiver.parent
        while node is not None and node.type not in _JS_TS_ANY_CLASS_NODES:
            node = node.parent
        if node is None:
            return False, None
        return self._js_own_property_type(node, field, ctx.language, ctx.module_qn)

    def _js_receiver_root(
        self, ctx: _CallScanContext | _JsValueContext, receiver: Node
    ) -> _ReceiverDeclaration | None:
        if receiver.type == cs.TS_AS_EXPRESSION:
            cast = receiver.named_children[-1] if receiver.named_children else None
            return self._ts_type_declaration(cast, ctx.module_qn) if cast else None
        if receiver.type == cs.TS_THIS:
            if ctx.class_context and self._js_instance_this(receiver):
                return _ReceiverDeclaration(ctx.class_context, foreign=False)
            return None
        if receiver.type == cs.TS_IDENTIFIER:
            return self._js_identifier_declaration(ctx, receiver)
        if receiver.type == cs.TS_SUBSCRIPT_EXPRESSION:
            return self._js_subscript_declaration(ctx, receiver)
        return None

    def _js_identifier_declaration(
        self, ctx: _CallScanContext | _JsValueContext, ident: Node
    ) -> _ReceiverDeclaration | None:
        name = safe_decode_text(ident)
        if not name:
            return None
        intro = self._js_innermost_introduction(ident, name, ctx)
        if intro is None:
            return self._js_global_declaration(name, ctx.module_qn)
        kind, value = intro
        if kind == _JS_DECL_PARAM and value is not None:
            return self._js_param_declaration(ctx, value, name)
        if kind == _JS_DECL_PLAIN and value is not None:
            if annotation := _js_declarator_annotation(value):
                return self._ts_annotation_declaration(annotation, ctx.module_qn)
            # Value reads have no flow spans here. Trust the resolver's
            # local types, never recover a possibly stale initializer.
            if isinstance(ctx, _JsValueContext) or self._js_initializer_is_stale(
                ctx, ident, name, value
            ):
                return None
            if result := self._js_result_declaration(ctx, value):
                return result
        class_qn = self._js_introduction_class_qn(
            kind, value, name, ctx.module_qn, depth=0
        )
        return _ReceiverDeclaration(class_qn, foreign=False) if class_qn else None

    def _js_global_declaration(
        self, name: str, module_qn: str
    ) -> _ReceiverDeclaration | None:
        # Without a lexical binding, Date.now and console.log have
        # known external receivers. Decide this at the use, outside the
        # module cache: a sibling caller may take a parameter named console.
        if (
            name in cs.JS_GLOBAL_VALUE_NAMES
            and name
            not in self._resolver.import_processor.import_mapping.get(module_qn, {})
            and f"{module_qn}.{name}" not in self._resolver.function_registry
        ):
            return _ReceiverDeclaration(name, foreign=True)
        return None

    def _js_initializer_is_stale(
        self, ctx: _CallScanContext, ident: Node, name: str, value: Node
    ) -> bool:
        # An untyped write or an ambiguous join invalidated the
        # initializer. A fresh lookup must not resurrect its class. A name
        # declared once has no span to say so, only its writes.
        if (
            ctx.span_bindings
            and self._narrowest_span_binding(
                name, ident.start_byte, ctx.span_bindings, ctx.span_bindings_by_name
            )
            == cs.UNTYPED_SPAN_BINDING
        ):
            return True
        return self._js_may_be_rewritten(ident, name, value)

    def _js_may_be_rewritten(self, ident: Node, name: str, value: Node) -> bool:
        """Whether `ident`, a read of the `name` initialised with `value`, may
        come after another write to it."""
        root = ident
        while root.parent is not None:
            root = root.parent
        return any(
            _js_may_run_before(target, ident, value)
            and self._js_innermost_introduction(target, name) == (_JS_DECL_PLAIN, value)
            for target in js_ts_utils.js_ts_writes(root).get(name, ())
        )

    def _js_result_declaration(
        self, ctx: _CallScanContext, value: Node
    ) -> _ReceiverDeclaration | None:
        """The class of a local initialised with an awaited call, or with a
        call made on another call's result."""
        operand = js_ts_utils.receiver_operand(value)
        if operand and operand.type == cs.TS_AWAIT_EXPRESSION:
            owner = self._js_awaited_class(ctx, operand)
            return _ReceiverDeclaration(owner, foreign=False) if owner else None
        # A local assigned new Child().fluent() takes the same result
        # as an inline chain through that instance (#3099).
        if (
            value.type != cs.TS_CALL_EXPRESSION
            or not (func := value.child_by_field_name(cs.FIELD_FUNCTION))
            or func.type != cs.TS_MEMBER_EXPRESSION
            or not (obj := func.child_by_field_name(cs.FIELD_OBJECT))
            or obj.type not in (cs.TS_NEW_EXPRESSION, cs.TS_CALL_EXPRESSION)
            or not (text := safe_decode_text(value))
        ):
            return None
        result = self._resolver._infer_chained_object_type(
            text,
            ctx.module_qn,
            None,
            language=ctx.language,
            call_point=value.start_byte,
        )
        return (
            _ReceiverDeclaration(result, foreign=False, from_chain=True)
            if result
            else None
        )

    def _js_subscript_declaration(
        self, ctx: _CallScanContext | _JsValueContext, receiver: Node
    ) -> _ReceiverDeclaration | None:
        # `xs[0]` is an element of what `xs` is declared as.
        obj = receiver.child_by_field_name(cs.FIELD_OBJECT)
        if obj is None or obj.type != cs.TS_IDENTIFIER:
            return None
        index = receiver.child_by_field_name(cs.TS_FIELD_INDEX)
        if index is None or index.type in cs.TS_PROPERTY_NAME_INDEX_TYPES:
            return None
        annotation = self._js_identifier_annotation(obj)
        inner = next(iter(annotation.named_children), None) if annotation else None
        return (
            self._ts_element_declaration(inner, ctx.module_qn, _NO_TS_SCOPE)
            if inner is not None
            else None
        )

    def _js_identifier_annotation(self, ident: Node) -> Node | None:
        """The type annotation `ident` was introduced with, if any."""
        name = safe_decode_text(ident)
        intro = self._js_innermost_introduction(ident, name) if name else None
        if name is None or intro is None:
            return None
        kind, value = intro
        if value is None:
            return None
        if kind == _JS_DECL_PARAM:
            return self._js_param_annotation(value, name)
        declarator = value.parent if kind == _JS_DECL_PLAIN else None
        if declarator is not None and declarator.type == cs.TS_VARIABLE_DECLARATOR:
            return declarator.child_by_field_name(cs.FIELD_TYPE)
        return None

    def _js_param_declaration(
        self, ctx: _CallScanContext | _JsValueContext, callable_node: Node, name: str
    ) -> _ReceiverDeclaration | None:
        annotation = self._js_param_annotation(callable_node, name)
        if annotation is not None:
            return self._ts_annotation_declaration(annotation, ctx.module_qn)
        jsdoc_type = self._jsdoc_param_type(callable_node, name, ctx.language)
        if jsdoc_type is None:
            return None
        return self._jsdoc_type_declaration(jsdoc_type, callable_node, ctx.module_qn)

    def _js_param_annotation(self, callable_node: Node, name: str) -> Node | None:
        for param in self._js_callable_params(callable_node):
            if (
                param.type in (cs.TS_REQUIRED_PARAMETER, cs.TS_OPTIONAL_PARAMETER)
                and self._js_param_binds_name(param, name)
                and (annotation := param.child_by_field_name(cs.FIELD_TYPE)) is not None
            ):
                return annotation
        return None

    @staticmethod
    def _js_callable_params(callable_node: Node) -> list[Node]:
        # `(a, b) => ...` lists them under `parameters`; a bare `a => ...`
        # holds its one identifier under `parameter`.
        params: list[Node] = []
        for field in (cs.FIELD_PARAMETERS, cs.FIELD_PARAMETER):
            node = callable_node.child_by_field_name(field)
            if node is None:
                continue
            if node.type == cs.TS_IDENTIFIER:
                params.append(node)
            else:
                params.extend(node.named_children)
        return params

    @staticmethod
    def _js_param_binds_name(param: Node, name: str) -> bool:
        pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN)
        return (
            pattern is not None
            and pattern.type == cs.TS_IDENTIFIER
            and safe_decode_text(pattern) == name
        )

    @staticmethod
    def _jsdoc_param_type(
        callable_node: Node, name: str, language: cs.SupportedLanguage
    ) -> str | None:
        doc = extract_definition_docstring(callable_node, language)
        if not doc:
            return None
        templates = {
            template.strip()
            for names in re.findall(
                "@template\\s+(?:\\{[^{}]*\\}\\s+)?([A-Za-z_$][\\w$]*(?:\\s*,\\s*[A-Za-z_$][\\w$]*)*)",
                doc,
            )
            for template in names.split(cs.CHAR_COMMA)
        }
        for type_text, param_name in re.findall(
            "@param\\s+\\{([^{}]*)\\}\\s+\\[?([A-Za-z_$][\\w$]*)", doc
        ):
            if param_name != name:
                continue
            # An `@template T` names no type the project or the platform
            # defines, so `{T}` is left unread rather than taken as foreign.
            bare = type_text.strip().strip(cs.JSDOC_TYPE_MODIFIER_CHARS)
            return None if bare in templates else type_text.strip()
        return None

    def _jsdoc_type_declaration(
        self, type_text: str, anchor: Node, module_qn: str
    ) -> _ReceiverDeclaration | None:
        # Only the plain forms are read: `{A}`, `{?A}`, `{A=}`, `{ns.A}`, and
        # `{*}` for any. A union, a record or a function type stays unread.
        if type_text in cs.JSDOC_ANY_TYPES:
            return _ReceiverDeclaration(type_text, foreign=True)
        bare = type_text.strip(cs.JSDOC_TYPE_MODIFIER_CHARS)
        if not re.fullmatch("[A-Za-z_$][\\w$]*(?:\\.[A-Za-z_$][\\w$]*)*", bare):
            return None
        return self._ts_type_name_declaration(bare, anchor, module_qn)

    def _js_property_type(
        self, class_qn: str, field: str
    ) -> _ReceiverDeclaration | None:
        inference = self._resolver.type_inference
        for owner in self._resolver._mro(class_qn):
            located = inference._js_qn_path(owner)
            if located is None:
                return None
            root, language, module_qn, path = located
            body = js_ts_utils.find_class_body_at(root, path)
            if body is None or (class_node := body.parent) is None:
                return None
            found, declared = self._js_own_property_type(
                class_node, field, language, module_qn
            )
            if found:
                return declared
        return None

    def _js_own_property_type(
        self,
        class_node: Node,
        field: str,
        language: cs.SupportedLanguage,
        module_qn: str,
    ) -> tuple[bool, _ReceiverDeclaration | None]:
        # An untyped field, method or setter hides any inherited field.
        fields = [
            declared.node
            for declared in declared_fields(class_node, language)
            if declared.name == field and not declared.is_static
        ]
        for node in fields:
            if stated := self._js_stated_field_type(node, language, module_qn):
                return True, *stated
        body = class_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return False, None
        if (getter := _js_getter(body, field)) is not None:
            result = getter.child_by_field_name(cs.FIELD_RETURN_TYPE)
            return True, self._ts_annotation_declaration(
                result, module_qn
            ) if result else None
        writes = self._js_this_field_writes(class_node, field)
        if writes is None:
            return True, None
        values = [
            initial
            for node in fields
            if (initial := node.child_by_field_name(cs.FIELD_VALUE))
        ]
        if (
            language == cs.SupportedLanguage.JS
            and not values
            and len(writes) == 1
            and (documented := self._js_documented_write(writes[0], module_qn))
        ):
            return True, documented
        if values or writes:
            return True, self._js_agreed_class(values + writes, module_qn)
        js = self._resolver.type_inference.js_type_inference
        return js.member_sides(body, field)[0], None

    def _js_stated_field_type(
        self, declaration: Node, language: cs.SupportedLanguage, module_qn: str
    ) -> tuple[_ReceiverDeclaration | None] | None:
        """What a field's annotation or JSDoc types it as, None inside for a
        type that names no class, or None when neither states one."""
        if annotation := declaration.child_by_field_name(cs.FIELD_TYPE):
            return (self._ts_annotation_declaration(annotation, module_qn),)
        if language == cs.SupportedLanguage.JS and (
            documented := self._js_documented_field(declaration, module_qn)
        ):
            return (documented,)
        return None

    def _js_documented_write(
        self, value: Node, module_qn: str
    ) -> _ReceiverDeclaration | None:
        # `/** @type {Client} */ this.client = make();`
        assignment = value.parent
        statement = assignment.parent if assignment is not None else None
        if statement is None or statement.type != cs.TS_EXPRESSION_STATEMENT:
            return None
        return self._js_documented_field(statement, module_qn)

    def _js_documented_field(
        self, declaration: Node, module_qn: str
    ) -> _ReceiverDeclaration | None:
        doc = extract_definition_docstring(declaration, cs.SupportedLanguage.JS)
        if doc and (match := re.search(r"@type\s+\{([^{}]*)\}", doc)):
            return self._jsdoc_type_declaration(
                match[1].strip(), declaration, module_qn
            )
        return None

    def _js_agreed_class(
        self, values: list[Node], module_qn: str
    ) -> _ReceiverDeclaration | None:
        # The one class every value constructs; none, or any disagreement or
        # untypable value, proves nothing.
        class_qns = {
            self._js_value_type_class_qn(value, module_qn, depth=0) for value in values
        }
        if len(class_qns) != 1 or (class_qn := class_qns.pop()) is None:
            return None
        return _ReceiverDeclaration(class_qn, foreign=False)

    def _js_this_field_writes(self, class_node: Node, field: str) -> list[Node] | None:
        # Every value instance code in the class body assigns to `this.f`, or
        # None when some write to it gives no single value to type: a
        # computed key (`this[k] = ...`, which may be `f`), a destructuring
        # target, a compound operator or an update.
        body = class_node.child_by_field_name(cs.FIELD_BODY)
        values: list[Node] = []
        stack: list[Node] = list(body.children) if body is not None else []
        while stack:
            node = stack.pop()
            if node.type in _JS_TS_ANY_CLASS_NODES:
                continue
            if node.type in _JS_FIELD_WRITE_TYPES:
                written = self._js_field_write_values(node, field)
                if written is None:
                    return None
                values.extend(written)
            stack.extend(node.children)
        return values

    def _js_field_write_values(self, node: Node, field: str) -> list[Node] | None:
        # What one write expression assigns to `this.f`: nothing when it
        # writes elsewhere, its right-hand side for a plain `=`, and None
        # when it may write `f` with no value to type (see the caller).
        target = node.child_by_field_name(
            cs.TS_JS_FIELD_ARGUMENT
            if node.type == cs.TS_JS_UPDATE_EXPRESSION
            else cs.FIELD_LEFT
        )
        writes = self._js_writes_this_field(target, field)
        if writes is None:
            return None
        if not writes:
            return []
        value = node.child_by_field_name(cs.TS_FIELD_RIGHT)
        if node.type != cs.TS_JS_ASSIGNMENT_EXPRESSION or value is None:
            return None
        return [value]

    def _js_writes_this_field(self, target: Node | None, field: str) -> bool | None:
        # Whether an assignment target writes the instance field `field`:
        # None when it may or may not (a computed key, or the field inside a
        # destructuring pattern, whose value is not the right-hand side).
        if target is None:
            return False
        if target.type in (cs.TS_MEMBER_EXPRESSION, cs.TS_SUBSCRIPT_EXPRESSION):
            return self._js_this_target_field(target, field)
        stack = [target]
        while stack:
            node = stack.pop()
            if node.type in (cs.TS_MEMBER_EXPRESSION, cs.TS_SUBSCRIPT_EXPRESSION):
                if self._js_this_target_field(node, field) is not False:
                    return None
                continue
            stack.extend(node.named_children)
        return False

    def _js_this_target_field(self, target: Node, field: str) -> bool | None:
        if not self._js_instance_this(target.child_by_field_name(cs.FIELD_OBJECT)):
            return False
        if target.type == cs.TS_MEMBER_EXPRESSION:
            prop = target.child_by_field_name(cs.FIELD_PROPERTY)
            return prop is not None and safe_decode_text(prop) == field
        index = target.child_by_field_name(cs.TS_FIELD_INDEX)
        if index is None or index.type != cs.TS_STRING:
            return None
        parts = index.named_children
        if any(part.type != cs.TS_STRING_FRAGMENT for part in parts):
            return None
        return "".join(safe_decode_text(part) or "" for part in parts) == field

    def _js_instance_this(self, node: Node | None) -> bool:
        # `this` naming an instance of the enclosing class: in an instance
        # method or instance field (arrows inherit it), never in a static
        # method, static field or static block, where it is the class.
        if (
            node is None
            or node.type != cs.TS_THIS
            or not self._js_this_binds_to_enclosing_class(node)
        ):
            return False
        current = node.parent
        while current is not None:
            if current.type == cs.TS_CLASS_STATIC_BLOCK:
                return False
            if current.type in _JS_CLASS_MEMBER_TYPES:
                return not any(child.type == cs.TS_STATIC for child in current.children)
            current = current.parent
        return True

    def _ts_annotation_declaration(
        self, annotation: Node, module_qn: str
    ) -> _ReceiverDeclaration | None:
        inner = next(iter(annotation.named_children), None)
        return self._ts_type_declaration(inner, module_qn) if inner else None

    def _ts_type_declaration(
        self, node: Node, module_qn: str, scope: _TsTypeScope = _NO_TS_SCOPE
    ) -> _ReceiverDeclaration | None:
        node_type = node.type
        if scope.depth > cs.TS_ALIAS_MAX_DEPTH:
            return None
        if node_type in ("predefined_type", cs.TS_ARRAY_TYPE, "tuple_type"):
            # `any`, `unknown`, `string`, `A[]`: nothing the project defines.
            return _ReceiverDeclaration(safe_decode_text(node) or "", foreign=True)
        if node_type in (cs.TS_PARENTHESIZED_TYPE, cs.TS_READONLY_TYPE):
            inner = next(iter(node.named_children), None)
            return self._ts_type_declaration(inner, module_qn, scope) if inner else None
        if node_type == cs.TS_UNION_TYPE:
            return self._ts_union_declaration(node, module_qn, scope)
        if node_type in (cs.TS_TYPE_IDENTIFIER, cs.TS_NESTED_TYPE_IDENTIFIER):
            # `Box` or `ns.Box`, read in the same scope: a dotted name read
            # afresh restarted the alias depth, so `A = b.B` and `B = a.A`
            # recursed until the stack ran out (issue #3276).
            return self._ts_type_identifier_declaration(node, module_qn, scope)
        if node_type == cs.TS_GENERIC_TYPE:
            return self._ts_generic_declaration(node, module_qn, scope)
        return None

    def _ts_type_identifier_declaration(
        self, node: Node, module_qn: str, scope: _TsTypeScope
    ) -> _ReceiverDeclaration | None:
        name = safe_decode_text(node)
        if not name:
            return None
        if name in scope.bindings:
            # A type parameter of an alias being read: what it was bound to.
            arg = scope.bindings[name]
            return self._ts_type_declaration(
                arg.node, arg.module_qn, arg.scope._replace(depth=scope.depth + 1)
            )
        return self._ts_type_name_declaration(name, node, module_qn, None, scope)

    def _ts_element_declaration(
        self, node: Node, module_qn: str, scope: _TsTypeScope
    ) -> _ReceiverDeclaration | None:
        """What `xs[i]` is, for `xs` declared as `node` (issue #3276): the
        element of `T[]`, `readonly T[]`, `Array<T>` or an alias of one."""
        if scope.depth > cs.TS_ALIAS_MAX_DEPTH:
            return None
        node_type = node.type
        if node_type in (cs.TS_PARENTHESIZED_TYPE, cs.TS_READONLY_TYPE):
            inner = next(iter(node.named_children), None)
            return (
                self._ts_element_declaration(inner, module_qn, scope) if inner else None
            )
        if node_type == cs.TS_ARRAY_TYPE:
            element = next(iter(node.named_children), None)
            return (
                self._ts_type_declaration(element, module_qn, scope)
                if element
                else None
            )
        if node_type not in (cs.TS_TYPE_IDENTIFIER, cs.TS_GENERIC_TYPE):
            return None
        name = _ts_type_reference_name(node)
        if not name:
            return None
        arguments = node.child_by_field_name(cs.TS_FIELD_TYPE_ARGUMENTS)
        if (
            name in cs.TS_INDEXABLE_GENERIC_NAMES
            and arguments is not None
            and self._ts_names_the_platform_type(name, node, module_qn)
        ):
            element = next(iter(arguments.named_children), None)
            return (
                self._ts_type_declaration(element, module_qn, scope)
                if element
                else None
            )
        aliased = self._ts_aliased_type(name, node, module_qn, arguments, scope)
        return (
            self._ts_element_declaration(aliased[0], aliased[1], aliased[2])
            if aliased is not None
            else None
        )

    def _ts_names_the_platform_type(
        self, name: str, anchor: Node, module_qn: str
    ) -> bool:
        # A module's own `type Array<T> = ...`, or an imported `Array`,
        # shadows the platform's: its element is what it declares.
        import_map = self._resolver.import_processor.import_mapping.get(module_qn) or {}
        declared = self._ts_named_type(name, anchor, module_qn)
        return name not in import_map and (declared is None or declared.foreign)

    def _ts_union_declaration(
        self, node: Node, module_qn: str, scope: _TsTypeScope = _NO_TS_SCOPE
    ) -> _ReceiverDeclaration | None:
        # `A | null` declares A. A wider union declares nothing usable unless
        # no member is first-party (`string | number`).
        members = [
            child
            for child in node.named_children
            if (safe_decode_text(child) or "") not in cs.TS_NULLISH_TYPE_TEXTS
        ]
        if len(members) == 1:
            return self._ts_type_declaration(members[0], module_qn, scope)
        # Read member by member, stopping at the first that is not foreign:
        # reading every one expanded aliases that refer back to each other
        # through unions (`W = V | V`, `V = W | W`) once per member at every
        # level, exponentially in the depth limit (issue #3276).
        if members and all(
            self._ts_declares_foreign(member, module_qn, scope) for member in members
        ):
            return _ReceiverDeclaration(safe_decode_text(node) or "", foreign=True)
        return None

    def _ts_declares_foreign(
        self, node: Node, module_qn: str, scope: _TsTypeScope
    ) -> bool:
        declared = self._ts_type_declaration(node, module_qn, scope)
        return declared is not None and declared.foreign

    def _ts_generic_declaration(
        self, node: Node, module_qn: str, scope: _TsTypeScope = _NO_TS_SCOPE
    ) -> _ReceiverDeclaration | None:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        name = safe_decode_text(name_node) if name_node is not None else None
        if not name:
            return None
        declared = self._ts_type_name_declaration(
            name,
            node,
            module_qn,
            node.child_by_field_name(cs.TS_FIELD_TYPE_ARGUMENTS),
            scope,
        )
        # TypeScript's own utility types are no value type of their own and
        # are read through. A name the project defines or a package exports
        # (`Wrapper<Cache>`, or an imported `Readonly`) is that type, whatever
        # its arguments, so only a name resolving to nothing is a utility.
        if declared is not None or name in cs.TS_UNSETTLED_UTILITY_TYPES:
            return declared
        if name in cs.TS_MEMBER_PRESERVING_UTILITY_TYPES:
            # `Readonly<A>` and friends keep A's members: A is the declaration.
            arguments = node.child_by_field_name(cs.TS_FIELD_TYPE_ARGUMENTS)
            first = next(iter(arguments.named_children), None) if arguments else None
            return self._ts_type_declaration(first, module_qn, scope) if first else None
        return None

    def _ts_type_name_declaration(
        self,
        name: str,
        anchor: Node,
        module_qn: str,
        arguments: Node | None = None,
        scope: _TsTypeScope = _NO_TS_SCOPE,
    ) -> _ReceiverDeclaration | None:
        # A first-party type alias is the type it stands for (issue #3276).
        aliased = self._ts_aliased_type(name, anchor, module_qn, arguments, scope)
        if aliased is not None:
            return self._ts_type_declaration(*aliased)
        return self._ts_named_type(name, anchor, module_qn)

    def _ts_aliased_type(
        self,
        name: str,
        anchor: Node,
        module_qn: str,
        arguments: Node | None,
        scope: _TsTypeScope,
    ) -> tuple[Node, str, _TsTypeScope] | None:
        """The target of the first-party alias `name` names, with its type
        parameters bound to `arguments` as written in `module_qn`."""
        declared = self._ts_named_type(name, anchor, module_qn)
        if declared is None:
            return None
        alias_module, _, alias_name = declared.qn.rpartition(cs.SEPARATOR_DOT)
        alias = self._resolver.ts_type_alias(alias_module, alias_name)
        value = alias.child_by_field_name(cs.FIELD_VALUE) if alias is not None else None
        if alias is None or value is None:
            return None
        parameters = alias.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS)
        names = [
            safe_decode_text(param.child_by_field_name(cs.FIELD_NAME))
            for param in (parameters.named_children if parameters is not None else [])
        ]
        written = arguments.named_children if arguments is not None else []
        bindings = {
            param: _TsTypeArg(arg, module_qn, scope)
            for param, arg in zip(names, written)
            if param
        }
        return value, alias_module, _TsTypeScope(bindings, scope.depth + 1)

    def _ts_named_type(
        self, name: str, anchor: Node, module_qn: str
    ) -> _ReceiverDeclaration | None:
        # A type name is first-party when an enclosing scope declares it, an
        # import supplies it from the project, or the module registers it.
        # A type parameter or a nested declaration is first-party too but has
        # no qn to compare, so it declares nothing usable. Foreign takes
        # proof: an import from a package, or a platform global (`Map`,
        # `URLSearchParams`, `HTMLElement`). Any other name may be a type
        # this pass cannot see (a JSDoc `@typedef`, a class-level `@template`,
        # an ambient declaration), so it declares nothing usable either.
        head, _, rest = name.partition(cs.SEPARATOR_DOT)
        top_level = self._ts_lexical_type(anchor, head)
        if top_level is not None:
            return (
                _ReceiverDeclaration(
                    f"{module_qn}{cs.SEPARATOR_DOT}{name}", foreign=False
                )
                if top_level
                else None
            )
        import_map = self._resolver.import_processor.import_mapping.get(module_qn) or {}
        if head in import_map:
            if self._resolver._is_external_import(head, module_qn):
                return _ReceiverDeclaration(name, foreign=True)
            head_qn = self._resolver._resolve_class_qn_from_type(
                head, import_map, module_qn
            )
            qn = f"{head_qn}{cs.SEPARATOR_DOT}{rest}" if rest else head_qn
            return _ReceiverDeclaration(qn, foreign=False) if qn else None
        local_qn = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        if local_qn in self._resolver.function_registry:
            return _ReceiverDeclaration(local_qn, foreign=False)
        if name in cs.JS_TS_GLOBAL_RECEIVER_TYPES:
            return _ReceiverDeclaration(name, foreign=True)
        return None

    @staticmethod
    def _ts_lexical_type(anchor: Node, name: str) -> bool | None:
        # Whether an enclosing scope declares the type `name`: True when the
        # module itself does, False when only a nested scope (a function, a
        # namespace) or a type-parameter list does, None when none does.
        current = anchor.parent
        while current is not None:
            params = current.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS)
            if params is not None and any(
                (param_name := param.child_by_field_name(cs.FIELD_NAME)) is not None
                and safe_decode_text(param_name) == name
                for param in params.named_children
            ):
                return False
            for child in current.named_children:
                declaration = (
                    child.child_by_field_name(cs.TS_DECLARATION)
                    if child.type == cs.TS_EXPORT_STATEMENT
                    else child
                )
                if (
                    declaration is not None
                    and declaration.type in cs.TS_TYPE_DECLARATION_NODES
                    and (decl_name := declaration.child_by_field_name(cs.FIELD_NAME))
                    is not None
                    and safe_decode_text(decl_name) == name
                ):
                    return current.parent is None
            current = current.parent
        return None

    def _resolve_scala_callee(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> _ScalaCallee:
        if call_node.type == cs.TS_SCALA_CALL_EXPRESSION:
            if (selected := self._scala_member_call(ctx, call_node)) is not None:
                return selected
        elif summoner := self._scala_summoner(ctx, call_node):
            return _ScalaCallee(True, summoner)
        # Named the way the compiler looks it up: the imports in scope at
        # the call, the file, its package's other files. A path-qualified
        # `new shop.Cart()` names no import, so only the package index
        # reaches it.
        return _ScalaCallee(
            *self._resolver.resolve_scala_callee(
                call_name,
                ctx.module_qn,
                call_node.start_byte,
                constructing=call_node.type == cs.TS_SCALA_INSTANCE_EXPRESSION,
            )
        )

    def _scala_inherited_call(
        self, ctx: _CallScanContext, node: Node, name: str
    ) -> _ScalaCallee | None:
        if not ctx.class_context or not (
            found := self._resolver.scala_member(
                ctx.class_context, name, self._scala_overload_choice(node)
            )
        ):
            return None
        if ctx.scala_bindings is None:
            ctx.scala_bindings = scala_utils.scala_bindings(ctx.caller_node)
        if scala_utils.scala_binding_at(ctx.scala_bindings, name, node.start_byte):
            return _ScalaCallee(True, None)
        local = f"{ctx.class_context}{cs.SEPARATOR_DOT}{name}"
        if found[1] == local or (
            self._resolver.function_registry.get(local) == cs.NodeLabel.FUNCTION
            and scala_utils.scala_local_def(node, name)
        ):
            return None
        return _ScalaCallee(True, found)

    def _scala_member_call(
        self, ctx: _CallScanContext, node: Node
    ) -> _ScalaCallee | None:
        function = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if function is not None and function.type == cs.TS_SCALA_GENERIC_FUNCTION:
            function = function.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if (
            function is not None
            and function.type == cs.TS_SCALA_IDENTIFIER
            and (name := safe_decode_text(function))
        ):
            return self._scala_inherited_call(ctx, node, name)
        if function is None or function.type != cs.TS_SCALA_FIELD_EXPRESSION:
            return None
        receiver = function.child_by_field_name(cs.FIELD_VALUE)
        member = safe_decode_text(function.child_by_field_name(cs.FIELD_FIELD))
        if receiver is None or not member:
            return _ScalaCallee(True, None)
        # The field expression is decisive even on a miss. A call on an
        # external value or a compiler-synthesized copy must never fall back
        # to a similarly named project method.
        is_super, parent = scala_utils.scala_super_receiver(receiver)
        if is_super:
            return _ScalaCallee(
                True,
                self._resolver.scala_super_member(
                    ctx.class_context,
                    member,
                    parent,
                    self._scala_overload_choice(node),
                ),
            )
        return _ScalaCallee(
            True, self._scala_receiver_member(ctx, node, receiver, member)
        )

    def _scala_receiver_member(
        self, ctx: _CallScanContext, node: Node, receiver: Node, member: str
    ) -> tuple[str, str] | None:
        if owner := self._resolver.import_processor.scala_semanticdb.receiver_type(
            ctx.module_qn, receiver
        ):
            return self._resolver.scala_member(owner, member)
        if receiver.type in (cs.TS_SCALA_IDENTIFIER, cs.TS_SCALA_FIELD_EXPRESSION):
            if name := safe_decode_text(receiver):
                return self._scala_named_selection(ctx, node, name, member)
        if (summoner := self._scala_summoner(ctx, receiver)) and (
            summoned := self._scala_result_type(summoner[1])
        ):
            # `Show[Int].show(x)` is read on what the `apply` returns.
            return self._resolver.scala_member(
                summoned, member, self._scala_overload_choice(node)
            )
        if type_name := scala_utils.scala_value_type_name(receiver):
            return self._resolver.resolve_scala_selection(
                type_name,
                member,
                ctx.module_qn,
                ctx.class_context,
                node.start_byte,
                choose=self._scala_overload_choice(node),
            )
        return None

    def _scala_summoner(
        self, ctx: _CallScanContext, node: Node
    ) -> tuple[str, str] | None:
        # `Show[Int]`: type arguments alone after an object call its `apply`.
        if node.type != cs.TS_SCALA_GENERIC_FUNCTION:
            return None
        function = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if function is None or not (name := scala_utils.stable_path(function)):
            return None
        owner = self._resolver.scala_object_qn(
            name, ctx.module_qn, node.start_byte, ctx.caller_qn
        )
        return self._resolver.scala_member(owner, cs.SCALA_APPLY) if owner else None

    def _scala_named_selection(
        self, ctx: _CallScanContext, node: Node, receiver: str, member: str
    ) -> tuple[str, str] | None:
        if ctx.scala_bindings is None:
            ctx.scala_bindings = scala_utils.scala_bindings(ctx.caller_node)
        binding = scala_utils.scala_binding_at(
            ctx.scala_bindings, receiver, node.start_byte
        )
        # A local's binding types it; an unbound name is an object named
        # outright. A local of unknown type is neither, so it binds nothing.
        receiver_type = binding.type_name if binding is not None else receiver
        if receiver_type is None:
            return None
        if receiver == cs.KEYWORD_SUPER:
            return self._resolver.scala_super_member(
                ctx.class_context, member, None, self._scala_overload_choice(node)
            )
        return self._resolver.resolve_scala_selection(
            receiver_type,
            member,
            ctx.module_qn,
            ctx.class_context,
            node.start_byte,
            object_scope=ctx.caller_qn if binding is None else None,
            called=node.type == cs.TS_SCALA_CALL_EXPRESSION,
            choose=self._scala_overload_choice(node),
        )

    def _scala_overload_choice(self, node: Node) -> Callable[[list[str]], str] | None:
        count = call_arity(node, cs.SupportedLanguage.SCALA)
        return None if count is None else partial(self._scala_overload, count)

    def _scala_overload(self, count: int, found: list[str]) -> str:
        """The method of `found`, listed in lookup order, `count` arguments call.

        An override inherits the defaults of the method it overrides and need
        not repeat them. So when only the overridden method seems to take the
        call, the override is what runs.
        """
        refused: dict[int | None, str] = {}
        for qn in found:
            if qn.endswith(cs.CHAR_PAREN_CLOSE):
                if java_signature_accepts(qn, count):
                    return self._java_overload(count, qn, found)
                continue
            for variant in self._resolver.function_registry.variants(qn):
                arity = self._overload_arity(variant)
                if arity is None:
                    return qn
                if arity.accepts(count):
                    return refused.get(arity.maximum, qn)
                refused.setdefault(arity.maximum, qn)
        return found[0]

    def _java_overload(self, count: int, first: str, found: list[str]) -> str:
        # The name of a Java method holds its parameters. When its class has
        # another of as many, only the types of the arguments would tell which
        # is called, and they are not read.
        name = first.partition(cs.CHAR_PAREN_OPEN)[0]
        if any(
            qn != first
            and qn.partition(cs.CHAR_PAREN_OPEN)[0] == name
            and java_signature_accepts(qn, count)
            for qn in found
        ):
            self._resolver.last_verdict = cs.HeuristicKind.OVERLOAD_FALLBACK
        return first

    def _resolve_php_class_callee(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> _PhpClassCallee:
        # A written class or declared receiver determines the owner even
        # if the method is outside the indexed project.
        imports = self._resolver.import_processor
        names = imports.php_paths(ctx.module_qn, call_node)
        if call_node.type == cs.TS_PHP_FUNCTION_CALL_EXPRESSION:
            if php_class_names.ascii_fold(call_name) in cs.PHP_LANGUAGE_CONSTRUCTS:
                return _PhpClassCallee(True, None)
            if paths := names or php_class_names.function_paths(call_node):
                return _PhpClassCallee(True, self._resolve_php_function(ctx, paths))
        if call_node.type == cs.TS_PHP_OBJECT_CREATION_EXPRESSION:
            path = names[0] if names else ()
            return _PhpClassCallee(
                True, self._resolve_php_construction(ctx, call_node, path)
            )
        if names:
            self._note_php_name(ctx, names[0])
            return _PhpClassCallee(
                True,
                self._resolver.resolve_declared_php_method(
                    names[0], call_name, ctx.module_qn
                ),
            )
        if ctx.php_properties is None:
            ctx.php_properties = {}
        if (written := php_declared_receiver(call_node, ctx.php_properties)) and (
            path := php_class_names.written_class_path(written)
        ):
            # An external or ambiguous declaration must not fall through
            # to a different class that happens to have the same method.
            self._note_php_name(ctx, path)
            return _PhpClassCallee(
                True,
                self._resolver.resolve_declared_php_method(
                    path, call_name, ctx.module_qn
                ),
            )
        if call_node.type in cs.PHP_MEMBER_CALL_TYPES and (
            typed := self._resolve_php_typed_member(ctx, call_node, call_name)
        ):
            return _PhpClassCallee(True, typed)
        return self._resolve_php_receiver(ctx, call_node, call_name)

    def _resolve_php_receiver(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> _PhpClassCallee:
        # `$this->store()->save()`, `$copy = clone $box; $copy->fill()`: the
        # declarations the receiver comes from say which class it is.
        receiver = php_expression_types.receiver(call_node)
        if receiver is None:
            return _PhpClassCallee(False, None)
        members = self._resolver.php_members
        types = self._php_types.get(ctx.class_context)
        if types is None:
            types = self._php_types[ctx.class_context] = (
                php_expression_types.ExpressionTypes(
                    members,
                    ctx.module_qn,
                    ctx.class_context,
                    partial(self._note_unresolved, ctx.module_qn),
                )
            )
        owner = types.class_of(receiver)
        if owner is None:
            return _PhpClassCallee(False, None)
        callee = self._resolver.php_method_at(owner, call_name) if owner else None
        # What a trait lacks may be in the class that uses it.
        decided = callee is not None or not (owner and members.is_trait(owner))
        return _PhpClassCallee(decided, callee)

    def _resolve_php_construction(
        self, ctx: _CallScanContext, node: Node, path: php_class_names.ClassPath
    ) -> tuple[str, str] | None:
        written = path or php_class_names.new_expression_class_path(node)
        if not written:
            return None
        self._note_php_name(ctx, written)
        return self._resolver.resolve_php_class_path(written, ctx.module_qn)

    def _note_php_name(
        self, ctx: _CallScanContext, path: php_class_names.ClassPath
    ) -> None:
        self._note_unresolved(ctx.module_qn, php_class_names.declared_name(path))

    def _resolve_php_function(
        self, ctx: _CallScanContext, paths: Sequence[php_class_names.ClassPath]
    ) -> tuple[str, str] | None:
        members = self._resolver.php_members
        for path in paths:
            self._note_php_name(ctx, path)
            candidates = members.functions_at(path, ctx.module_qn)
            if not candidates:
                continue
            if len(candidates) != 1:
                return None
            (qn,) = candidates
            if self._resolver.function_registry.get(qn) == NodeType.FUNCTION:
                self._resolver.last_bound_member = qn
                return cs.NodeLabel.FUNCTION, qn
            return None
        return None

    def _resolve_php_typed_member(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> tuple[str, str] | None:
        # A receiver the site shows was built by `new C` has class C, so the
        # method binds on C (or what C inherits) rather than by bare name. A
        # miss here leaves the name-only fallback exactly as it was.
        if ctx.php_scope_classes is None:
            ctx.php_scope_classes = {}
        path = php_class_names.receiver_class_path(call_node, ctx.php_scope_classes)
        if not path:
            return None
        self._note_php_name(ctx, path)
        return self._resolver.resolve_php_method_on_class_path(
            path, call_name, ctx.module_qn
        )

    def _resolve_java_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_var_types: dict[str, str] | None,
    ) -> tuple[str, str] | None:
        # The javac frontend (issue #1181): a HIT is the declaration the
        # compiler bound this call to, which the ARGUMENT TYPES select
        # and name-and-arity matching cannot; the external sentinel is
        # its proof that the call leaves the repo, so no first-party
        # edge is fabricated. Any miss (incl. the frontend being off, so
        # both fact maps are empty) falls back to today's Java resolver.
        callee_info = self._resolver.resolve_java_call_site(call_node, ctx.module_qn)
        if callee_info == java_ti.JAVA_EXTERNAL_TARGET:
            callee_info = None
        elif callee_info is None:
            callee_info = self._resolver.resolve_java_method_call(
                call_node, ctx.module_qn, call_var_types, ctx.caller_qn
            )
            if callee_info is not None:
                self._link_java_overload_ties(
                    ctx, call_node, callee_info[1], call_var_types
                )
        return callee_info

    def _link_java_overload_ties(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        callee_qn: str,
        call_var_types: dict[str, str] | None,
    ) -> None:
        # Same-arity overloads the argument types cannot tell apart were
        # bound by declaration order, which is no evidence for any one of
        # them: link each, labelled `overload`, as a constructor family is
        # (issue #2548). The resolver's verdict carries the label onto the
        # primary edge, which the caller emits after the argument passes;
        # the edge label proper is scoped to the siblings, so the argument
        # references emitted in between keep their own.
        engine = self._resolver.type_inference.java_type_inference
        ties = engine.java_overload_ties(
            call_node, callee_qn, call_var_types, ctx.module_qn
        )
        if not ties:
            return
        self._resolver.last_verdict = cs.EdgeResolution.OVERLOAD
        prev_resolution = self._resolution
        self._resolution = cs.EdgeResolution.OVERLOAD
        registry = self._resolver.function_registry
        try:
            for target_type, target_qn in ties:
                if target_qn == callee_qn:
                    continue
                for variant in registry.variants(target_qn):
                    ctx.ensure_rel(
                        ctx.caller_spec,
                        cs.RelationshipType.CALLS,
                        (target_type, cs.KEY_QUALIFIED_NAME, variant),
                    )
        finally:
            self._resolution = prev_resolution

    def _is_callback_value(self, ctx: _CallScanContext, call: Node, name: str) -> bool:
        """Whether a bare call runs a local value, not the function it names."""
        if ctx.language == cs.SupportedLanguage.LUA:
            ident = call.child_by_field_name(cs.FIELD_NAME)
            return (
                call.type == cs.TS_LUA_FUNCTION_CALL
                and ident is not None
                and ident.type == cs.TS_LUA_IDENTIFIER
                and lua_utils.is_callback_value(ident)
            )
        if not self._is_bare_call(ctx, call):
            return False
        scope = ctx.caller_node
        if ctx.is_csharp:
            scope = _csharp_binding_scope(scope, call)
        if scope not in ctx.callback_bindings:
            ctx.callback_bindings[scope] = self._local_callback_bindings(ctx, scope)
        return names_a_value(ctx.callback_bindings[scope], name, call.start_byte)

    @staticmethod
    def _is_bare_call(ctx: _CallScanContext, call: Node) -> bool:
        if ctx.is_cpp:
            return _has_no_receiver(call, ctx.language)
        if call.type != _BARE_CALL_TYPES.get(ctx.language):
            return False
        func = call.child_by_field_name(cs.TS_FIELD_FUNCTION)
        return func is not None and func.type == cs.TS_IDENTIFIER

    def _local_callback_bindings(
        self, ctx: _CallScanContext, scope: Node
    ) -> NameBindings:
        if ctx.is_cpp:
            return CppTypeInferenceEngine().callback_bindings(scope)
        if ctx.is_csharp:
            spans = self._csharp_shadow_spans(scope, (), cs.SPEC_CSHARP_CLASS_TYPES)
            return {
                name: [NameBinding(*span) for span in found]
                for name, found in spans.items()
            }
        return rs_utils.callback_bindings(scope)

    def _resolve_csharp_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> tuple[str, str] | None:
        callee_info = self._resolver.resolve_csharp_method_call(
            call_node, ctx.module_qn, call_var_types, ctx.caller_qn
        )
        self._emit_csharp_overload_family(ctx, call_node)
        if (
            callee_info is not None
            and callee_info != csharp_ti.CSHARP_EXTERNAL_TARGET
            and (fn_node := call_node.child_by_field_name(cs.TS_FIELD_FUNCTION))
            is not None
            and fn_node.type in (cs.TS_CSHARP_IDENTIFIER, cs.TS_CSHARP_GENERIC_NAME)
        ):
            # A bare call resolved by ARITY may have same-arity
            # siblings differing only in parameter types (Serilog's
            # FormatExactNumericValue switch dispatch); keep the
            # whole family reachable. NOT when a Roslyn fact pinned
            # the site: that is the compiler's exact overload
            # choice, and widening it would revive dead siblings.
            engine = self._resolver.type_inference.csharp_type_inference
            if not engine.semantic_fact_resolved(
                call_node, ctx.module_qn
            ) and not engine.csharp_call_ranked(
                call_node, ctx.module_qn, ctx.caller_qn
            ):
                for sibling_qn in engine.csharp_same_arity_family(callee_info[1]):
                    ctx.ensure_rel(
                        ctx.caller_spec,
                        cs.RelationshipType.CALLS,
                        (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, sibling_qn),
                    )
        if callee_info == csharp_ti.CSHARP_EXTERNAL_TARGET:
            # Provably external (base.X() with an external base, a
            # static call on an unregistered type, an object
            # virtual on an untyped receiver): no edge, and no
            # name-trie fallback that would fabricate one onto an
            # unrelated same-name first-party member.
            callee_info = None
        elif callee_info is None and (
            (fn_node := call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)) is None
            or fn_node.type not in (cs.TS_CSHARP_IDENTIFIER, cs.TS_CSHARP_GENERIC_NAME)
        ):
            # An untyped C# MEMBER call retains the generic fallback. A
            # bare call has already exhausted C#'s legitimate scopes
            # (local function, enclosing type, and static import), so a
            # miss is external rather than a name-wide guess (#2005). It
            # reads the method's types as this call sees them, as the C#
            # resolver did: a pattern, out or lambda variable named like a
            # field never takes the field's type (bot review on PR #2990).
            engine = self._resolver.type_inference.csharp_type_inference
            callee_info = ctx.resolve_func(
                call_name,
                ctx.module_qn,
                None
                if call_var_types is None
                else engine.site_types(call_node, call_var_types, ctx.caller_qn),
                ctx.class_context,
                ctx.caller_qn,
                ctx.language,
                constructing=call_node.type in _OBJECT_CREATION_NODE_TYPES,
            )
        return callee_info

    def _emit_csharp_overload_family(
        self, ctx: _CallScanContext, call_node: Node
    ) -> None:
        # A member call whose arguments fit several same-arity overloads
        # equally well takes an edge to each, and none of them is `exact`:
        # the resolver's verdict carries the label onto the edge it returned
        # too (issue #2619).
        engine = self._resolver.type_inference.csharp_type_inference
        family = engine.csharp_member_overload_family(
            call_node, ctx.module_qn, ctx.caller_qn
        )
        # Bound by name alone, or on a receiver of no known type: a guess,
        # never an exact edge (PR 2814 review).
        if engine.csharp_call_guessed(call_node, ctx.module_qn, ctx.caller_qn):
            resolution = cs.HeuristicKind.OVERLOAD_FALLBACK
        elif family:
            resolution = cs.EdgeResolution.OVERLOAD
        else:
            return
        self._resolution = resolution
        self._resolver.last_verdict = resolution
        for sibling_qn in family:
            for variant in self._resolver.function_registry.variants(sibling_qn):
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, variant),
                )

    def _python_class_receiver(
        self, ctx: _CallScanContext, call_node: Node, name: str
    ) -> str | None:
        # The class object a classmethod receives is callable regardless of
        # the spelling of its first parameter. A nested scope can hide it.
        if (
            not ctx.class_context
            or self._resolver.python_bound_receivers.get(ctx.caller_qn) != name
            or not PythonTypeInferenceEngine.receiver_is_the_class(ctx.caller_node)
        ):
            return None
        spans = self._resolver.python_hidden_receiver_spans.get(ctx.caller_qn, ())
        if any(start <= call_node.start_byte < end for start, end in spans):
            return None
        rebound = self._resolver.python_rebound_receivers.get(ctx.caller_qn, ())
        if name in rebound or name not in cs.PY_RECEIVER_NAMES:
            if ctx.py_flow is None:
                ctx.py_flow = self._python_flow(ctx.caller_node)
            # A closure can run after an outer rebinding. Within the method
            # distinguish a call before the write from one after it.
            if name in rebound and name not in ctx.py_flow.tracked:
                return None
            if ctx.py_flow.at(call_node):
                return None
        return ctx.class_context

    def _resolve_python_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> tuple[str, str] | None:
        if owner := self._python_class_receiver(ctx, call_node, call_name):
            self._resolver.last_verdict = cs.EdgeResolution.EXACT
            return cs.NodeLabel.CLASS, owner
        # The Jedi frontend (issue #1183): a HIT is the exact callee
        # through re-exports/decorators the trie approximates; the
        # external sentinel proves the call leaves the repo and
        # suppresses trie fabrication. Any miss (incl. the frontend
        # off, so both maps are empty) falls back to the Python
        # heuristics with call_point preserved.
        callee_info = self._resolver.resolve_python_call_site(call_node, ctx.module_qn)
        if (
            callee_info is None
            and (function := call_node.child_by_field_name(cs.FIELD_FUNCTION))
            is not None
            and function.type == cs.TS_PY_IDENTIFIER
            and (
                method_def := class_method_at(
                    call_node, call_name, ctx.py_class_bindings
                )
            )
            and (target := self._recorded_caller(method_def, ctx.module_qn))
        ):
            self._resolver.last_verdict = cs.EdgeResolution.EXACT
            return target.label, target.qualified_name
        if callee_info == PY_EXTERNAL_TARGET:
            callee_info = None
        elif callee_info is None:
            handled, enum_target = self._resolve_python_enum_callee(ctx, call_node)
            if handled:
                return enum_target
            callee_info = ctx.resolve_func(
                call_name,
                ctx.module_qn,
                call_var_types,
                ctx.class_context,
                ctx.caller_qn,
                ctx.language,
                call_point=call_node.start_byte,
            )
        return callee_info

    def _resolve_python_enum_callee(
        self, ctx: _CallScanContext, call_node: Node
    ) -> tuple[bool, tuple[str, str] | None]:
        func = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None or func.type != cs.TS_PY_ATTRIBUTE:
            return False, None
        receiver = func.child_by_field_name(cs.FIELD_OBJECT)
        if receiver is None:
            return False, None
        enum = self._resolver.type_inference.python_type_inference.enum_member(
            receiver, ctx.module_qn
        )
        if not enum:
            return False, None
        method = func.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
        name = safe_decode_text(method) if method is not None else None
        if not name:
            return True, None
        if enum[1]:
            return True, self._resolver._method_by_mro(enum[0], name)
        if receiver.type != cs.TS_PY_ATTRIBUTE:
            return True, None
        attr = receiver.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
        attr_name = safe_decode_text(attr) if attr is not None else None
        if not attr_name:
            return True, None
        return True, self._resolve_python_enum_nested_class(enum[0], attr_name, name)

    def _resolve_python_enum_nested_class(
        self, enum_qn: str, attr_name: str, method_name: str
    ) -> tuple[str, str] | None:
        for owner in self._resolver._c3_mro(enum_qn):
            nested_qn = f"{owner}{cs.SEPARATOR_DOT}{attr_name}"
            if nested_qn in self._resolver.function_registry:
                if self._resolver.function_registry[nested_qn] == NodeType.CLASS:
                    return self._resolver._method_by_mro(nested_qn, method_name)
                return None
            if self._resolver.function_registry.binds_non_method(
                owner, attr_name
            ) or self._resolver._member_alias(owner, attr_name):
                return None
        return None

    def _resolve_go_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        call_var_types: dict[str, str] | None,
    ) -> tuple[str, str] | None:
        # The go/types frontend (issue #1179): a HIT is the compiler's
        # exact first-party callee (promotion, shadowing) the heuristic
        # cannot type; the sentinel suppresses name guessing for external
        # calls and function values. Any miss (incl. the
        # frontend being off, so both fact maps are empty) falls back to
        # today's Go resolver with call_point preserved.
        callee_info = self._resolver.resolve_go_call_site(call_node, ctx.module_qn)
        if callee_info == go_ti.GO_EXTERNAL_TARGET:
            callee_info = self._go_held_function(ctx, call_node, call_name)
        elif (
            callee_info is None
            and (
                chained := self._go_value_receiver_callee(
                    ctx, call_node, call_var_types
                )
            ).decided
        ):
            callee_info = chained.callee
        elif callee_info is None:
            head, dot, _ = call_name.partition(cs.SEPARATOR_DOT)
            if (
                dot
                and (file_type := self._go_file_vars.get(head))
                and not go_utils.bound_at(
                    self._resolver.go_local_scopes.get(ctx.caller_qn, {}),
                    head,
                    call_node.start_byte,
                )
            ):
                call_var_types = {**(call_var_types or {}), head: file_type}
            callee_info = ctx.resolve_func(
                call_name,
                ctx.module_qn,
                call_var_types,
                ctx.class_context,
                ctx.caller_qn,
                ctx.language,
                call_point=call_node.start_byte,
            )
        return callee_info

    def _go_held_function(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> tuple[str, str] | None:
        """The function a package variable holds, for a call the compiler says
        names no function: `ShowHelp()` after `var ShowHelp = DefaultShowHelp`.
        A local of that name hides the variable."""
        head = call_name.partition(cs.SEPARATOR_DOT)[0]
        scopes = self._resolver.go_local_scopes.get(ctx.caller_qn, {})
        if go_utils.bound_at(scopes, head, call_node.start_byte):
            return None
        self._resolver.last_verdict = cs.EdgeResolution.EXACT
        return self._resolver.go_package_var_call(call_name, ctx.module_qn)

    def _go_value_receiver_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_var_types: dict[str, str] | None,
    ) -> _GoValueReceiverCallee:
        """`NewBox().With(1).Bump()`, `(&Box{}).Bump()`: bind through the
        struct the receiver VALUE has (issue #2467).

        `b := NewBox(); b.Bump()` typed `b` from NewBox's result, but the
        chained spelling reached the resolver as one string with no local to
        type, and a literal receiver had no name to type at all. The chain
        is walked on the tree instead, which also keeps gofmt's line breaks
        between hops out of the method names: the root value's struct, then
        each method's single result, each read in the file declaring it.

        Decided when the method is found on that struct. Otherwise the call
        is left to the name-based resolver, which answered these shapes
        before, except for two shapes it never typed, which are owned here:
        a free function's result, whose type name it would now look up
        project-wide (and find another package's same-named struct), and a
        literal of an external package's type, whose methods are that
        package's.
        """
        undecided = _GoValueReceiverCallee(False, None)
        chain = go_utils.call_receiver_chain(call_node)
        if chain is None:
            return undecided
        root, methods = chain
        if root.type in (
            cs.TS_GO_COMPOSITE_LITERAL,
            cs.TS_GO_TYPE_ASSERTION_EXPRESSION,
        ):
            # A literal or a type assertion writes the receiver's type, read in
            # this file's imports: `a.(other.Dog).Fetch()` binds the imported
            # package's Dog, never this package's (Greptile, PR #2961).
            class_qn, owned = self._go_literal_receiver_class(
                _go_written_type(root), ctx.module_qn
            )
        else:
            owned, class_qn = self._go_package_function_root(root, ctx.module_qn)
            if not owned:
                called = self._go_resolved_root_class(ctx, root, call_var_types)
                if called is None:
                    return undecided
                owned, class_qn = called
        *hops, method = methods
        for hop in hops:
            if class_qn is None:
                break
            class_qn = self._go_result_class(
                self._resolver._try_resolve_method(class_qn, hop)
            )
        callee = (
            self._resolver._try_resolve_method(class_qn, method) if class_qn else None
        )
        return _GoValueReceiverCallee(owned or callee is not None, callee)

    def _go_resolved_root_class(
        self,
        ctx: _CallScanContext,
        root: Node,
        call_var_types: dict[str, str] | None,
    ) -> tuple[bool, str | None] | None:
        # (owned, struct) for a root the resolver binds (`c.Root()`), None when
        # it binds no function or method. Only an EXACT binding types the
        # result: a callee matched by its name alone (an untyped receiver)
        # says nothing about the value it returns. A free function's result
        # stays owned either way, since the name-based resolver never typed
        # one before and would now look its type name up project-wide.
        root_name = self._get_call_target_name(root, ctx.language)
        if not root_name:
            return None
        root_callee = self._resolve_go_callee(ctx, root, root_name, call_var_types)
        if root_callee is None or root_callee[0] not in (
            NodeType.FUNCTION,
            NodeType.METHOD,
        ):
            return None
        owned = root_callee[0] == NodeType.FUNCTION
        if self._resolver.last_resolution != cs.EdgeResolution.EXACT:
            return owned, None
        return owned, self._go_result_class(root_callee)

    def _go_package_function_root(
        self, root: Node, module_qn: str
    ) -> tuple[bool, str | None]:
        """(calls a package's function, the struct it returns) for a root.

        A bare `NewBox()` names a function of the caller's own package (or a
        dot-imported one) and `box.New()` one of the package the import binds
        `box` to. Both are looked up there and nowhere else: the name trie
        answered `bytes.NewBuffer` with the caller's own `NewBuffer` when the
        standard library's was not indexed, and that guess typed every hop
        after it. Any other root (a method on a variable) is not one.

        A bare name the function binds itself (`NewBox := func() *Other
        {...}`, a parameter) is that local, never the package's function, so
        it types nothing; a local named like an import (`box`) makes
        `box.New()` a method call on it, left to the resolver.
        """
        function = root.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if function is None:
            return False, None
        import_map = self._resolver.import_processor.import_mapping.get(module_qn) or {}
        if function.type == cs.TS_GO_IDENTIFIER:
            lookup = self._go_bare_function_lookup(
                root, function, module_qn, import_map
            )
        elif function.type == cs.TS_GO_SELECTOR_EXPRESSION:
            lookup = self._go_imported_function_lookup(root, function, import_map)
        else:
            lookup = None
        if lookup is None:
            return False, None
        return True, self._go_package_function_class(lookup, module_qn)

    def _go_bare_function_lookup(
        self,
        root: Node,
        function: Node,
        module_qn: str,
        import_map: dict[str, str],
    ) -> _GoPackageFunctionLookup | None:
        # `NewBox()`: the caller's own package, then each dot-imported one.
        # None when the name is unreadable; a local of that name types nothing.
        name = safe_decode_text(function)
        if not name:
            return None
        if go_utils.binds_locally(root, name):
            return _GoPackageFunctionLookup(name, ())
        # (package, is the caller's own): a dot-import of the caller's own
        # directory (`package m_test` importing `m`) is still an import.
        packages = ((module_qn.rpartition(cs.SEPARATOR_DOT)[0], True),) + tuple(
            (path, False)
            for key, path in import_map.items()
            if key.startswith(cs.SEPARATOR_DOT)
        )
        return _GoPackageFunctionLookup(name, packages)

    def _go_imported_function_lookup(
        self, root: Node, function: Node, import_map: dict[str, str]
    ) -> _GoPackageFunctionLookup | None:
        # `box.New()`: the package the import binds `box` to. None when `box`
        # is no import (or a local shadows it); an external package's
        # function types nothing.
        operand = function.child_by_field_name(cs.FIELD_OPERAND)
        field = function.child_by_field_name(cs.FIELD_FIELD)
        if operand is None or field is None or operand.type != cs.TS_GO_IDENTIFIER:
            return None
        alias = safe_decode_text(operand)
        name = safe_decode_text(field)
        if not alias or not name or go_utils.binds_locally(root, alias):
            return None
        target = import_map.get(alias)
        if not target:
            return None
        if self._go_import_is_external(target):
            return _GoPackageFunctionLookup(name, ())
        return _GoPackageFunctionLookup(name, ((target, False),))

    def _go_package_function_class(
        self, lookup: _GoPackageFunctionLookup, module_qn: str
    ) -> str | None:
        # The struct the function returns, from the first package declaring
        # one `module_qn` can see.
        for package_qn, own_package in lookup.packages:
            # Build-variant files may each declare the function; they count as
            # one when every copy returns the same struct.
            results = {
                self._go_result_class((NodeType.FUNCTION, qn))
                for qn in self._go_package_functions(package_qn, lookup.name)
                if self._go_function_visible_to(
                    qn.rpartition(cs.SEPARATOR_DOT)[0], module_qn, own_package
                )
            }
            if results:
                return results.pop() if len(results) == 1 else None
        return None

    def _go_function_visible_to(
        self, declaring_qn: str, module_qn: str, own_package: bool
    ) -> bool:
        # Whether a function declared in file `declaring_qn` is one `module_qn`
        # can call, either in its own package (a bare call) or through an
        # import. The rules `_go_package_receiver_qn` uses: a `_test.go` file
        # compiles only under `go test`, so only a test file of the same
        # package sees it, and in the caller's own package the `package`
        # clauses must agree (`package m_test` is another package). Through an
        # import, even of the caller's own directory (`package m_test`
        # importing `m`), only that package's non-test files count.
        declaring_path = self.module_qn_to_file_path.get(declaring_qn)
        if declaring_path is None:
            return True
        requester = self.module_qn_to_file_path.get(module_qn)
        requester_is_test = requester is not None and requester.stem.endswith(
            cs.GO_TEST_FILE_SUFFIX
        )
        if declaring_path.stem.endswith(cs.GO_TEST_FILE_SUFFIX) and not (
            requester_is_test and own_package
        ):
            return False
        if not own_package:
            return True
        requester_package = self._go_package_names.get(module_qn)
        return (
            requester_package is None
            or self._go_package_names.get(declaring_qn) == requester_package
        )

    def _go_package_functions(self, package_qn: str, name: str) -> list[str]:
        # The free functions `name` filed directly under a file of
        # `package_qn`: cgr files a package's functions by FILE, a segment the
        # source never writes, and anything deeper is a method.
        registry = self._resolver.function_registry
        depth = package_qn.count(cs.SEPARATOR_DOT) + 2
        return [
            qn
            for qn in registry.find_with_prefix_and_suffix(package_qn, name)
            if registry.get(qn) == NodeType.FUNCTION
            and qn.count(cs.SEPARATOR_DOT) == depth
        ]

    def _go_import_is_external(self, target: str) -> bool:
        # Local import paths were rewritten to project qns at import time, so
        # a target outside the project's qn space is an external package.
        project = self._resolver.import_processor.project_name
        return not (
            target == project or target.startswith(f"{project}{cs.SEPARATOR_DOT}")
        )

    def _go_literal_receiver_class(
        self, type_node: Node | None, module_qn: str
    ) -> tuple[str | None, bool]:
        # (first-party struct, owned) for a receiver of the written type
        # `type_node`: a composite literal's, or a type assertion's. A type
        # of an EXTERNAL package (`bytes.Buffer{}`) is owned with no struct:
        # its methods are that package's, never a first-party one sharing
        # the name. Any other miss (a named slice type, an unknown name) is
        # not owned.
        type_name = _go_composite_type_name(type_node)
        if not type_name:
            return None, False
        if class_qn := self._go_struct_class(type_name, module_qn):
            return class_qn, False
        package_alias = type_name.rpartition(cs.SEPARATOR_DOT)[0]
        import_map = self._resolver.import_processor.import_mapping.get(module_qn) or {}
        target = import_map.get(package_alias) if package_alias else None
        if not target:
            return None, False
        return None, self._go_import_is_external(target)

    def _go_result_class(self, callee: tuple[str, str] | None) -> str | None:
        # The struct a Go function's or method's single result names. The
        # name is read in the DECLARING file: `New() *Box` in package box
        # returns box's Box, whatever the calling package calls `Box`. A
        # method sits under its receiver struct (`file.Box.With`), a
        # function directly under its file (`file.New`).
        if callee is None:
            return None
        callee_type, callee_qn = callee
        result = self._resolver.type_inference.method_return_types.get(callee_qn)
        if not result:
            return None
        depth = 2 if callee_type == NodeType.METHOD else 1
        declaring_module = callee_qn.rsplit(cs.SEPARATOR_DOT, depth)[0]
        return self._go_struct_class(result, declaring_module)

    def _fallback_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        if callee_info and ctx.language in (
            cs.SupportedLanguage.RUST,
            cs.SupportedLanguage.JULIA,
        ):
            # Rust and Julia macros and functions live in SEPARATE
            # namespaces: a macro invocation must not bind a same-named
            # fn and vice versa.
            is_macro_target = callee_info[1] in self.macro_qns
            is_macro_invocation = call_node.type in (
                cs.TS_RS_MACRO_INVOCATION,
                cs.TS_JULIA_MACROCALL_EXPRESSION,
            )
            if is_macro_target != is_macro_invocation:
                # Swap to the other namespace's twin when the bucket
                # holds exactly one candidate there (issue #1882
                # review).
                sibling = self._sibling_qn_in_macro_namespace(
                    callee_info[1], is_macro_invocation
                )
                if sibling is None:
                    callee_info = None
                else:
                    callee_info = (callee_info[0], sibling)
        if not callee_info and ctx.resolve_builtin is not None:
            callee_info = ctx.resolve_builtin(call_name)
        if not callee_info and ctx.resolve_cpp_op is not None:
            callee_info = ctx.resolve_cpp_op(call_name, ctx.module_qn)
        if not callee_info and ctx.language == cs.SupportedLanguage.CPP:
            callee_info = self._cpp_local_alias_callee(ctx, call_node, call_name)
        if not callee_info and cs.SEPARATOR_DOT not in call_name:
            callee_info = self._bare_name_callee(ctx, call_node, call_name, callee_info)
        return callee_info

    def _cpp_local_lambda(
        self, ctx: _CallScanContext, call: Node, name: str
    ) -> tuple[str, str] | None:
        if not _has_no_receiver(call, ctx.language):
            return None
        if ctx.cpp_local_lambdas is None:
            ctx.cpp_local_lambdas = CppTypeInferenceEngine().local_lambda_bindings(
                ctx.caller_node
            )
        latest = -1
        target: Node | None = None
        for start, end, node in ctx.cpp_local_lambdas.get(name, ()):
            if latest < start <= call.start_byte < end:
                latest, target = start, node
        if target is not None and (loc := self._recorded_caller(target, ctx.module_qn)):
            return loc.label, loc.qualified_name
        return None

    def _cpp_local_alias_callee(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> tuple[str, str] | None:
        # `using appender = basic_appender<char>; appender(out)`:
        # the alias is no registered node, so the bare call resolves
        # to nothing and the constructed class's ctor stays edge-free.
        # The cross-file typedef/using map covers file/namespace-scope
        # aliases; a BODY-local alias is what that collector skips, so
        # it comes from the caller-scoped map (_resolve_class_name then
        # follows any further alias chain). Binding the callee to the
        # class drops into the class branch below, emitting INSTANTIATES
        # + ctor CALLS like any construction. Gated on alias-map
        # membership so genuinely unknown names keep their unresolved
        # handling.
        if ctx.cpp_local_aliases is None:
            ctx.cpp_local_aliases = CppTypeInferenceEngine().collect_local_type_aliases(
                ctx.caller_node
            )
        lookup_name = call_name
        indirect = self._resolver.cpp_alias_is_indirect(call_name)
        # Declaration-ordered AND lexically-scoped lookup: a call
        # BEFORE the body-local alias's declaration or AFTER its
        # enclosing block/lambda closes can never mean it; among
        # windows that do contain the call, the latest declaration
        # wins (C++ shadowing).
        best_decl_end = -1
        for underlying, decl_end, scope_end in ctx.cpp_local_aliases.get(call_name, ()):
            if (
                decl_end <= call_node.start_byte < scope_end
                and decl_end > best_decl_end
            ):
                lookup_name = underlying
                indirect = underlying[-1] in cs.CPP_FIELD_INDIRECTION
                best_decl_end = decl_end
        if indirect:
            # `LogPtr(raw)` casts to a pointer.
            return None
        if (lookup_name != call_name or call_name in self._resolver.type_aliases) and (
            aliased_qn := self._resolver._resolve_class_name(lookup_name, ctx.module_qn)
        ):
            return (cs.NodeLabel.CLASS, aliased_qn)
        return None

    def _cpp_local_anchors(self, node: Node, module_qn: str) -> list[str]:
        # The qns the types written in each function and local type around
        # `node` are named under, innermost first.
        return cpp_local_types.scope_anchor_qns(
            node, module_qn, self.function_locations
        )

    def _cpp_local_type_under(self, anchors: list[str], type_name: str) -> str | None:
        registry = self._resolver.function_registry
        for anchor in anchors:
            local_qn = f"{anchor}{cs.SEPARATOR_DOT}{type_name}"
            if registry.get(local_qn) in _CPP_LOCAL_TYPE_NODE_TYPES:
                return local_qn
        return None

    def _bind_cpp_local_types(
        self, caller_node: Node, module_qn: str, var_types: dict[str, str]
    ) -> list[tuple[int, int, str, str]]:
        # A variable of a type written in an enclosing function body binds
        # to that type's node, not whichever same-named class the
        # module-wide lookup meets first, so two functions' local
        # `Checker`s stay apart (issue #2555). A position name that binds to
        # nothing names a type with no node, and must not reach the
        # name-based lookups.
        # A name declared with a qualified type (`::B g`, `ns::B n`) keeps
        # the class its qualifier names (#2631 re-review). Where a name's
        # declarations disagree (a block local `B b` hiding a `::B b`
        # field), the widest one is the flat binding and each is returned
        # as a span binding over its window, so a call binds to the
        # declaration in force where it sits.
        anchors = self._cpp_local_anchors(caller_node, module_qn)
        scopes: list[tuple[int, int, str, bool]] | None = None
        spans: list[tuple[int, int, str, str]] = []
        for name, type_name in list(var_types.items()):
            if local_qn := self._cpp_local_type_under(anchors, type_name):
                if scopes is None:
                    scopes = CppTypeInferenceEngine().declaration_scopes(caller_node)
                bindings = _cpp_scoped_bindings(scopes, name, type_name, local_qn)
                var_types[name] = bindings[0][3] if bindings else local_qn
                if any(binding[3] != var_types[name] for binding in bindings):
                    spans.extend(bindings)
            elif cpp_local_types.is_positional_name(type_name):
                del var_types[name]
        return spans

    def _emit_cpp_functor_callback(
        self,
        arg_node: Node,
        source_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        ensure_rel: Callable[..., None],
        language: cs.SupportedLanguage | None,
    ) -> bool:
        # A functor handed over (`std::sort(b, e, Cmp{})`) keeps its
        # operator() reachable (issue #2555). The object is passed as a
        # value: whether the callee runs it or only stores it
        # (`values.push_back(f)`) is not visible here, so the pass is a
        # REFERENCES edge, never an invocation (#2631 review). True when the
        # argument was one and its edge is out.
        if language != cs.SupportedLanguage.CPP:
            return False
        functor = self._cpp_functor_operator(arg_node, module_qn, local_var_types)
        if functor is None:
            return False
        self._resolver.last_verdict = cs.EdgeResolution.EXACT
        self._emit_callback_targets(
            source_spec,
            functor[0],
            functor[1],
            cs.RelationshipType.REFERENCES,
            ensure_rel,
            module_qn,
            language,
        )
        return True

    def _cpp_functor_operator(
        self, node: Node, module_qn: str, var_types: dict[str, str] | None
    ) -> tuple[str, str] | None:
        # The operator() an object-valued expression runs when it is called:
        # a local or parameter of class type (`enter_state`), or a temporary
        # (`Cmp{}`, `Cmp()`). None for anything else, so every other callee
        # and argument keeps its name-based resolution.
        if (class_qn := self._cpp_functor_class(node, module_qn, var_types)) is None:
            return None
        return self._resolver._try_resolve_method(class_qn, cs.CPP_OPERATOR_CALL_NAME)

    def _cpp_functor_class(
        self, node: Node, module_qn: str, var_types: dict[str, str] | None
    ) -> str | None:
        match node.type:
            case cs.TS_CPP_IDENTIFIER:
                return self._resolver.cpp_operand_class_qn(
                    safe_decode_text(node), var_types, module_qn
                )
            case cs.TS_CPP_COMPOUND_LITERAL_EXPRESSION:
                type_node = node.child_by_field_name(cs.FIELD_TYPE)
            case cs.TS_CPP_CALL_EXPRESSION:
                type_node = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
            case _:
                return None
        if type_node is None or not (
            type_name := cpp_local_types.named_type(type_node)
        ):
            return None
        if not cpp_local_types.is_qualified_type(type_node) and (
            local_qn := self._cpp_local_type_under(
                self._cpp_local_anchors(node, module_qn), type_name
            )
        ):
            return local_qn
        class_qn = self._resolver._resolve_class_name(type_name, module_qn)
        # The same spelling calls a function (`make(x)`) as often as it
        # constructs a class (`Cmp(x)`); only a class is a functor.
        if (
            class_qn is None
            or self._resolver.function_registry.get(class_qn) != NodeType.CLASS
        ):
            return None
        return class_qn

    def _bare_name_callee(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_info: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        if ctx.is_python:
            # A bare name that resolves to nothing may be a local alias of a
            # callable (do = self._start; do()). Resolve the assignment's
            # right-hand side and treat the alias call as a call to it.
            if ctx.alias_map is None:
                ctx.alias_map = self._build_local_alias_map(
                    ctx.caller_node,
                    ctx.queries[ctx.language][cs.QUERY_CONFIG],
                    ctx.module_qn,
                )
            if (rhs := ctx.alias_map.get(call_name)) is not None:
                callee_info = ctx.resolve_func(
                    rhs,
                    ctx.module_qn,
                    ctx.local_var_types,
                    ctx.class_context,
                    ctx.caller_qn,
                    ctx.language,
                )
        if callee_info is None and ctx.is_flow_lang:
            # `x = factory(...); x(cb)`: x holds a closure returned by a
            # first-party factory (e.g. a retry/cache decorator applied
            # imperatively). Record the call so cb flows into that closure's
            # callable parameter once factory returns are known (finalize).
            if ctx.factory_aliases is None:
                ctx.factory_aliases = self._build_factory_alias_map(
                    ctx.caller_node,
                    ctx.module_qn,
                    ctx.local_var_types,
                    ctx.class_context,
                    self._flow_scope_boundaries(
                        ctx.queries[ctx.language][cs.QUERY_CONFIG]
                    ),
                    ctx.caller_qn,
                    ctx.language,
                )
            if (alias := ctx.factory_aliases.get(call_name)) is not None:
                factory_qn, exact = alias
                self._record_factory_call(
                    call_node,
                    ctx.caller_qn,
                    factory_qn,
                    ctx.module_qn,
                    ctx.local_var_types,
                    ctx.class_context,
                    ctx.language,
                    callbacks_only=not exact,
                )
        return callee_info

    def _ingest_unresolved_call(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> None:
        if call_name and ctx.language not in cs.IMPORT_BOUND_CALL_LANGUAGES:
            # The callee may be defined by a file added later; keep
            # its simple name so that file's arrival re-parses this
            # one (issue #1568). Not where an import would be needed
            # anyway: the importer lookup finds those waiters.
            self._note_unresolved(ctx.module_qn, written_simple_name(call_name))
        if (
            ctx.is_js_ts
            and ctx.class_context
            and call_name.startswith(cs.JS_THIS_CALL_PREFIX)
            and self._js_this_is_class_instance(call_node)
        ):
            # `this.M()` binds `this` lexically to the enclosing class
            # instance ONLY in a method body or a nested arrow that inherits
            # its `this`; a plain nested `function(){}` rebinds `this` per
            # call, so `_js_this_is_class_instance` gates those out (JS
            # same-syntax/different-semantics). Ordinary name resolution
            # climbs one scope from the caller qn -- which lands on the class
            # for a direct method but on the METHOD for a nested arrow --
            # then falls back to a bare `M` lookup that, under cross-class
            # same-name ambiguity, is dropped, so M reports dead (issue
            # #971). Anchor on the enclosing class instead and emit the
            # self-dispatch edge(s).
            self._emit_js_this_dispatch(ctx, ctx.class_context, call_name, call_node)
        if ctx.is_arg_ref_lang:
            # The callee is not first-party (a framework/stdlib call such as
            # grpclib Handler(self.__rpc_x), JS setTimeout(target), or a
            # runtime dispatcher), so the call chain cannot be followed into
            # it. Record the argument as a reference to keep the callback
            # reachable even when we cannot see where it runs.
            self._ingest_argument_function_references(
                call_node,
                ctx.caller_spec,
                ctx.module_qn,
                ctx.local_var_types,
                ctx.class_context,
                ctx.resolve_func,
                ctx.ensure_rel,
                ctx.caller_qn,
                ctx.language,
                caller_node=ctx.py_caller,
            )

    def _emit_js_this_dispatch(
        self, ctx: _CallScanContext, class_context: str, call_name: str, call_node: Node
    ) -> None:
        static = self._js_ts_is_static_context(call_node)
        _, _, self_method = call_name.partition(cs.SEPARATOR_DOT)
        if self_method and cs.SEPARATOR_DOT not in self_method:
            for target_type, target_qn in self._resolver.self_dispatch_targets(
                class_context, self_method
            ):
                for variant in self._resolver.function_registry.variants(target_qn):
                    if self._resolver.js_is_static_member(variant) != static:
                        continue
                    ctx.ensure_rel(
                        ctx.caller_spec,
                        cs.RelationshipType.CALLS,
                        (target_type, cs.KEY_QUALIFIED_NAME, variant),
                    )

    def _ingest_resolved_call(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_info: tuple[str, str],
    ) -> None:
        callee_type, callee_qn = self._own_family_callee(callee_info)
        defined_qn = self._defined_qn(callee_qn)

        if ctx.language == cs.SupportedLanguage.CSHARP:
            self._record_csharp_cross_module_use(ctx.module_qn, callee_qn)

        if (
            ctx.language == cs.SupportedLanguage.DART
            and callee_type != cs.NodeLabel.CLASS
            and defined_qn in self._resolver.type_inference.dart_constructor_qns
        ):
            self._instantiate_dart_named_ctor_owner(ctx, defined_qn)

        if (
            ctx.language == cs.SupportedLanguage.CPP
            and call_node.type == cs.TS_NEW_EXPRESSION
            and callee_type != cs.NodeLabel.CLASS
        ):
            callee_type, callee_qn = self._rebind_cpp_new_callee(
                ctx, call_name, callee_type, callee_qn
            )

        # A callee that resolved to a builtin (e.g. JS setTimeout(target))
        # has no first-party body to follow into, so pass-through flow is
        # pointless; but a first-party callback handed to it is still invoked,
        # so record a reference edge from this scope to keep it reachable.
        # The synthetic builtin.* qn never has a node, so emitting a CALLS
        # edge to it would only mint a phantom the database drops (issue
        # #652: 485 across the fixture suite) -- mirror the C++ builtin
        # operator rule and emit no edge at all.
        callee_is_builtin = callee_qn.startswith(_BUILTIN_QN_PREFIX)
        if callee_is_builtin:
            if ctx.is_arg_ref_lang:
                self._ingest_argument_function_references(
                    call_node,
                    ctx.caller_spec,
                    ctx.module_qn,
                    ctx.local_var_types,
                    ctx.class_context,
                    ctx.resolve_func,
                    ctx.ensure_rel,
                    ctx.caller_qn,
                    ctx.language,
                    caller_node=ctx.py_caller,
                )
            return

        if ctx.is_flow_lang:
            self._collect_callable_flow(
                call_node,
                defined_qn,
                ctx.caller_qn,
                ctx.caller_params,
                ctx.module_qn,
                ctx.local_var_types,
                ctx.class_context,
                ctx.language,
                ctx,
            )
        if ctx.is_arg_ref_lang:
            # Functions are first-class values: a first-party callee may STORE
            # a passed callback for later dynamic dispatch (config objects,
            # codecs, registries), which callable-param flow cannot trace, or
            # the callee may be a same-named misbind of an external method.
            # Record the pass itself as a REFERENCES edge from the passing
            # scope so the callback is never reported dead.
            self._ingest_argument_function_references(
                call_node,
                ctx.caller_spec,
                ctx.module_qn,
                ctx.local_var_types,
                ctx.class_context,
                ctx.resolve_func,
                ctx.ensure_rel,
                ctx.caller_qn,
                ctx.language,
                caller_node=ctx.py_caller,
            )
        self._ingest_first_party_call(ctx, call_node, call_name, callee_type, callee_qn)

    def _own_family_callee(self, callee: tuple[str, str]) -> tuple[str, str]:
        # A name resolves to whatever holds it, and another language's
        # definition can hold the natural name of the caller's own: Go's
        # `Helper()` beside a C# class `Helper` of `namespace Util` binds the
        # class, whose `@line` variant Go's function is (issue #3954). The
        # call means its own family's definitions, so it takes their label,
        # or it would be read as constructing the class. It keeps the
        # natural name: `variants` answers it with every one of them, where
        # the first's own name answers that one alone and drops a second
        # build's method or a Python redefinition (PR #3956 review).
        registry = self._resolver.function_registry
        own = registry.variants(callee[1])
        if callee[1] in own or (kind := registry.get(own[0])) is None:
            return callee
        return cs.NodeLabel(kind.value), callee[1]

    def _defined_qn(self, callee_qn: str) -> str:
        # The definition a call bound by `callee_qn` names, for what is read
        # under one definition (its callable parameters, a flag): the callee
        # itself, or, where `_own_family_callee` kept a natural name another
        # language holds, its own family's first definition, as the natural
        # name is the first with no holder (PR #3956 review).
        return self._resolver.function_registry.variants(callee_qn)[0]

    def _instantiate_dart_named_ctor_owner(
        self, ctx: _CallScanContext, callee_qn: str
    ) -> None:
        # A named constructor (`Box.of(1)`) resolves to its own METHOD,
        # never to the class, so the class branch below never records
        # the construction: INSTANTIATES the owning class here and let
        # the method path keep the CALLS edge (issue #2012).
        owner_qn = callee_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        owner_variants = [
            variant
            for variant in self._resolver.function_registry.variants(owner_qn)
            if self._resolver.function_registry.get(variant) == NodeType.CLASS
        ]
        # Twin classes take the same stamp the class branch gives a
        # two-candidate construction (local review).
        self._resolution = (
            cs.EdgeResolution.OVERLOAD
            if len(owner_variants) > 1
            else self._resolver.last_verdict
        )
        for class_variant in owner_variants:
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.INSTANTIATES,
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, class_variant),
            )

    def _rebind_cpp_new_callee(
        self, ctx: _CallScanContext, call_name: str, callee_type: str, callee_qn: str
    ) -> tuple[str, str]:
        # Inside X's own methods the bare name `X` prefers the class
        # MEMBER (the ctor), so `new X()` resolves past the class
        # branch and INSTANTIATES is lost (issue #896, the singleton's
        # `new WindowClassRegistrar()` in GetInstance). Construction
        # always targets the CLASS: rebind so the class branch below
        # emits INSTANTIATES plus the full ctor/dtor redirect.
        leaf = call_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        class_qn = self._resolver._resolve_class_name(leaf, ctx.module_qn)
        if class_qn is not None and (
            class_qn == call_name or class_qn.endswith(f"{cs.SEPARATOR_DOT}{call_name}")
        ):
            return (cs.NodeLabel.CLASS, class_qn)
        return (callee_type, callee_qn)

    def _emit_self_or_abstract_dispatch(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
    ) -> None:
        if class_qn := self._python_self_dispatch_class(ctx, call_node, call_name):
            # self.M()/cls.M() statically targets the enclosing class's own or
            # inherited M and dynamically dispatches to every concrete subclass
            # override, so emit an edge to each in ADDITION to the resolved edge
            # below; otherwise a base (or override) reached only through the
            # self-call looks dead. Anchor on the enclosing class, not the
            # resolved callee: when M is abstract with several overrides the trie
            # resolves the call to an arbitrary sibling, so anchoring there would
            # miss the base and the others. The self/cls receiver excludes
            # super().M() and Base.M() (not virtual dispatch). Skip self.attr.M()
            # (a call on a member, not on self).
            self._emit_python_self_dispatch(ctx, class_qn, call_name)

        if (
            ctx.is_js_ts
            and ctx.class_context
            and call_name.startswith(cs.JS_THIS_CALL_PREFIX)
            and self._js_this_is_class_instance(call_node)
        ):
            # `this.m()` names the class's own or inherited `m`, and runs a
            # subclass's override where there is one: the only thing it can
            # run when `m` is an `abstract m()` declaration (issue #2524).
            self._emit_js_this_dispatch(ctx, ctx.class_context, call_name, call_node)

    def _cpp_constructed_class(
        self, ctx: _CallScanContext, call_name: str, callee_qn: str
    ) -> str:
        """The class `new Writer(...)` builds: where a project has several of
        that name, the one its scopes and includes name, not the first found."""
        resolver = self._resolver
        if resolver.last_resolution == cs.EdgeResolution.HEURISTIC and (
            named := resolver.cpp_constructed_class(
                call_name, ctx.caller_qn, ctx.module_qn
            )
        ):
            resolver.last_verdict = resolver.cpp_class_resolution(named, ctx.module_qn)
            return named
        return resolver.cpp_defined_class(callee_qn, ctx.module_qn)

    def _redirect_class_call(
        self, ctx: _CallScanContext, call_node: Node, call_name: str, callee_qn: str
    ) -> tuple[str, str] | None:
        # Record construction as INSTANTIATES -> the class node (keeps
        # CALLS function/method-only). When the class defines __init__,
        # ALSO redirect a CALLS edge to it (the constructor runs); when
        # it does not (dataclass/NamedTuple/pydantic), INSTANTIATES is
        # the only edge.
        if ctx.language in cs.C_FAMILY_LANGUAGES:
            callee_qn = self._cpp_constructed_class(ctx, call_name, callee_qn)
        redirected = self._redirect_construction(
            ctx,
            callee_qn,
            class_receiver=ctx.is_python
            and callee_qn == self._python_class_receiver(ctx, call_node, call_name),
        )
        return self._scala_companion_apply(ctx, call_node, callee_qn) or redirected

    def _ingest_first_party_call(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_type: str,
        callee_qn: str,
    ) -> None:
        if (
            ctx.is_python
            # A stub the name-only fallback merely guessed (a dict literal's
            # `.get(...)`) says nothing about the receiver: fanning it out
            # turned one guess into exact edges to every conformer, test
            # doubles included (issue #2931). It stays one heuristic edge.
            and self._resolver.last_resolution != cs.EdgeResolution.HEURISTIC
            and (
                dispatch_targets := self._resolver.protocol_dispatch_targets(callee_qn)
            )
        ):
            # The call resolved to a Protocol stub; the stub never runs, so emit
            # edges to the method on every conformer instead of the stub.
            self._emit_protocol_conformer_edges(ctx, dispatch_targets)
            return

        self._emit_self_or_abstract_dispatch(ctx, call_node, call_name)

        if ctx.is_flow_lang:
            # f(...) invoked through a parameter: the edge runs from the
            # callee to whatever each call site binds to that parameter.
            self._ingest_callable_param_calls(
                call_node,
                callee_type,
                self._defined_qn(callee_qn),
                ctx.module_qn,
                ctx.local_var_types,
                ctx.class_context,
                ctx.resolve_func,
                ctx.caller_qn,
                ctx.language,
            )

        if (
            ctx.language in _NEW_CONSTRUCTS_LANGUAGES
            and call_node.type in _OBJECT_CREATION_NODE_TYPES
            and callee_type != cs.NodeLabel.CLASS
        ):
            # `new X(...)` where X resolves to a non-class: a Java interface
            # or annotation implemented by an anonymous class (`new
            # Comparator<T>(){ ... }`), or a C# type the resolver could not bind
            # to a first-party class. There is no first-party constructor to
            # call, and a bare CALLS edge to a non-callable node (Interface) is
            # not valid, so drop the edge rather than emit it.
            return

        if callee_type == cs.NodeLabel.CLASS:
            redirected = self._redirect_class_call(ctx, call_node, call_name, callee_qn)
            if redirected is None:
                return
            callee_type, callee_qn = redirected

        if not self._emit_resolved_callee_targets(
            ctx, call_node, call_name, callee_type, callee_qn
        ):
            return
        self._emit_callee_fanouts(ctx, call_name, callee_type, callee_qn)

    def _scala_companion_apply(
        self, ctx: _CallScanContext, call_node: Node, callee_qn: str
    ) -> tuple[str, str] | None:
        # C(args) runs the companion's apply. Explicit new C(args) bypasses it,
        # including inside the factory itself (#3330).
        if (
            ctx.language != cs.SupportedLanguage.SCALA
            or call_node.type != cs.TS_SCALA_CALL_EXPRESSION
            or not (companion := self._resolver.scala_companion(callee_qn))
        ):
            return None
        apply_qn = f"{companion}{cs.SEPARATOR_DOT}{cs.SCALA_APPLY}"
        if self._resolver.function_registry.get(apply_qn) == NodeType.METHOD:
            return (cs.NodeLabel.METHOD, apply_qn)
        return None

    def _emit_protocol_conformer_edges(
        self, ctx: _CallScanContext, dispatch_targets: set[tuple[str, str]]
    ) -> None:
        edges = [
            (conformer_type, target_qn)
            for conformer_type, conformer_qn in dispatch_targets
            for target_qn in self._resolver.function_registry.variants(conformer_qn)
        ]
        # The receiver is one of the conformers, so with several the call is
        # a fan-out like any other same-named candidate set (issue #1526):
        # renaming one conformer must not rewrite the shared call site.
        self._resolution = (
            cs.EdgeResolution.OVERLOAD
            if len(edges) > 1
            else self._resolver.last_verdict
        )
        for conformer_type, target_qn in edges:
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (conformer_type, cs.KEY_QUALIFIED_NAME, target_qn),
            )

    @staticmethod
    def _receiver_rebinding_at(
        ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> ReceiverRebinding | None:
        # Only a `self.M()` / `cls.M()` in a method whose type map holds the
        # receiver can have been rebound; every other call skips the scan.
        receiver, _, member = call_name.partition(cs.SEPARATOR_DOT)
        if (
            not ctx.is_python
            or not member
            or receiver not in (cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS)
            or not ctx.local_var_types
            or receiver not in ctx.local_var_types
        ):
            return None
        return receiver_rebinding(call_node, receiver)

    def _python_self_dispatch_class(
        self, ctx: _CallScanContext, call_node: Node, call_name: str
    ) -> str | None:
        # The enclosing class a Python `self.M()` / `cls.M()` dispatches
        # through, or None when the call's receiver is not its instance.
        class_qn = ctx.class_context
        if (
            not ctx.is_python
            or not class_qn
            or not (
                call_name.startswith(cs.PY_SELF_PREFIX) or call_name.startswith("cls.")
            )
        ):
            return None
        receiver = call_name.partition(cs.SEPARATOR_DOT)[0]
        # A typed `self` (a static method's `self: Other`) names its own
        # type, not the enclosing class (Greptile, PR #2908). Only the
        # annotation says so: the method-wide map also holds a later
        # `self = Other()`, which leaves an earlier call on the class. An
        # annotation naming the class itself or a base (`self: "Base"`,
        # `self: Self`) still dispatches to the overrides (Greptile).
        if self._receiver_annotated_elsewhere(
            class_qn,
            receiver_annotation(call_node, receiver),
            (ctx.local_var_types or {}).get(receiver),
        ):
            return None
        # A call that runs after `self = Other()` on every path calls
        # through that value's type, which the resolved edge follows.
        rebinding = self._receiver_rebinding_at(ctx, call_node, call_name)
        if rebinding and rebinding.always:
            return None
        return class_qn

    def _receiver_annotated_elsewhere(
        self, class_qn: str, annotation: str | None, typed: str | None
    ) -> bool:
        # Whether a receiver annotation names a type other than the class
        # or one of its bases. A qualified one (`self: pkg.Host`) may name
        # another class of the same short name, so it counts as the class
        # only when its whole dotted name ends a class's qn (`proj.pkg.Host`),
        # or when the type map resolved it to one (Greptile, PR #2908).
        if annotation is None or annotation == cs.PY_ANNOTATION_SELF:
            return False
        mro = self._resolver.python_class_mro(class_qn)
        if cs.SEPARATOR_DOT in annotation:
            return not any(
                qn == spelled or qn.endswith(f"{cs.SEPARATOR_DOT}{spelled}")
                for qn in mro
                for spelled in (annotation, typed)
                if spelled
            )
        return annotation not in {qn.rsplit(cs.SEPARATOR_DOT, 1)[-1] for qn in mro}

    def _emit_python_self_dispatch(
        self, ctx: _CallScanContext, class_context: str, call_name: str
    ) -> None:
        _, _, self_method = call_name.partition(cs.SEPARATOR_DOT)
        if cs.SEPARATOR_DOT not in self_method:
            for target_type, target_qn in self._resolver.self_dispatch_targets(
                class_context, self_method
            ):
                for variant in self._resolver.function_registry.variants(target_qn):
                    ctx.ensure_rel(
                        ctx.caller_spec,
                        cs.RelationshipType.CALLS,
                        (target_type, cs.KEY_QUALIFIED_NAME, variant),
                    )

    def _redirect_construction(
        self,
        ctx: _CallScanContext,
        callee_qn: str,
        ctor_rel: cs.RelationshipType = cs.RelationshipType.CALLS,
        *,
        class_receiver: bool = False,
    ) -> tuple[str, str] | None:
        class_variants = self._resolver.function_registry.variants(callee_qn)
        # Julia call syntax dispatches in the FUNCTION namespace:
        # a same-named free function wins over the type (no
        # INSTANTIATES) and a macro is not a call target.
        julia_fn_variants: list[tuple[NodeType, str]] = []
        if ctx.language == cs.SupportedLanguage.JULIA:
            julia_fn_variants = [
                (node_type, variant)
                for variant in class_variants
                if (node_type := self._resolver.function_registry.get(variant))
                in (NodeType.FUNCTION, NodeType.METHOD)
                and variant not in self.macro_qns
            ]
        self._resolution = (
            cs.EdgeResolution.OVERLOAD
            if len(class_variants) > 1
            else self._resolver.last_verdict
        )
        for class_variant in class_variants:
            # A duplicate-suffixed variant may be a DIFFERENT kind
            # of node (a merged TS namespace registers as a class,
            # a colliding function as a Function); only class-typed
            # variants are instantiable, and a mismatched label is
            # a phantom the database drops (issue #652).
            variant_type = self._resolver.function_registry.get(class_variant)
            if variant_type is not None and variant_type != NodeType.CLASS:
                if ctx.is_python:
                    self._emit_python_binding_twin(ctx, class_variant, variant_type)
                continue
            if julia_fn_variants:
                # A shadowing function owns the call: no instantiation.
                continue
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.INSTANTIATES,
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, class_variant),
            )
        # Every constructor is looked up under a class variant's own name:
        # the callee may be the natural name another language holds, with
        # no member of the caller's class under it (PR #3956 review).
        classes = [
            variant
            for variant in class_variants
            if self._resolver.function_registry.get(variant) in (None, NodeType.CLASS)
        ]
        if ctx.language == cs.SupportedLanguage.JULIA:
            self._emit_julia_construction_calls(ctx, classes, julia_fn_variants)
            return None
        if ctx.language in (
            cs.SupportedLanguage.JAVA,
            cs.SupportedLanguage.CSHARP,
            cs.SupportedLanguage.CPP,
            cs.SupportedLanguage.DART,
            cs.SupportedLanguage.SCALA,
        ):
            # A Java/C#/C++/Dart constructor is a method named like its
            # class (`Foo.Foo`), not `__init__`; `new Foo(...)` / `Foo(...)`
            # runs one, so redirect a CALLS edge to every declared
            # constructor (overload selection unneeded for reachability);
            # a Java `Foo::new` runs none yet and passes REFERENCES.
            # C#, C++, and Dart default constructors use the same
            # class-simple-name convention, so java_constructor_targets
            # selects them too (a Dart NAMED constructor is invoked by its
            # own name and resolves as an ordinary method). C++ additionally
            # redirects to the destructor: the object's `~X` runs at end of
            # lifetime with no call node of its own. sorted(): the target
            # label is a hash-randomized StrEnum, so sort for determinism.
            self._emit_declared_ctor_calls(ctx, callee_qn, class_variants, ctor_rel)
            return None
        return self._each_constructor(
            ctx, self._constructors_run(ctx, classes, class_receiver)
        )

    def _constructors_run(
        self, ctx: _CallScanContext, classes: list[str], class_receiver: bool
    ) -> list[tuple[str, str]]:
        if ctx.language == cs.SupportedLanguage.PHP:
            # A PHP `new X(...)` runs `__construct`, X's own or, when X
            # declares none, the one it inherits (issue #2466). Case folds,
            # including a `__CONSTRUCT` the trie would skip (issue #3117).
            return [
                ctor
                for variant in classes
                if (ctor := self._resolver.php_constructor(variant)) is not None
            ]
        if class_receiver:
            # cls(...) can construct a subclass. Include inherited initializers
            # and overrides just like a virtual method call (#2679).
            return [
                target
                for owner in classes
                for target in sorted(
                    self._resolver.self_dispatch_targets(owner, cs.PY_METHOD_INIT)
                )
            ]
        # A JS/TS `new X(...)` runs X's `constructor` method (leaf name
        # `constructor`, not Python's `__init__`); redirect the CALLS
        # edge there so an explicitly-declared constructor is reachable.
        ctor_member = (
            cs.KEYWORD_CONSTRUCTOR
            if ctx.language in cs.JS_TS_LANGUAGES
            else cs.PY_METHOD_INIT
        )
        return [
            (cs.NodeLabel.METHOD, init_qn)
            for variant in classes
            if (init_qn := f"{variant}{cs.SEPARATOR_DOT}{ctor_member}")
            in self._resolver.function_registry
        ]

    def _each_constructor(
        self, ctx: _CallScanContext, ctors: list[tuple[str, str]]
    ) -> tuple[str, str] | None:
        # One constructor is the call's callee from here on, as it always
        # was. Same-named classes each run their own, as Java's do (issue
        # #2007): one call, several candidates, each an overload.
        ctors = list(dict.fromkeys(ctors))
        if len(ctors) < 2:
            return ctors[0] if ctors else None
        self._resolution = cs.EdgeResolution.OVERLOAD
        for ctor_type, ctor_qn in ctors:
            for variant in self._resolver.function_registry.variants(ctor_qn):
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (ctor_type, cs.KEY_QUALIFIED_NAME, variant),
                )
        return None

    def _emit_julia_construction_calls(
        self,
        ctx: _CallScanContext,
        classes: list[str],
        fn_variants: list[tuple[NodeType, str]],
    ) -> None:
        # A shadowing free function wins, else the inner same-name
        # constructor (like Java/C#). The resolution describes the
        # FILTERED target set (#1882 review).
        if fn_variants:
            self._resolution = (
                cs.EdgeResolution.OVERLOAD
                if len(fn_variants) > 1
                else self._resolver.last_verdict
            )
            for node_type, variant in sorted(fn_variants):
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (node_type, cs.KEY_QUALIFIED_NAME, variant),
                )
            return
        ctor_edges = [
            (ctor_type, variant)
            for class_qn in classes
            for ctor_type, ctor_qn in sorted(
                self._resolver.java_constructor_targets(class_qn)
            )
            for variant in self._resolver.function_registry.variants(ctor_qn)
        ]
        self._resolution = (
            cs.EdgeResolution.OVERLOAD
            if len(ctor_edges) > 1
            else self._resolver.last_verdict
        )
        for ctor_type, variant in ctor_edges:
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (ctor_type, cs.KEY_QUALIFIED_NAME, variant),
            )

    def _emit_declared_ctor_calls(
        self,
        ctx: _CallScanContext,
        callee_qn: str,
        class_variants: list[str],
        ctor_rel: cs.RelationshipType = cs.RelationshipType.CALLS,
    ) -> None:
        if ctx.language == cs.SupportedLanguage.CPP:
            site = self._site_node
            self._emit_cpp_ctor_calls(
                ctx.caller_spec,
                callee_qn,
                selected=self._cpp_sites.constructions.get(cpp_calls.extent(site))
                if site is not None
                else None,
            )
            return
        if ctx.language == cs.SupportedLanguage.SCALA:
            self._emit_scala_auxiliary_ctor_calls(ctx, class_variants)
            return
        # Every class variant INSTANTIATES above, so every one
        # takes its constructors too: `Box@8` for `class Box<T>`
        # declares `Box@8.Box(T)`, which is not a variant of the
        # natural twin's `Box.Box` (issue #2007).
        # The same class-typed gate INSTANTIATES applies above: a
        # variant of another kind (a colliding function, a merged
        # namespace) has no constructor to redirect to.
        ctor_edges = [
            (ctor_type, variant)
            for class_variant in class_variants
            if self._resolver.function_registry.get(class_variant)
            in (None, NodeType.CLASS)
            for ctor_type, ctor_qn in sorted(
                self._resolver.java_constructor_targets(class_variant)
            )
            for variant in self._resolver.function_registry.variants(ctor_qn)
        ]
        site = self._site_node
        if (
            ctx.language == cs.SupportedLanguage.JAVA
            and site is not None
            and site.type == cs.TS_OBJECT_CREATION_EXPRESSION
        ):
            # Only the constructors that take this many arguments can run
            # (JLS 15.12.2.1): `new Range(5, 1)` never runs `Range(int)`. A
            # record's implicit canonical constructor has no node, so a
            # count no declared one admits leaves the INSTANTIATES alone
            # (issue #2703).
            arg_count = java_utils.argument_count(site)
            ctor_edges = [
                (ctor_type, variant)
                for ctor_type, variant in ctor_edges
                if java_signature_accepts(variant, arg_count)
            ]
        if len(ctor_edges) > 1:
            # Every declared constructor of a matching arity takes an edge
            # because argument-type selection is not attempted: one call,
            # several candidates, which is what `overload` means
            # (issue #1526).
            self._resolution = cs.EdgeResolution.OVERLOAD
        for ctor_type, variant in ctor_edges:
            ctx.ensure_rel(
                ctx.caller_spec,
                ctor_rel,
                (ctor_type, cs.KEY_QUALIFIED_NAME, variant),
            )

    def _ingest_java_method_reference(
        self, ctx: _CallScanContext, ref_node: Node
    ) -> None:
        # `Type::m`, `expr::m`, `this::m`, `super::m` hand a method over as a
        # value and nothing runs at this site, so the edge is REFERENCES: what
        # a C# method group and a callback argument get in every other
        # language, which keeps the method reachable without asserting a
        # call the graph cannot see (issue #2546).
        if (parts := java_utils.method_reference_parts(ref_node)) is None:
            return
        if parts.method_name is None:
            self._ingest_java_constructor_reference(ctx, ref_node, parts.receiver)
            return
        engine = self._resolver.type_inference.java_type_inference
        targets = engine.java_method_reference_targets(
            parts.receiver, parts.method_name, ctx.local_var_types, ctx.module_qn
        )
        registry = self._resolver.function_registry
        edges = [
            (label, variant)
            for target_type, target_qn in targets
            for variant in registry.variants(target_qn)
            if (label := registry.get(variant) or target_type)
            in (NodeType.FUNCTION, NodeType.METHOD)
        ]
        if not edges:
            # Java sees same-package definitions without an import, so the
            # name is the only link to a file that may define it later.
            self._note_unresolved(ctx.module_qn, parts.method_name)
            return
        self._resolution = (
            cs.EdgeResolution.OVERLOAD
            if len(edges) > 1
            else self._resolver.last_verdict
        )
        for label, target_qn in edges:
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.REFERENCES,
                (label, cs.KEY_QUALIFIED_NAME, target_qn),
            )

    def _ingest_java_constructor_reference(
        self, ctx: _CallScanContext, ref_node: Node, receiver: Node
    ) -> None:
        # `Type::new` is a factory for Type: the type is resolved and
        # INSTANTIATES'd exactly as `new Type(...)` is, and its constructors are
        # referenced rather than called, since none runs here. The functional
        # interface that would pick one is not visible to the parser, so each
        # declared constructor is referenced, labelled `overload` when there
        # are several. An array type (`int[]::new`) constructs no class.
        if not (type_name := java_utils.method_reference_receiver_text(receiver)):
            return
        callee = ctx.resolve_func(
            type_name,
            ctx.module_qn,
            ctx.local_var_types,
            ctx.class_context,
            ctx.caller_qn,
            ctx.language,
            call_point=ref_node.start_byte,
            constructing=True,
        )
        if callee is None:
            self._note_unresolved(ctx.module_qn, written_simple_name(type_name))
            return
        if self._resolver.function_registry.get(callee[1]) == NodeType.CLASS:
            self._redirect_construction(
                ctx, callee[1], ctor_rel=cs.RelationshipType.REFERENCES
            )

    def _js_qualified_class(self, name: str, module_qn: str) -> str | None:
        root, _, path = name.partition(cs.SEPARATOR_DOT)
        imports = self._resolver.import_processor.import_mapping.get(module_qn, {})
        if root not in imports:
            return None
        owner = self._resolver._follow_reexports(
            f"{imports[root]}{cs.SEPARATOR_DOT}{path}"
        )
        return (
            owner
            if self._resolver.function_registry.get(owner) == NodeType.CLASS
            else None
        )

    def _js_method_variants(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_qn: str,
        targets: list[str],
    ) -> list[str]:
        # Static and instance methods can share even a source line (#3682).
        # Their registered modifiers separate the two sets without relying
        # on which declaration took the unmarked name.
        registry = self._resolver.function_registry
        if len({registry.is_static(t) for t in targets}) < 2:
            return targets
        member = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if member is None or member.type != cs.TS_MEMBER_EXPRESSION:
            return targets
        call_var_types = self._call_var_types_for_node(ctx, call_node, call_name)
        static = self._js_method_static_side(ctx, member, callee_qn, call_var_types)
        if static is None:
            return targets
        return [t for t in targets if registry.is_static(t) == static]

    def _js_identifier_receiver_shadowed(
        self, receiver: Node | None, module_qn: str
    ) -> bool:
        if receiver is None or receiver.type != cs.TS_IDENTIFIER:
            return False
        recv_name = safe_decode_text(receiver)
        if not recv_name:
            return False
        intro = self._js_innermost_introduction(receiver, recv_name)
        if intro is None:
            return False
        kind, value = intro
        if (
            kind == _JS_DECL_PLAIN
            and value is not None
            and value.type == cs.TS_CLASS_EXPRESSION
        ):
            return False
        return not (
            value is not None
            and value.type == cs.TS_CALL_EXPRESSION
            and recv_name
            in self._resolver.import_processor.import_mapping.get(module_qn, {})
            and (fn := value.child_by_field_name(cs.FIELD_FUNCTION)) is not None
            and safe_decode_text(fn) == cs.IMPORT_REQUIRE
        )

    def _js_member_is_imported_class(self, receiver: Node, module_qn: str) -> bool:
        root_node = receiver.child_by_field_name(cs.FIELD_OBJECT)
        if self._js_identifier_receiver_shadowed(root_node, module_qn):
            return False
        name = safe_decode_text(receiver) or ""
        return self._js_qualified_class(name, module_qn) is not None

    def _js_receiver_static_side(
        self,
        ctx: _CallScanContext,
        member: Node,
        receiver: Node | None,
        callee_qn: str,
    ) -> bool | None:
        if _ts_cast_target(member) is not None or (
            receiver is not None and receiver.type == cs.TS_NEW_EXPRESSION
        ):
            return False
        if receiver is None:
            return None
        if receiver.type == cs.TS_CALL_EXPRESSION:
            # The chain resolver knows if the previous call returned
            # the class itself or an instance.
            return self._resolver.function_registry.is_static(callee_qn)
        if receiver.type == cs.TS_MEMBER_EXPRESSION:
            return (
                True
                if self._js_member_is_imported_class(receiver, ctx.module_qn)
                else None
            )
        if receiver.type == cs.TS_SUPER:
            return self._js_ts_is_static_context(member)
        return None

    def _js_method_static_side(
        self,
        ctx: _CallScanContext,
        member: Node,
        callee_qn: str,
        call_var_types: dict[str, str] | None,
    ) -> bool | None:
        _, static = self._js_ts_owned_arg_static_side(
            member, ctx.module_qn, call_var_types
        )
        receiver, _ = _peel_ts_getter_receiver(
            member.child_by_field_name(cs.FIELD_OBJECT)
        )
        if static is not None:
            if static and self._js_identifier_receiver_shadowed(
                receiver, ctx.module_qn
            ):
                return None
            return static
        return self._js_receiver_static_side(ctx, member, receiver, callee_qn)

    def _filter_macro_targets(self, call_node: Node, targets: list[str]) -> list[str]:
        # Filter the fan-out by the macro registry: an invocation
        # binds only macros, a plain call only non-macros.
        is_macro_invocation = call_node.type in (
            cs.TS_RS_MACRO_INVOCATION,
            cs.TS_JULIA_MACROCALL_EXPRESSION,
        )
        return [t for t in targets if (t in self.macro_qns) == is_macro_invocation]

    def _narrow_resolved_targets(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_qn: str,
        targets: list[str],
    ) -> list[str] | None:
        if ctx.is_js_ts and len(targets) > 1:
            targets = self._js_method_variants(
                ctx, call_node, call_name, callee_qn, targets
            )
        if ctx.language in _C_FAMILY_LANGUAGES:
            targets = self._resolver.linkable_variants(
                callee_qn, targets, ctx.module_qn
            )
            targets = self._included_variants(
                ctx.module_qn, call_name, callee_qn, targets
            )
        if ctx.language in (
            cs.SupportedLanguage.RUST,
            cs.SupportedLanguage.JULIA,
        ):
            targets = self._filter_macro_targets(call_node, targets)
            if not targets:
                return None
        if len(
            targets
        ) > 1 and not self._resolver.import_processor.rust_block_item_qns.isdisjoint(
            targets
        ):
            # The dedup bucket holds a Rust block-local item beside an
            # item of another scope. Those are different functions
            # sharing a natural name, not spellings of one callee, and
            # the span-gated probe already chose between them, so the
            # hedge that fans an ambiguous callee onto its twins would
            # cross the block boundary here (issue #1061). The callee in its
            # own family: another language may hold its name (#3954).
            targets = [self._defined_qn(callee_qn)]
        if len(targets) > 1 and (count := self._call_arity(ctx, call_node)) is not None:
            # Keep the conservative fan-out if no signature fits. A header
            # outside the project can supply a default the body omits.
            targets = [
                qn for qn in targets if self._overload_accepts(qn, count)
            ] or targets
        if self._resolver.last_bound_member == callee_qn:
            # `a.go()` named a's own `go` through a's object literal; another
            # object's `go` shares its `@line` group, not its binding (#2763
            # review).
            targets = [callee_qn]
        return targets

    def _emit_resolved_callee_targets(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        callee_type: str,
        callee_qn: str,
    ) -> bool:
        # A compiler-selected overload must not fan back out through variants.
        if ctx.language in _C_FAMILY_LANGUAGES and (
            binding := self._cpp_sites.direct.get(cpp_calls.extent(call_node))
        ):
            if target := binding.target:
                self._resolution = cs.EdgeResolution.EXACT
                self._emit_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (target[0], cs.KEY_QUALIFIED_NAME, target[1]),
                    binding.properties(),
                )
                return True
            return False
        callees = (
            self._resolver.member_alias_fanout(
                callee_qn, call_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            )
            if ctx.is_python and cs.SEPARATOR_DOT in call_name
            else [callee_qn]
        )
        targets = self._resolver.lexical_call_targets(
            call_name,
            ctx.module_qn,
            [
                variant
                for callee in callees
                for variant in self._resolver.function_registry.variants(callee)
            ],
            ctx.caller_qn,
        )
        narrowed = self._narrow_resolved_targets(
            ctx, call_node, call_name, callee_qn, targets
        )
        if narrowed is None:
            return False
        targets = narrowed
        # The resolver's verdict on this callee, then one edge per
        # same-named candidate when the callee fans out (issue #1526).
        self._resolution = self._resolver.last_verdict
        exact_in_every_build: dict[str, bool] = {}
        if ctx.language == cs.SupportedLanguage.GO:
            targets, exact_in_every_build = self._go_build_targets(
                ctx, callee_type, callee_qn, targets
            )
        if len(targets) > 1:
            self._resolution = cs.EdgeResolution.OVERLOAD
        call_resolution = self._resolution
        for target_qn in targets:
            self._resolution = (
                call_resolution
                if exact_in_every_build.get(target_qn, True)
                else cs.HeuristicKind.BUILD_VARIANT
            )
            self._emit_callee_target(ctx, callee_type, target_qn)
        self._resolution = call_resolution
        return True

    def _call_arity(self, ctx: _CallScanContext, call_node: Node) -> int | None:
        if ctx.is_cpp:
            return self._cpp_call_arity(ctx.module_qn, call_node)
        return call_arity(call_node, ctx.language)

    def _cpp_call_arity(self, module_qn: str, call_node: Node) -> int | None:
        count = call_arity(call_node, cs.SupportedLanguage.CPP)
        if count and not self._resolver.cpp_count_changing_macros(module_qn).isdisjoint(
            argument_names(call_node)
        ):
            # `#define ARGS 1, 2` makes `pick(ARGS)` a call with two.
            return None
        return count

    def _receivers_of(self, ctx: _CallScanContext) -> _CppReceivers:
        if ctx.cpp_receivers is None:
            ctx.cpp_receivers = self._cpp_receivers(
                ctx.caller_node, ctx.module_qn, ctx.class_context
            )
        return ctx.cpp_receivers

    def _cpp_receivers(
        self, caller_node: Node, module_qn: str, class_context: str | None
    ) -> _CppReceivers:
        def takes(call_node: Node, qn: str) -> bool:
            count = self._cpp_call_arity(module_qn, call_node)
            return count is None or self._overload_accepts(qn, count)

        @lru_cache(maxsize=1)
        def indirect() -> Mapping[str, int]:
            return CppTypeInferenceEngine().build_indirection_map(caller_node)

        return _CppReceivers(self._resolver, module_qn, class_context, takes, indirect)

    def _any_overload_accepts(
        self, ctx: _CallScanContext, call_node: Node, qn: str
    ) -> bool:
        count = self._call_arity(ctx, call_node)
        return count is None or any(
            self._overload_accepts(variant, count)
            for variant in self._resolver.function_registry.variants(qn)
        )

    def _overload_accepts(self, qn: str, count: int) -> bool:
        arity = self._overload_arity(qn)
        if arity is None or arity.accepts(count):
            return True
        # Too few for the definition, but its declaration may give defaults.
        return (
            count < arity.required
            and (minimum := self._resolver.cpp_default_minimum(qn, arity.maximum))
            is not None
            and minimum <= count
        )

    def _overload_arity(self, qn: str) -> Arity | None:
        # Read only actual overloads, once per pass, and retain no syntax
        # trees. The location index also covers unchanged files on sync.
        if qn not in self._overload_arities:
            if not isinstance(self.function_locations, FunctionLocations):
                return None
            self._overload_arities[qn] = declared_arity(
                qn,
                self._resolver.function_registry.overload_signature(qn),
                self.function_locations.spans_of(qn),
                self.module_qn_to_file_path,
                self._resolver.type_inference.ast_cache,
            )
        return self._overload_arities[qn]

    def _emit_callee_target(
        self, ctx: _CallScanContext, callee_type: str, target_qn: str
    ) -> None:
        # A duplicate-suffixed variant may be a DIFFERENT kind of node (a TS
        # namespace merged onto a function registers as a class); only
        # callable variants take a CALLS edge, and emitting the primary's
        # label onto a differently-typed node is a phantom the database drops
        # (issue #652). An unregistered target keeps its edge
        # (resolver-derived callees like an unwrapped fn.call base may not
        # register).
        target_type = self._resolver.function_registry.get(target_qn)
        if target_type is not None and target_type not in (
            NodeType.FUNCTION,
            NodeType.METHOD,
        ):
            if ctx.is_python:
                self._emit_python_binding_twin(ctx, target_qn, target_type)
            return
        # A callable variant takes its OWN label: a Scala method's local def
        # or anonymous-object member registers as a Function beside the
        # class's same-named Method, and the primary's label on the other is
        # the same phantom (issue #2848).
        label = callee_type if target_type is None else cs.NodeLabel(target_type.value)
        ctx.ensure_rel(
            ctx.caller_spec,
            cs.RelationshipType.CALLS,
            (label, cs.KEY_QUALIFIED_NAME, target_qn),
        )

    def _go_build_targets(
        self,
        ctx: _CallScanContext,
        callee_type: str,
        callee_qn: str,
        targets: list[str],
    ) -> tuple[list[str], dict[str, bool]]:
        # A Go call reaches a declaration exactly only when every build
        # compiling the caller holds it. A method of an interface each build
        # declares again is each build's own (`go_variant_callees`); any
        # other target in a file some of those builds leave out (a method
        # `t_linux.go` declares again) is one candidate of several.
        resolver = self._resolver
        if callee_type == cs.NodeLabel.METHOD and (
            variants := resolver.go_variant_callees(callee_qn, ctx.module_qn)
        ):
            return [qn for qn, _ in variants], dict(variants)
        return targets, {
            target: resolver.go_reaches_everywhere(ctx.module_qn, (target,))
            for target in targets
        }

    def _emit_python_binding_twin(
        self, ctx: _CallScanContext, twin_qn: str, twin_type: NodeType
    ) -> None:
        # A Python name holds one binding at a time, so a class and a
        # same-named def (a docs shim, an ImportError fallback) are both what
        # `Tool()` may run. Skipping the twin of the other kind bound every
        # construction to the shim alone (issue #2621).
        if twin_type in (NodeType.FUNCTION, NodeType.METHOD):
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (cs.NodeLabel(twin_type.value), cs.KEY_QUALIFIED_NAME, twin_qn),
            )
            return
        if twin_type != NodeType.CLASS:
            return
        ctx.ensure_rel(
            ctx.caller_spec,
            cs.RelationshipType.INSTANTIATES,
            (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, twin_qn),
        )
        init_qn = f"{twin_qn}{cs.SEPARATOR_DOT}{cs.PY_METHOD_INIT}"
        if init_qn in self._resolver.function_registry:
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, init_qn),
            )

    def _emit_callee_fanouts(
        self,
        ctx: _CallScanContext,
        call_name: str,
        callee_type: str,
        callee_qn: str,
    ) -> None:
        if (
            ctx.language == cs.SupportedLanguage.GO
            and callee_type == cs.NodeLabel.FUNCTION
        ):
            self._emit_go_build_variant_siblings(ctx, callee_qn)

        if (
            callee_type == cs.NodeLabel.METHOD
            and ctx.language == cs.SupportedLanguage.GO
        ):
            for method_qn, exact in self._resolver.go_variant_callees(
                callee_qn, ctx.module_qn
            ) or [(callee_qn, True)]:
                self._emit_go_interface_dispatch(ctx, method_qn, guessed=not exact)
        elif callee_type == cs.NodeLabel.METHOD:
            self._emit_interface_sole_impls(ctx, callee_qn)

        if (
            ctx.is_js_ts
            and cs.SEPARATOR_DOT in call_name
            and callee_type in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
            # A member its literal's binding named has no prototype twin; a
            # same-named member of a nested scope's literal is another object's.
            and self._resolver.last_bound_member != callee_qn
        ):
            self._emit_js_member_twins(ctx, callee_qn)

        if (
            ctx.is_python
            and callee_type == cs.NodeLabel.FUNCTION
            and cs.SEPARATOR_DOT not in call_name
        ):
            self._emit_conditional_import_twin(ctx, call_name, callee_qn)

    def _emit_go_build_variant_siblings(
        self, ctx: _CallScanContext, callee_qn: str
    ) -> None:
        # A bare Go call resolves to one file's copy of a package-level
        # function; same-package same-name siblings are mutually-exclusive
        # build-tag variants (gin's `validate`), so emit an edge to each so
        # no build variant is reported dead. sorted(): the target label is a
        # hash-randomized StrEnum, so sort for deterministic output.
        call_resolution = self._resolution
        for sibling_type, sibling_qn in sorted(
            self._resolver.go_package_sibling_targets(callee_qn)
        ):
            for variant in self._resolver.function_registry.variants(sibling_qn):
                # None in a file no build compiles with the caller; exact only
                # where every build compiling the caller holds it.
                if self._resolver.go_apart_from_caller(ctx.module_qn, variant):
                    continue
                self._resolution = (
                    call_resolution
                    if self._resolver.go_reaches_everywhere(ctx.module_qn, (variant,))
                    else cs.HeuristicKind.BUILD_VARIANT
                )
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (sibling_type, cs.KEY_QUALIFIED_NAME, variant),
                )
        self._resolution = call_resolution

    def _emit_interface_sole_impls(self, ctx: _CallScanContext, callee_qn: str) -> None:
        # A call bound to an interface/trait method (the static callee;
        # removing its declaration breaks the call) with exactly ONE
        # implementer also runs the concrete method, so edge both. The
        # old REPLACING redirect orphaned the interface stub (gson's
        # FieldNamingStrategy.translateName reported dead); sorted():
        # the target label is a hash-randomized StrEnum.
        for impl_type, impl_qn in sorted(
            self._resolver.interface_sole_impl_targets(callee_qn)
        ):
            for variant in self._resolver.function_registry.variants(impl_qn):
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (impl_type, cs.KEY_QUALIFIED_NAME, variant),
                )

    def _emit_go_interface_dispatch(
        self, ctx: _CallScanContext, callee_qn: str, guessed: bool = False
    ) -> None:
        # The interface method is the static callee and keeps its edge; each
        # implementation is one candidate of the value's dynamic type. A
        # callee the name-only fallback merely guessed says nothing about
        # the receiver, so it is not fanned out (the #2931 rule). One that
        # only some of the caller's builds hold (`guessed`) is still the
        # receiver's, in those builds: its implementations are candidates.
        if resolution_label(self._resolution) == cs.EdgeResolution.HEURISTIC:
            return
        edges = self._go_dispatch_edges(callee_qn, ctx.module_qn)
        prev_resolution = self._resolution
        proven = cs.EdgeResolution.OVERLOAD if len(edges) > 1 else prev_resolution
        try:
            for target_type, target_qn, target_guessed in edges:
                # A possible implementation on the parent is not evidence
                # that a call on one of its children recurses.
                if (
                    target_qn == ctx.caller_qn
                    and self._site_node is not None
                    and indexed_receivers.access(self._site_node, ctx.language)
                ):
                    continue
                self._resolution = (
                    cs.HeuristicKind.DISPATCH if guessed or target_guessed else proven
                )
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (target_type, cs.KEY_QUALIFIED_NAME, target_qn),
                )
        finally:
            self._resolution = prev_resolution

    def _go_dispatch_edges(
        self, callee_qn: str, module_qn: str
    ) -> list[tuple[str, str, bool]]:
        # (label, method, guessed) per implementation. Each declaration a build
        # makes again is a target of its own. One go/types read for a pair it
        # proved is the compiler's, whatever the names say; any other is
        # matched by name, and one whose signature differs for certain runs
        # in no build where its type is an implementer. One that a build
        # compiling the caller leaves out, or whose type it does, is a
        # candidate in some of the caller's builds only.
        resolver = self._resolver
        edges: list[tuple[str, str, bool]] = []
        for (target_type, target_qn), implementers in sorted(
            resolver.interface_dispatch_targets(callee_qn).items()
        ):
            for variant in resolver.function_registry.variants(target_qn):
                if (
                    guessed := self._go_dispatch_guess(
                        callee_qn, module_qn, variant, implementers
                    )
                ) is not None:
                    edges.append((target_type, variant, guessed))
        return edges

    def _go_dispatch_guess(
        self,
        callee_qn: str,
        module_qn: str,
        variant: str,
        implementers: dict[str, bool],
    ) -> bool | None:
        # Whether a dispatch edge to `variant` is a guess, or None for none:
        # it runs only for an implementer a build compiling the caller holds
        # with it, and a proven one is exact only where every such build
        # does.
        resolver = self._resolver
        interface_qn = callee_qn.rpartition(cs.SEPARATOR_DOT)[0]
        builds = {
            implementer: (
                guessed,
                *resolver.go_dispatch_builds(
                    module_qn, interface_qn, implementer, variant
                ),
            )
            for implementer, guessed in implementers.items()
        }
        read = resolver.go_declaration_read(variant)
        reachable = {impl: found for impl, found in builds.items() if found[1]}
        proven = [impl for impl, found in reachable.items() if not found[0] and read]
        if not reachable or not (
            proven or resolver.go_declaration_satisfies(variant, callee_qn)
        ):
            return None
        return not any(reachable[implementer][2] for implementer in proven)

    def _emit_ts_runtime_member(
        self, ctx: _CallScanContext, call_node: Node, qn: str
    ) -> None:
        # The checker names a factory's declared interface. Where every
        # return constructs the same class, keep its concrete method too.
        owner = qn.rpartition(cs.SEPARATOR_DOT)[0]
        if self._resolver.function_registry.get(owner) != NodeType.INTERFACE:
            return
        member = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if member is None or member.type != cs.TS_MEMBER_EXPRESSION:
            return
        receiver = member.child_by_field_name(cs.FIELD_OBJECT)
        if (
            receiver is not None
            and receiver.type == cs.TS_IDENTIFIER
            and (cls := self._js_identifier_class_qn(receiver, ctx.module_qn, 0))
            and (target := self._js_declared_instance_member(cls, member))
        ):
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (target[0], cs.KEY_QUALIFIED_NAME, target[1]),
            )

    def _emit_js_member_twins(self, ctx: _CallScanContext, callee_qn: str) -> None:
        # A JS member call that bound one twin of a double-registered
        # prototype method (`this.lookup()` -> module-flat `view.lookup`,
        # leaving `View.lookup` dead) edges the same-module same-name
        # member twin too (duplicate-QN keep-both design; revive-only).
        # A twin is the exact name its definition registered under, so it is
        # edged alone: the duplicate-QN variants of that name are other
        # definitions (a free `function lookup` below the prototype is
        # `view.lookup@6`), not this method (#3174 review).
        for twin_type, twin_qn in sorted(
            self._resolver.js_member_twin_targets(callee_qn)
        ):
            ctx.ensure_rel(
                ctx.caller_spec,
                cs.RelationshipType.CALLS,
                (twin_type, cs.KEY_QUALIFIED_NAME, twin_qn),
            )

    def _emit_conditional_import_twin(
        self, ctx: _CallScanContext, call_name: str, callee_qn: str
    ) -> None:
        # A platform-conditional import with a local fallback def (click's
        # `if WIN: from ._winconsole import X ... else: def X(...)`) is
        # statically undecidable; the call resolves to the import, so the
        # mutually-exclusive local def looks dead. When the name was bound
        # by a CONDITIONAL import and the CURRENT module also defines it,
        # fan the call out to the local twin too, mirroring the Go
        # build-variant fan-out. An UNCONDITIONAL import shadowing a local
        # def is plain shadowing: the local stays dead, so no edge.
        local_qn = f"{ctx.module_qn}{cs.SEPARATOR_DOT}{call_name}"
        if (
            local_qn != callee_qn
            and call_name
            in self._resolver.import_processor.conditional_imports.get(
                ctx.module_qn, ()
            )
            and self._resolver.function_registry.get(local_qn) == NodeType.FUNCTION
        ):
            for variant in self._resolver.function_registry.variants(local_qn):
                ctx.ensure_rel(
                    ctx.caller_spec,
                    cs.RelationshipType.CALLS,
                    (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, variant),
                )

    @_site_scoped
    def _ingest_operator_dispatch_calls(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> None:
        boundary = (cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION)
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = self._site_node = stack.pop()
            if node.type in boundary:
                continue
            dispatches = _operator_dunder_dispatches(node)
            for dispatch in dispatches:
                self._emit_dunder_dispatch(
                    caller_node, dispatch, caller_spec, module_qn, local_var_types
                )
            if node.type in (cs.TS_PY_FOR_STATEMENT, cs.TS_PY_FOR_IN_CLAUSE):
                self._emit_iterator_advance(
                    node, caller_node, caller_spec, module_qn, local_var_types
                )
            if not dispatches and node.type == cs.TS_PY_CALL:
                self._emit_instance_call(node, caller_spec, module_qn, local_var_types)
            for operand in _truthiness_operands(node):
                self._emit_truthiness(operand, caller_spec, module_qn, local_var_types)
            stack.extend(node.children)

    def _emit_dunder_dispatch(
        self,
        caller_node: Node,
        dispatch: _DunderDispatch,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> None:
        """The dunder edges one operator implies.

        A reflected dunder is skipped when both operands hold the same one
        known type: Python never tries `__radd__` on a same-type pair.
        """
        first = self._operand_types(
            caller_node, dispatch[0][0], local_var_types, module_qn
        )
        for operand, dunder, reflected in dispatch:
            if reflected and _one_known_type(
                first,
                self._operand_types(caller_node, operand, local_var_types, module_qn),
            ):
                continue
            for view in self._operand_views(
                caller_node, operand, local_var_types, module_qn
            ):
                self._emit_operator_dunder(
                    operand, dunder, caller_spec, module_qn, view
                )

    def _operand_views(
        self,
        caller_node: Node,
        operand: Node | None,
        local_var_types: dict[str, str] | None,
        module_qn: str,
    ) -> tuple[dict[str, str] | None, ...]:
        """The type maps an operand is resolved through at its site.

        `x = A(); -x; x = B(); -x`: each `-x` reads the binding that reaches
        it, not the one the flat map kept for the whole body. A name bound
        once, or an attribute, is the flat map's.
        """
        return self._python_name_views(
            caller_node, operand, local_var_types, module_qn
        ) or (local_var_types,)

    def _operand_types(
        self,
        caller_node: Node,
        operand: Node | None,
        local_var_types: dict[str, str] | None,
        module_qn: str,
    ) -> set[str]:
        """The types an operand may hold at its site."""
        text = safe_decode_text(operand) if operand is not None else None
        if not text:
            return set()
        return {
            bound
            for view in self._operand_views(
                caller_node, operand, local_var_types, module_qn
            )
            if view and (bound := view.get(text))
        }

    @_site_scoped
    def _emit_iterator_advance(
        self,
        node: Node,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> None:
        # A loop calls `__next__` on the iterator `__iter__` returned:
        # `Container.__iter__` returning a `Cursor` runs `Cursor.__next__`,
        # whatever `Container` defines. An iterator whose type is not known
        # gets no edge; one that returns itself (`return self`) is its class.
        iterable = node.child_by_field_name(cs.TS_FIELD_RIGHT)
        text = safe_decode_text(iterable) if iterable is not None else None
        if not text or any(ch in text for ch in cs.PY_OPERAND_REJECT_CHARS):
            return
        creator, advancer = _iteration_protocol(node)
        for view in self._operand_views(
            caller_node, iterable, local_var_types, module_qn
        ):
            if not view or not view.get(text):
                continue
            # The `__iter__` the loop runs, its class's own or a base's, with
            # the concrete class it runs on: a Protocol-typed iterable's
            # conformer iterates as that conformer, not as every one.
            for receiver, (_label, method_qn) in sorted(
                self._resolver.operator_dunder_receivers(text, creator, module_qn, view)
            ):
                if iterator := self._python_iterator_type(method_qn, receiver):
                    self._emit_operator_dunder(
                        iterable, advancer, caller_spec, module_qn, {text: iterator}
                    )

    def _python_iterator_type(self, method_qn: str, receiver: str) -> str | None:
        """The type of what an `__iter__`/`__aiter__` returns.

        `return self` is the receiver, whatever class defines the method:
        a `Child` inheriting `Base.__iter__` iterates as a `Child`.
        """
        engine = self._resolver.type_inference.python_type_inference
        method = engine._find_method_ast_node(method_qn)
        if method is None:
            return None
        if _returns_only_self(method):
            return receiver
        return engine._get_method_return_type_from_ast(method_qn)

    @_site_scoped
    def _emit_truthiness(
        self,
        operand: Node | None,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> None:
        # Truthiness of an object calls __bool__ if defined, else __len__. Only a
        # bare name/attribute operand names an object (a comparison/call is already
        # a bool and is handled elsewhere); try __bool__ first, then __len__.
        if operand is not None:
            self._site_node = operand
        if operand is None or operand.type not in (
            cs.TS_PY_IDENTIFIER,
            cs.TS_PY_ATTRIBUTE,
        ):
            return
        for dunder in ("__bool__", cs.PY_DUNDER_LEN):
            if self._emit_operator_dunder(
                operand, dunder, caller_spec, module_qn, local_var_types
            ):
                return

    @_site_scoped
    def _emit_operator_dunder(
        self,
        operand: Node | None,
        dunder: str,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> bool:
        # Resolve the implied <operand>.__dunder__ call; resolution only succeeds
        # for a first-party class that defines the dunder, so builtin containers
        # (dict/list) yield no edge. Restrict to simple attribute/name operands.
        # Returns whether an edge was emitted.
        if operand is None or not (operand_text := safe_decode_text(operand)):
            return False
        self._site_node = operand
        if any(ch in operand_text for ch in cs.PY_OPERAND_REJECT_CHARS):
            return False
        targets = self._resolver.operator_dunder_targets(
            operand_text, dunder, module_qn, local_var_types
        )
        if not targets:
            return False
        for callee_type, callee_qn in targets:
            for target_qn in self._resolver.function_registry.variants(callee_qn):
                self._emit_rel(
                    caller_spec,
                    cs.RelationshipType.CALLS,
                    (callee_type, cs.KEY_QUALIFIED_NAME, target_qn),
                )
        return True

    @_site_scoped
    def _emit_instance_call(
        self,
        call_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> None:
        # `obj(...)` on a first-party instance runs type(obj).__call__, which
        # the class body may bind to another method (issue #2620).
        callee = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if callee is None or callee.type not in _PY_INSTANCE_CALLEE_TYPES:
            return
        is_call_result = callee.type == cs.TS_PY_CALL
        if not is_call_result and not local_var_types:
            return
        if not (callee_text := safe_decode_text(callee)):
            return
        targets = self._resolver.instance_call_targets(
            callee_text, is_call_result, module_qn, local_var_types
        )
        self._site_node = call_node
        for callee_type, callee_qn in sorted(targets):
            methods = self._resolver.member_alias_fanout(callee_qn, cs.PY_DUNDER_CALL)
            self._resolution = (
                cs.EdgeResolution.OVERLOAD
                if len(methods) > 1
                else cs.EdgeResolution.EXACT
            )
            for method in methods:
                for variant in self._resolver.function_registry.variants(method):
                    self._emit_rel(
                        caller_spec,
                        cs.RelationshipType.CALLS,
                        (callee_type, cs.KEY_QUALIFIED_NAME, variant),
                    )

    @staticmethod
    def _js_is_logical_binary(node: Node) -> bool:
        # `||`, `??` and `&&` evaluate to ONE OF their operands; every other
        # binary operator produces a fresh value. Callers gate to JS/TS: Go
        # spells boolean `||`/`&&` with the same node and field, where a
        # named operand is a bool, never a callable.
        operator = node.child_by_field_name(cs.FIELD_OPERATOR)
        return (
            operator is not None
            and safe_decode_text(operator) in cs.JS_SHORT_CIRCUIT_OPERATORS
        )

    @_site_scoped
    def _ingest_assignment_function_references(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        boundary_types: frozenset[str],
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
    ) -> None:
        # `x = some_function` binds a first-class function value to a name; the
        # alias is then stored, passed onward, or returned for dynamic dispatch
        # (http_callback = llm_http_task_closure_with_context), so the assignment
        # itself references the function and must keep it reachable. Only a plain
        # name/attribute RHS counts (calls resolve as calls); the walk stops at
        # nested scope boundaries, which own their own pass.
        resolve_func = self._resolver.resolve_function_call
        ensure_rel = self._emit_rel
        scope = _RefEmitScope(
            caller_spec,
            module_qn,
            local_var_types,
            class_context,
            caller_qn,
            resolve_func,
            ensure_rel,
            language,
        )
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = self._site_node = stack.pop()
            # Continue THROUGH an unowned anonymous arrow (zustand's curried
            # middleware body `(config) => (set, get, api) => { api.setState =
            # ... }`): it gets no caller pass, so its assignments would else be
            # scanned by nobody and the stored functions report dead. Named
            # nested scopes still own their own pass.
            if node.type in boundary_types and not self._is_unowned_js_scope(
                node, module_qn
            ):
                continue
            if language == cs.SupportedLanguage.CSHARP:
                if group := csharp_utils.assigned_method_group(node):
                    self._site_node, name = group
                    self._emit_csharp_method_group(
                        self._site_node,
                        name,
                        caller_spec,
                        module_qn,
                        local_var_types,
                        caller_qn,
                        ensure_rel,
                        cs.RelationshipType.REFERENCES,
                    )
            elif language == cs.SupportedLanguage.RUST:
                if path := rs_utils.assigned_function_path(node):
                    self._rust_stored_function(scope, path)
            elif rhs_field := _ASSIGNMENT_RHS_FIELDS.get(node.type):
                self._ingest_assignment_rhs(node, rhs_field, scope, language)
            stack.extend(node.children)

    def _rust_stored_function(self, scope: _RefEmitScope, path: Node) -> None:
        name = safe_decode_text(path)
        if not name:
            return
        resolved = scope.resolve_func(
            name,
            scope.module_qn,
            scope.local_var_types,
            scope.class_context,
            scope.caller_qn,
            scope.language,
            call_point=path.start_byte,
        )
        if (
            not resolved
            or self._resolver.last_resolution == cs.EdgeResolution.HEURISTIC
        ):
            return
        kind, target = resolved
        if (
            kind not in (NodeType.FUNCTION, NodeType.METHOD)
            or target not in self._resolver.function_registry
            or rs_utils.path_is_local(path, name)
        ):
            return
        self._site_node = path
        self._emit_callback_targets(
            scope.caller_spec,
            kind,
            target,
            cs.RelationshipType.REFERENCES,
            scope.ensure_rel,
            scope.module_qn,
            scope.language,
        )

    def _ingest_assignment_rhs(
        self,
        node: Node,
        rhs_field: str,
        scope: _RefEmitScope,
        language: cs.SupportedLanguage | None,
    ) -> None:
        right = node.child_by_field_name(rhs_field)
        # Go wraps every assignment RHS in an expression_list
        # (`var f = fn`, `a, b = g, h`); scan each value so the bare
        # func name(s) underneath are referenced. Other languages
        # carry a lone RHS node.
        values = (
            list(right.named_children)
            if right is not None and right.type == cs.TS_GO_EXPRESSION_LIST
            else [right]
        )
        for value in values:
            if value is None:
                continue
            self._ingest_assignment_value(node, value, scope, language)

    def _ingest_assignment_value(
        self,
        node: Node,
        value: Node,
        scope: _RefEmitScope,
        language: cs.SupportedLanguage | None,
    ) -> None:
        # `export const persist = persistImpl as unknown as Persist`
        # wraps the aliased impl in TS casts, and devtools' shape
        # interleaves parens (`api.setState = ((s, r) => {...}) as
        # SetState`); peel both so the bare name/arrow underneath is
        # what we reference.
        # `const bound = handler.bind(null)` stores the bound
        # handler; .bind/.call/.apply are transparent for
        # reference resolution like a cast.
        value = self._peel_bound_callable(value, peel_parens=True)
        # A bare-name RHS names a callable; an inline arrow/function-expr
        # RHS (`OpenAPI.TOKEN = async () => {}`) stores an anonymous
        # function on the target for later invocation, and
        # _emit_callback_edge references it by position. A named
        # arrow-const RHS is registered by its name, so the by-position
        # lookup finds nothing.
        # A LOGICAL DEFAULT RHS (`done = done || function (err,
        # str) {...}`, express's render; `options.handler =
        # options.handler || defaultHandler`, fastify, issue
        # #990) evaluates TO one of its operands, so a NAMED
        # function operand flows as the assigned value exactly
        # like an inline one; chains (`a || b || defaultFmt`)
        # nest further logical binaries on the left. Only the
        # short-circuit operators qualify: a comparison or
        # arithmetic operand (`x === fn`, `n + fn`) never IS the
        # assigned value, so named operands there stay silent
        # while inline functions keep the historical reference.
        if value.type == cs.TS_BINARY_EXPRESSION:
            self._emit_binary_rhs_refs(value, scope, language)
            return
        # A Python TERNARY / BOOLEAN-DEFAULT RHS (`get_response =
        # self._async if is_async else self._sync`, django's
        # BaseHandler; `f = handler or fallback`) binds one of its
        # RESULT operands; each result operand naming a callable is a
        # possible referent. A ternary's condition is only
        # truthiness-tested, never bound, so it is excluded; both
        # boolean operands are possible results.
        if value.type in (
            cs.TS_PY_CONDITIONAL_EXPRESSION,
            cs.TS_JS_TERNARY_EXPRESSION,
            cs.TS_PY_BOOLEAN_OPERATOR,
        ):
            self._emit_conditional_rhs_refs(value, scope)
            return
        if (
            value.type in _INLINE_FUNC_VALUE_TYPES
            and node.type == cs.TS_VARIABLE_DECLARATOR
            and js_ts_utils.arrow_binding_name(value) is not None
            and not js_ts_utils.name_is_body_scoped(value)
        ):
            # `const foo = () => {}` is foo's own definition, not a use of
            # it: referencing it from the scope rooted every arrow const and
            # dead-code never reported one (issue #2857). Its uses reference
            # it by name like any function's. That holds only when it is
            # registered as foo. A .bind wrapper keeps its reference to
            # the expression it binds.
            return
        if (
            value.type in _ASSIGNMENT_RHS_REF_TYPES
            or value.type in _INLINE_FUNC_VALUE_TYPES
        ):
            self._emit_scope_ref(scope, value)
            # A member-assigned inline function (`api.setState =
            # (s, r) => {...}`) is ALSO registered by the def pass
            # under the PROPERTY name (scope.setState), which the
            # by-position anonymous candidate above never matches;
            # reference that registration too or it reports dead.
            if value.type in _INLINE_FUNC_VALUE_TYPES:
                self._emit_assigned_name_ref(
                    node, scope.caller_spec, scope.ensure_rel, scope.caller_qn
                )

    def _emit_binary_rhs_refs(
        self,
        value: Node,
        scope: _RefEmitScope,
        language: cs.SupportedLanguage | None,
    ) -> None:
        # Named-operand emission is JS/TS-only: Go reaches
        # this walk too, and its boolean `||`/`&&` operands
        # would fabricate phantom edges (a bool named like a
        # method falsely revives it).
        is_logical = language in cs.JS_TS_LANGUAGES and self._js_is_logical_binary(
            value
        )
        # Position matters for `&&` only: a function value
        # is always truthy, so the LEFT operand of `&&` can
        # never be the expression's result; `||`/`??` flow
        # either operand.
        operands = self._logical_rhs_operands(value, is_logical)
        for operand, value_position in operands:
            if operand.type in _INLINE_FUNC_VALUE_TYPES or (
                is_logical
                and value_position
                and operand.type in _ASSIGNMENT_RHS_REF_TYPES
            ):
                self._emit_scope_ref(scope, operand)

    def _logical_rhs_operands(
        self, value: Node, is_logical: bool
    ) -> list[tuple[Node, bool]]:
        operands: list[tuple[Node, bool]] = []
        pending: list[tuple[Node, bool]] = [(value, True)]
        while pending:
            raw, value_position = pending.pop()
            operand = self._unwrap_ts_value(raw)
            if (
                is_logical
                and operand.type == cs.TS_BINARY_EXPRESSION
                and self._js_is_logical_binary(operand)
            ):
                is_and = (
                    safe_decode_text(operand.child_by_field_name(cs.FIELD_OPERATOR))
                    == cs.JS_OPERATOR_LOGICAL_AND
                )
                left = operand.child_by_field_name(cs.FIELD_LEFT)
                right = operand.child_by_field_name(cs.TS_FIELD_RIGHT)
                if left is not None:
                    pending.append((left, value_position and not is_and))
                if right is not None:
                    pending.append((right, value_position))
                continue
            operands.append((operand, value_position))
        return operands

    def _emit_conditional_rhs_refs(self, value: Node, scope: _RefEmitScope) -> None:
        # A boolean-default RHS binds either operand; a ternary
        # binds a RESULT operand, never the truthiness-tested
        # condition (whose index differs between Python's
        # conditional_expression and TS's ternary_expression).
        operands = (
            list(value.named_children)
            if value.type == cs.TS_PY_BOOLEAN_OPERATOR
            else _conditional_result_operands(value, False)
        )
        for operand in operands:
            operand = self._unwrap_ts_value(operand)
            if (
                operand.type in _ASSIGNMENT_RHS_REF_TYPES
                or operand.type in _INLINE_FUNC_VALUE_TYPES
            ):
                self._emit_scope_ref(scope, operand)

    def _emit_scope_ref(self, scope: _RefEmitScope, operand: Node) -> None:
        # A REFERENCES edge from the walk's caller to the callable `operand`
        # names, resolved in the walk's own scope.
        self._emit_callback_edge(
            scope.caller_spec,
            operand,
            scope.module_qn,
            scope.local_var_types,
            scope.class_context,
            scope.resolve_func,
            scope.ensure_rel,
            scope.caller_qn,
            cs.RelationshipType.REFERENCES,
            language=scope.language,
        )

    @_site_scoped
    def _emit_assigned_name_ref(
        self,
        assign_node: Node,
        caller_spec: tuple[str, str, str],
        ensure_rel,
        caller_qn: str | None,
    ) -> None:
        # Resolve the assignment target's simple name (`api.setState` ->
        # setState, `listener` -> listener) to a def-pass registration in the
        # enclosing scope. Registry-guarded: emits only when such a node exists,
        # so a plain data assignment adds nothing.
        self._site_node = assign_node
        if assign_node.type != cs.TS_ASSIGNMENT_EXPRESSION:
            return
        left = assign_node.child_by_field_name(cs.FIELD_LEFT)
        if left is None:
            return
        name_node = (
            left.child_by_field_name(cs.FIELD_PROPERTY)
            if left.type == cs.TS_MEMBER_EXPRESSION
            else left
        )
        if name_node is None or name_node.type not in (
            cs.TS_IDENTIFIER,
            cs.TS_PROPERTY_IDENTIFIER,
        ):
            return
        if not (name := safe_decode_text(name_node)):
            return
        scope_qn = caller_qn or caller_spec[2]
        self._reference_registered(
            caller_spec,
            [f"{scope_qn}{cs.SEPARATOR_DOT}{name}"],
            ensure_rel,
            cs.RelationshipType.REFERENCES,
        )

    @_site_scoped
    def _ingest_jsx_component_references(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        boundary_types: frozenset[str],
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
    ) -> None:
        # `<Card />` renders the Card component: the framework invokes it
        # through the element, never by a call the graph can see, so the JSX
        # usage references the component. Uppercase names only; lowercase
        # tags are HTML elements and must not misbind to same-named locals.
        # The walk stops at nested scope boundaries (each nested function's
        # own pass covers its JSX) but continues THROUGH jsx elements so
        # nested markup is covered by the scope that renders it.
        # Resolve and emit directly rather than via _emit_callback_edge: a
        # class component resolves to a CLASS node whose reference must point
        # at the class itself, but that helper redirects CLASS -> __init__
        # and drops the edge when __init__ is absent, as it always is for a
        # JS/TS class.
        resolve_func = self._resolver.resolve_function_call
        ensure_rel = self._emit_rel
        scope = _RefEmitScope(
            caller_spec,
            module_qn,
            local_var_types,
            class_context,
            caller_qn,
            resolve_func,
            ensure_rel,
            language,
        )
        component = module_qn.endswith(cs.COMPONENT_EXTENSIONS)
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = self._site_node = stack.pop()
            # Stop at a nested scope that gets its OWN caller pass (a named
            # function/arrow, a class), but continue THROUGH an anonymous arrow
            # (a `.map()`/`cell`/forwardRef callback): those are skipped as
            # callers, so their JSX, rendered on behalf of this scope, would
            # otherwise be scanned by nobody and report as dead.
            if node.type in boundary_types and not self._is_unowned_js_scope(
                node, module_qn
            ):
                continue
            if component and node.type == cs.TS_EXPRESSION_STATEMENT:
                self._emit_projected_refs(node, scope)
            if node.type in _JSX_NAMED_ELEMENT_TYPES:
                self._emit_jsx_element_ref(node, scope)
            elif node.type == "jsx_expression":
                # A `{...}` attribute value hands its inner expression to the
                # element as a prop. A bare identifier (onClick={handleLogout})
                # or inline arrow (onClick={() => x()}) is a function the
                # framework invokes on the event, so reference it; other
                # expressions resolve to nothing and are skipped by the helper.
                # Peel ONLY a ternary / cast wrapper, whose operands are candidate
                # handler values (onDrop={cond ? this.handleDrop : undefined},
                # issue #980). A short-circuit (`x || y`, `x && y`) is NOT peeled:
                # in a JSX data prop (`alt={name || fallback}`) its operands are
                # data, and expanding them would false-revive a same-named module
                # function.
                self._emit_jsx_expression_refs(node, scope)
            stack.extend(node.children)

    @_site_scoped
    def _emit_projected_refs(self, statement: Node, scope: _RefEmitScope) -> None:
        # The component view exposes each template tag as a bare expression at
        # the original name's byte offset, and each handler as the expression
        # it is, which can pick one: `@click="ok ? save : cancel"`.
        if statement.named_child_count != 1:
            return
        imports = self._resolver.import_processor.import_mapping.get(
            scope.module_qn, {}
        )
        for operand in self._jsx_value_operands(statement.named_children[0]):
            if operand.type != cs.TS_IDENTIFIER or not (
                name := safe_decode_text(operand)
            ):
                continue
            # A bare template name must be bound in this component. An
            # unknown tag must not revive a same-named function elsewhere.
            if (
                not imports.get(name)
                and f"{scope.module_qn}{cs.SEPARATOR_DOT}{name}"
                not in self._resolver.function_registry
            ):
                continue
            self._site_node = operand
            if name[0].isupper():
                self._emit_component_ref(operand, name, scope)
            else:
                self._emit_scope_ref(scope, operand)

    @_site_scoped
    def _emit_jsx_element_ref(self, node: Node, scope: _RefEmitScope) -> None:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        name_text = safe_decode_text(name_node) if name_node else None
        if name_node is None or not name_text:
            return
        bindings = self._resolver.import_processor.ts_bindings
        if bound := bindings.call(scope.module_qn, name_node):
            if bound.target:
                label, qn = bound.target
                self._resolution = cs.EdgeResolution.EXACT
                scope.ensure_rel(
                    scope.caller_spec,
                    cs.RelationshipType.REFERENCES,
                    (label, cs.KEY_QUALIFIED_NAME, qn),
                )
        elif name_text[0].isupper():
            self._emit_component_ref(name_node, name_text, scope)

    def _imported_component(self, name: str, module_qn: str) -> str | None:
        """The component file (`Card.vue`) a name is the default import of."""
        binding = self._resolver.import_processor.import_mapping.get(module_qn, {}).get(
            name, ""
        )
        module = binding.removesuffix(f"{cs.SEPARATOR_DOT}{cs.JS_DEFAULT_EXPORT_NAME}")
        if module.endswith(cs.COMPONENT_EXTENSIONS) and (
            module in self.module_qn_to_file_path
        ):
            return module
        return None

    def _emit_component_ref(
        self, name_node: Node, name_text: str, scope: _RefEmitScope
    ) -> None:
        if module := self._imported_component(name_text, scope.module_qn):
            self._site_node = name_node
            scope.ensure_rel(
                scope.caller_spec,
                cs.RelationshipType.REFERENCES,
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module),
            )
            return
        # `<Prim.Item>` resolves `Prim` first: a package namespace renders the
        # package's own member. The resolver is called without a language
        # here, so the JS/TS member-call gate never sees the dotted tag and
        # the bare-name fallback would bind `Item` anywhere in the project.
        if self._resolver.js_member_head_is_external(name_text, scope.module_qn):
            return
        resolved = scope.resolve_func(
            name_text,
            scope.module_qn,
            scope.local_var_types,
            scope.class_context,
            scope.caller_qn,
            call_point=name_node.start_byte,
        )
        if not resolved or resolved[0] not in _JSX_COMPONENT_TARGET_TYPES:
            return
        res_type, res_qn = resolved
        # The component the scopes around the element name, else every
        # definition of the name.
        targets = (
            [res_qn]
            if self._resolver.last_bound_member == res_qn
            else self._resolver.function_registry.variants(res_qn)
        )
        for target_qn in targets:
            scope.ensure_rel(
                scope.caller_spec,
                cs.RelationshipType.REFERENCES,
                (res_type, cs.KEY_QUALIFIED_NAME, target_qn),
            )

    def _emit_jsx_expression_refs(self, node: Node, scope: _RefEmitScope) -> None:
        for value in node.named_children:
            for operand in self._jsx_value_operands(value):
                self._emit_scope_ref(scope, operand)

    @staticmethod
    def _jsx_value_operands(value: Node) -> list[Node]:
        # The candidate handler operands of a JSX `{...}` value: a ternary's two
        # result branches (`cond ? a : b`), peeled through any transparent TS
        # cast wrapper (`(cond ? a : b) as any`). A short-circuit or any other
        # expression is returned as-is (a single operand) so it is resolved
        # directly, never peeled -- expanding `||`/`&&`/`??` in a JSX data prop
        # would false-revive a same-named module function (issue #980).
        node = value
        while node.type in cs.TS_CAST_WRAPPER_TYPES and node.named_children:
            node = node.named_children[0]
        if node.type in (cs.TS_PY_CONDITIONAL_EXPRESSION, cs.TS_JS_TERNARY_EXPRESSION):
            return _conditional_result_operands(node, is_dart=False)
        return [node]

    @_site_scoped
    def _ingest_returned_function_references(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        boundary_types: frozenset[str],
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
    ) -> None:
        # A function handed back via `return` (a useEffect cleanup
        # `return () => unsubscribe()`, a factory `return handler`) is invoked by
        # whoever receives it, never by a visible call. Reference it from the
        # returning scope. Walk continues through anonymous arrows (the effect
        # callback is anonymous, so its `return` bubbles here) but stops at named
        # nested functions, which own their returns.
        resolve_func = self._resolver.resolve_function_call
        ensure_rel = self._emit_rel
        # An expression-bodied arrow (`const persistImpl = (config) =>
        # (set, get, api) => {...}`, zustand's curried middleware shape) has NO
        # return_statement; its body IS the implicit return. Reference the inner
        # function directly, both on the caller itself and on any unowned anon
        # arrow the walk continues through (deeper currying bubbles here too).
        self._emit_expression_body_return(
            caller_node,
            caller_spec,
            ensure_rel,
            caller_qn,
            module_qn,
            local_var_types,
            class_context,
            resolve_func,
            language,
        )
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = self._site_node = stack.pop()
            if node.type in boundary_types:
                if not self._is_unowned_js_scope(node, module_qn):
                    continue
                self._emit_expression_body_return(
                    node,
                    caller_spec,
                    ensure_rel,
                    caller_qn,
                    module_qn,
                    local_var_types,
                    class_context,
                    resolve_func,
                    language,
                )
            if node.type == cs.TS_RETURN_STATEMENT:
                for value in node.named_children:
                    for expanded in self._expand_py_first_class_values(value, language):
                        self._emit_callback_edge(
                            caller_spec,
                            expanded,
                            module_qn,
                            local_var_types,
                            class_context,
                            resolve_func,
                            ensure_rel,
                            caller_qn=caller_qn,
                            rel_type=cs.RelationshipType.REFERENCES,
                            language=language,
                        )
            stack.extend(node.children)

    def _expand_py_first_class_values(
        self,
        value: Node,
        language: cs.SupportedLanguage | None = None,
        opened: set[Node] | None = None,
    ) -> list[Node]:
        # Peel Python container literals and result-position conditional
        # operands so a function stored in a tuple/list/set, a dict VALUE,
        # a bare return-tuple (expression_list), or a ternary/boolean-default
        # branch is treated like a bare first-class value; nesting expands
        # recursively. A ternary's condition is only truthiness-tested, never
        # bound, so it stays excluded. Any other node comes back unchanged, so
        # non-Python shapes are unaffected. `opened`, when given, collects
        # every container peeled, so a walk that meets one again later knows
        # its values are already out.
        is_dart = language == cs.SupportedLanguage.DART
        is_js_ts = language in cs.JS_TS_LANGUAGES
        out: list[Node] = []
        stack = [value]
        while stack:
            node = stack.pop()
            # The collection walk passes an opened set. Let it emit each
            # literal once, even inside an argument or return. A bare return
            # tuple (expression_list) still needs expansion here.
            if (
                opened is None
                and language == cs.SupportedLanguage.PYTHON
                and _python_collection_owns_value(node)
            ):
                continue
            children = (
                lua_utils.value_operands(node)
                if language == cs.SupportedLanguage.LUA
                else None
            ) or _first_class_value_children(node, is_dart, is_js_ts)
            if children is None:
                out.append(node)
            else:
                if opened is not None:
                    opened.add(node)
                stack.extend(reversed(children))
        return out

    def _emit_expression_body_return(
        self,
        func_node: Node,
        caller_spec: tuple[str, str, str],
        ensure_rel,
        caller_qn: str | None,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        resolve_func,
        language: cs.SupportedLanguage | None,
    ) -> None:
        body = func_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return
        if body.type in _INLINE_FUNC_VALUE_TYPES:
            self._emit_inline_arg_function_ref(
                body,
                caller_spec,
                ensure_rel,
                caller_qn,
                cs.RelationshipType.REFERENCES,
                module_qn=module_qn,
            )
        elif body.type in _ASSIGNMENT_RHS_REF_TYPES:
            # A bare-name implicit return (`() => noop`) hands back an EXISTING
            # function by reference; resolve it like an explicit `return noop`
            # instead of treating the arrow's body as an inline declaration.
            # BUT a body rooted at one of the arrow's OWN parameters
            # (`(noop) => noop`, `(x) => x.foo`) names the parameter, which
            # shadows any same-named module function; resolving it would
            # fabricate a false edge, so skip it.
            if (
                func_node.type in _INLINE_FUNC_VALUE_TYPES
                and self._body_root_identifier(body) in js_ts_parameter_names(func_node)
            ):
                return
            self._emit_callback_edge(
                caller_spec,
                body,
                module_qn,
                local_var_types,
                class_context,
                resolve_func,
                ensure_rel,
                caller_qn=caller_qn,
                rel_type=cs.RelationshipType.REFERENCES,
                language=language,
            )

    @staticmethod
    def _body_root_identifier(node: Node) -> str | None:
        # The leading identifier of a reference body: `noop` -> "noop",
        # `x.foo.bar` / `x->foo` -> "x". Peels member/attribute/selector wrappers
        # to their object/operand so a member chain rooted at a parameter is
        # recognised. Returns None when the leftmost element is not an identifier.
        current: Node | None = node
        while current is not None:
            if current.type == cs.TS_PY_IDENTIFIER:
                return safe_decode_text(current)
            current = current.child_by_field_name(cs.FIELD_OBJECT)
        return None

    @_site_scoped
    def _ingest_collection_function_references(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        boundary_types: frozenset[str],
        language: cs.SupportedLanguage | None = None,
    ) -> None:
        # A function/method placed as a value in a dict/object or list/array literal
        # is a dispatch table wired to be invoked later (handlers[key](...)),
        # commonly dispatched by a dynamic string key or in another module where the
        # call site is not statically resolvable. Treat each such reference as a call
        # from the enclosing scope so the handler is reachable. The walk stops at
        # nested function/class boundaries, so a table built inside a nested scope
        # is attributed to that scope's own pass, EXCEPT an unowned JS/TS arrow (a
        # Promise executor, a `.forEach` callback), which gets no caller pass; its
        # calls bubble to this scope, so its object tables (a `defineProperty`
        # getter descriptor) must be scanned here too or the callbacks inside are
        # orphaned and report as dead.
        resolve_func = self._resolver.resolve_function_call
        ensure_rel = self._emit_rel
        scope = _RefEmitScope(
            caller_spec,
            module_qn,
            local_var_types,
            class_context,
            caller_spec[2],
            resolve_func,
            ensure_rel,
            language,
            caller_node if language == cs.SupportedLanguage.PYTHON else None,
        )
        # Containers an enclosing literal's expansion already peeled. Each
        # expansion covers the whole nested literal, so expanding every
        # nested level again as the walk reached it made a deeply nested
        # literal O(n^2) (#2262); the walk still descends into them.
        opened: set[Node] = set()
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = self._site_node = stack.pop()
            if node.type in boundary_types and not self._is_unowned_js_scope(
                node, module_qn
            ):
                if (body := _decorated_class(node, boundary_types)) is not None:
                    stack.append(body)
                continue
            self._ingest_collection_refs(node, scope, language, opened)
            stack.extend(node.children)

    def _ingest_collection_refs(
        self,
        node: Node,
        scope: _RefEmitScope,
        language: cs.SupportedLanguage | None,
        opened: set[Node],
    ) -> None:
        if node.type in _DICT_LIKE_COLLECTION_TYPES:
            for pair in node.named_children:
                self._site_node = pair
                self._ingest_dict_entry_ref(node, pair, scope, language, opened)
        elif node.type in _SEQUENCE_LIKE_COLLECTION_TYPES and node not in opened:
            for element in node.named_children:
                self._emit_expanded_value_refs(element, scope, language, opened)

    def _ingest_dict_entry_ref(
        self,
        node: Node,
        pair: Node,
        scope: _RefEmitScope,
        language: cs.SupportedLanguage | None,
        opened: set[Node],
    ) -> None:
        # An object-literal SHORTHAND METHOD (`return { then(x)
        # {...}, catch(x) {...} }`, persist's thenable) is a stored
        # callable like a pair value, but it is a method_definition
        # node, not a pair; reference it by name so it is not dead
        # unless the repo never calls it AND never hands the object
        # out (it cannot know the consumer).
        if pair.type == cs.TS_METHOD_DEFINITION:
            self._emit_shorthand_method_ref(
                pair, scope.caller_spec, scope.module_qn, scope.ensure_rel
            )
            return
        # A shorthand property reads the same binding as an explicit value.
        if pair.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER:
            self._emit_scope_ref(scope, pair)
            return
        if (
            pair.type == cs.TS_PY_PAIR
            and (value := pair.child_by_field_name(cs.FIELD_VALUE)) is not None
        ):
            if value.type in _INLINE_FUNC_VALUE_TYPES:
                self._emit_inline_value_function_ref(
                    pair, value, scope.caller_spec, scope.module_qn, scope.ensure_rel
                )
                return
            # A table VALUE wrapped in parens or a ternary
            # (django SQLCompiler's `"local_setter": (partial(...)
            # if ... else local_setter_noop)`) hides the handler
            # candidates one level down; expand before emitting.
            if node in opened:
                return
            self._emit_expanded_value_refs(value, scope, language, opened)

    def _emit_expanded_value_refs(
        self,
        value: Node,
        scope: _RefEmitScope,
        language: cs.SupportedLanguage | None,
        opened: set[Node],
    ) -> None:
        for expanded in self._expand_py_first_class_values(value, language, opened):
            for var_types in self._python_read_views(
                scope.caller_node, expanded, scope.local_var_types, scope.module_qn
            ) or (scope.local_var_types,):
                self._emit_value_function_ref(
                    expanded,
                    scope.caller_spec,
                    scope.module_qn,
                    var_types,
                    scope.class_context,
                    scope.resolve_func,
                    scope.ensure_rel,
                    scope.caller_qn,
                    scope.language,
                )

    @_site_scoped
    def _ingest_table_references(self, module: str) -> None:
        unit = self._pointer_calls.units.get(module)
        if not unit:
            return
        # The source location is the include directive, not a name that
        # an exact-only editor could rewrite in the including file.
        self._site_node = None
        self._resolution = cs.HeuristicKind.POINTER
        for site, function, names in unit.references:
            # A table a function includes is used when that function runs.
            line, column = function or (0, 0)
            holder = self.function_locations.get((module, line, column))
            source = (
                (holder.label, holder.qualified_name)
                if holder
                else (cs.NodeLabel.MODULE, module)
            )
            for name in names:
                for target in self._c_function_value_targets(name, module)[0]:
                    self._emit_rel(
                        (source[0], cs.KEY_QUALIFIED_NAME, source[1]),
                        cs.RelationshipType.REFERENCES,
                        (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, target),
                        site,
                    )

    @_site_scoped
    def _ingest_c_function_value_references(
        self,
        scope_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        boundary_types: frozenset[str],
        *,
        cpp: bool = False,
        class_context: str | None = None,
    ) -> None:
        # C's callbacks, vtables and ops tables store a function in a pointer
        # and call it through the pointer, a call the graph never sees (issue
        # #2529). The site that stores it references it instead, as Go's func
        # maps and C#/Dart's passed method groups do, so the REFERENCES edge
        # keeps it reachable for dead-code and the call graph.
        for ident in c_function_value_identifiers(
            scope_node, boundary_types, stored_only=cpp
        ):
            name = safe_decode_text(ident)
            if not name:
                continue
            targets, resolution = (
                self._cpp_stored_targets(
                    ident, name, module_qn, class_context, caller_spec[2]
                )
                if cpp
                else self._c_function_value_targets(name, module_qn)
            )
            # A parameter, local or local enumeration constant of that name
            # hides the function.
            if targets and not _hides_function(ident, name, cpp):
                self._emit_stored_function_targets(
                    ident, caller_spec, targets, resolution
                )

    def _emit_stored_function_targets(
        self,
        ident: Node,
        caller_spec: tuple[str, str, str],
        targets: list[str],
        resolution: str,
    ) -> None:
        self._site_node = ident
        self._resolution = resolution
        for target_qn in targets:
            kind = self._resolver.function_registry.get(target_qn)
            if kind in (NodeType.FUNCTION, NodeType.METHOD):
                self._emit_rel(
                    caller_spec,
                    cs.RelationshipType.REFERENCES,
                    (cs.NodeLabel(kind.value), cs.KEY_QUALIFIED_NAME, target_qn),
                )

    def _cpp_stored_targets(
        self,
        site: Node,
        name: str,
        module_qn: str,
        class_context: str | None,
        caller_qn: str,
    ) -> tuple[list[str], str]:
        registry = self._resolver.function_registry
        qualified = site.type == cs.TS_CPP_QUALIFIED_IDENTIFIER
        if not qualified and class_context:
            own = f"{class_context}{cs.SEPARATOR_DOT}{name}"
            if registry.get(own) == NodeType.METHOD:
                return self._cpp_stored_variants(own, module_qn)
        # Keep the written qualifier. A missing Win::WndProc must never
        # reference a different class's WndProc, or a same-named free fn.
        scope = cpp_utils.extract_namespace_path(site)
        if (qualified or scope) and (
            target := self._cpp_scoped_target(
                "".join(name.split()),
                scope,
                module_qn,
                caller_qn if qualified else None,
            )
        ):
            return self._cpp_stored_variants(target, module_qn)
        if qualified:
            return [], cs.EdgeResolution.EXACT
        return self._c_function_value_targets(name, module_qn)

    def _cpp_scoped_target(
        self, written: str, scope: list[str], module_qn: str, caller_qn: str | None
    ) -> str | None:
        """The function a spelling names from the namespaces around it;
        `caller_qn` is the function a qualified one is written in."""
        absolute = written.startswith(cs.SEPARATOR_DOUBLE_COLON)
        if absolute:
            scope = []
            written = written.removeprefix(cs.SEPARATOR_DOUBLE_COLON)
        suffix = written.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        if caller_qn and not absolute:
            # A local class is nested under the enclosing function.
            local = f"{caller_qn}{cs.SEPARATOR_DOT}{suffix}"
            if self._resolver.function_registry.get(local) == NodeType.METHOD:
                return local
        for depth in range(len(scope), -1, -1):
            path = cs.SEPARATOR_DOT.join((*scope[:depth], suffix))
            if target := self._resolver.cpp_stored_target(path, module_qn):
                return target
        return None

    def _cpp_stored_variants(self, qn: str, module_qn: str) -> tuple[list[str], str]:
        targets = self._resolver.linkable_variants(
            qn, self._resolver.function_registry.variants(qn), module_qn
        )
        return targets, (
            cs.EdgeResolution.OVERLOAD if len(targets) > 1 else cs.EdgeResolution.EXACT
        )

    def _c_function_value_targets(
        self, name: str, module_qn: str
    ) -> tuple[list[str], str]:
        registry = self._resolver.function_registry
        # The file's own definition is what the name denotes, static or not.
        own_qn = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        if registry.get(own_qn) == NodeType.FUNCTION:
            variants = registry.variants(own_qn)
            return variants, (
                cs.EdgeResolution.OVERLOAD
                if len(variants) > 1
                else cs.EdgeResolution.EXACT
            )
        candidates = registry.find_ending_with(name)
        if not candidates:
            return [], cs.EdgeResolution.EXACT
        # A variable or enumeration constant this file or a header it
        # includes declares is what the name denotes (#2593 review).
        if any(
            name in self._c_file_scope(visible).objects
            for visible in (module_qn, *self._c_include_closure(module_qn))
        ):
            return [], cs.EdgeResolution.EXACT
        # Otherwise it is an extern declaration the linker binds by name to a
        # definition with external linkage, which no file's `static` has.
        targets = [
            variant
            for qn in candidates
            if registry.get(qn) == NodeType.FUNCTION
            and self._c_links_externally(qn, name, module_qn)
            for variant in registry.variants(qn)
        ]
        return targets, cs.HeuristicKind.EXTERNAL_LINKAGE

    def _included_variants(
        self, module: str, name: str, callee: str, targets: list[str]
    ) -> list[str]:
        # A build can select one of several #included backends, each
        # defining its own static implementation of the same function.
        registry = self._resolver.function_registry
        owner = registry.internal_linkage_module(callee)
        if not owner or owner == module or not name.isidentifier():
            return targets
        file = self.module_qn_to_file_path.get(owner)
        if not file or not file.name.endswith(cs.C_CPP_SOURCE_EXTENSIONS):
            return targets
        included = self._c_include_closure(module)
        if owner not in included:
            return targets
        # A backend's `other::backend` stands in for no global `backend`.
        path = qn_markers.natural_qn(callee)[len(owner) :]
        alternatives = {
            variant
            for qn in registry.find_ending_with(name)
            if (unit := registry.internal_linkage_module(qn)) in included
            and qn_markers.natural_qn(qn) == f"{unit}{path}"
            and (file := self.module_qn_to_file_path.get(unit))
            and file.name.endswith(cs.C_CPP_SOURCE_EXTENSIONS)
            for variant in registry.variants(qn)
            if registry.internal_linkage_module(variant) == unit
        }
        return [*targets, *sorted(alternatives.difference(targets))]

    def _c_links_externally(self, qn: str, name: str, referrer_qn: str) -> bool:
        module_qn = qn[: -len(name) - 1]
        file_path = self.module_qn_to_file_path.get(module_qn)
        # A namespace or class member, or a definition in another language.
        if file_path is None or not file_path.name.endswith(
            cs.C_EXTENSIONS + cs.CPP_EXTENSIONS
        ):
            return False
        internal = name in self._c_file_scope(module_qn).tu_local_functions
        # A private function in a header or a textually included source
        # file belongs to the translation units including it (#3112).
        return not internal or module_qn in self._c_include_closure(referrer_qn)

    def _c_include_closure(self, module_qn: str) -> frozenset[str]:
        if (cached := self._c_include_closures.get(module_qn)) is not None:
            return cached
        imports = self._resolver.import_processor
        import_mapping = imports.import_mapping
        # A header a later include displaced from its local name is still
        # included, so its `static inline`s compile into this file too.
        displaced = imports.displaced_include_targets()
        reached: set[str] = set()
        pending = [module_qn]
        while pending:
            current = pending.pop()
            for target in (
                *(import_mapping.get(current) or {}).values(),
                *displaced.get(current, ()),
            ):
                if target not in reached and target in self.module_qn_to_file_path:
                    reached.add(target)
                    pending.append(target)
        reached.discard(module_qn)
        closure = frozenset(reached)
        self._c_include_closures[module_qn] = closure
        return closure

    def _c_file_scope(self, module_qn: str) -> CFileScope:
        if (cached := self._c_file_scopes.get(module_qn)) is not None:
            return cached
        scope = CFileScope(frozenset(), frozenset())
        file_path = self.module_qn_to_file_path.get(module_qn)
        if file_path is not None and (
            entry := self._resolver.type_inference.ast_cache.load(file_path)
        ):
            scope = c_file_scope(entry[0])
        self._c_file_scopes[module_qn] = scope
        return scope

    @_site_scoped
    def _ingest_cpp_braced_return_instantiations(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
    ) -> None:
        # `return {args};` (nlohmann's exception factories) constructs the
        # caller's DECLARED return type through a bare initializer_list; no
        # call node exists, so the constructed class's ctor gets no edge and
        # reports dead even when its only factory is alive. Emit INSTANTIATES
        # to the class and CALLS to its ctors, like an explicit construction.
        # A lambda body is skipped: its returns are not the caller's.
        # Revive-only: nothing is emitted unless the return type resolves to a
        # registered first-party class.
        if (node := cpp_utils.braced_return(caller_node)) is None:
            return
        class_qn = self._resolver.cpp_braced_return_class(caller_qn, module_qn)
        if class_qn is None:
            return
        registry = self._resolver.function_registry
        ensure_rel = self._emit_rel
        # The return statement is the construction site (issue #1522).
        self._site_node = node
        for class_variant in registry.variants(class_qn):
            variant_type = registry.get(class_variant)
            if variant_type is not None and variant_type != NodeType.CLASS:
                continue
            ensure_rel(
                caller_spec,
                cs.RelationshipType.INSTANTIATES,
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, class_variant),
            )
        self._emit_cpp_ctor_calls(caller_spec, class_qn)

    @_site_scoped
    def _ingest_cpp_member_init_ctor_calls(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
    ) -> None:
        # The initializer names a field before a base or delegating ctor.
        # Its type belongs to the class declaration, often in another file.
        owner = caller_spec[2].rpartition(cs.SEPARATOR_DOT)[0]
        fields = self._resolver.type_inference.class_field_types.get(owner, {})
        for initializer, name in self._cpp_member_initializers(caller_node):
            self._site_node = initializer
            if not (field_type := fields.get(name)):
                if class_qn := self._resolver._resolve_type_to_class_qn(
                    name, module_qn
                ):
                    self._emit_cpp_ctor_calls(caller_spec, class_qn)
                continue
            if field_type[-1] in cs.CPP_FIELD_INDIRECTION:
                continue
            module = module_qn_for_entity(owner, self.module_qn_to_file_path)
            if class_qn := self._resolver.cpp_constructed_class(
                field_type, owner, module or module_qn
            ):
                self._emit_cpp_construction_edges(
                    caller_spec, class_qn, include_destructor=False
                )

    def _cpp_member_initializers(self, caller_node: Node) -> Iterator[tuple[Node, str]]:
        for init_list in caller_node.children:
            if init_list.type != cs.CppNodeType.FIELD_INITIALIZER_LIST:
                continue
            for initializer in init_list.named_children:
                if initializer.type == cs.CppNodeType.FIELD_INITIALIZER and (
                    name := self._cpp_member_init_head_name(initializer)
                ):
                    yield initializer, name

    def _ingest_cpp_implicit_base_lifecycle_calls(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
    ) -> None:
        # A ctor whose member initializer list does not name a base still
        # runs that base's default ctor, and a dtor runs base dtors after
        # its own body; neither has an AST node (issue #892), so base-chain
        # lifecycles reached only implicitly reported dead (wonderous
        # Win32Window). The caller's identity comes from its qn (leaf ==
        # class simple name for a ctor, `~name` for a dtor, parent a
        # registered class), which covers out-of-class definitions whose
        # per-caller pass runs at module level. Registry guarded: only
        # bases resolved to registered classes emit, and a delegating ctor
        # (`: Derived(0)`) emits nothing because the delegated-to ctor owns
        # the base call.
        # Only a DEFINITION knows its member initializer list; the in-class
        # prototype registers under the same qn and also runs a per-caller
        # pass, and emitting from it would double every edge (and invent
        # base calls a bodied definition's initializer list excludes). A
        # `= default` member parses as function_definition, so the guard
        # keeps it: its implicit base call is guaranteed by the standard.
        if caller_node.type not in (
            cs.CppNodeType.FUNCTION_DEFINITION,
            cs.CppNodeType.INLINE_METHOD_DEFINITION,
        ):
            return
        registry = self._resolver.function_registry
        class_qn, sep, leaf = caller_qn.rpartition(cs.SEPARATOR_DOT)
        if not sep or registry.get(class_qn) != NodeType.CLASS:
            return
        simple = qn_markers.strip_dup_marker(class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1])
        is_ctor = leaf == simple
        is_dtor = leaf == f"{cs.CPP_DESTRUCTOR_PREFIX}{simple}"
        if not is_ctor and not is_dtor:
            return
        # The full INHERITS closure, not just direct bases: construction and
        # destruction run EVERY ancestor's ctor/dtor unconditionally, and an
        # intermediate whose definition lives outside the parsed source has
        # no bodied caller pass to carry the chain onward (PR #894 review).
        ancestors = self._cpp_registered_ancestors(class_qn)
        if not ancestors:
            return
        if is_dtor:
            for base_qn in ancestors:
                self._emit_cpp_lifecycle_targets(
                    caller_spec, self._resolver.cpp_destructor_targets(base_qn)
                )
            return
        named = self._cpp_member_init_class_qns(caller_node, module_qn)
        if class_qn in named:
            return
        for base_qn in ancestors:
            if base_qn in named:
                # The member-init pass owns this base's edge; its own deeper
                # ancestors stay in the walk via the closure.
                continue
            self._emit_cpp_lifecycle_targets(
                caller_spec, self._resolver.java_constructor_targets(base_qn)
            )

    def _cpp_registered_ancestors(self, class_qn: str) -> list[str]:
        # Registered classes in the INHERITS closure, nearest first.
        ancestors: list[str] = []
        seen = {class_qn}
        queue = list(self._resolver.class_inheritance.get(class_qn, []))
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            if self._resolver.function_registry.get(current) == NodeType.CLASS:
                ancestors.append(current)
            queue.extend(self._resolver.class_inheritance.get(current, []))
        return ancestors

    def _emit_cpp_lifecycle_targets(
        self,
        caller_spec: tuple[str, str, str],
        targets: set[tuple[str, str]],
    ) -> None:
        registry = self._resolver.function_registry
        for target_type, target_qn in sorted(targets):
            for variant in registry.variants(target_qn):
                self._emit_rel(
                    caller_spec,
                    cs.RelationshipType.CALLS,
                    (target_type, cs.KEY_QUALIFIED_NAME, variant),
                )

    def _cpp_member_init_class_qns(self, caller_node: Node, module_qn: str) -> set[str]:
        # Class qns the ctor's member initializer list names explicitly;
        # those base ctors are already emitted by the member-init pass.
        named: set[str] = set()
        for init_list in caller_node.children:
            if init_list.type != cs.CppNodeType.FIELD_INITIALIZER_LIST:
                continue
            for initializer in init_list.named_children:
                if initializer.type != cs.CppNodeType.FIELD_INITIALIZER:
                    continue
                name = self._cpp_member_init_head_name(initializer)
                if name and (
                    resolved := self._resolver._resolve_type_to_class_qn(
                        name, module_qn
                    )
                ):
                    named.add(resolved)
        return named

    @_site_scoped
    def _ingest_cpp_declaration_ctor_calls(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
    ) -> None:
        for node in self._cpp_own_declarations(caller_node, module_qn):
            sites = self._cpp_stack_constructions(node)
            if not sites or not (type_name := self._cpp_declaration_type_name(node)):
                continue
            owner = caller_spec[2].rpartition(cs.SEPARATOR_DOT)[0]
            # A type written in the function's own body comes first.
            if class_qn := self._cpp_local_type_under(
                self._cpp_local_anchors(node, module_qn), type_name
            ) or self._resolver.cpp_constructed_class(
                self._resolver.cpp_member_alias(type_name, owner), owner, module_qn
            ):
                self._resolution = self._resolver.cpp_class_resolution(
                    class_qn, module_qn
                )
                for site in sites:
                    self._site_node = site
                    self._emit_cpp_construction_edges(
                        caller_spec,
                        class_qn,
                        selected=self._cpp_sites.constructions.get(
                            cpp_calls.extent(site)
                        ),
                    )

    def _cpp_own_declarations(
        self, caller_node: Node, module_qn: str
    ) -> Iterator[Node]:
        # Lambdas attribute calls to the enclosing function. Local classes
        # own their methods. A declaration can itself contain a lambda. The
        # body of `BOOST_AUTO_TEST_CASE(name) { ... }` belongs to no function,
        # so what it constructs is the module's.
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = stack.pop()
            if node.type in cs.CPP_COMPOUND_TYPES or (
                node.type == cs.CppNodeType.FUNCTION_DEFINITION
                and not self._is_unowned_macro_body(node, module_qn)
            ):
                continue
            stack.extend(node.children)
            if node.type == cs.CppNodeType.DECLARATION:
                yield node

    @staticmethod
    def _cpp_stack_constructions(node: Node) -> list[Node]:
        if any(
            child.type == cs.TS_CPP_STORAGE_CLASS_SPECIFIER
            and safe_decode_text(child) == cs.CPP_KEYWORD_EXTERN
            for child in node.children
        ):
            return []
        declarators = node.children_by_field_name(cs.FIELD_DECLARATOR)
        sites: list[Node] = []
        for declarator in declarators:
            if declarator.type == cs.CppNodeType.INIT_DECLARATOR:
                target = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
                value = declarator.child_by_field_name(cs.FIELD_VALUE)
                if (
                    not target
                    or target.type != cs.CppNodeType.IDENTIFIER
                    or not value
                    or value.type
                    not in (cs.TS_ARGUMENT_LIST, cs.TS_CPP_INITIALIZER_LIST)
                ):
                    continue
            elif declarator.type != cs.CppNodeType.IDENTIFIER:
                continue
            sites.append(node if len(declarators) == 1 else declarator)
        if not sites and cpp_utils.is_cpp_vexing_parse_construction(node):
            return [node]
        return sites

    def _emit_cpp_construction_edges(
        self,
        caller_spec: tuple[str, str, str],
        class_qn: str,
        *,
        include_destructor: bool = True,
        selected: cpp_calls.Binding | None = None,
    ) -> None:
        registry = self._resolver.function_registry
        for class_variant in registry.variants(class_qn):
            variant_type = registry.get(class_variant)
            if variant_type is not None and variant_type != NodeType.CLASS:
                continue
            self._emit_rel(
                caller_spec,
                cs.RelationshipType.INSTANTIATES,
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, class_variant),
            )
        self._emit_cpp_ctor_calls(
            caller_spec,
            class_qn,
            include_destructor=include_destructor,
            selected=selected,
        )

    @staticmethod
    def _cpp_declaration_type_name(node: Node) -> str | None:
        # The written type spelling, normalized like a member-init head:
        # registered class qns are unspecialized and dot-separated, so cut
        # at the first `<` and normalize `::`.
        type_node = node.child_by_field_name(cs.FIELD_TYPE)
        if type_node is None or type_node.text is None:
            return None
        name = type_node.text.decode(cs.ENCODING_UTF8).split(cs.CHAR_ANGLE_OPEN, 1)[0]
        return name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT) or None

    def _emit_cpp_ctor_calls(
        self,
        caller_spec: tuple[str, str, str],
        class_qn: str,
        *,
        include_destructor: bool = True,
        selected: cpp_calls.Binding | None = None,
    ) -> None:
        # Construction runs a ctor now and the dtor at end of lifetime;
        # neither has a call node, so both get the redirect. sorted(): the
        # target label is a hash-randomized StrEnum, so sort for determinism.
        registry = self._resolver.function_registry
        emitted_target_qns: set[tuple[str, str]] = set()
        if selected:
            self._emit_selected_cpp_ctor(caller_spec, selected)
        for class_variant in registry.variants(class_qn):
            variant_type = registry.get(class_variant)
            if variant_type is not None and variant_type != NodeType.CLASS:
                continue
            targets: set[tuple[str, str]] = set()
            if not selected:
                targets |= self._resolver.java_constructor_targets(class_variant)
            if include_destructor:
                targets |= self._resolver.cpp_destructor_targets(class_variant)
            targets -= emitted_target_qns
            emitted_target_qns |= targets
            for target_type, target_qn in sorted(targets):
                for variant in registry.variants(target_qn):
                    self._emit_rel(
                        caller_spec,
                        cs.RelationshipType.CALLS,
                        (target_type, cs.KEY_QUALIFIED_NAME, variant),
                    )

    def _emit_selected_cpp_ctor(
        self, caller_spec: tuple[str, str, str], selected: cpp_calls.Binding
    ) -> None:
        if (target := selected.target) is None:
            return
        self._resolution = cs.EdgeResolution.EXACT
        self._emit_rel(
            caller_spec,
            cs.RelationshipType.CALLS,
            (target[0], cs.KEY_QUALIFIED_NAME, target[1]),
            selected.properties(),
        )
        site = self._site_node
        if site is not None and site.type == cs.TS_CPP_NEW_EXPRESSION:
            # Nothing at a `new` says where, or if, the object dies.
            self._resolution = cs.EdgeResolution.HEURISTIC

    @staticmethod
    def _cpp_member_init_head_name(initializer: Node) -> str | None:
        # The head is the initializer's first named child: a plain
        # field_identifier (`buffer`), a template_method (`base<T>`), or a
        # qualified_identifier (`ns::other`, `ns::base<int>` -- the
        # qualified node CONTAINS the template one, so branching on the
        # outer type cannot strip the specialization args). The raw text
        # carries the written spelling in every shape; registered class qns
        # are unspecialized and dot-separated, so cut at the first `<` and
        # normalize `::` (PR #792 review: `ns::base<int>(g)` resolved
        # nothing because the args leaked into the lookup).
        head = next(iter(initializer.named_children), None)
        if (
            head is None
            or head.type
            not in (
                cs.CppNodeType.FIELD_IDENTIFIER,
                cs.CppNodeType.TEMPLATE_METHOD,
                cs.CppNodeType.QUALIFIED_IDENTIFIER,
            )
            or head.text is None
        ):
            return None
        name = head.text.decode(cs.ENCODING_UTF8).split(cs.CHAR_ANGLE_OPEN, 1)[0]
        return name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT) or None

    @_site_scoped
    def _ingest_go_composite_literal_instantiations(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        boundary_types: frozenset[str],
    ) -> None:
        # `Error{...}` and `&Error{...}` are how Go constructs a struct: there
        # is no constructor call, so the call pass never saw a construction
        # and no Go program produced an INSTANTIATES edge (issue #1642). The
        # composite literal is the construction site. Only a literal whose
        # `type` names a type is one: a slice, map or array literal builds a
        # container, and its element literals carry no type of their own.
        # Revive-only, like the C++ braced-return pass: nothing is emitted
        # unless the type resolves to a registered first-party Class.
        registry = self._resolver.function_registry
        ensure_rel = self._emit_rel
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = stack.pop()
            if node.type in boundary_types:
                continue
            stack.extend(node.children)
            if node.type != cs.TS_GO_COMPOSITE_LITERAL:
                continue
            type_name = _go_composite_type_name(node.child_by_field_name(cs.FIELD_TYPE))
            if not type_name:
                continue
            class_qn = self._go_struct_class(type_name, module_qn)
            if class_qn is None:
                continue
            self._site_node = node
            for class_variant in self._go_visible_class_variants(
                class_qn, module_qn, node
            ):
                if registry.get(class_variant) != NodeType.CLASS:
                    continue
                ensure_rel(
                    caller_spec,
                    cs.RelationshipType.INSTANTIATES,
                    (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, class_variant),
                )

    def _go_struct_class(self, type_name: str, module_qn: str) -> str | None:
        """The registered Class a Go composite literal's type names, or None.

        Go types are PACKAGE-scoped: a bare `Name` can only be a type declared
        in the literal's own package (the files beside it), and `pkg.Name` one
        declared in the package the import map binds `pkg` to. Types are
        registered under the FILE that declares them (`proj.m.types.Error`),
        so the lookup crosses the file segment the source never names.

        Deliberately not `_resolve_class_name`: its last step is a repo-wide
        search by simple name, which bound `Error{}` in package `m` to a
        same-named struct in package `a`, or to a Python `class Error`, and
        dead-code then revived the wrong type while reporting the constructed
        one dead (#1642 review). The one Class named `Name` directly under a
        file of the right package is the answer; two candidates, or none,
        resolve to nothing rather than a guess.
        """
        package_alias, _, name = type_name.rpartition(cs.SEPARATOR_DOT)
        import_map = self._resolver.import_processor.import_mapping.get(module_qn) or {}
        if package_alias:
            packages = [import_map.get(package_alias)]
        else:
            # Own package first; a bare name can also be an exported type of a
            # DOT-imported package (`import . "proj/m"`), which the import
            # pass records under a `.`-prefixed key (#1747 review).
            packages = [module_qn.rpartition(cs.SEPARATOR_DOT)[0]] + [
                path
                for key, path in import_map.items()
                if key.startswith(cs.SEPARATOR_DOT)
            ]
        for package_qn in packages:
            if not package_qn:
                continue
            found = self._go_class_in_package(package_qn, name, module_qn)
            if found is not None:
                return found
        return None

    def _go_class_in_package(
        self, package_qn: str, name: str, module_qn: str
    ) -> str | None:
        """The one Class `name` declared directly under a file of `package_qn`.

        Two files of the package declaring the same name is Go's own error;
        the shape that does occur is a function-local type shadowing a
        package-level one, which the registry also files directly under the
        declaring module. The one declared in THIS file wins then, because a
        local type is what a bare literal in that file names (#1747 review).
        Anything still ambiguous resolves to nothing rather than a guess.
        """
        registry = self._resolver.function_registry
        depth = package_qn.count(cs.SEPARATOR_DOT) + 2
        candidates = [
            qn
            for qn in registry.find_with_prefix_and_suffix(package_qn, name)
            if registry.get(qn) == NodeType.CLASS
            and qn.count(cs.SEPARATOR_DOT) == depth
            and self._resolver.go_declaration_is_visible(qn, module_qn)
        ]
        if len(candidates) > 1:
            own = [
                qn
                for qn in candidates
                if qn.startswith(f"{module_qn}{cs.SEPARATOR_DOT}")
            ]
            candidates = own if own else candidates
        return candidates[0] if len(candidates) == 1 else None

    def _go_visible_class_variants(
        self, class_qn: str, module_qn: str, literal: Node
    ) -> list[str]:
        """The registry variants of `class_qn` that `literal` can name.

        One file declaring `Local` at package level and again inside a
        function registers both under one qn, the second as a `@line`
        variant, and a literal fanned out to both. Go scoping says a local
        type is visible from its declaration to the end of its innermost
        block and shadows the package-level twin there; a literal before the
        declaration, or outside the nested block that holds it, names the
        package type (CodeRabbit and #1747 review). So choose by position
        against that span. Any shape this cannot settle keeps the fan-out.
        """
        variants = self._resolver.function_registry.variants(class_qn)
        if len(variants) < 2 or not class_qn.startswith(
            f"{module_qn}{cs.SEPARATOR_DOT}"
        ):
            return variants
        name = class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        declarations = self._go_type_declaration_scopes(module_qn, name)
        spans = _go_variant_spans(variants, declarations)
        if spans is None:
            return variants
        # A point, not a row: `x := Local{}; type Local struct{}` on one line
        # puts the literal BEFORE the declaration, and rows alone attributed
        # it to the later local type (#1747 review).
        point: _Point = (literal.start_point[0], literal.start_point[1])
        local = [
            variant
            for variant, span in zip(variants, spans, strict=True)
            if span is not None and span[0] <= point <= span[1]
        ]
        package_level = [
            variant
            for variant, span in zip(variants, spans, strict=True)
            if span is None
        ]
        if len(local) == 1:
            return local
        if not local and len(package_level) == 1:
            return package_level
        return variants

    def _go_type_declaration_scopes(
        self, module_qn: str, name: str
    ) -> list[tuple[int, _Span | None]]:
        """(1-based line, visible span or None) per `type name` declaration.

        The span of a function-local declaration runs from the declaration's
        own (row, column) to the end of its innermost enclosing block: a bare
        `{ }` block, a loop or branch body, a `case` clause's implicit body,
        or the function body itself, which is where Go makes it visible.
        None marks a package-level declaration, visible everywhere in the
        file. In document order, which is the order the definition pass
        registered them in, so the first is the natural qn and the rest are
        variants named by their line.
        """
        type_inference = self._resolver.type_inference
        file_path = type_inference.module_qn_to_file_path.get(module_qn)
        if file_path is None or not (entry := type_inference.ast_cache.load(file_path)):
            return []
        root_node, _ = entry
        # Keyed on the root node itself: literals of one file are resolved
        # together, and a re-parsed file comes back as a new root.
        cached = self._go_type_declarations
        if cached is None or cached[0] is not root_node:
            cached = (root_node, _go_type_declarations_by_name(root_node))
            self._go_type_declarations = cached
        return list(cached[1].get(name, ()))

    def _ingest_go_composite_function_references(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        boundary_types: frozenset[str],
        language: cs.SupportedLanguage,
    ) -> None:
        # A Go function placed as a value in a composite literal, a func map
        # (`map[string]any{"rpad": rpad}`) or a func slice (`[]Handler{a, b}`), is
        # a dispatch table invoked later by key, never by a visible call, so its
        # entries look dead. Reference each from the enclosing scope. Go's literal
        # shape differs from the JS/Py pair form: composite_literal > literal_value >
        # {keyed_element(value=literal_element) | literal_element}, and the element
        # wraps the bare identifier one level down, so unwrap before resolving.
        resolve_func = self._resolver.resolve_function_call
        ensure_rel = self._emit_rel
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = self._site_node = stack.pop()
            if node.type in boundary_types:
                continue
            if node.type == cs.TS_GO_LITERAL_VALUE:
                for element in node.named_children:
                    self._site_node = element
                    if (inner := _go_literal_element_inner(element)) is None:
                        continue
                    self._emit_value_function_ref(
                        inner,
                        caller_spec,
                        module_qn,
                        local_var_types,
                        class_context,
                        resolve_func,
                        ensure_rel,
                        caller_qn=caller_spec[2],
                        language=language,
                    )
            stack.extend(node.children)

    @_site_scoped
    def _emit_value_function_ref(
        self,
        node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        resolve_func,
        ensure_rel,
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
    ) -> None:
        # A value cast for typing (`persistImpl as unknown as Persist`) is
        # transparent for reference resolution, and `fn.bind(ctx)` /
        # `fn.call(...)` / `fn.apply(...)` in value position (onError:
        # handleError.bind(toast)) hands off `fn`; peel both to a fixpoint.
        self._site_node = node
        node = self._peel_bound_callable(node)
        # An inline arrow/function-expression element (`handlers = [() => {}]`,
        # zod's `onattach = [(inst) => {...}]`) is registered anonymously in the
        # enclosing scope and named after no identifier, so resolve_func cannot
        # find it; reference it by position exactly like an inline call argument.
        if node.type in _INLINE_FUNC_VALUE_TYPES:
            self._emit_inline_arg_function_ref(
                node,
                caller_spec,
                ensure_rel,
                caller_spec[2],
                cs.RelationshipType.REFERENCES,
                module_qn,
            )
            return
        # Only a bare name / attribute / member-expression in value position names
        # a function; a call, comprehension or literal is not a reference to a
        # callable. Reuses the flow-arg ref types (identifier, Python attribute,
        # Go selector, JS/TS member expression).
        if node.type not in _FLOW_ARG_REF_TYPES:
            return
        # Resolved in the enclosing scope, as a call or a callback argument
        # is: a function declared a few lines above binds before a same-named
        # one in an unimported module (issue #3199).
        self._emit_callback_edge(
            caller_spec,
            node,
            module_qn,
            local_var_types,
            class_context,
            resolve_func,
            ensure_rel,
            caller_qn,
            cs.RelationshipType.REFERENCES,
            collection_value=True,
            language=language,
        )

    def _unwrap_ts_value(self, node: Node) -> Node:
        # Peel TS casts AND parens, interleaved (`((s) => {...}) as SetState`),
        # down to the wrapped value.
        current = node
        while current.type in _TS_BINDING_WRAPPER_TYPES:
            inner = current.named_child(0)
            if inner is None:
                break
            current = inner
        return current

    def _unwrap_ts_cast(self, node: Node) -> Node:
        # Peel TS cast wrappers (`x as T`, `x satisfies T`, `x!`) to the wrapped
        # value; they are transparent for reference resolution. The wrapped value
        # is the first named child; casts nest (`x as unknown as T`), so loop.
        current = node
        while current.type in cs.TS_CAST_WRAPPER_TYPES:
            inner = current.named_child(0)
            if inner is None:
                break
            current = inner
        return current

    def _peel_bound_callable(self, node: Node, peel_parens: bool = False) -> Node:
        # Iterate cast (and optionally paren) unwraps with the bound-call
        # unwrap to a FIXPOINT: `(handler as any).bind(null)` interleaves a
        # cast INSIDE the bind receiver and `h.bind(a).bind(b)` chains, so
        # a single pass of either unwrap leaves a wrapper behind.
        while True:
            node = (
                self._unwrap_ts_value(node)
                if peel_parens
                else self._unwrap_ts_cast(node)
            )
            bound = self._unwrap_bound_function(node)
            if bound is None:
                return node
            node = bound

    def _unwrap_bound_function(self, node: Node) -> Node | None:
        # For `fn.bind(ctx)` (a call_expression whose function is `fn.bind`),
        # return the bound function `fn` (the member object) so the value is
        # referenced as `fn`, not the Function.prototype builtin. call/apply use
        # the function the same way. Returns None when the node is not such a call.
        if node.type != cs.TS_CALL_EXPRESSION:
            return None
        fn = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if fn is None or fn.type != cs.TS_MEMBER_EXPRESSION:
            return None
        prop = fn.child_by_field_name(cs.FIELD_PROPERTY)
        if (
            prop is None
            or safe_decode_text(prop) not in cs.JS_FUNCTION_PROTOTYPE_METHODS
        ):
            return None
        return fn.child_by_field_name(cs.FIELD_OBJECT)

    @_site_scoped
    def _emit_inline_value_function_ref(
        self,
        pair: Node,
        value: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        ensure_rel,
    ) -> None:
        # An inline arrow/function-expression object value is registered by the
        # definition pass under {enclosing_scope}.<name>. An identifier key names it
        # by the key (scope.onSuccess); a string-literal key ({'onSuccess': ...})
        # has no property name, so it registers as scope.anonymous_<row>_<col> from
        # the value's position. Reference every candidate actually registered
        # (variants cover same-name duplicates in one scope).
        self._site_node = value
        if self._reference_recorded(caller_spec, value, module_qn, ensure_rel):
            return
        names = [f"{cs.PREFIX_ANONYMOUS}{value.start_point[0]}_{value.start_point[1]}"]
        key_node = pair.child_by_field_name(cs.FIELD_KEY)
        if (
            key_node is not None
            and key_node.type in (cs.TS_PROPERTY_IDENTIFIER, cs.TS_IDENTIFIER)
            and (key := safe_decode_text(key_node))
        ):
            names.append(key)
            # A value nested under ANOTHER pair-arrow (`{ onCreated: (s) => {
            # s.setEvents({ compute: ... }) } }`) registers under the pair-key
            # PATH (scope.onCreated.compute); prefix the ancestor pair keys so
            # the candidate matches the def pass's qn.
            if pair_path := self._ancestor_pair_key_path(pair):
                names.append(f"{pair_path}{cs.SEPARATOR_DOT}{key}")
        # A NAMED function expression value (`get: function getrouter() {...}`,
        # express) registers by its OWN name; neither the key nor the position
        # form matches it, so try the name under the scope and module-flat
        # (where the def pass puts it).
        name_node = value.child_by_field_name(cs.FIELD_NAME)
        own = safe_decode_text(name_node) if name_node is not None else None
        if own:
            names.append(own)
        candidates = _scoped_candidates(caller_spec[2], names)
        if own:
            candidates.add(f"{module_qn}{cs.SEPARATOR_DOT}{own}")
        self._reference_registered(
            caller_spec, candidates, ensure_rel, cs.RelationshipType.REFERENCES
        )

    def _ancestor_pair_key_path(self, pair: Node) -> str | None:
        # Dotted key path of the ENCLOSING pairs above this one (`compute` inside
        # `onCreated: (s) => ...` -> "onCreated"), outermost first; None when the
        # pair has no pair ancestors. Registry-guarded by the caller, so an
        # over-collected path (ancestors above the scanning scope) just misses.
        keys: list[str] = []
        current = pair.parent
        while current is not None:
            if current.type == cs.TS_PY_PAIR:
                key_node = current.child_by_field_name(cs.FIELD_KEY)
                if (
                    key_node is not None
                    and key_node.type in (cs.TS_PROPERTY_IDENTIFIER, cs.TS_IDENTIFIER)
                    and (key := safe_decode_text(key_node))
                ):
                    keys.append(key)
            current = current.parent
        if not keys:
            return None
        keys.reverse()
        return cs.SEPARATOR_DOT.join(keys)

    @_site_scoped
    def _emit_shorthand_method_ref(
        self,
        method_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        ensure_rel,
    ) -> None:
        # The def pass registers a shorthand method by NAME at MODULE scope
        # (persist's thenable `catch` -> `...middleware.persist.catch`), while
        # this scan runs per enclosing caller; try both scopes, plus the
        # position form used when the name is taken.
        self._site_node = method_node
        if self._reference_recorded(caller_spec, method_node, module_qn, ensure_rel):
            return
        name_node = method_node.child_by_field_name(cs.FIELD_NAME)
        names = [
            f"{cs.PREFIX_ANONYMOUS}"
            f"{method_node.start_point[0]}_{method_node.start_point[1]}"
        ]
        name = safe_decode_text(name_node) if name_node is not None else None
        if name:
            names.append(name)
        candidates = _scoped_candidates(caller_spec[2], names)
        if name:
            candidates.add(f"{module_qn}{cs.SEPARATOR_DOT}{name}")
        self._reference_registered(
            caller_spec, candidates, ensure_rel, cs.RelationshipType.REFERENCES
        )

    @_site_scoped
    def _ingest_default_param_references(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        caller_qn: str | None,
        language: cs.SupportedLanguage,
    ) -> None:
        params = caller_node.child_by_field_name(cs.FIELD_PARAMETERS)
        if params is None:
            return
        resolve_func = self._resolver.resolve_function_call
        ensure_rel = self._emit_rel
        for param in params.named_children:
            self._site_node = param
            # TS carries a param default in required_parameter's `value` field;
            # plain JS wraps the param in an assignment_pattern whose default
            # sits under `right`. Scan both forms.
            value = param.child_by_field_name(
                cs.FIELD_VALUE
            ) or param.child_by_field_name(cs.FIELD_RIGHT)
            if value is None:
                continue
            value = self._unwrap_ts_value(value)
            if (
                value.type in _ASSIGNMENT_RHS_REF_TYPES
                or value.type in _INLINE_FUNC_VALUE_TYPES
            ):
                self._emit_callback_edge(
                    caller_spec,
                    value,
                    module_qn,
                    local_var_types,
                    class_context,
                    resolve_func,
                    ensure_rel,
                    caller_qn,
                    cs.RelationshipType.REFERENCES,
                    language=language,
                )

    def _ingest_inline_call_arg_references(
        self,
        call_node: Node,
        caller_spec: tuple[str, str, str],
        ensure_rel,
        caller_qn: str | None,
        module_qn: str | None = None,
    ) -> None:
        args = call_node.child_by_field_name(cs.FIELD_ARGUMENTS)
        if args is None:
            return
        for arg in args.named_children:
            value = self._unwrap_ts_value(arg)
            if value.type in _INLINE_FUNC_VALUE_TYPES:
                self._emit_inline_arg_function_ref(
                    value,
                    caller_spec,
                    ensure_rel,
                    caller_qn,
                    cs.RelationshipType.REFERENCES,
                    module_qn=module_qn,
                )

    @_site_scoped
    def _emit_inline_arg_function_ref(
        self,
        arg_node: Node,
        source_spec: tuple[str, str, str],
        ensure_rel,
        caller_qn: str | None = None,
        rel_type: cs.RelationshipType = cs.RelationshipType.REFERENCES,
        module_qn: str | None = None,
    ) -> None:
        # The node's OWN source span records the qn the definition pass minted,
        # so resolve by span first when the module is known: it is authoritative
        # across the two ways caller_qn can mislead a name/position guess. An
        # object-literal method nested in a bound arrow is named FLAT (`mod.
        # update`, dropping the nameless `make`) while the function it contains
        # nests a level deeper (`mod.make.update.anonymous_R_C`), so no
        # `{caller_qn}.anonymous_R_C` candidate matches (issue #985); and a NESTED
        # named function-expression (`mod.make.update.handler`) whose name
        # collides with a module-level function would otherwise match the
        # module-flat name candidate and reference the WRONG top-level node. The
        # candidate fallback is kept for an incremental run where an unchanged
        # file's span was not re-recorded this pass.
        self._site_node = arg_node
        if (
            module_qn is not None
            and (loc := self._recorded_caller(arg_node, module_qn)) is not None
        ):
            # The label the definition pass wrote: a class field holding an
            # arrow (`static create = () => ...`) is a Method, and an edge
            # naming it a Function was dropped for want of that node.
            ensure_rel(
                source_spec,
                rel_type,
                (loc.label, cs.KEY_QUALIFIED_NAME, loc.qualified_name),
            )
            return
        self._emit_inline_ref_candidates(
            arg_node, source_spec, ensure_rel, caller_qn, rel_type, module_qn
        )

    def _emit_inline_ref_candidates(
        self,
        arg_node: Node,
        source_spec: tuple[str, str, str],
        ensure_rel,
        caller_qn: str | None,
        rel_type: cs.RelationshipType,
        module_qn: str | None,
    ) -> None:
        # An inline arrow/function-expression call argument is registered by the
        # definition pass as {enclosing_scope}.anonymous_<row>_<col> from its own
        # start position. The anonymous node lives in the CALLER's scope, so build
        # the candidate from caller_qn (source_spec[2] is the callee for the
        # callable-param path). Registry guard skips unregistered names.
        scope_qn = caller_qn or source_spec[2]
        suffixes = [
            f"{cs.SEPARATOR_DOT}{cs.PREFIX_ANONYMOUS}"
            f"{arg_node.start_point[0]}_{arg_node.start_point[1]}"
        ]
        # A NAMED function expression argument (`this.on('mount', function
        # onmount(parent) {...})`, express) registers by its own NAME; the
        # position form never matches it, so try the name too, both under the
        # caller scope and module-flat (where the def pass puts it).
        name_node = arg_node.child_by_field_name(cs.FIELD_NAME)
        named = safe_decode_text(name_node) if name_node is not None else None
        if named:
            suffixes.append(f"{cs.SEPARATOR_DOT}{named}")
        # A duplicate-variant caller (a TS overload implementation registers as
        # `useStore@27`) owns anons the def pass registers under the NATURAL qn
        # (`useStore.anonymous_R_C`); try the variant-stripped scope too.
        scopes = _scope_qn_candidates(scope_qn)
        if named and module_qn is not None and module_qn not in scopes:
            scopes = [*scopes, module_qn]
        self._reference_registered(
            source_spec,
            [f"{scope}{suffix}" for scope in scopes for suffix in suffixes],
            ensure_rel,
            rel_type,
        )

    def _reference_recorded(
        self,
        source_spec: tuple[str, str, str],
        function: Node,
        module_qn: str,
        ensure_rel,
    ) -> bool:
        """The reference to the very function an object literal holds here:
        `Calendar.prototype = { draw: function () {} }` holds Calendar's."""
        recorded = self._recorded_caller(function, module_qn)
        if recorded is None:
            return False
        qn = recorded.qualified_name
        kind = self._resolver.function_registry.get(qn)
        if kind not in (NodeType.FUNCTION, NodeType.METHOD):
            return False
        ensure_rel(
            source_spec,
            cs.RelationshipType.REFERENCES,
            (cs.NodeLabel(kind.value), cs.KEY_QUALIFIED_NAME, qn),
        )
        return True

    def _reference_registered(
        self,
        source_spec: tuple[str, str, str],
        candidates: Iterable[str],
        ensure_rel,
        rel_type: cs.RelationshipType,
    ) -> None:
        # Only a function or method the definition pass registered gets an
        # edge, each of its duplicate variants included, under the label it
        # was written with, so an over-collected candidate costs a lookup and
        # never a dangling relationship.
        registry = self._resolver.function_registry
        for candidate in candidates:
            for target_qn in registry.variants(candidate):
                match registry.get(target_qn):
                    case NodeType.FUNCTION | NodeType.METHOD as kind:
                        ensure_rel(
                            source_spec,
                            rel_type,
                            (
                                cs.NodeLabel(kind.value),
                                cs.KEY_QUALIFIED_NAME,
                                target_qn,
                            ),
                        )

    @staticmethod
    def _flow_scope_boundaries(lang_config: LanguageSpec) -> frozenset[str]:
        # A nested function/class scope; a scan of a function body must not descend
        # into one, since its returns and local bindings belong to it, not the
        # enclosing scope. The Python set is unioned in so Python keeps its exact
        # prior behaviour (its decorated_definition wrapper is not a config type).
        return (
            _PY_SCOPE_BOUNDARY_TYPES
            | frozenset(lang_config.function_node_types)
            | frozenset(lang_config.class_node_types)
        )

    def _collect_returned_callables(
        self,
        caller_node: Node,
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        boundary_types: frozenset[str],
        language: cs.SupportedLanguage,
    ) -> None:
        # Record which functions/closures this function may return, so a call site
        # that binds and invokes the returned value (x = factory(); x(cb)) can flow
        # cb into the returned closure. Only this scope's own return statements
        # count; a nested function's returns belong to it.
        stack: list[Node] = [
            c for c in caller_node.named_children if c.named_child_count > 0
        ]
        while stack:
            node = stack.pop()
            if node.type in boundary_types:
                continue
            if node.type == cs.TS_PY_RETURN_STATEMENT:
                for name in self._returned_names(node):
                    self._record_returned_callable(
                        name,
                        caller_qn,
                        module_qn,
                        local_var_types,
                        class_context,
                        language,
                        node.start_byte,
                    )
                for name in self._returned_call_names(node):
                    self._record_returned_call(
                        name,
                        caller_qn,
                        module_qn,
                        local_var_types,
                        class_context,
                        language,
                        node.start_byte,
                    )
                continue
            stack.extend(c for c in node.named_children if c.named_child_count > 0)

    def _returned_names(self, return_node: Node) -> list[str]:
        # The identifier / attribute names a return statement hands back.
        # Go and Lua wrap every return value in an `expression_list`; unwrap
        # only a single-expression list with no comma (skipping multi-value
        # returns like `return helper, nil` and Python 1-tuples `return f,`).
        names: list[str] = []
        for returned in return_node.named_children:
            unwrapped = self._unwrap_single_expression_list(returned)
            if unwrapped is None:
                continue
            child = self._unwrap_ts_cast(unwrapped)
            if child.type in (
                cs.TS_PY_IDENTIFIER,
                cs.TS_PY_ATTRIBUTE,
                cs.TS_SELECTOR_EXPRESSION,
                cs.TS_DOT_INDEX_EXPRESSION,
            ) and (name := safe_decode_text(child)):
                names.append(name)
        return names

    @staticmethod
    def _unwrap_single_expression_list(node: Node) -> Node | None:
        if node.type != cs.TS_GO_EXPRESSION_LIST:
            return node
        if any(c.type == cs.CHAR_COMMA for c in node.children):
            return None
        exprs = [c for c in node.named_children if c.type != cs.TS_COMMENT]
        return exprs[0] if len(exprs) == 1 else None

    def _returned_call_names(self, return_node: Node) -> list[str]:
        # The functions a Python return statement calls for its value.
        names: list[str] = []
        for returned in return_node.named_children:
            if returned.type != cs.TS_PY_CALL:
                continue
            function = returned.child_by_field_name(cs.TS_FIELD_FUNCTION)
            if (
                function is not None
                and function.type in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE)
                and (name := safe_decode_text(function))
            ):
                names.append(name)
        return names

    def _record_returned_call(
        self,
        name: str,
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        language: cs.SupportedLanguage,
        call_point: int,
    ) -> None:
        resolved = self._resolver.resolve_function_call(
            name,
            module_qn,
            local_var_types,
            class_context,
            caller_qn,
            language,
            call_point=call_point,
        )
        if (
            resolved is None
            or resolved[0] not in _FLOW_PRODUCER_LABELS
            or self._resolver.last_resolution != cs.EdgeResolution.EXACT
        ):
            return
        self._flow_bucket.returned_calls.setdefault(caller_qn, set()).add(resolved[1])

    def _callback_receiver_types(
        self,
        node: Node,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        types: dict[str, str] | None,
    ) -> dict[str, str] | None:
        if language != cs.SupportedLanguage.PYTHON or node.type != cs.TS_PY_ATTRIBUTE:
            return types
        receiver = safe_decode_text(node.child_by_field_name(cs.FIELD_OBJECT))
        if not receiver or not receiver.isidentifier() or (types and receiver in types):
            return types
        imports = self._resolver.import_processor.import_mapping.get(module_qn, {})
        target = module_instance_class(node, receiver, module_qn, imports)
        if (
            target
            and self._resolver.function_registry.get(
                qn := self._resolver._follow_reexports(target)
            )
            == cs.NodeLabel.CLASS
        ):
            return {**(types or {}), receiver: qn}
        return types

    def _callback_value_target(
        self,
        node: Node,
        name: str,
        module_qn: str,
        class_context: str | None,
        language: cs.SupportedLanguage | None,
        resolved: tuple[str, str] | None,
    ) -> tuple[str, str] | None:
        if (
            language is not None
            and language in _JS_TS_LANGUAGES
            and node.type == cs.TS_MEMBER_EXPRESSION
            and (
                resolved is None
                or self._resolver.last_resolution == cs.EdgeResolution.HEURISTIC
            )
        ):
            receiver = node.child_by_field_name(cs.FIELD_OBJECT)
            if _is_plain_function_this(receiver):
                # `function run() { return this.go }` runs as the method of
                # whatever it is assigned to, so a member of that name stays
                # a guess.
                return resolved
            declared = self._js_receiver_declaration(
                _JsValueContext(module_qn, language, class_context), receiver
            )
            if declared is None or declared.foreign:
                return None
            target = self._js_declared_instance_member(
                self._resolver._follow_reexports(declared.qn), node
            )
            if target is None or self._is_accessor_variant(target[1]):
                return None
            return target
        if resolved is None or self._unbound_callback_value(
            language, name, resolved[1], module_qn, node
        ):
            return None
        return resolved

    def _unbound_callback_value(
        self,
        language: cs.SupportedLanguage | None,
        name: str,
        target: str,
        module_qn: str,
        argument: Node | None = None,
    ) -> bool:
        # A value read offers no evidence the member is even callable.
        # A name-only candidate must not become an exact call later when
        # the value is returned from a factory or passed through a parameter.
        if language == cs.SupportedLanguage.PYTHON:
            if self._resolver.function_registry.is_property(target):
                return True
        elif language == cs.SupportedLanguage.LUA:
            # `register(run)` hands over what the call is about. A table or a
            # `return` holds mostly plain values, so a guess is no evidence.
            holder = argument.parent if argument is not None else None
            return (
                holder is not None
                and holder.type != cs.TS_ARGUMENTS
                and self._resolver.last_resolution == cs.EdgeResolution.HEURISTIC
            )
        elif language not in _JS_TS_LANGUAGES:
            return False
        if self._resolver.last_resolution != cs.EdgeResolution.HEURISTIC:
            return False
        if cs.SEPARATOR_DOT in name:
            return True
        return (
            language in _JS_TS_LANGUAGES
            and argument is not None
            and argument.type == cs.TS_IDENTIFIER
            and not self._js_collection_binding(argument, name, module_qn)
        )

    def _record_returned_callable(
        self,
        name: str,
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        language: cs.SupportedLanguage,
        call_point: int,
    ) -> None:
        registry = self._resolver.function_registry
        nested_qn = f"{caller_qn}{cs.SEPARATOR_DOT}{name}"
        # A duplicated name (if/else twin definitions) returns whichever
        # branch ran, so record EVERY twin; recording one leaves the others
        # unreachable and falsely dead.
        if nested_qn in registry:
            target_qn = nested_qn
        else:
            resolved = self._resolver.resolve_function_call(
                name,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language,
                call_point=call_point,
            )
            # Go's resolver falls back to HEURISTIC via the name trie when a
            # parameter or local shadows a package function, so require EXACT
            # resolution for Go without rejecting Python `from m import *`
            # wildcard matches (which resolve as HEURISTIC).
            if (
                resolved is None
                or resolved[0] not in _CALLABLE_NODE_LABELS
                or self._unbound_callback_value(language, name, resolved[1], module_qn)
                or (
                    language == cs.SupportedLanguage.GO
                    and self._resolver.last_resolution != cs.EdgeResolution.EXACT
                )
            ):
                return
            target_qn = resolved[1]
        self._flow_bucket.returned_callables.setdefault(caller_qn, set()).update(
            registry.variants(target_qn)
        )

    def _build_factory_alias_map(
        self,
        caller_node: Node,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        boundary_types: frozenset[str],
        caller_qn: str | None,
        language: cs.SupportedLanguage,
    ) -> dict[str, tuple[str, bool]]:
        # Map a local `x` to the function `factory` in `x = factory(...)`, so a
        # later `x(cb)` can be traced through factory's returned closure. Handles
        # each flow language's binding form (Python assignment, JS/TS
        # variable_declarator, Go short_var_declaration, C++ init_declarator).
        resolve_func = self._resolver.resolve_function_call
        aliases: dict[str, tuple[str, bool]] = {}
        stack: list[Node] = list(caller_node.children)
        while stack:
            node = stack.pop()
            if node.type in boundary_types:
                continue
            for var, fn_name in self._factory_bindings(node):
                if (
                    resolved := resolve_func(
                        fn_name,
                        module_qn,
                        local_var_types,
                        class_context,
                        caller_qn,
                        language,
                        call_point=node.start_byte,
                    )
                ) is not None:
                    exact = self._resolver.last_resolution == cs.EdgeResolution.EXACT
                    aliases.setdefault(var, (resolved[1], exact))
            stack.extend(node.children)
        return aliases

    def _factory_bindings(self, node: Node) -> list[tuple[str, str]]:
        # Yield (local_name, called_function_name) for a `x = f(...)` binding node.
        match node.type:
            case cs.TS_PY_ASSIGNMENT:
                return self._simple_factory_binding(
                    node, cs.TS_FIELD_LEFT, cs.TS_FIELD_RIGHT, cs.TS_PY_CALL
                )
            case cs.TS_VARIABLE_DECLARATOR:
                return self._simple_factory_binding(
                    node, cs.TS_FIELD_NAME, cs.FIELD_VALUE, cs.TS_CALL_EXPRESSION
                )
            case cs.CppNodeType.INIT_DECLARATOR:
                return self._simple_factory_binding(
                    node, cs.TS_FIELD_DECLARATOR, cs.FIELD_VALUE, cs.TS_CALL_EXPRESSION
                )
            case cs.TS_GO_SHORT_VAR_DECLARATION:
                return self._go_factory_bindings(node)
            case _:
                return []

    def _simple_factory_binding(
        self, node: Node, name_field: str, value_field: str, call_type: str
    ) -> list[tuple[str, str]]:
        left = node.child_by_field_name(name_field)
        right = node.child_by_field_name(value_field)
        # `const x = factory(...) as T` wraps the call in a cast; unwrap so the
        # factory binding is still recognised.
        if right is not None:
            right = self._unwrap_ts_cast(right)
        if (
            left is not None
            and left.type == cs.TS_PY_IDENTIFIER
            and right is not None
            and right.type == call_type
            and (var := safe_decode_text(left))
            and (fn := right.child_by_field_name(cs.TS_FIELD_FUNCTION)) is not None
            and (fn_name := safe_decode_text(fn))
        ):
            return [(var, fn_name)]
        return []

    def _go_factory_bindings(self, node: Node) -> list[tuple[str, str]]:
        # Go `a, b := f(), g()`: pair each left identifier with the call in the
        # same position of the right expression list.
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        right = node.child_by_field_name(cs.TS_FIELD_RIGHT)
        if left is None or right is None:
            return []
        left_items = [c for c in left.named_children if c.type != cs.TS_COMMENT]
        right_items = [c for c in right.named_children if c.type != cs.TS_COMMENT]
        bindings: list[tuple[str, str]] = []
        for name_node, call in zip(left_items, right_items):
            if (
                name_node.type == cs.TS_PY_IDENTIFIER
                and call.type == cs.TS_CALL_EXPRESSION
                and (var := safe_decode_text(name_node))
                and (fn := call.child_by_field_name(cs.TS_FIELD_FUNCTION)) is not None
                and (fn_name := safe_decode_text(fn))
            ):
                bindings.append((var, fn_name))
        return bindings

    def _resolve_callback_qn(
        self,
        node: Node,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        caller_qn: str | None,
        language: cs.SupportedLanguage,
    ) -> str | None:
        if node.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
            return None
        if not (text := safe_decode_text(node)):
            return None
        resolved = self._flow_argument_target(
            node, text, module_qn, local_var_types, class_context, caller_qn, language
        )
        if resolved is None or resolved[0] not in _CALLABLE_NODE_LABELS:
            return None
        return resolved[1]

    def _flow_argument_target(
        self,
        node: Node,
        text: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        caller_qn: str | None,
        language: cs.SupportedLanguage,
    ) -> tuple[str, str] | None:
        resolved = self._resolver.resolve_function_call(
            text,
            module_qn,
            self._callback_receiver_types(node, module_qn, language, local_var_types),
            class_context,
            caller_qn,
            language,
            call_point=node.start_byte,
        )
        resolved = self._callback_value_target(
            node, text, module_qn, class_context, language, resolved
        )
        if resolved is None:
            return None
        if language in _JS_TS_LANGUAGES and self._is_accessor_variant(resolved[1]):
            return None
        return resolved

    def _record_python_chained_call(
        self, ctx: _CallScanContext, call_node: Node
    ) -> None:
        """`factory()()` calls what factory returns, as `x = factory(); x()`
        does: record it the same way, as many calls deep as it is written."""
        if not ctx.is_python:
            return
        depth = 0
        function = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        while function is not None and function.type == cs.TS_PY_CALL:
            depth += 1
            function = function.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if (
            not depth
            or function is None
            or function.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE)
            or not (name := safe_decode_text(function))
        ):
            return
        factory = ctx.resolve_func(
            name,
            ctx.module_qn,
            ctx.local_var_types,
            ctx.class_context,
            ctx.caller_qn,
            ctx.language,
            call_point=function.start_byte,
        )
        if (
            factory is None
            or factory[0] not in _FLOW_PRODUCER_LABELS
            or self._resolver.last_resolution != cs.EdgeResolution.EXACT
        ):
            return
        self._record_factory_call(
            call_node,
            ctx.caller_qn,
            factory[1],
            ctx.module_qn,
            ctx.local_var_types,
            ctx.class_context,
            ctx.language,
            depth,
        )

    def _record_factory_call(
        self,
        call_node: Node,
        scope_qn: str,
        factory_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        language: cs.SupportedLanguage,
        depth: int = 1,
        callbacks_only: bool = False,
    ) -> None:
        positional, keyword = self._parse_call_arguments(call_node)
        pos_qns = tuple(
            self._resolve_callback_qn(
                n, module_qn, local_var_types, class_context, scope_qn, language
            )
            or ""
            for n in positional
        )
        kw_qns = tuple(
            (name, qn)
            for name, value in keyword.items()
            if (
                qn := self._resolve_callback_qn(
                    value,
                    module_qn,
                    local_var_types,
                    class_context,
                    scope_qn,
                    language,
                )
            )
        )
        # The returned function runs whether or not the call hands it a
        # callback, so the call is kept either way; a factory the resolver
        # only guessed is kept only for the callbacks it carries, as before.
        if callbacks_only and not (any(pos_qns) or kw_qns):
            return
        self._flow_bucket.factory_calls.append(
            _FactoryCall(scope_qn, factory_qn, pos_qns, kw_qns, depth)
        )

    def _parse_call_arguments(
        self, call_node: Node
    ) -> tuple[list[Node], dict[str, Node]]:
        args_node = _find_call_arguments_node(call_node)
        if args_node is None:
            return [], {}
        return _split_call_arguments(args_node)

    def _js_unbound_collection_value(
        self,
        node: Node,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        *,
        collection_value: bool,
    ) -> bool:
        """Whether a name held by a JS/TS object or array literal is bound to
        no function where it stands."""
        if language not in _JS_TS_LANGUAGES:
            return False
        held = node.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER or (
            collection_value and node.type == cs.TS_IDENTIFIER
        )
        return held and not self._js_collection_binding(node, name, module_qn)

    def _js_collection_binding(self, node: Node, name: str, module_qn: str) -> bool:
        # A setting like `{timeout}` may have a project-wide namesake,
        # or shadow a function in this module. Only the innermost binding
        # can supply the callback. Imports, including require declarators,
        # are resolved through the normal import map.
        imported = name in self._resolver.import_processor.import_mapping.get(
            module_qn, {}
        )
        entries = [
            (owner.start_byte, fn, owner)
            for fn, owner in self._js_bindings_at(node, name, module_qn)
            if owner is not None
        ]
        file, bare = self._resolver.js_bare_bindings
        bindings = bare.get(name, ()) if file == module_qn else ()
        if not entries:
            # The file's own function counts where a syntax error has cut its
            # scope off from here; any other guess is a namesake.
            return (
                imported
                or self._resolver.last_resolution != cs.EdgeResolution.HEURISTIC
                or any(b.may_be_cut_off and b.target for b in bindings)
            )
        start = max(entry[0] for entry in entries)
        # `const { run } = require('./api')` in a function binds an import.
        required = any(b.imported and b.start == start for b in bindings)
        return any(
            fn is not None or (imported and (required or owner.parent is None))
            for pos, fn, owner in entries
            if pos == start
        )

    @_site_scoped
    def _emit_callback_edge(
        self,
        source_spec: tuple[str, str, str],
        arg_node: Node,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        resolve_func,
        ensure_rel,
        caller_qn: str | None,
        rel_type: cs.RelationshipType,
        *,
        collection_value: bool = False,
        language: cs.SupportedLanguage | None,
    ) -> None:
        # A TS cast (`handler as any`, `fn satisfies T`, `cb!`) is transparent
        # for reference resolution, and `fn.bind(ctx)` / `.call` / `.apply` in
        # argument position (addEventListener("click", handler.bind(this)),
        # django admin's inlines.js) hands off `fn` while the call itself
        # resolves to the Function.prototype builtin; peel both to a fixpoint.
        self._site_node = arg_node
        arg_node = self._peel_bound_callable(arg_node)
        # An arrow/function-expression passed DIRECTLY as a call argument
        # (useCallback(() => {}), setTimeout(() => {}), arr.map(x => ...)) is
        # registered anonymously in the enclosing scope but named after no
        # identifier, so resolve_func cannot find it. The call consumes it, so
        # reference it by position the same way inline object-literal values are.
        if _is_inline_func_value(arg_node, language):
            self._emit_inline_arg_function_ref(
                arg_node, source_spec, ensure_rel, caller_qn, rel_type, module_qn
            )
            return
        if self._emit_cpp_functor_callback(
            arg_node, source_spec, module_qn, local_var_types, ensure_rel, language
        ):
            return
        go_base, arg_text = _callback_reference(arg_node, language)
        if not arg_text or self._is_c_shadowed_arg(arg_node, module_qn, language):
            return
        if own := self._js_private_callback(arg_node, arg_text, module_qn, language):
            ensure_rel(source_spec, rel_type, own)
            return
        if language == cs.SupportedLanguage.CSHARP and self._emit_csharp_method_group(
            arg_node,
            arg_text,
            source_spec,
            module_qn,
            local_var_types,
            caller_qn,
            ensure_rel,
            rel_type,
        ):
            return
        # The caller's language and the value's site, as for a call: without
        # the language the resolver skips that language's own rules for the
        # name (Go's local, sibling-file and no-method rules for a bare name;
        # the JS/TS/Dart, C++ and Python rules for a member), and the value
        # binds what a call of the same name would not (#3822). Without the
        # site a local's rule counts the value inside every block declaring
        # the name, before or after it (PR #3829 review).
        resolved = resolve_func(
            arg_text,
            module_qn,
            self._callback_receiver_types(
                arg_node, module_qn, language, local_var_types
            ),
            class_context,
            caller_qn,
            language,
            call_point=arg_node.start_byte,
        )
        resolved = self._callback_value_target(
            arg_node, arg_text, module_qn, class_context, language, resolved
        )
        if resolved is None or (go_base and not self._exact_go_function(resolved)):
            return
        if self._js_unbound_collection_value(
            arg_node,
            arg_text,
            module_qn,
            language,
            collection_value=collection_value,
        ):
            return
        if resolved[0] == cs.NodeLabel.CLASS:
            resolved = self._class_value_target(
                arg_node,
                source_spec,
                resolved[1],
                rel_type,
                ensure_rel,
                module_qn,
                caller_qn,
                language,
            )
        if resolved is None or not self._is_callable_node(*resolved):
            return
        res_type, res_qn = resolved
        # A Dart property accessor in expression/argument position is a
        # property access, not a callback tear-off (#869). In JS/TS, the
        # accessor pass owns `this`, cast, and identifier receivers with
        # flow-sensitive read/write distinction (#3888); single-side chained
        # getter reads (`makeBox().value`) emit only the getter variant so a
        # paired setter does not fan out as overload, while mixed static/
        # instance families keep their side intact.
        handled, getters = self._resolve_property_access_callback(
            arg_node, res_qn, language, module_qn, local_var_types
        )
        if handled:
            self._emit_getter_variants(
                source_spec, res_type, getters, rel_type, ensure_rel
            )
            return
        self._emit_callback_targets(
            source_spec, res_type, res_qn, rel_type, ensure_rel, module_qn, language
        )

    def _is_callable_node(self, label: str, qn: str) -> bool:
        # Only callables are meaningful callback/reference targets: a value can
        # resolve to an Interface/Type node (`selector = identity as Selector`
        # resolves the cast's TYPE name in some paths), and emitting that
        # produces schema-invalid edges.
        # And only a callable the graph has a node for. A member read on a
        # builtin-typed receiver (`error.customDelay` on an Error,
        # `items.length` on an Array) resolves to a synthetic `builtin.*` qn
        # that is never created, a property as often as a method, so the
        # edge could only be dropped by the database and counted as a failed
        # write on every index (issue #2438; #652 for the call form).
        return (
            label in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
            and qn in self._resolver.function_registry
        )

    def _js_ts_owned_arg_static_side(
        self,
        arg_node: Node,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> tuple[bool, bool | None]:
        """Return (owned_by_accessor_pass, is_static_side_if_known)."""
        if arg_node.type != cs.TS_MEMBER_EXPRESSION:
            return True, None
        recv, cast_type = _peel_ts_getter_receiver(
            arg_node.child_by_field_name(cs.FIELD_OBJECT)
        )
        if cast_type is not None:
            return True, False
        if recv is None:
            return True, None
        if recv.type == cs.TS_THIS:
            return True, self._js_ts_this_static_side(arg_node)
        if recv.type == cs.TS_IDENTIFIER:
            recv_name = safe_decode_text(recv)
            resolved = (
                self._js_ts_resolve_identifier_receiver(
                    recv_name, module_qn, local_var_types or {}
                )
                if recv_name
                else None
            )
            return True, (resolved[1] if resolved is not None else None)
        return False, None

    def _is_this_callback_receiver(self, arg_node: Node) -> bool:
        if arg_node.type != cs.TS_MEMBER_EXPRESSION:
            return False
        recv, cast_type = _peel_ts_getter_receiver(
            arg_node.child_by_field_name(cs.FIELD_OBJECT)
        )
        return cast_type is None and recv is not None and recv.type == cs.TS_THIS

    def _is_accessor_variant(self, qn: str) -> bool:
        registry = self._resolver.function_registry
        return registry.is_property(qn) or registry.is_setter(qn)

    def _js_ts_non_accessor_side(
        self, variants: list[str], is_static: bool | None
    ) -> list[str]:
        if is_static is None:
            return []
        registry = self._resolver.function_registry
        side = [v for v in variants if registry.is_static(v) == is_static]
        if side and not any(self._is_accessor_variant(v) for v in side):
            return side
        return []

    def _resolve_property_access_callback(
        self,
        arg_node: Node,
        res_qn: str,
        language: cs.SupportedLanguage | None,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> tuple[bool, list[str]]:
        registry = self._resolver.function_registry
        if language == cs.SupportedLanguage.DART and self._is_accessor_variant(res_qn):
            return True, []
        if language not in _JS_TS_LANGUAGES:
            return False, []
        variants = registry.variants(res_qn)
        if not any(self._is_accessor_variant(v) for v in variants):
            return False, []
        owned, is_static = self._js_ts_owned_arg_static_side(
            arg_node, module_qn, local_var_types
        )
        if owned:
            if is_static is None and self._is_this_callback_receiver(arg_node):
                return True, [v for v in variants if not self._is_accessor_variant(v)]
            return True, self._js_ts_non_accessor_side(variants, is_static)
        sides = {registry.is_static(v) for v in variants}
        if len(sides) == 1 and all(self._is_accessor_variant(v) for v in variants):
            return True, [v for v in variants if registry.is_property(v)]
        return False, []

    def _emit_getter_variants(
        self,
        source_spec: tuple[str, str, str],
        res_type: str,
        getters: list[str],
        rel_type: cs.RelationshipType,
        ensure_rel: Callable[..., None],
    ) -> None:
        if not getters:
            return
        registry = self._resolver.function_registry
        prev_resolution = self._resolution
        self._resolution = (
            cs.EdgeResolution.OVERLOAD
            if len(getters) > 1
            else self._resolver.last_verdict
        )
        try:
            for variant in getters:
                kind = registry.get(variant)
                target_type = (
                    cs.NodeLabel(kind.value)
                    if kind in (NodeType.FUNCTION, NodeType.METHOD)
                    else res_type
                )
                ensure_rel(
                    source_spec,
                    rel_type,
                    (target_type, cs.KEY_QUALIFIED_NAME, variant),
                )
        finally:
            self._resolution = prev_resolution

    def _python_class_argument_is_value(
        self, node: Node, module: str, caller: str | None
    ) -> bool:
        # Both the argument and the collection pass visit isinstance(x, (C, D)).
        # Read the enclosing call at the value site so both agree about C and D.
        while node.parent is not None and node.parent.type in cs.PY_CLASS_ARG_WRAPPERS:
            node = node.parent
        args = node.parent
        if args is None or args.type != cs.TS_ARGUMENT_LIST:
            return False
        call = args.parent
        if call is None or call.type != cs.TS_PY_CALL:
            return False
        name = safe_decode_text(call.child_by_field_name(cs.FIELD_FUNCTION))
        if not name:
            return False
        head, dot, tail = name.partition(cs.SEPARATOR_DOT)
        if head != cs.KEYWORD_SELF and (
            head in self._resolver.python_local_names.get(caller or "", ())
            or f"{module}.{head}" in self._resolver.function_registry
        ):
            return False
        imports = self._resolver.import_processor.import_mapping.get(module, {})
        target = (imports.get(head, head) + dot + tail).removeprefix(
            f"{cs.PY_BUILTINS_MODULE}{cs.SEPARATOR_DOT}"
        )
        if target in cs.PY_EXCEPTION_TYPE_CALLS:
            return (
                next(
                    (arg for arg in args.named_children if arg.type != cs.TS_COMMENT),
                    None,
                )
                == node
            )
        return target in cs.PY_CLASS_VALUE_CALLS

    def _class_value_target(
        self,
        arg_node: Node,
        source_spec: tuple[str, str, str],
        class_qn: str,
        rel_type: cs.RelationshipType,
        ensure_rel,
        module_qn: str,
        caller_qn: str | None,
        language: cs.SupportedLanguage | None,
    ) -> tuple[str, str] | None:
        if (
            language == cs.SupportedLanguage.PYTHON
            and self._python_class_argument_is_value(arg_node, module_qn, caller_qn)
        ):
            # A class handed over as a value is referenced, not constructed.
            self._resolution = self._resolver.last_verdict
            ensure_rel(
                source_spec,
                cs.RelationshipType.REFERENCES,
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, class_qn),
            )
            return None
        return self._class_callback_target(
            source_spec, class_qn, rel_type, ensure_rel, module_qn, language
        )

    def _class_callback_target(
        self,
        source_spec: tuple[str, str, str],
        class_qn: str,
        rel_type: cs.RelationshipType,
        ensure_rel: Callable[..., None],
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> tuple[str, str] | None:
        # A class passed as a callback is called through its constructor.
        # None when the edges were already fanned out here, or when the
        # class has no `__init__` node to reference.
        registry = self._resolver.function_registry
        if any(
            registry.get(variant) in (NodeType.FUNCTION, NodeType.METHOD)
            for variant in registry.variants(class_qn)
        ):
            # A same-named def is passed on with the class (issue
            # #2621); the fan-out gives each variant its own target.
            self._emit_callback_targets(
                source_spec,
                cs.NodeLabel.CLASS,
                class_qn,
                rel_type,
                ensure_rel,
                module_qn,
                language,
            )
            return None
        init_qn = f"{class_qn}{cs.SEPARATOR_DOT}{cs.PY_METHOD_INIT}"
        if init_qn not in registry:
            return None
        return cs.NodeLabel.METHOD, init_qn

    def _emit_csharp_method_group(
        self,
        arg_node: Node,
        arg_text: str,
        source_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        caller_qn: str | None,
        ensure_rel: Callable[..., None],
        rel_type: cs.RelationshipType,
    ) -> bool:
        # True when the C# argument was handled as a method group (edges
        # emitted, or deliberately none); False falls through to resolution.
        # A bare method-group name binds the ENCLOSING type's method
        # group; reference the whole overload family (the delegate
        # type that selects one overload is invisible to syntax, and
        # the trie's lexicographic pick can even land on a sibling
        # class, Polly's EmptyAction). Falls through when the enclosing
        # type has no such member.
        if cs.SEPARATOR_DOT not in arg_text:
            engine = self._resolver.type_inference.csharp_type_inference
            # An in-scope LOCAL FUNCTION shadows any same-name member
            # (C# scoping) and the trie cannot see it at all: reference
            # the local group first (Serilog's CreateLogger passes its
            # Dispose/DisposeAsync locals to the Logger ctor).
            if locals_group := engine.csharp_local_function_group(
                arg_text, caller_qn, module_qn
            ):
                for target_qn in locals_group:
                    ensure_rel(
                        source_spec,
                        rel_type,
                        (
                            cs.NodeLabel.FUNCTION,
                            cs.KEY_QUALIFIED_NAME,
                            target_qn,
                        ),
                    )
                return True
            if family := engine.csharp_method_group_family(arg_text, caller_qn):
                for target_qn in family:
                    ensure_rel(
                        source_spec,
                        rel_type,
                        (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target_qn),
                    )
                    self._record_csharp_cross_module_use(module_qn, target_qn)
                return True
        else:
            # `recv.Name` is a method group only on a receiver the engine
            # can type; nothing else about it reaches the simple-name
            # fallback, which bound an untyped `@override.Value` to a
            # same-named first-party property (issue #1998).
            engine = self._resolver.type_inference.csharp_type_inference
            for target_qn in engine.csharp_member_group_argument(
                arg_node, local_var_types or {}, module_qn, caller_qn
            ):
                ensure_rel(
                    source_spec,
                    rel_type,
                    (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target_qn),
                )
                self._record_csharp_cross_module_use(module_qn, target_qn)
            return True
        return False

    def _emit_callback_targets(
        self,
        source_spec: tuple[str, str, str],
        res_type: str,
        res_qn: str,
        rel_type: cs.RelationshipType,
        ensure_rel: Callable[..., None],
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> None:
        registry = self._resolver.function_registry
        # The callback's OWN verdict, not the enclosing call's. `resolve_func`
        # just ran the resolver on `arg_text`, so `last_resolution` describes
        # this reference; `self._resolution` still describes the call whose
        # argument it is. Emitting through the stale value labelled a callback
        # found only by trie fallback as exact, so `dead-code --min-resolution
        # exact` kept a target it should have dropped (#1543 review). Scoped:
        # the enclosing call's label is restored on the way out, so the edge
        # it emits afterwards reads its own verdict back (issue #1526).
        # And, like a primary call, a callback that fans out to same-named
        # candidates is an `overload`: one reference, several targets, none
        # chosen (#1543 review). The resolver's single-target verdict would
        # otherwise let an exact floor keep every one of them.
        prev_resolution = self._resolution
        targets = (
            [res_qn]
            if self._resolver.last_bound_member == res_qn
            else registry.variants(res_qn)
        )
        self._resolution = (
            cs.EdgeResolution.OVERLOAD
            if len(targets) > 1
            else self._resolver.last_verdict
        )
        try:
            for variant in targets:
                # A variant can be another kind than the resolved callback:
                # a Python class beside a same-named def. Written under the
                # callback's label it named no node, so the database dropped
                # it (issue #2621). A class is passed on through its __init__,
                # as `_emit_callback_edge` passes a lone class.
                match registry.get(variant):
                    case NodeType.FUNCTION | NodeType.METHOD as kind:
                        target_type, target_qn = cs.NodeLabel(kind.value), variant
                    case None:
                        target_type, target_qn = res_type, variant
                    case NodeType.CLASS if (
                        init_qn := f"{variant}{cs.SEPARATOR_DOT}{cs.PY_METHOD_INIT}"
                    ) in registry:
                        target_type, target_qn = cs.NodeLabel.METHOD, init_qn
                    case _:
                        continue
                ensure_rel(
                    source_spec,
                    rel_type,
                    (target_type, cs.KEY_QUALIFIED_NAME, target_qn),
                )
                if language == cs.SupportedLanguage.CSHARP:
                    self._record_csharp_cross_module_use(module_qn, target_qn)
        finally:
            self._resolution = prev_resolution

    def _record_csharp_cross_module_use(self, module_qn: str, entity_qn: str) -> None:
        # A resolved first-party entity pins the C# namespace import to the
        # module that defines it (issue #1347); external resolutions (stdlib,
        # builtins) never carry the project prefix and are skipped.
        if not entity_qn.startswith(f"{self.project_name}{cs.SEPARATOR_DOT}"):
            return
        target_module = module_qn_for_entity(entity_qn, self.module_qn_to_file_path)
        if target_module is not None and target_module != module_qn:
            self._resolver.import_processor.record_resolved_cross_module_use(
                module_qn, target_module
            )

    @_preserves_verdict
    def _ingest_callable_param_calls(
        self,
        call_node: Node,
        callee_type: str,
        callee_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        resolve_func,
        caller_qn: str | None,
        language: cs.SupportedLanguage,
    ) -> None:
        if not (params := self._resolver.function_registry.callable_params(callee_qn)):
            return
        positional, keyword = self._parse_call_arguments(call_node)
        source_spec = (callee_type, cs.KEY_QUALIFIED_NAME, callee_qn)
        for param_name, index in params.items():
            arg_node = keyword.get(param_name)
            if arg_node is None and index < len(positional):
                arg_node = positional[index]
            if arg_node is not None:
                self._emit_callback_edge(
                    source_spec,
                    arg_node,
                    module_qn,
                    local_var_types,
                    class_context,
                    resolve_func,
                    self._passed_callback_recorder(param_name),
                    caller_qn,
                    cs.RelationshipType.CALLS,
                    language=language,
                )

    def _passed_callback_recorder(self, param_name: str) -> Callable[..., None]:
        # Stands in for ensure_rel: the edge's source is the callee, which runs
        # the callback where it invokes `param_name`, so the edge waits for
        # finalize and that site instead of taking the argument's, a position
        # in this file rather than the callee's (issue #2459). The verdict is
        # the one the callback resolution set for this edge (#1543 review).
        passed = self._flow_bucket.passed

        def record(
            source_spec: tuple[str, str, str],
            rel_type: str,
            target_spec: tuple[str, str, str],
        ) -> None:
            passed.append(
                _PassedCallback(
                    source_spec, param_name, rel_type, target_spec, self._resolution
                )
            )

        return record

    def _record_param_invocations(
        self,
        caller_node: Node,
        caller_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        # Only a function the registry marked as invoking a parameter is ever
        # the source of a callable-parameter edge, so no other body is scanned
        # a second time.
        if not self._resolver.function_registry.callable_params(caller_qn):
            return
        invocations = callable_parameter_invocations(caller_node, language)
        for param_name, nodes in invocations.items():
            self._flow_bucket.invocations[(caller_qn, param_name)] = tuple(
                _ParamInvocation(
                    self._param_invocation_owner(
                        node, caller_node, module_qn, language
                    ),
                    {**node_site_properties(node), cs.KEY_VIA_PARAM: param_name},
                )
                for node in nodes
            )

    def _param_invocation_owner(
        self,
        call_node: Node,
        binding_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> str:
        # Keep parameter binding in the declaring scope. Only move the
        # invocation source to an independently registered named closure.
        # Anonymous callbacks retain the existing enclosing attribution.
        if language not in _JS_TS_LANGUAGES:
            return ""
        current = call_node.parent
        while current is not None and current != binding_node:
            loc = self._recorded_caller(current, module_qn)
            if loc is not None and loc.is_named:
                return loc.qualified_name
            current = current.parent
        return ""

    def _param_invocation_source(
        self,
        binding_source: tuple[str, str, str],
        invocation: _ParamInvocation,
    ) -> tuple[str, str, str] | None:
        if not invocation.owner_qn:
            return binding_source
        kind = self._resolver.function_registry.get(invocation.owner_qn)
        if kind not in (NodeType.FUNCTION, NodeType.METHOD):
            return None
        return (kind, cs.KEY_QUALIFIED_NAME, invocation.owner_qn)

    def _is_c_shadowed_arg(
        self, arg_node: Node, module_qn: str, language: cs.SupportedLanguage | None
    ) -> bool:
        if language != cs.SupportedLanguage.C:
            return False
        ident = (
            arg_node.child_by_field_name(cs.CPP_FIELD_ARGUMENT)
            if arg_node.type == cs.TS_CPP_POINTER_EXPRESSION
            else arg_node
        )
        if ident is None or ident.type != cs.TS_CPP_IDENTIFIER:
            return False
        name = safe_decode_text(ident)
        if not name:
            return False
        if name in cpp_utils.cpp_enclosing_function_value_names(
            ident, exclude_functions=True
        ) or name in local_enumerator_names(ident):
            return True
        own_qn = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        if self._resolver.function_registry.get(own_qn) == NodeType.FUNCTION:
            return False
        return any(
            name in self._c_file_scope(visible).objects
            for visible in (module_qn, *self._c_include_closure(module_qn))
        )

    def _resolve_concrete_flow_arg(
        self,
        arg_node: Node,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        caller_qn: str,
        language: cs.SupportedLanguage,
    ) -> tuple[str, str] | None:
        arg_text = safe_decode_text(arg_node)
        if not arg_text or self._is_c_shadowed_arg(arg_node, module_qn, language):
            return None
        return self._flow_argument_target(
            arg_node,
            arg_text,
            module_qn,
            local_var_types,
            class_context,
            caller_qn,
            language,
        )

    def _captured_js_parameter(
        self,
        arg_node: Node,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> str | None:
        # A parameter passed on from an indexed nested function still carries
        # the declaring callable's slot. Do not guess across nearer lexical
        # bindings or an assignment to that slot anywhere in the subtree.
        if language not in _JS_TS_LANGUAGES or arg_node.type != cs.TS_IDENTIFIER:
            return None
        current = arg_node.parent
        while current is not None:
            if (
                current.type in cs.JS_TS_FUNCTION_NODES
                and name in js_ts_parameter_names(current)
            ):
                return self._captured_js_parameter_owner(
                    arg_node, name, module_qn, language, current
                )
            # The owner's checks see the other nearer bindings.
            if (
                current.type in _JS_TS_LOOP_AND_CATCH_NODES
                and name in self._js_ts_bound_inside(current)
            ):
                return None
            current = current.parent
        return None

    def _captured_js_parameter_owner(
        self,
        arg_node: Node,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        current: Node,
    ) -> str | None:
        js = self._resolver.type_inference.js_type_inference
        declaration = js_ts_utils.enclosing_value_declaration(arg_node, name)
        if (
            declaration is not None
            and current.start_byte <= declaration.start_byte < current.end_byte
        ):
            return None
        if js._js_bound_by_enclosing_callable(arg_node, name, language, current):
            return None
        loc = self._recorded_caller(current, module_qn)
        if loc is None or not loc.is_named:
            return None
        reassigned = self._capture_reassigned_names(current, loc.qualified_name)
        return None if name in reassigned else loc.qualified_name

    def _capture_reassigned_names(self, current: Node, owner_qn: str) -> set[str]:
        reassigned = self._flow_bucket.capture_reassigned.get(owner_qn)
        if reassigned is None:
            reassigned = set()
            stack = [(current, frozenset[str]())]
            while stack:
                node, shadowed = stack.pop()
                if node != current:
                    shadowed |= self._js_ts_bound_inside(node)
                self._js_ts_record_reassigned(node, shadowed, reassigned)
                stack.extend((child, shadowed) for child in node.named_children)
            self._flow_bucket.capture_reassigned[owner_qn] = reassigned
        return reassigned

    def _js_ts_bound_inside(self, node: Node) -> frozenset[str]:
        """The names `node` binds anew for the code inside it."""
        if node.type not in cs.JS_TS_FUNCTION_NODES:
            return self._js_ts_extend_reassigned_shadow(node, frozenset())
        names = set(self._js_ts_param_names(node))
        # A `var` belongs to the whole function, however deep its block is.
        stack = node.named_children
        while stack:
            current = stack.pop()
            if current.type in cs.JS_TS_FUNCTION_NODES:
                continue
            if current.type == cs.TS_VARIABLE_DECLARATION:
                self._js_ts_collect_var_decl_names(current, names, is_program=False)
            elif current.type == cs.TS_JS_FOR_IN_STATEMENT and (
                safe_decode_text(current.child_by_field_name("kind"))
                == cs.TS_JS_VAR_KIND
            ):
                names |= self._js_ts_for_loop_names(current)
            stack.extend(current.named_children)
        return frozenset(names)

    def _record_parameter_flow_arg(
        self,
        site: _CallableFlowSite,
        arg_text: str,
        caller_qn: str,
        caller_params: frozenset[str],
        module_qn: str,
        language: cs.SupportedLanguage,
        scan_ctx: _CallScanContext | None,
    ) -> bool:
        callee_qn, position, keyword_name, arg_node = site
        if language in _JS_TS_LANGUAGES and arg_node.type == cs.TS_IDENTIFIER:
            # The caller's scan may include a nested body's site. Find
            # the actual lexical slot even when its name matches an
            # outer declared parameter; a shadow/write must not flow
            # the old binding into the inner callee.
            if captured := self._captured_js_parameter(
                arg_node, arg_text, module_qn, language
            ):
                self._flow_bucket.args.append(
                    _CallableFlowArg(
                        callee_qn, position, keyword_name, "", captured, arg_text
                    )
                )
                return True
            return arg_text in caller_params
        if arg_node.type == cs.TS_PY_IDENTIFIER and arg_text in caller_params:
            passed, rebound = self._python_parameter_values(scan_ctx, arg_node)
            if passed:
                self._flow_bucket.args.append(
                    _CallableFlowArg(
                        callee_qn, position, keyword_name, "", caller_qn, arg_text
                    )
                )
            self._flow_bucket.args.extend(
                _CallableFlowArg(callee_qn, position, keyword_name, qn, "", "")
                for qn in rebound
            )
            return True
        return False

    def _python_parameter_values(
        self, ctx: _CallScanContext | None, name: Node
    ) -> tuple[bool, list[str]]:
        """Whether the caller's own argument can still be what `name` holds,
        and the functions a branch that replaces it may leave there."""
        if ctx is None or not ctx.is_python:
            return True, []
        if ctx.py_flow is None:
            ctx.py_flow = self._python_flow(ctx.caller_node)
        bindings = ctx.py_flow.name_at(name) or frozenset()
        replaced = [b for b in bindings if b.kind != BindingKind.ENTRY]
        if len(replaced) == len(bindings):
            return not bindings, []
        rebound: dict[str, None] = {}
        for binding in sorted(replaced, key=lambda b: b.site):
            for _, qn, verdict in (
                self._flow_callees(ctx, frozenset({binding}), set()) or ()
            ):
                if verdict == cs.EdgeResolution.EXACT:
                    rebound[qn] = None
        return True, list(rebound)

    @_preserves_verdict
    def _collect_callable_flow(
        self,
        call_node: Node,
        callee_qn: str,
        caller_qn: str,
        caller_params: frozenset[str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        language: cs.SupportedLanguage,
        scan_ctx: _CallScanContext | None = None,
    ) -> None:
        # Record, for each call-site argument that names a callable, whether it is a
        # concrete function or a parameter of the caller (a pass-through). The
        # fixpoint in finalize propagates concretes through pass-through params to
        # the functions that actually invoke them.
        positional, keyword = self._parse_call_arguments(call_node)
        items: list[tuple[int, str, Node]] = [
            (index, "", node) for index, node in enumerate(positional)
        ]
        items.extend((-1, name, node) for name, node in keyword.items())
        callable_labels = (
            cs.NodeLabel.FUNCTION,
            cs.NodeLabel.METHOD,
            cs.NodeLabel.CLASS,
        )
        for position, keyword_name, raw_arg in items:
            # `f(callback as any)` casts the argument; unwrap so a cast callable
            # argument still flows.
            # `outer(handler.bind(this))` forwards the bound handler through
            # a pass-through param; peel .bind like the direct-argument path
            # or the propagated flow edge is lost.
            arg_node = self._peel_bound_callable(raw_arg)
            go_base, arg_text = _flow_arg_name(arg_node, language)
            if not arg_text:
                continue
            if scan_ctx is not None and (
                passed := self._flow_passed_callables(scan_ctx, arg_node, arg_text)
            ):
                self._flow_bucket.args.extend(
                    _CallableFlowArg(callee_qn, position, keyword_name, qn, "", "")
                    for _label, qn in passed
                )
                continue
            if self._record_parameter_flow_arg(
                _CallableFlowSite(callee_qn, position, keyword_name, arg_node),
                arg_text,
                caller_qn,
                caller_params,
                module_qn,
                language,
                scan_ctx,
            ):
                continue
            resolved = self._resolve_concrete_flow_arg(
                arg_node,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language,
            )
            if (
                resolved is not None
                and resolved[0] in callable_labels
                and (not go_base or self._exact_go_function(resolved))
            ):
                self._flow_bucket.args.append(
                    _CallableFlowArg(
                        callee_qn,
                        position,
                        keyword_name,
                        resolved[1],
                        "",
                        "",
                        self._resolver.last_resolution,
                    )
                )

    def select_messages(self, plan: MessagePlan, path: Path) -> None:
        self._dispatch_registry.celery_decorators = plan.celery_decorators.get(
            path, frozenset()
        )
        if plan.flow_enabled:
            plan.select(path)
            self._flow_processor.messages = plan

    def finalize_dispatch(self) -> None:
        self._dispatch_registry.finalize()

    def remember_prior_flows(self, flows: list[PriorResourceFlow]) -> None:
        """The resource flows a module about to be re-parsed owned in the graph."""
        self._flow_processor.remember_prior_flows(flows)

    def finalize_flow(self) -> None:
        # Resolve deferred FLOWS_TO return-taint once every function body has
        # been walked, so a callee processed after its caller still contributes
        # its return edge and resource flow (issue #712), and compose forward
        # parameter-taint the same way (issue #1142).
        self._flow_processor.finalize()

    @_site_scoped
    def finalize_callable_param_flow(self) -> None:
        # Resolve the recorded call-site argument bindings to a fixpoint and emit a
        # CALLS edge from every function that invokes a callable parameter to each
        # concrete function that can reach it (directly or via pass-through params).
        # No walk is running, so an edge with no recorded site carries none rather
        # than the last node a walk left behind (Go's 1:0-7, issue #2459).
        self._site_node = None
        # A closure a function returns is not called by it: the located
        # REFERENCES edge of the `return` keeps it reachable from its maker,
        # and a CALLS edge there listed every decorator's wrapper among its
        # callees (issue #2945). Only an alias call (`f = make(); f()`) calls
        # the returned closure.
        returned_callables = self._merged_returned_callables()
        seeds, edges = self._callable_flow_slots()
        self._emit_factory_closure_calls(returned_callables, seeds)
        bindings = self._propagate_flow_bindings(seeds, edges)
        invocations = self._merged_param_invocations()
        self._emit_callable_param_calls(bindings, invocations)
        self._emit_passed_callbacks(invocations)
        with self._resolver.function_registry.in_language(cs.SupportedLanguage.PYTHON):
            self._emit_callable_field_calls(bindings)

    def _merged_param_invocations(
        self,
    ) -> dict[tuple[str, str], tuple[_ParamInvocation, ...]]:
        merged: dict[tuple[str, str], tuple[_ParamInvocation, ...]] = {}
        for flow in self._callable_flow.values():
            merged.update(flow.invocations)
        return merged

    @staticmethod
    def _param_invocation_sites(
        invocations: dict[tuple[str, str], tuple[_ParamInvocation, ...]],
        func_qn: str,
        param_name: str,
    ) -> tuple[_ParamInvocation, ...]:
        # A receiver whose walk recorded no invocation still invokes the
        # parameter (the registry says so): keep the edge, without a site and
        # so without `via_param`, which names the parameter at a recorded
        # invocation.
        return invocations.get((func_qn, param_name)) or (_ParamInvocation("", {}),)

    def _emit_passed_callbacks(
        self, invocations: dict[tuple[str, str], tuple[_ParamInvocation, ...]]
    ) -> None:
        # After the propagated bindings, so where both reach one site the
        # direct argument's own verdict is the one that stays (#1543 review).
        registry = self._resolver.function_registry
        file_flows = self._callable_flow.values()
        for passed in (p for flow in file_flows for p in flow.passed):
            source_qn = passed.source_spec[2]
            # A record outlives the walk that made it, and either end may have
            # been deleted by a later pass that did not re-walk this file.
            invoked = registry.callable_params(source_qn)
            if (
                not invoked
                or passed.param_name not in invoked
                or passed.target_spec[2] not in registry
            ):
                continue
            self._resolution = passed.resolution
            for invocation in self._param_invocation_sites(
                invocations, source_qn, passed.param_name
            ):
                if source := self._param_invocation_source(
                    passed.source_spec, invocation
                ):
                    self._emit_rel(
                        source, passed.rel_type, passed.target_spec, invocation.site
                    )

    def _merged_returned_callables(self) -> dict[str, set[str]]:
        returned_callables: dict[str, set[str]] = defaultdict(set)
        returned_calls: dict[str, set[str]] = defaultdict(set)
        for flow in self._callable_flow.values():
            for producer_qn, returned in flow.returned_callables.items():
                returned_callables[producer_qn] |= returned
            for producer_qn, called in flow.returned_calls.items():
                returned_calls[producer_qn] |= called
        # `return make()` returns what make returns, through any chain of
        # such returns; each round adds a callable or the loop ends.
        changed = True
        while changed:
            changed = False
            for producer_qn, called in returned_calls.items():
                gained = set().union(
                    *(returned_callables.get(qn, set()) for qn in called)
                )
                if not gained <= returned_callables[producer_qn]:
                    returned_callables[producer_qn] |= gained
                    changed = True
        return returned_callables

    def _callable_arguments(self) -> Iterator[_CallableFlowArg]:
        # Bindings are emitted as actual targets after propagation. A
        # Python name guess or property cannot seed a constructor field,
        # even indirectly through another function's parameter.
        registry = self._resolver.function_registry
        for flow in self._callable_flow.values():
            for arg in flow.args:
                if (
                    arg.source_concrete
                    and (
                        arg.source_resolution != cs.EdgeResolution.EXACT
                        or registry.is_property(arg.source_concrete)
                        or registry.is_setter(arg.source_concrete)
                    )
                    and self._resolver._module_language(arg.callee_qn)
                    == cs.SupportedLanguage.PYTHON
                ):
                    continue
                yield arg

    def _callable_flow_slots(
        self,
    ) -> tuple[
        defaultdict[tuple[str, str], set[str]],
        defaultdict[tuple[str, str], set[tuple[str, str]]],
    ]:
        # Each recorded argument keyed to its callee parameter slot: a concrete
        # function seeds the slot, a pass-through param links it to the caller's.
        seeds: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
        edges: defaultdict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
        for arg in self._callable_arguments():
            if arg.keyword:
                param_name = arg.keyword
            else:
                callee_params = self._flow_param_names.get(arg.callee_qn)
                if callee_params is None or not (
                    0 <= arg.position < len(callee_params)
                ):
                    continue
                param_name = callee_params[arg.position]
            slot = (arg.callee_qn, param_name)
            if arg.source_concrete:
                seeds[slot].add(arg.source_concrete)
            else:
                edges[slot].add((arg.source_caller, arg.source_param))
        return seeds, edges

    def _emit_factory_closure_calls(
        self,
        returned_callables: dict[str, set[str]],
        seeds: defaultdict[tuple[str, str], set[str]],
    ) -> None:
        file_flows = self._callable_flow.values()
        for fc in (fc for flow in file_flows for fc in flow.factory_calls):
            closures = returned_callables.get(fc.factory_qn, set())
            for _ in range(fc.depth - 1):
                closures = set().union(
                    *(returned_callables.get(qn, set()) for qn in closures)
                )
            for closure_qn in sorted(closures):
                self._emit_factory_closure_call(fc, closure_qn, seeds)

    def _emit_factory_closure_call(
        self,
        fc: _FactoryCall,
        closure_qn: str,
        seeds: defaultdict[tuple[str, str], set[str]],
    ) -> None:
        registry = self._resolver.function_registry
        # The returned closure runs when the alias is called, so it is
        # reachable from the enclosing scope.
        closure_type = registry.get(closure_qn)
        if closure_type is None:
            return
        scope_type = registry.get(fc.scope_qn) or cs.NodeLabel.MODULE
        self._emit_rel(
            (scope_type, cs.KEY_QUALIFIED_NAME, fc.scope_qn),
            cs.RelationshipType.CALLS,
            (closure_type, cs.KEY_QUALIFIED_NAME, closure_qn),
        )
        # Each argument the closure receives seeds its callable parameter,
        # so the callback is reached wherever the closure invokes it.
        closure_params = self._flow_param_names.get(closure_qn)
        for index, callback_qn in enumerate(fc.positional):
            if (
                callback_qn
                and closure_params is not None
                and index < len(closure_params)
            ):
                seeds[(closure_qn, closure_params[index])].add(callback_qn)
        for keyword_name, callback_qn in fc.keyword:
            seeds[(closure_qn, keyword_name)].add(callback_qn)

    @staticmethod
    def _propagate_flow_bindings(
        seeds: defaultdict[tuple[str, str], set[str]],
        edges: defaultdict[tuple[str, str], set[tuple[str, str]]],
    ) -> dict[tuple[str, str], set[str]]:
        bindings: dict[tuple[str, str], set[str]] = {
            k: set(v) for k, v in seeds.items()
        }
        for slot in edges:
            bindings.setdefault(slot, set())
        changed = True
        while changed:
            changed = False
            for slot, sources in edges.items():
                for source in sources:
                    if (reachable := bindings.get(source)) and not reachable.issubset(
                        bindings[slot]
                    ):
                        bindings[slot] |= reachable
                        changed = True
        return bindings

    def _emit_callable_param_calls(
        self,
        bindings: dict[tuple[str, str], set[str]],
        invocations: dict[tuple[str, str], tuple[_ParamInvocation, ...]],
    ) -> None:
        registry = self._resolver.function_registry
        for func_qn, invoked in (
            (qn, registry.callable_params(qn)) for qn in self._flow_param_names
        ):
            if not invoked or (func_type := registry.get(func_qn)) is None:
                continue
            source_spec = (func_type, cs.KEY_QUALIFIED_NAME, func_qn)
            # After every file's walk: the invoking function's language is
            # the one whose variants a bound callable fans out over (#3954).
            with registry.in_language_of(func_qn):
                for param_name in invoked:
                    for invocation in self._param_invocation_sites(
                        invocations, func_qn, param_name
                    ):
                        if source := self._param_invocation_source(
                            source_spec, invocation
                        ):
                            self._emit_bound_target_calls(
                                source,
                                bindings.get((func_qn, param_name), ()),
                                (invocation.site,),
                            )

    def _emit_bound_target_calls(
        self,
        source_spec: tuple[str, str, str],
        target_qns: set[str] | tuple[()],
        sites: tuple[PropertyDict, ...],
    ) -> None:
        registry = self._resolver.function_registry
        for target_qn in target_qns:
            target_type = registry.get(target_qn)
            if target_type is None:
                continue
            for variant in registry.variants(target_qn):
                for site in sites:
                    self._emit_rel(
                        source_spec,
                        cs.RelationshipType.CALLS,
                        (target_type, cs.KEY_QUALIFIED_NAME, variant),
                        site,
                    )

    def _record_field_call(
        self,
        ctx: _CallScanContext,
        call_node: Node,
        call_name: str,
        views: Sequence[dict[str, str] | None],
        incomplete: bool = False,
    ) -> None:
        recv, sep, field = call_name.rpartition(cs.SEPARATOR_DOT)
        if not sep:
            return
        if self._call_file is not None:
            self._field_call_names.setdefault(self._call_file, set()).add(field)
        if field not in self._constructor_fields:
            return
        owner = None
        if self._resolver.python_bound_receivers.get(ctx.caller_qn) == recv:
            owner = self._python_self_dispatch_class(ctx, call_node, call_name)
        receivers = tuple((view or {}).get(recv) or owner for view in views)
        self._flow_bucket.field_calls.append(
            _FieldInvocation(
                ctx.caller_spec,
                field,
                receivers,
                incomplete,
                call_site_properties(call_node),
            )
        )

    def _field_sites(
        self, bindings: dict[tuple[str, str], set[str]]
    ) -> Iterator[tuple[str, int | str, str]]:
        registry = self._resolver.function_registry
        for arg in self._callable_arguments():
            if registry.get(arg.callee_qn) != cs.NodeLabel.CLASS:
                continue
            targets = (
                (arg.source_concrete,)
                if arg.source_concrete
                else bindings.get((arg.source_caller, arg.source_param), ())
            )
            for target in targets:
                if not registry.is_property(target) and not registry.is_setter(target):
                    yield arg.callee_qn, arg.keyword or arg.position, target

    def _emit_callable_field_calls(
        self, bindings: dict[tuple[str, str], set[str]]
    ) -> None:
        # An argument may come through several wrappers. Reuse the same
        # concrete targets as parameter calls, after propagation and with
        # the invocation's own site, independent of file order.
        self._resolver.rebuild_field_bindings(self._field_sites(bindings))
        for flow in self._callable_flow.values():
            for call in flow.field_calls:
                self._emit_field_call(call)

    def _emit_field_call(self, call: _FieldInvocation) -> None:
        exact: set[str] = set()
        guesses: set[str] = set()
        incomplete = call.incomplete
        for receiver in call.receivers:
            targets, fallback = self._resolver.callable_field_targets_with_provenance(
                call.field, receiver
            )
            (guesses if fallback else exact).update(targets)
            incomplete |= fallback or not targets
        ambiguous = call.incomplete or (
            len(call.receivers) > 1 and (incomplete or len(exact | guesses) > 1)
        )
        self._resolution = (
            cs.EdgeResolution.OVERLOAD if ambiguous else cs.EdgeResolution.EXACT
        )
        self._emit_bound_target_calls(call.caller, exact, (call.site,))
        self._resolution = cs.HeuristicKind.DISPATCH
        self._emit_bound_target_calls(call.caller, guesses - exact, (call.site,))

    @_preserves_verdict
    def _cpp_passed_parameters(
        self,
        call_node: Node,
        caller_qn: str | None,
        language: cs.SupportedLanguage | None,
    ) -> Sequence[str]:
        # When a namespace-qualified callee stays external, a parameter
        # such as size in ::crc32c::Extend(..., size) still names the
        # caller's parameter, never an unrelated size() callback.
        if language != cs.SupportedLanguage.CPP or not caller_qn:
            return ()
        func = call_node.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None or func.type != cs.CppNodeType.QUALIFIED_IDENTIFIER:
            return ()
        return self._flow_param_names.get(caller_qn, ())

    @_preserves_verdict
    def _ingest_argument_function_references(
        self,
        call_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        resolve_func,
        ensure_rel,
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
        caller_node: Node | None = None,
    ) -> None:
        # A function/method passed as an argument is a first-class value the
        # callee may invoke (external framework) or store for later dynamic
        # dispatch (first-party plumbing); either way the passing scope holds a
        # live reference, so emit an edge to keep the callback reachable.
        # Invocation edges belong at the sites where an invoked parameter
        # runs the callback, even for an argument to a builtin (#2689).
        parameters = self._cpp_passed_parameters(call_node, caller_qn, language)
        positional, keyword = self._parse_call_arguments(call_node)
        for arg_node in (*positional, *keyword.values()):
            if parameters and safe_decode_text(arg_node) in parameters:
                continue
            for value_node in self._expand_py_first_class_values(arg_node, language):
                # Dart's value pass owns named tear-offs even in arguments.
                # Keep inline functions on the callback path.
                if (
                    language == cs.SupportedLanguage.DART
                    and value_node.type == cs.TS_DART_IDENTIFIER
                ):
                    continue
                # `obj.method` / `obj.prop` through a rebound local, once per
                # class that reaches it (caller_node is set for Python only).
                for var_types in self._python_read_views(
                    caller_node, value_node, local_var_types, module_qn
                ) or (local_var_types,):
                    self._emit_callback_edge(
                        caller_spec,
                        value_node,
                        module_qn,
                        var_types,
                        class_context,
                        resolve_func,
                        ensure_rel,
                        caller_qn,
                        cs.RelationshipType.REFERENCES,
                        language=language,
                    )

    def _build_local_alias_map(
        self, caller_node: Node, lang_config: LanguageSpec, module_qn: str
    ) -> dict[str, str]:
        identifier = cs.TS_PY_IDENTIFIER
        attribute = cs.TS_PY_ATTRIBUTE
        assignment = cs.TS_PY_ASSIGNMENT
        left_field = cs.TS_FIELD_LEFT
        right_field = cs.TS_FIELD_RIGHT
        function_types = lang_config.function_node_types
        class_types = lang_config.class_node_types
        aliases: dict[str, str] = {}
        stack = list(caller_node.children)
        while stack:
            node = stack.pop()
            node_type = node.type
            if node_type in function_types or node_type in class_types:
                continue
            if node_type == assignment:
                left = node.child_by_field_name(left_field)
                right = node.child_by_field_name(right_field)
                if (
                    left is not None
                    and left.type == identifier
                    and (left_text := left.text) is not None
                    and right is not None
                    and (
                        target := self._alias_reference_text(
                            right, identifier, attribute, module_qn
                        )
                    )
                    is not None
                ):
                    aliases.setdefault(left_text.decode(cs.ENCODING_UTF8), target)
            stack.extend(node.children)
        return aliases

    def _alias_reference_text(
        self, right: Node, identifier: str, attribute: str, module_qn: str
    ) -> str | None:
        # An alias rhs is a plain name/attribute, a conditional that picks one
        # (resolve_builtin_call if is_js_ts else None), or getattr(recv, name)
        # dynamic dispatch. Take the name/attribute branch (consequence or
        # alternative, never the condition) or build recv.<name> for getattr.
        # A TS cast (`y as T`) is transparent; unwrap so `x = y as T` still aliases.
        right = self._unwrap_ts_cast(right)
        if right.type in (identifier, attribute):
            return right.text.decode(cs.ENCODING_UTF8) if right.text else None
        if right.type == cs.TS_PY_CONDITIONAL_EXPRESSION and right.named_children:
            for branch in (right.named_children[0], right.named_children[-1]):
                if branch.type in (identifier, attribute) and branch.text:
                    return branch.text.decode(cs.ENCODING_UTF8)
        if right.type == cs.TS_PY_CALL:
            return self._getattr_reference_text(right, identifier, attribute, module_qn)
        return None

    def _getattr_reference_text(
        self, call: Node, identifier: str, attribute: str, module_qn: str
    ) -> str | None:
        func = call.child_by_field_name(cs.TS_FIELD_FUNCTION)
        args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
        if (
            func is None
            or safe_decode_text(func) != cs.PY_BUILTIN_GETATTR
            or args is None
            or len(args.named_children) < 2
        ):
            return None
        receiver, name_node = args.named_children[0], args.named_children[1]
        if receiver.type not in (identifier, attribute):
            return None
        if (name := self._resolve_str_const(name_node, module_qn)) is None:
            return None
        return f"{safe_decode_text(receiver)}{cs.SEPARATOR_DOT}{name}"

    def _resolve_str_const(self, node: Node, module_qn: str) -> str | None:
        # Resolve a getattr name argument to its string value: a string literal
        # directly, or a module-level constant (cs.METHOD_X / METHOD_X) read from
        # the defining module's AST.
        if node.type == cs.TS_PY_STRING:
            content = next(
                (c for c in node.children if c.type == cs.TS_PY_STRING_CONTENT), None
            )
            return safe_decode_text(content) if content is not None else None
        if node.type not in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
            return None
        name_text = safe_decode_text(node)
        if not name_text:
            return None
        import_map = self._resolver.import_processor.import_mapping.get(module_qn, {})
        prefix, _, const_name = name_text.rpartition(cs.SEPARATOR_DOT)
        if not prefix:
            mapped = import_map.get(const_name)
            const_module_qn = (
                mapped.rsplit(cs.SEPARATOR_DOT, 1)[0] if mapped else module_qn
            )
        elif (mapped_module := import_map.get(prefix)) is not None:
            const_module_qn = mapped_module
        else:
            const_module_qn = prefix
        return self._module_string_constant(const_module_qn, const_name)

    def _module_string_constant(self, module_qn: str, const_name: str) -> str | None:
        type_inference = self._resolver.type_inference
        file_path = type_inference.module_qn_to_file_path.get(module_qn)
        if file_path is None or not (entry := type_inference.ast_cache.load(file_path)):
            return None
        root_node, _ = entry
        for child in root_node.children:
            if child.type != cs.TS_PY_EXPRESSION_STATEMENT or not child.children:
                continue
            assignment = child.children[0]
            if assignment.type != cs.TS_PY_ASSIGNMENT:
                continue
            left = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
            right = assignment.child_by_field_name(cs.TS_FIELD_RIGHT)
            if (
                left is not None
                and left.type == cs.TS_PY_IDENTIFIER
                and safe_decode_text(left) == const_name
                and right is not None
                and right.type == cs.TS_PY_STRING
            ):
                return self._resolve_str_const(right, module_qn)
        return None

    @_site_scoped
    def _ingest_property_accesses(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        lang_config: LanguageSpec,
        prop_names: set[str],
    ) -> None:
        # Python invokes a descriptor at an attribute site, which is
        # absent from the grammar's call captures.
        attr_type = cs.TS_PY_ATTRIBUTE
        function_types = lang_config.function_node_types
        class_types = lang_config.class_node_types

        stack = list(caller_node.children)
        while stack:
            node = self._site_node = stack.pop()
            node_type = node.type
            if node_type in function_types or node_type in class_types:
                continue
            if node_type == attr_type and (text := node.text) is not None:
                attr_text = text.decode(cs.ENCODING_UTF8)
                if attr_text.rsplit(cs.SEPARATOR_DOT, 1)[-1] in prop_names:
                    for var_types in self._python_read_views(
                        caller_node, node, local_var_types, module_qn
                    ) or (local_var_types,):
                        self._emit_property_access(
                            caller_node,
                            node,
                            attr_text,
                            caller_spec,
                            caller_qn,
                            module_qn,
                            var_types,
                            class_context,
                        )
            stack.extend(node.children)

    def _emit_property_access(
        self,
        caller_node: Node,
        node: Node,
        attr_text: str,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
    ) -> None:
        registry = self._resolver.function_registry
        parent = node.parent
        is_call_target = (
            parent is not None
            and parent.type == cs.TS_PY_CALL
            # `==` not `is`: py-tree-sitter builds a fresh
            # wrapper per lookup, so the node returned here is
            # never the same object as the one taken from
            # .children, and identity would leave this guard
            # permanently False.
            and parent.child_by_field_name(cs.TS_FIELD_FUNCTION) == node
        )
        if is_call_target:
            return

        callee_info = self._resolve_python_property(
            caller_node,
            node,
            attr_text,
            caller_qn,
            module_qn,
            local_var_types,
            class_context,
        )
        if callee_info is None:
            return
        callee_qn = callee_info[1]
        self._resolution = self._resolver.last_verdict
        for role in self._python_property_roles(node):
            target_qn = registry.python_property_target(callee_qn, role)
            if target_qn is not None and target_qn != caller_qn:
                self._emit_rel(
                    caller_spec,
                    cs.RelationshipType.CALLS,
                    (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target_qn),
                )

    def _resolve_python_property(
        self,
        caller_node: Node,
        node: Node,
        attr_text: str,
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
    ) -> tuple[str, str] | None:
        obj = unparenthesized(node.child_by_field_name(cs.FIELD_OBJECT))
        if obj is None or not (receiver := safe_decode_text(obj)):
            return None
        resolver = self._resolver
        if obj.type == cs.TS_PY_CALL:
            # A construction or factory result is not a local. Retain its
            # return-type lookup, but never a unique method-name guess.
            target = resolver.resolve_function_call(
                attr_text,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                cs.SupportedLanguage.PYTHON,
                call_point=node.start_byte,
            )
            is_exact = resolver.last_resolution == cs.EdgeResolution.EXACT
            return target if is_exact else None
        if (
            class_context
            and receiver
            in PythonTypeInferenceEngine._receiver_parameter_names(caller_node)
            and not self._python_lambda_rebinds(node, caller_node, receiver)
        ):
            owner: str | None = class_context
            through_class = self._python_receiver_is_class(
                caller_node, (local_var_types or {}).get(receiver), module_qn
            )
        elif resolver._receiver_typed_by_name(attr_text, caller_qn):
            return None
        else:
            owner, through_class = self._python_property_receiver(
                caller_node, caller_qn, obj, receiver, module_qn, local_var_types
            )
        if owner is None:
            return None
        property_name = attr_text.rpartition(cs.SEPARATOR_DOT)[-1]
        target = resolver._method_by_mro(owner, property_name)
        if target is None or not self._python_property_runs(target[1], through_class):
            return None
        resolver.last_verdict = cs.EdgeResolution.EXACT
        return target

    def _python_receiver_is_class(
        self, caller_node: Node, receiver_type: str | None, module_qn: str
    ) -> bool:
        """Whether a method's own first parameter is its class, not an
        instance. `cls: type[A]` names the class too."""
        return PythonTypeInferenceEngine.receiver_is_the_class(caller_node) or (
            receiver_type is not None
            and self._resolver.is_class_object_type(receiver_type, module_qn)
        )

    def _python_property_receiver(
        self,
        caller_node: Node,
        caller_qn: str,
        obj: Node,
        receiver: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> tuple[str | None, bool]:
        """(the class of `obj`, whether `obj` is that class itself)."""
        engine = self._resolver.type_inference.python_type_inference
        # `(Client() if flag else Client()).headers` has no name to look up.
        type_name = (local_var_types or {}).get(
            receiver
        ) or engine._get_inline_expression_type(receiver, module_qn, local_var_types)
        owner = self._python_property_owner(type_name or receiver, module_qn, caller_qn)
        return owner, type_name is None or (
            obj.type == cs.TS_PY_IDENTIFIER
            and self._python_class_parameter(caller_node, receiver, module_qn)
        )

    def _python_property_runs(self, qn: str, through_class: bool) -> bool:
        if not self._resolver.function_registry.is_property(qn):
            return False
        if not through_class:
            return True
        # Client.headers returns an ordinary property object. A
        # classproperty, in contrast, invokes its getter on the class.
        engine = self._resolver.type_inference.python_type_inference
        method = engine._find_method_ast_node(qn)
        return bool(method) and engine._has_decorator(
            method, cs.PY_CLASS_PROPERTY_DECORATORS
        )

    def _python_class_parameter(
        self, caller_node: Node, receiver: str, module_qn: str
    ) -> bool:
        # A type[T] parameter can have the same member lookup type as a T.
        resolver = self._resolver
        engine = resolver.type_inference.python_type_inference
        annotation = engine.annotated_parameter_types(caller_node).get(receiver)
        if not annotation:
            return False
        wrapper, _, args = annotation.partition("[")
        alias = resolver.import_processor.import_mapping.get(module_qn, {}).get(
            wrapper, wrapper
        )
        return (
            bool(args)
            and alias.rpartition(cs.SEPARATOR_DOT)[-1] in cs.PY_CLASS_OBJECT_TYPES
        )

    def _python_property_owner(
        self, type_name: str, module_qn: str, caller_qn: str
    ) -> str | None:
        resolver = self._resolver
        registry = resolver.function_registry
        type_name = resolver._strip_optional(type_name)
        if cs.SEPARATOR_DOT in type_name:
            # An annotation can name the class through a module that imports it.
            followed = resolver._follow_reexports(type_name)
            if registry.get(followed) == cs.NodeLabel.CLASS:
                return followed
            return py_utils.resolve_dotted_class(
                type_name, module_qn, resolver.import_processor, registry
            )
        local = resolver._resolve_enclosing_scope(type_name, caller_qn, module_qn)
        if local and local[0] == cs.NodeLabel.CLASS:
            return local[1]
        imports = resolver.import_processor.import_mapping.get(module_qn, {})
        owner = resolver._follow_reexports(
            imports.get(type_name) or f"{module_qn}{cs.SEPARATOR_DOT}{type_name}"
        )
        return owner if registry.get(owner) == cs.NodeLabel.CLASS else None

    @staticmethod
    def _python_lambda_rebinds(node: Node, caller_node: Node, name: str) -> bool:
        # `lambda self: self.name` inside a method reads its own parameter,
        # not the method's receiver. Only the body is in the lambda's scope:
        # a default (`lambda self=self.name: ...`) is evaluated outside it.
        inner = node
        current = node.parent
        while current is not None and current != caller_node:
            if (
                current.type == cs.TS_PY_LAMBDA
                and current.child_by_field_name(cs.FIELD_BODY) == inner
                and name in PythonTypeInferenceEngine._parameter_names(current)
            ):
                return True
            inner = current
            current = current.parent
        return False

    @staticmethod
    def _python_property_roles(node: Node) -> tuple[str, ...]:
        # Ascend only target wrappers. In x.p[i] = v or del x.p.y the
        # receiver x.p is a read; x.p += v reads and then writes (#2476).
        current = node
        while (parent := current.parent) is not None:
            if (roles := _python_target_roles(parent, current)) is not None:
                return roles
            if parent.type not in _PY_PROPERTY_TARGETS:
                break
            current = parent
        return _PY_READS

    @_site_scoped
    def _ingest_dart_accesses(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        lang_config: LanguageSpec,
        prop_names: set[str],
    ) -> None:
        # Each access has its own source span, including both sides
        # of `x.value = x.value + 1`. A compound assignment has one
        # span but two targets. Nested closures share their caller.
        class_types = lang_config.class_node_types

        # The grammar splits a definition into a signature node and a SIBLING
        # function_body: the signature holds no reads, so walk the body.
        body = dart_utils.dart_body_node(caller_node)
        walk_root = body if body is not None else caller_node
        # The bodiless caller is the MODULE pass: FIELD INITIALIZERS read
        # getters outside any method body (`late final body =
        # _createFont(contentFont, ..)`), so each class subtree is walked by
        # a per-class sub-pass carrying the OWNING class as resolution
        # context. Method callers keep skipping nested classes instead.
        is_module_scope = body is None
        shadow_cell: list[dict[str, list[tuple[int, int]]]] = []

        def shadow_spans() -> dict[str, list[tuple[int, int]]]:
            # Built lazily on the first bare read; most callers have none.
            if not shadow_cell:
                shadow_cell.append(self._dart_shadow_spans(caller_node, walk_root))
            return shadow_cell[0]

        stack = list(walk_root.children)
        while stack:
            node = self._site_node = stack.pop()
            if node.type in class_types:
                # Class subtrees (field initializers) are scanned once at
                # FILE level by _ingest_dart_class_initializer_reads.
                continue
            if is_module_scope and _dart_is_owned_function_body(node):
                continue
            if access := self._dart_access(node, prop_names, shadow_spans):
                self._emit_dart_access(
                    access,
                    caller_spec,
                    caller_qn,
                    module_qn,
                    local_var_types,
                    class_context,
                    node.start_byte,
                )
            stack.extend(node.children)

    @_site_scoped
    def _ingest_dart_class_initializer_reads(
        self,
        class_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        lang_config: LanguageSpec,
        prop_names: set[str],
        parent_qn: str | None = None,
    ) -> None:
        # Field initializers run in the class's OWN scope: bare reads resolve
        # against the owning class (two classes may share a getter name), and
        # each class gets its own dedup set. A closure inside an initializer
        # belongs to no method pass, so its body is walked here; only
        # method/constructor bodies (owned by a class-body signature) have
        # their own pass. Dart forbids nested class declarations, but the
        # defensive recursion still threads the enclosing context through.
        class_types = lang_config.class_node_types
        name_node = next(
            (
                child
                for child in class_node.named_children
                if child.type == cs.TS_DART_IDENTIFIER
            ),
            None,
        )
        class_name = safe_decode_text(name_node) if name_node is not None else None
        owner_qn = parent_qn if parent_qn is not None else module_qn
        class_ctx = f"{owner_qn}{cs.SEPARATOR_DOT}{class_name}" if class_name else None
        self._ingest_dart_tearoffs(
            class_node, caller_spec, module_qn, local_var_types, class_ctx
        )
        if not prop_names:
            return
        shadow_cell: list[dict[str, list[tuple[int, int]]]] = []

        def shadow_spans() -> dict[str, list[tuple[int, int]]]:
            # Initializer closures declare parameters; their spans confine
            # any shadowing to the closure itself. Member signatures and
            # owned bodies stay out: a method parameter scopes its own body,
            # which this walk never reads.
            if not shadow_cell:
                shadow_cell.append(
                    self._dart_shadow_spans(
                        class_node, class_node, skip_owned_members=True
                    )
                )
            return shadow_cell[0]

        stack = list(class_node.children)
        while stack:
            node = self._site_node = stack.pop()
            if node.type in class_types:
                self._ingest_dart_class_initializer_reads(
                    node,
                    caller_spec,
                    caller_qn,
                    module_qn,
                    local_var_types,
                    lang_config,
                    prop_names,
                    parent_qn=class_ctx,
                )
                continue
            if _dart_is_owned_function_body(node):
                continue
            if access := self._dart_access(node, prop_names, shadow_spans):
                self._emit_dart_access(
                    access,
                    caller_spec,
                    caller_qn,
                    module_qn,
                    local_var_types,
                    class_ctx,
                    node.start_byte,
                )
            stack.extend(node.children)

    def _dart_open_tearoffs(
        self, caller_node: Node, caller_spec: tuple[str, str, str]
    ) -> Iterator[tuple[Node, str]]:
        """The value names no field and no local of the caller hides."""
        body = dart_utils.dart_body_node(caller_node)
        shadows: dict[str, list[tuple[int, int]]] | None = None
        fields: frozenset[str] | None = None
        for site, name in dart_utils.dart_tearoff_values(caller_node, body):
            if fields is None:
                fields = dart_utils.dart_own_field_names(caller_node)
            if name in fields:
                continue
            if site.type == cs.TS_DART_IDENTIFIER:
                if shadows is None:
                    shadows = self._dart_tearoff_shadows(caller_node, body, caller_spec)
                if any(lo <= site.start_byte < hi for lo, hi in shadows.get(name, ())):
                    continue
            yield site, name

    def _dart_access(
        self,
        node: Node,
        prop_names: set[str],
        shadow_spans: Callable[[], dict[str, list[tuple[int, int]]]],
    ) -> dart_utils.DartAccess | None:
        if node.type == cs.TS_DART_IDENTIFIER:
            if not _dart_is_bare_read(node):
                return None
            name = self._dart_unshadowed_name(node, prop_names, shadow_spans)
            return dart_utils.DartAccess(name) if name else None
        if node.type == cs.TS_DART_ASSIGNABLE_EXPRESSION:
            hidden = node.named_child_count == 1 and not self._dart_unshadowed_name(
                node, prop_names, shadow_spans
            )
            access = None if hidden else dart_utils.dart_write(node)
        elif node.type == cs.TS_DART_CASCADE_SECTION:
            access = dart_utils.dart_cascade_access(node)
        elif node.type == cs.TS_DART_SELECTOR:
            access = self._dart_selector_read(node, shadow_spans)
        else:
            return None
        if access and access.name.rsplit(cs.SEPARATOR_DOT, 1)[-1] in prop_names:
            return access
        return None

    def _dart_selector_read(
        self,
        node: Node,
        shadow_spans: Callable[[], dict[str, list[tuple[int, int]]]],
    ) -> dart_utils.DartAccess | None:
        if self._dart_is_shadowed_construction(node, shadow_spans):
            return None
        name = dart_utils.dart_member_read_name(node)
        return dart_utils.DartAccess(name) if name else None

    def _dart_is_shadowed_construction(
        self,
        node: Node,
        shadow_spans: Callable[[], dict[str, list[tuple[int, int]]]],
    ) -> bool:
        # `X<int>(1).m` is token-for-token identical to the chained
        # comparison `a < b > (1).m`, so reading the receiver as a
        # construction is a guess (issue #2015). When a local or parameter
        # of that name is in scope the operand is that variable, not a type,
        # so the site is a comparison and must not bind its member: without
        # this, a local named after a class emits a wrong REFERENCES edge.
        base = dart_utils.dart_ambiguous_construction_base(node)
        if base is None:
            return False
        # An import-prefixed base is dotted (`p.Box`, issue #2033) while the
        # shadow spans are keyed by the bare binder, so check the LEADING
        # segment: a local named `p` shadows the prefix and makes
        # `p.Box < b > (1).x` a comparison, exactly as a local `Box` does for
        # the unprefixed form.
        binder = base.split(cs.SEPARATOR_DOT, 1)[0]
        pos = node.start_byte
        return any(lo <= pos < hi for lo, hi in shadow_spans().get(binder, ()))

    def _dart_unshadowed_name(
        self,
        node: Node,
        prop_names: set[str],
        shadow_spans: Callable[[], dict[str, list[tuple[int, int]]]],
    ) -> str | None:
        name = safe_decode_text(node)
        if not name or name not in prop_names:
            return None
        pos = node.start_byte
        if any(lo <= pos < hi for lo, hi in shadow_spans().get(name, ())):
            return None
        return name

    def _emit_dart_access(
        self,
        access: dart_utils.DartAccess,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        call_point: int,
    ) -> None:
        read_name = access.name
        registry = self._resolver.function_registry
        res_qn: str | None = None
        # A bare access inside a class binds the owning member first:
        # the trie fallback is name-global and would pick a same-named getter
        # from whichever class sorts first (a module-caller's caller_qn
        # carries no class to guide it).
        own = class_context is not None and cs.SEPARATOR_DOT not in read_name
        if own:
            candidate = f"{class_context}{cs.SEPARATOR_DOT}{read_name}"
            if registry.get(candidate) is not None:
                res_qn = candidate
        if res_qn is None:
            resolved = self._resolver.resolve_function_call(
                read_name,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language=cs.SupportedLanguage.DART,
                call_point=call_point,
                require_bound_receiver=access.writes,
                receiver=cs.CallReceiver.SELF if own else cs.CallReceiver.OTHER,
            )
            if not resolved:
                return
            res_qn = resolved[1]
        # A getter/setter pair shares a natural name and one @line
        # suffix. Its declaration order cannot decide which accessor ran,
        # and a class can override one of the two and inherit the other.
        targets: dict[str, None] = {}
        if access.reads:
            targets |= self._resolver.dart_accessors(res_qn, registry.is_property)
        if access.writes:
            targets |= self._resolver.dart_accessors(res_qn, registry.is_setter)
        for target in targets:
            if target != caller_qn:
                self._emit_rel(
                    caller_spec,
                    cs.RelationshipType.REFERENCES,
                    (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, target),
                )

    def _dart_shadow_spans(
        self,
        caller_node: Node,
        walk_root: Node,
        skip_owned_members: bool = False,
    ) -> dict[str, list[tuple[int, int]]]:
        # {declared name: [byte span of each declaring SCOPE]} for parameters
        # and locals. A declaration shadows a same-name getter only for bare
        # reads INSIDE its declaring scope: a closure's parameter must not
        # suppress the enclosing method's read (cf. _csharp_shadow_spans).
        # Method parameters live in the SIGNATURE, outside the walked body,
        # so their scope walk falls through to the whole body.
        spans: dict[str, list[tuple[int, int]]] = {}
        stack = list(caller_node.children)
        if walk_root is not caller_node:
            stack.extend(walk_root.children)
        while stack:
            node = stack.pop()
            # For the class-initializer pass, member signatures and owned
            # bodies are invisible to the READ walk, so their parameters and
            # locals must not join the shadow map either: a method parameter
            # scopes its own body, never a sibling field initializer.
            if skip_owned_members and (
                node.type in cs.DART_TYPE_DECLARATION_NODE_TYPES
                or node.type in cs.DART_SIGNATURE_TYPES
                or _dart_is_owned_function_body(node)
            ):
                continue
            for name in _dart_declared_names(node):
                spans.setdefault(name, []).append(_dart_scope_span(node, walk_root))
            stack.extend(node.children)
        return spans

    def _csharp_read_identifier(self, receiver: Node | None) -> str | None:
        # The identifier actually being READ in receiver position: unwrap
        # parens, a cast's VALUE (`((IDictionary<...>)WrappedDictionary)`),
        # and a null-forgiving postfix (`s!`) down to a bare identifier.
        while receiver is not None:
            if receiver.type == cs.TS_PARENTHESIZED_EXPRESSION:
                receiver = (
                    receiver.named_children[0] if receiver.named_children else None
                )
                continue
            if receiver.type == cs.TS_CSHARP_CAST_EXPRESSION:
                receiver = receiver.child_by_field_name(cs.FIELD_VALUE)
                continue
            if receiver.type == cs.TS_CSHARP_POSTFIX_UNARY_EXPRESSION:
                receiver = (
                    receiver.named_children[0] if receiver.named_children else None
                )
                continue
            break
        if receiver is not None and receiver.type == cs.TS_CSHARP_IDENTIFIER:
            return safe_decode_text(receiver)
        return None

    def _csharp_shadow_spans(
        self,
        caller_node: Node,
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> dict[str, list[tuple[int, int]]]:
        # {declared name: [byte span of each declaring SCOPE]} for every
        # declaration in the scopes the READ WALK descends into (locals
        # incl. untyped `var x = 3`, parameters, and a simple lambda's
        # bare implicit_parameter). A declaration shadows a same-name
        # property only for reads INSIDE its declaring scope: a lambda
        # param or a sibling block's local must not suppress an outer
        # read, while an in-lambda shadowed read must not fabricate a
        # property reference. The two walks skip the SAME nested
        # function/class scopes (each has its own pass).
        spans: dict[str, list[tuple[int, int]]] = {}
        stack = list(caller_node.children)
        while stack:
            node = stack.pop()
            node_type = node.type
            if node_type in function_types or node_type in class_types:
                continue
            if name := _csharp_declared_value(node, caller_node):
                spans.setdefault(name, []).append(
                    _csharp_declaring_scope(node, caller_node)
                )
            stack.extend(node.children)
        return spans

    @_site_scoped
    def _ingest_csharp_property_reads(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        lang_config: LanguageSpec,
        prop_names: set[str],
    ) -> None:
        # Emit a REFERENCES edge (a read is not an invocation; the call
        # graph stays invocation-only) from the caller to each property of
        # its enclosing type read in receiver position. Registry-guarded via
        # resolve_property_read, which accepts only marked properties.
        engine = self._resolver.type_inference.csharp_type_inference
        function_types = lang_config.function_node_types
        class_types = lang_config.class_node_types
        shadow_cell: list[dict[str, list[tuple[int, int]]]] = []
        seen: set[str] = set()

        def shadow_spans() -> dict[str, list[tuple[int, int]]]:
            # Built lazily on the first candidate read; most callers have none.
            if not shadow_cell:
                shadow_cell.append(
                    self._csharp_shadow_spans(caller_node, function_types, class_types)
                )
            return shadow_cell[0]

        def try_emit(name: str | None, read_node: Node, this_read: bool) -> None:
            self._csharp_try_emit_read(
                name,
                read_node,
                this_read,
                engine,
                caller_spec,
                caller_qn,
                module_qn,
                prop_names,
                seen,
                shadow_spans,
            )

        stack = list(caller_node.children)
        while stack:
            node = self._site_node = stack.pop()
            node_type = node.type
            if node_type in function_types or node_type in class_types:
                continue
            if node_type == cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION:
                self._csharp_member_access_reads(
                    node,
                    try_emit,
                    engine,
                    caller_spec,
                    caller_qn,
                    module_qn,
                    local_var_types,
                    prop_names,
                    seen,
                )
            elif node_type == cs.TS_CSHARP_IDENTIFIER:
                # A bare identifier expression (`return Size;`, `Use(Size)`,
                # `var n = Size;`) reads the getter just the same. NOT a
                # read: any member-access position (receiver/name handled
                # above), a parent's NAME field (a declarator/parameter's
                # own name, a named-argument label `Use(Size: 3)`), or a
                # parent's TYPE field (`new Size()`, `(Size)x`).
                # `==`, not `is`: child_by_field_name returns a fresh Node
                # wrapper each call, so identity never matches.
                parent = node.parent
                if (
                    parent is not None
                    and parent.type != cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION
                    and parent.child_by_field_name(cs.FIELD_NAME) != node
                    and parent.child_by_field_name(cs.FIELD_TYPE) != node
                ):
                    try_emit(safe_decode_text(node), node, False)
            stack.extend(node.children)

    def _csharp_try_emit_read(
        self,
        name: str | None,
        read_node: Node,
        this_read: bool,
        engine: csharp_ti.CSharpTypeInferenceEngine,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        prop_names: set[str],
        seen: set[str],
        shadow_spans: Callable[[], dict[str, list[tuple[int, int]]]],
    ) -> None:
        # One candidate read of an enclosing-type property; a bare read a local
        # declaration shadows is not the member, a `this.`-qualified one always is.
        if not name or name not in prop_names or name in seen:
            return
        shadowed = shadow_spans()
        pos = read_node.start_byte
        is_shadowed = any(lo <= pos < hi for lo, hi in shadowed.get(name, ()))
        if (this_read or not is_shadowed) and (
            prop_qn := engine.resolve_property_read(name, caller_qn)
        ):
            seen.add(name)
            if prop_qn != caller_qn:
                self._emit_rel(
                    caller_spec,
                    cs.RelationshipType.REFERENCES,
                    (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, prop_qn),
                )
                self._record_csharp_cross_module_use(module_qn, prop_qn)

    def _csharp_member_access_reads(
        self,
        node: Node,
        try_emit: Callable[[str | None, Node, bool], None],
        engine: csharp_ti.CSharpTypeInferenceEngine,
        caller_spec: tuple[str, str, str],
        caller_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        prop_names: set[str],
        seen: set[str],
    ) -> None:
        receiver = node.child_by_field_name(cs.TS_CSHARP_FIELD_EXPRESSION)
        # `this.Size` is ALWAYS the member (a local can never
        # shadow a this-qualified read), so the read is the NAME
        # field and the shadow check does not apply.
        this_read = receiver is not None and receiver.type == cs.TS_CSHARP_THIS
        if this_read:
            try_emit(
                safe_decode_text(node.child_by_field_name(cs.FIELD_NAME)),
                node,
                True,
            )
        else:
            recv_name = self._csharp_read_identifier(receiver)
            try_emit(recv_name, node, False)
            # The NAME field can be a property of the RECEIVER's
            # type: `Cfg.Value` (static, class-name receiver),
            # `w.Inner` (instance, local of inferred type), or
            # `N.Cfg.Value` (namespace/type-qualified: a dotted
            # receiver of all-PascalCase segments names a type, a
            # camelCase head is an expression chain and is skipped).
            # An unresolvable receiver yields nothing, so unrelated
            # chains never fabricate an edge.
            member = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
            recv_type = self._csharp_member_receiver_type(
                receiver, recv_name, local_var_types
            )
            if recv_type and member and member in prop_names:
                prop_qn = engine.resolve_member_property_read(
                    recv_type, member, module_qn
                )
                if prop_qn is not None and prop_qn != caller_qn and prop_qn not in seen:
                    seen.add(prop_qn)
                    self._emit_rel(
                        caller_spec,
                        cs.RelationshipType.REFERENCES,
                        (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, prop_qn),
                    )

    @staticmethod
    def _csharp_member_receiver_type(
        receiver: Node | None,
        recv_name: str | None,
        local_var_types: dict[str, str] | None,
    ) -> str | None:
        recv_type = None
        if recv_name:
            recv_type = (local_var_types or {}).get(recv_name, recv_name)
        elif (
            receiver is not None
            and receiver.type == cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION
        ):
            dotted = safe_decode_text(receiver)
            if dotted and all(
                seg[:1].isupper() for seg in dotted.split(cs.SEPARATOR_DOT)
            ):
                recv_type = dotted
        return recv_type

    @staticmethod
    def _js_ts_is_write_pattern_wrapper(parent: Node, child: Node) -> bool:
        kind = parent.type
        if kind in (
            cs.TS_PARENTHESIZED_EXPRESSION,
            cs.TS_ARRAY_PATTERN,
            cs.TS_OBJECT_PATTERN,
            cs.TS_REST_PATTERN,
        ):
            return True
        if kind in (
            cs.TS_NON_NULL_EXPRESSION,
            cs.TS_AS_EXPRESSION,
            cs.TS_SATISFIES_EXPRESSION,
        ):
            return parent.named_child(0) == child
        if kind == cs.TS_TYPE_ASSERTION:
            return bool(parent.named_children) and parent.named_children[-1] == child
        if kind == cs.TS_PAIR_PATTERN:
            return parent.child_by_field_name(cs.FIELD_VALUE) == child
        if kind == cs.TS_ASSIGNMENT_PATTERN:
            return parent.child_by_field_name(cs.FIELD_LEFT) == child
        return False

    @staticmethod
    def _js_ts_direct_write_access(
        parent: Node, child: Node
    ) -> tuple[bool, bool] | None:
        node_type = parent.type
        if node_type in (
            cs.TS_JS_ASSIGNMENT_EXPRESSION,
            cs.TS_JS_FOR_IN_STATEMENT,
        ):
            is_left = parent.child_by_field_name(cs.FIELD_LEFT) == child
            return (False, True) if is_left else (True, False)
        if node_type == cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION:
            is_left = parent.child_by_field_name(cs.FIELD_LEFT) == child
            return (True, True) if is_left else (True, False)
        if node_type == cs.TS_JS_UPDATE_EXPRESSION:
            is_arg = parent.child_by_field_name(cs.TS_JS_FIELD_ARGUMENT) == child
            return (True, True) if is_arg else (True, False)
        return None

    @classmethod
    def _js_ts_member_access_kind(cls, node: Node) -> tuple[bool, bool]:
        """Return `(reads, writes)` for a JS/TS `member_expression` access.

        Plain assignment targets (`this.thing = v`, `[this.thing] = a`,
        `({x: this.thing} = o)`, `for (this.thing of xs)`) invoke the setter
        only; augmented assignments (`this.thing += 1`) and update expressions
        (`this.thing++`) invoke both getter and setter; nested reads inside a
        larger LHS (`this.thing.nested = 1`, `arr[this.thing] = 1`) and all
        other positions invoke the getter only (#984, #3888).
        """
        child, current = node, node.parent
        while current is not None:
            if (access := cls._js_ts_direct_write_access(current, child)) is not None:
                return access
            if not cls._js_ts_is_write_pattern_wrapper(current, child):
                return True, False
            child, current = current, current.parent
        return True, False

    @staticmethod
    def _js_this_binds_to_enclosing_class(read_node: Node) -> bool:
        # True when `this`/`super` at read_node lexically refers to the enclosing
        # class instance: walk up, arrows are transparent (they inherit `this`),
        # a method_definition binds `this` to the class ONLY when it is a class
        # member (parent is a class_body) -- an object-literal shorthand method
        # binds `this` to the object; a class node itself is a class-field arrow
        # context; a plain function / function-expression / generator rebinds.
        current = read_node.parent
        while current is not None:
            node_type = current.type
            if node_type == cs.TS_METHOD_DEFINITION:
                parent = current.parent
                return parent is not None and parent.type == cs.TS_CLASS_BODY
            if node_type in cs.JS_TS_CLASS_NODES:
                return True
            if node_type in _JS_THIS_REBINDING_FUNC_TYPES:
                return False
            current = current.parent
        return False

    @staticmethod
    def _js_ts_this_static_side(read_node: Node) -> bool | None:
        # Inside a plain function `this` has no owning class, so its side is
        # unknown and both variants should stay (issue #4040).
        current = read_node.parent
        while current is not None:
            node_type = current.type
            if node_type == cs.TS_CLASS_STATIC_BLOCK:
                return True
            if (
                node_type == cs.TS_METHOD_DEFINITION
                or node_type in _JS_TS_FIELD_NODE_TYPES
            ):
                parent = current.parent
                if parent is not None and parent.type == cs.TS_CLASS_BODY:
                    return any(c.type == cs.TS_STATIC for c in current.children)
                return None
            if (
                node_type in cs.JS_TS_CLASS_NODES
                or node_type in _JS_THIS_REBINDING_FUNC_TYPES
            ):
                return None
            current = current.parent
        return None

    @staticmethod
    def _js_ts_is_static_context(read_node: Node) -> bool:
        current = read_node.parent
        while current is not None:
            node_type = current.type
            if node_type == "class_static_block":
                return True
            if (
                node_type == cs.TS_METHOD_DEFINITION
                or node_type in _JS_TS_FIELD_NODE_TYPES
            ):
                parent = current.parent
                if parent is not None and parent.type == cs.TS_CLASS_BODY:
                    return any(c.type == cs.TS_STATIC for c in current.children)
            if (
                node_type in cs.JS_TS_CLASS_NODES
                or node_type in _JS_THIS_REBINDING_FUNC_TYPES
            ):
                return False
            current = current.parent
        return False

    def _js_ts_resolve_identifier_receiver(
        self, recv_name: str, module_qn: str, var_types: dict[str, str]
    ) -> tuple[str, bool] | None:
        recv_type = var_types.get(recv_name)
        is_static = recv_type is None
        target_type = recv_name if is_static else recv_type
        if not target_type:
            return None
        import_map = self._resolver.import_processor.import_mapping.get(module_qn, {})
        cls_qn = (
            self._resolver._resolve_class_qn_from_type(
                target_type, import_map, module_qn
            )
            or ""
        )
        return (cls_qn, is_static) if cls_qn else None

    def _js_ts_getter_read_class_qn(
        self,
        member_node: Node,
        module_qn: str,
        scope: _JsTsAccessorScope,
    ) -> tuple[str, bool] | None:
        # The (class_qn, is_static_side) that owns a getter/setter access
        # `recv.prop`, resolved from the RECEIVER's type only: `this`/`super` is
        # the enclosing class (static or instance per enclosing member), a typed
        # identifier resolves to the instance side, and a bare class-name
        # receiver (`Box.thing`) resolves to the static side.
        recv, cast_type = _peel_ts_getter_receiver(
            member_node.child_by_field_name(cs.FIELD_OBJECT)
        )
        if cast_type is not None:
            cls_qn = self._js_ts_resolve_class_type_name(
                cast_type, module_qn, scope.type_params, site=member_node
            )
            return (cls_qn, False) if cls_qn else None
        if recv is None:
            return None
        if recv.type == cs.TS_THIS:
            if not scope.class_ctx or not self._js_this_binds_to_enclosing_class(
                member_node
            ):
                return None
            return (scope.class_ctx, self._js_ts_is_static_context(member_node))
        if recv.type == cs.TS_IDENTIFIER and (recv_name := safe_decode_text(recv)):
            return self._js_ts_resolve_identifier_receiver(
                recv_name, module_qn, scope.var_types
            )
        return None

    @classmethod
    def _js_ts_param_names(cls, callable_node: Node) -> set[str]:
        """Identifier names bound by `callable_node`'s parameters."""
        if (
            single := callable_node.child_by_field_name(cs.FIELD_PARAMETER)
        ) is not None:
            return js_ts_utils.js_ts_pattern_names(single)
        return js_ts_utils.js_ts_pattern_names(
            callable_node.child_by_field_name(cs.FIELD_PARAMETERS)
        )

    @staticmethod
    def _js_ts_type_param_names(node: Node) -> set[str]:
        tp_list = node.child_by_field_name("type_parameters")
        if tp_list is None:
            return set()
        names: set[str] = set()
        for child in tp_list.named_children:
            if child.type == "type_parameter":
                if nm := safe_decode_text(child.child_by_field_name(cs.FIELD_NAME)):
                    names.add(nm)
        return names

    @classmethod
    def _js_ts_enclosing_type_params(cls, node: Node) -> set[str]:
        names: set[str] = set()
        cur: Node | None = node
        while cur is not None:
            names.update(cls._js_ts_type_param_names(cur))
            cur = cur.parent
        return names

    @staticmethod
    def _js_ts_is_class_expr(node: Node | None) -> bool:
        inner = unparenthesized(node)
        return inner is not None and inner.type == "class"

    def _js_ts_annotated_class_params(
        self,
        callable_node: Node,
        module_qn: str,
        type_params: set[str] | None = None,
    ) -> dict[str, str]:
        """First-party class annotations on `callable_node`'s parameters.

        Unannotated, type-parameter, or non-class parameters map to `""` so
        they shadow any outer typed local or same-named class.
        """
        typed: dict[str, str] = dict.fromkeys(
            self._js_ts_param_names(callable_node), ""
        )
        params = js_ts_utils.annotated_parameter_types(callable_node)
        if not params:
            return typed
        active_tps = (
            type_params
            if type_params is not None
            else self._js_ts_enclosing_type_params(callable_node)
        )
        params_site = (
            callable_node.child_by_field_name(cs.FIELD_PARAMETERS)
            or callable_node.child_by_field_name(cs.FIELD_PARAMETER)
            or callable_node
        )
        for name, type_name in params:
            if cls_qn := self._js_ts_resolve_class_type_name(
                type_name, module_qn, active_tps, site=params_site
            ):
                typed[name] = cls_qn
        return typed

    def _js_ts_owns_accessor_pass(self, node: Node, module_qn: str) -> bool:
        """Whether `node` gets its own caller pass in `_ingest_function_calls`."""
        if self._get_node_name(node) or self._js_ts_arrow_binding_name(node):
            return True
        recorded = self._recorded_caller(node, module_qn)
        return recorded is not None and recorded.is_named

    def _js_ts_resolve_class_type_name(
        self,
        type_name: str,
        module_qn: str,
        type_params: set[str] | None = None,
        *,
        site: Node | None = None,
    ) -> str:
        root = type_name.split(cs.SEPARATOR_DOT, 1)[0].split("<", 1)[0].strip()
        if not root or (type_params and root in type_params):
            return ""
        if (
            site is not None
            and js_ts_utils.enclosing_type_declaration(site, root) is not None
        ):
            return ""
        import_map = self._resolver.import_processor.import_mapping.get(module_qn, {})
        class_qn = self._resolver._resolve_class_qn_from_type(
            type_name, import_map, module_qn
        )
        if (
            class_qn
            and self._resolver.function_registry.get(class_qn) == NodeType.CLASS
        ):
            return class_qn
        return ""

    def _js_ts_new_expr_class_type(
        self, val: Node | None, module_qn: str, visible_names: set[str]
    ) -> str:
        val = unparenthesized(val)
        if val is None or val.type != cs.TS_NEW_EXPRESSION:
            return ""
        ctor = val.child_by_field_name(cs.FIELD_CONSTRUCTOR)
        ctor_text = (safe_decode_text(ctor) or "").strip() if ctor is not None else ""
        ctor_root = ctor_text.split(cs.SEPARATOR_DOT, 1)[0]
        if not ctor_text or ctor_root in visible_names:
            return ""
        return self._js_ts_resolve_class_type_name(ctor_text, module_qn)

    def _js_ts_declared_annotation_class(
        self, type_node: Node, dctx: _JsTsDeclCtx
    ) -> str | None:
        raw = (safe_decode_text(type_node) or "").lstrip(":").strip()
        raw_root = raw.split(cs.SEPARATOR_DOT, 1)[0].split("<", 1)[0].strip()
        if (
            raw_root in dctx.type_params
            or js_ts_utils.enclosing_type_declaration(type_node, raw_root) is not None
        ):
            return ""
        return (
            self._js_ts_resolve_class_type_name(
                raw, dctx.module_qn, dctx.type_params, site=type_node
            )
            or None
        )

    def _js_ts_declarator_type(
        self,
        decl: Node,
        name: str,
        dctx: _JsTsDeclCtx,
        current_types: dict[str, str],
    ) -> str:
        val = decl.child_by_field_name(cs.FIELD_VALUE)
        # Concrete `new Ctor(...)` takes precedence over interface/supertype
        # annotations, unless `Ctor` is shadowed by a visible local/parameter.
        if val is not None and val.type == cs.TS_NEW_EXPRESSION:
            return self._js_ts_new_expr_class_type(
                val, dctx.module_qn, dctx.visible_names
            )
        if (type_node := decl.child_by_field_name("type")) is not None:
            ann_cls = self._js_ts_declared_annotation_class(type_node, dctx)
            if ann_cls is not None:
                return ann_cls
        if val is None:
            return ""
        if (
            val.type == cs.TS_IDENTIFIER
            and (rhs_name := safe_decode_text(val))
            and rhs_name in current_types
        ):
            return current_types[rhs_name]
        if (
            dctx.caller_local_types
            and name in dctx.caller_local_types
            and name not in dctx.outer_names
            and name not in dctx.reassigned
        ):
            return dctx.caller_local_types[name]
        return ""

    def _js_ts_block_bound_names(
        self, block: Node, *, lexical_only: bool = False
    ) -> set[str]:
        bound: set[str] = set()
        is_program = block.type == "program"
        var_kinds = (
            ("lexical_declaration",)
            if lexical_only
            else ("lexical_declaration", "variable_declaration")
        )
        for child in block.named_children:
            stmt = (
                child.child_by_field_name("declaration")
                if child.type == "export_statement"
                else child
            )
            if stmt is None:
                continue
            if stmt.type in var_kinds:
                self._js_ts_collect_var_decl_names(stmt, bound, is_program=is_program)
            elif stmt.type in (
                "function_declaration",
                "generator_function_declaration",
            ) or (stmt.type == "class_declaration" and not is_program):
                if nm := self._get_node_name(stmt):
                    bound.add(nm)
        return bound

    def _js_ts_collect_var_decl_names(
        self, stmt: Node, bound: set[str], *, is_program: bool
    ) -> None:
        for decl in stmt.named_children:
            if decl.type != "variable_declarator":
                continue
            if is_program and self._js_ts_is_class_expr(
                decl.child_by_field_name(cs.FIELD_VALUE)
            ):
                continue
            bound.update(
                js_ts_utils.js_ts_pattern_names(decl.child_by_field_name(cs.FIELD_NAME))
            )

    def _js_ts_apply_declarator_shadow(
        self,
        decl: Node,
        dctx: _JsTsDeclCtx,
        target: dict[str, str],
        var_target: dict[str, str] | None = None,
    ) -> None:
        if dctx.is_program and self._js_ts_is_class_expr(
            decl.child_by_field_name(cs.FIELD_VALUE)
        ):
            return
        name_node = decl.child_by_field_name(cs.FIELD_NAME)
        names = js_ts_utils.js_ts_pattern_names(name_node)
        is_ident = name_node is not None and name_node.type == cs.TS_IDENTIFIER
        for nm in names:
            inferred = (
                self._js_ts_declarator_type(decl, nm, dctx, target) if is_ident else ""
            )
            target[nm] = inferred
            if var_target is not None:
                var_target[nm] = inferred

    def _js_ts_var_decl_shadows(
        self,
        stmt: Node,
        dctx: _JsTsDeclCtx,
        target: dict[str, str],
    ) -> None:
        for decl in stmt.named_children:
            if decl.type == "variable_declarator":
                self._js_ts_apply_declarator_shadow(decl, dctx, target)

    def _js_ts_replay_var_decl_into_shadows(
        self,
        stmt: Node,
        dctx: _JsTsDeclCtx,
        shadows: dict[str, str],
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> None:
        for decl in stmt.named_children:
            if decl.type != "variable_declarator":
                continue
            if (val := decl.child_by_field_name(cs.FIELD_VALUE)) is not None:
                self._js_ts_apply_expr_writes(
                    val, dctx, shadows, function_types, class_types
                )
            self._js_ts_apply_declarator_shadow(decl, dctx, shadows)

    def _js_ts_replay_stmt_into_shadows(
        self,
        stmt: Node,
        dctx: _JsTsDeclCtx,
        shadows: dict[str, str],
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> None:
        if stmt.type in ("lexical_declaration", "variable_declaration"):
            self._js_ts_replay_var_decl_into_shadows(
                stmt, dctx, shadows, function_types, class_types
            )
            return
        if stmt.type in (
            "function_declaration",
            "generator_function_declaration",
        ) or (stmt.type == "class_declaration" and not dctx.is_program):
            if nm := self._get_node_name(stmt):
                shadows[nm] = ""
            return
        if stmt.type == "expression_statement" and stmt.named_children:
            self._js_ts_apply_expr_writes(
                stmt.named_children[0], dctx, shadows, function_types, class_types
            )
            return
        for nm in self._js_ts_reassigned_names(
            stmt, function_types, class_types, include_invoked=True
        ):
            shadows[nm] = ""

    def _js_ts_apply_expr_writes(
        self,
        expr: Node,
        dctx: _JsTsDeclCtx,
        shadows: dict[str, str],
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> None:
        cur = unparenthesized(expr)
        if cur is not None and cur.type == cs.TS_ASSIGNMENT_EXPRESSION:
            rhs = cur.child_by_field_name(cs.FIELD_RIGHT)
            if rhs is not None:
                for nm in self._js_ts_reassigned_names(
                    rhs, function_types, class_types, include_invoked=True
                ):
                    shadows[nm] = ""
            self._js_ts_apply_assignment_effect(
                cur, dctx.module_qn, dctx.visible_names, shadows
            )
            return
        for nm in self._js_ts_reassigned_names(
            expr, function_types, class_types, include_invoked=True
        ):
            shadows[nm] = ""

    def _js_ts_replay_enclosing_block(
        self,
        block: Node,
        module_qn: str,
        type_params: set[str],
        inherited: dict[str, str],
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> dict[str, str]:
        """Replay enclosing block statements in order so captured bindings see their reaching type."""
        is_program = block.type == "program"
        dctx = _JsTsDeclCtx(
            module_qn=module_qn,
            caller_local_types=None,
            outer_names=set(),
            visible_names=set(inherited) | self._js_ts_block_bound_names(block),
            type_params=type_params,
            reassigned=frozenset(),
            is_program=is_program,
        )
        shadows: dict[str, str] = dict(inherited)
        for child in block.named_children:
            stmt = (
                child.child_by_field_name("declaration")
                if child.type == "export_statement"
                else child
            )
            if stmt is None:
                continue
            self._js_ts_replay_stmt_into_shadows(
                stmt, dctx, shadows, function_types, class_types
            )
        for nm in self._js_ts_reassigned_names(
            block, function_types, class_types, include_invoked=True
        ):
            shadows[nm] = ""
        return shadows

    def _js_ts_catch_shadows(self, node: Node) -> dict[str, str]:
        return dict.fromkeys(
            js_ts_utils.js_ts_pattern_names(
                node.child_by_field_name(cs.FIELD_PARAMETER)
            ),
            "",
        )

    def _js_ts_array_elem_class_type(
        self, rhs: Node | None, module_qn: str, visible: set[str]
    ) -> str:
        rhs = unparenthesized(rhs)
        if rhs is None or rhs.type != "array" or not rhs.named_children:
            return ""
        elem_cls = ""
        for elem in rhs.named_children:
            cls_qn = self._js_ts_new_expr_class_type(elem, module_qn, visible)
            if not cls_qn or (elem_cls and cls_qn != elem_cls):
                return ""
            elem_cls = cls_qn
        return elem_cls

    def _js_ts_for_loop_names(self, node: Node) -> set[str]:
        if node.type == "for_in_statement":
            return js_ts_utils.js_ts_pattern_names(node.child_by_field_name("left"))
        names: set[str] = set()
        if node.type == "for_statement":
            init = node.child_by_field_name("initializer")
            if init is not None and init.type in (
                "lexical_declaration",
                "variable_declaration",
            ):
                self._js_ts_collect_var_decl_names(init, names, is_program=False)
        return names

    def _js_ts_const_callable_init(
        self, stmt: Node, name: str
    ) -> tuple[bool, Node | None]:
        names: set[str] = set()
        self._js_ts_collect_var_decl_names(stmt, names, is_program=False)
        if name not in names:
            return False, None
        if (
            stmt.type != cs.TS_LEXICAL_DECLARATION
            or not stmt.children
            or safe_decode_text(stmt.children[0]) != cs.JS_CONST_KEYWORD
        ):
            return True, None
        for decl in stmt.named_children:
            if (
                decl.type == "variable_declarator"
                and safe_decode_text(decl.child_by_field_name(cs.FIELD_NAME)) == name
            ):
                rhs = unparenthesized(decl.child_by_field_name(cs.FIELD_VALUE))
                if rhs is not None and rhs.type in (
                    "arrow_function",
                    "function_expression",
                    "generator_function",
                ):
                    return True, rhs
                return True, None
        return True, None

    def _js_ts_stmt_visible_fn(
        self, stmt: Node, name: str, call_start: int
    ) -> tuple[bool, bool, Node | None]:
        if (
            stmt.type in ("function_declaration", "generator_function_declaration")
            and self._get_node_name(stmt) == name
        ):
            return True, False, stmt
        if stmt.type in ("lexical_declaration", "variable_declaration"):
            hit, fn_rhs = self._js_ts_const_callable_init(stmt, name)
            if not hit:
                return False, False, None
            if fn_rhs is not None and stmt.end_byte <= call_start:
                return True, False, fn_rhs
            return True, True, None
        if stmt.type == "class_declaration" and self._get_node_name(stmt) == name:
            return True, True, None
        return False, False, None

    def _js_ts_block_visible_fn(
        self, block: Node, name: str, call_start: int
    ) -> tuple[bool, Node | None]:
        bound = False
        non_fn = False
        fn_matches: list[Node] = []
        for child in block.named_children:
            stmt = (
                child.child_by_field_name("declaration")
                if child.type == "export_statement"
                else child
            )
            if stmt is None:
                continue
            stmt_bound, stmt_non_fn, stmt_fn = self._js_ts_stmt_visible_fn(
                stmt, name, call_start
            )
            if not stmt_bound:
                continue
            bound = True
            non_fn = non_fn or stmt_non_fn
            if stmt_fn is not None:
                fn_matches.append(stmt_fn)
        if not bound:
            return False, None
        if non_fn or len(fn_matches) != 1:
            return True, None
        return True, fn_matches[0]

    def _js_ts_scope_reassigned(
        self, block: Node, name: str, dctx: _JsTsDeclCtx
    ) -> bool:
        if name in dctx.reassigned:
            return True
        if block.type == "program":
            return name in self._js_ts_program_reassigned(block, dctx.module_qn)
        return name in self._js_ts_reassigned_names(
            block,
            cs.JS_TS_FUNCTION_NODES,
            cs.JS_TS_CLASS_NODES,
            include_invoked=True,
        )

    def _js_ts_nonblock_binding(self, cur: Node, name: str) -> tuple[bool, Node | None]:
        cur_type = cur.type
        if cur_type in ("for_in_statement", "for_statement"):
            return (name in self._js_ts_for_loop_names(cur)), None
        if cur_type == "catch_clause":
            return (name in self._js_ts_catch_shadows(cur)), None
        if cur_type in cs.JS_TS_FUNCTION_NODES:
            if name in self._js_ts_param_names(cur):
                return True, None
            if (
                cur_type in ("function_expression", "generator_function")
                and self._get_node_name(cur) == name
            ):
                return True, cur
            return False, None
        if (
            cur_type in ("class_declaration", "class")
            and self._get_node_name(cur) == name
        ):
            return True, None
        return False, None

    def _js_ts_resolve_visible_fn_decl(
        self, call_node: Node, name: str, dctx: _JsTsDeclCtx
    ) -> Node | None:
        cur = call_node.parent
        while cur is not None:
            if cur.type in ("statement_block", "program"):
                bound, fn_node = self._js_ts_block_visible_fn(
                    cur, name, call_node.start_byte
                )
                if bound:
                    if fn_node is None or self._js_ts_scope_reassigned(cur, name, dctx):
                        return None
                    return fn_node
            else:
                bound, fn_node = self._js_ts_nonblock_binding(cur, name)
                if bound:
                    return fn_node
            cur = cur.parent
        return None

    @staticmethod
    def _js_ts_type_node_shadowed_root(cur: Node) -> str | None:
        if cur.type == cs.TS_NESTED_TYPE_IDENTIFIER:
            return (safe_decode_text(cur) or "").split(cs.SEPARATOR_DOT, 1)[0]
        if cur.type == cs.TS_TYPE_IDENTIFIER:
            return safe_decode_text(cur) or ""
        return None

    @staticmethod
    def _js_ts_annotation_has_shadowed_type(
        ret_ann: Node, fn_tparams: set[str]
    ) -> bool:
        stack = [ret_ann]
        while stack:
            cur = stack.pop()
            root = CallProcessor._js_ts_type_node_shadowed_root(cur)
            if root is not None:
                if root and (
                    root in fn_tparams
                    or js_ts_utils.enclosing_type_declaration(ret_ann, root) is not None
                ):
                    return True
                continue
            stack.extend(cur.named_children)
        return False

    def _js_ts_fn_visible_names(self, fn_node: Node) -> set[str]:
        names = set(self._js_ts_param_names(fn_node))
        if (body := fn_node.child_by_field_name(cs.FIELD_BODY)) is not None and (
            body.type == "statement_block"
        ):
            names.update(self._js_ts_block_bound_names(body))
        cur = fn_node.parent
        while cur is not None:
            if cur.type in ("statement_block", "program"):
                names.update(self._js_ts_block_bound_names(cur))
            elif cur.type in ("for_in_statement", "for_statement"):
                names.update(self._js_ts_for_loop_names(cur))
            elif cur.type == "catch_clause":
                names.update(self._js_ts_catch_shadows(cur))
            elif cur.type in cs.JS_TS_FUNCTION_NODES:
                names.update(self._js_ts_param_names(cur))
            cur = cur.parent
        return names

    def _js_ts_fn_body_elem_class_type(
        self,
        fn_node: Node,
        callee: str,
        fn_tparams: set[str],
        module_qn: str,
    ) -> str:
        fn_visible = self._js_ts_fn_visible_names(fn_node)
        if fn_node.type == "arrow_function":
            body = unparenthesized(fn_node.child_by_field_name(cs.FIELD_BODY))
            if body is not None and body.type == "array":
                return self._js_ts_array_elem_class_type(body, module_qn, fn_visible)
        js_ti = self._resolver.type_inference.js_type_inference
        ret = js_ti._analyze_return_statements(
            fn_node, f"{module_qn}{cs.SEPARATOR_DOT}{callee}", module_qn
        )
        if ret and ret.startswith(cs.JS_LIST_TYPE_PREFIX) and ret.endswith("]"):
            elem = ret[len(cs.JS_LIST_TYPE_PREFIX) : -1]
            if elem.rsplit(cs.SEPARATOR_DOT, 1)[-1] in fn_visible:
                return ""
            return self._js_ts_resolve_class_type_name(
                elem, module_qn, fn_tparams, site=fn_node
            )
        return ""

    def _js_ts_fn_array_elem_class_type(
        self, fn_node: Node, callee: str, dctx: _JsTsDeclCtx
    ) -> str:
        js_ti = self._resolver.type_inference.js_type_inference
        fn_tparams = self._js_ts_enclosing_type_params(fn_node)
        ret_ann = fn_node.child_by_field_name(cs.FIELD_RETURN_TYPE)
        if ret_ann is not None:
            if self._js_ts_annotation_has_shadowed_type(ret_ann, fn_tparams):
                return ""
            ret = js_ti._annotation_type(ret_ann, dctx.module_qn)
            if ret and ret.startswith(cs.JS_LIST_TYPE_PREFIX) and ret.endswith("]"):
                elem = ret[len(cs.JS_LIST_TYPE_PREFIX) : -1]
                return self._js_ts_resolve_class_type_name(
                    elem, dctx.module_qn, fn_tparams, site=fn_node
                )
        return self._js_ts_fn_body_elem_class_type(
            fn_node, callee, fn_tparams, dctx.module_qn
        )

    def _js_ts_member_iterable_method(
        self, func: Node, dctx: _JsTsDeclCtx
    ) -> tuple[Node, str] | None:
        obj = unparenthesized(func.child_by_field_name(cs.FIELD_OBJECT))
        if obj is None or obj.type != cs.TS_IDENTIFIER:
            return None
        obj_name = safe_decode_text(obj)
        if (
            not obj_name
            or obj_name in dctx.visible_names
            or obj_name in dctx.outer_names
            or obj_name in dctx.reassigned
        ):
            return None
        method_call = js_ts_utils.extract_method_call(func)
        if not method_call:
            return None
        parts = method_call.split(cs.SEPARATOR_DOT)
        if len(parts) != 2:
            return None
        js_ti = self._resolver.type_inference.js_type_inference
        cls_qn = js_ti._resolve_js_class_name(parts[0], dctx.module_qn)
        if not cls_qn:
            return None
        method_node = js_ti._find_method_ast_node(
            f"{cls_qn}{cs.SEPARATOR_DOT}{parts[1]}"
        )
        return (method_node, parts[1]) if method_node is not None else None

    def _js_ts_call_iterable_class_type(
        self, call_node: Node, dctx: _JsTsDeclCtx
    ) -> str:
        func = unparenthesized(call_node.child_by_field_name(cs.FIELD_FUNCTION))
        if func is None:
            return ""
        if func.type == cs.TS_MEMBER_EXPRESSION:
            resolved = self._js_ts_member_iterable_method(func, dctx)
            if resolved is None:
                return ""
            method_node, method_name = resolved
            return self._js_ts_fn_array_elem_class_type(method_node, method_name, dctx)
        if func.type != cs.TS_IDENTIFIER or not (callee := safe_decode_text(func)):
            return ""
        fn_node = self._js_ts_resolve_visible_fn_decl(call_node, callee, dctx)
        if fn_node is None:
            return ""
        return self._js_ts_fn_array_elem_class_type(fn_node, callee, dctx)

    def _js_ts_for_of_iterable_class_type(
        self,
        right: Node | None,
        dctx: _JsTsDeclCtx,
        current_types: dict[str, str],
    ) -> str:
        unwrapped = unparenthesized(right)
        if unwrapped is None:
            return ""
        if unwrapped.type == "array":
            return self._js_ts_array_elem_class_type(
                unwrapped, dctx.module_qn, dctx.visible_names
            )
        if unwrapped.type == cs.TS_CALL_EXPRESSION:
            return self._js_ts_call_iterable_class_type(unwrapped, dctx)
        if unwrapped.type == cs.TS_IDENTIFIER and (
            arr_name := safe_decode_text(unwrapped)
        ):
            marker = current_types.get(arr_name)
            if (
                not marker
                and dctx.caller_local_types
                and arr_name not in dctx.outer_names
                and arr_name not in dctx.reassigned
            ):
                marker = dctx.caller_local_types.get(arr_name)
            if (
                marker
                and marker.startswith(cs.JS_LIST_TYPE_PREFIX)
                and marker.endswith("]")
            ):
                elem = marker[len(cs.JS_LIST_TYPE_PREFIX) : -1]
                return self._js_ts_resolve_class_type_name(
                    elem, dctx.module_qn, dctx.type_params, site=unwrapped
                )
        return ""

    def _js_ts_for_loop_bindings(
        self,
        node: Node,
        dctx: _JsTsDeclCtx,
        current_types: dict[str, str],
    ) -> dict[str, str]:
        if node.type == "for_in_statement":
            left = node.child_by_field_name("left")
            bindings = dict.fromkeys(js_ts_utils.js_ts_pattern_names(left), "")
            is_for_of = (
                safe_decode_text(node.child_by_field_name("operator"))
                == cs.TS_JS_OPERATOR_OF
            )
            if is_for_of and left is not None and left.type == cs.TS_IDENTIFIER:
                if nm := safe_decode_text(left):
                    if elem_cls := self._js_ts_for_of_iterable_class_type(
                        node.child_by_field_name("right"), dctx, current_types
                    ):
                        bindings[nm] = elem_cls
            return bindings
        if node.type == "for_statement":
            init = node.child_by_field_name("initializer")
            if init is not None and init.type in (
                "lexical_declaration",
                "variable_declaration",
            ):
                bindings = {}
                self._js_ts_var_decl_shadows(init, dctx, bindings)
                return bindings
        return {}

    @classmethod
    def _js_ts_invoked_callbacks(
        cls, call_node: Node, function_types: tuple[str, ...]
    ) -> list[Node]:
        callbacks: list[Node] = []
        callee = unparenthesized(call_node.child_by_field_name(cs.FIELD_FUNCTION))
        if callee is not None and callee.type in function_types:
            callbacks.append(callee)
        if (args := call_node.child_by_field_name(cs.FIELD_ARGUMENTS)) is not None:
            for arg in args.named_children:
                unwrapped = unparenthesized(arg)
                if unwrapped is not None and unwrapped.type in function_types:
                    callbacks.append(unwrapped)
        return callbacks

    def _js_ts_record_pattern_reassigned(
        self, target: Node | None, shadowed: frozenset[str], reassigned: set[str]
    ) -> None:
        if target is None or target.type == cs.TS_MEMBER_EXPRESSION:
            return
        reassigned.update(js_ts_utils.js_ts_pattern_names(target) - shadowed)

    def _js_ts_record_reassigned(
        self, cur: Node, shadowed: frozenset[str], reassigned: set[str]
    ) -> None:
        if cur.type in (
            cs.TS_ASSIGNMENT_EXPRESSION,
            cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
        ):
            self._js_ts_record_pattern_reassigned(
                cur.child_by_field_name(cs.FIELD_LEFT), shadowed, reassigned
            )
        elif cur.type == "for_in_statement":
            kind = safe_decode_text(cur.child_by_field_name("kind"))
            if kind not in ("let", "const"):
                self._js_ts_record_pattern_reassigned(
                    cur.child_by_field_name("left"), shadowed, reassigned
                )
        elif cur.type == cs.TS_JS_UPDATE_EXPRESSION:
            arg = cur.child_by_field_name(cs.TS_JS_FIELD_ARGUMENT)
            if (
                arg is not None
                and arg.type == cs.TS_IDENTIFIER
                and (nm := safe_decode_text(arg))
                and nm not in shadowed
            ):
                reassigned.add(nm)
        elif cur.type == "variable_declaration":
            found: set[str] = set()
            self._js_ts_collect_var_decl_names(cur, found, is_program=False)
            reassigned.update(found - shadowed)

    def _js_ts_extend_reassigned_shadow(
        self, cur: Node, shadowed: frozenset[str]
    ) -> frozenset[str]:
        if cur.type == "statement_block":
            return shadowed | self._js_ts_block_bound_names(cur, lexical_only=True)
        if cur.type == "for_in_statement":
            kind = safe_decode_text(cur.child_by_field_name("kind"))
            if kind in ("let", "const"):
                return shadowed | self._js_ts_for_loop_names(cur)
        elif cur.type == "for_statement":
            init = cur.child_by_field_name("initializer")
            if init is not None and init.type == "lexical_declaration":
                return shadowed | self._js_ts_for_loop_names(cur)
        elif cur.type == "catch_clause":
            return shadowed | set(self._js_ts_catch_shadows(cur))
        return shadowed

    def _js_ts_push_invoked_callback_bodies(
        self,
        call_node: Node,
        function_types: tuple[str, ...],
        shadowed: frozenset[str],
        stack: list[tuple[Node, frozenset[str]]],
    ) -> None:
        for cb in self._js_ts_invoked_callbacks(call_node, function_types):
            cb_shadow = shadowed | self._js_ts_param_names(cb)
            if (body := cb.child_by_field_name(cs.FIELD_BODY)) is not None:
                stack.append((body, cb_shadow))

    def _js_ts_reassigned_names(
        self,
        root: Node,
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
        *,
        include_invoked: bool = False,
    ) -> frozenset[str]:
        """Identifiers reassigned inside `root` (and optionally invoked callbacks)."""
        key = _JsTsReassignedKey(root, function_types, class_types, include_invoked)
        if (known := self._js_ts_reassigned_cache.get(key)) is not None:
            return known
        reassigned: set[str] = set()
        stack: list[tuple[Node, frozenset[str]]] = [(root, frozenset())]
        while stack:
            cur, shadowed = stack.pop()
            if cur is not root:
                if cur.type in function_types or cur.type in class_types:
                    continue
                shadowed = self._js_ts_extend_reassigned_shadow(cur, shadowed)
            self._js_ts_record_reassigned(cur, shadowed, reassigned)
            if include_invoked and cur.type == cs.TS_CALL_EXPRESSION:
                self._js_ts_push_invoked_callback_bodies(
                    cur, function_types, shadowed, stack
                )
            for child in cur.named_children:
                stack.append((child, shadowed))
        found = self._js_ts_reassigned_cache[key] = frozenset(reassigned)
        return found

    def _js_ts_program_scan(self, program: Node, module_qn: str) -> _JsTsProgramScan:
        scan = self._js_ts_program_env_cache
        if scan is None or not scan.holds(program, module_qn):
            scan = self._js_ts_program_env_cache = _JsTsProgramScan(module_qn, program)
        return scan

    def _js_ts_program_env(
        self,
        program: Node,
        module_qn: str,
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> dict[str, str]:
        scan = self._js_ts_program_scan(program, module_qn)
        # The node types are the file's language's, and a scan holds one
        # file's tree, so every caller it serves passes the same ones.
        if scan.env is None:
            scan.env = self._js_ts_replay_enclosing_block(
                program, module_qn, set(), {}, function_types, class_types
            )
        return dict(scan.env)

    def _js_ts_program_reassigned(
        self, program: Node, module_qn: str
    ) -> frozenset[str]:
        scan = self._js_ts_program_scan(program, module_qn)
        # The JS node types, as `_js_ts_scope_reassigned` walks a nested
        # block: a TS file's wider ones stop at a namespace and would miss a
        # write to a module binding inside one.
        if scan.reassigned is None:
            scan.reassigned = frozenset(
                self._js_ts_reassigned_names(
                    program,
                    cs.JS_TS_FUNCTION_NODES,
                    cs.JS_TS_CLASS_NODES,
                    include_invoked=True,
                )
            )
        return scan.reassigned

    def _js_ts_enclosing_class_params(
        self,
        caller_node: Node,
        module_qn: str,
        function_types: tuple[str, ...],
        class_types: tuple[str, ...],
    ) -> tuple[dict[str, str], set[str]]:
        """Captured class-typed parameters/locals and type params from enclosing scopes."""
        ancestors: list[Node] = []
        cur = caller_node.parent
        while cur is not None:
            ancestors.append(cur)
            cur = cur.parent
        inherited: dict[str, str] = {}
        type_params: set[str] = set()
        for anc in reversed(ancestors):
            type_params.update(self._js_ts_type_param_names(anc))
            if anc.type == "program":
                inherited = self._js_ts_program_env(
                    anc, module_qn, function_types, class_types
                )
            elif anc.type in function_types:
                inherited.update(
                    self._js_ts_annotated_class_params(anc, module_qn, type_params)
                )
            elif anc.type == "statement_block":
                inherited = self._js_ts_replay_enclosing_block(
                    anc,
                    module_qn,
                    type_params,
                    inherited,
                    function_types,
                    class_types,
                )
            elif anc.type == "catch_clause":
                inherited.update(self._js_ts_catch_shadows(anc))
            elif anc.type in ("for_in_statement", "for_statement"):
                loop_dctx = _JsTsDeclCtx(
                    module_qn=module_qn,
                    caller_local_types=None,
                    outer_names=set(inherited),
                    visible_names=set(inherited) | self._js_ts_for_loop_names(anc),
                    type_params=type_params,
                    reassigned=frozenset(),
                    is_program=False,
                )
                inherited.update(
                    self._js_ts_for_loop_bindings(anc, loop_dctx, inherited)
                )
                for nm in self._js_ts_reassigned_names(
                    anc, function_types, class_types, include_invoked=True
                ):
                    inherited[nm] = ""
        return inherited, type_params

    def _js_ts_assignment_rhs_type(
        self,
        expr: Node,
        module_qn: str,
        visible: set[str],
        block_types: dict[str, str],
    ) -> str:
        rhs = unparenthesized(expr.child_by_field_name(cs.FIELD_RIGHT))
        if new_type := self._js_ts_new_expr_class_type(rhs, module_qn, visible):
            return new_type
        if rhs is not None and rhs.type == cs.TS_IDENTIFIER:
            if rhs_name := safe_decode_text(rhs):
                return block_types.get(rhs_name, "")
        return ""

    @staticmethod
    def _js_ts_write_binding(scope: _JsTsAccessorScope, name: str, value: str) -> None:
        scope.var_types[name] = value
        if name in scope.own_lexical:
            return
        for enc_lex, enc_types in scope.enclosing_blocks:
            enc_types[name] = value
            if name in enc_lex:
                return
        if scope.var_target is not None:
            scope.var_target[name] = value

    def _js_ts_apply_assignment_effect(
        self,
        expr: Node,
        module_qn: str,
        visible: set[str],
        block_types: dict[str, str],
        *,
        scope: _JsTsAccessorScope | None = None,
    ) -> None:
        def _set(nm: str, val: str) -> None:
            if scope is not None:
                self._js_ts_write_binding(scope, nm, val)
            else:
                block_types[nm] = val

        left = expr.child_by_field_name(cs.FIELD_LEFT)
        if expr.type == cs.TS_JS_UPDATE_EXPRESSION:
            arg = expr.child_by_field_name(cs.TS_JS_FIELD_ARGUMENT)
            if (
                arg is not None
                and arg.type == cs.TS_IDENTIFIER
                and (nm := safe_decode_text(arg))
            ):
                _set(nm, "")
            return
        if left is None or left.type == cs.TS_MEMBER_EXPRESSION:
            return
        if expr.type == cs.TS_ASSIGNMENT_EXPRESSION and left.type == cs.TS_IDENTIFIER:
            if nm := safe_decode_text(left):
                _set(
                    nm,
                    self._js_ts_assignment_rhs_type(
                        expr, module_qn, visible, block_types
                    ),
                )
            return
        for nm in js_ts_utils.js_ts_pattern_names(left):
            _set(nm, "")

    def _js_ts_update_block_types_after_stmt(
        self,
        child: Node,
        dctx: _JsTsDeclCtx,
        block_types: dict[str, str],
    ) -> None:
        stmt = (
            child.child_by_field_name("declaration")
            if child.type == "export_statement"
            else child
        )
        if stmt is None:
            return
        if stmt.type in (
            "function_declaration",
            "generator_function_declaration",
        ) or (stmt.type == "class_declaration" and not dctx.is_program):
            if nm := self._get_node_name(stmt):
                block_types[nm] = ""

    @staticmethod
    def _js_ts_block_var_lineage(
        block: Node,
        block_types: dict[str, str],
        function_types: tuple[str, ...],
        scope: _JsTsAccessorScope,
    ) -> tuple[
        dict[str, str] | None, tuple[tuple[frozenset[str], dict[str, str]], ...]
    ]:
        parent_type = block.parent.type if block.parent is not None else ""
        if block.type == "program" or parent_type in function_types:
            return block_types, ()
        if parent_type in ("statement_block", "program"):
            return (
                scope.var_target,
                ((scope.own_lexical, scope.var_types), *scope.enclosing_blocks),
            )
        return None, ()

    @staticmethod
    def _js_ts_push_stmt_frame(
        stack: list[_JsWalkFrame],
        stmt: Node,
        dctx: _JsTsDeclCtx,
        stmt_scope: _JsTsAccessorScope,
    ) -> None:
        unwrapped = (
            stmt.child_by_field_name("declaration")
            if stmt.type == "export_statement"
            else stmt
        )
        if unwrapped is not None and unwrapped.type in (
            "lexical_declaration",
            "variable_declaration",
        ):
            decl_var_target = (
                stmt_scope.var_target
                if unwrapped.type == "variable_declaration"
                else None
            )
            for decl in reversed(unwrapped.named_children):
                if decl.type == "variable_declarator":
                    stack.append(
                        _JsAfterDecl(decl, dctx, stmt_scope.var_types, decl_var_target)
                    )
                stack.append(_JsWalkNode(decl, stmt_scope))
            return
        stack.append(_JsAfterStmt(stmt, dctx, stmt_scope.var_types))
        stack.append(_JsWalkNode(stmt, stmt_scope))

    def _js_ts_push_block_frames(
        self,
        stack: list[_JsWalkFrame],
        block: Node,
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> None:
        is_program = block.type == "program"
        block_types = dict(scope.var_types)
        own_lexical = frozenset(self._js_ts_block_bound_names(block, lexical_only=True))
        var_target, enclosing_blocks = self._js_ts_block_var_lineage(
            block, block_types, ctx.lang_config.function_node_types, scope
        )
        visible = set(scope.var_types) | self._js_ts_block_bound_names(block)
        block_reassigned = scope.reassigned | frozenset(
            self._js_ts_reassigned_names(
                block,
                ctx.lang_config.function_node_types,
                ctx.lang_config.class_node_types,
                include_invoked=True,
            )
        )
        dctx = _JsTsDeclCtx(
            module_qn=ctx.module_qn,
            caller_local_types=ctx.local_var_types,
            outer_names=ctx.outer_names,
            visible_names=visible,
            type_params=scope.type_params,
            reassigned=block_reassigned,
            is_program=is_program,
        )
        stmt_scope = _JsTsAccessorScope(
            var_types=block_types,
            type_params=scope.type_params,
            class_ctx=scope.class_ctx,
            reassigned=block_reassigned,
            var_target=var_target,
            own_lexical=own_lexical,
            enclosing_blocks=enclosing_blocks,
            visible_names=frozenset(visible),
        )
        for stmt in reversed(block.named_children):
            self._js_ts_push_stmt_frame(stack, stmt, dctx, stmt_scope)

    def _js_ts_loop_nested_scope(
        self,
        node: Node,
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> _JsTsAccessorScope:
        fn_types = ctx.lang_config.function_node_types
        cls_types = ctx.lang_config.class_node_types
        loop_reassigned = frozenset(
            self._js_ts_reassigned_names(
                node, fn_types, cls_types, include_invoked=True
            )
        )
        visible = set(scope.var_types) | self._js_ts_for_loop_names(node)
        loop_dctx = _JsTsDeclCtx(
            module_qn=ctx.module_qn,
            caller_local_types=ctx.local_var_types,
            outer_names=ctx.outer_names,
            visible_names=visible,
            type_params=scope.type_params,
            reassigned=scope.reassigned | loop_reassigned,
            is_program=False,
        )
        loop_updates = self._js_ts_for_loop_bindings(node, loop_dctx, scope.var_types)
        is_for_in = node.type == "for_in_statement"
        for nm in loop_reassigned:
            if not is_for_in or nm not in loop_updates:
                loop_updates[nm] = ""
        if is_for_in and (body := node.child_by_field_name(cs.FIELD_BODY)) is not None:
            for nm in self._js_ts_reassigned_names(
                body, fn_types, cls_types, include_invoked=True
            ):
                loop_updates[nm] = ""
        return scope._replace(
            var_types={**scope.var_types, **loop_updates},
            var_target=None,
            enclosing_blocks=(),
            visible_names=frozenset(visible),
        )

    def _js_ts_nested_scope(
        self,
        node: Node,
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> _JsTsAccessorScope:
        node_type = node.type
        if node_type == "catch_clause":
            if shadows := self._js_ts_catch_shadows(node):
                return scope._replace(
                    var_types={**scope.var_types, **shadows},
                    var_target=None,
                    enclosing_blocks=(),
                )
        elif node_type in ("for_in_statement", "while_statement", "do_statement"):
            return self._js_ts_loop_nested_scope(node, ctx, scope)
        return scope

    def _js_ts_push_for_stmt_frames(
        self,
        stack: list[_JsWalkFrame],
        node: Node,
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> None:
        stack.append(_JsAfterBranch(node, scope))
        init = node.child_by_field_name("initializer")
        body_reassigned: set[str] = set()
        for child in node.named_children:
            if child != init:
                body_reassigned.update(
                    self._js_ts_reassigned_names(
                        child,
                        ctx.lang_config.function_node_types,
                        ctx.lang_config.class_node_types,
                        include_invoked=True,
                    )
                )
        loop_types = dict(scope.var_types)
        visible = set(scope.var_types) | self._js_ts_for_loop_names(node)
        loop_scope = scope._replace(
            var_types=loop_types,
            var_target=None,
            own_lexical=frozenset(),
            enclosing_blocks=(),
            visible_names=frozenset(visible),
        )
        for child in reversed(node.children):
            if child != init:
                stack.append(_JsWalkNode(child, loop_scope))
        if body_reassigned:
            stack.append(_JsClearNames(frozenset(body_reassigned), loop_types))
        if init is None:
            return
        if init.type in ("lexical_declaration", "variable_declaration"):
            init_dctx = _JsTsDeclCtx(
                module_qn=ctx.module_qn,
                caller_local_types=ctx.local_var_types,
                outer_names=ctx.outer_names,
                visible_names=visible,
                type_params=scope.type_params,
                reassigned=scope.reassigned | frozenset(body_reassigned),
                is_program=False,
            )
            for decl in reversed(init.named_children):
                if decl.type == "variable_declarator":
                    stack.append(_JsAfterDecl(decl, init_dctx, loop_types, None))
                stack.append(_JsWalkNode(decl, loop_scope))
        else:
            stack.append(_JsWalkNode(init, loop_scope))

    @staticmethod
    def _js_ts_push_short_circuit_frames(
        stack: list[_JsWalkFrame], node: Node, scope: _JsTsAccessorScope
    ) -> bool:
        if (
            safe_decode_text(node.child_by_field_name("operator"))
            not in cs.JS_SHORT_CIRCUIT_OPERATORS
        ):
            return False
        left = node.child_by_field_name(cs.FIELD_LEFT)
        right = node.child_by_field_name(cs.FIELD_RIGHT)
        if right is not None:
            stack.append(_JsAfterBranch(right, scope))
            stack.append(_JsWalkBranch(right, scope))
        if left is not None:
            stack.append(_JsWalkNode(left, scope))
        return True

    @staticmethod
    def _js_ts_push_branch_children(
        stack: list[_JsWalkFrame], node: Node, scope: _JsTsAccessorScope
    ) -> None:
        stack.append(_JsAfterBranch(node, scope))
        cond_field = "value" if node.type == "switch_statement" else "condition"
        cond = node.child_by_field_name(cond_field)
        for child in reversed(node.children):
            frame: _JsWalkFrame = (
                _JsWalkNode(child, scope)
                if child == cond
                else _JsWalkBranch(child, scope)
            )
            stack.append(frame)

    def _js_ts_push_branch_or_expr_frames(
        self,
        stack: list[_JsWalkFrame],
        node: Node,
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> bool:
        node_type = node.type
        if node_type in _JS_BRANCH_STMT_TYPES or node_type == "ternary_expression":
            self._js_ts_push_branch_children(stack, node, scope)
            return True
        if node_type == "binary_expression":
            return self._js_ts_push_short_circuit_frames(stack, node, scope)
        if node_type == "for_statement":
            self._js_ts_push_for_stmt_frames(stack, node, ctx, scope)
            return True
        if node_type in ("for_in_statement", "while_statement", "do_statement"):
            stack.append(_JsAfterBranch(node, scope))
            next_scope = self._js_ts_nested_scope(node, ctx, scope)
            for child in reversed(node.children):
                stack.append(_JsWalkNode(child, next_scope))
            return True
        if node_type == cs.TS_CALL_EXPRESSION:
            stack.append(_JsAfterBranch(node, scope))
            for child in reversed(node.children):
                stack.append(_JsWalkNode(child, scope))
            return True
        return False

    def _js_ts_apply_branch_exit(
        self,
        node: Node,
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> None:
        for nm in self._js_ts_reassigned_names(
            node,
            ctx.lang_config.function_node_types,
            ctx.lang_config.class_node_types,
            include_invoked=True,
        ):
            self._js_ts_write_binding(scope, nm, "")
        if node.type != "for_in_statement":
            return
        if safe_decode_text(node.child_by_field_name("kind")) != "var":
            return
        if (
            safe_decode_text(node.child_by_field_name("operator"))
            != cs.TS_JS_OPERATOR_OF
        ):
            return
        left = node.child_by_field_name("left")
        if (
            left is None
            or left.type != cs.TS_IDENTIFIER
            or not (nm := safe_decode_text(left))
        ):
            return
        body = node.child_by_field_name(cs.FIELD_BODY)
        if body is not None and nm in self._js_ts_reassigned_names(
            body,
            ctx.lang_config.function_node_types,
            ctx.lang_config.class_node_types,
            include_invoked=True,
        ):
            return
        visible = set(scope.visible_names) | set(scope.var_types)
        if elem_cls := self._js_ts_array_elem_class_type(
            node.child_by_field_name("right"), ctx.module_qn, visible
        ):
            self._js_ts_write_binding(scope, nm, elem_cls)

    def _js_ts_visit_walk_node(
        self,
        stack: list[_JsWalkFrame],
        node: Node,
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> None:
        self._site_node = node
        node_type = node.type
        if node_type in ctx.lang_config.class_node_types:
            return
        if node_type in ctx.lang_config.function_node_types:
            if self._js_ts_owns_accessor_pass(node, ctx.module_qn):
                return
            next_tps = scope.type_params | self._js_ts_type_param_names(node)
            cb_params = self._js_ts_annotated_class_params(
                node, ctx.module_qn, next_tps
            )
            cleared = dict.fromkeys(scope.reassigned, "")
            next_types = {**scope.var_types, **cleared, **cb_params}
            next_ctx = scope.class_ctx if node_type == cs.TS_ARROW_FUNCTION else None
            cb_scope = _JsTsAccessorScope(
                var_types=next_types,
                type_params=next_tps,
                class_ctx=next_ctx,
            )
            for child in reversed(node.children):
                stack.append(_JsWalkNode(child, cb_scope))
            return
        if node_type in ("statement_block", "program"):
            self._js_ts_push_block_frames(stack, node, ctx, scope)
            return
        if self._js_ts_push_branch_or_expr_frames(stack, node, ctx, scope):
            return
        next_scope = self._js_ts_nested_scope(node, ctx, scope)
        if node_type == cs.TS_MEMBER_EXPRESSION:
            self._emit_js_ts_getter_read(node, ctx, next_scope)
        if node_type in (
            cs.TS_ASSIGNMENT_EXPRESSION,
            cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
            cs.TS_JS_UPDATE_EXPRESSION,
        ):
            stack.append(_JsAfterAssign(node, next_scope))
        for child in reversed(node.children):
            stack.append(_JsWalkNode(child, next_scope))

    def _walk_js_ts_accessor_roots(
        self,
        roots: list[Node],
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> None:
        stack: list[_JsWalkFrame] = [
            _JsWalkNode(root, scope) for root in reversed(roots)
        ]
        while stack:
            frame = stack.pop()
            if isinstance(frame, _JsWalkNode):
                self._js_ts_visit_walk_node(stack, frame.node, ctx, frame.scope)
            elif isinstance(frame, _JsWalkBranch):
                branch_scope = frame.scope._replace(
                    var_types=dict(frame.scope.var_types),
                    var_target=None,
                    enclosing_blocks=(),
                )
                self._js_ts_visit_walk_node(stack, frame.node, ctx, branch_scope)
            elif isinstance(frame, _JsAfterDecl):
                self._js_ts_apply_declarator_shadow(
                    frame.decl, frame.dctx, frame.block_types, frame.var_target
                )
            elif isinstance(frame, _JsAfterStmt):
                self._js_ts_update_block_types_after_stmt(
                    frame.stmt, frame.dctx, frame.block_types
                )
            elif isinstance(frame, _JsAfterAssign):
                visible = set(frame.scope.visible_names) | set(frame.scope.var_types)
                self._js_ts_apply_assignment_effect(
                    frame.expr,
                    ctx.module_qn,
                    visible,
                    frame.scope.var_types,
                    scope=frame.scope,
                )
            elif isinstance(frame, _JsClearNames):
                for nm in frame.names:
                    frame.var_types[nm] = ""
            else:
                self._js_ts_apply_branch_exit(frame.node, ctx, frame.scope)

    @_site_scoped
    def _ingest_js_ts_getter_reads(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        lang_config: LanguageSpec,
        *,
        include_root: bool = False,
    ) -> None:
        # Emit a REFERENCES edge (a read/write invokes the accessor but is not
        # a call, so the call graph stays invocation-only) for every
        # member_expression whose property resolves to a getter/setter ON THE
        # RECEIVER'S OWN CLASS, wherever it appears in the body (#984, #3888).
        # Every site is emitted (not deduplicated per caller) so multi-site
        # operations like `rename` see every read and write occurrence.
        registry = self._resolver.function_registry
        prop_names = registry.property_names() | registry.setter_names()
        if not prop_names:
            return
        function_types = lang_config.function_node_types
        class_types = lang_config.class_node_types
        enclosing, enclosing_tps = self._js_ts_enclosing_class_params(
            caller_node, module_qn, function_types, class_types
        )
        active_tps = enclosing_tps | self._js_ts_type_param_names(caller_node)
        own_params = self._js_ts_annotated_class_params(
            caller_node, module_qn, active_tps
        )
        base_types = {
            **enclosing,
            **own_params,
        }
        ctx = _JsTsAccessorWalkCtx(
            caller_spec=caller_spec,
            caller_qn=caller_spec[2],
            module_qn=module_qn,
            local_var_types=local_var_types,
            outer_names=set(enclosing) | set(own_params),
            lang_config=lang_config,
            prop_names=prop_names,
        )
        scope = _JsTsAccessorScope(
            var_types=base_types,
            type_params=active_tps,
            class_ctx=class_context,
        )
        roots = (
            [caller_node]
            if (include_root or caller_node.type == "program")
            else list(caller_node.children)
        )
        self._walk_js_ts_accessor_roots(roots, ctx, scope)

    def _emit_js_ts_accessor_targets(
        self,
        caller_spec: tuple[str, str, str],
        caller_qn: str | None,
        res_label: str,
        targets: list[str],
    ) -> None:
        self._resolution = (
            cs.EdgeResolution.OVERLOAD if len(targets) > 1 else cs.EdgeResolution.EXACT
        )
        for target_qn in targets:
            if target_qn != caller_qn:
                self._emit_rel(
                    caller_spec,
                    cs.RelationshipType.REFERENCES,
                    (res_label, cs.KEY_QUALIFIED_NAME, target_qn),
                )

    def _resolve_js_ts_accessor(
        self,
        node: Node,
        name: str,
        module_qn: str,
        scope: _JsTsAccessorScope,
    ) -> tuple[str, str, bool] | None:
        recv, cast_type = _peel_ts_getter_receiver(
            node.child_by_field_name(cs.FIELD_OBJECT)
        )
        if cast_type is None and recv is not None and recv.type == cs.TS_SUPER:
            if not scope.class_ctx or not self._js_this_binds_to_enclosing_class(node):
                return None
            resolved = self._resolver._resolve_inherited_method(scope.class_ctx, name)
            if resolved is None:
                return None
            return resolved[0], resolved[1], self._js_ts_is_static_context(node)
        target = self._js_ts_getter_read_class_qn(node, module_qn, scope)
        if target is None:
            return None
        class_qn, is_static = target
        resolved = self._resolver._try_resolve_method(class_qn, name)
        if resolved is None:
            return None
        registry = self._resolver.function_registry
        variants = registry.variants(resolved[1])
        if not any(registry.is_static(v) == is_static for v in variants):
            inherited = self._resolver._resolve_inherited_method(class_qn, name)
            if inherited is not None:
                return inherited[0], inherited[1], is_static
        return resolved[0], resolved[1], is_static

    def _emit_js_ts_getter_read(
        self,
        node: Node,
        ctx: _JsTsAccessorWalkCtx,
        scope: _JsTsAccessorScope,
    ) -> None:
        registry = self._resolver.function_registry
        prop = node.child_by_field_name(cs.FIELD_PROPERTY)
        if prop is None or (name := safe_decode_text(prop)) not in ctx.prop_names:
            return
        # Resolve the accessor on the receiver's class OR an ancestor (or the
        # base class alone for `super.prop`); emit only when the resolved
        # target has getter/setter variants on the matching static/instance side.
        resolved = self._resolve_js_ts_accessor(node, name, ctx.module_qn, scope)
        if resolved is None:
            return
        res_label, res_qn, is_static = resolved
        variants = registry.variants(res_qn)
        getters = [
            v
            for v in variants
            if registry.is_property(v) and registry.is_static(v) == is_static
        ]
        setters = [
            v
            for v in variants
            if registry.is_setter(v) and registry.is_static(v) == is_static
        ]
        if not getters and not setters:
            return
        reads, writes = self._js_ts_member_access_kind(node)
        if reads and getters:
            self._emit_js_ts_accessor_targets(
                ctx.caller_spec, ctx.caller_qn, res_label, getters
            )
        if writes and setters:
            self._emit_js_ts_accessor_targets(
                ctx.caller_spec, ctx.caller_qn, res_label, setters
            )

    def _ancestor_function_name(
        self, function_node: Node, lang_config: LanguageSpec
    ) -> str | None:
        if lang_config.language in _JS_TS_LANGUAGES and (
            bound := js_ts_utils.named_expression_binding(function_node)
        ):
            return bound
        name_node = function_node.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None:
            if name_node.text is None:
                return None
            return name_node.text.decode(cs.ENCODING_UTF8)
        # A JS/TS arrow-const ancestor (`getQueryString = () => {...}`) has no
        # `name` field (the name lives on the parent declarator), so it would be
        # dropped, flattening a nested callee's qn (request.encodePair instead
        # of request.getQueryString.encodePair). Recover the binding name the
        # definition pass used so the qns agree; else the callee's own
        # inline-arg/object callbacks never match and report dead.
        if lang_config.language in _JS_TS_LANGUAGES:
            return self._js_ts_arrow_binding_name(function_node) or None
        return None

    def _build_nested_qualified_name(
        self,
        func_node: Node,
        module_qn: str,
        func_name: str,
        lang_config: LanguageSpec,
    ) -> str | None:
        path_parts: list[str] = []
        current = func_node.parent

        if not isinstance(current, Node):
            logger.warning(
                ls.CALL_UNEXPECTED_PARENT, node=func_node, parent_type=type(current)
            )
            return None

        while current and current.type not in lang_config.module_node_types:
            if current.type in lang_config.function_node_types:
                part = self._ancestor_function_name(current, lang_config)
                if part is not None:
                    path_parts.append(part)
            elif current.type in lang_config.class_node_types:
                return None

            current = current.parent

        path_parts.reverse()
        if path_parts:
            return f"{module_qn}{cs.SEPARATOR_DOT}{cs.SEPARATOR_DOT.join(path_parts)}{cs.SEPARATOR_DOT}{func_name}"
        return f"{module_qn}{cs.SEPARATOR_DOT}{func_name}"

    def _js_ts_arrow_binding_name(self, func_node: Node) -> str | None:
        # Shared with the definition pass (function_ingest) so both derive the
        # SAME name for a name-bound arrow; divergence makes the caller qn a
        # phantom and the arrow's body callbacks report dead.
        return js_ts_utils.arrow_binding_name(func_node)

    def _attributable_func_nodes(
        self, func_nodes: list[Node], language: cs.SupportedLanguage, module_qn: str
    ) -> list[Node]:
        # The func nodes that will get their own caller node: named functions
        # plus arrows/function-expressions bound to a name. An anonymous arrow
        # passed directly as an argument (`hooks.tap(name, (x) => {...})`) has
        # neither, so the call loop skips it. Its calls must therefore NOT be
        # excluded from the enclosing named scope by _calls_owned_by; otherwise
        # they attribute to nothing and drop (webpack is saturated with this
        # callback pattern). Returning only attributable nodes as the exclusion
        # set lets an anonymous arrow's calls bubble up to the nearest named
        # function/method, matching where the oracle attributes them.
        if language == cs.SupportedLanguage.RUST:
            # A Rust closure (`expire.map(|_| state.next_expiration())`) is unnamed,
            # so the call loop skips it (no caller node); like JS/TS anon arrows its
            # calls must bubble to the enclosing fn/method (which holds the captured
            # locals' types) instead of being excluded and dropped. Named nested
            # `fn`s stay attributable and keep their own calls.
            return [n for n in func_nodes if n.type != cs.TS_RS_CLOSURE_EXPRESSION]
        if language == cs.SupportedLanguage.PHP:
            # Nor does a PHP closure: what `array_map(fn ($x) =>
            # $this->save($x), $xs)` calls is a call of the method it is in.
            return [n for n in func_nodes if n.type not in cs.PHP_CLOSURES]
        if language == cs.SupportedLanguage.JULIA:
            # An anonymous Julia arrow gets no caller node: its calls
            # bubble to the enclosing scope like JS/TS arrows.
            return [n for n in func_nodes if self._julia_caller_name(n, module_qn)]
        if language not in _JS_TS_LANGUAGES:
            return func_nodes
        # A nameless function expression the definition pass registered under
        # a name (`x: function () {}` in an object literal, `this.h = function
        # () {}`) gets its own caller pass, so it must own its calls too, or
        # the enclosing function keeps a second copy of every edge.
        return [
            n
            for n in func_nodes
            if self._get_node_name(n)
            or self._js_ts_arrow_binding_name(n)
            or (
                (recorded := self._recorded_caller(n, module_qn)) is not None
                and recorded.is_named
            )
        ]

    def _is_unowned_js_scope(self, node: Node, module_qn: str) -> bool:
        # An anonymous arrow/function/generator expression that gets no caller
        # node of its own (no name, no binding name): a `.map()`/`cell`/
        # forwardRef callback. Its calls bubble up to the enclosing named
        # scope (_attributable_func_nodes), and so must its JSX references:
        # the enclosing JSX walk continues through it.
        if node.type not in (
            cs.TS_ARROW_FUNCTION,
            cs.TS_FUNCTION_EXPRESSION,
            cs.TS_GENERATOR_FUNCTION,
        ):
            return False
        if self._get_node_name(node) or self._js_ts_arrow_binding_name(node):
            return False
        # A nameless FUNCTION EXPRESSION the definition pass registered under
        # a name (`x: function () {}`) has neither, but IS a node with its own
        # walk, so a reference inside it belongs to that node alone. Without
        # this the enclosing scope emitted a second copy of every REFERENCES
        # edge (issue #1932).
        #
        # Deliberately NOT extended to arrows, and the reason is narrower
        # than it looks. An arrow that is an object value in a config array
        # (`{ cell: ({row}) => <CopyId/> }`, TanStack columns) is registered
        # under its key too, so owning it would MOVE the edge to `cols.cell`
        # rather than drop it -- the component stays reachable either way.
        # What it would break is the edge's SOURCE, which
        # test_jsx_component_in_config_callback_is_referenced asserts is the
        # module. Changing that is a behaviour change for consumers, so
        # arrows keep bubbling here.
        #
        # A generator expression has no such consumer and duplicates exactly
        # as a function expression does, so it is included.
        #
        # All three types are identical on both underlying signals
        # (_attributable_func_nodes says unattributable, the recorded name
        # says is_named), so this split is an enumeration, not a property.
        if node.type not in (
            cs.TS_FUNCTION_EXPRESSION,
            cs.TS_GENERATOR_FUNCTION,
        ):
            return True
        recorded = self._recorded_caller(node, module_qn)
        return recorded is None or not recorded.is_named

    def forget_callable_flow(self, file_path: Path) -> None:
        # A deleted file is never re-walked, so nothing else replaces its
        # records; left in place they keep emitting its call sites' edges,
        # and keep its construction sites binding callable fields.
        # Its callers' parameter lists go with them: a re-walk overwrites
        # each, but nothing removes one, so a deleted file's stayed for the
        # updater's life, read for any record still naming its callers
        # (issue #3787).
        flow = self._callable_flow.pop(file_path, None)
        self._field_call_names.pop(file_path, None)
        self._ctor_classes_by_file.pop(file_path, None)
        for qn in flow.param_callers if flow is not None else ():
            self._flow_param_names.pop(qn, None)

    def reset_callable_flow(self) -> None:
        # For a pass that re-walks every file: records of a file deleted
        # since the last pass would otherwise outlive it.
        self._callable_flow.clear()
        self._field_call_names.clear()
        self._ctor_classes_by_file.clear()

    def raw_field_sites_for(self, file_path: Path) -> list[tuple[str, int | str]]:
        """Raw `(class_qn, key)` construction sites recorded in `file_path`."""
        flow = self._callable_flow.get(file_path)
        registry = self._resolver.function_registry
        return [
            (arg.callee_qn, arg.keyword or arg.position)
            for arg in (flow.args if flow is not None else ())
            if registry.get(arg.callee_qn) == cs.NodeLabel.CLASS
        ]

    def field_call_names_for(self, file_path: Path) -> set[str]:
        return set(self._field_call_names.get(file_path, ()))

    def ctor_classes_for(self, file_path: Path) -> set[str]:
        return set(self._ctor_classes_by_file.get(file_path, ()))

    def ctor_class_details(
        self, class_qn: str
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...], tuple[str, ...]]:
        return (
            self._resolver.ctor_params_for(class_qn),
            self._resolver.ctor_param_attrs_for(class_qn),
            tuple(self._resolver.class_inheritance.get(class_qn, ())),
        )

    def reset_js_receiver_bindings(self) -> None:
        # Despite the historical name this clears ALL per-run JS call-pass
        # state: the receiver-binding index, the symbol index, and the
        # prototype-evidence memo. A reused updater's next pass re-parses
        # files and must rebuild each from the fresh trees.
        self._pointer_calls = PointerCalls(self._c_include_closure)
        self._js_file_receiver_bindings.clear()
        self.js_symbol_constants.clear()
        self._js_symbol_assignments.clear()
        self.js_symbol_member_types.clear()
        self._js_proto_evidence_cache.clear()

    def collect_js_symbol_bindings(
        self,
        file_path: Path,
        root_node: Node,
        language: cs.SupportedLanguage,
    ) -> None:
        # Pre-pass for symbol-keyed member dispatch (issue #989): one walk
        # per JS/TS file collecting (a) symbol CONSTANT definitions
        # (`kX = Symbol('...')` declarators, `kX: Symbol('...')` pairs) and
        # (b) raw symbol-keyed installations (`{ [kX]: value }` pairs,
        # `obj[kX] = value` assignments) with the value's class resolved
        # immediately (strings only). Whether a key actually names a symbol
        # constant is judged in finalize, once every file's constants are in.
        if language not in _JS_TS_LANGUAGES:
            return
        try:
            module_qn = self._module_qn(
                file_path, cached_relative_path(file_path, self.repo_path)
            )
        except ValueError:
            return
        try:
            stack: list[Node] = [root_node]
            while stack:
                node = stack.pop()
                if node.type == cs.TS_VARIABLE_DECLARATOR:
                    self._collect_symbol_declarator(node, module_qn)
                elif node.type in (
                    cs.TS_PAIR,
                    cs.TS_PUBLIC_FIELD_DEFINITION,
                    cs.TS_JS_FIELD_DEFINITION,
                ):
                    self._collect_symbol_pair(node, module_qn)
                elif node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
                    self._collect_symbol_subscript_assignment(node, module_qn)
                stack.extend(node.children)
        except Exception as e:
            self.failed_call_files.add(file_path)
            logger.error(ls.CALL_PROCESSING_FAILED, path=file_path, error=e)

    @staticmethod
    def _js_is_symbol_mint(value: Node | None) -> bool:
        # `Symbol('x')` or `Symbol.for('x')`.
        if value is None or value.type != cs.TS_CALL_EXPRESSION:
            return False
        func = value.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None:
            return False
        if func.type == cs.TS_IDENTIFIER:
            return safe_decode_text(func) == cs.JS_SYMBOL_GLOBAL
        if func.type == cs.TS_MEMBER_EXPRESSION:
            obj = func.child_by_field_name(cs.FIELD_OBJECT)
            return (
                obj is not None
                and obj.type == cs.TS_IDENTIFIER
                and safe_decode_text(obj) == cs.JS_SYMBOL_GLOBAL
            )
        return False

    @staticmethod
    def _js_inside_callable(node: Node) -> bool:
        current = node.parent
        while current is not None:
            if current.type in cs.JS_TS_FUNCTION_NODES:
                return True
            current = current.parent
        return False

    def _collect_symbol_declarator(self, node: Node, module_qn: str) -> None:
        # Only a MODULE-scoped binding mints a shared symbol constant; a
        # function-local `k = Symbol(...)` is a local value whose name must
        # not hijack same-spelled reads elsewhere in the module.
        target = node.child_by_field_name(cs.FIELD_NAME)
        if (
            target is not None
            and target.type == cs.TS_IDENTIFIER
            and self._js_is_symbol_mint(node.child_by_field_name(cs.FIELD_VALUE))
            and not self._js_inside_callable(node)
            and (name := safe_decode_text(target))
        ):
            self.js_symbol_constants.add(f"{module_qn}{cs.SEPARATOR_DOT}{name}")

    def _collect_symbol_pair(self, node: Node, module_qn: str) -> None:
        # An object-literal pair OR a class field: the key sits in `key`,
        # `name` (TS field) or `property` (JS field), the value in `value`.
        key = (
            node.child_by_field_name(cs.FIELD_KEY)
            or node.child_by_field_name(cs.FIELD_NAME)
            or node.child_by_field_name(cs.FIELD_PROPERTY)
        )
        value = node.child_by_field_name(cs.FIELD_VALUE)
        if key is None or value is None:
            return
        if key.type == cs.TS_PROPERTY_IDENTIFIER and self._js_is_symbol_mint(value):
            if not self._js_inside_callable(node) and (name := safe_decode_text(key)):
                self.js_symbol_constants.add(f"{module_qn}{cs.SEPARATOR_DOT}{name}")
            return
        if key.type == cs.TS_JS_COMPUTED_PROPERTY_NAME:
            self._collect_computed_symbol_pair(key, value, module_qn)

    def _collect_computed_symbol_pair(
        self, key: Node, value: Node, module_qn: str
    ) -> None:
        # `[kSym]: new Impl()` installs a class under a symbol key.
        index = next((c for c in key.named_children if c.type != cs.TS_COMMENT), None)
        if (
            index is not None
            and index.type == cs.TS_IDENTIFIER
            and (sym_name := safe_decode_text(index))
            and (class_qn := self._js_symbol_value_class_qn(value, module_qn))
        ):
            self._js_symbol_assignments.append((module_qn, sym_name, class_qn))

    def _collect_symbol_subscript_assignment(self, node: Node, module_qn: str) -> None:
        left = node.child_by_field_name(cs.FIELD_LEFT)
        value = node.child_by_field_name(cs.TS_FIELD_RIGHT)
        if left is None or value is None or left.type != cs.TS_SUBSCRIPT_EXPRESSION:
            return
        index = left.child_by_field_name(cs.TS_FIELD_INDEX)
        if (
            index is not None
            and index.type == cs.TS_IDENTIFIER
            and (sym_name := safe_decode_text(index))
            and (class_qn := self._js_symbol_value_class_qn(value, module_qn))
        ):
            self._js_symbol_assignments.append((module_qn, sym_name, class_qn))

    def _js_symbol_value_class_qn(self, value: Node, module_qn: str) -> str | None:
        # Resolve the INSTALLED value to a class qn, entirely at sweep time
        # so only strings are kept.
        return self._js_value_type_class_qn(value, module_qn, depth=0)

    def _js_value_type_class_qn(
        self, value: Node | None, module_qn: str, depth: int
    ) -> str | None:
        # Type a VALUE expression to a registered class qn: a direct
        # construction, a factory call (bare, member/static, or one whose
        # returned OBJECT the caller destructures), or an identifier chased
        # to its declarator. Depth-capped: each hop crosses at most one
        # binding or one function return.
        if value is None or depth > 3:
            return None
        node_type = value.type
        if (
            node_type == cs.TS_PARENTHESIZED_EXPRESSION
            or node_type in cs.TS_CAST_WRAPPER_TYPES
        ):
            inner = next(
                (c for c in value.named_children if c.type != cs.TS_COMMENT), None
            )
            return self._js_value_type_class_qn(inner, module_qn, depth)
        if node_type == cs.TS_NEW_EXPRESSION:
            return self._js_constructed_class_qn(value, module_qn)
        if node_type == cs.TS_IDENTIFIER:
            return self._js_identifier_class_qn(value, module_qn, depth)
        if node_type == cs.TS_CALL_EXPRESSION:
            return self._js_call_result_class_qn(value, module_qn)
        return None

    def _js_constructed_class_qn(self, value: Node, module_qn: str) -> str | None:
        binding = self._resolver.import_processor.ts_bindings.call(module_qn, value)
        if binding is not None:
            if binding.target is None:
                return None
            if binding.target[0] == cs.NodeLabel.CLASS:
                return binding.target[1]
        ctor = js_ts_utils.extract_constructor_name(value)
        js = self._resolver.type_inference.js_type_inference
        if not ctor or js._js_bound_by_enclosing_callable(value, ctor, None):
            return None
        return self._js_registered_class(
            ctor, module_qn, allow_constructor_function=True
        )

    def _js_registered_class(
        self, name: str, module_qn: str, allow_constructor_function: bool = False
    ) -> str | None:
        # allow_constructor_function: a `new X(...)` target may be an
        # old-style CONSTRUCTOR FUNCTION with prototype methods (fastify's
        # ContentTypeParser), registered as Function; accepting it lets its
        # prototype methods resolve. Never allowed for name hints, where a
        # function qn is a factory, not a type.
        registry = self._resolver.function_registry
        candidates = [name, *self._js_name_candidates(name, module_qn)]
        if allow_constructor_function:
            imports = self._resolver.import_processor
            if imported := imports.import_mapping.get(module_qn, {}).get(name):
                constructor = imports.follow_js_whole_export(
                    imported,
                    self._resolver.type_inference.module_qn_to_file_path,
                    registry,
                ) or self._resolver._follow_reexports(imported)
                if registry.get(constructor) == NodeType.FUNCTION:
                    candidates.insert(0, constructor)
        for candidate in candidates:
            if candidate not in registry:
                continue
            node_type = registry[candidate]
            if node_type == NodeType.CLASS:
                return candidate
            if (
                allow_constructor_function
                and node_type == NodeType.FUNCTION
                and self._js_has_prototype_members(candidate)
            ):
                return candidate
        return None

    def _js_member_is_exposed(self, class_qn: str, method: str) -> bool:
        # A CLASS's registry members are its real methods. A CONSTRUCTOR
        # FUNCTION shares its `module.fn.name` namespace with its NESTED
        # private helpers, so each member needs its own
        # `Fn.prototype.<method> = ...` evidence before the qn may be
        # treated as callable from outside.
        registry = self._resolver.function_registry
        if class_qn in registry and registry[class_qn] == NodeType.CLASS:
            return True
        return self._js_has_prototype_members(class_qn, member=method)

    def _js_has_prototype_members(self, fn_qn: str, member: str | None = None) -> bool:
        cache_key = (fn_qn, member)
        if cache_key in self._js_proto_evidence_cache:
            return self._js_proto_evidence_cache[cache_key]
        result = self._js_scan_prototype_members(fn_qn, member)
        self._js_proto_evidence_cache[cache_key] = result
        return result

    def _js_scan_prototype_members(self, fn_qn: str, member: str | None = None) -> bool:
        # Constructor EVIDENCE: at least one `Fn.prototype.x = ...` in the
        # function's module (any member), or, when `member` is given, an
        # assignment for that SPECIFIC member. Without it, `module.fn.name`
        # registry entries under the function are its NESTED helpers, not
        # methods, and accepting them would manufacture edges.
        if member is None and self._resolver.class_inheritance.get(fn_qn):
            return True
        members = self._resolver.type_inference.js_prototype_members(fn_qn)
        return bool(members) if member is None else member in members

    def _js_name_candidates(self, name: str, module_qn: str) -> list[str]:
        # The qns a bare name may denote: the imported member, the imported
        # MODULE's same-named export (`const P = require('./p.js')` where
        # p.js exports its constructor), or the module-local binding.
        candidates: list[str] = []
        import_map = self._resolver.import_processor.import_mapping.get(module_qn)
        if import_map is not None and name in import_map:
            imported = import_map[name]
            candidates.append(imported)
            if not imported.endswith(f"{cs.SEPARATOR_DOT}{name}"):
                candidates.append(f"{imported}{cs.SEPARATOR_DOT}{name}")
        candidates.append(f"{module_qn}{cs.SEPARATOR_DOT}{name}")
        return candidates

    def _js_identifier_class_qn(
        self, ident: Node, module_qn: str, depth: int
    ) -> str | None:
        # Chase the identifier to the INTRODUCTION it actually reads: every
        # binding of the name visible from this position (parameters, catch
        # and loop bindings, lexical and var declarators) is collected with
        # the byte span of the scope it governs, and the innermost enclosing
        # one wins. A parameter or other opaque introduction is statically
        # unknowable and refuses; name-match-anywhere resolution leaks (the
        # #988 lesson) and is never used.
        name = safe_decode_text(ident)
        if not name:
            return None
        intro = self._js_innermost_introduction(ident, name)
        if intro is None:
            return None
        kind, value = intro
        return self._js_introduction_class_qn(kind, value, name, module_qn, depth)

    def _js_innermost_introduction(
        self,
        ident: Node,
        name: str,
        ctx: _CallScanContext | _JsValueContext | None = None,
    ) -> tuple[str, Node | None] | None:
        # The (kind, value) of the introduction of `name` that `ident` reads.
        # Scopes are visited innermost first and the first one introducing
        # the name around `ident` decides: an outer scope's introductions
        # span all of the inner scope, so they can never be the innermost,
        # and the module's introductions are read only for a module-level name.
        pos = ident.start_byte
        scope = ident.parent
        while scope is not None:
            if scope.type in _JS_BINDING_SCOPES or scope.parent is None:
                intros = _js_scope_introductions(scope).get(name, ())
                decided, intro = _js_innermost_enclosing(intros, pos)
                if decided:
                    # The type map holds no captured local that the caller or
                    # a sibling may write, nor one it could not type. An outer
                    # initializer must not resurrect the first.
                    if (
                        isinstance(ctx, _CallScanContext)
                        and scope.type in cs.JS_TS_FUNCTION_NODES
                        and scope.start_byte < ctx.caller_node.start_byte
                        and name not in (ctx.local_var_types or {})
                        and intro is not None
                        and intro[0] == _JS_DECL_PLAIN
                        and intro[1] is not None
                        and self._js_may_be_rewritten(ident, name, intro[1])
                    ):
                        return None
                    return intro
            if _js_expression_names_itself(scope, name):
                return _JS_DECL_OPAQUE, None
            scope = scope.parent
        return None

    def _js_introduction_class_qn(
        self, kind: str, value: Node | None, name: str, module_qn: str, depth: int
    ) -> str | None:
        if kind == _JS_DECL_PLAIN:
            return self._js_value_type_class_qn(value, module_qn, depth + 1)
        if kind == _JS_DECL_DESTRUCTURED and value is not None:
            return self._js_destructured_return_class(value, name, module_qn, depth + 1)
        return None

    def _js_factory_is_shadowed(self, site: Node, name: str) -> bool:
        js = self._resolver.type_inference.js_type_inference
        if js._js_bound_by_enclosing_callable(site, name, None):
            return True
        if js_ts_utils.enclosing_value_declaration(site, name) is not None:
            return True
        root = site
        while root.parent is not None:
            root = root.parent
        pos = site.start_byte
        return any(
            start <= pos < end and (start, end) != (root.start_byte, root.end_byte)
            for start, end, _kind, _value in _js_scope_introductions(root).get(name, ())
        )

    def _js_call_result_class_qn(self, call: Node, module_qn: str) -> str | None:
        func = call.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None:
            return None
        if func.type == cs.TS_IDENTIFIER:
            fn_name = safe_decode_text(func)
            if not fn_name or self._js_factory_is_shadowed(func, fn_name):
                return None
            imports = self._resolver.import_processor
            if imported := imports.import_mapping.get(module_qn, {}).get(fn_name):
                paths = self._resolver.type_inference.module_qn_to_file_path
                factory = imports.follow_js_reexports(
                    imported, paths, self._resolver.function_registry
                )
                if (
                    self._resolver.function_registry.get(factory)
                    == cs.NodeLabel.FUNCTION
                ):
                    return self._js_imported_factory_class(
                        func, fn_name, factory, module_qn
                    )
            return self._js_factory_return_class(
                self._js_symbol_name_qn(fn_name, module_qn)
            )
        if func.type == cs.TS_MEMBER_EXPRESSION:
            return self._js_member_call_result_class(func, module_qn)
        return None

    def _js_imported_factory_class(
        self, site: Node, name: str, factory: str, module_qn: str
    ) -> str | None:
        js = self._resolver.type_inference.js_type_inference
        if js._js_bound_by_enclosing_callable(
            site, name, self._resolver._module_language(module_qn)
        ):
            return None
        return self._resolver._js_return_class(
            factory, False
        ) or self._js_factory_return_class(factory)

    def _js_member_call_result_class(self, func: Node, module_qn: str) -> str | None:
        obj = func.child_by_field_name(cs.FIELD_OBJECT)
        prop = func.child_by_field_name(cs.FIELD_PROPERTY)
        if (
            obj is None
            or prop is None
            or obj.type != cs.TS_IDENTIFIER
            or not (owner := safe_decode_text(obj))
            or not (method := safe_decode_text(prop))
        ):
            return None
        js = self._resolver.type_inference.js_type_inference
        imports = self._resolver.import_processor
        target = imports.import_mapping.get(module_qn, {}).get(owner)
        paths = self._resolver.type_inference.module_qn_to_file_path
        if target and target in paths:
            registry = self._resolver.function_registry
            factory = imports.follow_js_reexports(
                f"{target}{cs.SEPARATOR_DOT}{method}", paths, registry
            )
            if registry.get(factory) == cs.NodeLabel.FUNCTION:
                return self._js_imported_factory_class(obj, owner, factory, module_qn)
        hint = js._infer_js_method_return_type(
            f"{owner}{cs.SEPARATOR_DOT}{method}", module_qn
        )
        if hint and (resolved := self._js_registered_class(hint, module_qn)):
            return resolved
        # A static assigned OUTSIDE the class body (`C.build = build`;
        # fastify's SchemaController.buildSchemaController) is invisible
        # to the class-body method finder. Only a VERIFIED assignment in
        # the class's module may redirect; a same-named free function
        # alone must not (it can be unrelated).
        class_qn = js._resolve_js_class_name(owner, module_qn)
        if class_qn is None:
            return None
        assigned = self._js_static_assigned_factory(class_qn, method)
        if assigned is None:
            return None
        class_module = class_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        if assigned.type == cs.TS_IDENTIFIER:
            fn_name = safe_decode_text(assigned)
            if not fn_name:
                return None
            return self._js_factory_return_class(
                f"{class_module}{cs.SEPARATOR_DOT}{fn_name}"
            )
        if assigned.type in cs.JS_TS_FUNCTION_NODES:
            return self._js_function_return_class(
                assigned,
                f"{class_module}{cs.SEPARATOR_DOT}{method}",
                class_module,
            )
        return None

    def _js_static_assigned_factory(self, class_qn: str, method: str) -> Node | None:
        # The right-hand side of `ClassLeaf.method = ...` in the class's
        # module, or None when no such assignment exists.
        class_module, _, class_leaf = class_qn.rpartition(cs.SEPARATOR_DOT)
        type_inference = self._resolver.type_inference
        file_path = type_inference.module_qn_to_file_path.get(class_module)
        if file_path is None or not (entry := type_inference.ast_cache.load(file_path)):
            return None
        root_node, _language = entry
        stack: list[Node] = [root_node]
        while stack:
            node = stack.pop()
            if node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
                left = node.child_by_field_name(cs.FIELD_LEFT)
                if (
                    left is not None
                    and left.type == cs.TS_MEMBER_EXPRESSION
                    and (obj := left.child_by_field_name(cs.FIELD_OBJECT)) is not None
                    and obj.type == cs.TS_IDENTIFIER
                    and safe_decode_text(obj) == class_leaf
                    and (prop := left.child_by_field_name(cs.FIELD_PROPERTY))
                    is not None
                    and safe_decode_text(prop) == method
                ):
                    return node.child_by_field_name(cs.TS_FIELD_RIGHT)
            stack.extend(node.children)
        return None

    def _js_module_binding(self, module_qn: str, name: str) -> str | None:
        imports = self._resolver.import_processor
        imported = imports.import_mapping.get(module_qn, {}).get(name)
        if imported is None:
            return f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        if imports.binds_js_whole_module(module_qn, name):
            return None
        return imports.follow_js_reexports(
            imported,
            self._resolver.type_inference.module_qn_to_file_path,
            self._resolver.function_registry,
        )

    def _js_module_factory(
        self, ctx: _CallScanContext, call: Node, name: str
    ) -> str | None:
        if (
            call.type != cs.TS_CALL_EXPRESSION
            or not (callee := call.child_by_field_name(cs.FIELD_FUNCTION))
            or callee.type != cs.TS_IDENTIFIER
            or not (binding := self._js_module_binding(ctx.module_qn, name))
        ):
            return None
        module, _, local = binding.rpartition(cs.SEPARATOR_DOT)
        inference = self._resolver.type_inference
        if module not in self._js_factory_constants:
            path = inference.module_qn_to_file_path.get(module)
            entry = inference.ast_cache.load(path) if path is not None else None
            self._js_factory_constants[module] = (
                module_factory_constants(entry[0]) if entry else {}
            )
        factory = self._js_factory_constants[module].get(local)
        if not factory or inference.js_type_inference._js_bound_by_enclosing_scope(
            call, name, ctx.language
        ):
            return None
        # Only first-party factories have a body to inspect. Keep existing
        # handling of loaders such as `const f = require("./f")`.
        qn = self._js_module_binding(module, factory)
        if qn and self._resolver.function_registry.get(qn) == NodeType.FUNCTION:
            return qn
        return None

    def _js_factory_return_function(self, factory: str) -> tuple[str, str] | None:
        registry = self._resolver.function_registry
        if factory not in self._js_factory_functions:
            node = self._js_function_node_by_qn(factory)
            self._js_factory_functions[factory] = (
                returned_local_function(node)
                if node is not None
                and js_ts_utils.declaring_block(node) is None
                and not _js_module_binding_rewritten(node, factory)
                else None
            )
        if name := self._js_factory_functions[factory]:
            target = f"{factory}{cs.SEPARATOR_DOT}{name}"
            if registry.get(target) == NodeType.FUNCTION:
                return NodeType.FUNCTION, target
        return None

    def _js_factory_return_class(self, fn_qn: str | None) -> str | None:
        # Once per factory per pass: every call-result receiver a factory
        # types asked again, re-reading its returns each time (issue #2453).
        # The answer depends on the registry and the parsed trees only, and
        # `reset_resolution_caches` drops it when either may have changed.
        if fn_qn is None:
            return None
        memo = self._js_factory_classes
        if fn_qn not in memo:
            memo[fn_qn] = self._js_read_factory_return_class(fn_qn)
        return memo[fn_qn]

    def _js_read_factory_return_class(self, fn_qn: str) -> str | None:
        registry = self._resolver.function_registry
        if fn_qn not in registry:
            return None
        fn_node = self._js_function_node_by_qn(fn_qn)
        if fn_node is None:
            return None
        factory_module = fn_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        return self._js_function_return_class(fn_node, fn_qn, factory_module)

    def _js_function_return_class(
        self, fn_node: Node, fn_qn: str, factory_module: str
    ) -> str | None:
        if fn_node.type in (
            cs.TS_GENERATOR_FUNCTION,
            cs.TS_GENERATOR_FUNCTION_DECLARATION,
        ) or any(child.type == cs.TS_JS_ASYNC_KEYWORD for child in fn_node.children):
            return None
        decided, direct = self._js_direct_return_class(fn_node, factory_module)
        if decided:
            return direct
        js = self._resolver.type_inference.js_type_inference
        returned = js._analyze_return_statements(fn_node, fn_qn, factory_module)
        if returned is None:
            return None
        return self._js_registered_class(returned, factory_module)

    def _js_destructured_return_class(
        self, call_value: Node, prop_name: str, module_qn: str, depth: int
    ) -> str | None:
        # `const { name } = f(...)`: the binding's type is the type of the
        # `name` property in f's returned object literal.
        if depth > 3 or call_value.type != cs.TS_CALL_EXPRESSION:
            return None
        func = call_value.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None or func.type != cs.TS_IDENTIFIER:
            return None
        fn_name = safe_decode_text(func)
        if not fn_name or self._js_factory_is_shadowed(func, fn_name):
            return None
        fn_qn = self._js_symbol_name_qn(fn_name, module_qn)
        registry = self._resolver.function_registry
        if fn_qn is None or fn_qn not in registry:
            return None
        fn_node = self._js_function_node_by_qn(fn_qn)
        if fn_node is None:
            return None
        factory_module = fn_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        # Every returned object contributes its `name` property's class;
        # divergent returns are ambiguous and refuse (never guess one path).
        candidates: set[str | None] = set()
        for obj in self._js_own_returned_objects(fn_node):
            candidates.add(
                self._js_returned_object_property_class(
                    obj, prop_name, factory_module, depth
                )
            )
        candidates.discard(None)
        if len(candidates) == 1:
            return candidates.pop()
        return None

    def _js_returned_object_property_class(
        self, obj: Node, prop_name: str, factory_module: str, depth: int
    ) -> str | None:
        for child in obj.named_children:
            if child.type == cs.TS_PAIR:
                key = child.child_by_field_name(cs.FIELD_KEY)
                if (
                    key is not None
                    and key.type == cs.TS_PROPERTY_IDENTIFIER
                    and safe_decode_text(key) == prop_name
                ):
                    return self._js_value_type_class_qn(
                        child.child_by_field_name(cs.FIELD_VALUE),
                        factory_module,
                        depth + 1,
                    )
            elif (
                child.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER
                and safe_decode_text(child) == prop_name
            ):
                return self._js_identifier_class_qn(child, factory_module, depth + 1)
        return None

    @staticmethod
    def _js_own_returned_objects(fn_node: Node) -> list[Node]:
        objects: list[Node] = []
        stack: list[Node] = list(fn_node.children)
        while stack:
            node = stack.pop()
            if node.type in cs.JS_TS_FUNCTION_NODES:
                continue
            if node.type == cs.TS_RETURN_STATEMENT:
                for child in node.named_children:
                    if child.type == cs.TS_OBJECT:
                        objects.append(child)
            stack.extend(node.children)
        return objects

    @staticmethod
    def _js_own_return_expressions(fn_node: Node) -> list[Node]:
        body = fn_node.child_by_field_name(cs.FIELD_BODY)
        if body is not None and body.type == cs.TS_NEW_EXPRESSION:
            return [body]
        returns: list[Node] = []
        stack: list[Node] = list(fn_node.children)
        while stack:
            node = stack.pop()
            if node.type in cs.JS_TS_FUNCTION_NODES:
                # A nested callable's returns are its own.
                continue
            if node.type == cs.TS_RETURN_STATEMENT:
                returns.extend(node.named_children)
            stack.extend(node.children)
        return returns

    def _js_new_expr_class(self, expr: Node, factory_module: str) -> str | None:
        ctor_node = expr.child_by_field_name(cs.FIELD_CONSTRUCTOR)
        ctor_name = js_ts_utils.extract_constructor_name(expr)
        if not ctor_name:
            return None
        if (
            ctor_node is not None
            and ctor_node.type == cs.TS_IDENTIFIER
            and self._js_factory_is_shadowed(ctor_node, ctor_name)
        ):
            return None
        return self._js_value_type_class_qn(expr, factory_module, 0)

    def _js_direct_return_class(
        self, fn_node: Node, factory_module: str
    ) -> tuple[bool, str | None]:
        classes: set[str] = set()
        saw_new = False
        has_other = False
        for expr in self._js_own_return_expressions(fn_node):
            if expr.type in (cs.TS_JS_NULL, cs.TS_JS_UNDEFINED):
                continue
            if expr.type != cs.TS_NEW_EXPRESSION:
                has_other = True
                continue
            saw_new = True
            resolved = self._js_new_expr_class(expr, factory_module)
            if resolved is None:
                return True, None
            classes.add(resolved)
        if not saw_new:
            return False, None
        if has_other or len(classes) != 1:
            return True, None
        return True, next(iter(classes))

    def _js_function_node_by_qn(self, fn_qn: str) -> Node | None:
        # Locate a top-level FUNCTION's definition node from its qn (the
        # class.method finder cannot: it splits qns as module.Class.method).
        module_qn, _, fn_name = fn_qn.rpartition(cs.SEPARATOR_DOT)
        type_inference = self._resolver.type_inference
        file_path = type_inference.module_qn_to_file_path.get(module_qn)
        if file_path is None or not (entry := type_inference.ast_cache.load(file_path)):
            return None
        root_node, _language = entry
        return _js_named_functions(root_node).get(fn_name)

    def _js_symbol_name_qn(self, name: str, module_qn: str) -> str | None:
        # The qn a bare name denotes in this module: the imported member's qn
        # when the name is imported, else the module-local qn.
        imports = self._resolver.import_processor
        import_map = imports.import_mapping.get(module_qn)
        if import_map is not None and name in import_map:
            imported = import_map[name]
            if not imports.binds_js_whole_module(module_qn, name):
                return self._resolver._follow_reexports(imported)
            if imported.endswith(f"{cs.SEPARATOR_DOT}{name}"):
                return imported
            return f"{imported}{cs.SEPARATOR_DOT}{name}"
        return f"{module_qn}{cs.SEPARATOR_DOT}{name}"

    def finalize_js_symbol_bindings(self) -> None:
        # Keep only installations whose key resolves to a REGISTERED symbol
        # constant: an arbitrary computed key (`obj[i]`) must never join the
        # index, or unrelated subscript reads would type by it.
        for module_qn, sym_name, class_qn in self._js_symbol_assignments:
            sym_qn = self._js_symbol_name_qn(sym_name, module_qn)
            if sym_qn is not None and sym_qn in self.js_symbol_constants:
                self.js_symbol_member_types.setdefault(sym_qn, set()).add(class_qn)
        self._js_symbol_assignments.clear()

    def _js_symbol_member_targets(
        self, call_node: Node, module_qn: str
    ) -> tuple[list[tuple[str, str]], bool] | None:
        # `recv[kSym].method(...)` where kSym resolves to a symbol constant
        # with recorded installations: exactly ONE installed class binds the
        # call (unique=True, CALLS); several installed classes are a sound
        # candidate set (unique=False, the caller references each class's
        # matching method so liveness holds without guessing). Returns None
        # for every other shape, leaving the generic path untouched. The
        # bare-name trie fallback is SUPPRESSED for the recognised shapes:
        # the issue #989 receiver is statically unknowable by name and the
        # trie falsely revives same-named methods on unrelated classes.
        parts = _js_symbol_member_call_parts(call_node)
        if parts is None:
            return None
        sym_name, method = parts
        sym_qn = self._js_symbol_name_qn(sym_name, module_qn)
        if sym_qn is None or sym_qn not in self.js_symbol_constants:
            return None
        # The shape is recognised from here on: a symbol-keyed receiver is
        # never resolvable by NAME, so the generic path (whose trie fallback
        # guesses one same-named method) is suppressed. With typed
        # installations the index provides the targets; without any, the
        # site degrades to REFERENCES over EVERY method of that name, so
        # liveness survives while no wrong-class CALLS is fabricated.
        registry = self._resolver.function_registry
        classes = self.js_symbol_member_types.get(sym_qn)
        if classes:
            targets: list[tuple[str, str]] = [
                (registry[method_qn], method_qn)
                for class_qn in sorted(classes)
                if (method_qn := f"{class_qn}{cs.SEPARATOR_DOT}{method}") in registry
                and self._js_member_is_exposed(class_qn, method)
            ]
            return targets, len(classes) == 1
        name_matches = self._resolver.type_inference.simple_name_lookup.get(
            method, set()
        )
        fan: list[tuple[str, str]] = [
            (registry[qn], qn)
            for qn in sorted(name_matches)
            if qn in registry and registry[qn] in (NodeType.FUNCTION, NodeType.METHOD)
        ]
        return fan, False

    def _js_fn_call_receiver_binding(
        self, call_node: Node, module_qn: str
    ) -> FunctionLocation | None:
        # For `fn.call(...)` / `fn.apply(...)` (only: `.bind` produces a value
        # without invoking), peel casts/parens off the receiver and, when it is
        # a bare identifier, resolve what that identifier DENOTES at this site
        # by lexical scoping. `.bind`-style member receivers and computed
        # receivers never qualify.
        fn_child = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if fn_child is None or fn_child.type != cs.TS_MEMBER_EXPRESSION:
            return None
        prop = fn_child.child_by_field_name(cs.FIELD_PROPERTY)
        if prop is None or safe_decode_text(prop) not in (
            cs.JS_METHOD_CALL,
            cs.JS_METHOD_APPLY,
        ):
            return None
        obj = fn_child.child_by_field_name(cs.FIELD_OBJECT)
        if obj is None:
            return None
        obj = self._unwrap_ts_value(obj)
        if obj.type != cs.TS_IDENTIFIER:
            return None
        name = safe_decode_text(obj)
        if not name:
            return None
        return self._js_lexical_function_binding(call_node, name, module_qn)

    def _js_lexical_function_binding(
        self, site: Node, name: str, module_qn: str
    ) -> FunctionLocation | None:
        # UNIQUE-RELEVANT-BINDING resolution: collect every INTRODUCTION of
        # every name in the file once (cached), each with the container whose
        # span bounds where it is usable, then keep only the introductions
        # whose container encloses THIS site (a file-wide container always
        # qualifies). The receiver resolves only when exactly ONE relevant
        # introduction remains and it IS a function registered by the
        # definition pass; two or more relevant introductions, or a
        # non-function one, mean the runtime value is unknowable and nothing
        # is emitted. Shadowing, `var` hoisting, switch/for/catch scoping and
        # duplicate declarations all collapse into "a second relevant
        # introduction", with no scope simulation; an introduction confined
        # to a SIBLING scope is irrelevant here and cannot suppress.
        relevant = self._js_bindings_at(site, name, module_qn)
        if len(relevant) != 1:
            return None
        fn_node, _container = relevant[0]
        if fn_node is None:
            return None
        return self._recorded_caller(fn_node, module_qn)

    def _js_bindings_at(
        self, site: Node, name: str, module_qn: str
    ) -> list[tuple[Node | None, Node | None]]:
        bindings = self._js_file_receiver_bindings.get(module_qn)
        if bindings is None:
            root = site
            while root.parent is not None:
                root = root.parent
            bindings = self._js_collect_file_bindings(root)
            self._js_file_receiver_bindings[module_qn] = bindings
        return [
            (fn_node, container)
            for fn_node, container in bindings.get(name, ())
            if container is None
            or container.start_byte <= site.start_byte < container.end_byte
        ]

    def _js_expression_alias(
        self, site: Node, name: str, module_qn: str
    ) -> FunctionLocation | None:
        # The inner name in `const run = function work() { work() }`
        # denotes this expression by span, even with an outer work. A
        # parameter or local in the same or a closer scope shadows it.
        callee = site.child_by_field_name(cs.FIELD_FUNCTION)
        if callee is None or callee.type != cs.TS_IDENTIFIER:
            return None
        return self._js_private_function(callee, name, module_qn)

    def _js_private_callback(
        self,
        read: Node,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> tuple[str, str, str] | None:
        # `const run = function impl() { setTimeout(impl, 0) }`
        if language not in _JS_TS_LANGUAGES or read.type not in (
            cs.TS_IDENTIFIER,
            cs.TS_SHORTHAND_PROPERTY_IDENTIFIER,
        ):
            return None
        if (own := self._js_private_function(read, name, module_qn)) is None:
            return None
        return own.label, cs.KEY_QUALIFIED_NAME, own.qualified_name

    def _js_private_function(
        self, read: Node, name: str, module_qn: str
    ) -> FunctionLocation | None:
        # The function whose private name the identifier `read` reads.
        entries = self._js_bindings_at(read, name, module_qn)
        for fn, owner in entries:
            if fn is None or owner != fn:
                continue
            binding = js_ts_utils.named_expression_binding(fn)
            if not binding:
                continue
            if any(
                other != fn
                and scope is not None
                and fn.start_byte <= scope.start_byte
                and scope.end_byte <= fn.end_byte
                for other, scope in entries
            ):
                continue
            return self._recorded_caller(fn, module_qn)
        return None

    def _js_collect_file_bindings(
        self, root: Node
    ) -> dict[str, list[tuple[Node | None, Node | None]]]:
        return _JsFileBindingCollector(self._unwrap_ts_value).collect(root)

    def _class_pass_owns(
        self, func_node: Node, lang_config: LanguageSpec, language: cs.SupportedLanguage
    ) -> bool:
        # Mirrors _process_calls_in_classes: a class with a body that it can
        # name gets a class pass; everything inside it is that pass's.
        class_node = enclosing_class_node(func_node, lang_config)
        if class_node is None:
            return False
        if class_node.child_by_field_name(cs.FIELD_BODY) is None:
            return False
        class_name = self._get_class_name_for_node(class_node, language)
        if not class_name and language in _JS_TS_LANGUAGES:
            class_name = js_ts_utils.class_binding_name(class_node)
        return bool(class_name)
