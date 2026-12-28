from __future__ import annotations

import ast
import bisect
import re
import sys
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger
from tree_sitter import Node

from .. import constants as cs
from .. import logs as ls
from ..language_spec import (
    get_indexed_language,
    get_language_for_extension,
    indexed_path_language,
    parser_extension,
)
from ..types_defs import (
    CppOperatorSignature,
    FunctionRegistryTrieProtocol,
    GoCallee,
    NodeType,
)
from ..utils import qn_markers
from ..utils.source_encoding import grammar_bytes
from .class_ingest.utils import bfs_mro, c3_linearize
from .cpp import local_types as cpp_local_types
from .cpp import utils as cpp_utils
from .cpp.macros import MacroNames, count_changing, macro_names
from .cpp.namespace_calls import (
    BindingsByName,
    Lookup,
    NamespaceBinding,
    bindings_by_name,
    defining_namespaces,
    namespace_bindings,
    namespace_lookup,
    reachable_namespaces,
)
from .cpp.visibility import include_closure, visible_candidates
from .csharp import utils as csharp_utils
from .csharp.overloads import (
    DeclaredTypes,
    Scope,
    TypeScopes,
    spells_interface,
    spells_member,
    unshadowed,
    written_bindings,
)
from .dart.utils import dart_binding_spans
from .engine_io_view import site_key as engine_site_key
from .frontends.protocol import CallSiteKey
from .go import interfaces as go_ifaces
from .go import utils as go_utils
from .go.builds import ALWAYS, Expr, all_of, holds_wherever, possible
from .go.interfaces import GoMethodSpec
from .go.link_state import GoLinkState
from .go.package_vars import package_functions
from .import_processor import ImportProcessor
from .js_ts import prototypes
from .js_ts import utils as js_ts_utils
from .js_ts.commonjs_exports import is_js_binding_shadowed_at
from .js_ts.reexports import js_ts_module_qn
from .lua import utils as lua_utils
from .overload_arity import default_minimums
from .parameter_nodes import c_family_parameter_list
from .php import class_names as php_class_names
from .php.class_names import ClassPath as PhpClassPath
from .php.class_names import ascii_fold as _php_fold
from .php.member_types import MemberTypes as PhpMemberTypes
from .php.utils import (
    PhpTraitAlias,
    PhpTraitComposition,
    php_trait_composition,
    type_declaration_qn,
)
from .py import (
    class_object_target,
    external_class_may_bind,
    module_assigns_name,
    module_binds_name,
    name_facts,
    python_literal_text_type,
    resolve_class_name,
)
from .py.module_vars import Holds, ModuleName, module_names
from .py.receiver_rebinding import instance_attribute_names
from .py.utils import resolve_dotted_class
from .rs import utils as rs_utils
from .semantic_call_join import call_site_key, declared_location
from .type_inference import TypeInferenceEngine
from .utils import (
    PythonStarRules,
    _latest_first,
    _star_binds,
    follow_reexports,
    module_qn_for_entity,
    safe_decode_text,
    strip_angle_type_arguments,
)

if TYPE_CHECKING:
    from .csharp.type_inference import CSharpTypeInferenceEngine

_SEPARATOR_PATTERN = re.compile(r"[.:]|::")
# One initializer block's scope record, as held per module by
# `ImportProcessor.rust_block_scope_imports`: (start, end, imports,
# mod_holes, fn_holes, item_scopes).
_RustBlockScope = tuple[
    int,
    int,
    dict[str, str],
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int, dict[str, tuple[int, int]]]],
]
_SEARCH_NAME_CACHE: dict[str, str] = {}
_CHAINED_METHOD_PATTERN = re.compile(r"\.([^.()]+)$")
# How many files' reachable headers are remembered at once.
_CPP_UNITS_KEPT = 512
# A namespace alias, an inline namespace, a using-directive or -declaration.
_CPP_NAMESPACE_BINDING = re.compile(
    rb"\bnamespace\s+\w+\s*=|\binline\s+namespace\b"
    rb"|\busing\s+(?:namespace\b|[\w:\s]+;)"
)
# Chain bases whose value depends on the member they are written in.
_JS_THIS_RECEIVERS = frozenset({cs.TS_THIS, cs.KEYWORD_SUPER})
_JS_RECEIVER_MARKERS = frozenset({cs.JS_RECEIVER_INSTANCE, cs.JS_RECEIVER_CLASS})


def _class_value_of(type_name: str) -> str | None:
    # The class qn a hop's value is the class itself of (`typeof C`), else
    # None for an instance type.
    if type_name.startswith(cs.JS_CLASS_VALUE_PREFIX):
        return type_name[len(cs.JS_CLASS_VALUE_PREFIX) :]
    return None


def _bind_receiver(returned: str | None, receiver: str | None) -> str | None:
    # A `this` return is the class the call went through: an instance of
    # it, or the class itself. With no such class there is nothing to name.
    if returned == cs.JS_RECEIVER_INSTANCE:
        return receiver
    if returned == cs.JS_RECEIVER_CLASS:
        return f"{cs.JS_CLASS_VALUE_PREFIX}{receiver}" if receiver else None
    return returned


_QN_SPLIT_CACHE: dict[str, tuple[list[str], int]] = {}
_CHAIN_OPEN_BRACKETS = "([{"
_CHAIN_CLOSE_BRACKETS = ")]}"
# Node labels a Rust receiver type name may resolve to: a struct (Class), an
# enum, a type alias, or a trait (Interface, when the receiver is typed to a
# `dyn`/`impl` trait or a trait-returning factory); all can carry methods.
_RS_TYPE_NODE_TYPES = frozenset(
    {NodeType.CLASS, NodeType.ENUM, NodeType.TYPE, NodeType.INTERFACE}
)
# Registry kinds a CONSTRUCTION hop may name. Same members as the Rust set
# above, kept separate because that one is about Rust receiver types while
# this gates the import-prefix fold for every language (issue #2033).
_CONSTRUCTIBLE_NODE_TYPES = frozenset(
    {NodeType.CLASS, NodeType.ENUM, NodeType.TYPE, NodeType.INTERFACE}
)
# An unqualified Go call names a package-level function: a method needs its
# receiver.
# The Java declarations a Scala file can name as a type or select a static
# member of.
_SCALA_NAMEABLE_JAVA_TYPES = frozenset(
    {NodeType.CLASS, NodeType.INTERFACE, NodeType.ENUM}
)
_GO_PACKAGE_FUNCTION_TYPES = frozenset({NodeType.FUNCTION})
# Languages whose bare name never reaches a method through the caller's scope
# chain, so the walk from a method into its type answers nothing there: Rust
# (issue #1011) and Go (issue #3783).
_BARE_NAME_NEVER_METHOD_LANGUAGES = frozenset(
    {cs.SupportedLanguage.RUST, cs.SupportedLanguage.GO}
)
# A definition nested inside one of these is scoped to that body, so the
# simple-name fallback prefers candidates that are not (issue #945).
_SCOPING_PARENT_TYPES = frozenset({NodeType.FUNCTION, NodeType.METHOD})
# Registry kinds a Rust `Type::f()` qualifier may name and read methods off:
# the type alias of the receiver set is missing because its target, which
# owns the methods, is not recorded.
_RS_OWNER_NODE_TYPES = frozenset(
    {NodeType.CLASS, NodeType.ENUM, NodeType.UNION, NodeType.INTERFACE}
)
_PY_SELF_RECEIVERS = frozenset({cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS})
# Languages whose `label()` / `this.label()` / `$this->label()` inside a method
# reach the resolver as a bare name with the class as context, and whose
# inherited members `_resolve_inherited_bare_call` finds (issue #3169). C/C++
# calls reach it the same way, and C++ name lookup answers them in
# `_resolve_c_family_inherited_member` (PR #2948). Scala uses the bindings at the
# call site in CallProcessor._scala_member_call.
_INHERITED_BARE_CALL_LANGUAGES = frozenset(
    {cs.SupportedLanguage.DART, cs.SupportedLanguage.PHP}
)
# Of those, the ones where a top-level function the module can see wins over
# an inherited member: Dart looks a bare name up lexically first. A PHP bare
# `label()` is a function call, never a method, and is kept out altogether.
_LEXICAL_FIRST_LANGUAGES = frozenset({cs.SupportedLanguage.DART})
# The PHP declarations a trait `use` can sit in.
_PHP_TYPE_DECLARATIONS = frozenset(cs.SPEC_PHP_CLASS_TYPES)
# A PHP trait alias of the name whose trait method could not be found: the
# alias still hides the parent's method, so no inherited method answers.
_PHP_ALIAS_UNRESOLVED: tuple[str, str] = ("", "")


def _php_simple(qualified_name: str) -> str:
    # A PHP type's simple name, folded as PHP compares names.
    return _php_fold(qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1])


# Languages whose `recv.name()` member syntax reaches only methods, so the
# name fallback never binds it to a free function (issue #3176). C is left
# out: `ops->open()` through a function-pointer table names a free function,
# and C++ keeps that for a name some type declares a callable data member.
_MEMBER_SYNTAX_METHOD_ONLY = frozenset(
    {cs.SupportedLanguage.RUST, cs.SupportedLanguage.CPP}
)


class _PhpCasedIndex(NamedTuple):
    """PHP definitions declared with capitals, by ASCII-folded name."""

    # (owner qn, folded method name) -> method qn
    methods: dict[tuple[str, str], str]
    # folded class name -> class qns
    classes: dict[str, list[str]]


class _CallSite(NamedTuple):
    """One `_resolve_function_call` request, handed whole to its phases."""

    call_name: str
    module_qn: str
    local_var_types: dict[str, str] | None
    class_context: str | None
    caller_qn: str | None
    language: cs.SupportedLanguage | None
    call_point: int | None
    constructing: bool
    receiver: cs.CallReceiver


# A cached answer is keyed by the call name, the module, the language and the
# two flags that change the question: `constructing` and what the call is made
# on. A resolve that names no language skips every language's own rules, so
# its answer is never one for a caller that names one (issue #3822).
_ResolutionKey = tuple[str, str, cs.SupportedLanguage | None, bool, cs.CallReceiver]


def _rust_assoc_path(call: _CallSite) -> tuple[list[str], str] | None:
    """A Rust `Type::f` call's object path and item, or None for any other shape.

    Turbofish arguments (`Vec::<u8>::new`) drop out of the path. A dotted
    receiver is a method call, and a `<T as Trait>::f` qualified path does
    not name its owner in its first segment, so neither qualifies.
    """
    name = call.call_name
    if (
        call.language != cs.SupportedLanguage.RUST
        or cs.SEPARATOR_DOUBLE_COLON not in name
        or cs.SEPARATOR_DOT in name
        or name.startswith(cs.CHAR_ANGLE_OPEN)
    ):
        return None
    segments = [
        segment
        for segment in strip_angle_type_arguments(name).split(cs.SEPARATOR_DOUBLE_COLON)
        if segment
    ]
    if len(segments) < 2:
        return None
    return segments[:-1], segments[-1]


def _class_simple_name(class_qn: str) -> str:
    # A C++ class defined outside its outer one (`struct Impl::Writer {`) keeps
    # the outer name, which its constructor and destructor do not.
    leaf = class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
    return qn_markers.strip_dup_marker(leaf.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1])


def _trie_search_name(call_name: str) -> str:
    # The last name segment, the only part the simple-name fallback matches on.
    search_name = _SEARCH_NAME_CACHE.get(call_name)
    if search_name is None:
        search_name = _SEPARATOR_PATTERN.split(call_name)[-1]
        _SEARCH_NAME_CACHE[call_name] = search_name
    return search_name


def _chain_local_type(
    parts: list[str],
    local_var_types: dict[str, str] | None,
    language: cs.SupportedLanguage | None,
) -> tuple[str | None, list[str]] | None:
    """What the scope knows a chain's first name as, and the hops after it."""
    if not local_var_types:
        return None
    if (
        language == cs.SupportedLanguage.PYTHON
        and len(parts) > 1
        and (attribute := local_var_types.get(cs.SEPARATOR_DOT.join(parts[:2])))
    ):
        # `self.output` can be typed directly, even when `self` is absent
        # from the local map.
        return attribute, parts[1:]
    return local_var_types.get(parts[0]), parts


def _split_receiver_chain(expr: str) -> list[str] | None:
    # Split a receiver chain (`c.Find(1.5).Root`) on the `.` separators between
    # hops only, never on a `.` inside call arguments, an index, or a generic
    # (`1.5`, `x.y` args, `List<A.B>`), which a naive str.split would mangle.
    # None for a chain of more than MAX_RECEIVER_CHAIN_HOPS hops, found without
    # scanning past them: each call in a chain splits its own receiver, so an
    # unbounded split made one long chain quadratic (#2262).
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in expr:
        if char in _CHAIN_OPEN_BRACKETS:
            depth += 1
        elif char in _CHAIN_CLOSE_BRACKETS:
            depth = max(0, depth - 1)
        if char == cs.SEPARATOR_DOT and depth == 0:
            parts.append("".join(current))
            if len(parts) >= cs.MAX_RECEIVER_CHAIN_HOPS:
                return None
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def _split_csharp_qualified_path(path: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    generic_depth = 0
    for char in path:
        if char == cs.CHAR_ANGLE_OPEN:
            generic_depth += 1
        elif char == cs.CHAR_ANGLE_CLOSE and generic_depth:
            generic_depth -= 1
        if char == cs.SEPARATOR_DOT and generic_depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def _rust_caller(
    language: cs.SupportedLanguage | None, caller_qn: str | None
) -> str | None:
    # The caller whose inner-scope `use`s bind a Rust type name, or None for
    # any other language, whose scopes those maps never describe.
    return caller_qn if language == cs.SupportedLanguage.RUST else None


PY_EXTERNAL_TARGET: tuple[str, str] = ("", "")
# What a module-level name that holds one thing can be called as.
_PY_HELD_TYPES = frozenset({NodeType.FUNCTION, NodeType.CLASS})


def _module_level_assignments(root_node: Node) -> Iterator[Node]:
    """Every `assignment` that is a top-level expression statement of the module.

    A chained `Alias = Other = Outer` nests an assignment on the outer
    right-hand side; each link is yielded, so every direct target is seen
    (CodeRabbit, #1759).
    """
    for child in root_node.children:
        if child.type != cs.TS_PY_EXPRESSION_STATEMENT or not child.children:
            continue
        assignment: Node | None = child.children[0]
        while assignment is not None and assignment.type == cs.TS_PY_ASSIGNMENT:
            yield assignment
            assignment = assignment.child_by_field_name(cs.TS_FIELD_RIGHT)


def _terminal_value(node: Node | None) -> Node | None:
    """The value at the end of an assignment chain: `Outer` in `A = B = Outer`."""
    while node is not None and node.type == cs.TS_PY_ASSIGNMENT:
        node = node.child_by_field_name(cs.TS_FIELD_RIGHT)
    return node


def _rebound_alias(assignment: Node, name: str, bound: str | None) -> str | None:
    """`bound` after `assignment`: the alias it binds `name` to, None when it
    rebinds `name` to a value, `bound` unchanged when it does not touch `name`."""
    left = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
    if left is None:
        return bound
    # An unpacking target (`Alias, other = make_pair()`) rebinds the name to
    # a runtime value just as a plain assignment does, and it is never an
    # alias (#1759 review).
    if left.type in cs.PY_UNPACKING_TARGET_TYPES:
        return None if _binds_identifier(left, name) else bound
    if left.type != cs.TS_PY_IDENTIFIER or safe_decode_text(left) != name:
        return bound
    right = _terminal_value(assignment.child_by_field_name(cs.TS_FIELD_RIGHT))
    if right is not None and right.type in (cs.TS_PY_IDENTIFIER, cs.TS_PY_ATTRIBUTE):
        return safe_decode_text(right)
    return None


def _binds_identifier(target: Node, name: str) -> bool:
    """Whether an unpacking target binds the bare name `name` at any depth.

    Only bare identifiers bind a module-level name: `holder.Alias, x = ...`
    assigns an attribute and `table[Alias], x = ...` a subscript, so those
    subtrees are not descended into (#1759 review).
    """
    stack = [target]
    while stack:
        node = stack.pop()
        if node.type in (cs.TS_PY_ATTRIBUTE, cs.TS_PY_SUBSCRIPT):
            continue
        if node.type == cs.TS_PY_IDENTIFIER and safe_decode_text(node) == name:
            return True
        stack.extend(node.named_children)
    return False


def _unseen(qn: str | None, seen: set[str]) -> str | None:
    return None if qn in seen else qn


def _in_other_rust_target(qn: str, depth: int, module_qn: str | None) -> bool:
    """Whether an item is one of a test's, an example's or a benchmark's own.

    They are separate targets even when they share the library's Cargo.toml,
    `depth` name parts below the project. Tests can declare a sibling helper
    via `mod util;`.
    """
    parts = qn.split(cs.SEPARATOR_DOT)
    start = depth + 1
    if start >= len(parts) or parts[start] not in cs.RS_AUTO_TARGET_DIRS:
        return False
    prefix = cs.SEPARATOR_DOT.join(parts[: start + 1])
    return not module_qn or not module_qn.startswith(f"{prefix}{cs.SEPARATOR_DOT}")


# Python lookup orders kept between calls: how many, and how long each.
_MAX_KEPT_MROS = 4096
_MAX_KEPT_MRO_LENGTH = 256
# The classes read to tell what `super(M, obj)` reaches for an `obj` nothing
# types. A base with more under it is left unresolved.
_MAX_SUPER_SUBCLASSES = 256


class PythonFunctionScope(NamedTuple):
    """What decides a bare name read in a Python function (#3337)."""

    # Defaults run in the defining scope. Only the body skips an enclosing
    # class.
    body_start: int
    # The names the function binds itself, and those it declares `global`.
    own: frozenset[str]
    module_names: frozenset[str]


class NameMatch(NamedTuple):
    """The winner and number of eligible names at the point of selection.

    A downstream pass can redirect the call to a different target. The
    original count describes only the winner, never a redirected edge.
    """

    target: str
    candidates: int


type CallVerdict = str | NameMatch


def resolution_label(verdict: CallVerdict) -> str:
    return (
        cs.EdgeResolution.HEURISTIC
        if isinstance(verdict, (NameMatch, cs.HeuristicKind))
        else verdict
    )


class CallResolver:
    __slots__ = (
        "_py_rel_to_module",
        "python_name_typed_params",
        "python_shadowed_imports",
        "go_local_scopes",
        "cpp_local_scopes",
        "js_bare_bindings",
        "js_local_scopes",
        "python_function_scopes",
        "python_local_names",
        "python_rebound_receivers",
        "python_bound_receivers",
        "python_hidden_receiver_spans",
        "_py_instance_attrs_memo",
        "js_parameter_names",
        "function_registry",
        "import_processor",
        "type_inference",
        "class_inheritance",
        "type_aliases",
        "interface_implementers",
        "rehydrated_interface_implementers",
        "guessed_implementations",
        "go_methods",
        "go_checked_files",
        "go_builtin_shadows",
        "go_variant_methods",
        "go_declaration_variants",
        "go_pair_builds",
        "go_builds",
        "_interface_impl_cache",
        "_rust_traits_by_type",
        "_simple_resolution_cache",
        "last_verdict",
        "last_bound_member",
        "cpp_typed_member",
        "go_engine_callees",
        "_resolution_labels",
        "_wildcard_cache",
        "_protocol_impl_cache",
        "_field_bindings",
        "_field_to_classes",
        "_subclass_map_cache",
        "_protocol_classes_cache",
        "_struct_impl_cache",
        "_cpp_free_operators",
        "_ctor_params",
        "_ctor_param_attrs",
        "_module_language_cache",
        "_c_includers_cache",
        "_c_unit_reach_cache",
        "_cpp_headers",
        "_cpp_namespaces",
        "_cpp_outer_definitions",
        "_cpp_scoped_types",
        "_cpp_defining",
        "rehydrated_definition_paths",
        "rust_function_modules",
        "declared_module_qns",
        "cpp_callable_fields",
        "go_package_names",
        "_php_class_namespaces",
        "_php_composition_memo",
        "_py_class_orders",
        "_py_super_members",
        "_cpp_included",
        "_cpp_header_names",
        "_cpp_macros",
        "_cpp_macro_names",
        "_cpp_minimums",
        "_dart_mixin_memo",
        "_dart_local_binding_spans",
        "_php_cased_index",
        "_php_namespace_modules",
        "_php_fqcn_bases_cache",
        "php_members",
        "_js_return_class_cache",
        "_module_variable_types",
        "_py_module_ast_cache",
        "_py_module_line_starts_cache",
        "_py_module_names",
        "_go_files_by_package",
        "_go_package_functions",
        "_py_reexport_cache",
        "_py_may_bind_cache",
        "_py_module_cycle_cache",
        "_py_module_direct_deps_cache",
        "_py_local_import_names_cache",
        "_py_possible_targets_cache",
    )

    def __init__(
        self,
        function_registry: FunctionRegistryTrieProtocol,
        import_processor: ImportProcessor,
        type_inference: TypeInferenceEngine,
        class_inheritance: dict[str, list[str]],
        type_aliases: dict[str, str] | None = None,
        interface_implementers: dict[str, set[str]] | None = None,
        rehydrated_definition_paths: dict[str, str] | None = None,
        rust_function_modules: dict[str, str] | None = None,
        declared_module_qns: set[str] | None = None,
        rehydrated_interface_implementers: dict[str, set[str]] | None = None,
        go_package_names: Mapping[str, str] | None = None,
        go_links: GoLinkState | None = None,
        cpp_callable_fields: dict[str, set[str]] | None = None,
    ) -> None:
        self.function_registry = function_registry
        self.import_processor = import_processor
        self.type_inference = type_inference
        self.class_inheritance = class_inheritance
        self._cpp_included: tuple[str, BindingsByName] | None = None
        self._cpp_header_names: dict[str, tuple[NamespaceBinding, ...]] = {}
        self._cpp_macros: tuple[str, frozenset[str]] | None = None
        self._cpp_macro_names: dict[str, MacroNames] = {}
        self._cpp_minimums: dict[str, dict[tuple[str, int | None], int]] = {}
        self._py_rel_to_module: dict[str, str] = {}
        # Least recently read first: a tree is some 34 times its source, so only
        # the last `PY_MODULE_TREES_KEPT` stay, with their line starts.
        self._py_module_ast_cache: OrderedDict[str, ast.Module | None] = OrderedDict()
        self._py_module_line_starts_cache: dict[str, tuple[int, ...] | None] = {}
        self._py_reexport_cache: dict[str, str | None] = {}
        self._py_may_bind_cache: dict[tuple[str, str], bool] = {}
        self._py_module_cycle_cache: dict[str, bool] = {}
        # A cycle search walks every module it can reach, and one is made for
        # each module asked about.
        self._py_module_direct_deps_cache: dict[str, frozenset[str]] = {}
        self._py_local_import_names_cache: dict[str, frozenset[str]] = {}
        # {module qn: what its module-level names hold}
        self._py_module_names: dict[str, dict[str, ModuleName]] = {}
        # {Go package qn: its files' modules}, and the functions its
        # variables hold; the engine answers for Go unless it is off.
        self._go_files_by_package: dict[str, list[str]] | None = None
        self._go_package_functions: dict[str, dict[str, tuple[str, str]]] = {}
        self._py_possible_targets_cache: dict[str, tuple[frozenset[str], bool]] = {}
        # caller qn -> untyped parameters typed only by their name (#2608);
        # filled alongside python_shadowed_imports.
        self.python_name_typed_params: dict[str, frozenset[str]] = {}
        # caller qn -> import-map names that caller binds as locals (#1907);
        # filled by the call processor before the caller's calls resolve.
        self.python_shadowed_imports: dict[str, frozenset[str]] = {}
        # Go caller qn -> the names it binds for itself (params, locals,
        # closures) and the byte spans each is in scope over, filled by the
        # call processor before the caller's calls resolve: a bare call to
        # one of them inside its span calls that value (#2571).
        self.go_local_scopes: dict[str, go_utils.GoLocalScopes] = {}
        # C++ member qn -> its parameters and locals and the byte spans each
        # is in scope over, filled the same way: a bare call to one of them
        # there calls that value, not a base's member it hides (PR #2948).
        self.cpp_local_scopes: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {}
        # JS/TS caller qn -> the names it and each function around it
        # introduce, filled by the call processor before the caller's calls
        # resolve: `api.run()` on one of them is that local's, never the
        # module's or an import's `api` (#2763 review).
        self.js_bare_bindings: tuple[str, js_ts_utils.JsBareBindings] = ("", {})
        self.js_local_scopes: dict[str, js_ts_utils.JsLocalIntros] = {}
        self.python_function_scopes: dict[str, PythonFunctionScope] = {}
        # caller qn -> every name local to it or an enclosing function (#2666);
        # filled alongside python_shadowed_imports.
        self.python_local_names: dict[str, frozenset[str]] = {}
        # Python caller qn -> the receivers (`self`, `cls`) its body, or an
        # enclosing def's, binds anew; filled alongside python_local_names. A
        # call through one may run on whatever was assigned (CodeRabbit, PR
        # #2908).
        self.python_rebound_receivers: dict[str, frozenset[str]] = {}
        # Python caller qn -> the name its method's instance (or class) is
        # bound to: the method's first parameter, none for a static method,
        # filled alongside python_rebound_receivers.
        self.python_bound_receivers: dict[str, str] = {}
        # Python caller qn -> the byte spans of its nested defs and lambdas
        # that take a parameter named like its bound receiver, where that
        # name is the parameter, not the instance.
        self.python_hidden_receiver_spans: dict[str, tuple[tuple[int, int], ...]] = {}
        # Python module qn -> {class name: the attributes its methods assign
        # on their receiver}, read from the module's tree once per pass.
        self._py_instance_attrs_memo: dict[str, dict[str, frozenset[str]]] = {}
        # JS/TS caller qn -> the names its own parameters bind: a bare call to
        # one calls the argument, never the import or module function of the
        # name (`function run(pad) { pad("x") }`), filled the same way.
        self.js_parameter_names: dict[str, frozenset[str]] = {}
        # Every inline `mod` qn the class pass ingested (shared ref). A Rust
        # enclosing scope is an inline mod IFF it is in here: an impl target is
        # not, and neither is registered under a type label when it is a
        # primitive or an unindexed foreign type, so absence-of-a-type-label
        # cannot tell the two apart (issue #1093 review).
        self.declared_module_qns = (
            declared_module_qns if declared_module_qns is not None else set()
        )
        # Every C++ callable data member's name (shared ref): `ops->cb()`
        # through one calls a free function, so member syntax keeps those.
        self.cpp_callable_fields = (
            cpp_callable_fields if cpp_callable_fields is not None else {}
        )
        # {interface_qn: [implementer_qns]} (shared ref, populated during
        # ingestion). Used to redirect an interface-typed call to the single
        # concrete implementer's method (call-graph accuracy; single-impl only).
        self.interface_implementers = (
            interface_implementers if interface_implementers is not None else {}
        )
        # The pairs of implementers an incremental run did not re-parse, read
        # back from the graph (shared ref). A sole implementer is one across
        # both, or re-parsing only a caller loses its edge (issue #2403).
        self.rehydrated_interface_implementers = (
            rehydrated_interface_implementers
            if rehydrated_interface_implementers is not None
            else {}
        )
        # What the Go interface link shares, each container by reference
        # (#2483): the pairs above it matched by name, so what dispatch
        # through them reaches is a guess; each method's signature; the
        # files go/types type-checked; the predeclared names each package
        # declares; the declarations a type's build variants hold for it; each
        # interface's build variants; the builds holding each pair; and each
        # file's build constraint.
        links = go_links if go_links is not None else GoLinkState()
        self.guessed_implementations = links.guessed_implementations
        self.go_methods: Mapping[str, GoMethodSpec] = links.methods
        self.go_checked_files = links.checked_files
        self.go_builtin_shadows: Mapping[str, frozenset[str]] = links.builtin_shadows
        self.go_variant_methods: Mapping[str, Mapping[str, list[str]]] = (
            links.variant_methods
        )
        self.go_declaration_variants: Mapping[str, tuple[str, ...]] = (
            links.declaration_variants
        )
        self.go_pair_builds: Mapping[tuple[str, str], Expr] = links.pair_builds
        self.go_builds = links.builds
        self._rust_traits_by_type: dict[str, set[str]] | None = None
        self._interface_impl_cache: dict[str, str] | None = None
        # C++ typedef/using alias -> underlying bare type, consulted when a
        # receiver type name is mapped to a class (empty for other languages).
        self.type_aliases = type_aliases if type_aliases is not None else {}
        self._simple_resolution_cache: dict[_ResolutionKey, tuple[str, str] | None] = {}
        # The branch that produced the last answer (issue #1526), memoised
        # beside the cache so a hit reports the same confidence as the miss.
        self.last_verdict: CallVerdict = cs.EdgeResolution.EXACT
        # The object member the last call named through its literal's binding
        # (`a.go()` -> a's `go`, issue #2763): that one member, not the
        # same-key members of other objects that share its `@line` group.
        self.last_bound_member: str | None = None
        # The C++ member the last call reached through its receiver's type.
        self.cpp_typed_member: str | None = None
        # The callees of the Go caller the I/O group's walks are on, while
        # the Rust engine walks Go's calls (engine_io_view.py): a Go call is
        # answered from them, not from Go's analysis here.
        self.go_engine_callees: Mapping[CallSiteKey, GoCallee] | None = None
        self._resolution_labels: dict[_ResolutionKey, CallVerdict] = {}
        self._wildcard_cache: dict[int, list[tuple[str, str]]] = {}
        self._protocol_impl_cache: dict[str, str] | None = None
        self._field_bindings: dict[tuple[str, str], set[str]] = {}
        self._field_to_classes: dict[str, set[str]] = {}
        self._subclass_map_cache: dict[str, set[str]] | None = None
        self._protocol_classes_cache: set[str] | None = None
        self._struct_impl_cache: dict[str, set[str]] = {}
        # {module qn: {free operator qn: its declarations' signatures}}.
        self._cpp_free_operators: dict[
            str, dict[str, tuple[CppOperatorSignature, ...]]
        ] = {}
        # Ordered constructor parameter names per class (explicit __init__
        # params, or annotated class-body fields for NamedTuple/dataclass),
        # plus the param -> stored-attribute renames found in __init__ bodies
        # (self.ctx_factory = create_context). Construction-site bindings are
        # resolved only once every file's ctor metadata is collected, since a
        # site may be scanned before its class's file (`rebuild_field_bindings`).
        self._ctor_params: dict[str, tuple[str, ...]] = {}
        self._ctor_param_attrs: dict[str, dict[str, str]] = {}
        self._module_language_cache: dict[str, cs.SupportedLanguage | None] = {}
        # {included C/C++ module qn: the modules that `#include` it}, built
        # once per call pass from the include map, and {module qn: every
        # module a translation unit compiling it includes}.
        self._c_includers_cache: dict[str, set[str]] | None = None
        self._c_unit_reach_cache: dict[str, frozenset[str]] = {}
        self._cpp_headers: dict[str, set[str]] = {}
        self._cpp_namespaces: dict[str, frozenset[str]] = {}
        # A class path (`db.Impl.Writer`) -> its definitions written outside
        # the outer class (`struct Impl::Writer {`).
        self._cpp_outer_definitions: dict[str, list[str]] | None = None
        # Every method of a class asks for the types of its members again.
        self._cpp_scoped_types: dict[tuple[str, str], str | None] = {}
        self._cpp_defining: dict[str, frozenset[str]] = {}
        # {PHP module qn: {class qn: folded namespace it is declared in}},
        # read off each file's declarations on first use (issue #2466).
        self._php_class_namespaces: dict[str, dict[str, PhpClassPath]] = {}
        # PHP class qn -> the traits its `use` declarations compose and the
        # methods their `insteadof` clauses exclude, read from its file once
        # per pass.
        self._php_composition_memo: dict[str, PhpTraitComposition] = {}
        self._py_class_orders: dict[str, list[str]] = {}
        self._py_super_members: dict[tuple[str, str, str], tuple[str, str] | None] = {}
        # Dart class qn -> whether its file declares it as a `mixin`, whose
        # recorded bases are its `on` types, read from its file once per pass.
        self._dart_mixin_memo: dict[str, bool] = {}
        self._php_cased_index: _PhpCasedIndex | None = None
        # {ASCII-folded PHP namespace: the modules whose file declares it},
        # built on first use: every class reference looks its namespace up.
        self._php_namespace_modules: dict[str, list[str]] | None = None
        # {PHP class qn: the dotted-FQCN bases in `_subclass_map` that name
        # it}, built on first use.
        self._php_fqcn_bases_cache: dict[str, list[str]] | None = None
        self.php_members = PhpMemberTypes(self)
        # {JS/TS callable qn: the class a call to it returns}, read off its
        # declaration on first use (issue #2468).
        self._js_return_class_cache: dict[tuple[str, bool, bool], str | None] = {}
        self._module_variable_types: dict[str, dict[str, str]] = {}
        self._dart_local_binding_spans: dict[str, dict[str, list[tuple[int, int]]]] = {}
        # {definition qn: recorded file path} for definitions an incremental
        # run rehydrated from the graph instead of re-parsing (shared ref).
        self.rehydrated_definition_paths = (
            rehydrated_definition_paths
            if rehydrated_definition_paths is not None
            else {}
        )
        # {Rust function qn: containing module qn}, recorded from the AST during
        # ingestion (shared ref). The authority on how many levels a `super::`
        # written inside it climbs (issue #1086).
        self.rust_function_modules = (
            rust_function_modules if rust_function_modules is not None else {}
        )
        # {Go module qn: its `package` clause} (shared ref). A directory is not
        # a package: `package p_test` and `//go:build ignore` generators sit
        # beside `package p`, so package scope is (directory, clause).
        self.go_package_names: Mapping[str, str] = (
            go_package_names if go_package_names is not None else {}
        )

    def record_ctor_params(self, class_qn: str, params: tuple[str, ...]) -> None:
        self._ctor_params[class_qn] = params
        # Clear any stale param -> attr renames from an earlier walk of this
        # class before recording the current walk's renames (PR #3812 review).
        self._ctor_param_attrs.pop(class_qn, None)

    def record_ctor_param_attr(self, class_qn: str, param: str, attr: str) -> None:
        self._ctor_param_attrs.setdefault(class_qn, {})[param] = attr

    def resolve_field_site(
        self, class_qn: str, key: int | str
    ) -> tuple[str, str] | None:
        """Resolve one construction-site argument `(class_qn, key)` to the
        owning `(owner_qn, field_name)` pair using recorded ctor metadata."""
        if isinstance(key, int):
            owner_qn, params = self._ctor_params_owner(class_qn)
            if key >= len(params):
                return None
            param = params[key]
        else:
            param = key
            owner_qn = self._ctor_param_owner(class_qn, param)
        field = self._ctor_param_attrs.get(owner_qn, {}).get(param, param)
        return owner_qn, field

    def ctor_params_for(self, class_qn: str) -> tuple[str, ...]:
        return self._ctor_params.get(class_qn, ())

    def ctor_param_attrs_for(self, class_qn: str) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._ctor_param_attrs.get(class_qn, {}).items()))

    def constructor_field_names(self) -> set[str]:
        return {
            self._ctor_param_attrs.get(owner, {}).get(param, param)
            for owner, params in self._ctor_params.items()
            for param in params
        }

    def rebuild_field_bindings(
        self, sites: Iterable[tuple[str, int | str, str]]
    ) -> None:
        """The callable-field bindings, from every construction site the
        call pass holds: (class, keyword name or positional index, function).

        Rebuilt whole, so a site a later pass re-walked or deleted binds only
        what it binds now: a watcher's updater kept every binding it ever
        saw, and a field call went on reaching a function no site handed it
        any more (issue #3781)."""
        self._field_bindings.clear()
        self._field_to_classes.clear()
        # Resolved now that every class's ctor metadata is known. A
        # subclass without its own __init__ inherits the base's params and
        # field, so both a positional index and a keyword name resolve against
        # the nearest self-or-ancestor that owns the ctor param, and the
        # binding is recorded under THAT owner (where the field lives) so an
        # inherited self.handler(), typed to the base, still matches.
        for class_qn, key, func_qn in sites:
            if class_qn not in self._ctor_params:
                continue
            resolved = self.resolve_field_site(class_qn, key)
            if resolved is None:
                continue
            owner_qn, field = resolved
            self.record_callable_field_binding(owner_qn, field, func_qn)

    def _ctor_params_owner(self, class_qn: str) -> tuple[str, tuple[str, ...]]:
        # Nearest self-or-ancestor with a non-empty recorded ctor param list
        # (a subclass with no __init__ has an empty list, so keep walking).
        for ancestor in self.python_class_mro(class_qn):
            if params := self._ctor_params.get(ancestor):
                return ancestor, params
        return class_qn, self._ctor_params.get(class_qn, ())

    def _ctor_param_owner(self, class_qn: str, param: str) -> str:
        # Nearest self-or-ancestor whose ctor declares `param`, so an
        # inherited keyword binding attaches to the class that owns the field.
        for ancestor in self.python_class_mro(class_qn):
            if param in self._ctor_params.get(ancestor, ()):
                return ancestor
        return class_qn

    def _mro(self, class_qn: str) -> list[str]:
        if self._module_language(class_qn) == cs.SupportedLanguage.PYTHON:
            return self._c3_mro(class_qn)
        return bfs_mro(class_qn, self.class_inheritance)

    def record_callable_field_binding(
        self, class_qn: str, field: str, func_qn: str
    ) -> None:
        # A NamedTuple/dataclass field holding a function reference: every
        # function bound to it at any construction site is a possible callee
        # when the field is invoked. Recording all of them is a sound call
        # graph (each runs for its own configuration), so recall is complete.
        self._field_bindings.setdefault((class_qn, field), set()).add(func_qn)
        self._field_to_classes.setdefault(field, set()).add(class_qn)

    def callable_field_targets_with_provenance(
        self, field: str, recv_type: str | None = None
    ) -> tuple[set[str], bool]:
        """Return `(targets, used_fallback)` for a callable struct field.

        `used_fallback` is True when `recv_type` did not match a single
        declaring class and resolution fell back to the sole class declaring
        `field` by name alone.
        """
        classes = self._field_to_classes.get(field)
        if not classes:
            return set(), False
        if recv_type:
            if recv_type in self._ctor_params:
                for owner in self.python_class_mro(recv_type):
                    if owner in classes:
                        return self._field_bindings[(owner, field)], False
                return set(), False
            simple = recv_type.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            matched = [
                qn
                for qn in classes
                if qn == recv_type or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1] == simple
            ]
            if len(matched) == 1:
                return self._field_bindings.get((matched[0], field), set()), False
        # Receiver type unknown or ambiguous: only resolve when exactly one
        # class declares this callable field, so the targets are unambiguous.
        if len(classes) == 1:
            return self._field_bindings.get((next(iter(classes)), field), set()), True
        return set(), False

    def _is_defined_in_module(self, name: str, module_qn: str) -> bool:
        if f"{module_qn}{cs.SEPARATOR_DOT}{name}" in self.function_registry:
            return True
        root_node = self._cached_module_root(module_qn)
        return root_node is not None and module_assigns_name(root_node, name)

    def is_class_object_type(self, var_type: str, module_qn: str) -> bool:
        stripped = self._strip_optional(var_type)
        if "[" not in stripped:
            return False
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        return (
            class_object_target(
                stripped,
                import_map,
                is_defined=lambda name: self._is_defined_in_module(name, module_qn),
            )
            is not None
        )

    def cpp_member_alias(self, name: str, class_qn: str | None) -> str:
        if class_qn:
            head, sep, nested = name.partition(cs.SEPARATOR_DOUBLE_COLON)
            if not sep:
                head, sep, nested = name.partition(cs.SEPARATOR_DOT)
            owner = class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            if sep and (
                target := self.type_aliases.get(f"{owner}{cs.SEPARATOR_DOT}{head}")
            ):
                target = target.rstrip(cs.CPP_FIELD_INDIRECTION)
                return f"{target}{cs.SEPARATOR_DOT}{nested}"
        return name

    def cpp_alias_is_indirect(self, name: str) -> bool:
        """Whether an alias names a pointer or a reference, not the class."""
        seen: set[str] = set()
        while name not in seen and (target := self.type_aliases.get(name)):
            if target[-1] in cs.CPP_FIELD_INDIRECTION:
                return True
            seen.add(name)
            name = target
        return False

    def cpp_constructed_class(
        self, written: str, scope_qn: str, module_qn: str
    ) -> str | None:
        """The class an object declared `written` inside `scope_qn` is built from.

        A type of the class around the declaration, or of one it inherits
        from, hides a type of the same name outside. None when the name stands
        for a pointer or a reference: declaring one builds nothing.
        """
        name = written.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        scope = scope_qn
        while scope and scope != module_qn and not name.startswith(cs.SEPARATOR_DOT):
            for owner in self._mro(scope):
                nested = f"{owner}{cs.SEPARATOR_DOT}{name}"
                if self.function_registry.get(nested) == cs.NodeLabel.CLASS:
                    return self.cpp_defined_class(nested, module_qn)
                member = f"{owner.rpartition(cs.SEPARATOR_DOT)[2]}"
                alias = f"{member}{cs.SEPARATOR_DOT}{name}"
                if alias in self.type_aliases:
                    name, scope = alias, ""
                    break
            scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
        if self.cpp_alias_is_indirect(name):
            return None
        return self._resolve_type_to_class_qn(name, module_qn)

    def cpp_class_resolution(
        self, class_qn: str, module_qn: str
    ) -> cs.EdgeResolution | cs.HeuristicKind:
        owner = module_qn_for_entity(
            class_qn, self.type_inference.module_qn_to_file_path
        )
        if owner is None or owner == module_qn:
            return cs.EdgeResolution.EXACT
        return (
            cs.EdgeResolution.EXACT
            if owner in self._cpp_unit(module_qn)
            else cs.HeuristicKind.MISSING_INCLUDE
        )

    def _cpp_type_candidates(self, name: str, module_qn: str) -> list[str] | None:
        # Resolve the whole spelling (including Outer::Inner) before a
        # bare-name lookup or an import keyed by the header's stem.
        if self._module_language(module_qn) not in cs.C_FAMILY_LANGUAGES:
            return None
        # A previous lexical-scope lookup may already have identified a
        # local class, even inside an overloaded function.
        if self.function_registry.get(name) == cs.NodeLabel.CLASS:
            return [name]
        written = name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        spelling = self._cpp_dealiased(written, module_qn)
        local = f"{module_qn}{cs.SEPARATOR_DOT}{spelling}"
        if self.function_registry.get(local) == cs.NodeLabel.CLASS:
            return [local]
        for candidate in self._cpp_type_spellings(written, spelling):
            matches = self._cpp_classes_ending(candidate)
            if not matches:
                continue
            visible = self._cpp_visible(matches, module_qn)
            if len(visible) > 1 and cs.SEPARATOR_DOT not in spelling:
                # An unqualified spelling does not name another
                # class's nested type.
                direct = [
                    qn
                    for qn in visible
                    if self.function_registry.get(qn.rpartition(cs.SEPARATOR_DOT)[0])
                    != cs.NodeLabel.CLASS
                ]
                visible = direct or visible
            nameable = self._cpp_nameable(visible, candidate, module_qn)
            return self._cpp_defined(nameable, module_qn)
        return None

    def cpp_defined_class(self, class_qn: str, module_qn: str) -> str:
        defined = self._cpp_defined([class_qn], module_qn)
        return defined[0] if len(defined) == 1 else class_qn

    def _cpp_defined(self, classes: list[str], module_qn: str) -> list[str]:
        """`classes`, each one that its outer class only declares replaced by
        its definition: `struct Impl::Writer {...};` in a source file defines
        the `struct Writer;` in `class Impl`. Both are nodes, and only the
        definition has members."""
        if self._cpp_outer_definitions is None:
            self._cpp_outer_definitions = self._collect_cpp_outer_definitions()
        if not self._cpp_outer_definitions:
            return classes
        found: list[str] = []
        for qn in classes:
            definitions = self._cpp_outer_definitions.get(self._cpp_path_of(qn))
            if definitions and not self._has_members(qn):
                found.extend(self._cpp_visible(definitions, module_qn) or [qn])
            else:
                found.append(qn)
        return list(dict.fromkeys(found))

    def _has_members(self, class_qn: str) -> bool:
        return any(
            qn != class_qn
            for qn, _ in self.function_registry.find_with_prefix(class_qn)
        )

    def _collect_cpp_outer_definitions(self) -> dict[str, list[str]]:
        definitions: defaultdict[str, list[str]] = defaultdict(list)
        for qn, label in self.function_registry.items():
            if (
                label == cs.NodeLabel.CLASS
                and cs.SEPARATOR_DOUBLE_COLON in qn
                and self._module_language(qn) in cs.C_FAMILY_LANGUAGES
            ):
                definitions[self._cpp_path_of(qn)].append(qn)
        return dict(definitions)

    def _cpp_path_of(self, class_qn: str) -> str:
        """A class by its namespaces and outer classes, whichever way and in
        whichever file it is written."""
        owner = module_qn_for_entity(
            class_qn, self.type_inference.module_qn_to_file_path
        )
        path = strip_angle_type_arguments(class_qn.removeprefix(owner or ""))
        return path.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT).strip(
            cs.SEPARATOR_DOT
        )

    def _cpp_nameable(
        self, classes: list[str], spelling: str, module_qn: str
    ) -> list[str]:
        """Of several classes, those `module_qn` can name by `spelling`:
        `FunctionCall` in `namespace frontend` is no `yul::FunctionCall`."""
        if len(classes) < 2:
            return classes
        spaces = {qn: self._cpp_space_of(qn, spelling) for qn in classes}
        reachable = self._cpp_reachable(module_qn)
        named = [qn for qn in classes if spaces[qn] in reachable] or classes
        if len(named) < 2:
            return named
        # A member function defined under `using namespace a, b;` looks a name
        # up in the namespace of its class first, where its header defines it.
        own = self._cpp_own_namespaces(module_qn)
        return [qn for qn in named if spaces[qn] in own] or named

    def _cpp_space_of(self, class_qn: str, spelling: str) -> str:
        """The namespace that declares a class written as `spelling`."""
        owner = module_qn_for_entity(
            class_qn, self.type_inference.module_qn_to_file_path
        )
        path = class_qn.removeprefix(owner or "").removesuffix(spelling)
        return path.strip(cs.SEPARATOR_DOT)

    def _cpp_reachable(self, module_qn: str) -> frozenset[str]:
        if (reachable := self._cpp_namespaces.get(module_qn)) is None:
            root = self._cached_module_root(module_qn)
            reachable = reachable_namespaces(root) if root else frozenset()
            self._cpp_namespaces[module_qn] = reachable
        return reachable

    def _cpp_own_namespaces(self, module_qn: str) -> frozenset[str]:
        """The namespaces a file and the header of its name define members of."""
        if (own := self._cpp_defining.get(module_qn)) is None:
            paths = self.type_inference.module_qn_to_file_path
            path = paths.get(module_qn)
            named = path and path.with_suffix("")
            files = [
                qn
                for qn in (module_qn, *self._cpp_unit(module_qn))
                if named and qn in paths and paths[qn].with_suffix("") == named
            ]
            roots = map(self._cached_module_root, files)
            own = frozenset(
                space for root in roots if root for space in defining_namespaces(root)
            )
            self._cpp_defining[module_qn] = own
        return own

    def _cpp_dealiased(self, written: str, module_qn: str) -> str:
        """What the alias `written` stands for, unless it is no alias here.

        `using Statement = std::variant<...>;` in `namespace yul` says nothing
        about the `Statement` a file in `namespace frontend` includes.
        """
        spelling = self._dealias_type(written)
        if spelling == written or cs.SEPARATOR_DOT in written:
            return spelling
        paths = self.type_inference.module_qn_to_file_path
        unit = self._cpp_unit(module_qn)
        is_class = any(
            module_qn_for_entity(qn, paths) in unit
            and self._cpp_space_of(qn, written) in self._cpp_reachable(module_qn)
            for qn in self._cpp_classes_ending(written)
        )
        return written if is_class else spelling

    def _cpp_type_spellings(self, written: str, spelling: str) -> list[str]:
        # A nested class named through an alias (e.g. Table::Iterator
        # where Table aliases SkipList) keeps that scope before leaf lookup.
        owner, _, leaf = spelling.rpartition(cs.SEPARATOR_DOT)
        names = [spelling]
        if spelling != written and (within := written.rpartition(cs.SEPARATOR_DOT)[0]):
            # What an alias stands for is written from the alias's own scope.
            names.insert(0, f"{within}{cs.SEPARATOR_DOT}{spelling}")
        if owner:
            target = self._dealias_type(owner)
            names.append(f"{target}{cs.SEPARATOR_DOT}{leaf}")
            if (aliased := self._dealias_type(leaf)) != leaf:
                names.extend((f"{owner}{cs.SEPARATOR_DOT}{aliased}", aliased))
            names.append(leaf)
        return list(dict.fromkeys(names))

    def _cpp_classes_ending(self, spelling: str) -> list[str]:
        """The C and C++ classes whose qualified name ends in `spelling`."""
        return [
            qn
            for qn in self.function_registry.find_ending_with(spelling)
            if self.function_registry.get(qn) == cs.NodeLabel.CLASS
            and self._module_language(qn) in cs.C_FAMILY_LANGUAGES
        ]

    def _cpp_visible(self, candidates: list[str], module_qn: str) -> list[str]:
        return visible_candidates(
            candidates,
            module_qn,
            self._cpp_unit,
            self.type_inference.module_qn_to_file_path,
        )

    def _resolve_class_qn_from_type(
        self,
        var_type: str,
        import_map: dict[str, str],
        module_qn: str,
        *,
        allow_class_object: bool = True,
    ) -> str:
        if self._module_language(module_qn) == cs.SupportedLanguage.DART:
            return self._dart_visible_type(var_type, module_qn) or ""
        var_type = self._strip_optional(var_type)
        if (
            allow_class_object
            and "[" in var_type
            and (
                target := class_object_target(
                    var_type,
                    import_map,
                    is_defined=lambda name: self._is_defined_in_module(name, module_qn),
                )
            )
        ):
            var_type = target
        if (cpp := self._cpp_type_candidates(var_type, module_qn)) is not None:
            return cpp[0] if len(cpp) == 1 else ""
        if cs.SEPARATOR_DOUBLE_COLON in var_type:
            return self._resolve_rust_class_qn(var_type, module_qn)
        if cs.SEPARATOR_DOT in var_type:
            return self._follow_reexports(var_type)
        if var_type in import_map and not self._is_included_header(
            import_map[var_type], module_qn
        ):
            # A Rust import target is a raw `::`-path (`crate::parse::Parse`) that
            # is not a registry qn; resolve it to the real type node so both
            # local-type dispatch and the external-receiver guard see it as
            # first-party (else its trie fallback is wrongly suppressed).
            target = import_map[var_type]
            if cs.SEPARATOR_DOUBLE_COLON in target:
                return self._resolve_rust_class_qn(target, module_qn)
            return self._follow_reexports(
                target,
                member=self.import_processor.is_js_member_import(module_qn, var_type),
            )
        if (scoped := self._rust_glob_imported_type(var_type, module_qn)) is not None:
            return scoped
        return self._resolve_class_name(var_type, module_qn) or ""

    def _is_included_header(self, target: str, module_qn: str) -> bool:
        # `#include "Utils.h"` maps `Utils` to the header, a file. A receiver
        # declared `Utils utils;` names the class, which that header or
        # another one defines.
        return (
            target not in self.function_registry
            and self._module_language(module_qn) == cs.SupportedLanguage.CPP
        )

    def _rust_glob_imported_type(self, name: str, module_qn: str) -> str | None:
        # A Rust type the module brings in by a glob (`use crate::cmd::*;`)
        # has no import-map key of its own. Look it up in the module's
        # namespace the way rustc does, globs and their re-exports included,
        # before the bare-name search can pick a same-named type from
        # anywhere (issue #2542).
        if self._module_language(module_qn) != cs.SupportedLanguage.RUST:
            return None
        return self._rust_scope_type(f"{module_qn}{cs.SEPARATOR_DOT}{name}")

    def _rust_scope_type(self, qn: str) -> str | None:
        hit = self._follow_rust_scope_target(qn)
        return hit[1] if hit is not None and hit[0] in _RS_TYPE_NODE_TYPES else None

    def _strip_optional(self, var_type: str) -> str:
        # An Optional annotation (X | None) names a single concrete class; reduce it
        # so attribute/operator resolution can find that class. Genuine multi-type
        # unions stay unresolved (ambiguous).
        if cs.PY_UNION_SEPARATOR not in var_type:
            return var_type
        non_none = [
            member
            for part in var_type.split(cs.PY_UNION_SEPARATOR)
            if (member := part.strip()) and member != cs.PY_NONE
        ]
        return non_none[0] if len(non_none) == 1 else var_type

    def _follow_reexports(self, class_qn: str, *, member: bool = False) -> str:
        if class_qn in self.function_registry:
            return class_qn
        # A JS/TS barrel passes on only what it exports: a type it imports
        # for its own use must not type a receiver through it (#2560).
        followed = self.import_processor.follow_module_reexports(
            class_qn,
            self.type_inference.module_qn_to_file_path,
            self.function_registry,
            member=member,
        )
        if (
            followed in self.function_registry
            or self._module_language(followed) != cs.SupportedLanguage.RUST
        ):
            return followed
        # A Rust glob re-export (`pub use inner::*;`) binds no name the walk
        # above can follow, so a type exported through one stayed a dead
        # qn and every method called on it lost its edge (issue #2542).
        return self._rust_scope_type(followed) or followed

    def _try_resolve_method(
        self, class_qn: str, method_name: str, separator: str = cs.SEPARATOR_DOT
    ) -> tuple[str, str] | None:
        # A class-body alias of the name (issue #2620) lists every method
        # the member may hold, its own `def` included when that survives.
        if alias := self._member_alias(class_qn, method_name):
            return alias
        method_qn = f"{class_qn}{separator}{method_name}"
        if method_qn in self.function_registry:
            return self.function_registry[method_qn], method_qn
        return self._resolve_inherited_method(class_qn, method_name)

    def class_holds_member(self, class_qn: str, name: str) -> bool:
        """Whether a class, or one it inherits from, has a member `name`."""
        return self.function_registry.binds_non_method(class_qn, name) or (
            self._try_resolve_method(class_qn, name) is not None
        )

    @property
    def last_resolution(self) -> str:
        return resolution_label(self.last_verdict)

    @last_resolution.setter
    def last_resolution(self, label: str) -> None:
        self.last_verdict = label

    def reset_resolution_caches(self) -> None:
        # The watch pass deletes EVERY CALLS edge and recomputes them
        # against re-parsed state; answers cached from the previous pass
        # (and wildcard entries keyed by dict id, which recycles) must
        # not survive into the recompute. The derived-structure memos
        # reset with them: a second trait implementer created mid-watch
        # must retire the sole-implementer companion edge, exactly as a
        # fresh full run would.
        self._simple_resolution_cache.clear()
        self.type_inference.reset_resolution_caches()
        self._resolution_labels.clear()
        self._wildcard_cache.clear()
        self._rust_traits_by_type = None
        self._interface_impl_cache = None
        self._protocol_impl_cache = None
        self._subclass_map_cache = None
        self._protocol_classes_cache = None
        self._struct_impl_cache.clear()
        self._cpp_free_operators.clear()
        # The qn -> language memo goes too: after a same-stem replacement
        # across languages (`util.rs` deleted, `util.py` added) the bare qn
        # `proj.util` now names a Python module, and a stale RUST answer
        # makes `_languages_can_call` drop the candidate a clean index
        # resolves (issue #1575).
        self._module_language_cache.clear()
        # A re-parsed C file may include other headers.
        self._c_includers_cache = None
        self._c_unit_reach_cache.clear()
        self._cpp_headers.clear()
        self._cpp_namespaces.clear()
        self._cpp_outer_definitions = None
        self._cpp_scoped_types.clear()
        self._cpp_defining.clear()
        self._cpp_included = None
        self._cpp_header_names.clear()
        self._cpp_macros = None
        self._cpp_macro_names.clear()
        self._cpp_minimums.clear()
        # A re-parsed PHP file may have moved a class between namespaces.
        self._php_class_namespaces.clear()
        # Or given a member another type.
        self.php_members.clear()
        # Or changed which traits it uses and which methods it takes.
        self._php_composition_memo.clear()
        # Or a class its bases, or a member it defines.
        self._py_class_orders.clear()
        self._py_super_members.clear()
        # Or a re-parsed Dart one declare a mixin as a class, or back.
        self._dart_mixin_memo.clear()
        self._dart_local_binding_spans.clear()
        # Or a re-parsed Python one assign other instance attributes.
        self._py_instance_attrs_memo.clear()
        self._php_cased_index = None
        self._php_namespace_modules = None
        self._php_fqcn_bases_cache = None
        # A re-parsed TS file may declare a different return.
        self._js_return_class_cache.clear()
        self._module_variable_types.clear()
        # The rel-path -> module qn inverse rebuilds only when its size
        # differs from `module_qn_to_file_path`; a rename removes one entry
        # and adds one, so the size is unchanged and the memo would keep the
        # old path and never learn the new one, and every JEDI fact
        # targeting the renamed file would miss its declared location.
        self._py_rel_to_module.clear()
        self._py_module_ast_cache.clear()
        self._py_module_line_starts_cache.clear()
        self._py_reexport_cache.clear()
        self._py_may_bind_cache.clear()
        self._py_module_cycle_cache.clear()
        self._py_module_direct_deps_cache.clear()
        self._py_local_import_names_cache.clear()
        self._py_module_names.clear()
        self._go_files_by_package = None
        self._go_package_functions.clear()
        self._py_possible_targets_cache.clear()
        # The C# chained-receiver memo (issue #1800) is a resolution cache
        # like the rest and expires with them: it is keyed by byte span, and a
        # re-parsed file's spans name different code. Reached through the
        # PRIVATE attribute so a project with no C# does not build an engine
        # just to clear an empty dict.
        if (csharp := self.type_inference._csharp_type_inference) is not None:
            csharp.clear_call_memo()
        # The Java class headers (issue #2470) were read off the trees the
        # last pass saw; a re-parsed superclass must be walked again.
        self.type_inference.reset_java_memos()

    def resolve_function_call(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
        class_context: str | None = None,
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
        constructing: bool = False,
        receiver: cs.CallReceiver = cs.CallReceiver.OTHER,
        call_node: Node | None = None,
        *,
        require_bound_receiver: bool = False,
    ) -> tuple[str, str] | None:
        """`constructing`: the call is a Java/C# `new X(...)`, so `call_name`
        names a TYPE and the simple-name fallback must not offer a method or
        function that merely shares the name. `receiver`: what the call is
        made on, which PHP's, C/C++'s and Dart's call names do not say. A
        call with none (`count($xs)`, `max(a, b)`) names no method of
        another class; one on the caller's own object (`this->label()`,
        `$this->label()`) may reach a method its class inherits, as a C++
        call with none may. For a chain (`make()->label()`) it says the same
        of the chain's first call. `call_node`: the call itself, by which a
        Go call is answered from the Rust engine's callees while they are
        held (`go_engine_callees`). A Dart tear-off sets
        `require_bound_receiver` to stop before external or untyped guesses."""
        self.last_resolution = cs.EdgeResolution.EXACT
        self.last_bound_member = None
        self.cpp_typed_member = None
        if (
            language == cs.SupportedLanguage.GO
            and (held := self.go_engine_callees) is not None
        ):
            return self._go_engine_callee(held, call_node, module_qn)
        result = self._reject_class_via_value_receiver(
            self._redirect_protocol_method(
                self._resolve_function_call(
                    call_name,
                    module_qn,
                    local_var_types,
                    class_context,
                    caller_qn,
                    language,
                    call_point,
                    constructing,
                    receiver,
                    require_bound_receiver=require_bound_receiver,
                )
            ),
            call_name,
            module_qn,
            class_context,
            local_var_types,
            language,
        )
        # The probes filter their name-based candidates by crate already;
        # this catches what reached a crate by another name-based route (a
        # receiver typed by a recorded name, a match arm typed by its
        # variant's), since no Rust call can land outside the caller's
        # dependency closure, precise or not (issue #2622).
        if (
            result is not None
            and language == cs.SupportedLanguage.RUST
            and not self._rust_crate_reaches(module_qn, result[1])
        ):
            logger.debug(
                "Dropped Rust call into a crate outside the caller's dependencies: {call_name} -> {qn}",
                call_name=call_name,
                qn=result[1],
            )
            return None
        if result is not None and self._receiver_typed_by_name(call_name, caller_qn):
            # The receiver's class is only what its parameter's name spells
            # (`payload` -> `Payload`): a guess, never an exact binding (#2608).
            self.last_verdict = cs.HeuristicKind.RECEIVER_NAME
        return result

    def _go_engine_callee(
        self,
        held: Mapping[CallSiteKey, GoCallee],
        call_node: Node | None,
        module_qn: str,
    ) -> tuple[str, str] | None:
        # The engine lists a callee for every call the flow walk can reach;
        # one it does not list binds nothing.
        ti = self.type_inference
        key = (
            None
            if call_node is None
            else engine_site_key(
                call_node, module_qn, ti.module_qn_to_file_path, ti.repo_path
            )
        )
        found = None if key is None else held.get(key)
        if found is None:
            return None
        callee, self.last_resolution = found
        return callee

    def _receiver_typed_by_name(self, call_name: str, caller_qn: str | None) -> bool:
        if not caller_qn or cs.SEPARATOR_DOT not in call_name:
            return False
        guessed = self.python_name_typed_params.get(caller_qn)
        return guessed is not None and (
            call_name.split(cs.SEPARATOR_DOT, 1)[0] in guessed
        )

    def _python_receiver_hidden_at(self, call: _CallSite) -> bool:
        # Inside a nested def or lambda that takes a parameter named like the
        # receiver, the name is that parameter; a call whose site is unknown
        # cannot be placed, so it is not trusted either.
        spans = self.python_hidden_receiver_spans.get(call.caller_qn or "")
        if not spans:
            return False
        point = call.call_point
        return point is None or any(start <= point < end for start, end in spans)

    def _resolve_python_self_method(self, call: _CallSite) -> tuple[str, str] | None:
        """`self.m()` / `cls.m()` on the method the enclosing class defines or
        inherits: the static target, `exact` as `this.m()` is in Java or C#.

        Without it the call fell to the bare-name trie and was labelled
        `heuristic` unless the class had a subclass, so `rename` refused
        nearly every Python method (issue #2475). Answered from the class,
        ahead of the module-keyed cache a sibling class would share. An
        abstract stub never runs, so it is left to the dispatch path, which
        prefers the concrete implementation; a name the class does not have
        (a sibling mixin's) keeps the paths below.
        """
        if (
            not call.class_context
            or call.constructing
            or not self._is_python_call(call)
        ):
            return None
        receiver, _, method_name = call.call_name.partition(cs.SEPARATOR_DOT)
        if (
            receiver not in _PY_SELF_RECEIVERS
            or not method_name
            or cs.SEPARATOR_DOT in method_name
            # An annotated receiver (`self: B` in a method of `A`) names its
            # own type; the typed-receiver lookup below honours it, where
            # the enclosing class would bind `A.m` (Greptile, PR #2953).
            or (call.local_var_types and receiver in call.local_var_types)
            # A body that assigns the receiver (`self = factory()`) may call
            # through a value whose type nothing inferred, so the enclosing
            # class is no certain target (CodeRabbit, PR #2908).
            or receiver
            in self.python_rebound_receivers.get(call.caller_qn or "", frozenset())
            # Only the method's bound receiver is the class's instance: a
            # static method's `self` is whatever its caller passed, and so
            # is `cls` in `def run(self, cls)` (CodeRabbit, Greptile, PR
            # #2908).
            or self.python_bound_receivers.get(call.caller_qn or "") != receiver
            or self._python_receiver_hidden_at(call)
        ):
            return None
        if method_name.startswith(cs.PY_NAME_DUNDER) and not method_name.endswith(
            cs.PY_NAME_DUNDER
        ):
            # `self.__m()` in `D` looks up `_D__m`: only D's own `__m` is it,
            # never a base's, which Python stores as `_B__m` (CodeRabbit, PR
            # #2908).
            own_qn = f"{call.class_context}{cs.SEPARATOR_DOT}{method_name}"
            target = (
                (self.function_registry[own_qn], own_qn)
                if own_qn in self.function_registry
                else None
            )
        else:
            target = self._method_by_mro(call.class_context, method_name)
        if (
            target is None
            or self.function_registry.is_abstract(target[1])
            or self._unknown_base_may_bind_first(call.class_context, method_name)
            or self._instance_attribute_shadows(call.class_context, method_name)
        ):
            return None
        self.last_resolution = cs.EdgeResolution.EXACT
        return target

    def python_class_mro(self, class_qn: str) -> list[str]:
        """The class and its bases in Python's method resolution order."""
        return self._c3_mro(class_qn)

    def _instance_attribute_shadows(self, class_qn: str, name: str) -> bool:
        # An attribute the class or a base assigns on its instances
        # (`self.m = callback`) is found before any class's `m`, so
        # `self.m()` may call the value (CodeRabbit, PR #2908).
        return any(
            name in self._python_instance_attributes(owner)
            for owner in self._c3_mro(class_qn)
        )

    def _python_instance_attributes(self, class_qn: str) -> frozenset[str]:
        module_qn = module_qn_for_entity(
            class_qn, self.type_inference.module_qn_to_file_path
        )
        if module_qn is None:
            return frozenset()
        if (by_class := self._py_instance_attrs_memo.get(module_qn)) is None:
            by_class = {}
            root = self._cached_module_root(module_qn)
            stack = [root] if root is not None else []
            while stack:
                node = stack.pop()
                if node.type == cs.TS_PY_CLASS_DEFINITION and (
                    name := safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
                ):
                    # Same-named classes in one module: either may be it.
                    by_class[name] = by_class.get(
                        name, frozenset()
                    ) | instance_attribute_names(node)
                stack.extend(node.children)
            self._py_instance_attrs_memo[module_qn] = by_class
        return by_class.get(class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1], frozenset())

    def _unknown_base_may_bind_first(self, class_qn: str, method_name: str) -> bool:
        """Whether a base the graph holds no class for may bind `method_name`
        ahead of the class that does along the C3 order: in
        `class D(ExternalBase, B)`, `self.m()` runs `ExternalBase.m` if it
        has one, not `B.m` (CodeRabbit, PR #2908). A builtin or stdlib base
        is read for the name; any other one may bind anything."""
        registry = self.function_registry
        for owner in self._c3_mro(class_qn):
            if registry.get(owner) is None:
                if external_class_may_bind(owner, method_name):
                    return True
                continue
            if (
                f"{owner}{cs.SEPARATOR_DOT}{method_name}" in registry
                or self._member_alias(owner, method_name)
                or registry.binds_non_method(owner, method_name)
            ):
                return False
        return False

    def python_instance_method(
        self, class_qn: str, name: str
    ) -> tuple[str, str] | None:
        """The method `name` surely runs on an instance of `class_qn`: no base
        the graph does not hold may define it first, and no attribute the
        instance gets hides it."""
        if self._unknown_base_may_bind_first(
            class_qn, name
        ) or self._instance_attribute_shadows(class_qn, name):
            return None
        return self._method_by_mro(class_qn, name)

    def _method_by_mro(self, class_qn: str, method_name: str) -> tuple[str, str] | None:
        """The `method_name` a lookup on `class_qn` runs: its own, else the
        first base in its C3 method resolution order that binds it. For
        `D(B, C)` with `B(A)` that is D, B, A, C, where a breadth-first walk
        of the bases meets C before A (Greptile, PR #2908). A class-body alias
        or value binds the name along the same order (issue #2620), as in
        `_try_resolve_method`."""
        if alias := self._member_alias(class_qn, method_name):
            return alias
        own_qn = f"{class_qn}{cs.SEPARATOR_DOT}{method_name}"
        if own_qn in self.function_registry:
            return self.function_registry[own_qn], own_qn
        if self.function_registry.binds_non_method(class_qn, method_name):
            return None
        return self._resolve_inherited_along_mro(self._c3_mro(class_qn), method_name)

    def _is_python_local_name(self, call: _CallSite) -> bool:
        if not call.caller_qn or cs.SEPARATOR_DOT in call.call_name:
            return False
        local = self.python_local_names.get(call.caller_qn)
        if local is None or call.call_name not in local:
            return False
        if call.call_name in self._python_local_import_names(call.module_qn):
            scope_kind, _ = self._py_scope_visible_import(
                call.module_qn, call.call_name, call.caller_qn, call.call_point
            )
            if scope_kind == "local_import":
                return False
        return True

    def _is_js_parameter_name(self, call: _CallSite) -> bool:
        if not call.caller_qn or not (
            params := self.js_parameter_names.get(call.caller_qn)
        ):
            return False
        head, dot, _ = call.call_name.partition(cs.SEPARATOR_DOT)
        if head not in params:
            return False
        if not dot:
            return True
        # A parameter hides an imported namespace for this caller only.
        # A known local type can still resolve the member on its own.
        return head in self.import_processor.import_mapping.get(
            call.module_qn, {}
        ) and not (call.local_var_types and head in call.local_var_types)

    def _receiver_is_untyped_shadow(
        self,
        call_name: str,
        caller_qn: str | None,
        local_var_types: dict[str, str] | None,
    ) -> bool:
        if not caller_qn or cs.SEPARATOR_DOT not in call_name:
            return False
        shadowed = self.python_shadowed_imports.get(caller_qn)
        if not shadowed:
            return False
        head = call_name.split(cs.SEPARATOR_DOT, 1)[0]
        return head in shadowed and not (local_var_types and head in local_var_types)

    def _resolve_inline_receiver_call(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> tuple[bool, tuple[str, str] | None]:
        """`(a / b).m()`, `(x or y).m()`: resolve `m` on the receiver's type.

        A parenthesised receiver never becomes a variable, so nothing typed
        it, and `_is_method_chain` does not see it either (it looks for a
        segment holding both parens); the call fell all the way to the trie,
        which matched `m` by name against every class defining it (issue
        #1893, the call-site half of #1868). The receiver text is handed to
        the same rules an assignment gets. Returns (handled, result): handled
        with a result when the method resolves on the inferred class; handled
        with None when the receiver IS typed but its class is not one the
        project defines (`pathlib.Path`), which is a known non-edge rather
        than a licence to guess; not handled when nothing can be inferred.
        """
        parts = _split_receiver_chain(call_name)
        if (
            parts is None
            or len(parts) < 2
            or not parts[0].startswith(cs.CHAR_PAREN_OPEN)
        ):
            return False, None
        receiver = cs.SEPARATOR_DOT.join(parts[:-1])
        method = parts[-1].split(cs.CHAR_PAREN_OPEN, 1)[0]
        receiver_type = (
            self.type_inference.python_type_inference._get_inline_expression_type(
                receiver, module_qn, local_var_types
            )
        )
        if not receiver_type:
            return False, None
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        class_qn = self._resolve_class_qn_from_type(
            receiver_type, import_map, module_qn
        )
        if class_qn and (hit := self._try_resolve_method(class_qn, method)):
            return True, hit
        return True, None

    def _reject_class_via_value_receiver(
        self,
        result: tuple[str, str] | None,
        call_name: str,
        module_qn: str,
        class_context: str | None = None,
        local_var_types: dict[str, str] | None = None,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str] | None:
        """Drop a CLASS answer for `value.Name()` -- a value never constructs.

        Two independent paths reach a class by discarding the receiver and
        looking the trailing name up on its own: `_try_resolve_module_method`
        (same module) and `_try_resolve_via_trie` (cross module). Both then look
        like construction to the emit site, which records INSTANTIATES for any
        callee that resolved to a Class.

        So `err.Error()` on a stdlib error became "constructs the first-party
        `Error` struct", and `buf.String()` on a `bytes.Buffer` became
        "constructs `render.text.String`". Go is worst hit because `Error()` and
        `String()` are its two most idiomatic interface methods, but Python
        reproduces it identically (issue #1641).

        The receiver decides. `Outer.Inner()` IS a genuine instantiation whose
        receiver is a class, and `pkg.Thing()` one whose receiver is a module,
        so this rejects only a receiver that resolves to neither -- an ordinary
        identifier holding a value. Guarding here rather than at either lookup
        keeps one rule for both paths; JS/TS and Dart already carry their own
        version of it further down (`_resolve_two_part_call`, the unique-member
        gate), which is why neither reproduced.
        """
        if result is None or result[0] != cs.NodeLabel.CLASS:
            return result
        # `::` and `:` are static paths (`Type::new`, `Class::method`), where a
        # type receiver is the normal spelling; only a `.` receiver can be a value.
        if cs.SEPARATOR_DOT not in call_name:
            return result
        receiver = call_name.rsplit(cs.SEPARATOR_DOT, 1)[0]
        # `::` is a static path (`Type::new`), where a type receiver is the
        # normal spelling. A BARE `:` is not: in Python it is a slice or a dict
        # key inside the receiver expression (`xs[1:2].Error()`), and exempting
        # on it let the defect straight through.
        if cs.SEPARATOR_DOUBLE_COLON in receiver:
            return result
        if (
            language == cs.SupportedLanguage.CSHARP
            and self._try_resolve_csharp_qualified_call(
                call_name, module_qn, local_var_types
            )
        ):
            return result
        if self._receiver_names_a_type_or_module(
            receiver, module_qn, result[1], class_context, local_var_types
        ):
            return result
        # The member lookup that produced `result` searches by bare name and
        # can land on a same-named class nested in ANOTHER type (`Other.Inner`
        # for `Outer.Inner()`). Rejecting that answer must not lose the
        # construction the call spells out, so resolve the member under the
        # receiver class itself, walking its bases (#1759 review).
        member = call_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if redirected := self._nested_class_under_receiver(receiver, module_qn, member):
            return cs.NodeLabel.CLASS, redirected
        logger.debug(ls.CALL_UNRESOLVED, call_name=call_name)
        return None

    def _nested_class_under_receiver(
        self, receiver: str, module_qn: str, member: str
    ) -> str | None:
        """`<receiver class>.<member>` when the receiver names a class that
        declares (or inherits) a nested class called `member`."""
        head, _, rest = receiver.partition(cs.SEPARATOR_DOT)
        if not head or not head.isidentifier():
            return None
        base = self._receiver_base_qn(head, module_qn)
        if base is None:
            return None
        owner = base if not rest else f"{base}{cs.SEPARATOR_DOT}{rest}"
        if self.function_registry.get(owner) != cs.NodeLabel.CLASS:
            return None
        for ancestor in self._mro(owner):
            candidate = f"{ancestor}{cs.SEPARATOR_DOT}{member}"
            if self.function_registry.get(candidate) == cs.NodeLabel.CLASS:
                return candidate
        return None

    def _receiver_names_a_type_or_module(
        self,
        receiver: str,
        module_qn: str,
        # Required rather than defaulted: an omitted resolved qn would make the
        # nesting check answer False and silently reject every `self.Inner()`
        # and typed-local construction, with no error to notice.
        resolved_qn: str,
        class_context: str | None = None,
        local_var_types: dict[str, str] | None = None,
    ) -> bool:
        """Whether a receiver expression names something constructible-through.

        A class (nested-class construction), or a module/package the caller
        imported. Anything else -- a parameter, a field, a chained call -- holds
        a VALUE at runtime.

        `self`/`cls`/`this` and a local typed to a class are the awkward cases:
        the receiver is spelled as a value but `self.Inner()` and `o.Inner()`
        really do construct a nested class, and the receiver-aware paths upstream
        resolve them correctly. Dropping them would delete edges `origin/main`
        gets right, so both are consulted here rather than judged by name.
        """
        head, _, rest = receiver.partition(cs.SEPARATOR_DOT)
        if not head or not head.isidentifier():
            return False
        # Single-segment only: `self.err.Error()` reaches a FIELD, an ordinary
        # value, so a chain falls through to the namespace resolution below.
        if not rest and self._receiver_owns_nested_class(
            head, module_qn, resolved_qn, class_context, local_var_types
        ):
            return True
        base = self._receiver_base_qn(head, module_qn)
        if base is None:
            return False
        # Resolve the WHOLE receiver, not just its head. `mod_a.instance` has a
        # module for a head and a value for a tail, and judging it by the head
        # alone accepted `mod_a.instance.Error()` -- the original defect reached
        # through one more segment. Being imported also says nothing about KIND:
        # `from m import instance` and `import m` both land in the map, and only
        # the second is a namespace.
        full = base if not rest else f"{base}{cs.SEPARATOR_DOT}{rest}"
        # A CLASS receiver constructs only its own nested classes: the member
        # lookup that produced `resolved_qn` falls back to a search by the
        # bare member name, which can land on a same-named class nested in
        # another type, and an alias receiver has no precise member path at
        # all (CodeRabbit, #1759). A module receiver keeps the namespace
        # check.
        if self.function_registry.get(full) == cs.NodeLabel.CLASS:
            return self._class_is_nested_in(resolved_qn, full)
        return self._import_target_is_a_namespace(full)

    def _receiver_owns_nested_class(
        self,
        head: str,
        module_qn: str,
        resolved_qn: str,
        class_context: str | None,
        local_var_types: dict[str, str] | None,
    ) -> bool:
        """Whether `head` names a type whose OWN nested class is being built.

        `self`/`cls`/`this` and a local typed to a class are spelled as values
        but really do construct: `self.Inner()` is a nested-class construction,
        while `self.Error()` naming a module-level `Error` is the #1641 defect
        wearing a new receiver. So each admits only a class nested in its type.
        """
        if head in cs.SELF_RECEIVER_KEYWORDS and class_context:
            if self._class_is_nested_in(resolved_qn, class_context):
                return True
        if not local_var_types:
            return False
        var_type = local_var_types.get(head)
        if not var_type:
            return False
        typed_qn = self._resolve_class_name(self._strip_optional(var_type), module_qn)
        return bool(
            typed_qn
            and self.function_registry.get(typed_qn) == cs.NodeLabel.CLASS
            and self._class_is_nested_in(resolved_qn, typed_qn)
        )

    def _receiver_base_qn(self, head: str, module_qn: str) -> str | None:
        """The qn the receiver's first segment names, if it names a namespace.

        `_resolve_class_name` follows the import map without checking what it
        landed on, so it answers `mod_a.helper` for an imported FUNCTION named
        `helper`. Confirm the qn it returns really is a Class before trusting
        it; the name alone is not evidence of classness.
        """
        class_qn = self._resolve_class_name(head, module_qn)
        if class_qn and self.function_registry.get(class_qn) == cs.NodeLabel.CLASS:
            return class_qn
        import_map = self.import_processor.import_mapping.get(module_qn) or {}
        if (imported := import_map.get(head)) is not None:
            if self.function_registry.get(
                imported
            ) == cs.NodeLabel.CLASS or self._import_target_is_a_namespace(imported):
                return imported
            # An imported name that is neither a class nor a namespace may be
            # an alias defined in the module it was imported FROM
            # (`from mod_b import Alias` where mod_b says `Alias = Outer`);
            # look it up there (#1672 local review).
            owner_qn, _, alias_name = imported.rpartition(cs.SEPARATOR_DOT)
            return self._class_bound_by_module_alias(alias_name, owner_qn)
        # A module-level `Alias = Outer` names the class it binds: it is an
        # assignment rather than an import, so it is in neither the class
        # lookup nor the import map, and `Alias.Inner()` lost the INSTANTIATES
        # edge `Outer.Inner()` keeps (issue #1672). Only a right-hand side
        # that itself resolves to a Class counts; `inst = make()` still holds
        # a value.
        return self._class_bound_by_module_alias(head, module_qn)

    def _class_bound_by_module_alias(self, name: str, module_qn: str) -> str | None:
        if not name or not module_qn:
            return None
        target = self._module_level_alias_target(name, module_qn)
        if target is None:
            return None
        alias_qn = self._resolve_class_name(target, module_qn)
        if alias_qn and self.function_registry.get(alias_qn) == cs.NodeLabel.CLASS:
            return alias_qn
        return None

    def _module_level_alias_target(self, name: str, module_qn: str) -> str | None:
        """The name a module-level Python `name = Other` binds, or None.

        Reads the module's cached AST rather than a recorded map: the
        definition pass records no module-level assignments, and the
        dotted spelling (`Alias = pkg.Outer`) is kept so the class lookup
        can follow the import it names. The LAST module-level binding
        decides: `Alias = Outer` followed by `Alias = make()` holds a value
        by the time anything runs, so it names nothing (#1672 local review).
        """
        root_node = self._cached_module_root(module_qn)
        if root_node is None:
            return None
        bound: str | None = None
        for assignment in _module_level_assignments(root_node):
            bound = _rebound_alias(assignment, name, bound)
        return bound

    def _cached_module_root(self, module_qn: str) -> Node | None:
        file_path = self.type_inference.module_qn_to_file_path.get(module_qn)
        if file_path is None:
            return None
        entry = self.type_inference.ast_cache.load(file_path)
        # A guard, not a contract: resolver tests drive this with a stub cache
        # whose `load` answers something that is not a (root, language) pair.
        if not isinstance(entry, tuple) or len(entry) != 2:
            return None
        root_node = entry[0]
        return root_node if isinstance(root_node, Node) else None

    def _class_is_nested_in(self, class_qn: str, owner_qn: str) -> bool:
        """Whether `class_qn` is declared inside `owner_qn` or one of its bases.

        `self.Inner()` inside a `Derived(Base)` resolves to `Base.Inner`, which
        is a real construction, so a prefix test against the enclosing type
        alone rejects an edge that is correct. Walking the MRO makes this a
        question about the TYPE rather than about qualified-name spelling.

        The trailing separator is load-bearing: without it `Outer2.Inner` would
        match owner `Outer` and a sibling class would read as a nested one.
        """
        if not class_qn or not owner_qn:
            return False
        return any(
            class_qn.startswith(f"{ancestor}{cs.SEPARATOR_DOT}")
            for ancestor in self._mro(owner_qn)
        )

    def _import_target_is_a_namespace(self, target: str) -> bool:
        """Whether an imported name refers to something you construct THROUGH.

        A class (`from m import Outer` then `Outer.Inner()`) or a module
        (`import m` then `m.Thing()`). A function, a method or a module-level
        instance is a VALUE, and `value.Name()` is a method call however it
        arrived in scope.
        """
        kind = self.function_registry.get(target)
        if kind is not None:
            return kind == cs.NodeLabel.CLASS
        # Unregistered, so it is a module IFF the registry holds anything under
        # its qn. A module node itself is not in the function registry, but its
        # contents are; an imported instance has an empty subtree.
        #
        # The label check above must stay FIRST: `has_prefix` counts the
        # target itself, so an imported function reports one descendant
        # (itself) and a prefix-only test would call it a namespace. An
        # existence test, not a listing: this runs once per call through an
        # imported module (issue #2919).
        return self.function_registry.has_prefix(target)

    def _resolve_js_prototype_sibling(
        self,
        call_name: str,
        caller_qn: str | None,
        language: cs.SupportedLanguage | None,
        module_qn: str,
        call_point: int | None,
    ) -> tuple[str, str] | None:
        # Only a two-part `this.m` call in a JS/TS caller qualifies; the caller's
        # parent scope (module.Date for Date.prototype.strftime) is where the
        # prototype siblings were registered. A module-level caller degrades to
        # the same module-method lookup the CommonJS fallback performs.
        # A dotless caller_qn has no parent scope: rsplit would return the
        # caller itself and the lookup would land on the caller's own NESTED
        # function, which `this.m` never names.
        if language not in cs.JS_TS_LANGUAGES or not caller_qn:
            return None
        if cs.SEPARATOR_DOT not in caller_qn:
            return None
        if not call_name.startswith(cs.JS_THIS_CALL_PREFIX):
            return None
        method_name = call_name[len(cs.JS_THIS_CALL_PREFIX) :]
        if not method_name or cs.SEPARATOR_DOT in method_name:
            return None
        parent_scope = caller_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        if (
            call_point is not None
            and self.function_registry.get(parent_scope) == NodeType.FUNCTION
            and (root := self._cached_module_root(module_qn)) is not None
            and prototypes.in_literal_arrow(root, call_point)
        ):
            # The arrow's `this` is the one around the literal.
            parent_scope = self._parent_qn(parent_scope)
        method_qn = f"{parent_scope}{cs.SEPARATOR_DOT}{method_name}"
        if func_type := self.function_registry.get(method_qn):
            return func_type, method_qn
        if self.function_registry.get(parent_scope) == NodeType.FUNCTION:
            return self._js_inherited_prototype_member(parent_scope, method_name)
        return None

    def _js_inherited_prototype_member(
        self, constructor: str, method: str
    ) -> tuple[str, str] | None:
        # The nearest base whose prototype has the member: a function a base
        # constructor only nests is private to it, though its qualified name
        # is spelled like a member's.
        queue = deque(self.class_inheritance.get(constructor, ()))
        seen = {constructor}
        while queue:
            base = self._follow_reexports(queue.popleft())
            if base in seen:
                continue
            seen.add(base)
            if self.function_registry.get(base) == NodeType.CLASS:
                return self._js_instance_member(base, method)
            member = f"{base}{cs.SEPARATOR_DOT}{method}"
            if (
                kind := self.function_registry.get(member)
            ) and method in self.type_inference.js_prototype_members(base):
                return kind, member
            queue.extend(self.class_inheritance.get(base, ()))
        return None

    def _resolve_enclosing_scope(
        self,
        call_name: str,
        caller_qn: str | None,
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
        receiver: cs.CallReceiver = cs.CallReceiver.NONE,
    ) -> tuple[str, str] | None:
        if not caller_qn or cs.SEPARATOR_DOT in call_name:
            return None

        # A class nested in a function does not hide that function's lexical
        # bindings from its methods. Skip the class itself (#3337). PHP also
        # spells $this->f() as f here, so use the call's receiver there.
        scope: str | None = caller_qn
        lexical = language in cs.JS_TS_LANGUAGES or (
            language in {cs.SupportedLanguage.PYTHON, cs.SupportedLanguage.PHP}
            and receiver is cs.CallReceiver.NONE
        )
        python = lexical and language == cs.SupportedLanguage.PYTHON
        while scope is not None:
            if (
                scope == caller_qn
                or not lexical
                or self.function_registry[scope] in _SCOPING_PARENT_TYPES
            ) and (hit := self._probe_scope(scope, call_name, language)):
                return hit
            if python and self._python_scope_settles(scope, call_name):
                return None
            scope = self._scope_outside(scope, module_qn)
        return None

    def _scope_outside(self, scope: str, module_qn: str) -> str | None:
        """The definition `scope` stands in, None once that is the module."""
        outer = scope.rpartition(cs.SEPARATOR_DOT)[0]
        if outer == module_qn or outer not in self.function_registry:
            return None
        return outer

    def _python_scope_settles(self, scope: str, name: str) -> bool:
        """Whether a function on the way out decides `name`: it binds the name
        itself, or declares it `global`, which skips every function around it
        for its own reads and those of the functions inside it."""
        facts = self.python_function_scopes.get(scope)
        return facts is not None and (name in facts.own or name in facts.module_names)

    def _probe_scope(
        self, scope: str, call_name: str, language: cs.SupportedLanguage | None
    ) -> tuple[str, str] | None:
        # One step of the scope-chain walk: the name defined directly in
        # `scope`, then in its variant-stripped form, then `scope`'s own
        # body-scoped name.
        return (
            self._scope_candidate(scope, call_name, language)
            or self._dup_variant_scope_candidate(scope, call_name, language)
            or self._own_body_scoped_name(scope, call_name)
        )

    def _own_body_scoped_name(
        self, scope: str, call_name: str
    ) -> tuple[str, str] | None:
        # A JS/TS named function expression's name is in scope inside its own
        # body, the one place a bare call can reach it by that name (issue
        # #2402). Answered from the caller's scope chain, ahead of the
        # module-keyed cache, since callers elsewhere must not see it. The
        # natural qn is what the same-module probe used to return, so the
        # `@line` variants fan out exactly as they did.
        if not self.function_registry.is_body_scoped_name(scope):
            return None
        natural = qn_markers.natural_qn(scope)
        if natural.rsplit(cs.SEPARATOR_DOT, 1)[-1] != call_name:
            return None
        target = natural if natural in self.function_registry else scope
        return self.function_registry[target], target

    def _name_hidden_in_body(self, qualified_name: str) -> bool:
        # A JS/TS function expression's own name, which only its body can call
        # (issue #2402). A same-named definition beside it (an `@line`
        # variant) keeps the name bound, so the variant group stays nameable
        # and fans out as before.
        registry = self.function_registry
        if not registry.is_body_scoped_name(qualified_name):
            return False
        return all(
            registry.is_body_scoped_name(variant)
            for variant in registry.variants(qn_markers.natural_qn(qualified_name))
        )

    def _scope_candidate(
        self, scope: str, call_name: str, language: cs.SupportedLanguage | None
    ) -> tuple[str, str] | None:
        candidate = f"{scope}{cs.SEPARATOR_DOT}{call_name}"
        if (
            candidate in self.function_registry
            and self._bare_call_allowed(language, candidate)
            and not self._name_hidden_in_body(candidate)
        ):
            return self.function_registry[candidate], candidate
        return None

    def _dup_variant_scope_candidate(
        self, scope: str, call_name: str, language: cs.SupportedLanguage | None
    ) -> tuple[str, str] | None:
        # A duplicate-variant caller (a def rebinding a name an earlier def
        # already holds registers as `command@168`) owns nested defs the
        # def pass registers under the NATURAL qn (`command.decorator`);
        # probe the variant-stripped scope too, or the call falls to the
        # module trie and mis-binds to a sibling's same-named nested.
        # The stripped form, not the presence of the marker character: a C#
        # verbatim identifier (`@event`) carries the character without a
        # marker, and re-probing the identical scope is wasted work that can
        # only re-bind what the caller already tried (issue #2017).
        natural_scope = qn_markers.natural_qn(scope)
        if natural_scope == scope:
            return None
        return self._scope_candidate(natural_scope, call_name, language)

    def _bare_call_allowed(
        self, language: cs.SupportedLanguage | None, qn: str
    ) -> bool:
        # A bare Rust path NEVER names a method: inherent methods are
        # reachable only via self./Self::/Type:: (rustc-verified; the bare
        # spelling calls the module item, issue #1011). Nor does a Go call
        # with no selector: it names a local value or a package-level
        # function, and a method needs `u.f()` (issue #3783). Other
        # languages keep their scope-chain semantics, except that no bare
        # name reaches a JS/TS object literal's function value (#2435).
        if self._only_object_members(qn):
            return False
        return (
            language not in _BARE_NAME_NEVER_METHOD_LANGUAGES
            or self.function_registry[qn] != cs.NodeLabel.METHOD.value
        )

    def _only_object_members(self, qualified_name: str) -> bool:
        # A JS/TS object literal's function value is reached through its
        # object (`options.retry.delay()`), never by its key alone, although
        # its qn reads like a name the enclosing scope declares (issue
        # #2435). A real binding of the same name in its `@line` group keeps
        # the group nameable; `lexical_call_targets` then drops the members
        # from the call's fan-out.
        registry = self.function_registry
        if not registry.is_object_member(qualified_name):
            return False
        return all(
            registry.is_object_member(variant)
            for variant in registry.variants(qn_markers.natural_qn(qualified_name))
        )

    def lexical_call_targets(
        self,
        call_name: str,
        module_qn: str,
        targets: list[str],
        caller_qn: str | None = None,
    ) -> list[str]:
        """The members of a bare call's `@line` group its name can reach.

        `function delay` and `{delay: () => 0}` in one file share a group, and
        the bare name means the declaration, not the object's value (issue
        #2435). A name the module imports is left whole: the import may bind
        a module's exported object member, which it does reach by name.
        Inside a JS/TS named function expression's own body, its name is that
        expression and shadows every same-named declaration (issue #2402).
        """
        if len(targets) < 2 or cs.SEPARATOR_DOT in call_name:
            return targets
        registry = self.function_registry
        if self._calls_own_body_name(call_name, caller_qn, targets):
            # Same-named function expressions keep their spread (#2403).
            return [qn for qn in targets if registry.is_body_scoped_name(qn)]
        if call_name in self.import_processor.import_mapping.get(module_qn, {}):
            return targets
        bound = [qn for qn in targets if not registry.is_object_member(qn)]
        return bound or targets

    def _calls_own_body_name(
        self, call_name: str, caller_qn: str | None, targets: list[str]
    ) -> bool:
        # The caller is a body-scoped function expression in the call's
        # `@line` group, calling the group's name: its own name, which inside
        # its body binds to it alone, whatever else shares the group.
        if caller_qn is None or caller_qn not in targets:
            return False
        if not self.function_registry.is_body_scoped_name(caller_qn):
            return False
        natural = qn_markers.natural_qn(caller_qn)
        return natural.rsplit(cs.SEPARATOR_DOT, 1)[-1] == call_name

    def _protocol_impl_map(self) -> dict[str, str]:
        # A Protocol stub never runs; the concrete implementer does. Map each
        # XxxProtocol to a unique non-Protocol class named Xxx (the suffix
        # convention disambiguates the real impl from test mocks or other
        # structural conformers, which structural matching alone cannot).
        if self._protocol_impl_cache is not None:
            return self._protocol_impl_cache
        sep = cs.SEPARATOR_DOT
        protocols: set[str] = set()
        classes_by_simple: dict[str, list[str]] = defaultdict(list)
        for qn, bases in self.class_inheritance.items():
            classes_by_simple[qn.rsplit(sep, 1)[-1]].append(qn)
            if any(base.rsplit(sep, 1)[-1] == cs.PY_PROTOCOL for base in bases):
                protocols.add(qn)
        impl: dict[str, str] = {}
        for protocol_qn in protocols:
            simple = protocol_qn.rsplit(sep, 1)[-1]
            if simple == cs.PY_PROTOCOL or not simple.endswith(cs.PY_PROTOCOL):
                continue
            base_name = simple[: -len(cs.PY_PROTOCOL)]
            candidates = [
                qn for qn in classes_by_simple.get(base_name, []) if qn not in protocols
            ]
            if len(candidates) == 1:
                impl[protocol_qn] = candidates[0]
        self._protocol_impl_cache = impl
        return impl

    def _protocol_classes(self) -> set[str]:
        if self._protocol_classes_cache is None:
            sep = cs.SEPARATOR_DOT
            self._protocol_classes_cache = {
                qn
                for qn, bases in self.class_inheritance.items()
                if any(base.rsplit(sep, 1)[-1] == cs.PY_PROTOCOL for base in bases)
            }
        return self._protocol_classes_cache

    def protocol_dispatch_targets(self, callee_qn: str) -> set[tuple[str, str]]:
        # A call resolved to a Protocol stub method (P.M) never runs the stub: the
        # runtime receiver is some conformer, so the sound call graph emits an edge
        # to M on every class that implements P. Gating on the resolved target
        # being a Protocol method keeps this from firing on ordinary calls.
        class_qn, sep, method_name = callee_qn.rpartition(cs.SEPARATOR_DOT)
        if not sep or class_qn not in self._protocol_classes():
            return set()
        protocols = self._protocol_classes()
        # The receiver is a class that implements the Protocol: one defining
        # every method it declares, or its XxxProtocol -> Xxx implementer. A
        # class that merely shares this method's name (an LRU cache's `get`
        # beside a client Protocol's `get`/`set`) is not one (issue #2931).
        conformers = set(self._protocol_structural_implementers(class_qn))
        if named_impl := self._protocol_impl_map().get(class_qn):
            conformers.add(named_impl)
        methods = {
            resolved[1]
            for conformer in conformers
            if (resolved := self._try_resolve_method(conformer, method_name))
        }
        # The definers of a same-named method, read from the registry, which
        # an incremental run holds whole: the class hierarchy those scans
        # walk holds only the re-parsed files' classes then (issue #532).
        required = self._protocol_method_names(class_qn)
        definers = {
            definer: qn
            for qn in self.function_registry.find_ending_with(method_name)
            if (parts := qn.rpartition(cs.SEPARATOR_DOT))[1]
            and parts[2] == method_name
            and (definer := parts[0]) not in protocols
        }
        # The XxxProtocol -> Xxx convention, held to the uniqueness
        # `_protocol_impl_map` asks of it.
        simple = class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        named = [
            definer
            for definer in definers
            if simple != cs.PY_PROTOCOL
            and simple.endswith(cs.PY_PROTOCOL)
            and definer.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            == simple.removesuffix(cs.PY_PROTOCOL)
        ]
        for definer, qn in definers.items():
            if (len(named) == 1 and definer == named[0]) or all(
                self._try_resolve_method(definer, m) for m in required
            ):
                methods.add(qn)
        targets: set[tuple[str, str]] = set()
        # The same reachability bound the simple-name fallback uses applies:
        # nothing written in a language the Protocol's own cannot call into
        # conforms to it (issue #945).
        for qn in self._nameable_candidates(sorted(methods), class_qn):
            definer, dot, name = qn.rpartition(cs.SEPARATOR_DOT)
            if dot and name == method_name and definer not in protocols:
                targets.add((self.function_registry[qn], qn))
        return targets

    def self_dispatch_targets(
        self, class_context: str, method_name: str
    ) -> set[tuple[str, str]]:
        # self.M()/cls.M() statically targets the enclosing class's own or inherited
        # M, and dynamically dispatches to any concrete subclass override of M. Anchor
        # on the ENCLOSING class (not the resolved callee, which the trie may pick as
        # an arbitrary sibling override when M is abstract with several overrides) and
        # emit an edge to the enclosing-class method AND every concrete override, so an
        # override or an abstract base reached only through a self-call is not reported
        # dead.
        if not class_context or not method_name:
            return set()
        targets: set[tuple[str, str]] = set()
        # Skip abstract targets: an @abstractmethod stub never runs (the concrete
        # override does), so it must not be a call target; a concrete sibling/impl
        # wins. Abstract methods only "reached" polymorphically are handled as
        # dead-code roots, not by a spurious CALLS edge.
        if (base := self._method_by_mro(class_context, method_name)) and (
            not self.function_registry.is_abstract(base[1])
        ):
            targets.add(base)
        for subclass_qn in self._concrete_subclasses(class_context):
            # A mixin earlier in the subclass MRO can supply the initializer.
            if method_name == cs.PY_METHOD_INIT:
                if (
                    init := self._method_by_mro(subclass_qn, method_name)
                ) and not self.function_registry.is_abstract(init[1]):
                    targets.add(init)
                continue
            override_qn = f"{subclass_qn}{cs.SEPARATOR_DOT}{method_name}"
            if override_qn in self.function_registry and not (
                self.function_registry.is_abstract(override_qn)
            ):
                targets.add((self.function_registry[override_qn], override_qn))
        # `self.Inner()` where `Inner` is a NESTED CLASS is a construction, not a
        # virtual method call: the name resolves to `Outer.Inner`, which is a
        # Class node, and CALLS may only target a Function/Method/Enum/Type. The
        # construction already reaches the graph as INSTANTIATES plus a CALLS to
        # `__init__`, so a class here is a duplicate the schema rejects outright
        # (issue #1650).
        return {target for target in targets if target[0] != cs.NodeLabel.CLASS.value}

    def js_member_twin_targets(self, callee_qn: str) -> set[tuple[str, str]]:
        # `View.prototype.lookup = function lookup(...)` registers TWO nodes for
        # one method: the prototype path's `View.lookup` and the fn-expr's
        # own-name module-flat `view.lookup`. A call binds one twin and the
        # other reports dead, so the caller edges both (the duplicate-QN
        # keep-both design). Only the same definition is a twin: matching a
        # same-name function by its parent's path paired `Store.get` with the
        # module's own `function get()`, so `s.get()` called both (#3174).
        # Leaves compare without the duplicate marker: a free `lookup` written
        # above makes the fn-expr's name `view.lookup@5`, still the same leaf.
        leaf = qn_markers.natural_qn(callee_qn).rpartition(cs.SEPARATOR_DOT)[2]
        twins: set[tuple[str, str]] = set()
        for qn in self.function_registry.same_definition(callee_qn):
            if qn_markers.natural_qn(qn).rpartition(cs.SEPARATOR_DOT)[2] != leaf:
                continue
            label = self.function_registry.get(qn)
            if label in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD):
                twins.add((str(label), qn))
        return twins

    def go_package_sibling_targets(self, callee_qn: str) -> set[tuple[str, str]]:
        # Go package-level functions are package-scoped, but cgr keys each file as
        # its own module (`pkgdir.file.name`). Two same-package functions with the
        # same name can ONLY be mutually-exclusive build-tag variants (gin's
        # `validate` under `//go:build !nomsgpack` vs `nomsgpack`); the compiler
        # rejects duplicate top-level identifiers in a package otherwise. A bare call
        # resolves to just one file's copy, orphaning the other build's copy; return
        # every same-package same-name package-level sibling so no build variant is
        # reported dead. Revive-only and precise: a same-name function in a DIFFERENT
        # package (different directory) is a distinct function, never a variant, so
        # the package-dir equality guard excludes it.
        file_module_qn, sep, name = callee_qn.rpartition(cs.SEPARATOR_DOT)
        if not sep:
            return set()
        pkg_dir, dsep, _file = file_module_qn.rpartition(cs.SEPARATOR_DOT)
        if not dsep:
            return set()
        clause = self.go_package_names.get(file_module_qn)
        targets: set[tuple[str, str]] = set()
        for qn in self.function_registry.find_ending_with(name):
            label = self.function_registry.get(qn)
            if qn == callee_qn or label != cs.NodeLabel.FUNCTION:
                continue
            other_module, d, other_name = qn.rpartition(cs.SEPARATOR_DOT)
            if not d or other_name != name or other_module == file_module_qn:
                continue
            other_pkg, d2, other_file = other_module.rpartition(cs.SEPARATOR_DOT)
            # Same directory is necessary but not sufficient for same-package: Go
            # permits an external test package (`package p_test`) in a `_test.go` file
            # sharing the directory. Production code can never call a function defined
            # in a `_test.go` file, so exclude such siblings; else a genuinely
            # test-only dead function would be masked as live. A file under
            # another `package` clause (a `//go:build ignore` generator's
            # `package main`) is another package too, never a build variant,
            # and its edge would carry the callee's `exact` label (#2571).
            # A module qn drops its file's extension, so a `gen.py` or
            # `preview.js` beside the package's `.go` files looked like another
            # build variant and `main` called their `render` too (#3026). Only
            # Go code is in a Go package.
            other_clause = self.go_package_names.get(other_module)
            if (
                d2
                and other_pkg == pkg_dir
                and not other_file.endswith(cs.GO_TEST_FILE_SUFFIX)
                and (clause is None or other_clause in (None, clause))
                and self._definition_language(qn, other_module)
                == cs.SupportedLanguage.GO
            ):
                targets.add((label, qn))
        return targets

    def _go_declaring_path(self, declaration_qn: str) -> PurePath | None:
        # The file declaring Go `declaration_qn`, which cgr files directly
        # under that file's module (`pkg.file.Name`). An incremental run
        # parses changed files only, so an unchanged file is known by the
        # repo-relative path its definition was rehydrated with.
        modules = self.type_inference.module_qn_to_file_path
        declaring_qn = declaration_qn.rpartition(cs.SEPARATOR_DOT)[0]
        if (path := modules.get(declaring_qn)) is not None:
            return path
        if rehydrated := self.rehydrated_definition_paths.get(declaration_qn):
            return self.type_inference.repo_path / rehydrated
        return None

    def _go_declaring_dir(self, declaration_qn: str) -> PurePath | None:
        path = self._go_declaring_path(declaration_qn)
        return path.parent if path is not None else None

    def go_declaration_is_visible(self, declaration_qn: str, module_qn: str) -> bool:
        """Whether Go `declaration_qn` is in scope for `module_qn`.

        A directory is not a package: `package m_test` files sit beside
        `package m` files and are a DIFFERENT package, and any `_test.go` is
        compiled only under `go test`. Without this filter a production
        `Error{}` in a third file of the package saw both `types.Error` and a
        same-named `Error` from `m_test.go`, and the ambiguity rule emitted
        nothing (CodeRabbit, #1747). A test file is visible only to a test
        requester of the same package, and within the requester's own
        directory the `package` clauses must agree. A lookup through an
        import is into ANOTHER package, whose clause the requester does not
        share, so only the test rule applies there.

        An incremental run parses changed files only, so an unchanged
        declaring file is known by the path its definition was rehydrated
        with; its clause is unknown then and does not exclude it.
        """
        declaring_path = self._go_declaring_path(declaration_qn)
        if declaring_path is None:
            return True
        declaring_qn = declaration_qn.rpartition(cs.SEPARATOR_DOT)[0]
        requester = self.type_inference.module_qn_to_file_path.get(module_qn)
        requester_is_test = requester is not None and requester.stem.endswith(
            cs.GO_TEST_FILE_SUFFIX
        )
        # The package is the directory, whatever dots the file stems hold
        # (#2616 review); path-less registrations (mock harnesses) group by qn.
        own_package = (
            declaring_path.parent == requester.parent
            if requester is not None
            else declaring_qn.rpartition(cs.SEPARATOR_DOT)[0]
            == module_qn.rpartition(cs.SEPARATOR_DOT)[0]
        )
        if declaring_path.stem.endswith(cs.GO_TEST_FILE_SUFFIX) and not (
            requester_is_test and own_package
        ):
            return False
        if not own_package:
            return True
        requester_package = self.go_package_names.get(module_qn)
        declaring_package = self.go_package_names.get(declaring_qn)
        return (
            requester_package is None
            or declaring_package is None
            or declaring_package == requester_package
        )

    def _go_package_scope(
        self, name: str, module_qn: str, labels: frozenset[NodeType]
    ) -> list[str]:
        # The `labels` definitions an unqualified `name` in Go file `module_qn`
        # can bind through its package block: declared in any file of the same
        # directory and `package` clause, `_test.go` files for test callers
        # only. Every parsed Go file has its clause recorded, so a caller
        # without one is another language and gets no answer here.
        if module_qn not in self.go_package_names:
            return []
        requester = self.type_inference.module_qn_to_file_path.get(module_qn)
        if requester is None:
            return []
        package_dir = requester.parent
        prefix = self._go_package_prefix(module_qn, package_dir)
        return [
            qn
            for qn in go_utils.package_level_definitions(
                self.function_registry,
                name,
                labels,
                lambda qn: (
                    qn.startswith(prefix) and self._go_declaring_dir(qn) == package_dir
                ),
            )
            # The directory alone would let `pkg/helper.py`'s `helper` pass
            # for a Go function of `pkg`.
            if self._definition_language(qn, self._parent_qn(qn))
            == cs.SupportedLanguage.GO
            and self.go_declaration_is_visible(qn, module_qn)
        ]

    def _go_package_prefix(self, module_qn: str, package_dir: PurePath) -> str:
        # `project.dir.`, the qn prefix `base_module_qn` gives every file of
        # `package_dir`: a string test that drops the other packages' same
        # names before any path lookup. Empty, dropping nothing, when the
        # caller's own qn does not carry it.
        parts = go_utils.directory_parts(package_dir, self.type_inference.repo_path)
        if parts is None:
            return ""
        project = self.import_processor.project_name
        prefix = cs.SEPARATOR_DOT.join((project, *parts, ""))
        return prefix if module_qn.startswith(prefix) else ""

    def _try_resolve_go_same_package(
        self, call_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        # `helper()` in `a.go` naming `func helper()` in `b.go` of the same
        # package is as certain as a same-file call: Go shares one namespace
        # across the package's files and rejects a duplicate (#2571). Two
        # candidates are build variants (`h_linux.go`, `h_windows.go`) only
        # when no build compiles them together: the caller then binds the
        # first its builds may hold, labelled by the builds it reaches
        # (`_go_build_targets`), and its sibling fan-out reaches the rest.
        # The name-only fallback took another package's same-named function
        # there, `p_test`'s even, and no variant (#3360 review).
        candidates = self._go_build_variant_candidates(
            self._go_package_scope(call_name, module_qn, _GO_PACKAGE_FUNCTION_TYPES),
            module_qn,
        )
        if not candidates:
            return None
        qn = candidates[0]
        logger.debug(
            "Go same-package resolution: {call_name} -> {qn}",
            call_name=call_name,
            qn=qn,
        )
        return self.function_registry[qn], qn

    def _go_build_variant_candidates(
        self, candidates: list[str], module_qn: str
    ) -> list[str]:
        # The one candidate, or, of several, those a build compiling the
        # caller may hold when no build compiles two of them together; []
        # for any other several.
        if len(candidates) <= 1 or self.go_builds is None:
            return candidates
        caller = self.go_caller_rel(module_qn)
        files = {qn: self.go_declaring_rel(qn) for qn in candidates}
        reachable = sorted(
            qn for qn in candidates if not self.go_builds.apart((caller, files[qn]))
        )
        apart = all(
            self.go_builds.apart((files[first], files[second]))
            for index, first in enumerate(reachable)
            for second in reachable[index + 1 :]
        )
        return reachable if apart else []

    def _go_package_type(self, name: str, module_qn: str) -> str | None:
        # A bare Go type name (`var m Mux`, `q *Mux`, the `*Mux` a same-package
        # `NewRouter()` returns) is the caller's package's type. The repo-wide
        # search by simple name behind this took whichever same-named type
        # sorted first, often another package's, and labelled the method call
        # on it exact (#2571).
        if cs.SEPARATOR_DOT in name:
            return None
        candidates = self._go_package_scope(
            name, module_qn, go_utils.TYPE_DECLARATION_TYPES
        )
        if len(candidates) > 1:
            # A function-local type is filed directly under its module too,
            # and shadows the package-level one in its own file. Directly:
            # a sibling's stem can extend this file's (`helper.gen.go` beside
            # `helper.go`), so a qn prefix is not enough.
            own = [
                qn
                for qn in candidates
                if qn.rpartition(cs.SEPARATOR_DOT)[0] == module_qn
            ]
            candidates = own if own else candidates
        # An interface each build declares again is the first of its
        # variants; a call through it binds per build at emission.
        found = go_utils.one_declaration(candidates, self.go_declaration_variants)
        # The Go type walker reduces a declared `*aaa.Mux` to `Mux` as well,
        # so a name that a package this file imports also declares may be
        # that one; it keeps the lookup it had before.
        if found is None or self._go_imports_declare_type(name, module_qn):
            return None
        return found

    def _go_imports_declare_type(self, name: str, module_qn: str) -> bool:
        imported = set(
            (self.import_processor.import_mapping.get(module_qn) or {}).values()
        )
        return any(
            self.function_registry.get(qn) in go_utils.TYPE_DECLARATION_TYPES
            and qn.rpartition(cs.SEPARATOR_DOT)[0].rpartition(cs.SEPARATOR_DOT)[0]
            in imported
            for qn in self.function_registry.find_ending_with(name)
        )

    def java_constructor_targets(self, class_qn: str) -> set[tuple[str, str]]:
        # A Java constructor is registered as a method directly under its class whose
        # simple name equals the class's simple name (`Foo.Foo(int)`). `new Foo(...)`
        # resolves to the CLASS, so redirect a CALLS edge to each declared constructor
        # (all overloads); argument-type overload selection is not attempted, which is
        # unnecessary for reachability and never fabricates a call to a
        # non-constructor. Only constructors DIRECTLY on the class match (a nested
        # class's constructor has an extra qn segment and is excluded).
        # A duplicate-suffixed class (`Box@8` for `class Box<T>` beside `class
        # Box`) declares its constructor under its natural name, so the
        # marker is not part of the name to match (issue #2007), and nor is a
        # generic twin's CLR arity (`PB`1` declares `PB(...)`, issue #2579).
        simple = qn_markers.strip_arity_marker(_class_simple_name(class_qn))
        targets: set[tuple[str, str]] = set()
        for qn, node_type in self.function_registry.find_with_prefix(class_qn):
            head = qn.split(cs.CHAR_PAREN_OPEN, 1)[0]
            parent, dot, mname = head.rpartition(cs.SEPARATOR_DOT)
            if dot and parent == class_qn and mname == simple:
                targets.add((node_type, qn))
        return targets

    def cpp_field_type(self, owner: str, name: str, module_qn: str) -> str | None:
        classes = self._cpp_type_candidates(owner, module_qn)
        if not classes or len(classes) != 1:
            return None
        fields = self.type_inference.class_field_types
        for base in self._mro(classes[0]):
            if field := fields.get(base, {}).get(name):
                return self.cpp_type_in_scope(
                    field.rstrip(cs.CPP_FIELD_INDIRECTION), base
                )
        return None

    def cpp_type_in_scope(self, type_name: str, scope_qn: str) -> str | None:
        """`type_name` with the class it wraps named in full, as `scope_qn` sees it.

        A header's `lib::make()` returns its own `Widget`, whatever class of
        that name the calling file has. None when the scope sees several.
        """
        key = (type_name, scope_qn)
        if key not in self._cpp_scoped_types:
            self._cpp_scoped_types[key] = self._scoped_cpp_type(type_name, scope_qn)
        return self._cpp_scoped_types[key]

    def _scoped_cpp_type(self, type_name: str, scope_qn: str) -> str | None:
        start = type_name.rfind(cs.CHAR_ANGLE_OPEN) + 1
        end = type_name.find(cs.CHAR_ANGLE_CLOSE) if start else len(type_name)
        payload = type_name[start:end]
        if payload.startswith(cs.CPP_STD_NAMESPACE + cs.SEPARATOR_DOT):
            return type_name
        found = self._cpp_classes_in_scope(payload, scope_qn)
        if len(found) > 1:
            return None
        return f"{type_name[:start]}{found[0]}{type_name[end:]}" if found else type_name

    def _cpp_classes_in_scope(self, name: str, scope_qn: str) -> list[str]:
        registry = self.function_registry
        paths = self.type_inference.module_qn_to_file_path
        module_qn = module_qn_for_entity(scope_qn, paths)
        if module_qn is None or registry.get(name) == cs.NodeLabel.CLASS:
            return []
        while scope_qn != module_qn:
            if registry.get(scope_qn) == cs.NodeLabel.CLASS:
                found = self._cpp_nested_class(scope_qn, name, module_qn)
            else:
                path = scope_qn[len(module_qn) + 1 :]
                visible = self._cpp_visible(
                    self._cpp_classes_ending(f"{path}{cs.SEPARATOR_DOT}{name}"),
                    module_qn,
                )
                found = self._cpp_defined(visible, module_qn)
            if found:
                return found
            scope_qn = scope_qn.rpartition(cs.SEPARATOR_DOT)[0]
        return self._cpp_type_candidates(name, module_qn) or []

    def _cpp_nested_class(self, class_qn: str, name: str, module_qn: str) -> list[str]:
        for owner in self._mro(class_qn):
            nested = f"{owner}{cs.SEPARATOR_DOT}{name}"
            if self.function_registry.get(nested) == cs.NodeLabel.CLASS:
                return self._cpp_defined([nested], module_qn)
        return []

    def _cpp_agreed_result(
        self, callees: Iterable[str], takes: Callable[[str], bool]
    ) -> str | None:
        """What the overloads fitting a call return, when all return the same."""
        qns = list(callees)
        returned = self.type_inference.method_return_types
        results = {
            self.cpp_type_in_scope(written, qn.rpartition(cs.SEPARATOR_DOT)[0])
            if (written := returned.get(qn))
            else None
            for qn in [qn for qn in qns if takes(qn)] or qns
        }
        return results.pop() if len(results) == 1 else None

    def cpp_declares_member(self, owner: str, name: str, module_qn: str) -> bool:
        classes = self._cpp_type_candidates(owner, module_qn) or []
        return any(self._cpp_member_definers(qn, name) for qn in classes)

    def cpp_method_result(
        self, owner: str, name: str, module_qn: str, takes: Callable[[str], bool]
    ) -> str | None:
        classes = self._cpp_type_candidates(owner, module_qn)
        if not classes or len(classes) != 1:
            return None
        method = self._cpp_unique_member_method(
            self._cpp_member_definers(classes[0], name), name
        )
        if method is None:
            return None
        return self._cpp_agreed_result(
            self.function_registry.variants(method[1]), takes
        )

    def cpp_factory_result(
        self,
        call: Node,
        module_qn: str,
        class_context: str | None,
        takes: Callable[[str], bool],
    ) -> str | None:
        """Require a unique visible class or agreement on a factory return type."""
        func = call.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None or func.type not in (
            cs.TS_IDENTIFIER,
            cs.CppNodeType.QUALIFIED_IDENTIFIER,
        ):
            return None
        spelling = safe_decode_text(func)
        if not spelling:
            return None
        path = spelling.removeprefix(cs.SEPARATOR_DOUBLE_COLON).replace(
            cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT
        )
        leaf = path.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if (
            leaf == path
            and class_context
            and self._cpp_member_definers(class_context, leaf)
        ):
            return self.cpp_method_result(class_context, leaf, module_qn, takes)
        candidates = [
            qn
            for qn in self._linkable_from(
                self._trie_candidates(leaf, module_qn, call.start_byte), module_qn
            )
            if qn_markers.natural_qn(qn).endswith(cs.SEPARATOR_DOT + path)
        ]
        kinds = {qn: self.function_registry[qn] for qn in candidates}
        classes = [qn for qn, kind in kinds.items() if kind == cs.NodeLabel.CLASS]
        callees = [
            qn
            for qn, kind in kinds.items()
            if kind == cs.NodeLabel.FUNCTION
            or (kind == cs.NodeLabel.METHOD and leaf != path)
        ]
        if classes:
            return classes[0] if len(classes) == 1 and not callees else None
        return self._cpp_agreed_result(callees, takes) if callees else None

    def cpp_unaliased_wrapper(self, type_name: str) -> str | None:
        """The standard wrapper a type is the project's own name for.

        `Types` is a `std::vector<Type>` after `using Types = std::vector<Type*>;`
        and `Ptr<Node>` a `std::shared_ptr<Node>` after `template <class T>
        using Ptr = std::shared_ptr<T>;`. None for a `Ptr` recorded without its
        argument. Any other type is its own name, without arguments.
        """
        if self.function_registry.get(type_name) == cs.NodeLabel.CLASS:
            # `SkipList<Key>::Node`, found already: its arguments name it.
            return type_name
        name, _, held = type_name.partition(cs.CHAR_ANGLE_OPEN)
        if name.startswith(cs.CPP_STD_NAMESPACE + cs.SEPARATOR_DOT):
            return type_name
        scope, _, leaf = name.rpartition(cs.SEPARATOR_DOT)
        if scope and leaf in cs.CPP_STD_ITERATOR_NAMES:
            container = f"{scope}{cs.CHAR_ANGLE_OPEN}{held}" if held else scope
            return (
                cpp_utils.iterator_type(self.cpp_unaliased_wrapper(container)) or name
            )
        wrapper = self.type_aliases.get(f"{cs.CPP_WRAPPER_ALIAS_PREFIX}{leaf}")
        standard = f"{cs.CPP_STD_NAMESPACE}{cs.SEPARATOR_DOT}{name}"
        if wrapper is None and held and standard in cs.CPP_STD_RECEIVERS:
            # `vector<Item>` under a `using std::vector;`.
            wrapper = standard
        if wrapper is None or any(
            # Another file's alias may share the name of a class.
            self.function_registry[qn] == NodeType.CLASS
            for qn in self.function_registry.find_ending_with(leaf)
        ):
            return name
        if cs.CHAR_ANGLE_OPEN in wrapper:
            return wrapper
        return f"{wrapper}<{held}" if held else None

    def cpp_projected_member(
        self, type_name: str, name: str, module_qn: str
    ) -> tuple[str, str] | None:
        if type_name.startswith(cs.CPP_STD_NAMESPACE + cs.SEPARATOR_DOT):
            return None
        owners = self._cpp_type_candidates(type_name, module_qn)
        if not owners or len(owners) != 1:
            return None
        owner = owners[0]
        self.last_verdict = self.cpp_class_resolution(owner, module_qn)
        return self._cpp_unique_member_method(
            self._cpp_member_definers(owner, name), name
        )

    def cpp_member_callee(
        self,
        name: str,
        module_qn: str,
        point: int,
        previous: tuple[str, str],
        this_class: str | None,
    ) -> tuple[str, str] | None:
        # A receiver without a type can reach the trie with multiple
        # methods of the same name. Keep a method only when it is unique.
        # A compound receiver (info->socket.swap) or a chain off an
        # untyped factory (make().swap) can reach bare-name lookup as
        # just "swap". Its free-function pick is impossible with member
        # syntax, except through a callable field (#3176). Builtins are
        # modelled separately and do not live in the project registry.
        if previous[1] not in self.function_registry:
            return previous
        declaring = self.cpp_callable_fields.get(name)
        if (
            previous[0] == cs.NodeLabel.FUNCTION
            and declaring
            and (not this_class or declaring.intersection(self._mro(this_class)))
        ):
            return previous
        if this_class:
            definers = self._cpp_member_definers(this_class, name)
            return self._cpp_unique_member_method(definers, name)
        # The overloads of one class are one method to look up.
        methods = {
            qn_markers.natural_qn(qn)
            for qn in self._trie_candidates(name, module_qn, point)
            if self.function_registry[qn] == cs.NodeLabel.METHOD
        }
        if len(methods) != 1:
            return None
        found = methods.pop()
        self.last_verdict = NameMatch(found, 1)
        return cs.NodeLabel.METHOD, found

    def cpp_stored_target(self, suffix: str, module_qn: str) -> str | None:
        """Resolve the written owner of a stored C++ function pointer."""
        registry = self.function_registry
        files = self.type_inference.module_qn_to_file_path
        candidates = self._linkable_from(registry.find_ending_with(suffix), module_qn)
        matches: dict[str, set[str]] = defaultdict(set)
        for qn in candidates:
            if registry.get(qn) not in (NodeType.METHOD, NodeType.FUNCTION):
                continue
            module = module_qn_for_entity(qn, files)
            if module and files[module].name.endswith(
                cs.C_EXTENSIONS + cs.CPP_EXTENSIONS
            ):
                natural = qn_markers.natural_qn(qn)
                if natural == f"{module}{cs.SEPARATOR_DOT}{suffix}":
                    matches[module].add(natural)
        # Different executables often declare identically named classes.
        # Prefer the current file, then included headers, to other programs.
        if local := matches.get(module_qn):
            return next(iter(local)) if len(local) == 1 else None
        visible = matches.keys() & self._cpp_unit(module_qn)
        choices = {qn for key in visible or matches.keys() for qn in matches[key]}
        return next(iter(choices)) if len(choices) == 1 else None

    def cpp_namespace_callee(
        self,
        call: Node,
        module_qn: str,
        previous: tuple[str, str] | None,
        takes: Callable[[str], bool],
    ) -> tuple[str, str] | None:
        """The function a call names through its namespaces, else `previous`.

        `takes` tells whether a function accepts as many arguments as the
        call passes.
        """
        lookup = namespace_lookup(call)
        if lookup is None or (
            not lookup.explicit and previous and previous[0] != cs.NodeLabel.FUNCTION
        ):
            return previous
        by_path = self._cpp_functions_by_path(lookup.name, module_qn, call.start_byte)
        paths = self._cpp_first_level(lookup, by_path)
        rejected = lookup.explicit and previous and previous[0] == cs.NodeLabel.FUNCTION
        if (
            not paths
            and rejected
            and not lookup.written.startswith(cs.CPP_STD_NAMESPACE + cs.SEPARATOR_DOT)
            and (included := self._cpp_included_bindings(module_qn))
            and (lookup := namespace_lookup(call, included) or lookup)
        ):
            # A header can bring the name in: `namespace t = app;` there makes
            # `t::f()` here a call of `app::f`.
            paths = self._cpp_first_level(lookup, by_path)
        if not paths:
            recovered = self._cpp_recovered_callee(lookup, by_path, module_qn)
            return recovered or (None if rejected else previous)
        if len(paths) > 1:
            # Several declarations brought one function each into the scope.
            paths = {p for p in paths if any(map(takes, by_path[p]))}
            if len(paths) != 1:
                return None
        # Pass the natural name on so the usual arity check sees each overload.
        matches = sorted(by_path[paths.pop()])
        best = self._best_trie_candidate(matches, module_qn)
        self.last_verdict = (
            cs.EdgeResolution.EXACT
            if len(matches) == 1
            else NameMatch(best, len(matches))
        )
        return cs.NodeLabel.FUNCTION, best

    def _cpp_recovered_callee(
        self, lookup: Lookup, by_path: Mapping[str, Collection[str]], module_qn: str
    ) -> tuple[str, str] | None:
        # A preprocessor branch can end the enclosing namespace early in an
        # error tree (aria2, download_helper.cc). Require the entire written
        # suffix, and keep this inference heuristic.
        if not lookup.missing_scope:
            return None
        suffix = cs.SEPARATOR_DOT + lookup.written
        recovered = [path for path in by_path if path.endswith(suffix)]
        if len(recovered) != 1:
            return None
        matches = sorted(by_path[recovered[0]])
        best = self._best_trie_candidate(matches, module_qn)
        self.last_verdict = NameMatch(best, len(matches))
        return cs.NodeLabel.FUNCTION, best

    def _cpp_functions_by_path(
        self, name: str, module_qn: str, point: int
    ) -> dict[str, set[str]]:
        # The functions a call may link to, by their path inside their file.
        candidates = self._linkable_from(
            self._trie_candidates(name, module_qn, point), module_qn
        )
        by_path: dict[str, set[str]] = defaultdict(set)
        for qn in candidates:
            if self.function_registry[qn] != cs.NodeLabel.FUNCTION:
                continue
            module = module_qn_for_entity(
                qn, self.type_inference.module_qn_to_file_path
            )
            if module is not None:
                natural = qn_markers.natural_qn(qn)
                by_path[natural[len(module) + 1 :]].add(natural)
        return by_path

    @staticmethod
    def _cpp_first_level(lookup: Lookup, by_path: Mapping[str, set[str]]) -> set[str]:
        for level in lookup.levels:
            paths = {
                path
                for target in level.targets
                if (path := next((p for p in target if p in by_path), None))
            }
            if paths or level.closed:
                return paths
        return set()

    def _cpp_included_bindings(self, module_qn: str) -> BindingsByName:
        # Kept for the file being resolved alone: its headers' own bindings
        # stay, and the next file mostly includes the same ones.
        if self._cpp_included is None or self._cpp_included[0] != module_qn:
            found: list[NamespaceBinding] = []
            for header in self._cpp_unit(module_qn):
                if header != module_qn:
                    # Included above the call, wherever the header writes it.
                    found.extend(
                        b._replace(start=-1, end=sys.maxsize)
                        for b in self._cpp_header_bindings(header)
                    )
            self._cpp_included = module_qn, bindings_by_name(found)
        return self._cpp_included[1]

    def cpp_count_changing_macros(self, module_qn: str) -> frozenset[str]:
        """The macros a file sees that may stand for more or fewer arguments."""
        if self._cpp_macros is None or self._cpp_macros[0] != module_qn:
            self._cpp_macros = (
                module_qn,
                count_changing(
                    self._cpp_file_macros(unit) for unit in self._cpp_unit(module_qn)
                ),
            )
        return self._cpp_macros[1]

    def _cpp_file_macros(self, module_qn: str) -> MacroNames:
        if (known := self._cpp_macro_names.get(module_qn)) is None:
            known = macro_names(
                self._cpp_source(module_qn).decode(cs.ENCODING_UTF8, "replace")
            )
            self._cpp_macro_names[module_qn] = known
        return known

    def _cpp_source(self, module_qn: str) -> bytes:
        path = self.type_inference.module_qn_to_file_path.get(module_qn)
        try:
            return path.read_bytes() if path is not None else b""
        except OSError:
            return b""

    def cpp_default_minimum(self, qn: str, maximum: int | None) -> int | None:
        """The fewest arguments a declaration of a C++ free function asks for.

        `maximum`, the most its definition takes, tells its declarations from
        another overload's.
        """
        module = module_qn_for_entity(qn, self.type_inference.module_qn_to_file_path)
        if (
            self.function_registry.get(qn) != NodeType.FUNCTION
            or not module
            or self._module_language(module) != cs.SupportedLanguage.CPP
        ):
            return None
        path = qn_markers.natural_qn(qn)[len(module) + 1 :]
        minimums = [
            minimum
            for unit in self._cpp_unit(module)
            if (minimum := self._cpp_file_minimums(unit).get((path, maximum)))
            is not None
        ]
        return min(minimums, default=None)

    def _cpp_file_minimums(self, module_qn: str) -> dict[tuple[str, int | None], int]:
        if (known := self._cpp_minimums.get(module_qn)) is None:
            root = self._cached_module_root(module_qn)
            known = default_minimums(root) if root is not None else {}
            self._cpp_minimums[module_qn] = known
        return known

    def _cpp_unit(self, module_qn: str) -> set[str]:
        # The file and every header it includes.
        if (unit := self._cpp_headers.get(module_qn)) is None:
            # The calls of one file follow one another, so a large project
            # need not keep every file's headers.
            if len(self._cpp_headers) >= _CPP_UNITS_KEPT:
                self._cpp_headers.clear()
            unit = include_closure(self.import_processor, module_qn)
            self._cpp_headers[module_qn] = unit
        return unit

    def _cpp_header_bindings(self, header: str) -> tuple[NamespaceBinding, ...]:
        if (known := self._cpp_header_names.get(header)) is None:
            # Most headers bind nothing, and reading one is cheaper than
            # parsing it.
            binds = _CPP_NAMESPACE_BINDING.search(self._cpp_source(header))
            root = self._cached_module_root(header) if binds else None
            known = (
                tuple(b for b in namespace_bindings(root) if not b.local)
                if root is not None
                else ()
            )
            self._cpp_header_names[header] = known
        return known

    def cpp_destructor_targets(self, class_qn: str) -> set[tuple[str, str]]:
        # Constructing a C++ object guarantees `~X` runs at end of
        # lifetime, but no call node ever names it, so construction sites
        # redirect a CALLS edge to the class's destructor exactly as they
        # do to its constructors (same direct-member gate as
        # java_constructor_targets: a nested class's dtor has an extra qn
        # segment and is excluded).
        # Destroying an object runs its own dtor AND every ancestor dtor
        # unconditionally (issue #892), so the whole INHERITS closure's
        # declared dtors are targets. The full chain matters even when an
        # intermediate dtor is declared: its definition may live outside
        # the parsed source, in which case no caller pass ever emits its
        # own base-dtor edge (Greptile, PR #894). A destructor cannot be
        # overloaded, so each qn is one direct registry lookup (PR #799).
        targets: set[tuple[str, str]] = set()
        seen: set[str] = set()
        stack = [class_qn]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            simple = _class_simple_name(current)
            dtor_qn = f"{current}{cs.SEPARATOR_DOT}{cs.CPP_DESTRUCTOR_PREFIX}{simple}"
            dtor_type = self.function_registry.get(dtor_qn)
            if dtor_type is not None:
                targets.add((dtor_type, dtor_qn))
            stack.extend(self.class_inheritance.get(current, ()))
        return targets

    def cpp_braced_return_class(self, caller_qn: str, module_qn: str) -> str | None:
        # The class constructed by a `return {...};` inside caller_qn: the
        # caller's recorded return type, resolved to a registered class
        # (None for primitives/auto/unrecorded).
        return_type = self.type_inference.method_return_types.get(caller_qn)
        if not return_type:
            return None
        return self._resolve_type_to_class_qn(return_type, module_qn)

    def cpp_dispatch_targets(
        self,
        call_name: str,
        local_var_types: dict[str, str] | None,
        template_params: frozenset[str],
    ) -> set[tuple[str, str]]:
        # A C++ call through a template-parameter receiver (`sax->start_object()`
        # inside a `template<typename SAX>` fn) has no concrete receiver type, so
        # precise resolution fails and the trie binds one arbitrary same-named method
        # (or the external-type guard drops the edge), leaving every OTHER structural
        # interface implementer reported dead (nlohmann/json's json_sax_* visitors).
        # When the receiver does NOT resolve to a first-party class, fan the call out
        # to the method on EVERY class that defines it. A receiver typed to a concrete
        # first-party class dispatches precisely and is skipped, so this only adds
        # edges the precise path could not place. Full-fallback by design: a
        # template-parameter or unresolved receiver is indistinguishable from an
        # external one by name, so std::-typed receivers also fan out.
        parts = call_name.split(cs.SEPARATOR_DOT)
        if len(parts) != 2:
            return set()
        object_name, method_name = parts
        # Fan out only when the receiver is typed to a template PARAMETER (`SAX* sax`
        # in a `template<typename SAX>` fn), whose concrete type is the argument at
        # each instantiation, unknowable statically, so every implementer is a
        # possible target. A concrete type is left to the precise path (a first-party
        # class dispatches exactly; an external `std::string` receiver must NOT be
        # rebound to an unrelated first-party method). An untyped receiver is left to
        # the unique-method fallback; fanning every untyped call out to all
        # same-named methods would flood the graph with false edges.
        if (local_var_types or {}).get(object_name) not in template_params:
            return set()
        targets: set[tuple[str, str]] = set()
        for qn in self.function_registry.find_ending_with(method_name):
            _, dot, name = qn.rpartition(cs.SEPARATOR_DOT)
            if (
                dot
                and name == method_name
                and self.function_registry[qn] == cs.NodeLabel.METHOD
            ):
                targets.add((self.function_registry[qn], qn))
        return targets

    def _interface_impl_map(self) -> dict[str, str]:
        # Map an interface to its SOLE first-party implementer. A call typed to an
        # interface resolves to the interface's own method declaration (the static
        # callee); when the interface has exactly one implementer the concrete
        # method is the one that runs, so ALSO edge it (call-graph accuracy).
        # >1 implementer is ambiguous -> not mapped -> the call stays on the
        # interface method alone (no precision risk, recall preserved).
        if self._interface_impl_cache is None:
            implementers_of: dict[str, set[str]] = {}
            for source in (
                self.interface_implementers,
                self.rehydrated_interface_implementers,
            ):
                for interface_qn, implementers in source.items():
                    implementers_of.setdefault(interface_qn, set()).update(implementers)
            # A C# base list naming an interface its `I` guess reads as a
            # class, an alias among them, implements it too (PR 2814 review).
            for interface_qn, class_qn in self._csharp_inherited_interfaces():
                implementers_of.setdefault(interface_qn, set()).add(class_qn)
            self._interface_impl_cache = {
                interface_qn: next(iter(implementers))
                for interface_qn, implementers in implementers_of.items()
                if len(implementers) == 1
            }
        return self._interface_impl_cache

    def _csharp_inherited_interfaces(self) -> Iterator[tuple[str, str]]:
        # (interface, class) for each C# class whose base list names an
        # interface its spelling hid, an alias (`using Run = N.IRun;`) or a
        # name the `I` prefix guess reads as a class: the base resolves to a
        # registered interface, so the class implements it, as C# reads it
        # (PR 2814 review). An interface's own bases are no implementations.
        registry = self.function_registry
        for class_qn, bases in self.class_inheritance.items():
            if registry.get(class_qn) == NodeType.INTERFACE:
                continue
            for base in bases:
                if registry.get(base) == NodeType.INTERFACE and (
                    self._module_language(class_qn) == cs.SupportedLanguage.CSHARP
                ):
                    yield base, class_qn

    def interface_sole_impl_targets(self, callee_qn: str) -> set[tuple[str, str]]:
        # A callee that IS an interface/trait method (the receiver was typed to
        # the interface -- a concrete receiver dispatches to the impl directly)
        # with exactly one implementer also runs the concrete method, so return
        # it for an additional CALLS edge. REPLACING the interface edge instead
        # (the pre-#665-era redirect) orphaned the interface stub: OVERRIDES
        # expansion only walks interface -> impl, so the stub's declaration
        # (gson's FieldNamingStrategy.translateName) reported dead. The
        # member is split off before its parameter list, whose qualified
        # types (`Go(List<System.String>)`) hold dots too (PR 2814 review).
        class_qn, method_name = qn_markers.owner_and_member(callee_qn)
        if not class_qn:
            return set()
        impl_qn = self._interface_impl_map().get(class_qn)
        if impl_qn is None:
            return set()
        # A C# class that implements the member explicitly runs that body for
        # an interface-typed call, even beside a public same-signature one.
        if result := self._explicit_implementation(impl_qn, class_qn, method_name):
            return {result}
        if result := self._try_resolve_method(impl_qn, method_name):
            return {result}
        return set()

    def _explicit_implementation(
        self, impl_qn: str, interface_qn: str, method_name: str
    ) -> tuple[str, str] | None:
        # A C# implementer that implements the member EXPLICITLY registers it
        # as `IValidator#Validate(Ctx)` (issue #2619), and that body is the one
        # an interface-typed call runs. Its spelling must name this interface,
        # so `A.IRun.Go` and `B.IRun.Go` on one class stay apart, and spells a
        # generic one's type parameters as its arguments: `IValidator<Person>
        # #Validate(Person)` is `IValidator<T>`'s `Validate(T)`.
        if self._module_language(impl_qn) != cs.SupportedLanguage.CSHARP:
            return None
        inference = self.type_inference
        types = DeclaredTypes(
            inference.csharp_class_namespaced, inference.csharp_class_generic_arity
        )
        shape = inference.csharp_generic_shapes.get(interface_qn)
        declared = self._csharp_declared_type_parameters(
            f"{interface_qn}{cs.SEPARATOR_DOT}{method_name}"
        )
        # Each side's types resolve once, in its own file, so an interface's
        # bare `Widget` is never an implementer's other `Widget`, and the
        # interface spelling binds in the implementer's file (PR 2814 review).
        engine = inference.csharp_type_inference
        spelled_in = engine.scope_of(impl_qn)
        wanted = engine.scope_of(
            interface_qn,
            declared,
            engine.member_lifts(f"{interface_qn}{cs.SEPARATOR_DOT}{method_name}"),
        )
        # A type parameter the member declares itself is not the interface's,
        # so the spelling's argument never reaches it.
        found = [
            (node_type, qn)
            for qn, node_type, written, member in self._explicit_members(
                impl_qn, method_name
            )
            if spells_interface(written, interface_qn, spelled_in, types)
            and spells_member(
                member,
                method_name,
                unshadowed(written_bindings(written, shape, spelled_in), declared),
                self._explicit_scopes(engine, impl_qn, qn, wanted),
                (
                    self._csharp_own_parameters(qn),
                    self._csharp_own_parameters(
                        f"{interface_qn}{cs.SEPARATOR_DOT}{method_name}"
                    ),
                ),
            )
        ]
        # Two closings of one generic interface (`IRun<int>`, `IRun<string>`)
        # each implement the member, and which body runs depends on the
        # receiver's type arguments, which this lookup is not given: neither
        # is guessed (PR 2814 review). A `#if` twin is the same body.
        bodies = {qn_markers.strip_dup_marker(qn) for _, qn in found}
        return found[0] if len(bodies) == 1 else None

    def _explicit_scopes(
        self,
        engine: CSharpTypeInferenceEngine,
        impl_qn: str,
        member_qn: str,
        wanted: Scope | None,
    ) -> TypeScopes | None:
        # The explicit member's file, its own type parameters in scope, and
        # the interface member's.
        given = engine.scope_of(
            impl_qn,
            self._csharp_declared_type_parameters(member_qn),
            engine.member_lifts(member_qn),
        )
        return TypeScopes(given, wanted) if given and wanted else None

    def _explicit_members(
        self, impl_qn: str, method_name: str
    ) -> Iterator[tuple[str, str, str, str]]:
        # (qn, label, interface as written, member) for each explicit
        # interface implementation `impl_qn` declares of `method_name`'s
        # member, read off the class's method index rather than its every
        # member per call (issue #2453).
        prefix = f"{impl_qn}{cs.SEPARATOR_DOT}"
        engine = self.type_inference.csharp_type_inference
        member = method_name.split(cs.CHAR_PAREN_OPEN, 1)[0]
        for qn in engine.explicit_methods(impl_qn, member):
            if explicit := csharp_utils.split_explicit_member(qn[len(prefix) :]):
                yield qn, NodeType.METHOD, explicit[0], explicit[1]

    def _csharp_declared_type_parameters(self, method_qn: str) -> tuple[str, ...]:
        # `M<T, U>` -> ("T", "U"): the type parameters a C# method declares.
        return self._csharp_own_parameters(method_qn) or ()

    def _csharp_own_parameters(self, method_qn: str) -> tuple[str, ...] | None:
        # A C# method's own type parameters, () for none; None when its
        # shape is not known, which leaves them unmatched by position.
        shape = self.type_inference.csharp_call_shapes.get(method_qn)
        return shape.type_parameters if shape is not None else None

    def interface_dispatch_targets(
        self, callee_qn: str
    ) -> dict[tuple[str, str], dict[str, bool]]:
        # A Go call through an interface runs whichever implementation the
        # value holds, and the types implement it implicitly, so a sole
        # implementer is no likelier than one of many: every implementer's
        # method is a target (issue #2483). Each maps to the implementers it
        # runs for, each with whether only a guess ties it to the interface
        # (a pair matched by name and arity), which its edge then says rather
        # than borrowing the call's own label.
        class_qn, sep, method_name = callee_qn.rpartition(cs.SEPARATOR_DOT)
        if not sep or self.function_registry.get(class_qn) != NodeType.INTERFACE:
            return {}
        targets: dict[tuple[str, str], dict[str, bool]] = {}
        for implementer in self.interface_implementers.get(class_qn, ()):
            guessed = (class_qn, implementer) in self.guessed_implementations
            found = [
                (cs.NodeLabel.METHOD.value, qn)
                for qn in self.go_variant_methods.get(implementer, {}).get(
                    method_name, ()
                )
            ]
            if result := self._try_resolve_method(implementer, method_name):
                found.append(result)
            for target in found:
                targets.setdefault(target, {})[implementer] = guessed
        return targets

    def go_declaration_satisfies(
        self, method_qn: str, interface_method_qn: str
    ) -> bool:
        # A build that declares the method again declares its own copy
        # (`T.M@5`), and one whose signature cannot be the interface
        # method's never runs for a call through the interface: in that
        # build the type is no implementer.
        have = self.go_methods.get(method_qn)
        want = self.go_methods.get(interface_method_qn)
        return (
            have is None
            or want is None
            or go_ifaces.compatible(
                go_ifaces.in_package(have, self.go_builtin_shadows),
                go_ifaces.in_package(want, self.go_builtin_shadows),
            )
        )

    def go_declaration_read(self, method_qn: str) -> bool:
        spec = self.go_methods.get(method_qn)
        return spec is None or spec.file in self.go_checked_files

    def _with_go_variants(self, bases: Iterable[str]) -> list[str]:
        # A Go interface embedding a name each build declares again embeds
        # the one its build holds, so a method only one build's declares is
        # still reached through it (#3360 review).
        found: list[str] = []
        for base in bases:
            found.append(base)
            found.extend(
                variant
                for variant in self.go_declaration_variants.get(base, ())
                if variant != base
            )
        return found

    def go_variant_callees(
        self, callee_qn: str, module_qn: str
    ) -> list[tuple[str, bool]] | None:
        """For a Go call bound to `callee_qn`, a method of an interface each
        build declares again, the method of every declaration a build
        compiling the caller's file may hold, each with whether every such
        build holds it. None when the interface has no build variants.

        `J` embedding `p.I` reached `i_linux.go`'s `M` for a caller every
        build compiles: an exact edge true on Linux alone, and Windows'
        `M` never reached (#3360 review)."""
        owner, dot, name = callee_qn.rpartition(cs.SEPARATOR_DOT)
        group = self.go_declaration_variants.get(owner)
        if not dot or not group or self.go_builds is None:
            return None
        caller = self.go_caller_rel(module_qn)
        reached = [
            (method_qn, file)
            for variant in group
            if (method_qn := f"{variant}{cs.SEPARATOR_DOT}{name}")
            in self.function_registry
            and self.go_builds.together(
                (caller, file := self.go_declaring_rel(variant))
            )
        ]
        exact = len(reached) == 1 and self.go_builds.covered(caller, [reached[0][1]])
        return [(method_qn, exact) for method_qn, _ in reached]

    def go_reaches_everywhere(
        self, module_qn: str, declarations: Iterable[str]
    ) -> bool:
        """Whether every build compiling Go file `module_qn` compiles every
        one of `declarations`: an edge to one only some of them hold is no
        exact edge."""
        if self.go_builds is None:
            return True
        return self.go_builds.everywhere(
            self.go_caller_rel(module_qn),
            [self.go_declaring_rel(qn) for qn in declarations],
        )

    def go_dispatch_builds(
        self,
        module_qn: str,
        interface_qn: str,
        implementer: str,
        declaration: str,
    ) -> tuple[bool, bool]:
        """Whether `declaration` runs for `implementer` through a call through
        `interface_qn` from Go file `module_qn` in some build compiling the
        caller, and whether in every one."""
        if self.go_builds is None:
            return True, True
        caller = self.go_builds.constraint(self.go_caller_rel(module_qn))
        runs = all_of(
            (
                self.go_pair_builds.get((interface_qn, implementer), ALWAYS),
                self.go_builds.constraint(self.go_declaring_rel(declaration)),
            )
        )
        return possible((caller, runs)), holds_wherever(caller, runs)

    def go_apart_from_caller(self, module_qn: str, declaration: str) -> bool:
        """Whether no build compiles Go file `module_qn` with `declaration`:
        its call never reaches that one."""
        return self.go_builds is not None and self.go_builds.apart(
            (self.go_caller_rel(module_qn), self.go_declaring_rel(declaration))
        )

    def go_caller_rel(self, module_qn: str) -> str:
        return go_utils.rel_file(
            self.type_inference.module_qn_to_file_path.get(module_qn),
            self.type_inference.repo_path,
        )

    def go_declaring_rel(self, qn: str) -> str:
        # The repo-relative file declaring Go method or package-level `qn`.
        if (spec := self.go_methods.get(qn)) is not None:
            return spec.file
        path = self._go_declaring_path(qn)
        return (
            go_utils.rel_file(Path(path), self.type_inference.repo_path) if path else ""
        )

    def _redirect_protocol_method(
        self, result: tuple[str, str] | None
    ) -> tuple[str, str] | None:
        # Only Python Protocol stubs REPLACE the resolved target: a Protocol
        # method body never runs (it is `...`), so the concrete method is the
        # sole real callee. An interface/trait method is a live declaration the
        # call depends on, so its sole-impl companion edge is ADDITIVE
        # (interface_sole_impl_targets), never a replacement.
        if result is None:
            return result
        class_qn, sep, method_name = result[1].rpartition(cs.SEPARATOR_DOT)
        if not sep:
            return result
        impl_qn = self._protocol_impl_map().get(class_qn)
        if impl_qn is None:
            return result
        redirected = f"{impl_qn}{cs.SEPARATOR_DOT}{method_name}"
        if redirected in self.function_registry:
            return self.function_registry[redirected], redirected
        return result

    def _resolve_function_call(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
        class_context: str | None = None,
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
        constructing: bool = False,
        receiver: cs.CallReceiver = cs.CallReceiver.OTHER,
        *,
        require_bound_receiver: bool = False,
    ) -> tuple[str, str] | None:
        if language == cs.SupportedLanguage.PYTHON and self._python_call_in_body(
            call_name, caller_qn, call_point
        ):
            receiver = cs.CallReceiver.NONE
        call = _CallSite(
            call_name,
            module_qn,
            self._rust_scoped_local_types(
                local_var_types, module_qn, caller_qn, language
            ),
            class_context,
            caller_qn,
            language,
            call_point,
            constructing,
            receiver,
        )
        call = self._with_module_receiver_type(call)
        handled, result = self._resolve_caller_scoped_stages(call)
        if handled:
            return result

        # A Dart value may be a field or constant (e.g. Icons.clear).
        # Never reuse a call's guess at a same-named method for a tear-off.
        cache_key = None if require_bound_receiver else self._resolution_cache_key(call)
        if cache_key is not None and cache_key in self._simple_resolution_cache:
            self.last_verdict = self._resolution_labels.get(
                cache_key, cs.EdgeResolution.EXACT
            )
            return self._simple_resolution_cache[cache_key]

        handled, result = self._resolve_structural_call(call)
        if handled:
            return result
        handled, result = self._resolve_rust_prefixed_or_local(call, cache_key)
        if handled:
            return result
        handled, result = self._resolve_rust_external_path(call, cache_key)
        if handled:
            return result
        handled, result = self._resolve_typed_receiver_or_csharp(call)
        if handled:
            return result
        # Ahead of the import probe: for a receiver it cannot place, that probe
        # binds `subprocess.run` to a same-module function named `run`.
        if self._python_receiver_is_not_first_party(call):
            self._remember_cacheable(cache_key, None)
            return None
        handled, result = self._resolve_imported_or_module_member(call, cache_key)
        if handled:
            return result
        if require_bound_receiver:
            return None
        handled, result = self._resolve_external_target(call, cache_key)
        if handled:
            return result
        return self._resolve_by_name_alone(call, cache_key)

    def _python_call_in_body(
        self, call_name: str, caller_qn: str | None, call_point: int | None
    ) -> bool:
        """Whether a bare call stands in its caller's body, not its header."""
        if not caller_qn or cs.SEPARATOR_DOT in call_name:
            return False
        scope = self.python_function_scopes.get(caller_qn)
        return scope is not None and (
            call_point is None or call_point >= scope.body_start
        )

    def _resolve_by_name_alone(
        self, call: _CallSite, cache_key: _ResolutionKey | None
    ) -> tuple[str, str] | None:
        """The last stages, for a call no scope, import or type decided."""
        handled, result = self._resolve_untyped_member_or_unresolvable(call, cache_key)
        if handled:
            return result
        handled, result = self._resolve_rust_named_owner(call, cache_key)
        if handled:
            return result
        if self._untyped_receiver_guess_is_ambiguous(call):
            logger.debug(
                "Untyped receiver with several same-named candidates, not guessed: {call_name}",
                call_name=call.call_name,
            )
            self._remember_cacheable(cache_key, None)
            return None

        return self._resolve_via_trie_last(call, cache_key)

    def _with_module_receiver_type(self, call: _CallSite) -> _CallSite:
        language = call.language
        if language not in cs.JS_TS_LANGUAGES and language != cs.SupportedLanguage.DART:
            return call
        head, dot, _ = call.call_name.partition(cs.SEPARATOR_DOT)
        if not dot or head in (call.local_var_types or {}) or call.call_point is None:
            return call
        if language == cs.SupportedLanguage.DART:
            qn = self._dart_module_receiver_type(call, head, call.call_point)
        else:
            qn = self._js_module_receiver_type(call, head, call.call_point)
        if not qn:
            return call
        return call._replace(local_var_types={**(call.local_var_types or {}), head: qn})

    def _module_bindings(self, module_qn: str) -> dict[str, str]:
        cached = self._module_variable_types.get(module_qn)
        if cached is not None:
            return cached
        language = self._module_language(module_qn)
        types: dict[str, str] = {}
        if (root := self._cached_module_root(module_qn)) is not None:
            if language == cs.SupportedLanguage.DART:
                types = self.type_inference.dart_type_inference.module_variable_types(
                    root
                )
            elif language is not None and language in cs.JS_TS_LANGUAGES:
                types = self.type_inference.js_type_inference.module_variable_types(
                    root, module_qn, language
                )
        self._module_variable_types[module_qn] = types
        return types

    def _js_module_receiver_type(
        self, call: _CallSite, name: str, point: int
    ) -> str | None:
        module = call.module_qn
        owner = module
        written = self._module_bindings(module).get(name)
        if written is None:
            target = self.import_processor.import_mapping.get(module, {}).get(name)
            if not target or self.js_member_head_is_external(call.call_name, module):
                return None
            paths = self.type_inference.module_qn_to_file_path
            followed = self.import_processor.follow_js_reexports(
                target, paths, self.function_registry
            )
            owner, _, binding = followed.rpartition(cs.SEPARATOR_DOT)
            owner = js_ts_module_qn(owner, paths) or owner
            if (
                followed == target
                and binding
                not in self.import_processor.js_export_bindings.get(owner, {})
            ):
                return None
            written = self._module_bindings(owner).get(binding)
        if written is None or call.language is None:
            return None
        if (root := self._cached_module_root(module)) is None or (
            self.type_inference.js_type_inference.module_binding_is_shadowed(
                root, name, point, call.language
            )
        ):
            return None
        if cs.SEPARATOR_DOT not in written:
            written = self.import_processor.import_mapping.get(owner, {}).get(
                written, f"{owner}{cs.SEPARATOR_DOT}{written}"
            )
        qn = self._follow_reexports(written)
        return (
            qn if self.function_registry.get(qn) in _CONSTRUCTIBLE_NODE_TYPES else None
        )

    def _dart_module_receiver_type(
        self, call: _CallSite, name: str, point: int
    ) -> str | None:
        if call.class_context and self._dart_registered_member_named(
            call.class_context, name
        ):
            return None
        module = call.module_qn
        library = self.import_processor.dart_part_of.get(module, module)
        bindings = self._dart_module_receiver_bindings(
            self._dart_library_units(library), name
        )
        if not bindings and not name.startswith(cs.CHAR_UNDERSCORE):
            bindings = self._dart_module_receiver_bindings(
                self._dart_bare_visible_libraries(library, name), name
            )
        if len(bindings) != 1:
            return None
        owner, written = bindings[0]
        spans = self._dart_local_binding_spans.get(module)
        if spans is None:
            root = self._cached_module_root(module)
            spans = dart_binding_spans(root) if root is not None else {}
            self._dart_local_binding_spans[module] = spans
        if any(start <= point < end for start, end in spans.get(name, ())):
            return None
        base, _, member = written.partition(cs.SEPARATOR_DOT)
        class_qn = self._dart_visible_type(base, owner)
        if class_qn is None or not member:
            return class_qn
        # A static method gives what it returns. A named constructor gives the
        # class, and has no declaration here when the class writes none.
        made_by = f"{class_qn}{cs.SEPARATOR_DOT}{member}"
        if made_by not in self.function_registry:
            return None
        return self._dart_member_return_type(class_qn, member, owner)

    def _dart_module_receiver_bindings(
        self, libraries: Iterable[str], name: str
    ) -> list[tuple[str, str]]:
        return [
            (library, written)
            for library in libraries
            if (written := self._module_bindings(library).get(name))
        ]

    def _resolve_via_trie_last(
        self, call: _CallSite, cache_key: _ResolutionKey | None
    ) -> tuple[str, str] | None:
        # The last stage: the bare-name trie, remembered for the cache.
        result = self._try_resolve_via_trie(
            call.call_name,
            call.module_qn,
            call.language,
            call.call_point,
            call.constructing,
            call.local_var_types,
            # A chain's flag says what its first call is made on; its last
            # call has a receiver, the value that first call returns
            # (`static_cast<const T*>(p)->m()`).
            call.receiver is cs.CallReceiver.NONE
            and cs.CHAR_PAREN_OPEN not in call.call_name,
        )
        self._remember_cacheable(cache_key, result)
        return result

    def _rust_scoped_local_types(
        self,
        local_var_types: dict[str, str] | None,
        module_qn: str,
        caller_qn: str | None,
        language: cs.SupportedLanguage | None,
    ) -> dict[str, str] | None:
        # A receiver's recorded type is the bare name its binding spells
        # (`b: Builder`, or the `Builder` that `Builder::new()` returns), and
        # every probe resolves a bare type name through the FILE's bindings.
        # A `use` in the caller's own body or enclosing inline mod rebinds
        # that name for this caller alone, so `b.build()` in
        # `mod tests { use my_beta::Builder; }` reached the crate's own
        # `Builder` (issue #2622). A declared module path (`x: self::Builder`)
        # is read through the file module too, which an inline mod's
        # `self::`, `super::` and bare paths do not count from. Rebinding the
        # map once covers them all.
        if (
            language != cs.SupportedLanguage.RUST
            or not local_var_types
            or not caller_qn
        ):
            return local_var_types
        scoped: dict[str, str] | None = None
        for name, type_name in local_var_types.items():
            if cs.SEPARATOR_DOT in type_name:
                continue
            if cs.SEPARATOR_DOUBLE_COLON in type_name:
                bound = self._rust_inline_path_type(type_name, module_qn, caller_qn)
            else:
                bound = self._rust_scoped_type(type_name, module_qn, caller_qn)
            if bound is None:
                continue
            if scoped is None:
                scoped = dict(local_var_types)
            scoped[name] = bound
        return local_var_types if scoped is None else scoped

    def _rust_inline_path_type(
        self, path: str, module_qn: str, caller_qn: str
    ) -> str | None:
        """The type a module path declared in an inline `mod` names there.

        `self::` and `super::` count from the innermost inline mod around the
        caller, and a bare head names that mod's own child module or `use`
        first. Read through the file module instead, `x: self::Builder` in
        `mod inner` bound the file's `Builder` and `super::Builder` in
        `mod inner { mod deeper {..} }` climbed past `inner` (PR #2791
        review). A `self::`/`super::` path naming no type there names none
        of the file's either, so it binds the unresolvable sentinel. None
        for a caller at file level, a `crate::` path, and a bare path the mod
        does not resolve: the file's reading then decides, as before.
        """
        effective = self.rust_function_modules.get(caller_qn)
        if effective is None:
            # No ingest record (a rehydrated definition): the innermost
            # declared mod around the caller stands in for it.
            mods = self._rust_enclosing_mod_scopes(module_qn, caller_qn)
            effective = mods[0] if mods else module_qn
        head = path.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
        if effective == module_qn or head == cs.RUST_CRATE_KEYWORD:
            return None
        relative = head in (cs.KEYWORD_SELF, cs.KEYWORD_SUPER)
        hit = self._rust_module_path_type(path, effective)
        if hit is None and relative:
            hit = self._rust_relative_use_path_type(path, effective)
        if hit is None and not relative:
            # A child mod written inline has no file and no import-map key
            # of its own, so only its qn under the mod finds it.
            hit = self._rust_module_path_type(
                f"{cs.KEYWORD_SELF}{cs.SEPARATOR_DOUBLE_COLON}{path}", effective
            )
        if hit is None and relative:
            return cs.RUST_UNRESOLVABLE_QN
        return hit

    def _rust_relative_use_path_type(self, path: str, effective: str) -> str | None:
        """The type a `self::`/`super::` path names through `use` bindings.

        The relative rewrite attaches every segment as a child module, so a
        segment the named mod binds by `use` led nowhere: `self::alias::X`
        after `use crate::a as alias;` lost its edge (PR #2791 review). Each
        segment is read as the current mod's child module first, then as its
        `use` binding; a binding that leaves the repo names no first-party
        type, so the walk stops with None.
        """
        parts = path.split(cs.SEPARATOR_DOUBLE_COLON)
        depth = 0
        while depth < len(parts) and parts[depth] == cs.KEYWORD_SUPER:
            depth += 1
        if depth:
            current: str | None = self.import_processor._rust_super_base(
                effective, depth
            )
            rest = parts[depth:]
        else:
            current, rest = effective, parts[1:]
        for segment in rest[:-1]:
            if current is None:
                return None
            current = self._rust_scope_module(current, segment)
        if current is None or not rest:
            return None
        hit = self._follow_rust_scope_target(f"{current}{cs.SEPARATOR_DOT}{rest[-1]}")
        return hit[1] if hit is not None and hit[0] in _RS_TYPE_NODE_TYPES else None

    def _rust_scope_module(self, scope: str, segment: str) -> str | None:
        # The module `segment` names inside `scope`: a child module, or the
        # module a `use` there binds it to (`{self}` imports first, as they
        # name a module even where a value took the shared slot, #1054).
        child = f"{scope}{cs.SEPARATOR_DOT}{segment}"
        if (
            child in self.declared_module_qns
            or child in self.type_inference.module_qn_to_file_path
            or child in self.import_processor.import_mapping
        ):
            return child
        imports = self.import_processor
        mapped = imports.rust_self_module_imports.get(scope, {}).get(
            segment
        ) or imports.import_mapping.get(scope, {}).get(segment)
        if mapped is None or mapped == cs.RUST_UNRESOLVABLE_QN:
            return None
        return self._rust_local_qn(mapped, scope)

    def _resolve_caller_scoped_stages(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # The stages whose answers depend on the caller, in order, ahead of
        # the caller-independent resolution cache.
        for stage in (
            self._resolve_receiver_shadow,
            self._resolve_rust_block_scope,
            self._resolve_js_bare_binding,
            self._resolve_caller_scope,
            self._resolve_c_family_inherited_member,
            self._resolve_inherited_bare_call,
            self._resolve_js_object_member,
            self._resolve_local_name_or_self_method,
        ):
            handled, result = stage(call)
            if handled:
                return True, result
        return False, None

    def _js_receiver_is_shadowed(
        self, module_qn: str, name: str, call_point: int | None
    ) -> bool:
        if call_point is None:
            return False
        file_path = self.type_inference.module_qn_to_file_path.get(module_qn)
        if file_path is None:
            return False
        entry = self.type_inference.ast_cache.load(file_path)
        if entry is None:
            return False
        return is_js_binding_shadowed_at(entry[0], call_point, name)

    def _is_js_shadowed_import_receiver(self, call: _CallSite) -> bool:
        if (
            call.language not in cs.JS_TS_LANGUAGES
            or call.call_point is None
            or cs.SEPARATOR_DOT not in call.call_name
        ):
            return False
        head = call.call_name.split(cs.SEPARATOR_DOT, 1)[0]
        if call.local_var_types and head in call.local_var_types:
            return False
        target = self.import_processor.import_mapping.get(call.module_qn, {}).get(head)
        if not target or not target.endswith(
            (cs.IMPORT_DEFAULT_SUFFIX, cs.IMPORT_EXPORT_ASSIGNMENT_SUFFIX)
        ):
            return False
        return self._js_receiver_is_shadowed(call.module_qn, head, call.call_point)

    def _resolve_local_name_or_self_method(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # After the scope walk, which answers a nested def or class of the
        # name: any other local is a value the graph cannot follow, and the
        # same-module, class, import and trie stages below would bind it to
        # the definition it shadows (issue #2666). Before the cache, whose
        # answers are caller-independent.
        if self._is_python_local_name(call):
            return True, None
        if self._is_js_parameter_name(call):
            # Leave dotted member calls open to annotation-based recovery in
            # `_judge_js_member_pick` (e.g. `math: Local`), while blocking
            # lookup through the shadowed namespace import (CodeRabbit, PR #4047).
            if cs.SEPARATOR_DOT in call.call_name:
                self.last_resolution = cs.EdgeResolution.HEURISTIC
            return True, None
        if self._is_js_shadowed_import_receiver(call):
            return True, None
        if (result := self._resolve_python_self_method(call)) is not None:
            return True, result
        return False, None

    def _resolve_receiver_shadow(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        if call.language == cs.SupportedLanguage.PYTHON:
            handled, inline = self._resolve_inline_receiver_call(
                call.call_name, call.module_qn, call.local_var_types
            )
            if handled:
                return True, inline
            # `helpers.make_pair()` where the caller binds `helpers` itself:
            # the receiver is a local the type map could not type, so the
            # call is on an unknown value. It must not reach the import probe
            # (which would answer with the module the name shadows) nor the
            # caller-independent cache (a sibling caller's answer, or ours
            # poisoning theirs), and the bare-name trie must not guess
            # either (issue #1907). A typed shadow (`helpers: W = ...`)
            # resolves through its type as any local does.
            if self._receiver_is_untyped_shadow(
                call.call_name, call.caller_qn, call.local_var_types
            ):
                return True, None
        # Dart's counterpart: a local or parameter named like an import
        # prefix makes `p.Box(1)` a call on that value, so the import map
        # must not answer for it (issue #2088). The binding spans are
        # syntactic, so `var p = 1`, which inference leaves untyped, counts.
        # A shadow the type map holds resolves through its type as usual.
        if call.language == cs.SupportedLanguage.DART and self._dart_call_on_shadow(
            call.call_name, call.module_qn, call.local_var_types, call.call_point
        ):
            return True, None
        return False, None

    def _resolve_rust_block_scope(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name, module_qn, caller_qn = call.call_name, call.module_qn, call.caller_qn
        # A Rust call sited inside a const/static initializer block binds
        # the block's own use before ANY other probe, including the
        # enclosing-scope and same-module ones below: a use shadows outer
        # items for the remainder of its block (rustc-verified), so even
        # the file's own same-named item loses to it. A nested fn's own
        # body use still outranks the block. Ahead of all of it stands an
        # item the call's own block declares, which every use loses to;
        # that probe belongs HERE rather than with the scope walk, since
        # a module-level initializer's caller qn is the module itself and
        # never reaches the walk (issues #1026 and #1061). A `::`-qualified
        # first segment
        # bound by the block (`T::assoc()` under `use crate::beta::T`)
        # resolves through a map holding just that binding.
        if not (
            call.language == cs.SupportedLanguage.RUST
            and caller_qn
            and cs.SEPARATOR_DOT not in call_name
        ):
            return False, None
        if cs.SEPARATOR_DOUBLE_COLON not in call_name and (
            item_qn := self._rust_block_item_at(module_qn, call_name, call.call_point)
        ):
            return True, (self.function_registry[item_qn], item_qn)
        first = call_name.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
        block_hit = self._rust_block_import_at(module_qn, first, call.call_point)
        if not block_hit:
            return False, None
        block_target, defers = block_hit
        # A nested fn's own body use outranks the block for BOTH
        # shapes: the bare call and the `First::rest` path whose
        # first segment it binds (`use crate::delta::T; T::assoc()`).
        if defers and (
            strong := self.import_processor.rust_fn_scope_imports.get(
                caller_qn, {}
            ).get(first)
        ):
            block_target = strong
        if first != call_name:
            return True, self._resolve_rust_block_path(call, first, block_target)
        return True, self._follow_rust_scope_target(block_target)

    def _resolve_rust_block_path(
        self, call: _CallSite, first: str, block_target: str
    ) -> tuple[str, str] | None:
        # `T::assoc()` under the block's `use crate::beta::T`. The qualified
        # probe reads `T`'s own members alone, so a block written away from
        # `T`'s definition, or a trait default `T` inherits, is found the
        # way a scoped `use` finds it (PR #2791 review).
        result = self._try_resolve_qualified_call(
            call.call_name,
            {first: block_target},
            call.module_qn,
            call.local_var_types,
            call.language,
        )
        item = call.call_name.partition(cs.SEPARATOR_DOUBLE_COLON)[2]
        if result is not None or cs.SEPARATOR_DOUBLE_COLON in item:
            return result
        bound = self._rust_scoped_use_type(block_target, call.module_qn, call.module_qn)
        if bound is None:
            return None
        return self._rust_bound_type_method(bound, item, first, call)

    def _resolve_js_this_member(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # In a class member, `this` follows either the prototype or the
        # constructor chain. The two lookups cannot share a cached answer.
        if (
            call.language not in cs.JS_TS_LANGUAGES
            or not call.class_context
            or not call.call_name.startswith(cs.JS_THIS_CALL_PREFIX)
            or call.call_name.count(cs.SEPARATOR_DOT) != 1
        ):
            return False, None
        static = self._js_this_names_class(call.module_qn, call.call_point)
        method = call.call_name.removeprefix(cs.JS_THIS_CALL_PREFIX)
        if static is None or not self._method_by_mro(call.class_context, method):
            return False, None
        if not static and (own := self._js_instance_member(call.class_context, method)):
            return True, own
        if static or self._js_keeps_static(call.class_context, method):
            return True, self._js_static_member_target(call.class_context, method)
        return True, None

    def _js_keeps_static(self, class_qn: str, method: str) -> bool:
        # `this.m = this.constructor.m` in the constructor of the class or of
        # an ancestor gives every instance the static `m` of its own class.
        return any(
            self.type_inference.js_keeps_static(owner, method)
            for owner in self._mro(class_qn)
        )

    def _js_module_definition(
        self, module_qn: str, name: str, hidden: set[str | None]
    ) -> tuple[str, str] | None:
        # What the module itself defines as `name`, of those whose qualified
        # name does not tell them from a callback's local of that name.
        qn = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        if qn not in self.function_registry:
            return None
        own = [
            variant
            for variant in self.function_registry.variants(qn)
            if variant not in hidden and not self._only_object_members(variant)
        ]
        return (self.function_registry[own[0]], own[0]) if len(own) == 1 else None

    def _js_binding_cut_off(
        self, entries: list[js_ts_utils.JsBareBinding], point: int
    ) -> tuple[str, str] | None:
        """The one function a file binds a name to, when a syntax error may
        have closed its scope too early or opened it too late: a Flow type in
        a `describe` callback leaves tests above or below it outside the
        callback that declares their helpers. A guess."""
        targets = {
            entry.target
            for entry in entries
            if entry.target
            and entry.may_be_cut_off
            and not entry.start <= point < entry.end
        }
        if len(targets) != 1:
            return None
        target = targets.pop()
        self.last_resolution = cs.EdgeResolution.HEURISTIC
        return self.function_registry[target], target

    def _resolve_js_bare_binding(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # Before the module cache: two sibling callbacks can use the same
        # spelling at different sites, even under the very same caller.
        module, bindings = self.js_bare_bindings
        point = call.call_point
        if (
            module != call.module_qn
            or point is None
            or not (entries := bindings.get(call.call_name))
        ):
            return False, None
        if call.caller_qn and self._own_body_scoped_name(
            call.caller_qn, call.call_name
        ):
            return False, None
        visible = min(
            (entry for entry in entries if entry.start <= point < entry.end),
            key=lambda entry: entry.end - entry.start,
            default=None,
        )
        if visible is None or visible.imported:
            # A local helper hidden here can share the spelling of an import
            # or of the module's own class.
            hidden = {entry.target for entry in entries}
            return True, self._try_resolve_via_imports(
                call.call_name,
                module,
                call.local_var_types,
                call.language,
                call.caller_qn,
            ) or self._js_module_definition(
                module, call.call_name, hidden
            ) or self._js_binding_cut_off(entries, point)
        if visible.target is None:
            return True, None
        self.last_bound_member = visible.target
        return True, (self.function_registry[visible.target], visible.target)

    def _resolve_caller_scope(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # `self.run()` where a class body aliases `run` (issue #2620) is a
        # member of the enclosing class, which the module-keyed cache does
        # not know about.
        if call.language == cs.SupportedLanguage.PYTHON and call.class_context:
            handled, result = self._resolve_self_member_alias(
                call.call_name, call.class_context, call.local_var_types
            )
            if handled:
                return True, result

        handled, result = self._resolve_js_this_member(call)
        if handled:
            return True, result

        # Enclosing-scope (nested def) lookup is caller-specific, so it must run
        # before the module-keyed cache/trie, which would otherwise return a sibling
        # scope's same-named nested function.
        # `new X(...)` names a type, so an enclosing scope answers it only
        # with a class: a static factory named like the class it constructs
        # (`Some.LogEventProperty()` building `new LogEventProperty()`) is the
        # enclosing member, and taking it bound nothing at all (issue #1997).
        if (
            result := self._resolve_enclosing_scope(
                call.call_name,
                call.caller_qn,
                call.module_qn,
                call.language,
                call.receiver,
            )
        ) and (not call.constructing or result[0] == cs.NodeLabel.CLASS.value):
            return True, result

        # `this.m()` inside a prototype-assigned function dispatches to a sibling
        # method of the same prototype target (Date.prototype.strftime calling
        # this.getTwoDigitMonth()); the caller's parent scope names that target.
        # Caller-specific, so it too must run before the module-keyed cache; the
        # CommonJS module-receiver fallback still applies when no sibling exists.
        if result := self._resolve_js_prototype_sibling(
            call.call_name,
            call.caller_qn,
            call.language,
            call.module_qn,
            call.call_point,
        ):
            return True, result

        # A value can shadow a package function or an embedded method.
        # Neither the package nor the name trie can answer that call (#3141).
        if call.language == cs.SupportedLanguage.GO and (
            self._go_local_in_scope(call) or self._go_calls_field(call)
        ):
            return True, None
        return False, None

    def _resolve_inherited_bare_call(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # A Dart or PHP method calling one its class inherits (`label()`,
        # `this.label()`, `$this->label()`) names its own class's member
        # first; only the class itself was searched, so the name-only
        # fallback bound a same-named method of an unrelated class (every
        # bloc `Cubit.emit` -> `Bloc.emit`). Walk the class's bases before
        # it. Caller-specific, so it runs ahead of the module-keyed cache;
        # handled only when a method is found.
        name, class_qn = call.call_name, call.class_context
        if (
            call.language not in _INHERITED_BARE_CALL_LANGUAGES
            or not class_qn
            or call.constructing
            or call.receiver is not cs.CallReceiver.SELF
            or cs.SEPARATOR_DOT in name
            or f"{class_qn}{cs.SEPARATOR_DOT}{name}" in self.function_registry
        ):
            return False, None
        if call.language in _LEXICAL_FIRST_LANGUAGES and self._dart_bare_name_visible(
            name, call.module_qn
        ):
            return False, None
        if call.language == cs.SupportedLanguage.PHP:
            hit = self._php_member(class_qn, name, frozenset({class_qn}))
        else:
            # Dart looks the last `with` type up first, while its bases are
            # recorded superclass first. A PHP class composes its traits on
            # its own instead.
            hit = self._linearized_method(class_qn, name)
        if hit is None or hit[0] != cs.NodeLabel.METHOD.value:
            return False, None
        return True, hit

    def dart_accessors(
        self, member_qn: str, is_kind: Callable[[str], bool]
    ) -> dict[str, None]:
        """The accessors of one kind that `member_qn` names: the class's own
        ones, else those of the nearest base that has any."""
        own = [qn for qn in self.function_registry.variants(member_qn) if is_kind(qn)]
        class_qn, _, name = member_qn.rpartition(cs.SEPARATOR_DOT)
        if own or class_qn not in self.class_inheritance:
            return dict.fromkeys(own)
        name = name.partition(cs.DUP_QN_MARKER)[0]
        for base in self._linearized_bases(class_qn, frozenset({class_qn}), {}):
            inherited = [
                qn
                for qn in self.function_registry.variants(
                    f"{base}{cs.SEPARATOR_DOT}{name}"
                )
                if is_kind(qn)
            ]
            if inherited:
                return dict.fromkeys(inherited)
        return {}

    def _linearized_method(self, class_qn: str, name: str) -> tuple[str, str] | None:
        # The first of the class's bases, in Dart's lookup order, defining
        # `name`.
        for base in self._linearized_bases(class_qn, frozenset({class_qn}), {}):
            qn = f"{base}{cs.SEPARATOR_DOT}{name}"
            if qn in self.function_registry:
                return self.function_registry[qn], qn
        return None

    def _php_member(
        self,
        class_qn: str,
        name: str,
        seen: frozenset[str],
        used_trait: bool = False,
    ) -> tuple[str, str] | None:
        # PHP composes each class on its own: its methods, else those of the
        # traits it uses, less what its `insteadof` clauses exclude, else
        # its parent's, found the same way. So a child's `use T` overrides a
        # parent's own `label` even when the parent uses T too, and a
        # parent's `insteadof` never reaches the child's `use` (CodeRabbit,
        # Greptile on PR #3240). Names are case-insensitive: a child's
        # `LABEL()` overrides a base's `label()`. A used trait's abstract
        # `label` implements nothing: the search goes on to another trait
        # or the parent (Greptile on PR #3240).
        folded = _php_fold(name)
        if (own := self._php_declared_method(class_qn, name, folded)) and not (
            used_trait and folded in self._php_composition(class_qn).abstract_methods
        ):
            return cs.NodeLabel.METHOD.value, own
        composition = self._php_composition(class_qn)
        bases = [
            base
            for base in self.class_inheritance.get(class_qn, [])
            if base not in seen
        ]
        traits = [base for base in bases if _php_simple(base) in composition.traits]
        aliased = self._php_alias_member(composition, folded, traits, seen)
        if aliased is not None:
            return aliased
        for base in [*traits, *(base for base in bases if base not in traits)]:
            if base in traits and (folded, _php_simple(base)) in composition.exclusions:
                continue
            if hit := self._php_member(base, name, seen | {base}, base in traits):
                return hit
        return None

    def _php_alias_member(
        self,
        composition: PhpTraitComposition,
        folded: str,
        traits: list[str],
        seen: frozenset[str],
    ) -> tuple[str, str] | None:
        # `use T { T::original as label; }` gives the class a `label` that
        # runs T's `original`, ahead of a parent's own `label`; it reaches a
        # method an `insteadof` excluded too (Greptile on PR #3240). None
        # when no alias names `folded`; an alias whose method is not found
        # answers _PHP_ALIAS_UNRESOLVED.
        for alias in composition.aliases:
            if alias.alias != folded:
                continue
            for base in traits:
                if alias.trait and _php_simple(base) != alias.trait:
                    continue
                if hit := self._php_member(
                    base, alias.method, seen | {base}, used_trait=True
                ):
                    return hit
            return _PHP_ALIAS_UNRESOLVED
        return None

    def _php_composition(self, class_qn: str) -> PhpTraitComposition:
        # Read from the class's declaration in its file, which the AST cache
        # re-parses when it was evicted or this is an incremental pass. A
        # class whose file is not read composes nothing known, so its bases
        # are walked in their recorded order.
        if (known := self._php_composition_memo.get(class_qn)) is not None:
            return known
        module_qn = module_qn_for_entity(
            class_qn, self.type_inference.module_qn_to_file_path
        )
        root = self._cached_module_root(module_qn) if module_qn else None
        simple = class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        traits: set[str] = set()
        exclusions: set[tuple[str, str]] = set()
        aliases: list[PhpTraitAlias] = []
        abstract_methods: set[str] = set()
        stack = [root] if root is not None else []
        while stack:
            node = stack.pop()
            # Matched by the qn the definition pass registers it under: an
            # anonymous class has no name, and two namespace blocks of one
            # file may each declare a `C` (Greptile on PR #3240). The name
            # check only spares the scope walk for every other declaration.
            name_node = node.child_by_field_name(cs.FIELD_NAME)
            if (
                node.type in _PHP_TYPE_DECLARATIONS
                and module_qn is not None
                and (name_node is None or safe_decode_text(name_node) == simple)
                and type_declaration_qn(node, module_qn) == class_qn
            ):
                found = php_trait_composition(node)
                traits |= found.traits
                exclusions |= found.exclusions
                aliases.extend(found.aliases)
                abstract_methods |= found.abstract_methods
            stack.extend(node.children)
        composition = PhpTraitComposition(
            frozenset(traits),
            frozenset(exclusions),
            tuple(aliases),
            frozenset(abstract_methods),
        )
        self._php_composition_memo[class_qn] = composition
        return composition

    def _linearized_bases(
        self, class_qn: str, seen: frozenset[str], memo: dict[str, list[str]]
    ) -> list[str]:
        # Dart's lookup order: the class's `with` mixins, last applied first,
        # then its superclass and that one's own, up the chain. A mixin
        # applied with `with` brings its own members only: its recorded bases
        # are its `on` types, which the class's superclass must implement,
        # not implementations of their own. In `class C extends B with M`,
        # `mixin M on A`, `label()` runs B's. Each `with` applies the mixin
        # anew on top of the superclass, even one that mixed it in already,
        # so a base met twice keeps its first, nearest place: in
        # `class C extends P with M`, `P extends Object with M`, `label()`
        # runs M's, not P's override (Greptile on PR #3240). `memo` keeps a
        # class from being walked once per subclass that reaches it.
        if (known := memo.get(class_qn)) is not None:
            return known
        order: list[str] = []
        for base in reversed(self.class_inheritance.get(class_qn, [])):
            if base in seen:
                continue
            order.append(base)
            if not self._dart_is_mixin(base):
                order.extend(self._linearized_bases(base, seen | {base}, memo))
        memo[class_qn] = list(dict.fromkeys(order))
        return memo[class_qn]

    def _dart_is_mixin(self, class_qn: str) -> bool:
        # Whether the file declaring `class_qn` declares it as a `mixin`.
        # Dart has no nested types, so it is one of the file's top-level
        # declarations. A type outside the project is no known mixin.
        if (known := self._dart_mixin_memo.get(class_qn)) is not None:
            return known
        module_qn = module_qn_for_entity(
            class_qn, self.type_inference.module_qn_to_file_path
        )
        root = self._cached_module_root(module_qn) if module_qn else None
        simple = class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        # A mixin_declaration has no name field: its name is its one
        # `identifier` child (the `on` types are `type_identifier`s).
        is_mixin = root is not None and any(
            node.type == cs.TS_DART_MIXIN_DECLARATION
            and any(
                child.type == cs.TS_DART_IDENTIFIER
                and safe_decode_text(child) == simple
                for child in node.named_children
            )
            for node in root.named_children
        )
        self._dart_mixin_memo[class_qn] = is_mixin
        return is_mixin

    def _go_local_in_scope(self, call: _CallSite) -> bool:
        # Only where the local is in scope: a `helper()` before an inner
        # block's `helper := ...`, or after that block closes, is the
        # package's function (#2616 review). A call with no position falls
        # back to the whole function.
        return self._local_in_scope(call, self.go_local_scopes)

    @staticmethod
    def _local_in_scope(
        call: _CallSite,
        scopes: Mapping[str, Mapping[str, tuple[tuple[int, int], ...]]],
    ) -> bool:
        if not call.caller_qn or cs.SEPARATOR_DOT in call.call_name:
            return False
        spans = scopes.get(call.caller_qn, {}).get(call.call_name)
        if not spans:
            return False
        point = call.call_point
        return point is None or any(start <= point < end for start, end in spans)

    def _resolve_c_family_inherited_member(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # Inside a C/C++ member function a call with no receiver finds a
        # member of the class or of a base, nearest class first: the one way
        # such a call reaches a method, so the simple-name fallback offers
        # none (issue #2575). The scope walk already answered the class's own
        # members; this answers the inherited ones. Caller-specific, so it
        # runs ahead of the module-keyed cache. Multiple competing bases
        # cannot fall through to an unrelated free function. A call on
        # the caller's own object (`this->label()`, `(*this).label()`) finds
        # the same members (PR #3240). A chain's name (`make().label`) is the
        # chain stage's: it resolves `make` here with the chain's flag.
        if (
            call.receiver is cs.CallReceiver.OTHER
            or not call.caller_qn
            or cs.SEPARATOR_DOT in call.call_name
        ):
            return False, None
        language = call.language or self._module_language(call.module_qn)
        if language not in cs.C_FAMILY_LANGUAGES:
            return False, None
        through_this = call.receiver is cs.CallReceiver.SELF
        # A parameter or local of the name hides every member where it is in
        # scope: `void D::run(void (*dispatch)()) { dispatch(); }` calls the
        # parameter, not an inherited `B::dispatch` (CodeRabbit, PR #2948).
        # It never hides `this->dispatch()`.
        if not through_this and self._local_in_scope(call, self.cpp_local_scopes):
            return False, None
        # A class nested in another looks the name up in its own scope and
        # bases first, then in each enclosing class's: `Outer::Inner::run`
        # reaches `Base::ping` through `Outer : Base` (CodeRabbit, PR #2948).
        # The first class scope declaring the name ends the walk. `this` is
        # the innermost class's object, so `this->ping()` stops there.
        owner = self._enclosing_class(call.caller_qn) or call.class_context
        while owner is not None:
            if definers := self._cpp_member_definers(owner, call.call_name):
                method = self._cpp_unique_member_method(
                    definers, call.call_name, owner=owner
                )
                return method is not None or len(definers) > 1, method
            owner = None if through_this else self._enclosing_class(owner)
        return False, None

    def _cpp_member_definers(self, owner: str, call_name: str) -> list[str]:
        """Every class C++ unqualified lookup of `call_name` visits from
        `owner` (itself and its bases) that declares the name, as a method
        or as a data member; empty when this class scope declares none."""
        # `Base(1)` names the class, not its constructor: unqualified lookup
        # never finds a constructor, so the construction path must bind it
        # (INSTANTIATES and the destructor edge) instead (CodeRabbit, PR #2948).
        # A data member of the name hides a base's method as a member
        # function does: `void (*dispatch)();` in `D` makes `dispatch()` call
        # the pointer, not `B::dispatch` (Greptile, PR #2948). So lookup runs
        # over every class declaring the name, field or method.
        return [
            class_qn
            for class_qn in self._mro(owner)
            if qn_markers.strip_dup_marker(class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1])
            != call_name
            and (
                self._declares_cpp_method(class_qn, call_name)
                or self._declares_cpp_field(class_qn, call_name)
            )
        ]

    def _cpp_class_using_base(self, class_qn: str, call_name: str) -> str | None:
        module = module_qn_for_entity(
            class_qn, self.type_inference.module_qn_to_file_path
        )
        if not module or (root := self._cached_module_root(module)) is None:
            return None
        return cpp_local_types.using_base(
            root, class_qn.removeprefix(module), call_name
        )

    def _cpp_using_target_base(
        self, cls: str, base: str, definers: set[str]
    ) -> str | None:
        suffix = f"{cs.SEPARATOR_DOT}{base}"
        bases = [
            qn
            for qn in self._mro(cls)
            if qn != cls
            and (qn == base or qn.endswith(suffix))
            and any(definer in self._mro(qn) for definer in definers)
        ]
        return bases[0] if len(bases) == 1 else None

    def _cpp_lookup_definers(
        self,
        cls: str,
        definers: set[str],
        call_name: str,
        seen: frozenset[str],
    ) -> set[str] | None:
        # C++ per-branch member lookup ([class.member.lookup]): a class's own
        # declaration or using-declaration hides other bases only within its
        # own inheritance subtree, never across competing sibling branches
        # (Codex P2, #4038).
        if cls in seen:
            return set()
        if cls in definers:
            return {cls}
        next_seen = seen | {cls}
        if base := self._cpp_class_using_base(cls, call_name):
            target = self._cpp_using_target_base(cls, base, definers)
            if target is None:
                return None
            return self._cpp_lookup_definers(target, definers, call_name, next_seen)
        found: set[str] = set()
        for parent in self.class_inheritance.get(cls, ()):
            branch = self._cpp_lookup_definers(parent, definers, call_name, next_seen)
            if branch is None:
                return None
            found.update(branch)
        return found

    def _cpp_unique_member_method(
        self,
        definers: list[str],
        call_name: str,
        *,
        owner: str | None = None,
    ) -> tuple[str, str] | None:
        """The method lookup of `call_name` finds among `definers`, or None
        when the name it finds is no single method (a data member, or an
        ambiguous lookup)."""
        # A member hides the name in every base its class derives from, so
        # lookup finds the definers no other definer derives from: in a
        # virtual diamond, DB::probe over DA::probe, though a breadth-first
        # walk meets DA first (Greptile, PR #2948). A class using-declaration
        # can select one of two otherwise ambiguous bases (#3684).
        found = self._cpp_most_derived_definers(definers)
        if len(found) > 1 and owner is not None:
            # Only an otherwise ambiguous lookup needs the class body.
            # An out-of-line definition can live in a different file.
            branch_definers = self._cpp_lookup_definers(
                owner, set(definers), call_name, frozenset()
            )
            found = (
                self._cpp_most_derived_definers(branch_definers)
                if branch_definers is not None
                else []
            )
        if len(found) != 1 or not self._declares_cpp_method(found[0], call_name):
            return None
        return (
            cs.NodeLabel.METHOD.value,
            f"{found[0]}{cs.SEPARATOR_DOT}{call_name}",
        )

    def _cpp_most_derived_definers(self, definers: Iterable[str]) -> list[str]:
        candidates = list(definers)
        return [
            class_qn
            for class_qn in candidates
            if not any(
                other != class_qn and class_qn in self._mro(other)
                for other in candidates
            )
        ]

    def _declares_cpp_method(self, class_qn: str, name: str) -> bool:
        return (
            self.function_registry.get(f"{class_qn}{cs.SEPARATOR_DOT}{name}")
            == cs.NodeLabel.METHOD.value
        )

    def _declares_cpp_field(self, class_qn: str, name: str) -> bool:
        # A function-pointer or `std::function` member, or any typed field
        # (an object with `operator()`).
        return class_qn in self.cpp_callable_fields.get(
            name, ()
        ) or name in self.type_inference.class_field_types.get(class_qn, {})

    def _enclosing_class(self, qualified_name: str) -> str | None:
        # The nearest class above a definition, through any functions it is
        # nested in; the module boundary (not in the registry) ends the walk.
        scope = qualified_name
        while cs.SEPARATOR_DOT in scope:
            scope = self._parent_qn(scope)
            label = self.function_registry.get(scope)
            if label == cs.NodeLabel.CLASS.value:
                return scope
            if label is None:
                return None
        return None

    def _js_object_member_call(self, call: _CallSite) -> tuple[str, str, str] | None:
        # `<receiver>.<key>(...)` split as (head, rest of the receiver, key)
        # for a JS/TS call when some object literal is bound to a name; None
        # otherwise. A receiver the type map holds is a typed value, which
        # the typed paths own.
        if (
            call.language not in cs.JS_TS_LANGUAGES
            or not self.function_registry.has_object_bindings()
        ):
            return None
        receiver, sep, key = call.call_name.rpartition(cs.SEPARATOR_DOT)
        if not sep or not receiver:
            return None
        head, _, rest = receiver.partition(cs.SEPARATOR_DOT)
        if call.local_var_types and head in call.local_var_types:
            return None
        return head, rest, key

    def _object_member_result(
        self, binding_qn: str, key: str
    ) -> tuple[str, str] | None:
        member = self.function_registry.object_binding_member(binding_qn, key)
        if member is None or member not in self.function_registry:
            return None
        return self.function_registry[member].value, member

    def _js_local_receiver(
        self, call: _CallSite, head: str
    ) -> js_ts_utils.JsLocalIntro | None:
        # The innermost introduction of `head` around the call by the calling
        # function or one enclosing it; None when only the module or an
        # import binds the name there.
        if not call.caller_qn:
            return None
        intros = self.js_local_scopes.get(call.caller_qn, {}).get(head, ())
        point = call.call_point
        enclosing = [i for i in intros if point is None or i.start <= point < i.end]
        if not enclosing:
            return None
        return max(enclosing, key=lambda intro: intro.start)

    def _resolve_js_object_member(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # `api.fetchUser()` on a name an object literal is bound to: that
        # literal's member (issue #2763). Caller-specific, as a parameter or
        # other local of the receiver's name shadows the module's or an
        # import's `api` (#2763 review), so ahead of the cache.
        parts = self._js_object_member_call(call)
        if parts is None:
            return False, None
        head, rest, key = parts
        local = self._js_local_receiver(call, head)
        if local is None:
            result = self._js_module_object_member(call, head, rest, key)
        elif (
            local.object_literal
            and not rest
            and not self._js_shared_binding(call, head, local)
            and not self._js_inner_binding(call, head, local)
        ):
            result = self._js_local_object_member(call, head, key)
        else:
            result = None
        if result is None:
            return False, None
        self.last_bound_member = result[1]
        return True, result

    def _js_shared_binding(
        self, call: _CallSite, head: str, local: js_ts_utils.JsLocalIntro
    ) -> bool:
        # Two literals one function binds to the name (in sibling blocks)
        # register their members under one binding qn, whatever keys each
        # has, so which literal a call means is not known there (#2763
        # review).
        intros = self.js_local_scopes.get(call.caller_qn or "", {}).get(head, ())
        return sum(1 for i in intros if i.object_literal and i.owner == local.owner) > 1

    def _js_inner_binding(
        self, call: _CallSite, head: str, local: js_ts_utils.JsLocalIntro
    ) -> bool:
        # A function nested in the one whose literal the call reads that
        # binds the name to a literal of its own, in a block the call is
        # past (`if (flag) { const api = {...} }`): the walk up from the
        # caller would reach that function's binding first (Greptile, PR
        # #3118).
        intros = self.js_local_scopes.get(call.caller_qn or "", {}).get(head, ())
        return any(i.object_literal and i.owner > local.owner for i in intros)

    def _js_local_object_member(
        self, call: _CallSite, head: str, key: str
    ) -> tuple[str, str] | None:
        # `tools.build()` where `const tools = { build: () => 2 }` is written
        # in the calling function or one enclosing it.
        scope = call.caller_qn
        while scope and scope != call.module_qn:
            binding_qn = f"{scope}{cs.SEPARATOR_DOT}{head}"
            if self.function_registry.has_object_binding(binding_qn):
                # The nearest function binding the name decides, also when
                # two of its blocks bind it and no member is chosen (bot
                # review on PR #3118).
                return self._object_member_result(binding_qn, key)
            scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
        return None

    def _js_module_object_member(
        self, call: _CallSite, head: str, rest: str, key: str
    ) -> tuple[str, str] | None:
        # An object literal bound at module level, here or in the module an
        # import names (`import { api }`, `import * as ns` + `ns.api.f()`, a
        # CommonJS destructure, or `import api` of an `export default
        # { ... }`): its member registers under its module without the
        # object's name.
        import_map = self.import_processor.import_mapping.get(call.module_qn, {})
        base = import_map.get(head) or f"{call.module_qn}{cs.SEPARATOR_DOT}{head}"
        binding_qn = f"{base}{cs.SEPARATOR_DOT}{rest}" if rest else base
        if head in import_map:
            # What the source module exports under the name, through its
            # export table: `export { publicApi as api }` beside a private
            # `const api` gives the importer `publicApi` (bot review on PR
            # #3118).
            is_member = self.import_processor.is_js_member_import(
                call.module_qn, head
            ) or (
                bool(rest)
                and self.import_processor.binds_js_whole_module(call.module_qn, head)
            )
            followed = self.import_processor.follow_js_reexports(
                binding_qn,
                self.type_inference.module_qn_to_file_path,
                self.function_registry,
                member=is_member,
            )
            if followed != binding_qn:
                return self._object_member_result(followed, key)
        return self._object_member_result(binding_qn, key)

    def _resolution_cache_key(self, call: _CallSite) -> _ResolutionKey | None:
        module_qn, caller_qn = call.module_qn, call.caller_qn
        # The cache is keyed by the call and its module, not its caller, so a
        # caller whose class carries extends-clause type arguments must bypass
        # it: its member resolution is class-context-dependent (#875) and a
        # sibling class's cached answer for the same name would be wrong.
        use_cache = not call.local_var_types and not (
            call.language == cs.SupportedLanguage.DART
            and call.class_context in self.type_inference.dart_extends_type_args
        )
        # A Rust caller nested below the file module (an inline `mod` block)
        # or holding function-body `use` declarations of its own resolves
        # caller-dependently: its scope's imports shadow file items, so the
        # file-keyed cache would serve it another caller's answer. A file
        # holding initializer-block uses resolves SITE-dependently (the
        # block's use answers only calls inside its span), so no caller in
        # it may share cached answers either. A Julia caller inside a nested
        # `module` block is caller-dependent for the same reason (the block's
        # own `using` shadows the file-level bindings).
        nested_caller = (
            caller_qn is not None
            and caller_qn.startswith(f"{module_qn}{cs.SEPARATOR_DOT}")
            and cs.SEPARATOR_DOT in caller_qn[len(module_qn) + 1 :]
        )
        if (
            call.language == cs.SupportedLanguage.RUST
            and caller_qn
            and (
                module_qn in self.import_processor.rust_block_scope_imports
                or module_qn in self.import_processor.rust_block_items
                or (
                    caller_qn.startswith(f"{module_qn}{cs.SEPARATOR_DOT}")
                    and (
                        cs.SEPARATOR_DOT in caller_qn[len(module_qn) + 1 :]
                        or caller_qn in self.import_processor.rust_fn_scope_imports
                    )
                )
            )
        ) or (call.language == cs.SupportedLanguage.JULIA and nested_caller):
            use_cache = False
        if (
            call.language == cs.SupportedLanguage.PYTHON
            and self._python_call_is_position_dependent(
                module_qn, caller_qn, call.call_name
            )
        ):
            use_cache = False
        if not use_cache:
            return None
        # `new X()` and a bare `X()` in one module are different
        # questions with different answers, so they never share a slot; so
        # are PHP's `count($xs)` and `$bag->count()`, both named `count`,
        # and a resolve with no language and one with the module's.
        return (
            call.call_name,
            module_qn,
            call.language,
            call.constructing,
            call.receiver,
        )

    def _python_local_import_names(self, module_qn: str) -> frozenset[str]:
        cache = getattr(self, "_py_local_import_names_cache", None)
        if isinstance(cache, dict) and module_qn in cache:
            return cache[module_qn]
        parsed = self._python_module_ast(module_qn)
        names = (
            _py_collect_local_import_names(parsed)
            if parsed is not None
            else frozenset()
        )
        if isinstance(cache, dict):
            cache[module_qn] = names
        return names

    def _python_has_scoped_import(self, module_qn: str, call_name: str) -> bool:
        if (
            cs.SEPARATOR_DOT not in call_name
            and call_name in self._python_local_import_names(module_qn)
        ):
            return True
        sites_map = getattr(self.import_processor, "_import_sites", None)
        module_sites = (
            sites_map.get(module_qn) if isinstance(sites_map, Mapping) else None
        )
        if isinstance(module_sites, Mapping):
            site = module_sites.get(call_name)
            if isinstance(site, Mapping) and site.get(cs.KEY_IMPORT_SCOPE):
                return True
        rebinds_map = getattr(self.import_processor, "python_import_rebinds", None)
        return isinstance(rebinds_map, Mapping) and call_name in rebinds_map.get(
            module_qn, ()
        )

    def python_import_at(
        self, module_qn: str, name: str, caller_qn: str | None, call_point: int
    ) -> str | None:
        """What an import binds `name` to where a call stands. The import map
        holds one target per name for the whole file, which may be another
        function's own import."""
        if not self._python_has_scoped_import(module_qn, name):
            return self.import_processor.import_mapping.get(module_qn, {}).get(name)
        kind, target = self._py_scope_visible_import(
            module_qn, name, caller_qn, call_point
        )
        return target if kind in ("local_import", "module_import") else None

    def python_class_at(
        self, module_qn: str, written: str, caller_qn: str | None, call_point: int
    ) -> str | None:
        """The indexed class `Store` or `pkg.Store` names where a call stands.
        A name no import binds is the module's own: a foreign or unbound one
        does not stand for a class elsewhere that shares it."""
        head, dot, rest = written.partition(cs.SEPARATOR_DOT)
        imported = self.python_import_at(module_qn, head, caller_qn, call_point)
        own = f"{module_qn}{cs.SEPARATOR_DOT}{head}"
        for base in (imported, own) if imported else (own,):
            qn = follow_reexports(
                f"{base}{dot}{rest}",
                self.import_processor.import_mapping,
                self.function_registry,
                python_stars=self.import_processor.python_star_rules,
            )
            if self.function_registry.get(qn) == NodeType.CLASS:
                return qn
        return None

    def _python_call_is_position_dependent(
        self, module_qn: str, caller_qn: str | None, call_name: str
    ) -> bool:
        if self._python_has_scoped_import(module_qn, call_name):
            return True
        if cs.SEPARATOR_DOT in call_name:
            return False
        if (
            caller_qn is None
            or caller_qn == module_qn
            or self.function_registry.get(caller_qn) == cs.NodeLabel.CLASS.value
        ):
            return True
        parsed = self._python_module_ast(module_qn)
        if parsed is None:
            return False
        state, _, count = _python_final_module_binding(parsed, call_name)
        return count > 1 or state in ("uncertain", "def_then_star")

    def _resolve_structural_call(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name, module_qn = call.call_name, call.module_qn
        if result := self._try_resolve_iife(call_name, module_qn):
            return True, result

        if (answer := self._resolve_call_on_super(call))[0]:
            return answer

        if cs.SEPARATOR_DOT in call_name and self._is_method_chain(
            call_name, call.language
        ):
            # A chained call resolves via return-type inference only; it does NOT
            # fall through to the trie fallback, because a hop returning a container
            # (`Kids() []Command`) or an unknown type must drop the edge rather than
            # rebind the final method by bare name (a false `Command.Run`). C++ is the
            # exception: a `foo().bar()` receiver with an unrecordable return type
            # (`auto`/trailing/decltype, e.g. fmt's get_container(out).append) fell to
            # the bare-method trie before chained typing existed, so preserve that
            # fallback for C++ to avoid dropping edges the typing can't yet recover.
            return True, self._resolve_chained_call(
                call_name,
                module_qn,
                call.local_var_types,
                call.class_context,
                call.caller_qn,
                call.language,
                call.call_point,
                call.receiver,
            )

        # A Rust caller INSIDE an inline `mod` block sees that module's own
        # items and imports first (its `use` shadows the enclosing file's
        # items for code within the block). Caller-dependent, so never
        # cached under the file-scoped key.
        if call.language == cs.SupportedLanguage.RUST and call.caller_qn:
            scoped = self._try_resolve_rust_inline_scope(
                call_name, module_qn, call.caller_qn, call.call_point
            )
            if scoped is not None:
                return True, scoped[0]
            return self._resolve_rust_scoped_type_path(call)
        return False, None

    def _resolve_call_on_super(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name = call.call_name
        if call_name.startswith(
            f"{cs.KEYWORD_SUPER}{cs.CHAR_PAREN_OPEN}"
        ) and self._is_python_call(call):
            return True, self._python_super_member(call)
        if not self._is_super_call(call_name):
            return False, None
        # A JS/TS chain off `super.m()` is typed hop by hop like one off
        # `this.m()`. Dart also needs the return type of the first hop.
        # The direct super lookup reads only a single member name.
        is_dart = call.language == cs.SupportedLanguage.DART
        if (is_dart or call.language in cs.JS_TS_LANGUAGES) and self._is_method_chain(
            call_name, call.language
        ):
            return False, None
        if is_dart and cs.SEPARATOR_DOT in call_name:
            return True, self._resolve_dart_super_call(
                call_name, call.class_context, call.module_qn
            )
        return True, self._resolve_super_call(call_name, call.class_context)

    def _resolve_rust_scoped_type_path(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # `Type::f()` where a `use` in the caller's own body or enclosing
        # inline mod names `Type`. Every probe below reads the FILE's
        # bindings and then searches types by simple name, so the crate's
        # own `Builder` answered for `mod tests { use my_beta::Builder; }`
        # and any first-party `Parser` for a function-scoped
        # `use regex_syntax::Parser;`, both as exact edges (issue #2622).
        # Caller-dependent, and the cache key already excludes such callers.
        type_name, sep, item = call.call_name.partition(cs.SEPARATOR_DOUBLE_COLON)
        if (
            not sep
            or not type_name
            or cs.SEPARATOR_DOUBLE_COLON in item
            or cs.SEPARATOR_DOT in call.call_name
        ):
            return False, None
        bound = self._rust_scoped_type(type_name, call.module_qn, call.caller_qn)
        if bound is None:
            return False, None
        return True, self._rust_bound_type_method(bound, item, type_name, call)

    def _rust_bound_type_method(
        self, bound: str, item: str, type_name: str, call: _CallSite
    ) -> tuple[str, str] | None:
        """The method `item` of the one type a caller's scoped `use` binds.

        The type's own or inherited method first. Failing that, what the
        named-owner and external-path stages find for a type the file
        binds: a block written away from the type's definition, registered
        under `<its module>.<Type>`, or a trait default the type does not
        override; for an external `bound`, which holds no methods in the
        graph, only the crate's own impl on it can. A block counts only when
        its own written self path names `bound`: the path names this type,
        so no other type's same-named item is the target, the shadowed one
        the bare-name guess would bind included (PR #2791 review). None
        when the graph holds no such method (a derive or a macro made it).
        """
        if bound == cs.RUST_UNRESOLVABLE_QN:
            return None
        if bound in self.function_registry:
            if own := self._try_method_on_class(
                bound, item, cs.SEPARATOR_DOT, call.call_name, type_name, type_name
            ):
                return own
            owners, name = frozenset({bound}), bound.rpartition(cs.SEPARATOR_DOT)[2]
        else:
            owners = frozenset()
            name = bound.rpartition(cs.SEPARATOR_DOUBLE_COLON)[2]
        return self._rust_owned_method(
            item, call, owners, frozenset({name}), self_type=bound
        )

    def _resolve_rust_prefixed_or_local(
        self, call: _CallSite, cache_key: _ResolutionKey | None
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name, module_qn = call.call_name, call.module_qn
        # A `crate::`/`self::`/`super::` path says outright which module holds
        # the item, so it must not reach the probes that answer by NAME. Both
        # the same-module and the import probe ignore the prefix and hand back
        # the caller's OWN item of that name, which for `super::` is one module
        # too low (issue #1093). Undecided here means the path names nothing
        # first-party, so the ordinary fallbacks still run.
        if (
            call.language == cs.SupportedLanguage.RUST
            and cs.SEPARATOR_DOUBLE_COLON in call_name
            and call_name.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
            in (cs.RUST_CRATE_KEYWORD, cs.KEYWORD_SELF, cs.KEYWORD_SUPER)
        ):
            prefixed, decided = self._try_resolve_rust_module_qualified(
                call_name, module_qn, call.caller_qn
            )
            if decided:
                self._remember_cacheable(cache_key, prefixed)
                return True, prefixed

        # Rust name resolution prefers items defined in the module itself: a
        # glob import NEVER shadows a local item, and a MODULE-scoped named
        # use colliding with one is a compile error (E0255). A use inside a
        # function body DOES shadow module items, but it is stored under the
        # function's qn and already answered by the scope walk above, so at
        # this point same-module wins. Elsewhere imports shadow module-level
        # definitions.
        if call.language == cs.SupportedLanguage.RUST and (
            result := self._try_resolve_same_module(
                call_name, module_qn, call.call_point
            )
        ):
            self._remember_cacheable(cache_key, result)
            return True, result
        return False, None

    def _resolve_typed_receiver_or_csharp(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name, module_qn = call.call_name, call.module_qn
        if call.language == cs.SupportedLanguage.DART and (
            core := self._dart_core_receiver(call)
        ):
            member = call_name.partition(cs.SEPARATOR_DOT)[2]
            return True, self._dart_extension_member(core, member, module_qn)
        # A member call whose receiver has a known FIRST-PARTY class type that
        # defines no such method (own or inherited) is a known non-edge, not an
        # unknown one. The chained and inline receiver paths already drop this
        # shape; the plain-variable path let it reach the probes below, where
        # the same-module function fallback inside the import probe, or the
        # bare-name trie at the end, bound `p.go()` on a `Product` without `go`
        # to an unrelated `go` (issue #1897). Ahead of the import probe for that
        # reason; never cached, because it can only fire with a non-empty local
        # type map and `use_cache` is already False then.
        if self._typed_receiver_lacks_method(
            call_name, module_qn, call.local_var_types, call.language
        ):
            return True, None
        if call.language == cs.SupportedLanguage.CSHARP:
            return self._resolve_csharp_name(call)
        return False, None

    def _dart_core_receiver(self, call: _CallSite) -> str | None:
        """The core type a Dart call is made on: a literal's, or a variable's
        when no project class of that name shadows it."""
        receiver = call.call_name.partition(cs.SEPARATOR_DOT)[0]
        if receiver.startswith(cs.DART_LITERAL_PREFIX):
            return receiver.removeprefix(cs.DART_LITERAL_PREFIX)
        # A typed scalar with no applicable extension cannot call an
        # unrelated free function of the same name. A project class
        # shadowing a core type still takes the ordinary lookup path.
        written = self._two_part_receiver_type(call.call_name, call.local_var_types)
        if written and (
            written.startswith(cs.DART_LITERAL_PREFIX)
            or (
                written in cs.DART_CORE_MEMBERS
                and not self._dart_visible_type(written, call.module_qn)
            )
        ):
            return written
        return None

    def _resolve_csharp_name(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name, module_qn = call.call_name, call.module_qn
        if cs.SEPARATOR_DOUBLE_COLON in call_name or cs.SEPARATOR_DOT in call_name:
            result, decided = self._resolve_csharp_qualified_call(
                call_name, module_qn, call.local_var_types
            )
            if result is not None:
                return True, result
            if decided or cs.SEPARATOR_DOUBLE_COLON in call_name:
                return True, None
        # `new W(1)` under `using W = Zeta.Widget;` names no registered type
        # by its written name, so the trie has no `W` to offer; the type
        # lookup expands the alias to its target (issue #2002).
        if call.constructing and (
            type_qn := self.type_inference.csharp_type_inference._type_name_to_qn(
                call_name, module_qn
            )
        ):
            return True, (self.function_registry[type_qn], type_qn)
        return False, None

    def _resolve_imported_or_module_member(
        self, call: _CallSite, cache_key: _ResolutionKey | None
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name, module_qn = call.call_name, call.module_qn
        if call.language == cs.SupportedLanguage.DART:
            handled, hit = self._resolve_dart_library_name(call)
            if handled:
                return True, hit
        if result := (
            self._try_resolve_via_imports(
                call_name,
                module_qn,
                call.local_var_types,
                call.language,
                call.caller_qn,
                call.call_point,
            )
            or self._try_resolve_same_module(call_name, module_qn, call.call_point)
            # `new Range(5, 1)` naming a top-level type of a sibling file in
            # the same package: visible without an import, so it is that
            # type, not a bare-name guess (issue #2703).
            or self._try_resolve_java_same_package_type(call)
            or self._try_resolve_package_or_table_member(call)
        ):
            self._remember_cacheable(cache_key, result)
            return True, result

        # A Rust `module::item` call names its function through the module
        # path, so it binds inside that module: a direct item, or the
        # module's own `use` re-export (ripgrep's flags::parse() through
        # flags/mod.rs). Runs after the import probes, so an aliased or
        # imported first segment keeps its precise resolution, and DECIDES
        # whenever the path names a real first-party module: an item the
        # module does not hold is a drop, never a bare-name trie guess at
        # an unrelated same-named function (issue #1009).
        if (
            call.language == cs.SupportedLanguage.RUST
            and cs.SEPARATOR_DOUBLE_COLON in call_name
        ):
            result, decided = self._try_resolve_rust_module_qualified(
                call_name, module_qn, call.caller_qn
            )
            if decided:
                self._remember_cacheable(cache_key, result)
                return True, result

        if call.class_context and (
            result := self._resolve_self_sibling_method(call_name, call.class_context)
        ):
            return True, result

        held = self._held_by_module_variable(call)
        if held is not None:
            self._remember_cacheable(cache_key, held)
        return held is not None, held

    def _resolve_dart_library_name(
        self, call: _CallSite
    ) -> tuple[bool, tuple[str, str] | None]:
        # Dart's class and inherited members were checked in caller scope.
        # A remaining bare name must be a declaration visible to its library.
        prefix, _, name = call.call_name.rpartition(cs.SEPARATOR_DOT)
        if prefix and (
            not self._dart_prefix_targets(prefix, call.module_qn)
            or (call.local_var_types and prefix in call.local_var_types)
        ):
            return False, None
        hit = self._dart_top_level(call.module_qn, prefix or None, name)
        return True, (hit[2], hit[1]) if hit else None

    def _try_resolve_package_or_table_member(
        self, call: _CallSite
    ) -> tuple[str, str] | None:
        if (
            call.language == cs.SupportedLanguage.GO
            and cs.SEPARATOR_DOT not in call.call_name
        ):
            return self._try_resolve_go_same_package(call.call_name, call.module_qn)
        # The same probe for a Lua table member spelled with the other
        # separator than its definition (`Account.deposit` for
        # `function Account:deposit`), in a file the import probe skipped.
        if call.language == cs.SupportedLanguage.LUA:
            return self._try_resolve_lua_same_module_member(
                call.call_name, call.module_qn
            )
        return None

    def _held_by_module_variable(self, call: _CallSite) -> tuple[str, str] | None:
        if call.language == cs.SupportedLanguage.PYTHON:
            return self._python_module_var_call(call)
        if call.language == cs.SupportedLanguage.GO:
            return self.go_package_var_call(call.call_name, call.module_qn)
        return None

    def _python_module_var_call(self, call: _CallSite) -> tuple[str, str] | None:
        """What a call through a module-level name runs, when the name holds
        one thing for good (issue #3931): the function or class `X = f`
        copies, or the `__call__` of the class `app = App()` makes one of."""
        head, dot, tail = call.call_name.partition(cs.SEPARATOR_DOT)
        if head in (call.local_var_types or {}) or cs.SEPARATOR_DOT in tail:
            return None
        imported = self.import_processor.import_mapping.get(call.module_qn, {}).get(
            head
        )
        if imported is None:
            owner_qn, name = call.module_qn, "" if dot else head
        elif dot:
            owner_qn, name = imported, tail
        else:
            owner_qn, _, name = imported.rpartition(cs.SEPARATOR_DOT)
        found = self._python_held_callable(name, owner_qn)
        if found is None:
            return None
        class_qn, _, method = found[1].rpartition(cs.SEPARATOR_DOT)
        if found[0] != NodeType.METHOD or method != cs.PY_DUNDER_CALL:
            return found
        found = self._try_resolve_method(class_qn, cs.PY_DUNDER_CALL)
        if found is None:
            # The class may gain it, and its file has no edge to this one.
            self.import_processor.note_unresolved(call.module_qn, cs.PY_DUNDER_CALL)
        return found

    def python_module_names(self, module_qn: str) -> dict[str, ModuleName]:
        """What each name a Python module binds holds once it has run."""
        names = self._py_module_names.get(module_qn)
        if names is None:
            root = self._cached_module_root(module_qn)
            python = self._module_language(module_qn) == cs.SupportedLanguage.PYTHON
            names = module_names(root) if root is not None and python else {}
            self._py_module_names[module_qn] = names
        return names

    def _python_held_callable(
        self, name: str, module_qn: str, seen: frozenset[tuple[str, str]] = frozenset()
    ) -> tuple[str, str] | None:
        """What a call of a module's name runs. For an instance of a class,
        the class's own `__call__`, whether or not the class declares one."""
        held = self.python_module_names(module_qn).get(name)
        if held is None or (module_qn, name) in seen:
            return None
        seen |= {(module_qn, name)}
        if held.holds is Holds.ALIAS:
            # A package's aliases are the re-export walk's: it reads the star
            # imports and the loops that may bind the name again.
            if self.import_processor._is_package_qn(module_qn):
                return None
            return self._python_named_callable(held.source, module_qn, seen)
        if held.holds is Holds.INSTANCE:
            made_by = self._python_named_callable(held.source, module_qn, seen)
            if made_by is not None and made_by[0] == NodeType.CLASS:
                call_qn = f"{made_by[1]}{cs.SEPARATOR_DOT}{cs.PY_DUNDER_CALL}"
                return NodeType.METHOD, call_qn
        return None

    def _python_named_callable(
        self, written: str, module_qn: str, seen: frozenset[tuple[str, str]]
    ) -> tuple[str, str] | None:
        """The function or class `written` (`f`, `mod.f`) names in a module."""
        head, _, rest = written.partition(cs.SEPARATOR_DOT)
        held = self.python_module_names(module_qn).get(head)
        if held is None or held.holds is Holds.UNKNOWN:
            return None
        if held.holds is Holds.IMPORT:
            imported = self.import_processor.import_mapping.get(module_qn, {}).get(head)
            if imported is None:
                return None
            target = f"{imported}{cs.SEPARATOR_DOT}{rest}" if rest else imported
        elif rest:
            return None
        elif held.holds is Holds.DEFINITION:
            target = f"{module_qn}{cs.SEPARATOR_DOT}{head}"
        else:
            return self._python_held_callable(head, module_qn, seen)
        owner_qn, _, name = target.rpartition(cs.SEPARATOR_DOT)
        kind = self.function_registry.get(target)
        # `def f` followed by `f = g` leaves `g` in what an importer reads.
        kept = self.python_module_names(owner_qn).get(name)
        if kind is None or (kept is not None and kept.holds is not Holds.DEFINITION):
            return self._python_held_callable(name, owner_qn, seen)
        return (kind, target) if kind in _PY_HELD_TYPES else None

    def _go_functions_of(self, package_qn: str) -> dict[str, tuple[str, str]]:
        """The functions the package's variables hold (`package_functions`)."""
        if self._go_files_by_package is None:
            files: dict[str, list[str]] = {}
            for module_qn in self.go_package_names:
                files.setdefault(
                    self.type_inference._go_file_package(module_qn), []
                ).append(module_qn)
            self._go_files_by_package = files
        held = self._go_package_functions.get(package_qn)
        if held is None:
            held = package_functions(
                (module_qn, root)
                for module_qn in self._go_files_by_package.get(package_qn, ())
                if (root := self._cached_module_root(module_qn)) is not None
            )
            self._go_package_functions[package_qn] = held
        return held

    def go_package_var_call(
        self, call_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        """The function a call through a package variable runs, followed from
        variable to variable (`package_var_call` in the Rust engine)."""
        name, module = call_name, module_qn
        seen: set[tuple[str, str]] = set()
        while True:
            package, name = self._go_member_package(name, module)
            held = self._go_functions_of(package).get(name) if package else None
            if held is None or (package, name) in seen:
                return None
            seen.add((package, name))
            module, name = held
            if cs.SEPARATOR_DOT in name:
                found = self._go_imported_function(name, module)
            else:
                found = self._try_resolve_same_module(
                    name, module
                ) or self._try_resolve_go_same_package(name, module)
            if found is not None:
                return found if found[0] == NodeType.FUNCTION else None

    def _go_member_package(self, written: str, module_qn: str) -> tuple[str, str]:
        """The package a name is looked up in, and its name there; no package
        for a longer path or a prefix no import binds."""
        prefix, dot, member = written.partition(cs.SEPARATOR_DOT)
        if not dot:
            return self.type_inference._go_file_package(module_qn), written
        if cs.SEPARATOR_DOT in member:
            return "", member
        imports = self.import_processor.import_mapping.get(module_qn, {})
        return imports.get(prefix, ""), member

    def _go_imported_function(
        self, written: str, module_qn: str
    ) -> tuple[str, str] | None:
        package, name = self._go_member_package(written, module_qn)
        if self._go_files_by_package is None or not package:
            return None
        for module in self._go_files_by_package.get(package, ()):
            candidate = f"{module}{cs.SEPARATOR_DOT}{name}"
            if self.function_registry.get(candidate) == NodeType.FUNCTION:
                return NodeType.FUNCTION, candidate
        return None

    def _try_resolve_java_same_package_type(
        self, call: _CallSite
    ) -> tuple[str, str] | None:
        if (
            call.language != cs.SupportedLanguage.JAVA
            or not call.constructing
            or cs.SEPARATOR_DOT in call.call_name
        ):
            return None
        # A single-type import shadows the package's other types (JLS 6.4.1):
        # `new Date()` under `import java.util.Date;` is java.util's, so it is
        # left to the import and external-target probes.
        if call.call_name in (
            self.import_processor.import_mapping.get(call.module_qn) or {}
        ):
            return None
        engine = self.type_inference.java_type_inference
        qn = engine.same_package_type_qn(call.call_name, call.module_qn)
        if qn is None or self.function_registry.get(qn) != NodeType.CLASS:
            return None
        return NodeType.CLASS.value, qn

    def _resolve_external_target(
        self, call: _CallSite, cache_key: _ResolutionKey | None
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name, module_qn = call.call_name, call.module_qn
        # A bare name explicitly imported from outside the project binds to that
        # external symbol. Since precise import / same-module resolution above
        # already failed, the symbol is unindexed; do NOT let the simple-name
        # trie fallback rebind it to an unrelated first-party symbol of the same
        # name. (The instantiation eval caught `from evals import GraphData;
        # GraphData()` being resolved to codebase_rag's own GraphData class.)
        if cs.SEPARATOR_DOT not in call_name and self._is_external_import(
            call_name, module_qn, call.language
        ):
            self._remember_cacheable(cache_key, None)
            return True, None

        # Likewise for a JS/TS name the export walk followed to another
        # binding (`export { beta as renamed } from "left-pad"`): the import
        # names that binding, which nothing above resolved, so no same-named
        # function is it. The guard above reads only the importer's own
        # target, which names the barrel (bot review on PR #2994).
        if self._js_reexport_led_nowhere(call_name, module_qn, call.language):
            self._remember_cacheable(cache_key, None)
            return True, None

        # A dotted call on an import whose target still holds a raw
        # slash-separated module path (github.com/x/y) is a call into an
        # EXTERNAL module: local Go paths were rewritten to project qns at
        # import time, so a surviving slash path is definitionally outside
        # the repo. The symbol is unindexed; do not let the last-segment trie
        # fallback rebind it to an unrelated first-party function.
        if self._is_external_path_import(call_name, module_qn):
            self._remember_cacheable(cache_key, None)
            return True, None

        # A member call `obj.method` whose receiver has a KNOWN inferred type that is
        # not a first-party class is a call on an external object (e.g. a
        # `std::string`). Precise local-type resolution above already failed, so the
        # method lives on the external type; do NOT let the simple-name trie fallback
        # rebind it to an unrelated first-party method of the same name. Untyped
        # receivers keep the fallback (their type is unknown, not known-external).
        if self._receiver_type_is_external(call_name, module_qn, call.local_var_types):
            self._remember_cacheable(cache_key, None)
            return True, None
        return False, None

    def _resolve_untyped_member_or_unresolvable(
        self, call: _CallSite, cache_key: _ResolutionKey | None
    ) -> tuple[bool, tuple[str, str] | None]:
        call_name, module_qn, language = call.call_name, call.module_qn, call.language
        # A JS/TS/Dart member call on an UNTYPED receiver (`view.render(...)`
        # where `view` is a param constructed in the caller) targets a MEMBER:
        # the bare-name trie would rebind it to an arbitrary same-named
        # candidate (express's application.render; a Dart `h.greet()` picking
        # the closest class's greet), a false edge that also hides the real
        # method from dead-code. Bind the UNIQUE member-like candidate (parent
        # qn itself registered) or drop. Typed Dart receivers never reach this:
        # the local-type path above already bound them.
        if (
            language in cs.JS_TS_LANGUAGES or language == cs.SupportedLanguage.DART
        ) and cs.SEPARATOR_DOT in call_name:
            if language == cs.SupportedLanguage.DART and (
                result := self._resolve_dart_external_base_arg_member(
                    call_name, call.class_context, call.local_var_types
                )
            ):
                return True, result
            result = self._resolve_js_member_call_unique(call_name, module_qn)
            if language in cs.JS_TS_LANGUAGES:
                # Chosen because no other visible class defines the name, not
                # because anything says the receiver is that class (issue
                # #2609). Only the call site's AST can say that, so the call
                # processor confirms or drops the pick from the receiver's
                # declaration, and picks again with the declared class in
                # view, which an imported alias of it may alone name (issue
                # #3276), so no pick is judged too; this caller-independent
                # verdict is what caches.
                self.last_verdict = (
                    NameMatch(result[1], 1) if result else cs.EdgeResolution.HEURISTIC
                )
            self._remember_cacheable(cache_key, result)
            return True, result

        # A bare name imported from an unrepresentable #[path] module is
        # spoken for by that (unresolvable) import: the precise probes above
        # already declined, so drop it rather than let the trie rebind it to
        # a name-derived shadow file that merely shares the name (issue #1082).
        if (
            language == cs.SupportedLanguage.RUST
            and cs.SEPARATOR_DOT not in call_name
            and self._rust_name_maps_unresolvable(call_name, module_qn, call.caller_qn)
        ):
            self._remember_cacheable(cache_key, None)
            return True, None
        return False, None

    def _remember_cacheable(
        self, cache_key: _ResolutionKey | None, result: tuple[str, str] | None
    ) -> None:
        if cache_key is not None:
            self._remember(cache_key, result)

    def _remember(
        self, cache_key: _ResolutionKey, result: tuple[str, str] | None
    ) -> None:
        self._simple_resolution_cache[cache_key] = result
        self._resolution_labels[cache_key] = self.last_verdict

    def _rust_name_maps_unresolvable(
        self, call_name: str, module_qn: str, caller_qn: str | None
    ) -> bool:
        import_mapping = self.import_processor.import_mapping
        for scope in (*self._rust_enclosing_scopes(module_qn, caller_qn), module_qn):
            if import_mapping.get(scope, {}).get(call_name) == cs.RUST_UNRESOLVABLE_QN:
                return True
        return False

    def _resolve_rust_external_path(
        self, call: _CallSite, cache_key: _ResolutionKey | None
    ) -> tuple[bool, tuple[str, str] | None]:
        # A Rust path whose head binds an item outside the project names
        # that crate's associated function: `String::new()`,
        # `Default::default()`, `std::mem::take(..)`, `fmt::Debug::fmt(..)`
        # under `use std::fmt`, `tokio::sync::Mutex::new(..)` with tokio in
        # the manifest. The graph holds none of them, and every probe below
        # answers by name alone: the type lookup with an out-of-scope
        # first-party `String`, the same-module guess with the file's own
        # `fn new`, the trie with any type's `new` (issue #2543). Only an
        # impl block ON the external type (`impl From<Foo> for u8`) can
        # hold a first-party target, so the path decides here.
        path = _rust_assoc_path(call)
        if path is None:
            return False, None
        object_path, item = path
        if not self._rust_head_is_external(
            object_path[0], call.module_qn, call.caller_qn
        ):
            return False, None
        result = self._rust_owned_method(
            item, call, frozenset(), frozenset({object_path[-1]})
        )
        self._remember_cacheable(cache_key, result)
        return True, result

    def _resolve_rust_named_owner(
        self, call: _CallSite, cache_key: _ResolutionKey | None
    ) -> tuple[bool, tuple[str, str] | None]:
        # The last stop before the bare-name trie for a Rust call that names
        # the type owning its target: `Type::f()` or `Self::f()` on a
        # first-party type, or a method on a literal, whose type is a
        # primitive. Every precise probe has missed, so the target is a
        # method the graph cannot see (a derive's `Config::default()`,
        # clap's `Cli::parse()`) unless an impl block elsewhere or a trait
        # default supplies it; the trie would bind whatever type's
        # same-named method sat closest (issue #2543). A type alias, a
        # generic parameter or an external type the probes above did not
        # place is unknown rather than known, and keeps the trie.
        if path := _rust_assoc_path(call):
            object_path, item = path
            # A path names one type, so a block written away from it counts
            # only when its own self path names that type: by name alone,
            # another same-named type's block won on import distance.
            if (bound := self._rust_path_type_qn(object_path, call)) is not None:
                result = self._rust_bound_type_method(
                    bound, item, object_path[-1], call
                )
                self._remember_cacheable(cache_key, result)
                return True, result
            owners = self._rust_qualifier_types(
                object_path, call.module_qn, call.class_context
            )
            if owners is None:
                result = self._rust_same_named_type_method(object_path[-1], item, call)
                if result is not None:
                    self._remember_cacheable(cache_key, result)
                return result is not None, result
            names = frozenset(qn.rpartition(cs.SEPARATOR_DOT)[2] for qn in owners)
            result = self._rust_owned_method(item, call, owners, names)
            # `Self` means the caller's impl target, so the answer is the
            # caller's, never the module's.
            if object_path != [cs.RS_SELF_TYPE]:
                self._remember_cacheable(cache_key, result)
            return True, result
        if call.language != cs.SupportedLanguage.RUST:
            return False, None
        receiver, _sep, item = call.call_name.rpartition(cs.SEPARATOR_DOT)
        if not receiver or (types := rs_utils.literal_receiver_types(receiver)) is None:
            return False, None
        result = self._rust_owned_method(item, call, frozenset(), types)
        self._remember_cacheable(cache_key, result)
        return True, result

    def _rust_same_named_type_method(
        self, type_name: str, item: str, call: _CallSite
    ) -> tuple[str, str] | None:
        # Several types have the name and no path says which one is meant.
        # `Mutex::new()` still names a method of a `Mutex`: the trie would
        # take the `new` of any type that sits closer.
        methods = [
            method
            for qn in self._rust_reachable_types(type_name, call.module_qn)
            if (method := f"{qn}{cs.SEPARATOR_DOT}{item}") in self.function_registry
        ]
        if not methods:
            return None
        best = self._best_trie_candidate(methods, call.module_qn)
        self.last_verdict = NameMatch(best, len(methods))
        return self.function_registry[best], best

    def _rust_qualifier_types(
        self, object_path: list[str], module_qn: str, class_context: str | None
    ) -> frozenset[str] | None:
        """The first-party type qns a Rust `Type::` qualifier names, or None.

        `Self` is the caller's impl target; when that impl block sits away
        from its type's definition its qn is unregistered, so the type it
        names is added. Any other qualifier counts only when it resolves to
        a registered struct, enum, union or trait: a type alias's target is
        not recorded, so its methods are not knowable from its qn.
        """
        qualifier = object_path[-1]
        owners: set[str] = set()
        if object_path == [cs.RS_SELF_TYPE]:
            if not class_context:
                return None
            owners.add(class_context)
            if class_context in self.function_registry:
                return frozenset(owners)
            qualifier = class_context.rpartition(cs.SEPARATOR_DOT)[2]
        type_qn = self._resolve_class_name(qualifier, module_qn)
        if type_qn is not None and self.function_registry.get(type_qn) in (
            _RS_OWNER_NODE_TYPES
        ):
            owners.add(type_qn)
        return frozenset(owners) or None

    def _rust_path_type_qn(self, object_path: list[str], call: _CallSite) -> str | None:
        # A qualifier written with its path (`grep_searcher::BinaryDetection`,
        # `crate::searcher::BinaryDetection`) names one type, read where the
        # call is written the way a receiver's declared path is: an inline
        # mod's `self::` counts from the mod, and a head may be a module of
        # the caller's own that re-exports the type. Handing the bare last
        # segment to the class lookup dropped the path, and that lookup
        # declines a name several types share (issue #2982).
        if len(object_path) < 2:
            return None
        path = cs.SEPARATOR_DOUBLE_COLON.join(object_path)
        type_qn = (
            self._rust_inline_path_type(path, call.module_qn, call.caller_qn)
            if call.caller_qn
            else None
        ) or self._rust_module_path_type(path, call.module_qn)
        if type_qn is None or (
            self.function_registry.get(type_qn) not in _RS_OWNER_NODE_TYPES
        ):
            return None
        return type_qn

    def _rust_trait_default(self, class_qn: str, method: str) -> tuple[str, str] | None:
        # An explicit impl or an inherent method already won on the type.
        # Multiple traits providing the same name need further qualification.
        defaults = [
            candidate
            for trait in self._rust_traits_of(class_qn)
            if self.function_registry.get(
                candidate := f"{trait}{cs.SEPARATOR_DOT}{method}"
            )
            == NodeType.METHOD
        ]
        return (cs.NodeLabel.METHOD, defaults[0]) if len(defaults) == 1 else None

    def _rust_traits_of(self, class_qn: str) -> set[str]:
        if self._rust_traits_by_type is None:
            traits: dict[str, set[str]] = {}
            for source in (
                self.interface_implementers,
                self.rehydrated_interface_implementers,
            ):
                for trait, implementers in source.items():
                    for implementer in implementers:
                        traits.setdefault(implementer, set()).add(trait)
            self._rust_traits_by_type = traits
        return self._rust_traits_by_type.get(class_qn, set())

    def _rust_implements_operator(self, method_qn: str, trait: str) -> bool:
        """Whether the method is written in an `impl` of the std operator
        trait, however the file spells the trait."""
        written = self.import_processor.rust_impl_trait_paths.get(method_qn)
        if not written:
            return False
        module = method_qn.rsplit(cs.SEPARATOR_DOT, 2)[0]
        head, sep, tail = written.partition(cs.SEPARATOR_DOUBLE_COLON)
        imports = self.import_processor.import_mapping.get(module, {})
        path = imports.get(head, head) + sep + tail
        crate, _, name = path.rpartition(cs.SEPARATOR_DOUBLE_COLON)
        return crate in cs.RS_OPS_MODULES and name == trait

    def rust_operator_method(
        self,
        type_name: str,
        trait: str,
        method: str,
        module_qn: str,
        right: Node | None,
    ) -> tuple[str, str] | None:
        # An inherent add or a project's own Add does not implement +.
        # Restrict lookup to a unique std/core trait impl for this type,
        # including an impl registered in a different file.
        if type_name in cs.RS_PRIMITIVE_TYPES:
            return None
        owner = (
            type_name
            if type_name in self.function_registry
            else self._rust_written_type(type_name, module_qn)
        )
        if not owner or self.function_registry.get(owner) not in (
            NodeType.CLASS,
            NodeType.ENUM,
            NodeType.TYPE,
        ):
            return None
        owners = frozenset({owner})
        names = frozenset({owner.rpartition(cs.SEPARATOR_DOT)[2]})
        candidates: list[str] = []
        for qn in self.function_registry.find_ending_with(method):
            if not self._rust_implements_operator(
                qn, trait
            ) or not self._rust_method_owner_matches(qn, owners, names, owner):
                continue
            if (
                right is not None
                and right.type == cs.TS_RS_REFERENCE_EXPRESSION
                and qn not in self.import_processor.rust_borrowed_trait_args
            ):
                continue
            candidates.append(qn)
        if len(candidates) > 1:
            by_reference = rs_utils.is_borrowed(right)
            borrowed = self.import_processor.rust_borrowed_trait_args
            candidates = [
                qn
                for qn in candidates
                if by_reference is not None and (qn in borrowed) == by_reference
            ]
        if len(candidates) != 1:
            return None
        found = candidates[0]
        self.last_bound_member = found
        return (NodeType.METHOD, found)

    def _rust_owned_method(
        self,
        item: str,
        call: _CallSite,
        owners: frozenset[str],
        names: frozenset[str],
        self_type: str | None = None,
    ) -> tuple[str, str] | None:
        """The method `item` of the Rust type a call names, or None.

        A candidate counts when its owner is one of `owners`, an impl block
        on a type called one of `names` written in another module (which
        registers under an unregistered owner qn of that name), or a trait
        either of those implements, for its default method. Free functions
        never count: a path through a type or a method call names neither.
        With `self_type`, such a block counts only when its written self
        path names that type, which makes its method that type's own.
        """
        candidates = [
            qn
            for qn in self._nameable_candidates(
                self.function_registry.find_ending_with(item),
                call.module_qn,
                call.call_point,
            )
            if self.function_registry[qn] == cs.NodeLabel.METHOD.value
            and self._rust_method_owner_matches(qn, owners, names, self_type)
        ]
        if not candidates:
            logger.debug(
                "No method of the type a Rust call names matches: {call_name}",
                call_name=call.call_name,
            )
            return None
        best = self._best_trie_candidate(candidates, call.module_qn)
        owner = best.rpartition(cs.SEPARATOR_DOT)[0]
        self.last_verdict = (
            cs.EdgeResolution.EXACT
            if owner in owners
            or (self_type is not None and owner not in self.function_registry)
            else NameMatch(best, len(candidates))
        )
        return self.function_registry[best], best

    def _rust_method_owner_matches(
        self,
        method_qn: str,
        owners: frozenset[str],
        names: frozenset[str],
        self_type: str | None = None,
    ) -> bool:
        owner = method_qn.rpartition(cs.SEPARATOR_DOT)[0]
        if self._rust_owner_is(owner, owners, names, method_qn, self_type):
            return True
        if self.function_registry.get(owner) != NodeType.INTERFACE:
            return False
        # The read-back pairs too: a run that re-parsed only the caller has
        # `impl FloatErrors for u64` in them alone, and `u64::error_halfscale()`
        # lost the trait method a clean index binds (issue #2403).
        implementers = self.interface_implementers.get(
            owner, set()
        ) | self.rehydrated_interface_implementers.get(owner, set())
        return any(
            self._rust_owner_is(implementer, owners, names, self_type=self_type)
            for implementer in implementers
        )

    def _rust_owner_is(
        self,
        owner: str,
        owners: frozenset[str],
        names: frozenset[str],
        method_qn: str | None = None,
        self_type: str | None = None,
    ) -> bool:
        if owner in owners:
            return True
        if (
            owner in self.function_registry
            or owner.rpartition(cs.SEPARATOR_DOT)[2] not in names
        ):
            return False
        if self_type is not None:
            return self._rust_impl_names_type(owner, method_qn, self_type)
        # With no first-party owner the names are external or primitive
        # types, and the impl block must be on that type, not on the
        # crate's own type of the same name.
        return bool(owners) or self._rust_impl_on_external_type(owner, method_qn)

    def _rust_impl_names_type(
        self, owner: str, method_qn: str | None, type_qn: str
    ) -> bool:
        """Whether the impl block registered under `owner` is on `type_qn`.

        Its self type as written, read in the block's own module the way
        rustc reads it: `impl Builder` under `use crate::model::Builder;`
        and `impl crate::model::Builder` both name the model's type, while
        the same name bound to another type there names that one. A block
        not parsed this run (an unchanged file on an incremental run) has
        no recorded path, and its bare type name stands in for one.
        """
        impl_module, _sep, name = owner.rpartition(cs.SEPARATOR_DOT)
        paths = self.import_processor.rust_impl_self_paths
        written = (
            (paths.get(method_qn) if method_qn else None) or paths.get(owner) or {name}
        )
        return any(
            self._rust_written_type(path, impl_module) == type_qn for path in written
        )

    def _rust_written_type(self, path: str, module_qn: str) -> str | None:
        # The type a path written in `module_qn` names: a first-party type's
        # qn, or the raw path of an external one. A bare name binds the
        # module's own type or its `use` or glob import, never a type found
        # by searching for the name.
        if cs.SEPARATOR_DOUBLE_COLON in path:
            if self._rust_path_is_external(path, module_qn):
                return path
            return self._rust_module_path_type(path, module_qn)
        target = self.import_processor.import_mapping.get(module_qn, {}).get(path)
        if target is not None:
            return self._rust_scoped_use_type(target, module_qn, module_qn)
        return self._rust_scope_type(f"{module_qn}{cs.SEPARATOR_DOT}{path}")

    def rust_associated_targets(
        self,
        owner: str,
        trait: str | None,
        item: str,
        bounds: dict[str, list[str]],
        module: str,
        caller: str,
        class_context: str | None,
    ) -> list[str] | None:
        """None leaves an ordinary type path to the existing resolver.
        An empty answer for a parameter or qualified path is final (#3107).
        """
        if trait is None and owner not in bounds:
            return None

        # Several bounds can also reach the very same declaration.
        targets: set[str] = set()
        spellings = [trait] if trait is not None else bounds[owner]
        for spelling in spellings:
            bound = self._rust_associated_type(
                spelling, module, caller, declared=trait is None
            )
            if not bound:
                continue
            if owner not in bounds:
                concrete = (
                    self._rust_self_types(caller, class_context)
                    if owner == cs.RS_SELF_TYPE
                    else {self._rust_self_type(owner, module, caller)}
                )
                if methods := self._rust_qualified_impl(concrete, bound, item):
                    return methods
            targets |= self._rust_trait_items(bound, item)
        return sorted(targets)

    def _rust_trait_items(self, trait_qn: str, item: str) -> set[str]:
        """The declarations of `item` in a trait and the traits it extends:
        a bound such as `Key: Value` can inherit the requested item."""
        registry = self.function_registry
        if registry.get(trait_qn) != NodeType.INTERFACE:
            return set()
        return {
            variant
            for ancestor in self._mro(trait_qn)
            if registry.get(ancestor) == NodeType.INTERFACE
            and registry.get(candidate := f"{ancestor}{cs.SEPARATOR_DOT}{item}")
            == NodeType.METHOD
            for variant in registry.variants(candidate)
        }

    def _rust_associated_type(
        self,
        path: str,
        module: str,
        caller: str | None = None,
        *,
        declared: bool = False,
    ) -> str | None:
        """What a type or trait path names in `caller`; with `declared`, in
        the caller's signature, which a `use` in its body does not reach."""
        if caller:
            in_scope = self._rust_signature_type if declared else self._rust_scoped_type
            if cs.SEPARATOR_DOUBLE_COLON in path:
                in_scope = self._rust_inline_path_type
            if (scoped := in_scope(path, module, caller)) is not None:
                return scoped
        # Even when one side is a primitive or a prelude trait, a local
        # impl on that type or of that trait can own the method.
        return self._rust_written_type(path, module) or (
            path if path in cs.RS_PRELUDE_NAMES else None
        )

    def _rust_signature_type(self, name: str, module: str, caller: str) -> str | None:
        effective = self.rust_function_modules.get(caller, module)
        for scope in self._rust_enclosing_scopes(module, caller):
            # A function in another's body sees the outer body's `use`.
            uses = self.import_processor.rust_fn_scope_imports.get(scope, {})
            if (target := uses.get(name)) is not None:
                return self._rust_scoped_use_type(target, effective, module)
        return self._rust_enclosing_scope_type(name, module, caller, effective)

    def _rust_self_type(
        self,
        path: str,
        module: str,
        caller: str | None = None,
        parameters: frozenset[str] = frozenset(),
    ) -> str | tuple[str, ...] | None:
        """The type a path names; an array or tuple as its tokens, each name
        in them as the type it names."""
        if path[:1] not in ("(", "["):
            return self._rust_associated_type(path, module, caller)
        return tuple(
            token
            if token in parameters or not token[0].isidentifier()
            else self._rust_associated_type(token, module, caller) or token
            for token in rs_utils.type_tokens(path)
        )

    def _rust_self_types(
        self, caller: str, class_context: str | None
    ) -> set[str | tuple[str, ...] | None]:
        # `impl Thing` beside a `use` of Thing registers under its own
        # module, so the type is read from the block's written path.
        written = self.import_processor.rust_impl_self_paths
        paths = written.get(caller) or written.get(class_context or "")
        if class_context is None or not paths:
            return {class_context}
        module = class_context.rpartition(cs.SEPARATOR_DOT)[0]
        return {self._rust_self_type(path, module) for path in paths}

    def _rust_qualified_impl(
        self, concrete: set[str | tuple[str, ...] | None], trait: str, item: str
    ) -> list[str]:
        # An inherent method or a second trait's override can share the
        # same owner AND method name. Match both paths on each impl, even
        # for methods in a different module, before considering a default.
        concrete = concrete - {None}
        if not concrete:
            return []
        registry = self.function_registry
        imports = self.import_processor
        targets: set[str] = set()
        for qn in registry.find_ending_with(item):
            owner = qn.rpartition(cs.SEPARATOR_DOT)[0]
            module = owner.rpartition(cs.SEPARATOR_DOT)[0]
            for variant in registry.variants(qn):
                written = imports.rust_impl_trait_paths.get(variant)
                if not written or self._rust_associated_type(written, module) != trait:
                    continue
                parameters = imports.rust_impl_parameters.get(variant, frozenset())
                if any(
                    impl == own
                    or (
                        parameters
                        and isinstance(impl, tuple)
                        and isinstance(own, tuple)
                        and rs_utils.aggregate_matches(impl, own, parameters)
                    )
                    for path in imports.rust_impl_self_paths.get(variant, ())
                    if (impl := self._rust_self_type(path, module, None, parameters))
                    for own in concrete
                ):
                    targets.add(variant)
        return sorted(targets)

    def _rust_impl_on_external_type(
        self, owner: str, method_qn: str | None = None
    ) -> bool:
        """Whether an impl block registered under `owner` is on a type the
        crate does not define.

        An impl block registers under `<its module>.<Type>`, a qn nothing
        else holds, both for a type outside the crate (`impl From<Foo> for
        u8`, `impl Describe for std::string::String`) and for the crate's own
        type written away from its definition (`impl String { fn new() }`
        beside a `use crate::shadow::String`). The self type as written
        decides, read the way rustc reads it in the impl's own module: its
        first segment's binding there, the prelude for a bare `String`
        nothing rebinds, `crate::`/`self::`/`super::` for the crate's own
        (#2595 review). A crate type that merely shares the name decides
        nothing.
        """
        impl_module = owner.rpartition(cs.SEPARATOR_DOT)[0]
        paths = self.import_processor.rust_impl_self_paths
        # The method's own block when known: two blocks of one module share
        # `owner` while naming different types.
        written = (paths.get(method_qn) if method_qn else None) or paths.get(owner)
        if not written:
            # Not parsed this run (an unchanged file on an incremental run):
            # no path to read, so a crate type of the name is taken to mean
            # its own, as rustc allows a foreign type only a trait impl.
            return self._rust_unwritten_impl_is_external(owner)
        return any(
            self._rust_head_is_external(
                path.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0], impl_module, None
            )
            for path in written
        )

    def _rust_unwritten_impl_is_external(self, owner: str) -> bool:
        impl_module, _sep, name = owner.rpartition(cs.SEPARATOR_DOT)
        if self._rust_head_binding(name, impl_module, None) is not None:
            return self._rust_head_is_external(name, impl_module, None)
        return not any(
            qn.rpartition(cs.SEPARATOR_DOT)[2] == name
            and self.function_registry.get(qn) in cs.RS_TYPE_SCOPE_LABELS
            and self._module_language(qn) == cs.SupportedLanguage.RUST
            for qn in self.function_registry.find_ending_with(name)
        )

    def _rust_head_is_external(
        self, head: str, module_qn: str, caller_qn: str | None
    ) -> bool:
        """Whether a Rust path's first segment binds an item outside the project.

        A binding in scope decides by where it points: a first-party item or
        a `use` of a local module says no, a `use` from a std crate or a
        manifest-proven external dependency says yes. Unbound, a prelude or
        primitive name is the language's own, and any other head names a
        crate, external on the same evidence.
        """
        binding = self._rust_head_binding(head, module_qn, caller_qn)
        path = head if binding is None else binding
        if self._rust_local_qn(path, module_qn) is not None:
            return False
        if binding is None and head in cs.RS_PRELUDE_NAMES:
            return True
        crate = path.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
        # A pathless entry renamed onto a workspace member (`base-alias =
        # { version = "1", package = "my-base" }`) fetches the crate the repo
        # holds, so its head is first-party though no lib bears the name.
        return crate in cs.RS_STDLIB_CRATES or (
            not self.import_processor.rust_head_is_repo_crate(crate)
            and not self.import_processor.rust_head_is_member_dep(crate, module_qn)
            and self.import_processor.rust_head_is_external_dep(crate, module_qn)
        )

    def _rust_head_binding(
        self, head: str, module_qn: str, caller_qn: str | None
    ) -> str | None:
        """What binds a Rust path head at a call site, innermost scope first.

        A `use` target (raw `::` path when external), or the qn of the
        first-party type a scope defines or glob-imports; None when nothing
        in scope binds the name. A path head is a type, trait or module,
        never a function, so a same-named function or method (`fmt` inside
        `impl Debug`) is no binding; a module holds no registry entry and
        is left to the caller's module check.
        """
        if self_module := self._rust_self_module_head(head, module_qn, caller_qn):
            return self_module[0]
        if caller_qn and (
            target := self.import_processor.rust_fn_scope_imports.get(
                caller_qn, {}
            ).get(head)
        ):
            return target
        import_mapping = self.import_processor.import_mapping
        for scope in (*self._rust_enclosing_scopes(module_qn, caller_qn), module_qn):
            local = f"{scope}{cs.SEPARATOR_DOT}{head}"
            if self.function_registry.get(local) in cs.RS_TYPE_SCOPE_LABELS:
                return local
            scope_map = import_mapping.get(scope, {})
            if (target := scope_map.get(head)) is not None:
                return target
            if glob_hit := self._rust_glob_type(scope_map, scope, head):
                return glob_hit
        return None

    def _rust_glob_type(
        self, scope_map: dict[str, str], scope: str, name: str
    ) -> str | None:
        for key, value in scope_map.items():
            if not key.startswith(cs.RS_WILDCARD_PREFIX):
                continue
            base = self._rust_local_qn(value, scope)
            if base is None:
                continue
            hit = self._follow_rust_scope_target(f"{base}{cs.SEPARATOR_DOT}{name}")
            if hit is not None and hit[0] in cs.RS_TYPE_SCOPE_LABELS:
                return hit[1]
        return None

    def _resolve_dart_external_base_arg_member(
        self,
        call_name: str,
        class_context: str | None,
        local_var_types: dict[str, str] | None,
    ) -> tuple[str, str] | None:
        # `recv.member(...)` on a receiver undeclared in first-party scope,
        # inside a class extending an EXTERNAL generic base: the only
        # first-party types the base can hand back are its type arguments
        # (`State<GridBtn>.widget` is a GridBtn), so bind when exactly one
        # argument's class defines the member (issue #875). A first-party
        # base, a declared receiver, or a member named like the receiver on
        # the class or ANY registered ancestor (a first-party mixin's getter
        # is inherited, not handed back by the external base) all fall
        # through to the unique-member gate instead.
        if not class_context:
            return None
        type_args = self.type_inference.dart_extends_type_args.get(class_context)
        if not type_args:
            return None
        receiver, sep, member = call_name.partition(cs.SEPARATOR_DOT)
        if not sep or cs.SEPARATOR_DOT in member:
            return None
        if local_var_types and receiver in local_var_types:
            return None
        if self._dart_registered_member_named(class_context, receiver):
            return None
        bases = self.class_inheritance.get(class_context)
        # resolve_deferred_inherits rewrote bases in place, so a registered
        # bases[0] means a first-party extends base owns its members.
        if not bases or self.function_registry.get(bases[0]) is not None:
            return None
        matches = [
            qn
            for arg_qn in dict.fromkeys(type_args)
            if (qn := f"{arg_qn}{cs.SEPARATOR_DOT}{member}") in self.function_registry
        ]
        if len(matches) == 1:
            return self.function_registry[matches[0]], matches[0]
        return None

    def _dart_registered_member_named(self, class_qn: str, name: str) -> bool:
        # True when the class or any registered first-party ancestor
        # (extends base or `with` mixin, both in class_inheritance) defines
        # a member with this name. Dart `implements` contributes interface
        # only, never implementation, so it cannot supply a receiver.
        seen: set[str] = set()
        stack = [class_qn]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            if f"{current}{cs.SEPARATOR_DOT}{name}" in self.function_registry:
                return True
            stack.extend(self.class_inheritance.get(current, ()))
        return False

    def ts_type_alias(self, module_qn: str, name: str) -> Node | None:
        """The module's top-level `type <name> = ...` declaration, if any."""
        file_path = self.type_inference.module_qn_to_file_path.get(module_qn)
        entry = self.type_inference.ast_cache.load(file_path) if file_path else None
        if not entry:
            return None
        root, _language = entry
        for child in root.named_children:
            declaration = (
                child.child_by_field_name(cs.TS_DECLARATION)
                if child.type == cs.TS_EXPORT_STATEMENT
                else child
            )
            if (
                declaration is not None
                and declaration.type == cs.TS_TYPE_ALIAS_DECLARATION
                and safe_decode_text(declaration.child_by_field_name(cs.FIELD_NAME))
                == name
            ):
                return declaration
        return None

    def _resolve_js_member_call_unique(
        self, call_name: str, module_qn: str, in_view: str | None = None
    ) -> tuple[str, str] | None:
        """`in_view`: a class the call site's receiver is declared as, in view
        for that call as an imported one is (issue #3276)."""
        method_name = call_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        candidates = self._js_member_candidates(method_name, in_view)
        # Only candidates VISIBLE to the calling module count: parent module
        # imported here or defined here (express's tryRender imports ./view, so
        # View.render qualifies; an unrelated example's GithubView.render does
        # not). Required even for a SINGLETON: an untyped `client.render()` in
        # a file with no relation to the sole View.render must drop, not grow a
        # false cross-module edge that hides real dead code. A JS require maps
        # the MODULE (`require('./view')` -> express.lib.view), so a visible
        # candidate's parent may equal an import or sit anywhere under one.
        import_map = self.import_processor.import_mapping.get(module_qn) or {}
        imported = set(import_map.values())
        # A default import names `<module>.default`; the class the module
        # default-exports is what it makes visible (issue #3179).
        imported |= {
            self.import_processor.follow_js_default_import(
                value,
                self.type_inference.module_qn_to_file_path,
                self.function_registry,
                member=self.import_processor.is_js_member_import(module_qn, local),
            )
            for local, value in import_map.items()
        }
        if in_view is not None:
            imported.add(in_view)
        visible = [
            qn
            for qn in candidates
            if qn.startswith(f"{module_qn}{cs.SEPARATOR_DOT}")
            or any(
                qn.rpartition(cs.SEPARATOR_DOT)[0] == imp
                or qn.rpartition(cs.SEPARATOR_DOT)[0].startswith(
                    f"{imp}{cs.SEPARATOR_DOT}"
                )
                for imp in imported
            )
        ]
        # A declaration that never runs (an interface or abstract member, issue
        # #2524) must not make its sole implementation ambiguous: the two share
        # the name by design. It is chosen only when nothing implements it.
        visible = [
            qn for qn in visible if not self._is_bodiless_declaration(qn)
        ] or visible
        if len(visible) == 1:
            return self.function_registry[visible[0]], visible[0]
        return None

    def _js_member_candidates(self, method_name: str, in_view: str | None) -> list[str]:
        candidates: list[str] = []
        for qn in self.function_registry.find_ending_with(method_name):
            parent_qn, sep, leaf = qn.rpartition(cs.SEPARATOR_DOT)
            if not sep or leaf != method_name:
                continue
            # Member-like: the parent is itself a registered node (a class, a
            # prototype constructor Function, an object scope); a free
            # function's parent is a module, which is never in the registry.
            if parent_qn not in self.function_registry:
                continue
            # Only a receiver declared with this type (or a subtype) can
            # use a signature. An unrelated object may have the same key.
            if self._ts_type_signature(qn) and (
                in_view is None or parent_qn not in self._mro(in_view)
            ):
                continue
            candidates.append(qn)
        return candidates

    def _ts_type_signature(self, qn: str) -> bool:
        return (
            self.function_registry.get(qn) == NodeType.METHOD
            and self.function_registry.get(self._parent_qn(qn))
            in (NodeType.INTERFACE, NodeType.TYPE)
            and self._module_language(qn) in cs.JS_TS_LANGUAGES
        )

    def _is_bodiless_declaration(self, qn: str) -> bool:
        # The owner label survives a caller-only sync. Members of an
        # interface or named object type have no implementation body.
        if self.function_registry.is_abstract(qn):
            return True
        owner_qn = qn.rpartition(cs.SEPARATOR_DOT)[0]
        return self.function_registry.get(owner_qn) in (
            NodeType.INTERFACE,
            NodeType.TYPE,
        )

    def _is_external_path_import(self, call_name: str, module_qn: str) -> bool:
        # True when the dotted call's object segment is imported from a target
        # that is still a slash-separated module path; for Go, every local
        # path was rewritten to a project qn at import time, so a surviving
        # slash means external. JS/TS non-standard-scheme imports
        # (ext:deno_node/y) alias first-party code and keep their trie
        # fallback, mirroring _is_external_import.
        if cs.SEPARATOR_DOT not in call_name:
            return False
        object_name = call_name.split(cs.SEPARATOR_DOT, 1)[0]
        import_map = self.import_processor.import_mapping.get(module_qn)
        if not import_map:
            return False
        target = import_map.get(object_name)
        if not target or cs.SEPARATOR_SLASH not in target:
            return False
        bare_imports = self.import_processor.js_ts_bare_imports.get(module_qn)
        return not (bare_imports and object_name in bare_imports)

    def _is_external_import(
        self,
        call_name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
    ) -> bool:
        # True when call_name is imported in module_qn from a module outside the
        # project. First-party imports are written either project-prefixed
        # (`from proj.w import X`) or bare (`from utils.helpers import X`, where
        # the registered node is `proj.utils.helpers.X`); both are first-party
        # and left to the trie fallback. Only a target neither rooted at the
        # project nor registered under the project prefix is external, so this
        # suppresses cross-project fuzzy rebinds without dropping real
        # first-party calls.
        import_map = self.import_processor.import_mapping.get(module_qn)
        if not import_map:
            return False
        target = import_map.get(call_name)
        if not target:
            return False
        # Import-map values are declared namespace paths for PHP.
        # A missing file-based registry key says nothing about whether the
        # import is external. The PHP handler resolves the declared name.
        php_imports = self.import_processor.php_function_imports.get(module_qn)
        if php_imports and call_name in php_imports:
            return False
        # PHP keeps functions apart from classes and constants, so a bare call
        # never names what a class `use` or a `use const` brings in, grouped
        # (`use Vendor\{const helper}`) or not: `helper()` still looks its
        # namespace up, as with no import of the name (Greptile on PR #3652).
        if language == cs.SupportedLanguage.PHP:
            return False
        # A JS/TS import with a non-standard scheme (deno `ext:deno_node/x`) does
        # not resolve to a file-path module qn, so its target is unregistered and
        # looks external even though it aliases first-party code. Defer to the
        # simple-name trie (like a relative import that misses) instead of
        # suppressing. Ordinary package specifiers (bare, scoped, node:/npm:) are
        # NOT recorded here, so genuine external calls stay suppressed.
        bare_imports = self.import_processor.js_ts_bare_imports.get(module_qn)
        if bare_imports and call_name in bare_imports:
            return False
        # Only dotted absolute-path imports (Python/Java `pkg.mod.Name`) are
        # judged here. Rust/C++ record relative or `::`-separated targets
        # (`super::b::helper`) that never carry the project prefix and rely on
        # the trie fallback to resolve, so they must not be mistaken external.
        # A JS/TS target is judged dot-free too: every relative specifier was
        # rewritten to a project qn at import time, so a bare package name
        # left as written (`require('http-errors')`) is external (#2402).
        if cs.SEPARATOR_DOUBLE_COLON in target or (
            cs.SEPARATOR_DOT not in target and language not in cs.JS_TS_LANGUAGES
        ):
            return False
        project_root = module_qn.split(cs.SEPARATOR_DOT, 1)[0]
        if target.split(cs.SEPARATOR_DOT, 1)[0] == project_root:
            return False
        return f"{project_root}{cs.SEPARATOR_DOT}{target}" not in self.function_registry

    def js_member_head_is_external(self, member_name: str, module_qn: str) -> bool:
        """Whether a dotted JS/TS name's head is imported from a package.

        `<Prim.Item>` under `import * as Prim from "@radix-ui/react-accordion"`
        (or a default, named or `require` binding of a package) names a member
        of that package, which the project never indexes, so its last segment
        is no licence to bind a same-named first-party symbol (issue #2535).
        Only the import processor can tell a package from project code: a
        bare `react` resolves to the qn `react`, which a project named
        `react` or a repo-root `react.tsx` also spells, so the head's target
        qn is never compared with project paths. Relative, tsconfig-alias,
        workspace and aliased-scheme (deno `ext:`) imports are first-party
        and keep today's resolution.
        """
        head, sep, _member = member_name.partition(cs.SEPARATOR_DOT)
        if not sep:
            return False
        package_imports = self.import_processor.js_ts_package_imports.get(module_qn)
        return bool(package_imports) and head in package_imports

    def _two_part_receiver_type(
        self, call_name: str, local_var_types: dict[str, str] | None
    ) -> str | None:
        """The inferred local type of `obj` in a two-part `obj.method` call, or None."""
        if not local_var_types or cs.SEPARATOR_DOT not in call_name:
            return None
        parts = call_name.split(cs.SEPARATOR_DOT)
        if len(parts) != 2:
            return None
        return local_var_types.get(parts[0])

    def _registered_class_qn(self, class_qn: str, module_qn: str) -> str | None:
        """The registry's spelling of a first-party class qn, or None if unindexed.

        A first-party qn may be written without the project prefix (a bare
        `from models.user import User` gives `models.user.User` while the
        registry stores `proj.models.user.User`), so both spellings are tried.
        """
        if class_qn in self.function_registry:
            return class_qn
        project_root = module_qn.split(cs.SEPARATOR_DOT, 1)[0]
        prefixed = f"{project_root}{cs.SEPARATOR_DOT}{class_qn}"
        if prefixed in self.function_registry:
            return prefixed
        return None

    def _typed_receiver_lacks_method(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        language: cs.SupportedLanguage | None,
    ) -> bool:
        # True for a Python `obj.method` where `obj` has a known type that IS
        # an indexed first-party class, and neither that class, a base it
        # inherits from, nor any same-named class in this module defines
        # `method`. The precise local-type path already failed for exactly
        # that reason, so the call cannot be this class's method; binding it
        # by bare name to some other `method` is a false edge. An untyped
        # receiver, an external type (`_receiver_type_is_external`) or a type
        # that resolves to no indexed class stays out: unknown, not absent.
        #
        # Python only. Elsewhere a type's method set is not readable from its
        # class qn: Go selects promoted methods by embedding depth,
        # and Rust registers `impl` methods under the
        # impl's module and trait defaults under the trait. There the fallback
        # stays as it was (found by the local review and CI on this change).
        if language != cs.SupportedLanguage.PYTHON:
            return False
        var_type = self._two_part_receiver_type(call_name, local_var_types)
        if var_type is None:
            return False
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        class_qn = self._resolve_class_qn_from_type(var_type, import_map, module_qn)
        if not class_qn:
            return False
        registered = self._registered_class_qn(class_qn, module_qn)
        if registered is None:
            return False
        if self.function_registry[registered] != cs.NodeLabel.CLASS.value:
            return False
        method_name = call_name.split(cs.SEPARATOR_DOT)[1]
        # Own or inherited under the registered spelling. The precise
        # local-type path has normally already answered both, so this
        # re-check matters where that path used an unprefixed class qn.
        if self._try_resolve_method(registered, method_name) is not None:
            return False
        # A bare type name that several classes in THIS module carry (two
        # functions each defining a local `Analyzer`) resolved to one of them
        # above, possibly the wrong one; if any same-named class defined in
        # this module has the method, the call is left to the fallback. A
        # same-named class in another module, a CHILD module of a package
        # included, is unrelated and does not rescue the call. The annotation
        # is reduced first: `Product | None` names `Product`.
        simple_type = self._strip_optional(var_type).rsplit(cs.SEPARATOR_DOT, 1)[-1]
        return not any(
            self._is_class_method_defined_in(qn, module_qn)
            for qn in self.function_registry.find_ending_with(
                f"{simple_type}{cs.SEPARATOR_DOT}{method_name}"
            )
        )

    def _is_class_method_defined_in(self, qn: str, module_qn: str) -> bool:
        """Whether `qn` is a method of a CLASS that `module_qn` itself defines.

        The owner must be a registered class (a nested function named like
        the type, `factory.Product.go`, does not count), and it must live in
        `module_qn` at any scope depth: every scope between the module and the
        class (`second` in `proj.app.second.Analyzer`) must be a definition
        this module registered. An unregistered scope is a module boundary,
        `proj.app.util` under the `proj.app` package, or unknown; either way
        not this module. Modules are not registry entries, and the module map
        holds only re-parsed files during an incremental run, so the registry
        (rehydrated for every file) is what decides, with the map as a second
        check where it does know the scope.
        """
        owner, _sep, _method = qn.rpartition(cs.SEPARATOR_DOT)
        if self.function_registry.get(owner) != cs.NodeLabel.CLASS.value:
            return False
        prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
        if not owner.startswith(prefix):
            return False
        modules = self.type_inference.module_qn_to_file_path
        scope = module_qn
        for segment in owner[len(prefix) :].split(cs.SEPARATOR_DOT)[:-1]:
            scope = f"{scope}{cs.SEPARATOR_DOT}{segment}"
            if scope in modules or scope not in self.function_registry:
                return False
        return True

    def _receiver_type_is_external(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> bool:
        # True only for a two-part dotted member call `obj.method` whose `obj` has an
        # inferred local type that is known to be external. The receiver type is
        # external when it resolves to nothing, or to a qn neither registered nor
        # rooted at the project (a `std::string` -> `std.string`). Then the method
        # lives on the external type, so the simple-name trie fallback must not
        # rebind it to a same-named first-party method. An untyped receiver (obj
        # absent from the map) or a project-rooted type is left alone: its method may
        # still be resolved by the fallback (e.g. a cross-file imported-class call the
        # precise path missed), so only a provably external type is suppressed.
        var_type = self._two_part_receiver_type(call_name, local_var_types)
        if var_type is None:
            return False
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        class_qn = self._resolve_class_qn_from_type(var_type, import_map, module_qn)
        if not class_qn:
            return True
        # A project-rooted qn is always treated as first-party; otherwise the
        # registry decides, under either spelling (see `_registered_class_qn`).
        project_root = module_qn.split(cs.SEPARATOR_DOT, 1)[0]
        if class_qn.split(cs.SEPARATOR_DOT, 1)[0] == project_root:
            return False
        return self._registered_class_qn(class_qn, module_qn) is None

    def _is_python_call(self, call: _CallSite) -> bool:
        # The pre-passes (constructor fields, decorators, property reads) omit
        # the language, and their answers share the module-keyed cache with
        # the call scan's, so a gate on `call.language` alone would let a
        # pre-pass cache the very guess the scan is meant to refuse.
        language = call.language or self._module_language(call.module_qn)
        return language == cs.SupportedLanguage.PYTHON

    def _python_receiver_is_not_first_party(self, call: _CallSite) -> bool:
        # An external module's (`subprocess.run`) or a builtin value's
        # (`"-".join(...)`, `self.cache.get(k)` on `self.cache = {}`): the
        # probes after it match the name alone, and bound it to any
        # first-party definition that shares it (issue #2859).
        if self._receiver_is_external_python_module(call):
            return True
        return self._receiver_is_python_builtin_value(call)

    def _receiver_is_python_builtin_value(self, call: _CallSite) -> bool:
        # A literal receiver (`"-"`, `{}`, `[x for x in y]`), or one whose
        # type is a builtin's: a local or attribute assigned a literal, or
        # annotated as one. `rpartition`, so `self.cache` is the receiver of
        # `self.cache.get` and `"a.b"` of `"a.b".join`.
        if call.constructing or not self._is_python_call(call):
            return False
        receiver, sep, _method = call.call_name.rpartition(cs.SEPARATOR_DOT)
        if not sep or not receiver:
            return False
        typed = (call.local_var_types or {}).get(receiver)
        if typed is not None:
            # A builtin's name the module binds itself (`from lib import Bag
            # as dict`) is that binding, not the builtin (Greptile, PR #2912).
            if typed.startswith(cs.PY_LIST_TYPE_PREFIX):
                # The element marker enables iteration. The container's own
                # append / pop / clear methods are still external.
                return True
            typed = typed.partition(cs.PY_ANNOTATION_ARGS_OPEN)[0]
            return typed in cs.PY_BUILTIN_VALUE_TYPES and not self._module_binds(
                call.module_qn, typed
            )
        return python_literal_text_type(receiver) is not None

    def _module_binds(self, module_qn: str, name: str) -> bool:
        return module_binds_name(
            module_qn, name, self.import_processor, self.function_registry
        )

    def _receiver_is_external_python_module(self, call: _CallSite) -> bool:
        # True for a Python `mod.attr(...)` whose `mod` is bound by an import
        # of a module outside the project (`import subprocess`, `from
        # concurrent import futures`). The attribute lives in that module, so
        # the call has no first-party target, yet the name-only probes bound
        # `subprocess.run` to whichever first-party `run` sat closest:
        # `GraphUpdater.run` on this repository (issue #2360).
        call_name, module_qn = call.call_name, call.module_qn
        head, sep, _ = call_name.partition(cs.SEPARATOR_DOT)
        if not sep or not self._is_python_call(call):
            return False
        # A local of that name shadows the module; the typed paths own it.
        if call.local_var_types and head in call.local_var_types:
            return False
        import_map = self.import_processor.import_mapping.get(module_qn)
        target = import_map.get(head) if import_map else None
        if not target:
            return False
        # Every binding must be external: `try: import tomllib` / `except
        # ImportError: import tomli as tomllib` is, while a branch that binds
        # the name to first-party code leaves the fallbacks to find it.
        rebinds = self.import_processor.python_import_rebinds.get(module_qn, {})
        if not all(
            self._import_target_is_external(bound, call_name, module_qn)
            for bound in {target, *rebinds.get(head, ())}
        ):
            return False
        logger.debug(
            "Call on external module receiver, no first-party target: {call_name} (module {target})",
            call_name=call_name,
            target=target,
        )
        return True

    def _python_imported_functions(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> set[str]:
        # The import pass can leave a script's sibling import bare or keep
        # only the last arm of an ImportError fallback. Require a real module
        # binding before admitting any free function to the heuristic lookup.
        head, _, member = call_name.partition(cs.SEPARATOR_DOT)
        if not member.isidentifier() or head in (local_var_types or {}):
            return set()
        imports = self.import_processor.import_mapping.get(module_qn, {})
        if not (target := imports.get(head)):
            return set()
        rebinds = self.import_processor.python_import_rebinds.get(module_qn, {})
        return {
            qn
            for bound in {target, *rebinds.get(head, ())}
            if (owner := self._python_imported_module(bound, module_qn))
            and (qn := self._follow_python_reexports(f"{owner}.{member}"))
            and self.function_registry.get(qn) == cs.NodeLabel.FUNCTION
        }

    def _python_imported_module(self, bound: str, module_qn: str) -> str | None:
        # The project's module an import target names: spelled in full, or
        # bare, beside the importing module or under the project's root.
        root = module_qn.partition(cs.SEPARATOR_DOT)[0]
        package = self._parent_qn(module_qn)
        modules = self.type_inference.module_qn_to_file_path
        return next(
            (
                owner
                for owner in (bound, f"{package}.{bound}", f"{root}.{bound}")
                if owner in modules
            ),
            None,
        )

    def _import_target_is_external(
        self, target: str, call_name: str, module_qn: str
    ) -> bool:
        # The import processor writes a first-party target project-prefixed,
        # but records bare the modules it cannot place: a script's `import
        # helper` of the sibling `helper.py`, or `import helpers` in a
        # repository whose root is a package. Such a target is first-party
        # when the registry holds it under the project, or when a
        # first-party definition spells out the called member in full.
        project_root = module_qn.split(cs.SEPARATOR_DOT, 1)[0]
        if target.split(cs.SEPARATOR_DOT, 1)[0] == project_root:
            return False
        if self._registered_class_qn(target, module_qn) is not None:
            return False
        if self._import_target_is_a_namespace(
            f"{project_root}{cs.SEPARATOR_DOT}{target}"
        ):
            return False
        member = call_name.partition(cs.SEPARATOR_DOT)[2]
        module_name = target.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        spelled = f"{cs.SEPARATOR_DOT}{module_name}{cs.SEPARATOR_DOT}{member}"
        return not any(
            qn.endswith(spelled)
            for qn in self.function_registry.find_ending_with(
                _trie_search_name(call_name)
            )
        )

    def _untyped_receiver_guess_is_ambiguous(self, call: _CallSite) -> bool:
        # True for a Python member call on a receiver holding a value nothing
        # typed (a parameter, a dict lookup's result, an unannotated field)
        # when several first-party definitions share the member's name. The
        # simple-name fallback picks among them by import distance alone,
        # which is how `frontend.run()` and `agent.run()` bound
        # `GraphUpdater.run` (issue #2360). A unique name still binds as a
        # heuristic edge, the rule callable fields of unknown receiver type
        # follow. A namespace receiver (an import, a class, a module-level
        # alias) is not a value, and a typed receiver (a bare `self.m()`, an
        # annotated field) is the typed paths' to answer or refuse, so all of
        # them keep the fallback exactly as before.
        call_name = call.call_name
        if call.constructing or cs.SEPARATOR_DOT not in call_name:
            return False
        parts = call_name.split(cs.SEPARATOR_DOT)
        head = parts[0]
        if not head.isidentifier() or not self._is_python_call(call):
            return False
        on_self = head in _PY_SELF_RECEIVERS
        if on_self and len(parts) == 2:
            return False
        if self._receiver_is_bound(call, parts, on_self):
            return False
        if len(self._trie_candidates(call_name, call.module_qn, call.call_point)) < 2:
            return False
        # Last, being the one probe that reads the module's AST.
        return on_self or self._receiver_base_qn(head, call.module_qn) is None

    def _receiver_is_bound(
        self, call: _CallSite, parts: list[str], on_self: bool
    ) -> bool:
        # A typed local or an import names the receiver, so the typed and
        # import paths answer the call and the fallback guard stays out.
        local_types = call.local_var_types or {}
        if cs.SEPARATOR_DOT.join(parts[:-1]) in local_types:
            return True
        if on_self:
            return False
        head = parts[0]
        if head in local_types:
            return True
        import_map = self.import_processor.import_mapping.get(call.module_qn)
        return bool(import_map) and head in import_map

    def _try_resolve_iife(
        self, call_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        if not call_name:
            return None
        if not (
            call_name.startswith(cs.IIFE_FUNC_PREFIX)
            or call_name.startswith(cs.IIFE_ARROW_PREFIX)
            or call_name.startswith(cs.PREFIX_IIFE_DIRECT)
        ):
            return None
        iife_qn = f"{module_qn}.{call_name}"
        if iife_qn in self.function_registry:
            return self.function_registry[iife_qn], iife_qn
        return None

    def _is_super_call(self, call_name: str) -> bool:
        return (
            call_name == cs.KEYWORD_SUPER
            or call_name.startswith(f"{cs.KEYWORD_SUPER}.")
            or call_name.startswith(f"{cs.KEYWORD_SUPER}()")
        )

    def _followed_js_reexport(
        self,
        call_name: str,
        import_map: dict[str, str],
        language: cs.SupportedLanguage | None,
        module_qn: str,
    ) -> str | None:
        # `import { plus } from "./lib"` maps `plus` to `lib.plus`, where a
        # barrel registers nothing: its `export { add as plus } from` names
        # the definition, possibly through further barrels. Without this the
        # call fell to the name-only fallback, which found no `plus` at all,
        # or only guessed the right `add` (issue #2464). None when the name
        # leads nowhere else.
        if language not in cs.JS_TS_LANGUAGES or call_name not in import_map:
            return None
        # `const fn = require("./lib")` maps `fn` to the module `pkg.lib`,
        # which spells the same as `pkg/index.js`'s export `lib`: walked, the
        # whole-module import reached that unrelated export (bot review on
        # PR #2994).
        if self.import_processor.binds_js_whole_module(module_qn, call_name):
            return None
        imported_qn = import_map[call_name]
        followed = self.import_processor.follow_js_reexports(
            imported_qn,
            self.type_inference.module_qn_to_file_path,
            self.function_registry,
            member=self.import_processor.is_js_member_import(module_qn, call_name),
        )
        return None if followed == imported_qn else followed

    def _followed_js_namespace_member(
        self,
        call_name: str,
        import_map: dict[str, str],
        language: cs.SupportedLanguage | None,
        local_var_types: dict[str, str] | None,
        module_qn: str,
    ) -> str | None:
        # `math.add()` with `math` imported from a barrel that re-exports it
        # as a namespace (`export * as math from "./math"`): the member is
        # followed from the namespace's module (issue #3249), through each
        # nested namespace of `math.util.add()` too. None when the name leads
        # nowhere else.
        if language not in cs.JS_TS_LANGUAGES or call_name in import_map:
            return None
        head, dot, member = call_name.partition(cs.SEPARATOR_DOT)
        if not dot or head not in import_map:
            return None
        # A local of the same name (`const math = new Local()`) shadows the
        # import, and the typed-receiver path answers for it.
        if local_var_types and head in local_var_types:
            return None
        imported_qn = f"{import_map[head]}{cs.SEPARATOR_DOT}{member}"
        is_member = self.import_processor.is_js_member_import(
            module_qn, head
        ) or self.import_processor.binds_js_whole_module(module_qn, head)
        followed = self.import_processor.follow_js_reexports(
            imported_qn,
            self.type_inference.module_qn_to_file_path,
            self.function_registry,
            member=is_member,
        )
        return None if followed == imported_qn else followed

    def _js_reexport_led_nowhere(
        self, call_name: str, module_qn: str, language: cs.SupportedLanguage | None
    ) -> bool:
        # Asked once every precise lookup has failed, so a followed name is
        # one whose end resolved to nothing. An end behind a non-standard
        # scheme (`ext:`) is first-party code the walk cannot read, and keeps
        # the name-only fallback, as a direct import of it does.
        import_map = self.import_processor.import_mapping.get(module_qn)
        if not import_map:
            return False
        followed = self._followed_js_reexport(
            call_name, import_map, language, module_qn
        )
        return followed is not None and not (
            self.import_processor.names_js_aliased_scheme(followed)
        )

    def _try_resolve_via_imports(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        language: cs.SupportedLanguage | None = None,
        caller_qn: str | None = None,
        call_point: int | None = None,
    ) -> tuple[str, str] | None:
        if language == cs.SupportedLanguage.JULIA and caller_qn:
            # A `using` inside a Julia `module` block binds only that block,
            # so a nested module's imports shadow the file-level ones: walk
            # the caller's module scopes innermost first.
            for scope in self._julia_caller_scopes(caller_qn, module_qn):
                import_map = self.import_processor.import_mapping.get(scope)
                if not import_map:
                    continue
                if result := self._try_resolve_direct_import(
                    call_name, import_map, language, scope
                ):
                    return result
        import_map = self.import_processor.import_mapping.get(module_qn)
        if import_map is None:
            # A module with no `use`/import statements can still resolve a member
            # call `obj.method()` through an inferred local/self type (a
            # self-contained Rust lib.rs is the common case). Only the
            # import-dependent lookups below (direct, qualified-by-import,
            # wildcard) are no-ops here, so proceed with an empty map when there
            # is type info to drive resolution; otherwise nothing would match.
            if not local_var_types:
                return None
            import_map = {}

        # The export walk goes first: a module may publish a name for another
        # of its bindings (`export { beta as renamed }`, `module.exports = {
        # renamed: beta }`) beside a local of that name, and the import gets
        # the published one (bot review on PR #2994). The chain's end
        # resolves as a direct import of it would, so a CommonJS whole-module
        # export there is still reached; when it resolves to nothing (an
        # external package), the module's own `renamed` is still not what
        # the import names, so the direct import of it is skipped.
        if followed := self._followed_js_reexport(
            call_name, import_map, language, module_qn
        ):
            if result := self._try_resolve_direct_import(
                call_name, {call_name: followed}, language, module_qn
            ):
                return result
        elif result := self._try_resolve_direct_import(
            call_name, import_map, language, module_qn, caller_qn, call_point
        ):
            return result

        if (
            followed := self._followed_js_namespace_member(
                call_name, import_map, language, local_var_types, module_qn
            )
        ) and (
            result := self._try_resolve_direct_import(
                call_name, {call_name: followed}, language, module_qn
            )
        ):
            return result

        if result := self._try_resolve_qualified_call(
            call_name, import_map, module_qn, local_var_types, language, call_point
        ):
            return result

        return self._try_resolve_wildcard_imports(
            call_name, import_map, language, module_qn, caller_qn, call_point
        )

    def _php_target_for_namespace_import(
        self, imported_path: str, kind: NodeType | None = None
    ) -> str | None:
        """Map a PHP `use function A\\B\\c` target onto the qn that registers it.

        CGR qualifies PHP by file path, so the import target `App.Text.format`
        never equals the registered `project.text.format`. Previously that miss
        dropped through to the simple-name trie, which binds to whichever
        same-named function it reaches first -- so `use function App\\Text\\format`
        could resolve to `App\\Money\\format` (issue #1185). A wrong edge, not a
        missing one.

        Splits the target into the namespace it names and the symbol within it,
        then finds the module that DECLARED that namespace and looks the symbol
        up there. PSR-4 maps a namespace prefix to a directory root, so the two
        cannot be derived from one another -- the declaration is the only link.

        Returns None rather than guessing whenever the answer is not unique:
        no module declares the namespace, or several do (PHP permits one
        namespace across many files, and two files may both define `format`).
        The trie fallback then applies exactly as before, so this can only
        replace an arbitrary binding with a determined one, never introduce a
        new arbitrary one.

        Matching is ASCII CASE-INSENSITIVE, because namespaces and function
        names are in PHP: `use function app\\text\\FORMAT` binds to
        `App\\Text\\format`, verified by executing it under PHP 8.5. Comparing
        with exact casing sent such imports to the trie, which is the same
        wrong-edge path this function exists to avoid.

        ASCII-only rather than `str.casefold()`: PHP folds A-Z only, so
        folding non-ASCII identifiers would match names the language treats as
        distinct -- trading a missed binding for a wrong one. The registered
        qualified name is returned unchanged; folding is for COMPARISON, never
        for the value handed back, which must stay the graph's real key.
        """
        # A fully-qualified import (`use function \App\Text\format`) is
        # idiomatic PHP and runs identically to the unqualified spelling,
        # verified under PHP 8.5. The leading backslash becomes a leading
        # separator when the path is dotted, which would never match a
        # declared `App.Text`. Stripping it is a spelling normalisation, not a
        # semantic change -- in PHP a `use` path is ALWAYS resolved from the
        # global namespace whether or not the backslash is written.
        imported_path = imported_path.lstrip(cs.SEPARATOR_DOT)
        namespace, separator, symbol = imported_path.rpartition(cs.SEPARATOR_DOT)
        if not separator or not namespace or not symbol:
            return None
        matches = [
            (module_qn, f"{module_qn}{cs.SEPARATOR_DOT}{symbol}")
            for module_qn in self._php_modules_declaring(namespace)
        ]
        found: list[str] = []
        for module_qn, exact_qn in matches:
            # `kind` keeps PHP's separate symbol tables apart: a class and a
            # function may share a name in one namespace (issue #2466).
            if exact_qn in self.function_registry and (
                kind is None or self.function_registry[exact_qn] == kind
            ):
                found.append(exact_qn)
                continue
            # The symbol's casing may differ from the registration too, so a
            # direct lookup can miss where PHP would bind. `find_with_prefix`
            # is the registry's own scoped query -- iterating the whole
            # registry is not part of the trie protocol at all, and would be
            # a full scan per import even where it happened to work.
            #
            # NO trailing separator. The trie splits the prefix on dots and
            # walks a node per part, so `"proj.text."` yields a final EMPTY
            # part that is never a key and the lookup always returns []. An
            # earlier version passed the dot and the whole case-insensitive
            # fallback was silently dead (caught in review on #1484). The
            # boundary is re-established below by requiring the remainder to
            # start with the separator.
            prefix = module_qn
            wanted_symbol = _php_fold(symbol)
            found.extend(
                qn
                for qn, qn_kind in self.function_registry.find_with_prefix(prefix)
                if (kind is None or qn_kind == kind)
                # `find_with_prefix` walks whole dot-separated parts, so the
                # remainder always starts with the separator for a real
                # descendant. Requiring it re-establishes the boundary the
                # trailing dot used to provide, and rejects a sibling module
                # whose name merely starts with this one (`proj.textutil`).
                and (remainder := qn[len(prefix) :]).startswith(cs.SEPARATOR_DOT)
                # Direct children only: a nested `module.Class.method` is not
                # the free function this import names.
                and cs.SEPARATOR_DOT not in remainder[1:]
                and _php_fold(remainder[1:]) == wanted_symbol
            )
        if len(found) != 1:
            return None
        return found[0]

    def _php_modules_declaring(self, namespace: str) -> list[str]:
        if self._php_namespace_modules is None:
            modules: dict[str, list[str]] = {}
            declared = self.import_processor.php_module_namespaces
            for module_qn, name in declared.items():
                modules.setdefault(_php_fold(name), []).append(module_qn)
            self._php_namespace_modules = modules
        return self._php_namespace_modules.get(_php_fold(namespace), [])

    def _is_php_function_import(self, call_name: str, module_qn: str | None) -> bool:
        """Whether `call_name` arrived via `use function`, not a class `use`.

        Returns False when `module_qn` is unknown rather than defaulting to
        True: an unidentified module cannot demonstrate the import was a
        function binding, and the fallback's whole purpose is to avoid
        asserting a target it cannot justify. The trie fallback still applies,
        so this can only decline to add an edge, never remove a correct one.
        """
        if module_qn is None:
            return False
        imported = self.import_processor.php_function_imports.get(
            module_qn, frozenset()
        )
        if call_name in imported:
            return True
        # PHP function names are case-insensitive at the CALL SITE too, so
        # `use function App\Text\format` followed by `FORMAT()` is valid and
        # runs. Verified by executing it under PHP 8.5. An exact-case lookup
        # here recognised the import but not the call, so the resolver
        # returned None and the call fell to the trie -- the same wrong-edge
        # path, reached through the alias rather than the target.
        folded = _php_fold(call_name)
        return any(_php_fold(name) == folded for name in imported)

    def resolve_php_class_path(
        self, path: PhpClassPath, module_qn: str
    ) -> tuple[str, str] | None:
        """The class a fully qualified PHP class path names (issue #2466).

        A class is a candidate only where PHP declares it in the namespace the
        path spells. A file with one statement-form namespace records it per
        module, which also matches a class written in another case; a class
        in a braced block is registered under that block (`mod.Vendor.Box`)
        and the file records nothing, so its declaration says where it lives.
        A namespaced path binds exactly or not at all. A global path binds
        the caller's own class exactly and another file's by name only.
        """
        *namespace, symbol = path
        if namespace and (
            class_qn := self._php_target_for_namespace_import(
                cs.SEPARATOR_DOT.join(path), kind=NodeType.CLASS
            )
        ):
            return self.function_registry[class_qn], class_qn
        wanted = tuple(_php_fold(part) for part in namespace)
        candidates = [
            qn
            for qn in self._php_class_candidates(symbol)
            if self._php_declared_namespace(qn) == wanted
        ]
        if namespace:
            # Several files declaring one namespaced class is a conditional
            # declaration this site cannot choose between.
            if len(candidates) != 1:
                return None
            return self.function_registry[candidates[0]], candidates[0]
        if own := next(
            (qn for qn in candidates if self._parent_qn(qn) == module_qn), None
        ):
            return self.function_registry[own], own
        if not candidates:
            return None
        best = self._best_trie_candidate(candidates, module_qn)
        self.last_verdict = NameMatch(best, len(candidates))
        return self.function_registry[best], best

    def _php_class_candidates(self, symbol: str) -> list[str]:
        # Every class whose name PHP would match to `symbol`, which compares
        # class names ASCII case-insensitively: as written, declared in lower
        # case, or declared with capitals (`new box()` builds `Box`). Each is
        # named as declared, which is what the edge must target.
        folded = _php_fold(symbol)
        found = dict.fromkeys(
            [
                *self.function_registry.find_ending_with(symbol),
                *self.function_registry.find_ending_with(folded),
                *self._php_cased_definitions().classes.get(folded, ()),
            ]
        )
        return [qn for qn in found if self.function_registry[qn] == NodeType.CLASS]

    def _php_declared_namespace(self, class_qn: str) -> PhpClassPath | None:
        # The ASCII-folded namespace PHP declares `class_qn` in; None when its
        # file is not PHP or its declaration cannot be read this run, which
        # never passes for the global namespace.
        if self._module_language(class_qn) != cs.SupportedLanguage.PHP:
            return None
        module_qn = self._php_module_of(class_qn)
        if module_qn is None:
            return None
        declared = self._php_class_namespaces.get(module_qn)
        if declared is None:
            root = self._cached_module_root(module_qn)
            declared = (
                {
                    qn: tuple(_php_fold(part) for part in namespace)
                    for qn, namespace in php_class_names.declared_class_namespaces(
                        root, module_qn
                    ).items()
                }
                if root is not None
                else {}
            )
            self._php_class_namespaces[module_qn] = declared
        return declared.get(class_qn)

    def _php_module_of(self, qualified_name: str) -> str | None:
        modules = self.type_inference.module_qn_to_file_path
        probe = qualified_name
        while cs.SEPARATOR_DOT in probe:
            probe = self._parent_qn(probe)
            if probe in modules:
                return probe
        return None

    def resolve_declared_php_method(
        self, path: PhpClassPath, method: str, module_qn: str
    ) -> tuple[str, str] | None:
        """A literal class or a declared receiver can name an interface too."""
        owner = self.php_members.class_at(path, module_qn)
        return self.php_method_at(owner, method) if owner else None

    def php_method_at(self, class_qn: str, method: str) -> tuple[str, str] | None:
        """The method a call on `class_qn` runs, declared or inherited."""
        hit = self._php_member(class_qn, method, frozenset({class_qn}))
        return hit if hit and hit[0] == cs.NodeLabel.METHOD else None

    def resolve_php_method_on_class_path(
        self, path: PhpClassPath, method_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        """`method_name` on the class `path` names, declared or inherited."""
        if (owner := self.resolve_php_class_path(path, module_qn)) is None:
            return None
        return self._php_method(owner[1], method_name)

    def php_constructor(self, class_qn: str) -> tuple[str, str] | None:
        """The `__construct` a `new` of `class_qn` runs: the class's own, else
        the nearest one it inherits, which PHP runs in its place."""
        return self._php_method(class_qn, cs.PHP_METHOD_CONSTRUCT)

    def _php_method(self, class_qn: str, method_name: str) -> tuple[str, str] | None:
        # PHP method names are ASCII case-insensitive, so a child's
        # `__CONSTRUCT` overrides its parent's `__construct`: each class is
        # searched in any casing before its ancestors are, and the edge names
        # the method as declared.
        wanted = _php_fold(method_name)
        queue = deque([class_qn])
        seen = {class_qn}
        while queue:
            owner = self._follow_reexports(queue.popleft())
            if (
                method_qn := self._php_declared_method(owner, method_name, wanted)
            ) is not None:
                return self.function_registry[method_qn], method_qn
            for parent in self.class_inheritance.get(owner, []):
                if parent not in seen:
                    seen.add(parent)
                    queue.append(parent)
        return None

    def _php_declared_method(
        self, owner_qn: str, method_name: str, folded: str
    ) -> str | None:
        for spelling in (method_name, folded):
            method_qn = f"{owner_qn}{cs.SEPARATOR_DOT}{spelling}"
            if self.function_registry.get(method_qn) == NodeType.METHOD:
                return method_qn
        return self._php_cased_definitions().methods.get((owner_qn, folded))

    def _php_cased_definitions(self) -> _PhpCasedIndex:
        # PHP classes and methods declared with an upper-case letter, by
        # folded name. A lookup by the written or the folded spelling misses
        # them (`box` for `Box`, `__construct` for `__CONSTRUCT`), and the
        # registry's prefix walk cannot list a method like `__CONSTRUCT`,
        # since the trie skips every `__`-prefixed key as one of its markers.
        if self._php_cased_index is None:
            index = _PhpCasedIndex({}, {})
            for qn, kind in self.function_registry.items():
                if kind not in (NodeType.CLASS, NodeType.METHOD):
                    continue
                owner_qn, _, leaf = qn.rpartition(cs.SEPARATOR_DOT)
                if (folded := _php_fold(leaf)) == leaf or (
                    self._module_language(owner_qn) != cs.SupportedLanguage.PHP
                ):
                    continue
                if kind == NodeType.METHOD:
                    index.methods.setdefault((owner_qn, folded), qn)
                else:
                    index.classes.setdefault(folded, []).append(qn)
            self._php_cased_index = index
        return self._php_cased_index

    def _php_import_key(self, call_name: str, import_map: dict[str, str]) -> str | None:
        """The import-map key matching `call_name` under PHP case folding.

        Returns None unless EXACTLY ONE key folds to the same name. Two keys
        differing only in case cannot both be the intended target, and PHP
        would reject the duplicate `use` at compile time anyway -- so
        declining is correct rather than cautious, and the trie fallback still
        applies.
        """
        folded = _php_fold(call_name)
        matches = [key for key in import_map if _php_fold(key) == folded]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _julia_caller_scopes(caller_qn: str, module_qn: str) -> list[str]:
        # The caller's module scopes innermost first (the file module last).
        if not caller_qn.startswith(f"{module_qn}{cs.SEPARATOR_DOT}"):
            return [module_qn]
        parts = caller_qn[len(module_qn) + 1 :].split(cs.SEPARATOR_DOT)
        scopes = [module_qn]
        prefix = module_qn
        for part in parts[:-1]:
            prefix = f"{prefix}{cs.SEPARATOR_DOT}{part}"
            scopes.insert(0, prefix)
        return scopes

    def _resolve_python_direct_target(
        self, imported_qn: str, call_name: str
    ) -> tuple[str, str] | None:
        if imported_qn in self.function_registry and not (
            self._python_has_conflicting_import(imported_qn)
        ):
            logger.debug(ls.CALL_DIRECT_IMPORT, call_name=call_name, qn=imported_qn)
            return self.function_registry[imported_qn], imported_qn
        target = self._follow_python_reexports(imported_qn)
        if target is not None and target in self.function_registry:
            logger.debug(ls.CALL_DIRECT_IMPORT, call_name=call_name, qn=target)
            return self.function_registry[target], target
        return None

    def _try_resolve_python_scoped_direct_import(
        self,
        call_name: str,
        language: cs.SupportedLanguage | None,
        module_qn: str | None,
        caller_qn: str | None,
        call_point: int | None,
    ) -> tuple[bool, tuple[str, str] | None]:
        """Return `(handled, resolved)` for a bare Python call using scoped AST lookup."""
        if (
            language != cs.SupportedLanguage.PYTHON
            or not module_qn
            or cs.SEPARATOR_DOT in call_name
        ):
            return False, None
        scope_kind, scoped_target = self._py_scope_visible_import(
            module_qn, call_name, caller_qn, call_point
        )
        if (
            scope_kind in ("local_import", "module_import")
            and scoped_target is not None
        ):
            return True, self._resolve_python_direct_target(scoped_target, call_name)
        return scope_kind != "fallback", None

    def _lookup_direct_import_binding(
        self,
        call_name: str,
        import_map: dict[str, str],
        language: cs.SupportedLanguage | None,
    ) -> tuple[str, str] | None:
        if call_name in import_map:
            return call_name, import_map[call_name]
        if (
            language == cs.SupportedLanguage.PHP
            and (folded_key := self._php_import_key(call_name, import_map)) is not None
        ):
            # PHP records `import_map` under the DECLARATION spelling, so a
            # call written `FORMAT()` against `use function App\Text\format`
            # misses this lookup entirely and never reaches the folded
            # binding-kind gate below. Reported on #1484 after an earlier fix
            # addressed only the gate: the exact-case map lookup in FRONT of
            # it is where the miss actually happens.
            return folded_key, import_map[folded_key]
        return None

    def _resolve_rust_named_reexport(
        self, imported_qn: str, module_qn: str | None
    ) -> tuple[str, str] | None:
        if cs.SEPARATOR_DOT not in imported_qn:
            return None
        published = self._follow_rust_scope_item(
            imported_qn,
            {imported_qn},
            via_glob_from=module_qn,
            glob_viewers=(module_qn,) if module_qn is not None else (),
        )[0]
        if published and published[0] == cs.NodeLabel.FUNCTION:
            return published
        return None

    def _try_resolve_direct_import(
        self,
        call_name: str,
        import_map: dict[str, str],
        language: cs.SupportedLanguage | None = None,
        module_qn: str | None = None,
        caller_qn: str | None = None,
        call_point: int | None = None,
    ) -> tuple[str, str] | None:
        handled, resolved = self._try_resolve_python_scoped_direct_import(
            call_name, language, module_qn, caller_qn, call_point
        )
        if handled:
            return resolved
        binding = self._lookup_direct_import_binding(call_name, import_map, language)
        if binding is None:
            return None
        call_name, imported_qn = binding
        # Gated on the CALLER's language AND on the import being a
        # `use function` binding.
        #
        # The language gate: the namespace map is keyed by module qn and holds
        # only PHP modules, but the import targets it is matched against are
        # dotted strings that any language can produce -- a JS
        # `import { format } from ...` recorded as `App.Text.format` would
        # resolve straight into a PHP function. Reproduced in review on #1484:
        # a JavaScript caller bound to a PHP target, an edge across languages
        # that no source expressed.
        #
        # The `use function` gate: PHP keeps classes and functions in SEPARATE
        # symbol tables, so `use App\Text\format` imports a CLASS while
        # `use function App\Text\format` imports a function. Without this, a
        # class or constant import whose name happens to match a registered
        # PHP function resolved to that function -- also reproduced in review,
        # and it SURVIVED the language gate because the caller is PHP. The two
        # are independent axes. `php_function_imports` already records which
        # local names arrived via `use function`, so this needs no new parsing.
        if (
            language == cs.SupportedLanguage.PHP
            and self._is_php_function_import(call_name, module_qn)
            and imported_qn not in self.function_registry
            and (php_qn := self._php_target_for_namespace_import(imported_qn))
        ):
            logger.debug(ls.CALL_DIRECT_IMPORT, call_name=call_name, qn=php_qn)
            return self.function_registry[php_qn], php_qn
        if imported_qn in self.function_registry and not (
            language == cs.SupportedLanguage.PYTHON
            and self._python_has_conflicting_import(imported_qn)
        ):
            logger.debug(ls.CALL_DIRECT_IMPORT, call_name=call_name, qn=imported_qn)
            return self.function_registry[imported_qn], imported_qn
        # A named use can import a function the source publishes through
        # further named or glob re-exports. Follow the same scope chain
        # as a qualified call before falling back to the name alone.
        if language == cs.SupportedLanguage.RUST and (
            published := self._resolve_rust_named_reexport(imported_qn, module_qn)
        ):
            return published
        for target in self._module_import_targets(
            imported_qn, call_name, language, module_qn, caller_qn
        ):
            if target in self.function_registry:
                logger.debug(ls.CALL_DIRECT_IMPORT, call_name=call_name, qn=target)
                return self.function_registry[target], target
        return None

    def _module_import_targets(
        self,
        imported_qn: str,
        call_name: str,
        language: cs.SupportedLanguage | None,
        module_qn: str | None = None,
        caller_qn: str | None = None,
    ) -> Iterator[str]:
        """The definitions an import that names no definition stands for.

        In the order the call should try them; the caller keeps the first
        one that is registered.
        """
        if language == cs.SupportedLanguage.PYTHON and (
            target := self._python_reexport_target(
                imported_qn, call_name, module_qn, caller_qn
            )
        ):
            yield target
        if language == cs.SupportedLanguage.JULIA:
            # A Julia selected import (`using .api: alpha`) binds the local
            # name to the source MODULE; resolve the member exactly before
            # the name trie, or a same-named function soaks the edge.
            yield from self.import_processor.julia_member_qn_candidates(
                imported_qn, call_name
            )
        # A whole-module require alias (`const f = require('./m'); f(x)`)
        # maps to the MODULE qn; when that module's entire export is one
        # function (`module.exports = function ... `), the call is a call to
        # that function (issue #991, fastify's error-serializer).
        # `module.exports = Base` makes the whole module that binding.
        if language is None or language in cs.JS_TS_LANGUAGES:
            direct = self.import_processor.follow_js_whole_export(
                imported_qn,
                self.type_inference.module_qn_to_file_path,
                self.function_registry,
            )
            if direct is not None:
                yield direct
        # An ES-module default import maps to `<module>.default`, which no
        # definition is registered under; the module's `export default` names
        # the definition the call reaches (issue #2724).
        if imported_qn.endswith(cs.IMPORT_DEFAULT_SUFFIX):
            default = self.import_processor.esm_default_exports.get(
                self._js_module_key(imported_qn[: -len(cs.IMPORT_DEFAULT_SUFFIX)])
            )
            if default is not None:
                yield default

    def _js_module_key(self, module_qn: str) -> str:
        # `require("./worker")` and `import run from "./worker"` name the
        # directory, while the module both export maps key on is
        # `worker/index.ts`; `worker.ts` wins when both exist, as on disk.
        found = js_ts_module_qn(module_qn, self.type_inference.module_qn_to_file_path)
        return found or module_qn

    def _python_module_imports(self, module_qn: str) -> Mapping[str, str] | None:
        import_mapping = getattr(self.import_processor, "import_mapping", None)
        if not isinstance(import_mapping, Mapping):
            return None
        module_imports = import_mapping.get(module_qn)
        return module_imports if isinstance(module_imports, Mapping) else None

    def _python_has_conflicting_import(self, imported_qn: str) -> bool:
        module_qn, separator, name = imported_qn.rpartition(cs.SEPARATOR_DOT)
        if not separator:
            return False
        module_imports = self._python_module_imports(module_qn)
        if not module_imports:
            return False
        return name in module_imports or any(
            key.startswith(cs.GLOB_ALL) for key in module_imports
        )

    def _python_module_path(self, module_qn: str) -> Path | None:
        module_paths = getattr(self.type_inference, "module_qn_to_file_path", None)
        if not isinstance(module_paths, Mapping):
            return None
        file_path = module_paths.get(module_qn)
        return Path(file_path) if isinstance(file_path, Path | str) else None

    def _python_module_ast(self, module_qn: str) -> ast.Module | None:
        cache = getattr(self, "_py_module_ast_cache", None)
        if isinstance(cache, OrderedDict) and module_qn in cache:
            cache.move_to_end(module_qn)
            return cache[module_qn]
        file_path = self._python_module_path(module_qn)
        if file_path is None:
            return None
        line_starts: tuple[int, ...] | None = None
        try:
            raw = file_path.read_bytes()
            parsed: ast.Module | None = ast.parse(raw)
            view = grammar_bytes(raw, cs.SupportedLanguage.PYTHON, file_path)
            starts = _py_line_starts(view)
            line_starts = (
                (3, *starts[1:]) if view.startswith(b"\xef\xbb\xbf") else starts
            )
        except (OSError, SyntaxError, ValueError, RecursionError):
            parsed = None
        starts_cache = getattr(self, "_py_module_line_starts_cache", None)
        if isinstance(starts_cache, dict):
            starts_cache[module_qn] = line_starts
        if isinstance(cache, OrderedDict):
            cache[module_qn] = parsed
            if len(cache) > cs.PY_MODULE_TREES_KEPT:
                unread, _ = cache.popitem(last=False)
                if isinstance(starts_cache, dict):
                    starts_cache.pop(unread, None)
        return parsed

    def _py_call_pos(
        self, module_qn: str, call_point: int | None
    ) -> tuple[int, int] | None:
        if call_point is None:
            return None
        self._python_module_ast(module_qn)
        starts_cache = getattr(self, "_py_module_line_starts_cache", None)
        starts = starts_cache.get(module_qn) if isinstance(starts_cache, dict) else None
        if not starts:
            return None
        line_idx = max(bisect.bisect_right(starts, call_point) - 1, 0)
        return line_idx + 1, max(call_point - starts[line_idx], 0)

    def _py_resolve_ast_from_module(
        self, stmt: ast.ImportFrom, module_qn: str
    ) -> str | None:
        if stmt.level == 0:
            if not stmt.module:
                return None
            return self.import_processor._resolve_python_base_module(stmt.module)
        module_parts = module_qn.split(cs.SEPARATOR_DOT)
        drop = (
            stmt.level - 1
            if self.import_processor._is_package_qn(module_qn)
            else stmt.level
        )
        keep = max(len(module_parts) - drop, 0)
        target_parts = module_parts[:keep]
        if stmt.module:
            target_parts.extend(stmt.module.split(cs.SEPARATOR_DOT))
        if not target_parts:
            return self.import_processor.project_name
        return cs.SEPARATOR_DOT.join(target_parts)

    def _py_resolve_ast_import_target(
        self, stmt: ast.Import | ast.ImportFrom, name: str, module_qn: str
    ) -> str | None:
        if isinstance(stmt, ast.Import):
            for alias in reversed(stmt.names):
                bound = alias.asname or alias.name.split(cs.SEPARATOR_DOT)[0]
                if bound == name:
                    top = alias.name.split(cs.SEPARATOR_DOT, 1)[0]
                    return self.import_processor._resolve_import_full_name(
                        alias.name, top
                    )
            return None
        for alias in reversed(stmt.names):
            if alias.name != cs.GLOB_ALL and (alias.asname or alias.name) == name:
                base = self._py_resolve_ast_from_module(stmt, module_qn)
                return f"{base}{cs.SEPARATOR_DOT}{alias.name}" if base else None
        return None

    def _py_find_unique_body_import(
        self, body: list[ast.stmt], name: str, module_qn: str
    ) -> str | None:
        for stmt in reversed(body):
            if isinstance(stmt, ast.Import | ast.ImportFrom):
                target = self._py_resolve_ast_import_target(stmt, name, module_qn)
                if target is not None:
                    return target
        return None

    def _py_star_stmt_shadows(
        self,
        stmt: ast.ImportFrom,
        module_qn: str,
        call_name: str,
        python_stars: PythonStarRules | None,
        visited: frozenset[str],
    ) -> tuple[str | None, bool]:
        if not _py_stmt_has_star(stmt):
            return None, False
        star_mod = self._py_resolve_ast_from_module(stmt, module_qn)
        if star_mod is None:
            return None, False
        found, shadows, _ = self._follow_python_star_reexport(
            star_mod, call_name, python_stars, visited
        )
        return found, shadows

    def _py_global_writers_conflict(
        self,
        parsed: ast.Module,
        module_qn: str,
        call_name: str,
        expected: tuple[str, str] | None,
    ) -> bool:
        if call_name not in self._python_local_import_names(module_qn):
            return False
        writers = _py_global_writer_fns(parsed, call_name)
        if not writers:
            return False
        if expected is None:
            return True
        for writer in writers:
            state, _, count = _python_body_binding(writer.body, call_name)
            if state != "import" or count != 1:
                return True
            unique = self._py_unique_body_resolved_import(writer, module_qn, call_name)
            if unique is None or unique[1] != expected:
                return True
        return False

    def _py_nonlocal_writers_conflict(
        self,
        owner_fn: ast.FunctionDef | ast.AsyncFunctionDef,
        module_qn: str,
        call_name: str,
        expected: tuple[str, str] | None,
    ) -> bool:
        writers = _py_nested_nonlocal_writer_fns(owner_fn, call_name)
        if not writers:
            return False
        if expected is None:
            return True
        for writer in writers:
            state, _, count = _python_body_binding(writer.body, call_name)
            if state != "import" or count != 1:
                return True
            unique = self._py_unique_body_resolved_import(writer, module_qn, call_name)
            if unique is None or unique[1] != expected:
                return True
        return False

    def _py_module_stmt_visible_import(
        self,
        parsed: ast.Module,
        stmt: ast.Import | ast.ImportFrom,
        module_qn: str,
        call_name: str,
        python_stars: PythonStarRules | None,
    ) -> tuple[str, str | None] | None:
        target = self._py_resolve_ast_import_target(stmt, call_name, module_qn)
        if target is not None:
            expected = self._resolve_python_direct_target(target, call_name)
            if self._py_global_writers_conflict(parsed, module_qn, call_name, expected):
                return "none", None
            return "module_import", target
        if not isinstance(stmt, ast.ImportFrom):
            return None
        visited = frozenset({f"{module_qn}{cs.SEPARATOR_DOT}{call_name}"})
        found, shadows = self._py_star_stmt_shadows(
            stmt, module_qn, call_name, python_stars, visited
        )
        return ("wildcard", found) if shadows else None

    def _py_visible_import_in_stmts(
        self,
        parsed: ast.Module,
        stmts: list[ast.stmt],
        module_qn: str,
        call_name: str,
        *,
        deferred_pos: tuple[int, int] | None = None,
        check_init_rebind: bool = False,
    ) -> tuple[str, str | None]:
        state, _, binding_count = _python_body_binding(stmts, call_name)
        if state not in ("import", "def_then_star"):
            return "none", None
        if binding_count > 1 and (
            self._python_module_in_import_cycle(module_qn)
            or (
                check_init_rebind
                and _py_deferred_can_run_before_rebind(stmts, call_name, deferred_pos)
            )
        ):
            return "none", None
        python_stars = getattr(self.import_processor, "python_star_rules", None)
        for stmt in reversed(stmts):
            if (
                state == "def_then_star"
                and isinstance(
                    stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
                )
                and stmt.name == call_name
            ):
                break
            if not isinstance(stmt, ast.Import | ast.ImportFrom):
                continue
            hit = self._py_module_stmt_visible_import(
                parsed, stmt, module_qn, call_name, python_stars
            )
            if hit is not None:
                return hit
        return "none", None

    def _py_module_visible_import(
        self,
        parsed: ast.Module,
        module_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None = None,
        *,
        import_time: bool = False,
    ) -> tuple[str, str | None]:
        if not import_time or call_pos is None:
            return self._py_visible_import_in_stmts(
                parsed,
                parsed.body,
                module_qn,
                call_name,
                deferred_pos=call_pos,
                check_init_rebind=True,
            )
        prefix, containing = _py_module_prefix_for_pos(parsed.body, call_pos)
        if not isinstance(containing, _PY_COMPOUND_STMTS):
            if (
                containing is not None
                and _py_expr_touch_conditional(containing, call_name) is not None
            ):
                return "none", None
            return self._py_visible_import_in_stmts(
                parsed, prefix, module_qn, call_name
            )
        targets, non_import, overwritten = self._py_reaching_body_bindings(
            parsed.body, module_qn, call_name, call_pos
        )
        if not overwritten or non_import or len(targets) != 1:
            return "none", None
        expected = self._resolve_python_direct_target(targets[0], call_name)
        if self._py_global_writers_conflict(parsed, module_qn, call_name, expected):
            return "none", None
        return "module_import", targets[0]

    def _py_match_module_import(
        self,
        parsed: ast.Module,
        module_qn: str,
        call_name: str,
        unique: tuple[str, tuple[str, str]],
    ) -> tuple[str, str | None]:
        mod_kind, mod_target = self._py_module_visible_import(
            parsed, module_qn, call_name
        )
        if mod_kind != "module_import" or mod_target is None:
            return "none", None
        if self._resolve_python_direct_target(mod_target, call_name) == unique[1]:
            return "local_import", unique[0]
        return "none", None

    def _py_unique_body_resolved_import(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        module_qn: str,
        call_name: str,
    ) -> tuple[str, tuple[str, str]] | None:
        target = self._py_find_unique_body_import(fn.body, call_name, module_qn)
        if target is None:
            return None
        resolved = self._resolve_python_direct_target(target, call_name)
        return (target, resolved) if resolved is not None else None

    def _py_reaching_compound_step(
        self,
        stmts: list[ast.stmt],
        module_qn: str,
        call_name: str,
        state: tuple[list[str], bool, bool],
    ) -> tuple[list[str], bool, bool]:
        extra = self._py_body_import_targets(stmts, module_qn, call_name)
        non_import = (
            state[1]
            or _py_scope_has_non_import_binding(stmts, call_name)
            or _py_scope_defines_name(stmts, call_name)
        )
        merged = list(dict.fromkeys([*state[0], *extra]))
        return merged, non_import, state[2]

    def _py_reaching_stmt_step(
        self,
        stmt: ast.stmt,
        module_qn: str,
        call_name: str,
        state: tuple[list[str], bool, bool],
    ) -> tuple[list[str], bool, bool]:
        if isinstance(stmt, ast.Import | ast.ImportFrom):
            target = self._py_resolve_ast_import_target(stmt, call_name, module_qn)
            if target is not None:
                return [target], False, True
            if isinstance(stmt, ast.ImportFrom) and _py_stmt_has_star(stmt):
                return state[0], True, state[2]
            return state
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if stmt.name == call_name:
                return [], True, True
            if _py_def_header_touches_module_name(stmt, call_name):
                return state[0], True, state[2]
            return state
        if isinstance(stmt, _PY_COMPOUND_STMTS):
            return self._py_reaching_compound_step([stmt], module_qn, call_name, state)
        if _py_stmt_definitely_overwrites(stmt, call_name):
            return [], True, True
        if _py_stmt_touches_module_name(stmt, call_name):
            return state[0], True, state[2]
        return state

    def _py_descend_compound_pos(
        self,
        stmt: ast.stmt,
        module_qn: str,
        call_name: str,
        call_pos: tuple[int, int],
        cur: tuple[list[str], bool, bool],
    ) -> tuple[list[str], bool, bool]:
        eager, conservative, branch, bind_kind = _py_compound_branch_for_pos(
            stmt, call_pos, call_name
        )
        if eager:
            cur = self._py_reaching_body_bindings(
                eager, module_qn, call_name, None, cur
            )
        if conservative:
            cur = self._py_reaching_compound_step(
                conservative, module_qn, call_name, cur
            )
        cur = _py_apply_expr_bind_kind(cur, bind_kind)
        if branch:
            cur = self._py_reaching_body_bindings(
                branch, module_qn, call_name, call_pos, cur
            )
        return cur

    def _py_reaching_body_bindings(
        self,
        body: list[ast.stmt],
        module_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None,
        state: tuple[list[str], bool, bool] | None = None,
    ) -> tuple[list[str], bool, bool]:
        cur = state if state is not None else ([], False, False)
        for stmt in body:
            start = _py_node_start(stmt)
            if call_pos is not None and start is not None and start > call_pos:
                break
            if call_pos is not None and _py_stmt_contains_pos(stmt, call_pos):
                if isinstance(stmt, _PY_COMPOUND_STMTS):
                    cur = self._py_descend_compound_pos(
                        stmt, module_qn, call_name, call_pos, cur
                    )
                else:
                    cur = _py_apply_expr_bind_kind(
                        cur, _py_expr_touch_conditional(stmt, call_name)
                    )
                break
            cur = self._py_reaching_stmt_step(stmt, module_qn, call_name, cur)
        return cur

    def _py_class_suite_import(
        self,
        body: list[ast.stmt],
        module_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> tuple[str, str | None] | None:
        if call_pos is None:
            return None
        class_body = _py_enclosing_class_body(body, call_pos)
        if class_body is None:
            return None
        targets, non_import, overwritten = self._py_reaching_body_bindings(
            class_body, module_qn, call_name, call_pos
        )
        if overwritten:
            if not non_import and len(targets) == 1:
                return "local_import", targets[0]
            return "none", None
        if targets or non_import:
            return "none", None
        return None

    def _py_local_single_import(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        module_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> str | None:
        if call_pos is None:
            state, _, count = _python_body_binding(fn.body, call_name)
            if state != "import" or count != 1:
                return None
            return self._py_find_unique_body_import(fn.body, call_name, module_qn)
        targets, non_import, overwritten = self._py_reaching_body_bindings(
            fn.body, module_qn, call_name, call_pos
        )
        if not overwritten or non_import or len(targets) != 1:
            return None
        return targets[0]

    def _py_enclosing_local_step(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        module_qn: str,
        call_name: str,
        required: tuple[str, tuple[str, str]] | None,
        call_pos: tuple[int, int] | None,
    ) -> tuple[bool, tuple[str, str | None] | None]:
        state, _, _ = _python_body_binding(fn.body, call_name)
        has_param = _py_func_has_param(fn, call_name)
        if state == "none" and not has_param:
            return False, None
        target = self._py_local_single_import(fn, module_qn, call_name, call_pos)
        if target is None:
            return True, ("none", None)
        resolved = self._resolve_python_direct_target(target, call_name)
        if self._py_nonlocal_writers_conflict(fn, module_qn, call_name, resolved):
            return True, ("none", None)
        if required is not None and resolved != required[1]:
            return True, ("none", None)
        return True, ("local_import", target)

    def _py_enclosing_fn_step(
        self,
        parsed: ast.Module,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        module_qn: str,
        call_name: str,
        required: tuple[str, tuple[str, str]] | None,
        call_pos: tuple[int, int] | None,
    ) -> tuple[bool, tuple[str, str | None] | None, tuple[str, tuple[str, str]] | None]:
        outer = _py_func_declares_outer(fn, call_name)
        if outer is None:
            done, result = self._py_enclosing_local_step(
                fn, module_qn, call_name, required, call_pos
            )
            return done, result, required
        state, _, count = _python_body_binding(fn.body, call_name)
        if state == "none":
            if outer == "nonlocal":
                return False, None, required
            if required is None:
                return True, None, None
            return (
                True,
                self._py_match_module_import(parsed, module_qn, call_name, required),
                None,
            )
        if state != "import" or count != 1:
            return True, ("none", None), None
        unique = self._py_unique_body_resolved_import(fn, module_qn, call_name)
        if unique is None or (required is not None and unique[1] != required[1]):
            return True, ("none", None), None
        if outer == "nonlocal":
            return False, None, unique
        return (
            True,
            self._py_match_module_import(parsed, module_qn, call_name, unique),
            None,
        )

    def _py_enclosing_scope_import(
        self,
        parsed: ast.Module,
        module_qn: str,
        caller_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> tuple[tuple[str, str | None] | None, bool]:
        located, enclosing, base_body, lambdas = _py_enclosing_with_closures(
            parsed, module_qn, caller_qn, call_pos
        )
        if not located:
            if call_name in self._python_local_import_names(
                module_qn
            ) or call_name in self.python_local_names.get(caller_qn, ()):
                return ("none", None), False
            return None, False
        if any(_py_func_has_param(lam, call_name) for lam in lambdas):
            return ("none", None), False
        if (
            cls_result := self._py_class_suite_import(
                base_body, module_qn, call_name, call_pos
            )
        ) is not None:
            return cls_result, False
        required: tuple[str, tuple[str, str]] | None = None
        for idx, fn in enumerate(reversed(enclosing)):
            fn_pos = call_pos if (idx == 0 and not lambdas) else None
            done, result, required = self._py_enclosing_fn_step(
                parsed, fn, module_qn, call_name, required, fn_pos
            )
            if done:
                return result, False
        if required is not None:
            return ("none", None), False
        return None, (not enclosing and not lambdas)

    def _py_scope_visible_import(
        self,
        module_qn: str,
        call_name: str,
        caller_qn: str | None,
        call_point: int | None = None,
    ) -> tuple[str, str | None]:
        """Resolve which Python import (if any) is visible to `caller_qn` for
        bare `call_name` without leaking function-local imports across siblings."""
        if self._python_module_path(module_qn) is None:
            return "fallback", None
        parsed = self._python_module_ast(module_qn)
        if parsed is None:
            return "none", None
        call_pos = self._py_call_pos(module_qn, call_point)
        local, import_time = self._py_enclosing_scope_import(
            parsed, module_qn, caller_qn or module_qn, call_name, call_pos
        )
        if local is not None:
            return local
        return self._py_module_visible_import(
            parsed, module_qn, call_name, call_pos, import_time=import_time
        )

    def _py_caller_shadows_module_import(
        self, parsed: ast.Module, module_qn: str, caller_qn: str, call_name: str
    ) -> bool:
        located, enclosing = _py_enclosing_defs_located(parsed, module_qn, caller_qn)
        if not located:
            return call_name in self.python_local_names.get(caller_qn, ())
        return _py_enclosing_scope_state(enclosing, call_name) != "none"

    def _py_module_has_ambiguous_import(
        self,
        module_qn: str,
        call_name: str,
        caller_qn: str | None,
        call_pos: tuple[int, int] | None = None,
    ) -> bool:
        parsed = self._python_module_ast(module_qn)
        if parsed is None:
            return False
        if caller_qn and self._py_caller_shadows_module_import(
            parsed, module_qn, caller_qn, call_name
        ):
            return False
        state, _, binding_count = _python_final_module_binding(parsed, call_name)
        if binding_count > 1 and (
            self._python_module_in_import_cycle(module_qn)
            or _py_deferred_can_run_before_rebind(parsed.body, call_name, call_pos)
        ):
            return True
        return state == "uncertain" and any(
            _py_import_effect(stmt, call_name) is not None
            for stmt in _py_module_scope_imports(parsed)
        )

    def _py_stmt_next_targets(
        self,
        stmt: ast.Import | ast.ImportFrom,
        module_qn: str,
        name: str,
        python_stars: PythonStarRules | None,
    ) -> tuple[list[str], bool]:
        next_qns: list[str] = []
        unresolved = False
        target = self._py_resolve_ast_import_target(stmt, name, module_qn)
        if target is not None:
            next_qns.append(target)
        if not (isinstance(stmt, ast.ImportFrom) and _py_stmt_has_star(stmt)):
            return next_qns, unresolved
        star_mod = self._py_resolve_ast_from_module(stmt, module_qn)
        if star_mod is None:
            return next_qns, True
        status = self._python_star_export_status(star_mod, name, python_stars)
        if status == "exclude":
            return next_qns, unresolved
        if status == "unknown":
            unresolved = True
        next_qns.append(f"{star_mod}{cs.SEPARATOR_DOT}{name}")
        return next_qns, unresolved

    def _py_can_shortcut_reexport(self, imported_qn: str) -> bool:
        module_qn, sep, name = imported_qn.rpartition(cs.SEPARATOR_DOT)
        if not sep:
            return True
        parsed = self._python_module_ast(module_qn)
        if parsed is None:
            return True
        _, _, count = _python_final_module_binding(parsed, name)
        return count <= 1 or not _py_deferred_can_run_before_rebind(
            parsed.body, name, None
        )

    def _py_expand_possible_target(
        self, imported_qn: str, python_stars: PythonStarRules | None
    ) -> tuple[set[str], list[str], bool]:
        exact = (
            self._follow_python_reexports(imported_qn)
            if self._py_can_shortcut_reexport(imported_qn)
            else None
        )
        if exact is not None:
            if exact in self.function_registry:
                return {exact}, [], False
            return set(), [], True
        module_qn, sep, name = imported_qn.rpartition(cs.SEPARATOR_DOT)
        if not sep:
            return set(), [], True
        parsed = self._python_module_ast(module_qn)
        if parsed is None:
            found = {imported_qn} if imported_qn in self.function_registry else set()
            next_qns, _ = self._py_fallback_import_entries(module_qn, name)
            return found, next_qns, True
        found: set[str] = set()
        if imported_qn in self.function_registry and _py_module_scope_defines_name(
            parsed, name
        ):
            found.add(imported_qn)
        unresolved = _py_module_has_non_import_binding(parsed, name)
        next_qns: list[str] = []
        for stmt in _py_module_scope_imports(parsed):
            stmt_next, stmt_unres = self._py_stmt_next_targets(
                stmt, module_qn, name, python_stars
            )
            next_qns.extend(stmt_next)
            unresolved |= stmt_unres
        return found, next_qns, unresolved

    def _collect_python_possible_targets(
        self, entry_qn: str
    ) -> tuple[frozenset[str], bool]:
        cache = getattr(self, "_py_possible_targets_cache", None)
        if isinstance(cache, dict) and entry_qn in cache:
            return cache[entry_qn]
        python_stars = getattr(self.import_processor, "python_star_rules", None)
        found: set[str] = set()
        unresolved = False
        seen: set[str] = {entry_qn}
        queue: deque[str] = deque([entry_qn])
        while queue:
            current = queue.popleft()
            if isinstance(cache, dict) and current in cache:
                cached_found, cached_unres = cache[current]
                found.update(cached_found)
                unresolved |= cached_unres
                continue
            step_found, next_qns, step_unres = self._py_expand_possible_target(
                current, python_stars
            )
            found.update(step_found)
            unresolved |= step_unres
            for nxt in next_qns:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        result = (frozenset(found), unresolved)
        if isinstance(cache, dict):
            cache[entry_qn] = result
        return result

    def _py_wildcard_stmt_entry(
        self,
        stmt: ast.ImportFrom,
        module_qn: str,
        call_name: str,
        python_stars: PythonStarRules | None,
        visited: frozenset[str],
    ) -> tuple[str | None, bool, bool, bool]:
        if not _py_stmt_has_star(stmt):
            return None, False, False, False
        star_mod = self._py_resolve_ast_from_module(stmt, module_qn)
        if star_mod is None:
            return None, True, False, False
        status = self._python_star_export_status(star_mod, call_name, python_stars)
        if status == "exclude":
            return None, False, False, False
        exact_star, shadows, _ = self._follow_python_star_reexport(
            star_mod, call_name, python_stars, visited
        )
        if not shadows:
            return None, False, False, False
        entry = f"{star_mod}{cs.SEPARATOR_DOT}{call_name}"
        is_exact = exact_star is not None
        return (
            entry,
            status == "unknown",
            (status == "include" or is_exact),
            is_exact,
        )

    def _py_visible_wildcard_step(
        self,
        stmt: ast.stmt,
        module_qn: str,
        call_name: str,
        python_stars: PythonStarRules | None,
        visited: frozenset[str],
    ) -> tuple[str | None, bool, bool, bool]:
        if (
            isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and stmt.name == call_name
        ):
            return f"{module_qn}{cs.SEPARATOR_DOT}{call_name}", False, True, False
        if not isinstance(stmt, ast.Import | ast.ImportFrom):
            return None, False, False, False
        target = self._py_resolve_ast_import_target(stmt, call_name, module_qn)
        if target is not None:
            return target, False, True, False
        if not isinstance(stmt, ast.ImportFrom):
            return None, False, False, False
        return self._py_wildcard_stmt_entry(
            stmt, module_qn, call_name, python_stars, visited
        )

    def _py_visible_wildcard_entries(
        self, stmts: list[ast.stmt], module_qn: str, call_name: str
    ) -> tuple[list[str], bool]:
        python_stars = getattr(self.import_processor, "python_star_rules", None)
        visited = frozenset({f"{module_qn}{cs.SEPARATOR_DOT}{call_name}"})
        entries: list[str] = []
        unresolved = False
        for stmt in reversed(stmts):
            entry, stmt_unres, stop, is_exact = self._py_visible_wildcard_step(
                stmt, module_qn, call_name, python_stars, visited
            )
            if is_exact and not entries and not unresolved:
                return [], False
            unresolved |= stmt_unres
            if entry is not None:
                entries.append(entry)
            if stop:
                break
        return entries, unresolved

    def _py_all_global_writer_entries(
        self, parsed: ast.Module, module_qn: str, call_name: str
    ) -> tuple[list[str], bool]:
        if call_name not in self._python_local_import_names(module_qn):
            return [], False
        entries: list[str] = []
        unresolved = False
        for writer in _py_global_writer_fns(parsed, call_name):
            step_entries, step_unres, _ = self._py_scope_write_entries(
                writer, module_qn, call_name
            )
            entries.extend(step_entries)
            unresolved |= step_unres
        return entries, unresolved

    def _py_outer_owner_entries(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        module_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> tuple[list[str], bool] | None:
        state, _, _ = _python_body_binding(fn.body, call_name)
        has_param = _py_func_has_param(fn, call_name)
        if state == "none" and not has_param:
            return None
        if call_pos is None:
            entries = self._py_body_import_targets(fn.body, module_qn, call_name)
            unresolved = has_param or state not in ("none", "import")
        else:
            targets, non_import, overwritten = self._py_reaching_body_bindings(
                fn.body, module_qn, call_name, call_pos
            )
            entries = list(targets)
            unresolved = non_import or (has_param and not overwritten)
        for writer in _py_nested_nonlocal_writer_fns(fn, call_name):
            step_entries, step_unres, _ = self._py_scope_write_entries(
                writer, module_qn, call_name
            )
            entries.extend(step_entries)
            unresolved |= step_unres
        return entries, unresolved

    def _py_scope_write_entries(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        module_qn: str,
        call_name: str,
    ) -> tuple[list[str], bool, bool]:
        state, _, _ = _python_body_binding(fn.body, call_name)
        if state == "none":
            return [], False, False
        entries = self._py_body_import_targets(fn.body, module_qn, call_name)
        return entries, state != "import", True

    def _py_class_suite_entries(
        self,
        body: list[ast.stmt],
        module_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> tuple[list[str], bool, bool]:
        if call_pos is None:
            return [], False, False
        class_body = _py_enclosing_class_body(body, call_pos)
        if class_body is None:
            return [], False, False
        return self._py_reaching_body_bindings(
            class_body, module_qn, call_name, call_pos
        )

    def _py_finalize_global_entries(
        self,
        parsed: ast.Module,
        module_qn: str,
        call_name: str,
        entries: list[str],
        unresolved: bool,
    ) -> tuple[list[str], bool]:
        g_entries, g_unres = self._py_all_global_writer_entries(
            parsed, module_qn, call_name
        )
        all_entries = [*entries, *g_entries]
        all_unres = unresolved or g_unres
        if all_entries or all_unres:
            all_entries.append(f"{module_qn}{cs.SEPARATOR_DOT}{call_name}")
        return all_entries, all_unres

    def _py_walk_enclosing_entries(
        self,
        parsed: ast.Module,
        enclosing: list[ast.FunctionDef | ast.AsyncFunctionDef],
        module_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> tuple[list[str], bool, bool]:
        entries: list[str] = []
        unresolved = False
        for idx, fn in enumerate(reversed(enclosing)):
            outer = _py_func_declares_outer(fn, call_name)
            if outer is None:
                owner = self._py_outer_owner_entries(
                    fn, module_qn, call_name, call_pos if idx == 0 else None
                )
                if owner is not None:
                    return [*entries, *owner[0]], (unresolved or owner[1]), True
                continue
            step_entries, step_unres, _ = self._py_scope_write_entries(
                fn, module_qn, call_name
            )
            entries.extend(step_entries)
            unresolved |= step_unres
            if outer == "global":
                g_entries, g_unres = self._py_finalize_global_entries(
                    parsed, module_qn, call_name, entries, unresolved
                )
                return g_entries, g_unres, True
        return entries, unresolved, False

    def _py_global_nonlocal_entries(
        self,
        parsed: ast.Module,
        module_qn: str,
        caller_qn: str,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> tuple[list[str], bool]:
        located, enclosing, base_body, lambdas = _py_enclosing_with_closures(
            parsed, module_qn, caller_qn, call_pos
        )
        if not located:
            return [], False
        if any(_py_func_has_param(lam, call_name) for lam in lambdas):
            return [], True
        cls_entries, cls_unres, cls_overwritten = self._py_class_suite_entries(
            base_body, module_qn, call_name, call_pos
        )
        if cls_overwritten:
            return cls_entries, cls_unres
        fn_entries, fn_unres, stopped = self._py_walk_enclosing_entries(
            parsed,
            enclosing,
            module_qn,
            call_name,
            None if lambdas else call_pos,
        )
        entries = [*cls_entries, *fn_entries]
        unresolved = cls_unres or fn_unres
        if not stopped and (cls_entries or cls_unres):
            entries.append(f"{module_qn}{cs.SEPARATOR_DOT}{call_name}")
        return entries, unresolved

    def _py_body_import_targets(
        self, body: list[ast.stmt], module_qn: str, call_name: str
    ) -> list[str]:
        targets: list[str] = []
        for stmt in _py_scope_imports(body):
            target = self._py_resolve_ast_import_target(stmt, call_name, module_qn)
            if target is not None:
                targets.append(target)
        return targets

    def _py_module_global_fallback_entries(
        self,
        parsed: ast.Module,
        module_qn: str,
        caller_qn: str | None,
        call_name: str,
    ) -> tuple[list[str], bool] | None:
        if caller_qn and self._py_caller_shadows_module_import(
            parsed, module_qn, caller_qn, call_name
        ):
            return None
        g_entries, g_unres = self._py_all_global_writer_entries(
            parsed, module_qn, call_name
        )
        has_mod_import = g_unres and any(
            _py_import_effect(stmt, call_name) is not None
            for stmt in _py_module_scope_imports(parsed)
        )
        if g_entries or has_mod_import:
            return [*g_entries, f"{module_qn}{cs.SEPARATOR_DOT}{call_name}"], g_unres
        return None

    def _py_import_time_entries(
        self,
        parsed: ast.Module,
        module_qn: str,
        caller_qn: str | None,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> tuple[list[str], bool] | None:
        if call_pos is None:
            return None
        located, enclosing, _, lambdas = _py_enclosing_with_closures(
            parsed, module_qn, caller_qn or module_qn, call_pos
        )
        if not located or enclosing or lambdas:
            return None
        targets, non_import, _ = self._py_reaching_body_bindings(
            parsed.body, module_qn, call_name, call_pos
        )
        if not targets:
            return [], False
        entries = list(targets)
        if non_import:
            entries.append(f"{module_qn}{cs.SEPARATOR_DOT}{call_name}")
        return entries, non_import

    def _py_visible_module_stmts(
        self,
        parsed: ast.Module,
        module_qn: str,
        caller_qn: str | None,
        call_pos: tuple[int, int] | None,
    ) -> list[ast.stmt]:
        if call_pos is None:
            return parsed.body
        located, enclosing, _, lambdas = _py_enclosing_with_closures(
            parsed, module_qn, caller_qn or module_qn, call_pos
        )
        if located and not enclosing and not lambdas:
            prefix, containing = _py_module_prefix_for_pos(parsed.body, call_pos)
            if not isinstance(containing, _PY_COMPOUND_STMTS):
                return prefix
        return parsed.body

    def _py_unmapped_scope_entries(
        self,
        parsed: ast.Module,
        module_qn: str,
        caller_qn: str | None,
        call_name: str,
        call_pos: tuple[int, int] | None,
    ) -> tuple[list[str], bool]:
        if caller_qn:
            scoped_entries, scoped_unres = self._py_global_nonlocal_entries(
                parsed, module_qn, caller_qn, call_name, call_pos
            )
            if scoped_entries or scoped_unres:
                return scoped_entries, scoped_unres
        else:
            cls_entries, cls_unres, cls_overwritten = self._py_class_suite_entries(
                parsed.body, module_qn, call_name, call_pos
            )
            if cls_overwritten:
                return cls_entries, cls_unres
            if cls_entries or cls_unres:
                return (
                    [*cls_entries, f"{module_qn}{cs.SEPARATOR_DOT}{call_name}"],
                    cls_unres,
                )
        global_fallback = self._py_module_global_fallback_entries(
            parsed, module_qn, caller_qn, call_name
        )
        if global_fallback is not None:
            return global_fallback
        import_time = self._py_import_time_entries(
            parsed, module_qn, caller_qn, call_name, call_pos
        )
        if import_time is not None:
            return import_time
        if self._py_module_has_ambiguous_import(
            module_qn, call_name, caller_qn, call_pos
        ):
            return [f"{module_qn}{cs.SEPARATOR_DOT}{call_name}"], False
        return [], False

    def _py_fallback_import_entries(
        self, module_qn: str, call_name: str
    ) -> tuple[list[str], bool]:
        entries: list[str] = []
        has_star = False
        module_imports = self.import_processor.import_mapping.get(module_qn)
        if module_imports:
            if (direct := module_imports.get(call_name)) is not None:
                entries.append(direct)
            for key, target in module_imports.items():
                if key.startswith(cs.GLOB_ALL):
                    has_star = True
                    entries.append(f"{target}{cs.SEPARATOR_DOT}{call_name}")
        rebinds = getattr(self.import_processor, "python_import_rebinds", None)
        if isinstance(rebinds, Mapping):
            alts = rebinds.get(module_qn, {}).get(call_name)
            if alts:
                entries.extend(sorted(alts))
        return list(dict.fromkeys(entries)), has_star

    def _py_ambiguous_entries(
        self,
        call_name: str,
        module_qn: str,
        caller_qn: str | None,
        call_point: int | None = None,
    ) -> tuple[list[str], bool]:
        scope_kind, scoped_target = self._py_scope_visible_import(
            module_qn, call_name, caller_qn, call_point
        )
        if (
            scope_kind in ("local_import", "module_import")
            and scoped_target is not None
        ):
            if self._resolve_python_direct_target(scoped_target, call_name) is not None:
                return [], False
            return [scoped_target], False
        parsed = self._python_module_ast(module_qn)
        if parsed is None:
            return self._py_fallback_import_entries(module_qn, call_name)
        call_pos = self._py_call_pos(module_qn, call_point)
        if scope_kind == "wildcard":
            stmts = self._py_visible_module_stmts(
                parsed, module_qn, caller_qn, call_pos
            )
            return self._py_visible_wildcard_entries(stmts, module_qn, call_name)
        if scope_kind == "none":
            return self._py_unmapped_scope_entries(
                parsed, module_qn, caller_qn, call_name, call_pos
            )
        return [], False

    def python_ambiguous_import_targets(
        self,
        call_name: str,
        module_qn: str,
        caller_qn: str | None,
        call_point: int | None = None,
    ) -> tuple[tuple[str, str], ...] | None:
        """All possible targets when an ambiguous Python re-export (import cycle,
        branched rebind, wildcard, or global/nonlocal write) cannot resolve to
        one exact definition."""
        if cs.SEPARATOR_DOT in call_name:
            return None
        if caller_qn and self._resolve_enclosing_scope(
            call_name, caller_qn, module_qn, cs.SupportedLanguage.PYTHON
        ):
            return None
        entries, entry_unresolved = self._py_ambiguous_entries(
            call_name, module_qn, caller_qn, call_point
        )
        if not entries:
            return None
        candidates: set[str] = set()
        for entry_qn in entries:
            found, _ = self._collect_python_possible_targets(entry_qn)
            candidates.update(found)
        own_def = f"{module_qn}{cs.SEPARATOR_DOT}{call_name}"
        if not candidates or (
            candidates == {own_def} and entries == [own_def] and not entry_unresolved
        ):
            return None
        return tuple((self.function_registry[qn], qn) for qn in sorted(candidates))

    @staticmethod
    def _import_site_line(module_sites: Mapping[str, object], key: str) -> int | None:
        site = module_sites.get(key)
        line = site.get(cs.KEY_LINE) if isinstance(site, Mapping) else None
        return line if isinstance(line, int) else None

    def _python_star_after_def(
        self,
        module_qn: str,
        name: str,
        def_line: int,
        module_imports: Mapping[str, str],
        python_stars: PythonStarRules | None,
        visited: frozenset[str],
    ) -> tuple[str | None, bool, bool]:
        sites_map = getattr(self.import_processor, "_import_sites", None)
        module_sites = (
            sites_map.get(module_qn) if isinstance(sites_map, Mapping) else None
        )
        if not isinstance(module_sites, Mapping):
            return None, True, False
        order = (
            python_stars.binding_order.get(module_qn)
            if python_stars is not None
            else None
        )
        hit_cycle = False
        for key, target in _latest_first(module_imports, order):
            if not key.startswith(cs.GLOB_ALL):
                continue
            line = self._import_site_line(module_sites, key)
            if line is None:
                return None, True, hit_cycle
            if line <= def_line:
                continue
            found, shadows, cycle = self._follow_python_star_reexport(
                target, name, python_stars, visited
            )
            hit_cycle = hit_cycle or cycle
            if shadows:
                return found, True, hit_cycle
        return None, False, hit_cycle

    def _python_caller_shadowed_by_wildcard(
        self, module_qn: str, call_name: str
    ) -> bool:
        caller_imports = self._python_module_imports(module_qn)
        if not caller_imports:
            return False
        python_stars = getattr(self.import_processor, "python_star_rules", None)
        order = (
            python_stars.binding_order.get(module_qn)
            if python_stars is not None
            else None
        )
        visited = frozenset({f"{module_qn}{cs.SEPARATOR_DOT}{call_name}"})
        for key, target in _latest_first(caller_imports, order):
            if key == call_name:
                return False
            if not key.startswith(cs.GLOB_ALL):
                continue
            _, shadows, _ = self._follow_python_star_reexport(
                target, call_name, python_stars, visited
            )
            if shadows:
                return True
        return False

    def _py_ast_import_dep_targets(
        self, stmt: ast.Import | ast.ImportFrom, module_qn: str
    ) -> list[str]:
        if isinstance(stmt, ast.Import):
            return [
                self.import_processor._resolve_import_full_name(
                    alias.name, alias.name.split(cs.SEPARATOR_DOT, 1)[0]
                )
                for alias in stmt.names
            ]
        base = self._py_resolve_ast_from_module(stmt, module_qn)
        if not base:
            return []
        targets = [base]
        for alias in stmt.names:
            if alias.name != cs.GLOB_ALL:
                targets.append(f"{base}{cs.SEPARATOR_DOT}{alias.name}")
        return targets

    def _python_module_import_targets(self, module_qn: str) -> list[str]:
        if (parsed := self._python_module_ast(module_qn)) is not None:
            targets: list[str] = []
            for stmt in _py_init_scope_imports(parsed):
                targets.extend(self._py_ast_import_dep_targets(stmt, module_qn))
            return targets
        targets = []
        if module_imports := self._python_module_imports(module_qn):
            targets.extend(module_imports.values())
        rebinds_map = getattr(self.import_processor, "python_import_rebinds", None)
        if isinstance(rebinds_map, Mapping):
            for vals in rebinds_map.get(module_qn, {}).values():
                targets.extend(vals)
        return targets

    @staticmethod
    def _add_python_import_deps(
        module_qn: str,
        target: str,
        module_paths: Mapping[str, object],
        deps: set[str],
    ) -> None:
        prefix = target
        matched_direct = False
        while prefix:
            if prefix in module_paths and prefix != module_qn:
                if not matched_direct or not module_qn.startswith(
                    f"{prefix}{cs.SEPARATOR_DOT}"
                ):
                    deps.add(prefix)
                matched_direct = True
            elif prefix == module_qn and prefix in module_paths:
                matched_direct = True
            prefix, sep, _ = prefix.rpartition(cs.SEPARATOR_DOT)
            if not sep:
                break

    def _python_module_direct_deps(self, module_qn: str) -> frozenset[str]:
        cache = getattr(self, "_py_module_direct_deps_cache", None)
        if isinstance(cache, dict) and module_qn in cache:
            return cache[module_qn]
        module_paths = getattr(self.type_inference, "module_qn_to_file_path", None)
        if not isinstance(module_paths, Mapping) or not module_paths:
            return frozenset()
        found: set[str] = set()
        for target in self._python_module_import_targets(module_qn):
            self._add_python_import_deps(module_qn, target, module_paths, found)
        deps = frozenset(found)
        if isinstance(cache, dict):
            cache[module_qn] = deps
        return deps

    def _python_module_in_import_cycle(self, module_qn: str) -> bool:
        """Whether `module_qn` can reach itself via repository module imports,
        making multi-binding module globals depend on import order."""
        cache = getattr(self, "_py_module_cycle_cache", None)
        if isinstance(cache, dict) and module_qn in cache:
            return cache[module_qn]
        seen: set[str] = set()
        queue = deque(self._python_module_direct_deps(module_qn))
        in_cycle = False
        while queue:
            current = queue.popleft()
            if current == module_qn:
                in_cycle = True
                break
            if current in seen:
                continue
            seen.add(current)
            queue.extend(self._python_module_direct_deps(current))
        if isinstance(cache, dict):
            cache[module_qn] = in_cycle
        return in_cycle

    def _python_caller_overrides_reexport(
        self, module_qn: str, call_name: str, caller_qn: str | None = None
    ) -> bool:
        if self._python_module_path(module_qn) is not None:
            parsed = self._python_module_ast(module_qn)
            if parsed is None:
                return True
            if caller_qn:
                local_state = _py_caller_scope_state(
                    parsed, module_qn, caller_qn, call_name
                )
                if local_state == "import":
                    return False
                if local_state != "none":
                    return True
            state, _, _ = _python_final_module_binding(parsed, call_name)
            if state not in ("import", "none"):
                return True
        return self._python_caller_shadowed_by_wildcard(module_qn, call_name)

    def _python_reexport_target(
        self,
        imported_qn: str,
        call_name: str,
        module_qn: str | None,
        caller_qn: str | None = None,
    ) -> str | None:
        # A named import can address a package's re-export rather than a
        # definition. Follow Python's latest-binding order (including star
        # re-exports) and keep conditional rebinds ambiguous unless every
        # branch reaches the same registered definition.
        if module_qn and self._python_caller_overrides_reexport(
            module_qn, call_name, caller_qn
        ):
            return None
        rebinds_map = getattr(self.import_processor, "python_import_rebinds", None)
        caller_rebinds = (
            rebinds_map.get(module_qn, {}).get(call_name, ())
            if module_qn and isinstance(rebinds_map, Mapping)
            else ()
        )
        candidates = {imported_qn, *caller_rebinds}
        resolved: set[str] = set()
        for candidate in candidates:
            dest = self._follow_python_reexports(candidate)
            if dest is None:
                return None
            resolved.add(dest)
        return next(iter(resolved)) if len(resolved) == 1 else None

    def _python_reexport_hop_allows_import(self, module_qn: str, name: str) -> bool:
        """Whether an unregistered re-export hop leaves `name` bound by a
        top-level import rather than a later assignment, deletion, branch, or
        circular rebinding."""
        if self._python_module_path(module_qn) is None:
            return True
        parsed = self._python_module_ast(module_qn)
        if parsed is None:
            return False
        state, _, binding_count = _python_final_module_binding(parsed, name)
        if state != "import":
            return False
        return not (
            binding_count > 1 and self._python_module_in_import_cycle(module_qn)
        )

    def _resolve_registered_python_binding(
        self,
        imported_qn: str,
        module_qn: str,
        name: str,
        module_imports: Mapping[str, str] | None,
        python_stars: PythonStarRules | None,
        next_visited: frozenset[str],
    ) -> tuple[str | None, bool, bool]:
        """Resolve a registered Python definition when the module is walked as
        a re-export or also imports the name. Returns `(target, decided, cycle)`."""
        has_conflict = bool(
            module_imports
            and (
                name in module_imports
                or any(key.startswith(cs.GLOB_ALL) for key in module_imports)
            )
        )
        if not has_conflict and self._python_module_path(module_qn) is None:
            return imported_qn, True, False
        parsed = self._python_module_ast(module_qn)
        if parsed is None:
            return None, True, False
        state, def_line, binding_count = _python_final_module_binding(parsed, name)
        if binding_count > 1 and self._python_module_in_import_cycle(module_qn):
            return None, True, False
        if state == "def":
            return imported_qn, True, False
        if state == "def_then_star" and module_imports:
            found, shadowed, cycle = self._python_star_after_def(
                module_qn, name, def_line, module_imports, python_stars, next_visited
            )
            return (found if shadowed else imported_qn), True, cycle
        if state == "import":
            return None, False, False
        return None, True, False

    def _resolve_python_hop_binding(
        self,
        imported_qn: str,
        module_qn: str,
        name: str,
        module_imports: Mapping[str, str] | None,
        python_stars: PythonStarRules | None,
        next_visited: frozenset[str],
    ) -> tuple[str | None, bool, bool]:
        if imported_qn in self.function_registry:
            return self._resolve_registered_python_binding(
                imported_qn, module_qn, name, module_imports, python_stars, next_visited
            )
        if not module_imports or not self._python_reexport_hop_allows_import(
            module_qn, name
        ):
            return None, True, False
        return None, False, False

    def _follow_python_star_stmt(
        self,
        stmt: ast.ImportFrom,
        module_qn: str,
        name: str,
        python_stars: PythonStarRules | None,
        next_visited: frozenset[str],
    ) -> tuple[str | None, bool, bool]:
        if not _py_stmt_has_star(stmt):
            return None, False, False
        star_mod = self._py_resolve_ast_from_module(stmt, module_qn)
        if star_mod is None:
            return None, False, False
        return self._follow_python_star_reexport(
            star_mod, name, python_stars, next_visited
        )

    def _walk_python_ast_reexport_imports(
        self,
        parsed: ast.Module,
        module_qn: str,
        name: str,
        python_stars: PythonStarRules | None,
        next_visited: frozenset[str],
    ) -> tuple[str | None, bool]:
        hit_cycle = False
        for stmt in reversed(parsed.body):
            if not isinstance(stmt, ast.Import | ast.ImportFrom):
                continue
            target = self._py_resolve_ast_import_target(stmt, name, module_qn)
            if target is not None:
                found, cycle = self._follow_python_reexports_walk(target, next_visited)
                return found, hit_cycle or cycle
            if not isinstance(stmt, ast.ImportFrom):
                continue
            found, shadows, cycle = self._follow_python_star_stmt(
                stmt, module_qn, name, python_stars, next_visited
            )
            hit_cycle = hit_cycle or cycle
            if shadows:
                return found, hit_cycle
        return None, hit_cycle

    def _walk_python_reexport_imports(
        self,
        module_qn: str,
        name: str,
        module_imports: Mapping[str, str],
        python_stars: PythonStarRules | None,
        next_visited: frozenset[str],
    ) -> tuple[str | None, bool]:
        if parsed := self._python_module_ast(module_qn):
            return self._walk_python_ast_reexport_imports(
                parsed, module_qn, name, python_stars, next_visited
            )
        order = (
            python_stars.binding_order.get(module_qn)
            if python_stars is not None
            else None
        )
        hit_cycle = False
        for key, target in _latest_first(module_imports, order):
            if key == name:
                found, cycle = self._follow_python_named_reexport(
                    module_qn, name, target, next_visited
                )
                return found, hit_cycle or cycle
            if not key.startswith(cs.GLOB_ALL):
                continue
            found, shadows, cycle = self._follow_python_star_reexport(
                target, name, python_stars, next_visited
            )
            hit_cycle = hit_cycle or cycle
            if shadows:
                return found, hit_cycle
        return None, hit_cycle

    def _compute_python_reexport(
        self,
        imported_qn: str,
        module_qn: str,
        name: str,
        next_visited: frozenset[str],
    ) -> tuple[str | None, bool]:
        module_imports = self._python_module_imports(module_qn)
        python_stars = getattr(self.import_processor, "python_star_rules", None)
        target, decided, hit_cycle = self._resolve_python_hop_binding(
            imported_qn, module_qn, name, module_imports, python_stars, next_visited
        )
        if decided or not module_imports:
            return target, hit_cycle
        return self._walk_python_reexport_imports(
            module_qn, name, module_imports, python_stars, next_visited
        )

    def _follow_python_reexports_walk(
        self, imported_qn: str, visited: frozenset[str] = frozenset()
    ) -> tuple[str | None, bool]:
        module_qn, separator, name = imported_qn.rpartition(cs.SEPARATOR_DOT)
        if not separator:
            return (
                imported_qn if imported_qn in self.function_registry else None
            ), False
        if imported_qn in visited:
            return None, True
        cache = getattr(self, "_py_reexport_cache", None)
        if isinstance(cache, dict) and imported_qn in cache:
            return cache[imported_qn], False
        result, hit_cycle = self._compute_python_reexport(
            imported_qn, module_qn, name, visited | {imported_qn}
        )
        if not hit_cycle and isinstance(cache, dict):
            cache[imported_qn] = result
        return result, hit_cycle

    def _follow_python_reexports(
        self, imported_qn: str, visited: frozenset[str] = frozenset()
    ) -> str | None:
        result, _ = self._follow_python_reexports_walk(imported_qn, visited)
        return result

    def _follow_python_named_reexport(
        self,
        module_qn: str,
        name: str,
        target: str,
        visited: frozenset[str],
    ) -> tuple[str | None, bool]:
        rebinds_map = getattr(self.import_processor, "python_import_rebinds", None)
        rebinds = (
            rebinds_map.get(module_qn, {}).get(name, ())
            if isinstance(rebinds_map, Mapping)
            else ()
        )
        resolved: set[str] = set()
        hit_cycle = False
        for candidate in {target, *rebinds}:
            dest, cycle = self._follow_python_reexports_walk(candidate, visited)
            hit_cycle = hit_cycle or cycle
            if dest is None:
                return None, hit_cycle
            resolved.add(dest)
        return (next(iter(resolved)) if len(resolved) == 1 else None), hit_cycle

    def _python_star_export_status(
        self, source: str, name: str, python_stars: PythonStarRules | None
    ) -> str:
        """Classify whether `from source import *` exports `name`:
        `include` (listed in literal `__all__`), `exclude` (omitted by literal
        `__all__` or private with proven-absent `__all__`), `public` (public
        name with proven-absent `__all__`), or `unknown` (dynamic, unreadable,
        or external `__all__`)."""
        if python_stars is not None and source in python_stars.exports:
            return (
                "include"
                if _star_binds(source, name, python_stars.exports)
                else "exclude"
            )
        module_paths = getattr(self.type_inference, "module_qn_to_file_path", None)
        if not isinstance(module_paths, Mapping) or not module_paths:
            return "exclude" if name.startswith(cs.PY_PRIVATE_PREFIX) else "public"
        if source not in module_paths:
            return "unknown"
        parsed = self._python_module_ast(source)
        if parsed is None or _py_module_may_define_dunder_all(parsed):
            return "unknown"
        return "exclude" if name.startswith(cs.PY_PRIVATE_PREFIX) else "public"

    def _compute_python_module_may_bind(
        self,
        source: str,
        name: str,
        target_qn: str,
        python_stars: PythonStarRules | None,
        visited: frozenset[str],
    ) -> tuple[bool, bool]:
        if target_qn in self.function_registry:
            return True, False
        module_imports = self._python_module_imports(source)
        if module_imports and name in module_imports:
            return True, False
        module_paths = getattr(self.type_inference, "module_qn_to_file_path", None)
        if not isinstance(module_paths, Mapping) or not module_paths:
            return False, False
        if source not in module_paths:
            return True, False
        parsed = self._python_module_ast(source)
        if parsed is None or _py_ast_directly_binds_name(parsed, name):
            return True, False
        if not module_imports:
            return False, False
        return self._python_stars_may_bind(
            module_imports, name, python_stars, visited | {target_qn}
        )

    def _python_module_may_bind_walk(
        self,
        source: str,
        name: str,
        python_stars: PythonStarRules | None,
        visited: frozenset[str],
    ) -> tuple[bool, bool]:
        """Whether `source` (with no literal `__all__` excluding `name`) may
        bind `name` directly, transitively via star import, or because its
        source is unavailable. Returns `(may_bind, hit_cycle)`."""
        target_qn = f"{source}{cs.SEPARATOR_DOT}{name}"
        if target_qn in visited:
            return True, True
        cache_key = (source, name)
        cache = getattr(self, "_py_may_bind_cache", None)
        if isinstance(cache, dict) and cache_key in cache:
            return cache[cache_key], False
        may_bind, hit_cycle = self._compute_python_module_may_bind(
            source, name, target_qn, python_stars, visited
        )
        if not hit_cycle and isinstance(cache, dict):
            cache[cache_key] = may_bind
        return may_bind, hit_cycle

    def _python_stars_may_bind(
        self,
        module_imports: Mapping[str, str],
        name: str,
        python_stars: PythonStarRules | None,
        visited: frozenset[str],
    ) -> tuple[bool, bool]:
        hit_cycle = False
        for key, target in module_imports.items():
            if not key.startswith(cs.GLOB_ALL):
                continue
            status = self._python_star_export_status(target, name, python_stars)
            if status == "exclude":
                continue
            if status == "include":
                return True, hit_cycle
            may_bind, cycle = self._python_module_may_bind_walk(
                target, name, python_stars, visited
            )
            if may_bind:
                return True, hit_cycle or cycle
            hit_cycle = hit_cycle or cycle
        return False, hit_cycle

    def _follow_python_star_reexport(
        self,
        source: str,
        name: str,
        python_stars: PythonStarRules | None,
        visited: frozenset[str],
    ) -> tuple[str | None, bool, bool]:
        status = self._python_star_export_status(source, name, python_stars)
        if status == "exclude":
            return None, False, False
        if status == "unknown":
            may_bind, mb_cycle = self._python_module_may_bind_walk(
                source, name, python_stars, visited
            )
            return None, may_bind, mb_cycle
        found, cycle = self._follow_python_reexports_walk(
            f"{source}{cs.SEPARATOR_DOT}{name}", visited
        )
        if found is not None:
            return found, True, cycle
        if status == "include":
            return None, True, cycle
        may_bind, mb_cycle = self._python_module_may_bind_walk(
            source, name, python_stars, visited
        )
        return None, may_bind, cycle or mb_cycle

    def _try_resolve_qualified_call(
        self,
        call_name: str,
        import_map: dict[str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
    ) -> tuple[str, str] | None:
        if language == cs.SupportedLanguage.CSHARP:
            result, decided = self._resolve_csharp_qualified_call(
                call_name, module_qn, local_var_types
            )
            if result is not None:
                return result
            if decided:
                return None
        if cs.SEPARATOR_DOUBLE_COLON in call_name:
            separator = cs.SEPARATOR_DOUBLE_COLON
        elif cs.CHAR_COLON in call_name:
            separator = cs.CHAR_COLON
        elif cs.SEPARATOR_DOT in call_name:
            separator = cs.SEPARATOR_DOT
        else:
            return None

        parts = call_name.split(separator)

        if len(parts) == 2:
            if result := self._resolve_two_part_call(
                parts,
                separator,
                import_map,
                module_qn,
                local_var_types,
                language,
                call_point,
            ):
                return result

        if self._is_self_or_local_attr_call(parts, language, local_var_types):
            return self._resolve_self_attribute_call(
                parts, call_name, import_map, module_qn, local_var_types
            )

        return self._resolve_multi_part_call(
            parts, call_name, import_map, module_qn, local_var_types, language
        )

    @staticmethod
    def _is_self_or_local_attr_call(
        parts: list[str],
        language: cs.SupportedLanguage | None,
        local_var_types: dict[str, str] | None,
    ) -> bool:
        if len(parts) < 3:
            return False
        if parts[0] == cs.KEYWORD_SELF:
            return True
        return (
            language == cs.SupportedLanguage.PYTHON
            and bool(local_var_types)
            and cs.SEPARATOR_DOT.join(parts[:-1]) in (local_var_types or {})
        )

    def _try_resolve_csharp_qualified_call(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> tuple[str, str] | None:
        result, _ = self._resolve_csharp_qualified_call(
            call_name, module_qn, local_var_types
        )
        return result

    def _csharp_dotted_path_shadowed(
        self, call_name: str, local_var_types: dict[str, str] | None
    ) -> bool:
        return bool(
            local_var_types
            and cs.SEPARATOR_DOT in call_name
            and cs.SEPARATOR_DOUBLE_COLON not in call_name
            and not call_name.startswith(f"global{cs.SEPARATOR_DOT}")
            and call_name.split(cs.SEPARATOR_DOT, 1)[0] in local_var_types
        )

    def _resolve_csharp_qualified_call(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> tuple[tuple[str, str] | None, bool]:
        if self._csharp_dotted_path_shadowed(call_name, local_var_types):
            return None, False
        path = call_name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        global_prefix = f"global{cs.SEPARATOR_DOT}"
        is_global = path.startswith(global_prefix)
        if path.startswith(global_prefix):
            path = path[len(global_prefix) :]
        parts = _split_csharp_qualified_path(path)
        if len(parts) < 2 or any(not part for part in parts):
            return None, False

        type_inference = self.type_inference.csharp_type_inference
        for cut in range(len(parts), 0, -1):
            type_path = cs.SEPARATOR_DOT.join(parts[:cut])
            if is_global:
                type_path = f"global{cs.SEPARATOR_DOUBLE_COLON}{type_path}"
            class_qn = type_inference._qualified_type_name_to_qn(type_path, module_qn)
            if class_qn is None:
                continue
            if cut == len(parts):
                return (cs.NodeLabel.CLASS, class_qn), True
            # A namespace-qualified type owns the path even when the member is
            # missing; an unqualified value receiver may still be a field chain.
            return self._csharp_type_member(class_qn, parts[cut:]), True
        if (
            not is_global
            and cs.SEPARATOR_DOUBLE_COLON not in call_name
            and self._csharp_path_starts_with_imported_namespace(parts, module_qn)
        ):
            return None, True
        return None, False

    def _csharp_type_member(
        self, class_qn: str, member_parts: list[str]
    ) -> tuple[str, str] | None:
        # The member a qualified path names on a resolved type: a registered
        # method directly, else a single-segment name inherited from a base.
        member_name = cs.SEPARATOR_DOT.join(member_parts).split(cs.CHAR_ANGLE_OPEN, 1)[
            0
        ]
        method_qn = f"{class_qn}{cs.SEPARATOR_DOT}{member_name}"
        if method_qn in self.function_registry:
            return self.function_registry[method_qn], method_qn
        if cs.SEPARATOR_DOT not in member_name:
            return self._resolve_inherited_method(class_qn, member_name)
        return None

    def _csharp_path_starts_with_imported_namespace(
        self, parts: list[str], module_qn: str
    ) -> bool:
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        namespaces = {
            namespace
            for module_namespaces in self.import_processor._csharp_module_namespaces.values()
            for namespace in module_namespaces
        }
        for cut in range(len(parts), 0, -1):
            prefix = cs.SEPARATOR_DOT.join(parts[:cut])
            local_name, separator, remainder = prefix.partition(cs.SEPARATOR_DOT)
            imported = import_map.get(local_name)
            if imported is None:
                continue
            expanded = f"{imported}{separator}{remainder}" if separator else imported
            if expanded in namespaces:
                return True
        return False

    def _try_python_wildcard_import(
        self,
        call_name: str,
        module_qn: str,
        caller_qn: str | None,
        call_point: int | None,
    ) -> tuple[bool, tuple[str, str] | None]:
        scope_kind, scoped_target = self._py_scope_visible_import(
            module_qn, call_name, caller_qn, call_point
        )
        if scope_kind == "wildcard":
            if scoped_target is not None and scoped_target in self.function_registry:
                self.last_verdict = cs.HeuristicKind.WILDCARD_IMPORT
                return True, (self.function_registry[scoped_target], scoped_target)
            return True, None
        return scope_kind != "fallback", None

    def _try_resolve_wildcard_imports(
        self,
        call_name: str,
        import_map: dict[str, str],
        language: cs.SupportedLanguage | None = None,
        module_qn: str | None = None,
        caller_qn: str | None = None,
        call_point: int | None = None,
    ) -> tuple[str, str] | None:
        map_id = id(import_map)
        if map_id not in self._wildcard_cache:
            self._wildcard_cache[map_id] = (
                [(k, v) for k, v in import_map.items() if k[0] == "*"]
                if import_map
                else []
            )
        wildcards = self._wildcard_cache[map_id]
        if not wildcards:
            return None
        if language == cs.SupportedLanguage.RUST:
            return self._try_rust_globs(call_name, wildcards, module_qn)
        if (
            language == cs.SupportedLanguage.PYTHON
            and module_qn
            and cs.SEPARATOR_DOT not in call_name
        ):
            handled, py_result = self._try_python_wildcard_import(
                call_name, module_qn, caller_qn, call_point
            )
            if handled:
                return py_result
        for _, imported_qn in wildcards:
            if result := self._try_wildcard_qns(call_name, imported_qn):
                self.last_verdict = cs.HeuristicKind.WILDCARD_IMPORT
                return result
        return None

    def _try_rust_globs(
        self,
        call_name: str,
        wildcards: list[tuple[str, str]],
        module_qn: str | None,
    ) -> tuple[str, str] | None:
        # rustc resolves a glob at compile time, as it does a named `use`;
        # only Python's `import *` can hang on a run-time `__all__` (issue
        # #3172). A glob imports only what it can see: under `use hidden::*;`
        # a private `hidden::drop` is not what `drop(v)` calls, the
        # prelude's is, so a function the glob may not see is never certain
        # (PR #3242 review). Two visible providers are an ambiguity rustc
        # rejects, and one whose visibility is unknown may be the second, so
        # neither case is claimed exact.
        hits = self._rust_glob_hits(call_name, wildcards, module_qn)
        if not hits:
            return None
        visible = [hit for hit, sees in hits.items() if sees]
        certain = len(visible) == 1 and None not in hits.values()
        self.last_verdict = (
            cs.EdgeResolution.EXACT if certain else cs.HeuristicKind.WILDCARD_IMPORT
        )
        return (visible or list(hits))[0]

    def _rust_glob_hits(
        self,
        call_name: str,
        wildcards: list[tuple[str, str]],
        module_qn: str | None,
    ) -> dict[tuple[str, str], bool | None]:
        # Everything the globs supply under the name, a globbed module's own
        # members before those it re-exports, each with whether some glob
        # supplying it can see it (None: not known).
        direct: list[tuple[tuple[str, str], str]] = []
        through: list[tuple[tuple[str, str], str]] = []
        for _, imported_qn in wildcards:
            if hit := self._try_wildcard_qns(call_name, imported_qn):
                direct.append((hit, imported_qn))
            elif hit := self._rust_glob_reexport(call_name, imported_qn, module_qn):
                through.append((hit, imported_qn))
        hits: dict[tuple[str, str], bool | None] = {}
        for hit, imported_qn in (*direct, *through):
            if hits.get(hit) is not True:
                hits[hit] = self._rust_glob_sees(hit, imported_qn, module_qn)
        return hits

    def _rust_glob_sees(
        self, hit: tuple[str, str], imported_qn: str, module_qn: str | None
    ) -> bool | None:
        # Plain `pub` reaches every module; any other visibility reaches the
        # subtree of the module it names, counted from the function's own
        # module (`crate`: the whole crate, `super`: the parent's). The
        # globbed module must see the function to hold or re-export it, and
        # the caller's module to import it. Only a function's visibility is
        # recorded: a glob reaching a tuple struct's constructor, private
        # or not, is not known to import it.
        node_type, qn = hit
        if node_type != NodeType.FUNCTION:
            return None
        if (path := self.function_registry.rust_visibility(qn)) is None:
            return True
        root = self.import_processor.rust_visibility_root(
            path, qn.rpartition(cs.SEPARATOR_DOT)[0]
        )
        if root is None:
            return True
        return (
            module_qn is not None
            and self._rust_module_sees(module_qn, root)
            and self._rust_module_sees(imported_qn, root)
        )

    def _rust_glob_reexport(
        self, call_name: str, imported_qn: str, module_qn: str | None
    ) -> tuple[str, str] | None:
        # A globbed module may hold the function only through its own
        # `pub use self::inner::*;` or `pub use inner::helper;`. Types already
        # followed those hops; a function missed them, fell to the
        # project-wide name search and bound a same-named decoy (#3172). The
        # glob is the caller's module's, so a private `use` in the globbed
        # module, which binds its name there alone, is not followed.
        if cs.SEPARATOR_DOUBLE_COLON in imported_qn:
            return None
        target = f"{imported_qn}{cs.SEPARATOR_DOT}{call_name}"
        hit, _unknown = self._follow_rust_scope_item(
            target, {target}, via_glob_from=module_qn
        )
        return hit if hit is not None and hit[0] == NodeType.FUNCTION else None

    def _try_wildcard_qns(
        self, call_name: str, imported_qn: str
    ) -> tuple[str, str] | None:
        potential_qns = []
        if cs.SEPARATOR_DOUBLE_COLON not in imported_qn:
            potential_qns.append(f"{imported_qn}.{call_name}")
        potential_qns.append(f"{imported_qn}{cs.SEPARATOR_DOUBLE_COLON}{call_name}")

        for wildcard_qn in potential_qns:
            if wildcard_qn in self.function_registry:
                logger.debug(
                    "Wildcard-resolved call: {call_name} -> {qn}",
                    call_name=call_name,
                    qn=wildcard_qn,
                )
                return self.function_registry[wildcard_qn], wildcard_qn
        return None

    def _try_resolve_rust_inline_scope(
        self, call_name: str, module_qn: str, caller_qn: str, call_point: int | None
    ) -> tuple[tuple[str, str] | None] | None:
        """Resolve a bare call through the caller's enclosing Rust scopes.

        Probes the caller's OWN body uses first (kept in a separate map:
        `mod run` and `fn run` occupy different Rust namespaces but share
        one qn string, so the module-keyed map must never answer for the
        function itself), then walks the enclosing inline modules down to
        the file module, checking each scope's own items, the caller's
        weak entries (its enclosing mod's use fanned out per function, in
        case the mod's shared key was arbitrated to a twin), and the
        scope's import map. An item declared by a block the call sits
        inside outranks the body use and every one of those scopes, and
        binds by SPAN: the block item and a same-named item at module
        level both register flat in one module, so a name lookup would
        answer with whichever of them took the natural qn (issue #1026).
        Initializer-block uses are served earlier, by
        the site-gated probe in _resolve_function_call. Returns a 1-tuple
        so a deliberate drop (the scope imports the name from OUTSIDE the
        indexed first-party graph) is distinguishable from "no scope
        claims it".
        """
        if cs.SEPARATOR_DOT in call_name or cs.SEPARATOR_DOUBLE_COLON in call_name:
            return None
        # Body imports are keyed by the registered function, even when a
        # path-qualified impl attaches it to a type in a different module.
        target = self.import_processor.rust_fn_scope_imports.get(caller_qn, {}).get(
            call_name
        )
        if target is None:
            if not caller_qn.startswith(f"{module_qn}{cs.SEPARATOR_DOT}"):
                return None
            local, target = self._rust_walk_enclosing_scopes(
                call_name, module_qn, caller_qn, call_point
            )
            if local is not None:
                return (local,)
        if target is None:
            return None
        return (self._follow_rust_scope_target(target),)

    def _rust_walk_enclosing_scopes(
        self, call_name: str, module_qn: str, caller_qn: str, call_point: int | None
    ) -> tuple[tuple[str, str] | None, str | None]:
        """Walk the caller's inline mods outwards for an item or an import.

        Returns (resolved item, import target): the first scope owning the
        name as its own item answers outright, otherwise the innermost
        binding found on the way out is handed back for following.
        """
        import_mapping = self.import_processor.import_mapping
        weak = self.import_processor.rust_fn_scope_mod_imports.get(caller_qn, {}).get(
            call_name
        )
        scope = caller_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        while len(scope) > len(module_qn):
            # The scope segment may be an impl target whose method a
            # bare path can never name (issue #1011). A block-local item
            # that took the scope's flat qn answers to that name too, and
            # is out of scope wherever its block is not (issue #1061).
            if (
                local := self._scope_candidate(
                    scope, call_name, cs.SupportedLanguage.RUST
                )
            ) and not self._rust_block_item_hidden(local[1], module_qn, call_point):
                return local, None
            raw = import_mapping.get(scope, {}).get(call_name)
            target = weak if weak is not None else raw
            if target == cs.RUST_UNRESOLVABLE_QN:
                # An inner unrepresentable #[path] import still OWNS the
                # imported name and shadows any outer same-named item, so it
                # is a deliberate drop: stop the walk and hand the sentinel
                # back rather than letting an outer binding answer (#1082).
                return None, target
            if target is not None:
                return None, target
            scope = scope.rsplit(cs.SEPARATOR_DOT, 1)[0]
        return None, None

    def _rust_block_item_hidden(
        self, qn: str, module_qn: str, call_point: int | None
    ) -> bool:
        """Is `qn` a Rust block-local item this call site sits outside of?

        A site with no recorded position cannot be placed against the
        block's span. Flow and taint passes resolve that way, so an
        unplaceable site keeps the item reachable rather than losing the
        edge outright.
        """
        if call_point is None or qn not in self.import_processor.rust_block_item_qns:
            return False
        return not any(
            start <= call_point < end and qn in items.values()
            for start, end, items in self.import_processor.rust_block_items.get(
                module_qn, ()
            )
        )

    def _rust_block_item_at(
        self, module_qn: str, name: str, call_point: int | None
    ) -> str | None:
        """The item `name` binds to in the innermost block holding this site.

        Innermost wins: nested blocks may each declare the name, and only
        the tightest one is in scope where the call is written. Keyed by
        FILE, not by caller: a fn declared inside the block is inside the
        block, so its own body binds the block's items too.
        """
        return rs_utils.block_item_at(
            self.import_processor.rust_block_items.get(module_qn, ()),
            self.function_registry,
            name,
            call_point,
        )

    def _try_resolve_rust_module_qualified(
        self, call_name: str, module_qn: str, caller_qn: str | None
    ) -> tuple[tuple[str, str] | None, bool]:
        """Bind `module::item` inside the named module, or drop.

        Returns (result, decided). Undecided (False) means the path names
        no first-party module here and the ordinary fallbacks apply: a
        registered type's associated call, or an external path such as
        std::mem::replace. Decided with None means the module is real but
        holds no such item, so the edge is dropped rather than rebound by
        bare name.

        The first segment binds where Rust binds it: the caller's inner
        scopes first (an inline mod's own child module or use shadows the
        file's), then the file module's use (at most one binding per
        scope is legal, E0255/E0428), then the file's own submodule tree
        via the same relative-path machinery its use declarations resolve
        through (entry files attach submodules beside themselves via the
        declaring scan; other files nest them). A use binding the segment
        to a path outside the indexed project decides a drop when the
        path's head is a standard-library crate (external by
        construction) and stops the probe undecided otherwise: the name
        is spoken for either way, so the module tree must not claim it.
        """
        parts = call_name.split(cs.SEPARATOR_DOUBLE_COLON)
        object_path, item = parts[:-1], parts[-1]
        if not item or not all(object_path):
            return None, False
        head = object_path[0]
        if head in (cs.RUST_CRATE_KEYWORD, cs.KEYWORD_SELF, cs.KEYWORD_SUPER):
            return self._resolve_rust_prefixed_path(
                object_path, item, module_qn, caller_qn
            )
        # A module the caller bound with `use path::{self}` is a module, full
        # stop: decide through it before the type probe below, whose
        # name-based resolution would otherwise answer with a same-named
        # value and abandon the path (issue #1054).
        if binding := self._rust_self_module_head(head, module_qn, caller_qn):
            mapped, scope = binding
            return self._decide_rust_module_item(mapped, object_path[1:], item, scope)
        # A registered type as the first segment is an associated-function
        # call, owned by the class-resolution paths.
        if self._resolve_class_name(head, module_qn):
            return None, False
        if (
            fn_glob_head := self._rust_fn_glob_module_head(head, module_qn, caller_qn)
        ) is not None:
            return self._decide_rust_local_head(fn_glob_head, object_path[1:], item)
        for scope in self._rust_enclosing_scopes(module_qn, caller_qn):
            if (
                decided := self._decide_rust_enclosing_scope(
                    scope, head, object_path, item
                )
            ) is not None:
                return decided
        if mapped := self.import_processor.import_mapping.get(module_qn, {}).get(head):
            return self._decide_rust_module_item(
                mapped, object_path[1:], item, module_qn
            )
        return self._decide_rust_relative_or_library(
            head, object_path, item, module_qn, caller_qn
        )

    def _decide_rust_enclosing_scope(
        self,
        scope: str,
        head: str,
        object_path: list[str],
        item: str,
    ) -> tuple[tuple[str, str] | None, bool] | None:
        import_mapping = self.import_processor.import_mapping
        base = cs.SEPARATOR_DOT.join([scope, *object_path])
        target = f"{base}{cs.SEPARATOR_DOT}{item}"
        if (hit := self.function_registry.get(target)) is not None:
            return (hit, target), True
        if base in import_mapping:
            # The scope's own child module holds the item only via
            # re-exports; it still shadows every outer same-named
            # module, so the decision is made HERE.
            return self._decide_rust_base(base, item)
        if mapped := import_mapping.get(scope, {}).get(head):
            return self._decide_rust_module_item(mapped, object_path[1:], item, scope)
        child_head = f"{scope}{cs.SEPARATOR_DOT}{head}"
        if self._rust_is_known_module(child_head):
            return self._decide_rust_local_head(child_head, object_path[1:], item)
        if (scope_map := import_mapping.get(scope)) and (
            glob_head := self._rust_glob_module_in_map(
                scope_map, scope, head, set(), frozenset({scope})
            )
        ) is not None:
            return self._decide_rust_local_head(glob_head, object_path[1:], item)
        return None

    def _decide_rust_relative_or_library(
        self,
        head: str,
        object_path: list[str],
        item: str,
        module_qn: str,
        caller_qn: str | None,
    ) -> tuple[tuple[str, str] | None, bool]:
        base = self.import_processor._rust_resolve_relative(
            module_qn, list(object_path), module_qn
        )
        result, decided = self._decide_rust_base(base, item)
        if decided:
            return result, True
        # A local module claiming the head shadows any Cargo library with the
        # same name, even when an intermediate alias leaves the direct path
        # undecided (CodeRabbit, PR #4094). Walk intermediate module aliases
        # inside that local head rather than falling back to the Cargo library.
        if (
            local_head := self._rust_local_module_head(head, module_qn, caller_qn)
            or self._rust_module_glob_head(head, module_qn)
        ) is not None:
            return self._decide_rust_local_head(local_head, object_path[1:], item)
        # Only after the local module and use probes can the head name
        # a Cargo library. Apply the same dependency and lib-name rules
        # as a use path, including a package's own tests and examples.
        path = cs.SEPARATOR_DOUBLE_COLON.join(object_path)
        library = self.import_processor._rewrite_rust_local_use_path(path, module_qn)
        if library != path:
            return self._decide_rust_base(library, item)
        return None, False

    def _rust_is_known_module(self, qn: str) -> bool:
        return (
            qn in self.declared_module_qns
            or qn in self.type_inference.module_qn_to_file_path
            or qn in self.import_processor.import_mapping
        )

    def _rust_local_module_head(
        self, head: str, module_qn: str, caller_qn: str | None
    ) -> str | None:
        for scope in self._rust_enclosing_scopes(module_qn, caller_qn):
            candidate = f"{scope}{cs.SEPARATOR_DOT}{head}"
            if self._rust_is_known_module(candidate):
                return candidate
        head_qn = self.import_processor._rust_resolve_relative(
            module_qn, [head], module_qn
        )
        if head_qn == cs.RUST_UNRESOLVABLE_QN or self._rust_is_known_module(head_qn):
            return head_qn
        return None

    def _rust_fn_effective_scope(self, module_qn: str, caller_qn: str | None) -> str:
        if caller_qn and (recorded := self.rust_function_modules.get(caller_qn)):
            return recorded
        enclosing = self._rust_enclosing_mod_scopes(module_qn, caller_qn)
        return enclosing[0] if enclosing else module_qn

    def _rust_fn_glob_module_head(
        self, head: str, module_qn: str, caller_qn: str | None
    ) -> str | None:
        fn_map = (
            self.import_processor.rust_fn_scope_imports.get(caller_qn)
            if caller_qn
            else None
        )
        if not fn_map or head in fn_map:
            return None
        fn_scope = self._rust_fn_effective_scope(module_qn, caller_qn)
        return self._rust_glob_module_in_map(
            fn_map, fn_scope, head, set(), frozenset({fn_scope})
        )

    def _rust_module_glob_head(self, head: str, module_qn: str) -> str | None:
        scope_map = self.import_processor.import_mapping.get(module_qn)
        if not scope_map:
            return None
        return self._rust_glob_module_in_map(
            scope_map, module_qn, head, set(), frozenset({module_qn})
        )

    def _rust_glob_module_in_map(
        self,
        scope_map: dict[str, str],
        scope: str,
        head: str,
        seen: set[tuple[str, frozenset[str]]],
        importers: frozenset[str],
    ) -> str | None:
        hidden_in_scope = self._rust_glob_hidden_names(scope, importers)
        next_importers = importers | {scope}
        for key, value in scope_map.items():
            if not key.startswith(cs.RS_WILDCARD_PREFIX) or key in hidden_in_scope:
                continue
            base = self._rust_local_qn(value, scope)
            if base is None or base in next_importers:
                continue
            visit = (base, next_importers)
            if visit in seen:
                continue
            seen.add(visit)
            if (
                found := self._rust_glob_module_from_base(
                    base, head, seen, next_importers
                )
            ) is not None:
                return found
        return None

    def _rust_direct_child_module(self, base: str, head: str) -> str | None:
        child = f"{base}{cs.SEPARATOR_DOT}{head}"
        if self._rust_is_known_module(child):
            return child
        relative = self.import_processor._rust_resolve_relative(base, [head], base)
        if relative != cs.RUST_UNRESOLVABLE_QN and self._rust_is_known_module(relative):
            return relative
        return None

    def _rust_mod_visible_to_glob(
        self, base: str, head: str, importers: frozenset[str]
    ) -> bool:
        restricted = self.import_processor.rust_restricted_mod_names.get(base)
        if not restricted or (root := restricted.get(head)) is None:
            return True
        return all(self._rust_module_sees(imp, root) for imp in importers)

    def _rust_glob_hidden_names(
        self, owner: str, importers: frozenset[str]
    ) -> Collection[str]:
        restricted = self.import_processor.rust_restricted_use_names.get(owner)
        if not restricted:
            return frozenset()
        other_importers = [imp for imp in importers if imp != owner]
        if not other_importers:
            return frozenset()
        return frozenset(
            name
            for name, root in restricted.items()
            if any(not self._rust_module_sees(imp, root) for imp in other_importers)
        )

    def _rust_glob_module_from_base(
        self,
        base: str,
        head: str,
        seen: set[tuple[str, frozenset[str]]],
        importers: frozenset[str],
    ) -> str | None:
        if (child := self._rust_direct_child_module(base, head)) is not None:
            if self._rust_mod_visible_to_glob(base, head, importers):
                return child
            return None
        if head in self._rust_glob_hidden_names(base, importers):
            return None
        if (found := self._rust_scope_module(base, head)) is not None:
            return found
        nested_map = self.import_processor.import_mapping.get(base)
        if not nested_map:
            return None
        return self._rust_glob_module_in_map(nested_map, base, head, seen, importers)

    def _decide_rust_local_head(
        self, head_qn: str, rest: list[str], item: str
    ) -> tuple[tuple[str, str] | None, bool]:
        if head_qn == cs.RUST_UNRESOLVABLE_QN:
            return None, True
        current: str | None = head_qn
        for segment in rest:
            if current is None:
                return None, False
            current = self._rust_scope_module(current, segment)
        if current is None:
            return None, False
        return self._decide_rust_base(current, item)

    def _rust_self_module_head(
        self, head: str, module_qn: str, caller_qn: str | None
    ) -> tuple[str, str] | None:
        # A `use path::{self}` binding names a MODULE outright, so it answers
        # a qualified `head::item` even when the shared import map's one slot
        # went to a value of the same name, which Rust's separate namespaces
        # allow (issue #1054). Innermost scope first, like every other Rust
        # name lookup here.
        self_modules = self.import_processor.rust_self_module_imports
        for scope in (*self._rust_enclosing_scopes(module_qn, caller_qn), module_qn):
            if mapped := self_modules.get(scope, {}).get(head):
                return mapped, scope
        return None

    def _resolve_rust_prefixed_path(
        self,
        object_path: list[str],
        item: str,
        module_qn: str,
        caller_qn: str | None,
    ) -> tuple[tuple[str, str] | None, bool]:
        # crate:: is chain-independent; self::/super:: count from the caller's
        # enclosing MOD chain, which qn space cannot reconstruct -- an inline
        # mod and an impl block are both a bare segment. The ingest pass walked
        # the AST and recorded the answer, so read it (issue #1086). Without a
        # record (a rehydrated definition, a body-local fn), an impl block
        # still resolves from the file module exactly like a free function
        # (issue #1093); only a genuine declared mod chain declines, letting
        # the ordinary fallbacks keep their weaker but safe answer.
        effective_module = module_qn
        if object_path[0] != cs.RUST_CRATE_KEYWORD:
            recorded = self.rust_function_modules.get(caller_qn) if caller_qn else None
            if recorded is not None:
                effective_module = recorded
            elif self._rust_enclosing_mod_scopes(module_qn, caller_qn):
                return None, False
        base = self.import_processor._rewrite_rust_local_use_path(
            cs.SEPARATOR_DOUBLE_COLON.join(object_path), effective_module
        )
        if base == cs.RUST_UNRESOLVABLE_QN:
            # The path names a module backed by a file the qn scheme cannot
            # key (an unrepresentable #[path]): it has no referent, so drop it
            # rather than let a weaker fallback bind a name-derived shadow
            # file that merely sits where the name points (issue #1082).
            return None, True
        if cs.SEPARATOR_DOUBLE_COLON in base:
            return None, False
        return self._decide_rust_base(base, item)

    def _rust_enclosing_scopes(
        self, module_qn: str, caller_qn: str | None
    ) -> list[str]:
        # The caller's qn scopes strictly between it and the file module,
        # innermost first (inline mod chains; impl targets appear too,
        # harmlessly, since mod-level use storage keys mirror them).
        if not caller_qn or not caller_qn.startswith(f"{module_qn}{cs.SEPARATOR_DOT}"):
            return []
        scopes = []
        scope = caller_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        while len(scope) > len(module_qn):
            scopes.append(scope)
            scope = scope.rsplit(cs.SEPARATOR_DOT, 1)[0]
        return scopes

    def _rust_enclosing_mod_scopes(
        self, module_qn: str, caller_qn: str | None
    ) -> list[str]:
        """Enclosing scopes that are inline `mod` blocks, not impl targets.

        `_rust_enclosing_scopes` deliberately keeps impl targets, whose use
        storage keys mirror mod scopes. A `super::` path cares which is which:
        an impl block adds no module level, so a method's `super::` counts
        from the file module's parent, while an inline mod's does not.

        Membership of the ingested inline-mod set is what decides it. Asking
        the type registry instead only proves a scope is NOT a registered
        type, which an impl target on a primitive or an unindexed foreign type
        also is not (`impl Trait for u8`), so that test silently read those
        impl blocks as modules and left `super::` one level short.
        """
        return [
            scope
            for scope in self._rust_enclosing_scopes(module_qn, caller_qn)
            if scope in self.declared_module_qns
        ]

    def _rust_scoped_type(
        self, name: str, module_qn: str, caller_qn: str | None
    ) -> str | None:
        """What a bare Rust type name binds to in the caller's inner scopes.

        Innermost first, in the order `_rust_walk_enclosing_scopes` reads a
        bare call: the caller's own body `use`, then each scope between it
        and the file module, where a type the scope defines outranks the
        scope's `use`. A registered qn is the first-party type; any other
        string is a provably external path (or an unrepresentable module)
        that speaks for the name, so no first-party type may answer. None
        when no inner scope binds the name to a type: the file's own
        bindings then decide, as they always did.
        """
        if not caller_qn:
            return None
        effective = self.rust_function_modules.get(caller_qn, module_qn)
        fn_scope = self.import_processor.rust_fn_scope_imports.get(caller_qn, {})
        target = fn_scope.get(name)
        if target is not None:
            return self._rust_scoped_use_type(target, effective, module_qn)
        return self._rust_enclosing_scope_type(name, module_qn, caller_qn, effective)

    def _rust_enclosing_scope_type(
        self, name: str, module_qn: str, caller_qn: str, effective: str
    ) -> str | None:
        """Bind `name` in the scopes between the caller and its file module.

        Innermost first, a type the scope defines outranks the scope's
        `use`. The weak binding (an impure inline mod's own `use` fanned out
        to the functions its block declares) has mod-level precedence: it
        answers once the innermost scope defines no such type, read from
        the caller's effective module rather than that scope.
        """
        imports = self.import_processor
        weak = imports.rust_fn_scope_mod_imports.get(caller_qn, {}).get(name)
        for scope in self._rust_enclosing_scopes(module_qn, caller_qn):
            local = f"{scope}{cs.SEPARATOR_DOT}{name}"
            if self.function_registry.get(local) in _RS_TYPE_NODE_TYPES:
                return local
            if weak is not None:
                return self._rust_scoped_use_type(weak, effective, module_qn)
            raw = imports.import_mapping.get(scope, {}).get(name)
            if raw is not None:
                return self._rust_scoped_use_type(raw, scope, module_qn)
        return None

    def _rust_scoped_use_type(
        self, target: str, owner: str, module_qn: str
    ) -> str | None:
        """The type an inner scope's `use` target names, read from `owner`.

        An unrepresentable module and a provably external path speak for
        the name as they are; a first-party path counts only when it lands
        on a type.
        """
        if target == cs.RUST_UNRESOLVABLE_QN:
            return target
        resolved = self._rust_local_qn(target, owner)
        if resolved is None:
            return target if self._rust_path_is_external(target, module_qn) else None
        hit = self._follow_rust_scope_target(resolved)
        return hit[1] if hit is not None and hit[0] in _RS_TYPE_NODE_TYPES else None

    def _rust_path_is_external(self, path: str, module_qn: str) -> bool:
        """Whether a raw Rust `use` path provably names an item outside the repo.

        Its head must be a toolchain crate, or a dependency the importing
        package's manifest fetches from outside the repo that is no crate
        the repo itself holds, directly or through the file's import of the
        head (`use std::io;` then `io::Result`). Any other raw head may
        still be first-party in a layout the import half does not rewrite,
        so it proves nothing.
        """
        if (
            cs.SEPARATOR_DOT in path
            or self._module_language(module_qn) != cs.SupportedLanguage.RUST
        ):
            return False
        head = path.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
        if self._rust_crate_is_external(head, module_qn):
            return True
        mapped = self.import_processor.import_mapping.get(module_qn, {}).get(head)
        return (
            mapped is not None
            and cs.SEPARATOR_DOT not in mapped
            and self._rust_crate_is_external(
                mapped.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0], module_qn
            )
        )

    def _rust_crate_is_external(self, crate: str, module_qn: str) -> bool:
        return self.import_processor.rust_crate_is_external(crate, module_qn)

    def _rust_file_use_is_external(self, name: str, module_qn: str) -> bool:
        target = self.import_processor.import_mapping.get(module_qn, {}).get(name)
        return target is not None and self._rust_path_is_external(target, module_qn)

    def _decide_rust_module_item(
        self, mapped: str, rest: list[str], item: str, owner: str
    ) -> tuple[tuple[str, str] | None, bool]:
        if mapped == cs.RUST_UNRESOLVABLE_QN:
            # A name imported from an unrepresentable #[path] module has no
            # referent: decided drop so no fallback binds a name-derived
            # shadow file (issue #1082).
            return None, True
        resolved = self._rust_local_qn(mapped, owner)
        if resolved is None:
            head = mapped.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
            if head in cs.RS_STDLIB_CRATES or (
                self.import_processor.rust_head_is_external_dep(head, owner)
            ):
                # A standard-library head, or one the importer's own
                # manifest binds outside the repo (a registry version),
                # is external by construction: the name is spoken for,
                # so neither the module tree nor the trie may claim it
                # for a same-named first-party sibling (issue #1033).
                return None, True
            # Any other unresolved head may still be first-party in a
            # layout the import half does not cover (a nested workspace
            # root, a path dependency without a workspace, a #[path]
            # module): stay undecided so the ordinary fallbacks keep
            # their edges.
            return None, False
        return self._decide_rust_base(cs.SEPARATOR_DOT.join([resolved, *rest]), item)

    def _decide_rust_base(
        self, base: str, item: str
    ) -> tuple[tuple[str, str] | None, bool]:
        target = f"{base}{cs.SEPARATOR_DOT}{item}"
        result, unknown = self._follow_rust_scope_item(target, {target})
        if result is not None:
            return result, True
        if unknown:
            # A glob re-export whose base we cannot index may supply the
            # item; never a decided drop.
            return None, False
        if (
            base in self.type_inference.module_qn_to_file_path
            or base in self.import_processor.import_mapping
        ):
            return None, True
        return None, False

    def _rust_local_qn(self, value: str, owner: str) -> str | None:
        """A use-mapping value as a project qn, or None when external.

        crate::/super::/self:: values were rewritten to dotted qns at
        parse time, so a value still holding :: (or a single bare name)
        is a Rust 2018 uniform path: it binds locally when its head
        names a module in the owning scope (`use pool::connect;` beside
        `mod pool;`), else it names an external crate.
        """
        if cs.SEPARATOR_DOUBLE_COLON not in value and cs.SEPARATOR_DOT in value:
            return value
        segments = value.split(cs.SEPARATOR_DOUBLE_COLON)
        head_qn = self.import_processor._rust_resolve_relative(
            owner, segments[:1], owner
        )
        if (
            head_qn in self.type_inference.module_qn_to_file_path
            or head_qn in self.import_processor.import_mapping
        ):
            return self.import_processor._rust_resolve_relative(owner, segments, owner)
        return None

    def _rust_fn_visible_to(self, target_type: str, qn: str, viewer: str) -> bool:
        if target_type != NodeType.FUNCTION:
            return True
        if (path := self.function_registry.rust_visibility(qn)) is None:
            return True
        root = self.import_processor.rust_visibility_root(
            path, qn.rpartition(cs.SEPARATOR_DOT)[0]
        )
        return root is None or self._rust_module_sees(viewer, root)

    def _follow_rust_scope_target(self, target: str) -> tuple[str, str] | None:
        return self._follow_rust_scope_item(target, {target})[0]

    def _follow_rust_scope_item(
        self,
        target: str,
        seen: set[str],
        via_glob_from: str | None = None,
        glob_viewers: tuple[str, ...] = (),
    ) -> tuple[tuple[str, str] | None, bool]:
        """Chase a candidate qn through re-export hops to a registered fn.

        A module's `pub use` maps the name to the re-exporting module's
        qn, not the defining one; hop through that module's own import
        map before concluding the target is outside the graph. Named
        hops win; failing those, each glob re-export (`pub use m::*;`)
        is expanded when its base is indexable. The second element is
        True when an unindexable glob base was met: the item may live
        behind it, so the caller must not turn the miss into a decided
        drop.

        `via_glob_from` is the module whose glob reached this candidate. A
        private `use` in the glob's base binds its name for the base and
        the modules below it alone, and shadows the base's own globs for
        that name, so a glob written anywhere else gets nothing under it.
        """
        result, unknown, _ctx_dep = self._follow_rust_scope_walk(
            target, seen, via_glob_from, glob_viewers, {}
        )
        return result, unknown

    @staticmethod
    def _finish_rust_miss(
        dead: dict[str, bool],
        chain: list[str],
        unknown: bool,
        context_dependent: bool,
    ) -> tuple[tuple[str, str] | None, bool, bool]:
        if not context_dependent:
            for qn in chain:
                dead[qn] = unknown
        return None, unknown, context_dependent

    def _check_rust_target_visibility(
        self, target_type: str, target: str, glob_viewers: tuple[str, ...]
    ) -> tuple[tuple[str, str] | None, bool, bool]:
        if any(
            not self._rust_fn_visible_to(target_type, target, viewer)
            for viewer in glob_viewers
        ):
            return None, False, True
        return (target_type, target), False, False

    def _rust_named_hop_target(
        self,
        owner: str,
        item: str,
        hop: str,
        hidden: Collection[str],
        branch_seen: set[str],
    ) -> tuple[str | None, bool]:
        if item in hidden:
            return None, True
        resolved = self._rust_local_qn(hop, owner)
        if resolved is None:
            return None, False
        if resolved in branch_seen:
            return None, True
        return resolved, False

    def _rust_crate_alias_hop(self, owner: str, item: str) -> str | None:
        # A re-export may name the crate itself, as in
        # `pub extern crate grep_regex as regex`. Follow that hop before
        # looking up `regex::RegexMatcher` at the crate root.
        imports = self.import_processor.import_mapping
        parent, _, alias = owner.rpartition(cs.SEPARATOR_DOT)
        module = imports.get(parent, {}).get(alias)
        if not module or module not in imports:
            # `loom::sync::Mutex` where `loom` has its `sync` by `pub use
            # self::std::*;`: the parent's globs lead to the module.
            module = self._rust_module_glob_head(alias, parent)
        return f"{module}{cs.SEPARATOR_DOT}{item}" if module else None

    def _follow_rust_scope_walk(
        self,
        target: str,
        seen: set[str],
        via_glob_from: str | None,
        glob_viewers: tuple[str, ...],
        dead: dict[str, bool],
    ) -> tuple[tuple[str, str] | None, bool, bool]:
        branch_seen = set(seen)
        chain: list[str] = []
        while True:
            if target in dead:
                return self._finish_rust_miss(dead, chain, dead[target], False)
            if (target_type := self.function_registry.get(target)) is not None:
                return self._check_rust_target_visibility(
                    target_type, target, glob_viewers
                )
            chain.append(target)
            owner, _, item = target.rpartition(cs.SEPARATOR_DOT)
            owner_map = self.import_processor.import_mapping.get(owner)
            if not owner_map:
                resolved = self._rust_crate_alias_hop(owner, item)
                ctx_dep = resolved is not None
                resolved = _unseen(resolved, branch_seen)
            elif (hop := owner_map.get(item)) is not None:
                hidden = self._rust_names_hidden_from_glob(owner, via_glob_from)
                resolved, ctx_dep = self._rust_named_hop_target(
                    owner, item, hop, hidden, branch_seen
                )
                # A named `use` is a path the source spells out, which rustc
                # already checked is visible where it is written.
                via_glob_from = None
            else:
                hidden = self._rust_names_hidden_from_glob(owner, via_glob_from)
                result, unknown, ctx_dep = self._expand_rust_glob_hops(
                    (owner, item), branch_seen, hidden, glob_viewers, dead
                )
                if result is not None:
                    return result, False, False
                return self._finish_rust_miss(dead, chain, unknown, ctx_dep)
            if resolved is None:
                return self._finish_rust_miss(dead, chain, False, ctx_dep)
            branch_seen.add(resolved)
            target = resolved

    def _rust_names_hidden_from_glob(
        self, owner: str, via_glob_from: str | None
    ) -> Collection[str]:
        # The names `owner` binds by a `use` whose visibility does not reach
        # the module whose glob reached `owner`.
        if via_glob_from is None:
            return frozenset()
        restricted = self.import_processor.rust_restricted_use_names.get(owner)
        if not restricted:
            return frozenset()
        return frozenset(
            name
            for name, root in restricted.items()
            if not self._rust_module_sees(via_glob_from, root)
        )

    def _rust_module_sees(self, module_qn: str, root: str) -> bool:
        # An item visible within `root` is visible to it and every module
        # below it. A crate entry file (lib.rs, main.rs) is the parent of
        # the modules beside it, which its own qn does not prefix, so its
        # directory stands in for it there; but another crate's entry beside
        # it (main.rs beside lib.rs) and a binary under src/bin/ are crates
        # of their own, which see none of it (#2599 review).
        if module_qn == root or module_qn.startswith(f"{root}{cs.SEPARATOR_DOT}"):
            return True
        parent, _, stem = root.rpartition(cs.SEPARATOR_DOT)
        if stem not in cs.RS_ENTRY_STEMS or not module_qn.startswith(
            f"{parent}{cs.SEPARATOR_DOT}"
        ):
            return False
        head = module_qn[len(parent) + 1 :].split(cs.SEPARATOR_DOT, 1)[0]
        return head not in cs.RS_ENTRY_STEMS and head != cs.RS_BIN_DIR

    def _expand_rust_glob_hops(
        self,
        owner_item: tuple[str, str],
        seen: set[str],
        hidden: Collection[str],
        glob_viewers: tuple[str, ...],
        dead: dict[str, bool],
    ) -> tuple[tuple[str, str] | None, bool, bool]:
        owner, item = owner_item
        owner_map = self.import_processor.import_mapping[owner]
        unknown = False
        context_dependent = False
        next_viewers = (*glob_viewers, owner)
        for key, value in owner_map.items():
            if not key.startswith(cs.RS_WILDCARD_PREFIX):
                continue
            if key in hidden:
                context_dependent = True
                continue
            resolved = self._rust_local_qn(value, owner)
            if resolved is None:
                unknown = True
                continue
            candidate = f"{resolved}{cs.SEPARATOR_DOT}{item}"
            if candidate in seen:
                context_dependent = True
                continue
            result, sub_unknown, sub_ctx = self._follow_rust_scope_walk(
                candidate,
                seen | {candidate},
                owner,
                next_viewers,
                dead,
            )
            if result is not None:
                return result, False, False
            unknown = unknown or sub_unknown
            context_dependent = context_dependent or sub_ctx
        return None, unknown, context_dependent

    def _rust_block_import_at(
        self, module_qn: str, name: str, call_point: int | None
    ) -> tuple[str, bool] | None:
        """The innermost initializer-block use serving `name` at this site.

        Returns (resolved target, defers_to_fn), or None when no block
        serves it: the site lies outside every block span, a nested mod
        boundary intervenes (its members never see the block's use), or
        a containing nested block declares the name as its own direct
        item (the local item wins; the ordinary scope probes find it
        unless the enclosing fn's own body use shadows it there, issue
        #1026).
        defers_to_fn marks a site inside a nested fn, whose own body
        uses outrank the block's while a use-less fn still inherits it
        (rustc-verified).
        """
        if call_point is None:
            return None
        blocks = self.import_processor.rust_block_scope_imports.get(module_qn)
        if not blocks:
            return None
        best_size: int | None = None
        result: tuple[str, bool] | None = None
        for block in blocks:
            if not self._rust_block_serves_site(block, name, call_point):
                continue
            start, end, imports, _mod_holes, fn_holes, _item_scopes = block
            size = end - start
            if best_size is None or size < best_size:
                best_size = size
                result = (
                    imports[name],
                    any(s <= call_point < e for s, e in fn_holes),
                )
        return result

    @staticmethod
    def _rust_block_serves_site(
        block: _RustBlockScope, name: str, call_point: int
    ) -> bool:
        start, end, imports, mod_holes, _fn_holes, item_scopes = block
        if not (start <= call_point < end) or name not in imports:
            return False
        if any(s <= call_point < e for s, e in mod_holes):
            return False
        return not any(
            s <= call_point < e and name in items for s, e, items in item_scopes
        )

    def _try_resolve_same_module(
        self, call_name: str, module_qn: str, call_point: int | None = None
    ) -> tuple[str, str] | None:
        same_module_func_qn = f"{module_qn}.{call_name}"
        if self._rust_block_item_hidden(same_module_func_qn, module_qn, call_point):
            # A Rust block-local item that took the module's own flat qn.
            # It is in scope for its block alone (issue #1061).
            return None
        if self._name_hidden_in_body(same_module_func_qn):
            # A JS/TS function expression flattened to the module's qn; its
            # name is in scope inside its own body alone (issue #2402).
            return None
        if same_module_func_qn in self.function_registry:
            if self._only_object_members(same_module_func_qn):
                # An object literal's function value flattened to the
                # module's qn; the module never binds its key (issue #2435).
                return None
            logger.debug(
                "Same-module resolution: {call_name} -> {qn}",
                call_name=call_name,
                qn=same_module_func_qn,
            )
            return self.function_registry[same_module_func_qn], same_module_func_qn
        return None

    def _nameable_candidates(
        self, candidates: list[str], module_qn: str, call_point: int | None = None
    ) -> list[str]:
        # The simple-name fallback matches on the last name segment alone, so
        # it can offer a definition written in a language the caller's cannot
        # call into (a Python `asyncio.sleep` binding to a `sleep` closure in
        # a generated TypeScript client, issue #945). That one is impossible,
        # so drop it; a candidate whose language cannot be determined is kept,
        # so the fallback still answers wherever this evidence is missing.
        caller_language = self._module_language(module_qn)
        reachable = [
            qn
            for qn in candidates
            if self._languages_can_call(caller_language, self._module_language(qn))
            # A Rust block-local item is nameable inside its own block
            # alone, and the site-gated probe answered there already
            # (issue #1061); by simple name it is never a candidate.
            and not self._rust_block_item_hidden(qn, module_qn, call_point)
            and self._rust_crate_reaches(module_qn, qn)
            # A type signature cannot hide a callable value by name (#3603).
            and not self._ts_type_signature(qn)
        ]
        # A definition scoped inside another function's body is named from
        # elsewhere only when it escapes (a factory returns it, CommonJS
        # exports it), which is real but rarer than the plain module-level
        # definition it competes with. So prefer the unscoped candidates and
        # fall back to the scoped ones only when they are all there is.
        unscoped = [
            qn
            for qn in reachable
            if self.function_registry.get(self._parent_qn(qn))
            not in _SCOPING_PARENT_TYPES
        ]
        return unscoped or reachable

    @staticmethod
    def _parent_qn(qualified_name: str) -> str:
        return qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[0]

    @staticmethod
    def _languages_can_call(
        caller: cs.SupportedLanguage | None, candidate: cs.SupportedLanguage | None
    ) -> bool:
        if caller is None or candidate is None or caller == candidate:
            return True
        # A candidate written in a sibling language of the caller's family is
        # a legitimate target for the simple-name fallback.
        return any(
            caller in family and candidate in family for family in cs.LANGUAGE_FAMILIES
        )

    def sql_routine_targets(self, call_name: str) -> list[str]:
        """The SQL routines a PostgreSQL invocation of `call_name` can run.

        `call_name` is already normalized (`normalize_sql_reference`). SQL has
        no imports, so every routine indexed from a .sql file is in scope and
        nothing written in another language is: the database cannot run it. A
        schema-qualified name (`billing.fee`) reaches only the routine defined
        under that schema; an unqualified one reaches each schema's routine of
        that name, because the runtime search_path picks among them. The
        string-call side applies the same rule to `callSp('billing.fee')`.
        Overloads come back as their duplicate variants (`tax`, `tax@2`):
        the call site does not spell the argument types that pick one.
        """
        qualified = cs.SEPARATOR_DOT in call_name
        registry = self.function_registry
        # dict as an ordered set: the simple-name index already holds a
        # variant that the dotted-suffix scan cannot see (`fee@2` does not
        # end in `.billing.fee`), so both routes feed one deduplicated list.
        targets: dict[str, None] = {}
        for qn in registry.find_ending_with(call_name):
            for variant in registry.variants(qn):
                if variant in targets or registry.get(variant) != NodeType.FUNCTION:
                    continue
                module_qn = self._sql_module_of(variant)
                if module_qn is None:
                    continue
                # The suffix match also accepts a qualifier that is really the
                # FILE name (`fee` defined in billing.sql), which is no schema.
                own_name = qn_markers.natural_qn(variant)[len(module_qn) + 1 :]
                if qualified and own_name != call_name:
                    continue
                targets[variant] = None
        return list(targets)

    def _sql_module_of(self, qualified_name: str) -> str | None:
        # The longest prefix naming an indexed module is the file the routine
        # was defined in; what follows it is the routine's own (possibly
        # schema-qualified) name. Incremental runs seed this map from the
        # graph, so an unchanged file's module is found too.
        modules = self.type_inference.module_qn_to_file_path
        probe = qualified_name
        while cs.SEPARATOR_DOT in probe:
            probe = self._parent_qn(probe)
            if (path := modules.get(probe)) is not None:
                if get_language_for_extension(path.suffix) == cs.SupportedLanguage.SQL:
                    return probe
                return None
        return None

    def _definition_language(
        self, definition_qn: str, module_qn: str
    ) -> cs.SupportedLanguage | None:
        # The language of the file declaring `definition_qn`, a definition at
        # the top of `module_qn`. _module_language probes the definition's own
        # qn first, which can name another module: `gen.py`'s `render` is
        # `pkg.gen.render`, the module qn of `gen/render.go` too.
        if (
            rehydrated := self.rehydrated_definition_paths.get(definition_qn)
        ) is not None:
            return indexed_path_language(self.type_inference.repo_path, rehydrated)
        modules = self.type_inference.module_qn_to_file_path
        if (path := modules.get(module_qn)) is not None:
            return get_indexed_language(parser_extension(path))
        return self._module_language(module_qn)

    def _module_language(self, qualified_name: str) -> cs.SupportedLanguage | None:
        # The language of the module a qn lives in, found by walking off its
        # trailing segments until one names an ingested module (a caller's own
        # module qn hits on the first probe). Cached per qn: the fallback asks
        # for the same candidates repeatedly.
        if qualified_name in self._module_language_cache:
            return self._module_language_cache[qualified_name]
        modules = self.type_inference.module_qn_to_file_path
        probe = qualified_name
        language: cs.SupportedLanguage | None = None
        while probe:
            if (path := modules.get(probe)) is not None:
                language = get_indexed_language(parser_extension(path))
                break
            # An incremental run only re-parses changed files, so an
            # unchanged module is absent above; its definitions carry the
            # file path recorded on their graph nodes instead.
            if (rehydrated := self.rehydrated_definition_paths.get(probe)) is not None:
                language = indexed_path_language(
                    self.type_inference.repo_path, rehydrated
                )
                break
            if cs.SEPARATOR_DOT not in probe:
                break
            probe = self._parent_qn(probe)
        self._module_language_cache[qualified_name] = language
        return language

    def _trie_candidates(
        self, call_name: str, module_qn: str, call_point: int | None = None
    ) -> list[str]:
        return self._nameable_candidates(
            self.function_registry.find_ending_with(_trie_search_name(call_name)),
            module_qn,
            call_point,
        )

    def _go_visible_methods(
        self,
        possible_matches: list[str],
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> list[str]:
        """The methods a Go selector may be guessed to call."""
        imports = self.import_processor.import_mapping.get(module_qn, {})
        # A known receiver's method set has already answered, including an
        # ambiguous promotion: a namesake must not answer in its place.
        owner = (
            self._field_receiver_qn(
                call_name.split(cs.SEPARATOR_DOT),
                imports,
                module_qn,
                local_var_types,
                cs.SupportedLanguage.GO,
            )
            if local_var_types
            else None
        )
        if owner and self.function_registry.get(owner) == NodeType.CLASS:
            return []
        # A package this file does not import cannot supply the method.
        package = self.type_inference._go_file_package
        visible = {package(module_qn), *imports.values()}
        modules = self.type_inference.module_qn_to_file_path
        return [
            qn
            for qn in possible_matches
            if self.function_registry.get(qn) == NodeType.METHOD
            and (declaring := module_qn_for_entity(qn, modules))
            and package(declaring) in visible
        ]

    def _callable_matches(
        self,
        possible_matches: list[str],
        call_name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        constructing: bool,
        local_var_types: dict[str, str] | None,
    ) -> list[str]:
        """The candidates that the way the call is written can reach."""
        search_name = _trie_search_name(call_name)
        if language == cs.SupportedLanguage.GO and cs.SEPARATOR_DOT in call_name:
            possible_matches = self._go_visible_methods(
                possible_matches, call_name, module_qn, local_var_types
            )
        if search_name == call_name:
            # A bare name never reaches an object literal's function value;
            # a member call (`opts.retry.delay()`) still does (issue #2435).
            possible_matches = [
                qn for qn in possible_matches if not self._only_object_members(qn)
            ]
        if constructing:
            # `new X(...)` names a TYPE: a method or function that merely
            # shares the name is never its target, however close by import
            # distance it sits. A C# static factory `Some.LogEventProperty()`
            # beside `class LogEventProperty` outranked the class once the
            # class qn stopped repeating its namespace (issue #1629).
            possible_matches = [
                qn
                for qn in possible_matches
                if self.function_registry[qn] == cs.NodeLabel.CLASS.value
            ]
        if search_name == call_name:
            # A bare name never reaches a function expression whose own name
            # only its body sees (issue #2402). A member access keeps the
            # match: `req.host` reads the getter express defines as
            # `defineGetter(req, 'host', function host () {...})`.
            possible_matches = [
                qn for qn in possible_matches if not self._name_hidden_in_body(qn)
            ]
        if (
            language in _MEMBER_SYNTAX_METHOD_ONLY
            and call_name[: -len(search_name)].endswith(cs.SEPARATOR_DOT)
            and not self._cpp_callable_member_call(
                language, call_name, search_name, module_qn, local_var_types
            )
        ):
            # `recv.name()` / `p->name()` can only call a method: a free
            # function is never reachable with `.` syntax. With the receiver
            # untyped, `s.is_none()` bound a `#[test] fn is_none` in another
            # crate and `h->swap(x)` a namespace-level `swap` (issue #3176).
            possible_matches = [
                qn
                for qn in possible_matches
                if self.function_registry[qn] == cs.NodeLabel.METHOD.value
            ]
        if search_name == call_name:
            return possible_matches
        return self._member_syntax_matches(
            possible_matches, call_name, module_qn, language, local_var_types
        )

    def _member_syntax_matches(
        self,
        possible_matches: list[str],
        call_name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        local_var_types: dict[str, str] | None,
    ) -> list[str]:
        """The candidates a Python attribute or a Lua field can name."""
        # Pre-passes can omit the language and share the call scan's cache.
        member_language = language or self._module_language(module_qn)
        if member_language == cs.SupportedLanguage.PYTHON:
            imported = self._python_imported_functions(
                call_name, module_qn, local_var_types
            )
            return [qn for qn in possible_matches if qn in imported] or [
                qn
                for qn in possible_matches
                if self.function_registry[qn] != cs.NodeLabel.FUNCTION
            ]
        if member_language == cs.SupportedLanguage.LUA and lua_utils.split_member_call(
            call_name
        ):
            return [qn for qn in possible_matches if self._lua_table_candidate(qn)]
        return possible_matches

    def _rust_prefer_imported(
        self,
        possible_matches: list[str],
        module_qn: str,
        call_name: str,
        local_var_types: dict[str, str] | None,
    ) -> list[str]:
        # A newly visible path impl may share a method name with the
        # caller's imported type (alacritty, #3170). For an untyped
        # window_context, prefer the imported WindowContext over a
        # method in an unrelated module. Still a heuristic.
        receiver, _, _ = call_name.rpartition(cs.SEPARATOR_DOT)
        if not receiver.isidentifier() or receiver in (local_var_types or {}):
            return possible_matches
        spelling = "".join(
            part.capitalize() for part in receiver.split(cs.CHAR_UNDERSCORE)
        )
        owner = self.import_processor.import_mapping.get(module_qn, {}).get(spelling)
        if not owner:
            return possible_matches
        return [
            qn for qn in possible_matches if qn.rpartition(cs.SEPARATOR_DOT)[0] == owner
        ] or possible_matches

    def _try_resolve_via_trie(
        self,
        call_name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
        constructing: bool = False,
        local_var_types: dict[str, str] | None = None,
        receiverless: bool = False,
    ) -> tuple[str, str] | None:
        search_name = _trie_search_name(call_name)
        if search_name == call_name and self._unbound_js_name(
            call_name, module_qn, language
        ):
            return None
        possible_matches = self._callable_matches(
            self._trie_candidates(call_name, module_qn, call_point),
            call_name,
            module_qn,
            language,
            constructing,
            local_var_types,
        )
        possible_matches = self._drop_unreachable_bare_names(
            possible_matches, call_name, search_name, module_qn, language, receiverless
        )
        if language in cs.C_FAMILY_LANGUAGES:
            possible_matches = self._linkable_from(possible_matches, module_qn)
        if not possible_matches:
            logger.debug(ls.CALL_UNRESOLVED, call_name=call_name)
            return None
        if language == cs.SupportedLanguage.CSHARP and len(possible_matches) > 1:
            possible_matches = self._csharp_prefer_imported(
                possible_matches, module_qn, call_name
            )
            if (
                not constructing
                and cs.SEPARATOR_DOT in call_name
                and len({qn_markers.owner_and_member(qn)[0] for qn in possible_matches})
                > 1
            ):
                # No receiver type distinguished the owners. Ordering the
                # methods by qualified name cannot choose one (#3102).
                return None

        if language == cs.SupportedLanguage.RUST and len(possible_matches) > 1:
            possible_matches = self._rust_prefer_imported(
                possible_matches, module_qn, call_name, local_var_types
            )

        best_candidate_qn = self._best_trie_candidate(possible_matches, module_qn)
        logger.debug(
            "Trie-based fallback resolution: {call_name} -> {qn}",
            call_name=call_name,
            qn=best_candidate_qn,
        )
        self.last_verdict = NameMatch(best_candidate_qn, len(possible_matches))
        return self.function_registry[best_candidate_qn], best_candidate_qn

    def _unbound_js_name(
        self, name: str, module_qn: str, language: cs.SupportedLanguage | None
    ) -> bool:
        # A bare JS/TS name needs a binding. Its own scope, module and
        # imports have already had their turn. A namesake elsewhere cannot
        # turn a global, parameter or loop variable into a first-party call.
        return (
            language or self._module_language(module_qn)
        ) in cs.JS_TS_LANGUAGES and name not in (
            self.import_processor.import_mapping.get(module_qn, {})
        )

    def _drop_unreachable_bare_names(
        self,
        matches: list[str],
        call_name: str,
        search_name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        receiverless: bool = False,
    ) -> list[str]:
        """The candidates a bare call can name under its language's scoping."""
        caller_language = (
            (language or self._module_language(module_qn))
            if search_name == call_name
            else None
        )
        if receiverless or caller_language in cs.BARE_CALL_NO_METHOD_LANGUAGES:
            # A call with no receiver names no method here: a Rust inherent
            # method needs self./Self::/Type:: (issue #1011), and a C/C++
            # member's own and inherited methods were answered by name lookup
            # above. So a same-named method must not soak up the edge when the
            # real target is a builtin (`count($xs)`, `parseInt(s)`,
            # `max(a, b)`), external, or a closure the graph cannot see
            # (issue #2575).
            matches = [
                qn
                for qn in matches
                if self.function_registry[qn] != cs.NodeLabel.METHOD.value
                and cs.LUA_METHOD_SEPARATOR not in qn
            ]
        if caller_language == cs.SupportedLanguage.PYTHON:
            # A bare Python name is looked up in local, enclosing, global and
            # builtin scope; a method answers to its bare name only inside
            # its own class body, which lives in the caller's module. So a
            # local `run` handed on as a callback, or a variable named like
            # some property, never names another module's method (#2360).
            # Another module's function is no closer: only an import binds
            # it, so with none naming the call (and no star import) the name
            # is a builtin or a local, not that function (issue #2929).
            places = self._python_binding_places(call_name, module_qn)
            matches = [
                qn
                for qn in matches
                if self._in_python_module(qn, module_qn)
                or (
                    self.function_registry[qn] != cs.NodeLabel.METHOD.value
                    and any(_place_may_bind(qn, call_name, place) for place in places)
                )
            ]
        return matches

    def _linkable_from(self, candidates: list[str], module_qn: str) -> list[str]:
        # A `static` C/C++ function has internal linkage: only its own
        # translation unit can call it, i.e. its own file or one that
        # `#include`s it, directly or through other headers. A bare `now()` in
        # main.c bound a.c's private `static now()` over the extern one it
        # links against (redis: every cross-file `mstime()` landed on
        # quicklist.c's static copy, issue #3154). Compared by defining
        # module, not by qn prefix: `proj.main.h.helper` and `proj.a.b.now`
        # both start with another file's module (`proj.main`, `proj.a`).
        registry = self.function_registry
        private = {
            qn: unit
            for qn in candidates
            if (unit := registry.internal_linkage_module(qn)) is not None
            and unit != module_qn
        }
        if not private:
            return candidates
        units = self._cpp_unit(module_qn)
        if any(unit not in units for unit in private.values()):
            # A header is compiled inside each file that includes it: a
            # `wrap()` in util.h may call the `static helper()` main.c
            # defines before `#include "util.h"`, or one an earlier header
            # of main.c defines.
            units = self._translation_unit_reach(module_qn)
        return [qn for qn in candidates if private.get(qn, module_qn) in units]

    def linkable_variants(
        self, callee_qn: str, variants: list[str], module_qn: str
    ) -> list[str]:
        """The variants of a C/C++ callee a call from `module_qn` may bind.

        The edge fans out from the resolved `f` to each of its overloads, and
        one written after it may be a `static` that another translation unit
        defines: `f(1.0)` in b.cpp bound a.cpp's extern `f(double)` and then
        its `static f(int)` too (#3154 review). The callee itself is what the
        resolution chose, and stays.
        """
        if len(variants) < 2:
            return variants
        linkable = set(self._linkable_from(variants, module_qn))
        return [qn for qn in variants if qn == callee_qn or qn in linkable]

    def _translation_unit_reach(self, module_qn: str) -> frozenset[str]:
        """Every module compiled together with `module_qn`: what each file
        that includes it, directly or through other headers, includes."""
        if (reach := self._c_unit_reach_cache.get(module_qn)) is not None:
            return reach
        includers = self._c_includers()
        units = {module_qn}
        pending = [module_qn]
        while pending:
            for includer in includers.get(pending.pop(), ()):
                if includer not in units:
                    units.add(includer)
                    pending.append(includer)
        reach = frozenset(reached for unit in units for reached in self._cpp_unit(unit))
        self._c_unit_reach_cache[module_qn] = reach
        return reach

    def _c_includers(self) -> dict[str, set[str]]:
        if self._c_includers_cache is None:
            imports = self.import_processor
            includers: dict[str, set[str]] = {}
            displaced = imports.displaced_include_targets()
            for module_qn, mapping in imports.import_mapping.items():
                for written in (*mapping.values(), *displaced.get(module_qn, ())):
                    target = imports.cpp_visible_module(module_qn, written)
                    if not imports.declares_cpp_module(module_qn, target):
                        includers.setdefault(target, set()).add(module_qn)
            self._c_includers_cache = includers
        return self._c_includers_cache

    def _in_python_module(self, qn: str, module_qn: str) -> bool:
        # Defined in the module itself, not in a module under it: a package's
        # `__init__` qn prefixes every module of the package, and a module
        # under a plain directory (`lib/tools/output.py`, no `__init__.py`)
        # sits deeper than the first segment, so every prefix is checked.
        own_module = f"{module_qn}{cs.SEPARATOR_DOT}"
        if not qn.startswith(own_module):
            return False
        rest = qn[len(own_module) :].split(cs.SEPARATOR_DOT)
        modules = self.type_inference.module_qn_to_file_path
        return not any(
            f"{own_module}{cs.SEPARATOR_DOT.join(rest[:depth])}" in modules
            for depth in range(1, len(rest))
        )

    def _python_binding_places(self, call_name: str, module_qn: str) -> list[str]:
        # Every qn the caller's name may stand for, hop by hop through the
        # modules that pass it on: `from api import *` names `api.helper`,
        # which api's own `from impl import helper` turns into `impl.helper`.
        # Judging only the first hop dropped a call whose function sits
        # outside the module the caller imports from (bot review on PR #2968).
        imports = self.import_processor.import_mapping
        places: dict[str, None] = {}
        queue = deque(_python_import_sources(imports.get(module_qn, {}), call_name))
        while queue:
            place = queue.popleft()
            if place in places:
                continue
            places[place] = None
            if place not in self.function_registry:
                owner, _, name = place.rpartition(cs.SEPARATOR_DOT)
                queue.extend(_python_import_sources(imports.get(owner, {}), name))
        return list(places)

    def _best_trie_candidate(self, possible_matches: list[str], module_qn: str) -> str:
        if len(possible_matches) == 1:
            return possible_matches[0]
        caller_parts = module_qn.split(cs.SEPARATOR_DOT)
        caller_len = len(caller_parts)
        caller_parent_prefix = (
            cs.SEPARATOR_DOT.join(caller_parts[:-1]) + cs.SEPARATOR_DOT
            if caller_len > 1
            else ""
        )
        return min(
            possible_matches,
            key=lambda qn: (
                # An @abstractmethod stub never runs when a concrete override
                # exists, so prefer concrete candidates over abstract ones
                # even when the abstract stub is closer by import distance.
                self.function_registry.is_abstract(qn),
                self._import_distance_fast(
                    qn, caller_parts, caller_len, caller_parent_prefix
                ),
                qn,
            ),
        )

    def _csharp_prefer_imported(
        self, candidates: list[str], module_qn: str, call_name: str
    ) -> list[str]:
        # Same-named C# types in two namespaces tied on import distance and
        # broke on qn order, so `using Zeta;` + `new Widget()` bound
        # `Other.Widget` (issue #2001). C# name lookup searches the caller's
        # own namespace, innermost first, before any `using`, so a candidate
        # there wins outright (bot review); otherwise the candidates whose
        # owning type sits DIRECTLY in a namespace (or, for `using static`,
        # a type) the file imports: C# does not import nested namespaces.
        containers, import_keys, bare_members = self._csharp_import_keys(
            candidates, call_name
        )
        enclosing = self._csharp_enclosing_namespaces(module_qn)
        # A namespace holds types, not members: the caller's namespace makes
        # `App.Widget` nameable, never `App.Widget.S` callable bare. Only a
        # `using static` does that, which the import preference below checks
        # (bot review).
        local = [
            qn
            for qn in candidates
            if containers.get(qn) in enclosing and qn not in bare_members
        ]
        if local:
            innermost = max(len(containers[qn]) for qn in local)
            return [qn for qn in local if len(containers[qn]) == innermost]
        # Only a directive whose local name is its target's own last segment
        # makes names available unqualified (`using Zeta;`, `using static
        # Zeta.Widget;`); an alias (`using Alias = Other;`) does not.
        imported = {
            target
            for local_name, target in self.import_processor.import_mapping.get(
                module_qn, {}
            ).items()
            if local_name == target.rpartition(cs.SEPARATOR_DOT)[2]
        }
        preferred = [qn for qn in candidates if import_keys.get(qn) in imported]
        return preferred or candidates

    def _csharp_import_keys(
        self, candidates: list[str], call_name: str
    ) -> tuple[dict[str, str], dict[str, str], set[str]]:
        """(candidate -> namespace holding its type, candidate -> what an
        import must name to make it available, the bare-called members).

        A type, or a member reached through its type (`Widget.S()`), is
        imported by a namespace directive naming the type's namespace; a BARE
        member (`S()`) only by a `using static` naming its declaring type
        (bot review).
        """
        declared = self.type_inference.csharp_class_namespaced
        bare = cs.SEPARATOR_DOT not in call_name
        containers: dict[str, str] = {}
        import_keys: dict[str, str] = {}
        bare_members: set[str] = set()
        for qn in candidates:
            owner = qn
            while owner and owner not in declared:
                owner = owner.rpartition(cs.SEPARATOR_DOT)[0]
            if not owner:
                continue
            containers[qn] = declared[owner].rpartition(cs.SEPARATOR_DOT)[0]
            if bare and owner != qn:
                bare_members.add(qn)
            import_keys[qn] = declared[owner] if qn in bare_members else containers[qn]
        return containers, import_keys, bare_members

    def _csharp_enclosing_namespaces(self, module_qn: str) -> set[str]:
        """Every namespace enclosing the file's call sites, innermost included.

        Only known when the file declares ONE nested chain; with sibling
        namespaces (`App` and `Other` in one file) neither is local to every
        call site, so no local precedence applies rather than a guessed one
        (bot review).
        """
        declared_here = sorted(
            self.import_processor._csharp_module_namespaces.get(module_qn, {}),
            key=len,
        )
        if not declared_here or not all(
            declared_here[-1] == ns
            or declared_here[-1].startswith(f"{ns}{cs.SEPARATOR_DOT}")
            for ns in declared_here
        ):
            return set()
        parts = declared_here[-1].split(cs.SEPARATOR_DOT)
        return {cs.SEPARATOR_DOT.join(parts[:cut]) for cut in range(1, len(parts) + 1)}

    def _resolve_two_part_call(
        self,
        parts: list[str],
        separator: str,
        import_map: dict[str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
    ) -> tuple[str, str] | None:
        object_name, method_name = parts
        call_name = f"{object_name}{separator}{method_name}"
        import_map = _imports_beside(object_name, import_map, local_var_types, language)
        # `Type::f()` with `Type` imported from an external crate calls that
        # crate's function; the import probe below would resolve the raw
        # path by its last segment to a same-named first-party type, and the
        # type probe after it by simple name (issue #2622).
        if separator == cs.SEPARATOR_DOUBLE_COLON and (
            (target := import_map.get(object_name)) is not None
            and self._rust_path_is_external(target, module_qn)
        ):
            return None

        if result := self._try_resolve_via_local_type(
            object_name,
            method_name,
            separator,
            call_name,
            import_map,
            module_qn,
            local_var_types,
            language,
        ):
            return result

        if (
            language == cs.SupportedLanguage.PYTHON
            and object_name not in (local_var_types or {})
            and (
                inherited := self._python_inherited_class_member(
                    object_name, method_name, import_map, module_qn
                )
            )
        ):
            return inherited

        if result := self._try_resolve_via_import(
            object_name,
            method_name,
            separator,
            import_map,
            module_qn,
            language,
            call_point,
        ):
            return result

        # A Lua table defined in this module (`Account.deposit(acc, 1)`,
        # `Account:new()`) names its member exactly, so it must answer before
        # the same-module free-function guess below: a `local function
        # deposit` is not `Account`'s member (issue #2481).
        if language == cs.SupportedLanguage.LUA and (
            result := self._try_resolve_lua_same_module_member(call_name, module_qn)
        ):
            return result

        # A same-module associated-function call `Type::assoc()` (`Ping::new()`):
        # the object is a type defined in this module, not an import. Resolve it to
        # its class node and look up the method there. Gated to `::` so a `.`-dotted
        # receiver of unknown type still falls through to the trie fallback.
        if separator == cs.SEPARATOR_DOUBLE_COLON and (
            result := self._try_resolve_static_type_method(
                object_name, method_name, call_name, module_qn
            )
        ):
            return result

        if not self._member_may_be_module_function(
            parts, separator, module_qn, local_var_types, language
        ):
            return None
        resolved = self._try_resolve_module_method(method_name, call_name, module_qn)
        if resolved is not None:
            self.last_verdict = cs.HeuristicKind.MODULE_MEMBER
        return resolved

    def _python_inherited_class_member(
        self,
        class_name: str,
        member: str,
        import_map: dict[str, str],
        module_qn: str,
    ) -> tuple[str, str] | None:
        # `Child.build()` where a base of Child defines `build`.
        owner = import_map.get(class_name, f"{module_qn}{cs.SEPARATOR_DOT}{class_name}")
        if (
            self.function_registry.get(owner) != cs.NodeLabel.CLASS
            or f"{owner}{cs.SEPARATOR_DOT}{member}" in self.function_registry
            or self._unknown_base_may_bind_first(owner, member)
        ):
            return None
        return self._method_by_mro(owner, member)

    def _member_may_be_module_function(
        self,
        parts: list[str],
        separator: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        language: cs.SupportedLanguage | None,
    ) -> bool:
        object_name, method_name = parts
        call_name = f"{object_name}{separator}{method_name}"
        # Imports and concrete Lua tables were probed above. Neither a
        # Python attribute nor a Lua field looks up a local function by name.
        if (language or self._module_language(module_qn)) in (
            cs.SupportedLanguage.PYTHON,
            cs.SupportedLanguage.LUA,
        ):
            return False
        # A JS/TS dotted call binds to a same-module free function ONLY through
        # a module-ish receiver (`exports.render()`, `this.render()` in the
        # CommonJS/prototype pattern). An ordinary identifier receiver
        # (`view.render()`) is an instance call: binding it to the free
        # function is a false edge that also kills the real prototype method
        # (express's View.render); let it fall to the unique-member gate.
        if (
            language in cs.JS_TS_LANGUAGES
            and separator == cs.SEPARATOR_DOT
            and object_name not in cs.JS_MODULE_RECEIVERS
        ):
            return False
        # A Go selector calls a method or a function in the package
        # checked above, never a free function of the caller's file.
        # Rust has no such receiver: `Type::f()` names an associated item of
        # Type and `recv.f()` a method, never the caller module's free `f`
        # (`String::new()` bound the file's own `fn new`, issue #2543).
        if language in (cs.SupportedLanguage.RUST, cs.SupportedLanguage.GO):
            return False
        # Neither has C++: `obj.f()` / `p->f()` calls a member, never the
        # file's namespace-level `f` (`h->swap(x)` bound `swap`, #3176),
        # unless some type declares `f` a callable data member. A receiver
        # whose type is known has to be such a type: `s.data()` on a
        # `std::string` bound the file's `data` because an unrelated struct
        # held an `int (*data)()` (#3220 review).
        return (
            language != cs.SupportedLanguage.CPP
            or separator != cs.SEPARATOR_DOT
            or self._cpp_callable_member_call(
                language, call_name, method_name, module_qn, local_var_types
            )
        )

    def _cpp_callable_member(
        self, language: cs.SupportedLanguage | None, name: str
    ) -> bool:
        # A function-pointer or `std::function` member: `ops->cb()` calls
        # whatever free function was stored in it, as in C.
        return language == cs.SupportedLanguage.CPP and name in self.cpp_callable_fields

    def _cpp_callable_member_call(
        self,
        language: cs.SupportedLanguage | None,
        call_name: str,
        name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> bool:
        return self._cpp_callable_member(
            language, name
        ) and self._cpp_receiver_may_hold_callable(
            call_name, name, module_qn, local_var_types
        )

    def _cpp_receiver_may_hold_callable(
        self,
        call_name: str,
        name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> bool:
        # An untyped receiver may be any type, so the name alone decides. A
        # typed one calls through the member only when its own type, or a
        # base, declares it; an external type declares none of ours.
        var_type = self._two_part_receiver_type(call_name, local_var_types)
        if var_type is None:
            return True
        if self._receiver_type_is_external(call_name, module_qn, local_var_types):
            return False
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        class_qn = self._resolve_class_qn_from_type(var_type, import_map, module_qn)
        registered = self._registered_class_qn(class_qn, module_qn)
        if registered is None:
            return True
        # The inferred type carries no qualifier (`b::Dev` is `Dev`), so the
        # class found is one of those sharing the simple name, not
        # necessarily the receiver's: any of them may hold the member.
        simple = registered.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        suffix = f"{cs.SEPARATOR_DOT}{simple}"
        declaring = self.cpp_callable_fields[name]
        return any(
            not declaring.isdisjoint(self._mro(qn))
            for qn in {registered, *self.function_registry.find_ending_with(simple)}
            if qn == registered or qn.endswith(suffix)
        )

    def _try_resolve_static_type_method(
        self, object_name: str, method_name: str, call_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        if not (
            class_qn := self._rust_glob_imported_type(object_name, module_qn)
            or self._resolve_class_name(object_name, module_qn)
        ):
            return None
        method_qn = f"{class_qn}{cs.SEPARATOR_DOT}{method_name}"
        if method_qn in self.function_registry:
            logger.debug(
                ls.CALL_TYPE_INFERRED,
                call_name=call_name,
                method_qn=method_qn,
                obj=object_name,
                var_type=object_name,
            )
            return self.function_registry[method_qn], method_qn
        return self._resolve_inherited_method(class_qn, method_name)

    def _method_beside_class(
        self,
        class_qn: str,
        method_name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> tuple[str, str] | None:
        """A method the class has without declaring it: a Rust trait's
        default, a Go build copy's, a Dart extension's."""
        match language:
            case cs.SupportedLanguage.RUST:
                return self._rust_trait_default(class_qn, method_name)
            case cs.SupportedLanguage.GO:
                return self._go_build_copy_method(class_qn, method_name, module_qn)
            case cs.SupportedLanguage.DART:
                return self._dart_extension_member(class_qn, method_name, module_qn)
        return None

    def _try_resolve_via_local_type(
        self,
        object_name: str,
        method_name: str,
        separator: str,
        call_name: str,
        import_map: dict[str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str] | None:
        if not local_var_types or object_name not in local_var_types:
            return None

        var_type = local_var_types[object_name]

        if class_qn := self._resolve_class_qn_from_type(
            var_type, import_map, module_qn
        ):
            if result := self._try_method_on_class(
                class_qn,
                method_name,
                separator,
                call_name,
                object_name,
                var_type,
                language,
            ):
                if (
                    language == cs.SupportedLanguage.CPP
                    and self.last_resolution == cs.EdgeResolution.EXACT
                ):
                    # The written type names the class, so the member stands
                    # even when no header this file includes is known to
                    # declare it.
                    self.cpp_typed_member = result[1]
                    self.last_verdict = self.cpp_class_resolution(class_qn, module_qn)
                return result
            if found := self._method_beside_class(
                class_qn, method_name, module_qn, language
            ):
                return found

        elif language == cs.SupportedLanguage.DART and var_type != cs.DART_DYNAMIC_TYPE:
            # SDK classes have no project node. The extension's `on` type
            # and this receiver still share a written type (#3021).
            return self._dart_extension_member(var_type, method_name, module_qn)

        if var_type in cs.JS_BUILTIN_TYPES:
            return (
                cs.NodeLabel.FUNCTION,
                f"{cs.BUILTIN_PREFIX}{cs.SEPARATOR_DOT}{var_type}{cs.SEPARATOR_PROTOTYPE}{method_name}",
            )
        return None

    def _try_method_on_class(
        self,
        class_qn: str,
        method_name: str,
        separator: str,
        call_name: str,
        object_name: str,
        var_type: str,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str] | None:
        # A Lua instance reaches its class's members under either spelling:
        # `acc:deposit()` is `Account:deposit`, `s.area(s)` and `s:twice()`
        # may name a member defined with the other separator.
        method_qns = (
            self._lua_member_names(class_qn, method_name, separator)
            if language == cs.SupportedLanguage.LUA
            else (f"{class_qn}{separator}{method_name}",)
        )
        for method_qn in method_qns:
            if method_qn in self.function_registry:
                if language in cs.JS_TS_LANGUAGES and self._js_needs_instance_lookup(
                    class_qn, method_name
                ):
                    # The receiver is an instance of the class, and its
                    # prototype chain never holds a static member (#3672).
                    return self._js_instance_member(class_qn, method_name)
                logger.debug(
                    ls.CALL_TYPE_INFERRED,
                    call_name=call_name,
                    method_qn=method_qn,
                    obj=object_name,
                    var_type=var_type,
                )
                return self.function_registry[method_qn], method_qn

        if inherited := self._resolve_inherited_method(class_qn, method_name):
            logger.debug(
                "Type-inferred inherited object method resolved: {call_name} -> {method_qn} (via {obj}:{var_type})",
                call_name=call_name,
                method_qn=inherited[1],
                obj=object_name,
                var_type=var_type,
            )
            if language in cs.JS_TS_LANGUAGES and self._js_needs_instance_lookup(
                inherited[1].rpartition(cs.SEPARATOR_DOT)[0], method_name
            ):
                return self._js_instance_member(class_qn, method_name)
            return inherited
        return None

    def _js_needs_instance_lookup(self, class_qn: str, method: str) -> bool:
        # Even beside a real instance field, the only registered method
        # may be static. Only the runtime lookup can tell what the field hides.
        member_qn = f"{class_qn}{cs.SEPARATOR_DOT}{method}"
        return self.function_registry.is_static(member_qn) or (
            self.type_inference.js_member_sides(class_qn, method, runtime=True)
            == (False, True)
        )

    def _js_instance_variant(self, member_qn: str) -> tuple[str, str] | None:
        for variant in self.function_registry.variants(member_qn):
            if not self.function_registry.is_static(variant):
                return self.function_registry[variant], variant
        return None

    def _js_instance_member(self, class_qn: str, method: str) -> tuple[str, str] | None:
        """`(label, qn)` of the `method` an instance of the class runs: the
        nearest class along its chain declaring `method` for its instances.
        A static member lives on the class object, which an instance never
        reaches, so it hides nothing. An instance field hides every base's
        method and names none to bind."""
        queue: deque[str] = deque([class_qn])
        seen = {class_qn}
        while queue:
            owner = self._follow_reexports(queue.popleft())
            member_qn = f"{owner}{cs.SEPARATOR_DOT}{method}"
            registered = member_qn in self.function_registry
            if self._js_declares_for_instances(owner, method, registered):
                return self._js_instance_variant(member_qn) if registered else None
            for base in self.class_inheritance.get(owner, []):
                if base not in seen:
                    seen.add(base)
                    queue.append(base)
        return None

    def _js_declares_for_instances(
        self, class_qn: str, method: str, registered: bool
    ) -> bool:
        # As a method, accessor, field or signature in the body; or, with no
        # declaration there, through a registration from outside it (a
        # prototype write, a merged interface). With no class body to read,
        # the registered member is the declaration.
        sides = self.type_inference.js_member_sides(class_qn, method, runtime=True)
        if sides is None:
            return registered
        instance, static = sides
        return instance or (registered and not static)

    def _try_resolve_js_default_class_member(
        self,
        target: str,
        method_name: str,
        module_qn: str,
        object_name: str,
        call_point: int | None,
        is_js_member: bool,
    ) -> tuple[str, str] | None:
        if not target.endswith(
            (cs.IMPORT_DEFAULT_SUFFIX, cs.IMPORT_EXPORT_ASSIGNMENT_SUFFIX)
        ) or self._js_receiver_is_shadowed(module_qn, object_name, call_point):
            return None
        # Both import Box = require("./box") and a default import can
        # name an exported class. Box.make() reads its static side.
        exported = self.import_processor.follow_js_default_import(
            target,
            self.type_inference.module_qn_to_file_path,
            self.function_registry,
            member=is_js_member,
        )
        if self.function_registry.get(exported) != cs.NodeLabel.CLASS:
            return None
        return self._js_static_member_target(exported, method_name)

    def _try_resolve_via_import(
        self,
        object_name: str,
        method_name: str,
        separator: str,
        import_map: dict[str, str],
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
    ) -> tuple[str, str] | None:
        if object_name not in import_map:
            return None

        call_name = f"{object_name}{separator}{method_name}"
        if language == cs.SupportedLanguage.LUA:
            return self._try_resolve_lua_module_member(
                import_map[object_name], object_name, method_name, separator, call_name
            )

        target = import_map[object_name]
        if language == cs.SupportedLanguage.PYTHON:
            return self._python_imported_call(target, method_name, call_name)
        is_js_member = self.import_processor.is_js_member_import(module_qn, object_name)
        if language in cs.JS_TS_LANGUAGES and (
            member := self._try_resolve_js_default_class_member(
                target, method_name, module_qn, object_name, call_point, is_js_member
            )
        ):
            return member
        if (
            language == cs.SupportedLanguage.RUST
            and cs.SEPARATOR_DOUBLE_COLON not in target
        ):
            # `use crate::cmd::Get;` names the module that re-exports `Get`.
            # Unfollowed, `Get::new()` missed here and the simple-name
            # search bound it to whichever `Get` it reached first, as an
            # exact edge (issue #2542).
            target = self._follow_reexports(target)
        class_qn = self._resolve_imported_class_qn(
            target, object_name, method_name, separator, module_qn
        )

        registry_separator = (
            separator if separator == cs.CHAR_COLON else cs.SEPARATOR_DOT
        )
        method_qn = f"{class_qn}{registry_separator}{method_name}"

        if method_qn in self.function_registry:
            logger.debug(
                "Import-resolved static call: {call_name} -> {method_qn}",
                call_name=call_name,
                method_qn=method_qn,
            )
            return self.function_registry[method_qn], method_qn
        if result := self._try_resolve_js_namespace_member(
            target, method_name, language, member_import=is_js_member
        ):
            return result
        return self._try_resolve_package_member(class_qn, method_name)

    def _python_imported_call(
        self, owner: str, member: str, call_name: str
    ) -> tuple[str, str] | None:
        """`member` of the module, package or class an import binds.

        The module's runtime exports decide, not the declaration alone: a
        later import or alias may rebind the name at import time. The owner
        itself may be a re-export, `from wrapper import pkg` of a package
        `import pkg.a` bound in `wrapper`; only an indexed module replaces it.
        """
        exports = self.import_processor.python_runtime_exports
        if owner not in exports and (
            (target := self._follow_python_runtime_export(owner)) in exports
        ):
            owner = target
        method_qn = self._follow_python_runtime_export(
            f"{owner}{cs.SEPARATOR_DOT}{member}"
        )
        if method_qn not in self.function_registry:
            return None
        logger.debug(
            "Import-resolved static call: {call_name} -> {method_qn}",
            call_name=call_name,
            method_qn=method_qn,
        )
        return self.function_registry[method_qn], method_qn

    def _try_resolve_js_namespace_member(
        self,
        module_qn: str,
        member: str,
        language: cs.SupportedLanguage | None,
        *,
        member_import: bool = False,
    ) -> tuple[str, str] | None:
        # `import * as ns from "./lib/index.js"; ns.f()` names the barrel,
        # where nothing is registered: `f` is what its `export *` or
        # `export { g as f }` passes on, possibly through further barrels.
        # Named imports already followed them (#2464); a namespace member
        # did not, and bound nothing (issue #2933).
        if language not in cs.JS_TS_LANGUAGES:
            return None
        module_paths = self.type_inference.module_qn_to_file_path
        followed = self.import_processor.follow_js_reexports(
            f"{module_qn}{cs.SEPARATOR_DOT}{member}",
            module_paths,
            self.function_registry,
            member=member_import
            or js_ts_module_qn(module_qn, module_paths) is not None,
        )
        if followed not in self.function_registry:
            return None
        return self.function_registry[followed], followed

    def _lua_export_key(self, module_qn: str, member: str) -> str:
        table = self.import_processor.lua_returned_tables.get(module_qn)
        return f"{table}{cs.SEPARATOR_DOT}{member}" if table else member

    def _lua_reexport(
        self, node: Node, module_qn: str, call_name: str, types: dict[str, str] | None
    ) -> tuple[bool, tuple[str, str] | None]:
        imports = self.import_processor
        aliases = imports.lua_member_aliases
        if not aliases or not (parts := lua_utils.split_member_call(call_name)):
            return False, None
        table, _, member = parts
        imported = imports.import_mapping.get(module_qn, {}).get(table)
        origin = imported or module_qn
        name = (
            self._lua_export_key(origin, member)
            if imported
            else f"{table}{cs.SEPARATOR_DOT}{member}"
        )
        if name not in aliases.get(origin, {}):
            return False, None
        if lua_utils.rebinds_locally(node, table):
            # A local require still names the module. A parameter or
            # different local hides the import; leave typed locals to the
            # ordinary receiver lookup.
            if types and table in types or lua_utils.is_bare_local(node, table):
                return False, None
            init = lua_utils.local_initializer(node, table)
            if init is None or not (
                origin := imports.lua_require_module(init, module_qn)
            ):
                return True, None
            name = self._lua_export_key(origin, member)
        return True, self._follow_lua_reexport(origin, name, call_name)

    def _follow_lua_reexport(
        self, module_qn: str, name: str, call_name: str
    ) -> tuple[str, str] | None:
        aliases = self.import_processor.lua_member_aliases
        # Once an alias is known, a cycle or an external target is a
        # definite miss. A project-wide guess would bypass the assignment.
        seen: set[tuple[str, str]] = set()
        while target := aliases.get(module_qn, {}).get(name):
            if (module_qn, name) in seen:
                return None
            seen.add((module_qn, name))
            module_qn = target.module_qn
            name = (
                self._lua_export_key(module_qn, target.name)
                if target.imported
                else target.name
            )
            # A plain name is a local of the chunk, not a field: `return
            # {run = run}` exports the function, it does not copy itself.
            if target.declared or (
                not target.imported and cs.SEPARATOR_DOT not in target.name
            ):
                break
        owner, _, leaf = name.rpartition(cs.SEPARATOR_DOT)
        owner_qn = f"{module_qn}{cs.SEPARATOR_DOT}{owner}" if owner else module_qn
        if target is not None and target.declared:
            names = lua_utils.member_spellings(owner_qn, leaf, cs.SEPARATOR_DOT)
            return self._first_lua_member(names, call_name)
        return self._lua_table_member(owner_qn, leaf, cs.SEPARATOR_DOT, call_name)

    def resolve_lua_call(
        self, node: Node, module_qn: str, call_name: str, types: dict[str, str] | None
    ) -> tuple[bool, tuple[str, str] | None]:
        handled, result = self._lua_reexport(node, module_qn, call_name, types)
        if handled:
            return True, result
        index = node.child_by_field_name(cs.FIELD_NAME)
        if index is None or index.type != cs.TS_LUA_METHOD_INDEX_EXPRESSION:
            return False, None
        receiver = index.child_by_field_name(cs.TS_LUA_FIELD_TABLE)
        if receiver is None or receiver.type != cs.TS_LUA_FUNCTION_CALL:
            return False, None
        member = safe_decode_text(index.child_by_field_name(cs.TS_LUA_FIELD_METHOD))
        owner = self.type_inference.lua_type_inference.known_call_result_type(
            receiver, module_qn, types
        )
        if owner and member:
            return True, self._lua_table_member(
                owner, member, cs.LUA_METHOD_SEPARATOR, call_name
            )
        # A local function with no single result table (or hidden by a
        # parameter) cannot select an arbitrary same-named method. Preserve
        # the existing fallback for dynamic chains and callable modules.
        callee = receiver.child_by_field_name(cs.FIELD_NAME)
        if callee is not None and callee.type == cs.TS_LUA_IDENTIFIER:
            qualified = f"{module_qn}{cs.SEPARATOR_DOT}{safe_decode_text(callee)}"
            if self.function_registry.get(qualified) == NodeType.FUNCTION:
                return True, None
        return False, None

    def _try_resolve_lua_module_member(
        self,
        imported_qn: str,
        alias: str,
        member: str,
        separator: str,
        call_name: str,
    ) -> tuple[str, str] | None:
        # Prefer the table actually returned by the file. An alias like
        # `builders` must not let `Picker:new` steal `pickers.new`.
        if table := self.import_processor.lua_returned_tables.get(imported_qn):
            owner = f"{imported_qn}{cs.SEPARATOR_DOT}{table}"
            if result := self._lua_table_member(owner, member, separator, call_name):
                return result
        # `require` binds the table a module returns. The module usually names
        # it after the alias (`local Storage = {}` in storage/Storage.lua);
        # otherwise (`local M = {}`) the package-member search finds the one
        # table holding the member. Both spellings throughout: `util:method()`
        # reaches `M:method`, `util.add()` reaches `M.add` (issue #2481).
        for owner_qn in (f"{imported_qn}{cs.SEPARATOR_DOT}{alias}", imported_qn):
            if result := self._lua_table_member(owner_qn, member, separator, call_name):
                return result
        return self._try_resolve_package_member(
            imported_qn, member, cs.SupportedLanguage.LUA
        )

    def _lua_table_candidate(self, qn: str) -> bool:
        # A table member is M:run or M.run below the file, or m.run when the
        # chunk returns `{ run = ... }` itself. A local function that chunk
        # keeps is no candidate for stream.run().
        if cs.LUA_METHOD_SEPARATOR in qn:
            return True
        owner = self._parent_qn(qn)
        module = module_qn_for_entity(qn, self.type_inference.module_qn_to_file_path)
        return bool(
            module
            and (owner != module or not self.function_registry.is_module_private(qn))
            and self.function_registry.get(owner) != cs.NodeLabel.FUNCTION
        )

    def _try_resolve_lua_same_module_member(
        self, call_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        if (split := lua_utils.split_member_call(call_name)) is None:
            return None
        table_path, separator, member = split
        return self._lua_table_member(
            f"{module_qn}{cs.SEPARATOR_DOT}{table_path}", member, separator, call_name
        )

    def _lua_parent_table(self, module: str, table: str) -> str | None:
        imports = self.import_processor
        parent = imports.lua_table_parents.get(module, {}).get(table)
        if not parent:
            return None
        # A required module can sort later and return a differently
        # named table. Resolve the alias after all chunks were indexed.
        if required := imports.import_mapping.get(module, {}).get(parent):
            module = required
            parent = imports.lua_returned_tables.get(required, parent)
        return f"{module}{cs.SEPARATOR_DOT}{parent}"

    def _lua_member_names(
        self, owner: str, member: str, separator: str
    ) -> Iterator[str]:
        # Lua checks the receiver before consulting its metatable. Both
        # spellings on this table take precedence over either on its parent.
        imports = self.import_processor
        seen: set[tuple[str, str]] = set()
        while (owner, member) not in seen:
            seen.add((owner, member))
            module, _, table = owner.rpartition(cs.SEPARATOR_DOT)
            # A copied field on an intermediate table shadows its parents.
            key = f"{table}{cs.SEPARATOR_DOT}{member}"
            if alias := imports.lua_member_aliases.get(module, {}).get(key):
                module = alias.module_qn
                name = (
                    self._lua_export_key(module, alias.name)
                    if alias.imported
                    else alias.name
                )
                table, _, member = name.rpartition(cs.SEPARATOR_DOT)
                if not table:
                    yield f"{module}{cs.SEPARATOR_DOT}{member}"
                    return
                owner = f"{module}{cs.SEPARATOR_DOT}{table}"
                separator = cs.LUA_FIELD_SEPARATOR
                if alias.declared:
                    yield from lua_utils.member_spellings(owner, member, separator)
                    return
                continue
            yield from lua_utils.member_spellings(owner, member, separator)
            parent = self._lua_parent_table(module, table)
            if parent is None:
                return
            owner = parent

    def _lua_table_member(
        self, owner_qn: str, member: str, separator: str, call_name: str
    ) -> tuple[str, str] | None:
        return self._first_lua_member(
            self._lua_member_names(owner_qn, member, separator), call_name
        )

    def _first_lua_member(
        self, names: Iterable[str], call_name: str
    ) -> tuple[str, str] | None:
        for qn in names:
            if qn in self.function_registry:
                logger.debug(
                    "Lua table-member resolution: {call_name} -> {qn}",
                    call_name=call_name,
                    qn=qn,
                )
                return self.function_registry[qn], qn
        return None

    def _try_resolve_package_member(
        self,
        package_qn: str,
        member_name: str,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str] | None:
        # A Go package spans multiple files and cgr qualifies its members by
        # FILE (pkg.file.Func), so an import-mapped package qn plus member name
        # misses the registry by one segment. Search the package's file modules
        # for the member; Go names are unique per package, so at most one
        # function matches (min() keeps a same-named type-method collision
        # deterministic). The module ROOT package maps to the bare project name
        # (no dot), so accept it alongside project-dot-prefixed package qns.
        project_name = self.import_processor.project_name
        if package_qn != project_name and not package_qn.startswith(
            f"{project_name}{cs.SEPARATOR_DOT}"
        ):
            return None
        if language == cs.SupportedLanguage.LUA:
            candidates = self.function_registry.lua_module_members(
                package_qn, member_name
            )
        else:
            member_depth = package_qn.count(cs.SEPARATOR_DOT) + 2
            candidates = [
                qn
                for qn in self.function_registry.find_with_prefix_and_suffix(
                    package_qn, member_name
                )
                if qn.count(cs.SEPARATOR_DOT) == member_depth
                and qn.rsplit(cs.SEPARATOR_DOT, 1)[-1] == member_name
            ]
        if not candidates:
            return None
        member_qn = min(candidates)
        if len(candidates) > 1:
            self.last_verdict = NameMatch(member_qn, len(candidates))
        logger.debug(
            "Package-member resolved call: {member} -> {qn}",
            member=member_name,
            qn=member_qn,
        )
        return self.function_registry[member_qn], member_qn

    def _resolve_imported_class_qn(
        self,
        class_qn: str,
        object_name: str,
        method_name: str,
        separator: str,
        module_qn: str,
    ) -> str:
        if cs.SEPARATOR_DOUBLE_COLON in class_qn:
            class_qn = self._resolve_rust_class_qn(class_qn, module_qn)

        potential_class_qn = f"{class_qn}.{object_name}"
        test_method_qn = f"{potential_class_qn}{separator}{method_name}"
        if test_method_qn in self.function_registry:
            return potential_class_qn
        return class_qn

    def _resolve_rust_class_qn(
        self, class_qn: str, module_qn: str | None = None
    ) -> str:
        # A path into an external crate names that crate's type, which the
        # graph does not hold; a same-named first-party type is not it
        # (issue #2622). Kept raw, it resolves to no class, so the receiver
        # reads as external instead of binding the lookalike's methods.
        if module_qn is not None:
            if self._rust_path_is_external(class_qn, module_qn):
                return class_qn
            if (
                spelled := self._rust_module_path_type(class_qn, module_qn)
            ) is not None:
                return spelled
        # A missing path cannot select whichever same-named type was
        # registered first. Keep an unresolved path when there is no
        # unique candidate, just as for an external receiver.
        name = class_qn.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1]
        return self._rust_reachable_type(name, module_qn) or class_qn

    def _rust_module_path_type(self, path: str, module_qn: str) -> str | None:
        """The registered type a module path written in `module_qn` names.

        `crate::`, `self::`, `super::` and a workspace crate head rewrite the
        way a `use` does, a sibling module head resolves beside the module,
        and a head the file imports (`use crate::a;` then `a::Builder`)
        expands through its import. Matching the leaf by name instead let a
        receiver declared as `crate::a::Builder` bind whichever `Builder`
        came first (PR #2791 review). None when the path leads to no type.
        """
        imports = self.import_processor
        target: str | None = imports._rewrite_rust_local_use_path(path, module_qn)
        if target is not None and cs.SEPARATOR_DOUBLE_COLON in target:
            target = self._rust_local_qn(path, module_qn)
        if target is None:
            head, _, rest = path.partition(cs.SEPARATOR_DOUBLE_COLON)
            mapped = imports.import_mapping.get(module_qn, {}).get(head)
            base = self._rust_local_qn(mapped, module_qn) if mapped else None
            if base is None:
                return None
            target = cs.SEPARATOR_DOT.join(
                [base, *rest.split(cs.SEPARATOR_DOUBLE_COLON)]
            )
        if target == cs.RUST_UNRESOLVABLE_QN:
            return None
        hit = self._follow_rust_scope_target(target)
        return hit[1] if hit is not None and hit[0] in _RS_TYPE_NODE_TYPES else None

    def _try_resolve_module_method(
        self, method_name: str, call_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        method_qn = f"{module_qn}.{method_name}"
        if method_qn in self.function_registry:
            logger.debug(
                "Object method resolved: {call_name} -> {method_qn}",
                call_name=call_name,
                method_qn=method_qn,
            )
            return self.function_registry[method_qn], method_qn
        return None

    def _resolve_self_attribute_call(
        self,
        parts: list[str],
        call_name: str,
        import_map: dict[str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> tuple[str, str] | None:
        attribute_ref = cs.SEPARATOR_DOT.join(parts[:-1])
        method_name = parts[-1]

        if local_var_types and attribute_ref in local_var_types:
            var_type = local_var_types[attribute_ref]
            if class_qn := self._resolve_class_qn_from_type(
                var_type, import_map, module_qn
            ):
                method_qn = f"{class_qn}.{method_name}"
                if method_qn in self.function_registry:
                    logger.debug(
                        "Instance-resolved self-attribute call: {call_name} -> {method_qn} (via {attr_ref}:{var_type})",
                        call_name=call_name,
                        method_qn=method_qn,
                        attr_ref=attribute_ref,
                        var_type=var_type,
                    )
                    return self.function_registry[method_qn], method_qn

                if inherited_method := self._resolve_inherited_method(
                    class_qn, method_name
                ):
                    logger.debug(
                        ls.CALL_INSTANCE_ATTR_INHERITED,
                        call_name=call_name,
                        method_qn=inherited_method[1],
                        attr_ref=attribute_ref,
                        var_type=var_type,
                    )
                    return inherited_method

        return None

    def _resolve_multi_part_call(
        self,
        parts: list[str],
        call_name: str,
        import_map: dict[str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str] | None:
        class_name = parts[0]
        method_name = cs.SEPARATOR_DOT.join(parts[1:])

        if class_name in import_map and (
            imported := self._import_qualified_method(
                import_map[class_name], parts, method_name, call_name, language
            )
        ):
            return imported

        if local_var_types and class_name in local_var_types:
            var_type = local_var_types[class_name]
            if class_qn := self._resolve_class_qn_from_type(
                var_type, import_map, module_qn
            ):
                if language in cs.JS_TS_LANGUAGES and len(parts) == 2:
                    # The typed lookup answered for this instance already,
                    # nothing when a field hides the method (issue #3672).
                    return self._js_instance_member(class_qn, method_name)
                if typed := self._typed_local_method(
                    class_qn, method_name, call_name, class_name, var_type
                ):
                    return typed

        return self._resolve_field_hop_method(
            parts, call_name, import_map, module_qn, local_var_types, language
        )

    def _follow_python_runtime_export(self, qualified_name: str) -> str:
        return follow_reexports(
            qualified_name,
            self.import_processor.python_runtime_exports,
            self.function_registry,
            python_stars=self.import_processor.python_runtime_star_rules,
        )

    def _import_qualified_method(
        self,
        class_qn: str,
        parts: list[str],
        method_name: str,
        call_name: str,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str] | None:
        """`method_name` on the module or class the call's first part imports."""
        method_qn = f"{class_qn}.{method_name}"
        if language == cs.SupportedLanguage.PYTHON:
            method_qn = self._follow_python_runtime_export(method_qn)
        if method_qn in self.function_registry:
            logger.debug(
                ls.CALL_IMPORT_QUALIFIED,
                call_name=call_name,
                method_qn=method_qn,
            )
            return self.function_registry[method_qn], method_qn
        # An import map that points at the leaf module can repeat the
        # module's tail in the call spelling (#1526). Plain Python imports
        # now bind the package, so the direct check above handles them.
        return self._import_tail_qualified(class_qn, parts, call_name, language)

    def _typed_local_method(
        self,
        class_qn: str,
        method_name: str,
        call_name: str,
        class_name: str,
        var_type: str,
    ) -> tuple[str, str] | None:
        """`method_name` on a typed local's class, or inherited by it."""
        method_qn = f"{class_qn}.{method_name}"
        if method_qn in self.function_registry:
            logger.debug(
                ls.CALL_INSTANCE_QUALIFIED,
                call_name=call_name,
                method_qn=method_qn,
                class_name=class_name,
                var_type=var_type,
            )
            return self.function_registry[method_qn], method_qn

        if inherited_method := self._resolve_inherited_method(class_qn, method_name):
            logger.debug(
                "Instance-resolved inherited call: {call_name} -> {method_qn} (via {class_name}:{var_type})",
                call_name=call_name,
                method_qn=inherited_method[1],
                class_name=class_name,
                var_type=var_type,
            )
            return inherited_method
        return None

    def _import_tail_qualified(
        self,
        class_qn: str,
        parts: list[str],
        call_name: str,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str] | None:
        """`parts` re-spells the tail of the imported module `class_qn`."""
        for cut in range(len(parts) - 1, 1, -1):
            tail = cs.SEPARATOR_DOT.join(parts[:cut])
            if class_qn != tail and not class_qn.endswith(cs.SEPARATOR_DOT + tail):
                continue
            method_qn = f"{class_qn}.{cs.SEPARATOR_DOT.join(parts[cut:])}"
            if language == cs.SupportedLanguage.PYTHON:
                method_qn = self._follow_python_runtime_export(method_qn)
            if method_qn in self.function_registry:
                logger.debug(
                    ls.CALL_IMPORT_QUALIFIED, call_name=call_name, method_qn=method_qn
                )
                return self.function_registry[method_qn], method_qn
        return None

    def _resolve_field_hop_method(
        self,
        parts: list[str],
        call_name: str,
        import_map: dict[str, str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        language: cs.SupportedLanguage | None,
    ) -> tuple[str, str] | None:
        # A paren-free field-hop receiver called inline (gin's `c.writermem.reset`):
        # `c` is a typed local (Context), each middle segment is a struct FIELD whose
        # recorded type advances the receiver (writermem -> responseWriter), and the
        # final segment is a method on the last field's type. Resolves ONLY when every
        # middle segment is a known field and the method exists (never a name-only
        # fallback), so it can revive a dropped edge but never mis-bind. Distinct
        # from the stored-local field-hop (`root := e.field.get(); root.m()`) which is
        # already typed via _enrich_go_call_locals; this is the no-local direct form.
        if len(parts) < 3 or not local_var_types:
            return None
        class_qn = self._field_receiver_qn(
            parts, import_map, module_qn, local_var_types, language
        )
        if not class_qn:
            return None
        method_name = parts[-1]
        method_qn = f"{class_qn}.{method_name}"
        if method_qn in self.function_registry:
            logger.debug(
                ls.CALL_INSTANCE_QUALIFIED,
                call_name=call_name,
                method_qn=method_qn,
                class_name=parts[0],
                var_type=local_var_types[parts[0]],
            )
            return self.function_registry[method_qn], method_qn
        return self._resolve_inherited_method(class_qn, method_name)

    def _go_calls_field(self, call: _CallSite) -> bool:
        if not call.local_var_types or cs.SEPARATOR_DOT not in call.call_name:
            return False
        parts = call.call_name.split(cs.SEPARATOR_DOT)
        class_qn = self._field_receiver_qn(
            parts,
            self.import_processor.import_mapping.get(call.module_qn) or {},
            call.module_qn,
            call.local_var_types,
            call.language,
        )
        return bool(
            class_qn
            and parts[-1] in self.type_inference.class_field_types.get(class_qn, {})
        )

    def _field_receiver_qn(
        self,
        parts: list[str],
        import_map: dict[str, str],
        module_qn: str,
        local_var_types: dict[str, str],
        language: cs.SupportedLanguage | None,
    ) -> str | None:
        current_type = local_var_types.get(parts[0])
        if not current_type:
            return None
        class_qn = self._resolve_class_qn_from_type(current_type, import_map, module_qn)
        for field in parts[1:-1]:
            if not class_qn:
                return None
            class_qn = self._field_hop_class_qn(class_qn, field, module_qn, language)
        return class_qn

    def _field_hop_class_qn(
        self,
        class_qn: str,
        field: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> str:
        if field_type := self.type_inference.class_field_types.get(class_qn, {}).get(
            field
        ):
            return self._field_type_class_qn(field_type, class_qn, module_qn)
        if language == cs.SupportedLanguage.DART:
            member = self._try_resolve_method(
                class_qn, field
            ) or self._dart_extension_member(class_qn, field, module_qn)
            if member and self.function_registry.is_property(member[1]):
                return self._dart_member_return_type(class_qn, field, module_qn) or ""
        return ""

    def operator_dunder_targets(
        self,
        operand_text: str,
        dunder: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> set[tuple[str, str]]:
        # Operator syntax dispatches to a dunder on the operand's type. Resolve only
        # when the operand type is known; never via the name-only trie fallback, so a
        # builtin container does not borrow a first-party dunder. A Protocol-typed
        # operand dispatches to the dunder on each structural implementer (which may
        # define the dunder even when the Protocol stub does not, e.g. __len__).
        return {
            target
            for _receiver, target in self.operator_dunder_receivers(
                operand_text, dunder, module_qn, local_var_types
            )
        }

    def operator_dunder_receivers(
        self,
        operand_text: str,
        dunder: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> set[tuple[str, tuple[str, str]]]:
        """`operator_dunder_targets`, each with the concrete class it was
        found on: a Protocol-typed operand's conformer, or the operand's own
        class when the method is a base's."""
        if not local_var_types or not (var_type := local_var_types.get(operand_text)):
            return set()
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        class_qn = self._resolve_class_qn_from_type(
            var_type, import_map, module_qn, allow_class_object=False
        )
        if not class_qn:
            return set()
        if class_qn in self._protocol_classes():
            # Naming convention (XxxProtocol -> Xxx) is robust when it applies;
            # structural conformance covers protocols whose implementer is named
            # differently. Union both so neither gap drops a concrete target.
            classes = set(self._protocol_structural_implementers(class_qn))
            if named_impl := self._protocol_impl_map().get(class_qn):
                classes.add(named_impl)
        else:
            classes = {class_qn}
        receivers: set[tuple[str, tuple[str, str]]] = set()
        for candidate in classes:
            if resolved := self._try_resolve_method(candidate, dunder):
                receivers.add((candidate, resolved))
        return receivers

    def _protocol_structural_implementers(self, protocol_qn: str) -> set[str]:
        # Classes that define every method declared on the Protocol (own or
        # inherited). Used to dispatch operator dunders to the concrete type when the
        # Protocol/implementer names don't follow the XxxProtocol convention.
        if protocol_qn in self._struct_impl_cache:
            return self._struct_impl_cache[protocol_qn]
        protocol_methods = self._protocol_method_names(protocol_qn)
        result: set[str] = set()
        if protocol_methods:
            result = self._classes_defining_all(protocol_methods)
        self._struct_impl_cache[protocol_qn] = result
        return result

    def _protocol_method_names(self, protocol_qn: str) -> set[str]:
        """The names of the methods a Protocol and its Protocol bases declare.

        An inherited method is required as much as an own one, and the
        `@overload` stubs of one method are one name, though the registry
        keeps each under its own `@<line>` marker.
        """
        sep = cs.SEPARATOR_DOT
        protocols = self._protocol_classes()
        names: set[str] = set()
        pending = [protocol_qn]
        seen: set[str] = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            names.update(
                qn_markers.strip_dup_marker(qn.rsplit(sep, 1)[-1])
                for qn, node_type in self.function_registry.find_with_prefix(current)
                if node_type == NodeType.METHOD and qn.rsplit(sep, 1)[0] == current
            )
            pending.extend(
                base
                for base in self.class_inheritance.get(current, ())
                if base in protocols
            )
        return names

    def _classes_defining_all(self, protocol_methods: set[str]) -> set[str]:
        result: set[str] = set()
        protocols = self._protocol_classes()
        for candidate in self.class_inheritance:
            if candidate in protocols:
                continue
            if all(
                self._try_resolve_method(candidate, method)
                for method in protocol_methods
            ):
                result.add(candidate)
        return result

    def scala_companion_callable(
        self,
        companion_qn: str,
        member: str,
        choose: Callable[[list[str]], str] | None = None,
    ) -> tuple[str, str] | None:
        # Nested constructors and methods can both be called through an object.
        qualified = f"{companion_qn}{cs.SEPARATOR_DOT}{member}"
        if self.function_registry.get(qualified) == NodeType.CLASS:
            return cs.NodeLabel.CLASS, qualified
        return self.scala_member(companion_qn, member, choose)

    def resolve_scala_selection(
        self,
        receiver_type: str,
        member: str,
        module_qn: str,
        class_context: str | None,
        position: int,
        *,
        object_scope: str | None = None,
        called: bool = False,
        choose: Callable[[list[str]], str] | None = None,
    ) -> tuple[str, str] | None:
        """Resolve a Scala selection with or without an argument list.

        A `val` read and a parameterless call are spelled alike (`c.size`), so
        only a receiver whose class is KNOWN decides: `this`, a local typed by
        its binding, or an object named outright. `receiver_type` is the type
        name written for it, or `this`. Only a call through a companion can
        select a nested constructor. A bare selection requires a method.
        """
        if receiver_type == cs.SCALA_THIS:
            class_qn = class_context
        elif object_scope:
            class_qn = self.scala_object_qn(
                receiver_type, module_qn, position, object_scope
            )
            if called and class_qn and class_qn.endswith(cs.SCALA_COMPANION_SUFFIX):
                return self.scala_companion_callable(class_qn, member, choose)
        elif self.function_registry.get(receiver_type) == NodeType.CLASS:
            class_qn = receiver_type
        else:
            class_qn = self.scala_class_qn(receiver_type, module_qn, position)
        if class_qn is None:
            return None
        return self.scala_member(class_qn, member, choose)

    def scala_member(
        self,
        class_qn: str,
        member: str,
        choose: Callable[[list[str]], str] | None = None,
    ) -> tuple[str, str] | None:
        """The method `member` names on an instance of `class_qn`.

        `choose` picks by the call's arguments among the methods found, listed
        in lookup order: what each parent defines are overloads of one another,
        so the first one found need not be the one called.
        """
        return self._scala_first_member(
            self._scala_linearization(class_qn), member, choose
        )

    def scala_super_member(
        self,
        class_qn: str | None,
        member: str,
        parent: str | None,
        choose: Callable[[list[str]], str] | None = None,
    ) -> tuple[str, str] | None:
        if not class_qn:
            return None
        if parent is None:
            owners = self._scala_linearization(class_qn)[1:]
        else:
            # A qualified super selects one direct parent and cannot fall
            # back to another.
            owners = next(
                (
                    self._scala_linearization(base)
                    for base in self.class_inheritance.get(class_qn, [])
                    if base.rpartition(cs.SEPARATOR_DOT)[2] == parent
                ),
                [],
            )
        return self._scala_first_member(owners, member, choose)

    def _scala_linearization(self, class_qn: str) -> list[str]:
        # The class, then its ancestors in the order Scala searches them: the
        # rightmost parent first, and an ancestor two parents share after both
        # of them, since either may override it. That is a post-order walk
        # over the parents as written, read backwards.
        order: list[str] = []
        seen = {class_qn}
        stack = [(class_qn, iter(self._scala_parents(class_qn)))]
        while stack:
            current, bases = stack[-1]
            base = next((b for b in bases if b not in seen), None)
            if base is None:
                order.append(current)
                stack.pop()
                continue
            seen.add(base)
            stack.append((base, iter(self._scala_parents(base))))
        order.reverse()
        return order

    def _scala_parents(self, class_qn: str) -> list[str]:
        # A base that is a Java class, or nested in an object, keeps the path
        # a Scala file writes it by, which is no name in the graph.
        bases = self.class_inheritance.get(class_qn, [])
        if all(base in self.function_registry for base in bases):
            return bases
        module_qn = module_qn_for_entity(
            class_qn, self.type_inference.module_qn_to_file_path
        )
        if module_qn is None:
            return bases
        return [
            base
            if base in self.function_registry
            else self.scala_class_qn(base, module_qn) or base
            for base in bases
        ]

    def _scala_first_member(
        self,
        owners: list[str],
        member: str,
        choose: Callable[[list[str]], str] | None,
    ) -> tuple[str, str] | None:
        found = [qn for owner in owners for qn in self._scala_own_member(owner, member)]
        if not found:
            return None
        if choose is None or len(found) == 1:
            return cs.NodeLabel.METHOD, found[0]
        return cs.NodeLabel.METHOD, choose(found)

    def _scala_own_member(self, owner: str, member: str) -> list[str]:
        qn = f"{owner}{cs.SEPARATOR_DOT}{member}"
        if self.function_registry.get(qn) == NodeType.METHOD:
            return [qn]
        if self._module_language(owner) != cs.SupportedLanguage.JAVA:
            return []
        # A Java method's name holds its parameter types.
        java = self.type_inference.java_type_inference
        return java.declared_methods(owner, member)

    def scala_object_qn(
        self, name: str, module_qn: str, position: int, scope: str
    ) -> str | None:
        # A nested object hides a file-level object of the same name. The
        # member lookup is in the value namespace, unlike a type annotation.
        while scope and scope != module_qn:
            local = f"{scope}{cs.SEPARATOR_DOT}{name}"
            if self.function_registry.get(local) == NodeType.CLASS:
                return self.scala_companion(local) or local
            scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
        if class_qn := self.scala_class_qn(name, module_qn, position, is_object=True):
            return self.scala_companion(class_qn) or class_qn
        return None

    def scala_companion(self, class_qn: str) -> str | None:
        companion = class_qn + cs.SCALA_COMPANION_SUFFIX
        if self.function_registry.get(companion) == NodeType.CLASS:
            return companion
        return None

    def scala_class_qn(
        self,
        written: str,
        module_qn: str,
        position: int | None = None,
        *,
        is_object: bool = False,
    ) -> str | None:
        """The registered class a type name written in a Scala file names.

        `is_object` reads the name as a value, which selects an object: only
        the two kinds of alias tell them apart.
        """
        names = self.import_processor
        seen: set[str] = set()
        while (
            class_qn := names.scala_type_qn(module_qn, written, position)
        ) is not None and class_qn not in seen:
            if self.function_registry.get(class_qn) == NodeType.CLASS:
                return class_qn
            seen.add(class_qn)
            if (alias := names.scala_alias(class_qn, is_object=is_object)) is None:
                break
            module_qn, position, written = alias
        return self._scala_java_class(written, module_qn, position)

    def _scala_java_class(
        self, written: str, module_qn: str, position: int | None
    ) -> str | None:
        # Scala and Java compile into one set of packages, so a Scala file
        # names a Java class as it does a Scala one. The class is known by
        # the package its own file declares.
        simple = written.rpartition(cs.SEPARATOR_DOT)[2]
        java = self.type_inference.java_type_inference
        by_path: dict[str | None, list[str]] = {}
        for qn in self.function_registry.find_ending_with(simple):
            if (
                self.function_registry[qn] in _SCALA_NAMEABLE_JAVA_TYPES
                and self._module_language(qn) == cs.SupportedLanguage.JAVA
            ):
                by_path.setdefault(java.declared_type_path(qn), []).append(qn)
        if not by_path:
            return None
        for path in self.import_processor.scala_type_paths(
            module_qn, written, position
        ):
            if found := by_path.get(path):
                return found[0] if len(found) == 1 else None
        return None

    def resolve_scala_callee(
        self, call_name: str, module_qn: str, position: int, constructing: bool
    ) -> tuple[bool, tuple[str, str] | None]:
        """A Scala callee named through the imports in scope where it is called.

        Decided (True) for a `new C(...)` the compiler's lookup reaches, and
        for any name a package block around the call imports: that block's
        import is the only binding visible there, so the file-level map, which
        a sibling block may share a name with, must not answer. Undecided
        otherwise.
        """
        if constructing and (
            class_qn := self.scala_class_qn(call_name, module_qn, position)
        ):
            return True, (cs.NodeLabel.CLASS, class_qn)
        head, _, rest = call_name.partition(cs.SEPARATOR_DOT)
        imported = self.import_processor.scala_block_import(module_qn, head, position)
        if imported is None:
            return False, None
        target = f"{imported}{cs.SEPARATOR_DOT}{rest}" if rest else imported
        kind = self.function_registry.get(target)
        if kind is None or (constructing and kind != NodeType.CLASS):
            return True, None
        return True, (kind, target)

    def resolve_builtin_call(self, call_name: str) -> tuple[str, str] | None:
        if call_name in cs.JS_BUILTIN_PATTERNS:
            return (cs.NodeLabel.FUNCTION, f"{cs.BUILTIN_PREFIX}.{call_name}")

        for suffix, method in cs.JS_FUNCTION_PROTOTYPE_SUFFIXES.items():
            if call_name.endswith(suffix):
                return (
                    cs.NodeLabel.FUNCTION,
                    f"{cs.BUILTIN_PREFIX}{cs.SEPARATOR_DOT}Function{cs.SEPARATOR_PROTOTYPE}{method}",
                )

        if cs.SEPARATOR_PROTOTYPE in call_name and (
            call_name.endswith(cs.JS_SUFFIX_CALL)
            or call_name.endswith(cs.JS_SUFFIX_APPLY)
        ):
            base_call = call_name.rsplit(cs.SEPARATOR_DOT, 1)[0]
            return (cs.NodeLabel.FUNCTION, base_call)

        return None

    def cpp_member_operator(
        self, call_name: str, operand_type_qn: str
    ) -> tuple[str, str] | None:
        # Operand-type-directed operator binding: the overload is either a
        # member of the operand's own class or a free overload beside it. A
        # typed operand with NEITHER is a builtin operation (enum/int
        # comparison) with no first-party callee; nlohmann's
        # `token == token_type::x` must not rebind to an unrelated class's
        # operator== and fan out to all its overload variants.
        # _try_resolve_method covers both the direct member and one
        # INHERITED from a base (Derived : Base with Base::operator==).
        return self._try_resolve_method(operand_type_qn, call_name)

    def cpp_free_operator_for_type(
        self, call_name: str, operand_type_qn: str, position: int, arity: int
    ) -> tuple[str, str] | None:
        # ADL: a free overload may live in ANY enclosing namespace of the
        # operand's type, not only its immediate parent scope. Sharing the
        # name is not enough: `1 + v` with V converting to int is built-in
        # `+` even beside an unrelated `operator+(W, W)`, so an overload set
        # counts only when one of its declarations takes the operand's class
        # at the operand's position (issue #2554 review).
        parts = operand_type_qn.split(cs.SEPARATOR_DOT)
        for depth in range(len(parts) - 1, 0, -1):
            scope = cs.SEPARATOR_DOT.join(parts[:depth])
            free_qn = f"{scope}{cs.SEPARATOR_DOT}{call_name}"
            if free_qn in self.function_registry and any(
                self._cpp_operator_accepts(signature, operand_type_qn, position, arity)
                for signature in self._cpp_free_operator_signatures(free_qn)
            ):
                return (self.function_registry[free_qn], free_qn)
        return None

    def _cpp_operator_accepts(
        self,
        signature: CppOperatorSignature,
        operand_type_qn: str,
        position: int,
        arity: int,
    ) -> bool:
        # The parameter at the operand's position takes its class by value
        # or reference (a base class too), or is a template parameter that
        # deduces to it; a pointer parameter never takes a class value.
        if len(signature.parameters) != arity:
            return False
        param = signature.parameters[position]
        if param.indirection or not param.type_name:
            return False
        if param.type_name in signature.template_params:
            return True
        import_map = self.import_processor.import_mapping.get(signature.module_qn, {})
        param_qn = self._resolve_class_qn_from_type(
            param.type_name, import_map, signature.module_qn
        )
        return bool(param_qn) and param_qn in self._mro(operand_type_qn)

    def _cpp_free_operator_signatures(
        self, free_qn: str
    ) -> tuple[CppOperatorSignature, ...]:
        # Parameter types are not stored on C++ Function nodes, so they are
        # read from the declaring module's AST: one walk per module collects
        # every free operator it declares, a prototype included. The AST
        # rather than the definition pass's span records, so an incremental
        # run that did not re-parse the module reads the same signatures.
        module_qn = free_qn
        module_paths = self.type_inference.module_qn_to_file_path
        while module_qn and module_qn not in module_paths:
            module_qn = module_qn.rpartition(cs.SEPARATOR_DOT)[0]
        if not module_qn:
            return ()
        if (by_qn := self._cpp_free_operators.get(module_qn)) is None:
            by_qn = self._cpp_free_operators[module_qn] = (
                self._collect_cpp_free_operators(module_qn)
            )
        return by_qn.get(free_qn, ())

    def _collect_cpp_free_operators(
        self, module_qn: str
    ) -> dict[str, tuple[CppOperatorSignature, ...]]:
        found: dict[str, list[CppOperatorSignature]] = {}
        root = self._cached_module_root(module_qn)
        if root is None:
            return {}
        engine = self.type_inference.cpp_type_inference
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type == cs.TS_CPP_COMPOUND_STATEMENT:
                continue
            stack.extend(node.children)
            if (
                node.type not in cs.CPP_FREE_FUNCTION_DECLARATION_TYPES
                or node.parent is None
                or node.parent.type == cs.CppNodeType.FIELD_DECLARATION_LIST
                or not (name := cpp_utils.extract_function_name(node))
                or not name.startswith(cs.OPERATOR_PREFIX)
                or (params := c_family_parameter_list(node)) is None
            ):
                continue
            found.setdefault(
                cpp_utils.build_qualified_name(node, module_qn, name), []
            ).append(
                CppOperatorSignature(
                    module_qn,
                    engine.parameter_types(params),
                    engine.collect_template_param_names(node),
                )
            )
        return {qn: tuple(signatures) for qn, signatures in found.items()}

    def cpp_operand_class_qn(
        self,
        operand_name: str | None,
        local_var_types: dict[str, str] | None,
        module_qn: str,
    ) -> str | None:
        # A bare-identifier operand with a locally inferred type resolves
        # to a REGISTERED first-party type qn, or nothing: only a known
        # class type can select an operator overload (issue #2554).
        if not operand_name or not local_var_types:
            return None
        var_type = local_var_types.get(operand_name)
        if not var_type:
            return None
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        resolved = self._resolve_class_qn_from_type(var_type, import_map, module_qn)
        if resolved and resolved in self.function_registry:
            return resolved
        return None

    def resolve_cpp_operator_call(
        self, call_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        if not call_name.startswith(cs.OPERATOR_PREFIX):
            return None

        # A user-defined overload always beats the builtin: the old table
        # of synthetic `builtin.cpp.operator_*` qns shadowed real overloads
        # and produced edges to nodes that never exist (dropped by the
        # database). A primitive builtin operator is not a first-party
        # callee, so with no registered overload there is no edge at all.
        if possible_matches := self.function_registry.find_ending_with(call_name):
            same_module_ops = [
                qn
                for qn in possible_matches
                if qn.startswith(module_qn) and call_name in qn
            ]
            candidates = same_module_ops or possible_matches
            candidates.sort(key=lambda qn: (len(qn), qn))
            best = candidates[0]
            return (self.function_registry[best], best)

        return None

    @staticmethod
    def _join_js_new_namespace_part(
        parts: list[str], language: cs.SupportedLanguage | None
    ) -> list[str]:
        # The dot in `new ns.Box<T>()` is part of the constructor. Keep
        # the entire expression for construction_at to check against the
        # source tree, just like the parenthesized form.
        if (
            language in cs.JS_TS_LANGUAGES
            and len(parts) > 1
            and parts[0].split(maxsplit=1)[:1] == [cs.JS_NEW_KEYWORD]
            and cs.CHAR_PAREN_OPEN not in parts[0]
            and cs.CHAR_PAREN_OPEN in parts[1]
        ):
            return [cs.SEPARATOR_DOT.join(parts[:2]), *parts[2:]]
        return parts

    def _chain_base_type(
        self,
        object_expr: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        caller_qn: str | None,
        language: cs.SupportedLanguage | None,
        call_point: int | None,
        receiver: cs.CallReceiver,
    ) -> tuple[str | None, list[str]] | None:
        """The type a receiver chain starts from, and the parts of the chain."""
        parts = _split_receiver_chain(object_expr)
        if parts is None:
            return None
        parts = self._join_js_new_namespace_part(parts, language)
        base = parts[0]
        if not base:
            return None
        if cs.CHAR_PAREN_OPEN in base:
            # A Rust chain rooted in an associated-function call
            # (`Ping::new(msg).into_frame()`): type the base from the assoc fn's
            # recorded return type. A bare-identifier factory call
            # (`parser(ia, cb).parse()`, C++): type it from the factory's recorded
            # return type. Other paren bases stay unresolved.
            current_type = self._infer_rust_assoc_base_type(
                base, module_qn, call_point, _rust_caller(language, caller_qn)
            ) or self._infer_call_base_type(
                base,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language,
                call_point,
                receiver,
            )
            return current_type, parts
        if language == cs.SupportedLanguage.DART:
            if base.startswith(cs.DART_LITERAL_PREFIX):
                return base, parts
            if base == cs.KEYWORD_SUPER:
                return self._dart_super_chain(parts, module_qn, class_context)
        if (
            folded := self._fold_import_prefix_hop(
                parts, module_qn, local_var_types, call_point, language
            )
        ) is not None:
            # `p.Box(1).height` under `import '...' as p;`: the base names an
            # IMPORT, not a local, so the local lookup below would end the
            # chain before the construction hop is seen (issue #2033). Fold
            # the prefix into the next hop and type that hop instead.
            return folded
        if (
            folded := self._fold_js_call_hop(
                parts,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language,
                call_point,
            )
        ) is not None:
            return folded
        return _chain_local_type(parts, local_var_types, language)

    def _dart_super_chain(
        self, parts: list[str], module_qn: str, class_context: str | None
    ) -> tuple[str | None, list[str]] | None:
        # `super.field.run()`: the member is the superclass's.
        if not class_context or len(parts) < 2:
            return None
        hop = parts[1].partition(cs.CHAR_PAREN_OPEN)[0]
        return self._dart_super_member_type(class_context, hop, module_qn), parts[1:]

    def _rust_guard_chain_type(
        self,
        base_type: str | None,
        parts: list[str],
        module_qn: str,
        caller_qn: str | None,
    ) -> str | None:
        # Use the same field, guard and result hops as a let binding
        # for a direct chain like self.m.lock().unwrap().count() (#3089).
        hops = [part.partition(cs.CHAR_PAREN_OPEN)[0].strip() for part in parts]
        if not base_type or not any(
            hop in cs.RS_GUARD_ACCESSORS or hop in cs.RS_RESULT_UNWRAP_METHODS
            for hop in hops
        ):
            return None
        return self.type_inference._walk_rust_hops(
            base_type,
            hops,
            module_qn,
            calls=[cs.CHAR_PAREN_OPEN in part for part in parts],
            scoped=lambda name: self._rust_scoped_type(name, module_qn, caller_qn),
        )

    def _rust_type_beside(self, returned: str, owner: str) -> str:
        # A builder that returns its own type keeps its defining
        # crate even beside another crate's identical API.
        scope, _, leaf = owner.rpartition(cs.SEPARATOR_DOT)
        if returned == leaf:
            return owner
        if scope and cs.SEPARATOR_DOUBLE_COLON in returned:
            return self._rust_module_path_type(returned, scope) or returned
        return self.type_inference.rust_type_beside(returned, owner)

    def _infer_chained_object_type(
        self,
        object_expr: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None = None,
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
        receiver: cs.CallReceiver = cs.CallReceiver.OTHER,
    ) -> str | None:
        # Type of a chained receiver expression like `c.Root()` using the shared
        # method_return_types map: the base is a typed local (`c` -> Command), and
        # each `.method()` hop advances the type by that method's return type
        # (Root() -> Command). Language-agnostic; returns the bare type name of the
        # final hop, or None if any hop is untyped/unknown (then the chain stays
        # unresolved). No early-out on an empty method_return_types map: a
        # constructor-temporary base (`Reader<T>(...).m()`) types itself from the
        # class registry alone.
        typed = self._chain_base_type(
            object_expr,
            module_qn,
            local_var_types,
            class_context,
            caller_qn,
            language,
            call_point,
            receiver,
        )
        if typed is None:
            return None
        current_type, parts = typed
        if language == cs.SupportedLanguage.RUST and (
            result := self._rust_guard_chain_type(
                current_type, parts[1:], module_qn, caller_qn
            )
        ):
            return result
        for part in parts[1:]:
            if not current_type:
                return None
            if cs.CHAR_PAREN_OPEN not in part:
                current_type = self._chain_field_type(
                    current_type, part, module_qn, language
                )
                continue
            method = part.split(cs.CHAR_PAREN_OPEN, 1)[0]
            if language == cs.SupportedLanguage.DART:
                current_type = self._dart_member_return_type(
                    self.resolve_dart_written_type(current_type, module_qn),
                    method,
                    module_qn,
                )
                continue
            returned = self._member_hop_type(
                current_type, method, module_qn, language, caller_qn
            )
            if language == cs.SupportedLanguage.RUST and returned:
                owner = self._chain_class_qn(current_type, module_qn, caller_qn)
                returned = self._rust_type_beside(returned, owner)
            current_type = returned
        return current_type

    def _chain_field_type(
        self,
        receiver: str,
        field: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> str | None:
        if language == cs.SupportedLanguage.PYTHON:
            owner = self._chain_class_qn(receiver, module_qn)
            python = self.type_inference.python_type_inference
            return python._class_member_types_by_qn(owner).get(field)
        if language == cs.SupportedLanguage.DART:
            owner = self.resolve_dart_written_type(receiver, module_qn)
            field_type = self.type_inference.class_field_types.get(owner, {}).get(field)
            if field_type:
                return self._field_type_class_qn(field_type, owner, module_qn)
        return None

    def _member_hop_type(
        self,
        receiver_type: str,
        method: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        caller_qn: str | None,
    ) -> str | None:
        # What `receiver.method()` hands the next hop. A receiver that is a
        # JS/TS class itself (`C.self()` from a static `return this`) reaches
        # only its static members, its ancestors' included.
        if (
            language == cs.SupportedLanguage.RUST
            and method in cs.RS_RESULT_UNWRAP_METHODS
        ):
            outer, _, inner = receiver_type.partition(cs.CHAR_ANGLE_OPEN)
            if outer in cs.RS_RESULT_WRAPPERS and inner.endswith(cs.CHAR_ANGLE_CLOSE):
                return inner[:-1]
        if (class_value := _class_value_of(receiver_type)) is not None:
            found = self._js_static_member(class_value, method)
            if found is None:
                return None
            return self._hop_return_type(found[0], language, True, class_value)
        class_qn = self._chain_class_qn(
            receiver_type, module_qn, _rust_caller(language, caller_qn)
        )
        if language == cs.SupportedLanguage.PYTHON:
            python = self.type_inference.python_type_inference
            return python._get_method_return_type_from_ast(
                f"{class_qn}{cs.SEPARATOR_DOT}{method}"
            )
        return self._hop_return_type(
            f"{class_qn}{cs.SEPARATOR_DOT}{method}", language, False, class_qn
        )

    def _hop_return_type(
        self,
        callable_qn: str,
        language: cs.SupportedLanguage | None,
        static: bool = False,
        receiver: str | None = None,
    ) -> str | None:
        # The type a call to `callable_qn` hands the next hop. Most languages
        # record it as they ingest; a JS/TS return is read off the callee's
        # declaration on demand (issue #2468), and a `this` return names the
        # class it is called through (`receiver`). A hop's receiver is an
        # instance, so it reaches the instance member unless told otherwise.
        if language == cs.SupportedLanguage.RUST:
            return self.type_inference.rust_callable_return_type(callable_qn)
        recorded = self.type_inference.method_return_types.get(callable_qn)
        if recorded is None and language in cs.JS_TS_LANGUAGES:
            if receiver and not static and callable_qn not in self.function_registry:
                method = callable_qn.rpartition(cs.SEPARATOR_DOT)[2]
                if inherited := self._resolve_inherited_method(receiver, method):
                    callable_qn = inherited[1]
            return _bind_receiver(self._js_return_class(callable_qn, static), receiver)
        return recorded

    def _js_static_member(self, class_qn: str, method: str) -> tuple[str, int] | None:
        """`(member qn, line)` of the static `method` the class reaches: its
        own, else the nearest ancestor's. The walk stops at the first class
        declaring a static of that name, field or accessor included, which
        hides every parent's; one with no method body answers nothing.
        Instance members are a different namespace and never answer."""
        for owner in self._mro(class_qn):
            declared, line = self.type_inference.js_static_member(owner, method)
            if declared:
                return (
                    (f"{owner}{cs.SEPARATOR_DOT}{method}", line)
                    if line is not None
                    else None
                )
        return None

    def _js_chained_instance_target(
        self, class_qn: str, method_qn: str
    ) -> tuple[str, str] | None:
        # A call result typed as an instance must select the instance twin
        # before the receiver's type is lost at the end of the chain.
        registry = self.function_registry
        if registry.is_static(method_qn):
            method = method_qn.rpartition(cs.SEPARATOR_DOT)[2]
            return self._js_instance_member(class_qn, method)
        return registry[method_qn], method_qn

    def js_is_static_member(self, member_qn: str) -> bool:
        """Whether a registered JS/TS class member is a static one.

        A field that holds an arrow registers without its `static` keyword,
        so the class body answers for it.
        """
        if self.function_registry.is_static(member_qn):
            return True
        owner, _, method = qn_markers.strip_dup_marker(member_qn).rpartition(
            cs.SEPARATOR_DOT
        )
        if not self.type_inference.js_static_member(owner, method)[0]:
            return False
        target = self._js_static_member_target(owner, method)
        return target is not None and target[1] == member_qn

    def _js_static_member_target(
        self, class_qn: str, method: str
    ) -> tuple[str, str] | None:
        # A static and an instance member of one name register as `m` and
        # `m@<line>`, the first in the source taking the plain name; the
        # static one's line says which it is.
        found = self._js_static_member(class_qn, method)
        if found is None:
            return None
        member_qn, line = found
        variants = self.function_registry.variants(member_qn)
        # Both members may be on the same line. A unique static modifier
        # identifies the method even then (#3682).
        static = [qn for qn in variants if self.function_registry.is_static(qn)]
        if len(static) == 1:
            return self.function_registry[static[0]], static[0]
        marked = {
            marker: variant
            for variant in variants
            if (marker := qn_markers.marker_line(variant)) is not None
        }
        if line in marked:
            variant = marked[line]
        elif member_qn in self.function_registry and all(
            marker > line for marker in marked
        ):
            variant = member_qn
        else:
            return None
        return self.function_registry[variant], variant

    def _callee_return_type(
        self, callee_qn: str, language: cs.SupportedLanguage | None
    ) -> str | None:
        # Read right after the callee resolved. A JS/TS callee bound only by
        # name is a guess, and typing the rest of the chain from its return
        # would build every later hop on that guess.
        if (
            language in cs.JS_TS_LANGUAGES
            and self.last_resolution != cs.EdgeResolution.EXACT
        ):
            return None
        return self._hop_return_type(callee_qn, language)

    def _js_return_class(
        self, callable_qn: str, static: bool, *, awaited: bool = False
    ) -> str | None:
        # Only a class registered under the qn the declaring module resolved
        # counts: a name that module could not place is not looked up again
        # from the caller, where a same-named class may answer.
        key = (callable_qn, static, awaited)
        if key in self._js_return_class_cache:
            return self._js_return_class_cache[key]
        returned = self.js_returned_class(
            self.type_inference.js_callable_return_type(
                callable_qn, static, awaited=awaited
            )
        )
        self._js_return_class_cache[key] = returned
        return returned

    def js_returned_class(self, returned: str | None) -> str | None:
        """What a callable's return names: a registered class, or the marker
        of the receiver it was called through."""
        if returned in _JS_RECEIVER_MARKERS:
            return returned
        if not returned or cs.SEPARATOR_DOT not in returned:
            return None
        class_qn = self._follow_reexports(returned)
        is_class = self.function_registry.get(class_qn) == NodeType.CLASS
        return class_qn if is_class else None

    def _fold_js_call_hop(
        self,
        parts: list[str],
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        caller_qn: str | None,
        language: cs.SupportedLanguage | None,
        call_point: int | None,
    ) -> tuple[str, list[str]] | None:
        # `TBox.create().with(1)`, `this.with(1).bump()`: the base is no typed
        # local, but its first hop binds the way that call written alone
        # does. Its return types the rest of the chain (issue #2468).
        if language not in cs.JS_TS_LANGUAGES or len(parts) < 2:
            return None
        base, hop = parts[0], parts[1]
        if (
            cs.CHAR_PAREN_OPEN in base
            or cs.CHAR_PAREN_OPEN not in hop
            or (local_var_types and base in local_var_types)
        ):
            return None
        # What `this` / `super` name is settled before anything resolves: an
        # object literal's or a plain function's own `this` is no class, so
        # neither the resolver nor the class-anchored fallback below may
        # answer for it with the class around it.
        is_this = base in _JS_THIS_RECEIVERS
        this_static = (
            self._js_this_names_class(module_qn, call_point) if is_this else False
        )
        if this_static is None:
            return None
        method = hop.split(cs.CHAR_PAREN_OPEN, 1)[0]
        # `D.make()` names a class, so it reaches the static `make` D has or
        # inherits along its `extends` chain, and a `this` that `make`
        # returns is D. `this` / `super` stand for the enclosing class; any
        # other base is a value, reaching an instance member.
        named = (
            None
            if is_this
            else self._named_class(base, module_qn, language, call_point)
        )
        callee_qn = self._first_hop_callee(
            base,
            method,
            named,
            _CallSite(
                f"{base}{cs.SEPARATOR_DOT}{method}",
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language,
                call_point,
                False,
                cs.CallReceiver.OTHER,
            ),
        )
        if callee_qn is None:
            return None
        receiver = class_context if is_this else named
        static = this_static or named is not None
        # The selected variant can carry a line marker. The declaration
        # lookup reads the source name and selects its side separately.
        returned = self._hop_return_type(
            qn_markers.strip_dup_marker(callee_qn), language, static, receiver
        )
        return (returned, parts[1:]) if returned else None

    def _first_hop_callee(
        self, base: str, method: str, named: str | None, call: _CallSite
    ) -> str | None:
        if named is not None:
            found = self._js_static_member(named, method)
            return found[0] if found else None
        return self._exact_first_hop(base, method, call)

    def _named_class(
        self,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        call_point: int | None,
    ) -> str | None:
        # The class a base name is at the call: declared in this module or
        # imported, and not rebound by a parameter or local around the call.
        # A same-named class elsewhere in the project is never it.
        root = self._cached_module_root(module_qn)
        site = (
            root.named_descendant_for_byte_range(call_point, call_point)
            if root is not None and call_point is not None
            else None
        )
        if site is None or safe_decode_text(site) != name:
            return None
        class_qn = self.type_inference.js_type_inference.visible_class(
            site, name, module_qn, language
        )
        if class_qn is None:
            return None
        class_qn = self._follow_reexports(class_qn)
        return (
            class_qn if self.function_registry.get(class_qn) == NodeType.CLASS else None
        )

    def _exact_first_hop(self, base: str, method: str, call: _CallSite) -> str | None:
        # The callee of the chain's first hop, bound exactly or not at all: a
        # callee bound only by name is a guess, and typing the rest of the
        # chain from its return would build every later hop on that guess.
        chain_verdict = self.last_verdict
        resolved = self.resolve_function_call(
            call.call_name,
            call.module_qn,
            call.local_var_types,
            call.class_context,
            call.caller_qn,
            call.language,
            call.call_point,
        )
        hop_exact = self.last_resolution == cs.EdgeResolution.EXACT
        # The hop's verdict is read here and goes no further. `this.make` in
        # an arrow misses by name, which is a heuristic verdict, and the
        # class-anchored hop below types it exactly; left behind, that miss
        # labelled the exact `this.make().done()` heuristic (issue #3276).
        self.last_verdict = chain_verdict
        if resolved is not None:
            return resolved[1] if hop_exact else None
        # `this.m()` in an arrow: name resolution climbs from the arrow to its
        # method, not the class, so the call processor anchors such a call on
        # the enclosing class instead (#971). The hop is typed the same way.
        if base != cs.TS_THIS or not call.class_context:
            return None
        own_qn = f"{call.class_context}{cs.SEPARATOR_DOT}{method}"
        if own_qn in self.function_registry:
            return own_qn
        inherited = self._resolve_inherited_method(call.class_context, method)
        return inherited[1] if inherited else None

    def _js_this_names_class(
        self, module_qn: str, call_point: int | None
    ) -> bool | None:
        # `this` / `super` at the call: the class inside a static member, an
        # instance inside an instance member, and neither (None) inside a
        # plain function or an object literal's method.
        root = self._cached_module_root(module_qn)
        if root is None or call_point is None:
            return None
        return js_ts_utils.this_names_class_at(root, call_point)

    def _dart_member_return_type(
        self, class_qn: str, member: str, module_qn: str
    ) -> str | None:
        """The class a Dart hop `.member()` on a `class_qn` receiver returns.

        The member is the class's own, else an inherited one, else an
        extension's (Dart's lookup order). Its return type is recorded under
        the DECLARING qn, so a hop through an inherited or extension member
        ended the chain (`o.move(1).sum()` on a subclass of Point, issue
        #2482). It is also written in the DECLARING library, so it resolves
        there: read in the caller's file instead, a bare `Result` bound to
        whichever `Result` the CALLER sees (Greptile, PR #2804).
        """
        return_types = self.type_inference.method_return_types
        own_qn = f"{class_qn}{cs.SEPARATOR_DOT}{member}"
        if own_qn in return_types or own_qn in self.function_registry:
            # An own member shadows every inherited and extension one, even
            # when it records no return type.
            member_qn = own_qn
        elif found := self._resolve_inherited_method(
            class_qn, member
        ) or self._dart_extension_member(class_qn, member, module_qn):
            member_qn = found[1]
        else:
            return None
        return self._dart_declared_return_type(member_qn)

    def _dart_declared_return_type(self, member_qn: str) -> str | None:
        returned = self.type_inference.method_return_types.get(member_qn)
        if not returned:
            return None
        # Dart has no nested types: a member sits in a top-level class, mixin,
        # enum or extension, so its library is two segments up.
        declaring_module = member_qn.rsplit(cs.SEPARATOR_DOT, 2)[0]
        return self.resolve_dart_written_type(returned, declaring_module)

    def resolve_dart_written_type(self, written: str, module_qn: str) -> str:
        """Resolve the type in its declaring library, retaining unknown spellings."""
        return self._dart_visible_type(written, module_qn) or written

    def _dart_extension_member(
        self, class_qn: str, member: str, module_qn: str
    ) -> tuple[str, str] | None:
        """The extension member a Dart receiver of `class_qn` reaches, if any.

        Dart consults extensions only after the receiver's own and inherited
        members miss, applies only those the caller's library can see, and
        among them the one on the most specific type wins: one `on` the
        receiver's class beats one `on` an ancestor. Two at the same level are
        ambiguous (a compile error in Dart) and bind nothing.
        """
        on_types = self.type_inference.dart_extension_on_types
        # A literal is of the SDK's type, whatever class the project names so.
        class_qn = class_qn.removeprefix(cs.DART_LITERAL_PREFIX)
        if not on_types or member in cs.DART_CORE_MEMBERS.get(class_qn, ()):
            return None
        candidates = self._dart_extension_candidates(member)
        if not candidates:
            return None
        levels = self._class_and_ancestor_levels(class_qn)
        if class_qn in cs.DART_CORE_MEMBERS:
            if supertype := cs.DART_CORE_SUPERTYPES.get(class_qn):
                levels.append({supertype})
            levels.append({"Object"})
        receiver_types = set().union(*levels)
        # Applicability, then visibility, then specificity. Only an extension
        # `on` the receiver's class or an ancestor competes at all: filtering
        # by visibility first let a visible extension on an UNRELATED type
        # push out the applicable one (Greptile, PR #2804).
        applicable = [
            candidate for candidate in candidates if candidate[2] in receiver_types
        ]
        if not applicable:
            return None
        # Among those, an unimported one `on Derived` must not beat an
        # imported one `on Base` (Greptile, PR #2804). A `package:` import is
        # kept verbatim and proves nothing, so when no applicable candidate is
        # provably visible they all stay in play rather than the call being
        # dropped. A provable one also wins a same-level tie against an
        # unprovable one: were both visible, Dart would reject the call as
        # ambiguous, so in code that compiles the unprovable one is not.
        if class_qn in self.function_registry:
            visible_libraries = self._dart_visible_libraries(module_qn)
            pool = [
                candidate
                for candidate in applicable
                if candidate[3] in visible_libraries
            ] or applicable
        else:
            # SDK types are available everywhere. A matching `on String`
            # alone says nothing about whether the extension is in scope.
            pool = [
                candidate
                for candidate in applicable
                if self._dart_extension_visible(candidate[1], candidate[3], module_qn)
            ]
        for level in levels:
            matches = [
                member_qn for member_qn, _ext, on_qn, _module in pool if on_qn in level
            ]
            if len(matches) == 1:
                return self.function_registry[matches[0]], matches[0]
            if matches:
                return None
        return None

    def _dart_extension_candidates(
        self, member: str
    ) -> list[tuple[str, str, str, str]]:
        # The `on` type is resolved from the extension's own library, where it
        # was written (`on p.Point` through ITS `as p` import); an extension
        # is always a top-level declaration.
        on_types = self.type_inference.dart_extension_on_types
        return [
            (
                member_qn,
                ext_qn,
                self.resolve_dart_written_type(on_types[ext_qn], ext_module),
                ext_module,
            )
            for member_qn in self.function_registry.find_ending_with(member)
            if (ext_qn := member_qn.rpartition(cs.SEPARATOR_DOT)[0]) in on_types
            and (ext_module := ext_qn.rpartition(cs.SEPARATOR_DOT)[0])
        ]

    def _dart_extension_visible(
        self, extension: str, owner: str, module_qn: str
    ) -> bool:
        processor = self.import_processor
        library = processor.dart_part_of.get(module_qn, module_qn)
        if owner in self._dart_library_units(library):
            return True
        name = extension.rpartition(cs.SEPARATOR_DOT)[2]
        if name.startswith(cs.CHAR_UNDERSCORE):
            return False
        if owner in self._dart_bare_visible_libraries(library, name):
            return True
        return any(
            owner in self._dart_prefix_targets(prefix, library, name)
            for prefix in processor.dart_import_aliases.get(library, {})
        )

    def _class_and_ancestor_levels(self, class_qn: str) -> list[set[str]]:
        # The class, then each breadth-first generation of its ancestors.
        levels: list[set[str]] = [{class_qn}]
        seen = {class_qn}
        frontier = [class_qn]
        while frontier:
            parents = {
                self._follow_reexports(parent)
                for child in frontier
                for parent in self.class_inheritance.get(child, [])
            } - seen
            if not parents:
                break
            levels.append(parents)
            seen |= parents
            frontier = list(parents)
        return levels

    def _dart_top_level(
        self, module_qn: str, prefix: str | None, name: str
    ) -> tuple[str, str, NodeType] | None:
        library = self.import_processor.dart_part_of.get(module_qn, module_qn)
        if not prefix:
            own = self._dart_library_units(library)
            if self._any_declares(own, name):
                return self._unique_prefixed_definition(own, name)
        if name.startswith(cs.CHAR_UNDERSCORE):
            return None
        if prefix:
            targets = self._dart_prefix_targets(prefix, library, name)
        else:
            targets = list(self._dart_bare_visible_libraries(library, name))
        return self._unique_prefixed_definition(targets, name)

    def _dart_visible_libraries(self, module_qn: str) -> set[str]:
        """The libraries whose top-level names `module_qn` can see: itself,
        every library it imports (prefixed or not), and whatever those hand
        on through `export` / `part`, transitively. A library a dependency
        merely IMPORTS stays hidden (issue #2482)."""
        processor = self.import_processor
        imported = set(processor.import_mapping.get(module_qn, {}).values())
        for libraries in processor.dart_import_aliases.get(module_qn, {}).values():
            imported.update(d.library for d in libraries)
        return self._dart_with_exposed({module_qn, *imported}, list(imported))

    def dart_factory_result(
        self, module_qn: str, prefix: str | None, name: str
    ) -> str | None:
        library = self.import_processor.dart_part_of.get(module_qn, module_qn)
        if prefix:
            if prefix not in self.import_processor.dart_import_aliases.get(library, {}):
                return None
            targets = self._dart_prefix_targets(prefix, library, name)
        else:
            targets = self._dart_library_units(library)
            if not any(
                f"{unit}{cs.SEPARATOR_DOT}{name}" in self.function_registry
                for unit in targets
            ):
                targets = list(self._dart_bare_visible_libraries(library, name))
        hit = self._unique_prefixed_definition(targets, name)
        if hit is None or hit[2] != NodeType.FUNCTION:
            return None
        owner, qn, _ = hit
        written = self.type_inference.method_return_types.get(qn)
        if not written:
            return None
        return self._dart_visible_type(written, owner)

    def _dart_bare_name_visible(self, name: str, module_qn: str) -> bool:
        # A top-level `name` a bare identifier in `module_qn` finds lexically:
        # its library's own, in any of the library's files, or one the
        # library's plain imports bring in, with what those hand on through
        # `export` / `part` (#3286). A prefix-only import's names are
        # reachable as `p.name` alone, so it is left out.
        library = self.import_processor.dart_part_of.get(module_qn, module_qn)
        libraries = {
            *self._dart_library_units(library),
            *self._dart_bare_visible_libraries(library, name),
        }
        if any(
            f"{visible}{cs.SEPARATOR_DOT}{name}" in self.function_registry
            for visible in libraries
        ):
            return True
        # A `dart:` URI, or a `package:` one no pubspec here maps, is kept as
        # written, so the guard cannot read what such an import brings in.
        # Where the project declares a top-level `name`, that import may
        # bring it in, and the name search that runs instead can find it;
        # where it declares none, no first-party function can be the target,
        # so the inherited member stands.
        modules = self.type_inference.module_qn_to_file_path
        return any(
            visible not in modules for visible in libraries
        ) and self._dart_declares_top_level(name)

    def _dart_declares_top_level(self, name: str) -> bool:
        # Whether any Dart library of the project declares `name` at its top.
        modules = self.type_inference.module_qn_to_file_path
        return any(
            (path := modules.get(self._parent_qn(qn))) is not None
            and get_indexed_language(path.suffix) == cs.SupportedLanguage.DART
            for qn in self.function_registry.find_ending_with(name)
        )

    def _dart_bare_visible_libraries(self, module_qn: str, name: str) -> set[str]:
        """The libraries whose `name` `module_qn` can write bare: those its
        plain `import` and `part` directives bring in, unless a `show` /
        `hide` clause keeps `name` out, and whatever those hand on through
        `export` / `part`. An `as p` import names them `p.Name` instead, and
        an `export` hands names to importers without bringing them in
        (issue #3286)."""
        roots = [
            directive.library
            for directive in self.import_processor.dart_bare_imports.get(module_qn, ())
            if directive.admits(name)
        ]
        return self._dart_with_exposed(set(roots), roots, name)

    def _dart_with_exposed(
        self, visible: set[str], frontier: list[str], name: str | None = None
    ) -> set[str]:
        """`visible` plus whatever the `frontier` libraries hand on through
        `export` / `part`, transitively; for a `name`, only through exports
        whose `show` / `hide` clauses hand that name on. A library's own
        `name` hides the ones it exports."""
        exposed_by = self.import_processor.dart_exposed_libraries
        while frontier:
            library = frontier.pop()
            handed_on = exposed_by.get(library, ())
            if name is not None and handed_on:
                units = self._dart_library_units(library)
                if self._any_declares(units, name):
                    handed_on = units[1:]
            for exposed in handed_on:
                if exposed in visible or (
                    name is not None and not self._dart_hands_on(library, exposed, name)
                ):
                    continue
                visible.add(exposed)
                frontier.append(exposed)
        return visible

    def _any_declares(self, units: list[str], name: str) -> bool:
        return any(
            f"{unit}{cs.SEPARATOR_DOT}{name}" in self.function_registry
            for unit in units
        )

    def _dart_hands_on(self, library: str, exposed: str, name: str) -> bool:
        # `export 'b.dart' hide Cart;` hands on b's names but `Cart` (Greptile,
        # PR #3292). A part has no clauses, and one export admitting the name
        # is enough when the library exports the same file twice.
        exports = [
            export
            for export in self.import_processor.dart_exports.get(library, ())
            if export.library == exposed
        ]
        return not exports or any(export.admits(name) for export in exports)

    def _drop_named_constructor(self, name: str, target: str) -> str:
        """`Box.named` -> `Box` when the dotted name is not a definition but
        its head is: the tail is a named constructor, not part of the type
        (issue #2033). Any other name is returned unchanged."""
        if cs.SEPARATOR_DOT not in name:
            return name
        head = name.split(cs.SEPARATOR_DOT, 1)[0]
        full_qn = f"{target}{cs.SEPARATOR_DOT}{name}"
        head_qn = f"{target}{cs.SEPARATOR_DOT}{head}"
        if (
            self.function_registry.get(full_qn) is None
            and self.function_registry.get(head_qn) is not None
        ):
            return head
        return name

    def _names_own_constructible(self, name: str, module_qn: str) -> bool:
        """Does `name` resolve, from this module, to something constructible?

        `new X.named(1).m` splits to base `X` + hop `named()`, so the base is
        the CLASS and the hop its named constructor (issue #2033). Asked
        before the import map, since a class in this module is not an import.
        """
        own = self._resolve_class_qn_from_type(
            name,
            self.import_processor.import_mapping.get(module_qn, {}),
            module_qn,
        )
        return bool(own) and self.function_registry.get(own) in (
            _CONSTRUCTIBLE_NODE_TYPES
        )

    def _dart_call_on_shadow(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        call_point: int | None,
    ) -> bool:
        """Is `call_name`'s first segment an import prefix a binding at this
        site shadows, with no type to resolve the call through instead?"""
        if cs.SEPARATOR_DOT not in call_name:
            return False
        prefix = call_name.split(cs.SEPARATOR_DOT, 1)[0]
        typed = local_var_types.get(prefix) if local_var_types else None
        if typed and typed != cs.DART_DYNAMIC_TYPE:
            return False
        return bool(
            self._dart_prefix_targets(prefix, module_qn)
        ) and self._dart_prefix_is_shadowed(prefix, module_qn, call_point)

    def _dart_prefix_is_shadowed(
        self, prefix: str, module_qn: str, call_point: int | None
    ) -> bool:
        """Does a local or parameter named `prefix` bind it at this site?

        The resolver's `local_var_types` only holds names it could infer a
        TYPE for, so `var p = 1` is absent from it and an inferred-type check
        cannot see the shadow. The import processor records the syntactic
        binding spans instead, which are independent of inference.

        A site with no recorded position cannot be placed against a span, so
        it is treated as unshadowed: flow and taint passes resolve without a
        position, and losing the fold there would drop real edges.
        """
        if call_point is None:
            return False
        spans = self.import_processor.dart_prefix_shadows.get(module_qn, {})
        return any(lo <= call_point < hi for lo, hi in spans.get(prefix, ()))

    def _import_prefix_targets(
        self,
        prefix: str,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> list[str]:
        """The modules `prefix.name` can name through the file's imports."""
        if language == cs.SupportedLanguage.DART:
            return self._dart_prefix_targets(
                prefix, module_qn, name.partition(cs.SEPARATOR_DOT)[0]
            )
        imported = self.import_processor.import_mapping.get(module_qn, {}).get(prefix)
        return [imported] if imported else []

    def _fold_import_prefix_hop(
        self,
        parts: list[str],
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
        call_point: int | None = None,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, list[str]] | None:
        # An import prefix followed by a CONSTRUCTION hop (`p`, `Box()`, ...)
        # collapses to that class: the prefix carries no type of its own, and
        # the class is what the rest of the chain hangs off. Returns the
        # constructed type and the remaining chain with the prefix removed, or
        # None when the base is not a prefix or the next hop is not a
        # construction the registry knows.
        if len(parts) < 2:
            return None
        # The bare `p.Box.named(1)` (no `new`) has no construction node, so
        # the class and its named constructor arrive as two hops; rejoined,
        # they take the path `new p.Box.named(1)` takes (issue #2084).
        if (
            language == cs.SupportedLanguage.DART
            and len(parts) >= 3
            and cs.CHAR_PAREN_OPEN not in parts[1]
            and cs.CHAR_PAREN_OPEN in parts[2]
        ):
            parts = [parts[0], f"{parts[1]}{cs.SEPARATOR_DOT}{parts[2]}", *parts[3:]]
        prefix, hop = parts[0], parts[1]
        if cs.CHAR_PAREN_OPEN in prefix or cs.CHAR_PAREN_OPEN not in hop:
            return None
        # A binding of that name at this site shadows the import, whether or
        # not a type could be inferred for it (issue #2033).
        if self._dart_prefix_is_shadowed(prefix, module_qn, call_point):
            return None
        # `new X.named(1).m` splits to base `X` + hop `named()`: the base is
        # the CLASS itself and the hop is its named constructor, so the
        # receiver's type is the base (issue #2033). Checked before the
        # import map, since a class in this module is not an import.
        # Dart only: elsewhere `Foo.create()` is a static FACTORY whose
        # recorded return type the chain must keep, and folding it to `Foo`
        # dropped that hop (bot review).
        if (
            language == cs.SupportedLanguage.DART
            and not (local_var_types and prefix in local_var_types)
            and self._names_own_constructible(prefix, module_qn)
        ):
            return prefix, parts[1:]
        # A local or parameter of that name SHADOWS the import prefix, so the
        # base is that variable and the chain is not a prefixed construction
        # at all. Without this a `dynamic p` parameter still resolved
        # `p.Box(1).height` through `import ... as p`, emitting an edge where
        # the resolver had emitted none.
        if local_var_types and prefix in local_var_types:
            return None
        name = hop.split(cs.CHAR_PAREN_OPEN, 1)[0]
        targets = self._import_prefix_targets(prefix, name, module_qn, language)
        hit = self._unique_prefixed_definition(targets, name)
        if hit is None:
            return None
        target, qn, kind = hit
        # The hop must be a CONSTRUCTION, so the imported module must define
        # that name as a CLASS. Accepting any registry entry bound a
        # `mod.factory()` whose factory is a FUNCTION to a same-named class in
        # an unrelated module: a confidently wrong edge where the resolver
        # previously emitted none.
        if kind in _CONSTRUCTIBLE_NODE_TYPES:
            # The QUALIFIED name, not the bare one: `qn` is the exact class
            # the prefix names, and returning `name` sent the rest of the
            # chain back through a suffix lookup that another module's
            # same-named class could win (Copilot, PR #2040).
            return qn, parts[1:]
        # A function hop types the chain by its RECORDED return type instead;
        # with none recorded the chain stays unresolved rather than guessing.
        # The type is a BARE name, qualified in the factory's OWN module: in
        # the caller another import's same-named class could win (Copilot,
        # PR #2040).
        returned = self.type_inference.method_return_types.get(qn)
        return (self._chain_class_qn(returned, target), parts[1:]) if returned else None

    def _dart_prefix_targets(
        self, prefix: str, module_qn: str, name: str | None = None
    ) -> list[str]:
        library = self.import_processor.dart_part_of.get(module_qn, module_qn)
        aliases = self.import_processor.dart_import_aliases.get(library, {})
        roots = [
            d.library for d in aliases.get(prefix, ()) if name is None or d.admits(name)
        ]
        if name is None:
            return roots
        return sorted(self._dart_with_exposed(set(roots), roots, name))

    def _unique_prefixed_definition(
        self, targets: list[str], name: str
    ) -> tuple[str, str, NodeType] | None:
        # Imports sharing a prefix are searched together, and `p.Box` names
        # the ONE library defining `Box`; a name several of them define is
        # an ambiguous import, so neither is guessed (CodeRabbit, PR #2040).
        if not targets or not name:
            return None
        hits = [
            (target, qn, kind)
            for target in targets
            if (
                kind := self.function_registry.get(
                    qn := self._prefixed_qn(target, name)
                )
            )
            is not None
        ]
        return hits[0] if len(hits) == 1 else None

    def _prefixed_qn(self, target: str, name: str) -> str:
        # `p.Box.named()` reaches the fold as prefix `p` and hop `Box.named`:
        # the parser cannot tell a named CONSTRUCTOR from a class, because
        # both are a trailing identifier (issue #2033). The import map can: if
        # the full dotted name is not a definition but its head is, the tail
        # is a constructor and the receiver's type is the head.
        member = self._drop_named_constructor(name, target)
        return f"{target}{cs.SEPARATOR_DOT}{member}"

    def _field_type_class_qn(
        self, field_type: str, owner_qn: str, caller_module_qn: str
    ) -> str:
        if field_type in self.type_inference.go_struct_embeds.get(owner_qn, ()):
            return self.type_inference.go_embedded_type(owner_qn, field_type) or ""
        # A field's type is written in the file declaring its class, so it
        # names what THAT file imports: `car.rs`'s `use crate::motor::Engine`
        # types `Car.engine` whatever the caller imports (issue #3286). The
        # caller's module is the fallback for an owner no module is known for.
        owner_module = module_qn_for_entity(
            owner_qn, self.type_inference.module_qn_to_file_path
        )
        language = self._module_language(owner_module) if owner_module else None
        if language == cs.SupportedLanguage.CPP:
            field_type = field_type.rstrip(cs.CPP_FIELD_INDIRECTION)
        if owner_module and language == cs.SupportedLanguage.DART:
            # What the declaring library sees is the whole answer: a name it
            # cannot see uniquely (a package's, or two libraries') is no
            # same-named class found anywhere else in the project.
            return self._dart_visible_type(field_type, owner_module) or ""
        if language == cs.SupportedLanguage.RUST and field_type.partition(
            cs.SEPARATOR_DOUBLE_COLON
        )[0] in (cs.KEYWORD_SELF, cs.KEYWORD_SUPER):
            # A relative path starts in the inline module that owns the
            # struct, which can be several levels below its source file.
            scope = owner_qn.rpartition(cs.SEPARATOR_DOT)[0]
            if scope:
                return self._rust_module_path_type(field_type, scope) or field_type
        # A Rust struct inside an inline `mod` reads that mod's `use` before
        # the file's, so the owner stands where a caller would.
        return self._chain_class_qn(
            field_type,
            owner_module or caller_module_qn,
            _rust_caller(language, owner_qn),
        )

    def _dart_visible_type(self, type_name: str, module_qn: str) -> str | None:
        if self.function_registry.get(type_name) in _CONSTRUCTIBLE_NODE_TYPES:
            return type_name
        prefix, _, name = type_name.rpartition(cs.SEPARATOR_DOT)
        hit = self._dart_top_level(module_qn, prefix or None, name)
        return hit[1] if hit and hit[2] in _CONSTRUCTIBLE_NODE_TYPES else None

    def _dart_library_units(self, library: str) -> list[str]:
        """`library`'s defining file and every part its `part` directives
        name: one Dart library, so one scope, whichever file declares a
        name (#3286)."""
        part_of = self.import_processor.dart_part_of
        exposed = self.import_processor.dart_exposed_libraries.get(library, ())
        return [library, *(unit for unit in exposed if part_of.get(unit) == library)]

    def _chain_class_qn(
        self, type_name: str, module_qn: str, rust_caller: str | None = None
    ) -> str:
        # Resolve a bare type name from a chained-call hop to its class qn, honoring
        # imports (a Rust `use` target is a raw `::`-path, not a registry qn), so a
        # method-return-type lookup keyed by the class qn hits. A Rust caller's own
        # body or inline-mod `use` binds the name ahead of the file's (#2622).
        if rust_caller and (
            scoped := self._rust_scoped_type(type_name, module_qn, rust_caller)
        ):
            return scoped
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        return (
            self._resolve_class_qn_from_type(type_name, import_map, module_qn)
            or type_name
        )

    def _infer_js_construction_base_type(
        self,
        base: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        call_point: int | None,
    ) -> str | None:
        # `new Box().bump()`, `(new Box()).bump()`: the base is neither a
        # local, an import nor a factory with a recorded return, so the chain
        # stayed untyped and the call bound nothing beside INSTANTIATES Box
        # (issue #2465). It types the way `const b = new Box()` types `b`, so
        # both spellings of one construction reach the same class. The
        # receiver starts where the call does; without that site in the
        # file's tree, a `Box` the caller binds itself cannot be ruled out.
        if language not in cs.JS_TS_LANGUAGES or call_point is None:
            return None
        root = self._cached_module_root(module_qn)
        if root is None:
            return None
        construction = js_ts_utils.construction_at(root, call_point, base)
        if construction is None:
            return None
        var_type = (
            self.type_inference.js_type_inference._infer_js_variable_type_from_value(
                construction, module_qn, language
            )
        )
        if not var_type:
            return None
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        return self._resolve_class_qn_from_type(var_type, import_map, module_qn) or None

    def _infer_call_base_type(
        self,
        base: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        class_context: str | None,
        caller_qn: str | None,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
        receiver: cs.CallReceiver = cs.CallReceiver.OTHER,
    ) -> str | None:
        # `parser(ia, cb).parse()`: the receiver is a bare-identifier factory call.
        # Resolve the callee to its function/method qn and return its recorded
        # return type. When none resolves, a C++ callee may instead be a
        # CONSTRUCTOR TEMPORARY (`Reader<decltype(ia)>(...)`, nlohmann's
        # from_cbor): the callee names the receiver's class itself. The callee is
        # cut at `<` or `(`, whichever comes first, since template args can carry
        # their own parens. A JS/TS construction (`new Box()`) has no callee to
        # resolve: it is the instance it builds.
        if (
            constructed := self._infer_js_construction_base_type(
                base, module_qn, language, call_point
            )
        ) is not None:
            return constructed
        callee = self._extract_factory_callee(base, language)
        if callee is None:
            return None
        resolved = self.resolve_function_call(
            callee,
            module_qn,
            local_var_types,
            class_context,
            caller_qn,
            language,
            call_point,
            # `make()` in `make().m()` is what the chain's flag describes: a
            # C++ call with no receiver, which a parameter or local `make`
            # may hide, or a call on the caller's own object (Greptile on PR
            # #3240).
            receiver=receiver,
        )
        if (
            language == cs.SupportedLanguage.PYTHON
            and resolved is not None
            and resolved[0] == cs.NodeLabel.CLASS
        ):
            # A conditional def can replace the class with a factory.
            # Use the same live bindings as a call assigned to a local.
            python = self.type_inference.python_type_inference
            name = qn_markers.strip_dup_marker(resolved[1])
            if kinds := python._class_and_def_twins(name):
                return python._live_binding_type(name, kinds)
            return resolved[1]
        if resolved is not None and (
            return_qn := self._resolve_factory_return_type(
                resolved[1], module_qn, language
            )
        ):
            return return_qn
        if language in (cs.SupportedLanguage.CPP, cs.SupportedLanguage.DART):
            # Constructor temporary: `X(...)` resolved to a ctor (never a
            # recorded return) or to nothing at all; if X names a registered
            # class, that class IS the receiver type (C++ `Reader<T>(...)`,
            # Dart `_Usage(...).generate()`).
            return self._resolve_type_to_class_qn(callee, module_qn)
        return None

    @staticmethod
    def _extract_factory_callee(
        base: str, language: cs.SupportedLanguage | None
    ) -> str | None:
        cut = len(base)
        for bracket in (cs.CHAR_ANGLE_OPEN, cs.CHAR_PAREN_OPEN):
            idx = base.find(bracket)
            if idx != -1 and idx < cut:
                cut = idx
        callee = base[:cut]
        if not callee:
            return None
        if cs.SEPARATOR_DOUBLE_COLON in callee:
            # A `::`-qualified non-C++ callee is the Rust assoc path's job,
            # handled by the caller; C++ namespace paths normalize to dots.
            if language != cs.SupportedLanguage.CPP:
                return None
            callee = callee.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        return callee

    def _resolve_factory_return_type(
        self, callee_qn: str, module_qn: str, language: cs.SupportedLanguage | None
    ) -> str | None:
        return_type = self._callee_return_type(callee_qn, language)
        if not return_type:
            return None
        if language == cs.SupportedLanguage.RUST:
            return self._resolve_rust_return_type_qn(return_type, callee_qn, module_qn)
        return self._resolve_type_to_class_qn(return_type, module_qn)

    def _resolve_rust_return_type_qn(
        self, return_type: str, callee_qn: str, caller_module_qn: str
    ) -> str | None:
        # A Rust factory's return type (struct, enum, or `impl Trait` /
        # `Box<dyn Trait>`) is written in the factory's own scope, not the
        # caller's: resolve it through enclosing inline `mod` scopes and the
        # declaring module before checking crate-reachable types (Greptile P1,
        # #4099).
        kinds = (cs.NodeLabel.CLASS, cs.NodeLabel.INTERFACE)
        declaring_module = (
            module_qn_for_entity(callee_qn, self.type_inference.module_qn_to_file_path)
            or callee_qn.rpartition(cs.SEPARATOR_DOT)[0]
            or caller_module_qn
        )
        effective = self.rust_function_modules.get(callee_qn, declaring_module)
        scoped = self._rust_enclosing_scope_type(
            return_type, declaring_module, callee_qn, effective
        )
        if scoped is not None:
            return scoped if self.function_registry.get(scoped) in kinds else None
        if self._rust_file_use_is_external(return_type, declaring_module):
            return None
        candidate = self._resolve_rust_declaring_module_type(
            return_type, declaring_module
        )
        if candidate and self.function_registry.get(candidate) in kinds:
            return candidate
        # Bare return types recorded from scoped paths (`impl shapes::Shape`)
        # are only safe to match crate-wide when unique; an ambiguous bare
        # name must not pick an unrelated same-named type.
        matches = [
            qn
            for qn in self.function_registry.find_ending_with(return_type)
            if self.function_registry.get(qn) in kinds
            and self._rust_crate_reaches(declaring_module, qn)
        ]
        return matches[0] if len(matches) == 1 else None

    def _resolve_rust_declaring_module_type(
        self, type_name: str, declaring_module: str
    ) -> str | None:
        import_map = self.import_processor.import_mapping.get(declaring_module, {})
        if cs.SEPARATOR_DOUBLE_COLON in type_name:
            return self._resolve_rust_class_qn(type_name, declaring_module)
        if cs.SEPARATOR_DOT in type_name:
            return self._follow_reexports(type_name)
        if target := import_map.get(type_name):
            if cs.SEPARATOR_DOUBLE_COLON in target:
                return self._resolve_rust_class_qn(target, declaring_module)
            return self._follow_reexports(target)
        own = self._follow_reexports(f"{declaring_module}{cs.SEPARATOR_DOT}{type_name}")
        if own in self.function_registry:
            return own
        return self._rust_glob_imported_type(type_name, declaring_module)

    def _resolve_type_to_class_qn(self, type_path: str, module_qn: str) -> str | None:
        # Resolve a recorded return-type path to a registered CLASS qn. A factory
        # return type names a class, but the plain class-name resolver can return a
        # same-named factory METHOD (nlohmann's basic_json has both a `parser` class
        # and a `parser()` factory), so filter to class-labeled nodes. Try the
        # import-aware resolver first (same-file bare types, imports), then a
        # class-only suffix match on the qualified path, then on the bare name.
        candidate = self._chain_class_qn(type_path, module_qn)
        if candidate and self.function_registry.get(candidate) == cs.NodeLabel.CLASS:
            return candidate
        if self._module_language(module_qn) == cs.SupportedLanguage.DART:
            return None
        matches = [
            qn
            for qn in self.function_registry.find_ending_with(type_path)
            if self.function_registry.get(qn) == cs.NodeLabel.CLASS
            and self._rust_crate_reaches(module_qn, qn)
        ]
        if not matches and cs.SEPARATOR_DOT in type_path:
            simple = type_path.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            matches = [
                qn
                for qn in self.function_registry.find_ending_with(simple)
                if self.function_registry.get(qn) == cs.NodeLabel.CLASS
                and self._rust_crate_reaches(module_qn, qn)
            ]
        if not matches:
            return None
        if self._module_language(module_qn) in cs.C_FAMILY_LANGUAGES:
            visible = self._cpp_visible(matches, module_qn)
            return visible[0] if len(visible) == 1 else None
        matches.sort(key=lambda qn: (len(qn), qn))
        return matches[0]

    def _infer_rust_assoc_base_type(
        self,
        base: str,
        module_qn: str,
        call_point: int | None = None,
        rust_caller: str | None = None,
    ) -> str | None:
        # `Ping::new(msg)` -> the return type recorded for `Ping::new` (Ping).
        # The callee is the text before the first paren; only a `::`-rooted
        # associated call (`Type::assoc`) is handled.
        callee = base.split(cs.CHAR_PAREN_OPEN, 1)[0]
        if cs.SEPARATOR_DOUBLE_COLON not in callee:
            return None
        segments = callee.split(cs.SEPARATOR_DOUBLE_COLON)
        if len(segments) < 2:
            return None
        # Keep the full path prefix (`crate::parse::Parse`) so a qualified
        # associated call resolves; only the trailing segment is the method.
        type_name = cs.SEPARATOR_DOUBLE_COLON.join(segments[:-1])
        method = segments[-1]
        # A bare type name at a site inside an initializer block resolves
        # through the block's own use, not the file's (the receiver must
        # bind through the same scope its callee did).
        if cs.SEPARATOR_DOUBLE_COLON not in type_name and (
            block_hit := self._rust_block_import_at(module_qn, type_name, call_point)
        ):
            class_qn = (
                self._resolve_class_qn_from_type(
                    type_name, {type_name: block_hit[0]}, module_qn
                )
                or type_name
            )
        else:
            class_qn = self._chain_class_qn(type_name, module_qn, rust_caller)
        ret = self.type_inference.rust_callable_return_type(
            f"{class_qn}{cs.SEPARATOR_DOT}{method}"
        )
        if (
            ret is not None
            and ret != type_name
            and ret == class_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        ):
            # `Fetch::new()` for `pub use inner::Get as Fetch;` returns `Get`,
            # the type the caller spelled `Fetch`. `Get` itself need not be in
            # scope here, and a bare-name search for it lands on whichever
            # same-named type comes first (issue #2542).
            return class_qn
        # The recorded return type is the bare source name; downstream
        # hops remap it through the FILE's imports, so at a block-gated
        # site qualify it through the block's binding here instead.
        if (
            ret is not None
            and cs.SEPARATOR_DOT not in ret
            and cs.SEPARATOR_DOUBLE_COLON not in ret
            and (ret_hit := self._rust_block_import_at(module_qn, ret, call_point))
        ):
            return (
                self._resolve_class_qn_from_type(ret, {ret: ret_hit[0]}, module_qn)
                or ret
            )
        return ret

    def _is_method_chain(
        self, call_name: str, language: cs.SupportedLanguage | None = None
    ) -> bool:
        if cs.CHAR_PAREN_OPEN not in call_name or cs.CHAR_PAREN_CLOSE not in call_name:
            return False
        parts = call_name.split(cs.SEPARATOR_DOT)
        # A dot in a Rust float or a Python URL is not a hop. Splitting
        # there can leave no part with both parentheses and send the method
        # of an unknown receiver to a by-name guess (#2698, #2645).
        if language in (cs.SupportedLanguage.RUST, cs.SupportedLanguage.PYTHON):
            parts = _split_receiver_chain(call_name) or parts
        if language == cs.SupportedLanguage.PYTHON:
            # Leading parentheses group the receiver. Only a further pair,
            # as in (pkg.make("a.b")).run, can denote a call in that hop.
            parts[0] = parts[0].lstrip(cs.CHAR_PAREN_OPEN)
        method_calls = sum(
            cs.CHAR_PAREN_OPEN in part and cs.CHAR_PAREN_CLOSE in part for part in parts
        )
        return method_calls >= 1 and len(parts) >= 2

    def _qualify_chained_object_type(
        self, object_type: str, module_qn: str, rust_caller: str | None = None
    ) -> str:
        full_object_type = object_type
        if cs.SEPARATOR_DOT not in object_type:
            # Honor imports (Rust `use` targets are raw `::`-paths) so an
            # imported chained type (`Get::new(k).into_frame()`) resolves.
            if resolved_class := self._chain_class_qn(
                object_type, module_qn, rust_caller
            ):
                full_object_type = resolved_class
        return full_object_type

    def _resolve_chained_member(
        self,
        object_type: str,
        final_method: str,
        call_name: str,
        object_expr: str,
        module_qn: str,
        caller_qn: str | None,
        language: cs.SupportedLanguage | None,
    ) -> tuple[str, str] | None:
        full_object_type = self._qualify_chained_object_type(
            object_type, module_qn, _rust_caller(language, caller_qn)
        )
        method_qn = f"{full_object_type}.{final_method}"
        if method_qn in self.function_registry:
            logger.debug(
                "Resolved chained call: {call_name} -> {method_qn} (via {obj_expr}:{obj_type})",
                call_name=call_name,
                method_qn=method_qn,
                obj_expr=object_expr,
                obj_type=object_type,
            )
            if language in cs.JS_TS_LANGUAGES:
                return self._js_chained_instance_target(full_object_type, method_qn)
            return self.function_registry[method_qn], method_qn

        if inherited_method := self._resolve_inherited_method(
            full_object_type, final_method
        ):
            logger.debug(
                "Resolved chained inherited call: {call_name} -> {method_qn} (via {obj_expr}:{obj_type})",
                call_name=call_name,
                method_qn=inherited_method[1],
                obj_expr=object_expr,
                obj_type=object_type,
            )
            if language in cs.JS_TS_LANGUAGES:
                return self._js_chained_instance_target(
                    full_object_type, inherited_method[1]
                )
            return inherited_method

        if language == cs.SupportedLanguage.DART and (
            extension := self._dart_extension_member(
                full_object_type, final_method, module_qn
            )
        ):
            return extension
        return None

    def _resolve_chained_call(
        self,
        call_name: str,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
        class_context: str | None = None,
        caller_qn: str | None = None,
        language: cs.SupportedLanguage | None = None,
        call_point: int | None = None,
        receiver: cs.CallReceiver = cs.CallReceiver.OTHER,
    ) -> tuple[str, str] | None:
        """`receiver`: what the chain's first call is made on, which decides
        whether its callee may be a method the class inherits."""
        match = _CHAINED_METHOD_PATTERN.search(call_name)
        if not match:
            return None

        final_method = match[1]

        object_expr = call_name[: match.start()]

        object_type = (
            self.type_inference.python_type_inference._infer_expression_return_type(
                object_expr, module_qn, local_var_types
            )
            or self._infer_chained_object_type(
                object_expr,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language,
                call_point,
                receiver,
            )
        )
        if object_type and (class_value := _class_value_of(object_type)):
            # The class itself, not an instance: only a static member binds.
            return self._js_static_member_target(class_value, final_method)
        if object_type:
            return self._resolve_chained_member(
                object_type,
                final_method,
                call_name,
                object_expr,
                module_qn,
                caller_qn,
                language,
            )

        # C/C++ only, and ONLY when the receiver type was never inferred: its return
        # type is unrecordable (`auto`/trailing/decltype, e.g. fmt's
        # get_container(out).append). Before chained typing existed the bare method
        # name resolved via the trie, so fall back to it here rather than dropping an
        # edge that used to land. When the type WAS inferred but lacks the method, we
        # must NOT rebind to an unrelated same-named method; drop instead. C shares
        # the field_expression call shape but has no method dispatch, so it always
        # lands here = its exact prior behaviour. Go/Rust deliberately drop.
        if not object_type and language in (
            cs.SupportedLanguage.CPP,
            cs.SupportedLanguage.C,
        ):
            return self._resolve_function_call(
                final_method,
                module_qn,
                local_var_types,
                class_context,
                caller_qn,
                language,
            )

        return None

    def _resolve_dart_super_call(
        self, call_name: str, class_context: str | None, module_qn: str
    ) -> tuple[str, str] | None:
        """`super.m()` in the bases' lookup order, and `super.field.m()` on
        what the field the bases declare holds."""
        _, *fields, member = call_name.split(cs.SEPARATOR_DOT)
        if not class_context:
            return None
        if not fields:
            return self._linearized_method(class_context, member)
        current = self._dart_super_member_type(class_context, fields[0], module_qn)
        for field in fields[1:]:
            if not current:
                return None
            current = self._field_hop_class_qn(
                current, field, module_qn, cs.SupportedLanguage.DART
            )
        if not current:
            return None
        return self._try_resolve_method(current, member) or self._dart_extension_member(
            current, member, module_qn
        )

    def _dart_super_member_type(
        self, class_qn: str, name: str, module_qn: str
    ) -> str | None:
        """What the nearest base's member `name` gives: a method's or getter's
        return type, or a field's own."""
        for base in self._linearized_bases(class_qn, frozenset({class_qn}), {}):
            member_qn = f"{base}{cs.SEPARATOR_DOT}{name}"
            if member_qn in self.function_registry:
                return self._dart_declared_return_type(member_qn)
            if written := self.type_inference.class_field_types.get(base, {}).get(name):
                return self._field_type_class_qn(written, base, module_qn)
        return None

    def _python_super_member(self, call: _CallSite) -> tuple[str, str] | None:
        # Split outside the argument list: the starting class itself may
        # be module-qualified. A chain beyond the immediate member is not
        # a lookup on super.
        parts = _split_receiver_chain(call.call_name)
        if not parts or len(parts) != 2:
            return None
        proxy, member = parts
        args = (
            proxy.partition(cs.CHAR_PAREN_OPEN)[2]
            .removesuffix(cs.CHAR_PAREN_CLOSE)
            .strip()
        )
        owner = start = call.class_context
        if args:
            name, _, receiver = args.partition(cs.CHAR_COMMA)
            if not receiver.strip():
                return None
            start = self._python_super_start(name.strip(), call.module_qn)
            owner = self._python_super_owner(receiver.strip(), call)
        if not start:
            return None
        if not owner:
            # Any instance of the class: only what all of them reach.
            return self._agreed_super_member(start, start, member)
        order = self._c3_mro(owner)
        if start not in order:
            order = self._c3_mro(start)
        suffix = order[order.index(start) :]
        if hit := self._resolve_inherited_along_mro(suffix, member):
            return hit
        if any(
            self.function_registry.binds_non_method(base, member) for base in suffix[1:]
        ):
            return None
        # A cooperative mixin may have no implementation after it until
        # a subclass supplies the next base.
        return self._agreed_super_member(start, order[0], member)

    def _python_super_owner(self, receiver: str, call: _CallSite) -> str | None:
        """The class of `super(M, receiver)`'s second argument; None when
        nothing says what it is."""
        if receiver_type := (call.local_var_types or {}).get(receiver):
            imports = self.import_processor.import_mapping.get(call.module_qn, {})
            return self._resolve_class_qn_from_type(
                receiver_type, imports, call.module_qn
            )
        return call.class_context if receiver in cs.PY_RECEIVER_PARAM_NAMES else None

    def _agreed_super_member(
        self, start: str, root: str, member: str
    ) -> tuple[str, str] | None:
        """The `member` after `start` in the lookup order of `root` and every
        class under it. Never pick between two, nor read more classes than a
        hierarchy a person wrote has."""
        key = (start, root, member)
        if key not in self._py_super_members:
            self._py_super_members[key] = self._read_agreed_super_member(*key)
        return self._py_super_members[key]

    def _read_agreed_super_member(
        self, start: str, root: str, member: str
    ) -> tuple[str, str] | None:
        classes = {root, *self._concrete_subclasses(root)}
        if len(classes) > _MAX_SUPER_SUBCLASSES:
            return None
        found: set[tuple[str, str]] = set()
        for cls in classes:
            order = self._c3_mro(cls)
            if start in order and (
                target := self._resolve_inherited_along_mro(
                    order[order.index(start) :], member
                )
            ):
                found.add(target)
                if len(found) > 1:
                    return None
        return next(iter(found), None)

    def _python_super_start(self, name: str, module_qn: str) -> str | None:
        if cs.SEPARATOR_DOT in name:
            return resolve_dotted_class(
                name, module_qn, self.import_processor, self.function_registry
            )
        imports = self.import_processor.import_mapping.get(module_qn, {})
        qn = self._follow_reexports(imports.get(name, f"{module_qn}.{name}"))
        return qn if self.function_registry.get(qn) == NodeType.CLASS else None

    def _resolve_super_call(
        self,
        call_name: str,
        class_context: str | None = None,
    ) -> tuple[str, str] | None:
        match call_name:
            case _ if call_name == cs.KEYWORD_SUPER:
                method_name = cs.KEYWORD_CONSTRUCTOR
            case _ if cs.SEPARATOR_DOT in call_name:
                method_name = call_name.split(cs.SEPARATOR_DOT, 1)[1]
            case _:
                return None

        current_class_qn = class_context
        if not current_class_qn:
            logger.debug(
                "No class context provided for super() call: {call_name}",
                call_name=call_name,
            )
            return None

        if current_class_qn not in self.class_inheritance:
            logger.debug(
                "No inheritance info for class {class_qn}", class_qn=current_class_qn
            )
            return None

        parent_classes = self.class_inheritance[current_class_qn]
        if not parent_classes:
            logger.debug(
                "No parent classes found for {class_qn}", class_qn=current_class_qn
            )
            return None

        if result := self._resolve_inherited_method(
            current_class_qn, method_name, own_members=False
        ):
            callee_type, parent_method_qn = result
            logger.debug(
                "Resolved super() call: {call_name} -> {method_qn}",
                call_name=call_name,
                method_qn=parent_method_qn,
            )
            return callee_type, parent_method_qn

        logger.debug(
            "Could not resolve super() call: {call_name} in parents of {class_qn}",
            call_name=call_name,
            class_qn=current_class_qn,
        )
        return None

    def _resolve_self_sibling_method(
        self, call_name: str, class_context: str
    ) -> tuple[str, str] | None:
        # self.method() in a mixin may call a method defined on a SIBLING mixin
        # (neither is the other's base); both are combined into a concrete class.
        # Resolve through the concrete subclasses' MRO and accept the target only
        # when it is unambiguous, so an unrelated same-named method cannot win.
        parts = call_name.split(cs.SEPARATOR_DOT)
        if len(parts) != 2 or parts[0] != cs.KEYWORD_SELF:
            return None
        method_name = parts[1]
        candidates: set[str] = set()
        for subclass_qn in self._concrete_subclasses(class_context):
            candidates |= self._mro_method_qns(subclass_qn, method_name)
        if not candidates:
            return None
        # An @abstractmethod stub never runs when a concrete sibling implements the
        # method, so prefer concrete candidates; resolve only when unambiguous.
        chosen = {
            qn for qn in candidates if not self.function_registry.is_abstract(qn)
        } or candidates
        if len(chosen) != 1:
            return None
        method_qn = next(iter(chosen))
        logger.debug(
            ls.CALL_INSTANCE_ATTR_INHERITED,
            call_name=call_name,
            method_qn=method_qn,
            attr_ref=cs.KEYWORD_SELF,
            var_type=class_context,
        )
        return self.function_registry[method_qn], method_qn

    def _member_alias(self, class_qn: str, member: str) -> tuple[str, str] | None:
        # The alias is no node of its own, so a call through it binds to the
        # first method it may hold; the call pass fans out to the others
        # (member_alias_fanout).
        for target_qn in self.function_registry.member_alias_targets(
            f"{class_qn}{cs.SEPARATOR_DOT}{member}"
        ):
            if (kind := self.function_registry.get(target_qn)) is not None:
                return kind, target_qn
        return None

    def _resolve_self_member_alias(
        self,
        call_name: str,
        class_context: str,
        local_var_types: dict[str, str] | None,
    ) -> tuple[bool, tuple[str, str] | None]:
        # The receiver is the enclosing class, so walk its MRO to the first
        # class whose body binds the name. A real def there leaves the call to
        # the usual resolution. A value (`run = None`) found first hides
        # whatever a base binds, so the call reaches nothing of the base's,
        # nor the same-named function a later name-based stage would find.
        receiver, _, member = call_name.partition(cs.SEPARATOR_DOT)
        if (
            receiver not in (cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS)
            or not member
            or cs.SEPARATOR_DOT in member
            # A method that rebinds the receiver (`self = Other()`) has typed
            # it; the usual resolution follows that type.
            or (local_var_types and receiver in local_var_types)
        ):
            return False, None
        order = self._binding_aware_mro(class_context, member) or [
            self._follow_reexports(class_qn) for class_qn in self._mro(class_context)
        ]
        hidden = False
        for owner in order:
            if alias := self._member_alias(owner, member):
                return True, None if hidden else alias
            if f"{owner}{cs.SEPARATOR_DOT}{member}" in self.function_registry:
                return hidden, None
            if self.function_registry.binds_non_method(owner, member):
                hidden = True
        return hidden, None

    def member_alias_fanout(self, callee_qn: str, member: str) -> list[str]:
        """Every method a call written as `.member` may run, given `callee_qn`.

        A call resolved through a class-body alias lands on one method the
        alias names; a conditional alias (`__call__ = _a if X else _b`)
        names several and picks one at class creation, so each is a
        candidate. A call that bound to the member's own `def` gets the
        alias's methods instead when a later alias replaced that `def`. Any
        other callee is returned alone.
        """
        owner, _, leaf = callee_qn.rpartition(cs.SEPARATOR_DOT)
        if not owner:
            return [callee_qn]
        targets = [
            qn
            for qn in self.function_registry.member_alias_targets(
                f"{owner}{cs.SEPARATOR_DOT}{member}"
            )
            if qn in self.function_registry
        ]
        if callee_qn in targets or (targets and leaf == member):
            return targets
        return [callee_qn]

    def instance_call_targets(
        self,
        callee: str,
        is_call_result: bool,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> set[tuple[str, str]]:
        """What `callee(...)` runs when `callee` is an instance: its `__call__`.

        A typed name or attribute is resolved like any operator operand; a
        call result (`Dispatcher()(1)`) is typed by its return. Calling the
        class itself constructs it and never gets here, because the class
        name is no typed local.
        """
        if not is_call_result:
            return self.operator_dunder_targets(
                callee, cs.PY_DUNDER_CALL, module_qn, local_var_types
            )
        returned = (
            self.type_inference.python_type_inference._infer_expression_return_type(
                callee, module_qn, local_var_types
            )
        )
        if not returned:
            return set()
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        class_qn = self._resolve_class_qn_from_type(
            returned, import_map, module_qn, allow_class_object=False
        )
        if not class_qn or self.function_registry.get(class_qn) != NodeType.CLASS:
            return set()
        hit = self._try_resolve_method(class_qn, cs.PY_DUNDER_CALL)
        return {hit} if hit else set()

    def _mro_method_qns(self, class_qn: str, method_name: str) -> set[str]:
        if self._module_language(class_qn) == cs.SupportedLanguage.PYTHON:
            target = self._method_by_mro(class_qn, method_name)
            return {target[1]} if target else set()
        results: set[str] = set()
        visited: set[str] = set()
        queue: deque[str] = deque([class_qn])
        while queue:
            current = self._follow_reexports(queue.popleft())
            if current in visited:
                continue
            visited.add(current)
            method_qn = f"{current}.{method_name}"
            if method_qn in self.function_registry:
                results.add(method_qn)
            queue.extend(self.class_inheritance.get(current, ()))
        return results

    def _subclass_map(self) -> dict[str, set[str]]:
        if self._subclass_map_cache is None:
            mapping: dict[str, set[str]] = defaultdict(set)
            for subclass_qn, bases in self.class_inheritance.items():
                for base in bases:
                    mapping[self._follow_reexports(base)].add(subclass_qn)
            self._subclass_map_cache = mapping
        return self._subclass_map_cache

    def _concrete_subclasses(self, class_qn: str) -> set[str]:
        subclass_map = self._subclass_map()
        found: set[str] = set()
        stack = list(subclass_map.get(class_qn, ()))
        while stack:
            current = stack.pop()
            if current in found:
                continue
            found.add(current)
            stack.extend(subclass_map.get(current, ()))
        return found

    def php_concrete_subclasses(self, class_qn: str) -> set[str]:
        """`_concrete_subclasses` for a PHP class.

        `class Child extends Base` under `use App\\Base` in another file can
        keep its parent as the dotted FQCN the import recorded (`App.Base`),
        which no class qn in `_subclass_map` matches, so `new static` and
        `static::m()` left Child out (PR #3652 review). Such a base counts
        for the one class the FQCN index names, as `parent::` reads it.
        Other languages keep `_concrete_subclasses` as it is.
        """
        subclass_map = self._subclass_map()
        fqcn_bases = self._php_fqcn_bases()
        found: set[str] = set()
        stack = [class_qn]
        while stack:
            current = stack.pop()
            for base in (current, *fqcn_bases.get(current, ())):
                for subclass_qn in subclass_map.get(base, ()):
                    if subclass_qn not in found:
                        found.add(subclass_qn)
                        stack.append(subclass_qn)
        return found

    def _php_fqcn_bases(self) -> dict[str, list[str]]:
        if self._php_fqcn_bases_cache is None:
            # Deferred: the PHP module imports this one.
            from .php.references import php_class_for_base

            bases: dict[str, list[str]] = {}
            for base in self._subclass_map():
                if (named := php_class_for_base(self, base)) not in (None, base):
                    bases.setdefault(named, []).append(base)
            self._php_fqcn_bases_cache = bases
        return self._php_fqcn_bases_cache

    def _binding_aware_mro(self, class_qn: str, member: str) -> list[str] | None:
        """The C3 order of a Python class, including a rehydrated binding.

        A value (`run = None`) or an alias (`run = _impl`) is recorded only
        for a Python class body, and Python looks either up in C3 order:
        `class C(A, B)` with `A(Base)` reaches Base's `run` before B's. Every
        Python lookup follows that same order, including method-only bases.
        """
        if self._module_language(class_qn) == cs.SupportedLanguage.PYTHON:
            return self._c3_mro(class_qn)
        registry = self.function_registry
        holders = registry.non_method_holders(member) | registry.alias_holders(member)
        if not holders:
            return None
        order = self._c3_mro(class_qn)
        return None if holders.isdisjoint(order) else order

    def _c3_mro(self, class_qn: str) -> list[str]:
        if (known := self._py_class_orders.get(class_qn)) is not None:
            return known
        order = self._read_c3_mro(class_qn)
        # Every call through a class asks again. Two bounds, as a generated
        # chain gives each of its classes an order as long as itself.
        if (
            len(order) <= _MAX_KEPT_MRO_LENGTH
            and len(self._py_class_orders) < _MAX_KEPT_MROS
        ):
            self._py_class_orders[class_qn] = order
        return order

    def _read_c3_mro(self, class_qn: str) -> list[str]:
        order = c3_linearize(
            class_qn,
            lambda cls: [
                self._follow_reexports(base)
                for base in self.class_inheritance.get(cls, [])
            ],
        )
        if order is not None:
            return order
        # An invalid or incomplete hierarchy has no C3 linearisation.
        return [
            self._follow_reexports(qn)
            for qn in bfs_mro(class_qn, self.class_inheritance)
        ]

    def _resolve_inherited_method(
        self, class_qn: str, method_name: str, own_members: bool = True
    ) -> tuple[str, str] | None:
        # Every caller has already looked for a def of the name on class_qn
        # itself. A class-body alias there (`run = _plain`, issue #2620) is
        # still the class's own member, and a value there (`run = None`) hides
        # every base's `run`, the way attribute lookup stops at the first
        # class that binds the name. `super()` starts above the class, so it
        # skips both.
        if own_members:
            if alias := self._member_alias(class_qn, method_name):
                return alias
            if self.function_registry.binds_non_method(class_qn, method_name):
                return None
        if found := self._go_variant_method(class_qn, method_name):
            return found
        if class_qn in self.type_inference.go_struct_embeds:
            method = self.type_inference.go_promoted_method(class_qn, method_name)
            return (NodeType.METHOD, method) if method else None
        if class_qn not in self.class_inheritance:
            return None
        # Which class binds the name first decides whether a value hides
        # it, and that order is the C3 MRO, not this walk's breadth-first
        # order: `class C(A, B)` reaches a `run` that A inherits before B's
        # `run = None` or `run = _impl`.
        if (order := self._binding_aware_mro(class_qn, method_name)) is not None:
            return self._resolve_inherited_along_mro(order, method_name)
        return self._resolve_inherited_breadth_first(class_qn, method_name)

    def _go_build_copy_method(
        self, type_qn: str, method_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        # A Go type each build declares again (`Iovec` in `ztypes_linux.go`
        # and in `ztypes_darwin.go`) is one type, but a receiver resolves to
        # one of its copies and each method sits on the copy its own file
        # builds with. A copy without the method left the call to the
        # name-only fallback, which bound `var v Iovec; v.SetLen()` to
        # `Cmsghdr.SetLen` (#3148). Another copy's method counts only where
        # some build compiles the caller with that copy and that method, so
        # a Linux caller never lands on a Windows-only method; the copies go
        # by qn, so the answer does not depend on registration order. An
        # interface's copies were searched already (`_go_variant_method`).
        builds = self.go_builds
        if builds is None or type_qn in self.go_declaration_variants:
            return None
        caller = self.go_caller_rel(module_qn)
        for copy_qn in self._go_build_copies(type_qn):
            method_qn = f"{copy_qn}{cs.SEPARATOR_DOT}{method_name}"
            found = (
                (self.function_registry[method_qn], method_qn)
                if method_qn in self.function_registry
                else self._resolve_inherited_breadth_first(copy_qn, method_name)
            )
            if found is not None and builds.together(
                (
                    caller,
                    self.go_declaring_rel(copy_qn),
                    self.go_declaring_rel(found[1]),
                )
            ):
                return found
        return None

    def _go_build_copies(self, type_qn: str) -> list[str]:
        # The other declarations of Go type `type_qn`'s name in its package
        # that no build compiles with it, by qn.
        builds = self.go_builds
        if (
            builds is None
            or self.function_registry.get(type_qn)
            not in go_utils.TYPE_DECLARATION_TYPES
        ):
            return []
        module_qn, _, name = type_qn.rpartition(cs.SEPARATOR_DOT)
        package_dir = self._go_declaring_dir(type_qn)
        if (
            package_dir is None
            or self._definition_language(type_qn, module_qn) != cs.SupportedLanguage.GO
        ):
            return []
        own_file = self.go_declaring_rel(type_qn)
        return [
            qn
            for qn in go_utils.package_level_definitions(
                self.function_registry,
                name,
                go_utils.TYPE_DECLARATION_TYPES,
                lambda qn: qn != type_qn and self._go_declaring_dir(qn) == package_dir,
            )
            if self._definition_language(qn, self._parent_qn(qn))
            == cs.SupportedLanguage.GO
            and self.go_declaration_is_visible(qn, module_qn)
            and builds.apart((own_file, self.go_declaring_rel(qn)))
        ]

    def _go_variant_method(
        self, class_qn: str, method_name: str
    ) -> tuple[str, str] | None:
        # A Go interface each build declares again has the methods of every
        # build's declaration, its own and embedded; the call binds to the
        # caller's builds at emission (`go_variant_callees`).
        for variant in self.go_declaration_variants.get(class_qn, ()):
            if variant == class_qn:
                continue
            variant_qn = f"{variant}{cs.SEPARATOR_DOT}{method_name}"
            if variant_qn in self.function_registry:
                return self.function_registry[variant_qn], variant_qn
            if found := self._resolve_inherited_breadth_first(variant, method_name):
                return found
        return None

    def _resolve_inherited_along_mro(
        self, order: list[str], method_name: str
    ) -> tuple[str, str] | None:
        for owner in order[1:]:
            if alias := self._member_alias(owner, method_name):
                return alias
            owner_method_qn = f"{owner}{cs.SEPARATOR_DOT}{method_name}"
            if owner_method_qn in self.function_registry:
                return self.function_registry[owner_method_qn], owner_method_qn
            if self.function_registry.binds_non_method(owner, method_name):
                return None
        return None

    def _resolve_inherited_breadth_first(
        self, class_qn: str, method_name: str
    ) -> tuple[str, str] | None:
        bfs_queue = deque(
            self._with_go_variants(self.class_inheritance.get(class_qn, []))
        )
        visited = set(bfs_queue)

        while bfs_queue:
            # Base classes are recorded by the name the subclass imported, which
            # may be a package re-export (class_ingest.ClassIngestMixin) rather than
            # the real definition (class_ingest.mixin.ClassIngestMixin); follow the
            # re-export so the inherited method qn matches the registry.
            parent_class_qn = self._follow_reexports(bfs_queue.popleft())
            parent_method_qn = f"{parent_class_qn}.{method_name}"

            if alias := self._member_alias(parent_class_qn, method_name):
                return alias
            if parent_method_qn in self.function_registry:
                return (
                    self.function_registry[parent_method_qn],
                    parent_method_qn,
                )

            if parent_class_qn in self.class_inheritance:
                for grandparent_qn in self._with_go_variants(
                    self.class_inheritance[parent_class_qn]
                ):
                    if grandparent_qn not in visited:
                        visited.add(grandparent_qn)
                        bfs_queue.append(grandparent_qn)

        return None

    def _import_distance_fast(
        self,
        candidate_qn: str,
        caller_parts: list[str],
        caller_len: int,
        caller_parent_prefix: str,
    ) -> int:
        if candidate_qn in _QN_SPLIT_CACHE:
            candidate_parts, candidate_len = _QN_SPLIT_CACHE[candidate_qn]
        else:
            candidate_parts = candidate_qn.split(cs.SEPARATOR_DOT)
            candidate_len = len(candidate_parts)
            _QN_SPLIT_CACHE[candidate_qn] = (candidate_parts, candidate_len)
        common_prefix = 0
        for i in range(min(caller_len, candidate_len)):
            if caller_parts[i] == candidate_parts[i]:
                common_prefix += 1
            else:
                break
        base_distance = max(caller_len, candidate_len) - common_prefix
        if caller_parent_prefix and candidate_qn.startswith(caller_parent_prefix):
            base_distance -= 1
        return base_distance

    def _dealias_type(self, type_name: str) -> str:
        # Follow C++ typedef/using aliases (`typedef Mutex MutexAlias;`) to the
        # underlying class name so an alias'd receiver resolves like the class it
        # names. Bounded against an alias cycle; a no-op when the name is not an
        # alias (and always, for languages with no aliases collected).
        seen: set[str] = set()
        while type_name in self.type_aliases and type_name not in seen:
            seen.add(type_name)
            type_name = self.type_aliases[type_name].rstrip(cs.CPP_FIELD_INDIRECTION)
        return type_name

    def _resolve_class_name(self, class_name: str, module_qn: str) -> str | None:
        if (cpp := self._cpp_type_candidates(class_name, module_qn)) is not None:
            return cpp[0] if len(cpp) == 1 else None
        # A Rust name the file imports from an external crate is that
        # crate's type. The lookup below skips an unregistered import target
        # and searches first-party types by simple name, which bound
        # `use regex_syntax::Parser;` to whichever `Parser` the repo holds
        # (issue #2622).
        if self._rust_file_use_is_external(class_name, module_qn):
            return None
        if self._module_language(module_qn) == cs.SupportedLanguage.DART:
            return self._dart_visible_type(class_name, module_qn)
        # Call resolution runs in Pass 3, after every definition pass, so a
        # class qn missing from the registry can never be a real node;
        # require registration so an import-map module entry (a C++ header
        # stem shadowing its class name) cannot mask the real class.
        if (package_type := self._go_package_type(class_name, module_qn)) is not None:
            return package_type
        if self._module_language(module_qn) == cs.SupportedLanguage.RUST:
            return self._rust_written_type(
                class_name, module_qn
            ) or self._rust_reachable_type(class_name, module_qn)
        return resolve_class_name(
            self._dealias_type(class_name),
            module_qn,
            self.import_processor,
            self.function_registry,
            require_registered=True,
        )

    def _rust_reachable_types(self, name: str, module_qn: str | None) -> list[str]:
        """The types of that name at the nearest reachable scope."""
        imports = self.import_processor
        package = imports._rust_package_of(module_qn) if module_qn else None
        local: list[str] = []
        reachable: list[str] = []
        for qn in self.function_registry.find_ending_with(name):
            if self.function_registry.get(qn) not in _RS_TYPE_NODE_TYPES:
                continue
            if module_qn and not self._rust_crate_reaches(module_qn, qn):
                continue
            owner = imports._rust_package_of(qn)
            if owner is not None and _in_other_rust_target(qn, len(owner), module_qn):
                continue
            reachable.append(qn)
            if owner is not None and owner == package:
                local.append(qn)
        return local or reachable

    def _rust_reachable_type(self, name: str, module_qn: str | None) -> str | None:
        """Only one type at the nearest reachable scope can win by name."""
        matches = self._rust_reachable_types(name, module_qn)
        return matches[0] if len(matches) == 1 else None

    def _rust_crate_reaches(self, module_qn: str, target_qn: str) -> bool:
        # Rust to Rust only: every other language's candidates, and a module
        # of unknown language, keep their behaviour.
        if (
            self._module_language(module_qn) != cs.SupportedLanguage.RUST
            or self._module_language(target_qn) != cs.SupportedLanguage.RUST
        ):
            return True
        return self.import_processor.rust_crate_reaches(module_qn, target_qn)

    def resolve_java_method_call(
        self,
        call_node: Node,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        caller_qn: str | None = None,
    ) -> tuple[str, str] | None:
        java_engine = self.type_inference.java_type_inference

        result = self._redirect_protocol_method(
            java_engine.resolve_java_method_call(
                call_node, local_var_types, module_qn, caller_qn
            )
        )

        if result:
            call_text = (
                call_node.text.decode(cs.ENCODING_UTF8)
                if call_node.text
                else cs.TEXT_UNKNOWN
            )
            logger.debug(
                "Java method call resolved: {call_text} -> {method_qn}",
                call_text=call_text,
                method_qn=result[1],
            )

        return result

    def resolve_csharp_method_call(
        self,
        call_node: Node,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        caller_qn: str | None = None,
    ) -> tuple[str, str] | None:
        return self.type_inference.csharp_type_inference.resolve_csharp_method_call(
            call_node, local_var_types, module_qn, caller_qn
        )

    def resolve_go_call_site(
        self,
        call_node: Node,
        module_qn: str,
    ) -> tuple[str, str] | None:
        return self.type_inference.go_type_inference.resolve_go_call_site(
            call_node, module_qn
        )

    def resolve_java_call_site(
        self,
        call_node: Node,
        module_qn: str,
    ) -> tuple[str, str] | None:
        return self.type_inference.java_type_inference.resolve_java_call_site(
            call_node, module_qn
        )

    def resolve_python_call_site(
        self,
        call_node: Node,
        module_qn: str,
    ) -> tuple[str, str] | None:
        # The Jedi semantic path (issue #1183), mirroring the Go shape: an
        # exact first-party callee through re-exports/decorators, or the
        # external sentinel proving the call leaves the repo. Any miss falls
        # back to the heuristics.
        ti = self.type_inference
        if not (ti.python_call_sites or ti.python_external_sites):
            return None
        name_node = self._python_callee_name_node(call_node)
        if name_node is None:
            return None
        name = name_node.text.decode(cs.ENCODING_UTF8) if name_node.text else ""
        if not name:
            return None
        key = call_site_key(
            name_node,
            name,
            module_qn,
            ti.module_qn_to_file_path,
            ti.repo_path,
        )
        if key is None:
            return None
        fact = ti.python_call_sites.get(key)
        if fact is not None:
            return declared_location(
                fact.target_file,
                fact.target_line,
                fact.target_col,
                ti.function_locations,
                ti.module_qn_to_file_path,
                ti.repo_path,
                self._py_rel_to_module,
            )
        if key in ti.python_external_sites:
            return PY_EXTERNAL_TARGET
        return None

    @staticmethod
    def _python_callee_name_node(call_node: Node) -> Node | None:
        # The callee NAME token: a bare identifier for `f()`, the `attribute`
        # child for `obj.m()` / `pkg.f()`; anything else (subscripts, calls of
        # call results) has no single name token and stays heuristic.
        func = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if func is None:
            return None
        if func.type == cs.TS_PY_IDENTIFIER:
            return func
        if func.type == cs.TS_PY_ATTRIBUTE:
            return func.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
        return None


def _qn_within(qn: str, module: str) -> bool:
    # `qn` sits under `module`, which may be written with or without the
    # project prefix.
    return bool(module) and (
        qn.startswith(f"{module}{cs.SEPARATOR_DOT}")
        or f"{cs.SEPARATOR_DOT}{module}{cs.SEPARATOR_DOT}" in f"{cs.SEPARATOR_DOT}{qn}"
    )


def _qn_under(qn: str, target: str) -> bool:
    # `qn` is `target` written with the project prefix.
    return qn.endswith(f"{cs.SEPARATOR_DOT}{target}")


def _python_import_sources(import_map: Mapping[str, str], name: str) -> list[str]:
    # What a module's imports bind `name` to: a named or aliased import's
    # target, else the same name in each module it star-imports.
    if (target := import_map.get(name)) is not None:
        return [target]
    return [
        f"{source}{cs.SEPARATOR_DOT}{name}"
        for key, source in import_map.items()
        if key.startswith(cs.IMPORTED_NAME_WILDCARD)
    ]


def _place_may_bind(qn: str, call_name: str, place: str) -> bool:
    # A place binds its own definition, or a function under its module that
    # the module may hand out at run time (`log = _make_logger()`). An
    # external package's `get` leaves a project `get` out. A re-export keeps
    # its function's name, so under an alias (`from lib import _wrap as
    # shout`) a `lib.shout` only shares the local name and is a sibling the
    # import never names.
    owner, _, name = place.rpartition(cs.SEPARATOR_DOT)
    return (
        qn == place
        or _qn_under(qn, place)
        or (name == call_name and _qn_within(qn, owner))
    )


def _py_node_binds_module_name(node: ast.AST, name: str) -> bool:
    bound = name_facts.bound_name(node)
    return bound is not None and bound in (name, cs.GLOB_ALL)


def _py_nodes_touch_module_name(nodes: Iterable[ast.AST], name: str) -> bool:
    """Whether evaluating `nodes` in module scope (excluding deferred function
    bodies) may bind, import, star-import, or delete `name`."""
    return any(
        name in touched or cs.GLOB_ALL in touched
        for touched in map(name_facts.touched_names, nodes)
    )


def _py_stmt_touches_module_name(stmt: ast.stmt, name: str) -> bool:
    """Whether `stmt` (executing in module scope, without entering deferred
    function bodies) may bind, import, star-import, or delete `name`."""
    return _py_nodes_touch_module_name((stmt,), name)


def _py_def_header_touches_module_name(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda, name: str
) -> bool:
    """Whether a top-level def/class binds `name` via definition-time header
    expressions (decorators, defaults, annotations, class bases/keywords) or a
    `global <name>` inside an import-time class body."""
    touched = name_facts.header_names(stmt)
    return name in touched or cs.GLOB_ALL in touched


def _py_import_effect(stmt: ast.Import | ast.ImportFrom, name: str) -> str | None:
    has_star = False
    for alias in stmt.names:
        if alias.name == cs.GLOB_ALL:
            has_star = True
        elif (alias.asname or alias.name.split(cs.SEPARATOR_DOT)[0]) == name:
            return "import"
    return "star" if has_star else None


def _py_apply_import_binding(
    stmt: ast.Import | ast.ImportFrom,
    name: str,
    state: str,
    def_line: int,
    count: int,
) -> tuple[str, int, int]:
    effect = _py_import_effect(stmt, name)
    if effect == "import":
        return "import", 0, count + 1
    if effect == "star":
        if state in ("def", "def_then_star"):
            return "def_then_star", def_line, count + 1
        if state != "uncertain":
            return "import", 0, count + 1
        return state, def_line, count + 1
    return state, def_line, count


def _python_body_binding(body: Iterable[ast.stmt], name: str) -> tuple[str, int, int]:
    """Return `(state, def_line, binding_count)` for `name` across a scope body."""
    state = "none"
    def_line = 0
    count = 0
    for stmt in body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if stmt.name == name:
                state, def_line, count = (
                    "def",
                    stmt.end_lineno or stmt.lineno,
                    count + 1,
                )
            elif _py_def_header_touches_module_name(stmt, name):
                state, def_line, count = "uncertain", 0, count + 1
        elif isinstance(stmt, ast.Import | ast.ImportFrom):
            state, def_line, count = _py_apply_import_binding(
                stmt, name, state, def_line, count
            )
        elif _py_stmt_touches_module_name(stmt, name):
            state, def_line, count = "uncertain", 0, count + 1
    return state, def_line, count


def _python_final_module_binding(parsed: ast.Module, name: str) -> tuple[str, int, int]:
    """Return `(state, def_line, binding_count)` for `name`'s final module binding."""
    return _python_body_binding(parsed.body, name)


_PY_COMPOUND_STMTS = (
    ast.If,
    ast.Try,
    ast.TryStar,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)


def _py_line_starts(raw: bytes) -> tuple[int, ...]:
    starts = [0]
    idx = raw.find(b"\n")
    while idx != -1:
        starts.append(idx + 1)
        idx = raw.find(b"\n", idx + 1)
    return tuple(starts)


def _py_node_start(node: ast.AST) -> tuple[int, int] | None:
    lineno = getattr(node, "lineno", None)
    if not isinstance(lineno, int):
        return None
    col = getattr(node, "col_offset", 0)
    return lineno, col if isinstance(col, int) else 0


def _py_node_end(node: ast.AST) -> tuple[int, int] | None:
    start = _py_node_start(node)
    if start is None:
        return None
    end_line = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if isinstance(end_line, int) and isinstance(end_col, int):
        return end_line, end_col
    return (end_line if isinstance(end_line, int) else start[0]), sys.maxsize


def _py_stmt_contains_pos(node: ast.AST, call_pos: tuple[int, int]) -> bool:
    start = _py_node_start(node)
    end = _py_node_end(node)
    return start is not None and end is not None and start <= call_pos <= end


def _py_stmts_contain_pos(stmts: list[ast.stmt], call_pos: tuple[int, int]) -> bool:
    return bool(stmts) and any(_py_stmt_contains_pos(stmt, call_pos) for stmt in stmts)


def _py_apply_expr_bind_kind(
    cur: tuple[list[str], bool, bool], bind_kind: str | None
) -> tuple[list[str], bool, bool]:
    if bind_kind == "definite":
        return [], True, True
    if bind_kind == "conditional":
        return cur[0], True, cur[2]
    return cur


def _py_expr_touch_conditional(expr: ast.AST, name: str) -> str | None:
    return "conditional" if _py_nodes_touch_module_name((expr,), name) else None


def _py_target_binds_name(target: ast.AST, name: str) -> bool:
    """Whether assigning or deleting `target` unconditionally binds/deletes `name`."""
    stack: list[ast.AST] = [target]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            if node.id == name:
                return True
        elif isinstance(node, ast.Tuple | ast.List):
            stack.extend(node.elts)
        elif isinstance(node, ast.Starred):
            stack.append(node.value)
    return False


def _py_stmt_definitely_overwrites(stmt: ast.stmt, name: str) -> bool:
    """Whether completing `stmt` unconditionally binds or deletes `name`."""
    if isinstance(stmt, ast.Assign | ast.Delete):
        return any(_py_target_binds_name(target, name) for target in stmt.targets)
    if isinstance(stmt, ast.AnnAssign):
        return stmt.value is not None and _py_target_binds_name(stmt.target, name)
    if isinstance(stmt, ast.AugAssign):
        return _py_target_binds_name(stmt.target, name)
    if isinstance(stmt, ast.TypeAlias):
        return stmt.name.id == name
    return False


def _py_with_expr_kind(expr: ast.AST, name: str, kind: str | None) -> str | None:
    if kind is not None or _py_nodes_touch_module_name((expr,), name):
        return "conditional"
    return None


def _py_with_item_kind(
    item: ast.withitem, call_pos: tuple[int, int], name: str, kind: str | None
) -> tuple[bool, str | None]:
    if _py_stmt_contains_pos(item.context_expr, call_pos):
        return True, _py_with_expr_kind(item.context_expr, name, kind)
    kind = _py_with_expr_kind(item.context_expr, name, kind)
    if item.optional_vars is None:
        return False, kind
    if _py_stmt_contains_pos(item.optional_vars, call_pos):
        return True, _py_with_expr_kind(item.optional_vars, name, kind)
    if _py_target_binds_name(item.optional_vars, name):
        return True, "definite"
    return False, _py_with_expr_kind(item.optional_vars, name, kind)


def _py_with_binds_before_pos(
    stmt: ast.With | ast.AsyncWith, call_pos: tuple[int, int], name: str
) -> str | None:
    kind: str | None = None
    for item in stmt.items:
        done, kind = _py_with_item_kind(item, call_pos, name, kind)
        if done:
            return kind
    return kind


def _py_pattern_binds_name(pattern: ast.pattern, name: str) -> bool:
    for node in ast.walk(pattern):
        if isinstance(node, ast.MatchAs | ast.MatchStar) and node.name == name:
            return True
        if isinstance(node, ast.MatchMapping) and node.rest == name:
            return True
    return False


def _py_pattern_is_total_capture(pattern: ast.pattern, name: str) -> bool:
    """Whether binding `name` in `pattern` implies the whole pattern succeeded
    (cannot bind `name` and still fall through without a guard)."""
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None and pattern.name == name
    if (
        isinstance(pattern, ast.MatchMapping)
        and len(pattern.patterns) == 1
        and pattern.rest is None
    ):
        inner = pattern.patterns[0]
        return (
            isinstance(inner, ast.MatchAs)
            and inner.pattern is None
            and inner.name == name
        )
    return False


def _py_handler_type_touches_name(handler: ast.ExceptHandler, name: str) -> bool:
    return handler.type is not None and _py_nodes_touch_module_name(
        (handler.type,), name
    )


def _py_try_handler_bind_kind(
    stmt: ast.Try | ast.TryStar,
    idx: int,
    handler: ast.ExceptHandler,
    name: str,
) -> tuple[list[ast.stmt], str | None]:
    conservative = list(stmt.body)
    earlier_touch = _py_handler_type_touches_name(handler, name)
    for earlier in stmt.handlers[:idx]:
        if _py_handler_type_touches_name(earlier, name):
            earlier_touch = True
        if isinstance(stmt, ast.TryStar):
            conservative.extend(earlier.body)
            earlier_touch = earlier_touch or earlier.name == name
    if handler.name == name:
        return conservative, "definite"
    if earlier_touch:
        return conservative, "conditional"
    return conservative, None


def _py_try_branch_for_pos(
    stmt: ast.Try | ast.TryStar, call_pos: tuple[int, int], name: str
) -> tuple[list[ast.stmt], list[ast.stmt], list[ast.stmt], str | None]:
    if _py_stmts_contain_pos(stmt.body, call_pos):
        return [], [], stmt.body, None
    for idx, handler in enumerate(stmt.handlers):
        if _py_stmts_contain_pos(handler.body, call_pos):
            conservative, bind_kind = _py_try_handler_bind_kind(
                stmt, idx, handler, name
            )
            return [], conservative, handler.body, bind_kind
    if _py_stmts_contain_pos(stmt.orelse, call_pos):
        return stmt.body, [], stmt.orelse, None
    if _py_stmts_contain_pos(stmt.finalbody, call_pos):
        prefix = [
            *stmt.body,
            *(s for h in stmt.handlers for s in h.body),
            *stmt.orelse,
        ]
        any_handler_touch = any(
            h.name == name or _py_handler_type_touches_name(h, name)
            for h in stmt.handlers
        )
        return (
            [],
            prefix,
            stmt.finalbody,
            ("conditional" if any_handler_touch else None),
        )
    return [], [stmt], [], None


def _py_match_case_leaks_binding(case: ast.match_case, name: str) -> bool:
    if case.guard is not None and _py_nodes_touch_module_name((case.guard,), name):
        return True
    if not _py_pattern_binds_name(case.pattern, name):
        return False
    return case.guard is not None or not _py_pattern_is_total_capture(
        case.pattern, name
    )


def _py_match_case_bind_kind(
    case: ast.match_case, name: str, prior_kind: str | None
) -> str | None:
    if _py_pattern_binds_name(case.pattern, name):
        return "definite"
    if prior_kind is not None:
        return "conditional"
    if case.guard is not None and _py_nodes_touch_module_name((case.guard,), name):
        return "conditional"
    return None


def _py_match_branch_for_pos(
    stmt: ast.Match, call_pos: tuple[int, int], name: str
) -> tuple[list[ast.stmt], str | None]:
    prior_kind = _py_expr_touch_conditional(stmt.subject, name)
    if _py_stmt_contains_pos(stmt.subject, call_pos):
        return [], prior_kind
    for case in stmt.cases:
        if _py_stmts_contain_pos(case.body, call_pos):
            return case.body, _py_match_case_bind_kind(case, name, prior_kind)
        if case.guard is not None and _py_stmt_contains_pos(case.guard, call_pos):
            return [], _py_match_case_bind_kind(case, name, prior_kind)
        if _py_match_case_leaks_binding(case, name):
            prior_kind = "conditional"
    return [], prior_kind


def _py_compound_branch_for_pos(
    stmt: ast.stmt, call_pos: tuple[int, int], name: str
) -> tuple[list[ast.stmt], list[ast.stmt], list[ast.stmt], str | None]:
    """Return `(eager_prefix, conservative_prefix, branch_body, bind_kind)` for
    a compound statement containing `call_pos`."""
    if isinstance(stmt, ast.For | ast.AsyncFor | ast.While):
        return [], [stmt], [], None
    if isinstance(stmt, ast.If):
        test_kind = _py_expr_touch_conditional(stmt.test, name)
        if _py_stmt_contains_pos(stmt.test, call_pos):
            return [], [], [], test_kind
        if _py_stmts_contain_pos(stmt.body, call_pos):
            return [], [], stmt.body, test_kind
        branch = stmt.orelse if _py_stmts_contain_pos(stmt.orelse, call_pos) else []
        return [], [], branch, test_kind
    if isinstance(stmt, ast.With | ast.AsyncWith):
        branch = stmt.body if _py_stmts_contain_pos(stmt.body, call_pos) else []
        return [], [], branch, _py_with_binds_before_pos(stmt, call_pos, name)
    if isinstance(stmt, ast.Try | ast.TryStar):
        return _py_try_branch_for_pos(stmt, call_pos, name)
    if isinstance(stmt, ast.Match):
        branch, bind_kind = _py_match_branch_for_pos(stmt, call_pos, name)
        return [], [], branch, bind_kind
    return [], [], [], None


def _py_last_binding_index(stmts: list[ast.stmt], name: str) -> int:
    last = -1
    for idx, stmt in enumerate(stmts):
        if _py_stmt_touches_module_name(stmt, name):
            last = idx
    return last


def _py_node_has_init_exec(node: ast.AST) -> bool:
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            if not isinstance(cur, ast.Lambda) and cur.decorator_list:
                return True
            stack.extend(name_facts.def_time_children(cur))
            continue
        if isinstance(
            cur,
            ast.Call
            | ast.Await
            | ast.With
            | ast.AsyncWith
            | ast.For
            | ast.AsyncFor
            | ast.While
            | ast.Raise,
        ):
            return True
        if isinstance(cur, ast.ClassDef) and (
            cur.decorator_list or cur.bases or cur.keywords
        ):
            return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _py_deferred_can_run_before_rebind(
    stmts: list[ast.stmt], name: str, call_pos: tuple[int, int] | None
) -> bool:
    last_idx = _py_last_binding_index(stmts, name)
    if last_idx <= 0:
        return False
    if call_pos is None:
        return any(_py_node_has_init_exec(stmt) for stmt in stmts[:last_idx])
    top_idx = next(
        (
            idx
            for idx, stmt in enumerate(stmts)
            if _py_stmt_contains_pos(stmt, call_pos)
        ),
        -1,
    )
    if top_idx < 0 or top_idx >= last_idx:
        return False
    return any(_py_node_has_init_exec(stmt) for stmt in stmts[top_idx:last_idx])


def _py_class_body_contains_pos(cls: ast.ClassDef, call_pos: tuple[int, int]) -> bool:
    if not cls.body:
        return False
    body_start = _py_node_start(cls.body[0])
    body_end = _py_node_end(cls) or _py_node_end(cls.body[-1])
    return (
        body_start is not None
        and body_end is not None
        and body_start <= call_pos <= body_end
    )


def _py_find_child_class_for_pos(
    stmts: list[ast.stmt], call_pos: tuple[int, int]
) -> tuple[ast.ClassDef | None, bool]:
    """Return `(child_class, entered_func)` for `call_pos` inside `stmts`."""
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if not _py_stmt_contains_pos(node, call_pos):
            continue
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            return None, True
        if isinstance(node, ast.ClassDef):
            return (
                node if _py_class_body_contains_pos(node, call_pos) else None
            ), False
        stack.extend(ast.iter_child_nodes(node))
    return None, False


def _py_enclosing_class_body(
    body: list[ast.stmt], call_pos: tuple[int, int]
) -> list[ast.stmt] | None:
    """If `call_pos` lies directly inside a class suite within `body` (without
    entering a function or lambda), return that innermost class's body."""
    class_body: list[ast.stmt] | None = None
    stmts = body
    while True:
        found_cls, entered_func = _py_find_child_class_for_pos(stmts, call_pos)
        if entered_func:
            return None
        if found_cls is None:
            return class_body
        class_body = found_cls.body
        stmts = found_cls.body


def _py_find_child_fn_or_lambda(
    nodes: Iterable[ast.AST], call_pos: tuple[int, int]
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | None, bool]:
    """Return `(child_scope, is_lambda)` when `call_pos` lies inside a nested
    function or lambda body within `nodes` (defaults stay in enclosing scope)."""
    stack: list[ast.AST] = list(nodes)
    while stack:
        node = stack.pop()
        if not _py_stmt_contains_pos(node, call_pos):
            continue
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef
        ) and _py_stmts_contain_pos(node.body, call_pos):
            return node, False
        if isinstance(node, ast.Lambda) and _py_stmt_contains_pos(node.body, call_pos):
            return node, True
        stack.extend(ast.iter_child_nodes(node))
    return None, False


def _py_nested_closures_at_pos(
    body: Iterable[ast.AST], call_pos: tuple[int, int] | None
) -> tuple[list[ast.FunctionDef | ast.AsyncFunctionDef], list[ast.Lambda]]:
    """Any nested `def`/`async def` and `lambda` bodies enclosing `call_pos`."""
    if call_pos is None:
        return [], []
    nested_fns: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    nested_lambdas: list[ast.Lambda] = []
    nodes: Iterable[ast.AST] = body
    while True:
        child, is_lambda = _py_find_child_fn_or_lambda(nodes, call_pos)
        if child is None:
            return nested_fns, nested_lambdas
        if is_lambda and isinstance(child, ast.Lambda):
            nested_lambdas.append(child)
            nodes = (child.body,)
        elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            nested_fns.append(child)
            nodes = child.body


def _py_enclosing_with_closures(
    parsed: ast.Module,
    module_qn: str,
    caller_qn: str,
    call_pos: tuple[int, int] | None,
) -> tuple[
    bool,
    list[ast.FunctionDef | ast.AsyncFunctionDef],
    list[ast.stmt],
    list[ast.Lambda],
]:
    located, enclosing = _py_enclosing_defs_located(parsed, module_qn, caller_qn)
    if not located:
        return False, [], parsed.body, []
    base_body = enclosing[-1].body if enclosing else parsed.body
    extra_fns, lambdas = _py_nested_closures_at_pos(base_body, call_pos)
    if extra_fns:
        enclosing = [*enclosing, *extra_fns]
        base_body = enclosing[-1].body
    return True, enclosing, base_body, lambdas


def _py_module_prefix_for_pos(
    body: list[ast.stmt], call_pos: tuple[int, int]
) -> tuple[list[ast.stmt], ast.stmt | None]:
    """Return `(prefix_stmts, containing_stmt)` for an import-time call at `call_pos`."""
    prefix: list[ast.stmt] = []
    for stmt in body:
        start = _py_node_start(stmt)
        if start is not None and start > call_pos:
            break
        if _py_stmt_contains_pos(stmt, call_pos):
            return prefix, stmt
        prefix.append(stmt)
    return prefix, None


def _py_scope_defs(
    body: Iterable[ast.stmt], name: str
) -> list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef]:
    return [
        found for stmt in body for found in name_facts.scope_defs(stmt).get(name, ())
    ]


def _py_def_matches_line(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    target_line: int,
    target_col: int | None,
) -> bool:
    line_ok = node.lineno == target_line or (
        bool(node.decorator_list) and node.decorator_list[0].lineno == target_line
    )
    return line_ok and (target_col is None or node.col_offset == target_col)


def _py_def_pos(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> tuple[int, int]:
    return (node.lineno, node.col_offset)


def _py_find_named_def(
    body: Iterable[ast.stmt], part: str
) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | None:
    raw_name, has_marker, marker = part.partition(cs.DUP_QN_MARKER)
    defs = _py_scope_defs(body, raw_name)
    if not defs:
        return None
    if has_marker:
        line_str, _, col_str = marker.partition(cs.DUP_QN_COLUMN_MARKER)
        if not line_str.isdigit():
            return None
        target_line = int(line_str)
        target_col = int(col_str) if col_str.isdigit() else None
        matches = [
            node for node in defs if _py_def_matches_line(node, target_line, target_col)
        ]
        return matches[0] if len(matches) == 1 else None
    return min(defs, key=_py_def_pos)


def _py_stmt_has_star(stmt: ast.ImportFrom) -> bool:
    return any(alias.name == cs.GLOB_ALL for alias in stmt.names)


def _py_enclosing_defs_located(
    parsed: ast.Module, module_qn: str, caller_qn: str
) -> tuple[bool, list[ast.FunctionDef | ast.AsyncFunctionDef]]:
    if caller_qn == module_qn:
        return True, []
    prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
    if not caller_qn.startswith(prefix):
        return False, []
    body: list[ast.stmt] = parsed.body
    enclosing: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for part in caller_qn[len(prefix) :].split(cs.SEPARATOR_DOT):
        node = _py_find_named_def(body, part)
        if node is None:
            return False, []
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            enclosing.append(node)
        body = node.body
    return True, enclosing


def _py_enclosing_defs(
    parsed: ast.Module, module_qn: str, caller_qn: str
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return _py_enclosing_defs_located(parsed, module_qn, caller_qn)[1]


def _py_scope_imports(body: Iterable[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    """Every import statement executing in `body` (including `if`/`try`
    branches, excluding deferred function/class/lambda bodies)."""
    imports: list[ast.Import | ast.ImportFrom] = []
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import | ast.ImportFrom):
            imports.append(node)
            continue
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return imports


def _py_init_scope_imports(parsed: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Every import statement that can execute during module initialization
    (including top-level branches and class suites, excluding deferred
    function and lambda bodies)."""
    imports: list[ast.Import | ast.ImportFrom] = []
    stack: list[ast.AST] = list(parsed.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import | ast.ImportFrom):
            imports.append(node)
            continue
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return imports


def _py_module_scope_imports(parsed: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    return _py_scope_imports(parsed.body)


def _py_scope_has_non_import_binding(body: Iterable[ast.stmt], name: str) -> bool:
    """Whether `body` binds or deletes `name` outside plain `def`/`class`
    and `import` statements (e.g. assignment, walrus, `del`, or class `global`)."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import | ast.ImportFrom):
            continue
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            if _py_def_header_touches_module_name(node, name):
                return True
            continue
        if isinstance(node, ast.AnnAssign) and node.value is None:
            stack.extend(name_facts.ann_assign_exprs(node))
            continue
        if _py_node_binds_module_name(node, name):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _py_module_has_non_import_binding(parsed: ast.Module, name: str) -> bool:
    return _py_scope_has_non_import_binding(parsed.body, name)


def _py_scope_defines_name(body: Iterable[ast.stmt], name: str) -> bool:
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if node.name == name:
                return True
            continue
        if isinstance(node, ast.Lambda):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _py_module_scope_defines_name(parsed: ast.Module, name: str) -> bool:
    """Whether module scope (including `if`/`try` branches) declares `def`/`class` `name`."""
    return _py_scope_defines_name(parsed.body, name)


def _py_import_bound_names(stmt: ast.Import | ast.ImportFrom) -> set[str]:
    if isinstance(stmt, ast.Import):
        return {a.asname or a.name.split(cs.SEPARATOR_DOT)[0] for a in stmt.names}
    return {a.asname or a.name for a in stmt.names if a.name != cs.GLOB_ALL}


def _imports_beside(
    receiver: str,
    import_map: dict[str, str],
    local_var_types: dict[str, str] | None,
    language: cs.SupportedLanguage | None,
) -> dict[str, str]:
    """A file's imports without the package a Go local named `receiver`
    hides."""
    if (
        language != cs.SupportedLanguage.GO
        or receiver not in (local_var_types or {})
        or receiver not in import_map
    ):
        return import_map
    return {key: value for key, value in import_map.items() if key != receiver}


def _py_arg_names(args: ast.arguments) -> set[str]:
    return {
        *(p.arg for p in args.posonlyargs),
        *(p.arg for p in args.args),
        *(p.arg for p in args.kwonlyargs),
        *(p.arg for p in (args.vararg, args.kwarg) if p is not None),
    }


def _py_collect_local_import_names(parsed: ast.Module) -> frozenset[str]:
    """Every name imported inside a function/class, declared global/nonlocal,
    or bound as a lambda parameter."""
    names: set[str] = set()
    for node in ast.walk(parsed):
        if isinstance(node, ast.Lambda):
            names.update(_py_arg_names(node.args))
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            for child in ast.walk(node):
                if isinstance(child, ast.Import | ast.ImportFrom):
                    names.update(_py_import_bound_names(child))
                elif isinstance(child, ast.Global | ast.Nonlocal):
                    names.update(child.names)
    return frozenset(names)


def _py_global_writer_fns(
    parsed: ast.Module, name: str
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node
        for node in ast.walk(parsed)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and _py_func_declares_outer(node, name) == "global"
        and _python_body_binding(node.body, name)[0] != "none"
    ]


def _py_nonlocal_fn_action(
    node: ast.FunctionDef | ast.AsyncFunctionDef, name: str
) -> tuple[bool, bool]:
    """Return `(is_writer, descend_body)` for a nested function inside `name`'s owner."""
    outer = _py_func_declares_outer(node, name)
    state, _, _ = _python_body_binding(node.body, name)
    if outer == "global":
        return False, False
    if outer == "nonlocal":
        return state != "none", True
    shadows = state != "none" or _py_func_has_param(node, name)
    return False, not shadows


def _py_nested_nonlocal_writer_fns(
    owner_fn: ast.FunctionDef | ast.AsyncFunctionDef, name: str
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    writers: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    stack: list[ast.AST] = list(owner_fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            is_writer, descend = _py_nonlocal_fn_action(node, name)
            if is_writer:
                writers.append(node)
            if descend:
                stack.extend(node.body)
            continue
        if isinstance(node, ast.Lambda):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return writers


def _py_func_declares_outer(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, name: str
) -> str | None:
    return name_facts.outer_declarations(fn).get(name)


def _py_func_has_param(
    fn: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, name: str
) -> bool:
    return name in _py_arg_names(fn.args)


def _py_enclosing_scope_state(
    enclosing: list[ast.FunctionDef | ast.AsyncFunctionDef], name: str
) -> str:
    for fn in reversed(enclosing):
        outer = _py_func_declares_outer(fn, name)
        state, _, _ = _python_body_binding(fn.body, name)
        if outer in ("global", "nonlocal"):
            if state != "none":
                return "uncertain"
            if outer == "global":
                return "none"
            continue
        if state != "none":
            return state
        if _py_func_has_param(fn, name):
            return "uncertain"
    return "none"


def _py_caller_scope_state(
    parsed: ast.Module, module_qn: str, caller_qn: str, name: str
) -> str:
    """Return the innermost enclosing function's binding state for `name`:
    `import` (local import shadows module scope), `none` (reads module scope),
    or another state when locally bound."""
    return _py_enclosing_scope_state(
        _py_enclosing_defs(parsed, module_qn, caller_qn), name
    )


def _py_ast_directly_binds_name(parsed: ast.Module, name: str) -> bool:
    """Whether `parsed` binds or mutates `name` directly at module scope
    (excluding plain top-level `from ... import *`)."""
    for stmt in parsed.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if stmt.name == name or _py_def_header_touches_module_name(stmt, name):
                return True
        elif isinstance(stmt, ast.Import | ast.ImportFrom):
            if _py_import_effect(stmt, name) == "import":
                return True
        elif _py_stmt_touches_module_name(stmt, name):
            return True
    return False


def _py_node_mentions_dunder_all(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == cs.PY_DUNDER_ALL
    if isinstance(node, ast.Constant):
        return node.value == cs.PY_DUNDER_ALL
    if isinstance(node, ast.alias):
        return cs.PY_DUNDER_ALL in {node.name, node.asname}
    return (
        isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        and node.name == cs.PY_DUNDER_ALL
    )


def _py_module_may_define_dunder_all(parsed: ast.Module) -> bool:
    """Whether `parsed` mentions or could dynamically define `__all__`."""
    return any(_py_node_mentions_dunder_all(node) for node in ast.walk(parsed))
