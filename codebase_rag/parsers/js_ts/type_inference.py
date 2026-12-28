from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import cache, lru_cache, partial
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger
from tree_sitter import Node, QueryCursor

from ... import constants as cs
from ... import logs as ls
from ...types_defs import (
    ASTNode,
    FunctionRegistryTrieProtocol,
    NodeType,
    SpanBinding,
)
from ..type_guards import guarded_regions
from ..utils import (
    conflicting_declaration_spans,
    get_cached_query,
    local_write_spans,
    safe_decode_text,
    sorted_captures,
    unparenthesized,
    write_reach,
)
from . import utils as ut
from .reexports import js_ts_module_qn

# Callable node types whose bodies own their locals and returns; the shared
# JS_TS_FUNCTION_NODES tuple lacks the generator EXPRESSION form.
_JS_NESTED_CALLABLE_TYPES = frozenset(cs.JS_TS_FUNCTION_NODES) | {
    cs.TS_GENERATOR_FUNCTION
}

# Ancestor node types that bound a `let`/`const` declaration's scope: the
# nearest one governs the binding (a for-header declaration scopes to the for
# statement, a case-level one to the whole switch body).
_JS_SCOPE_CONTAINER_TYPES = frozenset(
    {
        cs.TS_STATEMENT_BLOCK,
        cs.TS_JS_SWITCH_BODY,
        cs.TS_JS_FOR_STATEMENT,
        cs.TS_JS_FOR_IN_STATEMENT,
    }
)

# Bindings a callable's body can introduce besides declarators, loops and
# catches: a function declaration at the body's top level is hoisted to the
# whole callable (one inside a block is block-scoped in strict code), a class
# declaration is scoped like `let`, and a named function or class EXPRESSION
# binds its name only inside itself.
_JS_HOISTED_DECLARATIONS = frozenset(
    {cs.TS_FUNCTION_DECLARATION, cs.TS_GENERATOR_FUNCTION_DECLARATION}
)
_JS_BLOCK_SCOPED_DECLARATIONS = frozenset(
    {cs.TS_CLASS_DECLARATION, cs.TS_ABSTRACT_CLASS_DECLARATION}
)
_JS_SELF_NAMED_EXPRESSIONS = frozenset(
    {cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION, cs.TS_CLASS_EXPRESSION}
)
_JS_CLASS_NODE_TYPES = frozenset(cs.JS_TS_CLASS_NODES) | _JS_BLOCK_SCOPED_DECLARATIONS
# TypeScript is compiled as strict code; a JS file is a module (always
# strict) when it has a top-level import or export.
_JS_STRICT_LANGUAGES = frozenset({cs.SupportedLanguage.TS, cs.SupportedLanguage.TSX})
_JS_MODULE_STATEMENTS = frozenset({cs.TS_IMPORT_STATEMENT, cs.TS_EXPORT_STATEMENT})

# Per callable: each name its own parameters, locals, loop and catch bindings
# and nested declarations introduce, with the byte spans where they bind it.
_JsBindingIndex = dict[str, list[tuple[int, int, tuple[int, int] | None]]]

# The signature node an overload of each implementation kind is written as.
_OVERLOAD_SIGNATURE_TYPES = {
    cs.TS_METHOD_DEFINITION: cs.TS_METHOD_SIGNATURE,
    cs.TS_FUNCTION_DECLARATION: cs.TS_FUNCTION_SIGNATURE,
}

# Declarations of a name: (scope start_byte, scope end_byte, `new` value node
# when the declarator's own initialiser constructs, else None). Assignments:
# (site byte, `new` value node).
_CtorDecls = dict[str, list[tuple[int, int, "ASTNode | None"]]]
_CtorAssigns = dict[str, list[tuple[int, "ASTNode"]]]
_CtorBindingIndex = tuple[_CtorDecls, _CtorAssigns]

# A function's own variables by the byte span each holds in, a name mapped
# to None declared there without a type; what each typed binding falls back
# to when a write disagrees; and one plain write: (name, site byte, type of
# the value written).
_OwnScopes = dict[tuple[int, int], dict[str, str | None]]
_OwnAnnotations = dict[tuple[tuple[int, int], str], str | None]
_PlainWrite = tuple[str, int, str | None]


class _BindingEvent(NamedTuple):
    site: int
    end: int
    name: str
    node: ASTNode
    write: bool


@dataclass(slots=True)
class _ScopedNames:
    found: dict[str, list[tuple[int, int, ASTNode]]]
    assigned: dict[str, list[tuple[ASTNode, ASTNode]]]
    module_qn: str
    language: cs.SupportedLanguage
    local_var_types: Mapping[str, str]
    spans: dict[str, list[tuple[int, int, str | None]]] = dataclass_field(
        default_factory=dict
    )

    def type_at(self, name: str, site: int) -> str | None:
        held = [span for span in self.spans.get(name, ()) if span[0] <= site < span[1]]
        if not held:
            return self.local_var_types.get(name)
        return min(held, key=lambda span: span[1] - span[0])[2]

    def binding_span(self, name: str, site: int) -> tuple[int, int, ASTNode] | None:
        held = [span for span in self.found.get(name, ()) if span[0] <= site < span[1]]
        return min(held, key=lambda span: span[1] - span[0]) if held else None

    def binding(self, name: str, site: int) -> ASTNode | None:
        span = self.binding_span(name, site)
        return span[2] if span is not None else None


if TYPE_CHECKING:
    from pathlib import Path

    from ...types_defs import LanguageQueries
    from ..import_processor import ImportProcessor

_JS_DECLARATOR_QUERY = "(variable_declarator) @declarator"


def _container_element(type_str: str | None) -> str | None:
    """The element inside a canonical ``list[<element>]`` marker, else ``None``."""
    if (
        type_str
        and type_str.startswith(cs.JS_LIST_TYPE_PREFIX)
        and type_str.endswith("]")
    ):
        return type_str[len(cs.JS_LIST_TYPE_PREFIX) : -1] or None
    return None


def _tree_root(node: ASTNode) -> ASTNode:
    while node.parent is not None:
        node = node.parent
    return node


@lru_cache(maxsize=1)
def _declared_types(root: ASTNode) -> frozenset[str]:
    # A file can declare its own Array<T>. Check the module once, even if
    # many functions iterate parameters with the same annotation.
    result: set[str] = set()
    for statement in root.named_children:
        if statement.type == cs.TS_EXPORT_STATEMENT:
            statement = statement.child_by_field_name(cs.FIELD_DECLARATION) or statement
        if statement.type in (
            cs.TS_TYPE_ALIAS_DECLARATION,
            cs.TS_CLASS_DECLARATION,
            cs.TS_INTERFACE_DECLARATION,
        ):
            name = statement.child_by_field_name(cs.FIELD_NAME)
            if name and (text := safe_decode_text(name)):
                result.add(text)
    return frozenset(result)


def _find_function_declaration(root: ASTNode, name: str) -> ASTNode | None:
    """The single same-file free function by name, else ``None``.

    Matches a declaration or an arrow bound by a declarator (`const f =
    (): T => ...`, whose annotation rides the arrow node). Without lexical
    scope resolution, two same-named functions (a local shadowing a
    top-level one) cannot be attributed to a call site, so more than one
    match yields nothing rather than a possibly wrong binding.
    """
    matches = _function_declarations(root).get(name, ())
    return matches[0] if len(matches) == 1 else None


@lru_cache(maxsize=1)
def _function_declarations(root: ASTNode) -> Mapping[str, tuple[ASTNode, ...]]:
    """Every free function of one tree by name, in document order.

    Each `for (x of f())` looked `f` up by walking the whole module tree, and
    the loop is typed once per enclosing function, so a file of N such loops
    cost O(N^2): 830 s for 2,000 functions (issue #2453). The walk now runs
    once per tree. One slot, because every lookup names the tree of the file
    being processed; keyed on the root node, which tree-sitter compares by
    tree, so a re-parsed file builds its own.
    """
    found: dict[str, list[ASTNode]] = {}
    stack: list[ASTNode] = [root]
    while stack:
        current = stack.pop()
        if declared := _declared_function(current):
            name, function = declared
            found.setdefault(name, []).append(function)
        stack.extend(
            c for c in reversed(current.named_children) if c.named_child_count > 0
        )
    return MappingProxyType({name: tuple(nodes) for name, nodes in found.items()})


def _declared_function(node: ASTNode) -> tuple[str, ASTNode] | None:
    """The name and callable `node` declares as a free function, if any."""
    if node.type in (
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
    ):
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        name = safe_decode_text(name_node) if name_node is not None else None
        return (name, node) if name else None
    if node.type != cs.TS_VARIABLE_DECLARATOR:
        return None
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    value_node = node.child_by_field_name(cs.FIELD_VALUE)
    if (
        name_node is None
        or value_node is None
        or value_node.type not in cs.JS_PAIR_FUNCTION_VALUE_TYPES
    ):
        return None
    name = safe_decode_text(name_node)
    return (name, value_node) if name else None


def _own_return_values(callable_node: ASTNode) -> list[ASTNode | None]:
    """What each of the callable's own returns hands back, parentheses
    dropped; ``None`` for a bare `return;`. An arrow's expression body is
    its one return value."""
    body = callable_node.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return []
    if body.type != cs.TS_STATEMENT_BLOCK:
        return [unparenthesized(body)]
    returns: list[ASTNode] = []
    ut.find_return_statements(body, returns)
    return [
        unparenthesized(next(iter(node.named_children), None))
        for node in returns
        if JsTypeInferenceEngine._return_belongs_to(node, callable_node)
    ]


def _const_declaration(node: ASTNode | None) -> bool:
    return (
        node is not None
        and node.type == cs.TS_LEXICAL_DECLARATION
        and (kind := node.child_by_field_name(cs.FIELD_KIND)) is not None
        and kind.type == cs.JS_CONST_KEYWORD
    )


def _binding_value(node: ASTNode | None) -> ASTNode | None:
    while node is not None and (
        node.type in cs.TS_CAST_WRAPPER_TYPES
        or node.type == cs.TS_PARENTHESIZED_EXPRESSION
    ):
        node = node.named_child(0)
    return node


def module_factory_constants(root: ASTNode) -> dict[str, str]:
    """Module-level `const run = build()`, keyed by the name being bound."""
    factories: dict[str, str] = {}
    for child in root.named_children:
        declaration = _exported_declaration(child)
        if not _const_declaration(declaration):
            continue
        for binding in declaration.named_children:
            if binding.type != cs.TS_VARIABLE_DECLARATOR:
                continue
            name = binding.child_by_field_name(cs.FIELD_NAME)
            value = _binding_value(binding.child_by_field_name(cs.FIELD_VALUE))
            if (
                name is not None
                and name.type == cs.TS_IDENTIFIER
                and value is not None
                and value.type == cs.TS_CALL_EXPRESSION
                and (callee := value.child_by_field_name(cs.FIELD_FUNCTION))
                and callee.type == cs.TS_IDENTIFIER
                and (local := safe_decode_text(name))
                and (factory := safe_decode_text(callee))
            ):
                factories[local] = factory
    return factories


def returned_local_function(factory: ASTNode) -> str | None:
    """The one function bound in the factory body that every return names."""
    if any(
        child.type in cs.TS_CHAIN_OPAQUE_CALLABLE_KEYWORDS for child in factory.children
    ):
        return None
    body = factory.child_by_field_name(cs.FIELD_BODY)
    result: str | None = None
    for value in _own_return_values(factory):
        value = _binding_value(value)
        if (
            value is None
            or value.type != cs.TS_IDENTIFIER
            or not (name := safe_decode_text(value))
            or (result is not None and name != result)
            or not (binding := ut.enclosing_value_declaration(value, name))
            or ut.declaring_block(binding) != body
        ):
            return None
        if any(
            ut.enclosing_value_declaration(target, name) == binding
            for target in ut.js_ts_writes(factory).get(name, ())
        ):
            # `inner = replacement` returns another function than declared.
            return None
        if binding.type != cs.TS_FUNCTION_DECLARATION and not (
            binding.type == cs.TS_VARIABLE_DECLARATOR
            and _const_declaration(binding.parent)
            and (fn := _binding_value(binding.child_by_field_name(cs.FIELD_VALUE)))
            and fn.type in cs.JS_PAIR_FUNCTION_VALUE_TYPES
        ):
            return None
        result = name
    return result


def _overload_signatures(callable_node: ASTNode) -> list[ASTNode]:
    """The overload signatures written for this implementation beside it:
    in its class body, or in its module or block (each may be exported).

    A static and an instance method of one name are two members, each with
    its own overloads, so only signatures of the same staticness count.
    """
    signature_type = _OVERLOAD_SIGNATURE_TYPES.get(callable_node.type)
    static = ut.is_static_member(callable_node)
    name = safe_decode_text(callable_node.child_by_field_name(cs.FIELD_NAME))
    scope = callable_node.parent
    if scope is not None and scope.type == cs.TS_EXPORT_STATEMENT:
        scope = scope.parent
    if signature_type is None or not name or scope is None:
        return []
    return [
        member
        for child in scope.named_children
        if (member := _exported_declaration(child)).type == signature_type
        and safe_decode_text(member.child_by_field_name(cs.FIELD_NAME)) == name
        and ut.is_static_member(member) == static
    ]


def _method_in_body(
    class_body: ASTNode, method_name: str, static: bool
) -> ASTNode | None:
    """The class's own `method_name` body with the wanted staticness: a
    static and an instance method may share the name."""
    return next(
        (
            member
            for member in class_body.named_children
            if member.type == cs.TS_METHOD_DEFINITION
            and safe_decode_text(member.child_by_field_name(cs.FIELD_NAME))
            == method_name
            and ut.is_static_member(member) == static
        ),
        None,
    )


def _member_name(member: ASTNode) -> str | None:
    # A TS class field keeps its key in `name`, a JS one in `property`.
    key = member.child_by_field_name(cs.FIELD_NAME) or member.child_by_field_name(
        cs.FIELD_PROPERTY
    )
    return safe_decode_text(key) if key is not None else None


def _member_key(member: ASTNode) -> str | None:
    """The property a class member declares: `size`, `'size'` and
    `['size']` all declare `size`, while `#size` is a name of its own and a
    computed `[key]` names no property this can read."""
    key = member.child_by_field_name(cs.FIELD_NAME) or member.child_by_field_name(
        cs.FIELD_PROPERTY
    )
    if key is not None and key.type == cs.TS_JS_COMPUTED_PROPERTY_NAME:
        key = next(iter(key.named_children), None)
        if key is None or key.type != cs.TS_STRING:
            return None
    if key is not None and key.type == cs.TS_STRING:
        parts = key.named_children
        if any(part.type != cs.TS_STRING_FRAGMENT for part in parts):
            return None
        return "".join(safe_decode_text(part) or "" for part in parts)
    return safe_decode_text(key) if key is not None else None


def _only_type_argument(generic: ASTNode) -> ASTNode | None:
    args = generic.child_by_field_name(cs.TS_FIELD_TYPE_ARGUMENTS)
    if args is None or args.named_child_count != 1:
        return None
    return args.named_children[0]


def _single_non_nullish_member(union: ASTNode) -> ASTNode | None:
    members = [
        child
        for child in union.named_children
        if (safe_decode_text(child) or "") not in cs.TS_NULLISH_TYPE_TEXTS
    ]
    return members[0] if len(members) == 1 else None


def _exported_declaration(node: ASTNode) -> ASTNode:
    if node.type == cs.TS_EXPORT_STATEMENT and (
        declaration := node.child_by_field_name(cs.FIELD_DECLARATION)
    ):
        return declaration
    return node


def _this_value_of(callable_node: ASTNode) -> str | None:
    # `this` in a class's instance method is an instance of the receiver's
    # class; in a static one it is the receiver class itself (a subclass's
    # when called through it). Only a class member's `this` is either.
    parent = callable_node.parent
    if (
        callable_node.type != cs.TS_METHOD_DEFINITION
        or parent is None
        or parent.type != cs.TS_CLASS_BODY
    ):
        return None
    if ut.is_static_member(callable_node):
        return cs.JS_RECEIVER_CLASS
    return cs.JS_RECEIVER_INSTANCE


def _js_await_call(arguments: ASTNode) -> ASTNode | None:
    # The call whose argument list this is, when that call is the grammar's
    # parse of `await (X)()`: a call to an identifier spelled `await`.
    call = arguments.parent
    if call is None or call.type != cs.TS_CALL_EXPRESSION:
        return None
    func = call.child_by_field_name(cs.FIELD_FUNCTION)
    if (
        func is not None
        and func.type == cs.TS_IDENTIFIER
        and safe_decode_text(func) == cs.JS_AWAIT_IDENTIFIER
    ):
        return call
    return None


def _narrowed_bindings(
    regions: list[SpanBinding], names: _ScopedNames
) -> Iterator[SpanBinding]:
    # The right operands of && and the body share one test. A
    # write in an operand also invalidates the later regions.
    for start, end, name, bound in regions:
        writes = (write.start_byte for write, _ in names.assigned.get(name, ()))
        stop = min((write for write in writes if start <= write < end), default=end)
        yield start, stop, name, bound
        # An untyped callback parameter can shadow the tested name.
        for left, right, typed in names.spans.get(name, ()):
            if start < left and right <= stop:
                yield left, right, name, typed or cs.UNTYPED_SPAN_BINDING
        if stop < end:
            break


def _object_type_qn(declaration: ASTNode, module_qn: str) -> str | None:
    """What the definition pass names an interface or a type alias."""
    from ...language_spec import LANGUAGE_SPECS
    from ..class_ingest.identity import resolve_class_identity_fallback

    language = cs.SupportedLanguage.TS
    identity = resolve_class_identity_fallback(
        declaration, module_qn, language, LANGUAGE_SPECS[language]
    )
    return identity[0] if identity else None


class JsTypeInferenceEngine:
    __slots__ = (
        "import_processor",
        "function_registry",
        "project_name",
        "_find_method_ast_node",
        "_callable_result",
        "_queries",
        "_module_qn_to_file_path",
        "_binding_root",
        "_binding_module_strict",
        "_binding_indexes",
        "_module_block_binding_index",
    )

    def __init__(
        self,
        import_processor: ImportProcessor,
        function_registry: FunctionRegistryTrieProtocol,
        project_name: str,
        find_method_ast_node_func: Callable[[str], ASTNode | None],
        queries: Mapping[cs.SupportedLanguage, LanguageQueries] | None = None,
        callable_result: Callable[[str, bool], str | None] | None = None,
        module_qn_to_file_path: Mapping[str, Path] | None = None,
    ):
        self.import_processor = import_processor
        self.function_registry = function_registry
        self.project_name = project_name
        self._find_method_ast_node = find_method_ast_node_func
        self._callable_result = callable_result
        self._queries = queries
        self._module_qn_to_file_path = module_qn_to_file_path
        # Binding indexes of the callables in ONE parsed file. Holding that
        # file's root keeps its tree alive, so a node id can never be
        # recycled into a newer parse that the stale indexes would answer.
        self._binding_root: ASTNode | None = None
        self._binding_module_strict = False
        self._binding_indexes: dict[tuple[int, int], _JsBindingIndex] = {}
        self._module_block_binding_index: _JsBindingIndex | None = None

    def _get_declarators_via_query(
        self, caller_node: ASTNode, language: cs.SupportedLanguage | None = None
    ) -> list[Node] | None:
        if self._queries is None:
            return None
        # sorted: frozenset order varies across runs (str-hash randomization) and
        # the first language with queries wins, so keep it deterministic.
        langs = [language] if language is not None else sorted(cs.JS_TS_LANGUAGES)
        for lang in langs:
            lang_queries = self._queries.get(lang)
            if lang_queries and "language" in lang_queries:
                try:
                    q = get_cached_query(lang_queries["language"], _JS_DECLARATOR_QUERY)
                    cursor = QueryCursor(q)
                    captures = sorted_captures(cursor, caller_node)
                    return captures.get("declarator", [])
                except Exception:  # noqa: S112 - a failed query falls through to the next language
                    continue
        return None

    def build_local_variable_type_map(
        self,
        caller_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
    ) -> dict[str, str]:
        local_var_types: dict[str, str] = {}
        declarator_count = 0
        # Seeded first so a declarator that rebinds the name wins.
        self._seed_interface_parameters(caller_node, local_var_types, module_qn)

        declarator_nodes = self._get_declarators_via_query(caller_node, language)
        if declarator_nodes is not None:
            for current in declarator_nodes:
                declarator_count += 1
                self._record_declarator(current, local_var_types, module_qn, language)
        else:
            stack: list[ASTNode] = [caller_node]
            while stack:
                current = stack.pop()
                if current.type == cs.TS_VARIABLE_DECLARATOR:
                    declarator_count += 1
                    self._record_declarator(
                        current, local_var_types, module_qn, language
                    )
                stack.extend(reversed(current.children))

        # After declarators so a loop over an already-typed variable can read
        # its container marker.
        self._seed_for_of_variables(caller_node, local_var_types, module_qn, language)

        logger.debug(
            "Built JS variable type map with {count} variables (found {declarator_count} declarators total)",
            count=len(local_var_types),
            declarator_count=declarator_count,
        )
        return local_var_types

    def own_scope_variable_types(
        self,
        func_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
    ) -> _OwnScopes:
        """The variables a function declares itself, the ones a nested
        function captures (issue #3200), by the byte span each holds in: a
        `let` or `const` holds in its block, where a same-named one in a
        sibling block is another variable. A name mapped to None is declared
        there without a type, and still hides a same-named one further out.
        Unlike the caller map, a nested function's own declarations are left
        out: a same-named local there is a different variable.

        A binding keeps its type only while every plain write to it agrees:
        the nested function may run after `r = new Other()`, so a write of
        another or an unknown type leaves the declared annotation, if any
        (Greptile on #3331). A write in a nested function counts unless a
        declaration of that function holds the name where the write is."""
        root = func_node
        while root.parent is not None:
            root = root.parent
        scopes: _OwnScopes = {}
        for name, spans in self._js_binding_index(func_node, root, language).items():
            for start, end, _ in spans:
                scopes.setdefault((start, end), {})[name] = None
        annotated: _OwnAnnotations = {}
        # A first-party interface parameter types as it does in the
        # function's own map (#2524); a `var` redeclaring it wins below.
        parameters: dict[str, str] = {}
        self._seed_interface_parameters(func_node, parameters, module_qn)
        if parameters:
            whole = (func_node.start_byte, func_node.end_byte)
            scopes.setdefault(whole, {}).update(parameters)
            annotated.update(((whole, name), qn) for name, qn in parameters.items())
        writes = self._walk_own_scope(
            func_node, root, scopes, annotated, module_qn, language
        )
        self._apply_own_scope_writes(scopes, annotated, writes)
        return scopes

    def module_variable_types(
        self, root: Node, module_qn: str, language: cs.SupportedLanguage
    ) -> dict[str, str]:
        scopes = self.own_scope_variable_types(root, module_qn, language)
        bindings = scopes.get((root.start_byte, root.end_byte), {})
        return {name: qn for name, qn in bindings.items() if qn is not None}

    def module_binding_is_shadowed(
        self,
        root: Node,
        name: str,
        point: int,
        language: cs.SupportedLanguage,
    ) -> bool:
        site = root.named_descendant_for_byte_range(point, point + 1)
        return site is not None and self._js_bound_by_enclosing_scope(
            site, name, language
        )

    def _walk_own_scope(
        self,
        func_node: ASTNode,
        root: ASTNode,
        scopes: _OwnScopes,
        annotated: _OwnAnnotations,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> list[_PlainWrite]:
        # Records the function's own typed declarators and returns the plain
        # writes to names it holds a type for: its own, and its nested
        # functions' writes to names no declaration of theirs holds at the
        # write. Walk own body first so a scope with no typed locals (such as
        # a bundled library's outer IIFE) never walks its nested functions.
        body = (
            func_node
            if func_node.parent is None
            else func_node.child_by_field_name(cs.FIELD_BODY)
        )
        if body is None:
            return []
        own_write_nodes, nested_roots = self._scan_own_scope_body(
            body, func_node, scopes, annotated, module_qn, language
        )
        typed_names = {
            name
            for names in scopes.values()
            for name, qn in names.items()
            if qn is not None
        }
        if not typed_names:
            return []
        writes: list[_PlainWrite] = [
            self._js_plain_write_from_target(name, node, module_qn, language)
            for name, node in own_write_nodes
            if name in typed_names
        ]
        self._collect_nested_scope_writes(
            nested_roots, typed_names, root, module_qn, language, writes
        )
        return writes

    def _scan_own_scope_body(
        self,
        body: ASTNode,
        func_node: ASTNode,
        scopes: _OwnScopes,
        annotated: _OwnAnnotations,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> tuple[list[tuple[str, ASTNode]], list[ASTNode]]:
        own_write_nodes: list[tuple[str, ASTNode]] = []
        nested_roots: list[ASTNode] = []
        own_stack: list[ASTNode] = [
            c for c in reversed(body.named_children) if c.named_child_count > 0
        ]
        while own_stack:
            current = own_stack.pop()
            # A class `static { ... }` block is a scope of its own, as a
            # function is: its `var r` is not the function's `r` (Greptile
            # on #3331).
            if (
                current.type in cs.JS_TS_FUNCTION_NODES
                or current.type == cs.TS_CLASS_STATIC_BLOCK
            ):
                nested_roots.append(current)
                continue
            if current.type == cs.TS_VARIABLE_DECLARATOR:
                self._record_own_declarator(
                    current, func_node, scopes, annotated, module_qn, language
                )
            elif (target := self._js_plain_write_target(current)) is not None:
                own_write_nodes.append((target, current))
            own_stack.extend(
                c for c in reversed(current.named_children) if c.named_child_count > 0
            )
        return own_write_nodes, nested_roots

    def _collect_nested_scope_writes(
        self,
        nested_roots: list[ASTNode],
        typed_names: set[str],
        root: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        writes: list[_PlainWrite],
    ) -> None:
        stack: list[tuple[ASTNode, tuple[ASTNode, ...]]] = [
            (child, (scope,))
            for scope in reversed(nested_roots)
            for child in reversed(scope.named_children)
            if child.named_child_count > 0
        ]
        while stack:
            current, nested = stack.pop()
            if (
                current.type in cs.JS_TS_FUNCTION_NODES
                or current.type == cs.TS_CLASS_STATIC_BLOCK
            ):
                nested = (*nested, current)
            elif (
                name := self._js_plain_write_target(current)
            ) is not None and name in typed_names:
                write = self._js_plain_write_from_target(
                    name, current, module_qn, language
                )
                if not self._js_written_in_own_scope(write, nested, root, language):
                    writes.append(write)
            stack.extend(
                (child, nested)
                for child in reversed(current.named_children)
                if child.named_child_count > 0
            )

    def _js_written_in_own_scope(
        self,
        write: _PlainWrite,
        nested: tuple[ASTNode, ...],
        root: ASTNode,
        language: cs.SupportedLanguage | None,
    ) -> bool:
        # Whether a nested function around the write binds the name where it
        # is written: `{ let r; } r = v` writes the `r` around the function,
        # the block's `r` holding in the block only (Greptile on #3331).
        name, pos, _value_type = write
        for scope in nested:
            if (
                scope.type in _JS_SELF_NAMED_EXPRESSIONS
                and self._js_declared_name(scope) == name
            ):
                return True
            spans = self._js_binding_index(scope, root, language).get(name, ())
            if any(start <= pos < end for start, end, _ in spans):
                return True
        return False

    @staticmethod
    def _apply_own_scope_writes(
        scopes: _OwnScopes, annotated: _OwnAnnotations, writes: list[_PlainWrite]
    ) -> None:
        for name, pos, value_type in writes:
            around = [
                span
                for span, names in scopes.items()
                if name in names and span[0] <= pos < span[1]
            ]
            if not around:
                continue
            # Nested spans: the innermost starts latest.
            span = max(around, key=lambda s: (s[0], -s[1]))
            held = scopes[span][name]
            if held is not None and value_type != held:
                scopes[span][name] = annotated.get((span, name))

    def _record_own_declarator(
        self,
        declarator: ASTNode,
        func_node: ASTNode,
        scopes: _OwnScopes,
        annotated: _OwnAnnotations,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> None:
        typed: dict[str, str] = {}
        if func_node.parent is None:
            name = safe_decode_text(declarator.child_by_field_name(cs.FIELD_NAME))
            if name and (
                qn := self._module_declarator_type(declarator, module_qn, language)
            ):
                typed[name] = qn
        else:
            self._record_declarator(declarator, typed, module_qn, language)
        if not typed:
            return
        span = self._js_declarator_span(declarator, func_node)
        scopes.setdefault(span, {}).update(typed)
        type_node = declarator.child_by_field_name("type")
        annotation = (
            self._annotation_type(type_node, module_qn)
            if type_node is not None
            else None
        )
        annotated.update(((span, name), annotation) for name in typed)

    def _module_declarator_type(
        self, declarator: ASTNode, module_qn: str, language: cs.SupportedLanguage | None
    ) -> str | None:
        target = declarator.child_by_field_name(cs.FIELD_NAME)
        if target is None or target.type != cs.TS_IDENTIFIER:
            return None
        annotation = declarator.child_by_field_name(cs.FIELD_TYPE)
        value = declarator.child_by_field_name(cs.FIELD_VALUE)
        # `const provider: Provider = { run() {} }` runs the object's own
        # `run`, which a call finds by the variable's name.
        if value is not None and value.type == cs.TS_OBJECT:
            return None
        if annotation is not None:
            return self._annotation_type(annotation, module_qn)
        if value is None:
            return None
        if value.type == cs.TS_CALL_EXPRESSION:
            return self._call_return_type(value, module_qn)
        return self._infer_js_variable_type_from_value(value, module_qn, language)

    @staticmethod
    def _js_plain_write_target(node: ASTNode) -> str | None:
        if node.type not in (
            cs.TS_JS_ASSIGNMENT_EXPRESSION,
            cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
        ):
            return None
        left = node.child_by_field_name(cs.FIELD_LEFT)
        if left is None or left.type != cs.TS_IDENTIFIER:
            return None
        return safe_decode_text(left) or None

    def _js_plain_write_from_target(
        self,
        name: str,
        node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> _PlainWrite:
        value = node.child_by_field_name(cs.TS_FIELD_RIGHT)
        value_type = (
            self._infer_js_variable_type_from_value(value, module_qn, language)
            if value is not None
            else None
        )
        return name, node.start_byte, value_type

    def _seed_interface_parameters(
        self, caller_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        # `use(r: Repo)` calling `r.find()` (issue #2524): the receiver's only
        # type is its annotation, and without it the call fell to the name-only
        # member gate, which cannot choose between the interface method and its
        # implementations. A named object alias also owns signatures (#3603).
        # Leave aliases without members to the underlying class lookup.
        local_var_types.update(self._parameter_types(caller_node, module_qn))

    def _parameter_types(
        self, callable_node: ASTNode, module_qn: str
    ) -> dict[str, str]:
        """The types a callable's own annotations give its parameters: the
        first-party interface each names, or the marker of a container."""
        params = callable_node.child_by_field_name(cs.FIELD_PARAMETERS)
        if params is None:
            return {}
        types = {
            name: interface_qn
            for name, type_name in ut.annotated_parameter_types(callable_node)
            if (
                interface_qn := self._nearest_interface_qn(params, type_name, module_qn)
            )
        }
        for param in params.named_children:
            pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN)
            annotation = param.child_by_field_name(cs.FIELD_TYPE)
            if not pattern or pattern.type != cs.TS_IDENTIFIER or not annotation:
                continue
            name = safe_decode_text(pattern)
            marker = self._annotation_type(annotation, module_qn)
            if name and marker and _container_element(marker):
                types[name] = marker
        return types

    def collect_scoped_declarations(
        self,
        caller_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None,
        local_var_types: Mapping[str, str],
    ) -> list[SpanBinding]:
        """Overlay the types of the declarations and writes visible at each call.

        Walk callback bodies too. A write to an outer name in a callback
        can affect later reads inside it, but the callback need never run.
        """
        found: dict[str, list[tuple[int, int, ASTNode]]] = {}
        assigned: dict[str, list[tuple[ASTNode, ASTNode]]] = {}
        narrowed: list[list[SpanBinding]] = []
        self._scoped_parameters(caller_node, found)
        stack: list[tuple[ASTNode, ASTNode]] = [
            (child, caller_node)
            for child in reversed(caller_node.named_children)
            if child.named_child_count > 0
        ]
        while stack:
            node, owner = stack.pop()
            if node.type in _JS_NESTED_CALLABLE_TYPES:
                owner = node
                self._scoped_parameters(node, found)
            elif node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION and (
                (target := node.child_by_field_name(cs.FIELD_LEFT)) is not None
                and target.type == cs.TS_IDENTIFIER
                and (name := safe_decode_text(target))
            ):
                assigned.setdefault(name, []).append((node, owner))
            elif node.type == cs.TS_BINARY_EXPRESSION:
                if regions := self._instanceof_bindings(node, module_qn, language):
                    narrowed.append(regions)
            else:
                self._scoped_binding(node, owner, found)
            stack.extend(
                (child, owner)
                for child in reversed(node.named_children)
                if child.named_child_count > 0
            )
        names = _ScopedNames(
            found,
            assigned,
            module_qn,
            language or cs.SupportedLanguage.JS,
            local_var_types,
        )
        bindings = self._scoped_spans(names)
        for regions in narrowed:
            bindings.extend(_narrowed_bindings(regions, names))
        return bindings

    def _instanceof_bindings(
        self,
        node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> list[SpanBinding]:
        if (
            safe_decode_text(node.child_by_field_name(cs.FIELD_OPERATOR))
            != "instanceof"
        ):
            return []
        left = node.child_by_field_name(cs.FIELD_LEFT)
        right = node.child_by_field_name(cs.FIELD_RIGHT)
        if left is None or left.type != cs.TS_IDENTIFIER or right is None:
            return []
        name = safe_decode_text(left)
        written = safe_decode_text(right)
        if not name or not written:
            return []
        # The right side is a value: a parameter of that name can hold any class.
        bound = (
            self._value_class(right, written, module_qn, language)
            if right.type == cs.TS_IDENTIFIER
            else self._scoped_class(node, written, module_qn)
        )
        if not bound:
            return []
        return [(start, end, name, bound) for start, end in guarded_regions(node)]

    def _scoped_spans(self, names: _ScopedNames) -> list[SpanBinding]:
        # Evaluate the declarations in scope-start order. A loop reads the
        # container in scope at its header, even when another loop binds
        # that same name. No recursion through a chain of containers (#3647).
        events = [
            _BindingEvent(start, end, name, node, False)
            for name, declarations in names.found.items()
            for start, end, node in declarations
        ]
        events.extend(
            _BindingEvent(node.end_byte, owner.end_byte, name, node, True)
            for name, assignments in names.assigned.items()
            for node, owner in assignments
            if name in names.found
        )
        declarations: dict[str, list[tuple[int, int, str | None]]] = {}
        for event in sorted(events, key=lambda ev: (ev.site, ev.write)):
            self._apply_binding_event(event, names, declarations)
        return self._finalize_scoped_bindings(names)

    def _apply_binding_event(
        self,
        event: _BindingEvent,
        names: _ScopedNames,
        declarations: dict[str, list[tuple[int, int, str | None]]],
    ) -> None:
        name = event.name
        held = names.spans.setdefault(name, [])
        if event.write:
            value_type = self._assigned_value_type(event.node, names)
            if value_type and value_type == names.type_at(name, event.node.start_byte):
                return
            held.extend(
                local_write_spans(
                    declarations.get(name, ()),
                    event.node,
                    event.end,
                    value_type,
                )
            )
            return
        # A hoisted var owns writes even before its initializer runs.
        typed = (
            None
            if event.site < event.node.start_byte
            else self._scoped_declaration_type(event.node, name, names)
        )
        if typed is None and name in names.assigned:
            typed = cs.UNTYPED_SPAN_BINDING
        span = (event.site, event.end, typed)
        declarations.setdefault(name, []).append(span)
        held.append(span)

    @staticmethod
    def _finalize_scoped_bindings(names: _ScopedNames) -> list[SpanBinding]:
        bindings: list[SpanBinding] = []
        for name, spans in names.spans.items():
            # A single loop binding can still differ from the flat map
            # when its container was reassigned or became uncertain before the loop.
            if (
                len(spans) == 1
                and names.found[name][0][2].type == cs.TS_JS_FOR_IN_STATEMENT
            ):
                start, end, typed = spans[0]
                flat = names.local_var_types.get(name)
                if typed is not None and typed != flat and (typed or flat is not None):
                    bindings.append((start, end, name, typed))
                continue
            bindings.extend(
                conflicting_declaration_spans(name, spans, include_uncertain=True)
            )
        return bindings

    def _scoped_parameters(
        self,
        callable_node: ASTNode,
        found: dict[str, list[tuple[int, int, ASTNode]]],
    ) -> None:
        for name in self._js_parameter_names(callable_node):
            found.setdefault(name, []).append(
                (callable_node.start_byte, callable_node.end_byte, callable_node)
            )

    def _scoped_binding(
        self,
        node: ASTNode,
        owner: ASTNode,
        found: dict[str, list[tuple[int, int, ASTNode]]],
    ) -> None:
        # The scope rules are the binding index's; a declaration starts where
        # it ends, so its initialiser still reads the binding outside it.
        if node.type == cs.TS_VARIABLE_DECLARATOR:
            self._scoped_declarator_binding(node, owner, found)
            return
        names: list[str] = []
        span: tuple[int, int] | None = None
        if node.type == cs.TS_JS_FOR_IN_STATEMENT and (
            (left := node.child_by_field_name(cs.FIELD_LEFT)) is not None
            and (loop := self._js_loop_span(node, owner)) is not None
        ):
            names = sorted(ut.js_ts_pattern_names(left))
            span = (left.end_byte, loop[1])
        elif node.type == cs.TS_JS_CATCH_CLAUSE and (
            (param := node.child_by_field_name(cs.FIELD_PARAMETER)) is not None
        ):
            names = sorted(ut.js_ts_pattern_names(param))
            span = (param.end_byte, node.end_byte)
        if span is None:
            return
        for name in names:
            found.setdefault(name, []).append((span[0], span[1], node))

    def _scoped_declarator_binding(
        self,
        node: ASTNode,
        owner: ASTNode,
        found: dict[str, list[tuple[int, int, ASTNode]]],
    ) -> None:
        target = node.child_by_field_name(cs.FIELD_NAME)
        if target is None:
            return
        names = sorted(ut.js_ts_pattern_names(target))
        span = (node.end_byte, self._js_declarator_span(node, owner)[1])
        if node.parent is not None and node.parent.type == cs.TS_VARIABLE_DECLARATION:
            for name in names:
                found.setdefault(name, []).append(
                    (owner.start_byte, owner.end_byte, node)
                )
            if node.child_by_field_name(cs.FIELD_VALUE) is None:
                return
        for name in names:
            found.setdefault(name, []).append((span[0], span[1], node))

    def _scoped_declaration_type(
        self, node: ASTNode, name: str, names: _ScopedNames
    ) -> str | None:
        match node.type:
            case cs.TS_VARIABLE_DECLARATOR:
                target = node.child_by_field_name(cs.FIELD_NAME)
                if target is None or target.type != cs.TS_IDENTIFIER:
                    return None
                value = ut.receiver_operand(node.child_by_field_name(cs.FIELD_VALUE))
                if value is not None and value.type == cs.TS_NEW_EXPRESSION:
                    return self._constructed_class(
                        value, names.module_qn, names.language
                    )
                return self._declarator_type(node, names.module_qn, names.language)
            case cs.TS_JS_FOR_IN_STATEMENT:
                binding = self._for_of_binding(node)
                if binding is None:
                    return None
                right = binding[1]
                if right.type == cs.TS_IDENTIFIER and (
                    container := safe_decode_text(right)
                ):
                    container_type = names.type_at(container, right.start_byte)
                    if container_type == cs.UNTYPED_SPAN_BINDING:
                        return cs.UNTYPED_SPAN_BINDING
                    return _container_element(container_type)
                return self._for_of_element_type(
                    right, names.local_var_types, names.module_qn, names.language
                )
            case cs.TS_JS_CATCH_CLAUSE:
                return None
            case _:
                return self._parameter_types(node, names.module_qn).get(name)

    def _assigned_value_type(
        self, assignment: ASTNode, names: _ScopedNames
    ) -> str | None:
        value = ut.receiver_operand(assignment.child_by_field_name(cs.FIELD_RIGHT))
        if value is None:
            return None
        if value.type == cs.TS_NEW_EXPRESSION:
            return self._constructed_class(value, names.module_qn, names.language)
        if value.type != cs.TS_CALL_EXPRESSION:
            return None
        result = self._scoped_call_result(value, names)
        if result is not None:
            return result
        # An opaque call cannot justify carrying a previous concrete write
        # through it. The variable's own annotation still applies.
        target = safe_decode_text(assignment.child_by_field_name(cs.FIELD_LEFT))
        declaration = names.binding(target, assignment.start_byte) if target else None
        if declaration is not None and (
            annotation := declaration.child_by_field_name(cs.FIELD_TYPE)
        ):
            return self._annotation_type(annotation, names.module_qn)
        return cs.UNTYPED_SPAN_BINDING

    def _scoped_call_result(self, call: ASTNode, names: _ScopedNames) -> str | None:
        callee = call.child_by_field_name(cs.FIELD_FUNCTION)
        if callee is None:
            return None
        if callee.type == cs.TS_MEMBER_EXPRESSION:
            return self._scoped_method_result(callee, names)
        if callee.type != cs.TS_IDENTIFIER or not (name := safe_decode_text(callee)):
            return None
        target = self._factory_at(callee, name, names)
        if target is not None:
            if target.type in (
                cs.TS_GENERATOR_FUNCTION,
                cs.TS_GENERATOR_FUNCTION_DECLARATION,
            ):
                return cs.UNTYPED_SPAN_BINDING
            if target.type not in cs.JS_TS_CALLABLE_CLOSURE_TYPES:
                return None
            return self._chain_return_type(target, names.module_qn, names.language)
        if self._js_bound_by_enclosing_callable(callee, name, names.language):
            return None
        imported = self.import_processor.import_mapping.get(names.module_qn, {}).get(
            name
        )
        if imported and self._callable_result:
            return self._callable_result(imported, False)
        return None

    def _factory_at(
        self, site: ASTNode, name: str, names: _ScopedNames
    ) -> ASTNode | None:
        # A local function is hoisted, but a variable's initializer and any
        # subsequent replacement run at their own sites. Only writes to this
        # binding in an enclosing callable reach the call.
        binding, target = self._initial_factory_target(site, name, names)
        target = self._assigned_factory_target(site, name, binding, target, names)
        return unparenthesized(target)

    def _factory_binding(
        self, site: ASTNode, name: str, names: _ScopedNames
    ) -> tuple[ASTNode | None, ASTNode | None]:
        binding = names.binding(name, site.start_byte)
        declared = ut.enclosing_value_declaration(site, name)
        if (
            declared is not None
            and declared.type in _JS_HOISTED_DECLARATIONS
            and not self._js_bound_by_enclosing_callable(
                site, name, names.language, ut.declaring_block(declared)
            )
        ):
            return declared, declared
        return binding, declared

    def _initial_factory_target(
        self, site: ASTNode, name: str, names: _ScopedNames
    ) -> tuple[ASTNode | None, ASTNode | None]:
        binding, declared = self._factory_binding(site, name, names)
        if binding is not None and binding.type == cs.TS_VARIABLE_DECLARATOR:
            target = (
                binding.child_by_field_name(cs.FIELD_VALUE)
                if binding.end_byte <= site.start_byte
                else None
            )
            return binding, target
        if binding is None and not self._js_bound_by_enclosing_callable(
            site, name, names.language
        ):
            target = next(
                (
                    fn
                    for fn in _function_declarations(_tree_root(site)).get(name, ())
                    if ut.declaring_block(fn) is None
                ),
                None,
            )
            return None, target
        return binding, binding if binding == declared else None

    def _assigned_factory_target(
        self,
        site: ASTNode,
        name: str,
        binding: ASTNode | None,
        target: ASTNode | None,
        names: _ScopedNames,
    ) -> ASTNode | None:
        prior_init = (
            binding is not None
            and binding.type == cs.TS_VARIABLE_DECLARATOR
            and binding.end_byte <= site.start_byte
            and binding.child_by_field_name(cs.FIELD_VALUE) is not None
        )
        for assignment, owner in names.assigned.get(name, ()):
            if (
                not assignment.end_byte <= site.start_byte < owner.end_byte
                or self._factory_binding(assignment, name, names)[0] != binding
                or (
                    prior_init
                    and binding is not None
                    and assignment.end_byte < binding.end_byte
                )
            ):
                continue
            reached = JsTypeInferenceEngine._reaching_assignment_value(
                assignment, owner.end_byte, site.start_byte
            )
            if reached is not None:
                target = reached[0]
        return target

    @staticmethod
    def _reaching_assignment_value(
        assignment: ASTNode, owner_end: int, site_start: int
    ) -> tuple[ASTNode | None] | None:
        for start, end, certain in write_reach(assignment, owner_end):
            if start <= site_start < end:
                return (
                    assignment.child_by_field_name(cs.FIELD_RIGHT) if certain else None,
                )
        return None

    def _scoped_method_target(
        self, receiver: ASTNode, name: str, names: _ScopedNames
    ) -> tuple[str | None, bool]:
        declared = ut.enclosing_value_declaration(receiver, name)
        binding = names.binding_span(name, receiver.start_byte)
        if declared is not None and declared.type in _JS_CLASS_NODE_TYPES:
            limit = ut.declaring_block(declared)
            shadowed = self._js_bound_by_enclosing_callable(
                receiver, name, names.language, limit
            ) or (
                binding is not None
                and limit is not None
                and limit.start_byte <= binding[0]
                and binding[1] <= limit.end_byte
            )
            if not shadowed:
                return self._declared_class_qn(declared, names.module_qn), True
        if binding is not None:
            return names.type_at(name, receiver.start_byte), False
        if self._js_bound_by_enclosing_callable(receiver, name, names.language):
            return None, False
        return self._resolve_js_class_name(name, names.module_qn), True

    def _scoped_method_result(self, callee: ASTNode, names: _ScopedNames) -> str | None:
        receiver = callee.child_by_field_name(cs.FIELD_OBJECT)
        member = safe_decode_text(callee.child_by_field_name(cs.FIELD_PROPERTY))
        if receiver is None or receiver.type != cs.TS_IDENTIFIER or not member:
            return None
        name = safe_decode_text(receiver)
        if not name or self._callable_result is None:
            return None
        class_qn, static = self._scoped_method_target(receiver, name, names)
        if not class_qn:
            return None
        result = self._callable_result(f"{class_qn}{cs.SEPARATOR_DOT}{member}", static)
        return class_qn if result == cs.JS_RECEIVER_INSTANCE else result

    def _first_party_interface_qn(self, type_name: str, module_qn: str) -> str | None:
        # An import names the symbol or its module, so both spellings are tried
        # before a same-file declaration.
        imported = self.import_processor.import_mapping.get(module_qn, {}).get(
            type_name
        )
        candidates = [f"{module_qn}{cs.SEPARATOR_DOT}{type_name}"]
        if imported:
            candidates = [
                imported,
                f"{imported}{cs.SEPARATOR_DOT}{type_name}",
                *candidates,
            ]
        return next((qn for qn in candidates if self._owns_signatures(qn)), None)

    def _owns_signatures(self, qn: str) -> bool:
        kind = self.function_registry.get(qn)
        return kind == NodeType.INTERFACE or (
            kind == NodeType.TYPE
            and any(
                label == NodeType.METHOD
                for _, label in self.function_registry.find_with_prefix(qn)
            )
        )

    def _nearest_interface_qn(
        self, site: ASTNode, type_name: str, module_qn: str
    ) -> str | None:
        """The interface or object type `type_name` read at `site` is: the
        one an enclosing function declares, else the module's or an imported
        one. `use<Remote>(c: Remote)` reads its own type parameter, which is
        none."""
        declaration = ut.enclosing_type_declaration(site, type_name)
        if declaration is None:
            return self._first_party_interface_qn(type_name, module_qn)
        if declaration.type not in cs.TS_TYPE_ONLY_EXPORT_DECLARATIONS:
            return None
        natural = _object_type_qn(declaration, module_qn)
        if natural is None:
            return None
        # Two functions of a file can each declare a type of one name.
        variant = f"{natural}{cs.DUP_QN_MARKER}{declaration.start_point[0] + 1}"
        qn = variant if variant in self.function_registry else natural
        return qn if self._owns_signatures(qn) else None

    def _record_declarator(
        self,
        declarator: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
    ) -> None:
        """One declarator's type: the annotation is declared truth and wins
        over value inference; an annotation-only ``let u: User;`` still types.
        """
        name_node = declarator.child_by_field_name("name")
        if name_node is None or not name_node.text:
            return
        var_name = safe_decode_text(name_node)
        if var_name is None:
            return
        logger.debug(
            "Found variable declarator: {var_name} in {module_qn}",
            var_name=var_name,
            module_qn=module_qn,
        )
        if var_type := self._declarator_type(declarator, module_qn, language):
            local_var_types[var_name] = var_type
            logger.debug(ls.JS_VAR_INFERRED, var_name=var_name, var_type=var_type)
        else:
            logger.debug(
                "Could not infer type for variable: {var_name}", var_name=var_name
            )

    def _declarator_type(
        self,
        declarator: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> str | None:
        # Precedence: a `new` expression is exact runtime truth and beats the
        # declared annotation (`const s: IService = new UserService()` types as
        # the concrete class); the annotation beats the remaining value
        # heuristics; an annotation-only `let u: User;` still types.
        value_node = declarator.child_by_field_name("value")
        var_type = None
        if value_node is not None and value_node.type == cs.TS_NEW_EXPRESSION:
            var_type = self._infer_js_variable_type_from_value(
                value_node, module_qn, language
            )
        if var_type is None and (type_node := declarator.child_by_field_name("type")):
            var_type = self._annotation_type(type_node, module_qn)
        if var_type is None and value_node is not None:
            var_type = self._infer_js_variable_type_from_value(
                value_node, module_qn, language
            )
        return var_type

    def _annotation_type(self, annotation_node: ASTNode, module_qn: str) -> str | None:
        """The type of a ``type_annotation`` node (`: User`, `: User[]`, ...)."""
        inner = next(iter(annotation_node.named_children), None)
        return self._type_from_type_node(inner, module_qn) if inner else None

    def _type_from_type_node(self, node: ASTNode, module_qn: str) -> str | None:
        if node.type == cs.TS_UNION_TYPE:
            return self._union_member_type(node, module_qn)
        if node.type == cs.TS_ARRAY_TYPE:
            inner = next(iter(node.named_children), None)
            element = self._type_from_type_node(inner, module_qn) if inner else None
            return self._element_marker(element)
        if node.type == cs.TS_GENERIC_TYPE:
            return self._generic_type(node, module_qn)
        if node.type == cs.TS_TYPE_IDENTIFIER:
            name = safe_decode_text(node)
            if not name:
                return None
            return self._scoped_class(node, name, module_qn) or name
        if node.type == cs.TS_NESTED_TYPE_IDENTIFIER:
            return safe_decode_text(node)
        return None

    def _union_member_type(self, node: ASTNode, module_qn: str) -> str | None:
        # `User | null` names a single concrete member; wider unions are
        # not a receiver type.
        members = [
            child
            for child in node.named_children
            if (safe_decode_text(child) or "") not in cs.TS_NULLISH_TYPE_TEXTS
        ]
        if len(members) == 1:
            return self._type_from_type_node(members[0], module_qn)
        return None

    def _generic_type(self, node: ASTNode, module_qn: str) -> str | None:
        """`Array<User>` and friends carry an element; other generics do not."""
        name_node = node.child_by_field_name("name")
        if (
            name_node is None
            or (safe_decode_text(name_node) or "") not in cs.TS_ARRAY_GENERIC_NAMES
        ):
            return None
        name = safe_decode_text(name_node)
        if name in self.import_processor.import_mapping.get(
            module_qn, {}
        ) or name in _declared_types(_tree_root(node)):
            return None
        arguments = next(
            (child for child in node.named_children if child != name_node), None
        )
        if arguments is None:
            return None
        argument_types = list(arguments.named_children)
        if len(argument_types) != 1:
            return None
        return self._element_marker(
            self._type_from_type_node(argument_types[0], module_qn)
        )

    @staticmethod
    def _element_marker(element: str | None) -> str | None:
        # Nested containers (`User[][]`) have no scalar element to iterate to.
        if element is None or element.startswith(cs.JS_LIST_TYPE_PREFIX):
            return None
        return f"list[{element}]"

    def _seed_for_of_variables(
        self,
        caller_node: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> None:
        stack: list[ASTNode] = [caller_node]
        while stack:
            node = stack.pop()
            if node.type == cs.TS_JS_FOR_IN_STATEMENT:
                self._seed_one_for_of(node, local_var_types, module_qn, language)
            stack.extend(
                c for c in reversed(node.named_children) if c.named_child_count > 0
            )

    @staticmethod
    def _for_of_binding(node: ASTNode) -> tuple[str, ASTNode] | None:
        # `for (x of xs)`: the loop variable and the container it walks.
        operator = node.child_by_field_name("operator")
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if (
            operator is None
            or left is None
            or right is None
            or safe_decode_text(operator) != cs.TS_JS_OPERATOR_OF
            or left.type != cs.TS_IDENTIFIER
        ):
            return None
        loop_var = safe_decode_text(left)
        return (loop_var, right) if loop_var else None

    def _seed_one_for_of(
        self,
        node: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> None:
        if (binding := self._for_of_binding(node)) is None:
            return
        loop_var, right = binding
        element = self._for_of_element_type(right, local_var_types, module_qn, language)
        # The map is function-wide while the loop binding is block-scoped: the
        # header REBINDS the name, so an entry that disagrees with the loop's
        # element (or an element the engine cannot type) would emit wrong
        # edges on one side of the loop. Dropping it beats guessing.
        existing = local_var_types.get(loop_var)
        if existing is not None and existing != element:
            del local_var_types[loop_var]
            return
        if element:
            local_var_types[loop_var] = element
            logger.debug(ls.JS_VAR_INFERRED, var_name=loop_var, var_type=element)

    def _for_of_element_type(
        self,
        right: ASTNode,
        local_var_types: Mapping[str, str],
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> str | None:
        if right.type == cs.TS_IDENTIFIER:
            name = safe_decode_text(right)
            return _container_element(local_var_types.get(name)) if name else None
        if right.type == cs.TS_CALL_EXPRESSION:
            # A scalar return is not an element type; only the marker unwraps.
            return _container_element(self._call_return_type(right, module_qn))
        if right.type == cs.TS_ARRAY:
            return self._array_literal_element_type(right, module_qn, language)
        return None

    def _array_literal_element_type(
        self,
        array_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> str | None:
        """`[new Widget(), new Widget()]` names its element; a literal whose
        elements construct different classes, or mix constructions with other
        expressions, guarantees nothing and yields ``None``."""
        element: str | None = None
        for child in array_node.named_children:
            if child.type != cs.TS_NEW_EXPRESSION:
                return None
            class_name = ut.extract_constructor_name(child)
            if not class_name or self._js_bound_by_enclosing_scope(
                child, class_name, language
            ):
                return None
            resolved = self._resolve_js_class_name(class_name, module_qn) or class_name
            if element is None:
                element = resolved
            elif element != resolved:
                return None
        return element

    def _call_return_type(self, call_node: ASTNode, module_qn: str) -> str | None:
        func_node = call_node.child_by_field_name("function")
        if func_node is None:
            return None
        if func_node.type == cs.TS_IDENTIFIER:
            # The shared method lookup only knows `Class.method` shapes, so a
            # free function is located in its own file's tree (imported
            # functions stay out of reach without AST access; honest miss).
            callee = safe_decode_text(func_node)
            if not callee:
                return None
            fn_node = _find_function_declaration(_tree_root(call_node), callee)
            if fn_node is None:
                return None
            fn_qn = f"{module_qn}{cs.SEPARATOR_DOT}{callee}"
            return self._annotated_return_type_of(
                fn_node, module_qn
            ) or self._analyze_return_statements(fn_node, fn_qn, module_qn)
        if func_node.type == cs.TS_MEMBER_EXPRESSION and (
            method_call := ut.extract_method_call(func_node)
        ):
            return self._infer_js_method_return_type(method_call, module_qn)
        return None

    def _annotated_return_type_of(
        self, callable_node: ASTNode, module_qn: str
    ) -> str | None:
        annotation = callable_node.child_by_field_name("return_type")
        return self._annotation_type(annotation, module_qn) if annotation else None

    @staticmethod
    def static_member(class_body: ASTNode, member_name: str) -> tuple[bool, int | None]:
        """Whether the class declares a static `member_name` of its own, and
        the line of its body when that member is a plain method or a field
        that holds a function.

        Any own static of the name (a field, a getter or setter too) hides
        a parent's, so a caller walking up `extends` stops at it; one with no
        method body to read answers no line.
        """
        declared = False
        for member in class_body.named_children:
            if not ut.is_static_member(member) or _member_name(member) != member_name:
                continue
            declared = True
            if member.type == cs.TS_METHOD_SIGNATURE:
                continue
            if member.type == cs.TS_METHOD_DEFINITION and not any(
                child.type in cs.TS_ACCESSOR_KEYWORDS for child in member.children
            ):
                return True, member.start_point[0] + 1
            value = member.child_by_field_name(cs.FIELD_VALUE)
            if value is not None and ut.arrow_binding_name(value) == member_name:
                return True, value.start_point[0] + 1
            return True, None
        return declared, None

    @staticmethod
    def keeps_static(class_body: ASTNode, member_name: str) -> bool:
        """Whether the constructor runs `this.m = this.constructor.m`."""
        stored = f"{cs.JS_THIS_CALL_PREFIX}{member_name}"
        static = f"{cs.JS_THIS_CALL_PREFIX}{cs.KEYWORD_CONSTRUCTOR}.{member_name}"
        return any(
            safe_decode_text(write.child_by_field_name(cs.FIELD_LEFT)) == stored
            and safe_decode_text(write.child_by_field_name(cs.FIELD_RIGHT)) == static
            for member in class_body.named_children
            if _member_name(member) == cs.KEYWORD_CONSTRUCTOR
            and (block := member.child_by_field_name(cs.FIELD_BODY)) is not None
            for statement in block.named_children
            if statement.type == cs.TS_EXPRESSION_STATEMENT
            for write in statement.named_children
            if write.type == cs.TS_JS_ASSIGNMENT_EXPRESSION
        )

    @staticmethod
    def member_sides(
        class_body: ASTNode, member_name: str, *, runtime: bool = False
    ) -> tuple[bool, bool]:
        """Whether the class body declares `member_name` for its instances,
        and whether it declares a static one: two namespaces, which may
        share the name.

        Any kind of member counts: a method or accessor, a field (`declare`
        and optional ones too), an overload or an abstract signature. Each is
        what TypeScript reads as the class's own member of that name.
        """
        instance = static = False
        for member in class_body.named_children:
            if _member_key(member) != member_name:
                continue
            # A TypeScript `declare` field adds type information but emits
            # no property that could shadow a method on the prototype.
            if runtime and any(c.type == cs.TS_DECLARE for c in member.children):
                continue
            if ut.is_static_member(member):
                static = True
            else:
                instance = True
        return instance, static

    def visible_class(
        self,
        site: ASTNode,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> str | None:
        """The class `name` written at `site` refers to: the module's own or
        an imported one, unless a parameter, local or nested declaration
        around `site` rebinds it. Nothing outside the module's own scope is
        searched, so a name it does not bind names no class."""
        if self._js_bound_by_enclosing_callable(site, name, language):
            return None
        return self._resolve_js_class_name(name, module_qn)

    def callable_return_type(
        self,
        root: ASTNode,
        path: list[str],
        module_qn: str,
        language: cs.SupportedLanguage,
        static: bool,
        *,
        awaited: bool = False,
    ) -> str | None:
        """`path`: the callable's qn segments below its module, a method's
        last one following its class's path, a function's alone. `static`:
        the call reaches the class's static member of that name, not its
        instance one."""
        if len(path) == 1:
            callable_node = _find_function_declaration(root, path[0])
        else:
            body = ut.find_class_body_at(root, path[:-1])
            callable_node = _method_in_body(body, path[-1], static) if body else None
        if callable_node is None:
            return None
        return self._chain_return_type(
            callable_node, module_qn, language, awaited=awaited
        )

    def _chain_return_type(
        self,
        callable_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        *,
        awaited: bool = False,
    ) -> str | None:
        """The class a call to this callable evaluates to, read in its own
        module, so the next hop of a fluent chain can bind (issue #2468).

        A declared return is the answer when it names one class; with none,
        every return must hand back `this`, or every one construct the same
        class. A `this` return (or `: this`) is answered with a receiver
        marker the caller binds to the class it called through. Anything else
        names no class, and the chain ends there rather than guess.
        """
        if any(
            child.type in cs.TS_CHAIN_OPAQUE_CALLABLE_KEYWORDS
            and not (awaited and child.type == cs.TS_JS_ASYNC_KEYWORD)
            for child in callable_node.children
        ):
            return None
        this_value = _this_value_of(callable_node)
        if signatures := _overload_signatures(callable_node):
            # A caller sees only the overloads, never the implementation's
            # own signature; `pick(1)` may be a B where the body builds an A.
            declared = {
                self._declared_chain_type(
                    annotation, this_value, module_qn, awaited=awaited
                )
                if (annotation := sig.child_by_field_name(cs.FIELD_RETURN_TYPE))
                else None
                for sig in signatures
            }
            return declared.pop() if len(declared) == 1 else None
        annotation = callable_node.child_by_field_name(cs.FIELD_RETURN_TYPE)
        if annotation is not None:
            return self._declared_chain_type(
                annotation, this_value, module_qn, awaited=awaited
            )
        return self._evident_return_class(
            callable_node, this_value, module_qn, language
        )

    def _declared_chain_type(
        self,
        annotation: ASTNode,
        this_value: str | None,
        module_qn: str,
        *,
        awaited: bool = False,
    ) -> str | None:
        declared = next(iter(annotation.named_children), None)
        return (
            self._chain_type_of(declared, this_value, module_qn, awaited=awaited)
            if declared is not None
            else None
        )

    def _chain_type_of(
        self,
        declared: ASTNode,
        this_value: str | None,
        module_qn: str,
        *,
        awaited: bool = False,
    ) -> str | None:
        if declared.type == "this_type":
            # The `this` type names an instance; TS allows it in no static.
            return this_value if this_value == cs.JS_RECEIVER_INSTANCE else None
        if declared.type == cs.TS_UNION_TYPE:
            # `Product | undefined` names its one class.
            member = _single_non_nullish_member(declared)
            return (
                self._chain_type_of(member, this_value, module_qn, awaited=awaited)
                if member is not None
                else None
            )
        name_node = (
            declared.child_by_field_name(cs.FIELD_NAME)
            if declared.type == cs.TS_GENERIC_TYPE
            else declared
        )
        if name_node is None or name_node.type != cs.TS_TYPE_IDENTIFIER:
            return self._type_from_type_node(declared, module_qn)
        # `Builder<T>` is a Builder; an array-shaped generic is a container,
        # and `Promise<T>` names no first-party class.
        name = safe_decode_text(name_node)
        if awaited and self._is_builtin_promise(declared, name_node, module_qn):
            settled = _only_type_argument(declared)
            return (
                self._chain_type_of(settled, this_value, module_qn, awaited=True)
                if settled is not None
                else None
            )
        if not name or name in cs.TS_ARRAY_GENERIC_NAMES:
            return None
        return self._scoped_class(name_node, name, module_qn)

    def _is_builtin_promise(
        self, declared: ASTNode, name_node: ASTNode, module_qn: str
    ) -> bool:
        return (
            declared.type == cs.TS_GENERIC_TYPE
            and (name := safe_decode_text(name_node)) == "Promise"
            and ut.enclosing_type_declaration(name_node, name) is None
            and not self._resolve_js_class_name(name, module_qn)
        )

    def _scoped_class(self, site: ASTNode, name: str, module_qn: str) -> str | None:
        """The class `name` read at `site` is, innermost scope first: a class
        declared in an enclosing function, method or namespace (by its own
        qn), else the module's own or an imported one. A nearer binding that
        is no class, or one a qn cannot name, answers nothing rather than
        letting the module-level class of that name stand in."""
        declaration = ut.enclosing_type_declaration(site, name)
        if declaration is None:
            return self._first_party_interface_qn(
                name, module_qn
            ) or self._resolve_js_class_name(name, module_qn)
        return self._declared_class_qn(declaration, module_qn)

    @staticmethod
    def _declared_class_qn(declaration: ASTNode, module_qn: str) -> str | None:
        path = ut.class_qn_path(declaration)
        return cs.SEPARATOR_DOT.join([module_qn, *path]) if path else None

    def _constructed_class(
        self, value: ASTNode, module_qn: str, language: cs.SupportedLanguage
    ) -> str | None:
        constructor = value.child_by_field_name(cs.FIELD_CONSTRUCTOR)
        name = (
            safe_decode_text(constructor)
            if constructor is not None and constructor.type == cs.TS_IDENTIFIER
            else None
        )
        if constructor is None or not name:
            return self._infer_js_variable_type_from_value(value, module_qn, language)
        return self._value_class(constructor, name, module_qn, language)

    def _value_class(
        self,
        site: ASTNode,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> str | None:
        """The class that `name` holds where `site` reads it as a value."""
        # A value position: the nearest value binding of the name wins. The
        # block walk finds the nearest declaration; a parameter, hoisted
        # `var`, catch or loop binding in a callable between the read and
        # that declaration is nearer still, and is no class.
        declaration = ut.enclosing_value_declaration(site, name)
        limit = ut.declaring_block(declaration) if declaration is not None else None
        if self._js_bound_by_enclosing_callable(site, name, language, limit):
            return None
        if declaration is None:
            return self._resolve_js_class_name(name, module_qn)
        return self._declared_class_qn(declaration, module_qn)

    def _evident_return_class(
        self,
        callable_node: ASTNode,
        this_value: str | None,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> str | None:
        values = _own_return_values(callable_node)
        if not values or None in values:
            return None
        if all(value.type == cs.TS_THIS for value in values if value is not None):
            return this_value
        constructed = {
            self._constructed_class(value, module_qn, language)
            if value.type == cs.TS_NEW_EXPRESSION
            else None
            for value in values
            if value is not None
        }
        return constructed.pop() if len(constructed) == 1 else None

    def _infer_js_variable_type_from_value(
        self,
        value_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
    ) -> str | None:
        if inferred := self.import_processor.ts_bindings.expression_type(
            module_qn, value_node
        ):
            return inferred
        logger.debug(
            "Inferring type from value node type: {node_type}",
            node_type=value_node.type,
        )
        if value_node.type == cs.TS_ARRAY:
            return self._element_marker(
                self._array_literal_element_type(value_node, module_qn, language)
            )

        if value_node.type == cs.TS_NEW_EXPRESSION:
            if class_name := ut.extract_constructor_name(value_node):
                if self._js_bound_by_enclosing_callable(
                    value_node, class_name, language
                ):
                    logger.debug(
                        "Construction of {class_name} reads a binding of the enclosing callable, not the module class; left untyped",
                        class_name=class_name,
                    )
                    return None
                class_qn = self._resolve_js_class_name(class_name, module_qn)
                return class_qn or class_name

            return self._namespace_constructor_type(value_node, module_qn, language)

        elif value_node.type == cs.TS_CALL_EXPRESSION and (
            call_type := self._infer_js_call_value_type(value_node, module_qn)
        ):
            return call_type

        logger.debug(
            "No type inference pattern matched for value node type: {node_type}",
            node_type=value_node.type,
        )
        return None

    def _namespace_constructor_type(
        self,
        value: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage | None,
    ) -> str | None:
        constructor = ut.constructor_of(value)
        if constructor is None or constructor.type != cs.TS_MEMBER_EXPRESSION:
            return None
        obj = constructor.child_by_field_name(cs.FIELD_OBJECT)
        prop = constructor.child_by_field_name(cs.FIELD_PROPERTY)
        if (
            obj is None
            or obj.type != cs.TS_IDENTIFIER
            or prop is None
            or prop.type != cs.TS_PROPERTY_IDENTIFIER
        ):
            return None
        namespace, name = safe_decode_text(obj), safe_decode_text(prop)
        imports = self.import_processor
        if (
            not namespace
            or not name
            or not imports.binds_js_whole_module(module_qn, namespace)
        ):
            return None
        target = imports.import_mapping.get(module_qn, {}).get(namespace)
        import_site = imports.js_import_site_start(module_qn, namespace)
        if not target or self._js_bound_by_enclosing_scope(
            value, namespace, language, import_site=import_site
        ):
            return None
        candidate = f"{target}{cs.SEPARATOR_DOT}{name}"
        qn = imports.follow_js_reexports(
            candidate,
            imports.module_qn_to_file_path,
            self.function_registry,
            require_exported=True,
        )
        return (
            qn
            if self._is_exported_namespace_class(target, name, candidate, qn)
            else None
        )

    def _is_exported_namespace_class(
        self, target: str, name: str, candidate: str, qn: str
    ) -> bool:
        # Reject non-classes, module-private declarations, and declarations
        # registered on the target barrel that are not exported under `name`
        # (Greptile P1, #4154).
        if (
            not qn
            or self.function_registry.get(qn) != NodeType.CLASS
            or self.function_registry.is_module_private(qn)
        ):
            return False
        if qn != candidate:
            return True
        imports = self.import_processor
        barrel = js_ts_module_qn(target, imports.module_qn_to_file_path)
        barrel_exports = imports.js_export_bindings.get(barrel) if barrel else None
        if not barrel_exports:
            return False
        export = barrel_exports.get(name)
        return export is not None and export.target == qn

    def _infer_js_call_value_type(
        self, value_node: ASTNode, module_qn: str
    ) -> str | None:
        # `obj.method()` takes the method's inferred return type; a bare
        # `factory()` is typed by the callee's own name.
        func_node = value_node.child_by_field_name("function")
        func_type = func_node.type if func_node else "None"
        logger.debug("Call expression func_node type: {func_type}", func_type=func_type)
        if func_node is None:
            return None
        if func_node.type == cs.TS_MEMBER_EXPRESSION:
            return self._infer_js_member_call_type(func_node, module_qn)
        if func_node.type == cs.TS_IDENTIFIER and func_node.text:
            return safe_decode_text(func_node)
        return None

    def _infer_js_member_call_type(
        self, func_node: ASTNode, module_qn: str
    ) -> str | None:
        method_call_text = ut.extract_method_call(func_node)
        logger.debug(
            "Extracted method call: {method_call}", method_call=method_call_text
        )
        if not method_call_text:
            return None
        if inferred_type := self._infer_js_method_return_type(
            method_call_text, module_qn
        ):
            logger.debug(
                "JS type inference: {method_call}() returns {inferred_type}",
                method_call=method_call_text,
                inferred_type=inferred_type,
            )
            return inferred_type
        logger.debug(
            "Could not infer return type for {method_call}()",
            method_call=method_call_text,
        )
        return None

    def _infer_js_method_return_type(
        self, method_call: str, module_qn: str
    ) -> str | None:
        parts = method_call.split(cs.SEPARATOR_DOT)
        if len(parts) != 2:
            logger.debug(
                "Method call {method_call} doesn't have 2 parts",
                method_call=method_call,
            )
            return None

        class_name, method_name = parts

        class_qn = self._resolve_js_class_name(class_name, module_qn)
        if not class_qn:
            logger.debug(
                "Could not resolve class name {class_name} in module {module_qn}",
                class_name=class_name,
                module_qn=module_qn,
            )
            return None

        logger.debug(
            "Resolved {class_name} to {class_qn}",
            class_name=class_name,
            class_qn=class_qn,
        )

        method_qn = f"{class_qn}{cs.SEPARATOR_DOT}{method_name}"
        logger.debug(
            "Looking for method {method_qn} in function registry", method_qn=method_qn
        )

        method_node = self._find_method_ast_node(method_qn)
        if not method_node:
            logger.debug(
                "Could not find AST node for method {method_qn}", method_qn=method_qn
            )
            return None

        # A declared return annotation is the cheapest, most reliable source;
        # body analysis is the fallback (issue #1303). Resolve annotations in
        # the method's declaring module so an imported factory's `Result` does
        # not bind to an unrelated `Result` in the caller's module.
        declaring_module = self._module_of_qn(class_qn) or module_qn
        return_type = self._annotated_return_type_of(
            method_node, declaring_module
        ) or self._analyze_return_statements(method_node, method_qn, declaring_module)
        if return_type and declaring_module != module_qn:
            return_type = self._qualify_cross_module_return(
                return_type, declaring_module
            )
        logger.debug(
            "Analyzed return statements for {method_qn}, got type: {return_type}",
            method_qn=method_qn,
            return_type=return_type,
        )
        return return_type

    def _module_of_qn(self, qn: str) -> str | None:
        if self._module_qn_to_file_path is not None:
            candidate = qn
            while cs.SEPARATOR_DOT in candidate:
                candidate = candidate.rpartition(cs.SEPARATOR_DOT)[0]
                if candidate in self._module_qn_to_file_path:
                    return candidate
        prefix, sep, _ = qn.rpartition(cs.SEPARATOR_DOT)
        return prefix if sep else None

    def _qualify_cross_module_return(
        self, return_type: str, declaring_module: str
    ) -> str | None:
        if (element := _container_element(return_type)) is not None:
            if cs.SEPARATOR_DOT in element:
                return return_type
            candidate = f"{declaring_module}{cs.SEPARATOR_DOT}{element}"
            if candidate in self.function_registry:
                return self._element_marker(candidate)
            return None
        if cs.SEPARATOR_DOT in return_type:
            return return_type
        candidate = f"{declaring_module}{cs.SEPARATOR_DOT}{return_type}"
        return candidate if candidate in self.function_registry else None

    def _resolve_js_class_name(self, class_name: str, module_qn: str) -> str | None:
        if module_qn in self.import_processor.import_mapping:
            import_map = self.import_processor.import_mapping[module_qn]
            if class_name in import_map:
                imported_qn = import_map[class_name]

                full_class_qn = f"{imported_qn}{cs.SEPARATOR_DOT}{class_name}"
                if (
                    full_class_qn in self.function_registry
                    and self.function_registry[full_class_qn] == NodeType.CLASS
                ):
                    return full_class_qn

                if self._module_qn_to_file_path is not None and not (
                    self.import_processor.binds_js_whole_module(module_qn, class_name)
                ):
                    return self.import_processor.follow_js_reexports(
                        imported_qn,
                        self._module_qn_to_file_path,
                        self.function_registry,
                        member=self.import_processor.is_js_member_import(
                            module_qn, class_name
                        ),
                    )
                return imported_qn

        local_class_qn = f"{module_qn}{cs.SEPARATOR_DOT}{class_name}"
        if (
            local_class_qn in self.function_registry
            and self.function_registry[local_class_qn] == NodeType.CLASS
        ):
            return local_class_qn

        return None

    def _get_language_obj(self) -> object | None:
        if self._queries is None:
            return None
        for lang in sorted(cs.JS_TS_LANGUAGES):
            lang_queries = self._queries.get(lang)
            if lang_queries and "language" in lang_queries:
                return lang_queries["language"]
        return None

    def _analyze_return_statements(
        self, method_node: ASTNode, method_qn: str, module_qn: str
    ) -> str | None:
        return_nodes: list[ASTNode] = []
        ut.find_return_statements(method_node, return_nodes, self._get_language_obj())

        # One O(body) scan shared by every `return <identifier>` in this
        # method, built on first use; deliberately NOT stored on the engine: a
        # tree-sitter node id is a recycled heap address across parses, and
        # holding Node values would pin whole trees against the bounded AST
        # cache.
        ctor_index = cache(partial(self._js_ctor_binding_index, method_node))

        found: set[str] = set()
        for return_node in return_nodes:
            # Nested callables own their returns: a callback's `return new
            # Foo()` (or `return x`) is the callback's value, never the
            # method's. The ONE exception is an IIFE whose call value the
            # method itself returns (`return (function () { return new C()
            # })()`): its direct-expression returns ARE the method's value.
            owner_is_method = self._return_belongs_to(return_node, method_node)
            if not owner_is_method and not self._iife_return_of(
                return_node, method_node
            ):
                continue
            if inferred := self._return_node_type(
                return_node, method_qn, module_qn, owner_is_method, ctor_index
            ):
                found.add(inferred)

        return next(iter(found)) if len(found) == 1 else None

    def _return_node_type(
        self,
        return_node: ASTNode,
        method_qn: str,
        module_qn: str,
        owner_is_method: bool,
        ctor_index: Callable[[], _CtorBindingIndex],
    ) -> str | None:
        for child in return_node.children:
            if child.type == "return":
                continue
            if inferred := self._return_child_type(
                child, method_qn, module_qn, owner_is_method, ctor_index
            ):
                return inferred
        return None

    def _return_child_type(
        self,
        child: ASTNode,
        method_qn: str,
        module_qn: str,
        owner_is_method: bool,
        ctor_index: Callable[[], _CtorBindingIndex],
    ) -> str | None:
        if inferred_type := ut.analyze_return_expression(child, method_qn):
            if child.type == cs.TS_NEW_EXPRESSION:
                return (
                    self._scoped_class(child, inferred_type, module_qn) or inferred_type
                )
            return inferred_type

        if not owner_is_method:
            # An IIFE's `return x` reads the IIFE's OWN locals; the
            # method-body binding index says nothing about them.
            return None

        # `return x` where the METHOD'S OWN body binds `x = new C(...)`
        # (the cache-then-construct factory, fastify's ContentType.from,
        # issue #992): the CONSTRUCTED class types the return when every
        # construction reaching THIS return's variable agrees. Bindings
        # resolve by SCOPE SPAN: the innermost declarator whose scope
        # encloses the return is the variable, so a nested-block shadow
        # neither erases an outer construction nor inherits it.
        # Unknown-value assignments (the cache hit) do not veto; a second
        # DIFFERENT class does.
        if child.type != cs.TS_IDENTIFIER or not (name := safe_decode_text(child)):
            return None
        return self._constructed_return_type(
            name, child.start_byte, ctor_index(), module_qn
        )

    def _constructed_return_type(
        self,
        name: str,
        start_byte: int,
        ctor_index: _CtorBindingIndex,
        module_qn: str,
    ) -> str | None:
        constructed = self._js_constructed_for(name, start_byte, ctor_index)
        if constructed is None:
            return None
        ctor = ut.extract_constructor_name(constructed)
        if not ctor:
            return None
        return self._scoped_class(constructed, ctor, module_qn) or ctor

    @staticmethod
    def _return_belongs_to(return_node: ASTNode, method_node: ASTNode) -> bool:
        current = return_node.parent
        while current is not None:
            if current.type in _JS_NESTED_CALLABLE_TYPES:
                return current.id == method_node.id
            current = current.parent
        return False

    def _iife_return_of(self, return_node: ASTNode, method_node: ASTNode) -> bool:
        # True when the return's owning callable is immediately invoked and
        # the call's value is returned by the method itself, so the inner
        # return IS the method's return value. A callback ARGUMENT never
        # qualifies: its owner is not the callee of any enclosing call.
        owner = self._js_owning_callable(return_node)
        if owner is None or owner.id == method_node.id:
            return False
        call = self._js_enclosing_invocation(owner)
        if call is None:
            return False
        consumer = self._js_value_consumer_return(call)
        return consumer is not None and self._return_belongs_to(consumer, method_node)

    @staticmethod
    def _js_owning_callable(return_node: ASTNode) -> ASTNode | None:
        current = return_node.parent
        while current is not None:
            if current.type in _JS_NESTED_CALLABLE_TYPES:
                return current
            current = current.parent
        return None

    @staticmethod
    def _js_enclosing_invocation(owner: ASTNode) -> ASTNode | None:
        # Climb value-transparent wrappers; at a call, require the wrapped
        # owner to BE the callee (not an argument, not one operand of many).
        # The one argument-position exception: the JS grammar parses
        # `await (X)()` as a call to an identifier spelled `await` with X as
        # its sole argument, so that call IS a transparent await of X.
        node = owner
        current = owner.parent
        while current is not None:
            if (
                current.type == cs.TS_PARENTHESIZED_EXPRESSION
                or current.type in cs.TS_CAST_WRAPPER_TYPES
            ):
                node = current
                current = current.parent
                continue
            if current.type == cs.TS_ARGUMENTS:
                call = _js_await_call(current)
                if call is None:
                    return None
                node = call
                current = call.parent
                continue
            if current.type == cs.TS_CALL_EXPRESSION:
                func = current.child_by_field_name(cs.FIELD_FUNCTION)
                if func is not None and func.id == node.id:
                    return current
                return None
            return None
        return None

    @staticmethod
    def _js_value_consumer_return(call: ASTNode) -> ASTNode | None:
        current = call.parent
        while current is not None:
            if (
                current.type == cs.TS_PARENTHESIZED_EXPRESSION
                or current.type in cs.TS_CAST_WRAPPER_TYPES
                or current.type == cs.TS_AWAIT_EXPRESSION
            ):
                current = current.parent
                continue
            if current.type == cs.TS_RETURN_STATEMENT:
                return current
            return None
        return None

    def _js_ctor_binding_index(self, method_node: ASTNode) -> _CtorBindingIndex:
        # One scan of the method body (nested callables excluded: their
        # locals are their own) collecting every DECLARATION of every name
        # with the byte span of the scope it governs, plus every
        # `x = new C(...)` assignment site. Scope spans, not name equality,
        # decide which construction reaches which return.
        decls: _CtorDecls = {}
        assigns: _CtorAssigns = {}
        stack: list[ASTNode] = list(method_node.children)
        while stack:
            node = stack.pop()
            if node.type in _JS_NESTED_CALLABLE_TYPES:
                continue
            if node.type == cs.TS_VARIABLE_DECLARATOR:
                self._index_ctor_declarator(node, method_node, decls)
            elif node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
                self._index_ctor_assignment(node, assigns)
            elif node.type == cs.TS_JS_FOR_IN_STATEMENT:
                self._index_ctor_loop_binding(node, method_node, decls)
            elif node.type == cs.TS_JS_CATCH_CLAUSE:
                self._index_ctor_catch_binding(node, decls)
            stack.extend(node.children)
        return decls, assigns

    def _index_ctor_declarator(
        self, node: ASTNode, method_node: ASTNode, decls: _CtorDecls
    ) -> None:
        target = node.child_by_field_name(cs.FIELD_NAME)
        if target is None:
            return
        value = node.child_by_field_name(cs.FIELD_VALUE)
        ctor_value = (
            value if value is not None and value.type == cs.TS_NEW_EXPRESSION else None
        )
        is_lexical = (
            node.parent is not None and node.parent.type == cs.TS_LEXICAL_DECLARATION
        )
        span = (
            self._js_scope_span(node, method_node)
            if is_lexical
            else (method_node.start_byte, method_node.end_byte)
        )
        # A destructuring pattern introduces its names with an unknowable
        # value (the construction cannot be attributed to one of them).
        single = target.type == cs.TS_IDENTIFIER
        for bound_name in sorted(ut.js_ts_pattern_names(target)):
            decls.setdefault(bound_name, []).append(
                (span[0], span[1], ctor_value if single else None)
            )

    @staticmethod
    def _index_ctor_assignment(node: ASTNode, assigns: _CtorAssigns) -> None:
        target = node.child_by_field_name(cs.FIELD_LEFT)
        value = node.child_by_field_name(cs.TS_FIELD_RIGHT)
        if (
            target is not None
            and value is not None
            and target.type == cs.TS_IDENTIFIER
            and value.type == cs.TS_NEW_EXPRESSION
            and (bound_name := safe_decode_text(target))
        ):
            assigns.setdefault(bound_name, []).append((node.start_byte, value))

    def _index_ctor_loop_binding(
        self, node: ASTNode, method_node: ASTNode, decls: _CtorDecls
    ) -> None:
        # `for (const x of xs)` binds x over the loop; `for (var x of xs)`
        # hoists it; `for (x of xs)` (no kind) assigns an existing binding
        # and introduces nothing.
        kind = node.child_by_field_name(cs.FIELD_KIND)
        if kind is None:
            return
        left = node.child_by_field_name(cs.FIELD_LEFT)
        if left is None:
            return
        span = (
            (method_node.start_byte, method_node.end_byte)
            if kind.type == cs.TS_JS_VAR_KIND
            else (node.start_byte, node.end_byte)
        )
        for bound_name in sorted(ut.js_ts_pattern_names(left)):
            decls.setdefault(bound_name, []).append((span[0], span[1], None))

    def _index_ctor_catch_binding(self, node: ASTNode, decls: _CtorDecls) -> None:
        param = node.child_by_field_name(cs.FIELD_PARAMETER)
        if param is None:
            return
        for bound_name in sorted(ut.js_ts_pattern_names(param)):
            decls.setdefault(bound_name, []).append(
                (node.start_byte, node.end_byte, None)
            )

    def _js_bound_by_enclosing_callable(
        self,
        site: ASTNode,
        name: str,
        language: cs.SupportedLanguage | None,
        limit: ASTNode | None = None,
    ) -> bool:
        # `new Box()` constructs whatever `Box` is in scope at the site. A
        # parameter, local, loop or catch binding, or a function or class
        # declared inside an enclosing callable is a different value from
        # the module's class, often a constructor the caller is handed, and
        # typing the instance as the module class gave that class's methods
        # callers that never reach them (#2465). Only the module's own
        # binding, which the class lookup resolves, may type it. `limit`: a
        # block that declares the name itself; only callables inside it can
        # bind it nearer.
        callables: list[ASTNode] = []
        root = site
        current = site.parent
        inside = True
        while current is not None:
            inside = inside and (limit is None or current.id != limit.id)
            if (
                inside
                and current.type in _JS_SELF_NAMED_EXPRESSIONS
                and self._js_declared_name(current) == name
            ):
                # A named function or class expression binds its own name
                # inside itself only.
                return True
            if inside and current.type in _JS_NESTED_CALLABLE_TYPES:
                callables.append(current)
            root = current
            current = current.parent
        if not callables:
            return False
        pos = site.start_byte
        return any(
            start <= pos < end
            for callable_node in callables
            for start, end, _ in self._js_binding_index(
                callable_node, root, language
            ).get(name, ())
        )

    @staticmethod
    def _js_require_decl_start(node: ASTNode) -> tuple[int, int] | None:
        if node.type != cs.TS_VARIABLE_DECLARATOR or node.parent is None:
            return None
        target = node.child_by_field_name(cs.FIELD_NAME)
        value = node.child_by_field_name(cs.FIELD_VALUE)
        if (
            target is None
            or target.type != cs.TS_IDENTIFIER
            or value is None
            or value.type != cs.TS_CALL_EXPRESSION
        ):
            return None
        func = value.child_by_field_name(cs.FIELD_FUNCTION)
        if (
            func is None
            or func.type != cs.TS_IDENTIFIER
            or safe_decode_text(func) != cs.IMPORT_REQUIRE
        ):
            return None
        parent = node.parent
        return parent.start_point[0] + 1, parent.start_point[1]

    def _js_bound_by_enclosing_scope(
        self,
        site: ASTNode,
        name: str,
        language: cs.SupportedLanguage | None,
        *,
        import_site: tuple[int, int] | None = None,
    ) -> bool:
        # True when `name` is bound by an enclosing callable, class static
        # block, named function/class expression, or module-level block, loop,
        # switch, or catch scope (Greptile P1, #4154), excluding the
        # declaration supplying `import_site`.
        scopes: list[ASTNode] = []
        root = site
        current = site.parent
        while current is not None:
            if (
                current.type in _JS_SELF_NAMED_EXPRESSIONS
                and self._js_declared_name(current) == name
            ):
                return True
            if (
                current.type in _JS_NESTED_CALLABLE_TYPES
                or current.type == cs.TS_CLASS_STATIC_BLOCK
            ):
                scopes.append(current)
            root = current
            current = current.parent
        pos = site.start_byte
        if any(
            start <= pos < end and (import_site is None or decl_start != import_site)
            for scope in scopes
            for start, end, decl_start in self._js_binding_index(
                scope, root, language
            ).get(name, ())
        ):
            return True
        return any(
            start <= pos < end and (import_site is None or decl_start != import_site)
            for start, end, decl_start in self._js_module_block_binding_index(root).get(
                name, ()
            )
        )

    def _reset_binding_cache(self, root: ASTNode) -> None:
        if self._binding_root is None or self._binding_root.id != root.id:
            self._binding_root = root
            self._binding_module_strict = self._js_module_is_strict(root)
            self._binding_indexes = {}
            self._module_block_binding_index = None

    def _js_module_block_binding_index(self, root: ASTNode) -> _JsBindingIndex:
        self._reset_binding_cache(root)
        if self._module_block_binding_index is None:
            whole = (root.start_byte, root.end_byte)
            raw = self._js_build_binding_index(root, strict=True)
            self._module_block_binding_index = {
                bound: narrowed
                for bound, spans in raw.items()
                if (narrowed := [entry for entry in spans if entry[:2] != whole])
            }
        return self._module_block_binding_index

    def _js_binding_index(
        self,
        callable_node: ASTNode,
        root: ASTNode,
        language: cs.SupportedLanguage | None,
    ) -> _JsBindingIndex:
        # Scanning the callable at every construction made a function with n
        # constructions cost O(n^2); each callable is indexed once per file.
        self._reset_binding_cache(root)
        key = (callable_node.start_byte, callable_node.end_byte)
        index = self._binding_indexes.get(key)
        if index is None:
            strict = (
                language in _JS_STRICT_LANGUAGES
                or self._binding_module_strict
                or self._js_callable_is_strict(callable_node)
            )
            index = self._js_build_binding_index(callable_node, strict)
            self._binding_indexes[key] = index
        return index

    def _js_build_binding_index(
        self, callable_node: ASTNode, strict: bool
    ) -> _JsBindingIndex:
        index: _JsBindingIndex = {}
        whole = (callable_node.start_byte, callable_node.end_byte, None)
        for name in self._js_parameter_names(callable_node):
            index.setdefault(name, []).append(whole)
        stack: list[ASTNode] = [
            c for c in callable_node.named_children if c.named_child_count > 0
        ]
        while stack:
            node = stack.pop()
            names, span = self._js_node_bindings(node, callable_node, strict)
            if span is not None:
                entry = (span[0], span[1], self._js_require_decl_start(node))
                for name in names:
                    index.setdefault(name, []).append(entry)
            # Nested callables and classes own what they declare inside.
            if (
                node.type not in _JS_NESTED_CALLABLE_TYPES
                and node.type not in _JS_CLASS_NODE_TYPES
            ):
                stack.extend(c for c in node.named_children if c.named_child_count > 0)
        return index

    def _js_node_bindings(
        self, node: ASTNode, callable_node: ASTNode, strict: bool
    ) -> tuple[list[str], tuple[int, int] | None]:
        # The names one node declares and the byte span they are visible in;
        # the node types tested below are disjoint.
        node_type = node.type
        if node_type in _JS_HOISTED_DECLARATIONS and (
            declared := self._js_declared_name(node)
        ):
            return [declared], self._js_function_declaration_span(
                node, callable_node, strict
            )
        if node_type in _JS_BLOCK_SCOPED_DECLARATIONS and (
            declared := self._js_declared_name(node)
        ):
            return [declared], self._js_scope_span(node, callable_node)
        if node_type == cs.TS_VARIABLE_DECLARATOR and (
            (target := node.child_by_field_name(cs.FIELD_NAME)) is not None
        ):
            return sorted(ut.js_ts_pattern_names(target)), self._js_declarator_span(
                node, callable_node
            )
        if node_type == cs.TS_JS_FOR_IN_STATEMENT and (
            (left := node.child_by_field_name(cs.FIELD_LEFT)) is not None
        ):
            return sorted(ut.js_ts_pattern_names(left)), self._js_loop_span(
                node, callable_node
            )
        if node_type == cs.TS_JS_CATCH_CLAUSE and (
            (param := node.child_by_field_name(cs.FIELD_PARAMETER)) is not None
        ):
            return sorted(ut.js_ts_pattern_names(param)), (
                node.start_byte,
                node.end_byte,
            )
        return [], None

    def _js_function_declaration_span(
        self, node: ASTNode, callable_node: ASTNode, strict: bool
    ) -> tuple[int, int]:
        # At the body's top level the declaration is hoisted to the whole
        # callable. Inside a block, strict code (modules, TypeScript, class
        # bodies, "use strict") scopes it to that block like `let`; a sloppy
        # script hoists it to the callable too (Annex B), where after the
        # block the name reads the function or undefined, never the class.
        body = node.parent
        top_level = (
            body is not None
            and body.parent is not None
            and body.parent.id == callable_node.id
        )
        if top_level or not strict:
            return (callable_node.start_byte, callable_node.end_byte)
        return self._js_scope_span(node, callable_node)

    def function_binding_span(
        self,
        function: ASTNode,
        scope: ASTNode,
        root: ASTNode,
        language: cs.SupportedLanguage | None,
    ) -> tuple[int, int]:
        """Where `function`, whose name `scope` holds, answers to that name.

        All of `scope`, but for a declaration inside a block of strict code,
        which only that block sees.
        """
        whole = (scope.start_byte, scope.end_byte)
        holder = function.parent
        if holder is not None and holder.type == cs.TS_EXPORT_STATEMENT:
            holder = holder.parent
        if scope.type in (cs.TS_INTERNAL_MODULE, cs.TS_MODULE):
            scope = scope.child_by_field_name(cs.FIELD_BODY) or scope
        if (
            function.type not in _JS_HOISTED_DECLARATIONS
            or holder is None
            or scope.id == holder.id
            or not whole[0] <= function.start_byte < whole[1]
        ):
            return whole
        self._reset_binding_cache(root)
        if not (
            language in _JS_STRICT_LANGUAGES
            or self._binding_module_strict
            or self._js_callable_is_strict(holder)
        ):
            return whole
        return self._js_scope_span(function, scope)

    def _js_module_is_strict(self, root: ASTNode) -> bool:
        return any(
            child.type in _JS_MODULE_STATEMENTS for child in root.named_children
        ) or self._js_has_use_strict(root)

    def _js_callable_is_strict(self, callable_node: ASTNode) -> bool:
        # Class bodies are always strict; a "use strict" prologue makes its
        # function and everything nested in it strict.
        current: ASTNode | None = callable_node
        while current is not None:
            if current.type == cs.TS_CLASS_BODY:
                return True
            if current.type in _JS_NESTED_CALLABLE_TYPES and (
                (body := current.child_by_field_name(cs.FIELD_BODY)) is not None
                and self._js_has_use_strict(body)
            ):
                return True
            current = current.parent
        return False

    @staticmethod
    def _js_has_use_strict(scope: ASTNode) -> bool:
        # The directive prologue: the string-literal statements that open
        # a script or function body.
        for statement in scope.named_children:
            if statement.type == cs.TS_COMMENT:
                continue
            literal = (
                statement.named_children[0]
                if statement.type == cs.TS_EXPRESSION_STATEMENT
                and statement.named_child_count == 1
                else None
            )
            if literal is None or literal.type != cs.TS_STRING:
                return False
            text = safe_decode_text(literal)
            if text is not None and text[1:-1] == "use strict":
                return True
        return False

    def _js_parameter_names(self, callable_node: ASTNode) -> list[str]:
        # A TS parameter wraps its pattern (`Box: T = d`); only the pattern
        # binds, the default value is a read of the enclosing scope.
        names: list[str] = []
        for field in (cs.FIELD_PARAMETERS, cs.FIELD_PARAMETER):
            if (params := callable_node.child_by_field_name(field)) is not None:
                names.extend(sorted(ut.js_ts_pattern_names(params)))
        return names

    def _js_declarator_span(
        self, node: ASTNode, callable_node: ASTNode
    ) -> tuple[int, int]:
        if node.parent is not None and node.parent.type == cs.TS_LEXICAL_DECLARATION:
            return self._js_scope_span(node, callable_node)
        return (callable_node.start_byte, callable_node.end_byte)

    def _js_loop_span(
        self, node: ASTNode, callable_node: ASTNode
    ) -> tuple[int, int] | None:
        # Same rule as the ctor index: no kind assigns an existing binding,
        # `var` hoists to the callable, `let`/`const` cover the loop.
        kind = node.child_by_field_name(cs.FIELD_KIND)
        if kind is None:
            return None
        if kind.type == cs.TS_JS_VAR_KIND:
            return (callable_node.start_byte, callable_node.end_byte)
        return (node.start_byte, node.end_byte)

    @staticmethod
    def _js_declared_name(node: ASTNode) -> str | None:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        return safe_decode_text(name_node) if name_node is not None else None

    @staticmethod
    def _js_scope_span(node: ASTNode, method_node: ASTNode) -> tuple[int, int]:
        # The scope a `let`/`const` governs: the nearest enclosing block-like
        # ancestor (a for-header declaration governs the for statement, a
        # case-level one the switch body), or the whole method.
        current = node.parent
        while current is not None and current.id != method_node.id:
            if current.type in _JS_SCOPE_CONTAINER_TYPES:
                return (current.start_byte, current.end_byte)
            current = current.parent
        return (method_node.start_byte, method_node.end_byte)

    @staticmethod
    def _js_innermost_scope(
        entries: list[tuple[int, int, ASTNode | None]], pos: int
    ) -> tuple[int, int] | None:
        enclosing = [(s, e) for s, e, _v in entries if s <= pos < e]
        if not enclosing:
            return None
        # Nested spans: the innermost starts latest; ties are the same span.
        return max(enclosing, key=lambda span: (span[0], -span[1]))

    def _js_constructed_for(
        self, name: str, pos: int, index: _CtorBindingIndex
    ) -> ASTNode | None:
        # The variable `return x` reads is the innermost declaration of x
        # whose scope encloses the return (no declaration: the name is a
        # parameter, function-scoped). The constructions reaching it are its
        # own initialiser plus every assignment site resolving to the SAME
        # declaration; they must all agree on one class.
        decls, assigns = index
        entries = decls.get(name, [])
        scope = self._js_innermost_scope(entries, pos)
        constructions: list[ASTNode] = []
        if scope is not None:
            constructions.extend(
                value
                for s, e, value in entries
                if (s, e) == scope and value is not None
            )
        for site, value in assigns.get(name, []):
            if self._js_innermost_scope(entries, site) == scope:
                constructions.append(value)
        # A construction whose class name cannot be extracted (`new
        # registry.Cached(v)`) is an UNKNOWN class: it vetoes exactly like a
        # different named class, never silently loses to one.
        ctor_names = {ut.extract_constructor_name(value) for value in constructions}
        if len(ctor_names) != 1:
            return None
        chosen = ctor_names.pop()
        if chosen is None:
            return None
        return next(
            value
            for value in constructions
            if ut.extract_constructor_name(value) == chosen
        )
