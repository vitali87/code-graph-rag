from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from loguru import logger
from tree_sitter import Node

from .. import constants as cs
from .. import logs as ls
from ..language_spec import (
    LANGUAGE_FQN_SPECS,
    LanguageSpec,
    get_language_for_extension,
)
from ..types_defs import (
    ASTNode,
    CppClassLookup,
    CppDefinitionSpan,
    CSharpCallShape,
    DeferredCppInherit,
    DeferredLeanInstance,
    DeferredParentLink,
    FunctionLocation,
    FunctionLocations,
    FunctionRegistryTrieProtocol,
    FunctionSpanKey,
    NodeType,
    OverloadSignature,
    PendingTypeFact,
    PropertyDict,
    SimpleNameLookup,
)
from ..utils import qn_markers
from ..utils.fqn_resolver import scoped_name_parts
from ..utils.path_utils import cached_relative_path, cached_resolve_posix
from . import export_detection
from .anchor_hash import anchor_hash_props
from .ast_fingerprint import fingerprint_props
from .cpp import out_of_line
from .cpp import utils as cpp_utils
from .cpp.function_values import c_definition_has_internal_linkage
from .cpp.overloads import cpp_overload_signature
from .cpp.visibility import include_closure, visible_candidates
from .dart import (
    dart_definition_end_point,
    dart_is_top_level_main,
    dart_return_type_name,
)
from .endpoints import emit_endpoints, queue_endpoints
from .go import interfaces as go_interfaces
from .go import utils as go_utils
from .go.builds import GoBuilds
from .js_ts import prototypes
from .js_ts import utils as js_ts_utils
from .lean import utils as lean_utils
from .lean.names import lean_candidates
from .lua import utils as lua_utils
from .parameter_nodes import (
    PendingParameterType,
    csharp_call_shape,
    emit_declared_parameters,
)
from .php import utils as php_utils
from .php.namespaces import enclosing_namespace as php_namespace
from .positional_params import declared_positional_params
from .rs import utils as rs_utils
from .type_facts import extract_type_facts, queue_type_facts, type_facts_props
from .utils import (
    callable_parameter_indices,
    dart_chain_return_props,
    decorated_start_props,
    extract_modifiers_and_decorators,
    function_span_key,
    get_function_captures,
    has_internal_linkage,
    ingest_method,
    is_method_node,
    mark_js_ts_module_private,
    mark_rust_visibility,
    module_qn_for_entity,
    python_positional_parameter_names,
    record_cpp_definition_span,
    safe_decode_text,
    warn_if_name_truncated,
)

if TYPE_CHECKING:
    from ..services import IngestorProtocol
    from ..types_defs import LanguageQueries
    from .handlers import LanguageHandler
    from .import_processor import ImportProcessor


def _name_start_point(func_node: Node) -> tuple[int, int]:
    """(line, column) of the definition's NAME token, falling back to the
    node start.

    Go's semantic call join keys targets at the name identifier while the
    span key sits at the `func` keyword; the name can even sit on a LATER
    line (a multiline receiver), so both coordinates persist and the
    incremental rehydration rebuilds the alias exactly (issue #1240).
    Lua `function T:m()` and `function T.f()` put the compound index
    expression in `name`; unwrap its method/field token (issue #3065).
    """
    name_node = func_node.child_by_field_name(cs.FIELD_NAME)
    if name_node is not None:
        if name_node.type == cs.TS_LUA_METHOD_INDEX_EXPRESSION:
            name_node = (
                name_node.child_by_field_name(cs.TS_LUA_FIELD_METHOD) or name_node
            )
        elif name_node.type == cs.TS_DOT_INDEX_EXPRESSION:
            name_node = name_node.child_by_field_name(cs.FIELD_FIELD) or name_node
    anchor = name_node if name_node is not None else func_node
    return anchor.start_point[0] + 1, anchor.start_point[1]


def _nearest_preceding_csharp_type(
    func_node: Node, class_node_types: frozenset[str]
) -> Node | None:
    # Find the class a `#if`-detached member belongs to: scan preceding siblings
    # at each ancestor level up to the root (a `#if`-guarded member wraps in a
    # preproc_if, so its OWN siblings never include the truncated class) and
    # return the nearest class-like node, whose body ended early and spilled this
    # member after it.
    node: Node | None = func_node
    while node is not None:
        sib = node.prev_sibling
        while sib is not None:
            if sib.type in class_node_types:
                return sib
            sib = sib.prev_sibling
        node = node.parent
    return None


def _java_anon_base_for_function(
    func_node: Node, class_node_types: frozenset[str]
) -> str | None:
    # A Java method declared inside a method-body anonymous class
    # (`createBoundField(){ return new BoundField(){ @Override write(){} } }`) is
    # captured here as a FUNCTION (the class-method pass skips method-nested defs),
    # so it needs its base-type override link too. Walk to the nearest enclosing
    # type: an anon `class_body` (parent object_creation) before any NAMED class
    # overrides that base; return the base type name (generics stripped).
    current = func_node.parent
    while current is not None:
        if current.type in class_node_types:
            return None
        if current.type == cs.TS_CLASS_BODY:
            parent = current.parent
            if parent is not None and parent.type == cs.TS_OBJECT_CREATION_EXPRESSION:
                type_node = parent.child_by_field_name(cs.FIELD_TYPE)
                if type_node is not None and type_node.text is not None:
                    return type_node.text.decode(cs.ENCODING_UTF8).split(
                        cs.CHAR_ANGLE_OPEN, 1
                    )[0]
            return None
        current = current.parent
    return None


class FunctionResolution(NamedTuple):
    qualified_name: str
    name: str
    is_exported: bool
    # True when the name was GENERATED (anonymous_row_col): a JS/TS named pass
    # (object literal, export, assignment, prototype) may own this same source
    # function, so registration defers until those ran.
    is_anonymous: bool = False
    # A C++20 module `export`, the only thing a Module -[EXPORTS]-> edge
    # means; `is_exported` also counts ordinary public API (issue #2707).
    module_exported: bool = False


class _DeferredCppArtifact(NamedTuple):
    """Artifact-shaped C++ node held until every class is registered.

    A type-less plain-identifier definition is either a macro invocation
    (`FMT_CATCH(...) {}`) or a recovery-mangled real definition (`file(int fd)
    {}` whose class ancestor the parse recovery destroyed). A registered class
    bearing the name reattaches the node as that class's ctor METHOD; failing
    that, a named parameter keeps it as a module Function; failing both it is
    dropped as a macro. The class pass for the SAME file runs after the
    function pass, so every branch of the decision must wait for
    resolve_deferred_cpp_artifacts.
    """

    func_node: Node
    module_qn: str
    lang_config: LanguageSpec
    lang_queries: LanguageQueries


class _DeferredCppPrototype(NamedTuple):
    """Free-function prototype held until every definition is registered.

    A header prototype (`int FreeHelper(int);`) minted its own Function node
    beside the definition's (`utils.h.FreeHelper` vs `utils.FreeHelper`);
    calls bind to the definition, so the prototype node had zero incoming
    edges and reported dead forever (issue #893). When a bodied definition
    of the same namespace-qualified function registers anywhere, the
    prototype is dropped, mirroring the forward-declared-class machinery;
    a prototype-only function keeps its node.
    """

    func_node: Node
    module_qn: str
    lang_config: LanguageSpec
    lang_queries: LanguageQueries


class _DeferredRegistration(NamedTuple):
    """A function held back from the generic pass until later passes claim.

    Two shapes need this. An unnamed JS/TS function expression may be one a
    named pass registers under its real name, and registering
    `anonymous_row_col` eagerly minted a second node for every one of them
    (521 locations on thrift's JS corpora). A Rust definition written inside a
    function body owns no name any caller can reach, so it must not take one
    from the method or module item that does (issue #1037). Registration
    happens at the per-file flush.
    """

    func_node: Node
    resolution: FunctionResolution
    module_qn: str
    language: cs.SupportedLanguage
    lang_config: LanguageSpec
    lang_queries: LanguageQueries


class _DeferredMethod(NamedTuple):
    """Out-of-class C++ method whose class hasn't been parsed yet.

    class_lookup carries the class as written and the namespaces it is looked
    up from, so the class resolves scope-first: two same-leaf classes
    (ast::Type and ast::analysis::Type) are otherwise indistinguishable by
    leaf lookup.
    """

    method_name: str
    class_lookup: CppClassLookup | None
    fallback_class_qn: str
    method_props: PropertyDict
    return_type: str | None
    module_qn: str
    start_line: int
    start_col: int
    end_line: int
    end_col: int
    lang_queries: LanguageQueries | None = None
    # Read while the tree is alive: the definition is matched to the overload
    # its class declares only once that class is known (issue #2455).
    signature: OverloadSignature | None = None


class _DeferredGoMethod(NamedTuple):
    """Go receiver method, linked to its receiver type once all types are known."""

    method_node: Node
    module_qn: str
    receiver_type: str
    file_path: Path | None
    lang_queries: LanguageQueries | None = None


class _DeferredCppContainment(NamedTuple):
    """A child of an out-of-class method whose final binding is still pending."""

    child_qn: str
    module_qn: str
    parent_span: FunctionSpanKey
    is_lambda: bool


# Where a C++ declaration stops being a statement in a function body: the
# scopes that make it a namespace- or file-scope declaration instead.
_CPP_DECLARATION_SCOPES = frozenset(
    {
        cs.TS_CPP_TRANSLATION_UNIT,
        cs.TS_NAMESPACE_DEFINITION,
        cs.TS_CPP_LINKAGE_SPECIFICATION,
    }
)
_CPP_BODY_OWNERS = frozenset(
    {cs.TS_CPP_FUNCTION_DEFINITION, cs.TS_CPP_LAMBDA_EXPRESSION}
)


def _is_cpp_block_declaration(node: Node) -> bool:
    """A C++ `declaration` that is a statement in a function or lambda body.

    The C++ spec lists `declaration` as a module boundary (a namespace-scope
    one is), so the parent walk stopped at `auto sq = [...]` inside a
    function and gave the lambda the module as its parent (issue #2732).
    """
    if node.type != cs.TS_CPP_DECLARATION:
        return False
    current = node.parent
    while current is not None:
        if current.type in _CPP_BODY_OWNERS:
            return True
        if current.type in _CPP_DECLARATION_SCOPES:
            return False
        current = current.parent
    return False


# Go node labels a receiver type can resolve to (struct -> Class, defined
# type/alias -> Type, interface -> Interface); picks the declaring type out of
# same-named candidates when binding a cross-file method.
_GO_TYPE_NODE_TYPES = frozenset({NodeType.CLASS, NodeType.TYPE, NodeType.INTERFACE})
# What a C++ qualifier can name as a class: a class/struct, or a type node.
_CPP_CLASS_NODE_TYPES = frozenset({NodeType.CLASS, NodeType.TYPE})
# Registered definitions a C++ class can be declared inside. One of these
# among a class qn's prefixes makes it a nested or local class, which an
# out-of-line `X::` names only by writing the enclosing class (issue #3137).
_CPP_ENCLOSING_DEFINITION_TYPES = frozenset(
    {
        NodeType.CLASS,
        NodeType.TYPE,
        NodeType.INTERFACE,
        NodeType.UNION,
        NodeType.ENUM,
        NodeType.FUNCTION,
        NodeType.METHOD,
    }
)


class FunctionIngestMixin:
    # No __slots__: this mixin lazily creates _deferred_* registries on the
    # host instance, which requires the host to provide a __dict__.
    ingestor: IngestorProtocol
    repo_path: Path
    project_name: str
    function_registry: FunctionRegistryTrieProtocol
    import_processor: ImportProcessor
    simple_name_lookup: SimpleNameLookup
    module_qn_to_file_path: dict[str, Path]
    go_package_names: dict[str, str]
    go_builds: GoBuilds
    java_anon_overrides: list[tuple[str, str, str, str]]
    pending_endpoints: list[tuple[cs.NodeLabel, str, list[str], str | None]]
    pending_type_facts: list[PendingTypeFact]
    pending_parameter_types: list[PendingParameterType]
    _handler: LanguageHandler
    _deferred_cpp_methods: list[_DeferredMethod]
    _deferred_go_methods: list[_DeferredGoMethod]
    _deferred_cpp_containment: list[_DeferredCppContainment]
    _deferred_parent_links: list[DeferredParentLink]
    method_return_types: dict[str, str]
    go_function_return_types: dict[str, str]
    go_methods: dict[str, go_interfaces.GoMethodSpec]
    cpp_out_of_class_methods: dict[tuple[str, int], tuple[str, str]]
    function_locations: FunctionLocations
    cpp_definition_spans: dict[str, list[CppDefinitionSpan]]
    macro_qns: set[str]
    rust_function_modules: dict[str, str]
    _deferred_js_anonymous: list[_DeferredRegistration]
    _deferred_rust_body_local: list[_DeferredRegistration]
    _deferred_cpp_artifacts: list[_DeferredCppArtifact]
    _deferred_cpp_prototypes: list[_DeferredCppPrototype]
    class_inheritance: dict[str, list[str]]
    _deferred_cpp_inherits: list[DeferredCppInherit]
    _deferred_lean_instances: list[DeferredLeanInstance]
    rehydrated_definition_paths: dict[str, str]
    class_owner_module: dict[str, str]
    csharp_methods: set[str]
    csharp_override_methods: set[str]
    csharp_extension_methods: dict[str, list[tuple[str, str, str, int]]]
    csharp_local_functions: dict[str, tuple[FunctionSpanKey, int, tuple[int, int]]]
    csharp_generic_methods: set[str]
    csharp_call_shapes: dict[str, CSharpCallShape]
    csharp_method_return_types: dict[str, tuple[str, int]]
    folded_overloads: dict[str, frozenset[int]]

    @abstractmethod
    def _get_docstring(
        self, node: ASTNode, language: cs.SupportedLanguage
    ) -> str | None: ...

    def _ingest_all_functions(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        combined_captures: dict[str, list] | None = None,
    ) -> None:
        if combined_captures is not None:
            lang_queries = queries[language]
            lang_config: LanguageSpec = lang_queries[cs.QUERY_CONFIG]
            captures = combined_captures
        else:
            result = get_function_captures(root_node, language, queries)
            if not result:
                return
            lang_config, captures = result
            lang_queries = queries[language]
        file_path = self.module_qn_to_file_path.get(module_qn)
        has_classes = bool(captures.get(cs.CAPTURE_CLASS))

        for func_node in captures.get(cs.CAPTURE_FUNCTION, []):
            if has_classes and self._is_method(func_node, lang_config):
                continue
            if self._skip_language_function(
                func_node, module_qn, language, lang_config, lang_queries, file_path
            ):
                continue

            resolution = self._resolve_function_identity(
                func_node, module_qn, language, lang_config, file_path
            )
            if not resolution or self._defer_function_registration(
                func_node, resolution, module_qn, language, lang_config, lang_queries
            ):
                continue

            self._register_function(
                func_node, resolution, module_qn, language, lang_config, lang_queries
            )
            self._record_free_function_return_type(
                func_node, language, resolution.qualified_name
            )
            self._record_language_function_metadata(
                func_node, module_qn, language, resolution.qualified_name
            )

    def _record_language_function_metadata(
        self,
        func_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        qualified_name: str,
    ) -> None:
        if language == cs.SupportedLanguage.LUA and (
            returned := lua_utils.factory_table(func_node)
        ):
            owner = self._lua_factory_owner(module_qn, returned.table)
            if returned.constructor_sep is None:
                self.method_return_types[qualified_name] = owner
            else:
                self.import_processor.lua_factory_delegates[qualified_name] = (
                    owner,
                    returned.constructor_sep,
                )
        if language == cs.SupportedLanguage.LEAN:
            self.import_processor.lean_declaration_modules[qualified_name] = module_qn
            self._defer_lean_instance(func_node, module_qn)

    def _lua_factory_owner(self, module_qn: str, table: str) -> str:
        # Resolve imported factory targets (`local Box = require("box")`)
        # through the factory module's imports rather than prefixing the
        # factory's own module (Greptile P1, #4080). If the required module
        # has not been parsed yet, storing its module qn lets Pass 3 expand
        # its returned table once all files are parsed.
        imported = self.import_processor.import_mapping.get(module_qn, {}).get(table)
        if not imported:
            return f"{module_qn}{cs.SEPARATOR_DOT}{table}"
        returned = self.import_processor.lua_returned_tables.get(imported)
        return f"{imported}{cs.SEPARATOR_DOT}{returned}" if returned else imported

    def _defer_lean_instance(self, func_node: Node, module_qn: str) -> None:
        # `instance : C T`: which declarations `C` and `T` are is settled
        # once every file's types are registered (_resolve_lean_instances).
        parts = lean_utils.lean_instance_parts(func_node)
        if parts is None:
            return
        scope = lean_utils.lean_scope_at(func_node)
        class_name, type_name = parts
        self._deferred_lean_instances.append(
            DeferredLeanInstance(
                module_qn,
                tuple(lean_candidates(class_name, scope)),
                tuple(lean_candidates(type_name, scope)),
            )
        )

    def _skip_language_function(
        self,
        func_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
        lang_queries: LanguageQueries,
        file_path: Path | None,
    ) -> bool:
        match language:
            case cs.SupportedLanguage.CSHARP:
                return self._skip_csharp_function(
                    func_node, module_qn, lang_config, lang_queries, file_path
                )
            case cs.SupportedLanguage.CPP:
                return self._skip_cpp_function(
                    func_node, module_qn, lang_config, lang_queries
                )
            case cs.SupportedLanguage.GO:
                return self._defer_go_receiver_method(func_node, module_qn)
            case cs.SupportedLanguage.LEAN:
                # A declaration the source gives no name (`theorem : P`, an
                # `instance` with no type to be named after) is not given
                # an invented one.
                return lean_utils.lean_declaration_name(func_node) is None
            case (
                cs.SupportedLanguage.PYTHON
                | cs.SupportedLanguage.TS
                | cs.SupportedLanguage.TSX
            ):
                return func_node.start_byte in self.folded_overloads.get(
                    module_qn, frozenset()
                )
            case _:
                return False

    def _skip_csharp_function(
        self,
        func_node: Node,
        module_qn: str,
        lang_config: LanguageSpec,
        lang_queries: LanguageQueries,
        file_path: Path | None,
    ) -> bool:
        # A C# local function whose name is a reserved keyword is a
        # parse-recovery artifact: a `#if` splitting an if/else chain
        # mid-method makes tree-sitter parse the trailing `else if` as a
        # local_function_statement named `if`. Drop it rather than emit a
        # bogus (or anonymised) Function node.
        if func_node.type == cs.TS_CSHARP_LOCAL_FUNCTION_STATEMENT:
            name_node = func_node.child_by_field_name(cs.FIELD_NAME)
            if (
                name_node
                and name_node.text
                and safe_decode_text(name_node) in cs.CSHARP_RESERVED_KEYWORDS
            ):
                return True

        # A C# member declaration (method/property/operator/ctor) that a
        # `#if`-truncated class node detached into the namespace's
        # declaration_list reaches here with no class ancestor. It is a real
        # class member by grammar invariant, so recover its class and emit a
        # Method rather than mislabelling it a module Function.
        return self._recover_csharp_orphan_method(
            func_node, module_qn, lang_config, lang_queries, file_path
        )

    def _skip_cpp_function(
        self,
        func_node: Node,
        module_qn: str,
        lang_config: LanguageSpec,
        lang_queries: LanguageQueries,
    ) -> bool:
        if self._handle_cpp_out_of_class_method(func_node, module_qn, lang_queries):
            return True
        # The query captures a templated function twice: the
        # template_declaration wrapper AND its inner definition.
        # The wrapper is the canonical node (mirroring the class
        # rule); registering the inner too mints a `qn@line`
        # duplicate that call attribution can bind to (issue #652).
        if (
            func_node.type == cs.CppNodeType.FUNCTION_DEFINITION
            and func_node.parent is not None
            and func_node.parent.type == cs.CppNodeType.TEMPLATE_DECLARATION
        ):
            return True
        # A macro invocation parsed as a type-less definition
        # (`FMT_CATCH(...) {}`) must not mint a phantom Function, and a
        # recovery-orphaned ctor of the same shape must register as a
        # METHOD of its class, not a module Function that steals the
        # class's qn. Same-file classes register after this pass, so EVERY
        # artifact-shaped node (named-param or not) is deferred; the flush
        # applies the class-registry tiebreak and named-param evidence.
        if cpp_utils.is_recovery_artifact_shape(func_node):
            self._deferred_cpp_artifacts.append(
                _DeferredCppArtifact(func_node, module_qn, lang_config, lang_queries)
            )
            return True
        # A most-vexing-parse misparse (`FlutterWindow window(project);`
        # inside a function body, issue #871) is a stack-object
        # construction, not a function declaration: minting it would
        # create a phantom Function the call pass can bind to (and
        # deferring it as a prototype would resurrect it at flush).
        # The construction edges are emitted by the per-caller
        # declaration pass instead.
        if cpp_utils.is_cpp_vexing_parse_construction(func_node):
            return True
        # A free-function PROTOTYPE (a declaration with a
        # function_declarator) may duplicate a bodied definition in
        # another file; hold it back so resolve_deferred_cpp_prototypes
        # can drop it when the definition registers (issue #893). A
        # prototype with INTERNAL linkage (`static`, or inside an
        # anonymous namespace) is TU-local, so no cross-module
        # definition can be its definition: it registers inline as
        # before.
        if (
            func_node.type == cs.CppNodeType.DECLARATION
            and any(
                child.type == cs.CppNodeType.FUNCTION_DECLARATOR
                for child in func_node.children
            )
            and not cpp_utils.cpp_declaration_has_internal_linkage(func_node)
        ):
            self._deferred_cpp_prototypes.append(
                _DeferredCppPrototype(func_node, module_qn, lang_config, lang_queries)
            )
            return True
        return False

    def _defer_function_registration(
        self,
        func_node: Node,
        resolution: FunctionResolution,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
        lang_queries: LanguageQueries,
    ) -> bool:
        # A nameless JS/TS function expression may be one a NAMED pass
        # (object literal, export, assignment, prototype) registers under its
        # real name; those passes run after this one, so hold the anonymous
        # registration back and flush only unclaimed spans (each eager
        # registration was a duplicate node).
        if language in cs.JS_TS_LANGUAGES and resolution.is_anonymous:
            self._deferred_js_anonymous.append(
                _DeferredRegistration(
                    func_node,
                    resolution,
                    module_qn,
                    language,
                    lang_config,
                    lang_queries,
                )
            )
            return True

        # A Rust item written inside a function body, a closure or a
        # const/static initializer is reachable by path from nowhere, yet it
        # registers in the qn space of the module or impl target that
        # encloses it. Registering it here would let it take the natural qn
        # of the method or module item of that name, which does own it and
        # whose callers then resolve to this one; hold it back until those
        # have claimed their names (issue #1037).
        if language == cs.SupportedLanguage.RUST and rs_utils.is_body_local(func_node):
            self._deferred_rust_body_local.append(
                _DeferredRegistration(
                    func_node,
                    resolution,
                    module_qn,
                    language,
                    lang_config,
                    lang_queries,
                )
            )
            return True
        return False

    def _record_free_function_return_type(
        self, func_node: Node, language: cs.SupportedLanguage, qualified_name: str
    ) -> None:
        # Record a free C++ function's return type so a chained call off a
        # factory (`make().run()`) can type the receiver and resolve the next
        # hop. Runs here, not in the CPP resolver, because the unified-FQN path
        # wins for C++ and would otherwise bypass the recording.
        if language == cs.SupportedLanguage.CPP and (
            return_type := cpp_utils.extract_return_type_name(func_node)
        ):
            self.method_return_types[qualified_name] = return_type

        # Same for a free Rust fn (impl methods are recorded in class
        # ingest): a call-bound local (`let s = make()`) types from
        # this map. No impl target here, so a `Self` return stays None.
        if language == cs.SupportedLanguage.RUST and (
            return_type := rs_utils.extract_return_type_name(func_node, None)
        ):
            self.method_return_types[qualified_name] = return_type

        # Same for a Dart free function: a call-bound local
        # (`var g = makeIt()` via the enrichment pass) types from
        # this map.
        if language == cs.SupportedLanguage.DART and (
            return_type := dart_return_type_name(func_node)
        ):
            self.method_return_types[qualified_name] = return_type

        # Go free functions record their FIRST return type in a
        # dedicated map so `cm, err := getManager()` types cm under the
        # (T, error) idiom (viper's false Get->Get self edge). Not
        # method_return_types: chaining must keep skipping uncallable
        # multi-return callees.
        if language == cs.SupportedLanguage.GO and (
            return_type := go_utils.extract_first_return_type_name(func_node)
        ):
            self.go_function_return_types[qualified_name] = return_type

        # Its SINGLE result does go there, as a Go method's does, so that
        # `NewBox().Bump()` types its receiver the way `c.Root().Run()`
        # does (issue #2467). Same extractor as the methods: a multi-value
        # or container result records nothing, so the skip above holds.
        if language == cs.SupportedLanguage.GO and (
            return_type := go_utils.extract_return_type_name(func_node)
        ):
            self.method_return_types[qualified_name] = return_type

    def _function_span_claimed(self, module_qn: str, func_node: Node) -> bool:
        # A span is claimed when a pass recorded THIS function node's location;
        # the column in the key keeps a same-line neighbour's claim from masking
        # this node's own.
        return function_span_key(module_qn, func_node) in self.function_locations

    def _span_claimed_for_qn(
        self, module_qn: str, func_node: Node, candidate_qn: str
    ) -> bool:
        # A named pass re-deriving the SAME qn another pass already registered for
        # this span is a pure duplicate (it would collide into a spurious `qn@line`
        # twin). A DIFFERENT qn is the deliberate twin model:
        # `X.prototype.m = function m()` keeps both the fn-expr's own-name node and
        # the member-name node (duplicate-QN design: keep both, CALLS-to-both), so
        # it must still register.
        loc = self.function_locations.get(function_span_key(module_qn, func_node))
        if loc is None:
            return False
        claimed_base = qn_markers.natural_qn(loc.qualified_name)
        return claimed_base == candidate_qn

    def _claim_function_span(
        self, module_qn: str, func_node: Node, label: str, qualified_name: str
    ) -> None:
        # First claim wins; a later pass deriving a different qn for the same
        # source function skips registration rather than mint a twin. One
        # that did register (`X.prototype.m = function m()`) is that span's
        # twin: a call bound to either name also reaches the other.
        key = function_span_key(module_qn, func_node)
        if (loc := self.function_locations.get(key)) is None:
            self.function_locations[key] = FunctionLocation(
                label=label,
                qualified_name=qualified_name,
                container_qn=None,
            )
        elif loc.qualified_name != qualified_name:
            self.function_registry.mark_same_definition(
                loc.qualified_name, qualified_name
            )

    def _flush_deferred_rust_body_local(self) -> None:
        """Register the file's held-back Rust body-local items (issue #1037)."""
        deferred = self._deferred_rust_body_local
        self._deferred_rust_body_local = []
        for entry in deferred:
            self._register_function(
                entry.func_node,
                entry.resolution,
                entry.module_qn,
                entry.language,
                entry.lang_config,
                entry.lang_queries,
            )
            # A call-bound local (`let s = make()`) types from this map, so the
            # return type has to be recorded here too. Under the qn the
            # registry HANDED OUT, which for a body-local item contesting a
            # module item of that name is the `@<line>` variant: recording
            # under the proposed qn would overwrite the module item's own
            # return type and mistype every caller of it.
            location = self.function_locations.get(
                function_span_key(entry.module_qn, entry.func_node)
            )
            if location is not None and (
                return_type := rs_utils.extract_return_type_name(entry.func_node, None)
            ):
                self.method_return_types[location.qualified_name] = return_type

    def _flush_deferred_js_anonymous(self) -> None:
        deferred = self._deferred_js_anonymous
        self._deferred_js_anonymous = []
        for entry in deferred:
            if self._function_span_claimed(entry.module_qn, entry.func_node):
                continue
            self._register_function(
                entry.func_node,
                entry.resolution,
                entry.module_qn,
                entry.language,
                entry.lang_config,
                entry.lang_queries,
            )

    def _resolve_function_identity(
        self,
        func_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
        file_path: Path | None,
    ) -> FunctionResolution | None:
        if language in cs.JS_TS_LANGUAGES and (
            member := prototypes.literal_member(func_node)
        ):
            owner_qn = f"{module_qn}{cs.SEPARATOR_DOT}{member.owner}"
            if member.constructor is not None:
                owner_qn = (
                    self._js_constructor_qn(
                        member.constructor, module_qn, language, lang_config, file_path
                    )
                    or owner_qn
                )
            return FunctionResolution(
                f"{owner_qn}{cs.SEPARATOR_DOT}{member.key}", member.key, False
            )
        resolution = self._try_unified_fqn_resolution(
            func_node, module_qn, language, file_path
        )
        if resolution:
            return resolution

        return self._fallback_function_resolution(
            func_node, module_qn, language, lang_config
        )

    def _js_constructor_qn(
        self,
        constructor: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
        file_path: Path | None,
    ) -> str | None:
        """The qualified name of a constructor declared in a function: the one
        it is registered under, else the one it will be."""
        if location := self.function_locations.get(
            function_span_key(module_qn, constructor)
        ):
            return location.qualified_name
        resolution = self._resolve_function_identity(
            constructor, module_qn, language, lang_config, file_path
        )
        return resolution.qualified_name if resolution else None

    def _try_unified_fqn_resolution(
        self,
        func_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        file_path: Path | None,
    ) -> FunctionResolution | None:
        fqn_config = LANGUAGE_FQN_SPECS.get(language)
        if not fqn_config or not file_path:
            return None

        func_name = fqn_config.get_name(func_node)
        if not func_name:
            return None
        warn_if_name_truncated(func_node, func_name, file_path)

        parts = [
            *scoped_name_parts(func_node.parent, fqn_config, module_qn, file_path),
            func_name,
        ]

        # Prefix with the module's resolved (collision-disambiguated) qn rather
        # than recomputing from the path, so same-stem cross-language siblings stay
        # distinct.
        func_qn = module_qn + cs.SEPARATOR_DOT + cs.SEPARATOR_DOT.join(parts)
        # A plain dotted name (Lua `M.foo`) keeps only its final segment, as
        # the qn rsplit always did. A computed bracket name is different: its
        # dot belongs to the name itself, and re-splitting registered an
        # object-literal `[Symbol.iterator]` member as `iterator]`
        # (issue #998).
        simple_name = (
            func_name
            if func_name.startswith("[")
            and func_name.endswith(cs.JS_COMPUTED_NAME_SUFFIX)
            else func_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        )
        if (
            language == cs.SupportedLanguage.LUA
            and cs.LUA_METHOD_SEPARATOR in simple_name
        ):
            simple_name = simple_name.rsplit(cs.LUA_METHOD_SEPARATOR, 1)[-1]

        is_exported = export_detection.is_exported(func_node, simple_name, language)
        return FunctionResolution(
            func_qn,
            simple_name,
            is_exported,
            module_exported=language == cs.SupportedLanguage.CPP
            and cpp_utils.is_exported(func_node),
        )

    def _fallback_function_resolution(
        self,
        func_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
    ) -> FunctionResolution | None:
        if language == cs.SupportedLanguage.CPP:
            return self._resolve_cpp_function(func_node, module_qn)
        return self._resolve_generic_function(
            func_node, module_qn, language, lang_config
        )

    def _resolve_cpp_class_qn(
        self, class_name: str, module_qn: str, exclude_qn: str | None = None
    ) -> tuple[str, bool]:
        """Look up an existing Class node for *class_name* across all parsed files.

        Returns ``(class_qn, resolved)`` where *resolved* is True when the
        qualified name was obtained from the function registry (i.e. the
        class has already been parsed, typically from a header file).
        """
        class_name_normalized = class_name.replace(
            cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT
        )
        candidates = visible_candidates(
            list(self._cpp_classes_ending_with(class_name_normalized, exclude_qn)),
            module_qn,
            partial(include_closure, self.import_processor),
            self.module_qn_to_file_path,
        )
        if len(candidates) == 1:
            return candidates[0], True
        return f"{module_qn}.{class_name_normalized}", False

    def _cpp_classes_ending_with(
        self, class_name_normalized: str, exclude_qn: str | None = None
    ) -> Iterator[str]:
        leaf_name = class_name_normalized.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if leaf_name not in self.simple_name_lookup:
            return
        # Sorted: the lookup is a set, so same-leaf classes in different
        # namespaces would otherwise bind nondeterministically.
        for candidate_qn in sorted(self.simple_name_lookup[leaf_name]):
            if candidate_qn == exclude_qn:
                continue
            if self.function_registry.get(candidate_qn) in _CPP_CLASS_NODE_TYPES:
                # An out-of-class nested definition keeps `Outer::Inner` as
                # one qn segment; normalise before the suffix check or
                # `::Inner` never matches `.Inner`.
                normalized_candidate = candidate_qn.replace(
                    cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT
                )
                if normalized_candidate.endswith(
                    f".{class_name_normalized}"
                ) and self._is_cpp_defined(candidate_qn):
                    yield candidate_qn

    def _resolve_cpp_definition_class(
        self, class_lookup: CppClassLookup | None, module_qn: str
    ) -> str | None:
        """The class an out-of-line definition in *module_qn* binds to, or None.

        Run once every class is registered. A class at a path C++ looks up
        wins; after that, the leaf match below.
        """
        if class_lookup is None:
            return None
        candidates = out_of_line.scope_candidates(class_lookup)
        if class_qn := self._find_namespace_scoped_cpp_class(
            candidates, module_qn, all_headers=True
        ):
            return class_qn
        # Nothing at a looked-up path. A using-directive
        # or a namespace the parse lost can still put the class elsewhere, so
        # the leaf match stands in, on the innermost and the bare spelling as
        # before, but only for a class nested no deeper than the qualifier
        # written says: `Writer` is not `Impl::Writer` or `Outer::log::Writer`.
        # No class at all leaves the definition unattached rather than
        # misattached (#3137).
        if class_lookup.declared_in is not None:
            return None
        for candidate in dict.fromkeys((candidates[0], candidates[-1])):
            matches = visible_candidates(
                list(self._cpp_classes_ending_with(candidate)),
                module_qn,
                partial(include_closure, self.import_processor),
                self.module_qn_to_file_path,
            )
            for class_qn in matches:
                if not self._is_cpp_class_visible_from(class_qn, module_qn):
                    continue
                if not self._nests_beyond(class_qn, class_lookup.name):
                    return class_qn
        return None

    def _find_namespace_scoped_cpp_class(
        self, paths: list[str], module_qn: str, *, all_headers: bool = False
    ) -> str | None:
        """The class declared at the first of *paths* that holds one, or None.

        A header registered so far may be another application's copy. Only
        the deferred pass sees every header and its transitive includes.
        A path is dotted and counted from the class's module: `ns.log.Writer`
        is `proj.db.log_writer.h.ns.log.Writer` and never
        `proj.db.impl.h.ns.Impl.Writer`. Sorted, so the same registry answers
        the same way whatever order its classes were registered in.
        """
        leaf = paths[0].rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if leaf not in self.simple_name_lookup:
            return None
        wanted = set(paths)
        found: dict[str, list[str]] = {}
        for candidate_qn in sorted(self.simple_name_lookup[leaf]):
            if self.function_registry.get(candidate_qn) not in _CPP_CLASS_NODE_TYPES:
                continue
            path = self._cpp_class_scoped_path(candidate_qn)
            if (
                path is not None
                and path in wanted
                and (
                    all_headers
                    or self._cpp_class_module_qn(candidate_qn)
                    in include_closure(self.import_processor, module_qn)
                )
                and self._is_cpp_defined(candidate_qn)
                and self._is_cpp_class_visible_from(candidate_qn, module_qn)
            ):
                found.setdefault(path, []).append(candidate_qn)
        for path in paths:
            if path in found:
                matches = visible_candidates(
                    found[path],
                    module_qn,
                    partial(include_closure, self.import_processor),
                    self.module_qn_to_file_path,
                )
                return matches[0] if len(matches) == 1 else None
        return None

    def _cpp_class_module_qn(self, class_qn: str) -> str | None:
        # The module recorded at class ingest. A class rehydrated on an
        # incremental run has no record; its module is the longest indexed
        # prefix, which the run seeds for every unchanged file.
        return self.class_owner_module.get(class_qn) or module_qn_for_entity(
            class_qn, self.module_qn_to_file_path
        )

    def _cpp_class_scoped_path(self, class_qn: str) -> str | None:
        # The class qn after its module's, `::` read as `.`.
        module_qn = self._cpp_class_module_qn(class_qn)
        if module_qn is None or not class_qn.startswith(
            f"{module_qn}{cs.SEPARATOR_DOT}"
        ):
            return None
        return class_qn[len(module_qn) + 1 :].replace(
            cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT
        )

    def _is_cpp_class_visible_from(self, class_qn: str, module_qn: str) -> bool:
        # A class defined in another translation unit's source file (a .cc,
        # not a header) is local to that unit: no other file can define its
        # members. `struct Impl::Writer {}` in db/impl.cc is no candidate for
        # db/log_writer.cc's `Writer::AddRecord` (#3137).
        owner = self._cpp_class_module_qn(class_qn)
        if owner is None or owner == module_qn:
            return True
        if (path := self.module_qn_to_file_path.get(owner)) is not None:
            return not path.name.endswith(cs.C_CPP_SOURCE_EXTENSIONS)
        rehydrated = self.rehydrated_definition_paths.get(class_qn)
        return rehydrated is None or not rehydrated.endswith(cs.C_CPP_SOURCE_EXTENSIONS)

    def _nests_beyond(self, class_qn: str, written: str) -> bool:
        """Whether *class_qn* sits in a class or function *written* does not name.

        *written* is the dotted qualifier the definition wrote: `Iterator`
        reaches no `SkipList.Iterator`, while `SkipList.Iterator` does.
        """
        segments = class_qn.split(cs.SEPARATOR_DOT)
        wanted = written.count(cs.SEPARATOR_DOT) + 1
        named = 0
        while segments and named < wanted:
            named += segments.pop().count(cs.SEPARATOR_DOUBLE_COLON) + 1
        # `struct Outer::Inner {}` keeps its qualifier in its own segment;
        # one the definition did not write may name a class, so it counts.
        if named > wanted:
            return True
        scope = cs.SEPARATOR_DOT.join(segments)
        while scope:
            if self.function_registry.get(scope) in _CPP_ENCLOSING_DEFINITION_TYPES:
                return True
            scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
        return False

    def _is_cpp_defined(self, qn: str) -> bool:
        # A C++ out-of-class method may only bind to a class defined in a C/C++
        # source file; a same-named class in another language would collide their
        # qns. Resolve qn -> defining file by the longest module-qn prefix and
        # check its extension.
        parts = qn.split(cs.SEPARATOR_DOT)
        while parts:
            if path := self.module_qn_to_file_path.get(cs.SEPARATOR_DOT.join(parts)):
                return (
                    path.suffix in cs.CPP_EXTENSIONS or path.suffix in cs.C_EXTENSIONS
                )
            parts = parts[:-1]
        # An incremental run only populates module_qn_to_file_path for re-parsed
        # files; a definition rehydrated from the graph resolves through its node's
        # recorded file path instead.
        if rehydrated := self.rehydrated_definition_paths.get(qn):
            suffix = Path(rehydrated).suffix
            return suffix in cs.CPP_EXTENSIONS or suffix in cs.C_EXTENSIONS
        return False

    def _handle_cpp_out_of_class_method(
        self,
        func_node: Node,
        module_qn: str,
        lang_queries: LanguageQueries | None = None,
    ) -> bool:
        if not cpp_utils.is_out_of_class_method_definition(func_node):
            return False

        class_name = cpp_utils.extract_class_name_from_out_of_class_method(func_node)
        if not class_name:
            return False

        # Scope-first (see resolve_deferred_cpp_methods): the enclosing
        # namespaces distinguish same-leaf classes.
        class_lookup = out_of_line.class_lookup(
            func_node, class_name, module_qn, self.import_processor
        )
        class_qn, resolved = self._resolve_cpp_scoped_class(
            class_lookup, class_name, module_qn
        )
        file_path = self.module_qn_to_file_path.get(module_qn)
        # The out-of-class DEFINITION carries the return type; record it here (keyed
        # by the method qn) so a factory chain `parser(1).parse()` can type the
        # receiver even when the in-class declaration was not captured (a header
        # parsed separately or a forward decl). Deferred entries carry it forward to
        # resolve_deferred_cpp_methods where the final qn is known.
        return_type = cpp_utils.extract_return_type_name(func_node)

        if resolved:
            self._ingest_resolved_cpp_out_of_class(
                func_node, module_qn, class_qn, file_path, return_type, lang_queries
            )
        else:
            self._defer_cpp_out_of_class(
                func_node,
                module_qn,
                class_lookup,
                class_qn,
                file_path,
                return_type,
                lang_queries,
            )
        return True

    def _resolve_cpp_scoped_class(
        self, class_lookup: CppClassLookup | None, class_name: str, module_qn: str
    ) -> tuple[str, bool]:
        # Only a class at the innermost path C++ looks up binds here.
        # Anything else waits for resolve_deferred_cpp_methods: a closer class
        # than the one registered by now may sit in a header parsed later, so
        # binding to an outer namespace's class, or a same-leaf class, would
        # depend on file names (#3137).
        if class_lookup is not None and (
            class_qn := self._find_namespace_scoped_cpp_class(
                out_of_line.scope_candidates(class_lookup)[:1], module_qn
            )
        ):
            return class_qn, True
        normalized = class_name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        return f"{module_qn}{cs.SEPARATOR_DOT}{normalized}", False

    def _ingest_resolved_cpp_out_of_class(
        self,
        func_node: Node,
        module_qn: str,
        class_qn: str,
        file_path: Path | None,
        return_type: str | None,
        lang_queries: LanguageQueries | None,
    ) -> None:
        ingested_qn = ingest_method(
            method_node=func_node,
            container_qn=class_qn,
            container_type=cs.NodeLabel.CLASS,
            ingestor=self.ingestor,
            function_registry=self.function_registry,
            simple_name_lookup=self.simple_name_lookup,
            get_docstring_func=self._get_docstring,
            language=cs.SupportedLanguage.CPP,
            lang_queries=lang_queries,
            file_path=file_path,
            repo_path=self.repo_path,
        )
        if bound_name := cpp_utils.extract_function_name(func_node):
            # Record the binding so Pass-3 call attribution reuses this exact
            # decision rather than re-resolve and diverge. The registered qn,
            # not the plain one: an overload's body belongs to its `@line`
            # node (issue #2455).
            bound_qn = ingested_qn or f"{class_qn}{cs.SEPARATOR_DOT}{bound_name}"
            self.cpp_out_of_class_methods[(module_qn, func_node.start_point[0] + 1)] = (
                bound_qn,
                class_qn,
            )
            self.function_locations[function_span_key(module_qn, func_node)] = (
                FunctionLocation(
                    label=cs.NodeLabel.METHOD.value,
                    qualified_name=bound_qn,
                    container_qn=class_qn,
                )
            )
            record_cpp_definition_span(
                self.cpp_definition_spans,
                cs.SupportedLanguage.CPP,
                file_path,
                self.repo_path,
                func_node,
                cs.NodeLabel.METHOD.value,
                bound_qn,
            )
            if return_type:
                self.method_return_types[bound_qn] = return_type

    def _defer_cpp_out_of_class(
        self,
        func_node: Node,
        module_qn: str,
        class_lookup: CppClassLookup | None,
        class_qn: str,
        file_path: Path | None,
        return_type: str | None,
        lang_queries: LanguageQueries | None,
    ) -> None:
        method_name = cpp_utils.extract_function_name(func_node)
        if not method_name:
            return
        decorators = []
        modifiers = []
        if lang_queries:
            modifiers, decorators = extract_modifiers_and_decorators(
                func_node, lang_queries
            )
        props: PropertyDict = {
            cs.KEY_NAME: method_name,
            cs.KEY_MODIFIERS: modifiers,
            cs.KEY_DECORATORS: decorators,
            cs.KEY_START_LINE: func_node.start_point[0] + 1,
            cs.KEY_START_COL: func_node.start_point[1],
            cs.KEY_NAME_START_LINE: _name_start_point(func_node)[0],
            cs.KEY_NAME_START_COL: _name_start_point(func_node)[1],
            cs.KEY_END_LINE: func_node.end_point[0] + 1,
            cs.KEY_DOCSTRING: self._get_docstring(func_node, cs.SupportedLanguage.CPP),
            # `void V::f() {}` with `V` a namespace is a namespace function,
            # not a member of an unseen class: its linkage decides (bot review
            # on PR #2952). A real out-of-line member stays unexported.
            cs.KEY_IS_EXPORTED: export_detection.is_exported(
                func_node, method_name, cs.SupportedLanguage.CPP
            ),
        }
        if file_path is not None and self.repo_path is not None:
            props[cs.KEY_PATH] = cached_relative_path(
                file_path, self.repo_path
            ).as_posix()
            props[cs.KEY_ABSOLUTE_PATH] = cached_resolve_posix(file_path)
        # Computed here, not at flush: the tree (and this node) is gone by
        # the time deferred methods are written out.
        props.update(fingerprint_props(func_node))
        props.update(anchor_hash_props(func_node, decorators))
        if not hasattr(self, "_deferred_cpp_methods"):
            self._deferred_cpp_methods = []
        self._deferred_cpp_methods.append(
            _DeferredMethod(
                method_name=method_name,
                class_lookup=class_lookup,
                fallback_class_qn=class_qn,
                method_props=props,
                return_type=return_type,
                module_qn=module_qn,
                start_line=func_node.start_point[0] + 1,
                start_col=func_node.start_point[1],
                end_line=func_node.end_point[0] + 1,
                end_col=func_node.end_point[1],
                lang_queries=lang_queries,
                signature=cpp_overload_signature(func_node),
            )
        )

    def resolve_deferred_cpp_methods(self) -> int:
        """Ingest deferred out-of-class C++ methods now that all classes are known.

        Called after all files have been parsed so that every Class node
        is guaranteed to be in the registry.  Returns the number of
        methods that were ingested.
        """
        deferred = getattr(self, "_deferred_cpp_methods", None)
        if not deferred:
            return 0

        # After every file's own pass: what it registers is C++'s (issue #3954).
        ingested = 0
        with self.function_registry.in_language(cs.SupportedLanguage.CPP):
            for entry in deferred:
                self._ingest_deferred_cpp_method(entry)
                ingested += 1
        self._deferred_cpp_methods = []
        return ingested

    def _ingest_deferred_cpp_method(self, entry: _DeferredMethod) -> None:
        class_qn, resolved = self._resolve_deferred_cpp_class(entry)
        method_qn = f"{class_qn}.{entry.method_name}"
        if entry.signature is not None:
            method_qn = self.function_registry.register_overload_qn(
                method_qn, entry.signature, entry.start_line, entry.start_col
            )
        # Record the binding so Pass-3 call attribution reuses this exact
        # decision rather than re-resolve and diverge.
        self.cpp_out_of_class_methods[(entry.module_qn, entry.start_line)] = (
            method_qn,
            class_qn,
        )
        self.function_locations[
            (entry.module_qn, entry.start_line, entry.start_col)
        ] = FunctionLocation(
            label=cs.NodeLabel.METHOD.value,
            qualified_name=method_qn,
            container_qn=class_qn,
        )

        props = dict(entry.method_props)
        props[cs.KEY_QUALIFIED_NAME] = method_qn
        if entry.signature is not None:
            props[cs.KEY_SIGNATURE] = entry.signature.text
        if isinstance(path := props.get(cs.KEY_PATH), str):
            self.cpp_definition_spans.setdefault(path, []).append(
                CppDefinitionSpan(
                    entry.start_line,
                    entry.end_line,
                    cs.NodeLabel.METHOD.value,
                    method_qn,
                    entry.start_col,
                    entry.end_col,
                )
            )

        logger.debug(ls.METHOD_FOUND.format(name=entry.method_name, qn=method_qn))
        self.ingestor.ensure_node_batch(cs.NodeLabel.METHOD, props)
        emit_endpoints(
            self.ingestor,
            cs.NodeLabel.METHOD,
            method_qn,
            props.get(cs.KEY_DECORATORS),
        )
        self.function_registry[method_qn] = NodeType.METHOD
        self.simple_name_lookup[entry.method_name].add(method_qn)
        if entry.return_type:
            self.method_return_types[method_qn] = entry.return_type

        if resolved or class_qn in self.function_registry:
            self.ingestor.ensure_relationship_batch(
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, class_qn),
                cs.RelationshipType.DEFINES_METHOD,
                (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, method_qn),
            )
        else:
            # The class never resolved (not parsed, or its declaration is
            # macro-corrupted); a DEFINES_METHOD to the phantom fallback qn
            # would be dropped and orphan the method, so anchor it to its
            # module instead.
            self.ingestor.ensure_relationship_batch(
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, entry.module_qn),
                cs.RelationshipType.DEFINES,
                (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, method_qn),
            )

    def _resolve_deferred_cpp_class(self, entry: _DeferredMethod) -> tuple[str, bool]:
        # Scope-first: the namespace-qualified name distinguishes same-leaf
        # classes (ast::Type vs ast::analysis::Type).
        if class_qn := self._resolve_cpp_definition_class(
            entry.class_lookup, entry.module_qn
        ):
            return class_qn, True
        return entry.fallback_class_qn, False

    def _defer_go_receiver_method(self, func_node: Node, module_qn: str) -> bool:
        if not go_utils.is_receiver_method(func_node):
            return False
        receiver_type = go_utils.extract_receiver_type_name(func_node)
        if not receiver_type:
            return False
        if not hasattr(self, "_deferred_go_methods"):
            self._deferred_go_methods = []
        self._deferred_go_methods.append(
            _DeferredGoMethod(
                method_node=func_node,
                module_qn=module_qn,
                receiver_type=receiver_type,
                file_path=self.module_qn_to_file_path.get(module_qn),
            )
        )
        return True

    def resolve_deferred_cpp_artifacts(self) -> int:
        """Decide held-back artifact-shaped nodes now every class is known.

        A registered class bearing the node's name reattaches it as that
        class's ctor METHOD (a recovery-orphaned constructor); otherwise a
        named parameter keeps it as a module Function (a real definition whose
        type recovery destroyed); otherwise it is dropped as a macro
        invocation. Returns the number registered.
        """
        # After every file's own pass: what it registers is C++'s (issue #3954).
        with self.function_registry.in_language(cs.SupportedLanguage.CPP):
            deferred = self._deferred_cpp_artifacts
            registered = sum(
                1 for entry in deferred if self._resolve_one_cpp_artifact(entry)
            )
            deferred.clear()
            return registered

    def resolve_deferred_cpp_prototypes(self) -> int:
        """Register held-back free-function prototypes without a definition.

        A prototype whose namespace-qualified name matches a registered
        FUNCTION in any module duplicates that bodied definition (methods,
        classes and other prototypes never match: prototypes are all still
        held here, and the type filter excludes non-Function nodes); it is
        dropped so calls and dead-code see one node per function. Returns
        the number registered.
        """
        # After every file's own pass: what it registers is C++'s (issue #3954).
        deferred = self._deferred_cpp_prototypes
        registered = 0
        with self.function_registry.in_language(cs.SupportedLanguage.CPP):
            for entry in deferred:
                file_path = self.module_qn_to_file_path.get(entry.module_qn)
                resolution = self._resolve_function_identity(
                    entry.func_node,
                    entry.module_qn,
                    cs.SupportedLanguage.CPP,
                    entry.lang_config,
                    file_path,
                )
                if not resolution:
                    continue
                prefix = f"{entry.module_qn}{cs.SEPARATOR_DOT}"
                qn = resolution.qualified_name
                ns_qn = qn[len(prefix) :] if qn.startswith(prefix) else qn
                simple = ns_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
                suffix = f"{cs.SEPARATOR_DOT}{ns_qn}"
                if any(
                    candidate.endswith(suffix)
                    and self.function_registry.get(candidate) == NodeType.FUNCTION
                    for candidate in self.function_registry.find_ending_with(simple)
                ):
                    continue
                self._register_function(
                    entry.func_node,
                    resolution,
                    entry.module_qn,
                    cs.SupportedLanguage.CPP,
                    entry.lang_config,
                    entry.lang_queries,
                )
                if return_type := cpp_utils.extract_return_type_name(entry.func_node):
                    self.method_return_types[resolution.qualified_name] = return_type
                registered += 1
        deferred.clear()
        return registered

    def _resolve_one_cpp_artifact(self, entry: _DeferredCppArtifact) -> bool:
        name = cpp_utils.extract_function_name(entry.func_node)
        if not name:
            return False
        class_qn = self._lookup_cpp_artifact_class(entry, name)
        file_path = self.module_qn_to_file_path.get(entry.module_qn)
        if class_qn is not None:
            return self._reattach_orphan_cpp_ctor(entry, class_qn, file_path)
        if not cpp_utils.has_named_parameter(entry.func_node):
            return False
        resolution = self._resolve_function_identity(
            entry.func_node,
            entry.module_qn,
            cs.SupportedLanguage.CPP,
            entry.lang_config,
            file_path,
        )
        if not resolution:
            return False
        self._register_function(
            entry.func_node,
            resolution,
            entry.module_qn,
            cs.SupportedLanguage.CPP,
            entry.lang_config,
            entry.lang_queries,
        )
        return True

    def _lookup_cpp_artifact_class(
        self, entry: _DeferredCppArtifact, name: str
    ) -> str | None:
        # Scope-first, like resolve_deferred_cpp_methods: the namespace-qualified
        # candidate disambiguates same-leaf classes.
        candidates = [name]
        if namespace_path := cs.SEPARATOR_DOT.join(
            cpp_utils.extract_namespace_path(entry.func_node)
        ):
            candidates.insert(0, f"{namespace_path}{cs.SEPARATOR_DOT}{name}")
        for candidate in candidates:
            class_qn, resolved = self._resolve_cpp_class_qn(candidate, entry.module_qn)
            if resolved:
                return class_qn
        return None

    def _reattach_orphan_cpp_ctor(
        self,
        entry: _DeferredCppArtifact,
        class_qn: str,
        file_path: Path | None,
    ) -> bool:
        # Mirror of the resolved branch of _handle_cpp_out_of_class_method: the
        # recorded location and span let Pass-3 attribute the ctor body's calls to
        # the METHOD qn instead of re-deciding into the artifact-skip.
        method_qn = ingest_method(
            method_node=entry.func_node,
            container_qn=class_qn,
            container_type=cs.NodeLabel.CLASS,
            ingestor=self.ingestor,
            function_registry=self.function_registry,
            simple_name_lookup=self.simple_name_lookup,
            get_docstring_func=self._get_docstring,
            language=cs.SupportedLanguage.CPP,
            lang_queries=entry.lang_queries,
            file_path=file_path,
            repo_path=self.repo_path,
            skip_cpp_artifact_check=True,
        )
        if method_qn is None:
            return False
        self.cpp_out_of_class_methods[
            (entry.module_qn, entry.func_node.start_point[0] + 1)
        ] = (method_qn, class_qn)
        self.function_locations[function_span_key(entry.module_qn, entry.func_node)] = (
            FunctionLocation(
                label=cs.NodeLabel.METHOD.value,
                qualified_name=method_qn,
                container_qn=class_qn,
            )
        )
        record_cpp_definition_span(
            self.cpp_definition_spans,
            cs.SupportedLanguage.CPP,
            file_path,
            self.repo_path,
            entry.func_node,
            cs.NodeLabel.METHOD.value,
            method_qn,
        )
        return True

    def _resolve_go_container_qn(self, module_qn: str, receiver_type: str) -> str:
        # A method binds to its receiver type. Prefer the same-file type, but a Go
        # package spans every file in its directory, so fall back to a sibling-file
        # type with the same name in the same package. This keeps the method's qn
        # and DEFINES_METHOD parent anchored to the real type node, not a phantom
        # under the method's own module.
        same_file = f"{module_qn}{cs.SEPARATOR_DOT}{receiver_type}"
        if (
            self.function_registry.get(same_file) is not None
            and self._go_type_module(same_file) == module_qn
        ):
            return same_file
        method_file = self.module_qn_to_file_path.get(module_qn)
        visible = sorted(
            qn
            for qn in self.simple_name_lookup.get(receiver_type, set())
            if self.function_registry.get(qn) in _GO_TYPE_NODE_TYPES
            and self._go_type_visible_from(
                self._go_type_module(qn), module_qn, method_file
            )
        )
        if len(visible) > 1:
            # A type each build declares again (`t_linux.go`, `t_windows.go`):
            # the one a build compiling this file holds, else the first by
            # name, never whichever a set yields first, which changes with
            # the process (#3360 review).
            method_rel = go_utils.rel_file(method_file, self.repo_path)
            building = [
                qn
                for qn in visible
                if self.go_builds.together((method_rel, self._go_type_rel_file(qn)))
            ]
            visible = building or visible
        return visible[0] if visible else same_file

    def _go_type_module(self, type_qn: str) -> str:
        # The module whose file the visibility checks read: the type's qn's
        # parent, as Go declares types at a package's top level, unless
        # another language declared it. A C# class `proj.Core.Util.T` of
        # `namespace Util` in `Core.cs` sits under Go's module
        # `proj.Core.Util` (`Core/Util.go`) and is `Core.cs`'s all the same,
        # so it takes no Go method there (#3944).
        derived = type_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        owner = self.class_owner_module.get(type_qn)
        if owner is None or owner == derived:
            return derived
        owner_file = self.module_qn_to_file_path.get(owner)
        if (
            owner_file is not None
            and get_language_for_extension(owner_file.suffix) != cs.SupportedLanguage.GO
        ):
            return owner
        return derived

    def _go_type_rel_file(self, type_qn: str) -> str:
        return go_utils.rel_file(
            self.module_qn_to_file_path.get(self._go_type_module(type_qn)),
            self.repo_path,
        )

    def _go_type_visible_from(
        self, type_module: str, method_module: str, method_file: Path | None
    ) -> bool:
        # Go package membership is (directory, `package` clause). A `_test.go`
        # declaration is additionally compiled only under `go test`, so it is
        # invisible to non-test files even inside the same package.
        type_file = self.module_qn_to_file_path.get(type_module)
        # Only a Go type takes a Go method: `class T` of an `a.py` beside the
        # package's `type T` is no receiver, and the Rust engine, which reads
        # Go's files alone, never offers it (#3944 review).
        if (
            type_file is not None
            and get_language_for_extension(type_file.suffix) != cs.SupportedLanguage.GO
        ):
            return False
        method_is_test = method_file is not None and method_file.stem.endswith(
            cs.GO_TEST_FILE_SUFFIX
        )
        if (
            not method_is_test
            and type_file is not None
            and type_file.stem.endswith(cs.GO_TEST_FILE_SUFFIX)
        ):
            return False
        method_package = self.go_package_names.get(method_module)
        type_package = self.go_package_names.get(type_module)
        if (
            method_package is not None
            and type_package is not None
            and method_package != type_package
        ):
            return False
        if type_file is not None and method_file is not None:
            return type_file.parent == method_file.parent
        # Path-less registrations (mock harnesses) fall back to qn-prefix
        # grouping.
        return (
            type_module.rsplit(cs.SEPARATOR_DOT, 1)[0]
            == method_module.rsplit(cs.SEPARATOR_DOT, 1)[0]
        )

    def resolve_deferred_go_methods(self) -> int:
        """Ingest Go receiver methods now that every receiver type is registered.

        A Go method (``func (p Point) Area()``) is declared at file scope, not
        inside its receiver type, so the receiver's node may not exist yet when
        the method is first seen. Deferring to after Pass 2 lets the method bind
        to the actual node label (``Class`` for structs, ``Type`` for defined
        types, ``Interface`` for interfaces). Returns the number ingested.
        """
        deferred = getattr(self, "_deferred_go_methods", None)
        if not deferred:
            return 0

        # After every file's own pass: what it registers is Go's (issue #3954).
        with self.function_registry.in_language(cs.SupportedLanguage.GO):
            for entry in deferred:
                container_qn = self._resolve_go_container_qn(
                    entry.module_qn, entry.receiver_type
                )
                container_type = self.function_registry.get(container_qn)
                container_label = (
                    cs.NodeLabel(container_type.value)
                    if container_type is not None
                    else cs.NodeLabel.CLASS
                )
                method_qn = ingest_method(
                    method_node=entry.method_node,
                    container_qn=container_qn,
                    container_type=container_label,
                    ingestor=self.ingestor,
                    function_registry=self.function_registry,
                    simple_name_lookup=self.simple_name_lookup,
                    get_docstring_func=self._get_docstring,
                    language=cs.SupportedLanguage.GO,
                    file_path=entry.file_path,
                    repo_path=self.repo_path,
                    # An undeclared receiver keeps the same-file fallback qn; the
                    # deferred link verifies the container and anchors to the
                    # module instead of a phantom the database would drop.
                    defer_containment=self._deferred_parent_links,
                    module_qn=entry.module_qn,
                    type_fact_sink=self.pending_type_facts,
                    parameter_type_sink=self.pending_parameter_types,
                )
                if method_qn is not None:
                    location = FunctionLocation(
                        label=cs.NodeLabel.METHOD.value,
                        qualified_name=method_qn,
                        container_qn=container_qn,
                    )
                    # Keyed at the declaration as well, as a plain function is:
                    # the call pass and a type declared in the body find their
                    # method there. Rebuilt from the receiver instead, a second
                    # build's copy (`T.M@3`) was taken for the first's `T.M`
                    # (issue #3951).
                    self.function_locations[
                        function_span_key(entry.module_qn, entry.method_node)
                    ] = location
                    self._register_go_name_alias(
                        entry.module_qn, entry.method_node, location
                    )
                    rel_file = go_utils.rel_file(entry.file_path, self.repo_path)
                    self.go_methods[method_qn] = go_interfaces.GoMethodSpec(
                        go_interfaces.signature(entry.method_node),
                        go_utils.package_key(
                            rel_file, self.go_package_names.get(entry.module_qn)
                        ),
                        rel_file,
                    )
                # Record the method's return type so a chained call `c.Root().Run()`
                # resolves `Run` on the type `Root()` returns.
                method_name = self._extract_function_name(entry.method_node)
                if method_name and (
                    return_type := go_utils.extract_return_type_name(entry.method_node)
                ):
                    self.method_return_types[
                        f"{container_qn}{cs.SEPARATOR_DOT}{method_name}"
                    ] = return_type
        ingested = len(deferred)
        self._deferred_go_methods = []
        return ingested

    def _register_go_name_alias(
        self, module_qn: str, decl_node: Node, location: FunctionLocation
    ) -> None:
        # The go/types frontend (issue #1179) keys a call target at the callee
        # NAME identifier, but function_span_key keys at the `func` keyword
        # (col 0); register a SECOND location at the name token so the semantic
        # join resolves. The name col is never 0, so this never collides with the
        # span-key entry, and FunctionLocations.drop_module forgets it on an
        # incremental re-parse.
        name_node = decl_node.child_by_field_name(cs.FIELD_NAME)
        if name_node is None:
            return
        self.function_locations[
            (module_qn, name_node.start_point[0] + 1, name_node.start_point[1])
        ] = location

    def _resolve_cpp_function(
        self, func_node: Node, module_qn: str
    ) -> FunctionResolution | None:
        func_name = cpp_utils.extract_function_name(func_node)
        if not func_name:
            if func_node.type == cs.TS_CPP_LAMBDA_EXPRESSION:
                func_name = (
                    f"{'lambda_'}{func_node.start_point[0]}_{func_node.start_point[1]}"
                )
            else:
                return None

        func_qn = cpp_utils.build_qualified_name(func_node, module_qn, func_name)
        module_exported = cpp_utils.is_exported(func_node)
        is_exported = module_exported or export_detection.is_exported(
            func_node, func_name, cs.SupportedLanguage.CPP
        )
        return FunctionResolution(
            func_qn, func_name, is_exported, module_exported=module_exported
        )

    def _resolve_generic_function(
        self,
        func_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
    ) -> FunctionResolution:
        func_name = self._extract_function_name(func_node)
        # A function expression that is the VALUE of a table-constructor field
        # (`s = { set = function() end }`) is named by its key, under the table
        # it is built into: qn `s.set`, name `set`. Before, the enclosing
        # assignment's left side named it, so every function in the table was
        # `s` and only an `@line` suffix told them apart (issue #1631).
        display_name: str | None = None

        if (
            not func_name
            and language == cs.SupportedLanguage.LUA
            and func_node.type == cs.TS_LUA_FUNCTION_DEFINITION
        ):
            func_name, display_name = self._extract_lua_field_function_name(func_node)
            # A field value whose field has no name is anonymous; only a
            # function that is NOT a field value may take the assignment's
            # name (#1750 review).
            if not func_name and not lua_utils.is_field_value(func_node):
                func_name = self._extract_lua_assignment_function_name(func_node)

        is_anonymous = not func_name
        if not func_name:
            func_name = self._generate_anonymous_function_name(func_node)

        func_qn = self._build_function_qn(
            func_node, module_qn, func_name, language, lang_config
        )
        is_exported = export_detection.is_exported(func_node, func_name, language)
        return FunctionResolution(
            func_qn, display_name or func_name, is_exported, is_anonymous
        )

    def _build_function_qn(
        self,
        func_node: Node,
        module_qn: str,
        func_name: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
    ) -> str:
        if language == cs.SupportedLanguage.RUST:
            return self._build_rust_function_qualified_name(
                func_node, module_qn, func_name
            )

        nested_qn = self._build_nested_qualified_name(
            func_node, module_qn, func_name, lang_config
        )
        return nested_qn or f"{module_qn}.{func_name}"

    def _add_language_props(
        self,
        func_node: Node,
        resolution: FunctionResolution,
        module_qn: str,
        language: cs.SupportedLanguage,
        props: PropertyDict,
    ) -> None:
        if language in cs.JS_TS_LANGUAGES:
            self._mark_js_ts_name_scope(func_node, resolution.qualified_name, props)
        elif func_node.type == cs.TS_PHP_FUNCTION_DEFINITION:
            namespace = php_namespace(func_node)
            if namespace:
                props[cs.KEY_NAMESPACE] = namespace
            self.import_processor.php_functions.register(
                module_qn, resolution.qualified_name, namespace, resolution.name
            )
        elif language == cs.SupportedLanguage.DART and (
            generator := self.import_processor.dart_analyzer.generator(
                module_qn, func_node
            )
        ):
            props[cs.KEY_GENERATED] = True
            props[cs.KEY_GENERATOR] = generator

    def _register_function(
        self,
        func_node: Node,
        resolution: FunctionResolution,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
        lang_queries: LanguageQueries,
    ) -> None:
        unique_qn = self.function_registry.register_unique_qn(
            resolution.qualified_name,
            func_node.start_point[0] + 1,
            func_node.start_point[1],
            kind=NodeType.FUNCTION if language in cs.JS_TS_LANGUAGES else None,
        )
        if unique_qn != resolution.qualified_name:
            resolution = resolution._replace(qualified_name=unique_qn)

        func_props = self._build_function_props(
            func_node, resolution, module_qn, lang_queries, language
        )
        self._add_language_props(func_node, resolution, module_qn, language, func_props)
        is_macro = func_node.type in (
            cs.TS_RS_MACRO_DEFINITION,
            cs.TS_JULIA_MACRO_DEFINITION,
        )
        if is_macro:
            # Rust and Julia macros live in a separate namespace from
            # functions (Julia's `@name` vs `name`); Pass-3 gates
            # macro-invocation vs fn-call binding on macro_qns, and the persisted
            # property lets incremental runs rehydrate the set for UNCHANGED files
            # (the is_property pattern).
            func_props[cs.KEY_IS_MACRO] = True
        logger.debug(
            f"  Found Function: {resolution.name} (qn: {resolution.qualified_name})"
        )
        self.ingestor.ensure_node_batch(cs.NodeLabel.FUNCTION, func_props)
        self._mark_c_internal_linkage(
            resolution.qualified_name, module_qn, language, func_props
        )
        func_path = func_props.get(cs.KEY_PATH)
        queue_type_facts(
            self.pending_type_facts,
            cs.NodeLabel.FUNCTION,
            resolution.qualified_name,
            module_qn,
            extract_type_facts(func_node, language),
            func_path if isinstance(func_path, str) else None,
        )
        emit_declared_parameters(
            self.ingestor,
            self.pending_parameter_types,
            cs.NodeLabel.FUNCTION,
            resolution.qualified_name,
            module_qn,
            func_node,
            language,
            func_props,
            has_receiver=False,
        )
        # Deferred: emission happens after Pass 2 so router mount prefixes
        # (possibly declared in other modules) can resolve (issue #877).
        queue_endpoints(
            self.pending_endpoints,
            cs.NodeLabel.FUNCTION,
            resolution.qualified_name,
            func_props.get(cs.KEY_DECORATORS),
            module_qn,
        )

        self.function_registry[resolution.qualified_name] = NodeType.FUNCTION
        mark_js_ts_module_private(
            self.function_registry,
            resolution.qualified_name,
            resolution.is_exported,
            language,
        )
        mark_rust_visibility(
            self.function_registry,
            resolution.qualified_name,
            func_props.get(cs.KEY_RUST_VISIBILITY),
        )
        # Keyed by the UNIQUE qn, since a collision rename above (issue #1017)
        # is the key Pass-3 will look this up by.
        rs_utils.record_effective_module(
            self.rust_function_modules,
            resolution.qualified_name,
            func_node,
            module_qn,
            language,
        )
        if is_macro:
            self.macro_qns.add(resolution.qualified_name)
        self.function_registry.mark_callable_params(
            resolution.qualified_name,
            callable_parameter_indices(func_node, language),
        )
        if resolution.name:
            self.simple_name_lookup[resolution.name].add(resolution.qualified_name)
        # Record where this function landed so Pass-3 call attribution reuses the
        # registered qn/label instead of re-deriving it (C++ preprocessor
        # distortion, TS declaration merging, and duplicate-suffixed qns all make
        # the walks diverge).
        location = FunctionLocation(
            label=cs.NodeLabel.FUNCTION.value,
            qualified_name=resolution.qualified_name,
            container_qn=None,
            is_named=not resolution.is_anonymous,
        )
        self.function_locations[function_span_key(module_qn, func_node)] = location
        if language == cs.SupportedLanguage.GO:
            self._register_go_name_alias(module_qn, func_node, location)
        # Pin a C# local function to its HOST scope (method/ctor/enclosing local
        # fn) by span, plus its declared parameter count, so bare-name call
        # resolution honours C# scoping and arity (the host's signatured identity
        # is not registered yet at this point).
        if (
            language == cs.SupportedLanguage.CSHARP
            and func_node.type == cs.TS_CSHARP_LOCAL_FUNCTION_STATEMENT
        ):
            self._record_csharp_local_function(
                func_node, resolution.qualified_name, module_qn
            )
        record_cpp_definition_span(
            self.cpp_definition_spans,
            language,
            self.module_qn_to_file_path.get(module_qn),
            self.repo_path,
            func_node,
            cs.NodeLabel.FUNCTION.value,
            resolution.qualified_name,
        )
        if (
            language == cs.SupportedLanguage.CPP
            and func_node.type == cs.CppNodeType.TEMPLATE_DECLARATION
        ):
            self._record_cpp_template_child_location(func_node, module_qn, location)

        # A method-body anonymous-class override (`new Base(){ @Override m(){} }`
        # inside a method) is captured as a function here; record it so the deferred
        # pass emits an OVERRIDES edge to Base.m, keeping the dispatch-only override
        # live (field-initialiser anon overrides are recorded in the class-method
        # pass).
        if language == cs.SupportedLanguage.JAVA and resolution.name:
            self._record_java_anon_override(
                func_node, resolution, module_qn, lang_config
            )

        self._create_function_relationships(
            func_node, resolution, module_qn, language, lang_config
        )

    def _mark_c_internal_linkage(
        self,
        qualified_name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        func_props: PropertyDict,
    ) -> None:
        # Only its own translation unit can call a `static` function, so call
        # resolution needs the module that defines it (#3154).
        if language in cs.C_FAMILY_LANGUAGES and has_internal_linkage(func_props):
            self.function_registry.mark_internal_linkage(qualified_name, module_qn)

    def _mark_js_ts_name_scope(
        self, func_node: Node, qualified_name: str, func_props: PropertyDict
    ) -> None:
        if js_ts_utils.is_object_literal_method(func_node):
            # `{delay () {...}}` registers here, under its key, before the
            # object-literal pass would; only its object reaches it (issue
            # #2435), and the persisted mark keeps that across incremental runs.
            func_props[cs.KEY_IS_OBJECT_MEMBER] = True
            self.function_registry.mark_object_member(qualified_name)
            js_ts_utils.mark_js_ts_object_binding(
                self.function_registry, func_props, qualified_name, func_node
            )
        # A JS/TS function expression whose name only its own body can call:
        # bare-name resolution skips it everywhere else (issue #2402), and the
        # persisted property lets an incremental run's rehydrated registry
        # skip it too (the is_macro pattern).
        if js_ts_utils.name_is_body_scoped(func_node):
            func_props[cs.KEY_IS_BODY_SCOPED_NAME] = True
            self.function_registry.mark_body_scoped_name(qualified_name)

    def _record_csharp_local_function(
        self, func_node: Node, qualified_name: str, module_qn: str
    ) -> None:
        host = func_node.parent
        while host is not None and host.type not in cs.CSHARP_LOCAL_FN_HOST_TYPES:
            host = host.parent
        if host is None:
            return
        shape = csharp_call_shape(func_node)
        self.csharp_call_shapes[qualified_name] = shape
        scope = func_node.parent
        while scope is not None and scope != host:
            if scope.type in (
                cs.TS_CSHARP_BLOCK,
                "switch_body",
                cs.TS_CSHARP_COMPILATION_UNIT,
            ):
                break
            scope = scope.parent
        scope_node = scope if scope is not None else host
        self.csharp_local_functions[qualified_name] = (
            function_span_key(module_qn, host),
            len(shape.names),
            (scope_node.start_byte, scope_node.end_byte),
        )

    def _record_java_anon_override(
        self,
        func_node: Node,
        resolution: FunctionResolution,
        module_qn: str,
        lang_config: LanguageSpec,
    ) -> None:
        base = _java_anon_base_for_function(
            func_node, frozenset(lang_config.class_node_types)
        )
        if base and resolution.name:
            self.java_anon_overrides.append(
                (resolution.qualified_name, resolution.name, base, module_qn)
            )

    def _record_cpp_template_child_location(
        self, func_node: Node, module_qn: str, location: FunctionLocation
    ) -> None:
        # A template wrapper's body walk in Pass 3 visits the INNER definition (it
        # starts on its own line), so record the entry under the child's span too
        # (the walk matches on that node).
        for child in func_node.children:
            if child.type == cs.CppNodeType.FUNCTION_DEFINITION:
                self.function_locations[function_span_key(module_qn, child)] = location
                break

    def _build_function_props(
        self,
        func_node: Node,
        resolution: FunctionResolution,
        module_qn: str,
        lang_queries: LanguageQueries,
        language: cs.SupportedLanguage,
    ) -> PropertyDict:
        file_path = self.module_qn_to_file_path.get(module_qn)
        modifiers, decorators = extract_modifiers_and_decorators(
            func_node, lang_queries
        )
        # The C++ highlights query captures no storage class, and neither
        # query sees a `static` the definition inherits from an earlier
        # declaration, a wrapped template or an anonymous namespace, so the
        # internal linkage went unrecorded (#3154). Recorded as `static`, the
        # specifier that gives it, so an incremental run restores it too.
        if (
            language in cs.C_FAMILY_LANGUAGES
            and cs.CPP_KEYWORD_STATIC not in modifiers
            and c_definition_has_internal_linkage(func_node, language)
        ):
            modifiers.append(cs.CPP_KEYWORD_STATIC)
        props: PropertyDict = {
            cs.KEY_QUALIFIED_NAME: resolution.qualified_name,
            cs.KEY_NAME: resolution.name,
            cs.KEY_MODIFIERS: modifiers,
            cs.KEY_DECORATORS: decorators,
            cs.KEY_START_LINE: func_node.start_point[0] + 1,
            cs.KEY_START_COL: func_node.start_point[1],
            cs.KEY_NAME_START_LINE: _name_start_point(func_node)[0],
            cs.KEY_NAME_START_COL: _name_start_point(func_node)[1],
            # Dart splits a definition into a signature node and a sibling
            # function_body; extend the end over that body so the snippet covers the
            # whole function (no-op for every other language).
            cs.KEY_END_LINE: dart_definition_end_point(func_node)[0] + 1,
            cs.KEY_DOCSTRING: self._get_docstring(func_node, language),
            cs.KEY_IS_EXPORTED: resolution.is_exported,
        }
        if file_path is not None:
            props[cs.KEY_PATH] = cached_relative_path(
                file_path, self.repo_path
            ).as_posix()
            props[cs.KEY_ABSOLUTE_PATH] = cached_resolve_posix(file_path)
        # Python's list is CPython's positional names; the languages that
        # declare optionality store every parameter marked with it (issue
        # #2517). The rest stay absent, which reads as "kinds unknown"
        # downstream rather than as "zero positional parameters".
        if language == cs.SupportedLanguage.PYTHON:
            props[cs.KEY_POSITIONAL_PARAMS] = python_positional_parameter_names(
                func_node
            )
        elif (declared := declared_positional_params(func_node, language)) is not None:
            props[cs.KEY_POSITIONAL_PARAMS] = declared
        props.update(type_facts_props(extract_type_facts(func_node, language)))
        if language == cs.SupportedLanguage.DART:
            props.update(dart_chain_return_props(func_node))
            if dart_is_top_level_main(func_node):
                props[cs.KEY_IS_PROGRAM_MAIN] = True
        if language == cs.SupportedLanguage.GO:
            props.update(go_utils.return_type_props(func_node))
        if language == cs.SupportedLanguage.RUST:
            props.update(rs_utils.function_visibility_props(func_node))
        props.update(fingerprint_props(func_node))
        props.update(anchor_hash_props(func_node, decorators))
        props.update(decorated_start_props(func_node, language))
        return props

    def _create_function_relationships(
        self,
        func_node: Node,
        resolution: FunctionResolution,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_config: LanguageSpec,
    ) -> None:
        # A function nested in an out-of-class C++ method body (a lambda
        # passed as a call argument) cannot bind its parent yet: the method's
        # final qn is class-anchored and the class may live in a header not
        # parsed until later, so the walk would emit a phantom free-fn parent
        # that the database drops, orphaning the lambda (issue #650).
        if language == cs.SupportedLanguage.CPP and self._defer_cpp_containment(
            func_node, resolution.qualified_name, module_qn, lang_config
        ):
            return

        if (
            language in cs.JS_TS_LANGUAGES
            and prototypes.literal_member(func_node) is not None
        ):
            self._emit_or_defer_defines(
                cs.NodeLabel.FUNCTION,
                resolution.qualified_name.rpartition(cs.SEPARATOR_DOT)[0],
                cs.NodeLabel.FUNCTION,
                resolution.qualified_name,
                module_qn,
            )
            return
        parent_type, parent_qn, parent_span = self._determine_function_parent(
            func_node, resolution.qualified_name, module_qn, lang_config, language
        )
        # A C++ lambda is a value used where it is written, like a Rust
        # closure below: an algorithm's comparator, a thread body, `auto sq =
        # ...`. Its creation-site REFERENCES waits with the DEFINES for the
        # parent's registered identity (issue #2732).
        self._emit_or_defer_defines(
            parent_type,
            parent_qn,
            cs.NodeLabel.FUNCTION,
            resolution.qualified_name,
            module_qn,
            parent_span=parent_span,
            reference_child=(
                language == cs.SupportedLanguage.CPP
                and func_node.type == cs.TS_CPP_LAMBDA_EXPRESSION
            ),
        )

        # A Rust closure is a value constructed at its definition site (a `.map`
        # arg, spawn body, `let` binding), so it is used wherever it is written.
        # Dead-code reachability walks CALLS/REFERENCES, not DEFINES, so mirror the
        # DEFINES with a REFERENCES from the enclosing scope, else every closure is
        # an orphan and reports dead. (JS/TS emit the analogous inline-callback ref.)
        if (
            language == cs.SupportedLanguage.RUST
            and func_node.type == cs.TS_RS_CLOSURE_EXPRESSION
        ):
            self.ingestor.ensure_relationship_batch(
                (parent_type, cs.KEY_QUALIFIED_NAME, parent_qn),
                cs.RelationshipType.REFERENCES,
                (
                    cs.NodeLabel.FUNCTION,
                    cs.KEY_QUALIFIED_NAME,
                    resolution.qualified_name,
                ),
            )

        if resolution.module_exported and language == cs.SupportedLanguage.CPP:
            self.ingestor.ensure_relationship_batch(
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
                cs.RelationshipType.EXPORTS,
                (
                    cs.NodeLabel.FUNCTION,
                    cs.KEY_QUALIFIED_NAME,
                    resolution.qualified_name,
                ),
            )

    def _extract_function_name(self, func_node: Node) -> str | None:
        name_node = func_node.child_by_field_name(cs.FIELD_NAME)
        if name_node and name_node.text:
            return safe_decode_text(name_node)

        # An anonymous arrow / function expression bound to a name (a
        # `const f = () => ...` declarator OR a `helper = () => ...` class field)
        # takes that binding name, in lock-step with the call pass's
        # binding-name climb (they must agree or the caller qn is a phantom and
        # the arrow's body callbacks report dead). One shared helper keeps both
        # passes' naming identical.
        return js_ts_utils.arrow_binding_name(func_node)

    def _generate_anonymous_function_name(self, func_node: Node) -> str:
        parent = func_node.parent
        if parent and parent.type == cs.TS_PARENTHESIZED_EXPRESSION:
            grandparent = parent.parent
            if (
                grandparent
                and grandparent.type == cs.TS_CALL_EXPRESSION
                and grandparent.child_by_field_name(cs.FIELD_FUNCTION) == parent
            ):
                func_type = (
                    "arrow"
                    if func_node.type == cs.TS_ARROW_FUNCTION
                    else cs.PREFIX_FUNC
                )
                return f"{cs.PREFIX_IIFE}{func_type}_{func_node.start_point[0]}_{func_node.start_point[1]}"

        if (
            parent
            and parent.type == cs.TS_CALL_EXPRESSION
            and parent.child_by_field_name(cs.FIELD_FUNCTION) == func_node
        ):
            return f"{cs.PREFIX_IIFE_DIRECT}{func_node.start_point[0]}_{func_node.start_point[1]}"

        return f"{cs.PREFIX_ANONYMOUS}{func_node.start_point[0]}_{func_node.start_point[1]}"

    def _extract_lua_assignment_function_name(self, func_node: Node) -> str | None:
        return lua_utils.extract_assigned_name(
            func_node,
            accepted_var_types=cs.LUA_NAMING_ASSIGNMENT_TARGETS,
        )

    def _extract_lua_field_function_name(
        self, func_node: Node
    ) -> tuple[str | None, str | None]:
        """(`table.key` path, `key`) for a table field's function value, else Nones.

        The walk lives in `lua_utils.field_function_path`, shared with the
        call pass so both name the node identically (#1631 review).
        """
        found = lua_utils.field_function_path(func_node)
        return found if found is not None else (None, None)

    def _build_nested_qualified_name(
        self,
        func_node: Node,
        module_qn: str,
        func_name: str,
        lang_config: LanguageSpec,
        skip_classes: bool = False,
    ) -> str | None:
        current = func_node.parent
        if not isinstance(current, Node):
            logger.warning(
                ls.CALL_UNEXPECTED_PARENT.format(
                    node=func_node, parent_type=type(current)
                )
            )
            return None

        path_parts = self._collect_ancestor_path_parts(
            func_node, current, lang_config, skip_classes
        )
        if path_parts is None:
            return None

        return self._format_nested_qn(module_qn, path_parts, func_name)

    def _collect_ancestor_path_parts(
        self,
        func_node: Node,
        current: Node | None,
        lang_config: LanguageSpec,
        skip_classes: bool,
    ) -> list[str] | None:
        path_parts: list[str] = []

        while current and current.type not in lang_config.module_node_types:
            result = self._process_ancestor_for_path(
                func_node, current, lang_config, skip_classes
            )
            if result is False:
                return None
            if result is not None:
                path_parts.append(result)
            # A PHP anonymous class's part already spells the callable it is
            # written in, as that callable is registered; naming the
            # callables around it again here would put the closure under a
            # different path than the class's own methods (issue #2538).
            current = (
                php_utils.anonymous_class_anchor_stop(current)
                if result is not None and current.type == cs.TS_PHP_ANONYMOUS_CLASS
                else current.parent
            )

        path_parts.reverse()
        return path_parts

    def _process_ancestor_for_path(
        self,
        func_node: Node,
        current: Node,
        lang_config: LanguageSpec,
        skip_classes: bool,
    ) -> str | None | Literal[False]:
        if (
            lang_config.language == cs.SupportedLanguage.LUA
            and current.type == cs.TS_LUA_FUNCTION_DEFINITION
        ):
            return lua_utils.function_value_name(current)
        if current.type in lang_config.function_node_types:
            if lang_config.language in cs.JS_TS_LANGUAGES and (
                bound := js_ts_utils.named_expression_binding(current)
            ):
                return bound
            return self._get_name_from_function_ancestor(current)

        if current.type in lang_config.class_node_types:
            return self._handle_class_ancestor(
                func_node, current, skip_classes, lang_config
            )

        if current.type == cs.TS_METHOD_DEFINITION:
            return self._extract_node_name(current)

        return None

    def _get_name_from_function_ancestor(self, node: Node) -> str | None:
        if name := self._extract_node_name(node):
            return name
        return self._extract_function_name(node)

    def _handle_class_ancestor(
        self,
        func_node: Node,
        class_node: Node,
        skip_classes: bool,
        lang_config: LanguageSpec,
    ) -> str | None | Literal[False]:
        if skip_classes:
            return None
        # A function that is a DIRECT class member is a method, handled by the
        # class-ingest path: return False so the whole qn collapses to the flat
        # module.name form that path expects. But a function NESTED inside a method
        # body (a Promise executor `new Promise(cb)`, a defineProperty getter, any
        # closure) must keep the full class.method.<name> path so the call pass,
        # which always builds that path, references the same node; otherwise the
        # closure is orphaned and reports as dead.
        if self._is_nested_within_class_member(func_node, class_node, lang_config):
            if name := self._extract_node_name(class_node):
                return name
            # A PHP anonymous class is named as the definition pass names it,
            # under the callable it is written in (issue #2538).
            if name := php_utils.anonymous_class_scope_name(class_node):
                return name
            # An anonymous class expression (`static Proxy = class {...}`) has no
            # `name` field; recover its binding name so a closure nested in its
            # methods keeps the full `Outer.Proxy.method.<name>` path the call
            # pass builds, instead of an orphaned `Outer.method.<name>` (issue
            # #970).
            return js_ts_utils.class_binding_name(class_node)
        return False

    def _is_nested_within_class_member(
        self, func_node: Node, class_node: Node, lang_config: LanguageSpec
    ) -> bool:
        # True when a function/method boundary sits between func_node and its
        # enclosing class, i.e. func_node lives inside a member's body rather than
        # being the member itself. A direct method has no such intervening boundary
        # (its parent chain reaches the class body directly).
        current = func_node.parent
        while current is not None and current != class_node:
            if (
                current.type == cs.TS_METHOD_DEFINITION
                or current.type in lang_config.function_node_types
            ):
                return True
            current = current.parent
        return False

    def _extract_node_name(self, node: Node) -> str | None:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node and name_node.text is not None:
            return safe_decode_text(name_node)
        return None

    def _format_nested_qn(
        self, module_qn: str, path_parts: list[str], func_name: str
    ) -> str:
        if path_parts:
            return f"{module_qn}.{cs.SEPARATOR_DOT.join(path_parts)}.{func_name}"
        return f"{module_qn}.{func_name}"

    def _build_rust_function_qualified_name(
        self, func_node: Node, module_qn: str, func_name: str
    ) -> str:
        path_parts = rs_utils.build_module_path(func_node)
        if path_parts:
            return f"{module_qn}.{cs.SEPARATOR_DOT.join(path_parts)}.{func_name}"
        return f"{module_qn}.{func_name}"

    def _is_method(self, func_node: Node, lang_config: LanguageSpec) -> bool:
        # A const/static initializer is a body like a function's, but it is no
        # function node, so the shared walk climbs out of it to the impl above
        # and calls the item inside it a method of that type. It is a free
        # function local to the initializer (issue #1037).
        if lang_config.language == cs.SupportedLanguage.RUST and rs_utils.is_body_local(
            func_node
        ):
            return False
        return is_method_node(func_node, lang_config)

    def _csharp_scope_qn(
        self, node: Node, module_qn: str, file_path: Path | None
    ) -> str:
        # Qualified name of a C# scope node (class/namespace) via the same walk the
        # definition FQN pass uses, so a recovered class qn matches the one the
        # class-ingest pass registered. `node` is itself a scope type, so start the
        # walk at it (its own name is the innermost segment).
        fqn_config = LANGUAGE_FQN_SPECS[cs.SupportedLanguage.CSHARP]
        parts = scoped_name_parts(node, fqn_config, module_qn, file_path)
        if not parts:
            return module_qn
        return module_qn + cs.SEPARATOR_DOT + cs.SEPARATOR_DOT.join(parts)

    def _recover_csharp_orphan_method(
        self,
        func_node: Node,
        module_qn: str,
        lang_config: LanguageSpec,
        lang_queries: LanguageQueries,
        file_path: Path | None,
    ) -> bool:
        # A C# method/property/operator/ctor is grammatically only ever a type
        # member; a `local_function_statement` is the real top-level function, so it
        # is deliberately excluded and left to the Function path.
        if func_node.type not in cs.CSHARP_MEMBER_ONLY_TYPES:
            return False
        class_node = _nearest_preceding_csharp_type(
            func_node, frozenset(lang_config.class_node_types)
        )
        if class_node is None:
            return False

        from .class_ingest.utils import csharp_has_override_modifier
        from .csharp import utils as csharp_utils

        class_qn = self._csharp_scope_qn(class_node, module_qn, file_path)
        leaf = csharp_utils.member_qn_leaf(func_node)
        method_qualified_name = f"{class_qn}.{leaf}" if leaf else None

        ingested_qn = ingest_method(
            func_node,
            class_qn,
            cs.NodeLabel.CLASS,
            self.ingestor,
            self.function_registry,
            self.simple_name_lookup,
            self._get_docstring,
            cs.SupportedLanguage.CSHARP,
            lang_queries=lang_queries,
            method_qualified_name=method_qualified_name,
            file_path=file_path,
            repo_path=self.repo_path,
            # The class node was parse-truncated; defer the containment so it
            # resolves to DEFINES_METHOD if the class registered, else an audit-safe
            # module DEFINES (never a dangling edge).
            defer_containment=self._deferred_parent_links,
            module_qn=module_qn,
            type_fact_sink=self.pending_type_facts,
            parameter_type_sink=self.pending_parameter_types,
        )
        if ingested_qn is None:
            return False
        self.csharp_call_shapes[ingested_qn] = csharp_call_shape(func_node)
        if (
            func_node.child_by_field_name(cs.TS_CSHARP_FIELD_TYPE_PARAMETERS)
            is not None
        ):
            self.csharp_generic_methods.add(ingested_qn)
        if (
            rt_node := func_node.child_by_field_name(cs.TS_CSHARP_FIELD_RETURNS)
        ) is not None:
            if rt_text := csharp_utils.normalize_csharp_type_name(rt_node):
                raw = safe_decode_text(rt_node) or rt_text
                self.csharp_method_return_types[ingested_qn] = (
                    rt_text,
                    csharp_utils.generic_arity_of_type_text(raw),
                )
        record_cpp_definition_span(
            self.cpp_definition_spans,
            cs.SupportedLanguage.CSHARP,
            file_path,
            self.repo_path,
            func_node,
            cs.NodeLabel.METHOD.value,
            ingested_qn,
        )
        # Record where this method landed so Pass-3 call attribution reuses this
        # Method identity instead of re-deriving a module-Function qn from the node
        # (the FQN walk sees no class ancestor, so a call inside the recovered
        # member would otherwise source a phantom, dropped edge).
        self.function_locations[function_span_key(module_qn, func_node)] = (
            FunctionLocation(
                label=cs.NodeLabel.METHOD.value,
                qualified_name=ingested_qn,
                container_qn=class_qn,
            )
        )
        # Track it like an in-class C# method so the override walk can gate a
        # class-parent OVERRIDES on the `override` modifier, and index it as an
        # extension method if it is one, so `recv.Ext()` binds to a recovered
        # extension just as the normal class-member pass would.
        self.csharp_methods.add(ingested_qn)
        if csharp_has_override_modifier(func_node):
            self.csharp_override_methods.add(ingested_qn)
        csharp_utils.index_extension_method(
            self.csharp_extension_methods, ingested_qn, func_node
        )
        return True

    def _find_enclosing_function_node(
        self, func_node: Node, lang_config: LanguageSpec
    ) -> Node | None:
        # Mirrors _determine_function_parent's walk: first function-like ancestor,
        # stopping at the module boundary.
        current = func_node.parent
        while current is not None and (
            current.type not in lang_config.module_node_types
            or _is_cpp_block_declaration(current)
        ):
            if (
                current.type in lang_config.function_node_types
                and not _is_cpp_block_declaration(current)
            ):
                return current
            current = current.parent
        return None

    def _defer_cpp_containment(
        self,
        func_node: Node,
        child_qn: str,
        module_qn: str,
        lang_config: LanguageSpec,
    ) -> bool:
        enclosing = self._find_enclosing_function_node(func_node, lang_config)
        if enclosing is None or not cpp_utils.is_out_of_class_method_definition(
            enclosing
        ):
            return False
        self._deferred_cpp_containment.append(
            _DeferredCppContainment(
                child_qn=child_qn,
                module_qn=module_qn,
                is_lambda=func_node.type == cs.TS_CPP_LAMBDA_EXPRESSION,
                parent_span=function_span_key(module_qn, enclosing),
            )
        )
        return True

    def _emit_or_defer_defines(
        self,
        parent_label: str,
        parent_qn: str,
        child_label: str,
        child_qn: str,
        module_qn: str,
        fallback_label: str | None = None,
        fallback_qn: str | None = None,
        parent_span: FunctionSpanKey | None = None,
        reference_child: bool = False,
    ) -> None:
        # Module nodes always exist, so module-parented edges emit directly. Any
        # other parent may be registered by a later pass (methods land after
        # functions) or may be a phantom recomputed qn the database would drop; both
        # resolve in resolve_deferred_parent_links, where the optional fallback (a
        # nested child's lexical enclosing function) beats the module anchor.
        if parent_label == cs.NodeLabel.MODULE:
            self.ingestor.ensure_relationship_batch(
                (parent_label, cs.KEY_QUALIFIED_NAME, parent_qn),
                cs.RelationshipType.DEFINES,
                (child_label, cs.KEY_QUALIFIED_NAME, child_qn),
            )
            return
        self._deferred_parent_links.append(
            DeferredParentLink(
                parent_label_guess=parent_label,
                parent_qn=parent_qn,
                child_label=child_label,
                child_qn=child_qn,
                module_qn=module_qn,
                fallback_label=fallback_label,
                fallback_qn=fallback_qn,
                parent_span=parent_span,
                reference_child=reference_child,
            )
        )

    def _claimed_qn_for_anonymous_guess(
        self, module_qn: str, parent_qn: str
    ) -> tuple[str, str] | None:
        # An `anonymous_row_col` guess names the SPAN it stood for; if a named pass
        # claimed that span, the claim is the real parent.
        tail = parent_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if not tail.startswith(cs.PREFIX_ANONYMOUS):
            return None
        row_col = tail[len(cs.PREFIX_ANONYMOUS) :].split(cs.CHAR_UNDERSCORE)
        if len(row_col) != 2 or not all(part.isdigit() for part in row_col):
            return None
        loc = self.function_locations.get(
            (module_qn, int(row_col[0]) + 1, int(row_col[1]))
        )
        if loc is None or loc.qualified_name not in self.function_registry:
            return None
        return loc.label, loc.qualified_name

    def _recorded_parent_at_span(
        self, entry: DeferredParentLink
    ) -> FunctionLocation | None:
        # The span pins the parent NODE, so the location recorded for it in the
        # class pass carries the exact registered identity, including a C# overload's
        # signature suffix that the guessed qn cannot (and that a parameterless
        # sibling overload exactly shadows).
        if entry.parent_span is None:
            return None
        recorded = self.function_locations.get(entry.parent_span)
        if recorded is None or recorded.qualified_name not in self.function_registry:
            return None
        return recorded

    def resolve_deferred_parent_links(self) -> int:
        """Emit deferred non-module DEFINES once every pass has registered.

        A registered parent gets the edge under its real label; an
        unregistered parent qn is a phantom, so the child anchors to its
        module rather than losing the edge at the database MERGE.
        """
        deferred = getattr(self, "_deferred_parent_links", None)
        if not deferred:
            return 0
        emitted = 0
        for entry in deferred:
            if recorded := self._recorded_parent_at_span(entry):
                parent_spec = (
                    cs.NodeLabel(recorded.label),
                    cs.KEY_QUALIFIED_NAME,
                    recorded.qualified_name,
                )
                rel_type = entry.rel_type
            elif registered := self.function_registry.get(entry.parent_qn):
                parent_spec = (
                    cs.NodeLabel(registered.value),
                    cs.KEY_QUALIFIED_NAME,
                    entry.parent_qn,
                )
                rel_type = entry.rel_type
            elif (
                entry.fallback_qn is not None
                and entry.fallback_label is not None
                and self.function_registry.get(entry.fallback_qn) is not None
            ):
                # The parent guess never registered but the child's lexical
                # enclosing function did (a prototype assignment on a parameter
                # inside a function body); the lexical parent is the true
                # containment, not the module.
                parent_spec = (
                    cs.NodeLabel(entry.fallback_label),
                    cs.KEY_QUALIFIED_NAME,
                    entry.fallback_qn,
                )
                rel_type = cs.RelationshipType.DEFINES.value
            elif claimed := self._claimed_qn_for_anonymous_guess(
                entry.module_qn, entry.parent_qn
            ):
                # The parent guess was an anonymous placeholder for a span a NAMED
                # pass claimed after the child registered
                # (`exports.receiver = function () { function helper() }`): the
                # placeholder embeds its (row, col), so the claim record recovers
                # the registered enclosing node.
                claimed_label, claimed_qn = claimed
                parent_spec = (
                    cs.NodeLabel(claimed_label),
                    cs.KEY_QUALIFIED_NAME,
                    claimed_qn,
                )
                rel_type = cs.RelationshipType.DEFINES.value
            else:
                # A method whose container never registered (impl on a primitive,
                # macro-corrupted class) anchors to its module with DEFINES;
                # DEFINES_METHOD from a Module is not a documented shape.
                parent_spec = (
                    cs.NodeLabel.MODULE,
                    cs.KEY_QUALIFIED_NAME,
                    entry.module_qn,
                )
                rel_type = cs.RelationshipType.DEFINES.value
            self.ingestor.ensure_relationship_batch(
                parent_spec,
                rel_type,
                (entry.child_label, cs.KEY_QUALIFIED_NAME, entry.child_qn),
            )
            if entry.reference_child and parent_spec[0] != cs.NodeLabel.MODULE:
                self.ingestor.ensure_relationship_batch(
                    parent_spec,
                    cs.RelationshipType.REFERENCES,
                    (entry.child_label, cs.KEY_QUALIFIED_NAME, entry.child_qn),
                )
            emitted += 1
        self._deferred_parent_links = []
        return emitted

    def resolve_deferred_cpp_containment(self) -> int:
        """Emit DEFINES for functions nested in out-of-class C++ method bodies.

        Runs after resolve_deferred_cpp_methods so the parent method nodes
        exist under their final class-anchored qns. Falls back to the file
        module rather than ever emitting a phantom parent.
        """
        deferred = getattr(self, "_deferred_cpp_containment", None)
        if not deferred:
            return 0
        emitted = 0
        for entry in deferred:
            parent_spec = (
                cs.NodeLabel.MODULE,
                cs.KEY_QUALIFIED_NAME,
                entry.module_qn,
            )
            recorded = self.function_locations.get(entry.parent_span)
            if (
                recorded is not None
                and recorded.label == cs.NodeLabel.METHOD.value
                and recorded.qualified_name in self.function_registry
            ):
                # The method pass recorded the enclosing body's own identity,
                # an overload's suffix included (bot review on PR #2745).
                parent_spec = (
                    cs.NodeLabel.METHOD,
                    cs.KEY_QUALIFIED_NAME,
                    recorded.qualified_name,
                )
            self.ingestor.ensure_relationship_batch(
                parent_spec,
                cs.RelationshipType.DEFINES,
                (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, entry.child_qn),
            )
            if entry.is_lambda and parent_spec[0] == cs.NodeLabel.METHOD:
                self.ingestor.ensure_relationship_batch(
                    parent_spec,
                    cs.RelationshipType.REFERENCES,
                    (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, entry.child_qn),
                )
            emitted += 1
        self._deferred_cpp_containment = []
        return emitted

    def _enclosing_function_parent(
        self,
        current: Node,
        func_qn: str,
        module_qn: str,
        lang_config: LanguageSpec,
        language: cs.SupportedLanguage | None,
        file_path: Path | None,
    ) -> tuple[str, str, FunctionSpanKey | None] | None:
        # The parent a function nested in `current` (an enclosing function)
        # binds to; None when no distinct parent qn can be derived.
        parent_label = (
            cs.NodeLabel.METHOD
            if self._is_method(current, lang_config)
            else cs.NodeLabel.FUNCTION
        )
        # Bind to the enclosing function's OWN qn, recomputed from its node.
        # A function nested in an anonymous callback otherwise loses that
        # callback: anonymous scopes contribute no segment to the child qn,
        # so trimming would skip the callback and hoist the child to the
        # nearest named ancestor.
        # A Go receiver method's node lives under its receiver type
        # (module.Type.Method); identity resolution alone gives the
        # receiver-dropping module.Method, a phantom, so a local type
        # declared in the method body would fall back to the module instead
        # of its true lexical parent. The method registers only after every
        # file, so the span carries the parent to the deferred link, which
        # reads the method's own record: a second build's copy (`T.M@3`),
        # and a receiver type in a file parsed later than this one, are
        # beyond the name rebuilt here (issue #3951).
        if (
            language == cs.SupportedLanguage.GO
            and go_utils.is_receiver_method(current)
            and (name_node := current.child_by_field_name(cs.FIELD_NAME)) is not None
            and (method_name := safe_decode_text(name_node))
            and (receiver_type := go_utils.extract_receiver_type_name(current))
        ):
            container_qn = self._resolve_go_container_qn(module_qn, receiver_type)
            return (
                cs.NodeLabel.METHOD,
                f"{container_qn}{cs.SEPARATOR_DOT}{method_name}",
                function_span_key(module_qn, current),
            )
        # Reuse the enclosing function's REGISTERED identity when its span is
        # claimed: structural re-derivation produces the pre-claim qn (an
        # anonymous name whose node no longer exists for
        # `exports.f = function`, or the FIRST `t` for the second same-name
        # fn expr registered as `t@line`), hoisting the child to the module
        # or the wrong function.
        if language in cs.JS_TS_LANGUAGES:
            recorded = self.function_locations.get(
                function_span_key(module_qn, current)
            )
            if (
                recorded is not None
                and recorded.qualified_name != func_qn
                and recorded.qualified_name in self.function_registry
            ):
                return (
                    cs.NodeLabel(recorded.label),
                    recorded.qualified_name,
                    None,
                )
        resolution = (
            self._resolve_function_identity(
                current, module_qn, language, lang_config, file_path
            )
            if language is not None
            else None
        )
        parent_qn = (
            resolution.qualified_name
            if resolution
            else func_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        )
        if not parent_qn or parent_qn == func_qn:
            return None
        # A C# method registers signature-suffixed (`Run(int)`), a shape
        # structural re-derivation cannot reproduce, and its parameterless
        # overload sibling exactly SHADOWS the guess. Methods register in
        # the class pass after this one, so the guess carries the parent
        # NODE's span for the deferred resolver to swap in the recorded
        # identity.
        span = (
            function_span_key(module_qn, current)
            if language in (cs.SupportedLanguage.CSHARP, cs.SupportedLanguage.CPP)
            else None
        )
        return parent_label, parent_qn, span

    def _determine_function_parent(
        self,
        func_node: Node,
        func_qn: str,
        module_qn: str,
        lang_config: LanguageSpec,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str, FunctionSpanKey | None]:
        current = func_node.parent
        if not isinstance(current, Node):
            return cs.NodeLabel.MODULE, module_qn, None

        file_path = self.module_qn_to_file_path.get(module_qn)
        while current and (
            current.type not in lang_config.module_node_types
            or (
                language == cs.SupportedLanguage.CPP
                and _is_cpp_block_declaration(current)
            )
        ):
            if language == cs.SupportedLanguage.CPP and _is_cpp_block_declaration(
                current
            ):
                current = current.parent
                continue
            if current.type in lang_config.function_node_types:
                parent = self._enclosing_function_parent(
                    current, func_qn, module_qn, lang_config, language, file_path
                )
                if parent is None:
                    break
                return parent

            current = current.parent

        # A Rust item inside `mod inner` is contained by that inline module, not
        # the file module. Its enclosing module qn is the item's OWN qn minus the
        # item segment: re-deriving the mod path with build_module_path drops the
        # class scope an inline mod under a trait/impl body carries (foo.inner vs
        # foo.T.inner), so the DEFINES edge dangles off the inline Module node,
        # which keeps that scope (issue #1018). The item qn already carries it.
        if language == cs.SupportedLanguage.RUST and rs_utils.build_module_path(
            func_node
        ):
            nested = func_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
            return cs.NodeLabel.MODULE, nested, None

        return cs.NodeLabel.MODULE, module_qn, None
