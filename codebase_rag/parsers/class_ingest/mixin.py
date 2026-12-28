from __future__ import annotations

from abc import abstractmethod
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger
from tree_sitter import Node, QueryCursor

from ... import constants as cs
from ...config import settings
from ...language_spec import LanguageSpec, module_directory_qn
from ...types_defs import (
    ASTNode,
    CppDefinitionSpan,
    CSharpCallShape,
    CSharpGenericShape,
    DeferredCppInherit,
    DeferredInherit,
    DeferredLeanInstance,
    FunctionLocation,
    FunctionLocations,
    FunctionSpanKey,
    NodeType,
    PendingTypeFact,
    PropertyDict,
    RustTraitImpl,
)
from ...utils import qn_markers
from ...utils.path_utils import cached_relative_path, cached_resolve_posix
from ..anchor_hash import anchor_hash_props
from ..constant_nodes import PendingConstantType, emit_declared_constants
from ..cpp import CppTypeInferenceEngine
from ..cpp import local_types as cpp_local_types
from ..cpp import utils as cpp_utils
from ..csharp import graph_facts as csharp_graph_facts
from ..csharp import utils as csharp_utils
from ..csharp.arity import CSharpArityIndex
from ..dart import utils as dart_utils
from ..dart.type_inference import DartTypeInferenceEngine
from ..enum_variants import emit_declared_variants, is_python_enum
from ..field_nodes import (
    PendingFieldType,
    add_callable_fields,
    cpp_callable_field_names,
    emit_declared_fields,
)
from ..go import GoTypeInferenceEngine
from ..go import interfaces as go_ifaces
from ..java import utils as java_utils
from ..js_ts import utils as js_ts_utils
from ..parameter_nodes import PendingParameterType, csharp_call_shape
from ..php import namespaces as php_namespaces
from ..php.class_names import ascii_fold as php_fold
from ..php.class_names import declared_name as php_declared_name
from ..py import (
    external_stdlib_base_method_names,
    python_star_sources,
    resolve_class_name,
    under_type_checking,
)
from ..py.class_aliases import scan_class_body_aliases
from ..rs import RustTypeInferenceEngine
from ..rs import utils as rs_utils
from ..utils import (
    decorated_start_props,
    extract_modifiers_and_decorators,
    function_span_key,
    ingest_method,
    mark_js_ts_module_private,
    module_qn_for_entity,
    record_cpp_definition_span,
    safe_decode_text,
    sorted_captures,
    written_simple_name,
)
from . import base_targets as bt
from . import cpp_modules
from . import identity as id_
from . import method_override as mo
from . import node_type as nt
from . import parent_extraction as pe
from . import relationships as rel
from .utils import csharp_has_override_modifier, find_child_by_type

if TYPE_CHECKING:
    from ...services import IngestorProtocol
    from ...types_defs import (
        DeferredParentLink,
        FunctionRegistryTrieProtocol,
        LanguageQueries,
        SimpleNameLookup,
    )
    from ..import_processor import ImportProcessor


# What a Lean `instance : C T` joins: a type class, and a structure or an
# inductive type.
_LEAN_CLASS_KINDS = frozenset({NodeType.INTERFACE})
_LEAN_INSTANCE_TYPE_KINDS = frozenset({NodeType.CLASS, NodeType.ENUM})


def _java_anonymous_base_type(method_node: Node, class_node: Node) -> str | None:
    # If `method_node` sits inside an anonymous class body between it and
    # `class_node` (`new Base(){ ... m() ... }`), return the anon class's base type
    # name (the object_creation's `type` field, generic args stripped). None when the
    # method belongs directly to the enclosing class, not an anonymous subclass.
    current = method_node.parent
    while current is not None and current is not class_node:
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


def _is_nested_inside_function(
    node: Node, class_body: Node, lang_config: LanguageSpec
) -> bool:
    current = node.parent
    while current and current is not class_body:
        if (
            current.type in lang_config.function_node_types
            and current.child_by_field_name(cs.FIELD_BODY) is not None
        ):
            return True
        current = current.parent
    return False


def _method_belongs_directly(
    method_node: Node, class_node: Node, lang_config: LanguageSpec
) -> bool:
    current = method_node.parent
    while current is not None:
        if current == class_node:
            return True
        if current.type in lang_config.class_node_types or (
            current.type in lang_config.function_node_types
            and current.child_by_field_name(cs.FIELD_BODY) is not None
        ):
            return False
        current = current.parent
    return False


def _skip_method(
    method_node: Node, class_node: Node, class_body: Node, lang_config: LanguageSpec
) -> bool:
    # Both walks below stop at a bodied function but cross a Rust const/static
    # initializer without noticing, so an item written in one inside an impl
    # was ingested as a method of that type and took its name (issue #1037).
    if lang_config.language == cs.SupportedLanguage.RUST and rs_utils.is_body_local(
        method_node
    ):
        return True
    # A Scala given can itself own methods. Disabling local defs must
    # not also attach those methods to the enclosing object.
    if settings.CAPTURE_FUNCTION_LOCAL_DEFINITIONS or lang_config.language in (
        cs.SupportedLanguage.SCALA,
        cs.SupportedLanguage.SYSTEMVERILOG,
    ):
        return not _method_belongs_directly(method_node, class_node, lang_config)
    return _is_nested_inside_function(method_node, class_body, lang_config)


class _DeferredForwardDecl(NamedTuple):
    # A C/C++ forward declaration held back until every file's real definitions
    # are registered, so we can tell an only-forward-declared type (keep it) from
    # one that also has a bodied definition elsewhere (drop the phantom).
    class_node: Node
    class_name: str
    # The namespace-qualified name (module-file prefix stripped, so `A::Foo` is
    # `A.Foo` regardless of which header declares it). Comparing on this, not the
    # bare simple name, keeps a forward-declared `B::Foo` when only `A::Foo` is
    # defined, while still matching a cross-file forward/definition of one type.
    ns_qn: str
    module_qn: str
    language: cs.SupportedLanguage
    lang_queries: LanguageQueries
    lang_config: LanguageSpec
    file_path: Path | None
    sorted_func_nodes: list[Node] | None
    func_node_starts: list[int] | None


class RustImplScope(NamedTuple):
    class_qn: str
    module_qn: str
    owner_module_qn: str
    impl_target: str


class RustWrittenPath(NamedTuple):
    # An impl block's self type as written, and the module it is read in.
    path: str
    module_qn: str


def _rust_impl_owner_module(class_node: Node, module_qn: str) -> str:
    # An impl block inside `mod inner` targets a type whose node lives
    # under the module path (proj...inner.Widget). Resolve the impl target
    # against its enclosing module so the method binds to the real type
    # node instead of a phantom under the file module.
    mod_parts = rs_utils.build_module_path(class_node)
    if not mod_parts:
        return module_qn
    return f"{module_qn}{cs.SEPARATOR_DOT}{cs.SEPARATOR_DOT.join(mod_parts)}"


def _impl_body_method_nodes(
    body_node: Node,
    lang_queries: LanguageQueries,
    sorted_func_nodes: list[Node] | None,
    func_node_starts: list[int] | None,
) -> list[Node] | None:
    # The function nodes inside an impl body: sliced from the pre-sorted
    # capture list when the caller has one, else queried directly. None when
    # the language has no function query at all.
    if sorted_func_nodes is not None and func_node_starts is not None:
        body_end = body_node.end_byte
        lo = bisect_left(func_node_starts, body_node.start_byte)
        hi = bisect_right(func_node_starts, body_end)
        return [n for n in sorted_func_nodes[lo:hi] if n.end_byte <= body_end]
    method_query = lang_queries[cs.QUERY_FUNCTIONS]
    if not method_query:
        return None
    method_captures = sorted_captures(QueryCursor(method_query), body_node)
    return method_captures.get(cs.CAPTURE_FUNCTION, [])


def _is_cpp_template_inner_specifier(
    class_node: Node, language: cs.SupportedLanguage
) -> bool:
    return (
        language == cs.SupportedLanguage.CPP
        and class_node.type in cs.CPP_TYPE_SPECIFIER_NODE_TYPES
        and class_node.parent is not None
        and class_node.parent.type == cs.CppNodeType.TEMPLATE_DECLARATION
    )


def _is_elaborated_type_use(class_node: Node, language: cs.SupportedLanguage) -> bool:
    # `struct Table *metatable;`, `f(struct stat *st)`, `sizeof(struct node)`:
    # a bodyless tag written as the type of something only names a type
    # declared elsewhere. Indexing it minted a Class nested under whatever
    # held the use (`Udata.Table`, `node.node`, libc's `stat`), and that
    # phantom could even win the field's OF_TYPE edge (issue #2615). A forward
    # declaration has no declarator and stays on the deferred path, as does a
    # bodyless typedef: `typedef struct lua_State lua_State;` is C's
    # opaque-handle idiom and may be the only declaration the type has.
    if (
        language not in cs.C_FAMILY_LANGUAGES
        or class_node.type not in cs.C_ELABORATED_TYPE_NODE_TYPES
        or class_node.child_by_field_name(cs.FIELD_BODY) is not None
        or (parent := class_node.parent) is None
        or parent.type == cs.CppNodeType.TYPE_DEFINITION
        or (written := parent.child_by_field_name(cs.FIELD_TYPE)) is None
        or written.id != class_node.id
    ):
        return False
    return (
        parent.type not in cs.C_FORWARD_DECLARING_NODE_TYPES
        or parent.child_by_field_name(cs.FIELD_DECLARATOR) is not None
    )


def _cpp_type_spec(class_node: Node) -> Node | None:
    if class_node.type != cs.CppNodeType.TEMPLATE_DECLARATION:
        return class_node
    return next(
        (
            child
            for child in class_node.children
            if child.type in cs.CPP_TYPE_SPECIFIER_NODE_TYPES
        ),
        None,
    )


def _is_bodyless_cpp_type(type_spec: Node | None) -> bool:
    return (
        type_spec is not None
        and type_spec.type in cs.CPP_TYPE_SPECIFIER_NODE_TYPES
        and type_spec.child_by_field_name(cs.FIELD_BODY) is None
    )


def _members_node(
    class_node: Node, named_type: bool, language: cs.SupportedLanguage
) -> Node | None:
    """The node a type's members stand in."""
    if language == cs.SupportedLanguage.SYSTEMVERILOG:
        # Design units and packages contain their members directly.
        return class_node
    if named_type and class_node.type == cs.TS_TYPE_ALIAS_DECLARATION:
        return class_node.child_by_field_name(cs.FIELD_VALUE)
    body = class_node.child_by_field_name(cs.FIELD_BODY)
    if body is None and class_node.type == cs.TS_DART_MIXIN_DECLARATION:
        # mixin_declaration is the one Dart type declaration whose
        # class_body is a positional child, not a `body` field; without
        # this fallback a mixin's members silently vanish.
        return find_child_by_type(class_node, cs.TS_DART_CLASS_BODY)
    return body


def _class_start_point(
    class_node: Node, language: cs.SupportedLanguage
) -> tuple[int, int]:
    if language == cs.SupportedLanguage.CSHARP:
        # Skip a leading `#if [Attr] #endif` directive so the start line is
        # the conditional attribute, not the `#if` line (matches Roslyn).
        from ..csharp import utils as csharp_utils

        return csharp_utils.definition_start_point(class_node)
    return class_node.start_point[0] + 1, class_node.start_point[1]


def _enclosing_rust_mod(module_node: Node) -> Node | None:
    enclosing_module_node = module_node.parent
    while (
        enclosing_module_node is not None
        and enclosing_module_node.type != cs.TS_RS_MOD_ITEM
    ):
        enclosing_module_node = enclosing_module_node.parent
    return enclosing_module_node


def _signatured_method_qn(
    method_node: Node, class_qn: str, language: cs.SupportedLanguage
) -> str | None:
    if language == cs.SupportedLanguage.JAVA:
        method_info = java_utils.extract_method_info(method_node)
        if method_name := method_info.get(cs.KEY_NAME):
            parameters = method_info.get(cs.KEY_PARAMETERS, [])
            param_sig = f"({','.join(parameters)})" if parameters else cs.EMPTY_PARENS
            return f"{class_qn}.{method_name}{param_sig}"
    elif language == cs.SupportedLanguage.CSHARP:
        # Give C# methods/constructors a parameter signature so
        # overloads and overloaded constructors stay distinct nodes
        # (without it two `Widget(...)` ctors collide and the second
        # gets an `@line` suffix). Zero-arg members stay bare so their
        # qn is stable and matches an unsignatured call site.
        if leaf := csharp_utils.member_qn_leaf(method_node):
            return f"{class_qn}.{leaf}"
    return None


def _python_member_aliases(
    body_node: Node, language: cs.SupportedLanguage
) -> dict[int, tuple[str, ...]]:
    # Method node id -> the other member names the class body binds it to
    # (`run = _plain`, issue #2620), so the method registers under them too.
    if language != cs.SupportedLanguage.PYTHON:
        return {}
    names: dict[int, list[str]] = {}
    for alias, methods in scan_class_body_aliases(body_node).members.items():
        for method in methods:
            names.setdefault(method.id, []).append(alias)
    return {method_id: tuple(aliases) for method_id, aliases in names.items()}


def _python_non_method_members(
    class_node: Node, language: cs.SupportedLanguage
) -> list[str]:
    # The names the class body binds to a value that is no method (`run =
    # None`): they hide a base's `run` from attribute lookup (issue #2620).
    if language != cs.SupportedLanguage.PYTHON:
        return []
    if (body := class_node.child_by_field_name(cs.FIELD_BODY)) is None:
        return []
    return sorted(scan_class_body_aliases(body).non_method)


class _MethodScope(NamedTuple):
    # The per-class context every method of one class body is ingested under.
    class_node: Node
    class_qn: str
    language: cs.SupportedLanguage
    file_path: Path | None
    module_qn: str | None


def _field_type_entry(name: str, type_name: str, guard_inner: str | None) -> str:
    # `name<TAB>type`, plus `<TAB>inner` for a Rust guard field (#3004).
    parts = (name, type_name, guard_inner) if guard_inner else (name, type_name)
    return cs.FIELD_TYPE_SEPARATOR.join(parts)


class ClassIngestMixin:
    # No __slots__: this mixin lazily creates _deferred_* registries on the
    # host instance, which requires the host to provide a __dict__.
    ingestor: IngestorProtocol
    repo_path: Path
    project_name: str
    function_registry: FunctionRegistryTrieProtocol
    simple_name_lookup: SimpleNameLookup
    module_qn_to_file_path: dict[str, Path]
    flow_capture_enabled: bool
    import_processor: ImportProcessor
    class_inheritance: dict[str, list[str]]
    class_owner_module: dict[str, str]
    dart_annotated_overrides: dict[str, list[tuple[str, str]]]
    dart_extends_type_args: dict[str, list[str]]
    dart_constructor_qns: set[str]
    dart_extension_on_types: dict[str, str]
    class_field_types: dict[str, dict[str, str]]
    cpp_callable_fields: dict[str, set[str]]
    java_anon_overrides: list[tuple[str, str, str, str]]
    csharp_methods: set[str]
    csharp_override_methods: set[str]
    csharp_override_targets: dict[str, set[str]]
    csharp_partial_groups: dict[str, list[str]]
    csharp_generic_methods: set[str]
    csharp_call_shapes: dict[str, CSharpCallShape]
    csharp_class_generic_arity: dict[str, int]
    csharp_class_owner_module: dict[str, str]
    csharp_generic_shapes: dict[str, CSharpGenericShape]
    csharp_implicit_conversions: dict[str, list[tuple[str, str]]]
    csharp_class_namespaced: dict[str, str]
    csharp_namespaced_qns: dict[str, set[str]]
    csharp_method_return_types: dict[str, tuple[str, int]]
    _csharp_partial_index: dict[str, list[str]]
    csharp_extension_methods: dict[str, list[tuple[str, str, str, int]]]
    csharp_base_kinds: dict[tuple[str, int], dict[str, str]]
    csharp_type_locations: dict[tuple[str, int], str]
    csharp_type_positions: dict[tuple[str, int, int], str]
    go_type_locations: dict[tuple[str, int, int], tuple[str, str]]
    class_field_guard_inner: dict[str, dict[str, str]]
    class_field_element_types: dict[str, dict[str, str]]
    rust_variant_payload_types: dict[str, dict[str, str]]
    method_return_types: dict[str, str]
    interface_implementers: dict[str, set[str]]
    rehydrated_interface_implementers: dict[str, set[str]]
    rust_impl_owner_module: dict[str, str]
    rehydrated_definition_paths: dict[str, str]
    go_struct_embeds: dict[str, tuple[str, ...]]
    go_interfaces: dict[str, go_ifaces.GoInterfaceDecl]
    function_locations: FunctionLocations
    cpp_definition_spans: dict[str, list[CppDefinitionSpan]]
    _deferred_forward_decls: list[_DeferredForwardDecl]
    _deferred_parent_links: list[DeferredParentLink]
    _deferred_cpp_inherits: list[DeferredCppInherit]
    _deferred_inherits: list[DeferredInherit]
    _deferred_lean_instances: list[DeferredLeanInstance]
    _rust_trait_impls: list[RustTraitImpl]
    rust_impl_method_traits: dict[str, str]
    rust_inherent_impl_methods: set[str]
    cpp_module_interfaces: set[str]
    cpp_interfaces_parsed_this_run: set[str]
    _deferred_cpp_module_impls: list[tuple[str, str]]
    declared_module_qns: set[str]
    rust_function_modules: dict[str, str]
    pending_python_properties: list[tuple[str, str, list[str], PropertyDict]]
    pending_endpoints: list[tuple[cs.NodeLabel, str, list[str], str | None]]
    pending_type_facts: list[PendingTypeFact]
    pending_parameter_types: list[PendingParameterType]
    pending_field_types: list[PendingFieldType]
    pending_constant_types: list[PendingConstantType]
    folded_overloads: dict[str, frozenset[int]]

    def _namespace_qn(self, class_qn: str, module_qn: str) -> str:
        # Strip the module-file prefix so two nodes for the same C++ type in
        # different headers share one key (`leveldb.db.x.h.leveldb.VersionSet` and
        # `...y.h.leveldb.VersionSet` both -> `leveldb.VersionSet`), while types in
        # different namespaces stay distinct.
        prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
        return class_qn[len(prefix) :] if class_qn.startswith(prefix) else class_qn

    def _namespace_qn_has_definition(self, ns_qn: str) -> bool:
        # A real definition of this namespace-qualified type is registered iff some
        # class qn ends with it (`....leveldb.VersionSet`). find_ending_with is
        # indexed by simple name, and because it is queried AFTER the registry is
        # rehydrated from the graph, it also covers definitions in files an
        # incremental run did not re-parse (issue: a forward decl must still drop
        # when its definition lives in an unchanged file).
        simple = ns_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        suffix = f"{cs.SEPARATOR_DOT}{ns_qn}"
        return any(
            qn.endswith(suffix)
            for qn in self.function_registry.find_ending_with(simple)
        )

    @abstractmethod
    def _get_docstring(
        self, node: ASTNode, language: cs.SupportedLanguage
    ) -> str | None: ...

    @abstractmethod
    def _extract_decorators(self, node: ASTNode) -> list[str]: ...

    @abstractmethod
    def _ingest_go_interface_methods(
        self,
        type_spec: Node,
        interface_qn: str,
        module_qn: str,
        file_path: Path | None,
    ) -> None: ...

    @abstractmethod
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
    ) -> None: ...

    @abstractmethod
    def _determine_function_parent(
        self,
        func_node: Node,
        func_qn: str,
        module_qn: str,
        lang_config: LanguageSpec,
        language: cs.SupportedLanguage | None = None,
    ) -> tuple[str, str, FunctionSpanKey | None]: ...

    @abstractmethod
    def _resolve_cpp_class_qn(
        self, class_name: str, module_qn: str, exclude_qn: str | None = None
    ) -> tuple[str, bool]: ...

    def _resolve_to_qn(
        self,
        name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
    ) -> str:
        # Parse time sees a partial registry, so the C# declared-form tier of
        # _resolve_class_name (a uniqueness test) is left to the deferred pass.
        return (
            self._resolve_base_name(name, module_qn, language) or f"{module_qn}.{name}"
        )

    def _parse_time_resolver(
        self, class_qn: str, module_qn: str, language: cs.SupportedLanguage
    ) -> Callable[[str, str], str]:
        """How the bases of `class_qn` are resolved while files are parsed."""
        if language != cs.SupportedLanguage.PYTHON:
            return partial(self._resolve_to_qn, language=language)
        scope = class_qn.rpartition(cs.SEPARATOR_DOT)[0]
        return partial(
            self._resolve_python_base_head,
            scope_qn=scope if scope != module_qn else None,
        )

    def _resolve_python_base_head(
        self, name: str, module_qn: str, scope_qn: str | None
    ) -> str:
        """Where the first name of a Python base leads, `module.name` when only
        the pass after parsing can say.

        A class nested in another looks its bases up in that one's body first,
        ahead of what the module binds or imports. A star import's source may
        not be parsed yet, and a base bound now is kept, so a name only a star
        can bind waits.
        """
        kinds = bt.base_target_kinds(cs.SupportedLanguage.PYTHON)
        if scope_qn is not None:
            nested = f"{scope_qn}{cs.SEPARATOR_DOT}{name}"
            if self.function_registry.get(nested) in kinds:
                return nested
        import_map = self.import_processor.import_mapping.get(module_qn)
        if import_map and name in import_map:
            return import_map[name]
        if not import_map or python_star_sources(module_qn, self.import_processor):
            return f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        return self._resolve_to_qn(name, module_qn, cs.SupportedLanguage.PYTHON)

    def _resolve_base_name(
        self, name: str, module_qn: str, language: cs.SupportedLanguage | None
    ) -> str | None:
        # A deferred base resolves after every file is read, when no file's
        # language holds: its simple name must still reach none of another
        # family's types (issue #4316).
        with (
            self.function_registry.in_language(language) if language else nullcontext()
        ):
            return resolve_class_name(
                name,
                module_qn,
                self.import_processor,
                self.function_registry,
                kinds=bt.base_target_kinds(language),
            )

    def _resolve_rust_trait_qn(
        self, path: str, name: str, module_qn: str
    ) -> tuple[str, str | None]:
        """Qn for the trait an `impl ... for Type` block names, and a fallback.

        Resolving the SIMPLE name alone ends in a project-wide sweep that any
        same-named trait can answer, so `impl crate::z::Base for S` recorded
        `a.Base` (issue #1080). The written path outranks the sweep wherever
        it says where to look: a crate-relative head names a first-party
        module outright, and a head the toolchain or the manifest speaks for
        names another crate's trait, which no first-party sweep may answer
        for however the spelling collides.

        The crate-relative answer carries the name-anchored one as a
        fallback, since `crate::Base` for a re-exported trait names the entry
        module while the trait registers where it is declared.
        """
        head, _, tail = path.partition(cs.SEPARATOR_DOUBLE_COLON)
        anchored = self._resolve_to_qn(name, module_qn, cs.SupportedLanguage.RUST)
        if not tail:
            return anchored, None
        if head in (cs.RUST_CRATE_KEYWORD, cs.KEYWORD_SELF, cs.KEYWORD_SUPER):
            rewritten = self.import_processor._rewrite_rust_local_use_path(
                path, module_qn
            )
            if rewritten == cs.RUST_UNRESOLVABLE_QN:
                # The trait path traverses an unrepresentable #[path] module:
                # it has no referent. Surface the sentinel so the caller drops
                # the relationship entirely, rather than the name-anchored qn,
                # which would rebind to a same-named trait shadow (issue #1082).
                return cs.RUST_UNRESOLVABLE_QN, None
            return (rewritten, anchored) if rewritten != path else (anchored, None)
        # The head is itself a name a `use` may have bound (`use std::io;`
        # then `impl io::Read`), and only the expanded crate says who speaks
        # for the trait.
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        expanded = f"{import_map.get(head, head)}{cs.SEPARATOR_DOUBLE_COLON}{tail}"
        if expanded.startswith(f"{self.project_name}{cs.SEPARATOR_DOT}"):
            # A `use` of a first-party module, already rewritten to its qn:
            # the binding says which module the head means, so the path is
            # every bit as exact as the crate-relative spelling above.
            return (
                expanded.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT),
                anchored,
            )
        crate = expanded.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
        if crate in cs.RS_STDLIB_CRATES or (
            self.import_processor.rust_head_is_external_dep(crate, module_qn)
        ):
            return expanded, None
        return anchored, None

    def _ingest_cpp_module_declarations(
        self,
        root_node: Node,
        module_qn: str,
        file_path: Path,
    ) -> None:
        before = set(self.cpp_module_interfaces)
        cpp_modules.ingest_cpp_module_declarations(
            root_node,
            module_qn,
            file_path,
            self.repo_path,
            self.project_name,
            self.ingestor,
            self.cpp_module_interfaces,
            self._deferred_cpp_module_impls,
        )
        # Remember what this parse added, so rehydration can rebuild the
        # graph-derived entries without dropping an interface whose node
        # write has not been flushed yet.
        self.cpp_interfaces_parsed_this_run |= self.cpp_module_interfaces - before

    def resolve_deferred_cpp_module_impls(self) -> int:
        """Emit ModuleImplementation IMPLEMENTS edges for interfaces that exist.

        An implementation unit (`module X;`) whose interface (`export module
        X;`) lives in no parsed file has nothing real to point at; emitting
        the edge anyway would mint a phantom the database drops.
        """
        deferred = self._deferred_cpp_module_impls
        if not deferred:
            return 0
        self._deferred_cpp_module_impls = []
        emitted = 0
        for impl_qn, interface_qn in deferred:
            if interface_qn not in self.cpp_module_interfaces:
                continue
            self.ingestor.ensure_relationship_batch(
                (cs.NodeLabel.MODULE_IMPLEMENTATION, cs.KEY_QUALIFIED_NAME, impl_qn),
                cs.RelationshipType.IMPLEMENTS,
                (cs.NodeLabel.MODULE_INTERFACE, cs.KEY_QUALIFIED_NAME, interface_qn),
            )
            emitted += 1
        return emitted

    def _find_cpp_exported_classes(self, root_node: Node) -> list[Node]:
        return cpp_modules.find_cpp_exported_classes(root_node)

    def _ingest_classes_and_methods(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        combined_captures: dict[str, list] | None = None,
    ) -> None:
        lang_queries = queries[language]
        lang_config: LanguageSpec = lang_queries[cs.QUERY_CONFIG]

        if combined_captures is not None:
            class_nodes = list(combined_captures.get(cs.CAPTURE_CLASS, []))
        else:
            if not (query := lang_queries[cs.QUERY_CLASSES]):
                return
            cursor = QueryCursor(query)
            captures = sorted_captures(cursor, root_node)
            class_nodes = captures.get(cs.CAPTURE_CLASS, [])

        if language == cs.SupportedLanguage.CPP:
            class_nodes.extend(self._find_cpp_exported_classes(root_node))

        file_path = self.module_qn_to_file_path.get(module_qn)

        sorted_func_nodes: list[Node] | None = None
        func_node_starts: list[int] | None = None
        if combined_captures is not None and cs.CAPTURE_FUNCTION in combined_captures:
            sorted_func_nodes = combined_captures[cs.CAPTURE_FUNCTION]
            func_node_starts = [n.start_byte for n in sorted_func_nodes]

        for class_node in class_nodes:
            self._process_class_node(
                class_node,
                module_qn,
                language,
                lang_queries,
                lang_config,
                file_path,
                sorted_func_nodes=sorted_func_nodes,
                func_node_starts=func_node_starts,
            )

    def _ingest_inline_modules(
        self,
        root_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        combined_captures: dict[str, list] | None = None,
    ) -> None:
        # Runs before the file's function and class passes: an item inside a
        # bodied `mod` buffers its DEFINES from that mod's Module node, and
        # when a batch flush fell between the item and the node (buffered
        # last) the edge's MATCH found no source and the row was dropped,
        # leaving the item outside every deletion walk (issue #3000).
        lang_queries = queries[language]
        if combined_captures is not None:
            module_nodes = combined_captures.get(cs.ONEOF_MODULE, [])
        else:
            if not (query := lang_queries[cs.QUERY_CLASSES]):
                return
            module_nodes = sorted_captures(QueryCursor(query), root_node).get(
                cs.ONEOF_MODULE, []
            )
        if module_nodes:
            self._process_inline_modules(
                module_nodes, module_qn, lang_queries[cs.QUERY_CONFIG]
            )

    def _reserve_python_class_qns(
        self,
        combined_captures: dict[str, list] | None,
        module_qn: str,
        lang_config: LanguageSpec,
        file_path: Path | None,
    ) -> None:
        # A file's functions and methods register before its classes, so a
        # `def Tool` shim written below `class Tool` took the plain name the
        # class is owed as the first definition (issue #2621). Only a class
        # sharing its name with a def can lose it, which spares every other
        # class a second identity pass (and a second truncated-name warning).
        reservations: dict[str, tuple[int, int]] = {}
        captures = combined_captures or {}
        def_names = {
            safe_decode_text(func_node.child_by_field_name(cs.FIELD_NAME))
            for func_node in captures.get(cs.CAPTURE_FUNCTION, [])
        }
        for class_node in captures.get(cs.CAPTURE_CLASS, []):
            name = safe_decode_text(class_node.child_by_field_name(cs.FIELD_NAME))
            if name is None or name not in def_names:
                continue
            identity = id_.resolve_class_identity(
                class_node,
                module_qn,
                cs.SupportedLanguage.PYTHON,
                lang_config,
                file_path,
            )
            if identity is None:
                continue
            class_qn = identity[0]
            start = _class_start_point(class_node, cs.SupportedLanguage.PYTHON)
            reservations[class_qn] = min(reservations.get(class_qn, start), start)
        self.function_registry.reserve_qns(reservations)

    def resolve_deferred_forward_declarations(self) -> int:
        # Run after every file's definitions are registered. A deferred forward
        # declaration whose class name already produced a real node is a phantom
        # (the bodied definition exists) -> drop it. Otherwise it is the only
        # representation of the type -> register it now. Deterministic: the
        # deferred list is in file (sorted) order, and the first surviving forward
        # declaration of an only-declared type claims the name for the rest.
        deferred = getattr(self, "_deferred_forward_decls", None)
        if not deferred:
            return 0
        self._deferred_forward_decls = []
        registered = 0
        for entry in deferred:
            # Drop the forward declaration only when a real definition of the SAME
            # namespace-qualified type exists (not merely the same simple name in
            # another namespace). Otherwise it is the type's only node -> keep it.
            if self._namespace_qn_has_definition(entry.ns_qn):
                continue
            with self.function_registry.in_language(entry.language):
                self._process_class_node(
                    entry.class_node,
                    entry.module_qn,
                    entry.language,
                    entry.lang_queries,
                    entry.lang_config,
                    entry.file_path,
                    sorted_func_nodes=entry.sorted_func_nodes,
                    func_node_starts=entry.func_node_starts,
                    allow_defer=False,
                )
            registered += 1
        return registered

    def resolve_deferred_cpp_inherits(self) -> int:
        """Emit C++ INHERITS edges now that every class is registered.

        A base written in another header resolves scope-first across all
        parsed files (the same lookup out-of-class methods use); a base that
        resolves nowhere emits no edge, because the module-anchored guess is a
        phantom endpoint the database silently drops anyway. Resolved qns
        replace the guesses in class_inheritance in place so Pass-3 method
        resolution and override detection walk the real hierarchy.
        """
        deferred = self._deferred_cpp_inherits
        if not deferred:
            return 0
        self._deferred_cpp_inherits = []
        emitted = 0
        for entry in deferred:
            parent_qn = self._resolve_cpp_base_qn(entry)
            if parent_qn is None:
                module_qn = module_qn_for_entity(
                    entry.child_qn, self.module_qn_to_file_path
                )
                if module_qn is not None:
                    self.import_processor.note_unresolved(
                        module_qn, written_simple_name(entry.base_name)
                    )
                continue
            bases = self.class_inheritance.get(entry.child_qn)
            if bases is not None and entry.base_index < len(bases):
                bases[entry.base_index] = parent_qn
            rel.create_inheritance_relationship(
                entry.child_label,
                entry.child_qn,
                parent_qn,
                self.function_registry,
                self.ingestor,
                entry.base_index,
                site_props=rel.site_properties(entry.site),
            )
            emitted += 1
        return emitted

    def _resolve_cpp_base_qn(self, entry: DeferredCppInherit) -> str | None:
        normalized = entry.base_name.replace(
            cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT
        )
        # Scope-first (see resolve_deferred_cpp_methods): the enclosing
        # namespaces distinguish same-leaf classes. The child itself is
        # excluded so `class Type : public other::Type` never self-inherits.
        candidates = [normalized]
        if entry.namespace_path:
            candidates.insert(
                0, f"{entry.namespace_path}{cs.SEPARATOR_DOT}{normalized}"
            )
        module = module_qn_for_entity(entry.child_qn, self.module_qn_to_file_path)
        for candidate in candidates:
            parent_qn, resolved = self._resolve_cpp_class_qn(
                candidate, module or "", exclude_qn=entry.child_qn
            )
            if resolved:
                return parent_qn
        # The guess strips a qualified base (`other::Type`) to its leaf, so
        # it can collide with the CHILD's own qn when the base is
        # unresolvable; a self-INHERITS is never real.
        if (
            entry.guess_qn != entry.child_qn
            and self.function_registry.get(entry.guess_qn) is not None
        ):
            return entry.guess_qn
        return None

    def _checker_bases(self, entry: DeferredInherit) -> list[tuple[str, bool]]:
        """What the TypeScript compiler says a base is; empty when it was not
        asked or does not know."""
        if entry.language not in cs.JS_TS_LANGUAGES:
            return []
        parents = self.import_processor.ts_bindings.bases(entry)
        if parents is None:
            return []
        # A library base keeps the canonical external name even
        # when a project type happens to share its spelling.
        return parents or [self._externalize_deferred(entry)]

    def _externalize_deferred(self, entry: DeferredInherit) -> tuple[str, bool]:
        raw = entry.parent_qn.removeprefix(f"{entry.module_qn}{cs.SEPARATOR_DOT}")
        return self._externalize_written_base(raw, entry.language)

    def resolve_deferred_inherits(self) -> int:
        """Emit non-C++ INHERITS/IMPLEMENTS edges now that every class is registered.

        A parent in a file parsed later resolves against the full registry; a
        parent that resolves nowhere (java.lang.Exception, Rust Send/Sync)
        emits no edge, because the module-anchored guess is a phantom endpoint
        the database silently drops anyway. Resolved base qns replace the
        guesses in class_inheritance in place so Pass-3 method resolution and
        override detection walk the real hierarchy. A C# base is looked up by
        scope first (its namespace, the enclosing ones, then `using`s); one no
        scope reaches falls to the name search and its edge is marked
        heuristic (issue #2534).
        """
        deferred = self._deferred_inherits
        self._deferred_inherits = []
        emitted = 0
        # `implements` targets never enter class_inheritance, so the override
        # ancestry walk needs the resolved first-party IMPLEMENTS parents
        # collected here or a registered interface's method is wrongly rooted.
        dart_implements: dict[str, list[str]] = {}
        for entry in deferred:
            child_type = self._deferred_child_label(entry)
            if child_type is None:
                continue
            # Scope first (issue #2534); a base no scope reaches falls to the
            # name search, whose `PB`/`PB<T>` pick the written arity settles
            # (issue #2579).
            parents = self._checker_bases(entry)
            for parent in parents:
                self._emit_resolved_inherit(
                    entry, child_type, parent, False, dart_implements
                )
            if parents:
                emitted += len(parents)
                continue
            scoped = self._resolve_csharp_scoped_base(entry)
            resolved = (
                (scoped, False)
                if scoped is not None
                else self._csharp_base_by_arity(
                    entry, self._resolve_deferred_parent_qn(entry)
                )
            )
            is_dart = entry.language == cs.SupportedLanguage.DART
            if resolved is None or resolved[1]:
                # Resolved nowhere, or to a node outside the index: the file
                # defining this base may be added later (issue #1568).
                self.import_processor.note_unresolved(
                    entry.module_qn, written_simple_name(entry.parent_qn)
                )
            if resolved is None:
                continue
            # A C# base no scope or `using` reaches, bound anyway by a
            # project-wide name match, is a guess; say so on the edge. A Lean
            # base's `written_ref` is the names its own scope gives it.
            heuristic = (
                entry.language == cs.SupportedLanguage.CSHARP
                and scoped is None
                and entry.written_ref is not None
                and not resolved[1]
            )
            self._emit_resolved_inherit(
                entry, child_type, resolved, is_dart, dart_implements, heuristic
            )
            emitted += 1
        self._flag_dart_external_overrides(dart_implements)
        self._flag_rust_external_trait_overrides()
        return emitted + self._resolve_lean_instances()

    def _deferred_child_label(self, entry: DeferredInherit) -> str | None:
        held = self.function_registry.get(entry.child_qn)
        if held is None:
            return None
        # Where a TS type shares its name with a value (issue #2520) the
        # registry holds the value's kind for both, so the label the child was
        # declared with decides which of the two nodes the edge leaves.
        if (
            entry.child_label is not None
            and self.function_registry.type_kind(entry.child_qn) != held
        ):
            return entry.child_label
        return str(held)

    def _flag_rust_external_trait_overrides(self) -> None:
        # A method in an `impl <ExternalTrait> for Type` block is only ever
        # invoked through that trait's dispatch, by code the graph does not
        # hold: the stdlib calls io::Read::read, serde calls its Visitor
        # methods, the log facade calls Log::log. No first-party edge can
        # prove it live, so it roots the dead-code walk (issue #1048).
        impls = self._rust_trait_impls
        self._rust_trait_impls = []
        for impl in impls:
            if not self._rust_trait_is_external(impl):
                # First-party instead: bind its methods to the trait THIS block
                # names, so the override pass stops deriving the parent from the
                # method's qualified name (issue #1076).
                self._record_rust_impl_method_traits(impl)
                continue
            for method_qn in impl.method_qns:
                self.ingestor.ensure_node_batch(
                    cs.NodeLabel.METHOD,
                    {
                        cs.KEY_QUALIFIED_NAME: method_qn,
                        cs.KEY_OVERRIDES_EXTERNAL: True,
                    },
                )

    def _record_rust_impl_method_traits(self, impl: RustTraitImpl) -> None:
        # Only a REGISTERED trait: the override edge needs a real endpoint, and
        # a spelling that resolves nowhere leaves the generic ancestry walk as
        # the better guess.
        resolved = self._resolve_deferred_parent_qn(impl.entry)
        if resolved is None or resolved[1]:
            return
        trait_qn = resolved[0]
        if self.function_registry.get(trait_qn) != NodeType.INTERFACE:
            return
        for method_qn in impl.method_qns:
            self.rust_impl_method_traits[method_qn] = trait_qn

    def _rust_trait_is_external(self, impl: RustTraitImpl) -> bool:
        # Only POSITIVE evidence roots: the crate the trait is written under
        # must be the toolchain or a manifest-proven external dependency. An
        # unresolved head alone means nothing (a workspace sibling reached by
        # its crate name, `use grep_searcher::Sink`, resolves through a layout
        # the import half may not cover), and rooting on it would hide a
        # genuinely dead first-party trait impl for good.
        module_qn = impl.entry.module_qn
        resolved = self._resolve_deferred_parent_qn(impl.entry)
        if (
            resolved is not None
            and not resolved[1]
            and self.function_registry.get(resolved[0]) == NodeType.INTERFACE
        ):
            # A registered first-party TRAIT dispatches through OVERRIDES
            # liveness, which already covers its impls. The node kind has to
            # be checked: parent resolution ends in a project-wide simple-name
            # sweep, so a struct the project happens to call `Default` answers
            # for the prelude trait and would silence every `impl Default`.
            return False
        head, scoped = self._rust_trait_head(impl.spelling, module_qn)
        if self.import_processor.rust_head_is_repo_crate(head):
            # The crate is indexed here whatever the manifest says about
            # fetching it, so its traits are first-party.
            return False
        if (
            head in cs.RS_STDLIB_CRATES
            or self.import_processor.rust_head_is_external_dep(head, module_qn)
        ):
            return True
        # A bare name with no import and no first-party declaration is in
        # scope only because the prelude put it there.
        return not scoped and head in cs.RS_PRELUDE_TRAITS

    def _rust_trait_head(self, spelling: str, module_qn: str) -> tuple[str, bool]:
        """The crate the written trait path speaks for, and whether it is scoped.

        The written head is itself an imported name whenever the module said
        so: `use std::io;` then `impl io::Read` (Rust's usual spelling for a
        stdlib trait) writes the head `io`, which speaks for `std`. Only a
        head no `use` mentions stands for itself, and a bare one of those is
        unscoped: nothing but the prelude can have put it in scope.
        """
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        head = spelling.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
        if (target := import_map.get(head)) is not None:
            return target.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0], True
        return head, cs.SEPARATOR_DOUBLE_COLON in spelling

    def _flag_dart_external_overrides(
        self,
        implements_map: dict[str, list[str]],
    ) -> None:
        # Every Dart class ultimately extends Object, so an @override whose
        # name NO registered ancestor defines can only target external code:
        # a framework base (direct or through any chain of first-party
        # classes), an implemented external interface, or Object itself
        # (toString/hashCode/operator==, invoked by interpolation and
        # collections). Those methods root the dead-code walk; a name a
        # registered ancestor defines resolves via OVERRIDES edges and must
        # stay an ordinary candidate. Runs here because ancestry is only
        # known after every class is registered; the partial row MERGEs into
        # the node ingested during Pass 2.
        for child_qn, methods in self.dart_annotated_overrides.items():
            for method_qn, method_name in methods:
                if self._registered_ancestor_defines(
                    child_qn, method_name, implements_map
                ):
                    continue
                self.ingestor.ensure_node_batch(
                    cs.NodeLabel.METHOD,
                    {
                        cs.KEY_QUALIFIED_NAME: method_qn,
                        cs.KEY_OVERRIDES_EXTERNAL: True,
                    },
                )

    def _registered_ancestor_defines(
        self,
        class_qn: str,
        name: str,
        implements_map: dict[str, list[str]],
    ) -> bool:
        seen: set[str] = set()
        stack = list(self.class_inheritance.get(class_qn, []))
        stack.extend(implements_map.get(class_qn, []))
        while stack:
            ancestor = stack.pop()
            if ancestor in seen:
                continue
            seen.add(ancestor)
            if self.function_registry.get(ancestor) is None:
                continue
            if (
                self.function_registry.get(f"{ancestor}{cs.SEPARATOR_DOT}{name}")
                is not None
            ):
                return True
            stack.extend(self.class_inheritance.get(ancestor, []))
            stack.extend(implements_map.get(ancestor, []))
        return False

    def _resolve_csharp_scoped_base(self, entry: DeferredInherit) -> str | None:
        if entry.language != cs.SupportedLanguage.CSHARP or entry.written_ref is None:
            return None
        return bt.resolve_csharp_scoped_base(
            entry.written_ref,
            entry.child_qn,
            self.csharp_class_namespaced.get(entry.child_qn),
            self.import_processor.import_mapping.get(entry.module_qn, {}),
            bt.CSharpTypeIndex(
                self.function_registry,
                self.csharp_namespaced_qns,
                self.csharp_class_generic_arity,
                self.csharp_partial_groups,
            ),
        )

    def _rust_reexport_target(self, entry: DeferredInherit) -> str | None:
        """Where a `pub use` in the named module declares the parent.

        `crate::Base` is a legal path for a trait the crate root re-exports,
        and it is exact, but the trait registers where it is DECLARED. The
        binding says where that is, so the written path still decides and no
        project-wide sweep of the simple name has to (issue #1080). Only a
        registered target answers: a re-export OUT of the project resolves
        nowhere first-party, and guessing there would bind a decoy. A facade
        module that re-exports what it was itself given is the usual reason
        the crate root can name the trait at all, so the chain is followed to
        its end rather than one hop.
        """
        if entry.language != cs.SupportedLanguage.RUST:
            return None
        qn = entry.parent_qn
        seen = {qn}
        while True:
            owner, _, item = qn.rpartition(cs.SEPARATOR_DOT)
            bound = self.import_processor.import_mapping.get(owner, {}).get(item)
            if not bound:
                return None
            qn = (
                bound
                if bound.startswith(f"{self.project_name}{cs.SEPARATOR_DOT}")
                else self.import_processor._rust_resolve_relative(
                    owner, bound.split(cs.SEPARATOR_DOUBLE_COLON), owner
                )
            )
            if qn in seen:
                # Two modules re-exporting each other's name never declare it.
                return None
            seen.add(qn)
            if self.function_registry.get(qn) in bt.base_target_kinds(entry.language):
                return qn

    def _js_reexport_target(self, entry: DeferredInherit) -> str | None:
        """The class a JS/TS base reaches through its module's exports.

        `export { Animal as AnimalBase }` publishes the class under a name
        nothing is registered under, so `extends AnimalBase` imported from
        that module names `base.AnimalBase` (issue #2894). The export table
        says which binding the name stands for, through any barrels that
        rename it again; only what a class can extend (a type, or in JS a
        constructor function) is a base at the end.
        """
        if entry.language not in cs.JS_TS_LANGUAGES:
            return None
        # A whole-module require names the module. Its final assignment to
        # module.exports can be the constructor itself (#3097).
        parent = (
            self.import_processor.follow_js_whole_export(
                entry.parent_qn, self.module_qn_to_file_path, self.function_registry
            )
            or entry.parent_qn
        )
        written = entry.written_ref or ""
        head = written.partition(cs.SEPARATOR_DOT)[0]
        is_member = bool(
            head
            and (
                self.import_processor.is_js_member_import(entry.module_qn, head)
                or (
                    cs.SEPARATOR_DOT in written
                    and self.import_processor.binds_js_whole_module(
                        entry.module_qn, head
                    )
                )
            )
        )
        followed = self.import_processor.follow_js_reexports(
            parent,
            self.module_qn_to_file_path,
            self.function_registry,
            member=is_member,
        )
        # A subclass may take the base's declared name (hono's `Hono extends
        # HonoBase`); a chain ending on the child itself names no base.
        if followed != entry.child_qn and self.function_registry.get(
            followed
        ) in bt.base_target_kinds(entry.language):
            return followed
        return None

    def _js_visible_base(self, entry: DeferredInherit) -> str | None:
        """The registered base as the child's module sees it: in JS/TS one
        another module keeps to itself is a base only under what that module
        publishes (`Object.assign(module.exports, { Base })` marks no class
        exported)."""
        parent = entry.parent_qn
        if (
            entry.language not in cs.JS_TS_LANGUAGES
            or not self.function_registry.is_module_private(parent)
            or module_qn_for_entity(parent, self.module_qn_to_file_path)
            == entry.module_qn
        ):
            return parent
        published = self.import_processor.follow_js_reexports(
            parent,
            self.module_qn_to_file_path,
            self.function_registry,
            require_exported=True,
        )
        kinds = bt.base_target_kinds(entry.language)
        return published if self.function_registry.get(published) in kinds else None

    def _compiler_base(self, entry: DeferredInherit) -> tuple[str, bool] | None:
        """The base a compiler frontend names, None when none was asked."""
        imports = self.import_processor
        if entry.language == cs.SupportedLanguage.RUST:
            trait = imports.rust_scip.trait(entry)
            return (trait, False) if trait else None
        if entry.language == cs.SupportedLanguage.DART:
            parents = imports.dart_analyzer.bases(entry)
        elif entry.language == cs.SupportedLanguage.SCALA:
            parents = imports.scala_semanticdb.bases(entry)
        else:
            return None
        if parents is None:
            return None
        return parents[0] if parents else self._externalize_deferred(entry)

    def _resolve_deferred_parent_qn(
        self, entry: DeferredInherit
    ) -> tuple[str, bool] | None:
        """Resolve a deferred parent to (qn, is_external), or None for no edge.

        First-party wins; a qn outside the project prefix is positive external
        knowledge (import-mapped or ::-qualified) and keeps its edge onto an
        ExternalModule node. A project-prefixed qn that is not a real class
        may still name one through a src-root layout (setup.py maps src/ to
        the distribution name), recovered by a unique whole-segment suffix
        match. A module-anchored guess that re-resolves nowhere externalizes
        its WRITTEN name (canonicalized for JS globals and java.lang): a base
        name resolving to no indexed class is by construction defined outside
        the indexed tree, and dropping it would lose a syntactic inheritance
        fact the source declares.
        """
        if (known := self._compiler_base(entry)) is not None:
            return known
        if entry.language == cs.SupportedLanguage.PHP:
            return self._resolve_php_base(entry)
        if entry.language == cs.SupportedLanguage.LEAN:
            return self._resolve_lean_base(entry)
        if entry.parent_qn == entry.child_qn:
            return self._resolve_self_edge_parent(entry)
        # Only a type declaration is a base: a registered member of the same
        # name (a C# property, a method) is not, however it was reached.
        target_kinds = bt.base_target_kinds(entry.language)
        if entry.language == cs.SupportedLanguage.SCALA and (
            imported := self._scala_imported_base(entry)
        ):
            # Ahead of the registry check: parse time bound the base by name
            # alone when only a package block imports it, and a sibling
            # block's same-named class can be what that found.
            return imported, False
        if self.function_registry.get(entry.parent_qn) in target_kinds:
            base = self._js_visible_base(entry)
            return (base, False) if base is not None else None
        followed = self._rust_reexport_target(entry) or self._js_reexport_target(entry)
        if followed is not None:
            return followed, False
        if entry.alt_parent_qn is not None:
            # The written path was exact and still landed on nothing, which a
            # re-export does: `crate::Base` names the entry module while the
            # trait registers where it is declared. The second spelling gets
            # the whole chain, not just the registry probe above.
            return self._resolve_deferred_parent_qn(
                entry._replace(parent_qn=entry.alt_parent_qn, alt_parent_qn=None)
            )
        project_prefix = f"{self.project_name}{cs.SEPARATOR_DOT}"
        if not entry.parent_qn.startswith(project_prefix):
            external = entry.parent_qn.replace(
                cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT
            )
            return external, True
        prefix = f"{entry.module_qn}{cs.SEPARATOR_DOT}"
        if not entry.parent_qn.startswith(prefix):
            return self._resolve_unanchored_project_parent(entry, project_prefix)
        # The module-anchored fallback shape carries the raw written name
        # as the remainder after the module qn.
        return self._resolve_written_base(entry.parent_qn[len(prefix) :], entry)

    def _resolve_written_base(
        self, raw_name: str, entry: DeferredInherit
    ) -> tuple[str, bool]:
        if (bound := self._js_ts_namespace_member(raw_name, entry)) is not None:
            return bound, False
        resolved = self._resolve_class_name(raw_name, entry.module_qn, entry.language)
        if (
            resolved is not None
            # A simple-name sweep can land on the child itself; a
            # self-INHERITS is never real.
            and resolved != entry.child_qn
            and self.function_registry.get(resolved)
            in bt.base_target_kinds(entry.language)
        ):
            return resolved, False
        return self._externalize_written_base(raw_name, entry.language)

    def _scala_imported_base(self, entry: DeferredInherit) -> str | None:
        imported = self.import_processor.scala_base_qn(
            entry.module_qn, entry.child_qn, entry.parent_qn, entry.base_index
        )
        if imported is None:
            return None
        kinds = bt.base_target_kinds(entry.language)
        return imported if self.function_registry.get(imported) in kinds else None

    def _resolve_php_base(self, entry: DeferredInherit) -> tuple[str, bool] | None:
        # A PHP namespace is independent of the file path. The namespace
        # index includes interfaces and traits and is restored on sync.
        name = entry.parent_qn
        if entry.site and (
            names := self.import_processor.php_names.get(
                (entry.module_qn, entry.site[0], entry.site[1])
            )
        ):
            name = names[0]
        self.import_processor.note_unresolved(
            entry.module_qn, php_declared_name(tuple(name.split(cs.SEPARATOR_DOT)))
        )
        key = php_fold(name)
        candidates = [
            qn
            for qn in self.import_processor.php_class_index.get(key, ())
            if self.function_registry.get(qn) in bt.base_target_kinds(entry.language)
        ]
        if len(candidates) > 1 and cs.SEPARATOR_DOT not in key:
            # Separate scripts can each define their own global base.
            # As for `new`, prefer the declaration in the caller's file.
            candidates = [
                qn
                for qn in candidates
                if self.import_processor.php_class_module.get(qn) == entry.module_qn
            ]
        if len(candidates) != 1:
            return name, True
        (target,) = candidates
        return None if target == entry.child_qn else (target, False)

    def _resolve_lean_base(self, entry: DeferredInherit) -> tuple[str, bool] | None:
        """A Lean base by scope: the first of the names it can stand for
        that the project declares as a type, other than the child itself.
        One the project does not declare is external under the name as
        written; one it declares twice with nothing to choose between
        them, or only as the child itself, gets no edge."""
        if entry.written_ref is None:
            return None
        written, *candidates = entry.written_ref.split(cs.LEAN_CANDIDATE_SEPARATOR)
        names = self.import_processor.lean_names
        kinds = bt.base_target_kinds(entry.language)
        found = names.find(candidates, entry.module_qn, kinds, excluding=entry.child_qn)
        if found.qualified_name is not None:
            return found.qualified_name, False
        if found.declared:
            return None
        return self._externalize_written_base(written, entry.language)

    def _resolve_lean_instances(self) -> int:
        """`T IMPLEMENTS C` for each Lean `instance : C T` whose class and
        type are both the project's.

        Recorded only by an instance written in the file that declares the
        type or the class: the edge joins those two nodes, so it goes when
        either file is re-parsed, which a third file's change could not
        make happen."""
        deferred = self._deferred_lean_instances
        self._deferred_lean_instances = []
        names = self.import_processor.lean_names
        emitted = 0
        for entry in deferred:
            class_qn = names.resolve(
                entry.class_candidates, entry.module_qn, _LEAN_CLASS_KINDS
            )
            type_qn = names.resolve(
                entry.type_candidates, entry.module_qn, _LEAN_INSTANCE_TYPE_KINDS
            )
            if class_qn is None or type_qn is None:
                continue
            if entry.module_qn not in (
                names.declaring_module(class_qn),
                names.declaring_module(type_qn),
            ):
                continue
            rel.create_implements_relationship(
                str(self.function_registry[type_qn]),
                type_qn,
                class_qn,
                self.ingestor,
                interface_label=cs.NodeLabel.INTERFACE.value,
            )
            self.interface_implementers.setdefault(class_qn, set()).add(type_qn)
            emitted += 1
        return emitted

    def _js_ts_namespace_member(
        self, raw_name: str, entry: DeferredInherit
    ) -> str | None:
        # `implements r.Plain` or `extends r.Base` after `import * as r from
        # './router'` (issue #2560): the head is an import binding, so the
        # member is declared in the module it names, which outranks the name
        # sweep below. Only a registered type answers. A head bound outside
        # the project (`React` from a default import is `react.default`)
        # registers nothing, so `React.Component` keeps the written name it is
        # externalized under, which React dead-code rooting matches on.
        if entry.language not in cs.JS_TS_LANGUAGES:
            return None
        candidate = pe.js_ts_namespace_member_qn(
            raw_name, self.import_processor.import_mapping.get(entry.module_qn, {})
        )
        if candidate is None:
            return None
        # `r` is often a barrel (`export { Router } from './router'`): the
        # member is what the barrel EXPORTS under that name, followed on to
        # its declaring module. A name the barrel only imports for its own
        # use is no member: tsc rejects `implements r.Router` then.
        head = raw_name.partition(cs.SEPARATOR_DOT)[0]
        is_member = self.import_processor.is_js_member_import(
            entry.module_qn, head
        ) or self.import_processor.binds_js_whole_module(entry.module_qn, head)
        member = self.import_processor.follow_js_reexports(
            candidate,
            self.module_qn_to_file_path,
            self.function_registry,
            member=is_member,
        )
        if (
            member == entry.child_qn
            or self.function_registry.get(member)
            not in bt.base_target_kinds(entry.language)
            # The module's own declaration is a member only when exported.
            or (
                member == candidate and self.function_registry.is_module_private(member)
            )
        ):
            return None
        return member

    def _resolve_self_edge_parent(
        self, entry: DeferredInherit
    ) -> tuple[str, bool] | None:
        # Parse-time resolution can land on the child ITSELF. A
        # self-edge is never real. In C# the written base can be an
        # ARITY sibling (`class Foo : Foo<object>`, a different type
        # sharing the simple name); recover it before falling back.
        # Otherwise the written base must refer to a SHADOWED outer name
        # (thrift's `pub enum Error` implementing the std `Error` trait):
        # when the module-anchored remainder is a bare single segment it
        # IS the written name and externalizes. A dotted remainder (a
        # nested child like SimpleHashMap.Entry) was never written as
        # such; derivation would be a lie, so no edge.
        if (sibling := self._csharp_arity_sibling(entry)) is not None:
            return sibling, False
        self_prefix = f"{entry.module_qn}{cs.SEPARATOR_DOT}"
        if entry.parent_qn.startswith(self_prefix):
            raw = entry.parent_qn[len(self_prefix) :]
            if raw and cs.SEPARATOR_DOT not in raw:
                return self._externalize_written_base(raw, entry.language)
        return None

    def _resolve_unanchored_project_parent(
        self, entry: DeferredInherit, project_prefix: str
    ) -> tuple[str, bool] | None:
        # Project-prefixed but not module-anchored: an import-mapped
        # qn whose written path skips real directories (thrift's
        # setup.py maps lib/py/src -> package `thrift`, so the import
        # says thrift.Thrift while the class qn says
        # thrift.src.Thrift). A UNIQUE whole-segment suffix match
        # recovers the real node; ambiguity means no edge.
        tail = entry.parent_qn[len(project_prefix) :]
        simple = tail.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        suffix = f"{cs.SEPARATOR_DOT}{tail}"
        # Matched by name alone, so another language's class of the same path
        # is no answer (issue #4316).
        candidates = [
            qn
            for qn in self.function_registry.find_ending_with(simple)
            if self.function_registry.is_nameable_in(qn, entry.language)
        ]
        target_kinds = bt.base_target_kinds(entry.language)
        matches = {
            qn
            for qn in candidates
            if qn.endswith(suffix)
            and qn != entry.child_qn
            and self.function_registry.get(qn) in target_kinds
        }
        if len(matches) == 1:
            return matches.pop(), False
        # A base written as a PACKAGE attribute (`forms.ModelForm` via
        # `from django import forms`) names the re-exporting package, not
        # the defining module (django.forms.models.ModelForm behind the
        # package __init__'s star import), so the suffix match cannot
        # bridge the missing segment. A UNIQUE same-named class UNDER the
        # written package path is that re-export; ambiguity means no edge.
        package_prefix = (
            entry.parent_qn.rsplit(cs.SEPARATOR_DOT, 1)[0] + cs.SEPARATOR_DOT
        )
        # The registry also holds functions/methods with the same simple
        # name; only a TYPE declaration is a valid inheritance target, so
        # filter before the uniqueness check (a same-named factory function
        # under the package must not corrupt the class hierarchy). The
        # package must also EXPOSE the name (its __init__ imports it
        # explicitly or star-imports the defining module); a same-named
        # internal class the package never re-exports is not the referent.
        type_decls = (NodeType.CLASS, NodeType.INTERFACE, NodeType.ENUM)
        package_qn = package_prefix[: -len(cs.SEPARATOR_DOT)]
        package_matches = {
            qn
            for qn in candidates
            if qn.startswith(package_prefix)
            and qn != entry.child_qn
            and self.function_registry.get(qn) in type_decls
            and self._package_exposes(package_qn, simple, qn)
        }
        if len(package_matches) == 1:
            return package_matches.pop(), False
        return None

    def _csharp_arity_index(self) -> CSharpArityIndex:
        return CSharpArityIndex(
            self.function_registry,
            self.csharp_class_generic_arity,
            self.csharp_class_namespaced,
            self.csharp_namespaced_qns,
            self.csharp_partial_groups,
        )

    def _csharp_base_by_arity(
        self, entry: DeferredInherit, resolved: tuple[str, bool] | None
    ) -> tuple[str, bool] | None:
        # The name lookup finds `PB` or `PB<T>`, whichever it meets first; the
        # base's written arity picks the one C# binds (issue #2579).
        if (
            entry.language != cs.SupportedLanguage.CSHARP
            or resolved is None
            or resolved[1]
            or entry.written_ref is None
        ):
            return resolved
        arity = csharp_utils.split_type_ref(entry.written_ref)[1]
        twin = self._csharp_arity_index().twin(resolved[0], arity)
        # The child is never its own base, whichever twin the name found.
        return (twin, False) if twin != entry.child_qn else resolved

    def _csharp_arity_sibling(self, entry: DeferredInherit) -> str | None:
        # Only C# overloads type names by generic arity, so only there can a
        # base that resolves to the declaring type itself legally name a
        # DIFFERENT type. The sibling conventionally lives beside the child
        # (Polly's Foo.cs + Foo.TResult.cs), so only a UNIQUE same-simple-name
        # type declaration under the module's parent package qualifies;
        # ambiguity keeps the no-edge answer rather than guessing.
        if entry.language != cs.SupportedLanguage.CSHARP:
            return None
        type_decls = (NodeType.CLASS, NodeType.INTERFACE, NodeType.ENUM)
        # The written arity names the sibling (issue #764): a twin in the
        # same file carries it in its qn (`Foo`1`, issue #2579), one in
        # another file shares the child's declared form.
        if entry.written_ref is not None:
            arity = csharp_utils.split_type_ref(entry.written_ref)[1]
            twin = self._csharp_arity_index().twin(entry.child_qn, arity)
            if twin != entry.child_qn:
                return twin
        natural = qn_markers.strip_arity_marker(qn_markers.natural_qn(entry.child_qn))
        simple = natural.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        candidates = {
            qn
            for qn in self.function_registry.find_ending_with(simple)
            if qn != entry.child_qn
            and simple in qn.split(cs.SEPARATOR_DOT)
            and self.function_registry.get(qn) in type_decls
        }
        package_prefix = (
            entry.module_qn.rsplit(cs.SEPARATOR_DOT, 1)[0] + cs.SEPARATOR_DOT
        )
        in_package = {qn for qn in candidates if qn.startswith(package_prefix)}
        if len(in_package) == 1:
            return in_package.pop()
        if in_package:
            return self._csharp_single_partial_representative(in_package)
        # No same-package sibling: the pair can span projects (Polly's
        # legacy BrokenCircuitException<TResult> : the Polly.Core
        # non-generic), so fall back to a project-wide unique declaration.
        return candidates.pop() if len(candidates) == 1 else None

    def _csharp_single_partial_representative(self, in_package: set[str]) -> str | None:
        # Multiple same-package candidates can still be ONE type: a
        # `partial` sibling split across files (Polly's PredicateBuilder,
        # issue #764 shape 3). When every candidate sits in a single
        # partial group, pick the deterministic representative; genuine
        # distinct types keep the no-edge answer.
        groups = {
            frozenset(self.csharp_partial_groups.get(qn, (qn,))) for qn in in_package
        }
        if len(groups) == 1:
            return min(in_package)
        return None

    def _package_exposes(self, package_qn: str, simple: str, class_qn: str) -> bool:
        # True when the package __init__ makes `simple` an attribute of the
        # package: an explicit import binding the name to this class (or its
        # defining module member), or a star import of the module that
        # defines it. Star-import keys carry a leading GLOB_ALL marker,
        # matching the call resolver's wildcard convention.
        imports = self.import_processor.import_mapping.get(package_qn)
        if not imports:
            return False
        if imports.get(simple) == class_qn:
            return True
        star_member = f"{cs.SEPARATOR_DOT}{simple}"
        return any(
            key.startswith(cs.GLOB_ALL) and class_qn == f"{target}{star_member}"
            for key, target in imports.items()
        )

    def _externalize_written_base(
        self, raw_name: str, language: cs.SupportedLanguage
    ) -> tuple[str, bool]:
        if language in cs.JS_TS_LANGUAGES and raw_name in cs.JS_GLOBAL_CLASS_NAMES:
            return f"{cs.BUILTIN_PREFIX}{cs.SEPARATOR_DOT}{raw_name}", True
        # java.lang is implicitly imported: a bare base in its table gets
        # its canonical java.lang qn.
        if (
            language == cs.SupportedLanguage.JAVA
            and raw_name in cs.JAVA_LANG_CLASS_NAMES
        ):
            return f"{cs.JAVA_LANG_PREFIX}{raw_name}", True
        # Language-agnostic fallback: the written base name resolves to no
        # indexed class, so the base is external to the index by
        # construction (Python `object`, Rust `Default`, a generated Java
        # `Iface`); keep the fact under the written name.
        return raw_name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT), True

    def _register_compiler_type(
        self,
        class_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        label: str,
        props: PropertyDict,
    ) -> None:
        """Tell the Scala or Dart compiler's answers where this type stands."""
        imports = self.import_processor
        start = _class_start_point(class_node, language)
        qn = str(props[cs.KEY_QUALIFIED_NAME])
        if language == cs.SupportedLanguage.SCALA and imports.scala_semanticdb.facts:
            imports.scala_semanticdb.register_type(module_qn, *start, label, qn)
        elif language == cs.SupportedLanguage.DART:
            imports.dart_analyzer.register_type(module_qn, *start, label, qn)
            if generator := imports.dart_analyzer.generator(module_qn, class_node):
                props[cs.KEY_GENERATED] = True
                props[cs.KEY_GENERATOR] = generator

    def _index_class(
        self,
        class_qn: str,
        class_name: str,
        module_qn: str,
        language: cs.SupportedLanguage,
    ) -> None:
        if language == cs.SupportedLanguage.LEAN:
            self.import_processor.lean_declaration_modules[class_qn] = module_qn
        if class_name:
            self._index_class_simple_name(class_name, class_qn)
        # The declaring module, for the class-keyed maps' prune (#1772).
        # Recorded here rather than in the per-language field-type branches,
        # because `class_inheritance` is written for EVERY language
        # while those branches cover only five, and a class carries no span
        # record for the sweep to attribute it by.
        self.class_owner_module[class_qn] = module_qn

    def _path_props(self, file_path: Path | None) -> PropertyDict:
        if file_path is None:
            return {}
        return {
            cs.KEY_PATH: cached_relative_path(file_path, self.repo_path).as_posix(),
            cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(file_path),
        }

    def _process_class_node(
        self,
        class_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_queries: LanguageQueries,
        lang_config: LanguageSpec,
        file_path: Path | None,
        sorted_func_nodes: list[Node] | None = None,
        func_node_starts: list[int] | None = None,
        allow_defer: bool = True,
    ) -> None:
        if language == cs.SupportedLanguage.RUST and class_node.type == cs.TS_IMPL_ITEM:
            self._ingest_rust_impl_methods(
                class_node,
                module_qn,
                language,
                lang_queries,
                sorted_func_nodes=sorted_func_nodes,
                func_node_starts=func_node_starts,
            )
            return

        # A C/C++ forward declaration (`class Widget;`, or `template <T> class
        # Widget;`) is a bodyless type specifier. Registering it collides with the
        # real definition's qn (suffixing it `@line`) and fragments one class into
        # several same-named nodes, which makes member-call resolution pick among
        # duplicates nondeterministically. But a type ONLY ever forward-declared
        # (an opaque handle, or a metaprogramming primary defined solely via
        # specializations) has no other node, so it must be kept. We cannot tell
        # which until every file's definitions are in, so defer the forward
        # declaration and decide in resolve_deferred_forward_declarations.
        # The class query captures a templated class twice: the inner
        # class_specifier AND its template_declaration wrapper. The wrapper is the
        # canonical node (it carries the template params and always registers with
        # its natural qn); the inner specifier is redundant. Drop the inner one
        # outright (for bodied definitions too, not just bodyless forward decls)
        # so the class registers exactly once. Registering both suffixes the second
        # `@line`, splitting members (which attach to the bodied specifier) away
        # from the natural qn that callers reference, orphaning the whole class.
        if _is_cpp_template_inner_specifier(class_node, language):
            return
        if _is_elaborated_type_use(class_node, language):
            return

        type_spec = _cpp_type_spec(class_node)
        if allow_defer and _is_bodyless_cpp_type(type_spec):
            self._defer_forward_declaration(
                class_node,
                module_qn,
                language,
                lang_queries,
                lang_config,
                file_path,
                sorted_func_nodes,
                func_node_starts,
            )
            return

        local_qn = self._cpp_local_type_qn(class_node, module_qn, language)
        if local_qn is not None:
            identity = self._cpp_local_type_identity(class_node, local_qn)
        else:
            identity = id_.resolve_class_identity(
                class_node, module_qn, language, lang_config, file_path
            )
        if not identity:
            return

        class_qn, class_name, is_exported = identity
        class_start_line, class_start_col = _class_start_point(class_node, language)
        node_type = nt.determine_node_type(class_node, class_name, class_qn, language)
        class_qn = self.function_registry.register_unique_qn(
            class_qn,
            class_start_line,
            class_start_col,
            kind=node_type if language in cs.JS_TS_LANGUAGES else None,
        )

        modifiers, decorators = extract_modifiers_and_decorators(
            class_node, lang_queries
        )

        class_props: PropertyDict = {
            cs.KEY_QUALIFIED_NAME: class_qn,
            cs.KEY_NAME: class_name,
            cs.KEY_MODIFIERS: modifiers,
            cs.KEY_DECORATORS: decorators,
            cs.KEY_START_LINE: class_start_line,
            cs.KEY_START_COL: class_start_col,
            cs.KEY_END_LINE: class_node.end_point[0] + 1,
            cs.KEY_DOCSTRING: self._get_docstring(class_node, language),
            cs.KEY_IS_EXPORTED: is_exported,
        }
        class_props.update(self._path_props(file_path))
        self._record_language_type_props(
            class_node,
            class_qn,
            class_name,
            node_type,
            language,
            class_props,
            module_qn,
        )
        # A container's hash covers its whole subtree, the same reading as a
        # function's: a note on a class is about the class as declared, and
        # a member edit is a change under it. It makes a class note gradable
        # (STALE/EXACT), movable by hash, and re-validatable by the quote
        # move, which refuses a hash-less candidate (issue #1808).
        class_props.update(anchor_hash_props(class_node, decorators))
        class_props.update(decorated_start_props(class_node, language))
        # Stored on the node so an incremental run that does not re-parse
        # this file can register them again.
        if non_method_members := _python_non_method_members(class_node, language):
            class_props[cs.KEY_NON_METHOD_MEMBERS] = non_method_members
        # For a templated class the canonical node is the template_declaration
        # wrapper, which has no `body` field. Its members (base clause, fields,
        # methods) live on the inner class_specifier (type_spec). Extract them
        # from there so they bind to the class's natural qn. For a plain class
        # type_spec is class_node, so this is a no-op for non-templates and for
        # Go/Rust (which never take the template_declaration branch).
        member_node = type_spec if type_spec is not None else class_node
        # Recorded before the node write so the field map rides on the type's
        # one row: a second row for the same qn is a second node under an
        # ingestor that CREATEs (`use_merge=False`).
        self._record_class_field_types(
            class_node,
            member_node,
            class_qn,
            module_qn,
            language,
            modifiers,
            file_path,
        )
        self._add_class_field_types_prop(class_qn, class_props)
        self._register_compiler_type(
            class_node, module_qn, language, str(node_type), class_props
        )
        self.ingestor.ensure_node_batch(node_type, class_props)
        self.function_registry[class_qn] = node_type
        self._index_class(class_qn, class_name, module_qn, language)
        mark_js_ts_module_private(
            self.function_registry, class_qn, is_exported, language
        )
        self.function_registry.set_non_method_members(class_qn, non_method_members)

        parent_label, parent_qn, parent_span = (
            self._cpp_local_type_parent(class_node, local_qn, module_qn)
            if local_qn is not None
            else self._determine_function_parent(
                class_node, class_qn, module_qn, lang_config, language
            )
        )
        self._emit_or_defer_defines(
            parent_label,
            parent_qn,
            node_type,
            class_qn,
            module_qn,
            parent_span=parent_span,
        )
        # Declared fields ride with their owner: same gate, same props source
        # for path/absolute_path, queued type for the deferred OF_TYPE pass.
        # Emitted AFTER the owner node so a batch flush never writes the edge
        # before its endpoint, and from member_node: a templated C++ class's
        # wrapper has no body, its members live on the inner class_specifier
        # (local review P1).
        emit_declared_fields(
            self.ingestor,
            self.pending_field_types,
            # `determine_node_type` returns a NodeType; every member's value is a
            # NodeLabel value (checked when this was written), so the owner
            # label is the same name in the graph's own enum.
            cs.NodeLabel(node_type.value),
            class_qn,
            module_qn,
            member_node,
            language,
            class_props,
        )
        # Emits nothing for a language whose classes declare no constants.
        emit_declared_constants(
            self.ingestor,
            self.pending_constant_types,
            module_qn,
            member_node,
            language,
            class_props,
            owner_label=cs.NodeLabel(node_type.value),
            owner_qn=class_qn,
        )
        # When the opt-in Roslyn frontend ran, hand this type's exact base
        # classifications (keyed by its rel-path + start line) to the split so
        # INHERITS/IMPLEMENTS is semantic, not the I-prefix guess. Empty/absent
        # for non-C# types or when the frontend is off -> heuristic stands.
        if language in cs.JS_TS_LANGUAGES:
            self.import_processor.ts_bindings.register_type(
                module_qn, class_start_line, class_start_col, str(node_type), class_qn
            )
        csharp_base_kinds = self._record_type_location(
            class_qn,
            node_type,
            language,
            file_path,
            class_start_line,
            class_start_col,
        )
        rel.create_class_relationships(
            member_node,
            class_qn,
            module_qn,
            node_type,
            is_exported,
            language,
            self.class_inheritance,
            self.ingestor,
            self.import_processor,
            self._parse_time_resolver(class_qn, module_qn, language),
            self.function_registry,
            self.interface_implementers,
            defer_cpp_inherits=self._deferred_cpp_inherits,
            defer_inherits=self._deferred_inherits,
            csharp_base_kinds=csharp_base_kinds,
        )
        self._record_declared_type_members(
            member_node, class_qn, module_qn, node_type, language, class_props
        )
        if language == cs.SupportedLanguage.GO and node_type == NodeType.INTERFACE:
            self._ingest_go_interface_methods(
                class_node, class_qn, module_qn, file_path
            )
        self._ingest_class_methods(
            member_node,
            class_qn,
            language,
            lang_queries,
            file_path,
            sorted_func_nodes=sorted_func_nodes,
            func_node_starts=func_node_starts,
            module_qn=module_qn,
            container_label=cs.NodeLabel(node_type.value),
        )

    def _cpp_local_type_qn(
        self, class_node: Node, module_qn: str, language: cs.SupportedLanguage
    ) -> str | None:
        # A type written in a function body is that function's, not the
        # module's: two functions' local `Checker`s must not collide, and an
        # unnamed functor needs a name for its operator() to hang off
        # (issue #2555). A C function's local type is out of scope after it
        # too, and must not take the name of the file's own type.
        if language not in (cs.SupportedLanguage.C, cs.SupportedLanguage.CPP):
            return None
        return cpp_local_types.local_type_qn(
            class_node, module_qn, self.function_locations
        )

    @staticmethod
    def _cpp_local_type_identity(
        class_node: Node, local_qn: str
    ) -> tuple[str, str, bool]:
        return (
            local_qn,
            local_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1],
            cpp_utils.is_exported(class_node),
        )

    def _cpp_local_type_parent(
        self, class_node: Node, local_qn: str, module_qn: str
    ) -> tuple[str, str, FunctionSpanKey | None]:
        # A local type is defined by the callable it is written in, or by the
        # local type it is nested in. The callable's span pins the parent
        # node for the deferred link: an out-of-line method registers only
        # once its class resolves after every file, and an overload's local
        # type must bind to that overload, not a same-named twin.
        owner_qn = local_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        parent = cpp_local_types.local_type_parent(class_node)
        if parent is None:
            return cs.NodeLabel.CLASS, owner_qn, None
        if parent.type in cs.CPP_COMPOUND_TYPES:
            outer_qn = cpp_local_types.local_type_qn(
                parent, module_qn, self.function_locations
            )
            return cs.NodeLabel.CLASS, outer_qn or owner_qn, None
        span = function_span_key(module_qn, parent)
        recorded = self.function_locations.get(span)
        label = recorded.label if recorded is not None else cs.NodeLabel.METHOD
        anchor = cpp_local_types.callable_anchor_qn(
            parent, module_qn, self.function_locations
        )
        return label, anchor or owner_qn, span

    def _defer_forward_declaration(
        self,
        class_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_queries: LanguageQueries,
        lang_config: LanguageSpec,
        file_path: Path | None,
        sorted_func_nodes: list[Node] | None,
        func_node_starts: list[int] | None,
    ) -> None:
        deferred_identity = id_.resolve_class_identity(
            class_node, module_qn, language, lang_config, file_path
        )
        if deferred_identity:
            self._deferred_forward_decls.append(
                _DeferredForwardDecl(
                    class_node,
                    deferred_identity[1],
                    self._namespace_qn(deferred_identity[0], module_qn),
                    module_qn,
                    language,
                    lang_queries,
                    lang_config,
                    file_path,
                    sorted_func_nodes,
                    func_node_starts,
                )
            )

    def _record_language_type_props(
        self,
        class_node: Node,
        class_qn: str,
        class_name: str,
        node_type: NodeType,
        language: cs.SupportedLanguage,
        class_props: PropertyDict,
        module_qn: str,
    ) -> None:
        if language == cs.SupportedLanguage.SCALA:
            if class_node.type == cs.TS_SCALA_OBJECT_DEFINITION:
                class_props[cs.KEY_KIND] = cs.SCALA_OBJECT_KIND
            elif class_node.type == cs.TS_SCALA_GIVEN_DEFINITION:
                class_props[cs.KEY_KIND] = cs.SCALA_GIVEN_KIND
        elif language == cs.SupportedLanguage.PHP:
            self._record_php_namespace(
                class_node, class_props, class_name, class_qn, module_qn
            )
        elif language == cs.SupportedLanguage.CSHARP:
            self._record_csharp_namespace(class_node, class_qn, class_props)
            class_props.update(csharp_graph_facts.type_props(class_node))
            self._record_csharp_arity(class_node, class_name, class_props)
        elif language == cs.SupportedLanguage.GO and node_type == NodeType.INTERFACE:
            # Stored so an incremental run that does not re-parse the
            # interface still knows what its method set is built from.
            class_props.update(go_ifaces.embeds_props(class_node))
        elif language == cs.SupportedLanguage.PYTHON and under_type_checking(
            class_node
        ):
            # A checker-only class types `self` in mixins whose calls resolve
            # to the real implementation, so no edge ever reaches it; only the
            # parse can tell dead code it is a declaration.
            class_props[cs.KEY_TYPE_CHECKING_ONLY] = True
        elif language == cs.SupportedLanguage.CPP:
            self._record_cpp_callable_fields(class_node, class_qn, class_props)

    def _record_cpp_callable_fields(
        self, class_node: Node, class_qn: str, class_props: PropertyDict
    ) -> None:
        # Stored on the node so an incremental run that does not re-parse
        # this header still lets a re-parsed `o->cb()` reach a free `cb`. A
        # templated class's members live on its inner class_specifier.
        member_node = _cpp_type_spec(class_node)
        if member_node is None:
            return
        if names := sorted(cpp_callable_field_names(member_node)):
            class_props[cs.KEY_CALLABLE_FIELDS] = names
            add_callable_fields(self.cpp_callable_fields, class_qn, names)

    def _record_declared_type_members(
        self,
        member_node: Node,
        class_qn: str,
        module_qn: str,
        node_type: NodeType,
        language: cs.SupportedLanguage,
        class_props: PropertyDict,
    ) -> None:
        # The variants ride with their enum the way fields ride with their
        # owner (issue #1807). After the relationships, because a Python enum
        # is a Class that only its resolved bases identify (issue #2583).
        if node_type == NodeType.ENUM or (
            language == cs.SupportedLanguage.PYTHON
            and is_python_enum(self.class_inheritance.get(class_qn, ()))
        ):
            emit_declared_variants(
                self.ingestor,
                cs.NodeLabel(node_type.value),
                class_qn,
                member_node,
                language,
                class_props,
                self.import_processor.import_mapping.get(module_qn),
            )
        if language == cs.SupportedLanguage.DART:
            self._record_dart_heritage(member_node, class_qn, module_qn)

    def _record_dart_heritage(
        self, member_node: Node, class_qn: str, module_qn: str
    ) -> None:
        if type_args := pe.extract_dart_extends_type_args(
            member_node,
            module_qn,
            partial(self._resolve_to_qn, language=cs.SupportedLanguage.DART),
        ):
            self.dart_extends_type_args[class_qn] = type_args
        if on_type := dart_utils.dart_extension_on_type(member_node):
            self.dart_extension_on_types[class_qn] = on_type

    def _record_php_namespace(
        self,
        class_node: Node,
        class_props: PropertyDict,
        class_name: str,
        class_qn: str,
        module_qn: str,
    ) -> None:
        # A PHP class's qn follows its path, but other files `use` it by the
        # namespace around its declaration; the dead-code walk needs that name
        # to tell an imported project base from a vendor class of the same
        # name (issue #2472). The same pair keys the FQCN index that callable
        # arrays and `Class::method` strings resolve through (issue #3117).
        namespace = php_namespaces.enclosing_namespace(class_node)
        if namespace:
            class_props[cs.KEY_NAMESPACE] = namespace
        self.import_processor.register_php_class(
            namespace, class_name, class_qn, module_qn
        )

    def _record_csharp_namespace(
        self, class_node: Node, class_qn: str, class_props: PropertyDict
    ) -> None:
        # The declared namespace is the type's own property, whether or
        # not the qn repeats it (issue #1629).
        if namespace := csharp_utils.declared_namespace(class_node):
            class_props[cs.KEY_NAMESPACE] = namespace
        if namespaced := csharp_utils.namespace_qualified_name(class_node):
            self.csharp_class_namespaced[class_qn] = namespaced
            self.csharp_namespaced_qns.setdefault(namespaced, set()).add(class_qn)

    def _record_csharp_arity(
        self, class_node: Node, class_name: str, class_props: PropertyDict
    ) -> None:
        # A generic twin's qn spells its CLR arity (`PB`1`, issue #2579), but
        # its name is still the one written. The simple-name index keeps the
        # qn's spelling, as the registry does for a type read back from the
        # graph, so a plain `PB` meets the non-generic twin only and a
        # written arity reaches the other. The arity is stored as well: an
        # incremental run knows a type in an unchanged file only from its
        # node, and `new PB<int>()` must find the same twin either way.
        class_props[cs.KEY_NAME] = qn_markers.strip_arity_marker(class_name)
        if arity := csharp_utils.type_parameter_count(class_node):
            class_props[cs.KEY_GENERIC_ARITY] = arity

    def _index_class_simple_name(self, class_name: str, class_qn: str) -> None:
        self.simple_name_lookup[class_name].add(class_qn)
        # An out-of-class nested definition (`class Outer::Inner {}`)
        # carries the qualifier in its extracted name. Index the leaf
        # too, or an out-of-line method (`bool Inner::m()`, often via a
        # `using Inner = Outer::Inner;` alias) can never resolve the
        # class and binds to a phantom fallback qn.
        if cs.SEPARATOR_DOUBLE_COLON in class_name:
            leaf = class_name.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1]
            self.simple_name_lookup[leaf].add(class_qn)

    def _record_type_location(
        self,
        class_qn: str,
        node_type: NodeType,
        language: cs.SupportedLanguage,
        file_path: Path | None,
        class_start_line: int,
        class_start_col: int,
    ) -> dict[str, str] | None:
        csharp_base_kinds: dict[str, str] | None = None
        if (
            language == cs.SupportedLanguage.RUST
            and file_path
            and self.import_processor.rust_scip.facts
        ):
            self.import_processor.rust_scip.register_type(
                cached_relative_path(file_path, self.repo_path).as_posix(),
                class_start_line,
                class_start_col,
                str(node_type),
                class_qn,
            )
        if language == cs.SupportedLanguage.CSHARP and file_path is not None:
            rel_path = cached_relative_path(file_path, self.repo_path).as_posix()
            # Reverse index for the Roslyn frontend's location-keyed facts:
            # partial declaration groups join back to these Class qns after
            # Pass 2.
            self.csharp_type_locations[(rel_path, class_start_line)] = class_qn
            self.csharp_type_positions[
                (rel_path, class_start_line, class_start_col)
            ] = class_qn
            if self.csharp_base_kinds:
                csharp_base_kinds = self.csharp_base_kinds.get(
                    (rel_path, class_start_line)
                )
        elif language == cs.SupportedLanguage.GO and file_path is not None:
            # Reverse index for the go/types frontend's implements facts: each
            # ImplementsPair end (a declaring identifier position) joins back to
            # this type's qn + node label after Pass 2. A Go type_spec's
            # start_point IS the name token, so the position matches directly --
            # no name alias (unlike Go funcs, keyed at the func keyword).
            rel_path = cached_relative_path(file_path, self.repo_path).as_posix()
            self.go_type_locations[(rel_path, class_start_line, class_start_col)] = (
                class_qn,
                str(node_type),
            )
        return csharp_base_kinds

    def _record_class_field_types(
        self,
        class_node: Node,
        member_node: Node,
        class_qn: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        modifiers: list[str],
        file_path: Path | None,
    ) -> None:
        if language == cs.SupportedLanguage.CPP:
            # Record this class's member-field types now (from the class body,
            # usually a header) so out-of-line method bodies in other files can
            # resolve `field_.method()` via the field's type at call resolution.
            if field_types := CppTypeInferenceEngine().build_field_type_map(
                member_node
            ):
                self.class_field_types[class_qn] = field_types
        elif language == cs.SupportedLanguage.GO:
            # Record Go struct field types so a field-hop receiver
            # (`engine.trees.get()`) resolves, and a local bound from such a call
            # (`root := engine.trees.get(m)`) picks up the return type.
            embedded: list[str] = []
            if field_types := GoTypeInferenceEngine().build_field_type_map(
                class_node, embedded
            ):
                self.class_field_types[class_qn] = field_types
            if embedded:
                self.go_struct_embeds[class_qn] = tuple(embedded)
        elif language == cs.SupportedLanguage.RUST:
            self._record_rust_class_field_types(class_node, class_qn)
        elif language == cs.SupportedLanguage.DART:
            # Record Dart field types (`Greeter buddy;`) so a field-typed
            # receiver (`buddy.greet()`, `this.buddy.hail()`) resolves
            # through the field's declared type.
            if field_types := DartTypeInferenceEngine().build_field_type_map(
                class_node
            ):
                self.class_field_types[class_qn] = field_types
        elif language == cs.SupportedLanguage.CSHARP:
            self._record_csharp_class_members(
                member_node, class_qn, module_qn, modifiers, file_path
            )
            if shape := csharp_utils.generic_shape(member_node):
                self.csharp_generic_shapes[class_qn] = shape

    def _add_class_field_types_prop(
        self, class_qn: str, class_props: PropertyDict
    ) -> None:
        # Only parsing fills `class_field_types`, so an incremental run that
        # re-parses `defs.rs` but not `lowargs.rs` lost `LowArgs.mode: Mode`
        # and `args.mode.update()` fell to a by-name guess (issue #3004).
        # Store the map on the type's node for the rehydration to read back:
        # a C# interface's properties and a union's fields type a field hop
        # as a class's fields do, and a Rust guard field's inner type
        # (`state: Mutex<State>` -> State) is what a `.lock()` hop reaches.
        if embedded := self.go_struct_embeds.get(class_qn):
            # Go's base type of an embedded field is T for both T and
            # *T. Preserve the spelling that identifies its package.
            class_props[cs.KEY_BASE_TYPES] = list(embedded)
        if not (fields := self.class_field_types.get(class_qn)):
            return
        guard_inner = self.class_field_guard_inner.get(class_qn, {})
        class_props[cs.KEY_FIELD_TYPES] = [
            _field_type_entry(name, type_name, guard_inner.get(name))
            for name, type_name in sorted(fields.items())
        ]

    def _record_rust_class_field_types(self, class_node: Node, class_qn: str) -> None:
        # Record Rust struct field types so a field-hop receiver
        # (`self.shutdown.is_shutdown()`) resolves through the field's type,
        # plus guard-container inner types (`state: Mutex<State>` -> State),
        # applied only at a lock/read/borrow hop.
        rust_engine = RustTypeInferenceEngine()
        if field_types := rust_engine.build_field_type_map(class_node):
            self.class_field_types[class_qn] = field_types
        if guard_inner := rust_engine.build_field_guard_inner_map(class_node):
            self.class_field_guard_inner[class_qn] = guard_inner
        if elements := rust_engine.build_field_element_map(class_node):
            self.class_field_element_types[class_qn] = elements
        if payloads := rust_engine.build_variant_payload_map(class_node):
            self.rust_variant_payload_types[class_qn] = payloads
        else:
            self.rust_variant_payload_types.pop(class_qn, None)

    def _record_csharp_class_members(
        self,
        member_node: Node,
        class_qn: str,
        module_qn: str,
        modifiers: list[str],
        file_path: Path | None,
    ) -> None:
        # Record C# field/property types so a field-typed receiver
        # (`_w.M()`, `this._w.M()`) resolves, including a field inherited
        # from a base class in another file (the resolver walks
        # class_inheritance over these per-class maps).
        field_types = csharp_utils.member_type_map(member_node)
        if field_types:
            self.class_field_types[class_qn] = field_types
        # The declaring module, recorded because the class qn cannot yield
        # it: a namespace pushes the qn under a sibling module's qn (#1769
        # review). Every type's, since its members' written types resolve
        # in that file (PR 2814 review).
        self.csharp_class_owner_module[class_qn] = module_qn
        # Declared type-parameter count: `Builder<TResult>` -> 1;
        # unrecorded means 0, so only generics are stored.
        if arity := csharp_utils.type_parameter_count(member_node):
            self.csharp_class_generic_arity[class_qn] = arity
        # A `partial` type is split across files into N path-distinct
        # nodes; group the parts into one shared list so a typed receiver
        # resolves members and bases from any part. The key is the
        # declaring DIRECTORY (module_qn minus the file stem) plus the
        # namespace-qualified name, NOT the bare namespace name: two
        # independent projects that both declare `N.Widget` live in
        # different directories and must not be merged across assembly
        # boundaries. Parts in different directories of one project fall
        # back to generic resolution (safe under-merge) rather than risk a
        # cross-project wrong edge.
        # The directory comes from the file's own segment by name: a part
        # with a dotted stem (`Widget.Designer.cs`) split from its sibling
        # under a last-dot rule, and once base resolution refused any
        # ambiguity that is not one partial group, the split lost the
        # `: N.Widget` edge (bot review on #1999).
        if cs.TS_CSHARP_MODIFIER_PARTIAL in modifiers:
            self._group_csharp_partial(class_qn, module_qn, file_path, arity)

    def _group_csharp_partial(
        self, class_qn: str, module_qn: str, file_path: Path | None, arity: int
    ) -> None:
        directory = module_directory_qn(module_qn, file_path) or module_qn
        # A second same-name part in ONE file registers under a
        # duplicate-suffixed qn (`Bench@24`); the marker is a
        # registration artefact, not part of the declared name, so
        # strip it or the two parts never share a group (issue #2014).
        # The tail below the module, so only its END can carry the
        # marker a registration appended; a verbatim identifier
        # (`@event`) opens with the same character and is kept.
        # The arity is always spelled: `Box<T>` beside a `Box` is `Box`1`
        # while its part in another file is plain `Box`, and each must join
        # the other, never the non-generic twin (issue #2579).
        declared = qn_markers.with_leaf_arity(class_qn[len(module_qn) + 1 :], arity)
        key = f"{directory}{cs.SEPARATOR_DOT}{declared}"
        group = self._csharp_partial_index.setdefault(key, [])
        group.append(class_qn)
        self.csharp_partial_groups[class_qn] = group

    def _emit_resolved_inherit(
        self,
        entry: DeferredInherit,
        child_type: str,
        resolved: tuple[str, bool],
        is_dart: bool,
        dart_implements: dict[str, list[str]],
        heuristic: bool = False,
    ) -> None:
        parent_qn, is_external = resolved
        resolution = cs.EdgeResolution.HEURISTIC if heuristic else None
        if not is_external and entry.language == cs.SupportedLanguage.CSHARP:
            self._pin_csharp_base_module(entry, parent_qn)
        external_label: str | None = None
        if is_external:
            # The import pass mints the same node for IMPORTS edges, so
            # this MERGEs idempotently when the base was imported.
            self.import_processor.ensure_external_module_node(parent_qn)
            external_label = cs.NodeLabel.EXTERNAL_MODULE.value
        if entry.rel_type != cs.RelationshipType.IMPLEMENTS:
            bases = self.class_inheritance.get(entry.child_qn)
            if bases is not None and entry.base_index < len(bases):
                bases[entry.base_index] = parent_qn
            rel.create_inheritance_relationship(
                child_type,
                entry.child_qn,
                parent_qn,
                self.function_registry,
                self.ingestor,
                entry.base_index,
                parent_label=external_label,
                resolution=resolution,
                site_props=rel.site_properties(entry.site),
            )
            return
        # Dart has no `interface` keyword: `implements X` targets a
        # concrete class, so a hardcoded Interface label would dangle.
        # Resolve the target's real registered label (Interface for a
        # true interface, Class/Enum for a Dart type); external stays
        # EXTERNAL_MODULE.
        interface_label = external_label or rel.get_node_type_for_inheritance(
            parent_qn, self.function_registry, type_position=True
        )
        child_module = module_qn_for_entity(entry.child_qn, self.module_qn_to_file_path)
        edge_path = (
            entry.site_path
            if entry.site_path is not None and child_module != entry.module_qn
            else None
        )
        rel.create_implements_relationship(
            child_type,
            entry.child_qn,
            parent_qn,
            self.ingestor,
            interface_label=interface_label,
            resolution=resolution,
            site_props=rel.site_properties(entry.site, path=edge_path),
        )
        self.interface_implementers.setdefault(parent_qn, set()).add(entry.child_qn)
        if is_dart and not is_external:
            dart_implements.setdefault(entry.child_qn, []).append(parent_qn)

    def _pin_csharp_base_module(self, entry: DeferredInherit, parent_qn: str) -> None:
        # A resolved first-party base pins the C# namespace import to the
        # module defining it (issue #1347).
        target_module = module_qn_for_entity(parent_qn, self.module_qn_to_file_path)
        if target_module is not None and target_module != entry.module_qn:
            self.import_processor.record_resolved_cross_module_use(
                entry.module_qn, target_module
            )

    def _rust_impl_owner(
        self, node: Node, scope: str, name: str, path: str | None
    ) -> str:
        # The type owns the methods, but imports and super:: in their bodies
        # still start at the module containing the block (#3170). Resolve
        # from the module tree, which is available even when the file
        # declaring the type has not yet been ingested.
        if not path or cs.SEPARATOR_DOUBLE_COLON not in path:
            return f"{scope}.{name}"
        imports = self.import_processor
        target = imports._rewrite_rust_local_use_path(
            path, scope, rs_utils.enclosing_mod_names(node)
        )
        if target.startswith(f"{self.project_name}."):
            return target
        head, _, rest = path.partition(cs.SEPARATOR_DOUBLE_COLON)
        mapped = imports.rust_self_module_imports.get(scope, {}).get(
            head
        ) or imports.import_mapping.get(scope, {}).get(head)
        if mapped and mapped != cs.RUST_UNRESOLVABLE_QN:
            if mapped.startswith(f"{self.project_name}."):
                return imports._rust_resolve_relative(
                    mapped, rest.split(cs.SEPARATOR_DOUBLE_COLON), scope
                )
            path = f"{mapped}{cs.SEPARATOR_DOUBLE_COLON}{rest}"
        # Keep a foreign path under the impl's lexical module. A method
        # on io::Error must never attach to the local struct Error.
        return f"{scope}.{path.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)}"

    def _ingest_rust_impl_methods(
        self,
        class_node: Node,
        module_qn: str,
        language: cs.SupportedLanguage,
        lang_queries: LanguageQueries,
        sorted_func_nodes: list[Node] | None = None,
        func_node_starts: list[int] | None = None,
    ) -> None:
        if not (impl_target := rs_utils.extract_impl_target(class_node)):
            return

        owner_module_qn = _rust_impl_owner_module(class_node, module_qn)
        written_path = rs_utils.extract_impl_target_path(class_node)
        class_qn = self._rust_impl_owner(
            class_node, owner_module_qn, impl_target, written_path
        )
        if written_path:
            self.import_processor.record_rust_impl_self_path(
                module_qn, class_qn, written_path
            )

        # `impl Trait for Type` means Type IMPLEMENTS Trait. The target type's
        # node label may be Class/Enum/Type, so match the relationship source
        # to its registered label (else the IMPLEMENTS edge never resolves).
        # Collected either way: an inherent block's methods implement nothing,
        # which the override pass has to be TOLD, or it reads their absence
        # from the trait map as no information and guesses (issue #1078).
        impl_method_qns: list[str] = []
        trait_unrepresentable = False
        if trait_name := rs_utils.extract_impl_trait(class_node):
            # The file, not `owner_module_qn`: the prune matches the modules a
            # removed file recorded, and an inline `mod` is not one of them.
            self.rust_impl_owner_module[class_qn] = module_qn
            trait_unrepresentable = not self._defer_rust_impl_trait(
                class_node,
                trait_name,
                class_qn,
                owner_module_qn,
                impl_method_qns,
                file_module_qn=module_qn,
            )

        body_node = class_node.child_by_field_name("body")

        if not body_node:
            return

        file_path = self.module_qn_to_file_path.get(module_qn)
        lang_config: LanguageSpec = lang_queries[cs.QUERY_CONFIG]

        method_nodes = _impl_body_method_nodes(
            body_node, lang_queries, sorted_func_nodes, func_node_starts
        )
        if method_nodes is None:
            return

        for method_node in method_nodes:
            if _skip_method(method_node, class_node, body_node, lang_config):
                continue
            ingested_qn = ingest_method(
                method_node,
                class_qn,
                cs.NodeLabel.CLASS,
                self.ingestor,
                self.function_registry,
                self.simple_name_lookup,
                self._get_docstring,
                language,
                file_path=file_path,
                repo_path=self.repo_path,
                # The impl target may be a primitive (`impl From<Foo> for u8`)
                # or a type registered later in the pass; defer the containment
                # edge so it verifies against the registry (module fallback for
                # primitives) instead of dangling on a phantom Class qn.
                defer_containment=self._deferred_parent_links,
                module_qn=owner_module_qn,
                pending_endpoints=self.pending_endpoints,
                type_fact_sink=self.pending_type_facts,
                parameter_type_sink=self.pending_parameter_types,
            )
            self._record_rust_impl_method(
                method_node,
                ingested_qn,
                RustImplScope(
                    class_qn=class_qn,
                    module_qn=module_qn,
                    owner_module_qn=owner_module_qn,
                    impl_target=impl_target,
                ),
                impl_method_qns,
            )

        # Two blocks of one module can share `class_qn` while naming
        # different types (the crate's `String` and `std::string::String`),
        # so each method keeps its own block's self type (#2595 review).
        trait_path = rs_utils.extract_impl_trait_path(class_node)
        if written_path:
            borrowed = rs_utils.borrowed_trait_argument(class_node)
            parameters = rs_utils.aggregate_impl_parameters(class_node)
            for method_qn in impl_method_qns:
                self.import_processor.record_rust_impl_self_path(
                    module_qn,
                    method_qn,
                    written_path,
                    trait_path,
                    borrowed=borrowed,
                    parameters=parameters,
                )

        # The PATH decides, not the name: `extract_impl_trait` reads no name
        # off `impl std::ops::Add<u32> for S`, and calling that inherent would
        # bar a real trait impl's methods from ever overriding.
        if trait_path is None or trait_unrepresentable:
            self.rust_inherent_impl_methods.update(impl_method_qns)

    def restore_rust_impl_self_paths(
        self, root_node: Node, module_qn: str, lang_queries: LanguageQueries
    ) -> list[RustWrittenPath]:
        """Record each impl block's written self type for an unparsed file.

        What `_ingest_rust_impl_methods` records while it parses. A call
        written with its type's path binds a block away from that type only
        when the block's own path names it (#2982), and an incremental run
        reads an unchanged block's methods back from the graph with no path:
        the bare name stood in, named nothing in the block's module for
        `impl crate::model::Foo`, and the edge a clean index emits was lost
        (PR #2993 review). Returns each path as written where it is read.
        """
        if not (query := lang_queries[cs.QUERY_CLASSES]):
            return []
        lang_config: LanguageSpec = lang_queries[cs.QUERY_CONFIG]
        captures = sorted_captures(QueryCursor(query), root_node)
        record = self.import_processor.record_rust_impl_self_path
        written: list[RustWrittenPath] = []
        for class_node in captures.get(cs.CAPTURE_CLASS, []):
            if not (
                (impl_target := rs_utils.extract_impl_target(class_node))
                and (written_path := rs_utils.extract_impl_target_path(class_node))
            ):
                continue
            owner_module_qn = _rust_impl_owner_module(class_node, module_qn)
            class_qn = self._rust_impl_owner(
                class_node, owner_module_qn, impl_target, written_path
            )
            record(module_qn, class_qn, written_path)
            trait_path = rs_utils.extract_impl_trait_path(class_node)
            borrowed = rs_utils.borrowed_trait_argument(class_node)
            parameters = rs_utils.aggregate_impl_parameters(class_node)
            for method_qn in self._read_back_impl_method_qns(
                class_node, class_qn, lang_queries, lang_config
            ):
                record(
                    module_qn,
                    method_qn,
                    written_path,
                    trait_path,
                    borrowed=borrowed,
                    parameters=parameters,
                )
            written.append(
                RustWrittenPath(path=written_path, module_qn=owner_module_qn)
            )
        return written

    def _read_back_impl_method_qns(
        self,
        class_node: Node,
        class_qn: str,
        lang_queries: LanguageQueries,
        lang_config: LanguageSpec,
    ) -> list[str]:
        body_node = class_node.child_by_field_name(cs.FIELD_BODY)
        if body_node is None:
            return []
        method_qns: list[str] = []
        for method_node in (
            _impl_body_method_nodes(body_node, lang_queries, None, None) or []
        ):
            name_node = method_node.child_by_field_name(cs.FIELD_NAME)
            if (
                not _skip_method(method_node, class_node, body_node, lang_config)
                and name_node is not None
                and (name := safe_decode_text(name_node))
                and (
                    method_qn := self._read_back_method_qn(
                        f"{class_qn}{cs.SEPARATOR_DOT}{name}", method_node
                    )
                )
            ):
                method_qns.append(method_qn)
        return method_qns

    def _read_back_method_qn(self, natural_qn: str, method_node: Node) -> str | None:
        # The natural qn, or the `@line` variant the method took beside a
        # same-named method of another block on the type: the variant is what
        # tells the two blocks apart.
        line, col = method_node.start_point[0] + 1, method_node.start_point[1]
        by_position = {
            qn_markers.marker_position(qn): qn
            for qn in self.function_registry.variants(natural_qn)
        }
        found = by_position.get((line, col)) or by_position.get((line, -1))
        if found is None and natural_qn in self.function_registry:
            return natural_qn
        return found

    def _defer_rust_impl_trait(
        self,
        class_node: Node,
        trait_name: str,
        class_qn: str,
        owner_module_qn: str,
        impl_method_qns: list[str],
        *,
        file_module_qn: str | None = None,
    ) -> bool:
        # `impl Trait for Type`: defer the IMPLEMENTS edge and register the
        # trait impl. False when the trait path is unrepresentable.
        trait_qn, alt_trait_qn = self._resolve_rust_trait_qn(
            rs_utils.extract_impl_trait_path(class_node) or trait_name,
            trait_name,
            owner_module_qn,
        )
        if trait_qn != cs.RUST_UNRESOLVABLE_QN:
            # The trait (or the impl target) may live in a file not yet
            # parsed; hold the IMPLEMENTS edge back for
            # resolve_deferred_inherits so an unresolvable trait
            # (std::fmt::Display) emits no phantom edge. A trait path
            # through an unrepresentable #[path] module has no referent at
            # all, so it is skipped entirely rather than bound to a
            # name-derived shadow trait (issue #1082).
            trait_node = class_node.child_by_field_name(cs.FIELD_TRAIT)
            if trait_node is not None and trait_node.type == cs.TS_GENERIC_TYPE:
                trait_node = trait_node.child_by_field_name(cs.FIELD_TYPE) or trait_node
            trait_site = (
                (
                    trait_node.start_point[0] + 1,
                    trait_node.start_point[1],
                    trait_node.end_point[0] + 1,
                    trait_node.end_point[1],
                )
                if trait_node is not None
                else None
            )
            owner_file = self.module_qn_to_file_path.get(
                file_module_qn or owner_module_qn
            )
            site_path = (
                owner_file.relative_to(self.repo_path).as_posix()
                if owner_file is not None and owner_file.is_relative_to(self.repo_path)
                else None
            )
            trait_entry = DeferredInherit(
                rel_type=cs.RelationshipType.IMPLEMENTS,
                child_qn=class_qn,
                parent_qn=trait_qn,
                module_qn=owner_module_qn,
                base_index=0,
                language=cs.SupportedLanguage.RUST,
                alt_parent_qn=alt_trait_qn,
                site=trait_site,
                site_path=site_path,
            )
            self._deferred_inherits.append(trait_entry)
            # Collect this block's methods against the trait AS WRITTEN: if
            # the trait belongs to another crate, its dispatch is the only
            # caller they can ever have (issue #1048). The decision waits
            # for resolve_deferred_inherits, when every first-party trait
            # is registered.
            self._rust_trait_impls.append(
                RustTraitImpl(
                    entry=trait_entry,
                    spelling=(
                        rs_utils.extract_impl_trait_path(class_node) or trait_name
                    ),
                    method_qns=impl_method_qns,
                )
            )
            # Record the implementer so a Rust trait call to the sole
            # concrete impl redirects, matching the class-declaration
            # IMPLEMENTS path.
            self.interface_implementers.setdefault(trait_qn, set()).add(class_qn)
            return True
        # The trait path has no referent, so no OVERRIDES target is
        # knowable: the caller classifies these methods as inherent so the
        # generic override pass never matches them by name against a
        # DIFFERENT same-named trait the type also implements (#1082).
        return False

    def _record_rust_impl_method(
        self,
        method_node: Node,
        ingested_qn: str | None,
        scope: RustImplScope,
        impl_method_qns: list[str],
    ) -> None:
        class_qn = scope.class_qn
        module_qn = scope.module_qn
        owner_module_qn = scope.owner_module_qn
        impl_target = scope.impl_target
        # Record where this method landed, same as the generic method
        # path: the registered qn (a collision deduplicates it to
        # `natural@<line>`) is recoverable afterwards only by span.
        # First claim wins: a fn nested in a mod inside a const
        # initializer is already claimed by the function pass under
        # its own qn, and overwriting the record would re-attribute
        # its calls to this pass's twin.
        if ingested_qn is not None:
            impl_method_qns.append(ingested_qn)
            # An impl block is no module, so the method's `super::` counts
            # from the impl's own enclosing module -- the file module unless
            # the block sits in an inline `mod` (issue #1086).
            self.rust_function_modules[ingested_qn] = owner_module_qn
            span = function_span_key(module_qn, method_node)
            if span not in self.function_locations:
                self.function_locations[span] = FunctionLocation(
                    label=cs.NodeLabel.METHOD.value,
                    qualified_name=ingested_qn,
                    container_qn=class_qn,
                )
        # Record the method's return type (Self -> impl target) so a chained
        # call (`Ping::new(msg).into_frame()`) and a call-bound local
        # (`let cmd = Command::from_frame(f)`) can resolve the next hop.
        name_node = method_node.child_by_field_name(cs.FIELD_NAME)
        method_name = safe_decode_text(name_node) if name_node else None
        if method_name and (
            return_type := rs_utils.extract_return_type_name(method_node, impl_target)
        ):
            self.method_return_types[f"{class_qn}{cs.SEPARATOR_DOT}{method_name}"] = (
                return_type
            )

    def _method_generator(
        self, method_node: Node, module_qn: str | None, language: cs.SupportedLanguage
    ) -> str | None:
        if not module_qn or language != cs.SupportedLanguage.DART:
            return None
        return self.import_processor.dart_analyzer.generator(module_qn, method_node)

    def _ingest_class_methods(
        self,
        class_node: Node,
        class_qn: str,
        language: cs.SupportedLanguage,
        lang_queries: LanguageQueries,
        file_path: Path | None = None,
        sorted_func_nodes: list[Node] | None = None,
        func_node_starts: list[int] | None = None,
        module_qn: str | None = None,
        container_label: cs.NodeLabel = cs.NodeLabel.CLASS,
    ) -> None:
        named_type = (
            language in cs.JS_TS_LANGUAGES
            and class_node.type in cs.TS_TYPE_ONLY_EXPORT_DECLARATIONS
        )
        body_node = _members_node(class_node, named_type, language)
        if not body_node:
            return

        lang_config: LanguageSpec = lang_queries[cs.QUERY_CONFIG]
        member_aliases = _python_member_aliases(body_node, language)

        method_nodes = (
            js_ts_utils.named_type_methods(body_node)
            if named_type
            else _impl_body_method_nodes(
                body_node, lang_queries, sorted_func_nodes, func_node_starts
            )
        )
        if method_nodes is None:
            return
        method_nodes = self._without_overload_stubs(method_nodes, module_qn)

        external_override_names, annotated_override_sink = (
            self._method_override_context(class_qn, language)
        )
        scope = _MethodScope(class_node, class_qn, language, file_path, module_qn)
        # Gated on language: Dart spells its ordinary members `method_signature`.
        seen_signatures: set[str] | None = (
            set() if language in cs.JS_TS_LANGUAGES else None
        )

        for method_node in method_nodes:
            if _skip_method(method_node, class_node, body_node, lang_config):
                continue
            if seen_signatures is not None and js_ts_utils.repeats_member_signature(
                method_node, seen_signatures
            ):
                continue

            method_qualified_name = _signatured_method_qn(
                method_node, class_qn, language
            )

            ingested_qn = ingest_method(
                method_node,
                class_qn,
                # The declared label, not just Class: a TS interface sharing
                # its name with a value keeps its members (issue #2520).
                container_label,
                self.ingestor,
                self.function_registry,
                self.simple_name_lookup,
                self._get_docstring,
                language,
                lang_queries=lang_queries,
                method_qualified_name=method_qualified_name,
                file_path=file_path,
                repo_path=self.repo_path,
                module_qn=module_qn,
                external_override_names=external_override_names,
                annotated_override_sink=annotated_override_sink,
                pending_endpoints=self.pending_endpoints,
                type_fact_sink=self.pending_type_facts,
                parameter_type_sink=self.pending_parameter_types,
                generator=self._method_generator(method_node, module_qn, language),
                member_aliases=member_aliases.get(method_node.id, ()),
                property_sink=self.pending_python_properties,
            )
            if ingested_qn is not None:
                self._record_ingested_method(scope, method_node, ingested_qn)
            if language == cs.SupportedLanguage.CPP:
                self._record_cpp_method_return_type(method_node, class_qn, ingested_qn)

    def _without_overload_stubs(
        self, method_nodes: list[Node], module_qn: str | None
    ) -> list[Node]:
        # The implementation after an `@overload` stub owns the method's
        # name; the stub is no method of its own (issue #2590), nor is a TS
        # namespace member's overload signature (issue #2457).
        stubs = self.folded_overloads.get(module_qn or "")
        if not stubs:
            return method_nodes
        return [node for node in method_nodes if node.start_byte not in stubs]

    def _method_override_context(
        self, class_qn: str, language: cs.SupportedLanguage
    ) -> tuple[frozenset[str], dict[str, list[tuple[str, str]]] | None]:
        # Names defined by an EXTERNAL stdlib base of this class (click's
        # `class TextWrapper(textwrap.TextWrapper)`): a method matching one
        # overrides the base and is invoked by its machinery, so mark it for
        # the dead-code root property. Only unregistered (external) parents
        # contribute; first-party bases resolve via OVERRIDES edges.
        external_override_names: frozenset[str] = frozenset()
        annotated_override_sink: dict[str, list[tuple[str, str]]] | None = None
        if language == cs.SupportedLanguage.PYTHON:
            external_parents = [
                p
                for p in self.class_inheritance.get(class_qn, [])
                if self.function_registry.get(p) is None
            ]
            if external_parents:
                external_override_names = external_stdlib_base_method_names(
                    external_parents
                )
        elif language == cs.SupportedLanguage.DART:
            # An external base (a Flutter widget class) is not introspectable
            # the way Python stdlib bases are, but Dart marks every override
            # explicitly with @override. Whether a parent is truly external is
            # unknowable here (it may live in a file parsed later), so only
            # RECORD the annotated methods; resolve_deferred_inherits decides
            # once every class is registered.
            annotated_override_sink = self.dart_annotated_overrides
        return external_override_names, annotated_override_sink

    def _record_ingested_method(
        self, scope: _MethodScope, method_node: Node, ingested_qn: str
    ) -> None:
        language = scope.language
        module_qn = scope.module_qn
        if language == cs.SupportedLanguage.CSHARP:
            self.csharp_call_shapes[ingested_qn] = csharp_call_shape(method_node)
            if conversion := csharp_utils.implicit_conversion(method_node):
                self.csharp_implicit_conversions.setdefault(scope.class_qn, []).append(
                    conversion
                )
            if (
                method_node.child_by_field_name(cs.TS_CSHARP_FIELD_TYPE_PARAMETERS)
                is not None
            ):
                self.csharp_generic_methods.add(ingested_qn)
        # Record Dart return types (a constructor "returns" its class)
        # so a local bound from a static factory or named constructor
        # (`var s = Greeter.create()`) types from the RECORDED return
        # instead of guessing the class from the call's base name.
        if language == cs.SupportedLanguage.DART and (
            dart_return := dart_utils.dart_return_type_name(method_node)
        ):
            self.method_return_types[ingested_qn] = dart_return
            if method_node.type in cs.DART_CONSTRUCTOR_SIGNATURE_TYPES:
                self.dart_constructor_qns.add(ingested_qn)
        # Rust trait bodies reach here rather than the impl path above;
        # a trait is no module either (issue #1086).
        rs_utils.record_effective_module(
            self.rust_function_modules,
            ingested_qn,
            method_node,
            module_qn,
            language,
        )
        record_cpp_definition_span(
            self.cpp_definition_spans,
            language,
            scope.file_path,
            self.repo_path,
            method_node,
            cs.NodeLabel.METHOD.value,
            ingested_qn,
        )
        # Track C# methods (and the `override`-modified subset) so the
        # override walk gates class-parent matches: an implicit hide or a
        # `new` shadow is not an override, unlike an interface impl.
        if language == cs.SupportedLanguage.CSHARP:
            self._track_csharp_method(scope, method_node, ingested_qn)
        # A Java method declared inside an anonymous class body
        # (`new Base(){ @Override m(){} }`) is ingested here under the enclosing
        # class but really overrides the anon class's base type. Record it so a
        # deferred pass emits the OVERRIDES edge once the base is registered;
        # with override-reachability that keeps the dispatch-only override live.
        if (
            language == cs.SupportedLanguage.JAVA
            and module_qn is not None
            and (base := _java_anonymous_base_type(method_node, scope.class_node))
        ):
            method_name = ingested_qn.rsplit(cs.SEPARATOR_DOT, 1)[-1].split(
                cs.CHAR_PAREN_OPEN, 1
            )[0]
            self.java_anon_overrides.append((ingested_qn, method_name, base, module_qn))
        # Record where this method landed so Pass-3 call attribution
        # reuses the registered qn/label instead of re-deriving them.
        # The walks diverge on preprocessor-distorted C++ class bodies
        # and on TS declaration merging, where the member registers
        # under the namespace's duplicate-suffixed qn (issue #652).
        # For Rust, first claim wins: a fn in a mod inside a trait
        # const default is already claimed by the function pass under
        # its own qn, and overwriting would re-attribute its calls to
        # this pass's twin.
        if module_qn is not None:
            self._record_method_location(scope, module_qn, method_node, ingested_qn)
        if language == cs.SupportedLanguage.CSHARP:
            self._record_csharp_method_return_type(method_node, ingested_qn)

    def _track_csharp_method(
        self, scope: _MethodScope, method_node: Node, ingested_qn: str
    ) -> None:
        if scope.module_qn is not None:
            # Record where this member landed so the Roslyn frontend's
            # declaration-location facts (call targets, query callers)
            # resolve to the exact registered qn and label.
            self.function_locations[function_span_key(scope.module_qn, method_node)] = (
                FunctionLocation(
                    label=cs.NodeLabel.METHOD.value,
                    qualified_name=ingested_qn,
                    container_qn=scope.class_qn,
                )
            )
        self.csharp_methods.add(ingested_qn)
        if csharp_has_override_modifier(method_node):
            self.csharp_override_methods.add(ingested_qn)
        # Index extension methods by simple name + receiver type so a
        # `recv.Ext()` call binds to the static method even though it
        # lives on an unrelated static class (not in recv's hierarchy).
        csharp_utils.index_extension_method(
            self.csharp_extension_methods, ingested_qn, method_node
        )

    def _record_method_location(
        self,
        scope: _MethodScope,
        module_qn: str,
        method_node: Node,
        ingested_qn: str,
    ) -> None:
        span = function_span_key(module_qn, method_node)
        location = FunctionLocation(
            label=cs.NodeLabel.METHOD.value,
            qualified_name=ingested_qn,
            container_qn=scope.class_qn,
        )
        if (
            scope.language != cs.SupportedLanguage.RUST
            or span not in self.function_locations
        ):
            self.function_locations[span] = location
        if scope.language == cs.SupportedLanguage.JAVA:
            self._register_java_name_alias(module_qn, method_node, location)

    def _record_csharp_method_return_type(
        self, method_node: Node, ingested_qn: str
    ) -> None:
        if (
            rt_node := method_node.child_by_field_name(cs.TS_CSHARP_FIELD_RETURNS)
            # property_declaration exposes its type via `type`,
            # not `returns`; recording it lets chained typing and
            # the external-member gate see through properties.
            or method_node.child_by_field_name(cs.FIELD_TYPE)
        ) is None:
            return
        # Record a C# method's return type so a chained call
        # (`Policy.Handle<T>().CircuitBreaker(...)`, Polly's whole
        # fluent surface) can type the receiver for the next hop.
        if rt_text := csharp_utils.normalize_csharp_type_name(rt_node):
            raw = csharp_utils.safe_decode_text(rt_node) or rt_text
            self.csharp_method_return_types[ingested_qn] = (
                rt_text,
                csharp_utils.generic_arity_of_type_text(raw),
            )

    def _record_cpp_method_return_type(
        self, method_node: Node, class_qn: str, ingested_qn: str | None
    ) -> None:
        # Record a C++ method's return type so a chained call off a
        # static factory method (`parser(...).parse(...)`, nlohmann's
        # basic_json) can type the receiver and resolve the next hop.
        method_name = cpp_utils.extract_function_name(method_node)
        if method_name and (
            return_type := cpp_utils.extract_return_type_name(method_node)
        ):
            # Under the overload's own name: `make()` and `make(int)` may differ.
            self.method_return_types[
                ingested_qn or f"{class_qn}{cs.SEPARATOR_DOT}{method_name}"
            ] = return_type

    def _register_java_name_alias(
        self, module_qn: str, method_node: Node, location: FunctionLocation
    ) -> None:
        # The javac frontend (issue #1181) keys a call target at the callee NAME
        # token, but function_span_key keys at the declaration start -- the
        # modifiers, so `    public String handle(` records col 4 while the tool
        # reports the col of `handle`. Register a SECOND location at the name so
        # the semantic join resolves, mirroring the Go alias.
        # setdefault, not assignment: two methods sharing a line could put this
        # alias on another method's span key, and the span record is the
        # authoritative one.
        name_node = method_node.child_by_field_name(cs.FIELD_NAME)
        if name_node is None:
            return
        self.function_locations.setdefault(
            (module_qn, name_node.start_point[0] + 1, name_node.start_point[1]),
            location,
        )

    def _process_inline_modules(
        self,
        module_nodes: list[Node],
        module_qn: str,
        lang_config: LanguageSpec,
    ) -> None:
        gated_targets: set[str] = set()
        ungated_targets: set[str] = set()
        for module_node in module_nodes:
            if not isinstance(module_node, Node):
                continue
            if not (module_name_node := module_node.child_by_field_name("name")):
                continue
            if not module_name_node.text:
                continue

            decorators = self._extract_decorators(module_node)
            gated = any(
                "".join(str(decorator).split()) == cs.RS_CFG_TEST_ATTRIBUTE
                for decorator in decorators
            )
            # A bodyless `mod foo;` only declares that the file module foo.rs
            # belongs here; foo.rs already yields its own real-path Module node
            # with the same qn. Emitting a second synthetic-path node collides
            # on that qn and clobbers the file's real path, so skip it -- but
            # a `#[cfg(test)]` gate on the declaration is the ONLY record that
            # the target compiles for tests alone. The gate is recorded on
            # THIS file's own Module node (as target-qn candidates), never on
            # the target's: an incremental re-parse of the target deletes and
            # re-mints its node, which would silently erase a merged property,
            # while the declaring node lives exactly as long as the
            # declaration does (issue #1010).
            if module_node.child_by_field_name(cs.FIELD_BODY) is None:
                # Ungated declarations record too: another Cargo target
                # (src/main.rs) declaring the SAME file module without the
                # gate compiles it as production code, and that must win
                # over a gated sibling declaration.
                candidates = self._rust_cfg_test_candidates(
                    module_node,
                    module_qn,
                    safe_decode_text(module_name_node) or "",
                    decorators,
                )
                (gated_targets if gated else ungated_targets).update(candidates)
                continue

            self._ingest_bodied_inline_module(
                module_node, module_name_node, module_qn, lang_config, decorators
            )
        if gated_targets or ungated_targets:
            self._record_rust_mod_declarations(
                module_qn, gated_targets, ungated_targets
            )

    def _ingest_bodied_inline_module(
        self,
        module_node: Node,
        module_name_node: Node,
        module_qn: str,
        lang_config: LanguageSpec,
        decorators: list[str],
    ) -> None:
        module_name = safe_decode_text(module_name_node)
        nested_qn = id_.build_nested_qualified_name_for_class(
            module_node,
            module_qn,
            module_name or "",
            lang_config,
            include_impl_targets=True,
        )
        inline_module_qn = nested_qn or f"{module_qn}.{module_name}"

        module_props: PropertyDict = {
            cs.KEY_QUALIFIED_NAME: inline_module_qn,
            cs.KEY_NAME: module_name,
            cs.KEY_PATH: f"{cs.INLINE_MODULE_PATH_PREFIX}{module_name}",
            cs.KEY_START_LINE: module_node.start_point[0] + 1,
            cs.KEY_END_LINE: module_node.end_point[0] + 1,
            # An inline mod's coverage is its FILE's: this producer is
            # the Rust bodied-mod path and Rust sits in the source/sink
            # registry, so only the capture toggle decides — a missing
            # property would read as a spurious coverage gap under the
            # file's real path (issue #1050 review).
            cs.KEY_FLOW_COVERED: self.flow_capture_enabled,
        }
        if decorators:
            module_props[cs.KEY_DECORATORS] = decorators
        # A bodied inline module is physically located in this file; give
        # it the real path so it joins containment on (file, line).
        file_path = self.module_qn_to_file_path.get(module_qn)
        owner = self.module_qn_to_file_path.get(inline_module_qn)
        if owner is not None and owner != file_path:
            # A cfg twin of another file's module (`mod b { .. }` here,
            # `mod b;` and b.rs under the other cfg) shares that file's qn,
            # and the node is the file's, as for a bodyless declaration.
            # Given this file's path, b.rs's own re-parse delete missed it
            # and the graph seed handed its qn to this file, filing a
            # re-parsed b.rs under `<qn>.rs`. Only the identity is merged.
            module_props = {cs.KEY_QUALIFIED_NAME: inline_module_qn}
        elif file_path is not None:
            module_props[cs.KEY_PATH] = cached_relative_path(
                file_path, self.repo_path
            ).as_posix()
            module_props[cs.KEY_ABSOLUTE_PATH] = cached_resolve_posix(file_path)
        logger.debug(f"  Found Inline Module: {module_name} (qn: {inline_module_qn})")
        # Same-qn bodied twins (mutually-exclusive cfg mods, or two impls
        # each declaring a method-local mod) upsert this ONE node: Module
        # identity is the global qualified_name, so the last twin's
        # properties win. Accepted representational merge (#1164); call
        # resolution stays per-twin through each mod body's own uses
        # (#1163), so only the node's location properties are lossy.
        self.ingestor.ensure_node_batch(cs.NodeLabel.MODULE, module_props)
        if (
            lang_config.language == cs.SupportedLanguage.RUST
            and (body := module_node.child_by_field_name(cs.FIELD_BODY)) is not None
        ):
            emit_declared_constants(
                self.ingestor,
                self.pending_constant_types,
                module_qn,
                body,
                cs.SupportedLanguage.RUST,
                module_props,
                owner_qn=inline_module_qn,
            )
        # Record the inline module qn so deferred import verification
        # counts it as a real internal target.
        self.declared_module_qns.add(inline_module_qn)

        # Link the inline module into the containment tree: its enclosing
        # module (file module, or an outer mod) DEFINES it. Without this the
        # inline Module node is an orphan defining nothing. The parent is
        # the nearest enclosing MODULE node, whose qn is rebuilt with the
        # same scoped construction used to register it. Neither the qn's
        # rsplit prefix nor a mods-only re-walk works: under a trait/impl
        # body a mod keeps the class scope in its qn (foo.T.outer), so the
        # prefix foo.T is the TRAIT node (not a module), and a mods-only
        # walk drops that scope to foo.outer (which does not exist) — either
        # way the Module->Module DEFINES dangles (issues #1018, nested #1166).
        parent_module_qn = self._inline_module_parent_qn(
            module_node, module_qn, lang_config
        )
        if parent_module_qn and parent_module_qn != inline_module_qn:
            self.ingestor.ensure_relationship_batch(
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, parent_module_qn),
                cs.RelationshipType.DEFINES,
                (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, inline_module_qn),
            )

    def _inline_module_parent_qn(
        self, module_node: Node, module_qn: str, lang_config: LanguageSpec
    ) -> str:
        enclosing_module_node = _enclosing_rust_mod(module_node)
        if enclosing_module_node is None:
            return module_qn
        enclosing_name = safe_decode_text(
            enclosing_module_node.child_by_field_name(cs.FIELD_NAME)
        )
        return (
            id_.build_nested_qualified_name_for_class(
                enclosing_module_node,
                module_qn,
                enclosing_name or "",
                lang_config,
                include_impl_targets=True,
            )
            or f"{module_qn}{cs.SEPARATOR_DOT}{enclosing_name}"
        )

    def _record_rust_mod_declarations(
        self, module_qn: str, gated_targets: set[str], ungated_targets: set[str]
    ) -> None:
        decl_props: PropertyDict = {cs.KEY_QUALIFIED_NAME: module_qn}
        if gated_targets:
            decl_props[cs.KEY_RUST_CFG_TEST_MODS] = sorted(gated_targets)
        if ungated_targets:
            decl_props[cs.KEY_RUST_UNGATED_MODS] = sorted(ungated_targets)
        self.ingestor.ensure_node_batch(cs.NodeLabel.MODULE, decl_props)

    def _rust_cfg_test_candidates(
        self,
        module_node: Node,
        module_qn: str,
        module_name: str,
        decorators: Sequence[object] = (),
    ) -> set[str]:
        """Qualified-name candidates for a bodyless declaration's target.

        Resolved through the same relative-path machinery `self::` use
        paths take (entry files and explicit manifest targets attach
        declared submodules beside themselves via the declaring scan;
        mod.rs directories and plain files nest them). A declaration
        inside an inline mod adds the inline-nested spelling too, since
        the two cannot coexist (E0428). Dead-code keeps only candidates
        that name a REAL module node, so a spelling the qn scheme does
        not produce (a `#[path]` override, a tests/ crate sibling) is
        inert rather than a mismark.
        """
        if not module_name:
            return set()
        chain = rs_utils.build_module_path(module_node)
        if redirect := self._rust_path_attribute_qn(module_qn, chain, decorators):
            # `#[path]` names the backing file outright, and the file is
            # where the qn scheme keys the module, so the name-derived
            # spellings below back nothing at all here (issue #1035).
            return {redirect}
        resolved_candidate = self.import_processor._rust_resolve_relative(
            module_qn, [*chain, module_name], module_qn
        )
        # An unrepresentable #[path] target yields no candidate qn (issue
        # #1082); the file-derived spelling below still applies for a chain.
        candidates = (
            set()
            if resolved_candidate == cs.RUST_UNRESOLVABLE_QN
            else {resolved_candidate}
        )
        if chain:
            # A chain declaration's target FILE lives under the declaring
            # file's directory tree regardless of the inline qn nesting
            # (`mod outer { mod helpers; }` in src/lib.rs backs
            # src/outer/helpers.rs, qn src.outer.helpers), so the
            # path-derived spelling joins the candidates alongside the
            # inline-nested one; the relative machinery resolves crate
            # PATHS (which nest inline), not file placement.
            candidates.add(cs.SEPARATOR_DOT.join([module_qn, *chain, module_name]))
            file_path = self.module_qn_to_file_path.get(module_qn)
            if file_path is not None:
                dir_parts = cached_relative_path(file_path, self.repo_path).parts[:-1]
                candidates.add(
                    cs.SEPARATOR_DOT.join(
                        [self.project_name, *dir_parts, *chain, module_name]
                    )
                )
        return candidates

    def _rust_path_attribute_qn(
        self, module_qn: str, chain: list[str], decorators: Sequence[object]
    ) -> str | None:
        """The qn of the file a `#[path]` declaration redirects to.

        The path counts from the directory holding the declaring file, and
        a `mod.rs` target names the directory itself, which is the qn the
        indexer gives that directory's module. Inside inline `mod` blocks
        the chain joins that directory, and a file that is not itself a
        module root (anything but lib.rs, main.rs or mod.rs) contributes
        its own stem as a directory first, exactly as rustc counts it.
        """
        redirect = rs_utils.path_attribute_target(decorators)
        file_path = self.module_qn_to_file_path.get(module_qn)
        if redirect is None or file_path is None:
            return None
        declaring = cached_relative_path(file_path, self.repo_path)
        dir_parts = list(declaring.parts[:-1])
        if chain:
            if declaring.stem not in cs.RS_ENTRY_STEMS:
                dir_parts.append(declaring.stem)
            dir_parts.extend(chain)
        parts = rs_utils.path_attribute_qn_parts(dir_parts, redirect)
        return (
            None
            if parts is None
            else cs.SEPARATOR_DOT.join([self.project_name, *parts])
        )

    def process_all_method_overrides(
        self,
        csharp_type_scopes: mo.ScopeOf | None = None,
        module_qns: Collection[str] = (),
    ) -> None:
        # Every module the graph holds, read-back ones included: a C++ type
        # name is looked up by its path within its module (issue #2455).
        mo.process_all_method_overrides(
            self.function_registry,
            self.class_inheritance,
            self.ingestor,
            self._override_walk_implementers(),
            mo.CSharpOverrideFacts(
                methods=self.csharp_methods,
                override_methods=self.csharp_override_methods,
                targets=self.csharp_override_targets,
                class_generic_arity=self.csharp_class_generic_arity,
                generic_shapes=self.csharp_generic_shapes,
                class_namespaced=self.csharp_class_namespaced,
                call_shapes=self.csharp_call_shapes,
                type_scopes=csharp_type_scopes,
            ),
            self.rust_impl_method_traits,
            self.rust_inherent_impl_methods,
            module_qns={*self.module_qn_to_file_path, *module_qns},
            linked_apart=self.go_interfaces.keys(),
        )
        self._resolve_java_anon_overrides()

    def _override_walk_implementers(self) -> dict[str, set[str]]:
        # The walk visits a class's superclasses and interfaces together and
        # stops at the first that declares the method. With only the parsed
        # pairs, an unchanged class that extends one type and implements
        # another walked its superclasses alone and took an edge its own
        # parse never chose (issue #2403), so the pairs read back join them.
        # A Rust impl's do not: its edge follows the impl block
        # (rust_impl_method_traits, rust_inherent_impl_methods), which only
        # parsing records, and walking the trait instead would link an
        # inherent method sharing the trait method's name. An unchanged impl
        # keeps the edges its own parse wrote.
        #
        # Nor do a Go interface's (issue #2483): link_go_interfaces gave each
        # implementer its OVERRIDES, one per interface satisfied and labelled
        # with the pair's confidence, from every method set, read back ones
        # included. The walk would add an unlabelled copy, and a pair the
        # graph still holds after an edit took it away.
        merged = {
            qn: set(impls)
            for qn, impls in self.interface_implementers.items()
            if qn not in self.go_interfaces
        }
        for iface, implementers in self.rehydrated_interface_implementers.items():
            if walked := {qn for qn in implementers if self._walks_read_back(qn)}:
                merged.setdefault(iface, set()).update(walked)
        return merged

    def _walks_read_back(self, implementer_qn: str) -> bool:
        # Read back from a file other than Rust or Go. No recorded path means
        # this run parsed the class (its parsed pairs already cover it) or it
        # is a Rust impl target with no node of its own.
        path = self.rehydrated_definition_paths.get(implementer_qn)
        return path is not None and not path.endswith((cs.EXT_RS, cs.EXT_GO))

    def _resolve_java_anon_overrides(self) -> None:
        # Emit OVERRIDES edges for Java anonymous-class methods recorded at ingestion
        # (`new Base(){ @Override m(){} }`). The base type is resolved by UNIQUE
        # global simple-name match among type declarations (the base is usually in
        # another file; a full import resolve is unnecessary and this stays
        # revive-only; an ambiguous or unfound base is skipped). Each base method
        # directly on the base whose simple name matches gets an OVERRIDES edge from
        # the anon override, so override-reachability keeps the dispatch-only method
        # live when the base is reachable.
        type_decls = (NodeType.CLASS, NodeType.INTERFACE, NodeType.ENUM)
        for anon_qn, method_name, base_type, _module_qn in self.java_anon_overrides:
            # A method-body anonymous override is registered as a FUNCTION (via the
            # function-ingest path), a field-initializer one as a METHOD. The graph
            # matches an edge endpoint by LABEL + qn, so emit the source with the qn's
            # ACTUAL registered label; a hard-coded Method label drops the edge for
            # the Function-labelled overrides (the eval matches by qn and would hide
            # this, but the production Cypher would not).
            anon_type = self.function_registry.get(anon_qn)
            if anon_type is None:
                continue
            anon_label = cs.NodeLabel(anon_type.value)
            base_candidates = [
                qn
                for qn in self.function_registry.find_ending_with(base_type)
                if self.function_registry.get(qn) in type_decls
            ]
            if len(base_candidates) != 1:
                continue
            base_qn = base_candidates[0]
            base_prefix = f"{base_qn}{cs.SEPARATOR_DOT}"
            for qn, node_type in self.function_registry.find_with_prefix(base_qn):
                if (
                    node_type == NodeType.METHOD
                    and qn.startswith(base_prefix)
                    and cs.SEPARATOR_DOT
                    not in qn[len(base_prefix) :].split(cs.CHAR_PAREN_OPEN, 1)[0]
                    and qn[len(base_prefix) :].split(cs.CHAR_PAREN_OPEN, 1)[0]
                    == method_name
                ):
                    self.ingestor.ensure_relationship_batch(
                        (anon_label, cs.KEY_QUALIFIED_NAME, anon_qn),
                        cs.RelationshipType.OVERRIDES,
                        (cs.NodeLabel.METHOD, cs.KEY_QUALIFIED_NAME, qn),
                    )

    def _resolve_class_name(
        self,
        class_name: str,
        module_qn: str,
        language: cs.SupportedLanguage | None = None,
    ) -> str | None:
        resolved = self._resolve_base_name(class_name, module_qn, language)
        if resolved is not None or language != cs.SupportedLanguage.CSHARP:
            return resolved
        # A namespace-qualified C# name (`Zeta.BaseC` in a base list) used to
        # match the tail of the class qn; a namespace the directory spells is
        # no longer in it, so the declared form is looked up instead, for a
        # C# reference only: a Python `Zeta.BaseC` is not this index's
        # business (issue #1629, bot review).
        return csharp_utils.unique_carrier(
            self.csharp_namespaced_qns.get(class_name), self.csharp_partial_groups
        )

    def _extract_cpp_base_class_name(self, parent_text: str) -> str:
        return pe.extract_cpp_base_class_name(parent_text)

    def _get_node_type_for_inheritance(self, qualified_name: str) -> str:
        return rel.get_node_type_for_inheritance(qualified_name, self.function_registry)
