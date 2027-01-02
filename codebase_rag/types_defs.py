from __future__ import annotations

from collections import defaultdict
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    ItemsView,
    Iterable,
    KeysView,
    Mapping,
    Sequence,
    Set,
)
from contextlib import AbstractContextManager
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    NotRequired,
    Protocol,
    Self,
    TypedDict,
    runtime_checkable,
)

from .constants import (
    DUPLICATES_MAX_CANDIDATE_PAIRS,
    DUPLICATES_MAX_SIMILAR_GROUPS,
    KEY_IMPORT_SCOPE,
    AuditCheck,
    EdgeResolution,
    FileTier,
    ImportScope,
    IndexEngine,
    NodeLabel,
    RelationshipType,
    SupportedLanguage,
)

if TYPE_CHECKING:
    from rich.console import JustifyMethod, OverflowMethod
    from rich.style import Style
    from tree_sitter import Language, Node, Parser, Query

    from .engine_frame import (
        JsTsFlowsHandle,
        JsTsLinkedHandle,
        JsTsReadHandle,
        PythonLinkedHandle,
    )
    from .go_engine import GoPendingFacts
    from .models import LanguageSpec
    from .parsers.frontends.protocol import CallSiteKey
    from .parsers.js_ts.reexports import JsExport
    from .parsers.python_runtime_exports import PythonRuntimeExports

type LanguageLoader = Callable[[], Language] | None

PropertyValue = str | int | float | bool | list[str] | None
PropertyDict = dict[str, PropertyValue]
# Query parameters are only read, so callers may pass any mapping; a plain
# dict parameter would reject a narrower dict such as dict[str, str].
PropertyParams = Mapping[str, PropertyValue]
# Read queries may also pass batches of internal node or relationship IDs.
QueryParams = Mapping[str, PropertyValue | list[int]]
QueryDict = PropertyDict | dict[str, PropertyValue | list[int]]

# Any value a parsed JSON document can hold (a package.json manifest, a
# tsconfig, an OpenAPI spec): recursive, so nested mappings stay typed.
type JsonValue = (
    str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
)

type ResultScalar = str | int | float | bool | None
type ResultValue = (
    ResultScalar | list[ResultScalar] | dict[str, ResultScalar | list[ResultScalar]]
)
type ResultRow = dict[str, ResultValue]


class FunctionMatch(TypedDict):
    node: Node
    simple_name: str
    qualified_name: str
    parent_class: str | None
    line_number: int


class GoTypesOwedRecord(TypedDict):
    """The Go modules owed a type check, as the state file holds them
    (go_types_owed.py); its keys are `cs.GoTypesOwedKey`."""

    version: int
    retry: list[str]
    unchecked: list[str]


class MgclientProbeRequest(TypedDict):
    """One Memgraph probe, as the parent hands it to the probe's own process."""

    host: str
    port: int
    credentials: list[str] | None
    # Run after connecting, or None to connect and close.
    query: str | None
    # The C runtime whose stdio buffers mgclient's stderr, by library name.
    c_runtime: str


class MgclientProbeReport(TypedDict):
    succeeded: bool
    # The message of the mgclient error connect raised, which is all that
    # tells a refused login from a refused connection; None otherwise.
    connect_error: str | None


class StructuralSearchMatch(TypedDict):
    file: str
    line: int
    column: int
    end_line: int
    end_column: int
    text: str


class StructuralReplaceChange(TypedDict):
    file: str
    matches: int
    diff: str
    applied: bool


class NodeBatchRow(TypedDict):
    id: PropertyValue
    props: PropertyDict


class RelBatchRow(TypedDict):
    from_val: PropertyValue
    to_val: PropertyValue
    props: PropertyDict
    # Set by the flush, which counts written rows by it (issue #2879).
    row_index: NotRequired[int]
    edge_id: NotRequired[int]


BatchParams = NodeBatchRow | RelBatchRow | PropertyDict


class BatchWrapper(TypedDict):
    batch: Sequence[BatchParams]


# A Cypher parameter as the embedded engine is handed one: anything JSON can
# hold, plus the ingestor's batch rows, named because a TypedDict is not a
# Mapping[str, ...] subtype.
type CypherParamValue = (
    str
    | int
    | float
    | bool
    | None
    | Sequence[CypherParamValue]
    | Mapping[str, CypherParamValue]
    | NodeBatchRow
    | RelBatchRow
)
type CypherParams = Mapping[str, CypherParamValue]


type SimpleName = str
type QualifiedName = str
# The workspace lookups a reader beside the import pass made in one batch of
# its requests (`ImportProcessor._js_workspace_import_in_batch`), by
# specifier, `require` and the importer's custom conditions.
type JsWorkspaceMemo = dict[tuple[str, bool, frozenset[str]], str | None]
type SimpleNameLookup = defaultdict[SimpleName, set[QualifiedName]]

NodeIdentifier = tuple[NodeLabel | str, str, str | None]

# A local's type over part of a body: (start byte, end byte, name, type). The
# call processor lays the innermost one holding a call over the flat
# per-function map; `UNTYPED_SPAN_BINDING` as the type leaves the name untyped
# there.
SpanBinding = tuple[int, int, str, str]


type ASTNode = Node


class ScopeRules(TypedDict):
    """The node types and fields the Python scope walks read, under the
    names `scope_rules_from` in rust/cgr_graph_rs/src/trees/python.rs reads."""

    identifier: str
    nested_scopes: list[str]
    left_binders: list[str]
    name_binders: list[str]
    imports: list[str]
    patterns: list[str]
    declarations: list[str]
    comprehensions: list[str]
    nonlocal_statement: str
    with_statement: str
    except_clause: str
    case_pattern: str
    as_pattern: str
    aliased_import: str
    dotted_name: str
    wildcard: str
    function_definition: str
    class_definition: str
    lambda_expression: str
    for_in_clause: str
    attribute: str
    keyword_argument: str
    separator: str
    left_field: str
    name_field: str
    value_field: str
    alias_field: str
    module_field: str
    parameters_field: str
    body_field: str
    attribute_field: str


class InterfaceLanguageRules(TypedDict):
    """One language's `_Rules` in parsers/interface_fingerprint.py, and
    which of its language branches the language takes."""

    flavor: str
    functions: list[str]
    blocks: list[str]
    definitions: list[str]
    blockers: list[str]
    kept_names: list[str]
    calls: list[str]
    returns: list[str]


class CallableScanRules(TypedDict):
    """`_CallableScanConfig` in parsers/utils.py."""

    call: str
    identifier: str
    closures: list[str]
    opaque: list[str]


class InterfaceRules(TypedDict):
    """The constants parsers/interface_fingerprint.py and the callable-
    parameter scan it asks read, under the names `interface_rules_from` in
    rust/cgr_graph_rs/src/trees/python.rs reads."""

    languages: dict[str, InterfaceLanguageRules]
    version: str
    open: bytes
    close: bytes
    leaf: bytes
    missing: bytes
    elided_body: bytes
    returned: bytes
    call: bytes
    argument: bytes
    local: bytes
    length_bytes: int
    byte_order: str
    comment: str
    dunder: str
    body_field: str
    name_field: str
    left_field: str
    arguments_field: str
    value_field: str
    key_field: str
    function_field: str
    property_field: str
    object_field: str
    parameters_field: str
    parameter_field: str
    pattern_field: str
    alias_field: str
    callee_fields: list[str]
    identifier: str
    keyword_argument: str
    name_arguments: list[str]
    cast_wrappers: list[str]
    call_expression: str
    member_expression: str
    prototype_methods: list[str]
    js_binder_fields: dict[str, list[str]]
    js_bound_names: list[str]
    js_return: str
    js_pair: str
    js_computed_property_name: str
    js_require: str
    js_typed_parameters: list[str]
    py_identifier: str
    py_call: str
    py_attribute: str
    py_return: str
    py_read_returns: list[str]
    receivers: list[str]
    py_target_holders: list[str]
    py_target_wrappers: list[str]
    py_member_targets: list[str]
    py_caller_scope: str
    py_named_parameters: list[str]
    py_typed_parameter: str
    py_scope_boundaries: list[str]
    py_decorated_definition: str
    py_decorated_definitions: list[str]
    py_shadow_binders: list[str]
    py_as_pattern_target: str
    py_imports: list[str]
    py_global: str
    py_case_pattern: str
    py_dotted_name: str
    py_aliased_import: str
    python_scan: CallableScanRules
    js_scan: CallableScanRules


class AliasRules(TypedDict):
    """The constants `python_local_aliases` in parsers/py/variable_analyzer.py
    reads, under the names `alias_rules_from` in
    rust/cgr_graph_rs/src/trees/python.rs reads."""

    boundaries: list[str]
    assignment: str
    identifier: str
    attribute: str
    call: str
    binary_operator: str
    boolean_operator: str
    conditional_expression: str
    parenthesized_expression: str
    left_field: str
    right_field: str
    operator_field: str
    and_operator: str
    dunders: dict[str, str]
    max_depth: int


class TreeRules(TypedDict):
    """The classification constants the Rust tree bridge applies, under the
    names `rules_from` in rust/cgr_graph_rs/src/trees/python.rs reads."""

    anchor_version: str
    comment: str
    punct: list[str]
    id_token: str
    lit_token: str
    id_substring: str
    id_extras: list[str]
    lit_substrings: list[str]
    lit_extras: list[str]
    block_substrings: list[str]
    block_extras: list[str]
    min_branch_nodes: int
    wrapped_def_substring: str
    expression_body_types: list[str]
    self_body_types: list[str]
    hash_open: bytes
    hash_close: bytes
    digest_size: int
    body_field: str
    dart_signature_types: list[str]
    dart_signature_wrappers: list[str]
    dart_function_body: str
    scopes: ScopeRules
    interface: InterfaceRules
    aliases: AliasRules


class ScopeFacts(NamedTuple):
    """What one Python scope's own body binds, read once per scope by the
    scope walks in parsers/py/ast_analyzer.py (issue #3473)."""

    # Its parameters, in order.
    params: tuple[str, ...]
    # Every name its statements bind, whatever binds it.
    bound: frozenset[str]
    # The names bound where no import-map entry can make them a re-import.
    plain: frozenset[str]
    # Each other binding's name with the import paths that, when the import
    # map holds one of them for the name, make it a re-import.
    conditional: tuple[tuple[str, tuple[str, ...]], ...]
    # Names a `global` or `nonlocal` statement declares.
    declared: frozenset[str]
    # Names a `nonlocal` statement declares.
    nonlocals: frozenset[str]


# `TreeBridge.scope_facts` as Rust returns it: parameters, plain names,
# (name, import paths) pairs, declared names and nonlocal names, each sorted
# but the parameters.
type NativeScopeFacts = tuple[
    list[str], list[str], list[tuple[str, list[str]]], list[str], list[str]
]


# `TreeBridge.local_aliases` as Rust returns one alias: the local, its
# candidate leaves, its dunder and its reflected leaves, each leaf as its
# descendant index under the scope (`TreeCursor.goto_descendant`).
type NativeAlias = tuple[str, list[int], str | None, list[int]]


# One node as the tree bridge's probe compares it: symbol, type, named flag,
# byte range, start and end points, child count and field name.
type DescribedNode = tuple[
    int, str, bool, int, int, tuple[int, int], tuple[int, int], int, str | None
]


# A grammar's structure (rust/cgr_graph_rs/src/grammars): its ABI version, its
# name and semantic version (None before ABI 15), its node-kind, field and
# parse-state counts, and the sha256 of its kind and field names.
class GrammarFingerprint(NamedTuple):
    abi_version: int
    name: str | None
    semantic_version: tuple[int, int, int] | None
    node_kind_count: int
    field_count: int
    parse_state_count: int
    digest: str


# `Grammar.fingerprint` as Rust returns it, the fields in that order.
type NativeGrammarFingerprint = tuple[
    int, str | None, tuple[int, int, int] | None, int, int, int, str
]


class NodeType(StrEnum):
    FUNCTION = "Function"
    METHOD = "Method"
    CLASS = "Class"
    MODULE = "Module"
    INTERFACE = "Interface"
    PACKAGE = "Package"
    ENUM = "Enum"
    TYPE = "Type"
    UNION = "Union"


type TrieNode = dict[str, TrieNode | QualifiedName | NodeType]
type FunctionRegistry = dict[QualifiedName, NodeType]


class OverloadSignature(NamedTuple):
    # What tells one C++ member overload from another: the parameter types
    # plus the cv/ref qualifiers (`(const std::string&) const`), and the
    # parameter count for pairing a definition spelled differently from its
    # declaration.
    text: str
    arity: int


class FunctionRegistryTrieProtocol(Protocol):
    def __len__(self) -> int: ...
    def __contains__(self, qualified_name: QualifiedName) -> bool: ...
    def __getitem__(self, qualified_name: QualifiedName) -> NodeType: ...

    def __setitem__(
        self, qualified_name: QualifiedName, func_type: NodeType
    ) -> None: ...

    def get(
        self, qualified_name: QualifiedName, default: NodeType | None = None
    ) -> NodeType | None: ...
    def keys(self) -> KeysView[QualifiedName]: ...
    def items(self) -> ItemsView[QualifiedName, NodeType]: ...
    def find_with_prefix(self, prefix: str) -> list[tuple[QualifiedName, NodeType]]: ...
    def has_prefix(self, prefix: str) -> bool: ...

    def find_with_prefix_and_suffix(
        self, prefix: str, suffix: str
    ) -> list[QualifiedName]: ...

    def lua_module_members(self, module: str, name: str) -> list[QualifiedName]: ...

    def find_ending_with(self, suffix: str) -> list[QualifiedName]: ...
    def invalidate_name(self, name: str) -> None: ...

    def register_unique_qn(
        self,
        natural_qn: QualifiedName,
        start_line: int,
        start_col: int = 0,
        kind: NodeType | None = None,
        origin: str | None = None,
    ) -> QualifiedName: ...

    def claim_other_space(self, natural_qn: QualifiedName, kind: NodeType) -> bool: ...

    def type_kind(self, qualified_name: QualifiedName) -> NodeType | None: ...

    def variants(self, qualified_name: QualifiedName) -> list[QualifiedName]: ...

    def in_language(
        self, language: SupportedLanguage
    ) -> AbstractContextManager[None]: ...

    def in_language_of(
        self, qualified_name: QualifiedName
    ) -> AbstractContextManager[None]: ...

    def is_nameable(self, qualified_name: QualifiedName) -> bool: ...

    def is_nameable_in(
        self, qualified_name: QualifiedName, language: SupportedLanguage
    ) -> bool: ...

    def named_in(
        self,
        qualified_name: QualifiedName,
        language: SupportedLanguage,
        kinds: Collection[NodeType],
    ) -> QualifiedName | None: ...

    def register_source(self, qualified_name: QualifiedName, path: str) -> None: ...

    def mark_language(
        self, qualified_name: QualifiedName, language: SupportedLanguage
    ) -> None: ...

    def register_overload_qn(
        self,
        natural_qn: QualifiedName,
        signature: OverloadSignature,
        start_line: int,
        start_col: int = 0,
        declared_in_class: bool = False,
    ) -> QualifiedName: ...

    def overload_signature(
        self, qualified_name: QualifiedName
    ) -> OverloadSignature | None: ...

    def restore_overload(
        self,
        qualified_name: QualifiedName,
        signature_text: str,
        declared_in_class: bool,
    ) -> None: ...

    def add_member_alias(
        self, alias_qn: QualifiedName, target_qn: QualifiedName
    ) -> None: ...

    def member_alias_targets(
        self, alias_qn: QualifiedName
    ) -> tuple[QualifiedName, ...]: ...

    def set_non_method_members(
        self, class_qn: QualifiedName, names: Iterable[str]
    ) -> None: ...

    def binds_non_method(self, class_qn: QualifiedName, member: str) -> bool: ...

    def non_method_holders(self, member: str) -> frozenset[QualifiedName]: ...

    def alias_holders(self, member: str) -> frozenset[QualifiedName]: ...

    def mark_property(self, qualified_name: QualifiedName) -> None: ...

    def is_property(self, qualified_name: QualifiedName) -> bool: ...

    def property_names(self) -> set[str]: ...

    def mark_python_accessor(
        self, qualified_name: QualifiedName, decorators: Iterable[str]
    ) -> None: ...

    def python_property_target(
        self, qualified_name: QualifiedName, role: str
    ) -> QualifiedName | None: ...

    def mark_setter(self, qualified_name: QualifiedName) -> None: ...

    def is_setter(self, qualified_name: QualifiedName) -> bool: ...

    def setter_names(self) -> set[str]: ...

    def mark_static(self, qualified_name: QualifiedName) -> None: ...

    def is_static(self, qualified_name: QualifiedName) -> bool: ...

    def mark_object_member(self, qualified_name: QualifiedName) -> None: ...

    def is_object_member(self, qualified_name: QualifiedName) -> bool: ...

    def mark_object_binding(
        self, qualified_name: QualifiedName, binding_qn: QualifiedName, key: str
    ) -> None: ...

    def object_binding_member(
        self, binding_qn: QualifiedName, key: str
    ) -> QualifiedName | None: ...

    def has_object_bindings(self) -> bool: ...

    def has_object_binding(self, binding_qn: QualifiedName) -> bool: ...

    def mark_abstract(self, qualified_name: QualifiedName) -> None: ...

    def is_abstract(self, qualified_name: QualifiedName) -> bool: ...

    def mark_module_private(self, qualified_name: QualifiedName) -> None: ...

    def is_module_private(self, qualified_name: QualifiedName) -> bool: ...

    def mark_rust_visibility(
        self, qualified_name: QualifiedName, path: str
    ) -> None: ...

    def rust_visibility(self, qualified_name: QualifiedName) -> str | None: ...

    def mark_body_scoped_name(self, qualified_name: QualifiedName) -> None: ...

    def is_body_scoped_name(self, qualified_name: QualifiedName) -> bool: ...

    def mark_internal_linkage(
        self, qualified_name: QualifiedName, module_qn: str
    ) -> None: ...

    def internal_linkage_module(self, qualified_name: QualifiedName) -> str | None: ...

    def mark_same_definition(
        self, first: QualifiedName, second: QualifiedName
    ) -> None: ...

    def same_definition(self, qualified_name: QualifiedName) -> set[QualifiedName]: ...

    def mark_callable_params(
        self, qualified_name: QualifiedName, params: dict[str, int]
    ) -> None: ...

    def callable_params(
        self, qualified_name: QualifiedName
    ) -> dict[str, int] | None: ...

    def reserve_qns(
        self, reservations: dict[QualifiedName, tuple[int, int]]
    ) -> None: ...


class ASTCacheProtocol(Protocol):
    def __setitem__(self, key: Path, value: tuple[Node, SupportedLanguage]) -> None: ...

    def __getitem__(self, key: Path) -> tuple[Node, SupportedLanguage]: ...
    def __delitem__(self, key: Path) -> None: ...
    def __contains__(self, key: Path) -> bool: ...
    def items(self) -> ItemsView[Path, tuple[Node, SupportedLanguage]]: ...
    def load(self, key: Path) -> tuple[Node, SupportedLanguage] | None: ...


class ColumnDescriptor(Protocol):
    @property
    def name(self) -> str: ...


class LoadableProtocol(Protocol):
    def _ensure_loaded(self) -> None: ...


@runtime_checkable
class CursorProtocol(Protocol):
    def execute(
        self,
        query: str,
        params: QueryDict | Sequence[BatchParams] | BatchWrapper | None = None,
    ) -> None: ...
    def close(self) -> None: ...
    @property
    def description(self) -> Sequence[ColumnDescriptor] | None: ...
    # What a query returns, which is wider than what a write binds.
    def fetchall(self) -> list[tuple[ResultValue, ...]]: ...


@runtime_checkable
class ConnectionProtocol(Protocol):
    """The connection surface the graph ingestor relies on.

    Deliberately DB-API-shaped: `MemgraphIngestor` was written against
    `mgclient` connections, and `services.neo4j_driver` adapts the Neo4j
    driver to the same shape so one ingestor serves both engines.
    """

    def cursor(self) -> CursorProtocol: ...
    def close(self) -> None: ...


class PathValidatorProtocol(Protocol):
    @property
    def project_root(self) -> Path: ...


# What `validate_project_path` builds when it refuses a path: any result type
# constructible from these two keywords, such as the file tools' models.
class PathResultFactory[T](Protocol):
    def __call__(self, *, file_path: str, error_message: str) -> T: ...


class TreeSitterNodeProtocol(Protocol):
    @property
    def type(self) -> str: ...
    # Read-only views, so a tree-sitter Node (list[Node], bytes | None) fits.
    @property
    def children(self) -> Sequence[TreeSitterNodeProtocol]: ...
    @property
    def text(self) -> bytes | None: ...


class ConsolePrintOptions(TypedDict, total=False):
    # Rich's `Console.print` keywords, less `soft_wrap`, which the
    # terminal-aware console decides itself.
    sep: str
    end: str
    style: str | Style | None
    justify: JustifyMethod | None
    overflow: OverflowMethod | None
    no_wrap: bool | None
    emoji: bool | None
    markup: bool | None
    highlight: bool | None
    width: int | None
    height: int | None
    crop: bool
    new_line_start: bool


class GraphMetadata(TypedDict):
    total_nodes: int
    total_relationships: int
    exported_at: str
    # Only on a scoped export (`cgr export -n`, issue #2410).
    projects: NotRequired[list[str]]


class NodeData(TypedDict):
    node_id: int
    labels: list[str]
    properties: dict[str, PropertyValue]


class RelationshipData(TypedDict):
    from_id: int
    to_id: int
    type: str
    properties: dict[str, PropertyValue]


class GraphData(TypedDict):
    nodes: list[NodeData] | list[ResultRow]
    relationships: list[RelationshipData] | list[ResultRow]
    metadata: GraphMetadata


class GraphSummary(TypedDict):
    total_nodes: int
    total_relationships: int
    node_labels: dict[str, int]
    relationship_types: dict[str, int]
    metadata: GraphMetadata


class EmbeddingQueryResult(TypedDict):
    node_id: int
    qualified_name: str
    label: NodeLabel
    start_line: int | None
    end_line: int | None
    path: str | None


class EmbeddingSymbol(NamedTuple):
    """The function or method an embedding belongs to, by what a re-parse keeps.

    The label is part of it because the graph's identity constraints are per
    label: a Function and a Method may share a qualified name and still be
    two nodes, each with an embedding of its own.
    """

    label: NodeLabel
    qualified_name: str


# One embedding to store: the node it answers for, its vector, its symbol.
type EmbeddingPoint = tuple[int, list[float], EmbeddingSymbol]


class SemanticSearchResult(TypedDict):
    node_id: int
    qualified_name: str
    name: str
    type: str
    score: float


class JavaClassInfo(TypedDict):
    name: str | None
    type: str
    superclass: str | None
    interfaces: list[str]
    modifiers: list[str]
    type_parameters: list[str]


class JavaOverloadRank(NamedTuple):
    """How well one Java overload fits a call's argument types; smaller is
    better. `unproven` counts the arguments whose conversion could be neither
    proven nor ruled out, so it decides first; then the summed conversion
    ranks (JLS 5.3); then the summed distances up the argument types'
    hierarchies, which make the nearest supertype the most specific."""

    unproven: int
    conversions: int
    distance: int


class JavaSupertypes(NamedTuple):
    """What one Java argument type widens to. `depths` maps each supertype
    found, by simple name, to its distance up the hierarchy; `unreachable`
    holds the candidates' parameter types it provably cannot reach, because
    the whole hierarchy is visible or a JDK type cannot extend a project one.
    Any other parameter type stays possible. `refs` keeps each supertype as
    the walk resolved it, at its distance, `project` the ones that are
    project types, and `complete` whether the walk saw every supertype: a
    parameter sharing a simple name with one counts it only when it names
    that very type."""

    depths: Mapping[str, int]
    unreachable: frozenset[str]
    # The argument's type as the caller's file resolves it, and as written,
    # when a candidate parameter shares its simple name and that name may
    # denote another type.
    qualified: str | None = None
    written: str | None = None
    refs: Mapping[str, int] = MappingProxyType({})
    project: frozenset[str] = frozenset()
    complete: bool = False


class JavaCandidateLookups(NamedTuple):
    """What ranking reads from a Java overload's declaration, only when a
    parameter calls for it: the type variables it may name, the types its
    parameters name as its own file resolves them (None where unsure), and
    what the element type of its trailing `T...` widens to."""

    type_variables: Callable[[str], frozenset[str]]
    parameter_types: Callable[[str], tuple[str | None, ...]]
    tail_supertypes: Callable[[str], JavaSupertypes]


class JavaMethodInfo(TypedDict):
    name: str | None
    type: str
    return_type: str | None
    parameters: list[str]
    modifiers: list[str]
    type_parameters: list[str]
    annotations: list[str]


class JavaFieldInfo(TypedDict):
    name: str | None
    type: str | None
    modifiers: list[str]
    annotations: list[str]


class JavaAnnotationInfo(TypedDict):
    name: str | None
    arguments: list[str]


class JavaMethodCallInfo(TypedDict):
    name: str | None
    object: str | None
    arguments: int


class JavaMethodReferenceParts(NamedTuple):
    # `method_name` is None for a constructor reference (`Type::new`).
    receiver: ASTNode
    method_name: str | None


class CSharpCallShape(NamedTuple):
    """How a C# method may be called: the arguments every call must pass
    (parameters with neither a default nor `params`), whether a `params`
    tail takes extra arguments, whether it is static, and the type
    parameters it declares itself (`M<T, U>` -> ("T", "U"))."""

    required: int
    variadic: bool
    is_static: bool
    type_parameters: tuple[str, ...] = ()
    # (type parameter, type it is constrained to), one per type written in
    # a `where` clause: `where T : Person` -> (("T", "Person"),).
    constraints: tuple[tuple[str, str], ...] = ()
    # The parameters' names, in declared order, which a named argument binds
    # by (`M(y: 1)`); empty when not known.
    names: tuple[str, ...] = ()
    # The return type as written (`Widget[]`, `List<Widget>`), "" for none.
    returns: str = ""
    # How each parameter is passed, in declared order ("ref", "out", "in",
    # "ref readonly", "" by value); empty when every one is by value.
    modes: tuple[str, ...] = ()
    # Whether it overrides a base's virtual method (`override`), which it
    # stands for in overload resolution.
    overrides: bool = False
    # The parameters' types as written, in declared order, a trailing `?`
    # kept (`T?`, `Point?`), which the qn's signature drops; empty when not
    # known.
    types: tuple[str, ...] = ()


class LuaMemberAlias(NamedTuple):
    """A table field naming a local function or a required module's member.

    `declared` means the field holds the function declared under `name`,
    whatever is assigned to `name` later."""

    module_qn: str
    name: str
    imported: bool
    declared: bool = False


class JavaStaticImport(NamedTuple):
    """One Java `import static` declaration: the class whose static members
    it brings into scope, and the member it names (`import static C.m;`), or
    None for the on-demand form (`import static C.*;`)."""

    class_path: str
    member: str | None


class GraphRowsPage[Row](TypedDict):
    """A graph tool's answer cut to its row cap (issue #2815)."""

    rows: list[Row]
    total: int
    truncated: bool
    hint: str


class CgrignorePatterns(NamedTuple):
    exclude: frozenset[str]
    unignore: frozenset[str]


class IndexEngineSelection(NamedTuple):
    """What `CGR_INDEX_ENGINE` asks for, before the build has its say: the
    engine for every language the value does not name, and the engine each
    named language asked for. Either may be `auto`."""

    default: IndexEngine
    languages: Mapping[SupportedLanguage, IndexEngine] = MappingProxyType({})


class FileRoute(NamedTuple):
    """How `GraphUpdater._route` indexes one file: the tier that takes it, and
    the language of the loaded grammar that reads it from disk, which is None
    unless the tier is tree-sitter or libclang's. A notebook's cells are read
    as Python by the notebook tier, not by a grammar from its bytes."""

    tier: FileTier
    language: SupportedLanguage | None = None


class PlannedFile(NamedTuple):
    """One file of the file plan hand-off (docs/reports/PHASE1_SEAMS.md,
    section 3): its path from the repository root with `/`, how `_route`
    indexes it, and the hash the run records for it in the hash cache, None
    when it records none (a file that vanished mid-run)."""

    path: str
    route: FileRoute
    md5: str | None


class EngineDefinition(NamedTuple):
    """A definition the Rust engine registered, in the order it did: the
    name it took, the natural name it asked for, its label and own name,
    where it starts (line from 1, column from 0), and the file it carried
    as its origin, for a name another file may declare again."""

    qualified_name: str
    natural: str
    label: NodeType
    name: str
    line: int
    column: int
    origin: str | None


class HeldName(NamedTuple):
    """A name another language's definition holds in the registry, as the
    Rust engine takes it into its naming (`Registry::hold`): the name, the
    natural name it is a variant of (itself when plain), and for a variant
    the line it names, the column that line is claimed at and the file it
    carried, if any."""

    qualified_name: str
    natural: str
    line: int
    column: int
    origin: str | None


class GoBuildConstraint(NamedTuple):
    """Which builds compile a Go file, or hold a pair of an interface and its
    implementer: a tag (`op` "tag", `name` set), its negation ("not"), or an
    all-of ("and") or any-of ("or") of `parts`, an empty all-of holding in
    every build and an empty any-of in none; "unknown" for one the engine
    does not read. `size` counts its nodes and `depth` its nesting."""

    op: str
    name: str = ""
    parts: tuple[GoBuildConstraint, ...] = ()
    size: int = 1
    depth: int = 1


class GoSignature(NamedTuple):
    """A Go method's parameter and result types as declared, one per
    parameter or result (`a, b int` declares two). `results` is None when the
    declaration could not be read."""

    params: tuple[str, ...]
    results: tuple[str, ...] | None


class GoMethodSpec(NamedTuple):
    """A Go method's signature, its package (`dir:clause`) and its
    repo-relative file."""

    signature: GoSignature
    package: str
    file: str


class GoInterfaceDecl(NamedTuple):
    """The types a Go interface embeds, as written, its package and its
    repo-relative file."""

    embeds: tuple[str, ...]
    package: str
    file: str


class GoIndexParts(NamedTuple):
    """Go's part of the Rust engine's project index (docs/reports/
    PHASE3_GO.md, section 3), as Python's registries hold it: the Go
    modules and their files, the definitions in registration order, each
    class's parents, each Go module's imports, and Go's own tables (package
    clauses, method signatures, free functions' first results, each Go
    file's build constraint, by its path from the root, and each
    interface's embeds as written, in registration order)."""

    modules: Mapping[str, Path]
    definitions: Sequence[EngineDefinition]
    parents: Mapping[str, Sequence[str]]
    imports: Mapping[str, Mapping[str, str]]
    packages: Mapping[str, str]
    methods: Mapping[str, GoMethodSpec]
    return_types: Mapping[str, str]
    builds: Mapping[str, GoBuildConstraint]
    interfaces: Mapping[str, GoInterfaceDecl]
    # The names other languages held, which the engine named around.
    held: Sequence[HeldName] = ()
    # The Go files, by their path from the root, the engine could not read:
    # they claim nothing, so their rows are missing (PR #3959 review).
    unreadable: Sequence[str] = ()


# A row the Go engine's interface link writes, as the ingestor takes it: a
# relationship `(start label, start qn, rel_type, end label, end qn,
# properties or None)`, each end found by its qualified name, or a node
# `(label, properties)`.
type GoLinkRelationship = tuple[
    str, str, str, str, str, list[tuple[str, PropertyValue]] | None
]
type GoLinkNode = tuple[str, list[tuple[str, PropertyValue]]]


class GoLinkParts(NamedTuple):
    """What the Rust engine's join and interface link answer (docs/
    reports/PHASE3_GO.md, section 3, stages 5 and 6): their rows, in the
    order Python writes them, the (interface, implementer) pairs go/types
    proved and those matched by name, each interface's embedded
    first-party interfaces, and the builds each pair holds in."""

    relationships: Sequence[GoLinkRelationship]
    nodes: Sequence[GoLinkNode]
    proven: Sequence[tuple[str, str]]
    guessed: Sequence[tuple[str, str]]
    parents: Mapping[str, list[str]]
    pair_builds: Mapping[tuple[str, str], GoBuildConstraint]


# A row the Go engine's call pass writes, as the ingestor takes it: `(start
# label, start qn, rel_type, end label, end qn, properties)`, each end found
# by its qualified name.
type GoCallRow = tuple[str, str, str, str, str, list[tuple[str, PropertyValue]]]
# A Go or JS/TS file as the callable-flow closure reads it on the engine
# (`go_engine.go_flow_scans`, `js_ts_engine.js_ts_flow_scans`): each function
# as (name, parameters, invoked positions, forwards as (callee, position,
# keyword, parameter), returned names); the type names; the factories whose
# result its calls call; each argument a call hands on as (callee, position,
# keyword, name or None); and the locals it assigns. No argument in these
# languages has a keyword.
type EngineFlowFunction = tuple[
    str, list[str], list[int], list[tuple[str, int, None, int]], list[str]
]
type EngineFlowScan = tuple[
    list[EngineFlowFunction],
    list[str],
    list[str],
    list[tuple[str, int, None, str | None]],
    list[str],
]
# What `resolve_function_call` answers for a Go call, with its verdict.
type GoCallee = tuple[tuple[NodeType, str] | None, EdgeResolution]


class GoCaller(NamedTuple):
    """One Go caller as the I/O group's walks read it from the Rust engine
    (docs/reports/PHASE3_GO.md, section 5), where Python's call pass would
    reach it: its node's kind and byte span in the file's tree, its
    qualified name, its label (`Module` for the file's module-scope pass)
    and the type a method's calls are made in, its local variable types,
    its positional parameter slots (None where a slot binds no name) with
    the index of its variadic slot, and the callee `resolve_function_call`
    binds each call under it to, keyed as the type checker keys a site,
    with that binding's verdict."""

    kind: str
    start_byte: int
    end_byte: int
    qualified_name: str
    label: str
    class_context: str | None
    local_types: dict[str, str]
    parameter_slots: tuple[list[str | None], int | None]
    callees: Mapping[CallSiteKey, GoCallee]


class GoFileCalls(NamedTuple):
    """What the Rust engine's call pass answers for one Go file (docs/
    reports/PHASE3_GO.md, section 3, stage 7): its path from the root, its
    module, its CALLS, INSTANTIATES and REFERENCES rows in the order Python
    writes them, the names its calls left unresolved, with the I/O group on
    its callers as that group's walks read them, and the md5 of the bytes
    the pass read."""

    path: str
    module_qn: str
    rows: Sequence[GoCallRow]
    unresolved: Sequence[str]
    callers: Sequence[GoCaller] = ()
    digest: str | None = None


class GoCallParts(NamedTuple):
    """The Rust engine's call pass for a run: each Go file's walk, in walk
    order, the rows the callable flow's finalize writes after them, the
    files it could not read again, whose calls are missing, and those it
    read again as other bytes than its index was read from, whose calls and
    callable flow it left out."""

    files: Sequence[GoFileCalls]
    flow_rows: Sequence[GoCallRow]
    unreadable: Sequence[str]
    apart: Sequence[str] = ()


class GoDefinitionRow(NamedTuple):
    """One node row the Rust engine reads for a Go file (docs/reports/
    PHASE3_GO.md, section 3, stage 4): the node's label, its qualified name
    and the properties pass 2 writes on it, but the file's path."""

    label: NodeLabel
    qualified_name: str
    properties: PropertyDict


class GoDefinitionFile(NamedTuple):
    """A Go file's node rows as the Rust engine reads them: its path from
    the root, then its Module's row, its definitions' in registration order
    and its receiver methods' as stage 6 placed them."""

    path: str
    rows: Sequence[GoDefinitionRow]


class JsTsClaim(NamedTuple):
    """A JS/TS file the Rust engine reads (docs/reports/PHASE4_JSTS.md,
    section 3, stage 4): its path from the root, the language it is read as
    and the module name the run gave it."""

    path: str
    language: str
    module_qn: str


class PythonClaim(NamedTuple):
    """A Python file the Rust engine reads (docs/reports/PHASE4_PYTHON.md,
    section 3): its path from the root and the module name the run gave
    it."""

    path: str
    module_qn: str


class PythonImport(NamedTuple):
    """An import statement of a Python file as it is written."""

    # Its start line from 1 and column, and its end's.
    site: tuple[int, int, int, int]
    # Why it does not run when the module is imported; None when it does.
    scope: ImportScope | None
    # Under an `if` or a `try`, so another statement may bind its names.
    conditional: bool
    # The dots before a `from` import's module and the module's name, "" for
    # none; None for an `import`.
    module: tuple[int, str] | None
    # Each name as written and the one it is bound to, None for a module an
    # `import` gives no alias.
    names: list[tuple[str, str | None]]
    # `from m import *`.
    star: bool


class PythonImportEdge(NamedTuple):
    """An IMPORTS edge of a Python module before its target is settled: the
    name the import means and its site, as `DeferredImportEdge` holds them."""

    full_name: str
    site: PropertyDict


class PythonImportTables(NamedTuple):
    """What a Python module's imports bind, as the import processor keeps
    it."""

    # Each name and its target, a star import as `*module`.
    mapping: dict[str, str]
    # The names by the statement that bound each last; None where that is the
    # order of `mapping`.
    binding_order: tuple[str, ...] | None
    # Where the statement that bound each last stands, as its IMPORTS edge
    # says it.
    sites: dict[str, PropertyDict]
    # Every target of a name that two imports bind apart.
    rebinds: dict[str, set[str]]
    # The names first bound under an `if` or a `try`.
    conditional: set[str]
    edges: list[PythonImportEdge]

    @property
    def import_scopes(self) -> dict[str, ImportScope]:
        """The names whose last import does not run with the module."""
        return {
            name: ImportScope(site[KEY_IMPORT_SCOPE])
            for name, site in self.sites.items()
            if KEY_IMPORT_SCOPE in site
        }


class PythonDefinitionFile(NamedTuple):
    """What the Rust engine reads of a Python file: its path from the root,
    its module's name, the md5 of the bytes it read, as lowercase hex, and its node rows in
    pass 2's order, the Module's first, each as `GoDefinitionRow` holds a Go
    node's."""

    path: str
    module_qn: str
    digest: str
    rows: Sequence[GoDefinitionRow]
    # The names `__all__` lists; None where the module sets none, or not in a
    # way the source spells out.
    exported: frozenset[str] | None
    # The `import`s, then the `from` imports, each in source order.
    imports: list[PythonImport]
    bindings: PythonImportTables
    # What its names hold once it has run; None where its statements nest
    # deeper than CPython reads.
    runtime: PythonRuntimeExports | None
    # What contains each of `rows`, in their order, then what declares each of
    # `members`; none from a file read outside a run's fold, as another file
    # may hold a parent's name.
    relationships: Sequence[GoDefinitionLink]
    # Its constants, its parameters, its fields and its enums' members, of the
    # capture groups the run turns on, as pass 2 writes them.
    members: Sequence[GoDefinitionRow]
    # What its pass 2 queues for the passes after stage 6.
    pending: GoPendingFacts
    # The byte each `@overload` stub starts at that pass 2 leaves out for the
    # definition it describes.
    overloads: frozenset[int]
    # The parameters a definition's body calls, with their places, by the
    # definition's own in `rows`.
    invoked: Mapping[int, dict[str, int]]


class PythonSlotDefinition(NamedTuple):
    """A definition of a Python file read ahead of pass 2, as pass 2 registers
    it at the file's place in the walk: the name it asks for, below its
    class's for a method and else below its module's, the name it is found
    by, its label, where it starts, and its class's place among the file's
    definitions, None for one that is no method."""

    below: str
    name: str
    label: NodeType
    line: int
    column: int
    owner: int | None


class PythonSlotFile(NamedTuple):
    """A Python file read ahead of pass 2 (`python_engine.python_read_ahead`):
    the md5 of the bytes read, the module the claims named, its definitions in
    the order pass 2 registers them, the names kept for a class from a
    function above it, each below the module's with where the class starts
    (issue #2621), and the names an invalid byte cut short (issue #1810)."""

    digest: str
    module_qn: str
    definitions: Sequence[PythonSlotDefinition]
    reserved: Mapping[str, tuple[int, int]]
    cut_names: Sequence[str]


class PythonBase(NamedTuple):
    """A base of a Python class: the class, the base's place among its bases,
    the name pass 2 gives it, what stage 6 names it, None for a base with no
    edge, which keeps the first name, whether that is outside the project, and
    the site its INHERITS edge says."""

    child: str
    base_index: int
    deferred: str
    parent: str | None
    external: bool
    site: SiteSpan


class PythonIndexParts(NamedTuple):
    """The Rust engine's fold of a run's Python files: every module of the run
    and its file's path from the root, each Python file it read and each
    definition they register, both in pass 2's order, the classes' bases, the
    paths of the files it could not read, and what says where a name leads.
    What the files import is pointed at the modules Python loads, as stage 6
    points it."""

    modules: dict[str, str]
    files: list[PythonDefinitionFile]
    definitions: list[EngineDefinition]
    bases: list[PythonBase]
    unreadable: tuple[str, ...]
    linked: PythonLinkedHandle


class JsTsExtras(NamedTuple):
    """The tables pass 2's module extras fill for one JS/TS file: the
    definition a direct `module.exports = function ...` exports, the label
    and name of each one an invoked direct export calls at load, and the
    definition the ESM default export names."""

    direct_export: str | None
    load_calls: Sequence[tuple[str, str]]
    default_export: str | None


class JsTsParentRef(NamedTuple):
    """A JS/TS class's parent as written, where, and what the module's
    imports bind that name to, when they bind it and were resolved; any
    other parent is resolved against the registry as the walk stands."""

    written: str
    site: tuple[int, int, int, int]
    imported: str | None


class JsTsClassParents(NamedTuple):
    """One JS/TS class's parents as the class pass reads them: its name and
    label, whether its `extends` add to a same-named TypeScript twin's, and
    its `extends` and `implements` as written."""

    qualified_name: str
    label: str
    append: bool
    extends: Sequence[JsTsParentRef]
    implements: Sequence[JsTsParentRef]


class JsTsImports(NamedTuple):
    """One JS/TS module's import tables as the import processor fills them:
    its import map, each binding's site, the names it imports from a
    non-standard scheme and from a workspace package, the locals it
    destructured from a module's object, the imports that bind no local name
    (a side-effect import, an `export * as ns`) with their sites, the
    relative specifiers naming no file, the IMPORTS edges the CommonJS
    destructuring fallback defers, and the module each `import(...)` loads,
    None for one it cannot tell, by the byte it starts at."""

    mapping: dict[str, str]
    sites: dict[str, PropertyDict]
    bare: frozenset[str]
    package: frozenset[str]
    members: frozenset[str]
    unbound: Sequence[tuple[str, PropertyDict]]
    unresolved: Sequence[str]
    missing: Sequence[str]
    dynamic: dict[int, str | None]


class JsTsDefinitionFile(NamedTuple):
    """What the Rust engine reads of a JS/TS file: its path from the root,
    the md5 of the bytes it read, as lowercase hex, its node rows in pass
    2's order, the Module's first, each as `GoDefinitionRow` holds a Go
    node's, the module extras' tables, each class's parents, and its import
    tables when the read was given the import processor to resolve them."""

    path: str
    digest: str
    rows: Sequence[GoDefinitionRow]
    extras: JsTsExtras
    classes: Sequence[JsTsClassParents]
    imports: JsTsImports | None


class JsTsExport(NamedTuple):
    """What a name a JS/TS module exports stands for: the binding, and
    whether that is one of the module's own (`local`), another module's
    export (`reexport`), a whole module (`namespace`) or a property
    destructured from another module's object (`member`)."""

    target: str
    kind: str


class JsTsPrototypeParent(NamedTuple):
    """A constructor's base as a prototype link names it (`util.inherits`,
    `B.prototype = Object.create(A.prototype)`): its place among the
    constructor's parents, None where it is one of them already, and where
    the base is written."""

    child: str
    parent: str
    base_index: int | None
    site: tuple[int, int, int, int]


class JsTsFoldedFile(NamedTuple):
    """One JS/TS file as the Rust engine's fold registered it: the module the
    claims named, what it read of the file under that name, each class's
    `extends` and `implements` as the class pass resolved them, the
    module's export table, the Symbol constants it mints by name, the start
    bytes of its folded overload signatures (TypeScript's alone), whether
    the fold read it again over the project's registry, a name it asked about
    being taken before it, the bases its prototype links name, how many of
    the index's definitions are its own, and its language."""

    module_qn: str
    file: JsTsDefinitionFile
    bases: Sequence[tuple[Sequence[str], Sequence[str]]]
    exports: Mapping[str, JsTsExport]
    symbols: frozenset[str]
    overloads: frozenset[int] | None
    reread: bool
    prototypes: Sequence[JsTsPrototypeParent]
    registered: int
    language: SupportedLanguage


class JsTsResolved(NamedTuple):
    """What the Rust engine's module resolution makes of one specifier
    (docs/reports/PHASE4_JSTS.md, section 4): the module or external name it
    names, whether that is a package, whether it is relative and names no
    file (`_note_unresolved_js_specifier`), and whether, written with its
    extension, it names a folder holding only an `index`
    (`_js_missing_file_modules`)."""

    module_qn: str
    is_package: bool
    unresolved: bool
    missing: bool


class JsTsResolution(NamedTuple):
    """The Rust engine's module resolution of a project: each request's
    answer, in order; the project index hand-off's `js_package` and
    `js_tsconfig` lines it writes, sorted; and each manifest and tsconfig it
    read, by its path from the root, with the md5 of the bytes read, None
    where it could not be read."""

    answers: Sequence[JsTsResolved]
    lines: Sequence[str]
    reads: tuple[tuple[str, str | None], ...]


class JsTsCompilerImport(NamedTuple):
    """An import the TypeScript compiler resolved (`TsBindings`): the file's
    path from the root, the specifier and whether a `require` reads it, with
    the module or external name it names and whether that is a package."""

    path: str
    specifier: str
    require: bool
    module_qn: str
    is_package: bool


class JsTsCompilerBases(NamedTuple):
    """What the TypeScript compiler says a base written at a place names: the
    graph's definitions, or none for one declared outside the project."""

    path: str
    line: int
    column: int
    names: list[str]


class JsTsCompilerLinks(NamedTuple):
    """The TypeScript compiler's answers the Rust engine's fold takes before
    its own (docs/reports/PHASE4_JSTS.md, section 2, "The compiler's
    facts"): the module each import names, and what each base names."""

    imports: Sequence[JsTsCompilerImport]
    bases: Sequence[JsTsCompilerBases]


class JsTsCompilerCalls(NamedTuple):
    """The TypeScript compiler's answers the Rust engine's calls take before
    their own (docs/reports/PHASE4_JSTS.md, section 2, "The compiler's
    facts"), each by its file's path from the root, line and byte column: the
    class an expression evaluates to; what the call of a name reaches, None
    for nothing of the project's; and the functions it saw assigned to a
    called member that a type only declares."""

    expression_types: Mapping[tuple[str, int, int], str] = {}
    calls: Mapping[tuple[str, int, int, str], tuple[str, str] | None] = {}
    members: Mapping[tuple[str, int, int, str], list[tuple[str, str]]] = {}


class JsTsLocation(NamedTuple):
    """Where a JS/TS function or method starts (line from 1, byte column) and
    what is registered there, as `FunctionLocation` holds it."""

    line: int
    column: int
    label: str
    qualified_name: str
    container_qn: str | None
    is_named: bool


class JsTsSlotDefinition(NamedTuple):
    """A definition of a JS/TS file read ahead of pass 2, as pass 2 registers
    it at the file's place in the walk: the name it asks for and the one it
    takes where no other file holds it, what it is found by besides its last
    part, its label, whether pass 2 says its kind as it asks (`kind` of
    `register_unique_qn`), and where it starts."""

    natural: str
    qualified_name: str
    name: str
    label: NodeType
    typed: bool
    line: int
    column: int


class JsTsSlotFile(NamedTuple):
    """A JS/TS file read ahead of pass 2 (`js_ts_engine.js_ts_read_ahead`):
    the md5 of the bytes read, the module the claims named, its definitions
    in the order pass 2 registers them, where its functions and methods
    start, and the names an invalid byte cut short (issue #1810)."""

    digest: str
    module_qn: str
    definitions: Sequence[JsTsSlotDefinition]
    locations: Sequence[JsTsLocation]
    cut_names: Sequence[str]


class JsTsIndexOptions(TypedDict, total=False):
    """What the Rust engine's JS/TS fold is asked for only when wanted, as
    an extension from before phase 4's step 7 knows no such arguments."""

    calls: bool
    compiler: JsTsCompilerLinks
    # The longest value a constant's node keeps, in characters.
    constant_limit: int
    read: JsTsReadHandle


class JsTsMemberGroups(NamedTuple):
    """The capture groups a run writes JS/TS's and Python's definitions'
    members for, as the Rust engine's folds read them: `parameters` each
    callable's Parameter nodes, `fields` each class's and interface's Field
    nodes, `variants` (`enum_variants`) each TypeScript and Python enum's
    EnumVariant nodes, `constants` each module's Constant nodes."""

    parameters: bool = False
    fields: bool = False
    variants: bool = False
    constants: bool = False


class JsTsIndexParts(NamedTuple):
    """The Rust engine's JS/TS index (docs/reports/PHASE4_JSTS.md, section
    3): every module the run's claims name, by qualified name, with its path
    from the root; each JS/TS file folded, in walk order; each definition
    the JS/TS files registered, in order; the label each name's entry holds;
    when the fold was asked for its index, else empty, each simple name with
    the JS/TS definitions it finds, each class's parents and the project
    index hand-off's JS/TS sections as the engine writes them;
    the JS/TS files it could not read; the rows of each file the fold was
    asked to build them for (`JsTsDefinitionRows`), in walk order; and each
    manifest and tsconfig its module resolution read, by its path from the
    root, with the md5 of the bytes read, None where it could not be
    read; and, when the fold was asked for it, what the run's calls are
    asked with (`js_ts_engine.js_ts_local_types`)."""

    modules: Mapping[str, str]
    files: Sequence[JsTsFoldedFile]
    definitions: Sequence[EngineDefinition]
    labels: Mapping[str, NodeType]
    simple_names: Mapping[str, frozenset[str]]
    parents: Mapping[str, Sequence[str]]
    index_text: str
    unreadable: tuple[str, ...]
    rows: Sequence[JsTsDefinitionRows] = ()
    resolution_reads: tuple[tuple[str, str | None], ...] = ()
    linked: JsTsLinkedHandle | None = None


class JsTsLocalTypes(NamedTuple):
    """The variables of a JS/TS caller as its calls read them: each one's
    class, and where in the source it holds another, `(start byte, end byte,
    variable, class)`, an empty class for one unknown there."""

    types: dict[str, str]
    spans: list[tuple[int, int, str, str]]


class JsTsAccessorCaller(NamedTuple):
    """A JS/TS caller whose member accesses the Rust engine reads: its node
    by its start byte, end byte and kind, its qualified name, the class it is
    a member of, whether the node itself is read and not its children alone
    (a class field's value), and whether its variables' types
    (`JsTsLocalTypes`) say what they hold."""

    start: int
    end: int
    kind: str
    qualified_name: str
    class_qn: str | None = None
    include_root: bool = False
    typed: bool = True


class JsTsAccessorUse(NamedTuple):
    """A member access that runs a getter or a setter: where it is, the
    accessor's label and qualified name, and whether several of the name
    stand on that side of the class."""

    start: int
    end: int
    label: str
    qualified_name: str
    is_overload: bool


class JsTsNameQuery(NamedTuple):
    """The name of a JS/TS call the Rust engine resolves: the name with its
    receiver, the classes of the variables its caller sees, the class the
    caller is a member of, its qualified name and its node by its start byte,
    end byte and kind, the byte the call starts at, what the call is made on
    (`cs.CallReceiver`), whether the declarations the module binds bare names
    to count, and whether it is a JSX tag's name, which the resolver is asked
    as no language's."""

    name: str
    local_types: dict[str, str] = {}
    class_qn: str | None = None
    caller_qn: str | None = None
    caller: tuple[int, int, str] | None = None
    point: int | None = None
    receiver: str = "other"
    binds_bare: bool = True
    is_tag: bool = False


class JsTsResolvedName(NamedTuple):
    """What the name of a JS/TS call resolves to: the callee's label and
    qualified name, or None; how it was found (`cs.EdgeResolution` or
    `cs.HeuristicKind`); for a pick among definitions of the name, the pick
    and how many they were; and the definition a binding named, which no
    later step may spread over its namesakes."""

    callee: tuple[str, str] | None
    verdict: str
    winner: tuple[str, int] | None
    bound_member: str | None


class JsTsCallsQuery(NamedTuple):
    """A JS/TS caller whose calls the Rust engine resolves: its node by its
    start byte, end byte and kind, its qualified name, the class it is a
    member of, and its calls' nodes in the order they are resolved in."""

    node: tuple[int, int, str]
    qualified_name: str
    class_qn: str | None
    calls: list[tuple[int, int, str]]


class JsTsCallee(NamedTuple):
    """What a JS/TS call calls: the name it is written by, None for one that
    has none, and what the call pass makes of the name, as
    `JsTsResolvedName` has it."""

    name: str | None
    callee: tuple[str, str] | None
    verdict: str
    winner: tuple[str, int] | None
    bound_member: str | None


class JsTsCallEdge(NamedTuple):
    """A relationship a JS/TS call writes from its caller: its type, the
    label and qualified name of what it reaches, and the properties of the
    call's site, how sure it is included."""

    rel_type: str
    label: str
    qualified_name: str
    properties: PropertyDict


class JsTsCallEdges(NamedTuple):
    """What a JS/TS call writes: its relationships, in order, and the names
    it leaves unresolved, for the file that defines one later."""

    edges: list[JsTsCallEdge]
    unresolved: list[str]


class JsTsCaller(NamedTuple):
    """One JS/TS caller as the I/O group's walks read it from the Rust engine
    (docs/reports/PHASE4_JSTS.md, section 6), where Python's call pass would
    reach it: its node's kind and byte span in the file's tree, its qualified
    name, its label (`Module` for the file itself), and what
    `resolve_function_call` binds each call under it to, None for one that
    reaches no definition, by the call's first byte and the one past its
    last."""

    kind: str
    start_byte: int
    end_byte: int
    qualified_name: str
    label: str
    callees: Mapping[tuple[int, int], tuple[NodeType, str] | None]


class JsTsFileEdges(NamedTuple):
    """What a JS/TS file writes of its calls and of what it refers to: its
    rows, in the order Python writes them, and the names it leaves
    unresolved, for the file that defines one later; with the I/O group on,
    its callers as that group's walks read them; and the md5 of the bytes
    the engine read, None for a file it could not."""

    rows: list[GoCallRow]
    unresolved: list[str]
    callers: Sequence[JsTsCaller] = ()
    digest: str | None = None


class JsTsRunEdges(NamedTuple):
    """What a run's JS/TS files write of their calls: each file's by its
    module, and the rows that take all of them, from a function that calls
    its parameter to what the parameter was given, and from the call of what
    a factory returned to that; and what those rows take of each file walked
    so far, which the updater's next run starts from."""

    files: dict[str, JsTsFileEdges]
    followed: list[GoCallRow]
    flows: JsTsFlowsHandle


class GoDefinitionLink(NamedTuple):
    """A relationship row the Rust engine builds for a Go file: what
    contains its Module or one of its definitions, or declares one of its
    parameters or fields, `start -[rel_type]-> end`, with the properties
    Python passes it (a parameter's place), when it passes any."""

    start: NodeIdentifier
    rel_type: RelationshipType
    end: NodeIdentifier
    properties: PropertyDict | None = None


class GoDefinitionRows(NamedTuple):
    """A Go file's rows as the Rust engine builds them (docs/reports/
    PHASE3_GO.md, section 3, "The rows"): its path from the root, its node
    rows as `GoDefinitionFile` holds them, the relationship rows that
    contain its Module and each of its definitions, and the md5 of the
    bytes the engine read them from, as lowercase hex (None when it read
    none)."""

    path: str
    nodes: Sequence[GoDefinitionRow]
    relationships: Sequence[GoDefinitionLink]
    digest: str | None = None


class JsTsDefinitionRows(NamedTuple):
    """A JS/TS file's rows as the Rust engine builds them (docs/reports/
    PHASE4_JSTS.md, section 3, "The rows"): its path from the root, its node
    rows as pass 2 first writes them, its members' (constants, parameters,
    fields, enum variants) among them when the capture groups ask for those,
    the nodes pass 2 writes again with a property or two (its Module's unresolved
    specifiers, a direct export's mark), the relationship rows that contain
    its Module and each of its definitions with the module extras' INHERITS
    and CALLS and what declares each member, and the md5 of the bytes the
    engine read them from, as lowercase hex; and what its pass 2 queues for
    the passes after stage 6 (type facts, members' types, IMPORTS entries),
    in Python's order, None where it was not read."""

    path: str
    nodes: Sequence[GoDefinitionRow]
    updates: Sequence[GoDefinitionRow]
    relationships: Sequence[GoDefinitionLink]
    digest: str
    pending: GoPendingFacts | None = None


class GoFileProps(NamedTuple):
    """What the run adds to a Go file's rows from the engine, as they are
    its file's rather than its source's: the properties every definition's
    node holds (its paths), and those its Module's does (its paths, its
    flow mark and its generator)."""

    definition: PropertyDict
    module: PropertyDict


class GoProjectIndex(NamedTuple):
    """Go's own tables, as the definition processor keeps them once the
    interface link has run (docs/reports/PHASE3_GO.md, section 6): each
    module's package clause, each method's signature, each interface's
    embeds, the (interface, implementer) pairs go/types proved and those
    matched by name, the builds each pair holds in, each free function's
    first result, and each file's build constraint."""

    packages: Mapping[str, str]
    methods: Mapping[str, GoMethodSpec]
    interfaces: Mapping[str, GoInterfaceDecl]
    proven: Iterable[tuple[str, str]]
    guessed: Iterable[tuple[str, str]]
    pair_builds: Mapping[tuple[str, str], GoBuildConstraint]
    return_types: Mapping[str, str]
    builds: Mapping[str, GoBuildConstraint]


# The prefix a specifier starts with, or the whole of one, the path it stands
# for and whether it is a prefix.
type TsAlias = tuple[str, str, bool]


class TsconfigRules(NamedTuple):
    """Effective options of a tsconfig or jsconfig, following extends.

    Paths and target prefixes are relative to the repo root. Only the first
    config in a directory governs imports from that directory.
    """

    path: str
    directory: str
    aliases: tuple[TsAlias, ...]
    governs: bool
    base_url: str | None
    custom_conditions: frozenset[str]


class JsProjectIndex(NamedTuple):
    """JS/TS's own tables, as the import and definition processors keep them
    once the deferred definitions are resolved (docs/reports/PHASE4_JSTS.md,
    section 7): what each module exports under each name, each module's ESM
    default export and its CommonJS whole-module export, the workspace
    packages by name with their folders, the tsconfig files with the rules
    each gives, and the start bytes of each module's folded overload
    signatures."""

    exports: Mapping[str, Mapping[str, JsExport]]
    default_exports: Mapping[str, str]
    commonjs_exports: Mapping[str, str]
    packages: Iterable[tuple[str, Path]]
    tsconfigs: Iterable[TsconfigRules]
    overloads: Mapping[str, frozenset[int]]


class JsTsModuleTables(NamedTuple):
    """The JS/TS tables pass 2 fills for each module it parses, keyed by
    module: its ESM default export, its CommonJS whole-module export and the
    start bytes of its folded overload signatures."""

    default_exports: dict[str, str]
    commonjs_exports: dict[str, str]
    overloads: dict[str, frozenset[int]]


class PyModuleTables(NamedTuple):
    """What the import parse and pass 2 keep of one Python module: the names
    its `__all__` lists (none when it has none, or one that is computed), the
    names it imports in the order it binds them last, every target of a name
    two imports bind, why an import does not run when the module is loaded,
    the names imported under an `if` or `try`, what its namespace holds once
    it has run, and the start bytes of its folded `@overload` stubs."""

    exported: frozenset[str] | None
    binding_order: Sequence[str]
    rebinds: Mapping[str, Set[str]]
    import_scopes: Mapping[str, ImportScope]
    conditional: Set[str]
    runtime: PythonRuntimeExports | None
    overloads: frozenset[int]


class PyProjectIndex(NamedTuple):
    """Python's own tables, as the import and definition processors and the
    registry keep them once the deferred definitions are resolved
    (docs/reports/PHASE4_PYTHON.md, section 7): each module's, each class
    body's method aliases by qualified name, the members of a class that are
    no methods, the source roots by the first part of the names they answer
    for, and the implementation each skipped stub yields to."""

    modules: Mapping[str, PyModuleTables]
    member_aliases: Iterable[tuple[str, Sequence[str]]]
    non_method_members: Iterable[tuple[str, Set[str]]]
    source_roots: Mapping[str, Sequence[tuple[str, str]]]
    stubs: Iterable[tuple[Path, Path]]


class ProjectIndex(NamedTuple):
    """What the project index hand-off reads once the deferred definitions are
    resolved: the module paths, the definition registry and its simple names,
    the import maps and each class's parents, as the indexer keeps them, and
    Go's, JS/TS's and Python's own tables."""

    modules: Mapping[str, Path]
    definitions: Iterable[tuple[str, NodeType]]
    simple_names: Mapping[str, Iterable[str]]
    imports: Mapping[str, Mapping[str, str]]
    parents: Mapping[str, Sequence[str]]
    go: GoProjectIndex
    js: JsProjectIndex
    py: PyProjectIndex


class LanguageImport(NamedTuple):
    lang_key: SupportedLanguage
    module_path: str
    attr_name: str
    submodule_name: SupportedLanguage


class LanguageQueries(TypedDict):
    functions: Query | None
    classes: Query | None
    calls: Query | None
    imports: Query | None
    locals: Query | None
    highlights: Query | None
    config: LanguageSpec
    language: Language
    parser: Parser


class RetrievalHopInput(TypedDict):
    step: int
    type: str
    query: str
    extract: NotRequired[str]
    depends_on: NotRequired[list[int]]
    notes: NotRequired[str]


# float admits find_duplicate_code's 0-1 similarity threshold (issue #1342).
# bool is listed for documentation only, being already a subtype of int, and
# structural_replace's dry_run default has relied on that since it was added.
MCPToolArguments = dict[
    str,
    str
    | int
    | float
    | bool
    | dict[str, str]
    | list[str]
    | list[RetrievalHopInput]
    | None,
]


class MCPInputSchemaProperty(TypedDict, total=False):
    type: str
    description: str
    default: str | int | float | bool
    enum: list[str | bool]
    # JSON Schema's lower bound for a number, enforced by the MCP layer.
    minimum: int
    maximum: int
    minItems: int
    maxItems: int
    items: dict[str, JsonValue]
    # JSON Schema's key for the value type of an object used as a map.
    additionalProperties: dict[str, str]


MCPInputSchemaProperties = dict[str, MCPInputSchemaProperty]


class MCPInputSchema(TypedDict):
    type: str
    properties: MCPInputSchemaProperties
    required: list[str]


class MCPToolSchema(NamedTuple):
    name: str
    description: str
    inputSchema: MCPInputSchema


class CodeSnippetResultDict(TypedDict, total=False):
    qualified_name: str
    source_code: str
    file_path: str
    line_start: int
    line_end: int
    docstring: str | None
    found: bool
    error_message: str | None
    error: str


class DeadCodeRow(TypedDict):
    reason: NotRequired[str]
    label: str
    name: str
    qualified_name: str
    # Repo-relative, as a duplicates member's: a qualified name cannot be
    # turned back into a file in general (issue #2561).
    path: str
    start_line: int
    end_line: int


class DeadCodeConfig(NamedTuple):
    include_tests: bool
    include_classes: bool
    root_decorators: frozenset[str]
    entry_points: tuple[str, ...]
    exclude_patterns: tuple[str, ...] = ()
    # Drop CALLS/REFERENCES edges below this confidence before the walk
    # (issue #1526); None keeps every edge.
    min_resolution: str | None = None
    # A route handler is a root by its decorator alone (the default, right
    # for a single-project graph where nothing can call it). Off, a handler
    # exposing an endpoint is live only if an indexed call site reaches that
    # endpoint, so an endpoint nobody calls is reported (issue #1603).
    endpoint_roots: bool = True
    # Every public or exported symbol is a root (the default, right for a
    # library, whose API is called from outside the repository). Off, a
    # symbol roots only as an entry point, test, decorated handler or runtime
    # hook, so an application's unused public code is reported (issue #2527).
    public_roots: bool = True
    include_generated: bool = False


class ProjectSync(NamedTuple):
    """One project in `cgr status`, as the connected graph records it (#2444)."""

    name: str
    # None for a project synced before the time was kept in the graph, or
    # one whose first sync never finished.
    last_synced_at: str | None
    interrupted: bool
    # The checkout the project was indexed from (#2479); None for a project
    # that records none, or one known only from its incomplete-run marker.
    root_path: str | None = None
    call_pass_failures: tuple[str, ...] = ()


class AstFingerprintResult(NamedTuple):
    """Structural fingerprints of one function body's skeleton."""

    fingerprint: str
    node_count: int
    branch_fingerprints: list[str]


class DuplicatesConfig(NamedTuple):
    threshold: float
    min_nodes: int
    exact_only: bool
    exclude_patterns: tuple[str, ...] = ()
    max_similar_groups: int = DUPLICATES_MAX_SIMILAR_GROUPS
    max_candidate_pairs: int = DUPLICATES_MAX_CANDIDATE_PAIRS
    include_generated: bool = False


class DuplicateMember(TypedDict):
    label: str
    qualified_name: str
    name: str
    path: str
    start_line: int
    end_line: int


class DuplicateLink(TypedDict):
    # Qualified names of two members whose own pair clears the threshold.
    first: str
    second: str
    similarity: float


class DuplicateGroup(TypedDict):
    kind: str
    # Groups are disjoint clusters (issue #2473), so two members of a
    # `similar` group may be linked only through a third: similarity is its
    # weakest qualifying link and max_similarity its strongest (1.0 for an
    # `exact` group, and for a cluster holding exact copies).
    similarity: float
    max_similarity: float
    node_count: int
    members: list[DuplicateMember]
    # Qualified names of the members that are exact copies of each other,
    # one list per shared fingerprint. Always empty for an `exact` group,
    # which is one such list as a whole.
    exact_subgroups: list[list[str]]
    # The qualifying pairs between different fingerprints, strongest first:
    # with the exact copies, the only member pairs that are duplicates. Empty
    # for an `exact` group, where every pair is one. Collected groups hold one
    # link per fingerprint pair, named by its best member pair, since two
    # clone classes would otherwise cost their cross product; the JSON report
    # expands each over both sides' exact copies (duplicates.expanded_links).
    links: list[DuplicateLink]


class DuplicatesReport(NamedTuple):
    groups: list[DuplicateGroup]
    skipped_symbols: int
    # True when similar-group enumeration stopped at the configured cap:
    # qualifying groups may be missing and every consumer must say so.
    truncated: bool
    # Fingerprint-bearing symbols the scan actually examined. Zero with a
    # positive skipped count means the graph predates fingerprint stamping
    # (indexed before the feature): "no duplicates" would be vacuous and the
    # CLI recommends a re-index instead.
    analyzed_symbols: int = 0
    generated_symbols: int = 0


class GraphQueryClient(Protocol):
    def fetch_all(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]: ...


# A graph export as `cgr start -o` writes it, read back from its JSON: what
# the reference graphs' line format reads (codebase_rag/canonical_graph.py).
type ExportRecord = dict[str, JsonValue]


class ReferenceRepo(TypedDict):
    """One pinned repository of the reference graphs (scripts/reference_graphs.py)."""

    name: str
    language: str
    repository: str
    commit: str


class ReferenceCase(TypedDict):
    """One question asked of `cgr` on a pinned repository
    (scripts/reference_answers.py): a command line, or an MCP tool call or
    `tools/list`. `<root>` in an argument is the checkout's directory."""

    name: str
    cli: NotRequired[list[str]]
    tool: NotRequired[str]
    arguments: NotRequired[dict[str, JsonValue]]


class ReingestToolResult(TypedDict, total=False):
    """MCP ``reingest`` payload: what was re-parsed and how long it took."""

    reparsed: list[str]
    affected: list[str]
    removed: list[str]
    skipped: list[str]
    elapsed_ms: float
    error: str


class ListProjectsSuccessResult(TypedDict):
    projects: list[str]
    count: int
    # A workspace server's projects the graph does not hold, and why (#2867).
    not_indexed: NotRequired[list[str]]
    hint: NotRequired[str]


class ListProjectsErrorResult(TypedDict):
    projects: list[str]
    count: int
    error: str


ListProjectsResult = ListProjectsSuccessResult | ListProjectsErrorResult


class DeleteProjectSuccessResult(TypedDict):
    success: bool
    project: str
    message: str


class DeleteProjectErrorResult(TypedDict):
    success: bool
    error: str


DeleteProjectResult = DeleteProjectSuccessResult | DeleteProjectErrorResult


# The server hands a result straight to json.dumps or str(), so any value is a
# valid handler result; a narrower union only disagreed with the handlers.
MCPHandlerType = Callable[..., Awaitable[object]]


class NodeSchema(NamedTuple):
    label: NodeLabel
    properties: str


class GraphNodeRecord(NamedTuple):
    label: str
    properties: PropertyDict


type RelEndpointSpec = tuple[str, str, PropertyValue]


class GraphRelRecord(NamedTuple):
    from_spec: RelEndpointSpec
    rel_type: str
    to_spec: RelEndpointSpec


class AuditViolation(NamedTuple):
    check: AuditCheck
    detail: str


class DeferredParentLink(NamedTuple):
    """Containment edge whose non-module parent must exist before emission.

    Parents can be registered by a later pass than the child (methods land in
    the class pass after the function pass; forward declarations register
    last), so verification waits until every pass finishes. A parent qn that
    never registers is a phantom the database would drop, so the child
    anchors to its registered lexical fallback when one is known (a nested
    prototype assignment belongs to its enclosing function), else its module.
    """

    parent_label_guess: str
    parent_qn: str
    child_label: str
    child_qn: str
    module_qn: str
    rel_type: str = RelationshipType.DEFINES.value
    fallback_label: str | None = None
    fallback_qn: str | None = None
    # Span key of the parent's NODE when the guess qn cannot carry the
    # registered identity (a C# overload registers signature-suffixed, so
    # the parameterless sibling shadows the guess); the resolver prefers
    # this span's recorded location over the qn match.
    parent_span: tuple[str, int, int] | None = None
    # Also emit a creation-site REFERENCES from the resolved parent: a C++
    # lambda is a value used where it is written (issue #2732). Never from a
    # module fallback, which would keep the child alive unconditionally.
    reference_child: bool = False


# (module_qn, 1-based start line, 0-based start column) of a function
# node; the span identifies the function even on shared lines.
type FunctionSpanKey = tuple[str, int, int]


class FunctionLocation(NamedTuple):
    """Where the definition pass put a C++ function/method node.

    Keyed by (module_qn, start_line, start_col) so Pass-3 call attribution
    reuses the exact label and qn Pass 2 registered instead of re-deriving
    them from the AST; the two walks diverge on preprocessor-distorted class
    bodies and every divergence is a phantom caller the database drops
    (issue #652). The column in the key keeps same-line functions (a one-line
    curried arrow, minified `exports.a = ...; exports.b = ...`) from evicting
    or masking each other's records.
    """

    label: str
    qualified_name: str
    container_qn: str | None
    # False when the qn was GENERATED (anonymous_row_col, iife_*): Pass-3
    # lets an unnamed JS/TS function expression adopt a NAMED record (the
    # node registered for `exports.f = function`), while a generated record
    # keeps the historical bubble-to-module attribution.
    is_named: bool = True


class CppParameterType(NamedTuple):
    """A C++ parameter's bare type name and its pointer/array depth."""

    type_name: str | None
    indirection: int


class CppOperatorSignature(NamedTuple):
    """What overload viability reads from a free C++ operator's declaration."""

    module_qn: str
    parameters: tuple[CppParameterType, ...]
    template_params: frozenset[str]


# The source `dict.update` reads as a mapping: anything with keys() and
# indexing, which is wider than Mapping.
class KeysAndGetItem[KT, VT](Protocol):
    def keys(self) -> Iterable[KT]: ...

    def __getitem__(self, key: KT, /) -> VT: ...


class ModuleFilePaths(dict[str, Path]):
    """`module_qn_to_file_path` that knows the qns each file holds.

    Clearing a re-parsed file's state asks which module qns the file holds,
    and read the whole map for it, twice for each file: a sync of
    golang/tools that re-parsed 1,170 files compared millions of paths
    (issue #3781). Every mutator keeps the index, as `FunctionLocations`
    keeps its own, and `qns_at` answers from the map itself, so an index
    entry the map no longer holds is never an answer, and one a qn moved
    away from or a delete left behind costs nothing but its room.
    """

    def __init__(
        self,
        other: KeysAndGetItem[str, Path] | Iterable[tuple[str, Path]] = (),
        /,
    ) -> None:
        super().__init__()
        self._by_path: dict[Path, set[str]] = {}
        self.update(other)

    def qns_at(self, path: Path) -> set[str]:
        """The qns the map holds at `path`, as `{qn for qn, held in
        self.items() if held == path}` reads them."""
        return {qn for qn in self._by_path.get(path, ()) if self.get(qn) == path}

    def _index(self, qn: str, path: Path) -> None:
        self._by_path.setdefault(path, set()).add(qn)

    def __setitem__(self, qn: str, path: Path) -> None:
        super().__setitem__(qn, path)
        self._index(qn, path)

    def __ior__(  # type: ignore[override]
        self, other: KeysAndGetItem[str, Path] | Iterable[tuple[str, Path]]
    ) -> Self:
        self.update(other)
        return self

    def update(  # type: ignore[override]
        self,
        other: KeysAndGetItem[str, Path] | Iterable[tuple[str, Path]] = (),
        /,
        **named: Path,
    ) -> None:
        # dict.update bypasses __setitem__ on a subclass.
        for qn, path in {**dict(other), **named}.items():
            self[qn] = path

    def setdefault(self, qn: str, default: Path) -> Path:  # type: ignore[override]
        if qn not in self:
            self[qn] = default
        return self[qn]

    def clear(self) -> None:
        super().clear()
        self._by_path.clear()

    def __reduce__(self) -> tuple[type[Self], tuple[dict[str, Path]]]:
        # A copy or a pickle is built through `__init__`, which makes the
        # index, rather than filled in place on an instance without one.
        return (type(self), (dict(self),))


class FunctionLocations(dict[FunctionSpanKey, FunctionLocation]):
    """`function_locations` that knows which module each span came from.

    A reused GraphUpdater re-parses a module into a map still holding the
    previous run's spans, and the key is (module_qn, start_line, start_col):
    a function renamed in place keeps its key, so the stale record survives
    and the first-claim guard blocks the live registration (issue #1019).

    Nine call sites across the definition and class passes write into this
    map, so the module index is maintained by the map itself rather than at
    each of them, where the next new write site would silently miss it.
    """

    def __init__(self) -> None:
        super().__init__()
        self._by_module: dict[str, set[FunctionSpanKey]] = {}
        # The keys each qualified name was recorded under: a re-parsed
        # file's sweep asks of a few qns whether another module records
        # them, where it read every span the project recorded for each file
        # (issue #3781).
        self._by_qn: dict[str, set[FunctionSpanKey]] = {}

    def __setitem__(self, key: FunctionSpanKey, value: FunctionLocation) -> None:
        if (held := self.get(key)) is not None:
            self._forget_qn(held.qualified_name, key)
        super().__setitem__(key, value)
        self._by_module.setdefault(key[0], set()).add(key)
        self._by_qn.setdefault(value.qualified_name, set()).add(key)

    def _forget_qn(self, qualified_name: str, key: FunctionSpanKey) -> None:
        if (keys := self._by_qn.get(qualified_name)) is not None:
            keys.discard(key)
            if not keys:
                del self._by_qn[qualified_name]

    def spans_of(self, qualified_name: str) -> Collection[FunctionSpanKey]:
        """Locations of this definition, including a separate C++ declaration."""
        return self._by_qn.get(qualified_name, ())

    def recorded_by(self, modules: Collection[str]) -> set[str]:
        """The qns the spans of `modules` record."""
        return {
            location.qualified_name
            for module in modules
            for key in self._by_module.get(module, ())
            if (location := self.get(key)) is not None
        }

    def recorded_outside(self, qualified_name: str, modules: Collection[str]) -> bool:
        """Whether a span of a module not among `modules` records
        `qualified_name`."""
        return any(
            key[0] not in modules
            and (location := self.get(key)) is not None
            and location.qualified_name == qualified_name
            for key in self._by_qn.get(qualified_name, ())
        )

    def update(
        self,
        other: KeysAndGetItem[FunctionSpanKey, FunctionLocation]
        | Iterable[tuple[FunctionSpanKey, FunctionLocation]] = (),
        /,
    ) -> None:
        # dict.update bypasses __setitem__ on a subclass, which would leave
        # the index blind to whatever it wrote. dict() takes every source form
        # dict.update does, and fails on a malformed one before any write.
        pairs: dict[FunctionSpanKey, FunctionLocation] = dict(other)
        for key, value in pairs.items():
            self[key] = value

    def setdefault(  # type: ignore[override]
        self, key: FunctionSpanKey, default: FunctionLocation
    ) -> FunctionLocation:
        # dict.setdefault bypasses __setitem__ just like dict.update does, so a
        # record written through it would be invisible to the module index and
        # survive drop_module -- the stale-record bug this map exists to stop.
        if key not in self:
            self[key] = default
        return self[key]

    def drop_module(self, module_qn: str) -> None:
        """Forget every span record a module contributed, before it re-parses."""
        for key in self._by_module.pop(module_qn, ()):
            if (held := super().pop(key, None)) is not None:
                self._forget_qn(held.qualified_name, key)


class CppClassLookup(NamedTuple):
    """The class an out-of-line C++ member definition names, as C++ looks it up.

    `name` is the qualifier as written, dotted and with template arguments
    dropped (`SkipList.Iterator` for `SkipList<K, C>::Iterator::Valid`), and
    with a type alias or using-declaration in scope replaced by what it
    stands for. `scope` is the dotted namespace path the lookup starts from:
    the definition's own, or the alias's when the name came through one.
    Each enclosing namespace is tried out to the global one (issue #3137).

    `declared_in` restricts the search to a namespace when a declaration
    visible through the includes or a qualified lookup fixes that scope.
    """

    name: str
    scope: str
    declared_in: str | None = None


class CppDefinitionSpan(NamedTuple):
    """Full line span of a C/C++ function or method the tree-sitter pass ingested.

    Recorded per relative file path so the hybrid C++ frontend can attribute a
    macro use (a TU-level preprocessing entity with only a location) to the
    tightest enclosing TREE-SITTER definition after Pass 2; libclang's own
    spans carry wrong-scheme qns wherever macros hide namespaces.
    """

    start_line: int
    end_line: int
    label: str
    qualified_name: str
    # 0-based, end exclusive: two definitions can share a line. A span read
    # back from the graph has no end column, so its last line counts whole.
    start_col: int = 0
    end_col: int | None = None

    def contains(self, line: int, col: int) -> bool:
        """Whether the 1-based `line`, 0-based `col` lies inside the span."""
        if not self.start_line <= line <= self.end_line:
            return False
        if line == self.start_line and col < self.start_col:
            return False
        return not (
            line == self.end_line and self.end_col is not None and col >= self.end_col
        )


class PendingMacroCall(NamedTuple):
    """A macro use the hybrid C++ frontend saw but cannot attribute yet.

    The caller is resolvable only after the tree-sitter pass has recorded its
    definition spans; a use outside every span attributes to the fallback
    Module, mirroring the module-caller rule for ordinary calls. The site
    (1-based lines, 0-based columns) is the macro name's span, the same one
    tree-sitter records for a function-like macro it parses as a call, so the
    two edges MERGE into one (issue #2944).
    """

    rel_path: str
    line: int
    col: int
    end_line: int
    end_col: int
    callee_qn: str
    fallback_module_qn: str


class PendingExpansionCall(NamedTuple):
    """A call that exists only after macro expansion, seen by the hybrid frontend.

    The call's text lives inside a macro definition body, so tree-sitter never
    sees it at the expansion site. Both ends carry only locations: the caller
    joins to the tightest tree-sitter definition span containing the expansion
    site (falling back to the Module), the callee to the span containing the
    referenced definition (dropped when none exists) -- so the emitted CALLS
    edge is tree-sitter-scheme on both ends.
    """

    caller_rel_path: str
    caller_line: int
    callee_rel_path: str
    callee_line: int
    fallback_module_qn: str


# 1-based line, 0-based UTF-8 byte column, end exclusive (matches node_site_properties).
type SiteSpan = tuple[int, int, int, int]
# Raw annotation text with its tree-sitter 0-based (row, byte_col) start point.
type AnnotationSpan = tuple[str, int, int]


class DeferredCppInherit(NamedTuple):
    """C++ INHERITS edge held back until every class is registered.

    A base written in another header cannot resolve at parse time, so the
    edge is emitted after Pass 2 with the base resolved namespace-scoped
    across files; an unresolvable base emits no edge rather than a phantom
    the database would drop.
    """

    child_label: str
    child_qn: str
    base_name: str
    guess_qn: str
    namespace_path: str
    base_index: int
    site: SiteSpan | None = None


class DeferredLeanInstance(NamedTuple):
    """A Lean `instance : C T`, held until every type is registered: `T`
    implements `C` when both are the project's, which only the full registry
    can say. Each side travels as the Lean names it can stand for, in the
    order they are tried."""

    module_qn: str
    class_candidates: tuple[str, ...]
    type_candidates: tuple[str, ...]


class DeferredInherit(NamedTuple):
    """Non-C++ INHERITS/IMPLEMENTS edge held back until every class is registered.

    A parent that does not resolve at parse time is anchored to the child's
    own module qn as a guess; the edge is emitted after Pass 2 with the guess
    re-resolved against the full registry. An unresolvable parent emits no
    edge rather than a phantom the database would drop.

    `alt_parent_qn` is a second spelling to try when the first names no
    registered node: a written path can be exact about where to look and
    still point at a module that only RE-EXPORTS the parent, where the
    name-anchored guess is what finds the declaring one.

    `written_ref` is a C# base as written, with its type-argument count in
    CLR style (`NotificationHandler`1`): the parse-time qn cannot say which
    name was written, and C# binds that name by scope (namespace, enclosing
    namespaces, usings), issue #2534; `PB` and `PB<T>` are two types, so the
    written arity picks between them (issue #2579).
    """

    rel_type: RelationshipType
    child_qn: str
    parent_qn: str
    module_qn: str
    base_index: int
    language: SupportedLanguage
    alt_parent_qn: str | None = None
    written_ref: str | None = None
    # The label the child was declared with. The registry keeps one kind per
    # name, so a TS interface sharing its name with a value (issue #2520)
    # cannot be told from that value by its qualified name alone.
    child_label: str | None = None
    # Source span of the base/interface token for rename rewriting (#2651).
    site: SiteSpan | None = None
    # File holding `site` when the clause lives outside `child_qn`'s file
    # (e.g. a Rust `impl Trait for Type` in another module).
    site_path: str | None = None


class RustTraitImpl(NamedTuple):
    """A Rust `impl Trait for Type` block and the methods it ingested.

    Whether the trait belongs to another crate decides whether those methods
    are dead-code roots (nothing first-party can call them), and that is only
    knowable once every first-party trait is registered, so the block is held
    back for resolve_deferred_inherits to judge (issue #1048).
    """

    entry: DeferredInherit
    spelling: str
    method_qns: list[str]


class CSharpGenericBase(NamedTuple):
    """A base written with type arguments: `Inline<Person>` is
    ("Inline", ("Person",)); the arity is the argument count."""

    name: str
    arguments: tuple[str, ...]


class CSharpGenericShape(NamedTuple):
    """What a C# type contributes to substituting type arguments down its
    hierarchy: its own type parameters (`T` of `Validator<T>`) and the
    arguments it passes to each generic base (issue #2619). For inferring
    a method's type parameters from it (PR 2814 review), an interface's
    parameters' variances (`out`, `in` or "" each, empty when none varies)
    and whether it is a value type (a struct or a `record struct`), whose
    type arguments never vary. For judging a `where` clause, every base its
    base list writes, as written (`Shape`, `IThing<int>`): with them, what
    a type implements is known, interfaces included. For what indexing a
    value of the type gives, each indexer it declares, as its return type
    and parameter types are written (`Right=>int`)."""

    parameters: tuple[str, ...]
    bases: tuple[CSharpGenericBase, ...]
    variances: tuple[str, ...] = ()
    value_type: bool = False
    base_types: tuple[str, ...] = ()
    indexers: tuple[str, ...] = ()
    # (type parameter, type or kind it is constrained to), as a method's
    # `where` clauses are (`CSharpCallShape.constraints`): what a `?` on one
    # of its type parameters means follows from them.
    constraints: tuple[tuple[str, str], ...] = ()


class PendingTypeFact(NamedTuple):
    """A definition whose annotations still need resolving into edges (#1527)."""

    label: str
    qualified_name: str
    module_qn: str
    return_type: str | None
    param_types: list[str] | None
    # The owning file's relative path. Scoped re-ingestion discards the facts
    # of the files it re-parses by THIS, not by module_qn: `foo.py` and
    # `foo/__init__.py` share `proj.foo`, and keying on the qn dropped the
    # unchanged file's facts with the re-parsed one's, leaving its detached
    # RETURNS/ACCEPTS unbuilt (issue #1892). None only when the definition
    # was ingested without a file, in which case the module qn is the key.
    path: str | None = None
    # The types the definition's RETURNS, and its ACCEPTS, already reach, set
    # only on a fact requeued from an unchanged file. Its file's imports are
    # not loaded on such a run, so re-resolving a name its import bound fell
    # back to the nearest same-named type and added a wrong edge beside the
    # right one (issue #3007); only a name none of these reach needs
    # resolving. Kept apart, so a parameter's edge never stands in for a
    # return edge that is missing (CodeRabbit, PR #3218).
    resolved_returns: frozenset[str] = frozenset()
    resolved_accepts: frozenset[str] = frozenset()
    # Unstripped annotation text + 0-based start point for computing exact
    # per-token site spans on RETURNS / ACCEPTS edges (issue #2651). None for
    # facts requeued from stored graph properties without re-parsing.
    return_span: AnnotationSpan | None = None
    param_spans: tuple[AnnotationSpan | None, ...] | None = None
    # 1-based declaration start line and 0-based start byte column for
    # recovering annotation spans when a requeued unchanged definition first
    # resolves a newly added type (#2651).
    start_line: int | None = None
    start_col: int | None = None


class DeferredImportEdge(NamedTuple):
    """IMPORTS edge held back until every file is parsed.

    An internal-looking target is only real if some file (or inline module)
    actually yields that module qn; verification happens against the full
    module registry, and a target that resolves nowhere emits no edge.
    """

    module_qn: str
    full_name: str
    language: SupportedLanguage
    # Import-site edge properties (statement span, alias, imported name;
    # issue #1522), or None for an import shape that records no site.
    site: PropertyDict | None = None
    # A PHP class and function may be imported under the same alias.
    php_kind: NodeLabel | None = None


class ScalaPackageBlock(NamedTuple):
    """The body of one `package p { ... }` block, as a byte span."""

    start: int
    end: int
    # The packages its body opens, innermost first, for relative lookups.
    enclosing: tuple[str, ...]


class ScalaClassBases(NamedTuple):
    """A Scala class's `extends ... with ...` bases, as written, and its start."""

    point: int
    bases: tuple[str, ...]


class ScalaPackageScan(NamedTuple):
    """What one Scala file declares and mentions (issue #2450).

    Scala packages need not mirror directories, so the package clauses are
    the only answer to "does this repo define the package an import names".
    """

    # Each package the file opens -> the names it declares directly in it.
    packages: dict[str, frozenset[str]]
    # Packages whose members the file's imports may name relatively,
    # innermost first: `package a` then `package b` opens `a.b` and `a`.
    enclosing: tuple[str, ...]
    # Every name the file writes outside its import and package clauses: the
    # evidence that pins a wildcard import to the modules actually used.
    mentions: frozenset[str]
    # Every `package p { ... }` block: sibling blocks see different packages.
    blocks: tuple[ScalaPackageBlock, ...]
    # Class qn relative to the module -> where it sits and its bases as
    # written, so a base resolves through the imports of its own block.
    class_bases: dict[str, ScalaClassBases]
    # The file-local path of a method -> position and written result type.
    method_results: dict[str, tuple[int, str]]
    # A name that only stands for another -> position and the name written
    # for it: `type Cart = impl.Cart` under `Cart`, and `val Cart = CartImpl`,
    # which names an object, under `Cart$` as a companion object is.
    aliases: dict[str, tuple[int, str]]


class ScalaImportBinding(NamedTuple):
    """One name a Scala import binds, where it is visible, and its site."""

    local_name: str
    path: str
    # The packages the import sits in, innermost first.
    enclosing: tuple[str, ...]
    # The package block the import is visible in; None for the whole file.
    block: ScalaPackageBlock | None
    site: PropertyDict | None


class ScalaBlockImports(NamedTuple):
    """The resolved import map of one package block."""

    block: ScalaPackageBlock
    mapping: dict[str, str]


class ScalaAlias(NamedTuple):
    """The name a Scala alias stands for, and where it is written."""

    module_qn: str
    position: int
    written: str


class ScalaBinding(NamedTuple):
    """A name a Scala caller binds: the type it holds, and where it holds it.

    The scope is a byte span, so an inner block's `c` hides an outer `c`
    only inside that block (issue #2450).
    """

    name: str
    # None when the type is unknown without inference, or when one scope
    # binds the name twice to different types.
    type_name: str | None
    scope_start: int
    scope_end: int


class ScalaImportTarget(NamedTuple):
    """A Scala import path resolved against the project's own packages."""

    # The project qn of the imported member, or None when the path names a
    # package, whose members are spread over the declaring modules.
    member_qn: str | None
    # Declaring module qn -> the names it declares under the resolved package.
    declaring: dict[str, frozenset[str]]


class ScalaPackageIndex(NamedTuple):
    """Every Scala package the project declares, from both directions."""

    # package -> {declaring module qn -> the names it declares there}
    modules: dict[str, dict[str, frozenset[str]]]
    # package -> {declared name -> the module qns declaring it}
    owners: dict[str, dict[str, tuple[str, ...]]]


LanguageFamily = frozenset[SupportedLanguage]
# {bare module qn: {language family: its file's module qn}} for a stem whose
# files carry their extension, the name each family's importers land on.
StemSiblingModules = dict[str, dict[LanguageFamily, str]]


class ReingestReport(NamedTuple):
    """What one GraphUpdater.reingest() call touched (issue #1524).

    `deferred` names the Go files the call left as the graph held them, as
    the Rust engine's read of their package ahead of the re-parse was not
    the bytes the call re-parses; each is marked for the next sync, and a
    caller that can re-ingests it again once it reads alike (#3988 review).
    """

    reparsed: tuple[str, ...]
    affected: tuple[str, ...]
    removed: tuple[str, ...]
    skipped: tuple[str, ...]
    elapsed_ms: float
    deferred: tuple[str, ...] = ()


class RelationshipSchema(NamedTuple):
    sources: tuple[NodeLabel, ...]
    rel_type: RelationshipType
    targets: tuple[NodeLabel, ...]


# shared property string for the ast-grep finding node labels (issue #413)
_FINDING_NODE_PROPS = (
    "{qualified_name: string, name: string, message: string, "
    "start_line: int, end_line: int, path: string, snippet: string?}"
)

# A gloss is written by an agent and read back later (issue #1808), so unlike
# every other node here its truth lives only in the graph. `anchor_state` grades
# how well it is still attached to its subject: EXACT|MOVED|STALE|AMBIGUOUS|LOST.
# An anchor that cannot be re-established becomes visibly LOST rather than being
# silently re-bound to the wrong symbol.
# The labels a gloss can attach to. Deliberately the same set `graph_query`
# resolves a name or a path:line to (`_DEFINITION_LABELS`), so every anchor an
# agent can name is one an ANNOTATES edge can point at.
_GLOSS_TARGET_LABELS = (
    NodeLabel.MODULE,
    NodeLabel.CLASS,
    NodeLabel.FUNCTION,
    NodeLabel.METHOD,
    NodeLabel.INTERFACE,
    NodeLabel.ENUM,
    NodeLabel.TYPE,
    NodeLabel.UNION,
)

# The labels a parameter's annotation can resolve to: what `TypeReferenceResolver`
# returns today for ACCEPTS, minus nothing -- a parameter typed as a Function
# is a callable annotation, which the resolver does not produce.
_PARAMETER_TYPE_LABELS = (
    NodeLabel.CLASS,
    NodeLabel.INTERFACE,
    NodeLabel.ENUM,
    NodeLabel.TYPE,
    NodeLabel.UNION,
)

_PARAMETER_NODE_PROPS = (
    "{qualified_name: string, name: string, index: int, path: string, "
    "absolute_path: string, start_line: int?, start_col: int?, "
    "type_name: string?, is_variadic: boolean?, has_default: boolean?}"
)

# A field's owner is any label that can declare one; its OF_TYPE targets are
# the Parameter set, for the same reason (issue #1805).
_FIELD_OWNER_LABELS = (
    NodeLabel.CLASS,
    NodeLabel.INTERFACE,
    NodeLabel.ENUM,
    NodeLabel.TYPE,
    NodeLabel.UNION,
)

_FIELD_NODE_PROPS = (
    "{qualified_name: string, name: string, path: string, absolute_path: string, "
    "start_line: int?, start_col: int?, type_name: string?, "
    "modifiers: list[string]?, is_static: boolean?, docstring: string?}"
)

_ENUM_VARIANT_NODE_PROPS = (
    "{qualified_name: string, name: string, path: string, absolute_path: string, "
    "start_line: int?, start_col: int?, index: int, value: string?, docstring: string?}"
)

# A constant declared by a module or type (issue #1806). `value` is the right-hand side as
# written, absent when it is longer than CONSTANT_VALUE_MAX_CHARS.
_CONSTANT_NODE_PROPS = (
    "{qualified_name: string, name: string, path: string, absolute_path: string, "
    "start_line: int?, start_col: int?, type_name: string?, value: string?, docstring: string?}"
)

_GLOSS_NODE_PROPS = (
    "{qualified_name: string, kind: string, status: string, body: string, "
    "created_by: string, created_at: string, commit_sha: string?, "
    "target_qn: string, target_hash: string?, anchor_quote: string?, "
    "anchor_prefix: string?, anchor_suffix: string?, anchor_state: string, "
    "moved_from: string?, candidate_qns: list[string]?, project: string?, "
    "write_id: string?, mention_qns: list[string]?, "
    "mention_hashes: list[string]?, mention_quotes: list[string]?, "
    "mentions_lost: list[string]?}"
)

# Live sync state, audited like any other property. The snapshot and the
# model-facing query schema expose the resulting edges, not the relink cache.
INDEX_NODE_SCHEMAS: tuple[NodeSchema, ...] = (
    NodeSchema(NodeLabel.PROJECT, "{_topic_bindings: list[string]?}"),
)

NODE_SCHEMAS: tuple[NodeSchema, ...] = (
    # `captured_relationships` is written by every sync from issue #2521 on;
    # a graph synced before that has none, which reads as "capture unknown".
    NodeSchema(
        NodeLabel.PROJECT,
        "{name: string, root_path: string?, captured_relationships: list[string]?, "
        "last_synced_at: string?, python_frontend: string?, "
        "call_pass_failures: list[string]?}",
    ),
    NodeSchema(
        NodeLabel.PACKAGE,
        "{qualified_name: string, name: string, path: string, absolute_path: string}",
    ),
    NodeSchema(NodeLabel.FOLDER, "{path: string, name: string, absolute_path: string}"),
    NodeSchema(
        NodeLabel.FILE,
        "{path: string, name: string, extension: string?, absolute_path: string}",
    ),
    NodeSchema(
        NodeLabel.MODULE,
        "{qualified_name: string, name: string, path: string, absolute_path: string, docstring: string?, flow_covered: boolean?, generated: boolean?, generator: string?, go_package: string?, start_line: int?, end_line: int?, decorators: list[string]?, rust_cfg_test_mods: list[string]?, rust_ungated_mods: list[string]?, front_matter: list[string]?, broken_links: list[string]?, unresolved_specifiers: list[string]?, unresolved_references: list[string]?, interface_fingerprint: string?, php_namespace: string?, python_runtime_reexports: list[string]?}",
    ),
    NodeSchema(
        NodeLabel.CLASS,
        "{qualified_name: string, name: string, modifiers: list[string], decorators: list[string], path: string, absolute_path: string, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, generated: boolean?, generator: string?, anchor_hash: string?, namespace: string?, generic_arity: int?, non_method_members: list[string]?, callable_fields: list[string]?, type_checking_only: boolean?, kind: string?, type_parameters: list[string]?, type_constraints: list[string]?, generic_bases: list[string]?, value_type: boolean?, base_types: list[string]?, indexer_types: list[string]?, field_types: list[string]?}",
    ),
    NodeSchema(
        NodeLabel.FUNCTION,
        "{qualified_name: string, name: string, modifiers: list[string], decorators: list[string], path: string, absolute_path: string, start_col: int?, name_start_line: int?, name_start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, generated: boolean?, generator: string?, rust_visibility: string?, is_macro: boolean?, namespace: string?, is_object_member: boolean?, object_binding: string?, is_body_scoped_name: boolean?, is_program_main: boolean?, positional_params: list[string]?, return_type: string?, param_types: list[string]?, first_return_type: string?, chain_return_type: string?, ast_fingerprint: string?, ast_fingerprint_nodes: int?, ast_branch_fingerprints: list[string]?, anchor_hash: string?}",
    ),
    NodeSchema(
        NodeLabel.METHOD,
        "{qualified_name: string, name: string, modifiers: list[string], decorators: list[string], path: string, absolute_path: string, start_col: int?, name_start_line: int?, name_start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, is_property: boolean?, member_aliases: list[string]?, overrides_external: boolean?, is_program_main: boolean?, positional_params: list[string]?, return_type: string?, param_types: list[string]?, chain_return_type: string?, signature: string?, declared_in_class: boolean?, generated: boolean?, generator: string?, extension_receiver: string?, extension_namespace: string?, extension_receiver_arity: int?, type_parameters: list[string]?, type_constraints: list[string]?, implicit_conversion: list[string]?, parameter_modes: list[string]?, ast_fingerprint: string?, ast_fingerprint_nodes: int?, ast_branch_fingerprints: list[string]?, anchor_hash: string?}",
    ),
    NodeSchema(
        NodeLabel.INTERFACE,
        "{qualified_name: string, name: string, path: string, absolute_path: string, modifiers: list[string]?, decorators: list[string]?, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, generated: boolean?, generator: string?, anchor_hash: string?, namespace: string?, generic_arity: int?, type_parameters: list[string]?, type_constraints: list[string]?, type_parameter_variances: list[string]?, generic_bases: list[string]?, base_types: list[string]?, indexer_types: list[string]?, field_types: list[string]?, embeds: list[string]?, implementers_unknown: string?}",
    ),
    NodeSchema(
        NodeLabel.ENUM,
        "{qualified_name: string, name: string, path: string, absolute_path: string, modifiers: list[string]?, decorators: list[string]?, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, generated: boolean?, generator: string?, anchor_hash: string?, namespace: string?}",
    ),
    NodeSchema(
        NodeLabel.TYPE,
        "{qualified_name: string, name: string, path: string?, absolute_path: string?, modifiers: list[string]?, decorators: list[string]?, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, anchor_hash: string?}",
    ),
    NodeSchema(
        NodeLabel.UNION,
        "{qualified_name: string, name: string, path: string?, absolute_path: string?, modifiers: list[string]?, decorators: list[string]?, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, anchor_hash: string?, callable_fields: list[string]?, field_types: list[string]?}",
    ),
    NodeSchema(
        NodeLabel.MODULE_INTERFACE,
        "{qualified_name: string, name: string, path: string, absolute_path: string, module_type: string}",
    ),
    NodeSchema(
        NodeLabel.MODULE_IMPLEMENTATION,
        "{qualified_name: string, name: string, path: string, absolute_path: string, implements_module: string, module_type: string}",
    ),
    NodeSchema(NodeLabel.EXTERNAL_PACKAGE, "{name: string}"),
    NodeSchema(
        NodeLabel.EXTERNAL_MODULE,
        "{qualified_name: string, name: string, path: string}",
    ),
    # `project` is set on ENDPOINT resources only: an endpoint is scoped to the
    # project that serves it, and the endpoint linker reads the property back
    # to match a URL's host to that project. The other kinds are shared
    # across projects and carry none, hence optional (issue #2536).
    NodeSchema(
        NodeLabel.RESOURCE,
        "{qualified_name: string, name: string, kind: string, project: string?}",
    ),
    NodeSchema(
        NodeLabel.TABLE,
        "{qualified_name: string, name: string, schema: string, project: string, "
        "path: string, start_line: int, end_line: int, source_kind: string, "
        "database_ids: list[string]?}",
    ),
    NodeSchema(
        NodeLabel.COLUMN,
        "{qualified_name: string, name: string, project: string, path: string, "
        "start_line: int, data_type: string?, nullable: boolean?, is_primary_key: boolean?}",
    ),
    NodeSchema(
        NodeLabel.SERVICE,
        "{qualified_name: string, name: string, project: string, "
        "environment: string, hostnames: list[string], ports: list[string], "
        "image: string?, build_context: string?, source: string, path: string, "
        "start_line: int}",
    ),
    NodeSchema(
        NodeLabel.ENVIRONMENT,
        "{qualified_name: string, name: string, project: string, source: string, "
        "path: string, start_line: int}",
    ),
    NodeSchema(
        NodeLabel.CONFIG_KEY,
        "{qualified_name: string, key: string, kind: string, project: string, "
        "environment: string, origin: string?, path: string, start_line: int, "
        "has_value: boolean}",
    ),
    NodeSchema(
        NodeLabel.SECTION,
        "{qualified_name: string, name: string, heading_level: int, "
        "start_line: int, end_line: int, path: string, absolute_path: string}",
    ),
    NodeSchema(NodeLabel.PATTERN, _FINDING_NODE_PROPS),
    NodeSchema(NodeLabel.CODE_SMELL, _FINDING_NODE_PROPS),
    NodeSchema(NodeLabel.SECURITY_ISSUE, _FINDING_NODE_PROPS),
    NodeSchema(NodeLabel.GLOSS, _GLOSS_NODE_PROPS),
    NodeSchema(NodeLabel.PARAMETER, _PARAMETER_NODE_PROPS),
    NodeSchema(NodeLabel.FIELD, _FIELD_NODE_PROPS),
    NodeSchema(NodeLabel.ENUM_VARIANT, _ENUM_VARIANT_NODE_PROPS),
    NodeSchema(NodeLabel.CONSTANT, _CONSTANT_NODE_PROPS),
)


class RelationshipPropertySchema(NamedTuple):
    rel_types: tuple[RelationshipType, ...]
    properties: str


# Edge properties, documented for the query-generation prompt (issue #1522):
# every CALLS/REFERENCES/INSTANTIATES edge locates its producing expression
# and every IMPORTS edge its statement; FLOWS_TO carries its conduit shape.
RELATIONSHIP_PROPERTY_SCHEMAS: tuple[RelationshipPropertySchema, ...] = (
    RelationshipPropertySchema(
        (RelationshipType.PUBLISHES_TO, RelationshipType.CONSUMES_FROM),
        "{line: int, col: int, end_line: int, end_col: int, project: string, path: string, env: string?, parameter: int?}",
    ),
    RelationshipPropertySchema(
        (RelationshipType.INJECTS,),
        "{as_name: string, container: string?, image: string?}",
    ),
    RelationshipPropertySchema((RelationshipType.DEFINES_ENV,), "{project: string}"),
    RelationshipPropertySchema(
        (RelationshipType.BUILDS, RelationshipType.MAY_REACH), "{via: string}"
    ),
    RelationshipPropertySchema(
        (RelationshipType.RESOLVES_TO,),
        "{resolution: string?, lead_prefix: string?, mount_prefix: string?}",
    ),
    RelationshipPropertySchema((RelationshipType.DEFINES_TABLE,), "{step: int}"),
    RelationshipPropertySchema(
        (RelationshipType.ALTERS_TABLE,),
        "{step: int, op: string, column: string?, to_name: string?, line: int}",
    ),
    RelationshipPropertySchema(
        (RelationshipType.MAPS_TO,),
        "{fields: list[string], field_types: list[string]}",
    ),
    RelationshipPropertySchema(
        (
            RelationshipType.READS_TABLE,
            RelationshipType.WRITES_TABLE,
            RelationshipType.READS_COLUMN,
            RelationshipType.WRITES_COLUMN,
        ),
        "{line: int, col: int, via: string, language: string, column: string?, bind_site: string?}",
    ),
    RelationshipPropertySchema(
        (
            RelationshipType.CALLS,
            RelationshipType.REFERENCES,
            RelationshipType.INSTANTIATES,
        ),
        "{line: int?, col: int?, end_line: int?, end_col: int?, "
        "arg_count: int?, kwarg_names: list[string]?, star_args: boolean?, star_kwargs: boolean?, "
        "resolution: string?, candidates: int?, heuristic_kind: string?, "
        "unlocatable: boolean?, dispatch_literal: boolean?}",
    ),
    # A call pytest makes to a fixture some test or fixture requests.
    RelationshipPropertySchema(
        (RelationshipType.CALLS,),
        "{via: string?, requested_as: string?}",
    ),
    RelationshipPropertySchema(
        (RelationshipType.IMPORTS,),
        "{line: int?, col: int?, end_line: int?, end_col: int?, "
        "alias: string?, imported_name: string?}",
    ),
    RelationshipPropertySchema(
        (RelationshipType.READS_FROM,),
        "{method: string?}",
    ),
    RelationshipPropertySchema(
        (RelationshipType.WRITES_TO,),
        "{method: string?, sends_body: boolean?}",
    ),
    RelationshipPropertySchema(
        (RelationshipType.FLOWS_TO,),
        "{kind: string, via: string?, scope: string?, through: list[string]?}",
    ),
    # Declaration order of the variant within its enum, so a query can restore
    # the source order the graph does not otherwise preserve. Always written
    # (issue #1807), hence no `?`.
    RelationshipPropertySchema(
        (RelationshipType.HAS_VARIANT,),
        "{index: int}",
    ),
)

# What a return or parameter annotation can name (issue #1527).
_TYPE_NODE_LABELS = (
    NodeLabel.CLASS,
    NodeLabel.INTERFACE,
    NodeLabel.ENUM,
    NodeLabel.TYPE,
    NodeLabel.UNION,
)

RELATIONSHIP_SCHEMAS: tuple[RelationshipSchema, ...] = (
    RelationshipSchema(
        (NodeLabel.PROJECT, NodeLabel.PACKAGE, NodeLabel.FOLDER),
        RelationshipType.CONTAINS_PACKAGE,
        (NodeLabel.PACKAGE,),
    ),
    RelationshipSchema(
        (NodeLabel.PROJECT, NodeLabel.PACKAGE, NodeLabel.FOLDER),
        RelationshipType.CONTAINS_FOLDER,
        (NodeLabel.FOLDER,),
    ),
    RelationshipSchema(
        (NodeLabel.PROJECT, NodeLabel.PACKAGE, NodeLabel.FOLDER),
        RelationshipType.CONTAINS_FILE,
        (NodeLabel.FILE,),
    ),
    RelationshipSchema(
        (NodeLabel.PROJECT, NodeLabel.PACKAGE, NodeLabel.FOLDER),
        RelationshipType.CONTAINS_MODULE,
        (NodeLabel.MODULE,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.SECTION),
        RelationshipType.CONTAINS_SECTION,
        (NodeLabel.SECTION,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.CLASS),
        RelationshipType.DEFINES,
        (
            NodeLabel.CLASS,
            NodeLabel.FUNCTION,
            NodeLabel.METHOD,
            NodeLabel.ENUM,
            NodeLabel.INTERFACE,
            NodeLabel.TYPE,
            NodeLabel.UNION,
            NodeLabel.MODULE,
        ),
    ),
    RelationshipSchema(
        (
            NodeLabel.CLASS,
            NodeLabel.INTERFACE,
            NodeLabel.ENUM,
            NodeLabel.TYPE,
            NodeLabel.UNION,
        ),
        RelationshipType.DEFINES_METHOD,
        (NodeLabel.METHOD,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE,),
        RelationshipType.IMPORTS,
        (NodeLabel.MODULE, NodeLabel.EXTERNAL_MODULE),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE,),
        RelationshipType.EXPORTS,
        (NodeLabel.CLASS, NodeLabel.FUNCTION),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE,),
        RelationshipType.EXPORTS_MODULE,
        (NodeLabel.MODULE_INTERFACE,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE,),
        RelationshipType.IMPLEMENTS_MODULE,
        (NodeLabel.MODULE_IMPLEMENTATION,),
    ),
    RelationshipSchema(
        (NodeLabel.CLASS, NodeLabel.INTERFACE, NodeLabel.FUNCTION),
        RelationshipType.INHERITS,
        # ExternalModule: a positively-external base (typing.Protocol,
        # js builtin.Error) keeps its edge by targeting the same external
        # node the import pass mints, mirroring Module IMPORTS.
        (
            NodeLabel.CLASS,
            NodeLabel.INTERFACE,
            NodeLabel.FUNCTION,
            NodeLabel.EXTERNAL_MODULE,
        ),
    ),
    RelationshipSchema(
        (NodeLabel.CLASS, NodeLabel.ENUM),
        RelationshipType.IMPLEMENTS,
        # CLASS/ENUM targets: Dart has no `interface` keyword, so `implements
        # X` names a concrete class (its implicit interface) or an enum.
        (
            NodeLabel.INTERFACE,
            NodeLabel.CLASS,
            NodeLabel.ENUM,
            NodeLabel.EXTERNAL_MODULE,
        ),
    ),
    # TypeScript heritage onto a `type` alias of an object type:
    # `interface InvalidType extends IssueBase` and `class LazyPath implements
    # ParseInput` (zod's ZodError.ts and types.ts). The parent resolves to the
    # alias's Type node. Listed as two exact triples rather than adding Type
    # to the target lists above, which would also document a class that
    # `extends` an alias and an enum that `implements` one (issue #2536).
    RelationshipSchema(
        (NodeLabel.INTERFACE,),
        RelationshipType.INHERITS,
        (NodeLabel.TYPE,),
    ),
    RelationshipSchema(
        (NodeLabel.CLASS,),
        RelationshipType.IMPLEMENTS,
        (NodeLabel.TYPE,),
    ),
    # A Go defined type that is no struct (`type HandlerFunc func(...)`)
    # carries methods too, and implements an interface by having them.
    RelationshipSchema(
        (NodeLabel.TYPE,),
        RelationshipType.IMPLEMENTS,
        (NodeLabel.INTERFACE,),
    ),
    RelationshipSchema(
        # A method-body anonymous-class override is a Function node, so it
        # can source an OVERRIDES edge onto the base Method.
        (NodeLabel.METHOD, NodeLabel.FUNCTION),
        RelationshipType.OVERRIDES,
        (NodeLabel.METHOD,),
    ),
    RelationshipSchema(
        (NodeLabel.FUNCTION, NodeLabel.METHOD),
        RelationshipType.RETURNS,
        _TYPE_NODE_LABELS,
    ),
    RelationshipSchema(
        (NodeLabel.FUNCTION, NodeLabel.METHOD),
        RelationshipType.ACCEPTS,
        _TYPE_NODE_LABELS,
    ),
    RelationshipSchema(
        (NodeLabel.MODULE_IMPLEMENTATION,),
        RelationshipType.IMPLEMENTS,
        (NodeLabel.MODULE_INTERFACE,),
    ),
    RelationshipSchema(
        (NodeLabel.PROJECT,),
        RelationshipType.DEPENDS_ON_EXTERNAL,
        (NodeLabel.EXTERNAL_PACKAGE,),
    ),
    # A relative link in a Markdown document to a file in the repository
    # (issue #2394: emitted by the document tier but never documented). It
    # starts at the innermost Section holding it, or at the Module above the
    # first heading, and ends at the Section its anchor names, or at the File
    # (issue #2458).
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.SECTION),
        RelationshipType.LINKS_TO,
        (NodeLabel.FILE, NodeLabel.SECTION),
    ),
    # A class with no explicit constructor still runs its instance field
    # initializers at construction time, so those calls are attributed to
    # the class node itself (issue #3339); the class is therefore a CALLS
    # / REFERENCES / INSTANTIATES source alongside the callable callers.
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.CLASS),
        RelationshipType.CALLS,
        (NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.ENUM, NodeLabel.TYPE),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.CLASS),
        RelationshipType.REFERENCES,
        (NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.CLASS, NodeLabel.MODULE),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.CLASS),
        RelationshipType.INSTANTIATES,
        (NodeLabel.CLASS,),
    ),
    # PHP instanceof can test a value against interfaces and enums too.
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD),
        RelationshipType.REFERENCES,
        (NodeLabel.INTERFACE, NodeLabel.ENUM),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD),
        RelationshipType.PUBLISHES_TO,
        (NodeLabel.RESOURCE,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD),
        RelationshipType.CONSUMES_FROM,
        (NodeLabel.RESOURCE,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD),
        RelationshipType.READS_FROM,
        (NodeLabel.RESOURCE,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD),
        RelationshipType.WRITES_TO,
        (NodeLabel.RESOURCE,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.RESOURCE),
        RelationshipType.FLOWS_TO,
        (NodeLabel.MODULE, NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.RESOURCE),
    ),
    RelationshipSchema(
        (NodeLabel.FUNCTION, NodeLabel.METHOD, NodeLabel.FILE),
        RelationshipType.EXPOSES,
        (NodeLabel.RESOURCE,),
    ),
    RelationshipSchema(
        (NodeLabel.PROJECT,), RelationshipType.HAS_SERVICE, (NodeLabel.SERVICE,)
    ),
    RelationshipSchema(
        (NodeLabel.PROJECT,), RelationshipType.HAS_ENVIRONMENT, (NodeLabel.ENVIRONMENT,)
    ),
    RelationshipSchema(
        (NodeLabel.ENVIRONMENT,), RelationshipType.HAS_CONFIG, (NodeLabel.CONFIG_KEY,)
    ),
    RelationshipSchema(
        (NodeLabel.ENVIRONMENT,), RelationshipType.DEPLOYS, (NodeLabel.SERVICE,)
    ),
    RelationshipSchema(
        (NodeLabel.SERVICE,), RelationshipType.BUILDS, (NodeLabel.PROJECT,)
    ),
    RelationshipSchema(
        (NodeLabel.SERVICE,), RelationshipType.INJECTS, (NodeLabel.CONFIG_KEY,)
    ),
    RelationshipSchema(
        (NodeLabel.CONFIG_KEY,), RelationshipType.DEFINES_ENV, (NodeLabel.RESOURCE,)
    ),
    RelationshipSchema(
        (NodeLabel.SERVICE,), RelationshipType.MAY_REACH, (NodeLabel.SERVICE,)
    ),
    RelationshipSchema(
        (NodeLabel.PROJECT,), RelationshipType.HAS_TABLE, (NodeLabel.TABLE,)
    ),
    RelationshipSchema(
        (NodeLabel.FILE,), RelationshipType.DEFINES_TABLE, (NodeLabel.TABLE,)
    ),
    RelationshipSchema(
        (NodeLabel.FILE,), RelationshipType.ALTERS_TABLE, (NodeLabel.TABLE,)
    ),
    RelationshipSchema(
        (NodeLabel.TABLE,), RelationshipType.HAS_COLUMN, (NodeLabel.COLUMN,)
    ),
    RelationshipSchema(
        (
            NodeLabel.CLASS,
            NodeLabel.TYPE,
            NodeLabel.INTERFACE,
        ),
        RelationshipType.MAPS_TO,
        (NodeLabel.TABLE,),
    ),
    RelationshipSchema(
        (
            NodeLabel.MODULE,
            NodeLabel.FUNCTION,
            NodeLabel.METHOD,
        ),
        RelationshipType.READS_TABLE,
        (NodeLabel.TABLE,),
    ),
    RelationshipSchema(
        (
            NodeLabel.MODULE,
            NodeLabel.FUNCTION,
            NodeLabel.METHOD,
        ),
        RelationshipType.WRITES_TABLE,
        (NodeLabel.TABLE,),
    ),
    RelationshipSchema(
        (
            NodeLabel.MODULE,
            NodeLabel.FUNCTION,
            NodeLabel.METHOD,
        ),
        RelationshipType.READS_COLUMN,
        (NodeLabel.COLUMN,),
    ),
    RelationshipSchema(
        (
            NodeLabel.MODULE,
            NodeLabel.FUNCTION,
            NodeLabel.METHOD,
        ),
        RelationshipType.WRITES_COLUMN,
        (NodeLabel.COLUMN,),
    ),
    RelationshipSchema(
        (NodeLabel.TABLE,), RelationshipType.SAME_TABLE, (NodeLabel.TABLE,)
    ),
    RelationshipSchema(
        (NodeLabel.RESOURCE,),
        RelationshipType.RESOLVES_TO,
        (NodeLabel.RESOURCE,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE,),
        RelationshipType.IMPLEMENTS_PATTERN,
        (NodeLabel.PATTERN,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE,),
        RelationshipType.HAS_SMELL,
        (NodeLabel.CODE_SMELL,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE,),
        RelationshipType.HAS_VULNERABILITY,
        (NodeLabel.SECURITY_ISSUE,),
    ),
    # A gloss's subject: exactly one per gloss (issue #1808).
    RelationshipSchema(
        (NodeLabel.GLOSS,),
        RelationshipType.ANNOTATES,
        _GLOSS_TARGET_LABELS,
    ),
    # Symbols the gloss's text refers to, distinct from its subject, so a
    # traversal can find glosses that discuss a symbol without being filed
    # under it.
    RelationshipSchema(
        (NodeLabel.GLOSS,),
        RelationshipType.MENTIONS,
        _GLOSS_TARGET_LABELS,
    ),
    RelationshipSchema(
        (NodeLabel.FUNCTION, NodeLabel.METHOD),
        RelationshipType.HAS_PARAMETER,
        (NodeLabel.PARAMETER,),
    ),
    RelationshipSchema(
        _FIELD_OWNER_LABELS,
        RelationshipType.HAS_FIELD,
        (NodeLabel.FIELD,),
    ),
    # A Python enum is a Class (an `enum.Enum` subclass), so its members hang
    # off that Class (issue #2583); every other language's owner is an Enum.
    RelationshipSchema(
        (NodeLabel.ENUM, NodeLabel.CLASS),
        RelationshipType.HAS_VARIANT,
        (NodeLabel.ENUM_VARIANT,),
    ),
    RelationshipSchema(
        (NodeLabel.MODULE, *_FIELD_OWNER_LABELS),
        RelationshipType.DEFINES_CONSTANT,
        (NodeLabel.CONSTANT,),
    ),
    RelationshipSchema(
        (NodeLabel.PARAMETER, NodeLabel.FIELD, NodeLabel.CONSTANT),
        RelationshipType.OF_TYPE,
        _PARAMETER_TYPE_LABELS,
    ),
)


# The public surface snapshot (scripts/public_surface.py, issue #3629).


class SurfaceBounds(TypedDict):
    min: JsonValue
    max: JsonValue
    min_open: bool
    max_open: bool
    clamp: bool


class SurfacePathRule(TypedDict):
    exists: bool
    file_okay: bool
    dir_okay: bool
    readable: bool
    writable: bool
    resolve_path: bool
    allow_dash: bool


class SurfaceParam(TypedDict):
    name: str
    kind: str
    flags: list[str]
    type: str
    nargs: int
    choices: list[str] | None
    bounds: SurfaceBounds | None
    path: SurfacePathRule | None
    required: bool
    multiple: bool
    is_flag: bool
    hidden: bool
    default: JsonValue
    envvar: list[str]


class SurfaceCommand(TypedDict):
    command: str
    hidden: bool
    params: list[SurfaceParam]


class SurfaceMcpTool(TypedDict):
    name: str
    input_schema: JsonValue
    annotations: dict[str, bool]
    served_read_only: bool
    needs_extra: str | None


class SurfaceSetting(TypedDict):
    name: str
    env: list[str]
    env_only: bool
    type: str
    constraints: dict[str, JsonValue]
    default: JsonValue


class SurfaceNodeSchema(TypedDict):
    label: str
    properties: str


class SurfaceRelationshipSchema(TypedDict):
    type: str
    sources: list[str]
    targets: list[str]


class SurfaceRecordField(TypedDict):
    name: str
    type: str
    required: bool


class SurfaceRecord(TypedDict):
    name: str
    fields: list[SurfaceRecordField]


class SurfaceProtoField(TypedDict):
    name: str
    number: int
    type: str
    repeated: bool


class SurfaceProtoMessage(TypedDict):
    name: str
    fields: list[SurfaceProtoField]


class SurfaceProtoEnum(TypedDict):
    name: str
    values: dict[str, int]


class SurfaceSdkMember(TypedDict):
    name: str
    signature: str | None
    is_async: bool


class SurfaceSdkName(TypedDict):
    name: str
    signature: str | None
    is_async: bool
    members: list[SurfaceSdkMember]


class PublicSurface(TypedDict):
    version: int
    cli: list[SurfaceCommand]
    exit_codes: dict[str, int]
    mcp_tools: list[SurfaceMcpTool]
    settings: list[SurfaceSetting]
    graph_nodes: list[SurfaceNodeSchema]
    graph_relationships: list[SurfaceRelationshipSchema]
    export_json: list[SurfaceRecord]
    protobuf_index: list[SurfaceProtoMessage]
    protobuf_enums: list[SurfaceProtoEnum]
    python_sdk: list[SurfaceSdkName]
