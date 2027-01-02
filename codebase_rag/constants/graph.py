# Graph schema: node labels, relationships, keys, and Cypher queries.

from enum import StrEnum

from .deps import DEP_KEY_GROUP
from .languages import SupportedLanguage

KEY_NODES = "nodes"
KEY_RELATIONSHIPS = "relationships"
KEY_NODE_ID = "node_id"
KEY_LABELS = "labels"
KEY_LABEL = "label"
KEY_PROPERTIES = "properties"
KEY_PURGED = "purged"
KEY_EXPECTED_ROOT = "expected_root"
KEY_FROM_ID = "from_id"
KEY_TO_ID = "to_id"
KEY_TYPE = "type"
KEY_METADATA = "metadata"
KEY_TOTAL_NODES = "total_nodes"
KEY_TOTAL_RELATIONSHIPS = "total_relationships"
KEY_NODE_LABELS = "node_labels"
KEY_CAPTURE = "capture"
KEY_RELATIONSHIP_TYPES = "relationship_types"
KEY_EXPORTED_AT = "exported_at"
KEY_PARSER = "parser"
KEY_NAME = "name"
KEY_ROOT_PATH = "root_path"
KEY_ROOT_PATHS = "root_paths"
# The relationship types the project's last sync captured (issue #2521), in
# the shape the index manifest records them: an empty endpoint answer from a
# project that never captured `io` is "not recorded", not "none".
KEY_CAPTURED_RELATIONSHIPS = "captured_relationships"
KEY_PYTHON_FRONTEND = "python_frontend"
KEY_CLEAR_PYTHON_FRONTEND = "clear_python_frontend"
KEY_QUALIFIED_NAME = "qualified_name"
KEY_IS_PROPERTY = "is_property"
# The other member names a Python class body binds a method to
# (`run = _plain`), so a call through the alias reaches it (issue #2620).
KEY_MEMBER_ALIASES = "member_aliases"
# The member names a Python class body binds to a value that is no method
# (`run = None`), which hide a base class's `run` (issue #2620).
KEY_NON_METHOD_MEMBERS = "non_method_members"
# The C++ data members a call can invoke (`int (*cb)()`, `std::function`), so
# `o->cb()` may reach a free `cb` that member syntax otherwise rules out.
KEY_CALLABLE_FIELDS = "callable_fields"
# The types a Go interface embeds, as written (`Reader`, `io.Writer`): its
# method set includes theirs, so satisfying it needs them too (issue #2483).
KEY_EMBEDS = "embeds"
# Why cgr cannot tell which types implement a Go interface (a
# GoImplementersUnknown), or "" when it can (#3360). Written for every Go
# interface at each link, so a sync clears a mark that no longer holds.
KEY_IMPLEMENTERS_UNKNOWN = "implementers_unknown"
# A JS/TS function that is an object literal's property value, reached only
# through its object (issue #2435).
KEY_IS_OBJECT_MEMBER = "is_object_member"
# The qualified name of the binding an object member's literal is assigned to
# (`const api = { fetchUser() {} }` -> `<module>.api`), so `api.fetchUser()`
# resolves to it (issue #2763).
KEY_OBJECT_BINDING = "object_binding"
KEY_IS_MACRO = "is_macro"
# The path a Rust function's visibility is restricted to, as declared:
# `self` for a private one, `crate`, `super` or the `in` path of a
# `pub(...)`; absent for a plain `pub` one (PR #3242 review). A
# `macro_rules!` macro reads `self`: no glob of its module imports it.
KEY_RUST_VISIBILITY = "rust_visibility"
KEY_IS_BODY_SCOPED_NAME = "is_body_scoped_name"
KEY_QUERY = "query"
KEY_RESPONSE = "response"
KEY_START_LINE = "start_line"
# Column of the definition's own start token, and of its NAME token where the
# two differ (Go keys semantic call targets at the name identifier while span
# keys sit at the `func` keyword). Persisted so incremental runs can rehydrate
# the col-keyed location indexes for unchanged files (issue #1240).
KEY_START_COL = "start_col"
# Parameter node properties (issue #1804).
KEY_INDEX = "index"
# An enum variant's discriminant as written (issue #1807).
KEY_TYPE_NAME = "type_name"
KEY_IS_STATIC = "is_static"
KEY_IS_VARIADIC = "is_variadic"
KEY_HAS_DEFAULT = "has_default"
# Constant node properties (issue #1806).
KEY_VALUE = "value"
# The right-hand side is recorded as written, for the constants whose POINT
# is their value (a version string, a limit, a table name). A generated
# lookup table can be megabytes on one line, so anything longer is recorded
# as absent rather than truncated: a truncated literal reads as a valid one
# and would be wrong in the reassuring direction.
CONSTANT_VALUE_MAX_CHARS = 200
KEY_NAME_START_LINE = "name_start_line"
KEY_NAME_START_COL = "name_start_col"
# First line of the decorators or attributes written above a definition but
# outside its own node (Python's `decorated_definition`, Rust attribute items,
# TS method decorators, Dart metadata); set only when there are any. Kept
# apart from `start_line`, which call attribution, rename and the incremental
# deltas key on, and which a decorator's own call must stay outside of: it
# runs at definition time in the enclosing scope (issue #2428).
KEY_DECORATED_START_LINE = "decorated_start_line"
KEY_END_LINE = "end_line"
# Edge-site location properties (issue #1522). Every CALLS / REFERENCES /
# INSTANTIATES edge records the span of the expression that produced it, and
# every IMPORTS edge the span of its import statement, so a consumer can jump
# to, verify, or rewrite the exact site. Lines are 1-based and columns 0-based
# UTF-8 byte offsets into the line, as tree-sitter counts them, matching the
# node `start_line` / `start_col` convention (issue #3162). Sites are stored as
# ONE EDGE PER SITE: the site props join the MERGE key (see
# MERGE_KEY_PROPS_BY_REL), so a caller invoking one callee twice carries two
# parallel edges. Edges emitted without a site (pure-libclang macro uses,
# Roslyn facts, dynamic-trace write-back, inferred C# namespace imports) carry
# none of these keys: a pair's site-less rows share one site-less edge beside
# its located ones, and never write onto those (issue #2879).
KEY_LINE = "line"
# Fixed-Cypher parameter names for the deterministic graph queries (#1523).
KEY_QN = "qn"
# How a CALLS/REFERENCES/INSTANTIATES edge was resolved (issue #1526).
KEY_RESOLUTION = "resolution"
KEY_HEURISTIC_KIND = "heuristic_kind"
KEY_IMPLICIT = "implicit"
KEY_SPECIALIZATION = "specialization"
KEY_UNLOCATABLE = "unlocatable"
# Rename report fields (issue #1532).
KEY_SITES = "sites"
KEY_AMBIGUOUS = "ambiguous"
# Occurrences of the old name in code that no graph site accounts for (#2564).
KEY_UNPLANNED = "unplanned"


class RenameTargetKind(StrEnum):
    """Which occurrences of a renamed name the cross-check holds against the
    plan (#2564): a function's bare uses and those through its module, a
    method's uses through its class, its own object or a variable of its
    class (and, uncertain, other calls in files naming the class or
    importing from its module), a type's every occurrence but another
    module's that an import names."""

    FUNCTION = "function"
    METHOD = "method"
    TYPE = "type"


# Change-signature report fields (issue #1533); `verdict` is shared
# with rename.
KEY_UNMAPPED = "unmapped"
KEY_VERDICT = "verdict"
KEY_STRUCTURAL_DELTA = "structural_delta"
KEY_CYCLE = "cycle"
KEY_DISPATCH_LITERAL = "dispatch_literal"


class ImportScope(StrEnum):
    """Why an import does not run at module import time: it is inside a
    function body, which runs when called, or under `if TYPE_CHECKING:`,
    which never runs. Only module-time imports can make an import cycle."""

    FUNCTION = "function"
    TYPE_CHECKING_BLOCK = "type_checking"


class EdgeResolution(StrEnum):
    """Confidence of a call/reference edge, set where it is emitted.

    `exact`: the resolver bound the target through scope, import, type or
    signature. `overload`: one edge per same-named candidate. `heuristic`:
    a name-only match (trie suffix, wildcard import, package member, a
    receiver typed only by its parameter's name).
    `trace_confirmed`: a static edge a runtime trace observed. `dynamic`: a
    call only a trace saw, with the dispatch literal's site when found.
    """

    EXACT = "exact"
    OVERLOAD = "overload"
    HEURISTIC = "heuristic"
    TRACE_CONFIRMED = "trace_confirmed"
    DYNAMIC = "dynamic"


class HeuristicKind(StrEnum):
    """Name choices count eligible targets. Other guesses have no such count."""

    UNIQUE_NAME = "unique_name"
    RANKED = "ranked"
    UNIMPORTED = "unimported"
    OVERLOAD_FALLBACK = "overload_fallback"
    SCHEMA_FAN_OUT = "schema_fan_out"
    WILDCARD_IMPORT = "wildcard_import"
    RECEIVER_NAME = "receiver_name"
    MODULE_MEMBER = "module_member"
    MISSING_INCLUDE = "missing_include"
    DISPATCH = "dispatch"
    BUILD_VARIANT = "build_variant"
    REDIRECTED = "redirected"
    POINTER = "pointer"
    EXTERNAL_LINKAGE = "external_linkage"
    IMPLICIT = "implicit"
    OTHER = "other"


class ResolutionFloor(StrEnum):
    """Query thresholds. A unique name remains a heuristic on the edge."""

    HEURISTIC = EdgeResolution.HEURISTIC
    UNIQUE_NAME = HeuristicKind.UNIQUE_NAME
    OVERLOAD = EdgeResolution.OVERLOAD
    EXACT = EdgeResolution.EXACT
    DYNAMIC = EdgeResolution.DYNAMIC
    TRACE_CONFIRMED = EdgeResolution.TRACE_CONFIRMED


class GoImplementersUnknown(StrEnum):
    """Why cgr cannot tell which types implement a Go interface, so it links
    none by name and a rename of a method of its name refuses (#3360).

    `builds`: its method set differs between builds in more ways than cgr
    tells apart (past 64 alternatives, or a combination it cannot decide).
    `embeds`: it embeds an interface cgr cannot resolve (another module's, or
    a name it cannot find). `constraint`: whether some type implements it
    rests on a build constraint cgr cannot read or decide.
    """

    BUILDS = "builds"
    EMBEDS = "embeds"
    CONSTRAINT = "constraint"


# Ordering for `--min-resolution`: an edge with no label is a legacy static
# edge and ranks as exact; a trace-only edge ranks with the confirmed ones,
# a runtime having observed it.
RESOLUTION_RANK: dict[str, int] = {
    EdgeResolution.HEURISTIC: 1,
    EdgeResolution.OVERLOAD: 2,
    EdgeResolution.EXACT: 3,
    EdgeResolution.DYNAMIC: 4,
    EdgeResolution.TRACE_CONFIRMED: 4,
}
KEY_SUFFIX = "suffix"
KEY_VARIANT_PREFIX = "variant_prefix"
KEY_COL = "col"
KEY_END_COL = "end_col"
# What `cgr graph` and its MCP tools answer beside `col` and `end_col`: the same
# position counted in characters (Unicode code points) of the line, the column
# an editor or a `str` index uses. Derived from the file when the answer is
# read and never stored (issue #3162).
KEY_COL_CHAR = "col_char"
KEY_END_COL_CHAR = "end_col_char"
KEY_ARG_COUNT = "arg_count"
KEY_KWARG_NAMES = "kwarg_names"
# Call-site flags, present (true) only when the argument list unpacks a
# sequence (`*rest`) or a mapping (`**opts`). Neither is counted in
# `arg_count`: each passes an unknown number of arguments (issue #2635).
KEY_STAR_ARGS = "star_args"
KEY_STAR_KWARGS = "star_kwargs"
# Call-site rows: where the invoked symbol is defined. `path` on those rows is
# the file holding the site, which is the caller's (issue #2460).
KEY_CALLEE_PATH = "callee_path"
# CALLS from a function to a callback it receives (issue #2459): the
# parameter the function invokes it through. The site is that invocation,
# where the name written is the parameter's, never the callee's.
KEY_VIA = "via"
KEY_VIA_PARAM = "via_param"
# On a CALLS edge pytest makes (`via` is "fixture"): the name the caller
# requests the fixture by, which `name=` or an import can make another than
# the function's own.
KEY_REQUESTED_AS = "requested_as"
# IMPORTS only: the name the statement binds in the importing scope (the
# `as` name when renamed, else the imported/module name) and, for
# symbol-level imports (`from x import y`, `import { y }`, `use a::b::y`),
# the symbol's own name. A whole-module import has no `imported_name`.
KEY_ALIAS = "alias"
KEY_IMPORTED_NAME = "imported_name"
# On an IMPORTS edge whose statement does not run when its module is imported
# (issue #2685); absent on one that does. Values are `ImportScope`.
KEY_IMPORT_SCOPE = "import_scope"
# `imported_name` of a wildcard import (`from x import *`, `export * from`).
IMPORTED_NAME_WILDCARD = "*"
KEY_PATH = "path"
# Literal relative specifiers this module imported that named no file on disk
# when it was parsed ("./index"). A dropped IMPORTS edge leaves no row for the
# target-side lookup to match, so the waiting importer is recorded here and
# stays findable from the created file's path alone (issue #1714).
KEY_UNRESOLVED_SPECIFIERS = "unresolved_specifiers"
# Names this module referenced and could not resolve when it was parsed: an
# import that named no module (the guessed qn and the written name), a quoted
# include matching no file, a base class that resolved to nothing or to a
# phantom, a call with no callee. A file ADDED later is matched against them
# so the modules that waited for it are re-parsed (issue #1568). Written
# unconditionally on every parse so a resolved name clears.
KEY_UNRESOLVED_REFERENCES = "unresolved_references"
# The dotted namespace a PHP file declares (`App.Util`), on its Module: a
# `use function App\\Util\\slug` matches it, and only a parse of the file
# gives it, so an incremental run reads it back from here (issue #3277).
KEY_PHP_NAMESPACE = "php_namespace"
# Shadowed or aliased Python runtime module-namespace re-export dependencies
# (`alias|imported_name|target_module_qn`) not already represented by a runtime
# `IMPORTS` edge, so incremental sync and scoped re-ingest still invalidate
# chained consumers without altering rename's `IMPORTS` edge safeguards.
KEY_PYTHON_RUNTIME_REEXPORTS = "python_runtime_reexports"
KEY_ABSOLUTE_PATH = "absolute_path"
TABLE_QN_PREFIX = "table::"
SQL_BIND_SITE = "sql:{line}:{col}"
# Whether flow analysis covered a Module: its language is in the source/sink
# registry AND the FLOWS_TO capture group was enabled at indexing. Read by
# the three-verdict flow reachability query (issue #1050).
KEY_FLOW_COVERED = "flow_covered"
# What a Module's callers can see of it, hashed (issue #2531): its
# definitions, signatures and module-level statements, and the parts of
# function bodies cross-file inference reads. A sync that re-parses the file
# compares the stored value with the new source's, and leaves the callers'
# edges as they are when the two agree.
KEY_INTERFACE_FINGERPRINT = "interface_fingerprint"
KEY_GENERATED = "generated"
KEY_GENERATOR = "generator"
KEY_EXTENSION = "extension"
KEY_MODULE_TYPE = "module_type"
KEY_IMPLEMENTS_MODULE = "implements_module"
KEY_PROPS = "props"
# The `$id` a per-node query addresses its node by.
KEY_ID = "id"
# A shared node's inbound-edge count in the isolated check's snapshot.
KEY_CREATED = "created"
KEY_FROM_VAL = "from_val"
KEY_TO_VAL = "to_val"
# A relationship row's ordinal in its batch: the flush counts the rows it
# wrote by it, so two identical rows stay two (issue #2879).
MG_DENSE_SITE_THRESHOLD = 32
KEY_EDGE_ID = "edge_id"
KEY_ROW_INDEX = "row_index"
# Columns of the endpoint lookup a relationship flush runs when rows were lost:
# whether each failed row's source/target node was absent (issue #2438).
KEY_FROM_MISSING = "from_missing"
KEY_TO_MISSING = "to_missing"
KEY_FROM_LABEL = "from_label"
KEY_FROM_QN = "from_qn"
KEY_REL_TYPE = "rel_type"
KEY_TO_LABEL = "to_label"
KEY_TO_QN = "to_qn"
# Structural delta rows (issue #1525).
KEY_FROM_PATH = "from_path"
KEY_QNS = "qns"
KEY_TO_PATH = "to_path"
# Trace-edge carry rows and parameters (issue #2429): each endpoint's
# `anchor_hash` when the edge was read, and the qualified names whose static
# edges are looked up after the re-parse.
KEY_FROM_HASH = "from_hash"
KEY_TO_HASH = "to_hash"
KEY_FROM_QNS = "from_qns"
KEY_TO_QNS = "to_qns"
# The frontier node a hierarchy hop row was reached from (issue #2624).
KEY_THROUGH = "through"
KEY_PROJECT_PREFIX = "project_prefix"
KEY_LONGER_PROJECT_PREFIXES = "longer_project_prefixes"
KEY_VERSION_SPEC = "version_spec"
KEY_PREFIX = "prefix"
KEY_PROJECT_NAME = "project_name"
# The residual-node count `cgr prune` reads back after a purge (#2479).
KEY_RESIDUAL_NODES = "residual"
# Registered projects whose names extend this one (`svc.v2` under `svc`).
KEY_NESTED_PROJECTS = "nested_projects"
# The incomplete-run marker's phase (#1705 review): whether the run it records
# had reached its first graph write when the marker was last updated.
KEY_WRITING = "writing"
# Whether a marker `CYPHER_PROJECT_IS_INCOMPLETE` returns records a run that
# has not finished.
KEY_RUN_INCOMPLETE = "run_incomplete"
# Identifies ONE run's incomplete-run marker. Two registries can index the
# same project concurrently (the ingestor lock is per instance), and a marker
# keyed only by project let the second run's clear delete the first run's
# marker (issue #1709).
KEY_RUN_ID = "run_id"
# Who wrote the CLI sync's incomplete-run marker (PR #2532 review): the host
# (machine and pid namespace) and pid of its process, and a token unique to
# that one sync, so `delete-project` clears it only once that sync provably
# stopped, and only if no newer sync has re-marked it since. The MCP
# server's and `cgr check`'s markers name the host and pid too, so a full
# rebuild retires one only once its process exited (review of PR #3496).
KEY_OWNER_HOST = "owner_host"
KEY_OWNER_PID = "owner_pid"
KEY_OWNER_TOKEN = "owner_token"
# When a sync of the project last completed, on its Project node (#2444).
KEY_LAST_SYNCED_AT = "last_synced_at"
KEY_CALL_PASS_FAILURES = "call_pass_failures"
# ast-grep finding node properties (issue #413)
KEY_MESSAGE = "message"
KEY_SNIPPET = "snippet"
# Structural clone-detection fingerprints, stamped on Function/Method at
# ingest and read back by `cgr duplicates` and the find_duplicate_code tool.
KEY_AST_FINGERPRINT = "ast_fingerprint"
KEY_AST_FINGERPRINT_NODES = "ast_fingerprint_nodes"
KEY_AST_BRANCH_FINGERPRINTS = "ast_branch_fingerprints"

ERR_SUBSTR_ALREADY_EXISTS = "already exists"
# A statement Memgraph rejects as a transient conflict (another transaction
# holds what it writes) is sent again after a doubling wait: 0.2 s, 0.4 s,
# 0.8 s, 1.6 s, then the error stands (issue #2441).
MG_TRANSIENT_RETRY_ATTEMPTS = 5
MG_TRANSIENT_RETRY_BASE_DELAY_S = 0.2

PROTOBUF_INDEX_FILE = "index.bin"
PROTOBUF_PAYLOAD_ONEOF = "payload"
PROTOBUF_NODES_FILE = "nodes.bin"
PROTOBUF_RELS_FILE = "relationships.bin"


ONEOF_MODULE = "module"
ONEOF_RESOURCE = "resource"
ONEOF_FIELD = "field"


class UniqueKeyType(StrEnum):
    NAME = KEY_NAME
    PATH = KEY_PATH
    ABSOLUTE_PATH = KEY_ABSOLUTE_PATH
    QUALIFIED_NAME = KEY_QUALIFIED_NAME


class NodeLabel(StrEnum):
    PROJECT = "Project"
    PACKAGE = "Package"
    FOLDER = "Folder"
    FILE = "File"
    MODULE = "Module"
    CLASS = "Class"
    FUNCTION = "Function"
    METHOD = "Method"
    INTERFACE = "Interface"
    ENUM = "Enum"
    TYPE = "Type"
    UNION = "Union"
    MODULE_INTERFACE = "ModuleInterface"
    MODULE_IMPLEMENTATION = "ModuleImplementation"
    EXTERNAL_PACKAGE = "ExternalPackage"
    EXTERNAL_MODULE = "ExternalModule"
    TABLE = "Table"
    COLUMN = "Column"
    SERVICE = "Service"
    ENVIRONMENT = "Environment"
    CONFIG_KEY = "ConfigKey"
    RESOURCE = "Resource"
    # A heading and the prose beneath it in a document (issue #1426). Sections
    # nest by heading level, so a Section CONTAINS_SECTION its subsections.
    SECTION = "Section"
    # ast-grep findings (issue #413): quality/security signals attached to a
    # Module. Opt-in via CaptureGroup.FINDINGS.
    PATTERN = "Pattern"
    CODE_SMELL = "CodeSmell"
    SECURITY_ISSUE = "SecurityIssue"
    # A durable note an agent writes ABOUT code, never into it (issue #1808).
    # A node rather than a property because its payload is edges: a note like
    # "mirrors `parse_header`; safe because `validate()` runs first" mentions
    # other symbols, and those mentions are the thing worth traversing. Every
    # surveyed system that only reads documentation back on its owner uses a
    # field instead; the ones that resolve references (Kythe, Roslyn) use a
    # node. Kept out of source files because formatters move and occasionally
    # delete comments, and no cross-language exemption for a structured
    # comment is achievable.
    GLOSS = "Gloss"
    # A declared formal parameter of a Function or Method (issue #1804).
    PARAMETER = "Parameter"
    FIELD = "Field"
    # A variant an Enum declares (issue #1807).
    ENUM_VARIANT = "EnumVariant"
    # A named constant a Module declares (issue #1806). Python module
    # scope only for now; a class-level member is a Field (#1805).
    CONSTANT = "Constant"


# Synthetic qualified name for a Resource node: resource::<kind>::<identity>.
# Kept here rather than with the IO parsers so a graph reader can recognise a
# resource qn without importing the parser stack, which the CLI defers.
RESOURCE_QN_FORMAT = "resource::{kind}::{identity}"


_NODE_LABEL_UNIQUE_KEYS: dict[NodeLabel, UniqueKeyType] = {
    NodeLabel.PROJECT: UniqueKeyType.NAME,
    NodeLabel.PACKAGE: UniqueKeyType.QUALIFIED_NAME,
    # Folder and File identity must be per checkout: keyed on the bare
    # relative path, two same-layout projects in the shared graph merge
    # onto one node and delete-project crosses into the sibling's subtree
    # (issue #897).
    NodeLabel.FOLDER: UniqueKeyType.ABSOLUTE_PATH,
    NodeLabel.FILE: UniqueKeyType.ABSOLUTE_PATH,
    NodeLabel.MODULE: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.CLASS: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.FUNCTION: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.METHOD: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.INTERFACE: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.ENUM: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.TYPE: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.UNION: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.MODULE_INTERFACE: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.MODULE_IMPLEMENTATION: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.EXTERNAL_PACKAGE: UniqueKeyType.NAME,
    NodeLabel.EXTERNAL_MODULE: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.TABLE: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.COLUMN: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.SERVICE: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.ENVIRONMENT: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.CONFIG_KEY: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.RESOURCE: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.SECTION: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.PATTERN: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.CODE_SMELL: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.SECURITY_ISSUE: UniqueKeyType.QUALIFIED_NAME,
    # A gloss's identity is its own id, not the symbol it describes:
    # one symbol carries many glosses, and a gloss outlives the symbol moving.
    # It reuses the `qualified_name` key so the existing constraint, index
    # and MERGE machinery apply unchanged.
    NodeLabel.GLOSS: UniqueKeyType.QUALIFIED_NAME,
    # <callable qn>.<index>: one node per declared slot, keyed so a rename of
    # the parameter is an update of the same node, not a new one.
    NodeLabel.PARAMETER: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.FIELD: UniqueKeyType.QUALIFIED_NAME,
    NodeLabel.ENUM_VARIANT: UniqueKeyType.QUALIFIED_NAME,
    # <module qn>.<NAME>: a rename is a new constant, not an update of
    # this one, the same as every other qualified-name-keyed label.
    NodeLabel.CONSTANT: UniqueKeyType.QUALIFIED_NAME,
}

_missing_keys = set(NodeLabel) - set(_NODE_LABEL_UNIQUE_KEYS.keys())
if _missing_keys:
    raise RuntimeError(
        f"NodeLabel(s) missing from _NODE_LABEL_UNIQUE_KEYS: {sorted(_missing_keys)}. "
        "Every NodeLabel MUST have a unique key defined."
    )


class RelationshipType(StrEnum):
    CONTAINS_PACKAGE = "CONTAINS_PACKAGE"
    CONTAINS_FOLDER = "CONTAINS_FOLDER"
    CONTAINS_FILE = "CONTAINS_FILE"
    CONTAINS_MODULE = "CONTAINS_MODULE"
    CONTAINS_SECTION = "CONTAINS_SECTION"
    DEFINES = "DEFINES"
    DEFINES_METHOD = "DEFINES_METHOD"
    IMPORTS = "IMPORTS"
    EXPORTS = "EXPORTS"
    EXPORTS_MODULE = "EXPORTS_MODULE"
    IMPLEMENTS_MODULE = "IMPLEMENTS_MODULE"
    INHERITS = "INHERITS"
    IMPLEMENTS = "IMPLEMENTS"
    OVERRIDES = "OVERRIDES"
    # Function/Method -> the project type its annotation names (issue #1527).
    RETURNS = "RETURNS"
    ACCEPTS = "ACCEPTS"
    CALLS = "CALLS"
    REFERENCES = "REFERENCES"
    INSTANTIATES = "INSTANTIATES"
    DEPENDS_ON_EXTERNAL = "DEPENDS_ON_EXTERNAL"
    HAS_TABLE = "HAS_TABLE"
    DEFINES_TABLE = "DEFINES_TABLE"
    ALTERS_TABLE = "ALTERS_TABLE"
    HAS_COLUMN = "HAS_COLUMN"
    MAPS_TO = "MAPS_TO"
    READS_TABLE = "READS_TABLE"
    WRITES_TABLE = "WRITES_TABLE"
    READS_COLUMN = "READS_COLUMN"
    WRITES_COLUMN = "WRITES_COLUMN"
    SAME_TABLE = "SAME_TABLE"
    HAS_SERVICE = "HAS_SERVICE"
    HAS_ENVIRONMENT = "HAS_ENVIRONMENT"
    HAS_CONFIG = "HAS_CONFIG"
    DEPLOYS = "DEPLOYS"
    BUILDS = "BUILDS"
    INJECTS = "INJECTS"
    DEFINES_ENV = "DEFINES_ENV"
    MAY_REACH = "MAY_REACH"
    PUBLISHES_TO = "PUBLISHES_TO"
    CONSUMES_FROM = "CONSUMES_FROM"
    READS_FROM = "READS_FROM"
    WRITES_TO = "WRITES_TO"
    FLOWS_TO = "FLOWS_TO"
    EXPOSES = "EXPOSES"
    RESOLVES_TO = "RESOLVES_TO"
    IMPLEMENTS_PATTERN = "IMPLEMENTS_PATTERN"
    HAS_SMELL = "HAS_SMELL"
    HAS_VULNERABILITY = "HAS_VULNERABILITY"
    # A relative link from a document to another file in the repository
    # (issue #164). The document equivalent of an import: it is how a README
    # or a guide states which files it is about.
    LINKS_TO = "LINKS_TO"
    # The symbol a gloss is ABOUT (issue #1808). Exactly one per gloss:
    # a gloss with two subjects is two glosses.
    ANNOTATES = "ANNOTATES"
    # A symbol a gloss's text refers to, distinct from its subject.
    # "mirrors `parse_header`" ANNOTATES the function it is attached to and
    # MENTIONS `parse_header`. Keeping them apart is the point of the node:
    # traversing MENTIONS finds glosses that talk about a symbol without
    # being filed under it.
    MENTIONS = "MENTIONS"
    # Function|Method -> Parameter, carrying {index} (issue #1804).
    HAS_PARAMETER = "HAS_PARAMETER"
    HAS_FIELD = "HAS_FIELD"
    # Enum -> EnumVariant, carrying {index} (issue #1807).
    HAS_VARIANT = "HAS_VARIANT"
    # Parameter -> the project type its annotation resolves to.
    OF_TYPE = "OF_TYPE"
    # Module -> Constant (issue #1806). Named for the declaring side like
    # DEFINES / DEFINES_METHOD, because a module DEFINES its constants;
    # HAS_FIELD reads from the owner's side because a field is part of it.
    DEFINES_CONSTANT = "DEFINES_CONSTANT"


# The relationships out of a language's files that its link writes again on
# every run, from every file's declarations, unchanged ones included, so an
# incremental run restores none it captured: restored, one an edit took away
# stayed beside the link's (docs/reports/PHASE3_GO.md, section 4). Go's
# implicit interfaces and the overrides they join (issue #2483).
RELINKED_EVERY_RUN: dict[SupportedLanguage, frozenset[RelationshipType]] = {
    SupportedLanguage.GO: frozenset(
        {RelationshipType.IMPLEMENTS, RelationshipType.OVERRIDES}
    ),
}


class CaptureGroup(StrEnum):
    STRUCTURE = "structure"
    CALLS = "calls"
    TYPES = "types"
    IMPORTS = "imports"
    SCHEMA = "schema"
    DEPLOYMENT = "deployment"
    IO = "io"
    FINDINGS = "findings"
    # Not parsed from source like the groups above: glosses are WRITTEN by an
    # agent and read back later (issue #1808). It is a capture group so the
    # label and its edges obey the same enable/disable contract as everything
    # else, rather than becoming a second, parallel mechanism.
    GLOSSES = "glosses"
    PARAMETERS = "parameters"
    FIELDS = "fields"
    ENUM_VARIANTS = "enum_variants"
    CONSTANTS = "constants"


# Each relationship type belongs to exactly one capture group. The guard below
# enforces total coverage, so a new RelationshipType cannot silently escape the
# capture model.
CAPTURE_GROUP_RELS: dict[CaptureGroup, frozenset[RelationshipType]] = {
    CaptureGroup.STRUCTURE: frozenset(
        {
            RelationshipType.CONTAINS_PACKAGE,
            RelationshipType.CONTAINS_FOLDER,
            RelationshipType.CONTAINS_FILE,
            RelationshipType.CONTAINS_MODULE,
            RelationshipType.CONTAINS_SECTION,
            RelationshipType.DEFINES,
            RelationshipType.DEFINES_METHOD,
        }
    ),
    CaptureGroup.CALLS: frozenset(
        {
            RelationshipType.CALLS,
            RelationshipType.REFERENCES,
            RelationshipType.INSTANTIATES,
        }
    ),
    CaptureGroup.TYPES: frozenset(
        {
            RelationshipType.INHERITS,
            RelationshipType.IMPLEMENTS,
            RelationshipType.IMPLEMENTS_MODULE,
            RelationshipType.OVERRIDES,
            RelationshipType.RETURNS,
            RelationshipType.ACCEPTS,
        }
    ),
    CaptureGroup.IMPORTS: frozenset(
        {
            RelationshipType.IMPORTS,
            RelationshipType.EXPORTS,
            RelationshipType.EXPORTS_MODULE,
            RelationshipType.DEPENDS_ON_EXTERNAL,
            RelationshipType.LINKS_TO,
        }
    ),
    CaptureGroup.SCHEMA: frozenset(
        {
            RelationshipType.HAS_TABLE,
            RelationshipType.DEFINES_TABLE,
            RelationshipType.ALTERS_TABLE,
            RelationshipType.HAS_COLUMN,
            RelationshipType.MAPS_TO,
            RelationshipType.READS_TABLE,
            RelationshipType.WRITES_TABLE,
            RelationshipType.READS_COLUMN,
            RelationshipType.WRITES_COLUMN,
            RelationshipType.SAME_TABLE,
        }
    ),
    CaptureGroup.DEPLOYMENT: frozenset(
        {
            RelationshipType.HAS_SERVICE,
            RelationshipType.HAS_ENVIRONMENT,
            RelationshipType.HAS_CONFIG,
            RelationshipType.DEPLOYS,
            RelationshipType.BUILDS,
            RelationshipType.INJECTS,
            RelationshipType.DEFINES_ENV,
            RelationshipType.MAY_REACH,
        }
    ),
    CaptureGroup.IO: frozenset(
        {
            RelationshipType.PUBLISHES_TO,
            RelationshipType.CONSUMES_FROM,
            RelationshipType.READS_FROM,
            RelationshipType.WRITES_TO,
            RelationshipType.FLOWS_TO,
            RelationshipType.EXPOSES,
            RelationshipType.RESOLVES_TO,
        }
    ),
    CaptureGroup.FINDINGS: frozenset(
        {
            RelationshipType.IMPLEMENTS_PATTERN,
            RelationshipType.HAS_SMELL,
            RelationshipType.HAS_VULNERABILITY,
        }
    ),
    CaptureGroup.GLOSSES: frozenset(
        {
            RelationshipType.ANNOTATES,
            RelationshipType.MENTIONS,
        }
    ),
    # Opt-in (issue #1804): roughly 2.6x the node count of a repo, and the
    # per-parameter OF_TYPE resolution is measured at 1.16x today's ACCEPTS.
    CaptureGroup.PARAMETERS: frozenset(
        {
            RelationshipType.HAS_PARAMETER,
            RelationshipType.OF_TYPE,
        }
    ),
    # Opt-in (issue #1805), like parameters. OF_TYPE is NOT listed here: the
    # capture contract puts every relationship in exactly one group (a
    # relationship in two would make "enabled" ambiguous), and OF_TYPE already
    # belongs to `parameters`. A field's type edge is therefore captured
    # whenever the `parameters` group is on -- one relationship, one switch --
    # and `fields` alone yields Field nodes and HAS_FIELD only.
    CaptureGroup.FIELDS: frozenset({RelationshipType.HAS_FIELD}),
    # Opt-in like fields (issue #1807).
    CaptureGroup.ENUM_VARIANTS: frozenset({RelationshipType.HAS_VARIANT}),
    # Opt-in (issue #1806), like parameters and fields. OF_TYPE is NOT
    # listed here for the same reason it is not under `fields`: every
    # relationship belongs to exactly one group, and OF_TYPE is already
    # under `parameters`. So a constant's type edge is captured whenever
    # `parameters` is on, and `constants` alone yields Constant nodes and
    # DEFINES_CONSTANT only.
    CaptureGroup.CONSTANTS: frozenset({RelationshipType.DEFINES_CONSTANT}),
}

# Node labels a group exclusively owns; the label is captured only while the
# owning group has an enabled relationship. Labels owned by no group are always
# captured.
# The labels a "definition" lookup may return: things with a body a reader can
# be shown, each carrying start_line/end_line. Sourced here rather than spelled
# out per query so a new label joins every lookup at once.
#
# Deliberately an ALLOWLIST. The predecessor excluded Field and Parameter by
# name, which fails OPEN: the next property-bearing label added would silently
# start winning definition lookups again, returning a row with no end_line and
# making an indexed definition read as not found (issue #1925).
DEFINITION_NODE_LABELS: frozenset[NodeLabel] = frozenset(
    {
        NodeLabel.FUNCTION,
        NodeLabel.METHOD,
        NodeLabel.CLASS,
        NodeLabel.INTERFACE,
        NodeLabel.ENUM,
        NodeLabel.TYPE,
        NodeLabel.UNION,
        NodeLabel.MODULE,
    }
)


# What `find_code_snippet` may return: a definition, plus every other node
# that carries a readable span (start_line, end_line and a path), because the
# retriever can read source for those and returned them before this lookup
# was narrowed. Dropping one reproduces issue #1925's own symptom on another
# label: a Markdown `Section`, and the three finding nodes, each resolved
# successfully on `main`.
#
# Kept separate from DEFINITION_NODE_LABELS because none of these is a
# definition for the graph-query and gloss lookups, which never matched one.
SPAN_BEARING_NODE_LABELS: frozenset[NodeLabel] = frozenset(
    {
        NodeLabel.TABLE,
        NodeLabel.SECTION,
        NodeLabel.PATTERN,
        NodeLabel.CODE_SMELL,
        NodeLabel.SECURITY_ISSUE,
    }
)
SNIPPET_NODE_LABELS: frozenset[NodeLabel] = (
    DEFINITION_NODE_LABELS | SPAN_BEARING_NODE_LABELS
)


CAPTURE_GROUP_NODE_LABELS: dict[CaptureGroup, frozenset[NodeLabel]] = {
    CaptureGroup.SCHEMA: frozenset({NodeLabel.TABLE, NodeLabel.COLUMN}),
    CaptureGroup.DEPLOYMENT: frozenset(
        {NodeLabel.SERVICE, NodeLabel.ENVIRONMENT, NodeLabel.CONFIG_KEY}
    ),
    CaptureGroup.IO: frozenset({NodeLabel.RESOURCE}),
    CaptureGroup.FINDINGS: frozenset(
        {NodeLabel.PATTERN, NodeLabel.CODE_SMELL, NodeLabel.SECURITY_ISSUE}
    ),
    CaptureGroup.GLOSSES: frozenset({NodeLabel.GLOSS}),
    CaptureGroup.PARAMETERS: frozenset({NodeLabel.PARAMETER}),
    CaptureGroup.FIELDS: frozenset({NodeLabel.FIELD}),
    CaptureGroup.ENUM_VARIANTS: frozenset({NodeLabel.ENUM_VARIANT}),
    CaptureGroup.CONSTANTS: frozenset({NodeLabel.CONSTANT}),
}

# Groups enabled when the user configures nothing. Add-ons (io) are opt-in.
DEFAULT_CAPTURE_GROUPS: frozenset[CaptureGroup] = frozenset(
    {
        CaptureGroup.STRUCTURE,
        CaptureGroup.CALLS,
        CaptureGroup.TYPES,
        CaptureGroup.IMPORTS,
    }
)

# What a dependent of a re-parsed file may hold into it and still keep its
# edges without a re-parse (issue #2531): the relationships CYPHER_INBOUND_EDGES
# captures for source-derived edges and the restore re-emits by qualified
# name, onto targets the restore can find again (a Module, or a definition
# the function registry holds once the file is re-parsed).
INTERFACE_RESTORED_RELS: frozenset[RelationshipType] = frozenset(
    {
        RelationshipType.CALLS,
        RelationshipType.REFERENCES,
        RelationshipType.INSTANTIATES,
        RelationshipType.IMPORTS,
        RelationshipType.INHERITS,
        RelationshipType.IMPLEMENTS,
        RelationshipType.OVERRIDES,
        RelationshipType.RETURNS,
        RelationshipType.ACCEPTS,
    }
)
INTERFACE_RESTORED_TARGET_LABELS: frozenset[NodeLabel] = DEFINITION_NODE_LABELS
# The capture groups whose cross-file readers the interface fingerprint was
# written against. Any other group enabled (data flow, parameters, fields,
# ...) brings readers it does not model, so every dependent is re-parsed.
INTERFACE_SKIP_RELS: frozenset[RelationshipType] = frozenset().union(
    *(
        CAPTURE_GROUP_RELS[group]
        for group in (*DEFAULT_CAPTURE_GROUPS, CaptureGroup.GLOSSES)
    )
)

# What each group adds, for the generated Capture Groups table in
# docs/architecture/graph-schema.md; its labels and relationships come from
# the maps above. Keyed by group so a new group without a line fails
# test_capture_groups_docs instead of reaching the docs undescribed (#2584).
CAPTURE_GROUP_SUMMARIES: dict[CaptureGroup, str] = {
    CaptureGroup.STRUCTURE: (
        "The containment tree from the project down to modules and document "
        "sections, and what each module, class or function defines."
    ),
    CaptureGroup.CALLS: (
        "Call sites, functions and classes used as values, and class instantiations."
    ),
    CaptureGroup.TYPES: (
        "Inheritance, interface and module implementation, method overrides, "
        "and the project types a signature returns or accepts."
    ),
    CaptureGroup.IMPORTS: (
        "Imports and exports between modules, the project's external package "
        "dependencies, and document links to files."
    ),
    CaptureGroup.SCHEMA: (
        "Database tables and columns, migrations, ORM mappings and the "
        "code that reads and writes them."
    ),
    CaptureGroup.DEPLOYMENT: (
        "Deployment services, environments and configuration keys, with "
        "network paths and links to code that reads them."
    ),
    CaptureGroup.IO: (
        "External resources code reads, writes or exposes (files, environment "
        "variables, network, databases, endpoints, message topics), value flow between them, "
        "and client calls resolved to the endpoints they reach."
    ),
    CaptureGroup.FINDINGS: (
        "ast-grep findings on each module: design patterns, code smells and "
        "security issues."
    ),
    CaptureGroup.GLOSSES: (
        "Notes agents write about definitions with the annotate MCP tool, "
        "rather than anything parsed from source."
    ),
    CaptureGroup.PARAMETERS: (
        "One node per declared parameter of a function or method, and the "
        "OF_TYPE edge from a parameter or field to the project type its "
        "annotation names."
    ),
    CaptureGroup.FIELDS: (
        "One node per field of a class, interface, enum, type or union. A "
        "field's OF_TYPE edge belongs to parameters, so field types need both."
    ),
    CaptureGroup.ENUM_VARIANTS: (
        "One node per enum member, with its position and value."
    ),
    CaptureGroup.CONSTANTS: (
        "One node per constant declared by a module or type, with its declared type and value. "
        "A constant's OF_TYPE edge belongs to parameters, so constant types "
        "need both."
    ),
}

CAPTURE_TOKEN_ALL = "all"
CAPTURE_TOKEN_NONE = "none"
CAPTURE_DROP_PREFIX = "-"
CAPTURE_ADD_PREFIX = "+"

_capture_covered = frozenset().union(*CAPTURE_GROUP_RELS.values())
_capture_missing = set(RelationshipType) - _capture_covered
if _capture_missing:
    raise RuntimeError(
        f"RelationshipType(s) missing from CAPTURE_GROUP_RELS: {_capture_missing}. "
        "Every RelationshipType MUST belong to exactly one capture group."
    )


class AuditCheck(StrEnum):
    ORPHAN_NODE = "orphan_node"
    UNDOCUMENTED_LABEL = "undocumented_label"
    UNDOCUMENTED_PROPERTY = "undocumented_property"
    MISSING_REQUIRED_PROPERTY = "missing_required_property"
    UNDOCUMENTED_RELATIONSHIP = "undocumented_relationship"
    DANGLING_RELATIONSHIP = "dangling_relationship"


# Labels cgr writes for its own bookkeeping rather than as part of the code
# graph: not in NODE_SCHEMAS (the Cypher prompt is built from it), and not
# graded by the structural audit. `IncompleteRun` is the sync marker, which
# doctor reports as an interrupted sync instead (issue #2394).
AUDIT_BOOKKEEPING_LABELS = frozenset({"IncompleteRun"})

# Graph audit violation details (issue #646)
AUDIT_DETAIL_ORPHAN = "{label} '{key}' has no relationships"
AUDIT_DETAIL_UNDOCUMENTED_LABEL = "label '{label}' is not documented in NODE_SCHEMAS"
AUDIT_DETAIL_UNDOCUMENTED_RELATIONSHIP = (
    "({from_label})-[:{rel_type}]->({to_label}) is not documented"
    " in RELATIONSHIP_SCHEMAS"
)


NODE_PROJECT = NodeLabel.PROJECT

KEY_PARAMETERS = "parameters"
KEY_TYPE_PARAMETERS = "type_parameters"
# Declared Markdown front-matter, as sorted "key=value" entries (issue #1448).
# A list value is one entry with its items comma-joined, "tags=a,b" (#2458).
KEY_FRONT_MATTER = "front_matter"
# A Markdown link's own words and fragment, on its LINKS_TO edge beside the
# shared site keys `line`/`col`/`end_line`/`end_col` (issue #2458). `anchor`
# is the fragment as written, absent when the link has none.
KEY_LINK_TEXT = "text"
KEY_ANCHOR = "anchor"
# The relative link paths a document writes that name no file in the
# repository, as written and in source order. Always emitted, empty included,
# for the reason KEY_FRONT_MATTER is: `SET n += props` cannot clear an
# omitted key, so a fixed link would otherwise stay listed as broken.
KEY_BROKEN_LINKS = "broken_links"
KEY_DECORATORS = "decorators"
# The largest line a `path:line` target is looked up at: past it no source
# file has the line, and the value would overflow a Bolt integer.
GRAPH_MAX_SOURCE_LINE = 2**31 - 1
# Return and parameter annotations as written (issue #1527). `return_type` is
# absent when the definition has none; `param_types` is parallel to the
# declared parameters ("" for an unannotated one) and absent, not empty, for
# languages the extractor does not read (the positional_params rule).
KEY_RETURN_TYPE = "return_type"
KEY_PARAM_TYPES = "param_types"
# The type names a Go definition's result binds: the FIRST result's
# (`b, err := NewBox()` types `b`) and the single result's that a chained call
# dispatches on (`MakeBox().Size()`), which a Dart callable stores too, for an
# incremental run to read back (issue #3272). The Rust engine writes Go's; an
# incremental run reads Go's from its files again, not from the graph.
KEY_FIRST_RETURN_TYPE = "first_return_type"
KEY_CHAIN_RETURN_TYPE = "chain_return_type"
# A Go file's `package` clause, on its Module (#3272).
KEY_GO_PACKAGE = "go_package"
# A `main` the language's launcher starts, judged by the parser because the
# graph cannot say it otherwise (issue #2527). For Java, the method the JVM
# launch protocol would pick from its class body (JLS 12.1.4, JEP 512);
# `param_types` records `String args[]` and a scalar `String arg` alike. For
# Dart, a top-level `main` (a local one registers under its module too). Set
# only when true.
KEY_IS_PROGRAM_MAIN = "is_program_main"
# A Python class declared in the body of an `if TYPE_CHECKING:` block: it
# never exists at runtime, so dead code reads it as a declaration (like a
# `.pyi` stub), and no edge in the graph says so otherwise. Set only when true.
KEY_TYPE_CHECKING_ONLY = "type_checking_only"
# A C++ member's overload identity, `(int,double) const` (issue #2455): what
# tells `Sep.g` from `Sep.g@4`, and what an incremental run reads back so a
# re-parsed out-of-class definition lands on the overload it defines.
KEY_SIGNATURE = "signature"
# True on a C++ member whose declaration was read from its class body. An
# incremental run restores only these as declarations: a member known only
# from its definition is re-read with that definition, not paired with it.
KEY_DECLARED_IN_CLASS = "declared_in_class"
# A C# extension method's index entry (`static string Describe(this Box b)`):
# the receiver type a `b.Describe()` call binds against, the declaring
# namespace, and the receiver's written generic arity (`this Builder<T>` ->
# 1). Only a parse of the declaring file indexes it, so an incremental run
# reads it back from here for the callers it re-parses (issue #3275).
KEY_EXTENSION_RECEIVER = "extension_receiver"
KEY_EXTENSION_NAMESPACE = "extension_namespace"
KEY_EXTENSION_RECEIVER_ARITY = "extension_receiver_arity"
# What C# overload ranking reads of a declaration (issue #2619), stored for
# the same reason (PR 2814 review): a generic type's or method's own
# `type_parameters` (KEY_TYPE_PARAMETERS), a method's `where` clauses as
# "T:Person" entries, the generic bases a type passes type arguments to
# (`Base<Circle>`), and an `implicit operator`'s [source, target] types.
KEY_TYPE_CONSTRAINTS = "type_constraints"
KEY_GENERIC_BASES = "generic_bases"
# For inferring a method's type parameters (PR 2814 review): an interface's
# parameters' variances, "out", "in" or "" each, stored only when one varies,
# and `true` on a value type (a struct or a `record struct`).
KEY_TYPE_PARAMETER_VARIANCES = "type_parameter_variances"
KEY_VALUE_TYPE = "value_type"
# For judging a `where` clause (PR 2814 review): every base a C# type's base
# list writes, as written, so what it implements is known.
KEY_BASE_TYPES = "base_types"
# A C# type's indexers, each as `<return type>=><parameter types>` written
# (`Right=>int`), for what indexing a value of it gives (PR 2814 review).
KEY_INDEXER_TYPES = "indexer_types"
KEY_IMPLICIT_CONVERSION = "implicit_conversion"
# How each of a C# method's parameters is passed ("ref", "out", "in", "ref
# readonly", "" by value), stored only when one is not by value (PR 2814).
KEY_PARAMETER_MODES = "parameter_modes"
CSHARP_CONSTRAINT_SEPARATOR = ":"
# Declared POSITIONAL parameter names of a Python function, receiver included,
# for arity-TypeError diagnosis (issue #227). Positional-only because CPython's
# "takes N positional arguments" counts nothing after `*`/`*args`, and
# receiver-inclusive because it counts the bound `self`.
#
# The languages in `DECLARED_ARITY_LANGUAGES` store every parameter a call
# fills instead, each marked with the optionality its signature declares, so
# a signature change there gets a verdict per call site too (issue #2517):
# `name?` may be left out, `...name` takes any number of trailing arguments,
# and `self` (Rust) or `this name` (a C# extension method) is a receiver that
# one call form passes and the other does not.
#
# Absent on every other language rather than empty: absent means "kinds
# unknown", which `diagnose_arity` answers with "cannot corroborate", whereas
# an empty list would assert "declares zero positional parameters" and produce
# a false mismatch on correct code.
KEY_POSITIONAL_PARAMS = "positional_params"
POSITIONAL_OPTIONAL_SUFFIX = "?"
POSITIONAL_REST_PREFIX = "..."
POSITIONAL_RECEIVER_SELF = "self"
POSITIONAL_RECEIVER_THIS_PREFIX = "this "
# Call-site flag, present (true) only when a non-Python call passes a number
# of values its written arguments do not show: a spread (`...xs` in JS/TS,
# `...$xs` in PHP, `xs...` in Go), a Go call whose lone argument is a call,
# or a tagged template. `arg_count` keeps what is written, so it proves no
# fit or miss for such a site (issue #2517).
KEY_SPREAD_ARGS = "spread_args"
# Call-site name a Rust or C# call is written through, so a receiver can be
# counted where the call passes it: `S` in `S::m(s, 1)`, `Util` in C#'s
# `Util.Ext(s, 1)`, `s` in `s.Ext(1)`; "" through any other value (Rust's
# `s.m(1)`, `"x".Ext(1)`); absent for a bare call (issue #2517).
KEY_CALL_QUALIFIER = "call_qualifier"
# Target-module qn candidates of `#[cfg(test)] mod NAME;` declarations in a
# Rust file, stored on the DECLARING module's node (issue #1010). The
# ungated counterpart lets a production target's declaration of the SAME
# file module win over another target's gate (src/lib.rs gating what
# src/main.rs compiles for real).
KEY_RUST_CFG_TEST_MODS = "rust_cfg_test_mods"
# A type's field types (`mode\tMode`; a Rust guard field adds its inner type,
# `state\tMutex\tState`), read back on an incremental run so a re-parsed
# file's `args.mode.update()` still types the field (issue #3004).
KEY_FIELD_TYPES = "field_types"
FIELD_TYPE_SEPARATOR = "\t"
KEY_RUST_UNGATED_MODS = "rust_ungated_mods"
KEY_MODIFIERS = "modifiers"
# The namespace a C# type is declared in, kept apart from the qualified
# name because the qn leaves out a namespace the module's directory already
# spells (issue #1629).
KEY_NAMESPACE = "namespace"
# How many type parameters a C# type declares, stored only when it is
# generic. C# overloads a type name by arity (`PB`, `PB<T>`), so a reference
# binds by it, and an incremental run reads it back for the types of files it
# does not re-parse (issue #2579).
KEY_GENERIC_ARITY = "generic_arity"
# Depth of a document heading, 1-6 (issue #1426). Kept distinct from the
# nesting a Section's CONTAINS_SECTION edges describe: skipped levels mean a
# level-3 heading can be the direct child of a level-1 one.
KEY_HEADING_LEVEL = "heading_level"
KEY_DOCSTRING = "docstring"
KEY_IS_EXPORTED = "is_exported"
# Marks a method that overrides a method of an EXTERNAL stdlib base class
# (click's textwrap.TextWrapper subclass): invoked by the base's machinery,
# never by first-party code, so dead-code reachability roots it.
KEY_OVERRIDES_EXTERNAL = "overrides_external"

CYPHER_DEFAULT_LIMIT = 50

# The labels the embeddings query matches; a row of any other is malformed.
EMBEDDED_NODE_LABELS: frozenset[NodeLabel] = frozenset(
    {NodeLabel.FUNCTION, NodeLabel.METHOD}
)

_CYPHER_EMBEDDING_DIRECT = """
MATCH (m:Module)-[:DEFINES]->(n)
WHERE (n:Function OR n:Method)
  AND m.qualified_name STARTS WITH ($project_name + '.')
"""

_CYPHER_EMBEDDING_CONTAINER_METHOD = """
MATCH (m:Module)-[:DEFINES]->(c)-[:DEFINES_METHOD]->(n:Method)
WHERE m.qualified_name STARTS WITH ($project_name + '.')
"""

_CYPHER_EMBEDDING_COLUMNS = """RETURN id(n) AS node_id,
       n.qualified_name AS qualified_name, head(labels(n)) AS label,
       n.start_line AS start_line, n.end_line AS end_line,
       m.path AS path
"""

CYPHER_QUERY_EMBEDDINGS = (
    _CYPHER_EMBEDDING_DIRECT
    + _CYPHER_EMBEDDING_COLUMNS
    + "UNION\n"
    + _CYPHER_EMBEDDING_CONTAINER_METHOD
    + _CYPHER_EMBEDDING_COLUMNS
)

_CYPHER_EMBEDDING_NODE_ID = "RETURN id(n) AS node_id\n"

CYPHER_QUERY_PROJECT_NODE_IDS = (
    _CYPHER_EMBEDDING_DIRECT
    + _CYPHER_EMBEDDING_NODE_ID
    + "UNION\n"
    + _CYPHER_EMBEDDING_CONTAINER_METHOD
    + _CYPHER_EMBEDDING_NODE_ID
)

PAYLOAD_NODE_ID = "node_id"
PAYLOAD_QUALIFIED_NAME = "qualified_name"
# The project a Qdrant point belongs to. Points written before issue #2447
# have none and are keyed by Memgraph's internal node id instead.
PAYLOAD_PROJECT = "project"

# The tail of the module and project deletes: `owned` lists every node the
# delete removes. A resource-to-resource FLOWS_TO joins two shared Resource
# nodes, so detaching the owned nodes never reaches it; the flows whose
# `scope` names an owned node go first (issue #2746).
_CYPHER_DELETE_OWNED_FLOWS = (
    "WITH owned, [n IN owned | n.qualified_name] AS owners "
    f"OPTIONAL MATCH (:{NodeLabel.RESOURCE.value})-[rf:{RelationshipType.FLOWS_TO.value}]->"
    f"(:{NodeLabel.RESOURCE.value}) "
    "WHERE rf.scope IN owners "
    "WITH owned, collect(rf) AS flows "
    "FOREACH (r IN flows | DELETE r) "
)
CYPHER_DELETE_OWNED_WITH_RESOURCE_FLOWS = (
    _CYPHER_DELETE_OWNED_FLOWS + "FOREACH (n IN owned | DETACH DELETE n)"
)
# The same with the owned nodes unwound into rows: a batch of modules owns
# thousands, and the embedded store copies a FOREACH's whole list into every
# row it iterates, so deleting them took time the square of their number.
_CYPHER_DELETE_OWNED_ROWS = (
    _CYPHER_DELETE_OWNED_FLOWS + "WITH owned UNWIND owned AS n WITH n DETACH DELETE n"
)
# The ownership relations a Module's subtree hangs off, walked by the
# re-parse delete, by the inbound-edge capture that mirrors it (so the two
# cannot disagree on what goes, issue #2918) and by the lookup of files that
# attach members to it.
MODULE_SUBTREE_REL_PATTERN = (
    "DEFINES|DEFINES_METHOD|CONTAINS_SECTION|HAS_PARAMETER"
    "|HAS_FIELD|HAS_VARIANT|DEFINES_CONSTANT"
    "|IMPLEMENTS_PATTERN|HAS_SMELL|HAS_VULNERABILITY"
)
# Ownership relations from the `structure` capture group that link a Module
# to its definitions and document sections. When any of these is disabled,
# `CYPHER_DELETE_MODULE`'s walk from Module alone misses disconnected
# definitions, so path-scoped queries replace the walk (issue #3839).
SUBTREE_STRUCTURE_RELS: frozenset[RelationshipType] = frozenset(
    {
        RelationshipType.DEFINES,
        RelationshipType.DEFINES_METHOD,
        RelationshipType.CONTAINS_SECTION,
    }
)
# Every node label owned by a single source or document file and carrying
# `path` + `qualified_name` (excluding structural containers File/Folder/
# Package/Project and shared/durable External*/Resource/Gloss nodes).
FILE_OWNED_NODE_LABELS: frozenset[NodeLabel] = frozenset(
    {
        NodeLabel.MODULE,
        NodeLabel.MODULE_INTERFACE,
        NodeLabel.MODULE_IMPLEMENTATION,
        NodeLabel.CLASS,
        NodeLabel.FUNCTION,
        NodeLabel.METHOD,
        NodeLabel.INTERFACE,
        NodeLabel.ENUM,
        NodeLabel.TYPE,
        NodeLabel.UNION,
        NodeLabel.SECTION,
        NodeLabel.PARAMETER,
        NodeLabel.FIELD,
        NodeLabel.ENUM_VARIANT,
        NodeLabel.CONSTANT,
        NodeLabel.PATTERN,
        NodeLabel.CODE_SMELL,
        NodeLabel.SECURITY_ISSUE,
    }
)
_FILE_OWNED_LABEL_PREDICATE = (
    "("
    + " OR ".join(
        f"m:{label.value}"
        for label in sorted(FILE_OWNED_NODE_LABELS, key=lambda lbl: lbl.value)
    )
    + ")"
)

# Which matched Module `m` this project owns. `svc.` also prefixes
# `svc.v2`'s modules, so a registered project whose name extends this one is
# excluded: a module belongs to the LONGEST registered name it sits under
# (issue #1985).
_CYPHER_OWN_MODULE_PREDICATE = (
    "(m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix) "
    "AND NOT any(p IN $nested_projects WHERE m.qualified_name = p "
    "OR m.qualified_name STARTS WITH (p + '.')) "
    # The same exclusion read from the graph itself: `$nested_projects` comes
    # from a registry read that can fail, and an empty list would let `svc.`
    # take `svc.v2`'s module again. The delete must still run then (a full
    # rebuild over an unreadable graph deletes before it re-parses), so the
    # query rules those modules out on its own (CodeRabbit, PR #2125).
    # OPTIONAL MATCH rather than an EXISTS subquery, which Memgraph rejects.
    "OPTIONAL MATCH (nested:Project) "
    "WHERE nested.name STARTS WITH $project_prefix "
    "AND (m.qualified_name = nested.name "
    "OR m.qualified_name STARTS WITH (nested.name + '.')) "
    "WITH m, nested WHERE nested IS NULL "
)
_CYPHER_OWN_MODULE = "WHERE " + _CYPHER_OWN_MODULE_PREDICATE
# Whether the matched Module `m` is this project's, and the subtree its
# re-parse delete removes, bound to `c`: shared by the deletes and by the
# read of the resource flows they take, so none can disagree on what goes.
_CYPHER_MODULE_SUBTREE_WALK = (
    # Scoped to the project: two projects in the shared graph can hold the
    # same relative path, and a path-only match would take the sibling's
    # module subtree with it. A repository-root __init__.py's module qn IS
    # the bare project name (no trailing dot), so the prefix test alone
    # would miss it.
    _CYPHER_OWN_MODULE
    # CONTAINS_SECTION is in the walk because document headings hang off the
    # Module through it, not DEFINES; without it a re-indexed document keeps
    # every Section from its previous parse (issue #1426).
    # HAS_PARAMETER too: a Parameter is derived from source like everything
    # else the module DEFINES, so it goes with its owner on re-parse. Without
    # it a removed parameter or a deleted function left its nodes orphaned --
    # the shape of the Gloss leak (#1828), but the opposite remedy, because a
    # gloss is written into the graph and must survive a rebuild.
    # The finding edges for the same reason: a Pattern, CodeSmell or
    # SecurityIssue is derived from this module's source and keyed under its
    # qualified name, so no other module can hold it. Outside the walk, a
    # re-parse stripped its edge and left the node: an orphan per re-parse
    # after a sync that drops the `findings` capture group, or per finding
    # the edited source no longer matches (issue #2536).
    + f"OPTIONAL MATCH (m)-[:{MODULE_SUBTREE_REL_PATTERN}*0..]->(c) "
)
# This project's Module at `$path` and its subtree.
_CYPHER_MODULE_SUBTREE = "MATCH (m:Module {path: $path}) " + _CYPHER_MODULE_SUBTREE_WALK
CYPHER_DELETE_MODULE = (
    _CYPHER_MODULE_SUBTREE
    # The walk starts at length 0, so `owned` includes the module itself.
    + "WITH m, collect(DISTINCT c) AS owned "
    + CYPHER_DELETE_OWNED_WITH_RESOURCE_FLOWS
)
# CYPHER_DELETE_MODULE for every module at `$paths` in one statement. A sync
# deletes each re-parsed file's subtree before it parses any, and one
# statement each cost a transaction, and on the embedded store a compile and
# a commit, per file: 9 of the 47 s a sync of golang/tools took after one
# edit, deleting 1,170 subtrees. Taking the subtrees together takes what the
# deletes one after another take: a node one walk no longer reaches because
# an earlier delete took the node it hung off was in that earlier subtree.
CYPHER_DELETE_MODULES = (
    "UNWIND $paths AS path "
    "MATCH (m:Module {path: path}) "
    + _CYPHER_MODULE_SUBTREE_WALK
    + "WITH collect(DISTINCT c) AS owned "
    + _CYPHER_DELETE_OWNED_ROWS
)
# How many modules one CYPHER_DELETE_MODULES statement takes at most, so a
# server's transaction stays bounded on the largest re-parse.
DELETE_MODULES_BATCH = 256
_CYPHER_MODULE_RESOURCE_FLOWS_TAIL = (
    "WITH collect(DISTINCT c.qualified_name) AS owners "
    + f"MATCH (a:{NodeLabel.RESOURCE.value})-[rf:{RelationshipType.FLOWS_TO.value}]->"
    + f"(b:{NodeLabel.RESOURCE.value}) "
    + "WHERE rf.scope IN owners "
    + "RETURN rf.scope AS scope, a.qualified_name AS src, a.name AS src_name, "
    + "a.kind AS src_kind, b.qualified_name AS dst, b.name AS dst_name, "
    + "b.kind AS dst_kind, rf.through AS through, rf.via AS via"
)
# The resource flows CYPHER_DELETE_MODULE is about to take, read first: a
# flow composed through a callee in a file the run does not re-parse cannot
# be rebuilt from the caller alone, so the flow walk puts it back while the
# caller still makes that call (review of PR #2759).
CYPHER_MODULE_RESOURCE_FLOWS = (
    _CYPHER_MODULE_SUBTREE + _CYPHER_MODULE_RESOURCE_FLOWS_TAIL
)
# Path-based counterpart to `_CYPHER_MODULE_SUBTREE` for syncs when `structure`
# capture edges (`DEFINES`/`DEFINES_METHOD`/`CONTAINS_SECTION`) are absent from
# the current or previously indexed graph (issue #3839).
_CYPHER_FILE_DEFINITIONS_SUBTREE = (
    f"MATCH (m) WHERE m.path = $path AND {_FILE_OWNED_LABEL_PREDICATE} "
    + "AND "
    + _CYPHER_OWN_MODULE_PREDICATE
    + f"OPTIONAL MATCH (m)-[:{MODULE_SUBTREE_REL_PATTERN}*0..]->(c) "
)
CYPHER_DELETE_FILE_DEFINITIONS = (
    _CYPHER_FILE_DEFINITIONS_SUBTREE
    + "WITH collect(DISTINCT c) AS owned "
    + CYPHER_DELETE_OWNED_WITH_RESOURCE_FLOWS
)
CYPHER_MODULE_RESOURCE_FLOWS_BY_PATH = (
    _CYPHER_FILE_DEFINITIONS_SUBTREE + _CYPHER_MODULE_RESOURCE_FLOWS_TAIL
)
CYPHER_PROJECT_CAPTURED_RELATIONSHIPS = (
    "MATCH (p:Project {name: $project_name}) "
    "RETURN p.captured_relationships AS captured_relationships"
)
# The functions a composed flow came through, a list column of the read.
PRIOR_FLOW_THROUGH = "through"
# Its text columns, in PriorResourceFlow's field order.
PRIOR_FLOW_COLUMNS = (
    "scope",
    "src",
    "src_name",
    "src_kind",
    "dst",
    "dst_name",
    "dst_kind",
)
# Keyed on absolute_path: the relative path is shared across same-layout
# projects, and a path-only delete would take the sibling's node (issue #897).
CYPHER_DELETE_FILE = "MATCH (f:File {absolute_path: $path}) DETACH DELETE f"
CYPHER_DELETE_FOLDER = "MATCH (f:Folder {absolute_path: $path}) DETACH DELETE f"
CYPHER_DELETE_PACKAGE = "MATCH (p:Package {absolute_path: $path}) DETACH DELETE p"
# The orphan prune removes a Package by its own name, the key its upsert
# MERGEs on: one derived through an in-repo directory link carried its
# target's absolute path, so removing it by that path took the target's
# Package with it (issue #2451). Scoped to the node as the prune read it:
# this project's name, and the absolute path the prune judged. A project name
# two checkouts share puts both on one node holding the path of whichever
# wrote it last, so the prune of one never matches the other's.
CYPHER_DELETE_PACKAGE_BY_QN = (
    "MATCH (p:Package {qualified_name: $qualified_name}) "
    "WHERE (p.qualified_name = $project_name "
    "OR p.qualified_name STARTS WITH $project_prefix) "
    "AND p.absolute_path = $absolute_path "
    "DETACH DELETE p"
)
# Which container kind the GRAPH records for a directory, independent of what
# is on disk now. `_package_ness_changed` cannot ask the structure map for
# this: on a fresh updater (the MCP tool builds one per project) the map has
# already been re-derived FROM DISK by `_hydrate_for_reingest`, so both sides
# of the comparison are the post-change state and no flip is ever detected
# (greptile-local, PR #1835).
CYPHER_CONTAINER_KIND = (
    "MATCH (n) WHERE (n:Package OR n:Folder) AND n.absolute_path = $path "
    "RETURN labels(n) AS labels"
)
# Removes external import-target Module nodes that no module imports anymore
# (e.g. an imported name that was renamed/removed on an incremental rebuild).
# OPTIONAL MATCH + count instead of `WHERE NOT (m)<--()`: Memgraph 3.x
# rejects pattern expressions inside WHERE, and this form is accepted by
# both 2.x and 3.x (issue #1257).
CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES = (
    "MATCH (m:ExternalModule) "
    "OPTIONAL MATCH (x)-->(m) "
    "WITH m, count(x) AS inbound "
    "WHERE inbound = 0 "
    "DETACH DELETE m"
)
# A manifest re-parse only MERGEs the dependencies it still names, and an edge
# does not record which manifest declared it, so the project's edges are
# dropped and rebuilt from every manifest whenever one changes (issue #2396).
CYPHER_DELETE_PROJECT_DEPENDENCIES = (
    "MATCH (:Project {name: $project_name})-[r:DEPENDS_ON_EXTERNAL]->(:ExternalPackage) "
    "DELETE r"
)
# ExternalPackage nodes are shared by name across projects, so only a package
# no project depends on any more goes.
CYPHER_DELETE_ORPHAN_EXTERNAL_PACKAGES = (
    "MATCH (e:ExternalPackage) "
    "OPTIONAL MATCH (x)-->(e) "
    "WITH e, count(x) AS inbound "
    "WHERE inbound = 0 "
    "DETACH DELETE e"
)
CYPHER_PROJECT_MODULE_PATHS = (
    # The bare-name alternative covers the repository-root __init__.py,
    # whose module qn is the project name itself.
    "MATCH (m:Module) WHERE m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix "
    "RETURN m.path AS path, m.qualified_name AS qualified_name"
)
CYPHER_COUNT_PROJECT_MODULES = (
    "MATCH (m:Module) WHERE m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix "
    "RETURN count(m) AS count"
)

# Queries for orphan pruning: return all paths stored in the graph
CYPHER_ALL_FILE_PATHS = (
    "MATCH (f:File) RETURN f.path AS path, f.absolute_path AS absolute_path"
)
# Containers of the legacy-identity sweep's File keys, for attribution: File
# nodes MERGE globally on absolute_path, so a key can be shared with another
# project and must not be deleted from under it (issue #1156). One query for
# every candidate: asked per key, a sync paid a round trip per File of every
# other project in the shared graph (issue #2405).
CYPHER_FILE_CONTAINERS = (
    "UNWIND $paths AS file_key "
    "MATCH (p)-[:CONTAINS_FILE]->(f:File {absolute_path: file_key}) "
    "RETURN file_key, labels(p) AS labels, p.name AS name, "
    "p.absolute_path AS absolute_path"
)
KEY_FILE_KEY = "file_key"
KEY_REPO_ROOT = "repo_root"
KEY_REPO_PREFIX = "repo_prefix"
# The orphan prune's reads, scoped to this repository or project. Unscoped,
# every sync with changes read every File, Folder, Module and Package of
# every project in the shared graph, so its cost grew with the graph, not
# the repository (issue #2405). A key outside the repository was skipped by
# the prune anyway; the legacy-identity sweep finds its own candidates below.
CYPHER_REPO_FILE_PATHS = (
    "MATCH (f:File) WHERE f.absolute_path = $repo_root "
    "OR f.absolute_path STARTS WITH $repo_prefix "
    "RETURN f.path AS path, f.absolute_path AS absolute_path"
)
CYPHER_REPO_FOLDER_PATHS = (
    "MATCH (f:Folder) WHERE f.absolute_path = $repo_root "
    "OR f.absolute_path STARTS WITH $repo_prefix "
    "RETURN f.path AS path, f.absolute_path AS absolute_path"
)
CYPHER_PROJECT_PACKAGE_PATHS = (
    "MATCH (p:Package) WHERE p.qualified_name = $project_name "
    "OR p.qualified_name STARTS WITH $project_prefix "
    "RETURN p.path AS path, p.absolute_path AS absolute_path, "
    "p.qualified_name AS qualified_name"
)
# Modules the prune can act on: this project's, with a path to test.
CYPHER_PROJECT_PRUNABLE_MODULES = (
    "MATCH (m:Module) WHERE m.path IS NOT NULL "
    "AND (m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix) "
    "RETURN m.path AS path, m.qualified_name AS qualified_name"
)
# The legacy-identity sweep's only possible candidates: out-of-repo File keys
# this project's own containers (its Project node, or a Folder or Package in
# the repository) hold. Every other project's Files used to be candidates,
# each one vetoed after its own containers query (issue #2405).
CYPHER_PROJECT_OUTSIDE_FILE_KEYS = (
    "MATCH (c)-[:CONTAINS_FILE]->(f:File) "
    "WHERE ((c:Project AND c.name = $project_name) "
    "OR c.absolute_path = $repo_root OR c.absolute_path STARTS WITH $repo_prefix) "
    "AND NOT (f.absolute_path = $repo_root "
    "OR f.absolute_path STARTS WITH $repo_prefix) "
    "RETURN DISTINCT f.path AS path, f.absolute_path AS absolute_path"
)
# The module names a project records, by file path, for the incremental
# requeue's owner lookup (issue #1935). Scoped in the query: the shared graph
# holds every project, and filtering in Python read them all (bot review).
CYPHER_ALL_MODULE_PATHS_INTERNAL = (
    "MATCH (m:Module) RETURN m.path AS path, m.qualified_name AS qualified_name"
)
CYPHER_ALL_FOLDER_PATHS = (
    "MATCH (f:Folder) RETURN f.path AS path, f.absolute_path AS absolute_path"
)
# Package nodes are pruned against the CURRENT structure, not the disk: a
# directory whose indicator file (__init__.py, Cargo.toml, ...) went away
# still exists, as a Folder (issue #1570).
CYPHER_ALL_PACKAGE_PATHS = (
    "MATCH (p:Package) RETURN p.path AS path, p.absolute_path AS absolute_path, "
    "p.qualified_name AS qualified_name"
)

# Rehydrate the in-memory function registry on an incremental run: returns
# every definition node's qualified name and label so call/instantiation
# resolution can see symbols defined in files that were not re-parsed. The
# $project_prefix filter scopes it to the project being indexed; without it,
# another project's same-named symbols pollute the resolver trie and the
# bare-name fallback binds calls across the project boundary (issue #711).
# Parameter nodes with an annotation, for rehydrating OF_TYPE on an
# incremental run: the owner's file is unchanged and never re-emits them, so
# the pending list is rebuilt from the graph the way RETURNS/ACCEPTS are.
CYPHER_PROJECT_PARAMETER_TYPES = (
    "MATCH (p:Parameter) WHERE p.qualified_name STARTS WITH $project_prefix "
    "AND p.type_name IS NOT NULL "
    "RETURN p.qualified_name AS qualified_name, p.type_name AS type_name, "
    "p.path AS path"
)
# The Field counterpart, read by the incremental requeue for the same reason.
CYPHER_PROJECT_FIELD_TYPES = (
    "MATCH (f:Field) WHERE f.qualified_name STARTS WITH $project_prefix "
    "AND f.type_name IS NOT NULL "
    "RETURN f.qualified_name AS qualified_name, f.type_name AS type_name, "
    "f.path AS path"
)
# The Constant counterpart (issue #1806): an annotated
# constant carries OF_TYPE the same way, so the incremental requeue needs
# the same read-back for files a run does not re-parse.
CYPHER_PROJECT_CONSTANT_TYPES = (
    "MATCH (c:Constant) WHERE c.qualified_name STARTS WITH $project_prefix "
    "AND c.type_name IS NOT NULL "
    "RETURN c.qualified_name AS qualified_name, c.type_name AS type_name, "
    "c.path AS path"
)
# The type edges each definition already has, for an incremental run's
# requeued annotations: a name one of them reaches stays as resolved (#3007).
# By relationship, so a parameter's target never settles the return type.
CYPHER_PROJECT_TYPE_EDGE_TARGETS = (
    "MATCH (f)-[r:RETURNS|ACCEPTS]->(t) WHERE (f:Function OR f:Method) "
    "AND f.qualified_name STARTS WITH $project_prefix "
    "RETURN f.qualified_name AS qualified_name, type(r) AS rel_type, "
    "t.qualified_name AS target_qn"
)

# Every label a definition the function registry holds is written under.
_REGISTERED_DEFINITION = (
    "(n:Function OR n:Method OR n:Class OR n:Interface OR n:Enum OR n:Type OR n:Union) "
)

CYPHER_ALL_DEFINITION_QNS = (
    f"MATCH (n) WHERE {_REGISTERED_DEFINITION}"
    "AND n.qualified_name STARTS WITH $project_prefix "
    "RETURN n.qualified_name AS qualified_name, head(labels(n)) AS label, "
    "n.name AS name, "
    "n.is_property AS is_property, n.is_macro AS is_macro, "
    "n.is_body_scoped_name AS is_body_scoped_name, n.path AS path, "
    "n.start_line AS start_line, n.start_col AS start_col, "
    "n.end_line AS end_line, "
    "n.member_aliases AS member_aliases, "
    "n.non_method_members AS non_method_members, "
    "n.callable_fields AS callable_fields, "
    "n.modifiers AS modifiers, n.decorators AS decorators, "
    "n.return_type AS return_type, n.param_types AS param_types, "
    "n.chain_return_type AS chain_return_type, "
    "n.namespace AS namespace, n.is_object_member AS is_object_member, "
    "n.signature AS signature, n.declared_in_class AS declared_in_class, "
    "n.generic_arity AS generic_arity, "
    "n.is_exported AS is_exported, n.rust_visibility AS rust_visibility, "
    "n.extension_receiver AS extension_receiver, "
    "n.extension_namespace AS extension_namespace, "
    "n.extension_receiver_arity AS extension_receiver_arity, "
    "n.positional_params AS positional_params, "
    "n.type_parameters AS type_parameters, "
    "n.type_constraints AS type_constraints, "
    "n.implicit_conversion AS implicit_conversion, "
    "n.parameter_modes AS parameter_modes, "
    "n.generic_bases AS generic_bases, "
    "n.type_parameter_variances AS type_parameter_variances, "
    "n.value_type AS value_type, n.base_types AS base_types, "
    "n.indexer_types AS indexer_types, n.field_types AS field_types"
)

# Module-level qns (plus C++20 module interfaces) for incremental runs:
# deferred import verification must count modules in UNCHANGED files as
# targets, or editing one file would drop cross-file IMPORTS edges.
CYPHER_ALL_MODULE_QNS = (
    "MATCH (n) WHERE (n:Module OR n:ModuleInterface) "
    "AND n.qualified_name STARTS WITH $project_prefix "
    "RETURN n.qualified_name AS qualified_name, head(labels(n)) AS label, "
    "n.php_namespace AS php_namespace, "
    "n.path AS path"
)

# Inbound reference edges (from unchanged files) into symbols defined in one
# of $paths. Captured BEFORE a changed file's subtree is deleted so the exact
# edges can be restored verbatim afterwards (issue #532, inbound half).
# Re-resolving the callers instead would diverge from a clean index, because
# cgr's call resolution is context-sensitive (protocol vs concrete receiver,
# import granularity); the original edges already match a clean re-index.
#
# The STRUCTURE of this query and of CYPHER_AFFECTED_CALLER_PATHS below is not
# covered by the unit suite, only their relation lists are. The eval emulator
# (evals/cgr_graph.py) matches these constants whole, in a `case` that compares
# the query by VALUE, and never parses the Cypher: it reimplements the
# semantics in Python over its own frozensets. So an edit to the text here is
# followed automatically by the `case` while the emulator's behaviour stays
# hardcoded, and a structural edit keeps every unit test green while breaking
# production. Measured 2026-08-30: flipping the arrow here to
# `(caller)<-[r:...]-(target)` left all of test_incremental_implements_edge.py
# passing (7 passed), and deleting the `caller.path` guard from
# CYPHER_AFFECTED_CALLER_PATHS left 16 passed across `pytest
# test_incremental_implements_edge.py test_graph_updater_incremental_rename.py
# test_cacheless_lookup_failure.py`. Both queries do reach a real backend,
# via `ingestor.fetch_all` in graph_updater.py (the affected-caller read and
# `_capture_inbound_edges`), so such an edit ships a broken incremental
# restore. Verify a change to the MATCH shape or the WHERE clauses against a
# real graph (the Docker-backed integration tier), not against a green unit
# run. Two edits the unit suite DOES catch: adding or removing a relation
# type, and renaming this query's `props` key (test_edge_site_properties.py).
# CYPHER_AFFECTED_CALLER_PATHS' `caller_path` projection IS pinned, expression
# and alias both, by test_incremental_implements_edge.py; its other RETURN
# aliases are not.
_CYPHER_INBOUND_EDGES_TAIL = (
    "WITH DISTINCT target "
    "MATCH (caller)-[r:CALLS|REFERENCES|INSTANTIATES|IMPORTS|INHERITS|IMPLEMENTS|OVERRIDES"
    "|RETURNS|ACCEPTS|ANNOTATES|MENTIONS|LINKS_TO]->(target) "
    "WHERE caller.qualified_name IS NOT NULL "
    "AND (caller.path IS NULL OR NOT caller.path IN $paths) "
    "RETURN head(labels(caller)) AS caller_label, "
    "caller.qualified_name AS caller_qn, type(r) AS rel, "
    "head(labels(target)) AS target_label, target.qualified_name AS target_qn, "
    "caller.path AS caller_path, properties(r) AS props"
)
CYPHER_INBOUND_EDGES = (
    # RETURNS and ACCEPTS join the restore (issue #1527): a function whose
    # annotation names a type resolves it by unique suffix without importing
    # its module, so its file is not a dependent and the edge would otherwise
    # die with the recreated type node.
    # ANNOTATES and MENTIONS join it too (issue #1808): a gloss lives only in
    # the graph, so the edge that attaches it to a re-parsed symbol has no
    # source to be re-derived from and would otherwise die with the subtree,
    # leaving the note orphaned for the next sweep to delete.
    # LINKS_TO joins it too (issue #2458): a document re-parsed only because
    # it links into an edited one recreates its own Sections, and the links
    # other documents hold into those Sections come back from here.
    # The targets are what CYPHER_DELETE_MODULE is about to delete: this
    # project's modules at those paths, found through the Module(path)
    # index, and the same subtree walk. Matching `target.path IN $paths`
    # over every edge scanned the whole shared database, once per sync, and
    # returned other projects' edges into their own same-path files (issue
    # #2918). A target outside the subtree is not deleted, so its edges
    # never needed restoring (a link into a File among them: the File
    # outlives the re-parse, and so does the edge), and a nested project's
    # module is not deleted either, so the capture applies the delete's
    # ownership filter too.
    "UNWIND $paths AS path "
    "MATCH (m:Module {path: path}) "
    + _CYPHER_OWN_MODULE
    + f"MATCH (m)-[:{MODULE_SUBTREE_REL_PATTERN}*0..]->(target) "
    + _CYPHER_INBOUND_EDGES_TAIL
)
CYPHER_INBOUND_EDGES_BY_PATH = (
    "UNWIND $paths AS path "
    f"MATCH (m) WHERE m.path = path AND {_FILE_OWNED_LABEL_PREDICATE} "
    + "AND "
    + _CYPHER_OWN_MODULE_PREDICATE
    + f"MATCH (m)-[:{MODULE_SUBTREE_REL_PATTERN}*0..]->(target) "
    + _CYPHER_INBOUND_EDGES_TAIL
)
# Files whose code DEPENDS on a re-indexed file (issue #1229 phase 4): a
# change there can rebind their calls (a new override shadowing an inherited
# method), so restoring their old edges verbatim would freeze a stale
# binding. They are re-parsed instead, one level deep: their own definitions
# are unchanged, so their callers' bindings cannot move. IMPLEMENTS counts
# like INHERITS: an implementor in the same package holds no import edge into
# its interface's file, and without this it was neither re-parsed nor
# restored when that file was re-indexed (issue #1565).
# Files that attach members to these modules' subtrees: a Go method keyed
# under its receiver type's module whatever file declares it, a C++
# out-of-line definition hung on its header's class. The re-parse delete
# walks the subtree and takes them, and only their own file recreates them,
# so they must re-parse in the same run (issue #3271).
CYPHER_FOREIGN_MEMBER_PATHS = (
    "MATCH (m:Module) WHERE m.path IN $paths "
    "AND (m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix) "
    f"MATCH (m)-[:{MODULE_SUBTREE_REL_PATTERN}*1..]->(c) "
    "WHERE c.path IS NOT NULL AND NOT c.path IN $paths "
    "RETURN DISTINCT c.path AS path"
)
CYPHER_FOREIGN_MEMBER_PATHS_BY_PATH = (
    f"MATCH (m) WHERE m.path IN $paths AND {_FILE_OWNED_LABEL_PREDICATE} "
    "AND (m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix) "
    f"MATCH (m)-[:{MODULE_SUBTREE_REL_PATTERN}*1..]->(c) "
    "WHERE c.path IS NOT NULL AND NOT c.path IN $paths "
    "RETURN DISTINCT c.path AS path"
)
# The other way round: the files whose module subtrees hold nodes declared at
# $paths, such as the type a Go method in methods.go hangs off in types.go.
# The re-parse delete of methods.go cannot reach those nodes, so its stale
# methods and their edges go only with their owner's re-parse (issue #3781).
# Each row names the file at $paths too, as the Go engine's rule takes a pair
# per member file (go_engine.py).
CYPHER_MEMBER_OWNER_PATHS = (
    "MATCH (c) WHERE c.path IN $paths "
    f"MATCH (m:Module)-[:{MODULE_SUBTREE_REL_PATTERN}*1..]->(c) "
    "WHERE m.path IS NOT NULL AND NOT m.path IN $paths "
    "AND (m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix) "
    "RETURN DISTINCT c.path AS member_path, m.path AS path"
)
# The files of $paths with a method defined outside its class: what holds it is
# a class of another file, one whose lines it is not among, or its own module
# when no class was found for it (issue #3648). A method on the last line of
# its class counts too, as one written after the class on that line would.
CYPHER_OUT_OF_LINE_METHOD_PATHS = (
    "MATCH (holder)-[:DEFINES|DEFINES_METHOD]->(m:Method) "
    "WHERE m.path IN $paths AND m.qualified_name STARTS WITH $project_prefix "
    "AND (holder:Module OR holder.path <> m.path "
    "OR m.start_line < holder.start_line OR m.start_line >= holder.end_line) "
    "RETURN DISTINCT m.path AS path"
)
# Every definition's qualified name and file: the names a sync's re-parsed
# files must meet as a fresh index meets them, and the files whose names
# move with them (issue #3946, name_partners.py).
CYPHER_PROJECT_DEFINITION_QNS = (
    f"MATCH (n) WHERE {_REGISTERED_DEFINITION}"
    "AND n.qualified_name STARTS WITH $project_prefix "
    "RETURN n.qualified_name AS qualified_name, n.path AS path"
)
CYPHER_MEMBER_OWNER_PATHS_BY_PATH = (
    "MATCH (c) WHERE c.path IN $paths "
    f"MATCH (m)-[:{MODULE_SUBTREE_REL_PATTERN}*1..]->(c) "
    f"WHERE {_FILE_OWNED_LABEL_PREDICATE} "
    "AND m.path IS NOT NULL AND NOT m.path IN $paths "
    "AND (m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix) "
    "RETURN DISTINCT c.path AS member_path, m.path AS path"
)
CYPHER_AFFECTED_CALLER_PATHS = (
    "MATCH (caller)-[:CALLS|REFERENCES|INSTANTIATES|IMPORTS|INHERITS|IMPLEMENTS]->(target) "
    "WHERE target.path IN $paths AND caller.path IS NOT NULL "
    "AND NOT caller.path IN $paths "
    "AND caller.qualified_name STARTS WITH $project_prefix "
    "AND target.qualified_name STARTS WITH $project_prefix "
    "RETURN DISTINCT caller.path AS caller_path"
)
# Module-level IMPORTS edges into $paths with alias, imported name and scope,
# for walking chained Python re-exports (`net/deep/__init__.py` ->
# `net/__init__.py` -> `use.py`) during incremental sync and scoped re-ingest.
# The walk over C++ headers that include one another reads its importers here
# too.
CYPHER_PYTHON_MODULE_IMPORTERS = (
    "MATCH (importer:Module)-[r:IMPORTS]->(target:Module) "
    "WHERE target.path IN $paths AND importer.path IS NOT NULL "
    "AND (importer.qualified_name = $project_name "
    "OR importer.qualified_name STARTS WITH $project_prefix) "
    "AND (target.qualified_name = $project_name "
    "OR target.qualified_name STARTS WITH $project_prefix) "
    "RETURN DISTINCT importer.path AS caller_path, "
    "target.path AS target_path, "
    "r.alias AS alias, "
    "r.imported_name AS imported_name, "
    "r.import_scope AS import_scope"
)
# Modules carrying shadowed or aliased Python runtime re-export dependencies
# that have no matching runtime IMPORTS edge (e.g. a later local/class/typing
# import overwrote the alias in import_mapping).
CYPHER_PYTHON_SHADOWED_REEXPORTERS = (
    "MATCH (importer:Module) "
    "WHERE importer.path IS NOT NULL "
    "AND (importer.qualified_name = $project_name "
    "OR importer.qualified_name STARTS WITH $project_prefix) "
    "AND importer.python_runtime_reexports IS NOT NULL "
    "AND size(importer.python_runtime_reexports) > 0 "
    "RETURN importer.path AS caller_path, "
    "importer.python_runtime_reexports AS reexports"
)
CYPHER_KEY_REEXPORTS = "reexports"
CYPHER_MODULE_PATHS_BY_QN = (
    "MATCH (m:Module) "
    "WHERE m.qualified_name IN $qns AND m.path IS NOT NULL "
    "RETURN m.qualified_name AS qualified_name, m.path AS path"
)
CYPHER_PARAM_QNS = "qns"
# The same edges between two of the project's nodes with a path, for the
# callable-flow closure (issue #3781), which reads them whole once a plan
# (flow_reads.py): each node with a path by its id, with its path and name,
# and each edge by the ids of its ends, which the closure joins. A holder's
# flow edges are written from the bindings of the calls INTO its flow
# functions, so only the callers holding an edge into one of those need
# re-walking, not every caller of anything in the file. The other way
# round, what an edited or deleted file reaches: it may have handed one of
# those a callback whose flow edge starts there.
CYPHER_FLOW_NODES = (
    "MATCH (n) WHERE n.path IS NOT NULL "
    "AND n.qualified_name STARTS WITH $project_prefix "
    "RETURN id(n) AS node_id, n.path AS path, n.name AS name"
)
CYPHER_FLOW_FILE_PAIRS = (
    "MATCH (a)-[:FLOWS_TO]->(b) "
    "WHERE a.path IS NOT NULL AND b.path IS NOT NULL AND a.path <> b.path "
    "AND a.qualified_name STARTS WITH $project_prefix "
    "AND b.qualified_name STARTS WITH $project_prefix "
    "AND ALL(longer_project IN $longer_project_prefixes "
    "WHERE a.qualified_name <> longer_project "
    "AND NOT a.qualified_name STARTS WITH (longer_project + '.')) "
    "AND ALL(longer_project IN $longer_project_prefixes "
    "WHERE b.qualified_name <> longer_project "
    "AND NOT b.qualified_name STARTS WITH (longer_project + '.')) "
    "RETURN DISTINCT a.path AS path, b.path AS target_path"
)
CYPHER_FLOW_REFERENCES = (
    "MATCH (caller)-[:CALLS|REFERENCES|INSTANTIATES|IMPORTS|INHERITS|IMPLEMENTS]->(target) "
    "WHERE caller.qualified_name STARTS WITH $project_prefix "
    "RETURN DISTINCT id(caller) AS from_id, id(target) AS to_id"
)
# The file and name of every function, method or class: a call names its receiver
# or factory by text, which the closure reads before any file is parsed, so
# the file is found by the name (issue #3781).
CYPHER_FLOW_DEFINITIONS = (
    "MATCH (d) WHERE (d:Function OR d:Method OR d:Class) "
    "AND d.path IS NOT NULL "
    "AND d.qualified_name STARTS WITH $project_prefix "
    "RETURN DISTINCT d.path AS path, d.name AS name"
)
# The name of every function, method or class: whether an edited call site
# hands a callable (including a class whose invocation emits INSTANTIATES)
# to a receiver (PR #3812 review).
CYPHER_FLOW_CALLABLES = (
    "MATCH (d) WHERE (d:Function OR d:Method OR d:Class) "
    "AND d.path IS NOT NULL "
    "AND d.qualified_name STARTS WITH $project_prefix "
    "RETURN DISTINCT d.name AS name"
)
# Documents whose links point into $paths (issue #2458). A link that names a
# heading ends at that heading's Section, which a re-parse of the linked
# document deletes and recreates, taking the edge with it; a link whose file
# is deleted loses its File the same way. Either way the linking document is
# re-parsed, so its edges and its `broken_links` end where a clean index puts
# them. The target's label and path come back so the caller can skip a File
# whose file still exists: that node outlives a re-parse, and so does the
# edge. Kept apart from CYPHER_AFFECTED_CALLER_PATHS, which requires a
# qualified name on the target, and a File has none.
CYPHER_LINKING_DOCUMENT_PATHS = (
    "MATCH (source)-[:LINKS_TO]->(target) "
    "WHERE target.path IN $paths AND source.path IS NOT NULL "
    "AND NOT source.path IN $paths "
    "AND source.qualified_name STARTS WITH $project_prefix "
    "RETURN DISTINCT source.path AS caller_path, "
    "head(labels(target)) AS target_label, target.path AS target_path"
)
# The stored interface fingerprint of each Module a sync is about to re-parse
# (issue #2531), read while the old subtree is still there. When the new
# source reproduces it, nothing the module's callers resolve against moved,
# and their edges are kept rather than re-derived by re-parsing them. The
# root module's qn IS the bare project name, as CYPHER_DELETE_MODULE notes.
CYPHER_INTERFACE_FINGERPRINTS = (
    "MATCH (m:Module) WHERE m.path IN $paths "
    "AND (m.qualified_name = $project_name "
    "OR m.qualified_name STARTS WITH $project_prefix) "
    "RETURN m.path AS path, m.qualified_name AS qualified_name, "
    "m.interface_fingerprint AS interface_fingerprint"
)
# Every relationship between a file whose interface held and a file that
# depends on it, in either direction (issue #2531). The dependent keeps its
# edges only when each one is an edge the inbound capture brings back by
# qualified name; anything else -- an edge kind the capture leaves behind,
# or any edge from the re-parsed file INTO the dependent, which the
# dependent's own parse may have written (a callable it passes in) -- would
# be lost with the subtree, so that dependent is re-parsed as before.
CYPHER_INTERFACE_BOUNDARY_EDGES = (
    "MATCH (inner)-[r]-(outer) "
    "WHERE inner.path IN $paths AND outer.path IN $callers "
    "RETURN outer.path AS caller_path, head(labels(outer)) AS caller_label, "
    "type(r) AS rel, startNode(r) = outer AS inbound, "
    "inner.path AS target_path, head(labels(inner)) AS target_label, "
    "inner.qualified_name AS target_qn"
)
CYPHER_PARAM_CALLERS = "callers"
# A callback edge starts at the invoking symbol, but the file passing
# the callback writes it. A stable module can keep its other callers.
CYPHER_INTERFACE_FLOW_SOURCE_PATHS = (
    "MATCH (fn)-[flow:CALLS]->() "
    "WHERE fn.path IN $paths AND flow.via_param IS NOT NULL "
    "RETURN DISTINCT fn.path AS path, fn.qualified_name AS qualified_name"
)
KEY_INBOUND = "inbound"
# Documents holding a link to a file that did not exist when they were parsed
# (issue #2458), with those links as written. Read when a sync creates files,
# so a document waiting on one is re-parsed and gains the edge a clean index
# gives it. The paths are relative to the document, so the match is resolved
# in Python, as CYPHER_UNRESOLVED_SPECIFIER_IMPORTERS' is.
CYPHER_BROKEN_LINK_DOCUMENTS = (
    "MATCH (m:Module) "
    "WHERE m.path IS NOT NULL "
    "AND m.qualified_name STARTS WITH $project_prefix "
    "AND m.broken_links IS NOT NULL "
    "AND size(m.broken_links) > 0 "
    "RETURN m.path AS caller_path, m.broken_links AS broken_links"
)
# Rehydrate class_inheritance on an incremental run: every INHERITS edge
# (child -> base) with resolved qns, so protocol dispatch and inherited-method
# resolution still see the hierarchy of classes defined in files that were not
# re-parsed. Without it, editing a caller drops the protocol/inheritance
# redirect (issue #532 residual): a call resolves to the Protocol stub instead
# of the concrete implementer because _protocol_classes() is empty. Ordered by
# base_index so multiple-inheritance base order matches the original source,
# which method resolution and override attribution depend on.
# A file CREATED by a scoped re-ingest has no inbound edges yet, so
# CYPHER_AFFECTED_CALLER_PATHS cannot find the importer that referenced it
# before it existed -- `main.py` importing `./util` written before `util.ts`.
# That importer's IMPORTS edge points at an UNRESOLVED target (one outside the
# project prefix) whose name is the new module, so it is findable from the
# target side instead (issue #1682). Self-selecting: once the module exists and
# the importer has been re-parsed the edge resolves into the project prefix and
# stops matching, so this returns nothing for files that are not new.
CYPHER_UNRESOLVED_IMPORTER_PATHS = (
    "MATCH (importer)-[:IMPORTS]->(target) "
    "WHERE importer.path IS NOT NULL "
    "AND importer.qualified_name STARTS WITH $project_prefix "
    "AND NOT target.qualified_name STARTS WITH $project_prefix "
    "AND ANY(name IN $module_names WHERE target.qualified_name = name "
    "OR target.qualified_name STARTS WITH (name + '.')) "
    "RETURN DISTINCT importer.path AS caller_path"
)
# Every IMPORTS edge written for a `package:` URI, with where it went (issue
# #3278 review). A Dart pubspec's `name:` decides whether `package:<name>/...`
# is a module of the project or an external package, so adding, deleting or
# renaming one moves those imports while the importers stay unchanged on
# disk, and no edge leads from them to the pubspec for the dependents lookup
# to follow. The caller resolves each URI again and keeps the moved ones.
CYPHER_PACKAGE_URI_IMPORTS = (
    "MATCH (importer)-[r:IMPORTS]->(target) "
    "WHERE importer.path IS NOT NULL "
    "AND importer.qualified_name STARTS WITH $project_prefix "
    "AND r.imported_name STARTS WITH $uri_prefix "
    "RETURN DISTINCT importer.path AS caller_path, "
    "importer.qualified_name AS from_qn, r.imported_name AS imported_name, "
    "target.qualified_name AS to_qn"
)
CYPHER_PARAM_URI_PREFIX = "uri_prefix"
# Every Lean module, which a lakefile added or removed can change the
# imports of: one between a project module and an external one, or one that
# named two files, and so had no edge, naming one.
CYPHER_LEAN_MODULES = (
    "MATCH (module:Module) "
    "WHERE module.path IS NOT NULL "
    "AND module.qualified_name STARTS WITH $project_prefix "
    "AND module.path ENDS WITH '.lean' "
    "RETURN DISTINCT module.path AS caller_path, "
    "module.qualified_name AS qualified_name"
)
# Modules carrying at least one unresolved specifier, with the specifiers
# themselves. A relative specifier is relative to the IMPORTING module's
# directory, and a bare one is resolved by the importer's tsconfig and the
# workspace packages, so the match against a created file is resolved in
# Python rather than attempted in Cypher, which needs the importer's qn as
# well; the row count is small because only modules with a dropped relative
# import, or a bare one a project rule maps to a missing file, carry the
# property (issue #1714).
CYPHER_UNRESOLVED_SPECIFIER_IMPORTERS = (
    "MATCH (importer) "
    "WHERE importer.path IS NOT NULL "
    "AND importer.qualified_name STARTS WITH $project_prefix "
    "AND importer.unresolved_specifiers IS NOT NULL "
    "AND size(importer.unresolved_specifiers) > 0 "
    "RETURN importer.path AS caller_path, "
    "importer.qualified_name AS qualified_name, "
    "importer.unresolved_specifiers AS specifiers"
)
CYPHER_KEY_SPECIFIERS = "specifiers"
# Modules whose recorded unresolved references name a file that now exists:
# by one of its names exactly (its module qn, its import spellings, its path
# suffixes, the simple names it defines) or under one of its qn prefixes (a
# Rust `use crate::base::Base` records the whole path). Project-scoped on the
# waiting side; self-selecting, since a re-parse that resolves the name
# rewrites the list without it (issue #1568).
CYPHER_UNRESOLVED_REFERENCE_WAITERS = (
    "MATCH (m:Module) "
    "WHERE m.path IS NOT NULL "
    "AND (m.qualified_name STARTS WITH $project_prefix "
    "OR m.qualified_name = $project_name) "
    "AND m.unresolved_references IS NOT NULL "
    "AND any(n IN m.unresolved_references WHERE n IN $names "
    "OR any(p IN $prefixes WHERE n STARTS WITH p)) "
    "RETURN DISTINCT m.path AS caller_path"
)
# The `package` clause each Go file had at its last index, by path (#4435).
CYPHER_GO_PACKAGE_CLAUSES = (
    "MATCH (m:Module) "
    "WHERE m.qualified_name STARTS WITH $project_prefix "
    "AND m.path IS NOT NULL AND m.go_package IS NOT NULL "
    "AND ALL(longer_project IN $longer_project_prefixes "
    "WHERE m.qualified_name <> longer_project "
    "AND NOT m.qualified_name STARTS WITH (longer_project + '.')) "
    "RETURN m.path AS path, m.go_package AS go_package"
)
# The files importing a module by one of these names. An import of a Go folder
# ends at the module of a file named as the folder is, when there is one.
CYPHER_IMPORTERS_OF_NAMES = (
    "MATCH (importer:Module)-[:IMPORTS]->(target:Module) "
    "WHERE target.qualified_name IN $names AND importer.path IS NOT NULL "
    "AND importer.qualified_name STARTS WITH $project_prefix "
    "RETURN DISTINCT importer.path AS caller_path"
)
CYPHER_PARAM_NAMES = "names"
CYPHER_PARAM_PREFIXES = "prefixes"
# SET, not merge, so a name that now resolves is gone from the list (issue
# #1568); after a flush, so the Module nodes of a first build exist to
# match. Two shapes because a parameter value is a scalar or a list of
# strings: the modules with nothing unresolved in one statement, and those
# that recorded names in another, each module's names joined into one
# string by a `$separator` none of them holds, which its row splits again.
# One statement a module cost a compile and a commit each on the embedded
# store, for the 1,526 of golang/tools' 2,049 modules that hold one.
CYPHER_CLEAR_UNRESOLVED_REFERENCES = (
    "UNWIND $qns AS qn MATCH (m:Module {qualified_name: qn}) "
    "SET m.unresolved_references = []"
)
CYPHER_SET_UNRESOLVED_REFERENCES = (
    "UNWIND range(0, size($qns) - 1) AS i "
    "MATCH (m:Module {qualified_name: $qns[i]}) "
    "SET m.unresolved_references = split($names[i], $separator)"
)
CYPHER_PARAM_SEPARATOR = "separator"
CYPHER_ALL_INHERITS = (
    "MATCH (child)-[r:INHERITS]->(base) "
    "WHERE child.qualified_name IS NOT NULL AND base.qualified_name IS NOT NULL "
    "AND child.qualified_name STARTS WITH $project_prefix "
    "RETURN child.qualified_name AS child_qn, base.qualified_name AS base_qn, "
    "r.base_index AS base_index "
    "ORDER BY child_qn, base_index"
)
# Dispatch dependents for an incremental sync (issue #3338): a new subclass
# override or Protocol conformer changes which CALLS edges unchanged callers
# must hold, without any edge pointing at the new file and without leaving
# an unresolved reference, so the affected-caller lookup never finds those
# callers. These queries read the OLD graph, before the changed files'
# subtrees are deleted: the hierarchy and method sets the new source is
# judged against, and the CALLS edges whose targets the dispatch set
# gained or lost. All six are emulated in evals/cgr_graph.py; a structural
# edit here without a matching case there fails closed in the unit suite.
# Every class and interface node the project owns. Base resolution
# trusts only a project-prefixed base guess that names a class here or
# in this run's scan: an import-resolved guess for an external base has
# no node, and comparing it with the persisted bases invents a change
# for a comment-only edit (issue #3338).
CYPHER_DISPATCH_CLASS_QNS = (
    "MATCH (n) "
    "WHERE n.qualified_name STARTS WITH $project_prefix "
    "AND ANY(label IN labels(n) WHERE label IN ['Class', 'Interface']) "
    "RETURN n.qualified_name AS qualified_name"
)
# The classes a Protocol declares, with the methods each declares: a
# Protocol is a class whose direct base is named Protocol, the same test
# CallResolver._protocol_classes applies to the rehydrated hierarchy.
CYPHER_DISPATCH_PROTOCOL_METHODS = (
    "MATCH (p:Class)-[:INHERITS]->(proto) "
    "WHERE proto.qualified_name IS NOT NULL "
    "AND (proto.qualified_name ENDS WITH '.Protocol' "
    "OR proto.qualified_name = 'Protocol') "
    "AND p.qualified_name STARTS WITH $project_prefix "
    "MATCH (p)-[:DEFINES_METHOD]->(m:Method) "
    "RETURN p.qualified_name AS class_qn, m.qualified_name AS method_qn"
)
# Every method of the given names a project class defines. The caller
# filters by leaf name in Python; the query keeps only the rows whose
# qualified name ends at that leaf, plus the `@line` duplicate variants,
# which a CALLS edge can also target.
CYPHER_DISPATCH_CLASS_METHODS = (
    "MATCH (c:Class)-[:DEFINES_METHOD]->(m:Method) "
    "WHERE c.qualified_name STARTS WITH $project_prefix "
    "AND ANY(name IN $names WHERE m.qualified_name ENDS WITH ('.' + name) "
    "OR m.qualified_name CONTAINS ('.' + name + '@')) "
    "RETURN c.qualified_name AS class_qn, m.qualified_name AS method_qn"
)
# Every method the named classes define, plus the `@line` duplicate
# variants, which a CALLS edge can also target. Read only for the
# hierarchy components of classes that changed bases: a descendant
# override's name is not among the changed or Protocol method names
# the filtered query above can ask for, and without it the detached
# override's callers are never queued (issue #3338).
CYPHER_DISPATCH_METHODS_FOR_CLASSES = (
    "MATCH (c:Class)-[:DEFINES_METHOD]->(m:Method) "
    "WHERE c.qualified_name IN $qns "
    "RETURN c.qualified_name AS class_qn, m.qualified_name AS method_qn"
)
# Files holding a CALLS edge into one of the dispatch targets, plus the
# `@line` variants of those targets. Files already in the re-parse set
# ($paths) are excluded: they re-parse anyway. The target prefixes are
# `ClassQn.method` strings; a target whose qualified name merely shares a
# prefix (`Foo.getaway` for prefix `Foo.get`) never matches, because the
# remainder after the prefix must be empty or a duplicate marker.
# Ordinary names take exact set membership; only names with a duplicate
# marker need the prefix predicate. Keep both tests in one graph read and
# return only matching paths, avoiding a project-sized client result.
CYPHER_DISPATCH_CALLER_PATHS = (
    "MATCH (caller)-[:CALLS]->(target) "
    "WHERE caller.path IS NOT NULL AND NOT caller.path IN $paths "
    "AND caller.qualified_name STARTS WITH $project_prefix "
    "AND target.qualified_name STARTS WITH $project_prefix "
    "AND (target.qualified_name IN $target_prefixes "
    "OR (target.qualified_name CONTAINS '@' "
    "AND ANY(prefix IN $target_prefixes WHERE target.qualified_name "
    "STARTS WITH (prefix + '@')))) "
    "RETURN DISTINCT caller.path AS caller_path"
)
# What a changed conftest.py can rebind (`fixture_waiters.py`): the CALLS
# edges pytest makes, with the name each fixture is requested by; the tests
# and the autouse fixtures; and the conftest.py files that import a changed
# module, whose fixtures they pass on to the tests below them.
CYPHER_FIXTURE_REQUESTS = (
    "MATCH (caller)-[r:CALLS]->(target) "
    "WHERE r.via = 'fixture' "
    "AND caller.qualified_name STARTS WITH $project_prefix "
    "RETURN DISTINCT caller.qualified_name AS caller_qn, "
    "caller.path AS caller_path, r.requested_as AS requested_as, "
    "target.qualified_name AS target_qn, target.path AS target_path"
)
CYPHER_PYTEST_FUNCTIONS = (
    "MATCH (fn) WHERE (fn:Function OR fn:Method) "
    "AND fn.path ENDS WITH '.py' "
    "AND fn.qualified_name STARTS WITH $project_prefix "
    "AND (fn.name STARTS WITH 'test' "
    "OR any(d IN coalesce(fn.decorators, []) WHERE d CONTAINS 'autouse')) "
    "RETURN fn.qualified_name AS qualified_name, fn.name AS name, "
    "fn.path AS path, fn.decorators AS decorators"
)
CYPHER_CONFTESTS_IMPORTING = (
    "MATCH (conftest:Module)-[:IMPORTS]->(target:Module) "
    "WHERE target.path IN $paths AND conftest.path ENDS WITH 'conftest.py' "
    "AND conftest.qualified_name STARTS WITH $project_prefix "
    "RETURN DISTINCT conftest.qualified_name AS caller_qn, "
    "conftest.path AS caller_path, target.path AS target_path"
)
# Retain the original query if the optimized predicate fails.
CYPHER_DISPATCH_CALLER_PATHS_FALLBACK = (
    "MATCH (caller)-[:CALLS]->(target) "
    "WHERE caller.path IS NOT NULL AND NOT caller.path IN $paths "
    "AND caller.qualified_name STARTS WITH $project_prefix "
    "AND target.qualified_name STARTS WITH $project_prefix "
    "AND ANY(prefix IN $target_prefixes WHERE target.qualified_name = prefix "
    "OR target.qualified_name STARTS WITH (prefix + '@')) "
    "RETURN DISTINCT caller.path AS caller_path"
)
# The files defining the base classes a new subclass extends: the
# base-defining file re-parses with the subclass, so a self-dispatch call
# it holds is re-derived against the new hierarchy even when no CALLS edge
# of its own names a dispatch target (issue #3338).
CYPHER_DISPATCH_BASE_PATHS = (
    "MATCH (base:Class) "
    "WHERE base.qualified_name IN $qns AND base.path IS NOT NULL "
    "RETURN DISTINCT base.path AS caller_path"
)
# Implementer -> interface/trait pairs for incremental runs (issue #2403):
# parsing records them only for the files it reads, and the sole-implementer
# dispatch and the override walk need every implementer.
CYPHER_ALL_IMPLEMENTS = (
    "MATCH (child)-[:IMPLEMENTS]->(base) "
    "WHERE child.qualified_name IS NOT NULL AND base.qualified_name IS NOT NULL "
    "AND child.qualified_name STARTS WITH $project_prefix "
    "RETURN child.qualified_name AS child_qn, base.qualified_name AS base_qn"
)
# OVERRIDES out of Rust methods: a trait impl for a type with no node (a
# primitive, a foreign type) writes no IMPLEMENTS edge, so its methods'
# OVERRIDES edges are the only record of the pair (issue #2403).
CYPHER_ALL_RUST_OVERRIDES = (
    "MATCH (method:Method)-[:OVERRIDES]->(base:Method) "
    "WHERE method.qualified_name STARTS WITH $project_prefix "
    "AND method.path ENDS WITH '.rs' "
    "RETURN method.qualified_name AS from_qn, base.qualified_name AS to_qn"
)
# Rust traits that declare a method without a default body (no body, so no
# fingerprint): every impl of one defines that method and leaves an OVERRIDES
# edge. An impl of any other trait may define nothing and leave no trace.
CYPHER_RUST_TRAITS_WITH_REQUIRED_METHODS = (
    "MATCH (trait:Interface)-[:DEFINES_METHOD]->(method:Method) "
    "WHERE trait.qualified_name STARTS WITH $project_prefix "
    "AND trait.path ENDS WITH '.rs' AND method.ast_fingerprint IS NULL "
    "RETURN DISTINCT trait.qualified_name AS qualified_name"
)

# C# type declaration locations for incremental runs: _join_csharp_partials
# resolves each Roslyn partial-declaration location against csharp_type_locations,
# which Pass 2 fills only for RE-PARSED files. Rebuild the (path, start_line) ->
# qn entries for types in UNCHANGED .cs files from the persisted graph so a
# partial part in an unchanged file still joins its group (issue #1229).
CYPHER_ALL_CSHARP_TYPE_LOCATIONS = (
    "MATCH (n) WHERE (n:Class OR n:Interface OR n:Enum) "
    "AND n.qualified_name STARTS WITH $project_prefix "
    "AND n.path ENDS WITH '.cs' "
    "RETURN n.qualified_name AS qualified_name, n.path AS path, "
    "n.start_line AS start_line, n.start_col AS start_col, n.modifiers AS modifiers"
)

# The methods a source generator wrote, which have no file of their own: a
# re-parse of the owner's file takes them, and the owner's file need not change
# for an analyzer to leave the project (PR #4233 review).
CYPHER_ROSLYN_GENERATED_METHODS = (
    "MATCH (n:Method) WHERE n.generator = 'roslyn' "
    "AND n.qualified_name STARTS WITH $project_prefix "
    "RETURN n.qualified_name AS qualified_name"
)
CYPHER_DELETE_METHODS = (
    "UNWIND $qns AS qn MATCH (n:Method {qualified_name: qn}) DETACH DELETE n"
)

# The labels a C# `partial` declaration registers under: a partial class,
# struct or record is a Class and a partial interface an Interface; an enum
# or a delegate cannot be partial (issue #2469).
CSHARP_PARTIAL_TYPE_LABELS: frozenset[NodeLabel] = frozenset(
    {NodeLabel.CLASS, NodeLabel.INTERFACE}
)
# A project's types of those labels under one name, with their modifiers and
# generic arity: a rename reads which of them are the parts of one `partial`
# type by the key parsing groups them under (`csharp_partial_key_from_graph`),
# which spells the arity (issue #2579).
# Spelled as a WHERE label test rather than `(n:A|B)` alternation, which
# not every openCypher engine accepts (issue #386).
_CSHARP_PARTIAL_LABEL_TEST = (
    "("
    + " OR ".join(f"n:{label.value}" for label in sorted(CSHARP_PARTIAL_TYPE_LABELS))
    + ")"
)
CYPHER_SAME_NAMED_CSHARP_TYPES = (
    "MATCH (n) "
    f"WHERE {_CSHARP_PARTIAL_LABEL_TEST} "
    "AND n.name = $name AND n.qualified_name STARTS WITH $project_prefix "
    "RETURN labels(n)[0] AS label, n.qualified_name AS qualified_name, "
    "n.path AS path, n.modifiers AS modifiers, n.generic_arity AS generic_arity"
)

# Col-keyed location rehydration fetches (issue #1240). Both guard for
# start_col's absence in Python: a pre-#1240 graph has none and degrades to
# today's behavior until re-indexed.
CYPHER_ALL_FUNCTION_LOCATIONS = (
    "MATCH (m:Module)-[:DEFINES]->(f:Function) "
    "WHERE m.qualified_name STARTS WITH $project_prefix "
    "RETURN labels(f)[0] AS label, f.qualified_name AS qualified_name, "
    "m.qualified_name AS module_qn, f.start_line AS start_line, "
    "f.start_col AS start_col, f.name_start_line AS name_start_line, "
    "f.name_start_col AS name_start_col"
)
# `path` is the method's own file: a Go method can sit in another file than
# its receiver type, whose Module is the one DEFINES reaches (issue #2483).
CYPHER_ALL_METHOD_LOCATIONS = (
    "MATCH (m:Module)-[:DEFINES]->(c)-[:DEFINES_METHOD]->(f:Method) "
    "WHERE m.qualified_name STARTS WITH $project_prefix "
    "RETURN labels(f)[0] AS label, f.qualified_name AS qualified_name, "
    "c.qualified_name AS container_qn, "
    "m.qualified_name AS module_qn, f.start_line AS start_line, "
    "f.start_col AS start_col, f.name_start_line AS name_start_line, "
    "f.name_start_col AS name_start_col, f.path AS path"
)
KEY_CHILD_QN = "child_qn"
KEY_BASE_QN = "base_qn"
KEY_BASE_INDEX = "base_index"
KEY_CLASS_QN = "class_qn"
KEY_HTTP_METHOD = "method"
KEY_SENDS_BODY = "sends_body"
ENDPOINT_METHOD_ANY = "ANY"
KEY_VIA = "via"
FLOW_KIND_REQUEST = "request"
HTTP_BODY_VIA_PREFIX = "body:"
HTTP_WRITE_VERBS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
KEY_METHOD_QN = "method_qn"
# Result columns of the location-rehydration and module-count queries. Named
# so the readers and the eval double cannot drift apart on the spelling, which
# is the failure these queries were already prone to (issue #1716).
KEY_MODULE_QN = "module_qn"
KEY_CONTAINER_QN = "container_qn"
KEY_COUNT = "count"

CYPHER_PARAM_PATHS = "paths"
CYPHER_PARAM_MODULE_NAMES = "module_names"
CYPHER_PARAM_TARGET_PREFIXES = "target_prefixes"
KEY_CALLER_PATH = "caller_path"
KEY_MEMBER_PATH = "member_path"
KEY_CALLER_LABEL = "caller_label"
KEY_CALLER_QN = "caller_qn"
KEY_REL = "rel"
# Isolated check capture rows (issue #1718): the far end of an edge touching
# the scope carries its own label, key fields and (for the labels the check
# can prune or re-grade) properties, prefixed so they sit beside the near
# end's in one row.
KEY_OUTGOING = "outgoing"
FAR_END_PREFIX = "far_"
KEY_FAR_LABEL = FAR_END_PREFIX + KEY_LABEL
KEY_FAR_PROPS = FAR_END_PREFIX + KEY_PROPS
CYPHER_PARAM_ABSOLUTE_PATHS = "absolute_paths"
CYPHER_PARAM_KEEP = "keep"
# The isolated check's created shared nodes, as parallel label / name lists.
CYPHER_PARAM_LABELS = "labels"
CYPHER_PARAM_QUALIFIED_NAMES = "qualified_names"
KEY_TARGET_LABEL = "target_label"
KEY_TARGET_QN = "target_qn"
KEY_TARGET_PATH = "target_path"
KEY_TARGET_NAME = "target_name"

# Gloss nodes (issue #1808): the properties an agent-authored note carries and
# the keys its read tools answer with.
KEY_KIND = "kind"
# Cross-service rows (issue #1603): the handler behind an endpoint, the
# endpoint's identity (`GET /users/{id}`), the client URL, the direction of
# the client's access and the count of call sites reaching the endpoint.
KEY_HANDLER = "handler"
KEY_ENDPOINT = "endpoint"
KEY_URL = "url"
KEY_DIRECTION = "direction"
KEY_CALLERS = "callers"
KEY_HANDLER_PROJECT = "handler_project"
KEY_STATUS = "status"
KEY_BODY = "body"
KEY_CREATED_BY = "created_by"
KEY_CREATED_AT = "created_at"
KEY_COMMIT_SHA = "commit_sha"
KEY_TARGET_HASH = "target_hash"
KEY_ANCHOR_STATE = "anchor_state"
KEY_MENTIONS = "mentions"
KEY_MENTION_QNS = "mention_qns"
# Each mention's anchors, recorded at write time beside `mention_qns` and in
# its order, so a renamed or moved mention is followed the way the subject is
# (issue #3230). An empty string stands for "none": the wire carries string
# lists, not lists with nulls. `mentions_lost` names the mentions the repair
# could not place; they stay in `mention_qns` with no edge. One name can hold a
# live entry and lost ones (`a` deleted, then `b` renamed to `a`): each keeps
# its own slot and anchors, the live one first, and `mentions_lost` repeats
# the name once per lost entry. Before that, names were unique and read the
# same way.
KEY_MENTION_HASHES = "mention_hashes"
KEY_MENTION_QUOTES = "mention_quotes"
KEY_MENTIONS_LOST = "mentions_lost"
KEY_ATTACHED = "attached"
KEY_ATTACH_QNS = "attach_qns"
KEY_ATTACH_KEYS = "attach_keys"
KEY_KEY_SEPARATOR = "key_separator"
# Joins a followed mention's new name to the hash it was followed by, in one
# string the write compares as a whole; a qualified name never holds it.
GLOSS_MENTION_KEY_SEPARATOR = "\x1f"
KEY_ANCHOR_HASH = "anchor_hash"
# Written by the repair tiers (issue #1808, stage four). `moved_from` is the
# name a MOVED gloss was written against, kept so the move stays visible;
# `candidate_qns` lists the definitions an AMBIGUOUS gloss could belong to.
KEY_MOVED_FROM = "moved_from"
# The project a gloss belongs to, recorded at write time. A project name may
# contain dots (`--project-name` is taken as given), so it cannot be read back
# off `target_qn`; a note written before this property existed falls back to
# the longest registered project name that prefixes its `target_qn`.
KEY_PROJECT = "project"
KEY_AS_NAME = "as_name"
KEY_CONTAINER = "container"
KEY_PROJECT_NAMES = "project_names"
KEY_CANDIDATE_QNS = "candidate_qns"
KEY_HASHES = "hashes"
# Prefix on every anchor hash. A Gloss written before this format existed
# recorded the clone skeleton (`ast_fingerprint`) as its target hash; the two
# are not comparable, so grading is gated on the prefix and a legacy note is
# left as it was rather than read as STALE. Bump when the hashing changes.
ANCHOR_HASH_VERSION = "ah1:"
# The text-quote anchor (issue #1808, stage five): digests of the subject's
# own text with its name masked, and of the non-blank lines either side of
# it. Versioned like the hash so a later format is never compared to this one.
KEY_ANCHOR_QUOTE = "anchor_quote"
KEY_ANCHOR_PREFIX = "anchor_prefix"
KEY_ANCHOR_SUFFIX = "anchor_suffix"
ANCHOR_QUOTE_VERSION = "aq1:"
# Non-blank lines of context digested on each side of a definition.
ANCHOR_CONTEXT_LINES = 3
KEY_WRITE_ID = "write_id"
KEY_NOTE = "note"
KEY_CANDIDATES = "candidates"
RESOLUTION_EVIDENCE = (KEY_CANDIDATES, KEY_HEURISTIC_KIND)
RESOLUTION_RELATIONSHIPS = CAPTURE_GROUP_RELS[CaptureGroup.CALLS]
KEY_ORPHANED = "orphaned"
GLOSS_ID_PREFIX = "gloss:"
GLOSS_ID_HEX_LENGTH = 24
GLOSS_STATUS_ACCEPTED = "accepted"
GLOSS_DEFAULT_AUTHOR = "agent"


class GlossKind(StrEnum):
    """What a gloss asserts. Typed so retrieval can filter by it."""

    INVARIANT = "invariant"
    MIRRORS = "mirrors"
    PLATFORM_CONDITIONAL = "platform-conditional"
    SAFETY_PRECONDITION = "safety-precondition"


class GlossAnchorState(StrEnum):
    """How well a gloss is still attached to its subject, best first.

    EXACT: attached to the definition it was written against, unchanged.
    MOVED: that name is gone, and exactly one definition in the project
    carries the note's recorded content hash, so the note follows it; the
    original name is kept in `moved_from` and the move stays visible.
    STALE: attached, but the definition's content has changed since.
    AMBIGUOUS: the name is gone and several definitions carry the hash;
    `candidate_qns` names them and the note is attached to none.
    LOST: the name is gone and nothing carries the hash (or the note has no
    comparable hash). A gloss that cannot be re-anchored becomes visibly
    LOST rather than silently re-bound (issue #1808).
    """

    EXACT = "EXACT"
    MOVED = "MOVED"
    STALE = "STALE"
    AMBIGUOUS = "AMBIGUOUS"
    LOST = "LOST"


# Anchor states in which a gloss is attached to no definition on purpose: its
# name is gone and nothing, or more than one thing, carries its hash. Such a
# note is retained with no ANNOTATES edge, so the structural audit must not
# read it as an orphan (issue #2652).
GLOSS_UNATTACHED_STATES = frozenset(
    {GlossAnchorState.AMBIGUOUS.value, GlossAnchorState.LOST.value}
)

# How many lost rows of one flushed relationship batch the warning names, and
# the words it names their missing endpoints with (issue #2438).
FAILED_REL_ROWS_SHOWN = 10

# Rel types where multiple semantically-distinct edges may exist between the
# same node pair; these props join the MERGE key so parallel edges are not
# collapsed at write time (issue #722). Props absent from a batch's rows are
# dropped from the key at flush time, so a resource-level FLOWS_TO without a `via`
# dedups on its endpoints and its `scope`: one edge per function that
# produced the flow, so each goes away with its own owner (issue #2746).
MERGE_KEY_PROPS_BY_REL: dict[str, tuple[str, ...]] = {
    RelationshipType.PUBLISHES_TO.value: (KEY_LINE, KEY_COL, KEY_PATH),
    RelationshipType.CONSUMES_FROM.value: (KEY_LINE, KEY_COL, KEY_PATH),
    # Two containers of a pod can read one secret under one name.
    RelationshipType.INJECTS.value: (KEY_AS_NAME, KEY_CONTAINER),
    RelationshipType.DEFINES_ENV.value: (KEY_PROJECT,),
    # A handler that sends its body on with PUT and with POST has an edge of
    # its own for each method.
    RelationshipType.FLOWS_TO.value: ("via", "kind", "scope", KEY_HTTP_METHOD),
    # One caller can PUT and DELETE the same URL. An unknown method stays
    # on its own edge alongside those identified requests.
    RelationshipType.READS_FROM.value: (KEY_HTTP_METHOD,),
    RelationshipType.WRITES_TO.value: (KEY_HTTP_METHOD,),
    RelationshipType.ALTERS_TABLE.value: ("step",),
    RelationshipType.READS_TABLE.value: (KEY_LINE, KEY_COL, "column"),
    RelationshipType.WRITES_TABLE.value: (KEY_LINE, KEY_COL, "column"),
    RelationshipType.READS_COLUMN.value: (KEY_LINE, KEY_COL),
    RelationshipType.WRITES_COLUMN.value: (KEY_LINE, KEY_COL),
    # One edge per call/reference/instantiation site (issue #1522); a row
    # without a site lands on the pair's site-less edge (issue #2879).
    RelationshipType.CALLS.value: (KEY_LINE, KEY_COL),
    RelationshipType.REFERENCES.value: (KEY_LINE, KEY_COL),
    RelationshipType.INSTANTIATES.value: (KEY_LINE, KEY_COL),
    # One edge per bound name: `from x import a, b` shares a statement span
    # but binds two names, each its own edge.
    RelationshipType.IMPORTS.value: (KEY_LINE, KEY_COL, KEY_ALIAS),
    # One edge per Markdown link (issue #2458): a README linking one file
    # twice says two things, each with its own words and anchor.
    RelationshipType.LINKS_TO.value: (KEY_LINE, KEY_COL),
    # One edge per written base/interface/annotation token (issue #2651):
    # `def f(a: Store, b: Store) -> tuple[Store, Store]` holds distinct sites
    # so `rename` rewrites every occurrence; site-less rows still land on the
    # pair's site-less edge (#2879).
    RelationshipType.INHERITS.value: (KEY_LINE, KEY_COL),
    RelationshipType.IMPLEMENTS.value: (KEY_LINE, KEY_COL),
    RelationshipType.ACCEPTS.value: (KEY_LINE, KEY_COL),
    RelationshipType.RETURNS.value: (KEY_LINE, KEY_COL),
    # Keep Django URLconf EXPOSES edges distinct from decorator/call-registered
    # EXPOSES edges on the same (handler, resource) pair so removing a Django
    # mount leaves another framework's exposure intact (PR #4123).
    RelationshipType.EXPOSES.value: ("django_urlconf",),
    # One edge per dependency group: a package a manifest names both for
    # everyone and under a Cargo target, a Poetry group or an extra keeps each
    # one's version (PR #3426).
    RelationshipType.DEPENDS_ON_EXTERNAL.value: (DEP_KEY_GROUP,),
}

NODE_UNIQUE_CONSTRAINTS: dict[str, str] = {
    label.value: key.value for label, key in _NODE_LABEL_UNIQUE_KEYS.items()
}

# Generated Cypher overwhelmingly filters on bare `name` ("who calls X" →
# WHERE f.name = 'X'); without a label+name index every such query is a full
# label scan. Labels whose unique key already IS `name` are covered by the
# constraint indexes derived from NODE_UNIQUE_CONSTRAINTS.
NODE_NAME_INDEXES: tuple[str, ...] = tuple(
    label.value
    for label, key in _NODE_LABEL_UNIQUE_KEYS.items()
    if key is not UniqueKeyType.NAME
)
# Module(path) serves the per-file module delete and the inbound-edge
# capture, which find a re-parsed file's Module by its relative path; without
# it each lookup scans every node of the shared database (issue #2918).
NODE_PATH_INDEXES: tuple[str, ...] = (NodeLabel.MODULE.value,)

# Superseded unique constraints that must be dropped from existing shared
# databases; a leftover Folder/File path constraint would keep rejecting the
# second same-relative-path node the fix now creates (issue #897).
LEGACY_NODE_CONSTRAINTS: tuple[tuple[str, str], ...] = (
    (NodeLabel.FOLDER.value, UniqueKeyType.PATH.value),
    (NodeLabel.FILE.value, UniqueKeyType.PATH.value),
)

CYPHER_MEMORY_LIMIT_SUFFIX = " QUERY MEMORY LIMIT {mb} MB"
