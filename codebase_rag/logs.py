# Provider logs

LEGACY_DOTTED_PROJECT_KEPT_FOR_DESCENDANTS = (
    "Project '{legacy}' is this checkout's graph from before project names "
    "could not hold '.', and it is now project '{project}'. '{legacy}' is kept "
    "because project(s) {descendants} have names under it and may share its "
    "nodes; remove it with `cgr delete-project -n {legacy}`, then sync "
    "{descendants} again"
)
LEGACY_DOTTED_PROJECT_VECTORS_KEPT = (
    "Kept project '{legacy}', this checkout's graph from before project names "
    "could not hold '.': its vectors could not be deleted, and once its nodes "
    "are gone nothing could find them. The next sync tries again"
)

# The build lock the Go, C# and Java frontends share (parsers/build_lock.py).
FRONTEND_BUILD_LOCK_UNUSABLE = (
    "Frontend tool's build lock cannot be created ({error}); using tree-sitter"
)
FRONTEND_BUILD_LOCK_TIMED_OUT = (
    "Frontend tool's build lock {lock} is still held by another process after "
    "{seconds:g}s; using tree-sitter"
)
FRONTEND_BUILD_ARTIFACT_STALE = (
    "Frontend tool's build finished but left {artifact} missing or older than "
    "its sources; using tree-sitter"
)
CSHARP_FRONTEND_BUILD_FAILED = (
    "C# Roslyn frontend tool failed to build; using tree-sitter.\noutput: {output}"
)
CSHARP_FRONTEND_PARSE_FAILED = (
    "C# Roslyn frontend produced no parseable JSON; using tree-sitter.\n"
    "stdout: {stdout}\nstderr: {stderr}"
)
GO_FRONTEND_FACTS = (
    "Go go/types frontend facts: {calls} call site(s), {externals} external site(s)"
)
GO_FRONTEND_IMPLEMENTS_JOINED = (
    "Go go/types frontend: {count} IMPLEMENTS edge(s) joined to Pass-2 type nodes"
)
GO_IMPLICIT_IMPLEMENTS_LINKED = (
    "Go: {count} type(s) implement an interface by method name and arity "
    "(IMPLEMENTS, heuristic)"
)
GO_FRONTEND_BUILD_FAILED = (
    "Go frontend tool failed to build; using tree-sitter.\nstderr: {stderr}"
)
GO_FRONTEND_TOOLCHAIN_TOO_OLD = (
    "go/types frontend needs Go >= {required} (found {found}); using tree-sitter for Go"
)
GO_FRONTEND_BUILD_FAILED_EARLIER = (
    "Go frontend tool failed to build with {version} on an earlier sync; using "
    "tree-sitter. It is retried in {minutes} min, or sooner when Go, a GO* "
    "environment variable the build reads or the helper changes or {marker} "
    "is deleted"
)
GO_FRONTEND_PARSE_FAILED = (
    "Go frontend produced no parseable JSON; using tree-sitter.\n"
    "stdout: {stdout}\nstderr: {stderr}"
)
GO_FRONTEND_RUN_FAILED = "go/types failed for {anchor} ({error}). Using tree-sitter."
GO_FRONTEND_RUN_NOT_UTF8 = (
    "Go frontend tool printed output that is not UTF-8; using tree-sitter"
)
GO_FRONTEND_ANCHOR_DEGRADED = (
    "Go frontend tool failed for module anchor {anchor}; that module falls back "
    "to tree-sitter while the others keep their compiler facts. Recorded in "
    "degraded_modules so the mixture is not silent."
)
GO_FRONTEND_DEGRADED_RETRY = (
    "Go type check did not finish for module(s) {modules}: their IMPLEMENTS, "
    "OVERRIDES and calls are matched by name this run, and their {count} Go "
    "file(s) are marked in the cache, so the next update reads them again"
)
GO_TYPES_OWED_CHECKED = (
    "Go type check covers module(s) {modules} that an earlier run linked by "
    "name: their {count} Go file(s) are read again"
)
GO_TYPES_OWED_UNREADABLE = (
    "The record of Go modules owed a type check at {path} cannot be used "
    "({error}); read as owing none"
)
GO_TYPES_OWED_SAVE_FAILED = (
    "Could not save the record of Go modules owed a type check at {path}: "
    "{error}; their files are read again only while the hash cache marks them"
)
CALL_FAILURES_SAVE_FAILED = (
    "Could not save the record of files whose calls are missing at {path}: "
    "{error}; only the graph still names them"
)
GO_FRONTEND_NO_FACTS = (
    "Go frontend produced no facts; every join falls back to tree-sitter. "
    "Tool diagnostics:\n{stderr}"
)
GO_FRONTEND_QUERY_FAILED = (
    "Go frontend: `{command}` failed ({error}); pipes in the folders it would "
    "name are not kept out of the type checker's loads"
)
GO_FRONTEND_REPLACE_LISTING_CUT = (
    "Go frontend stopped listing the replace target {target} after {limit} "
    "entries; a named pipe past them can still hold the type checker up until "
    "its timeout"
)
EXCLUSION_SET_CHANGED = (
    "Exclusion set changed since the last sync ({previous} -> {current}); "
    "re-running so newly excluded files leave the graph and newly included "
    "ones enter it."
)


METHOD_FOUND = "    Found Method: {name} (qn: {qn})"


EMBEDDING_SEARCH_FAILED = "Failed to search embeddings: {error}"
EMBEDDINGS_PENDING_NOT_UPDATED = "Embeddings pending marker not updated"
VECTOR_STORE_BACKEND_UNAVAILABLE = (
    "Vector store backend '{backend}' dependencies are not available"
)
VECTOR_STORE_DELETE_PROJECT_FAILED = (
    "Failed to delete {backend} vectors for project '{project}': {error}"
)
VECTOR_STORE_CLEARED = "Cleared all {backend} vectors"
QDRANT_BUNDLED_UNVERIFIED = (
    "Could not confirm through Docker Compose that the cgr stack's Qdrant is "
    "running ({detail}), so embeddings stay in the embedded store at '{path}'"
)


PROTOBUF_FLUSH_SUCCESS = "Successfully flushed {nodes} unique nodes and {rels} unique relationships to {path}"


BUILD_FAILED = "Failed to build {lang} bindings: stdout={stdout}, stderr={stderr}"
BUILD_SUCCESS = "Successfully built {lang} bindings"
SUBMODULE_LOAD_FAILED = "Failed to load {lang} from submodule bindings: {error}"


CGR_FILE_SKIPPED_SYMLINK = "Skipping symlink {path}: symlinks are not allowed here"
CGR_FILE_SKIPPED_NON_REGULAR = "Skipping non-regular file {path}"
CGR_FILE_SKIPPED_TOO_LARGE = "Skipping {path}: exceeds the {limit}-byte safety limit"

EDIT_TX_RESTORE_FAILED = "Edit transaction could not restore {path}: {error}"
TRUNCATED_SYMBOL_NAME = (
    "{path}: the name {name!r} was extracted from bytes that are not valid "
    "UTF-8; the grammar splits the token at the bad byte, so this symbol is "
    "indexed under a truncated name and its callers will not resolve to it "
    "(issue #1810)"
)
# Build logs
BUILD_BINARY = "Building binary: {name}"
# Not the grammar-bindings BUILD_SUCCESS / BUILD_FAILED above: those name a
# language and take `lang`, which this build never passed (issue #2880).
BUILD_BINARY_SUCCESS = "Successfully built binary {name}"
BUILD_BINARY_FAILED = "Failed to build binary {name}: stdout={stdout}, stderr={stderr}"
BUILD_PROGRESS = "This may take a few minutes..."
BUILD_READY = "Binary is ready for distribution!"
BINARY_INFO = "Binary: {path}"
BINARY_SIZE = "Size: {size:.1f} MB"
BUILD_STDOUT = "STDOUT: {stdout}"
BUILD_STDERR = "STDERR: {stderr}"
BUILD_FORBIDDEN_ENTRIES = "Binary bundles entries it must not ship: {entries}"
BUILD_BINARY_MISSING = "Build reported success but no binary exists at {path}"

# Graph summary logs
GRAPH_SUMMARY = "Graph Summary:"
GRAPH_TOTAL_NODES = "   Total nodes: {count:,}"
GRAPH_TOTAL_RELS = "   Total relationships: {count:,}"
GRAPH_EXPORTED_AT = "   Exported at: {timestamp}"
GRAPH_NODE_TYPES = "Node Types:"
GRAPH_NODE_COUNT = "   {label}: {count:,} nodes"
GRAPH_REL_TYPES = "Relationship Types:"
GRAPH_REL_COUNT = "   {rel_type}: {count:,} relationships"
GRAPH_FOUND_NODES = "Found {count} '{label}' nodes."
GRAPH_EXAMPLE_NAMES = "   Example {label} names:"
GRAPH_EXAMPLE_NAME = "      - {name}"
GRAPH_MORE_NODES = "      ... and {count} more"
GRAPH_ANALYZING = "Analyzing graph from: {path}"
GRAPH_ANALYSIS_COMPLETE = "Analysis complete!"
GRAPH_ANALYSIS_ERROR = "Error analyzing graph: {error}"
GRAPH_FILE_NOT_FOUND = "Graph file not found: {path}"


SOURCE_EXTRACT_FAILED = "Failed to extract source from {path}: {error}"

MG_EXCEPTION = "An exception occurred: {error}. Attempting best-effort flush..."
MG_DELIBERATE_EXIT = (
    "Command ended with {kind} inside the graph connection; closing it normally"
)
MG_INTERRUPTED = "Interrupted. Attempting best-effort flush..."
MG_FLUSH_ERROR = "Failed to flush during cleanup: {error}"
MG_CYPHER_QUERY = "    Query: {query}"
MG_CYPHER_PARAMS = "    Params: {params}"
MG_BATCH_ERROR = "!!! Batch Cypher Error: {error}"
MG_PROJECT_NOT_DELETED = (
    "--- Project {project_name} not deleted: its root no longer matches. ---"
)
MG_CONSTRAINTS_DONE = "Constraints checked/created."
MG_INDEXES_DONE = "Indexes checked/created."
MG_LABEL_FLUSH_ERROR = "Error flushing label group '{label}': {error}"
MG_REL_FLUSH_ERROR = "Error flushing relationship group '{pattern}': {error}"
MG_NO_CONN_RELS = (
    "No database connection for relationship group '{pattern}', skipping flush."
)
MG_FETCH_QUERY = "Executing fetch query: {query} with params: {params}"

TOOL_FILE_BINARY = "[FileReader] {message}"
TOOL_FILE_EDIT_SURGICAL_SUCCESS = (
    "[FileEditor] Successfully applied surgical block replacement in: {path}"
)


EDITOR_NO_CHANGES_IDENTICAL = (
    "No changes detected - target and replacement are identical"
)
EDITOR_SURGICAL_ERROR = "Error during surgical block replacement: {error}"


SEMANTIC_INVALID_LOCATION = "Missing or invalid source location info for node {id}"


FILE_EDITOR_ERR_EDIT = "[FileEditor] Error editing file {path}: {error}"

FILE_WRITER_CREATE = "[FileWriter] Creating file: {path}"

# Error logs (used with logger.error/warning)
UNEXPECTED = "An unexpected error occurred: {error}"
EXPORT_ERROR = "Export error: {error}"
DUPLICATES_SCANNING = "Scanning project '{project_name}' for duplicated code"
FILE_OUTSIDE_ROOT = "Security risk: Attempted to {action} file outside of project root."

POINTER_TARGETS_SKIPPED = (
    "{count} function pointers have too many targets and call sites to link"
)
CALL_PROCESSING_FAILED = "Failed to process calls in {path}: {error}"
# One caller's failure is contained to that caller (issue #3173): a pathological
# function no longer costs the rest of its file every call edge. Both keep a
# prefix the test harness's pass-failure gate watches.
CALLER_CALLS_FAILED = (
    "Failed to process calls in {caller} ({path}); the file's other callers "
    "are kept: {error}"
)
# Re-reading a file evicted from the bounded AST cache is tolerate-and-continue,
# not a pass failure, and must not borrow the message above: the test harness
# fails a run on that one (issue #1070).
AST_RELOAD_FAILED = "Could not re-read {path} for call attribution: {error}"
CALL_DIRECT_IMPORT = "Direct import resolved: {call_name} -> {qn}"
CALL_TYPE_INFERRED = "Type-inferred object method resolved: {call_name} -> {method_qn} (via {obj}:{var_type})"
CALL_INSTANCE_ATTR_INHERITED = (
    "Instance-resolved inherited self-attribute call: {call_name} -> {method_qn} "
    "(via {attr_ref}:{var_type})"
)
CALL_IMPORT_QUALIFIED = "Import-resolved qualified call: {call_name} -> {method_qn}"
CALL_INSTANCE_QUALIFIED = "Instance-resolved qualified call: {call_name} -> {method_qn} (via {class_name}:{var_type})"
CALL_UNRESOLVED = "Could not resolve call: {call_name}"
CALL_UNEXPECTED_PARENT = (
    "Unexpected parent type for node {node}: {parent_type}. Skipping."
)


IMP_DROPPED_PHANTOM_TARGET = (
    "  Dropped IMPORTS edge to unverifiable internal target: "
    "{from_module} -> {to_module}"
)
IMP_JS_REQUIRE = "JS require: {var} -> {module}"


# ast-grep tier and finding analyzer logs. Without the extra the tier speaks
# up only once it has met a file it would have parsed (issue #2634): a line
# at construction named no file and printed for every repository.
AST_GREP_TIER_UNAVAILABLE = (
    "ast-grep-py is not installed; the ast-grep language tier is disabled"
)
AST_GREP_PARSE_FAILED = "ast-grep failed to parse {path}: {error}"
AST_GREP_BAD_RULE = "bad ast-grep rule {rule} for {path}: {error}"

CLASS_FOUND_INTERFACE = "  Found Interface: {name} (qn: {qn})"
CLASS_FOUND_ENUM = "  Found Enum: {name} (qn: {qn})"
CLASS_FOUND_TYPE = "  Found Type: {name} (qn: {qn})"
CLASS_FOUND_STRUCT = "  Found Struct: {name} (qn: {qn})"
CLASS_METHOD_OVERRIDE = "Method override: {method_qn} OVERRIDES {parent_method_qn}"

JAVA_OBJ_TYPE_UNKNOWN = "Could not determine type of object: {object}"
JAVA_OBJ_TYPE_RESOLVED = "Object type resolved to: {type}"
JAVA_CATCH_PARAMETER = "Catch parameter: {name} -> {type}"

JS_VAR_INFERRED = "Inferred JS variable: {var_name} -> {var_type}"

LUA_TYPE_INFERENCE_RETURN = (
    "Lua type inference: {class_name}:{method_name}() returns {class_qn}"
)

# Python type inference logs
PY_BUILD_VAR_MAP_FAILED = "Failed to build local variable type map: {error}"
PY_TYPE_SIMPLE = "Inferred type (simple): {var} -> {type}"
PY_TYPE_COMPLEX = "Inferred type (complex): {var} -> {type}"
PY_TYPE_WITH = "Inferred type (with target): {var} -> {type}"


JS_COMMONJS_EXPORTS_QUERY_FAILED = "Failed to process CommonJS exports query: {error}"

# MCP tool logs
MCP_INDEXING_REPO = "[MCP] Indexing repository at: {path}"
MCP_CLEARING_PROJECT = "[MCP] Clearing existing data for project '{project_name}'..."
MCP_ERROR_INDEXING = "[MCP] Error indexing repository: {error}"
MCP_LISTING_PROJECTS = "[MCP] Listing all projects..."
MCP_ERROR_LIST_PROJECTS = "[MCP] Error listing projects: {error}"
MCP_DELETING_PROJECT = "[MCP] Deleting project: {project_name}"
MCP_ERROR_DELETE_PROJECT = "[MCP] Error deleting project: {error}"
MCP_WIPING_DATABASE = "[MCP] Wiping entire database!"
MCP_ERROR_WIPE = "[MCP] Error wiping database: {error}"
MCP_GET_CODE_SNIPPET = "[MCP] get_code_snippet: {name}"
MCP_ERROR_CODE_SNIPPET = "[MCP] Error retrieving code snippet: {error}"
MCP_SURGICAL_REPLACE = "[MCP] surgical_replace_code in {path}"
MCP_ERROR_REPLACE = "[MCP] Error replacing code: {error}"
MCP_READ_FILE = "[MCP] read_file: {path} (offset={offset}, limit={limit})"
MCP_ERROR_READ = "[MCP] Error reading file: {error}"
MCP_WRITE_FILE = "[MCP] write_file: {path}"
MCP_ERROR_WRITE = "[MCP] Error writing file: {error}"
MCP_LIST_DIR = "[MCP] list_directory: {path}"
MCP_ERROR_LIST_DIR = "[MCP] Error listing directory: {error}"
MCP_SEMANTIC_NOT_AVAILABLE = (
    "[MCP] Semantic search not available. Install with: uv sync --extra semantic"
)
MCP_UPDATING_REPO = "[MCP] Updating repository at: {path}"
MCP_ERROR_UPDATING = "[MCP] Error updating repository: {error}"
MCP_REINGESTING = "[MCP] Re-ingesting {count} file(s)"
MCP_DELTA_FAILED = "[MCP] Structural delta failed: {error}"
MCP_ERROR_REINGEST = "[MCP] Error re-ingesting files: {error}"
MCP_GRAPH_QUERY_ERROR = "[MCP] Error running {tool}: {error}"
MCP_SEMANTIC_SEARCH = "[MCP] semantic_search: {query}"

# MCP server logs
MCP_SERVER_INFERRED_ROOT = "[GraphCode MCP] Using inferred project root: {path}"
MCP_SERVER_NO_ROOT = (
    "[GraphCode MCP] No project root configured, using current directory: {path}"
)
MCP_SERVER_ROOT_RESOLVED = "[GraphCode MCP] Project root resolved to: {path}"
MCP_SERVER_BROAD_ROOT = (
    "[GraphCode MCP] TARGET_REPO_PATH is {path}, which holds your home "
    "directory: every file tool can reach every file under it."
)
MCP_SERVER_USING_ROOT = "[GraphCode MCP] Using project root: {path}"
MCP_SERVER_WORKSPACE = "MCP server scoped to workspace {name!r} ({count} repos)"
MCP_SERVER_CONFIG_ERROR = "[GraphCode MCP] Configuration error: {error}"
MCP_SERVER_INIT_SERVICES = "[GraphCode MCP] Initializing services..."
MCP_SERVER_INIT_SUCCESS = "[GraphCode MCP] Services initialized successfully"
MCP_SERVER_CALLING_TOOL = "[GraphCode MCP] Calling tool: {name}"
MCP_SERVER_UNKNOWN_TOOL = "[GraphCode MCP] Unknown tool: {name}"
MCP_SERVER_READ_ONLY_REFUSED = "[GraphCode MCP] Refused {name}: the server is read-only"
MCP_SERVER_TOOL_ERROR = "[GraphCode MCP] Error executing tool '{name}': {error}"
MCP_SERVER_STARTING = "[GraphCode MCP] Starting MCP server..."
MCP_SERVER_CREATED = "[GraphCode MCP] Server created, starting stdio transport..."
MCP_SERVER_CONNECTED = "[GraphCode MCP] Connected to Memgraph at {host}:{port}"
MCP_SERVER_FATAL_ERROR = "[GraphCode MCP] Fatal error: {error}"
# The incomplete-run marker (issue #1679). Both are warnings rather than
# errors: the run itself is unaffected, but the cross-process guard silently
# degrades to the in-process flag, which an operator can only notice here.
MCP_INCOMPLETE_MARKER_STUCK_AFTER_ABORT = (
    "[GraphCode MCP] A run for {project} stopped before writing anything to "
    "the graph, but its incomplete-run marker could not be cleared. The marker "
    "records that nothing was written, so the next scoped reingest or process "
    "clears it once the graph store accepts writes again."
)
MCP_INCOMPLETE_MARKER_FAILED = (
    "[GraphCode MCP] Could not persist the incomplete-run marker for "
    "{project} (incomplete={incomplete}): {error}. A crash from here would "
    "leave the next process unable to tell the update did not finish."
)
MCP_INCOMPLETE_MARKER_UNREADABLE = (
    "[GraphCode MCP] Could not read the incomplete-run marker for {project}: "
    "{error}. Refusing scoped reingest until it can be read; update_repository "
    "recovers either way."
)
MCP_INCOMPLETE_MARKER_RECOVERED = (
    "[GraphCode MCP] The incomplete-run marker for {project} was left by a run "
    "that stopped before its first graph write, so the graph is as that run "
    "found it; cleared it and continuing."
)
CLI_SYNC_MARKER_NOT_CLEARED = (
    "The sync of {project} finished, but its incomplete-run marker could not "
    "be cleared: {error}. The graph is complete; the next sync clears it."
)
REBUILD_OVER_STRANDED_RUNS = (
    "{count} earlier run(s) that wrote to project {project} stopped part-way, "
    "so its graph may be partial. Re-indexing the whole repository instead of "
    "only what changed."
)
EXITED_RUNS_RETIRED = (
    "Cleared {count} incomplete-run marker(s) of {project} left by runs whose "
    "process has exited."
)
EXITED_RUNS_UNREADABLE = (
    "Could not read which runs of {project} left markers ({error}); those markers stay."
)
EXITED_RUNS_NOT_RETIRED = (
    "The incomplete-run markers of {project} left by exited runs could not be "
    "cleared: {error}. cgr status may list it as interrupted."
)
CLI_DELETE_MARKER_NOT_CLEARED = (
    "Project {project} was deleted, but its incomplete-run marker could not be "
    "cleared: {error}. cgr status may list it as interrupted until it is synced "
    "again."
)
MCP_SERVER_SHUTDOWN = "[GraphCode MCP] Shutting down server..."
MCP_HTTP_SERVER_STARTING = "[GraphCode MCP] Starting HTTP server on {host}:{port}..."
MCP_HTTP_EXPOSURE_REFUSED = (
    "Refusing to bind the HTTP MCP server to {host}: the endpoint has no "
    "authentication unless MCP_HTTP_AUTH_TOKEN is set. Configure a token to "
    "expose it beyond loopback, or bind to 127.0.0.1."
)
MCP_HTTP_SERVER_READY = (
    "[GraphCode MCP] HTTP server ready. MCP endpoint: http://{host}:{port}/mcp"
)
MCP_HTTP_UNAUTHENTICATED_LOOPBACK = (
    "[GraphCode MCP] Running without MCP_HTTP_AUTH_TOKEN on {host}:{port}; "
    "relying on loopback binding and Host/Origin DNS-rebinding checks. "
    "Set MCP_HTTP_AUTH_TOKEN to require bearer authentication."
)

# Incremental update logs
HASH_CACHE_LOADED = "Loaded hash cache with {count} entries from {path}"
HASH_CACHE_LOAD_FAILED = "Failed to load hash cache from {path}: {error}"
HASH_CACHE_SAVED = "Saved hash cache with {count} entries to {path}"
# `errno` and `strerror` as well as the message: a publish failure names a
# path and a bare message otherwise, which is not enough to tell WHICH
# syscall refused on a platform the developer cannot reproduce on. A bare
# `OSError("...")` carries errno None, so the value also distinguishes a
# real syscall failure from one this module raised itself.
HASH_CACHE_SAVE_FAILED = (
    "Failed to save hash cache to {path}: {error} "
    "(errno={errno} strerror={strerror} failing_path={failing_path})"
)
HASH_CACHE_CHECKPOINT_FAILED = (
    "Could not mark in the hash cache {path} the unchanged files this sync "
    "rebuilds ({error}); it stops before deleting them, so the next sync "
    "finds them as this one did"
)
REINGEST_MODULE_PATHS_UNKNOWN = (
    "Re-ingest aborted: the graph's module paths could not be read, so the "
    "module qns already taken are unknown"
)
REINGEST_CAPTURE_CHANGED = (
    "Re-ingest aborted: another sync changed which relationships project "
    "{project} captures. Nothing was written; the next re-ingest uses the new "
    "selection"
)
INCREMENTAL_FRONTEND_RERUN_FAILED = (
    "Frontend re-run failed; its files are rebuilt with tree-sitter and the "
    "error is raised after the changed files: {error}"
)
INCREMENTAL_FILE_FAILED = (
    "Failed to index {path}; the remaining changed files are still rebuilt "
    "before the error is raised: {error}"
)
HASH_CACHE_ORPHANED = (
    "Hash cache exists but project '{project}' has no modules in the graph; "
    "the database was likely wiped since the last sync. Discarding the cache "
    "and rebuilding fully."
)
PROJECT_CLAIM_RELEASE_FAILED = (
    "Could not release the claim on project '{project_name}' that this failed "
    "sync made: {error}. Another repository syncing under that name will "
    "need --yes."
)
PREVIOUS_SYNC_UNFINISHED = (
    "The previous sync of '{project}' did not finish; re-indexing the whole repository."
)
PARSER_FINGERPRINT_MISMATCH = (
    "A parser input changed since this graph was built: parser code, an "
    "ast-grep rule, a grammar or toolchain version, a frontend mode, or the "
    "capture selection. Every "
    "eligible file of this repository (excluded and ignored ones aside) is "
    "re-parsed on this run, so what the new inputs "
    "emit is written for files not touched since the last sync too, and the "
    "'.cgr-hash-cache.json', '.cgr-dir-mtimes.json' and "
    "'.cgr-parser-fingerprint' stamps are rewritten when it completes; other "
    "projects in a shared database are untouched. That is a partial rebuild, "
    "not a clean one: it adds what the new inputs emit, but a re-parse only "
    "removes what the re-parsed module DEFINES, so nodes and edges the old "
    "inputs left outside that subtree survive it. Measured on one repository, "
    "12 of 82 stale edges outlived a cache deletion because their other end "
    "was an inferred or external node the re-parse never touched (issue "
    "#1649), and a partial result looks exactly like the remedy working. When "
    "names or node kinds changed, or when superseded EDGES must go rather "
    "than new ones merely being added, the only reliable rebuild is to index "
    "the source as a NEW project -- 'cgr start --repo-path <path> "
    "--project-name <a-fresh-name> --update-graph', which deletes nothing and "
    "leaves the old project in place to compare against -- or to run 'cgr "
    "start --clean --update-graph'. Note '--clean' deletes EVERY project in a "
    "shared database, not just this one; on its own it deletes the graph "
    "without rebuilding it."
)


REHYDRATE_QUERY_FAILED = (
    "Could not read persisted definitions from the graph; continuing with "
    "only this run's freshly parsed registry."
)
SEED_PRUNE_NO_VERDICT = (
    "Could not read module paths from the graph; keeping every seeded module "
    "qn rather than treating an unreadable graph as an empty one."
)
# Trace-derived CALLS edges carried across a re-parse (issue #2429).
TRACE_EDGES_CARRIED = "Kept {carried} trace-derived CALLS edge(s) across the re-parse"
TRACE_EDGES_OUTDATED = (
    "Kept {carried} trace-derived CALLS edge(s) across the re-parse; "
    "{stale} newly marked dynamic_stale (an endpoint's definition changed) and "
    "{dropped} dropped (an endpoint no longer exists). Re-run the trace and "
    "`cgr trace ingest` it to refresh them."
)
TRACE_CARRY_UNREADABLE = (
    "Ignoring {path}: no saved trace-derived CALLS edges could be read from it"
)
TRACE_CARRY_NOT_SAVED = (
    "Could not save {count} trace-derived CALLS edge(s) before the re-parse: "
    "{error}. If this sync is killed, re-ingest the trace to restore them."
)
TRACE_CARRY_RESUMED = (
    "Putting back {count} trace-derived CALLS edge(s) an interrupted sync left out"
)
TRACE_CARRY_CAPTURE_FAILED = (
    "Could not read trace-derived CALLS edges before the re-parse; this full "
    "rebuild continues without them. Re-ingest the trace to restore them."
)
TRACE_CARRY_FAILED = (
    "Could not re-apply {count} trace-derived CALLS edge(s) after the "
    "re-parse: {error}. Re-ingest the trace to restore them."
)

PRUNE_PENDING_NOT_UPDATED = "Orphan-prune pending marker not updated"
DISPATCH_CALLER_FALLBACK = (
    "Fast dispatch caller lookup failed; retrying the original query."
)
PRUNE_QUERY_FAILED = "Could not read {label} paths from the graph; skipping its prune."
PRUNE_DELETING = "Pruning orphan {label}: {path}"
INCREMENTAL_UNREADABLE_RETRY = (
    "{count} unreadable file(s) are marked in the cache, so the next update "
    "retries them whatever their directories' mtimes say"
)
# The Rust engine's frame (engine_frame.py): only module names stay compared
# beside Python until phase 3; the other frame parts run in Rust directly
# (#3766).
ENGINE_FRAME_UNAVAILABLE = (
    "The Rust engine's frame is unavailable; rebuild or reinstall cgr-graph-rs"
)

# Exclude prompt logs
EXCLUDE_INVALID_INDEX = "Invalid index: {index} (out of range)"
EXCLUDE_INVALID_INPUT = "Invalid input: '{input}' (expected number)"


GO_ENGINE_LEFT_UNREAD = (
    "The Rust engine could not read {count} Go file(s) of the packages this "
    "update re-parses as the update read them (changed or unreadable in "
    "between): they keep what the graph held, and the next update reads them "
    "again"
)
GO_ENGINE_READ_APART = (
    "The Rust engine read {count} Go file(s) other than this update read them "
    "(changed or unreadable in between): their definition rows are the "
    "engine's read, and the next update reads them again"
)
# Asked before the update's first write (`GraphUpdater._js_ts_engine_ready`).
JS_TS_ENGINE_FOLD_MISSING = (
    "A preview puts JavaScript, TypeScript and TSX on the Rust engine, but this "
    "cgr-graph-rs does not read their files ahead: this update indexes them on "
    "Python. Rebuild the extension from this checkout."
)
JS_TS_ENGINE_CALLS_FAILED = (
    "The Rust engine's JS/TS calls failed ({error}): Python's call pass walks the "
    "JS/TS files instead"
)
JS_TS_ENGINE_DEFINITIONS_WRITTEN = (
    "The Rust engine wrote JS/TS's definition rows: {files} files, "
    "{nodes} nodes, {relationships} relationships"
)
JS_TS_ENGINE_HANDED_BACK = (
    "The Rust engine filled the run's tables for {modules} JS/TS modules"
)
JS_TS_RESOLUTION_READ_CHANGED = (
    "{count} manifest(s) or tsconfig(s) JS/TS module resolution read changed "
    "since the walk hashed them (first: {path}): the run's JS/TS files are "
    "read again by the next run"
)
JS_TS_ENGINE_DEFINITIONS_REPLACED = (
    "The Rust engine named JS/TS's definitions otherwise than their files' "
    "places in pass 2 did: {gone} names went and {new} came"
)
PYTHON_ENGINE_FOLD_MISSING = (
    "A preview puts Python on the Rust engine, but this cgr-graph-rs does not "
    "read its files ahead: this update indexes them on Python. Rebuild the "
    "extension from this checkout."
)
PYTHON_ENGINE_HANDED_BACK = (
    "The Rust engine filled the run's tables for {modules} Python modules"
)
PYTHON_ENGINE_DEFINITIONS_REPLACED = (
    "The Rust engine named Python's definitions otherwise than their files' "
    "places in pass 2 did: {gone} names went and {new} came"
)
ENGINE_READ_APART = (
    "The Rust engine read {count} {family} file(s) other than the last update that "
    "read them did, or could not read them (changed or unreadable in "
    "between): the next update reads them again, with the files this one read"
)
INDEX_ENGINE_NOT_ON_RUST = (
    "CGR_INDEX_ENGINE asks for {language} on Rust, which this build cannot "
    "index it on; {language} indexes on Python"
)
INDEX_ENGINE_ONLY_ON_RUST = (
    "CGR_INDEX_ENGINE asks for {language} on Python, which no longer indexes "
    "it; {language} indexes on Rust"
)

DELOMBOK_RUN_FAILED = "delombok run failed ({error}); parsing raw source"
JAVA_FRONTEND_BUILD_FAILED = (
    "javac frontend tool build failed ({stderr}); using tree-sitter"
)
JAVA_FRONTEND_RUN_FAILED = "javac frontend did not finish ({error}); using tree-sitter"
JAVA_FRONTEND_PARSE_FAILED = (
    "javac frontend emitted unreadable output (stdout={stdout}, stderr={stderr})"
)
TSCONFIG_UNPARSEABLE = (
    "Could not read {path} as JSONC; its `paths` and `baseUrl` are ignored, "
    "so its alias imports resolve as packages"
)
TSCONFIG_EXTENDS_CUT = (
    "The `extends` chain of {path} reaches more than {budget} configs through "
    "links; the rest are not read, and every JSON file counts as one of the "
    "configs a change to which reads the rules again"
)
TSCONFIG_EXTENDS_UNPROVEN = (
    "The `extends` chain of {path} names a config again through a folder link "
    "back into a folder above it, and names a base above the repository root, "
    "which that longer spelling may reach inside it; the configs it would name "
    "are not read, and every JSON file counts as one of the configs a change "
    "to which reads the rules again"
)
# By what the reading of the configs calls each (`Warning` in
# `rust/cgr_graph_rs/src/engine/js_ts/resolve/chains.rs`).
TSCONFIG_WARNINGS = {
    "unparseable": TSCONFIG_UNPARSEABLE,
    "cut": TSCONFIG_EXTENDS_CUT,
    "unproven": TSCONFIG_EXTENDS_UNPROVEN,
}

SCALA_SEMANTICDB_FAILED = (
    "Cannot read Scala SemanticDB input {path}. Skipping it ({error})."
)
RUST_SCIP_FAILED = "Rust SCIP failed for {path}, using tree-sitter: {error}"
PHP_FRONTEND_FAILED = "PHP {mode} returned no usable facts: {error}"

SYNC_LOCK_UNGUARDED = (
    "Cannot create the sync lock {path} ({error}); this sync of {repo} runs "
    "without it, so concurrent syncs of this checkout are not excluded. Point "
    "CGR_HOME at a writable directory to keep the lock."
)

# Checkout state kept under CGR_HOME (issue #2427)
CHECKOUT_STATE_DIR_UNAVAILABLE = (
    "Cannot create the sync state directory {path} ({error}); this checkout's "
    "incremental state is not kept, so every sync re-parses it. Point CGR_HOME "
    "at a writable directory to keep it."
)
CHECKOUT_STATE_ADOPTED = (
    "Moved cgr's state for {repo} out of the working tree into {path}: {names}"
)
CHECKOUT_STATE_ADOPT_FAILED = "Could not move {legacy} to {target}: {error}"
CHECKOUT_STATE_HISTORY_PENDING = (
    "Cannot add the edits an older cgr recorded in {legacy} to {target} "
    "({reason}). Edits of this checkout wait for them, so that undo keeps "
    "their order: fix the cause, or remove {legacy} if those edits need no undo."
)

PASS_1_STRUCTURE = "--- Pass 1: Identifying Packages and Folders ---"
PASS_2_FILES = (
    "\n--- Pass 2: Processing Files, Caching ASTs, and Collecting Definitions ---"
)
PASS_3_CALLS = "--- Pass 3: Processing Function Calls from AST Cache ---"
CLASS_PASS_4 = "--- Pass 4: Processing Method Override Relationships ---"
PASS_5_EMBEDDINGS = "--- Pass 5: Generating semantic embeddings ---"

DEPLOYED_CLIENT_URLS = (
    "Resolved {} client request URLs to endpoints ({} exact hosts, {} heuristic)"
)
