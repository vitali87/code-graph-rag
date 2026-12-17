# Provider logs
PROVIDER_REGISTERED = "Registered provider: {name}"

# Graph loading logs
LOADING_GRAPH = "Loading graph from {path}"
LOADED_GRAPH = "Loaded {nodes} nodes and {relationships} relationships with indexes"
ENSURING_PROJECT = "Ensuring Project: {name}"
# A dotted checkout's project from before #2412, whose qualified names alias
# another project's package; retired once the checkout syncs under its new
# name (review of PR 2497).
LEGACY_DOTTED_PROJECT_RETIRED = (
    "Removed project '{legacy}', which this checkout was indexed under before "
    "project names could not hold '.'; it is now project '{project}'"
)
LEGACY_DOTTED_PROJECT_KEPT = (
    "Project '{legacy}' is this checkout's graph from before project names "
    "could not hold '.', and it is now project '{project}'. '{legacy}' is kept "
    "because its nodes may also belong to project(s) {sharing}; remove it with "
    "`cgr delete-project -n {legacy}`, then sync {sharing} again"
)
LEGACY_DOTTED_PROJECT_KEPT_FOR_DESCENDANTS = (
    "Project '{legacy}' is this checkout's graph from before project names "
    "could not hold '.', and it is now project '{project}'. '{legacy}' is kept "
    "because project(s) {descendants} have names under it and may share its "
    "nodes; remove it with `cgr delete-project -n {legacy}`, then sync "
    "{descendants} again"
)
LEGACY_DOTTED_PROJECT_RETIRE_FAILED = (
    "Could not remove project '{legacy}', this checkout's graph from before "
    "project names could not hold '.': {error}. The next sync tries again"
)
LEGACY_DOTTED_PROJECT_VECTORS_KEPT = (
    "Kept project '{legacy}', this checkout's graph from before project names "
    "could not hold '.': its vectors could not be deleted, and once its nodes "
    "are gone nothing could find them. The next sync tries again"
)

# Pass logs
PASS_1_STRUCTURE = "--- Pass 1: Identifying Packages and Folders ---"
STRUCTURE_IDENTIFIED = "Identified {packages} packages and {folders} folders"
PASS_2_FILES = (
    "\n--- Pass 2: Processing Files, Caching ASTs, and Collecting Definitions ---"
)
PASS_3_CALLS = "--- Pass 3: Processing Function Calls from AST Cache ---"
PASS_5_EMBEDDINGS = "--- Pass 5: Generating semantic embeddings ---"
CPP_FRONTEND_RUNNING = "--- C/C++ libclang frontend: {path} ---"
EMITTING_FRONTEND_PROBE_FAILED = (
    "Emitting frontend for {lang} raised while probing availability; skipping "
    "it and falling back to tree-sitter for that language."
)
CPP_FRONTEND_UNAVAILABLE = (
    "C/C++ libclang frontend enabled but libclang is unavailable; using "
    "tree-sitter only (no macro Function nodes or #include IMPORTS). "
    'Enable it with: pip install "code-graph-rag[cpp]"'
)
CPP_FRONTEND_NO_COMPDB = (
    "C/C++ libclang frontend enabled but no compile_commands.json found; "
    "using tree-sitter only (no macro Function nodes or #include IMPORTS). "
    "Generate one with: cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON (or: "
    "bear -- make)"
)
CPP_FRONTEND_COVERED = "C/C++ libclang frontend covered {count} file(s)"
CPP_FRONTEND_TU_LOAD_FAILED = (
    "C/C++ libclang frontend could not parse {file} (compile directory "
    "{directory}); its macros, includes and aliases are skipped"
)
CPP_FRONTEND_HYBRID_PENDING = (
    "C/C++ hybrid frontend queued {count} macro use(s) for span attribution"
)
CPP_FRONTEND_MACRO_CALLS = "Resolved {count} hybrid macro CALLS edge(s)"
CPP_FRONTEND_EXPANSION_CALLS = "Resolved {count} hybrid expansion CALLS edge(s)"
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
CSHARP_FRONTEND_RUNNING = "--- C# Roslyn frontend: {path} ---"
CSHARP_FRONTEND_UNAVAILABLE = (
    "C# Roslyn frontend enabled but dotnet is unavailable; using tree-sitter"
)
CSHARP_FRONTEND_AUTO_FALLBACK = (
    "C# frontend AUTO: dotnet not found; using tree-sitter only"
)
CSHARP_FRONTEND_NO_PROJECT = (
    "C# Roslyn frontend enabled but no .csproj/.sln found; using tree-sitter"
)
CSHARP_FRONTEND_BUILD_FAILED = (
    "C# Roslyn frontend tool failed to build; using tree-sitter"
)
CSHARP_FRONTEND_TYPES = "C# Roslyn frontend classified {count} type base list(s)"
CSHARP_FRONTEND_FACTS = (
    "C# Roslyn frontend facts: {calls} call site(s), {partials} partial group(s), "
    "{queries} query call(s), {externals} external site(s)"
)
CSHARP_FRONTEND_PARTIALS_JOINED = (
    "C# Roslyn frontend merged {count} partial-type group(s)"
)
CSHARP_FRONTEND_QUERY_EDGES = (
    "C# Roslyn frontend emitted {count} LINQ query CALLS edge(s)"
)
CSHARP_FRONTEND_PARSE_FAILED = (
    "C# Roslyn frontend produced no parseable JSON; using tree-sitter.\n"
    "stdout: {stdout}\nstderr: {stderr}"
)
CSHARP_FRONTEND_RUN_FAILED = (
    "C# Roslyn frontend tool did not finish ({error}); using tree-sitter"
)
CSHARP_FRONTEND_NO_FACTS = (
    "C# Roslyn frontend produced no facts; every join falls back to "
    "tree-sitter. Tool diagnostics:\n{stderr}"
)
GO_FRONTEND_RUNNING = "--- Go go/types frontend: {path} ---"
GO_FRONTEND_UNAVAILABLE = (
    "Go frontend enabled but the go toolchain is unavailable; using tree-sitter"
)
GO_FRONTEND_AUTO_FALLBACK = "Go frontend AUTO: go not found; using tree-sitter only"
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
GO_FRONTEND_RUN_FAILED = "Go frontend tool did not finish ({error}); using tree-sitter"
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
# A run rooted at a path that is neither a file nor a directory used to walk
# nothing and report success (issue #1651): a deleted or mistyped target was
# indistinguishable from one that was indexed.
REPO_PATH_MISSING = (
    "Repository path {path} does not exist as a file or a directory; nothing "
    "was indexed"
)
GRAPH_ALREADY_IN_SYNC = (
    "Knowledge graph already in sync (hash cache matches every file). Skipping passes."
)
EXCLUSION_SET_CHANGED = (
    "Exclusion set changed since the last sync ({previous} -> {current}); "
    "re-running so newly excluded files leave the graph and newly included "
    "ones enter it."
)
EXCLUSION_STATE_MISSING = (
    "No recorded exclusion set for this graph, so it cannot be shown "
    "unchanged; re-running once to establish it. Expect this exactly once "
    "per existing index."
)
EXCLUSION_STATE_FIRST_INDEX = (
    "First index of this repository; recording its exclusion set"
)
EXCLUSION_STATE_NOT_RECORDED = (
    "The graph could not be asked for its module paths, so newly excluded "
    "files may still be indexed; the exclusion set is not recorded and the "
    "next run will reconcile again."
)

# Analysis logs
FOUND_FUNCTIONS = "\n--- Found {count} functions/methods in codebase ---"
REGISTRY_REHYDRATED = "Rehydrated {count} definitions from the graph for resolution"
IMPORT_STATE_RESTORED = (
    "Restored the imports of {count} unchanged modules the re-parsed files reach"
)
C_INCLUDERS_UNREAD = (
    "Could not read which files include the re-parsed C/C++ headers; a call "
    "in one may miss a static function of a file that includes it."
)
INCREMENTAL_REBUILD_INBOUND = "Restored {count} inbound edges from unchanged files"
MARKDOWN_BROKEN_LINKS = (
    "{count} relative Markdown link(s) in {documents} document(s) point at files "
    "that do not exist; each document lists them in its Module's broken_links"
)
ANALYSIS_COMPLETE = "\n--- Analysis complete. Flushing all data to database... ---"
REMOVING_STATE = "Removing in-memory state for: {path}"
REMOVED_FROM_CACHE = "  - Removed from ast_cache"
REMOVING_QNS = "  - Removing {count} QNs from function_registry"
CLEANED_SIMPLE_NAME = "  - Cleaned simple_name '{name}'"

# Function ingest logs
FUNC_FOUND = "  Found Function: {name} (qn: {qn})"
FUNC_EXPECTED_NODE = "Expected Node but got {actual_type}: {value}"
METHOD_FOUND = "    Found Method: {name} (qn: {qn})"
EXPORT_FOUND = "  Found {export_type}: {name} (qn: {qn})"

# Definition processor logs
DEF_PARSING_AST = "Parsing and Caching AST for {language}: {path}"
DEF_UNSUPPORTED_LANGUAGE = "Unsupported language '{language}' for {path}"
DEF_NO_PARSER = "No parser available for {language}"
SQL_FUNCTIONS_UNPARSED = (
    "{path}: {count} CREATE FUNCTION statement(s) could not be parsed and are "
    "not in the graph (tree-sitter-sql cannot read their header, e.g. OUT/INOUT "
    "parameters)"
)
LEAN_DECLARATIONS_UNPARSED = (
    "{path}: {count} Lean declaration(s) could not be parsed and are not in "
    "the graph (tree-sitter-lean4 reads a subset of Lean's syntax)"
)
DEF_PARSE_FAILED = "Failed to parse or ingest {path}: {error}"
DEF_PARSING_DEPENDENCY = "  Parsing dependency file: {path}"
DEF_FOUND_DEPENDENCY = "    Found dependency: {name} (spec: {spec})"
# A notebook with no Python cells to parse keeps its File node (issue #2480).
NOTEBOOK_NOT_PYTHON = (
    "{path}: the notebook's kernel language is {language!r}, not Python; its "
    "cells are not indexed"
)
NOTEBOOK_UNREADABLE = "{path}: {reason}; its cells are not indexed"
NOTEBOOK_INDEXED = "Indexed {cells} code cells of notebook {path}"

# Semantic/embedding logs
SEMANTIC_NOT_AVAILABLE = (
    "Semantic search dependencies not available, skipping embedding generation"
)
INGESTOR_NO_QUERY = "Ingestor does not support querying, skipping embedding generation"
EMBEDDINGS_SKIPPED = (
    "Skipping semantic embedding generation (--no-embeddings / CGR_SKIP_EMBEDDINGS)"
)
EMBEDDING_DEVICE_UNAVAILABLE = (
    "Requested embedding device '{device}' is unavailable, falling back to"
    " automatic selection"
)
NO_FUNCTIONS_FOR_EMBEDDING = "No functions or methods found for embedding generation"
GENERATING_EMBEDDINGS = "Generating embeddings for {count} functions/methods"
EMBEDDING_PROGRESS = "Generated {done}/{total} embeddings"
EMBEDDING_FAILED = "Failed to embed {name}: {error}"
EMBEDDING_SNIPPET_FAILED = (
    "Failed to generate embedding for code snippet of length {length}"
)
EMBEDDING_BATCH_COMPUTE_FAILED = "Failed to embed batch of {count}: {error}"
CONTEXT_TOKEN_COUNT_FAILED = "Context token count failed: {error}"
# A rejected credential, distinct from a transient failure: the user must
# change something, so it is warned rather than logged at debug (issue #1493).
CONTEXT_TOKEN_COUNT_AUTH_FAILED = (
    "Context token counting disabled for this session: {error}"
)
NO_SOURCE_FOR = "No source code found for {name}"
EMBEDDINGS_COMPLETE = "Successfully generated {count} semantic embeddings"
EMBEDDING_GENERATION_FAILED = "Failed to generate semantic embeddings: {error}"
EMBEDDINGS_INTERRUPTED = (
    "Semantic embedding generation interrupted; the graph is saved without the"
    " remaining embeddings"
)
EMBEDDING_STORE_FAILED = "Failed to store embedding for {name}: {error}"
EMBEDDING_STORE_RETRY = "Vector store upsert failed (attempt {attempt}/{max_attempts}), retrying in {delay:.1f}s: {error}"
EMBEDDING_BATCH_STORED = "Stored batch of {count} embeddings in vector store"
EMBEDDING_BATCH_FAILED = "Failed to store embedding batch: {error}"
EMBEDDING_SEARCH_FAILED = "Failed to search embeddings: {error}"
EMBEDDING_RECONCILE_OK = (
    "Vector store reconciliation: all {count} expected embeddings found"
)
EMBEDDING_RECONCILE_MISSING = "Vector store reconciliation: {missing} of {expected} embeddings missing (IDs: {sample_ids})"
EMBEDDING_RECONCILE_FAILED = "Vector store reconciliation check failed: {error}"
EMBEDDING_STALE_REMOVED = (
    "Removed {count} stale embeddings of project '{project}' (functions/methods "
    "deleted or re-created since they were stored)"
)
EMBEDDING_STALE_FAILED = (
    "Failed to remove stale embeddings for project '{project}': {error}"
)
EMBEDDING_STALE_SKIPPED = (
    "Skipped removing stale embeddings for project '{project}': the project "
    "registry could not be read, so a nested project's vectors cannot be told "
    "from this one's; the next sync removes them"
)
EMBEDDINGS_PENDING = (
    "Embeddings of project '{project}' are incomplete; the next sync retries "
    "them even if no file changed"
)
EMBEDDINGS_PENDING_NOT_UPDATED = "Embeddings pending marker not updated"
VECTOR_STORE_REKEYED = (
    "Removed {count} {backend} vectors of project '{project}' that were keyed "
    "by Memgraph node id; its vectors are keyed by symbol now"
)
VECTOR_STORE_BACKEND_UNAVAILABLE = (
    "Vector store backend '{backend}' dependencies are not available"
)
VECTOR_STORE_BACKEND_UNKNOWN = "Unknown vector store backend '{backend}'"
QDRANT_SET_WITHOUT_BACKEND = (
    "Qdrant settings are set but CGR_VECTOR_STORE_BACKEND is not, so cgr is "
    "using the sqlite vector store at {path}, now the default instead of "
    "Qdrant. Embeddings stored in Qdrant are not searched here. To keep using "
    "Qdrant, set CGR_VECTOR_STORE_BACKEND=qdrant; to keep the sqlite store, "
    "set CGR_VECTOR_STORE_BACKEND=sqlite. Either one silences this notice."
)
VECTOR_STORE_DELETE_PROJECT = (
    "Deleting {count} {backend} vectors for project '{project}'"
)
VECTOR_STORE_DELETE_PROJECT_DONE = "Deleted {backend} vectors for project '{project}'"
VECTOR_STORE_DELETE_PROJECT_FAILED = (
    "Failed to delete {backend} vectors for project '{project}': {error}"
)
VECTOR_STORE_CLEARED = "Cleared all {backend} vectors"
QDRANT_DELETE_PROJECT = "Deleting {count} Qdrant vectors for project '{project}'"
QDRANT_DELETE_PROJECT_DONE = "Deleted Qdrant vectors for project '{project}'"
QDRANT_DELETE_PROJECT_FAILED = (
    "Failed to delete Qdrant vectors for project '{project}': {error}"
)
QDRANT_USING_BUNDLED = (
    "Storing embeddings in the Qdrant the cgr stack runs at {url} (QDRANT_URL is "
    "unset); set QDRANT_DB_PATH to keep them in an embedded store instead"
)
QDRANT_BUNDLED_WANTS_KEY = (
    "The cgr stack's Qdrant at {url} refuses requests without a key, so embeddings "
    "stay in the embedded store at '{path}'. Set QDRANT_URL and QDRANT_API_KEY to "
    "use the stack's Qdrant"
)
QDRANT_BUNDLED_NOT_RUNNING = (
    "The cgr stack's Qdrant container is not running, so embeddings stay in the "
    "embedded store at '{path}'. Run 'cgr daemon up' to store them in the "
    "stack's Qdrant"
)
QDRANT_BUNDLED_OTHER_MEMGRAPH = (
    "The cgr stack's Qdrant at {url} holds the embeddings of the stack's own "
    "Memgraph, and the Memgraph in use, {memgraph}, is not it, so embeddings "
    "stay in the embedded store at '{path}'. Set QDRANT_URL={url} to share the "
    "stack's Qdrant on purpose"
)
QDRANT_BUNDLED_OTHER_GRAPH = (
    "The cgr stack's Qdrant holds the embeddings of the stack's own Memgraph, "
    "and the graph in use is not in Memgraph (GRAPH_BACKEND={backend}), so "
    "embeddings stay in the embedded store at '{path}'. Set QDRANT_URL to the "
    "stack's Qdrant to share it on purpose"
)
QDRANT_BUNDLED_UNVERIFIED = (
    "Could not confirm through Docker Compose that the cgr stack's Qdrant is "
    "running ({detail}), so embeddings stay in the embedded store at '{path}'"
)
QDRANT_BUNDLED_NOT_QDRANT = (
    "The service at {url}, where the cgr stack publishes its Qdrant, does not "
    "identify as Qdrant, so no embeddings are sent to it and they stay in the "
    "embedded store at '{path}'"
)
QDRANT_LOCK_ERROR = (
    "Failed to open embedded Qdrant at '{path}': {error}. The storage folder is "
    "locked by another process; look for the '.lock' sentinel inside it. Embedded "
    "Qdrant allows only one process at a time, so a running MCP server and a CLI "
    "indexing run cannot share it. Set QDRANT_URL to point at a shared Qdrant "
    "server for concurrent access."
)
EMBEDDING_CACHE_HIT = "Embedding cache hit for {count} snippets"
EMBEDDING_CACHE_LOADED = "Loaded embedding cache with {count} entries from {path}"
EMBEDDING_CACHE_SAVE_FAILED = "Failed to save embedding cache to {path}: {error}"
EMBEDDING_CACHE_LOAD_FAILED = "Failed to load embedding cache from {path}: {error}"

# Multimodal attachment logs
MULTIMODAL_ATTACHED = "Attached multimodal content: {path}"
MULTIMODAL_NOT_FOUND = "Multimodal path referenced but not found: {path}"
MULTIMODAL_READ_FAILED = "Failed to read multimodal file '{path}': {error}"

# Protobuf service logs
PROTOBUF_INIT = "ProtobufFileIngestor initialized to write to: {path}"
PROTOBUF_NO_MESSAGE_CLASS = (
    "No Protobuf message class found for label '{label}'. Skipping node."
)
PROTOBUF_NO_ONEOF_MAPPING = (
    "No 'oneof' field mapping found for label '{label}'. Skipping node."
)
PROTOBUF_UNKNOWN_REL_TYPE = (
    "Unknown relationship type '{rel_type}'. Setting to UNSPECIFIED."
)
PROTOBUF_INVALID_REL = (
    "Invalid relationship: source_id={source_id}, target_id={target_id}"
)
PROTOBUF_FLUSH_SUCCESS = "Successfully flushed {nodes} unique nodes and {rels} unique relationships to {path}"
PROTOBUF_FLUSHING = "Flushing data to {path}..."
PROTOBUF_FLUSH_UNCHANGED = "Nothing new since the last write to {path}; not rewriting"

# Provenance manifest logs
CODEC_SCHEMA_MISSING = (
    "Codec schema {path} is missing from this install, so the manifest records "
    "no codec_schema_sha256 and cgr diff-index will refuse this index; "
    "upgrade code-graph-rag"
)

# Parser loader logs
BUILDING_BINDINGS = "Building Python bindings for {lang}..."
BUILD_FAILED = "Failed to build {lang} bindings: stdout={stdout}, stderr={stderr}"
BUILD_SUCCESS = "Successfully built {lang} bindings"
IMPORTING_MODULE = "Attempting to import module: {module}"
LOADED_FROM_SUBMODULE = (
    "Successfully loaded {lang} from submodule bindings using {attr}"
)
NO_LANG_ATTR = (
    "Module {module} imported but has no language attribute. Available: {available}"
)
SUBMODULE_LOAD_FAILED = "Failed to load {lang} from submodule bindings: {error}"
LIB_NOT_AVAILABLE = "Tree-sitter library for {lang} not available."
LOCALS_QUERY_FAILED = "Failed to create locals query for {lang}: {error}"
GRAMMAR_LOADED = "Successfully loaded {lang} grammar."
GRAMMAR_LOAD_FAILED = "Failed to load {lang} grammar: {error}"
PARSERS_LAZY_READY = "Parser registry ready; grammars load on first use."
# Once per sync, after every file was seen: files of a supported language
# indexed as bare File nodes for want of its grammar (issue #2905).
GRAMMARS_MISSING_FILES = (
    "{count} file(s) ({languages}) were indexed as plain File nodes, with no "
    "modules, functions, classes or imports: their tree-sitter grammars are "
    "not installed. Install them, e.g. "
    'pip install "code-graph-rag[treesitter-full]", then sync again.'
)
GRAMMARS_MISSING_LANGUAGE_COUNT = "{language}: {count}"
LANG_LIST_AST_GREP_UNREADABLE = (
    "Cannot read the ast-grep tier's language configs, so its languages are "
    "left out of the list: {error}"
)

# Ignore pattern logs
TRACKED_SOURCE_DIRS_KEPT = (
    "Indexing git-tracked source under default-excluded directory names: {dirs} "
    "(add them to .cgrignore to skip them)"
)
CGRIGNORE_LOADED = (
    "Loaded {exclude_count} exclude and {unignore_count} unignore patterns from {path}"
)
CGRIGNORE_READ_FAILED = "Failed to read {path}: {error}"
CGRIGNORE_LINE_SKIPPED = (
    "Skipping line {line_number} of {path}, which is not a valid ignore "
    "pattern: {error}"
)

CGR_INSTRUCTIONS_LOADED = "Loaded project instructions from {path} ({chars} chars)"
CGR_INSTRUCTIONS_READ_FAILED = "Failed to read project instructions {path}: {error}"
CGR_INSTRUCTIONS_UNAPPROVED = (
    "Skipped {path}: its current content has not been approved. Approve it in an "
    "interactive session (cgr start), or export CGR_TRUST_PROJECT_INSTRUCTIONS=true "
    "(a .env file cannot set it)"
)
CGR_INSTRUCTIONS_STORE_UNREADABLE = (
    "Ignoring unreadable instruction approvals {path}: {error}"
)
CGR_FILE_SKIPPED_SYMLINK = "Skipping symlink {path}: symlinks are not allowed here"
CGR_FILE_SKIPPED_NON_REGULAR = "Skipping non-regular file {path}"
CGR_FILE_SKIPPED_OUTSIDE_REPO = "Skipping {path}: resolves outside repository root"
CGR_FILE_SKIPPED_TOO_LARGE = "Skipping {path}: exceeds the {limit}-byte safety limit"

# File watcher logs
WATCHER_ACTIVE = "File watcher is now active."
WATCHER_DEBOUNCE_ACTIVE = (
    "File watcher active with debouncing (debounce={debounce}s, max_wait={max_wait}s)"
)
CHANGE_DETECTED = "Change detected: {event_type} on {path}. Updating graph."
CHANGE_DEBOUNCING = (
    "Change detected: {event_type} on {name} (debouncing for {debounce}s)"
)
DEBOUNCE_RESET = "Reset debounce timer for {path}"
DEBOUNCE_MAX_WAIT = "Max wait ({max_wait}s) exceeded for {path}, processing now"
DEBOUNCE_SCHEDULED = (
    "Scheduled update for {path} in {debounce}s (max wait: {remaining}s remaining)"
)
DEBOUNCE_PROCESSING = "Processing debounced change: {path}"
DEBOUNCE_NO_EVENT = "No pending event for {path}, skipping"
DEBOUNCE_MAX_WAIT_ADJUSTED = (
    "max_wait ({max_wait}s) is less than debounce ({debounce}s). "
    "Setting max_wait to debounce value."
)
DELETION_QUERY = "Ran deletion query for path: {path}"
EDIT_TX_REJECTED = "Edit transaction {tx} rejected by verification: {why}"
EDIT_TX_APPLIED = "Edit transaction {tx} applied {count} file(s)"
EDIT_TX_RESTORE_FAILED = "Edit transaction could not restore {path}: {error}"
REINGEST_DONE = "Re-ingested {reparsed} file(s) (+{affected} dependent, -{removed} removed) in {ms} ms"
REINGEST_SKIPPED_IGNORED = "Re-ingest skipped path(s) the ignore rules exclude: {paths}"
CHAT_REINGEST_FAILED = (
    "Re-ingesting the chat agent's write failed ({error}); the next write "
    "runs a full sync first"
)
TRUNCATED_SYMBOL_NAME = (
    "{path}: the name {name!r} was extracted from bytes that are not valid "
    "UTF-8; the grammar splits the token at the bad byte, so this symbol is "
    "indexed under a truncated name and its callers will not resolve to it "
    "(issue #1810)"
)
# PEP 263 declarations the reader cannot honour (issue #2445). Each keeps the
# file on its old UTF-8 reading, so the run goes on and says why a non-ASCII
# name may come out damaged.
PY_ENCODING_UNKNOWN = (
    "{path}: the source declares the encoding {codec!r}, which Python does "
    "not know; reading it as UTF-8"
)
PY_ENCODING_UNSUPPORTED = (
    "{path}: the declared encoding {codec!r} is not an ASCII-compatible text "
    "encoding, as PEP 263 requires; reading it as UTF-8"
)
PY_ENCODING_UNDECODABLE = (
    "{path}: the source does not decode as its declared encoding {codec!r} "
    "({error}); reading it as UTF-8"
)
PY_ENCODING_BOM_CONFLICT = (
    "{path}: a UTF-8 byte-order mark overrides the declared encoding "
    "{codec!r}; reading it as UTF-8"
)
CODE_RETRIEVER_DECODE_WARNING = "[CodeRetriever] Could not decode {path}: {error}"
AST_GREP_SKIPPED_UNDECODABLE = "ast-grep skipped undecodable file {path}: {error}"
REINGEST_UNREADABLE = (
    "Re-ingest could not read {path} after classifying it from disk "
    "({error}); it is not reported as re-parsed"
)
TYPE_EDGES_EMITTED = "Emitted {count} RETURNS/ACCEPTS edges from type annotations"
GRAPH_UPDATED = "Graph updated successfully for change in: {name}"
WATCHER_REINGEST_REFUSED = "Re-ingest refused for {path}: {error}"
WATCHER_SYMLINK_IGNORED = "Ignoring a change to symlink {path}: links are not followed"
# A refusal and an abort leave the graph untouched; anything else may have
# deleted the affected subtrees without rebuilding them, so the retained
# updater describes a graph that no longer exists (issue #1681).
WATCHER_REINGEST_FAILED = (
    "Re-ingest FAILED for {path}: {error}. The graph may be partial, so the "
    "next change triggers a full re-index before any scoped update."
)
WATCHER_REBUILD_FAILED = (
    "Re-index after a failed re-ingest also FAILED: {error}. The graph is still "
    "partial; the next change will try again. Run 'cgr start --update-graph' if "
    "this persists."
)
WATCHER_REBUILDING_AFTER_FAILURE = (
    "Re-indexing the whole repository before this change, because the last "
    "re-ingest failed part way through."
)
WATCHER_FULL_RUN_OVER_UNFINISHED_SYNC = (
    "A sync of project {project} did not finish, so its graph may be partial. "
    "Re-indexing the whole repository instead of only what changed."
)
WATCHER_SYNC_UNFINISHED = (
    "A sync of project {project} did not finish, so its graph may be partial. "
    "Re-indexing the whole repository instead of re-ingesting this change."
)
WATCHER_EXPANSION_FAILED = (
    "Could not list the files a directory event covers: {error}. Re-indexing "
    "the whole repository instead."
)
WATCHER_IGNORE_RULES_CHANGED = (
    "Ignore rules changed (.cgrignore, .gitignore or the files git tracks); "
    "re-syncing the graph under the new rules."
)
WATCHER_IGNORE_RULES_SYNC_FAILED = (
    "Re-sync under the new ignore rules FAILED: {error}. The next change "
    "triggers a full re-index first."
)
INITIAL_SCAN = "Performing initial full codebase scan..."
INITIAL_SCAN_DONE = "Initial scan complete. Starting real-time watcher."
WATCHING = "Watching for changes in: {path} (project {project})"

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

# FQN logs
FQN_RESOLVE_FAILED = "Failed to resolve FQN for node at {path}: {error}"
FQN_FIND_FAILED = "Failed to find function by FQN {fqn} in {path}: {error}"
FQN_EXTRACT_FAILED = "Failed to extract function FQNs from {path}: {error}"

# Source extraction logs
SOURCE_FILE_NOT_FOUND = "Source file not found: {path}"
SOURCE_INVALID_RANGE = "Invalid line range: {start}-{end}"
SOURCE_RANGE_EXCEEDS = "Line range {start}-{end} exceeds file length {length} in {path}"
SOURCE_EXTRACT_FAILED = "Failed to extract source from {path}: {error}"
SOURCE_AST_FAILED = "AST extraction failed for {name}: {error}"

# Memgraph logs
MG_SET_WITHOUT_BACKEND = (
    "Memgraph settings are set but GRAPH_BACKEND is not, so cgr is using the "
    "embedded SQLite graph at {path}, now the default engine instead of "
    "Memgraph. A graph indexed into Memgraph is not visible here. To keep "
    "using Memgraph, set GRAPH_BACKEND=memgraph and install "
    "'code-graph-rag[memgraph]'; to keep the embedded graph, set "
    "GRAPH_BACKEND=sqlite. Either one silences this notice."
)
MG_CONNECTING = "Connecting to Memgraph at {host}:{port}..."
MG_CONNECT_FAILED = "Could not connect to Memgraph at {host}:{port}: {error}"
MG_CONNECTED = "Successfully connected to Memgraph."
MG_UNSUPPORTED_VERSION = (
    "Memgraph {version} at {host}:{port} is not supported: cgr needs "
    "{major}.x or later, and a query this server cannot parse fails with a "
    "bare parser error (such as \"mismatched input '|'\" for a generated "
    "query's label alternation). Run `cgr daemon up` to start the supported "
    "server."
)
MG_EXCEPTION = "An exception occurred: {error}. Attempting best-effort flush..."
MG_DELIBERATE_EXIT = (
    "Command ended with {kind} inside the graph connection; closing it normally"
)
MG_INTERRUPTED = "Interrupted. Attempting best-effort flush..."
MG_FLUSH_ERROR = "Failed to flush during cleanup: {error}"
MG_DISCONNECTED = "\nDisconnected from Memgraph."
MG_CYPHER_ERROR = "!!! Cypher Error: {error}"
MG_CYPHER_QUERY = "    Query: {query}"
MG_CYPHER_PARAMS = "    Params: {params}"
MG_BATCH_ERROR = "!!! Batch Cypher Error: {error}"
MG_BATCH_PARAMS_TRUNCATED = "    Params (first 10 of {count}): {params}..."
MG_TRANSIENT_RETRY = (
    "Memgraph reported a conflicting transaction; retrying in {delay:.1f}s "
    "(attempt {attempt} of {attempts}): {error}"
)
MG_CLEANING_DB = "--- Cleaning database... ---"
MG_DB_CLEANED = "--- Database cleaned. ---"
MG_LIST_PROJECTS_FAILED = (
    "Could not list existing projects before --clean: {error}. "
    "Proceeding without the other-project confirmation."
)
MG_DELETING_PROJECT = "--- Deleting project: {project_name} ---"
MG_PROJECT_DELETED = "--- Project {project_name} deleted. ---"
MG_PROJECT_NOT_DELETED = (
    "--- Project {project_name} not deleted: its root no longer matches. ---"
)
MG_ENSURING_CONSTRAINTS = "Ensuring constraints..."
MG_CONSTRAINTS_DONE = "Constraints checked/created."
MG_LEGACY_PURGE = (
    "Purged {count} Folder/File node(s) written by the superseded "
    "relative-path key (issue #897); re-run with --update-graph for "
    "affected projects to rebuild their containment."
)
MG_ENSURING_INDEXES = "Ensuring label-property indexes for MERGE performance..."
MG_INDEXES_DONE = "Indexes checked/created."
MG_NODE_BUFFER_FLUSH = (
    "Node buffer reached batch size ({size}). Performing incremental flush."
)
MG_REL_BUFFER_FLUSH = (
    "Relationship buffer reached batch size ({size}). Performing incremental flush."
)
MG_NO_CONSTRAINT = "No unique constraint defined for label '{label}'. Skipping flush."
MG_MISSING_PROP = (
    "Skipping {label} node missing required '{key}' property (keys: {prop_keys})"
)
MG_NODES_FLUSHED = "Flushed {flushed} of {total} buffered nodes."
MG_NODES_SKIPPED = (
    "Skipped {count} buffered nodes due to missing identifiers or constraints."
)
MG_RELS_FAILED = (
    "Failed to create {count} of {attempted} ({from_label})-[:{rel_type}]->"
    "({to_label}) relationships - an endpoint node did not exist when they "
    "were written"
)
MG_REL_FAILED_ROW = (
    "  Failed {index}: {from_label}.{from_val} -> {to_label}.{to_val} "
    "(missing {missing})"
)
MG_RELS_FAILED_MORE = "  ... and {count} more"
MG_RELS_FAILED_LOOKUP = "Could not look up which {rel_type} rows were lost: {error}"
MG_RELS_FLUSHED = (
    "Flushed {total} relationships ({success} successful, {failed} failed)."
)
MG_FLUSH_START = "--- Flushing all pending writes to database... ---"
MG_FLUSH_COMPLETE = "--- Flushing complete. ---"
MG_PARALLEL_FLUSH_NODES = (
    "Parallel flushing {count} label groups with {workers} workers"
)
MG_PARALLEL_FLUSH_RELS = (
    "Parallel flushing {count} relationship groups with {workers} workers"
)
MG_LABEL_FLUSH_ERROR = "Error flushing label group '{label}': {error}"
MG_REL_FLUSH_ERROR = "Error flushing relationship group '{pattern}': {error}"
MG_NO_CONN_NODES = "No database connection for label '{label}', skipping flush."
MG_NO_CONN_RELS = (
    "No database connection for relationship group '{pattern}', skipping flush."
)
MG_FETCH_QUERY = "Executing fetch query: {query} with params: {params}"
MG_WRITE_QUERY = "Executing write query: {query} with params: {params}"
MG_EXPORTING = "Exporting graph data..."
MG_EXPORTED = "Exported {nodes} nodes and {rels} relationships"

# LLM/Cypher logs
CYPHER_GENERATING = "  [CypherGenerator] Generating query for: '{query}'"
CYPHER_GENERATED = "  [CypherGenerator] Generated Cypher: {query}"
CYPHER_ERROR = "  [CypherGenerator] Error: {error}"

# Tool file logs
TOOL_FILE_READ = "[FileReader] Attempting to read file: {path}"
TOOL_FILE_READ_SUCCESS = "[FileReader] Successfully read text from {path}"
TOOL_FILE_BINARY = "[FileReader] {message}"
TOOL_FILE_WRITE = "[FileWriter] Creating file: {path}"
TOOL_FILE_WRITE_SUCCESS = "[FileWriter] Successfully wrote {chars} characters to {path}"
TOOL_FILE_EDIT = "[FileEditor] Attempting full file replacement: {path}"
TOOL_FILE_EDIT_SUCCESS = "[FileEditor] Successfully replaced entire file: {path}"
TOOL_FILE_EDIT_SURGICAL = (
    "[FileEditor] Attempting surgical block replacement in: {path}"
)
TOOL_FILE_EDIT_SURGICAL_SUCCESS = (
    "[FileEditor] Successfully applied surgical block replacement in: {path}"
)
TOOL_QUERY_RECEIVED = "[Tool:QueryGraph] Received NL query: '{query}'"
TOOL_QUERY_ERROR = "[Tool:QueryGraph] Error during query execution: {error}"
TOOL_QUERY_REPAIRING = (
    "[Tool:QueryGraph] The database rejected the query ({error}); "
    "asking for a corrected one"
)
TOOL_QUERY_TIMEOUT = (
    "[Tool:QueryGraph] Query exceeded {timeout:.1f}s and was cancelled: {query}"
)
TIKTOKEN_UNAVAILABLE = (
    "Cannot load the {encoding} token encoding ({error}); token counts are "
    "estimated from text length. Set TIKTOKEN_CACHE_DIR to a directory "
    "holding the encoding for exact counts offline."
)
QUERY_RESULTS_TRUNCATED = (
    "[Tool:QueryGraph] Results truncated: showing {kept} of {total} rows "
    "({tokens} tokens, limit {max_tokens})"
)
TOOL_SHELL_EXEC = "Executing shell command: {cmd}"
TOOL_SHELL_RETURN = "Return code: {code}"
TOOL_SHELL_STDOUT = "Stdout: {stdout}"
TOOL_SHELL_STDERR = "Stderr: {stderr}"
TOOL_SHELL_KILLED = "Process killed due to timeout."
TOOL_SHELL_ALREADY_TERMINATED = (
    "Process already terminated when timeout kill was attempted."
)
TOOL_SHELL_ERROR = "An error occurred while executing command: {error}"

# Shell timing log
SHELL_TIMING = "'{func}' executed in {time:.2f}ms"

# Generic function timing log
FUNC_TIMING = "{func} completed in {time:.2f}ms"

# File editor logs
EDITOR_NO_PARSER = "No parser available for {path}"
EDITOR_NO_LANG_CONFIG = "No language config found for extension {ext}"
EDITOR_FUNC_NOT_FOUND_AT_LINE = "No function '{name}' found at line {line}"
EDITOR_FUNC_NOT_FOUND_QN = "No function found with qualified name '{name}'"
EDITOR_AMBIGUOUS = (
    "Ambiguous function name '{name}' in {path}. "
    "Found {count} matches: {details}. "
    "Using first match. Consider using qualified name (e.g., 'ClassName.{name}') "
    "or specify line number for precise targeting."
)
EDITOR_FUNC_NOT_IN_FILE = "Function '{name}' not found in {path}."
EDITOR_PATCHES_NOT_CLEAN = "Patches for function '{name}' did not apply cleanly."
EDITOR_NO_CHANGES = "No changes detected after replacement."
EDITOR_REPLACE_SUCCESS = "Successfully replaced function '{name}' in {path}."
EDITOR_PATCH_FAILED = "Some patches failed to apply cleanly to {path}"
EDITOR_PATCH_SUCCESS = "Successfully applied patch to {path}"
EDITOR_PATCH_ERROR = "Error applying patch to {path}: {error}"
EDITOR_FILE_NOT_FOUND = "File not found: {path}"
EDITOR_BLOCK_NOT_FOUND = "Target block not found in {path}"
EDITOR_LOOKING_FOR = "Looking for: {block}"
EDITOR_MULTIPLE_OCCURRENCES = (
    "Target block occurs {count} times in {path}; nothing was replaced"
)
EDITOR_NO_CHANGES_IDENTICAL = (
    "No changes detected - target and replacement are identical"
)
EDITOR_SURGICAL_FAILED = "Surgical patches failed to apply cleanly"
EDITOR_SURGICAL_ERROR = "Error during surgical block replacement: {error}"

# Directory lister logs
DIR_LISTING = "Listing contents of directory: {path}"
DIR_LIST_ERROR = "Error listing directory {path}: {error}"

# Semantic search logs
SEMANTIC_NO_MATCH = "No semantic matches found for query: {query}"
SEMANTIC_FOUND = "Found {count} semantic matches for: {query}"
SEMANTIC_FAILED = "Semantic search failed for query '{query}': {error}"
SEMANTIC_NODE_NOT_FOUND = "No node found with ID: {id}"
SEMANTIC_INVALID_LOCATION = "Missing or invalid source location info for node {id}"
SEMANTIC_STALE_PROJECT_ROOT = (
    "No source for node {id}: project '{project}' was indexed at '{root}', "
    "which no longer exists; re-index the project"
)
SEMANTIC_SOURCE_FAILED = "Failed to get source code for node {id}: {error}"
SEMANTIC_TOOL_SEARCH = "[Tool:SemanticSearch] Searching for: '{query}'"
SEMANTIC_TOOL_SOURCE = "[Tool:GetFunctionSource] Retrieving source for node ID: {id}"

# Code retrieval logs
CODE_RETRIEVER_INIT = "CodeRetriever initialized with root: {root}"
CODE_RETRIEVER_SEARCH = "[CodeRetriever] Searching for: {name}"
CODE_RETRIEVER_ERROR = "[CodeRetriever] Error: {error}"
CODE_TOOL_RETRIEVE = "[Tool:GetCode] Retrieving code for: {name}"

# Tool init logs
FILE_EDITOR_INIT = "FileEditor initialized with root: {root}"
FILE_READER_INIT = "FileReader initialized with root: {root}"
SHELL_COMMANDER_INIT = "ShellCommander initialized with root: {root}"

# Tool error logs
FILE_EDITOR_WARN = "[FileEditor] {msg}"
FILE_EDITOR_ERR = "[FileEditor] {msg}"
FILE_EDITOR_ERR_EDIT = "[FileEditor] Error editing file {path}: {error}"
FILE_READER_ERR = "Error reading file {path}: {error}"

# File writer logs
FILE_WRITER_INIT = "FileWriter initialized with root: {root}"
FILE_WRITER_CREATE = "[FileWriter] Creating file: {path}"
FILE_WRITER_SUCCESS = "[FileWriter] Successfully wrote {chars} characters to {path}"

# Error logs (used with logger.error/warning)
UNEXPECTED = "An unexpected error occurred: {error}"
EXPORT_ERROR = "Export error: {error}"
STATS_ERROR = "Stats error: {error}"
DEADCODE_SCANNING = "Scanning project '{project_name}' for dead code"
DEADCODE_ERROR = "Dead code scan error: {error}"
DUPLICATES_SCANNING = "Scanning project '{project_name}' for duplicated code"
DUPLICATES_ERROR = "Duplicate scan error: {error}"
DUPLICATES_GROUPS_TRUNCATED = (
    "Similar-group enumeration stopped at the cap of {cap} groups; the report "
    "is truncated. Raise --threshold or --min-size to narrow the scan."
)
DUPLICATES_LINKS_TRUNCATED = (
    "A duplicate group has more than {cap} linked member pairs; the report "
    "lists the strongest {cap} of each such group."
)
DUPLICATES_PAIRS_TRUNCATED = (
    "Candidate-pair generation stopped at the budget of {cap} pairs; the "
    "report is truncated. Raise --threshold or --min-size to narrow the scan."
)
INDEXING_FAILED = "Indexing failed"
PATH_NOT_IN_QUESTION = (
    "Could not locate path token in user message for attachment: {path}"
)
FILE_OUTSIDE_ROOT = "Security risk: Attempted to {action} file outside of project root."

# Call processor logs
CALL_PROCESSING_FILE = "Processing calls in cached AST for: {path}"
CALL_PROCESSING_FAILED = "Failed to process calls in {path}: {error}"
# One caller's failure is contained to that caller (issue #3173): a pathological
# function no longer costs the rest of its file every call edge. Both keep a
# prefix the test harness's pass-failure gate watches.
CALLER_CALLS_FAILED = (
    "Failed to process calls in {caller} ({path}); the file's other callers "
    "are kept: {error}"
)
CALLER_LOCAL_TYPES_FAILED = (
    "Failed to infer local types in {caller} ({path}); its calls resolve "
    "untyped: {error}"
)
# Re-reading a file evicted from the bounded AST cache is tolerate-and-continue,
# not a pass failure, and must not borrow the message above: the test harness
# fails a run on that one (issue #1070).
AST_RELOAD_FAILED = "Could not re-read {path} for call attribution: {error}"
CALL_FOUND_NODES = "Found {count} call nodes in {language} for {caller}"
CALL_SKIP_CLASS = "Skipping CALLS edge from {caller} to {call_name} (callee is Class node: {callee_qn})"
CALL_FOUND = (
    "Found call from {caller} to {call_name} (resolved as {callee_type}:{callee_qn})"
)
CALL_NESTED_FOUND = "Found nested call from {caller} to {call_name} (resolved as {callee_type}:{callee_qn})"
CALL_DIRECT_IMPORT = "Direct import resolved: {call_name} -> {qn}"
CALL_TYPE_INFERRED = "Type-inferred object method resolved: {call_name} -> {method_qn} (via {obj}:{var_type})"
CALL_TYPE_INFERRED_INHERITED = (
    "Type-inferred inherited object method resolved: {call_name} -> {method_qn} "
    "(via {obj}:{var_type})"
)
CALL_IMPORT_STATIC = "Import-resolved static call: {call_name} -> {method_qn}"
CALL_OBJECT_METHOD = "Object method resolved: {call_name} -> {method_qn}"
CALL_INSTANCE_ATTR = (
    "Instance-resolved self-attribute call: {call_name} -> {method_qn} "
    "(via {attr_ref}:{var_type})"
)
CALL_INSTANCE_ATTR_INHERITED = (
    "Instance-resolved inherited self-attribute call: {call_name} -> {method_qn} "
    "(via {attr_ref}:{var_type})"
)
CALL_IMPORT_QUALIFIED = "Import-resolved qualified call: {call_name} -> {method_qn}"
CALL_INSTANCE_QUALIFIED = "Instance-resolved qualified call: {call_name} -> {method_qn} (via {class_name}:{var_type})"
CALL_INSTANCE_INHERITED = "Instance-resolved inherited call: {call_name} -> {method_qn} (via {class_name}:{var_type})"
CALL_WILDCARD = "Wildcard-resolved call: {call_name} -> {qn}"
CALL_SAME_MODULE = "Same-module resolution: {call_name} -> {qn}"
CALL_LUA_TABLE_MEMBER = "Lua table-member resolution: {call_name} -> {qn}"
CALL_TRIE_FALLBACK = "Trie-based fallback resolution: {call_name} -> {qn}"
CALL_PACKAGE_MEMBER = "Package-member resolved call: {member} -> {qn}"
CALL_GO_SAME_PACKAGE = "Go same-package resolution: {call_name} -> {qn}"
CALL_UNRESOLVED = "Could not resolve call: {call_name}"
CALL_RUST_OWNER_UNRESOLVED = (
    "No method of the type a Rust call names matches: {call_name}"
)
CALL_EXTERNAL_MODULE_RECEIVER = (
    "Call on external module receiver, no first-party target: {call_name} "
    "(module {target})"
)
CALL_AMBIGUOUS_UNTYPED_RECEIVER = (
    "Untyped receiver with several same-named candidates, not guessed: {call_name}"
)
CALL_CHAINED = (
    "Resolved chained call: {call_name} -> {method_qn} (via {obj_expr}:{obj_type})"
)
CALL_CHAINED_INHERITED = "Resolved chained inherited call: {call_name} -> {method_qn} (via {obj_expr}:{obj_type})"
CALL_SUPER_NO_CONTEXT = "No class context provided for super() call: {call_name}"
CALL_RUST_OUTSIDE_CRATE = (
    "Dropped Rust call into a crate outside the caller's dependencies: "
    "{call_name} -> {qn}"
)
CALL_SUPER_NO_INHERITANCE = "No inheritance info for class {class_qn}"
CALL_SUPER_NO_PARENTS = "No parent classes found for {class_qn}"
CALL_SUPER_RESOLVED = "Resolved super() call: {call_name} -> {method_qn}"
CALL_SUPER_UNRESOLVED = (
    "Could not resolve super() call: {call_name} in parents of {class_qn}"
)
CALL_JAVA_RESOLVED = "Java method call resolved: {call_text} -> {method_qn}"
CALL_UNEXPECTED_PARENT = (
    "Unexpected parent type for node {node}: {parent_type}. Skipping."
)

# Dependency parser logs
DEP_PARSE_ERROR_PYPROJECT = "Error parsing pyproject.toml {path}: {error}"
DEP_PARSE_ERROR_REQUIREMENTS = "Error parsing requirements.txt {path}: {error}"
DEP_PARSE_ERROR_PACKAGE_JSON = "Error parsing package.json {path}: {error}"
DEP_PARSE_ERROR_CARGO = "Error parsing Cargo.toml {path}: {error}"
DEP_PARSE_ERROR_GOMOD = "Error parsing go.mod {path}: {error}"
DEP_PARSE_ERROR_GEMFILE = "Error parsing Gemfile {path}: {error}"
DEP_PARSE_ERROR_COMPOSER = "Error parsing composer.json {path}: {error}"
DEP_PARSE_ERROR_CSPROJ = "Error parsing .csproj {path}: {error}"
DEP_PARSE_ERROR_PUBSPEC = "Error parsing pubspec.yaml {path}: {error}"
DEP_MANIFEST_EMPTY = "Dependency manifest {path} is empty; it declares no dependencies"
DEP_MANIFEST_UNPARSABLE = "Dependency manifest {path} could not be parsed: {error}"
DEP_MANIFESTS_UNPARSABLE = (
    "{count} dependency manifest(s) could not be parsed, so their dependencies "
    "are not in the graph (first: {path}: {error})"
)

# Import processor logs
IMP_TOOL_NOT_AVAILABLE = "External tool '{tool}' not available for stdlib introspection"
IMP_CACHE_LOADED = "Loaded stdlib cache from {path}"
IMP_CACHE_LOAD_ERROR = "Could not load stdlib cache: {error}"
IMP_CACHE_SAVED = "Saved stdlib cache to {path}"
IMP_CACHE_SAVE_ERROR = "Could not save stdlib cache: {error}"
IMP_CACHE_CLEARED = "Cleared stdlib cache from disk"
IMP_CACHE_CLEAR_ERROR = "Could not clear stdlib cache from disk: {error}"
IMP_PARSED_COUNT = "Parsed {count} imports in {module}"
IMP_CREATED_RELATIONSHIP = (
    "  Created IMPORTS relationship: {from_module} -> {to_module} (from {full_name})"
)
IMP_PARSE_FAILED = "Failed to parse imports in {module}: {error}"
RUST_WORKSPACE_MEMBER_UNEXPANDED = (
    "Rust workspace member {pattern!r} could not be expanded, skipped: {error}"
)
IMP_DROPPED_PHANTOM_TARGET = (
    "  Dropped IMPORTS edge to unverifiable internal target: "
    "{from_module} -> {to_module}"
)
IMP_IMPORT = "  Import: {local} -> {full}"
IMP_ALIASED_IMPORT = "  Aliased import: {alias} -> {full}"
IMP_WILDCARD_IMPORT = "  Wildcard import: * -> {module}"
IMP_FROM_IMPORT = "  From import: {local} -> {full}"
IMP_JS_DEFAULT = "JS default import: {name} -> {module}.default"
IMP_JS_NAMED = "JS named import: {local} -> {module}.{name}"
IMP_JS_NAMESPACE = "JS namespace import: {name} -> {module}"
IMP_JS_REQUIRE = "JS require: {var} -> {module}"
IMP_JS_REEXPORT = "JS re-export: {exported} -> {module}.{original}"
IMP_JS_NAMESPACE_REEXPORT = "JS namespace re-export: * -> {module}"
IMP_JAVA_WILDCARD = "Java wildcard import: {path}.*"
IMP_JAVA_STATIC = "Java static import: {name} -> {path}"
IMP_JAVA_IMPORT = "Java import: {name} -> {path}"
IMP_RUST = "Rust import: {name} -> {path}"
IMP_CSHARP = "C# using: {name} -> {path}"
IMP_GO = "Go import: {package} -> {path}"
IMP_GO_MODULE_PATH = "Go module path: {module} -> {path}"
IMP_JS_WORKSPACE_PACKAGE = "JS workspace package: {package} -> {path}"
IMP_DART_PACKAGE = "Dart package: {package} -> {path}"
CONTRACT_OPERATIONS = "Contract operations: {count} declared, {created} artefact links"
CONTRACT_YAML_UNAVAILABLE = (
    "PyYAML is not installed; skipping YAML contract spec {path}"
)
IMP_CPP_INCLUDE = "C++ include: {local} -> {full} (system: {system})"
IMP_CPP_MODULE = "C++20 module import: {local} -> {full}"
IMP_CPP_MODULE_IMPL = "C++20 module implementation: {name}"
IMP_CPP_MODULE_IFACE = "C++20 module interface: {name}"
IMP_CPP_PARTITION = "C++20 module partition import: {partition} -> {full}"
IMP_GENERIC = "Generic import parsing for {language}: {node_type}"
IMP_PY_SOURCE_ROOT = "Python source root: {name} -> {path}"

# Structure processor logs
STRUCT_IDENTIFIED_PACKAGE = "  Identified Package: {package_qn}"
STRUCT_IDENTIFIED_FOLDER = "  Identified Folder: '{relative_root}'"

# ast-grep tier and finding analyzer logs. Without the extra the tier speaks
# up only once it has met a file it would have parsed (issue #2634): a line
# at construction named no file and printed for every repository.
AST_GREP_TIER_UNAVAILABLE = (
    "ast-grep-py is not installed; the ast-grep language tier is disabled"
)
AST_GREP_TIER_FILES_UNPARSED = (
    "{count} file(s) ({languages}) were indexed as plain File nodes, with no "
    "modules, functions, classes or imports: the ast-grep tier parses these "
    "languages and needs the ast-grep extra. Install it, e.g. "
    'uv tool install "code-graph-rag[treesitter-full,ast-grep,semantic]" or '
    'pip install "code-graph-rag[ast-grep]", then sync again.'
)
AST_GREP_TIER_LANGUAGE_COUNT = "{language}: {count}"
AST_GREP_TIER_DISABLED = "ast-grep language tier disabled: {error}"
AST_GREP_PARSE_FAILED = "ast-grep failed to parse {path}: {error}"
AST_GREP_BAD_RULE = "bad ast-grep rule {rule} for {path}: {error}"
AST_GREP_FINDINGS_UNAVAILABLE = (
    "The findings capture group needs the ast-grep extra, which is not "
    "installed; no Pattern, CodeSmell or SecurityIssue nodes are written. "
    'Install it with: pip install "code-graph-rag[ast-grep]"'
)
AST_GREP_FINDINGS_DISABLED = "ast-grep finding analyzer disabled: {error}"

# Class ingest logs
CLASS_CPP_MODULE_INTERFACE = "  Found C++ Module Interface: {qn}"
CLASS_CPP_MODULE_IMPL = "  Found C++ Module Implementation: {qn}"
CLASS_FOUND_INTERFACE = "  Found Interface: {name} (qn: {qn})"
CLASS_FOUND_ENUM = "  Found Enum: {name} (qn: {qn})"
CLASS_FOUND_TYPE = "  Found Type: {name} (qn: {qn})"
CLASS_FOUND_STRUCT = "  Found Struct: {name} (qn: {qn})"
CLASS_FOUND_UNION = "  Found Union: {name} (qn: {qn})"
CLASS_FOUND_TEMPLATE = "  Found Template {node_type}: {name} (qn: {qn})"
CLASS_FOUND_EXPORTED_STRUCT = "  Found Exported Struct: {name} (qn: {qn})"
CLASS_FOUND_EXPORTED_UNION = "  Found Exported Union: {name} (qn: {qn})"
CLASS_FOUND_EXPORTED_TEMPLATE = "  Found Exported Template Class: {name} (qn: {qn})"
CLASS_FOUND_EXPORTED_CLASS = "  Found Exported Class: {name} (qn: {qn})"
CLASS_FOUND_CLASS = "  Found Class: {name} (qn: {qn})"
CLASS_FOUND_INLINE_MODULE = "  Found Inline Module: {name} (qn: {qn})"
CLASS_PASS_4 = "--- Pass 4: Processing Method Override Relationships ---"
CLASS_METHOD_OVERRIDE = "Method override: {method_qn} OVERRIDES {parent_method_qn}"
CLASS_CPP_INHERITANCE = "Found C++ inheritance: {parent_name} -> {parent_qn}"

# Java type inference logs
JAVA_VAR_TYPE_MAP_BUILT = "Built Java variable type map with {count} entries"
JAVA_VAR_TYPE_MAP_FAILED = "Failed to build Java variable type map: {error}"
JAVA_PARAM = "Parameter: {name} -> {type}"
JAVA_VARARGS_PARAM = "Varargs parameter: {name} -> {type}"
JAVA_LOCAL_VAR_INFERRED = "Local variable (inferred): {name} -> {type}"
JAVA_LOCAL_VAR_DECLARED = "Local variable (declared): {name} -> {type}"
JAVA_CLASS_FIELD = "Class field: {name} -> {type}"
JAVA_ASSIGNMENT = "Assignment: {name} -> {type}"
JAVA_NO_METHOD_NAME = "No method name found in call node"
JAVA_RESOLVING_CALL = "Resolving Java method call: method={method}, object={object}"
JAVA_RESOLVING_STATIC = "Resolving static/local method: {method}"
JAVA_FOUND_STATIC = "Found static/local method: {result}"
JAVA_STATIC_NOT_FOUND = "Static/local method not found: {method}"
JAVA_FOUND_STATIC_IMPORT = "Found statically imported method: {result}"
JAVA_STATIC_IMPORT_EXTERNAL = (
    "Statically imported {method} from {classes} is not in the repo: no edge"
)
JAVA_RESOLVING_OBJ_TYPE = "Resolving object type for: {object}"
JAVA_OBJ_TYPE_UNKNOWN = "Could not determine type of object: {object}"
JAVA_OBJ_TYPE_RESOLVED = "Object type resolved to: {type}"
JAVA_FOUND_INSTANCE = "Found instance method: {result}"
JAVA_INSTANCE_NOT_FOUND = "Instance method not found: {type}.{method}"
JAVA_ENHANCED_FOR_VAR = "Enhanced for loop variable: {name} -> {type}"
JAVA_ENHANCED_FOR_VAR_ALT = "Enhanced for loop variable (alt): {name} -> {type}"
JAVA_CATCH_PARAMETER = "Catch parameter: {name} -> {type}"

# JS type inference logs
JS_VAR_DECLARATOR_FOUND = "Found variable declarator: {var_name} in {module_qn}"
JS_VAR_INFERRED = "Inferred JS variable: {var_name} -> {var_type}"
JS_VAR_INFER_FAILED = "Could not infer type for variable: {var_name}"
JS_VAR_TYPE_MAP_BUILT = "Built JS variable type map with {count} variables (found {declarator_count} declarators total)"
JS_INFER_VALUE_NODE = "Inferring type from value node type: {node_type}"
JS_CTOR_LOCALLY_BOUND = (
    "Construction of {class_name} reads a binding of the enclosing callable, "
    "not the module class; left untyped"
)
JS_CALL_EXPR_FUNC_NODE = "Call expression func_node type: {func_type}"
JS_EXTRACTED_METHOD_CALL = "Extracted method call: {method_call}"
JS_TYPE_INFERRED = "JS type inference: {method_call}() returns {inferred_type}"
JS_RETURN_TYPE_INFER_FAILED = "Could not infer return type for {method_call}()"
JS_NO_PATTERN_MATCHED = (
    "No type inference pattern matched for value node type: {node_type}"
)
JS_METHOD_CALL_INVALID = "Method call {method_call} doesn't have 2 parts"
JS_CLASS_RESOLVE_FAILED = (
    "Could not resolve class name {class_name} in module {module_qn}"
)
JS_CLASS_RESOLVED = "Resolved {class_name} to {class_qn}"
JS_LOOKING_FOR_METHOD = "Looking for method {method_qn} in function registry"
JS_METHOD_AST_NOT_FOUND = "Could not find AST node for method {method_qn}"
JS_RETURN_ANALYZED = (
    "Analyzed return statements for {method_qn}, got type: {return_type}"
)
JS_METHOD_RETURN_ERROR = (
    "Error inferring JS method return type for {method_call}: {error}"
)

# Lua type inference logs
LUA_VAR_TYPE_MAP_BUILT = "Built Lua variable type map with {count} variables"
LUA_VAR_INFERRED = "Inferred Lua variable: {var_name} -> {var_type}"
LUA_TYPE_INFERENCE_RETURN = (
    "Lua type inference: {class_name}:{method_name}() returns {class_qn}"
)

# Python type inference logs
PY_BUILD_VAR_MAP_FAILED = "Failed to build local variable type map: {error}"
PY_PARAM_TYPE_INFERRED = "Inferred parameter type: {param} -> {type}"
PY_TYPE_INFER_ATTEMPT = (
    "Attempting to infer type for parameter '{param}' in module '{module}'"
)
PY_AVAILABLE_CLASSES = "Available classes in scope: {classes}"
PY_NAME_MATCH = "Class named by parameter '{param}': {match}"
PY_INSTANCE_VAR_INFERRED = "Inferred instance variable: {attr} -> {type}"
PY_LOOP_VAR_INFERRED = "Inferred loop variable type: {var} -> {type}"
PY_TYPE_SIMPLE = "Inferred type (simple): {var} -> {type}"
PY_TYPE_COMPLEX = "Inferred type (complex): {var} -> {type}"
PY_TYPE_WITH = "Inferred type (with target): {var} -> {type}"
PY_TYPE_INFERRED = "Inferred type: {var} -> {type}"
PY_RECURSION_GUARD = "Recursion guard (method call): skipping {method}"
PY_RECURSION_GUARD_QN = "Recursion guard: skipping {method_qn}"
PY_RESOLVED_METHOD = "Resolved {class_name}.{method_name} to {method_qn}"
PY_INFER_ATTR_FAILED = "Failed to analyze instance variables for {attr}: {error}"
PY_INFER_RETURN_FAILED = "Failed to infer return type for {method}: {error}"
PY_VAR_FROM_CONTEXT = "Found variable type from method context: {var} -> {type}"
PY_VAR_CANNOT_INFER = "Cannot infer type for variable reference: {var}"
PY_NO_CONTAINING_CLASS = "No containing class found for method"
PY_NO_INIT_METHOD = "No __init__ method found in class"
PY_FOUND_INIT = "Found __init__ method, analyzing self assignments..."
PY_FOUND_CLASS_AT_LEVEL = "Found class_definition at level {level}"
PY_SEARCHING_LEVEL = "Level {level}: node type = {node_type}"
PY_NO_CLASS_IN_HIERARCHY = "No class_definition found in parent hierarchy"
PY_SEARCHING_INIT = "Searching for __init__ method in class with {count} children"
PY_CHILD_TYPE = "  Child type: {type}"
PY_NO_CLASS_BODY = "  No class body (block) found"
PY_SEARCHING_BODY = "  Searching in class body with {count} children"
PY_BODY_CHILD = "    Body child type: {type}"
PY_FOUND_METHOD = "      Found method: {name}"
PY_FOUND_INIT_METHOD = "      Found __init__ method!"
PY_INIT_NOT_FOUND = "  No __init__ method found in class body"

# JS/TS ingest logs
JS_PROTOTYPE_INHERITANCE = "Prototype inheritance: {child_qn} INHERITS {parent_qn}"
JS_PROTOTYPE_INHERITANCE_FAILED = "Failed to detect prototype inheritance: {error}"
JS_PROTOTYPE_METHOD_FOUND = "  Found Prototype Method: {method_name} (qn: {method_qn})"
JS_PROTOTYPE_METHOD_DEFINES = "Prototype method: {constructor_qn} DEFINES {method_qn}"
JS_PROTOTYPE_METHODS_FAILED = "Failed to detect prototype methods: {error}"
JS_OBJECT_METHOD_FOUND = "  Found Object Method: {method_name} (qn: {method_qn})"
JS_OBJECT_METHODS_PROCESS_FAILED = "Failed to process object literal methods: {error}"
JS_OBJECT_METHODS_DETECT_FAILED = "Failed to detect object literal methods: {error}"
JS_OBJECT_ARROW_FOUND = (
    "  Found Object Arrow Function: {function_name} (qn: {function_qn})"
)
JS_ASSIGNMENT_ARROW_FOUND = (
    "  Found Assignment Arrow Function: {function_name} (qn: {function_qn})"
)
JS_ASSIGNMENT_FUNC_EXPR_FOUND = (
    "  Found Assignment Function Expression: {function_name} (qn: {function_qn})"
)
JS_ASSIGNMENT_ARROW_QUERY_FAILED = (
    "Failed to process assignment arrow functions query: {error}"
)
JS_ASSIGNMENT_ARROW_DETECT_FAILED = (
    "Failed to detect assignment arrow functions: {error}"
)

# JS/TS module system logs
JS_COMMONJS_DESTRUCTURE_FAILED = (
    "Failed to process CommonJS destructuring pattern: {error}"
)
JS_MISSING_IMPORT_PATTERNS_FAILED = "Failed to detect missing import patterns: {error}"
JS_COMMONJS_VAR_DECLARATOR_FAILED = (
    "Failed to process variable declarator for CommonJS: {error}"
)
JS_COMMONJS_IMPORT_FAILED = "Failed to process CommonJS import {imported_name}: {error}"
JS_MISSING_IMPORT_PATTERN = (
    "Missing pattern: {module_qn} IMPORTS {imported_name} from {resolved_source_module}"
)
JS_COMMONJS_EXPORTS_QUERY_FAILED = "Failed to process CommonJS exports query: {error}"
JS_COMMONJS_EXPORTS_DETECT_FAILED = "Failed to detect CommonJS exports: {error}"
JS_ES6_EXPORTS_QUERY_FAILED = "Failed to process ES6 exports query: {error}"
JS_ES6_EXPORTS_DETECT_FAILED = "Failed to detect ES6 exports: {error}"

# MCP tool logs
MCP_INDEXING_REPO = "[MCP] Indexing repository at: {path}"
MCP_CLEARING_DB = "[MCP] Clearing existing database to avoid conflicts..."
MCP_DB_CLEARED = "[MCP] Database cleared. Starting fresh indexing..."
MCP_CLEARING_PROJECT = "[MCP] Clearing existing data for project '{project_name}'..."
MCP_ERROR_INDEXING = "[MCP] Error indexing repository: {error}"
MCP_LISTING_PROJECTS = "[MCP] Listing all projects..."
MCP_ERROR_LIST_PROJECTS = "[MCP] Error listing projects: {error}"
MCP_DELETING_PROJECT = "[MCP] Deleting project: {project_name}"
MCP_ERROR_DELETE_PROJECT = "[MCP] Error deleting project: {error}"
MCP_WIPING_DATABASE = "[MCP] Wiping entire database!"
MCP_ERROR_WIPE = "[MCP] Error wiping database: {error}"
MCP_QUERY_CODE_GRAPH = "[MCP] query_code_graph: {query}"
MCP_QUERY_RESULTS = "[MCP] Query returned {count} results"
MCP_ERROR_QUERY = "[MCP] Error querying code graph: {error}"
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
MCP_ASK_AGENT = "[MCP] ask_agent: {question}"
MCP_ASK_AGENT_ERROR = "[MCP] Error running ask_agent: {error}"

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
STRANDED_RUNS_RETIRED = (
    "Cleared {count} incomplete-run marker(s) the rebuild of {project} superseded."
)
STRANDED_RUNS_UNREADABLE = (
    "Could not read which earlier runs left project {project} partial "
    "({error}); their markers stay until a later full sync."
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
STRANDED_RUNS_NOT_RETIRED = (
    "The rebuild of {project} finished, but the incomplete-run markers it "
    "superseded could not be cleared: {error}. The graph is complete; the next "
    "full sync clears them."
)
CLI_DELETE_MARKER_NOT_CLEARED = (
    "Project {project} was deleted, but its incomplete-run marker could not be "
    "cleared: {error}. cgr status may list it as interrupted until it is synced "
    "again."
)
CLI_PRUNE_VECTORS_FAILED = "Embedding deletion failed for {project}: {error}"
CLI_DELETE_GLOSS_SWEEP_SKIPPED = (
    "The delete of project {project} failed, and whether it still exists "
    "could not be read: {error}. Its notes (glosses) were not swept."
)
CLI_DELETE_SYNC_MARKER_KEPT = (
    "Project {project} was deleted, but a cgr sync of it may still be running, "
    "so its incomplete-run marker was kept: cgr status lists it as interrupted "
    "until a sync of it completes."
)
CLI_SYNC_STATE_UNREADABLE = (
    "Could not read the graph's projects and sync markers for cgr status: {error}"
)
SYNC_TIME_NOT_RECORDED = (
    "The sync of {project} completed, but its sync time could not be recorded "
    "in the graph: {error}. The next sync records it."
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
# A scoped re-ingest publishes the hash cache stamped with the instant it
# observed (`_reingest_update_hashes`). When that fails it keeps the previous
# cache, unless the cache alone owed a skipped EXPOSES cleanup; these name
# that removal, distinct from the atomic publish's own temporary-file cleanup
# below. The publish logs its own cause first.
REINGEST_CACHE_PUBLISH_FAILED = (
    "Could not publish {path} stamped with the observed instant; removing it so "
    "the next run rebuilds rather than trusting a cache that does not record the "
    "EXPOSES cleanup this re-ingest owes"
)
REINGEST_CACHE_PUBLISH_CLEANUP_FAILED = (
    "Could not remove {path} after its publish failed ({error}); it still marks "
    "every file confirmed, so the next run may treat the project as in sync and "
    "skip the EXPOSES cleanup this re-ingest owes. Delete it by hand, or re-run "
    "once the path is writable"
)
CACHE_STAMP_CLEANUP_FAILED = (
    "Could not remove the temporary cache file {path} ({error}); it is inert, since "
    "nothing reads a .tmp path, but it can be deleted by hand"
)
PERIODIC_FLUSH = "Periodic flush after {count} files processed"
INCREMENTAL_SKIPPED = "Skipped {count} unchanged files"
INCREMENTAL_CHANGED = "Re-indexing {count} changed files"
INCREMENTAL_AFFECTED_CALLERS = (
    "Re-parsing {count} dependent caller file(s) of re-indexed targets"
)
INCREMENTAL_INTERFACE_KEPT = (
    "Kept the edges of {count} dependent caller file(s): nothing they resolve "
    "against changed"
)
INTERFACE_FINGERPRINTS_UNREAD = (
    "Could not read the stored interface fingerprints; every dependent caller "
    "is re-parsed."
)
INTERFACE_BOUNDARY_UNREAD = (
    "Could not read the edges between re-indexed files and their callers; "
    "every dependent caller is re-parsed."
)
INTERFACE_FLOW_SOURCES_UNREAD = (
    "Could not read which re-indexed files invoke callables other files pass "
    "in; every dependent caller is re-parsed."
)
INCREMENTAL_DELETED = "Removed state for {count} deleted files"
PRIOR_FLOWS_UNREAD = "Could not read the prior resource flows of {path}: {error}"
DEPENDENCIES_RESYNC = (
    "A dependency manifest changed; rebuilding the external dependencies of "
    "'{project}' from every manifest"
)
REINGEST_MODULE_PATHS_UNKNOWN = (
    "Re-ingest aborted: the graph's module paths could not be read, so the "
    "module qns already taken are unknown"
)
REINGEST_CONTAINER_KIND_UNKNOWN = (
    "Re-ingest aborted: a directory's recorded container kind could not be "
    "read, so whether it is new or has diverged from disk is unknown"
)
INCREMENTAL_FRONTEND_RERUN_FAILED = (
    "Frontend re-run failed; its files are rebuilt with tree-sitter and the "
    "error is raised after the changed files: {error}"
)
INCREMENTAL_FILE_FAILED = (
    "Failed to index {path}; the remaining changed files are still rebuilt "
    "before the error is raised: {error}"
)
INCREMENTAL_FORCE = "Force mode enabled, bypassing hash cache"
HASH_CACHE_ORPHANED = (
    "Hash cache exists but project '{project}' has no modules in the graph; "
    "the database was likely wiped since the last sync. Discarding the cache "
    "and rebuilding fully."
)
MG_PROJECT_ROOT_READ_FAILED = (
    "Could not read which repository the project was indexed from: {error}"
)
PROJECT_OWNER_REPLACED = (
    "Project '{project_name}' indexed {root}; --yes given, replacing it with "
    "this repository."
)
PROJECT_CLAIM_RELEASE_FAILED = (
    "Could not release the claim on project '{project_name}' that this failed "
    "sync made: {error}. Another repository syncing under that name will "
    "need --yes."
)
HASH_CACHE_OTHER_ROOT = (
    "Project '{project}' in the graph was last indexed from {root}, not this "
    "repository; discarding the hash cache and rebuilding fully."
)
PREVIOUS_SYNC_UNFINISHED = (
    "The previous sync of '{project}' did not finish; re-indexing the whole repository."
)
HASH_CACHE_DISCARD_FAILED = (
    "Could not discard the orphaned cache file {path} ({error}); this run "
    "ignores it and rebuilds fully, so nothing is lost, but the stale file is "
    "still on disk and EVERY later run pays the same full rebuild until it "
    "goes. Delete it by hand, or re-run once the path is writable"
)
PARSER_FINGERPRINT_SAVE_FAILED = "Failed to save parser fingerprint to {path}: {error}"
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

GLOSS_PRUNE_FAILED = (
    "Could not sweep orphaned glosses: {error}. The project delete itself "
    "succeeded; the orphans are unreachable rather than wrong, and the next "
    "deliberate project delete sweeps them."
)

REHYDRATE_QUERY_FAILED = (
    "Could not read persisted definitions from the graph; continuing with "
    "only this run's freshly parsed registry."
)
SEED_PRUNE_NO_VERDICT = (
    "Could not read module paths from the graph; keeping every seeded module "
    "qn rather than treating an unreadable graph as an empty one."
)
CSHARP_TYPE_LOCATIONS_REHYDRATED = (
    "Rehydrated {count} C# type location(s) from the graph for the partial join"
)
GO_TYPE_LOCATIONS_REHYDRATED = (
    "Rehydrated {count} Go type location(s) from the persisted graph"
)
FUNCTION_LOCATIONS_REHYDRATED = (
    "Rehydrated {count} function location(s) from the persisted graph"
)
ROUTE_HANDLER_STARTS_UNREADABLE = (
    "Could not read inline route handler positions from the graph; those "
    "routes are exposed by their registering function or module this run."
)
INBOUND_CAPTURE_FAILED = (
    "Could not read inbound edges from the graph; this full rebuild re-parses "
    "every caller, so source-derived edges are re-resolved, and Gloss notes "
    "are re-attached to their symbols by recorded name at the end of the run."
)
GLOSS_REANCHOR_FAILED = (
    "Could not re-attach Gloss notes to their symbols after the sync: {error}. "
    "Unattached notes are re-attached by the next run."
)
# Trace-derived CALLS edges carried across a re-parse (issue #2429).
TRACE_EDGES_CARRIED = "Kept {carried} trace-derived CALLS edge(s) across the re-parse"
TRACE_EDGES_OUTDATED = (
    "Kept {carried} trace-derived CALLS edge(s) across the re-parse; "
    "{stale} newly marked dynamic_stale (an endpoint's definition changed) and "
    "{dropped} dropped (an endpoint no longer exists). Re-run the trace and "
    "`cgr trace ingest` it to refresh them."
)
TRACE_CARRY_CAPTURE_FAILED = (
    "Could not read trace-derived CALLS edges before the re-parse; this full "
    "rebuild continues without them. Re-ingest the trace to restore them."
)
TRACE_CARRY_FAILED = (
    "Could not re-apply {count} trace-derived CALLS edge(s) after the "
    "re-parse: {error}. Re-ingest the trace to restore them."
)

# Orphan pruning logs
PRUNE_START = "--- Pruning orphan nodes from graph ---"
PRUNE_SKIPPED_REGISTRY_UNREAD = (
    "Project registry unreadable; left {count} qualified-name rows unpruned so "
    "a project whose name extends this one keeps its nodes. The next healthy "
    "run prunes them."
)
PRUNE_PENDING_NOT_UPDATED = "Orphan-prune pending marker not updated"
EXPOSES_CLEANUP_MARKER_NOT_UPDATED = "EXPOSES cleanup marker not updated"
EXPOSES_CLEANUP_NOT_RECORDED = (
    "Could not record a skipped EXPOSES cleanup in {path} ({error}). This run "
    "keeps no directory-mtime map instead, so the next run cannot treat the "
    "project as in sync and retries the cleanup."
)
EXPOSES_CLEANUP_SNAPSHOT_KEPT = (
    "Could not remove {path} ({error}). The hash cache marks every file "
    "unconfirmed instead, so the next run re-parses the project and retries "
    "the cleanup. If the cache cannot be written either, that run may treat "
    "the project as in sync: delete the file by hand, or re-run once the path "
    "is writable."
)
PRUNE_QUERY_FAILED = "Could not read {label} paths from the graph; skipping its prune."
PRUNE_FOUND = "Found {count} orphan {label} nodes to remove"
PRUNE_DELETING = "Pruning orphan {label}: {path}"
PRUNE_LEGACY_IDENTITIES = "Swept {count} legacy target-resolved File record(s)"
PRUNE_COMPLETE = "Pruning complete. Removed {count} orphan nodes."
PRUNE_SKIP = "No orphan nodes found. Graph is clean."
# Distinct from PRUNE_SKIP: the prune did not run, which is not the
# same claim as running and finding nothing (issue #1756).
PRUNE_SKIPPED_SINGLE_FILE = (
    "Single-file run: skipping the orphan prune, which can only speak "
    "for a full project walk."
)
# A single-file run updates an existing hash cache but never creates one:
# the cache marks a project root (#1775), so one created in a subdirectory
# would root every later single-file run below it there.
HASH_CACHE_SKIPPED_SINGLE_FILE = (
    "Single-file run: not creating a hash cache at {path}, which would "
    "mark that directory as a project root."
)
FILE_HASH_UNCHANGED = "File unchanged (hash match): {path}"
FILE_HASH_CHANGED = "File changed (hash mismatch): {path}"
FILE_HASH_NEW = "New file detected: {path}"
FILE_UNREADABLE = "Skipping unreadable file (removed or not readable): {path} ({error})"
INCREMENTAL_UNREADABLE = "Skipped {count} unreadable files (removed or not readable)"
INCREMENTAL_UNREADABLE_RETRY = (
    "{count} unreadable file(s) are marked in the cache, so the next update "
    "retries them whatever their directories' mtimes say"
)
# Symlinks are never followed by a repository walk (issue #2451).
SYMLINK_SKIPPED_OUTSIDE = (
    "Skipping symlink {path}: its target {target} is outside the repository "
    "and is never read"
)
SYMLINK_SKIPPED_INSIDE = (
    "Skipping symlink {path}: its target {target} is in the repository and is "
    "indexed only under its own path"
)
SYMLINKS_SKIPPED = (
    "Skipped {count} symlink(s): links are not followed, so a target outside "
    "the repository is never read and one inside it is indexed only under its "
    "own path (each is logged at DEBUG)"
)
# Nor is a pipe, socket or device, which reading could block on for good
# (issue #3721), or a name that is not valid UTF-8, which the graph cannot
# store (issue #3722). Each list is one warning per run.
SPECIAL_FILES_SKIPPED = (
    "Skipped {count} special file(s) (named pipes, sockets or devices), which "
    "are never opened: {paths}"
)
UNDECODABLE_NAMES_SKIPPED = (
    "Skipped {count} path(s) whose names are not valid UTF-8, which the graph "
    "cannot store: {paths}"
)
# The Rust engine's frame (engine_frame.py): only module names stay compared
# beside Python until phase 3; the other frame parts run in Rust directly
# (#3766).
ENGINE_FRAME_UNAVAILABLE = (
    "The Rust engine's frame is unavailable; rebuild or reinstall cgr-graph-rs"
)
ENGINE_FRAME_MODULES_DIFFER = (
    "The Rust engine's module names for {repo} differ from Python's, first at "
    "{first}; this run uses Python's"
)

# Exclude prompt logs
EXCLUDE_INVALID_INDEX = "Invalid index: {index} (out of range)"
EXCLUDE_INVALID_INPUT = "Invalid input: '{input}' (expected number)"

# Model switching logs
MODEL_SWITCHED = "Model switched to: {model}"
MODEL_SWITCH_FAILED = "Failed to switch model: {error}"
MODEL_CURRENT = "Current model: {model}"

# Progress bar logs
PROGRESS_INDEXING_LABEL = "[bold blue]Indexing files..."
PROGRESS_FILES_PROCESSED = "{count} processed"

# Capture selection logs
CAPTURE_UNKNOWN_TOKEN = "Ignoring unknown capture token: {token}"
CAPTURE_GROUP_ALREADY_ON = (
    "Capture group '{group}' adds nothing: it is already captured. A group is "
    "added to the defaults; use `--capture none --capture {group}` to capture "
    "only it, or `-GROUP` to drop a group."
)
CAPTURE_DEPENDENCY_GAP = (
    "Capture selection keeps {rel} but its usual companion {missing} is disabled; "
    "obeying as requested (edges may be incomplete)"
)
CAPTURE_RESOLVED = "Capture enabled: {rels}"

# Index engine selection logs. Rust asked for by name is warned about, once per
# process; asked through a default it is only noted, since a `.env` that works
# on one build must not warn on another.
GO_ENGINE_HANDED_BACK = (
    "The Rust engine's Go index replaced Python's: {modules} modules, "
    "{definitions} definitions"
)
GO_ENGINE_CALLED = (
    "The Rust engine's Go call pass replaced Python's: {files} files, "
    "{relationships} relationships"
)
GO_ENGINE_LINKED = (
    "The Rust engine's Go interface link replaced Python's: {relationships} "
    "relationships, {interfaces} interfaces"
)
GO_ENGINE_DEFINITIONS_WRITTEN = (
    "The Rust engine's Go definition rows replaced Python's: {files} files, "
    "{nodes} definitions, {relationships} relationships"
)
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
GO_ENGINE_ROWS_SOURCE_CHANGED = (
    "The Rust engine could not read {count} Go file(s) as pass 2 parsed them "
    "(changed or unreadable in between): every Go file keeps pass 2's "
    "definition rows, and the next update reads them again"
)
INDEX_ENGINE_NOT_ON_RUST = (
    "CGR_INDEX_ENGINE asks for {language} on Rust, which this build cannot "
    "index it on; {language} indexes on Python"
)
INDEX_ENGINE_DEFAULT_NOT_ON_RUST = (
    "Index engine: this build cannot index {languages} on Rust, so they index on Python"
)

WEB_SEARCH_QUERY = "Web search ({provider}): query {digest}"
WEB_SEARCH_HTTP_ERROR = "Web search returned HTTP {status} for query {digest}"
WEB_SEARCH_ERROR = "Web search failed for query {digest}: {error}"
WEB_SEARCH_BAD_SHAPE = (
    "Web search returned an unexpected payload shape for query {digest}"
)
WEB_SEARCH_KEYLESS_FALLBACK = (
    "Web search provider '{provider}' has no API key set; using duckduckgo"
)
WEB_SEARCH_UNKNOWN_PROVIDER = (
    "Unknown web search provider '{provider}'; using duckduckgo"
)
WEB_SEARCH_TAINTED_REFUSED = (
    "Web search refused query {digest}: verbatim repository content"
)
RESEARCH_TAINTED_REFUSED = (
    "Research refused query {digest}: verbatim repository content"
)
RESEARCH_DELEGATED = "Research sub-agent: query {digest}"
RESEARCH_FAILED = "Research sub-agent failed for query {digest}: {error}"
PY_FRONTEND_RUNNING = "Jedi Python frontend: resolving semantic call facts"
PY_FRONTEND_UNAVAILABLE = (
    "PYTHON_FRONTEND=jedi but jedi is not installed (python-semantics extra); "
    "using heuristics"
)
PY_FRONTEND_FACTS = (
    "Jedi facts: {calls} resolved call sites, {externals} external sites"
)
PY_FRONTEND_BUDGET_DEGRADED = (
    "Jedi budget exceeded in {count} file(s); those fall back to heuristics"
)
PY_FRONTEND_FAILED = "Jedi Python frontend failed ({error}); using heuristics"
GENERATED_SOURCES_REGISTERED = (
    "Indexing {count} annotation-processor generated source root(s)"
)
DELOMBOK_RUN_FAILED = "delombok run failed ({error}); parsing raw source"
DELOMBOK_OVERLAY_BUILT = "Delombok overlay covers {count} Lombok-affected file(s)"
FINGERPRINT_DIST_UNREADABLE = (
    "Skipping a distribution whose metadata could not be read while computing "
    "the parser fingerprint"
)
FINGERPRINT_TOOL_UNANSWERED = (
    "{tool} could not be asked for its version (timed out, or not started for "
    "want of a resource), twice; the parser fingerprint treats its version as "
    "unchanged"
)
JAVA_FRONTEND_RUNNING = "javac frontend: attributing Java sources"
JAVA_FRONTEND_BUILD_FAILED = (
    "javac frontend tool build failed ({stderr}); using tree-sitter"
)
JAVA_FRONTEND_RUN_FAILED = "javac frontend did not finish ({error}); using tree-sitter"
JAVA_FRONTEND_PARSE_FAILED = (
    "javac frontend emitted unreadable output (stdout={stdout}, stderr={stderr})"
)
JAVA_FRONTEND_UNAVAILABLE = (
    "JAVA_FRONTEND is set to javac but no working JDK was found; using tree-sitter"
)
JAVA_FRONTEND_FACTS = (
    "javac facts: {calls} resolved call sites, {externals} external sites"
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

# Sync lock (issue #2441)
SYNC_LOCK_WAITING = "Waiting for the running sync of {repo} ({holder}) to finish"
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
CHECKOUT_STATE_LEGACY_LEFT = "Could not remove {legacy} from the working tree: {error}"
CHECKOUT_STATE_HISTORY_MERGED = (
    "Added {count} edit history entries an older cgr recorded in {legacy} to {target}"
)
CHECKOUT_STATE_HISTORY_PENDING = (
    "Cannot add the edits an older cgr recorded in {legacy} to {target} "
    "({reason}). Edits of this checkout wait for them, so that undo keeps "
    "their order: fix the cause, or remove {legacy} if those edits need no undo."
)
CHECKOUT_STATE_HISTORY_NOT_CGRS = "{target} is not an edit history cgr wrote"
CHECKOUT_STATE_TREE_LOCK_UNAVAILABLE = (
    "Cannot take the edit lock an older cgr left at {path} ({error}). Edits of "
    "this checkout wait for it, so as never to run beside that cgr: fix the "
    "cause, or remove {path} once no older cgr runs against the checkout."
)
CHECKOUT_STATE_HISTORY_DROPPED = (
    "Removed {legacy} from the working tree: it is not an edit history cgr wrote"
)
# The embedded graph's Rust extension (embedded_graph/native.py).
EG_NATIVE_WRITE_FAILED = (
    "The Rust extension could not write a batch ({error}); the engine writes it"
)
# The Rust extension's tree walks (parsers/native_trees.py).
NATIVE_TREES_UNAVAILABLE = (
    "Rust tree walks unavailable ({error}); Python walks the trees"
)
NATIVE_TREES_DISAGREE = (
    "The Rust tree walks read the probe tree differently from py-tree-sitter "
    "({check}, at a {node_type} node); Python walks the trees"
)
