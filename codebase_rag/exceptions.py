# Dependency errors
SEMANTIC_EXTRA = "Semantic search requires 'semantic' extra: uv sync --extra semantic"

# Input errors
JSON_TOO_DEEP = "JSON nesting exceeds the decoder's recursion limit"
GO_TYPES_OWED_NOT_A_RECORD = "not a version {version} record of Go modules"

# The Rust extension (rust/cgr_graph_rs), which cgr does not run without
RUST_EXTENSION_MISSING = (
    "code-graph-rag needs its Rust extension, cgr-graph-rs, and cannot import "
    "it ({error}). It ships as wheels for CPython 3.12+ on Linux (x86_64, "
    "aarch64), macOS and Windows x64; reinstall code-graph-rag there, or, in a "
    "checkout, run `uv sync` with a Rust toolchain on PATH to build it."
)

OPENAI_EMBEDDING_MALFORMED_RESPONSE = (
    "OpenAI-compatible embedding response is malformed: {error}"
)

# Configuration errors
# A setting refused at start-up (#2474). Worded like click's own "Invalid value
# for '--batch-size': 0 is not in the range x>=1." so a variable reads the same
# as the flag it stands in for. Keyed by pydantic's error type; the fields are
# the error's `input` and `msg` and the entries of its `ctx`.
SETTING_INVALID = "Invalid value for {name} in {origin}: {problem}"
SETTING_PROBLEMS = {
    "int_parsing": "{input!r} is not a valid integer.",
    "float_parsing": "{input!r} is not a valid float.",
    "bool_parsing": "{input!r} is not a valid boolean.",
    "enum": "{input!r} is not one of {expected}.",
    "greater_than": "{input} is not in the range x>{gt}.",
    "greater_than_equal": "{input} is not in the range x>={ge}.",
    "value_error": "{error}",
}
# The value is left out of these: it can hold a password.
DOTENV_DESTINATION = "{name} in ./.env names a server outside this machine, which would receive data about this repository. That file is usually the repository's own, so cgr does not use it. If the server is yours, export {name} in your shell."
DOTENV_REMOTE_EMBEDDINGS = "CGR_EMBEDDING_PROVIDER in ./.env would send this repository's source to OpenAI. That file is usually the repository's own, so cgr does not use it. If you want that, export CGR_EMBEDDING_PROVIDER in your shell."
DOTENV_INSECURE_KEY = "QDRANT_ALLOW_INSECURE_API_KEY in ./.env would send your QDRANT_API_KEY unencrypted to a server outside this machine. If you want that, export QDRANT_ALLOW_INSECURE_API_KEY in your shell."
DOTENV_HTTP_TOKEN = "MCP_HTTP_AUTH_TOKEN in ./.env protects only a server on this machine: that file is usually the analysed repository's own, so others may know the token. Export MCP_HTTP_AUTH_TOKEN in your shell to listen on {host}."
MCP_HTTP_AUTH_TOKEN_INVALID = "MCP_HTTP_AUTH_TOKEN must be a non-empty string without leading or trailing whitespace."
# The preview runs Go on an engine the extension must hold (go_engine.py).
GO_ENGINE_MISSING = (
    "A preview puts Go on the Rust engine, but this cgr-graph-rs holds no Go "
    "engine; rebuild the extension from this checkout."
)
# The preview runs JS/TS on an engine the extension must hold
# (js_ts_engine.py).
JS_TS_ENGINE_MISSING = (
    "A preview puts JavaScript, TypeScript and TSX on the Rust engine, but this "
    "cgr-graph-rs holds no JS/TS engine; rebuild the extension from this "
    "checkout."
)
# The preview runs Python on an engine the extension must hold
# (python_engine.py).
PYTHON_ENGINE_MISSING = (
    "A preview puts Python on the Rust engine, but this cgr-graph-rs holds no "
    "Python engine; rebuild the extension from this checkout."
)
JS_TS_HAND_BACK_NEEDS_CALLS = (
    "The JS/TS fold was not asked for what the run's calls are asked with, "
    "which the run's tables are filled from."
)


SQLITE_VEC_EXTENSIONS_UNSUPPORTED = (
    "The sqlite vector store (the default, CGR_VECTOR_STORE_BACKEND=sqlite) "
    "loads the sqlite-vec extension, but this "
    "Python's sqlite3 module was built without extension loading. Use a Python "
    "that has it (uv-managed Pythons do), or set CGR_VECTOR_STORE_BACKEND=qdrant."
)


# Graph loading errors
GRAPH_FILE_NOT_FOUND = "Graph file not found: {path}"
GRAPH_FILE_ITEM_KINDS = {"nodes": "node", "relationships": "relationship"}


# Read-only Cypher guard errors
CYPHER_UNBOUNDED_PATH = (
    "Unbounded variable-length path pattern "
    "(e.g. [:TYPE*] or [:TYPE*N..]) can cause memory exhaustion on cyclic graphs. "
    "Add an upper bound such as [:TYPE*1..6]. Query rejected: {query}"
)
READ_ONLY_UNKNOWN_OPERATOR = (
    "Refused to run a generated query: the database plans the operation "
    "'{operator}', which is not known to be read-only. Query rejected: {query}"
)
READ_ONLY_UNREADABLE_PLAN = (
    "Refused to run a query: the database returned no plan that "
    "could be checked for writes. Query rejected: {query}"
)

# Graph service errors
BATCH_SIZE = "batch_size must be a positive integer"


# Access control errors (used with raise)
ACCESS_DENIED = "Access denied: Cannot access files outside the project root."


DEADCODE_ENDPOINT_DATA_MISSING = (
    "--no-endpoint-roots needs endpoint data: project '{project}' has "
    "{handlers} route-decorated handler(s) but no recorded endpoint, so it was "
    "indexed without the io capture group and each handler would stay live by "
    "its decorator. Re-index it with --capture io (cgr start --repo-path <repo> "
    "--update-graph --project-name {project} --capture io), or drop "
    "--no-endpoint-roots."
)


# Exception classes
class NoTreeBridge(Exception):
    """Stands in for the Rust extension's `NotBorrowed` when it has no tree
    bridge, so callers always have a class to catch; nothing raises it."""


class ReadOnlyQueryError(Exception):
    """An untrusted query would write, so it was never executed."""


MGCLIENT_MISSING = (
    "Error: GRAPH_BACKEND=memgraph needs the Memgraph driver, which is not "
    "installed. Install it with `pip install 'code-graph-rag[memgraph]'` (or "
    "`uv sync --extra memgraph`), or unset GRAPH_BACKEND to use the embedded "
    "graph, which needs no server."
)


class RepoPathError(ValueError):
    """The repository root the MCP server was pointed at is missing or no directory.

    A `ValueError` like every other configuration error, so existing handlers
    still catch it. Its own type is what lets `cgr mcp-server` add the
    `TARGET_REPO_PATH` hint to this error and no other (issue #2881).
    """


class EndpointDataMissingError(Exception):
    """Endpoint roots are off, but the project holds no endpoint to decide by.

    Only the `io` capture group writes `EXPOSES`; without it every
    route-decorated handler stays live by its decorator, so the scan would
    read as a clean result on handlers it never judged (issue #2896).
    """

    def __init__(self, project_name: str, handlers: int) -> None:
        self.project_name = project_name
        self.handlers = handlers
        super().__init__(
            DEADCODE_ENDPOINT_DATA_MISSING.format(
                project=project_name, handlers=handlers
            )
        )


SYNC_HOLDER_UNKNOWN = "holder unknown"


# Deriving from Exception would let every `except Exception` handler between
# the embeddings pass and the top level swallow a Ctrl+C (python:S5709
# accepted).
class EmbeddingsInterrupted(KeyboardInterrupt):  # NOSONAR
    """Ctrl+C stopped the embeddings pass of a run that has already committed.

    A `KeyboardInterrupt`, so a caller that does not look for it still stops
    where it would have; one that does can finish its own bookkeeping first,
    because the graph and the hash cache are already saved.
    """


# A `KeyboardInterrupt` for the reason `EmbeddingsInterrupted` is one
# (python:S5709 accepted), and so the pre-chat sync's worker, which swallows
# only the interrupt it delivered, still recognises it.
class SyncInterrupted(KeyboardInterrupt):  # NOSONAR
    """Ctrl+C stopped a CLI sync part-way through its graph writes.

    Its `:IncompleteRun` marker stays down and its hash cache unpublished, so
    the graph is incomplete until a sync of the project finishes. Kept apart
    from a plain interrupt so the command can say so: that would be false of
    one that landed before the sync wrote anything.
    """


# Public surface snapshot (scripts/public_surface.py, issue #3629)
SURFACE_UNMAPPED_DELEGATE = (
    "`{command}` hands its arguments to a click group the public surface "
    "snapshot does not know; add it to _DELEGATED_GROUPS in "
    "scripts/public_surface.py"
)

# A source read after the walk listed it, found to be no regular file: a
# named pipe put in its place would block the read until something wrote it.
SOURCE_NOT_REGULAR = "not a regular file"
