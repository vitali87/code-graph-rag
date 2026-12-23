# Health-check statuses and messages.

HEALTH_CHECK_DOCKER_NOT_RUNNING = "Docker daemon is not running"
HEALTH_CHECK_DOCKER_EXIT_CODE = "Non-zero exit code"

HEALTH_CHECK_GRAPH_FAILED = "{engine} connection failed"
HEALTH_CHECK_MEMGRAPH_QUERY = "RETURN 1 AS test;"
# cgr ships against the Memgraph 3.x `cgr daemon up` pins. 2.x parses less
# Cypher: cgr's own queries test labels in WHERE, but the generated ones still
# use the label alternation (`MATCH (n:A|B)`) 2.x rejects (issue #2906).
MEMGRAPH_MIN_MAJOR_VERSION = 3
CYPHER_SHOW_VERSION = "SHOW VERSION"

# Display names for the engines the ingestor can talk to.
HEALTH_ENGINE_NAMES = {
    "memgraph": "Memgraph",
    "arcadedb": "ArcadeDB",
    "neo4j": "Neo4j",
    "sqlite": "Embedded graph (SQLite)",
}

HEALTH_CHECK_GRAPH_INTEGRITY_FAILED = "Graph structural integrity violations"
HEALTH_CHECK_GRAPH_INTEGRITY_SEPARATOR = "; "

HEALTH_CHECK_MODEL_MISCONFIGURED = "{role} model not configured"
HEALTH_CHECK_MODEL_MISCONFIGURED_MSG = "Provider and model must be set together"
HEALTH_MODEL_ROLE_NAMES = {"orchestrator": "Orchestrator", "cypher": "Cypher"}

# Pass/fail marks, shared by every table that prints one: `cgr doctor`
# (#1910) and the query result table (#1914) both reach the terminal's
# codec through these names, and they are defined here ONCE so the two
# cannot drift into different alphabets.
#
# Rich swaps box-drawing characters for ASCII on a stream that cannot
# encode them but leaves CELL TEXT alone, so a glyph written into a cell
# arrives at the codec unchanged and a code page that lacks it raises
# UnicodeEncodeError instead of printing. Both reports came from a CP950
# Windows terminal, where `✓` failed before a single row was shown.
#
# The ASCII pair is four characters wide so a column of mixed marks stays
# aligned. Do not redefine these in another constants module: `constants/
# __init__.py` star-imports every submodule, so a second definition is
# silently shadowed by import order rather than flagged as a conflict.
HEALTH_MARK_PASS = "✓"
HEALTH_MARK_FAIL = "✗"
HEALTH_MARK_PASS_ASCII = "PASS"
HEALTH_MARK_FAIL_ASCII = "FAIL"

# Tree-sitter grammars (issue #2905): the base package ships Python's only.
HEALTH_CHECK_GRAMMARS_INSTALLED = "Tree-sitter grammars installed ({count})"
HEALTH_CHECK_GRAMMARS_MISSING = "Tree-sitter grammars missing ({missing} of {count})"
HEALTH_CHECK_GRAMMARS_MISSING_MSG = "Files in these languages index as bare File nodes"
HEALTH_CHECK_GRAMMARS_MISSING_ERROR = (
    "not installed: {languages}. Install them with "
    'pip install "code-graph-rag[treesitter-full]"'
)
HEALTH_CHECK_GRAMMARS_LIST_SEPARATOR = ", "
HEALTH_CHECK_TOOL_NOT_INSTALLED = "{tool_name} is not installed"
HEALTH_CHECK_TOOL_NOT_IN_PATH_MSG = "'{cmd}' not found in PATH"

# cmake is deliberately absent: it only builds pymgclient, the optional
# Memgraph driver, and doctor reports a missing driver through the graph
# connection check, which names the extra to install.
HEALTH_CHECK_EXTERNAL_TOOLS = [
    ("ripgrep", "rg"),
]
