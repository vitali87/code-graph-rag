# Cypher query guard and sensitive-path tables.

import os
import re

CYPHER_SEMICOLON = ";"
CYPHER_BACKTICK = "`"
# A scoped query must return something a project filter can judge. Matched
# against the UPPERCASED query, so these are upper case.
CYPHER_QUALIFIED_NAME_TOKEN = "QUALIFIED_NAME"
# Evidence must be in what the query RETURNS: a qualified name mentioned
# only in WHERE or ORDER BY does not make the returned rows attributable.
CYPHER_RETURN_KEYWORD = "RETURN "
# Only a predicate that narrows to a PREFIX restricts an aggregate to one
# project. `IS NOT NULL` / `<> ''` / `exists(...)` match every indexed node
# in every project, so a count over them spans them all.
CYPHER_PREFIX_PREDICATES = ("STARTS WITH", "=~", " = ")
# Stripped from a captured aggregate operand in code rather than matched in
# the pattern: matching it there placed two whitespace-consuming quantifiers
# side by side, which backtracks super-linearly.
CYPHER_DISTINCT_KEYWORD = "DISTINCT"
# Cypher literals that uppercase into something indistinguishable from an
# alias, so an aggregate over one would look bindable. Enumerating is sound
# here because the LANGUAGE defines exactly these three -- unlike a list of
# "constant spellings", which is open-ended and missed a quoted string.
CYPHER_LITERAL_OPERANDS = frozenset({"TRUE", "FALSE", "NULL"})
# A pure label predicate (`n:Function`, `n:Function:Method`) or a parenthesized
# disjunction of pure label predicates (`(n:Function OR n:Method)`). Requiring
# outer parentheses around any `OR` keeps top-level `OR` impossible, so an
# accompanying project-prefix conjunct joined by `AND` still binds
# unconditionally (issue #3890).
_CYPHER_LABEL_PRED = r"[A-Z_][A-Z0-9_]*(?::[A-Z_][A-Z0-9_]*)+"
CYPHER_LABEL_CONJUNCT_PATTERN = (
    rf"^\s*(?:{_CYPHER_LABEL_PRED}"
    rf"|\(\s*{_CYPHER_LABEL_PRED}(?:\s+OR\s+{_CYPHER_LABEL_PRED})*\s*\))\s*$"
)
CYPHER_WHERE_KEYWORD = "WHERE"
# Characters that cannot appear outside string literals/comments in a plain
# scoped RETURN projection: map projections (`b { .name }`), subscripts
# (`b['name']`), comprehensions (`[...]`), and backtick-escaped identifiers.
CYPHER_DISALLOWED_PROJECTION_CHARS = frozenset({"{", "}", "[", "]", "`"})
CYPHER_POST_RETURN_KEYWORDS = (" ORDER BY", " SKIP ", " LIMIT ", " UNION")
CYPHER_DANGEROUS_KEYWORDS: frozenset[str] = frozenset(
    {
        "DELETE",
        "DETACH",
        "DROP",
        "CREATE INDEX",
        "CREATE CONSTRAINT",
        "REMOVE",
        "SET",
        "MERGE",
        "CREATE",
        "LOAD CSV",
        "FOREACH",
    }
)
# Upper bound for variable-length and quantified Cypher path hops.
CYPHER_MAX_PATH_HOPS = 20
CYPHER_MEMORY_LIMIT_UNIT_MB: dict[str, float] = {
    "B": 1.0 / (1024 * 1024),
    "KB": 1.0 / 1024.0,
    "MB": 1.0,
    "GB": 1024.0,
}

CYPHER_ALLOWED_PROCEDURE_PREFIXES: frozenset[str] = frozenset(
    {
        "algo.",
        "betweenness_centrality.",
        "biconnected_components.",
        "bridges.",
        "community_detection.",
        "cycles.",
        "degree_centrality.",
        "graph_analyzer.",
        "graph_util.",
        "igraphalg.",
        "katz_centrality.",
        "leiden_community_detection.",
        "neighbors.",
        "node_similarity.",
        "nxalg.",
        "pagerank.",
        "path.",
        "schema.",
        "weakly_connected_components.",
        "wcc.",
    }
)
# Procedures inside the allowed families that still change the database,
# verified against memgraph-mage 3.3: `schema.assert` creates and drops
# indexes and constraints (mg.procedures() reports it as a READ procedure),
# `graph_util.chain_nodes` creates relationships.
CYPHER_DENIED_PROCEDURES: frozenset[str] = frozenset(
    {
        "schema.assert",
        "graph_util.chain_nodes",
    }
)
CYPHER_EXPLAIN_PREFIX = "EXPLAIN "
# Lexical pieces of Cypher that `cypher_guard` masks before inspecting a query.
CYPHER_STRING_QUOTES: tuple[str, ...] = ("'", '"')
CYPHER_STRING_ESCAPE = "\\"
CYPHER_LINE_COMMENT = "//"
CYPHER_BLOCK_COMMENT_OPEN = "/*"
CYPHER_BLOCK_COMMENT_CLOSE = "*/"
CYPHER_MASKED_LITERAL = "''"
CYPHER_MASKED_COMMENT = " "
CYPHER_LINE_END = "\n"
# The operator each engine plans for a procedure CALL: Memgraph's plan text
# names it CallProcedure<name>, Neo4j's plan tree ProcedureCall with the
# signature in its Details.
CYPHER_PLAN_PROCEDURE_OPERATORS: frozenset[str] = frozenset(
    {"CallProcedure", "ProcedureCall"}
)
CYPHER_PLAN_PROCEDURE_ARGS_OPEN = "("
ARCADEDB_BOLT_SCHEMES = ("bolt", "bolt+s", "bolt+ssc")
ARCADEDB_PLAN_TYPE = "ArcadeDB.OpenCypher.Plan"
ARCADEDB_PLAN_LABELS = frozenset(
    {
        "",
        "=================================",
        "Using Traditional Execution (Non-Optimized)",
        "Reason: Query pattern not yet supported by optimizer",
        "Execution Plan:",
        "Using Cost-Based Query Optimizer",
        "Using Cost-Based Query Optimizer (superseded by the count push-down above)",
        "Using Count Push-Down",
        "Physical Plan:",
        "Steps After the Optimized Match:",
    }
)
ARCADEDB_PLAN_ESTIMATE = r"Total Estimated (?:Cost|Rows): [0-9]+(?:\.[0-9]+)?"
# Keep the separator. A future operator sharing only the first word of a
# known step is not evidence of a read.
ARCADEDB_READ_STEPS = (
    "+ NodeByLabelScan(",
    "+ NodeIndexSeek(",
    "+ NodeIndexRangeScan(",
    "+ ExpandAll(",
    "+ Filter [",
    "+ DUMMY ROW (",
    "+ MATCH NODE (",
    "+ MATCH RELATIONSHIP (",
    "+ EXPAND PATH (",
    "+ OPTIONAL MATCH (",
    "+ PROJECT RETURN ",
    "+ FINAL PROJECTION [",
    "+ ORDER BY ",
    "+ SKIP ",
    "+ LIMIT ",
    "+ WITH ",
    "+ GROUP BY AGGREGATION ",
    "+ AGGREGATION ",
    "+ TYPE COUNT OPTIMIZATION (",
    "+ COUNT EDGES (",
)


# The optional `neo4j` package, imported by name (issue #2191): its typed
# surface declares every statement `LiteralString`, which a runtime-built
# statement can never be, so `services.neo4j_driver` types what it uses
# with its own protocols instead. Declared `str` rather than left a literal,
# which a checker would resolve to the package itself.
NEO4J_MODULE: str = "neo4j"
NEO4J_EXCEPTIONS_MODULE: str = "neo4j.exceptions"
# An untrusted query is planned with EXPLAIN and runs only if every plan
# operator is known to read. An allowlist, not a list of writes, so an
# operator this list has never seen (a new write, or a write under a new
# name) is refused rather than run. Names are the bare operator: Neo4j's
# `Expand(All)@neo4j` is checked as `Expand`. Taken from each engine's
# operator reference (memgraph 3.3, neo4j 5.26).
CYPHER_PLAN_READ_OPERATORS: frozenset[str] = frozenset(
    {
        # Both engines
        "Apply",
        "Distinct",
        "Filter",
        "Limit",
        "Optional",
        "RollUpApply",
        "Skip",
        "Union",
        "Unwind",
        # Memgraph
        "Accumulate",
        "Aggregate",
        "BFSExpand",
        "Cartesian",
        "ConstructNamedPath",
        "EdgeUniquenessFilter",
        "EmptyResult",
        "EvaluatePatternFilter",
        "Expand",
        "ExpandVariable",
        "HashJoin",
        "IndexedJoin",
        "Once",
        "OrderBy",
        "OutputTable",
        "OutputTableStream",
        "Produce",
        # Neo4j
        "AntiConditionalApply",
        "AntiSemiApply",
        "Argument",
        "ArgumentTracker",
        "BFSPruningVarLengthExpand",
        "CacheProperties",
        "CartesianProduct",
        "ConditionalApply",
        "EagerAggregation",
        "ExhaustiveLimit",
        "LetAntiSemiApply",
        "LetSelectOrAntiSemiApply",
        "LetSelectOrSemiApply",
        "LetSemiApply",
        "NodeCountFromCountStore",
        "NodeHashJoin",
        "NodeLeftOuterHashJoin",
        "NodeRightOuterHashJoin",
        "NullifyMetadata",
        "OptionalExpand",
        "OrderedAggregation",
        "OrderedDistinct",
        "PartialSort",
        "PartialTop",
        "PartitionedUnwind",
        "ProduceResults",
        "Projection",
        "RelationshipCountFromCountStore",
        "SelectOrAntiSemiApply",
        "SelectOrSemiApply",
        "SemiApply",
        "ShortestPath",
        "Sort",
        "StatefulShortestPath",
        "Top",
        "Top1WithTies",
        "TriadicBuild",
        "TriadicFilter",
        "TriadicSelection",
        "ValueHashJoin",
        "VarLengthExpand",
    }
)
# Scans and seeks only read, and both engines name many variants of them
# (Memgraph `ScanAllByLabelProperties`, Neo4j `NodeUniqueIndexSeekByRange`).
CYPHER_PLAN_READ_OPERATOR_PREFIXES: tuple[str, ...] = ("ScanAll", "Assert")
CYPHER_PLAN_READ_OPERATOR_SUFFIXES: tuple[str, ...] = ("Scan", "Seek", "SeekByRange")

SHELL_CMD_GIT = "git"

# Files that commonly hold credentials, refused to MCP file/search tools by
# default: matched on the lowercased file name, so a symlink is judged by both
# its own name and its target's.
SENSITIVE_FILE_NAMES = frozenset(
    {
        ".env",
        ".netrc",
        "_netrc",
        ".npmrc",
        ".pypirc",
        ".pgpass",
        ".git-credentials",
        ".htpasswd",
        ".vault-token",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "id_ecdsa_sk",
        "id_ed25519_sk",
    }
)
SENSITIVE_FILE_SUFFIXES = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".kdbx",
        ".tfstate",
        ".env",
    }
)
ENV_TEMPLATE_NAMES = frozenset(
    {".env.example", ".env.sample", ".env.template", ".env.dist", ".env.defaults"}
)
# (parent directory, file name): config files that are only secret where
# their tool keeps them. A remote URL in .git/config can carry a token.
SENSITIVE_PARENT_FILES = frozenset(
    {
        (".git", "config"),
        (".aws", "credentials"),
        (".docker", "config.json"),
        (".kube", "config"),
    }
)
# Everything under these directories is key material.
SENSITIVE_DIR_NAMES = frozenset({".ssh", ".gnupg"})
# Windows drops trailing dots and spaces from a name, so `.git.` opens `.git`.
WINDOWS_IGNORED_NAME_TAIL = ". "
# A worktree's git directory names the shared one, which holds the config.
GIT_COMMONDIR_FILENAME = "commondir"
# What git looks for to take a folder for a git directory: a HEAD file beside
# these folders, or beside a `commondir` file.
GIT_HEAD_FILENAME = "HEAD"
GIT_DIR_SUBDIRS = ("objects", "refs")
# Asks git which git directory, and which shared one, it uses for a folder.
# `rev-parse` runs nothing a config names, and fsmonitor is switched off on
# top. The answer must not hang on settings the project can reach (its
# `.env` reaches the environment): bare-repository discovery and the
# ownership check are fixed here, on the command line, which outranks every
# config file. Needs git 2.31 for `--path-format`; an older git falls back
# to the rules that need no git.
GIT_LOCATE_DIR_ARGS = (
    "-c",
    "core.fsmonitor=false",
    "-c",
    "safe.bareRepository=all",
    "-c",
    "safe.directory=*",
    "rev-parse",
    "--path-format=absolute",
    "--git-dir",
    "--git-common-dir",
)
GIT_LOCATE_DIR_TIMEOUT_S = 5
# Every variable git reads starts with this; none is passed on, so a
# `GIT_DIR` or `GIT_CONFIG_PARAMETERS` the project set cannot steer or break
# the answer. Only the repository's own config is read.
GIT_ENV_PREFIX = "GIT_"
# For git on an analysed repository (`project_git.py`): it starts no program
# the repository's config names and writes nothing, and a git directory that
# is an ordinary folder of the repository is not taken for one (git 2.38).
GIT_RUN_NOTHING_ARGS = (
    "--no-optional-locks",
    "-c",
    "core.fsmonitor=false",
    "-c",
    f"core.hooksPath={os.devnull}",
    "-c",
    "safe.bareRepository=explicit",
)
# A partial clone lacks objects, and fetching one runs the transport the
# repository names. The first stops the fetch from git 2.45, the second
# allows no transport in any version.
GIT_RUN_NOTHING_ENV = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}
# These read changed files, and so run the filters of `.gitattributes`.
GIT_COMPARING_SUBCOMMANDS = frozenset({"diff", "status"})
# What a filter can set, and the value that leaves it out.
GIT_FILTER_OFF = {"clean": "", "smudge": "", "process": "", "required": "false"}
# Where the user's own settings come from, as `git config --show-scope` says.
GIT_USER_CONFIG_SCOPES = frozenset({"system", "global", "command"})
GIT_CONFIG_COUNT = "GIT_CONFIG_COUNT"

# The settings that say where the graph, the vectors or the source go, each
# with the setting and the value that put it to use, or None when it always
# is. `.env` in the working directory, usually the analysed repository's, may
# name only what is on this machine (`config.load_settings`).
DESTINATION_SETTINGS: dict[str, tuple[str, str] | None] = {
    "MEMGRAPH_HOST": ("GRAPH_BACKEND", "memgraph"),
    "NEO4J_URI": ("GRAPH_BACKEND", "neo4j"),
    "ARCADEDB_URI": ("GRAPH_BACKEND", "arcadedb"),
    "SQLITE_GRAPH_PATH": ("GRAPH_BACKEND", "sqlite"),
    "QDRANT_URL": ("VECTOR_STORE_BACKEND", "qdrant"),
    "QDRANT_DB_PATH": ("VECTOR_STORE_BACKEND", "qdrant"),
    "MILVUS_URI": ("VECTOR_STORE_BACKEND", "milvus"),
    "SQLITE_VECTOR_PATH": ("VECTOR_STORE_BACKEND", "sqlite"),
    "OPENAI_EMBEDDING_BASE_URL": ("EMBEDDING_PROVIDER", "openai"),
    "CGR_HOME": None,
}
DESTINATION_FILES = frozenset(
    {"SQLITE_GRAPH_PATH", "SQLITE_VECTOR_PATH", "QDRANT_DB_PATH", "CGR_HOME"}
)
# The addresses cgr, and the stack it starts, answer on.
LISTEN_SETTINGS = frozenset({"MCP_HTTP_HOST", "CGR_STACK_BIND_HOST"})
# A loopback host, alone or in a URL. Written out in full rather than taken
# from a URL parser, since the clients that get the value parse it their own
# way: nothing that two of them could read differently matches.
LOOPBACK_ADDRESS = re.compile(
    r"(?:[a-z][a-z0-9+.-]*://)?"
    r"(?:localhost|127(?:\.\d{1,3}){3}|\[::1\])(?::\d{1,5})?(?:/[\w./-]*)?"
    r"|::1",
    re.ASCII | re.IGNORECASE,
)
# What Milvus Lite opens in cgr's own process. No colon but a drive's, so it
# cannot be a URL.
MILVUS_LITE_FILE = re.compile(r"(?:[a-z]:(?=[\\/]))?[^:]*\.db", re.IGNORECASE)
# A path Windows opens on the machine it names, `\\host\share`, or by a device
# name that can lead to one.
NETWORK_PATH = re.compile(r"[\\/](?:[\\/]|\?\?[\\/])")
