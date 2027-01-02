# Embedded graph engine: an openCypher subset compiled to SQLite (issue #386).
#
# One table of nodes and one of relationships, each with a JSON property map.
# A node's label-unique key (NODE_UNIQUE_CONSTRAINTS) is lifted into its own
# column so MERGE and every `{qualified_name: $qn}` lookup are index seeks.

from enum import Enum, StrEnum

EG_DEFAULT_DB_FILENAME = "graph.sqlite"
# Settings whose presence, with GRAPH_BACKEND left unset, marks an install that
# ran on Memgraph when Memgraph was the default engine.
GRAPH_BACKEND_SETTING = "GRAPH_BACKEND"
MEMGRAPH_CONNECTION_SETTINGS = (
    "MEMGRAPH_HOST",
    "MEMGRAPH_PORT",
    "MEMGRAPH_USERNAME",
    "MEMGRAPH_PASSWORD",
)
EG_MEMORY_PATH = ":memory:"
# SQLite's shared index of the write-ahead log, a file beside the graph's.
EG_WAL_INDEX_SUFFIX = "-shm"
# A writer waits this long for another process's write before failing.
EG_BUSY_TIMEOUT_MS = 60_000
EG_CACHE_SIZE_KIB = 262_144
EG_STATEMENT_CACHE_SIZE = 512
EG_COMPILE_CACHE_SIZE = 2048
# SQLite virtual-machine steps between checks of a statement's deadline:
# frequent enough to stop within milliseconds, rare enough to cost nothing.
EG_PROGRESS_STEPS = 10_000
# The shortest wait while a timed-out regex lets the deadline's clock catch up.
EG_CLOCK_POLL_S = 0.001
EG_BYTES_PER_MB = 1024 * 1024
# The parameter the ingestor's `UNWIND $batch AS row` writes bind their rows to.
EG_BATCH_PARAM = "batch"


class EgDirection(StrEnum):
    OUT = "out"
    IN = "in"
    BOTH = "both"


class EgSetKind(StrEnum):
    PROP = "prop"
    MERGE = "merge"
    REPLACE = "replace"
    LABEL = "label"


class EgRemoveKind(StrEnum):
    PROP = EgSetKind.PROP.value
    LABEL = EgSetKind.LABEL.value


class EgQuantifier(StrEnum):
    ANY = "any"
    ALL = "all"
    NONE = "none"
    SINGLE = "single"


class EgSchemaKind(StrEnum):
    CREATE_INDEX = "create_index"
    CREATE_CONSTRAINT = "create_constraint"
    DROP_INDEX = "drop_index"
    DROP_CONSTRAINT = "drop_constraint"
    SHOW_CONSTRAINTS = "show_constraints"
    SHOW_INDEXES = "show_indexes"
    SHOW_STORAGE = "show_storage"


class EgBinary(StrEnum):
    OR = "or"
    XOR = "xor"
    AND = "and"
    EQ = "="
    NE = "<>"
    LT = "<"
    GT = ">"
    LE = "<="
    GE = ">="
    REGEX = "=~"
    IN = "in"
    STARTS_WITH = "starts with"
    ENDS_WITH = "ends with"
    CONTAINS = "contains"
    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "/"
    MOD = "%"
    POW = "^"


class EgUnary(StrEnum):
    NOT = "not"
    NEG = "-"
    POS = "+"


class EgTok(StrEnum):
    IDENT = "ident"
    QUOTED_IDENT = "quoted_ident"
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    PARAM = "param"
    PUNCT = "punct"
    EOF = "eof"


class EgKind(Enum):
    """The static types the compiler tracks a value by."""

    NODE = "node"
    REL = "rel"
    LIST = "list"
    MAP = "map"
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    ANY = "any"
    NULL = "null"


class EgDecode(StrEnum):
    """How the executor turns one result column's SQL value into Python."""

    RAW = "raw"
    BOOL = "bool"
    JSON = "json"
    NULL = "null"


class EgParamMode(StrEnum):
    """How a parameter is bound: as-is, as JSON text, or as the exclusive
    upper bound of a STARTS WITH prefix range."""

    NATIVE = "native"
    JSON = "json"
    UPPER = "upper"


class EgForm(StrEnum):
    """The SQL form the write path evaluates an expression into."""

    RAW = "raw"
    NATIVE = "native"
    JSON = "json"


class EgKw(StrEnum):
    """Cypher keywords, in the upper case the parser compares them in."""

    MATCH = "MATCH"
    OPTIONAL = "OPTIONAL"
    WHERE = "WHERE"
    WITH = "WITH"
    RETURN = "RETURN"
    UNWIND = "UNWIND"
    UNION = "UNION"
    ALL = "ALL"
    CREATE = "CREATE"
    MERGE = "MERGE"
    SET = "SET"
    REMOVE = "REMOVE"
    DELETE = "DELETE"
    DETACH = "DETACH"
    FOREACH = "FOREACH"
    CALL = "CALL"
    YIELD = "YIELD"
    ORDER = "ORDER"
    BY = "BY"
    SKIP = "SKIP"
    LIMIT = "LIMIT"
    ON = "ON"
    AS = "AS"
    DISTINCT = "DISTINCT"
    ASC = "ASC"
    ASCENDING = "ASCENDING"
    DESC = "DESC"
    DESCENDING = "DESCENDING"
    EXPLAIN = "EXPLAIN"
    PROFILE = "PROFILE"
    SHOW = "SHOW"
    DROP = "DROP"
    INDEX = "INDEX"
    CONSTRAINT = "CONSTRAINT"
    CONSTRAINTS = "CONSTRAINTS"
    STORAGE = "STORAGE"
    IN = "IN"
    STARTS = "STARTS"
    ENDS = "ENDS"
    CONTAINS = "CONTAINS"
    IS = "IS"
    NOT = "NOT"
    NULL = "NULL"
    OR = "OR"
    XOR = "XOR"
    AND = "AND"
    TRUE = "TRUE"
    FALSE = "FALSE"
    CASE = "CASE"
    WHEN = "WHEN"
    THEN = "THEN"
    ELSE = "ELSE"
    END = "END"
    ANY = "ANY"
    NONE = "NONE"
    SINGLE = "SINGLE"
    SHORTESTPATH = "SHORTESTPATH"
    ALLSHORTESTPATHS = "ALLSHORTESTPATHS"


class EgPunct(StrEnum):
    LPAREN = "("
    RPAREN = ")"
    LBRACKET = "["
    RBRACKET = "]"
    LBRACE = "{"
    RBRACE = "}"
    COMMA = ","
    DOT = "."
    COLON = ":"
    PIPE = "|"
    SEMICOLON = ";"
    EQ = "="
    LT = "<"
    GT = ">"
    PLUS = "+"
    MINUS = "-"
    STAR = "*"
    SLASH = "/"
    PERCENT = "%"
    CARET = "^"
    LE = "<="
    GE = ">="
    NE = "<>"
    BANG_EQ = "!="
    REGEX = "=~"
    PLUS_EQ = "+="
    RANGE = ".."


EG_PUNCTUATION_2: tuple[str, ...] = tuple(p.value for p in EgPunct if len(p.value) == 2)
EG_PUNCTUATION_1 = "".join(p.value for p in EgPunct if len(p.value) == 1)
# A `.` after one of these continues a value (`f(x).y`, `l[0].y`), so it is
# an accessor, never the start of a number such as `.5`.
EG_VALUE_CLOSERS: frozenset[str] = frozenset(
    {EgPunct.RPAREN, EgPunct.RBRACKET, EgPunct.RBRACE}
)
EG_EMPTY = ""
EG_IDENT_EXTRA = "_"
EG_BACKTICK = "`"
EG_UNICODE_ESCAPE_LEN = 4
EG_HEX_BASE = 16
EG_STRING_ESCAPES: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "b": "\b",
    "f": "\f",
    "\\": "\\",
    "'": "'",
    '"': '"',
}

# Reserved words: a clause boundary or operator, never a bare variable.
# Labels, relationship types, property keys and aliases may still use them
# (`(n:Union)`, `n.end`, `AS count`), so the parser only consults this set
# where an expression or clause is expected.
EG_CLAUSE_KEYWORDS: frozenset[str] = frozenset(
    {
        EgKw.MATCH,
        EgKw.OPTIONAL,
        EgKw.WHERE,
        EgKw.WITH,
        EgKw.RETURN,
        EgKw.UNWIND,
        EgKw.UNION,
        EgKw.CREATE,
        EgKw.MERGE,
        EgKw.SET,
        EgKw.REMOVE,
        EgKw.DELETE,
        EgKw.DETACH,
        EgKw.FOREACH,
        EgKw.CALL,
        EgKw.YIELD,
        EgKw.ORDER,
        EgKw.SKIP,
        EgKw.LIMIT,
        EgKw.ON,
    }
)
EG_EXPRESSION_STOP_WORDS: frozenset[str] = EG_CLAUSE_KEYWORDS | frozenset(
    {
        EgKw.AS,
        EgKw.THEN,
        EgKw.ELSE,
        EgKw.END,
        EgKw.WHEN,
        EgKw.ASC,
        EgKw.ASCENDING,
        EgKw.DESC,
        EgKw.DESCENDING,
        EgKw.BY,
    }
)
# What the parser says it expected, in its syntax errors.
EG_EXPECT_EXPRESSION = "an expression"
EG_EXPECT_NAME = "a name"
EG_EXPECT_CLAUSE = "a clause"


class EgFn(StrEnum):
    """Cypher functions the engine compiles, by the lower-cased name the
    parser records (Cypher function names are case-insensitive)."""

    ID = "id"
    ELEMENT_ID = "elementid"
    LABELS = "labels"
    TYPE = "type"
    PROPERTIES = "properties"
    KEYS = "keys"
    START_NODE = "startnode"
    END_NODE = "endnode"
    COALESCE = "coalesce"
    TO_LOWER = "tolower"
    TO_UPPER = "toupper"
    LOWER = "lower"
    UPPER = "upper"
    TRIM = "trim"
    LTRIM = "ltrim"
    RTRIM = "rtrim"
    REPLACE = "replace"
    SUBSTRING = "substring"
    LEFT = "left"
    RIGHT = "right"
    SIZE = "size"
    LENGTH = "length"
    HEAD = "head"
    LAST = "last"
    TAIL = "tail"
    RANGE = "range"
    SPLIT = "split"
    REVERSE = "reverse"
    TO_STRING = "tostring"
    TO_INTEGER = "tointeger"
    TO_INT = "toint"
    TO_FLOAT = "tofloat"
    TO_BOOLEAN = "toboolean"
    ABS = "abs"
    CEIL = "ceil"
    FLOOR = "floor"
    ROUND = "round"
    SQRT = "sqrt"
    SIGN = "sign"
    LOG = "log"
    EXP = "exp"
    EXISTS = "exists"
    TIMESTAMP = "timestamp"
    RAND = "rand"
    NODES = "nodes"
    RELATIONSHIPS = "relationships"
    COUNT = "count"
    COLLECT = "collect"
    SUM = "sum"
    MIN = "min"
    MAX = "max"
    AVG = "avg"


EG_AGGREGATES: frozenset[str] = frozenset(
    {EgFn.COUNT, EgFn.COLLECT, EgFn.SUM, EgFn.MIN, EgFn.MAX, EgFn.AVG}
)
# Functions whose value differs between calls, so never hoisted as constant.
EG_VOLATILE_FUNCTIONS: frozenset[str] = frozenset({EgFn.RAND, EgFn.TIMESTAMP})


class EgSqlFn(StrEnum):
    """SQL functions compiled Cypher calls: SQLite builtins, and the `eg_`
    functions `embedded_graph.functions` registers on every connection."""

    LOWER = "lower"
    UPPER = EgFn.UPPER.value
    TRIM = "trim"
    LTRIM = "ltrim"
    RTRIM = "rtrim"
    REPLACE = EgFn.REPLACE.value
    ABS = "abs"
    COALESCE = "coalesce"
    SUBSTR = "substr"
    LENGTH = "length"
    JSON_ARRAY_LENGTH = "json_array_length"
    REGEX = "eg_regex"
    LIST_ADD = "eg_list_add"
    CONCAT = "eg_concat"
    ADD = "eg_add"
    POW = "eg_pow"
    MOD = "eg_mod"
    SIZE = "eg_size"
    SLICE = "eg_slice"
    STR_SLICE = "eg_str_slice"
    RANGE = "eg_range"
    SPLIT = "eg_split"
    REVERSE_STR = "eg_reverse_str"
    REVERSE_LIST = "eg_reverse_list"
    TO_STRING = "eg_to_string"
    TO_INTEGER = "eg_to_integer"
    TO_FLOAT = "eg_to_float"
    TO_BOOLEAN = "eg_to_boolean"
    CEIL = "eg_ceil"
    FLOOR = "eg_floor"
    ROUND = "eg_round"
    SQRT = "eg_sqrt"
    LOG = "eg_log"
    EXP = "eg_exp"
    SIGN = "eg_sign"
    TIMESTAMP = "eg_timestamp"
    PATHS_DISJOINT = "eg_paths_disjoint"
    # Registered by native.py, on a file's connections, where the Rust
    # extension walks variable-length relationships.
    WALK = "eg_walk"


# JSON's spelling of the booleans, which `eg_` functions read and write.
EG_JSON_TRUE = "true"
EG_JSON_FALSE = "false"
# Separates the edge ids in a variable-length walk's path, as `,1,7,`.
EG_PATH_SEPARATOR = ","
# Compact JSON, as SQLite's own json functions write it.
EG_JSON_SEPARATORS = (",", ":")


class EgProcCol(StrEnum):
    """Output columns of the procedures, named as MAGE names them."""

    NODE = "node"
    RANK = "rank"
    DEGREE = "degree"
    COMPONENT_ID = "component_id"
    COMPONENTS = "components"
    CYCLES = "cycles"
    CYCLE = "cycle"
    NODES = "nodes"
    PATH = "path"
    BETWEENNESS = "betweenness_centrality"
    ANCESTORS = "ancestors"
    DESCENDANTS = "descendants"


# degree_centrality.get's default mode, which counts both directions.
EG_DEGREE_UNDIRECTED = "undirected"
# The optional Rust extension and the one function the engine calls in it.
EG_RUST_MODULE = "cgr_graph_rs"
PYO3_PANIC_TYPE = ("pyo3_runtime", "PanicException")
# Its parts native.py uses: the long-lived reader and writer of a graph file,
# and the result-row decoder.
EG_RUST_READER = "Reader"
# The tree walks the indexer hands it (parsers/native_trees.py), and what
# they raise for a node they cannot read exactly.
EG_RUST_TREE_BRIDGE = "TreeBridge"
# The indexing engine's frame (engine_frame.py, docs/reports/PHASE2_FRAME.md),
# which a build from before phase 2 lacks.
EG_RUST_ENGINE = "Engine"
# How many differing lines the warning names.
FRAME_PLAN_NAMED_LINES = 2


class FramePlanReport(StrEnum):
    SYMLINK = "symlink"
    SPECIAL = "special"
    UNDECODABLE = "undecodable"


# `json.dump`'s indent for the hash cache (graph_updater.py).
HASH_CACHE_JSON_INDENT = 2


class FrameChange(StrEnum):
    NEW = "new"
    CHANGED = "changed"


# The first Python whose `Path.resolve()` no longer raises `RuntimeError` on
# a loop of links (pathlib's docs, "Changed in version 3.13").
FRAME_RESOLVE_LOOP_RAISES_BEFORE = (3, 13)

EG_RUST_MODULE_PLAN = "module_plan"
# The Go engine's join and interface link (go_engine.py), which an extension
# from before phase 3's step 6 lacks.
EG_RUST_GO_LINK = "go_link"
# The Go engine's call pass (go_engine.py), which an extension from before
# phase 3's step 7 lacks.
EG_RUST_GO_CALLS = "go_calls"
# The Go engine's same-folder rule (go_engine.py), which an extension from
# before phase 3's step 8 lacks.
EG_RUST_GO_SIBLINGS = "go_package_siblings"
# The md5 of the bytes each Go file's rows were read from, which a handle
# from before a changed file kept pass 2's rows lacks (go_engine.py).
EG_RUST_GO_READ_DIGESTS = "go_read_digests"
# The Go files read before pass 2, and what pass 2 records of Go's
# definitions besides the registry, which an extension from before pass 2
# stopped reading Go lacks (go_engine.py).
EG_RUST_GO_READ = "go_read"
EG_RUST_GO_RECORDS = "go_records"
# The JS/TS engine's read and extraction (js_ts_engine.py), which an
# extension from before phase 4's step 4a lacks.
EG_RUST_JS_TS_READ = "js_ts_read"
# The Python engine's, which an extension from before Python's lacks.
EG_RUST_PYTHON_READ = "python_read"
EG_RUST_PYTHON_INDEX = "python_index"
EG_RUST_PYTHON_READ_AHEAD = "python_read_ahead"
# The types of a Python caller's variables, which an extension from before step
# 7 of its port lacks.
EG_RUST_PYTHON_LOCAL_TYPES = "python_local_types"
# What a name means where it stands in a Python module, which one from before
# the second part of that step lacks.
EG_RUST_PYTHON_IMPORTS = "python_imports"
# What the name of each Python call leads to, which one from before the third
# part lacks.
EG_RUST_PYTHON_CALLEES = "python_callees"
EG_RUST_PYTHON_REACHED = "python_reached"
EG_RUST_PYTHON_EDGES = "python_edges"
EG_RUST_PYTHON_FILES = "python_files"
# The fold of what it reads into the project index, in walk order.
EG_RUST_JS_TS_INDEX = "js_ts_index"
# The same files read before pass 2, held for the fold, which an extension
# from before phase 4's step 4d lacks.
EG_RUST_JS_TS_READ_AHEAD = "js_ts_read_ahead"
# The types of a JS/TS caller's variables, and the fold's argument that has it
# leave what they are asked of, which an extension from before phase 4's step
# 7 lacks.
EG_RUST_JS_TS_LOCAL_TYPES = "js_ts_local_types"
# The getters and setters JS/TS callers run, which an extension from before the
# second part of that step lacks.
EG_RUST_JS_TS_ACCESSOR_USES = "js_ts_accessor_uses"
# What the names of JS/TS calls resolve to, which an extension from before the
# third part of that step lacks.
EG_RUST_JS_TS_RESOLVED_NAMES = "js_ts_resolved_names"
# What JS/TS callers call, which an extension from before the third part of
# that step's third part lacks.
EG_RUST_JS_TS_CALLEES = "js_ts_callees"
# The edges their calls write, which an extension from before the fourth part
# of that step's third part lacks.
EG_RUST_JS_TS_CALL_EDGES = "js_ts_call_edges"
# All that whole files write, which an extension from before the fourth part
# of that step lacks.
EG_RUST_JS_TS_FILE_EDGES = "js_ts_file_edges"
# Its module resolution alone, which an extension from before phase 4's step
# 5 lacks.
EG_RUST_JS_TS_RESOLVE = "js_ts_resolve"
# What the callable-flow closure of a sync reads of each Go file, which an
# extension from before the closure read Go on the engine lacks
# (go_engine.py).
EG_RUST_GO_FLOW_SCANS = "go_flow_scans"
# The same of each JS/TS file, which an extension from before the second part
# of phase 4's step 8 lacks (js_ts_engine.py).
EG_RUST_JS_TS_FLOW_SCANS = "js_ts_flow_scans"
# The grammars compiled into it (crate_grammars.py), which an extension from
# before phase 2's step 9 lacks, and the method that hands one to
# py-tree-sitter, as a grammar package's `language` does.
EG_RUST_GRAMMAR = "Grammar"
# The copy of a grammar package's language whose scanner writes nothing past
# the runtime's buffer (crate_grammars.py), which an extension from before
# issue #3831 lacks.
EG_RUST_BOUNDED_SCANNER = "bounded_scanner"
# How a grammar fingerprint's digest writes a name (src/grammars/mod.rs): its
# UTF-8 length in 4 big-endian bytes, then the bytes; a missing name is the
# length 0xFFFFFFFF alone.
GRAMMAR_FP_LENGTH_BYTES = 4
GRAMMAR_FP_BYTE_ORDER = "big"
GRAMMAR_FP_MISSING_NAME = 0xFFFFFFFF


# Bridge methods a build from before the scope walks, or from before the
# interface fingerprint, lacks.
EG_RUST_SCOPE_FACTS = "scope_facts"
EG_RUST_INTERFACE_FINGERPRINT = "interface_fingerprint"
EG_RUST_CALLABLE_PARAMETER_INDICES = "callable_parameter_indices"
EG_RUST_LOCAL_ALIASES = "local_aliases"


class TreeBridgeCheck(StrEnum):
    """What the probe compares through both runtimes before the bridge runs."""

    LAYOUT = "node layout"
    ANCHOR_HASH = "anchor hash"
    FINGERPRINT = "fingerprint"
    SCOPE_FACTS = "scope facts"
    INNER_SCOPE_NAMES = "inner scope names"
    INTERFACE_FINGERPRINT = "interface fingerprint"
    CALLABLE_PARAMETERS = "callable parameters"
    LOCAL_ALIASES = "local aliases"


# The probe: definitions the two hashes walk, decorators, comments, f-strings,
# non-ASCII text (byte and column offsets part ways there), every binding
# form the scope walks read, bodies the interface fingerprint keeps whole and
# one it summarises by its calls and returns (`relay`), every value an alias
# reads through and parameters called directly or from a closure
# (`aliases`), and a syntax error (ERROR and MISSING nodes).
TREE_BRIDGE_PROBE = """\
import os  # comment
@decorator(arg=1)
class Café(Base, metaclass=Meta):
    \"\"\"Doc ✓.\"\"\"
    def method(self, x: int = 2, *args, **kw) -> list[int]:
        for i in range(x):
            if i % 2 and not kw:
                yield lambda y: y + i
            elif i:
                return [i, f"{x!r:>4} é"]
        with open(os.sep) as f, f as g:
            pass
        try:
            raise ValueError
        except (ValueError, TypeError) as e:
            del e
        return [n for n in args if n]

async def top(a, /, b, *, c):
    await a
    def inner():
        nonlocal b
        b += 1
    return inner

def scopes(p, *rest, key=None, **kw):
    global counter
    import os.path as osp, json
    from . import helpers
    try:
        from .pkg import mod as alias
    except ImportError:
        alias = None
    match p:
        case [first, *others] if first:
            pass
        case Point(x=_, y=yy) | _:
            pass
    total = [v for v in rest if (w := v)] + list({k: k for k in kw})
    fn = lambda a, b=1: a + b
    with open(p) as (h, i):
        for j, (k, *l) in enumerate(h):
            q: int = 1
            q += j
    class Inner:
        nonlocal key
        z = lambda: key
    return total, fn, Inner, w

def relay(r, cb):
    handler = make()
    r.register(handler, key=cb.run)
    Spec(handler=helper, retries=3)
    def later():
        return 1
    if r:
        return r.build()
    return [r.done]

def aliases(self, a, b, cb, *rest, **kw):
    x = a or b.c
    y = a and Make()
    z = (a if b else cb.d)
    w = a / b
    v = (a) @ (b or kw)
    p = q = a
    x = b
    s = a + 1
    cb(x)
    def later(a):
        a()
        rest()
    return lambda: kw()

def broken(x:
    return x +
""".encode()
# Property types as the node and relationship schemas declare them.
EG_SCHEMA_STRING = EgKind.STRING.value
EG_SCHEMA_INT = EgKind.INT.value
EG_SCHEMA_FLOAT = EgKind.FLOAT.value
EG_SCHEMA_LIST_OPEN = "list["
EG_SCHEMA_LIST_CLOSE = "]"
# How SQLite's version prints, for the version error.
EG_VERSION_SEPARATOR = "."


EG_PLAN_CALL = "CallProcedure"
EG_PLAN_CALL_OF = EG_PLAN_CALL + "<{procedure}>"

# ----------------------------------------------------------------- storage

# AUTOINCREMENT, so a deleted node's id is never handed out again, as
# Memgraph never reuses one. Vector stores key embeddings by node id, and an
# incremental run without embeddings leaves a deleted function's vector in
# place: a reused id would make that vector find whatever node took the id.
EG_NODES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS {table}(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    key TEXT,
    props TEXT NOT NULL DEFAULT '{{}}'
);"""
EG_SCHEMA_SQL = (
    EG_NODES_TABLE_SQL.format(table="cgr_nodes")
    + """
CREATE UNIQUE INDEX IF NOT EXISTS cgr_nodes_label_key ON cgr_nodes(label, key) WHERE key IS NOT NULL;
CREATE INDEX IF NOT EXISTS cgr_nodes_key ON cgr_nodes(key);
CREATE INDEX IF NOT EXISTS cgr_nodes_label ON cgr_nodes(label);
CREATE TABLE IF NOT EXISTS cgr_edges(
    id INTEGER PRIMARY KEY,
    src INTEGER NOT NULL,
    dst INTEGER NOT NULL,
    type TEXT NOT NULL,
    props TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS cgr_edges_src ON cgr_edges(src, type);
CREATE INDEX IF NOT EXISTS cgr_edges_dst ON cgr_edges(dst, type);
CREATE INDEX IF NOT EXISTS cgr_edges_type ON cgr_edges(type);
CREATE TABLE IF NOT EXISTS cgr_meta(name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
)
# Its node and relationship tables, as sqlite_stat1 rows name them.
EG_NODES_TABLE = "cgr_nodes"
EG_EDGES_TABLE = "cgr_edges"
EG_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA foreign_keys=OFF",
    "PRAGMA temp_store=MEMORY",
)
# Peak bytes per item while range() builds and serializes its list: 47
# measured for small ints, rounded up for large ones and their longer text.
EG_RANGE_ITEM_BYTES = 64
# The planner's statistics are pinned, not measured. Measured on a graph
# that is still being written, they describe it at its smallest: a sync's
# first connection recorded a near-empty graph, after which every batch of
# relationship MERGEs scanned the batch once per node pair (14 s for 352
# rows). These are the statistics ANALYZE measured on a 38k-node,
# 166k-relationship cgr graph, the plans behind its 154-query parity run;
# the shape (unique keys, a few edges per node and type) holds at any size.
EG_PLANNER_STATISTICS: tuple[tuple[str, str, str], ...] = (
    (EG_NODES_TABLE, "cgr_nodes_label", "38183 3819"),
    (EG_NODES_TABLE, "cgr_nodes_key", "38183 1"),
    (EG_NODES_TABLE, "cgr_nodes_label_key", "38183 3819 1"),
    (EG_EDGES_TABLE, "cgr_edges_type", "166107 11074"),
    (EG_EDGES_TABLE, "cgr_edges_src", "166107 6 4"),
    (EG_EDGES_TABLE, "cgr_edges_dst", "166107 5 3"),
)
EG_NODES_REBUILD_TABLE = "cgr_nodes_rebuild"
# A counter every transaction that changes the graph bumps once (the
# executor's and the Rust extension's writes; sql.BUMP_GRAPH_VERSION). The
# extension reads on its own connection, which another process's commit can
# leave on a newer graph than the calling statement's; it reads only where
# the counter equals the one the statement's own transaction sees (native.py).
# The seed spells the row's name out; a test pins it to this one.
EG_META_GRAPH_VERSION = "graph_version"
EG_SQL_SEED_GRAPH_VERSION = (
    "INSERT OR IGNORE INTO cgr_meta(name, value) VALUES ('graph_version', '0')"
)

EG_COL_LABEL = "label"

# Value shapes a node or relationship takes in a result row.
EG_NODE_ID = "id"
EG_NODE_PROPERTIES = EgFn.PROPERTIES.value

# ----------------------------------------------------------------- errors

EG_ERR_SYNTAX = "Cypher syntax error at offset {pos}: {message}"
EG_ERR_UNEXPECTED = "unexpected {found!r}, expected {expected}"
EG_ERR_UNSUPPORTED = "unsupported in the embedded graph engine: {what}"
EG_WHAT_PATH_VARIABLES = "path variables"
EG_WHAT_PARAM_PATTERN_PROPS = "parameter property maps in patterns"
EG_ERR_SQLITE_VERSION = (
    "the embedded graph needs SQLite {need} with JSON support; this Python links "
    "SQLite {have}. Use a Python built with a newer SQLite (uv-managed Pythons are), "
    "or set GRAPH_BACKEND=memgraph."
)
EG_ERR_TIMEOUT = "the query ran past its time limit and was stopped"
EG_ERR_LABEL_COUNT = "a node holds exactly one label; `{labels}` is not supported"
