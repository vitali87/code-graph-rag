from __future__ import annotations

from enum import StrEnum

from ... import constants as cs

# Python nested-scope boundaries. The per-caller IO/flow DFS must not descend
# into these: a nested def/class is its own caller and is walked separately, so a
# read/write/flow is attributed to its immediate scope only (matching how CALLS is
# attributed). Single source of truth for io_access + flow_access.
PY_SCOPE_BOUNDARIES = (
    cs.TS_PY_FUNCTION_DEFINITION,
    cs.TS_PY_CLASS_DEFINITION,
    cs.TS_PY_DECORATED_DEFINITION,
)


class ResourceKind(StrEnum):
    FILE = "FILE"
    NETWORK = "NETWORK"
    DATABASE = "DATABASE"
    STDIN = "STDIN"
    STDOUT = "STDOUT"
    STDERR = "STDERR"
    ENV = "ENV"
    SOCKET = "SOCKET"
    # Subprocess execution (issue #1224): the resource is the command being
    # run, so a tainted argument reaching it models command injection.
    PROCESS = "PROCESS"
    ENDPOINT = "ENDPOINT"
    # A codegen contract operation (issue #912): client stubs and server
    # implementations of the same contract meet at one shared node keyed
    # `<ServiceStem>.<Method>`, no URL literal involved.
    RPC = "RPC"
    # A string-keyed dispatch registration (issue #913): task-queue and
    # workflow handlers registered under a string key meet their producers
    # at one shared node keyed by that string.
    DISPATCH = "DISPATCH"
    # An operation a contract file declares (issue #912, phase 2): the
    # canonical node every generated artefact of that operation resolves to,
    # keyed `<contract>.<operation>`.
    CONTRACT = "CONTRACT"
    TOPIC = "TOPIC"


# Dispatch registrar decorators (`@flow(name=...)`, `@task`) and the producer
# keywords whose literal value names the dispatched key (issue #913).
DISPATCH_REGISTRARS = frozenset({"flow", "task"})
DISPATCH_PRODUCER_KEYWORDS = frozenset({"workflow_name"})
DISPATCH_NAME_KEYWORD = "name"
DISPATCH_DEPLOYMENT_SEPARATOR = "/"


class IODirection(StrEnum):
    READ = "READ"
    WRITE = "WRITE"
    READ_WRITE = "READ_WRITE"


# Member-read resources an assignment to the member writes: `process.env.K = v`
# changes the environment children inherit, while `$_GET["q"] = v` only
# rewrites the script's copy of a request already received.
WRITABLE_MEMBER_KINDS = frozenset({ResourceKind.ENV})


# Synthetic qualified name for a Resource node: resource::<kind>::<identity>.
# Defined with the graph constants so readers outside the parsers share it.
RESOURCE_QN_FORMAT = cs.RESOURCE_QN_FORMAT
# How a project scopes a resource identity it alone can reach.
RESOURCE_PROJECT_IDENTITY = "{project}::{identity}"

# Identity used when the accessed target is not a static string literal.
DYNAMIC_TARGET = cs.DYNAMIC_TARGET

# The operator that joins a literal URL prefix to the rest of the URL
# (`"/orders/" + id`, `BASE + "/users"`) in Python and JS/TS (issue #2521).
URL_CONCAT_OPERATOR = "+"
PY_BASE_URL = "base_url"
HTTPX_CLIENTS = frozenset({"httpx.Client", "httpx.AsyncClient"})
JS_BASE_URL = "baseURL"
JS_DEFAULTS = "defaults"
JS_AXIOS_DATA_VERBS = frozenset({"post", "put", "patch"})
JS_CREATE = "create"
JS_AXIOS_CREATE = "axios.create"
JS_AXIOS_DEFAULT_CREATE = "axios.default.create"
GO_HTTP_REQUESTS = {"net/http.NewRequest": 1, "net/http.NewRequestWithContext": 2}
GO_HTTP_SEND = "Do"
GO_HTTP_CLIENT = "net/http.Client"
GO_HTTP_METHOD_PREFIX = "net/http.Method"
CSHARP_REQUEST_URI = "requestUri"
CSHARP_SEND_ASYNC = "SendAsync"
URL_PLACEHOLDER_START = "{"
GO_HTTP_DEFAULT_CLIENT = "net/http.DefaultClient"
HTTP_REQUEST_METHOD = "request"
PY_HTTP_BODY_KEYWORDS = ("json", "data", "content")
URL_SCHEME_SEPARATOR = "://"
URL_NETWORK_PATH = "//"


class UrlSyntax(StrEnum):
    # The declarations and bindings a URL grammar reads in its language.
    PYTHON = "python"
    JS_TS = "js_ts"
    GO = "go"
    JAVA = "java"
    CSHARP = "c_sharp"


KEY_KIND = "kind"

# Python open()-style mode characters that imply writing / read-write.
MODE_WRITE_CHARS = ("w", "a", "x")
MODE_READ_CHAR = "r"
MODE_UPDATE_CHAR = "+"

# fetch-style options objects carry the HTTP verb under this key; the verb
# refines the sink's declared direction (an unlisted verb is unknown).
HTTP_METHOD_OPTION_KEY = cs.KEY_HTTP_METHOD
HTTP_METHOD_OPTION_KEY_URL = "url"
HTTP_READ_VERBS = frozenset({"GET", "HEAD", "OPTIONS"})
HTTP_WRITE_VERBS = cs.HTTP_WRITE_VERBS
HTTP_VERB_DIRECTIONS: dict[str, IODirection] = {
    **dict.fromkeys(HTTP_READ_VERBS, IODirection.READ),
    **dict.fromkeys(HTTP_WRITE_VERBS, IODirection.WRITE),
}

# SQL leading keywords used to refine a DB handle execute() into read vs write.
# An unlisted first keyword falls back to the method's declared direction
# (execute -> READ_WRITE), so only add keywords whose direction is unambiguous from
# the first token. WITH/PRAGMA are intentionally omitted (a CTE or pragma can be
# either), keeping the fallback rather than guessing.
SQL_READ_KEYWORDS = ("SELECT", "EXPLAIN", "VALUES")
SQL_WRITE_KEYWORDS = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "CREATE",
    "DROP",
    "ALTER",
    "REPLACE",
    "TRUNCATE",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT",
    "RELEASE",
    "BEGIN",
    "VACUUM",
    "REINDEX",
    "ATTACH",
    "DETACH",
)
