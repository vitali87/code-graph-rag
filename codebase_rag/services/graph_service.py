from __future__ import annotations

import importlib
import sqlite3
import threading
import time
import types
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from functools import cache, partial
from typing import TYPE_CHECKING, cast

import click
import typer
from loguru import logger

from codebase_rag.config import settings
from codebase_rag.types_defs import ConnectionProtocol, CursorProtocol, ResultValue

from .. import exceptions as ex
from .. import logs as ls
from ..constants import (
    CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES,
    CYPHER_EXPLAIN_PREFIX,
    CYPHER_SHOW_VERSION,
    EG_MEMORY_PATH,
    ERR_SUBSTR_ALREADY_EXISTS,
    FAILED_REL_ROWS_SHOWN,
    KEY_COL,
    KEY_CREATED,
    KEY_EDGE_ID,
    KEY_EXPECTED_ROOT,
    KEY_FROM_MISSING,
    KEY_FROM_VAL,
    KEY_ID,
    KEY_LINE,
    KEY_NAME,
    KEY_PATH,
    KEY_PROJECT_NAME,
    KEY_PROJECT_NAMES,
    KEY_PROJECT_PREFIX,
    KEY_PROPS,
    KEY_PURGED,
    KEY_RESOLUTION,
    KEY_ROOT_PATH,
    KEY_ROW_INDEX,
    KEY_RUN_ID,
    KEY_TO_MISSING,
    KEY_TO_VAL,
    LEGACY_NODE_CONSTRAINTS,
    MEMGRAPH_MIN_MAJOR_VERSION,
    MERGE_KEY_PROPS_BY_REL,
    MG_DENSE_SITE_THRESHOLD,
    MG_TRANSIENT_RETRY_ATTEMPTS,
    MG_TRANSIENT_RETRY_BASE_DELAY_S,
    NEO4J_EXCEPTIONS_MODULE,
    NODE_NAME_INDEXES,
    NODE_PATH_INDEXES,
    NODE_UNIQUE_CONSTRAINTS,
    RESOLUTION_EVIDENCE,
    RESOLUTION_RELATIONSHIPS,
    SEPARATOR_DOT,
)
from ..cypher_queries import (
    CYPHER_ANY_KEYLESS_STRUCTURE,
    CYPHER_ANY_SHARED_STRUCTURE,
    CYPHER_DELETE_ALL,
    CYPHER_DELETE_PROJECT,
    CYPHER_DELETE_PROJECT_CUT_OFF_UNITS,
    CYPHER_DELETE_PROJECT_CUT_OFF_UNITS_IF_GONE,
    CYPHER_DELETE_PROJECT_IF_ROOT,
    CYPHER_EXPORT_NODES,
    CYPHER_EXPORT_NODES_BY_IDS,
    CYPHER_EXPORT_NODES_PAGE,
    CYPHER_EXPORT_PROJECT_NODE_IDS,
    CYPHER_EXPORT_PROJECT_NODES,
    CYPHER_EXPORT_PROJECT_RELATIONSHIP_IDS,
    CYPHER_EXPORT_PROJECT_RELATIONSHIPS,
    CYPHER_EXPORT_RELATIONSHIPS,
    CYPHER_EXPORT_RELATIONSHIPS_BY_IDS,
    CYPHER_EXPORT_RELATIONSHIPS_PAGE,
    CYPHER_LIST_PROJECTS,
    CYPHER_MAX_NODE_ID,
    CYPHER_MAX_RELATIONSHIP_ID,
    CYPHER_PROJECT_ROOT_PATH,
    CYPHER_PURGE_CROSS_PROJECT_STRUCTURE,
    CYPHER_PURGE_CROSS_ROOT_STRUCTURE,
    CYPHER_PURGE_KEYLESS_STRUCTURE,
    build_create_node_query,
    build_create_relationship_query,
    build_create_relationships_returning_rows_query,
    build_merge_node_query,
    build_merge_relationship_query,
    build_missing_rel_endpoints_query,
    build_read_sites_query,
    build_update_site_less_relationship_query,
    build_update_sites_query,
    wrap_with_unwind,
)
from ..embedded_graph.connection import EmbeddedConnection
from ..embedded_graph.expressions import CompileError
from ..embedded_graph.lexer import CypherSyntaxError
from ..embedded_graph.native import NativeGraph, RelMerge
from ..embedded_graph.store import EmbeddedGraphUnsupported
from ..graph_dialects import (
    DIALECT_ARCADEDB,
    DIALECT_MEMGRAPH,
    DIALECT_NEO4J,
    DIALECT_SQLITE,
    GraphDialect,
    MemgraphDialect,
    get_dialect,
)
from ..mgclient_compat import MGCLIENT_AVAILABLE, mgclient
from ..stack.constants import MEMGRAPH_AUTH_FAILURE
from ..types_defs import (
    BatchParams,
    BatchWrapper,
    GraphData,
    GraphMetadata,
    NodeBatchRow,
    PropertyDict,
    PropertyParams,
    PropertyValue,
    QueryDict,
    QueryParams,
    RelBatchRow,
    ResultRow,
)
from ..utils.path_utils import project_roots_from_rows
from .cypher_guard import (
    check_arcadedb_plan,
    check_plan,
    memgraph_plan_operators,
    neo4j_plan_operators,
)
from .resource_cleanup import prune_unanchored_resources

if TYPE_CHECKING:
    from .neo4j_driver import Neo4jDriver

# Raised on purpose to end a command with its own exit code once it has told
# the user why; logging them as a failed write buried that message under a
# traceback (#2414). typer's are listed beside click's because a typer that
# vendors click raises its own copies (#1409). Ctrl+C is not here: it stops
# work that did not choose to stop.
_DELIBERATE_EXITS: tuple[type[BaseException], ...] = (
    SystemExit,
    click.exceptions.Exit,
    click.exceptions.Abort,
    click.ClickException,
    typer.Exit,
    typer.Abort,
)


def _apply_memory_limit(
    query: str, mb: int, dialect: GraphDialect | None = None
) -> str:
    """Bound a read's memory using the configured engine's syntax.

    Kept as a module-level function with a defaulted dialect because it is
    imported and called directly by tests and by callers that have no
    ingestor to hand.
    """
    return (dialect or get_dialect(settings.GRAPH_BACKEND)).apply_memory_limit(
        query, mb
    )


# Servers already named as unsupported in this process.
_warned_versions: set[str] = set()


def memgraph_version(conn: ConnectionProtocol) -> str | None:
    """The server's `SHOW VERSION`, or None when it cannot be read."""
    try:
        cursor = conn.cursor()
        try:
            cursor.execute(CYPHER_SHOW_VERSION)
            rows = cursor.fetchall()
        finally:
            cursor.close()
    except Exception:
        return None
    if not isinstance(rows, list) or not rows:
        return None
    first = rows[0]
    value = first[0] if isinstance(first, tuple) and first else None
    return value if isinstance(value, str) and value else None


def unsupported_memgraph_version(version: str) -> bool:
    """Whether a version string reads as a major below the supported one.

    Unparseable reads as supported: the check exists to name a known-old
    server, never to refuse one it cannot read.
    """
    major = version.split(".", 1)[0]
    return major.isdigit() and int(major) < MEMGRAPH_MIN_MAJOR_VERSION


def _group_by_merge_keys(
    rel_type: str, params_list: list[RelBatchRow]
) -> dict[tuple[str, ...], list[RelBatchRow]]:
    # Bucket rows by which of the relationship's merge-key props they carry.
    candidate = MERGE_KEY_PROPS_BY_REL.get(rel_type, ())
    if not candidate:
        return {(): params_list} if params_list else {}
    by_keys: defaultdict[tuple[str, ...], list[RelBatchRow]] = defaultdict(list)
    for row in params_list:
        props = row[KEY_PROPS] or {}
        by_keys[tuple(p for p in candidate if p in props)].append(row)
    return by_keys


def _native_graph(conn: ConnectionProtocol) -> NativeGraph | None:
    """The Rust extension's handle on an embedded connection's file, if any."""
    return conn.native if isinstance(conn, EmbeddedConnection) else None


@cache
def _note_memgraph_set_without_backend() -> None:
    # Once per process: a server opens an ingestor per request, and the
    # setting cannot change under it.
    logger.warning(
        f"Memgraph settings are set but GRAPH_BACKEND is not, so cgr is using the embedded SQLite graph at {settings.graph_db_file}, now the default engine instead of Memgraph. A graph indexed into Memgraph is not visible here. To keep using Memgraph, set GRAPH_BACKEND=memgraph and install 'code-graph-rag[memgraph]'; to keep the embedded graph, set GRAPH_BACKEND=sqlite. Either one silences this notice."
    )


def _row_indexes(results: Sequence[ResultRow]) -> set[int]:
    return {i for r in results if isinstance(i := r.get(KEY_ROW_INDEX), int)}


def _created_count(results: Sequence[ResultRow]) -> int:
    total = 0
    for r in results:
        created = r.get(KEY_CREATED, 0)
        if isinstance(created, int):
            total += created
    return total


# pymgclient 1.6 re-exports its C extension through `import *`, which a type
# checker cannot see into, so the exception types are bound once here.
# TransientError first appears in 1.6.0, hence the `pymgclient>=1.6.0` floor.
_MgclientError: type[Exception] = mgclient.Error
_MgclientDatabaseError: type[Exception] = mgclient.DatabaseError
_MgclientOperationalError: type[Exception] = mgclient.OperationalError
_MgclientTransientError: type[Exception] = mgclient.TransientError


def is_query_rejection(error: BaseException) -> bool:
    """Whether the engine refused the query itself, not the connection.

    A rejected query (a syntax or type error such as sorting on a list) can
    be fixed by asking for a different query; an unreachable server or a
    failed login or a missing permission cannot, so those must not trigger a
    regeneration. In mgclient, `OperationalError` (connection) subclasses
    `DatabaseError`; in neo4j, `AuthError` and `Forbidden` subclass
    `ClientError` (issue #2361). The embedded engine raises its own errors
    for a query it cannot parse or compile, and none for a connection.
    """
    if isinstance(error, (CypherSyntaxError, CompileError)):
        return True
    if isinstance(error, _MgclientDatabaseError):
        return not isinstance(error, _MgclientOperationalError)
    try:
        neo4j_exceptions = importlib.import_module(NEO4J_EXCEPTIONS_MODULE)
    except ImportError:
        return False
    return isinstance(error, neo4j_exceptions.ClientError) and not isinstance(
        error, (neo4j_exceptions.AuthError, neo4j_exceptions.Forbidden)
    )


def _missing_endpoints(row: ResultRow) -> str:
    return " and ".join(
        side
        for side, key in (
            ("source", KEY_FROM_MISSING),
            ("target", KEY_TO_MISSING),
        )
        if row.get(key) is True
    )


def _retry_transient[T](execute: Callable[[], T], *, quiet: bool = False) -> T:
    """Run `execute`, again after a doubling wait while Memgraph reports a
    transient conflict (issue #2441).

    The connection autocommits, so a statement rejected with TransientError
    changed nothing, and the error text itself asks for a retry once the
    conflicting transaction is finished. Every other error is raised at once.
    """
    for attempt in range(1, MG_TRANSIENT_RETRY_ATTEMPTS):
        try:
            return execute()
        except _MgclientTransientError as exc:
            delay = MG_TRANSIENT_RETRY_BASE_DELAY_S * 2 ** (attempt - 1)
            log = logger.debug if quiet else logger.warning
            log(
                f"Memgraph reported a conflicting transaction; retrying in {delay:.1f}s (attempt {attempt} of {MG_TRANSIENT_RETRY_ATTEMPTS}): {exc}"
            )
            time.sleep(delay)
    return execute()


class GraphUnavailableError(ConnectionError):
    """The graph engine refused the connection or never answered it.

    Raised at connect time with a message that says what to do, so every
    command prints one line instead of mgclient's traceback (#2443).
    """


def _log_failed_relationships(
    pattern: tuple[str, str, str, str, str],
    attempted: int,
    successful: int,
    failed_rows: Sequence[ResultRow] = (),
) -> None:
    # Every relationship type, not only CALLS: a lost edge of any other type
    # showed up only as a count in the INFO flush summary (issue #2400). The
    # rows named are the ones the endpoint lookup found without a node; the
    # head of the batch, listed before, was nearly always rows that had been
    # written (issue #2438).
    failed = attempted - successful
    if failed <= 0:
        return
    from_label, _, rel_type, to_label, _ = pattern
    logger.warning(
        f"Failed to create {failed} of {attempted} ({from_label})-[:{rel_type}]->({to_label}) relationships - an endpoint node did not exist when they were written"
    )
    named = [
        (row, missing) for row in failed_rows if (missing := _missing_endpoints(row))
    ][:FAILED_REL_ROWS_SHOWN]
    for index, (row, missing) in enumerate(named, start=1):
        logger.warning(
            f"  Failed {index}: {from_label}.{row.get(KEY_FROM_VAL)} -> {to_label}.{row.get(KEY_TO_VAL)} (missing {missing})"
        )
    if named and failed > len(named):
        logger.warning(f"  ... and {failed - len(named)} more")


type _Pattern = tuple[str, str, str, str, str]
type _Pair = tuple[str, str]
type _Site = tuple[int, int]
type _SiteIndex = dict[_Site, int]


#: Rows fetched at once while streaming an export (issue #3149).
EXPORT_PAGE_SIZE = 200_000


def _iter_id_paged(
    fetch: Callable[[str, PropertyParams | None], list[ResultRow]],
    page_query: str,
    params: PropertyParams,
    max_id: int,
    page_size: int = EXPORT_PAGE_SIZE,
) -> Generator[ResultRow, None, None]:
    """Yield *page_query* rows in id-range windows of ``$lo <= id < $hi``.

    Internal ids are not dense, so a window can be empty; each window is a
    cheap range scan, and every id from 0 to *max_id* is covered exactly once.
    """
    lo = 0
    while lo <= max_id:
        page_params: PropertyParams = dict(params or {})
        page_params.update({"lo": lo, "hi": lo + page_size})
        yield from fetch(page_query, page_params)
        lo += page_size


# IDs are much smaller than property rows. Reuse a batch across multiple
# payload pages without retaining all IDs for a large project.
EXPORT_ID_BATCH_SIZE = 200_000
SCOPED_ROW_PAGE_SIZE = 20_000


def _iter_rows_by_ids(
    fetch: Callable[[str, QueryParams | None], list[ResultRow]],
    scope_query: str,
    page_query: str,
    id_key: str,
    projects: Sequence[str],
) -> Generator[ResultRow, None, None]:
    """Read a batch of distinct IDs, then its rows, before seeking again."""
    after: int | None = None
    page_size = min(EXPORT_PAGE_SIZE, SCOPED_ROW_PAGE_SIZE)
    while True:
        params: PropertyParams = {
            KEY_PROJECT_NAMES: list(projects),
            "after_id": after,
            "id_limit": EXPORT_ID_BATCH_SIZE,
        }
        ids = [cast(int, row[id_key]) for row in fetch(scope_query, params)]
        if not ids:
            return
        for start in range(0, len(ids), page_size):
            yield from fetch(page_query, {"ids": ids[start : start + page_size]})
        if len(ids) < EXPORT_ID_BATCH_SIZE:
            return
        after = ids[-1]


class MemgraphIngestor:
    __slots__ = (
        "_conn_lock",
        "_node_flush_lock",
        "_executor",
        "_host",
        "_port",
        "_username",
        "_password",
        "_use_merge",
        "_dialect",
        "_driver",
        "_driver_lock",
        "_read_conn",
        "_read_lock",
        "_rel_count",
        "_rel_groups",
        "_site_indexes",
        "_sqlite_path",
        "batch_size",
        "conn",
        "node_buffer",
    )

    def __init__(
        self,
        host: str,
        port: int,
        batch_size: int = 1000,
        username: str | None = None,
        password: str | None = None,
        use_merge: bool = True,
        dialect: GraphDialect | None = None,
        sqlite_path: str | None = None,
    ):
        # The engine is resolved once here rather than read from settings at
        # each call site, so a single ingestor cannot straddle two dialects
        # mid-run if configuration changes underneath it.
        self._dialect = dialect or get_dialect(settings.GRAPH_BACKEND)
        # Only the engine the settings chose: a caller naming its own dialect
        # or file picked it on purpose.
        if (
            dialect is None
            and sqlite_path is None
            and self._dialect.name == DIALECT_SQLITE
            and settings.memgraph_set_without_backend
        ):
            _note_memgraph_set_without_backend()
        self._driver: Neo4jDriver | None = None
        self._driver_lock = threading.Lock()
        # The embedded engine's file; None reads SQLITE_GRAPH_PATH at connect.
        self._sqlite_path = sqlite_path
        self._read_conn: EmbeddedConnection | None = None
        # Guards opening the read connection only: the connection serializes
        # its own statements, so a slow generated query need not hold the
        # lock every write takes.
        self._read_lock = threading.Lock()
        self._host = host
        self._port = port
        self._username = username.strip() if username and username.strip() else None
        self._password = password.strip() if password and password.strip() else None
        # Only for the engine these credentials belong to: Neo4j
        # authenticates with NEO4J_USERNAME/NEO4J_PASSWORD, so a leftover
        # half-set MEMGRAPH_* pair must not stop a valid Neo4j
        # deployment from starting.
        if self._dialect.name == DIALECT_MEMGRAPH and (
            (self._username is None) != (self._password is None)
        ):
            raise ValueError(
                "Both username and password are required for authentication. Either provide both or neither."
            )
        if batch_size < 1:
            raise ValueError(ex.BATCH_SIZE)
        self.batch_size = batch_size
        self._use_merge = use_merge
        self._conn_lock = threading.Lock()
        self._node_flush_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self.conn: ConnectionProtocol | None = None
        self.node_buffer: list[tuple[str, dict[str, PropertyValue]]] = []
        # One writer per pattern. Keep only dense pairs from its last batch.
        self._site_indexes: dict[_Pattern, dict[_Pair, _SiteIndex]] = {}
        self._rel_count = 0
        self._rel_groups: defaultdict[
            tuple[str, str, str, str, str], list[RelBatchRow]
        ] = defaultdict(list)

    def __enter__(self) -> MemgraphIngestor:
        logger.debug(f"Connecting to Memgraph at {self._host}:{self._port}...")
        try:
            self.conn = self._create_connection()
        except GraphUnavailableError:
            raise
        except _MgclientError as e:
            raise GraphUnavailableError(self._unavailable_message(e)) from e
        except Exception as e:
            # The driver's error does not say where it tried to connect, and
            # the line that did is DEBUG now (issue #2398).
            logger.error(
                f"Could not connect to Memgraph at {self._host}:{self._port}: {e}"
            )
            raise
        # SQLite serializes writes. ArcadeDB can abort concurrent batches
        # touching the same vertex, even for different relationship types.
        if self._dialect.name not in (DIALECT_SQLITE, DIALECT_ARCADEDB):
            self._executor = ThreadPoolExecutor(
                max_workers=settings.FLUSH_THREAD_POOL_SIZE
            )
        logger.debug("Successfully connected to Memgraph.")
        # Memgraph only: the embedded engine answers `SHOW VERSION` with rows
        # of its own, which would be read as a version string.
        if self._dialect.name == DIALECT_MEMGRAPH:
            self._warn_if_unsupported(self.conn)
        return self

    def _warn_if_unsupported(self, conn: ConnectionProtocol) -> None:
        # Named once per server and process: a Memgraph older than cgr
        # supports otherwise fails each query it cannot parse with a bare
        # parser error (issue #2906).
        version = memgraph_version(conn)
        if version is None or not unsupported_memgraph_version(version):
            return
        endpoint = f"{self._host}:{self._port}:{version}"
        if endpoint in _warned_versions:
            return
        _warned_versions.add(endpoint)
        logger.warning(
            f"Memgraph {version} at {self._host}:{self._port} is not supported: cgr needs {MEMGRAPH_MIN_MAJOR_VERSION}.x or later, and a query this server cannot parse fails with a bare parser error (such as \"mismatched input '|'\" for a generated query's label alternation). Run `cgr daemon up` to start the supported server."
        )

    def _unavailable_message(self, error: Exception) -> str:
        # Memgraph refuses a login with the same exception type as a refused
        # connection, so only the message tells the two apart.
        address = f"{self._host}:{self._port}"
        if MEMGRAPH_AUTH_FAILURE in str(error):
            return f"Error: Memgraph at {address} refused the credentials ({error}). Set MEMGRAPH_USERNAME/MEMGRAPH_PASSWORD to the ones the stack was started with. `cgr doctor` checks the setup."
        return f"Error: cannot reach Memgraph at {address} ({error}). Start the stack with `cgr daemon up`, or set MEMGRAPH_HOST/MEMGRAPH_PORT. `cgr doctor` checks the setup."

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        try:
            if exc_type:
                if issubclass(exc_type, _DELIBERATE_EXITS):
                    # Kept at DEBUG with its traceback: a command may turn a
                    # real failure into its own message and an exit, and the
                    # cause should stay one LOGURU_LEVEL away.
                    logger.opt(exception=exc_val).debug(
                        ls.MG_DELIBERATE_EXIT.format(kind=exc_type.__name__)
                    )
                elif issubclass(exc_type, Exception):
                    logger.exception(ls.MG_EXCEPTION.format(error=exc_val))
                else:
                    # Ctrl+C or a cancelled task: the user stopped the run,
                    # and a traceback here read as a crash.
                    logger.warning(ls.MG_INTERRUPTED)
                # Best-effort flush: persist buffered nodes/relationships even when
                # an exception occurred. Catch broad Exception so a secondary flush
                # failure never masks the original.
                try:
                    self.flush_all()
                except Exception as flush_err:
                    logger.error(ls.MG_FLUSH_ERROR.format(error=flush_err))
            else:
                self.flush_all()
        finally:
            if self._executor:
                self._executor.shutdown(wait=True)
                self._executor = None
            if self._read_conn:
                self._read_conn.close()
                self._read_conn = None
            if self.conn:
                self.conn.close()
                logger.debug("\nDisconnected from Memgraph.")
            # Sessions handed to flush workers are closed by those
            # workers; the pooled driver behind them is owned here and
            # would otherwise leak its connection pool for the life of
            # the process.
            self.close_driver()

    async def __aenter__(self) -> MemgraphIngestor:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)

    @contextmanager
    def _get_cursor(self) -> Generator[CursorProtocol, None, None]:
        if not self.conn:
            raise ConnectionError("Not connected to Memgraph.")
        with self._conn_lock:
            cursor: CursorProtocol | None = None
            try:
                cursor = self.conn.cursor()
                yield cursor
            finally:
                if cursor:
                    cursor.close()

    def _cursor_to_results(self, cursor: CursorProtocol) -> list[ResultRow]:
        if not cursor.description:
            return []
        column_names = [desc.name for desc in cursor.description]
        return [
            dict[str, ResultValue](zip(column_names, row)) for row in cursor.fetchall()
        ]

    def _execute_query(
        self,
        query: str,
        params: QueryDict | None = None,
        *,
        schema: bool = False,
    ) -> list[ResultRow]:
        params = params or {}
        with self._get_cursor() as cursor:
            if schema:
                # The schema loop owns retries and reports the whole backlog.
                cursor.execute(query, params)
                return self._cursor_to_results(cursor)
            try:
                _retry_transient(partial(cursor.execute, query, params))
                return self._cursor_to_results(cursor)
            except Exception as e:
                if (
                    ERR_SUBSTR_ALREADY_EXISTS not in str(e).lower()
                    and "constraint" not in str(e).lower()
                ):
                    logger.error(f"!!! Cypher Error: {e}")
                    logger.error(ls.MG_CYPHER_QUERY.format(query=query))
                    logger.error(ls.MG_CYPHER_PARAMS.format(params=params))
                raise

    def _create_connection(self) -> ConnectionProtocol:
        """Open one connection for the configured engine.

        The parallel flush calls this once per worker, so whatever comes
        back must be safe to use from a single thread and cheap enough to
        create per flush group. For Neo4j that is a session drawn from a
        shared, pooled `Driver`; for Memgraph it is a real socket.
        """
        if self._dialect.name in (DIALECT_NEO4J, DIALECT_ARCADEDB):
            return self._neo4j_driver().connect()
        if self._dialect.name == DIALECT_SQLITE:
            return self._embedded_connection(read_only=False)
        if not MGCLIENT_AVAILABLE:
            raise GraphUnavailableError(ex.MGCLIENT_MISSING)
        if self._username is not None:
            conn = mgclient.connect(
                host=self._host,
                port=self._port,
                username=self._username,
                password=self._password,
            )
        else:
            conn = mgclient.connect(host=self._host, port=self._port)
        conn.autocommit = True
        return conn

    def sqlite_graph_path(self) -> str:
        return self._sqlite_path or str(settings.graph_db_file)

    def _embedded_connection(
        self, read_only: bool, heap_limit_mb: int | None = None
    ) -> EmbeddedConnection:
        path = self.sqlite_graph_path()
        try:
            return EmbeddedConnection(path, read_only, heap_limit_mb)
        except (sqlite3.Error, OSError, EmbeddedGraphUnsupported) as e:
            raise GraphUnavailableError(
                f"Error: cannot open the embedded graph at {path} ({e}). Set SQLITE_GRAPH_PATH to a writable file, or GRAPH_BACKEND=memgraph to use a server."
            ) from e

    def close_driver(self) -> None:
        """Release the Neo4j connection pool, if one was ever built.

        Sessions handed to flush workers are closed by those workers; the
        pooled driver behind them is owned by this object and would
        otherwise outlive it. A Memgraph run never builds one, so this is
        a no-op there.
        """
        driver = self._driver
        if driver is not None:
            driver.close()
            self._driver = None

    def _neo4j_driver(self) -> Neo4jDriver:
        """The process-wide Neo4j driver, created on first use.

        One `Driver` pools connections for the whole ingestor; creating one
        per flush group would defeat that pooling and open a new TCP
        connection per label.
        """
        from .neo4j_driver import Neo4jDriver as _Neo4jDriver

        # The parallel flush calls this from several worker threads at
        # once, so an unguarded `if self._driver is None` would build and
        # leak more than one connection pool.
        with self._driver_lock:
            if self._driver is not None:
                return self._driver
            if self._dialect.name == DIALECT_ARCADEDB:
                if not settings.ARCADEDB_USERNAME or not settings.ARCADEDB_PASSWORD:
                    raise ValueError(
                        "Set both ARCADEDB_USERNAME and ARCADEDB_PASSWORD for ArcadeDB."
                    )
                self._driver = _Neo4jDriver(
                    uri=settings.ARCADEDB_URI,
                    username=settings.ARCADEDB_USERNAME,
                    password=settings.ARCADEDB_PASSWORD,
                    database=settings.ARCADEDB_DATABASE,
                )
            else:
                self._driver = _Neo4jDriver(
                    uri=settings.NEO4J_URI,
                    username=settings.NEO4J_USERNAME,
                    password=settings.NEO4J_PASSWORD,
                    database=settings.NEO4J_DATABASE,
                )
            return self._driver

    def _execute_batch_on(
        self,
        conn: ConnectionProtocol,
        query: str,
        params_list: Sequence[BatchParams],
    ) -> None:
        if not params_list:
            return
        cursor = None
        try:
            cursor = conn.cursor()
            _retry_transient(
                partial(
                    cursor.execute,
                    wrap_with_unwind(query),
                    BatchWrapper(batch=params_list),
                )
            )
        except Exception as e:
            if ERR_SUBSTR_ALREADY_EXISTS not in str(e).lower():
                logger.error(ls.MG_BATCH_ERROR.format(error=e))
                logger.error(ls.MG_CYPHER_QUERY.format(query=query))
                if len(params_list) > 10:
                    logger.error(
                        f"    Params (first 10 of {len(params_list)}): {params_list[:10]}..."
                    )
                else:
                    logger.error(ls.MG_CYPHER_PARAMS.format(params=params_list))
            raise
        finally:
            if cursor:
                cursor.close()

    def _execute_batch_with_return_on(
        self,
        conn: ConnectionProtocol,
        query: str,
        params_list: Sequence[BatchParams],
    ) -> list[ResultRow]:
        if not params_list:
            return []
        cursor = None
        try:
            cursor = conn.cursor()
            _retry_transient(
                partial(
                    cursor.execute,
                    wrap_with_unwind(query),
                    BatchWrapper(batch=params_list),
                )
            )
            return self._cursor_to_results(cursor)
        except Exception as e:
            logger.error(ls.MG_BATCH_ERROR.format(error=e))
            logger.error(ls.MG_CYPHER_QUERY.format(query=query))
            raise
        finally:
            if cursor:
                cursor.close()

    def clean_database(self) -> None:
        logger.info("--- Cleaning database... ---")
        self._site_indexes.clear()
        self._execute_query(CYPHER_DELETE_ALL)
        logger.info("--- Database cleaned. ---")

    def list_projects(self) -> list[str]:
        result = self.fetch_all(CYPHER_LIST_PROJECTS)
        return [str(r[KEY_NAME]) for r in result]

    def list_project_roots(self) -> dict[str, str | None]:
        return project_roots_from_rows(self.fetch_all(CYPHER_LIST_PROJECTS))

    def delete_project(
        self,
        project_name: str,
        expected_root: str | None = None,
        own_run_id: str = "",
    ) -> bool:
        """Delete one project; when `expected_root` is given, only if it still
        names that root (issue #2479).

        The conditional form puts the root check inside the delete statement,
        so a concurrent sync repointing the project's root between `cgr
        prune`'s check and its purge leaves the project alone. It returns
        whether the project was deleted: False when no project of that name
        holds that root, or when one of that name is still there after the
        delete, which is what a run of it that began writing leaves (the
        statement checks for one, all but `own_run_id`, the caller's own
        marker). Only a delete that fired runs the cut-off sweep, which
        matches by name and would otherwise take a live project's units. The
        unconditional form keeps returning True for every caller that
        ignores the answer.
        """
        from ..deployment.linking import active, refresh

        logger.info(f"--- Deleting project: {project_name} ---")
        self._site_indexes.clear()
        name_params: dict[str, PropertyValue] = {KEY_PROJECT_NAME: project_name}
        if expected_root is not None and not self._project_has_root(
            project_name, expected_root
        ):
            logger.info(ls.MG_PROJECT_NOT_DELETED.format(project_name=project_name))
            return False
        # The last manifest may be the one being deleted. Its host and
        # database decisions join nodes belonging to other projects.
        from ..messaging import linking

        rules = linking.stored(self)
        deployed = active(self)
        if expected_root is None:
            self._execute_query(CYPHER_DELETE_PROJECT, name_params)
        else:
            self._execute_query(
                CYPHER_DELETE_PROJECT_IF_ROOT,
                {
                    KEY_PROJECT_NAME: project_name,
                    KEY_EXPECTED_ROOT: expected_root,
                    KEY_RUN_ID: own_run_id,
                },
            )
            if self.fetch_all(CYPHER_PROJECT_ROOT_PATH, name_params):
                # Repointed between the read above and the delete: the
                # delete matched nothing, and the project is live.
                logger.info(ls.MG_PROJECT_NOT_DELETED.format(project_name=project_name))
                return False
        # The conditional form's sweep re-checks in its own statement that no
        # project of the name exists, so one a sync recreated since the read
        # above keeps its units.
        sweep_params: dict[str, PropertyValue] = {
            KEY_PROJECT_NAME: project_name,
            KEY_PROJECT_PREFIX: f"{project_name}{SEPARATOR_DOT}",
        }
        if expected_root is None:
            self._execute_query(CYPHER_DELETE_PROJECT_CUT_OFF_UNITS, sweep_params)
        else:
            self._execute_query(
                CYPHER_DELETE_PROJECT_CUT_OFF_UNITS_IF_GONE,
                sweep_params | {KEY_RUN_ID: own_run_id},
            )
        # Shared prefix-less nodes (Resources, ExternalModules) only lose
        # their edges above; drop the ones this project alone anchored.
        prune_unanchored_resources(self)
        self._execute_query(CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES)
        if rules.pop(project_name, None) is not None:
            linking.refresh(self, self, rules)
        if deployed:
            refresh(self)
        logger.info(f"--- Project {project_name} deleted. ---")
        return True

    def _project_has_root(self, project_name: str, root: str) -> bool:
        rows = self.fetch_all(
            CYPHER_PROJECT_ROOT_PATH, {KEY_PROJECT_NAME: project_name}
        )
        return any(row.get(KEY_ROOT_PATH) == root for row in rows)

    def ensure_constraints(self) -> int:
        """Ensure the schema; returns how many legacy Folder/File nodes the
        issue #897 migration purged, so a caller knows whether the graph
        lost structure it must rebuild."""
        logger.info("Ensuring constraints...")
        existing = self._execute_query(self._dialect.show_constraints())
        purged = self._migrate_legacy_path_keys(existing)
        indexes = [
            *NODE_UNIQUE_CONSTRAINTS.items(),
            *((label, KEY_NAME) for label in NODE_NAME_INDEXES),
            *((label, KEY_PATH) for label in NODE_PATH_INDEXES),
        ]
        if self._dialect.name == DIALECT_MEMGRAPH:
            self._ensure_memgraph_schema(existing, indexes)
        else:
            self._ensure_generic_schema(indexes)
        return purged

    def _ensure_generic_schema(self, indexes: list[tuple[str, str]]) -> None:
        for label, prop in NODE_UNIQUE_CONSTRAINTS.items():
            try:
                self._execute_query(self._dialect.create_constraint(label, prop))
            except Exception:  # noqa: S110 - _execute_query logged it; DDL failure must not stop ingestion
                pass
        logger.info(ls.MG_CONSTRAINTS_DONE)
        logger.info("Ensuring label-property indexes for MERGE performance...")
        for label, prop in indexes:
            try:
                self._execute_query(self._dialect.create_index(label, prop))
            except Exception:  # noqa: S110 - best effort on other engines
                pass
        logger.info(ls.MG_INDEXES_DONE)

    def _apply_pending_schema_ddl(self, pending: dict[str, str]) -> None:
        while pending:
            key = next(iter(pending))
            try:
                self._execute_query(pending[key], schema=True)
            except _MgclientDatabaseError as error:
                if ERR_SUBSTR_ALREADY_EXISTS not in str(error).lower():
                    raise
            del pending[key]

    def _ensure_memgraph_schema(
        self, existing: list[ResultRow], indexes: list[tuple[str, str]]
    ) -> None:
        index_rows = self._execute_query(MemgraphDialect.show_indexes())
        constraints = {
            f"{label}.{prop}": self._dialect.create_constraint(label, prop)
            for label, prop in NODE_UNIQUE_CONSTRAINTS.items()
            if not any(
                self._dialect.constraint_row_matches(row, label, prop)
                for row in existing
            )
        }
        missing_indexes = {
            f"{label}.{prop}": self._dialect.create_index(label, prop)
            for label, prop in indexes
            if not any(
                MemgraphDialect.index_row_matches(row, label, prop)
                for row in index_rows
            )
        }

        def create_missing() -> None:
            # One retry budget covers the whole schema. Resume at the first
            # uncommitted statement after losing exclusive access.
            self._apply_pending_schema_ddl(constraints)
            self._apply_pending_schema_ddl(missing_indexes)

        try:
            _retry_transient(create_missing, quiet=True)
        except _MgclientError as error:
            names = ", ".join(missing_indexes)
            if constraints:
                raise GraphUnavailableError(
                    f"Cannot enforce uniqueness for {', '.join(constraints)}. "
                    f"Pending indexes: {names}. "
                    f"Stopped before ingestion. Retry once competing transactions finish. {error}"
                ) from error
            logger.warning(
                f"Could not create indexes for {names}. MERGE and lookups may be slow "
                f"until a later sync creates them. {error}"
            )
            return
        logger.info(ls.MG_CONSTRAINTS_DONE)
        logger.info(ls.MG_INDEXES_DONE)

    def _migrate_legacy_path_keys(self, existing_rows: list[ResultRow]) -> int:
        """Retire the superseded Folder/File relative-path keys (issue #897).

        A database that still enforces the legacy constraints was written by
        the old key, which merged same-layout projects onto shared nodes; the
        leftover constraint would also reject the second same-relative-path
        node the current scheme creates. Merged nodes cannot be split, so
        they are purged along with keyless legacy rows; re-indexing rebuilds
        them with per-project identity. Dropping a constraint is idempotent
        in Memgraph, so any failure here is real and propagates. The purge
        keys off the data, not the constraints: damage outlives the schema
        when an earlier partial upgrade already dropped them.
        """
        # Carry the server's own name for each match: engines that drop by
        # name (Neo4j) must drop the constraint that actually exists, not
        # one whose name we derived -- a legacy constraint predates this
        # code and may be named anything.
        legacy_present: list[tuple[str, str, str | None]] = []
        for label, prop in LEGACY_NODE_CONSTRAINTS:
            for row in existing_rows:
                if self._dialect.constraint_row_matches(row, label, prop):
                    legacy_present.append(
                        (label, prop, self._dialect.constraint_row_name(row))
                    )
                    break
        for label, prop, discovered_name in legacy_present:
            self._execute_query(
                self._dialect.drop_constraint(label, prop, discovered_name)
            )
        # With a legacy constraint in force no current sync has written here,
        # so every shared node is the old key's merge. Without one, current
        # data shares a node between projects over the same files, and only a
        # node outside an owner's tree is legacy (issue #3025).
        if legacy_present:
            cross_project_purge = CYPHER_PURGE_CROSS_PROJECT_STRUCTURE
            damaged = True
        else:
            cross_project_purge = CYPHER_PURGE_CROSS_ROOT_STRUCTURE
            damaged = bool(self._execute_query(CYPHER_ANY_SHARED_STRUCTURE)) or bool(
                self._execute_query(CYPHER_ANY_KEYLESS_STRUCTURE)
            )
        if not damaged:
            return 0
        purged = 0
        for purge_query in (cross_project_purge, CYPHER_PURGE_KEYLESS_STRUCTURE):
            rows = self._execute_query(purge_query)
            if rows:
                purged += int(str(rows[0][KEY_PURGED]))
        if purged:
            logger.warning(
                f"Purged {purged} Folder/File node(s) written by the superseded relative-path key (issue #897); re-run with --update-graph for affected projects to rebuild their containment."
            )
        return purged

    def ensure_node_batch(
        self, label: str, properties: dict[str, PropertyValue]
    ) -> None:
        self.node_buffer.append((label, properties))
        if len(self.node_buffer) >= self.batch_size:
            logger.debug(
                "Node buffer reached batch size ({size}). Performing incremental flush.",
                size=self.batch_size,
            )
            self.flush_nodes()

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: dict[str, PropertyValue] | None = None,
    ) -> None:
        from_label, from_key, from_val = from_spec
        to_label, to_key, to_val = to_spec
        pattern = (from_label, from_key, rel_type, to_label, to_key)
        # SET += (and the SQLite writer's json_patch) preserves omitted keys.
        # When a second pass resolves the same site, replace the whole verdict.
        if (
            self._use_merge
            and properties
            and KEY_RESOLUTION in properties
            and rel_type in RESOLUTION_RELATIONSHIPS
        ):
            properties = {**dict.fromkeys(RESOLUTION_EVIDENCE), **properties}
        self._rel_groups[pattern].append(
            RelBatchRow(from_val=from_val, to_val=to_val, props=properties or {})
        )
        self._rel_count += 1
        if self._rel_count >= self.batch_size:
            logger.debug(
                "Relationship buffer reached batch size ({size}). Performing incremental flush.",
                size=self.batch_size,
            )
            self.flush_nodes()
            self.flush_relationships()

    def _flush_node_label_group(
        self,
        label: str,
        props_list: list[dict[str, PropertyValue]],
        conn: ConnectionProtocol | None = None,
    ) -> tuple[int, int]:
        if not props_list:
            return 0, 0

        id_key = NODE_UNIQUE_CONSTRAINTS.get(label)
        if not id_key:
            logger.warning(
                f"No unique constraint defined for label '{label}'. Skipping flush."
            )
            return 0, len(props_list)

        batch_rows: list[NodeBatchRow] = []
        skipped = 0
        for props in props_list:
            if id_key not in props:
                logger.warning(
                    f"Skipping {label} node missing required '{id_key}' property (keys: {list(props.keys())})"
                )
                skipped += 1
                continue
            row_props: PropertyDict = {k: v for k, v in props.items() if k != id_key}
            batch_rows.append(NodeBatchRow(id=props[id_key], props=row_props))

        if not batch_rows:
            return 0, skipped

        build_query = (
            build_merge_node_query if self._use_merge else build_create_node_query
        )
        query = build_query(label, id_key)
        target_conn = conn or self.conn
        if not target_conn:
            logger.warning(
                f"No database connection for label '{label}', skipping flush."
            )
            return 0, skipped + len(batch_rows)
        lock = self._conn_lock if conn is None else nullcontext()
        with lock:
            self._write_node_rows(target_conn, label, id_key, query, batch_rows)
        return len(batch_rows), skipped

    def _write_node_rows(
        self,
        conn: ConnectionProtocol,
        label: str,
        id_key: str,
        query: str,
        batch_rows: list[NodeBatchRow],
    ) -> None:
        # The Rust extension writes the same rows when it can (native.py).
        native = _native_graph(conn) if self._use_merge else None
        if native is None or not native.merge_nodes(label, id_key, batch_rows):
            self._execute_batch_on(conn, query, batch_rows)

    def _flush_node_group_with_own_conn(
        self,
        label: str,
        props_list: list[dict[str, PropertyValue]],
    ) -> tuple[int, int]:
        conn = self._create_connection()
        try:
            return self._flush_node_label_group(label, props_list, conn=conn)
        finally:
            conn.close()

    def _flush_rel_group_with_own_conn(
        self,
        pattern: tuple[str, str, str, str, str],
        params_list: list[RelBatchRow],
    ) -> tuple[int, int]:
        conn = self._create_connection()
        try:
            return self._flush_rel_pattern_group(pattern, params_list, conn=conn)
        finally:
            conn.close()

    def flush_nodes(self) -> None:
        with self._node_flush_lock:
            self._flush_nodes()

    def _flush_nodes(self) -> None:
        if not self.node_buffer:
            return

        buffer_size = len(self.node_buffer)
        buffered_nodes = self.node_buffer[:buffer_size]
        nodes_by_label: defaultdict[str, list[dict[str, PropertyValue]]] = defaultdict(
            list
        )
        for label, props in buffered_nodes:
            nodes_by_label[label].append(props)

        if self._executor and len(nodes_by_label) > 1:
            outcome = self._flush_node_groups_parallel(self._executor, nodes_by_label)
        else:
            outcome = self._flush_node_groups_serial(nodes_by_label)
        flushed_total, skipped_total, failed_labels, first_error = outcome

        logger.info(f"Flushed {flushed_total} of {buffer_size} buffered nodes.")
        if skipped_total:
            logger.info(
                f"Skipped {skipped_total} buffered nodes due to missing identifiers or constraints."
            )
        self.node_buffer[:buffer_size] = [
            node for node in buffered_nodes if node[0] in failed_labels
        ]

        if first_error is not None:
            raise first_error

    def _flush_node_groups_parallel(
        self,
        executor: ThreadPoolExecutor,
        nodes_by_label: dict[str, list[dict[str, PropertyValue]]],
    ) -> tuple[int, int, set[str], Exception | None]:
        # Each label group on its own connection; a failed label keeps its
        # buffered nodes for a retry, and the first failure is re-raised.
        logger.debug(
            f"Parallel flushing {len(nodes_by_label)} label groups with {settings.FLUSH_THREAD_POOL_SIZE} workers"
        )
        futures = {
            executor.submit(
                self._flush_node_group_with_own_conn, label, props_list
            ): label
            for label, props_list in nodes_by_label.items()
        }
        flushed_total = 0
        skipped_total = 0
        failed_labels: set[str] = set()
        first_error: Exception | None = None
        for future in as_completed(futures):
            label = futures[future]
            try:
                flushed, skipped = future.result()
            except Exception as e:
                failed_labels.add(label)
                logger.error(ls.MG_LABEL_FLUSH_ERROR.format(label=label, error=e))
                if first_error is None:
                    first_error = e
                continue
            flushed_total += flushed
            skipped_total += skipped
        return flushed_total, skipped_total, failed_labels, first_error

    def _flush_node_groups_serial(
        self, nodes_by_label: dict[str, list[dict[str, PropertyValue]]]
    ) -> tuple[int, int, set[str], Exception | None]:
        flushed_total = 0
        skipped_total = 0
        failed_labels: set[str] = set()
        first_error: Exception | None = None
        for label, props_list in nodes_by_label.items():
            try:
                flushed, skipped = self._flush_node_label_group(label, props_list)
            except Exception as e:
                failed_labels.add(label)
                logger.error(ls.MG_LABEL_FLUSH_ERROR.format(label=label, error=e))
                if first_error is None:
                    first_error = e
                continue
            flushed_total += flushed
            skipped_total += skipped
        return flushed_total, skipped_total, failed_labels, first_error

    def _flush_rel_pattern_group(
        self,
        pattern: tuple[str, str, str, str, str],
        params_list: list[RelBatchRow],
        conn: ConnectionProtocol | None = None,
    ) -> tuple[int, int]:
        from_label, from_key, rel_type, to_label, to_key = pattern
        has_props = any(p[KEY_PROPS] for p in params_list)
        if self._use_merge:
            by_keys = _group_by_merge_keys(rel_type, params_list)
            if len(by_keys) > 1:
                # Rows for the same endpoints may carry different distinguishing
                # props (issue #722); flush each merge-key signature on its own so
                # a prop absent from one row is not dropped from the key for the
                # rest, which would re-collapse the parallel provenance edges.
                # Pass `conn` through unchanged to preserve the lock semantics.
                totals = [
                    self._flush_rel_pattern_group(pattern, rows, conn=conn)
                    for rows in by_keys.values()
                ]
                return sum(t for t, _ in totals), sum(s for _, s in totals)
            merge_key_props = next(iter(by_keys), ())
            site_keys = MERGE_KEY_PROPS_BY_REL.get(rel_type, ())
            if site_keys and not merge_key_props:
                return self._merge_site_less_rows(pattern, site_keys, params_list, conn)
            query = build_merge_relationship_query(
                from_label,
                from_key,
                rel_type,
                to_label,
                to_key,
                has_props,
                merge_key_props=merge_key_props,
            )
            merge = RelMerge(merge_key_props, has_props)
            if (
                self._dialect.name == DIALECT_MEMGRAPH
                and merge_key_props
                == site_keys
                == (
                    KEY_LINE,
                    KEY_COL,
                )
            ):
                return self._merge_located_rows(
                    pattern, query, params_list, conn, merge
                )
        else:
            query = build_create_relationship_query(
                from_label, from_key, rel_type, to_label, to_key, has_props
            )
            merge = None
        return self._execute_rel_pattern_query(pattern, query, params_list, conn, merge)

    @staticmethod
    def _group_located_rows(
        rows: list[RelBatchRow],
    ) -> defaultdict[_Pair, list[RelBatchRow]]:
        groups: defaultdict[_Pair, list[RelBatchRow]] = defaultdict(list)
        for row in rows:
            src, dst = row[KEY_FROM_VAL], row[KEY_TO_VAL]
            if not (isinstance(src, str) and isinstance(dst, str)):
                groups.clear()
                return groups
            groups[src, dst].append(row)
        return groups

    def _read_existing_sites(
        self, conn: ConnectionProtocol, pattern: _Pattern, sample: RelBatchRow
    ) -> _SiteIndex | None:
        sites: _SiteIndex = {}
        existing = self._execute_batch_with_return_on(
            conn, build_read_sites_query(*pattern), [sample]
        )
        for item in existing:
            line, col, edge = (
                item.get(KEY_LINE),
                item.get(KEY_COL),
                item.get(KEY_ID),
            )
            if isinstance(line, int) and isinstance(col, int) and isinstance(edge, int):
                sites[line, col] = edge
        if len(sites) != len(existing):
            # Older graphs can have duplicate or non-integer sites.
            # Let MERGE update every matching relationship.
            return None
        return sites

    def _select_dense_groups(
        self,
        rows: list[RelBatchRow],
        target: ConnectionProtocol | None,
        previous: dict[_Pair, _SiteIndex],
    ) -> tuple[defaultdict[_Pair, list[RelBatchRow]], dict[_Pair, list[RelBatchRow]]]:
        if not target or (not previous and len(rows) < MG_DENSE_SITE_THRESHOLD):
            return defaultdict(list), {}
        groups = self._group_located_rows(rows)
        current = {
            pair: group
            for pair, group in groups.items()
            if pair in previous or len(group) >= MG_DENSE_SITE_THRESHOLD
        }
        return groups, current

    def _merge_dense_pair(
        self,
        target: ConnectionProtocol,
        pattern: _Pattern,
        group: list[RelBatchRow],
        sites: _SiteIndex | None,
    ) -> tuple[int, _SiteIndex | None] | None:
        if sites is None:
            sites = self._read_existing_sites(target, pattern, group[0])
        if sites is None:
            return None
        count = self._write_located_pair(target, pattern, group, sites)
        if count is None:
            return None
        if count == len(group):
            return count, sites
        missing = self._missing_endpoint_rows(target, pattern, group)
        _log_failed_relationships(pattern, len(group), count, missing)
        return count, None

    def _merge_located_rows(
        self,
        pattern: _Pattern,
        query: str,
        rows: list[RelBatchRow],
        conn: ConnectionProtocol | None,
        merge: RelMerge,
    ) -> tuple[int, int]:
        # MERGE scans all parallel edges for each site. Only pay for a
        # separate lookup on pairs numerous enough to justify the round trip.
        previous = self._site_indexes.pop(pattern, {})
        target = conn or self.conn
        groups, current = self._select_dense_groups(rows, target, previous)
        if not current or not target:
            return self._execute_rel_pattern_query(pattern, query, rows, conn, merge)

        retained: dict[_Pair, _SiteIndex] = {}
        written = 0
        lock = self._conn_lock if conn is None else nullcontext()
        with lock:
            for pair, group in current.items():
                outcome = self._merge_dense_pair(
                    target, pattern, group, previous.get(pair)
                )
                if outcome is None:
                    continue
                count, retained_sites = outcome
                if retained_sites is not None:
                    retained[pair] = retained_sites
                written += count
                del groups[pair]
        self._site_indexes[pattern] = retained
        ordinary = [row for group in groups.values() for row in group]
        if ordinary:
            _, merged = self._execute_rel_pattern_query(
                pattern, query, ordinary, conn, merge
            )
            written += merged
        return len(rows), written

    @staticmethod
    def _fold_located_rows(
        rows: list[RelBatchRow],
    ) -> tuple[dict[_Site, RelBatchRow], defaultdict[_Site, int]] | None:
        # Fold repeats in input order just as successive SET += writes do.
        counts: defaultdict[_Site, int] = defaultdict(int)
        folded: dict[_Site, RelBatchRow] = {}
        for row in rows:
            props = row[KEY_PROPS]
            line, col = props.get(KEY_LINE), props.get(KEY_COL)
            if not isinstance(line, int) or not isinstance(col, int):
                return None
            key = line, col
            counts[key] += 1
            if key in folded:
                folded[key][KEY_PROPS].update(props)
            else:
                folded[key] = RelBatchRow(
                    from_val=row[KEY_FROM_VAL],
                    to_val=row[KEY_TO_VAL],
                    props=props.copy(),
                )
        return folded, counts

    @staticmethod
    def _partition_located_rows(
        folded: dict[_Site, RelBatchRow], sites: _SiteIndex
    ) -> tuple[list[RelBatchRow], list[RelBatchRow], list[_Site]]:
        new: list[RelBatchRow] = []
        keys: list[_Site] = []
        updates: list[RelBatchRow] = []
        for key, entry in folded.items():
            if key in sites:
                entry[KEY_EDGE_ID] = sites[key]
                updates.append(entry)
            else:
                entry[KEY_ROW_INDEX] = len(new)
                new.append(entry)
                keys.append(key)
        return updates, new, keys

    def _create_located_rows(
        self,
        conn: ConnectionProtocol,
        pattern: _Pattern,
        new: list[RelBatchRow],
        keys: list[_Site],
        counts: dict[_Site, int],
        sites: _SiteIndex,
    ) -> int:
        written = 0
        query = build_create_relationships_returning_rows_query(
            *pattern, return_id=True
        )
        for result in self._execute_batch_with_return_on(conn, query, new):
            index, edge = result.get(KEY_ROW_INDEX), result.get(KEY_ID)
            if isinstance(index, int) and isinstance(edge, int):
                key = keys[index]
                sites[key] = edge
                written += counts[key]
        return written

    def _write_located_pair(
        self,
        conn: ConnectionProtocol,
        pattern: _Pattern,
        rows: list[RelBatchRow],
        sites: _SiteIndex,
    ) -> int | None:
        folded_pair = self._fold_located_rows(rows)
        if folded_pair is None:
            return None
        folded, counts = folded_pair
        updates, new, keys = self._partition_located_rows(folded, sites)

        written = 0
        if updates:
            updated = _created_count(
                self._execute_batch_with_return_on(
                    conn, build_update_sites_query(*pattern), updates
                )
            )
            if updated != len(updates):
                # A cached edge disappeared. MERGE the original rows again
                # before any CREATE, restoring the missing site if possible.
                return None
            written = len(rows) - sum(counts[k] for k in keys)
        if new:
            written += self._create_located_rows(
                conn, pattern, new, keys, counts, sites
            )
        return written

    def _execute_rel_pattern_query(
        self,
        pattern: tuple[str, str, str, str, str],
        query: str,
        params_list: list[RelBatchRow],
        conn: ConnectionProtocol | None,
        merge: RelMerge | None = None,
    ) -> tuple[int, int]:
        target_conn = conn or self.conn
        if not target_conn:
            logger.warning(ls.MG_NO_CONN_RELS.format(pattern=pattern))
            return len(params_list), 0
        lock = self._conn_lock if conn is None else nullcontext()
        indexed: list[RelBatchRow] = []
        for index, row in enumerate(params_list):
            entry = row.copy()
            entry[KEY_ROW_INDEX] = index
            indexed.append(entry)
        with lock:
            # `merge` says what the MERGE query was built from, so the Rust
            # extension can write the same rows (native.py).
            native = _native_graph(target_conn) if merge is not None else None
            created = (
                native.merge_relationships(pattern, merge, indexed)
                if native is not None and merge is not None
                else None
            )
            if created is None:
                results = self._execute_batch_with_return_on(
                    target_conn, query, indexed
                )
                created = _created_count(results)
            batch_successful = created
            failed_rows = (
                self._missing_endpoint_rows(target_conn, pattern, params_list)
                if batch_successful < len(params_list)
                else []
            )

        _log_failed_relationships(
            pattern, len(params_list), batch_successful, failed_rows
        )

        return len(params_list), batch_successful

    def _merge_site_less_rows(
        self,
        pattern: tuple[str, str, str, str, str],
        site_keys: tuple[str, ...],
        params_list: list[RelBatchRow],
        conn: ConnectionProtocol | None,
    ) -> tuple[int, int]:
        # Rows without the site keys land on the pair's site-less edge, made
        # when there is none, and never on a located one: a MERGE on the
        # endpoints alone set their properties, `resolution` among them, on
        # every site of the pair (issue #2879). index.bin keys them the same
        # way. The Rust extension does not take this case, so it runs Cypher.
        target_conn = conn or self.conn
        if not target_conn:
            logger.warning(ls.MG_NO_CONN_RELS.format(pattern=pattern))
            return len(params_list), 0
        from_label, from_key, rel_type, to_label, to_key = pattern
        lock = self._conn_lock if conn is None else nullcontext()
        indexed = [
            RelBatchRow(**row, row_index=index) for index, row in enumerate(params_list)
        ]
        with lock:
            updated = _row_indexes(
                self._execute_batch_with_return_on(
                    target_conn,
                    build_update_site_less_relationship_query(
                        from_label, from_key, rel_type, to_label, to_key, site_keys
                    ),
                    indexed,
                )
            )
            # One new edge per pair, carrying each of its rows' properties
            # with the later one winning, as repeated writes to an edge do.
            new_edges: dict[tuple[str, str], RelBatchRow] = {}
            rows_per_pair: defaultdict[tuple[str, str], int] = defaultdict(int)
            for index, row in enumerate(params_list):
                if index in updated:
                    continue
                pair = (str(row[KEY_FROM_VAL]), str(row[KEY_TO_VAL]))
                rows_per_pair[pair] += 1
                first = new_edges.get(pair)
                new_edges[pair] = (
                    RelBatchRow(**row, row_index=index)
                    if first is None
                    else RelBatchRow(
                        from_val=first[KEY_FROM_VAL],
                        to_val=first[KEY_TO_VAL],
                        props={**first[KEY_PROPS], **row[KEY_PROPS]},
                        row_index=first.get(KEY_ROW_INDEX, index),
                    )
                )
            created = _row_indexes(
                self._execute_batch_with_return_on(
                    target_conn,
                    build_create_relationships_returning_rows_query(
                        from_label, from_key, rel_type, to_label, to_key
                    ),
                    list(new_edges.values()),
                )
            )
            written = len(updated) + sum(
                rows_per_pair[pair]
                for pair, row in new_edges.items()
                if row.get(KEY_ROW_INDEX) in created
            )
            failed_rows = (
                self._missing_endpoint_rows(target_conn, pattern, params_list)
                if written < len(params_list)
                else []
            )

        _log_failed_relationships(pattern, len(params_list), written, failed_rows)
        return len(params_list), written

    def _missing_endpoint_rows(
        self,
        conn: ConnectionProtocol,
        pattern: tuple[str, str, str, str, str],
        params_list: list[RelBatchRow],
    ) -> list[ResultRow]:
        # Only runs for a batch that lost rows. It is a diagnostic: the write
        # already happened, so a failed lookup must not fail the flush, and
        # the count of lost rows is still reported without it.
        from_label, from_key, rel_type, to_label, to_key = pattern
        query = build_missing_rel_endpoints_query(
            from_label, from_key, to_label, to_key, FAILED_REL_ROWS_SHOWN
        )
        try:
            return self._execute_batch_with_return_on(conn, query, params_list)
        except Exception as e:
            logger.warning(f"Could not look up which {rel_type} rows were lost: {e}")
            return []

    def flush_relationships(self) -> None:
        if not self._rel_count:
            return

        if self._executor and len(self._rel_groups) > 1:
            _attempted, total_successful, first_error = self._flush_rel_groups_parallel(
                self._executor
            )
        else:
            _attempted, total_successful, first_error = self._flush_rel_groups_serial()

        # Failed is what the total lacks, so the rows of a group whose write
        # raised (never attempted) count too, and the three numbers add up.
        logger.info(
            f"Flushed {self._rel_count} relationships ({total_successful} successful, {self._rel_count - total_successful} failed)."
        )
        self._rel_count = 0
        self._rel_groups.clear()

        if first_error is not None:
            self._site_indexes.clear()
            raise first_error

    def _flush_rel_groups_parallel(
        self, executor: ThreadPoolExecutor
    ) -> tuple[int, int, Exception | None]:
        # Each pattern group on its own connection; every group still runs
        # when one fails, and the first failure is re-raised by the caller.
        logger.debug(
            f"Parallel flushing {len(self._rel_groups)} relationship groups with {settings.FLUSH_THREAD_POOL_SIZE} workers"
        )
        futures = {
            executor.submit(
                self._flush_rel_group_with_own_conn, pattern, params_list
            ): pattern
            for pattern, params_list in self._rel_groups.items()
        }
        total_attempted = 0
        total_successful = 0
        first_error: Exception | None = None
        for future in as_completed(futures):
            pattern = futures[future]
            try:
                attempted, successful = future.result()
            except Exception as e:
                logger.error(ls.MG_REL_FLUSH_ERROR.format(pattern=pattern, error=e))
                if first_error is None:
                    first_error = e
                continue
            total_attempted += attempted
            total_successful += successful
        return total_attempted, total_successful, first_error

    def _flush_rel_groups_serial(self) -> tuple[int, int, Exception | None]:
        total_attempted = 0
        total_successful = 0
        first_error: Exception | None = None
        for pattern, params_list in self._rel_groups.items():
            try:
                attempted, successful = self._flush_rel_pattern_group(
                    pattern, params_list
                )
            except Exception as e:
                logger.error(ls.MG_REL_FLUSH_ERROR.format(pattern=pattern, error=e))
                if first_error is None:
                    first_error = e
                continue
            total_attempted += attempted
            total_successful += successful
        return total_attempted, total_successful, first_error

    def flush_all(self) -> None:
        logger.debug("--- Flushing all pending writes to database... ---")
        self.flush_nodes()
        self.flush_relationships()
        self._site_indexes.clear()
        logger.debug("--- Flushing complete. ---")

    def fetch_all(
        self, query: str, params: QueryParams | None = None
    ) -> list[ResultRow]:
        bounded_query = _apply_memory_limit(
            query, settings.QUERY_MEMORY_LIMIT_MB, self._dialect
        )
        logger.debug(ls.MG_FETCH_QUERY, query=bounded_query, params=params)
        return self._execute_query(
            bounded_query, dict(params) if params is not None else None
        )

    def fetch_read_only(self, query: str) -> list[ResultRow]:
        """Run an untrusted query so that it cannot write.

        The text checks in `services.cypher_guard` are the first layer; this is the
        one that does not depend on reading the query text correctly. On all
        engines the query is planned with EXPLAIN and refused before it runs
        unless every planned operator is a known read and every procedure is
        allowed. Both Bolt drivers also run it in a READ access-mode session,
        which its driver documents as a routing hint rather than access
        control, so it is not relied on.
        """
        bounded_query = _apply_memory_limit(
            query, settings.QUERY_MEMORY_LIMIT_MB, self._dialect
        )
        logger.debug(ls.MG_FETCH_QUERY, query=bounded_query, params=None)
        if self._dialect.name in (DIALECT_NEO4J, DIALECT_ARCADEDB):
            with self._neo4j_driver().connect(read_only=True) as conn:
                plan = conn.explain(bounded_query)
                if self._dialect.name == DIALECT_ARCADEDB:
                    check_arcadedb_plan(plan, query)
                else:
                    check_plan(neo4j_plan_operators(plan), query)
                cursor = conn.cursor()
                cursor.execute(bounded_query, timeout_s=settings.QUERY_TIMEOUT_S)
                return self._cursor_to_results(cursor)
        plan = self._execute_query(CYPHER_EXPLAIN_PREFIX + bounded_query)
        check_plan(
            memgraph_plan_operators(
                [str(next(iter(row.values()), "")) for row in plan]
            ),
            query,
        )
        if self._dialect.name == DIALECT_SQLITE:
            return self._fetch_embedded_read_only(bounded_query)
        return self._execute_query(bounded_query)

    def _fetch_embedded_read_only(self, query: str) -> list[ResultRow]:
        """Run a checked query on a connection SQLite itself opened read-only.

        Unlike Neo4j's READ session this is access control: the file is
        opened `mode=ro`, so a write the plan check missed fails in SQLite.
        An in-memory graph has no file to reopen and uses the main
        connection, where the plan check is the guard.

        The engine runs in this process, so the bounds the server enforces
        for Memgraph are enforced here: the statement stops itself at
        QUERY_TIMEOUT_S (the caller's own timeout only stops waiting), and
        SQLite's heap is capped at QUERY_MEMORY_LIMIT_MB.
        """
        if self.sqlite_graph_path() == EG_MEMORY_PATH:
            return self._execute_query(query)
        with self._read_lock:
            if self._read_conn is None:
                self._read_conn = self._embedded_connection(
                    read_only=True, heap_limit_mb=settings.QUERY_MEMORY_LIMIT_MB
                )
            read_conn = self._read_conn
        result = read_conn.run(query, timeout_s=settings.QUERY_TIMEOUT_S)
        return [dict[str, ResultValue](zip(result.columns, row)) for row in result.rows]

    def execute_write(self, query: str, params: PropertyParams | None = None) -> None:
        self._site_indexes.clear()
        logger.debug(
            "Executing write query: {query} with params: {params}",
            query=query,
            params=params,
        )
        self._execute_query(query, dict(params) if params is not None else None)

    def iter_export_nodes(
        self, project_names: Sequence[str] = ()
    ) -> Generator[ResultRow, None, None]:
        """Stream the export's node rows one page at a time (#3149).

        The rows are exactly what :meth:`export_graph_to_dict` collects in
        memory; both selected IDs and property rows are fetched in bounded pages.
        """
        if project_names:
            yield from _iter_rows_by_ids(
                self.fetch_all,
                CYPHER_EXPORT_PROJECT_NODE_IDS,
                CYPHER_EXPORT_NODES_BY_IDS,
                "node_id",
                project_names,
            )
            return
        max_rows = self.fetch_all(CYPHER_MAX_NODE_ID)
        max_id = max_rows[0]["max_id"] if max_rows else None
        if not isinstance(max_id, int):
            return
        yield from _iter_id_paged(
            self.fetch_all,
            CYPHER_EXPORT_NODES_PAGE,
            {},
            max_id,
            page_size=EXPORT_PAGE_SIZE,
        )

    def iter_export_relationships(
        self, project_names: Sequence[str] = ()
    ) -> Generator[ResultRow, None, None]:
        """Stream the export's relationship rows one page at a time."""
        if project_names:
            yield from _iter_rows_by_ids(
                self.fetch_all,
                CYPHER_EXPORT_PROJECT_RELATIONSHIP_IDS,
                CYPHER_EXPORT_RELATIONSHIPS_BY_IDS,
                "rel_id",
                project_names,
            )
            return
        max_rows = self.fetch_all(CYPHER_MAX_RELATIONSHIP_ID)
        max_id = max_rows[0]["max_id"] if max_rows else None
        if not isinstance(max_id, int):
            return
        yield from _iter_id_paged(
            self.fetch_all,
            CYPHER_EXPORT_RELATIONSHIPS_PAGE,
            {},
            max_id,
            page_size=EXPORT_PAGE_SIZE,
        )

    def export_graph_metadata(
        self,
        project_names: Sequence[str],
        total_nodes: int,
        total_relationships: int,
    ) -> GraphMetadata:
        """The metadata a streamed export writes after counting its rows."""
        metadata = GraphMetadata(
            total_nodes=total_nodes,
            total_relationships=total_relationships,
            exported_at=self._get_current_timestamp(),
        )
        if project_names:
            metadata["projects"] = list(project_names)
        return metadata

    def export_graph_to_dict(self, project_names: Sequence[str] = ()) -> GraphData:
        """The whole shared graph, or what `project_names` own when given.

        A scoped file records its projects in the metadata, so a reader can
        tell it from a whole-graph export with the same shape.
        """
        logger.info("Exporting graph data...")

        if project_names:
            params: PropertyParams = {KEY_PROJECT_NAMES: list(project_names)}
            nodes_data = self.fetch_all(CYPHER_EXPORT_PROJECT_NODES, params)
            relationships_data = self.fetch_all(
                CYPHER_EXPORT_PROJECT_RELATIONSHIPS, params
            )
        else:
            nodes_data = self.fetch_all(CYPHER_EXPORT_NODES)
            relationships_data = self.fetch_all(CYPHER_EXPORT_RELATIONSHIPS)

        metadata = GraphMetadata(
            total_nodes=len(nodes_data),
            total_relationships=len(relationships_data),
            exported_at=self._get_current_timestamp(),
        )
        if project_names:
            metadata["projects"] = list(project_names)

        logger.info(
            f"Exported {len(nodes_data)} nodes and {len(relationships_data)} relationships"
        )
        return GraphData(
            nodes=nodes_data,
            relationships=relationships_data,
            metadata=metadata,
        )

    def _get_current_timestamp(self) -> str:
        return datetime.now(UTC).isoformat()
