from __future__ import annotations

import importlib
import os
import subprocess
from collections.abc import Generator
from contextlib import contextmanager

from loguru import logger

from .. import constants as cs
from .. import cypher_queries as cq
from .. import graph_audit, parser_loader
from ..config import settings
from ..graph_dialects import (
    DIALECT_ARCADEDB,
    DIALECT_MEMGRAPH,
    DIALECT_NEO4J,
    DIALECT_SQLITE,
)
from ..mgclient_compat import mgclient
from ..schemas import HealthCheckResult
from ..services.graph_service import (
    GraphUnavailableError,
    MemgraphIngestor,
    memgraph_version,
    unsupported_memgraph_version,
)
from ..types_defs import ConnectionProtocol, CursorProtocol, ResultRow

# pymgclient 1.6 re-exports its C extension through `import *`, which a type
# checker cannot see into, so the exception type is bound once here.
_MgclientError: type[Exception] = mgclient.Error


@contextmanager
def _backend_connection() -> Generator[ConnectionProtocol]:
    """Open a connection to whichever graph engine is configured.

    Health output must describe the backend actually in use, so this
    reuses the ingestor's own connection factory rather than reaching for
    `mgclient` directly -- otherwise `cgr health` would report on a
    Memgraph server that a Neo4j install never talks to.

    A context manager because the ingestor OWNS the Neo4j connection
    pool: returning a bare connection would close the one session and
    leak a whole driver per health check.
    """
    ingestor = MemgraphIngestor(
        host=settings.MEMGRAPH_HOST,
        port=settings.MEMGRAPH_PORT,
        username=settings.MEMGRAPH_USERNAME,
        password=settings.MEMGRAPH_PASSWORD,
    )
    conn = ingestor._create_connection()
    try:
        yield conn
    finally:
        try:
            conn.close()
        finally:
            ingestor.close_driver()


def _connection_error_types() -> tuple[type[BaseException], ...]:
    """Exceptions that mean "the server is not reachable", per engine.

    A Neo4j failure surfaces as `neo4j.exceptions.ServiceUnavailable`,
    which is neither an `mgclient.Error` nor an `OSError`, so without
    this it falls through to the generic "unexpected failure" branch and
    an unreachable server is reported as a mystery rather than as a
    connection problem. Imported lazily because `neo4j` is an optional
    extra.

    Scoped deliberately: this answers "can we reach the server", so it
    covers transport failures and authentication, not every Neo4j error.
    A Cypher failure is a query problem and keeps its own diagnostic.
    """
    # Accumulated rather than returned as differently-shaped tuples: this
    # is a variadic `except` argument, not a fixed-arity value, and the
    # list makes that intent explicit (python:S8495).
    # GraphUnavailableError is how the ingestor reports an embedded graph
    # file it cannot open, or a Memgraph backend with no driver installed.
    types: list[type[BaseException]] = [_MgclientError, GraphUnavailableError]
    if settings.GRAPH_BACKEND in (DIALECT_NEO4J, DIALECT_ARCADEDB):
        # Imported by name, as `services.neo4j_driver` does, so the check
        # reads the same with or without the extra installed.
        try:
            neo4j_exceptions = importlib.import_module(cs.NEO4J_EXCEPTIONS_MODULE)
        except ImportError:  # pragma: no cover - depends on extras
            pass
        else:
            # `DriverError` is the client-side/transport branch --
            # ServiceUnavailable and SessionExpired live here. `AuthError`
            # is a server error but still means "cannot connect". The rest
            # of `Neo4jError` (a Cypher syntax error, say) is a genuine
            # query failure and must NOT be reported as a connectivity
            # problem, so it deliberately falls through to the generic
            # branch.
            types += [neo4j_exceptions.DriverError, neo4j_exceptions.AuthError]
    return tuple(types)


def _backend_engine_name() -> str:
    """The engine's display name, for health output."""
    return cs.HEALTH_ENGINE_NAMES.get(settings.GRAPH_BACKEND, settings.GRAPH_BACKEND)


def _backend_endpoint() -> str:
    """The address health output should name, for the configured engine."""
    if settings.GRAPH_BACKEND == DIALECT_ARCADEDB:
        return settings.ARCADEDB_URI
    if settings.GRAPH_BACKEND == DIALECT_NEO4J:
        return settings.NEO4J_URI
    if settings.GRAPH_BACKEND == DIALECT_SQLITE:
        return str(settings.graph_db_file)
    return f"{settings.MEMGRAPH_HOST}:{settings.MEMGRAPH_PORT}"


class HealthChecker:
    __slots__ = ("results",)

    def __init__(self):
        self.results: list[HealthCheckResult] = []

    def check_docker(self) -> HealthCheckResult:
        try:
            result = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                encoding=cs.ENCODING_UTF8,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                version = result.stdout.strip()
                return HealthCheckResult(
                    name="Docker daemon is running",
                    passed=True,
                    message=f"Running (version {version})",
                )
            else:
                return HealthCheckResult(
                    name=cs.HEALTH_CHECK_DOCKER_NOT_RUNNING,
                    passed=False,
                    message="Not responding",
                    error=result.stderr.strip() or cs.HEALTH_CHECK_DOCKER_EXIT_CODE,
                )
        except FileNotFoundError:
            return HealthCheckResult(
                name=cs.HEALTH_CHECK_DOCKER_NOT_RUNNING,
                passed=False,
                message="Not installed",
                error="docker command not found in PATH",
            )
        except subprocess.TimeoutExpired:
            return HealthCheckResult(
                name=cs.HEALTH_CHECK_DOCKER_NOT_RUNNING,
                passed=False,
                message="Check timed out",
                error="The 'docker info' command took more than 5 seconds to respond.",
            )
        except Exception as e:
            return HealthCheckResult(
                name=cs.HEALTH_CHECK_DOCKER_NOT_RUNNING,
                passed=False,
                message="Check failed",
                error=str(e),
            )

    def check_memgraph_connection(self) -> HealthCheckResult:
        conn = None
        cursor = None
        try:
            with _backend_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(cs.HEALTH_CHECK_MEMGRAPH_QUERY)
                list(cursor.fetchall())
                version = (
                    memgraph_version(conn)
                    if settings.GRAPH_BACKEND == DIALECT_MEMGRAPH
                    else None
                )

            if version is not None and unsupported_memgraph_version(version):
                # Connected is not usable: a 2.x server rejects Cypher cgr
                # writes for 3.x, such as generated queries' label
                # alternation (issue #2906).
                return HealthCheckResult(
                    name=f"Memgraph {version} is not supported",
                    passed=False,
                    message="Connected, but the server is too old",
                    error=f"cgr needs Memgraph {cs.MEMGRAPH_MIN_MAJOR_VERSION}.x or later; run `cgr daemon up` to start the supported server",
                )
            return HealthCheckResult(
                name=f"{_backend_engine_name()} connection successful",
                passed=True,
                message=f"Connected and responsive at {_backend_endpoint()}",
            )

        except _connection_error_types() as e:
            return HealthCheckResult(
                name=cs.HEALTH_CHECK_GRAPH_FAILED.format(engine=_backend_engine_name()),
                passed=False,
                message="Connection or query failed",
                error=f"{_backend_engine_name()} error: {str(e)}",
            )
        except Exception as e:
            return HealthCheckResult(
                name=cs.HEALTH_CHECK_GRAPH_FAILED.format(engine=_backend_engine_name()),
                passed=False,
                message="Unexpected failure",
                error=str(e),
            )
        finally:
            if cursor is not None:
                try:
                    cursor.close()
                except Exception as e:
                    logger.warning(f"Failed to close Memgraph cursor: {e}")
            if conn is not None:
                try:
                    conn.close()
                except Exception as e:
                    logger.warning(f"Failed to close Memgraph connection: {e}")

    def check_tree_sitter_grammars(self) -> HealthCheckResult:
        """Whether every supported language's grammar is installed (#2905).

        Without one, a sync indexes that language's files as bare File nodes.
        """
        count = len(cs.SupportedLanguage)
        missing = parser_loader.missing_grammars()
        if not missing:
            return HealthCheckResult(
                name=cs.HEALTH_CHECK_GRAMMARS_INSTALLED.format(count=count),
                passed=True,
                message=cs.HEALTH_CHECK_GRAMMARS_INSTALLED.format(count=count),
            )
        return HealthCheckResult(
            name=cs.HEALTH_CHECK_GRAMMARS_MISSING.format(
                missing=len(missing), count=count
            ),
            passed=False,
            message=cs.HEALTH_CHECK_GRAMMARS_MISSING_MSG,
            error=cs.HEALTH_CHECK_GRAMMARS_MISSING_ERROR.format(
                languages=cs.HEALTH_CHECK_GRAMMARS_LIST_SEPARATOR.join(missing)
            ),
        )

    def check_external_tool(
        self, tool_name: str, command: str | None = None
    ) -> HealthCheckResult:
        cmd = command or tool_name
        check_cmd = [
            "where" if os.name == "nt" else "which",
            cmd,
        ]

        try:
            result = subprocess.run(
                check_cmd,
                capture_output=True,
                text=True,
                encoding=cs.ENCODING_UTF8,
                timeout=4,
                check=False,
            )
            if result.returncode == 0:
                path = result.stdout.strip().splitlines()[0]
                return HealthCheckResult(
                    name=f"{tool_name} is installed",
                    passed=True,
                    message=f"Installed ({path})",
                )
            else:
                return HealthCheckResult(
                    name=cs.HEALTH_CHECK_TOOL_NOT_INSTALLED.format(tool_name=tool_name),
                    passed=False,
                    message=cs.HEALTH_CHECK_TOOL_NOT_IN_PATH_MSG.format(cmd=cmd),
                    error=cs.HEALTH_CHECK_TOOL_NOT_IN_PATH_MSG.format(cmd=cmd),
                )
        except subprocess.TimeoutExpired:
            return HealthCheckResult(
                name=cs.HEALTH_CHECK_TOOL_NOT_INSTALLED.format(tool_name=tool_name),
                passed=False,
                message="Check timed out",
                error=f"The command to find '{cmd}' took more than 4 seconds to respond.",
            )
        except Exception as e:
            return HealthCheckResult(
                name=cs.HEALTH_CHECK_TOOL_NOT_INSTALLED.format(tool_name=tool_name),
                passed=False,
                message="Check failed",
                error=str(e),
            )

    def check_graph_integrity(self) -> list[HealthCheckResult]:
        """Structural audit of the live graph (issue #646).

        Returns no results when Memgraph is unreachable: connectivity is
        already reported by check_memgraph_connection.
        """
        # Enter the context here, not inside the audit's try: an
        # unreachable server must yield no results (connectivity is
        # already reported by check_memgraph_connection), not an
        # "audit queries failed" result.
        connection = _backend_connection()
        try:
            conn = connection.__enter__()
        except Exception:
            return []

        # Bound before the try: `conn.cursor()` can raise, and the
        # cleanup below would then mask the real error with an
        # UnboundLocalError.
        cursor: CursorProtocol | None = None
        try:
            cursor = conn.cursor()

            def fetch_all(query: str) -> list[ResultRow]:
                cursor.execute(query)
                # mgclient.Column is not subscriptable; the name is an
                # attribute.
                columns = [column.name for column in cursor.description or []]
                return [dict(zip(columns, row)) for row in cursor.fetchall()]

            violations = graph_audit.collect_live_violations(fetch_all)
            interrupted = sorted(
                str(row["project"])
                for row in fetch_all(cq.CYPHER_PROJECTS_WITH_INCOMPLETE_RUNS)
                if row.get("project")
            )
        except Exception as e:
            return [
                HealthCheckResult(
                    name=cs.HEALTH_CHECK_GRAPH_INTEGRITY_FAILED,
                    passed=False,
                    message="Audit queries failed",
                    error=str(e),
                )
            ]
        finally:
            # Cleanup is deliberately OUTSIDE the audit's `except`: closing
            # the cursor, the connection and (on Neo4j) the driver can
            # raise, and a cleanup failure must not report a completed
            # audit as failed. Logged rather than swallowed silently.
            closers = [lambda: connection.__exit__(None, None, None)]
            if cursor is not None:
                closers.insert(0, cursor.close)
            for close in closers:
                try:
                    close()
                except Exception as cleanup_error:
                    logger.warning(f"Graph audit cleanup failed: {cleanup_error}")

        results = [
            HealthCheckResult(
                name=cs.HEALTH_CHECK_GRAPH_INTEGRITY_FAILED,
                passed=False,
                message=f"{len(violations)} violation(s) found",
                error=cs.HEALTH_CHECK_GRAPH_INTEGRITY_SEPARATOR.join(
                    v.detail for v in violations
                ),
            )
            if violations
            else HealthCheckResult(
                name="Graph structural integrity verified",
                passed=True,
                message="No orphans or schema violations",
            )
        ]
        if interrupted:
            results.append(
                HealthCheckResult(
                    name="Interrupted syncs",
                    passed=False,
                    message=f"{len(interrupted)} project(s) have a sync that was interrupted or is still running",
                    error=cs.HEALTH_CHECK_GRAPH_INTEGRITY_SEPARATOR.join(
                        f"project {project}: last sync was interrupted or is still running; re-run `cgr start --update-graph` if no sync is active"
                        for project in interrupted
                    ),
                )
            )
        return results

    def run_all_checks(self) -> list[HealthCheckResult]:
        self.results = []
        # Docker only runs the bundled Memgraph; reporting it missing to
        # someone on the embedded graph would fail a working setup.
        if settings.GRAPH_BACKEND == DIALECT_MEMGRAPH:
            self.results.append(self.check_docker())
        self.results.append(self.check_memgraph_connection())
        self.results.extend(self.check_graph_integrity())
        self.results.append(self.check_tree_sitter_grammars())
        for tool_name, cmd in cs.HEALTH_CHECK_EXTERNAL_TOOLS:
            self.results.append(self.check_external_tool(tool_name, cmd))
        return self.results

    def get_summary(self) -> tuple[int, int]:
        passed = sum(1 for r in self.results if r.passed)
        return passed, len(self.results)
