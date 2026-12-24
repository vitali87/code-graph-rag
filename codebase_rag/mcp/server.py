from __future__ import annotations

import contextlib
import io
import json
import os
import selectors
import sys
import threading
from collections.abc import Buffer, Generator
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import jsonschema
from loguru import logger
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)

from codebase_rag import constants as cs
from codebase_rag import exceptions as ex
from codebase_rag import logs as lg
from codebase_rag import tool_errors as te
from codebase_rag.config import settings
from codebase_rag.mcp.tools import (
    MCPToolsRegistry,
    create_mcp_tools_registry,
    tool_annotations,
)
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.services.llm import LazyCypherGenerator
from codebase_rag.types_defs import (
    JsonValue,
    MCPHandlerType,
    MCPInputSchema,
    MCPInputSchemaProperty,
    MCPToolArguments,
)
from codebase_rag.utils.path_utils import derive_project_name
from codebase_rag.vector_store import close_qdrant_client
from codebase_rag.workspaces import WorkspaceConfig, WorkspaceError, load_workspace

if TYPE_CHECKING:
    # starlette is a lazy dependency of the HTTP path only; its ASGI
    # types are needed solely for annotations
    from starlette.types import ASGIApp, Receive, Scope, Send


def setup_logging() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=cs.MCP_LOG_LEVEL_INFO,
        format=cs.MCP_LOG_FORMAT,
        backtrace=False,
        diagnose=False,
    )


def _is_home_or_above(path: Path) -> bool:
    """Whether `path` is the home directory, a directory above it, or a disk
    root: serving it hands the client every file the user has."""
    home = Path.home().resolve()
    return path == path.parent or home.is_relative_to(path)


def _existing_dir(repo_path: str) -> Path:
    project_root = Path(repo_path).resolve()
    if not project_root.exists():
        raise ex.RepoPathError(te.MCP_PATH_NOT_EXISTS.format(path=project_root))
    if not project_root.is_dir():
        raise ex.RepoPathError(te.MCP_PATH_NOT_DIR.format(path=project_root))
    return project_root


def get_project_root() -> Path:
    repo_path: str | None = (
        os.environ.get(cs.MCPEnvVar.TARGET_REPO_PATH) or settings.TARGET_REPO_PATH
    )
    # "." is the setting's default, so it names no folder anyone chose.
    chosen = bool(repo_path) and repo_path != cs.ROOT_DIR_KEY
    host_root = os.environ.get(cs.MCPEnvVar.CLAUDE_PROJECT_ROOT)

    if not repo_path:
        repo_path = host_root or os.environ.get(cs.MCPEnvVar.PWD)

        if repo_path:
            logger.info(lg.MCP_SERVER_INFERRED_ROOT.format(path=repo_path))
        else:
            repo_path = str(Path.cwd())
            logger.info(lg.MCP_SERVER_NO_ROOT.format(path=repo_path))

    project_root = _existing_dir(repo_path)

    # A client launches the server in whatever directory it likes, `/` or
    # the home directory included, and every file tool then reached all of
    # it. Only a root named in TARGET_REPO_PATH is served when it is that
    # broad, as `cgr start` syncs one only with `--yes` (#2418). A project a
    # host names in CLAUDE_PROJECT_ROOT is served instead when it is narrower;
    # a narrower launch directory stays the root, as it always was.
    if _is_home_or_above(project_root) and not chosen:
        rescue = _existing_dir(host_root) if host_root else None
        if rescue is None or _is_home_or_above(rescue):
            raise ex.RepoPathError(te.MCP_ROOT_TOO_BROAD.format(path=project_root))
        logger.info(lg.MCP_SERVER_INFERRED_ROOT.format(path=rescue))
        project_root = rescue
    elif _is_home_or_above(project_root):
        logger.warning(lg.MCP_SERVER_BROAD_ROOT.format(path=project_root))

    logger.info(lg.MCP_SERVER_ROOT_RESOLVED.format(path=project_root))
    return project_root


def get_workspace(name: str | None = None) -> WorkspaceConfig | None:
    """The workspace the server scopes to, from the flag or the environment.

    Issue #1494: the CLI could already query a workspace, the server could
    not load one, so its notion of which projects exist was never
    workspace-backed. A workspace that does not exist is a configuration
    error at start-up, the same class as a missing root.
    """
    chosen = name or os.environ.get(cs.MCPEnvVar.MCP_WORKSPACE)
    if not chosen:
        return None
    try:
        config = load_workspace(chosen)
    except WorkspaceError as e:
        raise ValueError(str(e)) from e
    logger.info(
        lg.MCP_SERVER_WORKSPACE.format(name=config.name, count=len(config.repos))
    )
    return config


def create_server(workspace: str | None = None) -> tuple[Server, MemgraphIngestor]:
    setup_logging()

    try:
        project_root = get_project_root()
        logger.info(lg.MCP_SERVER_USING_ROOT.format(path=project_root))
        workspace_config = get_workspace(workspace)
    except ValueError as e:
        logger.error(lg.MCP_SERVER_CONFIG_ERROR.format(error=e))
        raise

    # Fail at startup with the role-aware missing-key diagnostic rather than
    # letting the first tool call surface a wrapped provider error from deep
    # inside CypherGenerator or the orchestrator (issue #1125). Local
    # providers pass through the validator's existing exemption.
    try:
        settings.active_orchestrator_config.validate_api_key(cs.ModelRole.ORCHESTRATOR)
        settings.active_cypher_config.validate_api_key(cs.ModelRole.CYPHER)
    except ValueError as e:
        logger.error(lg.MCP_SERVER_CONFIG_ERROR.format(error=e))
        raise

    logger.info(lg.MCP_SERVER_INIT_SERVICES)

    ingestor = MemgraphIngestor(
        host=settings.MEMGRAPH_HOST,
        port=settings.MEMGRAPH_PORT,
        batch_size=settings.MEMGRAPH_BATCH_SIZE,
        username=settings.MEMGRAPH_USERNAME,
        password=settings.MEMGRAPH_PASSWORD,
    )

    # Scope Cypher generation to this server's project (named exactly as
    # indexing names it) so queries don't bleed into other projects sharing
    # the database (issue #425).
    # A workspace names every project the server serves (issue #1494).
    active_projects = (
        workspace_config.project_names()
        if workspace_config is not None
        else [derive_project_name(project_root)]
    )
    # Built on the first natural-language query, not here: indexing and the
    # deterministic tools need no LLM, and an unreachable provider must not
    # keep them from starting (issue #2518).
    cypher_generator = LazyCypherGenerator(active_projects=active_projects)

    tools = create_mcp_tools_registry(
        project_root=str(project_root),
        ingestor=ingestor,
        cypher_gen=cypher_generator,
        workspace=workspace_config,
    )

    logger.info(lg.MCP_SERVER_INIT_SUCCESS)

    def _create_error_content(message: str) -> CallToolResult:
        return _failed_call(te.failure(message))

    async def list_tools(
        ctx: ServerRequestContext, params: PaginatedRequestParams | None
    ) -> ListToolsResult:
        return ListToolsResult(
            tools=[
                Tool(
                    name=str(schema.name),
                    description=str(schema.description),
                    input_schema={**_plain_input_schema(schema.inputSchema)},
                    annotations=tool_annotations(schema.name),
                )
                for schema in tools.get_tool_schemas()
            ]
        )

    async def call_tool(
        ctx: ServerRequestContext, params: CallToolRequestParams
    ) -> CallToolResult:
        name = params.name
        arguments: MCPToolArguments = params.arguments or {}
        logger.info(lg.MCP_SERVER_CALLING_TOOL.format(name=name))

        try:
            handler_info = _callable_handler(tools, name)
            if isinstance(handler_info, str):
                return _create_error_content(handler_info)

            handler, returns_json = handler_info

            invalid = _invalid_arguments(tools, name, arguments)
            if invalid is not None:
                return _failed_call(invalid)

            result = await handler(**arguments)

            if isinstance(result, te.ToolFailure):
                return _failed_call(result)
            if returns_json:
                result_text = json.dumps(result, indent=cs.MCP_JSON_INDENT)
            else:
                result_text = str(result)

            return CallToolResult(
                content=[TextContent(type=cs.MCP_CONTENT_TYPE_TEXT, text=result_text)],
                is_error=returns_json and _reports_failure(result),
            )

        except Exception as e:
            error_msg = cs.MCP_TOOL_EXEC_ERROR.format(name=name, error=e)
            logger.exception(lg.MCP_SERVER_TOOL_ERROR.format(name=name, error=e))
            return _create_error_content(error_msg)

    server = Server(
        cs.MCP_SERVER_NAME, on_list_tools=list_tools, on_call_tool=call_tool
    )
    return server, ingestor


def _callable_handler(
    tools: MCPToolsRegistry, name: str
) -> tuple[MCPHandlerType, bool] | str:
    """Tool `name`'s handler and whether it returns JSON, or why it cannot
    be called on this server."""
    handler_info = tools.get_tool_handler(name)
    if not handler_info:
        logger.error(lg.MCP_SERVER_UNKNOWN_TOOL.format(name=name))
        return cs.MCP_UNKNOWN_TOOL_ERROR.format(name=name)
    # A client can call a tool it was never listed, so read-only mode
    # refuses here too, before the handler runs (issue #3458).
    if not tools.serves(name):
        logger.warning(lg.MCP_SERVER_READ_ONLY_REFUSED.format(name=name))
        return cs.MCP_READ_ONLY_REFUSED.format(name=name)
    return handler_info


def _plain_item(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {str(k): _plain_item(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain_item(v) for v in value]
    return str(value) if isinstance(value, str) else value


def _plain_schema_property(prop: MCPInputSchemaProperty) -> MCPInputSchemaProperty:
    out = prop.copy()
    if "type" in prop:
        out["type"] = str(prop["type"])
    if "description" in prop:
        out["description"] = str(prop["description"])
    if "default" in prop:
        default = prop["default"]
        out["default"] = str(default) if isinstance(default, str) else default
    if "items" in prop:
        out["items"] = {str(k): _plain_item(v) for k, v in prop["items"].items()}
    if "additionalProperties" in prop:
        out["additionalProperties"] = {
            str(k): str(v) for k, v in prop["additionalProperties"].items()
        }
    return out


def _plain_input_schema(schema: MCPInputSchema) -> MCPInputSchema:
    """Coerce `StrEnum` keys and values to plain `str` so jsonschema error
    messages render `'param'` instead of `<MCPParamName.X: 'param'>` (#3890)."""
    return MCPInputSchema(
        type=str(schema["type"]),
        properties={
            str(k): _plain_schema_property(v) for k, v in schema["properties"].items()
        },
        required=[str(name) for name in schema["required"]],
    )


def _invalid_arguments(
    tools: MCPToolsRegistry, name: str, arguments: MCPToolArguments
) -> str | None:
    # mcp 1.x checked the arguments against the listed input schema before a
    # handler ran; 2.x leaves that to the server, and the schemas' bounds
    # (a non-negative `read_file` offset, say) are only enforced here.
    for schema in tools.get_tool_schemas():
        if schema.name == name:
            try:
                jsonschema.validate(
                    instance=arguments,
                    schema={**_plain_input_schema(schema.inputSchema)},
                )
            except jsonschema.ValidationError as e:
                return cs.MCP_INPUT_VALIDATION_ERROR.format(error=e.message)
    return None


def _reports_failure(result: object) -> bool:
    """Whether a JSON tool result is a refusal.

    A JSON tool refuses with an `error`, alone (an unknown project or name, a
    partial graph) or beside empty data: `reingest`'s `reparsed: []`, the
    sites a refused `rename` lists, `delete_project`'s `success: false`
    (issues #2802, #2785). One that reports work done beside an error, such
    as an applied rename reporting a marker it could not clear, did its work.
    """
    if not isinstance(result, dict) or not result.get(cs.DICT_KEY_ERROR):
        return False
    return not (
        result.get(cs.DICT_KEY_APPLIED) is True
        or result.get(cs.DICT_KEY_SUCCESS) is True
    )


def _failed_call(message: str) -> CallToolResult:
    # A failure the server or a tool detected must say so in the protocol
    # with `isError: true`, not only in its prose (issue #2650).
    return CallToolResult(
        content=[TextContent(type=cs.MCP_CONTENT_TYPE_TEXT, text=message)],
        is_error=True,
    )


@contextlib.contextmanager
def _service_lifecycle(ingestor: MemgraphIngestor) -> Generator[None]:
    """Manage shared service lifetimes for the MCP server.

    Opens the Memgraph ingestor connection and releases the vector store client
    on shutdown, so a CLI indexing run can reuse local resources once the server
    stops.
    """
    try:
        with ingestor:
            logger.info(
                lg.MCP_SERVER_CONNECTED.format(
                    host=settings.MEMGRAPH_HOST, port=settings.MEMGRAPH_PORT
                )
            )
            yield
    finally:
        close_qdrant_client()


_STDIN_FD = 0
_WAKE_SIGNAL = b"\x00"


def _stdin_is_os_fd_zero() -> bool:
    try:
        return sys.stdin.buffer.fileno() == _STDIN_FD
    except (AttributeError, OSError, ValueError):
        return False


def _dup_above_std(fd: int) -> int:
    import fcntl

    return fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)


def _divert_stdin_fd() -> tuple[int, bool] | None:
    """Duplicate fd 0 to a private fd and point fd 0 at /dev/null.

    Matches mcp.server.stdio's fd-0 claim so handlers and children cannot read
    from the JSON-RPC wire, while returning the private fd for an interruptible
    reader. Returns None when fd 0 cannot be duplicated.
    """
    try:
        private_fd = _dup_above_std(_STDIN_FD)
    except OSError:
        return None
    diverted = False
    try:
        devnull = os.open(os.devnull, os.O_RDONLY)
    except OSError:
        return private_fd, False
    try:
        os.dup2(devnull, _STDIN_FD)
        diverted = True
    except OSError:
        with contextlib.suppress(OSError):
            os.dup2(private_fd, _STDIN_FD)
    finally:
        with contextlib.suppress(OSError):
            os.close(devnull)
    return private_fd, diverted


class _InterruptibleRawStdin(io.RawIOBase):
    """Raw stdin stream that returns EOF immediately when wake() is called.

    `mcp.server.stdio.stdio_server` reads stdin through `anyio.wrap_file`,
    which runs blocking `readline()` in a worker thread. On a terminal, Ctrl-C
    cancels the asyncio task while that thread remains stuck in `read(0)`
    until EOF (issue #3690). Polling the private stdin fd alongside a wakeup
    pipe lets cancellation unblock the worker thread immediately.
    """

    def __init__(self, read_fd: int, diverted: bool, wake_r: int, wake_w: int) -> None:
        super().__init__()
        self._fd = read_fd
        self._diverted = diverted
        self._wake_r = wake_r
        self._wake_w: int | None = wake_w
        self._lock = threading.Lock()
        self._fds_closed = False

    def readable(self) -> bool:
        return True

    def wake(self) -> None:
        """Unblock any pending read() and make future reads return EOF."""
        with self._lock:
            wake_w = self._wake_w
            self._wake_w = None
        if wake_w is not None:
            with contextlib.suppress(OSError):
                os.write(wake_w, _WAKE_SIGNAL)
            with contextlib.suppress(OSError):
                os.close(wake_w)

    def _wait_ready(self) -> bool:
        selector = (
            selectors.PollSelector()
            if hasattr(selectors, "PollSelector")
            else selectors.SelectSelector()
        )
        try:
            selector.register(self._fd, selectors.EVENT_READ)
            selector.register(self._wake_r, selectors.EVENT_READ)
            while True:
                try:
                    events = selector.select()
                except InterruptedError:
                    continue
                ready = {key.fileobj for key, _ in events}
                if self._wake_r in ready:
                    return False
                if self._fd in ready:
                    return True
        finally:
            selector.close()

    def readinto(self, buffer: Buffer, /) -> int:
        if not self._wait_ready():
            return 0
        view = memoryview(buffer).cast("B")
        while True:
            try:
                chunk = os.read(self._fd, len(view))
                break
            except InterruptedError:
                continue
            except OSError:
                return 0
        n = len(chunk)
        view[:n] = chunk
        return n

    def release(self) -> None:
        """Restore fd 0 and close private descriptors after the reader exits."""
        self.wake()
        with self._lock:
            if self._fds_closed:
                return
            self._fds_closed = True
        if self._diverted:
            with contextlib.suppress(OSError):
                os.dup2(self._fd, _STDIN_FD)
        with contextlib.suppress(OSError):
            os.close(self._fd)
        with contextlib.suppress(OSError):
            os.close(self._wake_r)


class _UnownedTextWrapper(io.TextIOWrapper):
    """Text wrapper whose close detaches rather than closing its raw stream."""

    def close(self) -> None:
        with contextlib.suppress(ValueError):
            self.detach()


@contextlib.contextmanager
def _interruptible_stdio_stdin() -> Generator[
    tuple[_InterruptibleRawStdin, io.TextIOWrapper] | None
]:
    if sys.platform == "win32" or not _stdin_is_os_fd_zero():
        yield None
        return
    try:
        wake_r, wake_w = os.pipe()
    except OSError:
        yield None
        return
    claimed = _divert_stdin_fd()
    if claimed is None:
        with contextlib.suppress(OSError):
            os.close(wake_r)
        with contextlib.suppress(OSError):
            os.close(wake_w)
        yield None
        return
    raw = _InterruptibleRawStdin(*claimed, wake_r, wake_w)
    text = _UnownedTextWrapper(
        io.BufferedReader(raw), encoding=cs.ENCODING_UTF8, errors="replace"
    )
    try:
        yield raw, text
    finally:
        text.close()
        raw.release()


async def serve_stdio(workspace: str | None = None) -> None:
    logger.info(lg.MCP_SERVER_STARTING)

    server, ingestor = create_server(workspace)
    logger.info(lg.MCP_SERVER_CREATED)

    with _service_lifecycle(ingestor), _interruptible_stdio_stdin() as claimed:
        transport = (
            stdio_server(stdin=anyio.wrap_file(claimed[1]))
            if claimed is not None
            else stdio_server()
        )
        try:
            async with transport as (read_stream, write_stream):
                try:
                    await server.run(
                        read_stream,
                        write_stream,
                        server.create_initialization_options(),
                    )
                finally:
                    if claimed is not None:
                        claimed[0].wake()
        except Exception as e:
            logger.error(lg.MCP_SERVER_FATAL_ERROR.format(error=e))
            raise
        finally:
            logger.info(lg.MCP_SERVER_SHUTDOWN)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
# The names a local client reaches a loopback bind by, as they appear in a
# Host header (an IPv6 literal in brackets).
_LOOPBACK_HOST_HEADERS = ("127.0.0.1", "localhost", "[::1]")


def _loopback_only_headers(port: int) -> tuple[list[str], list[str]]:
    """The Host and Origin values a request to a loopback bind on `port` may
    carry: those of this server, so a web page cannot reach it.

    Binding 127.0.0.1 keeps other machines out, not the browser on this one.
    A page the user opens can point its own domain at 127.0.0.1 (DNS
    rebinding) and call the tools; its requests then name that domain.
    """
    hosts = [f"{name}:{port}" for name in _LOOPBACK_HOST_HEADERS]
    if port == cs.HTTP_DEFAULT_PORT:
        hosts += list(_LOOPBACK_HOST_HEADERS)
    origins = [f"{cs.HTTP_SCHEME}://{host}" for host in hosts]
    return hosts, origins


def _validate_http_exposure(host: str, auth_token: str | None) -> None:
    # The StreamableHTTP endpoint's only protection is the bearer token;
    # refusing a non-loopback bind without one makes accidental network
    # exposure of the unauthenticated transport impossible (follow-up to
    # #808: the loopback default protects default deployments, this
    # protects intentional remote ones).
    if auth_token is not None and (not auth_token or auth_token != auth_token.strip()):
        raise ValueError(ex.MCP_HTTP_AUTH_TOKEN_INVALID)
    if host not in _LOOPBACK_HOSTS and not auth_token:
        raise ValueError(lg.MCP_HTTP_EXPOSURE_REFUSED.format(host=host))


def _require_bearer_auth(app: ASGIApp, auth_token: str) -> ASGIApp:
    import secrets

    token_bytes = auth_token.encode(cs.ENCODING_UTF8)

    async def guarded(scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope["type"]
        if scope_type == "websocket":
            # Fail closed on WebSocket upgrades: this endpoint serves
            # StreamableHTTP only and must never forward unauthenticated scopes.
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope_type != "http":
            return
        provided: bytes | None = None
        for key, value in scope.get("headers", []):
            if key.lower() == b"authorization":
                provided = value
                break
        # RFC 7235: the SCHEME compares case-insensitively (not secret, so
        # an ordinary compare is fine); only the token value needs
        # constant-time compare_digest
        authorized = False
        if provided is not None:
            scheme, _, credential = provided.partition(b" ")
            authorized = scheme.lower() == b"bearer" and secrets.compare_digest(
                credential, token_bytes
            )
        if not authorized:
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"www-authenticate", b"Bearer")],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return
        await app(scope, receive, send)

    return guarded


async def serve_http(
    host: str = settings.MCP_HTTP_HOST,
    port: int = settings.MCP_HTTP_PORT,
    workspace: str | None = None,
) -> None:
    auth_token = settings.MCP_HTTP_AUTH_TOKEN
    # AppConfig uses env_ignore_empty=True and load_settings() falls back to
    # defaults on ValidationError, so an invalid `MCP_HTTP_AUTH_TOKEN` in the
    # environment (empty, blank, or whitespace-padded) can reach here as None.
    # Refuse starting unauthenticated whenever the env var is malformed.
    if auth_token is None and any(
        k.upper() == "MCP_HTTP_AUTH_TOKEN" and (not v or v != v.strip())
        for k, v in os.environ.items()
    ):
        raise ValueError(ex.MCP_HTTP_AUTH_TOKEN_INVALID)
    _validate_http_exposure(host, auth_token)

    import uvicorn
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.applications import Starlette
    from starlette.routing import Mount

    logger.info(lg.MCP_HTTP_SERVER_STARTING.format(host=host, port=port))

    server, ingestor = create_server(workspace)

    # Without a token the bind is loopback (see _validate_http_exposure) and
    # nothing else tells a local client from a web page, so the Host and
    # Origin headers must be this server's. A token already keeps a page
    # out, and a proxy in front of a remote server names its own host.
    security = None
    if not auth_token:
        logger.warning(
            lg.MCP_HTTP_UNAUTHENTICATED_LOOPBACK.format(host=host, port=port)
        )
        allowed_hosts, allowed_origins = _loopback_only_headers(port)
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        )

    session_manager = StreamableHTTPSessionManager(
        app=server,
        json_response=False,
        stateless=False,
        security_settings=security,
    )

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        async with session_manager.run():
            logger.info(lg.MCP_HTTP_SERVER_READY.format(host=host, port=port))
            yield

    # With a token, bearer auth fronts the mount even on loopback
    # (defense in depth for shared hosts); without one the exposure
    # guard above already confined the bind.
    endpoint = session_manager.handle_request
    if auth_token:
        endpoint = _require_bearer_auth(endpoint, auth_token)

    starlette_app = Starlette(
        routes=[
            Mount(settings.MCP_HTTP_ENDPOINT_PATH, app=endpoint),
        ],
        lifespan=lifespan,
    )

    config = uvicorn.Config(
        starlette_app, host=host, port=port, log_level="info", ws="none"
    )
    uvicorn_server = uvicorn.Server(config)
    # Connected before uvicorn starts, as stdio connects before its
    # transport: uvicorn logs a failure inside the lifespan and returns, so
    # the command exited 0 for a server that never started (PR 2504 review).
    with _service_lifecycle(ingestor):
        await uvicorn_server.serve()


if __name__ == "__main__":
    import asyncio

    try:
        asyncio.run(serve_stdio())
    except KeyboardInterrupt:
        pass
