import asyncio
import itertools
import json
import os
import re
import shlex
import sys
import time
import uuid
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Unpack

import anyio
from anyio.lowlevel import checkpoint_if_cancelled
from loguru import logger
from mcp.types import ToolAnnotations

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import gloss, graph_query
from codebase_rag import logs as lg
from codebase_rag import structural_delta as sd
from codebase_rag import tool_errors as te
from codebase_rag.config import load_ignore_patterns, settings
from codebase_rag.database_schema.queries import (
    MigrationImpact,
    Schema,
    SchemaError,
    Use,
)
from codebase_rag.deployment.inventory import Inventory
from codebase_rag.deployment.reports import (
    DeploymentError,
    KeyRow,
    Missing,
    Read,
    Reports,
    ServiceRow,
    service_id,
)
from codebase_rag.deployment.topology import Topology, topology
from codebase_rag.editing.crud_types import (
    AddSymbolReport,
    DeleteSymbolReport,
    ReplaceSymbolReport,
)
from codebase_rag.editing.extract_types import ExtractReport, InlineReport
from codebase_rag.editing.move import MoveReport
from codebase_rag.editing.signature_spec import SignatureReport
from codebase_rag.gloss_anchor import ParsedSource, SourceReader, parse_source
from codebase_rag.graph_updater import (
    CaptureChangedError,
    GraphUpdater,
    ReingestAborted,
)
from codebase_rag.indexing_progress import (
    IndexingPhase,
    IndexingProgressEvent,
    IndexingStatusTracker,
    current_progress_reporter,
)
from codebase_rag.mcp.rename_receipt import rename_receipt
from codebase_rag.models import ToolMetadata
from codebase_rag.parser_loader import load_parsers
from codebase_rag.secure_files import ProjectFiles
from codebase_rag.services import QueryProtocol
from codebase_rag.services.filtering import FilteringIngestor
from codebase_rag.services.gloss_cleanup import prune_orphaned_glosses
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.services.provenance import head_commit
from codebase_rag.sync_guard import retire_stranded_runs, run_owner, stranded_runs
from codebase_rag.sync_lock import repo_sync_lock
from codebase_rag.tools import markdown_authoring
from codebase_rag.tools import tool_descriptions as td
from codebase_rag.tools.ast_grep_service import AstGrepService
from codebase_rag.tools.code_retrieval import CodeRetriever
from codebase_rag.tools.directory_lister import DirectoryLister
from codebase_rag.tools.duplicate_detection import (
    find_duplicate_code as run_find_duplicate_code,
)
from codebase_rag.tools.file_editor import FileEditor
from codebase_rag.tools.file_reader import FileReader, read_file_text
from codebase_rag.tools.file_writer import FileWriter
from codebase_rag.tools.intelligent_retrieval import search_response
from codebase_rag.tools.retrieval_plan import Hop
from codebase_rag.tools.semantic_search import (
    get_function_source_by_id,
    semantic_code_search,
    semantic_search_functions,
)
from codebase_rag.tools.structural_editor import (
    structural_replace as run_structural_replace,
)
from codebase_rag.tools.structural_search import (
    structural_search as run_structural_search,
)
from codebase_rag.types_defs import (
    CodeSnippetResultDict,
    DeleteProjectErrorResult,
    DeleteProjectResult,
    DeleteProjectSuccessResult,
    GraphRowsPage,
    IndexingStatusResult,
    JsonValue,
    ListProjectsErrorResult,
    ListProjectsResult,
    ListProjectsSuccessResult,
    MCPHandlerType,
    MCPInputSchema,
    MCPInputSchemaProperty,
    MCPToolSchema,
    PropertyValue,
    ReingestReport,
    ReingestToolResult,
    ResultRow,
    RetrievalHopInput,
    SemanticSearchResult,
    StructuralReplaceChange,
)
from codebase_rag.utils.dependencies import has_ast_grep, has_semantic_dependencies
from codebase_rag.utils.path_utils import derive_project_name, nested_project_names
from codebase_rag.vector_store import clear_all_embeddings, delete_project_embeddings
from codebase_rag.workspaces import WorkspaceConfig, WorkspaceRepo

if TYPE_CHECKING:
    from codebase_rag.crash_correlation import (
        FrameResolutionRate,
        RootCauseReport,
        TracebackReport,
    )
    from codebase_rag.messaging.queries import SiteRow, TopicRow
    from codebase_rag.trace.records import FramePoint


type _TopicResponse = list[TopicRow] | list[SiteRow] | dict[str, JsonValue]


def _found_nothing(result: object) -> bool:
    """An empty walk, or a lookup that answered `found: false`."""
    return result == [] or (
        isinstance(result, dict) and result.get(cs.MCP_KEY_FOUND) is False
    )


async def _read_file_body(
    reader: FileReader,
    file_path: str,
    offset: int | None,
    limit: int | None,
) -> str:
    if offset is not None or limit is not None:
        resolved_root = reader.files.root
        try:
            full_path = (resolved_root / file_path).resolve()
            full_path.relative_to(resolved_root)
        except (ValueError, RuntimeError):
            return te.failure(lg.FILE_OUTSIDE_ROOT.format(action="access"))
        start = offset if offset is not None else 0
        return await _run_in_thread(
            _read_file_slice, reader.files, full_path, start, limit, file_path
        )
    # Returned as is: a ToolFailure must stay one (issue #2650).
    # Not through the agent's tool: that one defers a credential
    # file for approval, and this path has already decided.
    return await read_file_text(reader, file_path)


def _read_file_slice(
    files: ProjectFiles,
    full_path: Path,
    start: int,
    limit: int | None,
    file_path: str,
) -> str:
    with files.open_text(full_path, resolve=False) as f:
        # islice() refuses a count past sys.maxsize; no file has that many
        # lines, so the clamped skip reads to the same end.
        skipped_count = sum(1 for _ in itertools.islice(f, min(start, sys.maxsize)))

        if limit is not None:
            sliced_lines = [line for _, line in zip(range(limit), f)]
        else:
            sliced_lines = list(f)

        paginated_content = "".join(sliced_lines)
        remaining_lines_count = sum(1 for _ in f)

    total_lines = skipped_count + len(sliced_lines) + remaining_lines_count
    # Offset 0 is the start even of an empty file; any other offset must
    # land on a line.
    if start >= total_lines and start > 0:
        return te.failure(
            cs.MCP_READ_PAST_END.format(offset=start, path=file_path, total=total_lines)
        )
    header = cs.MCP_PAGINATION_HEADER.format(
        start=start + 1,
        end=start + len(sliced_lines),
        total=total_lines,
    )
    return header + paginated_content


# The read-only tools routed through `_graph_query`. Listed rather than
# inferred: `rename` shares that path for the ingestor lock but is a WRITE,
# and refusing it here would replace its own refusal payload (which carries
# `ambiguous`/`unlocatable`) with a generic error.
#
# This set only governs the `_graph_query` dispatcher. Seven other handlers
# (flow_verdict, explain_traceback, rank_root_causes, semantic_search,
# find_duplicate_code, get_function_source, get_code_snippet) do not go
# through that dispatcher at all -- which is exactly why they went unguarded
# until PR #1547 -- and call `_incomplete_refusal` directly instead.
#
# An explicit inventory fails OPEN: a tool nobody adds here is simply not
# guarded, silently. `_GRAPH_READING_TOOLS` below closes that by naming the
# NON-readers instead, so a new tool is guarded by default and
# `test_every_graph_reader_is_guarded` fails if one is neither.
# The tools that do NOT read the code graph: lifecycle and project
# management, and plain file and text operations.
# Named this way round deliberately. The graph readers are then everything
# else, so a tool added to `MCPToolName` counts as a reader until someone
# says otherwise, and `test_every_graph_reader_is_guarded` fails until it is
# either guarded or listed here. The previous shape -- an explicit list of
# readers -- failed OPEN, which is how seven readers went unguarded from the
# day the incomplete-graph refusal was written (PR #1547).
_NOT_GRAPH_READERS = frozenset(
    {
        cs.MCPToolName.LIST_PROJECTS,
        cs.MCPToolName.DELETE_PROJECT,
        cs.MCPToolName.WIPE_DATABASE,
        cs.MCPToolName.INDEX_REPOSITORY,
        cs.MCPToolName.UPDATE_REPOSITORY,
        cs.MCPToolName.REINGEST,
        cs.MCPToolName.RENAME,
        cs.MCPToolName.CHANGE_SIGNATURE,
        # An EDIT like RENAME and CHANGE_SIGNATURE above: it runs its own
        # re-ingest behind the incomplete-run marker and holds the result to
        # the postcondition contract, so refusing up front on a partial graph
        # would block the operation that repairs it (issue #1534).
        cs.MCPToolName.MOVE,
        # EXTRACT and INLINE are graph-driven edits of the same shape as MOVE:
        # each runs its own re-ingest behind the incomplete-run marker and is
        # held to the postcondition contract (Copilot, PR #2061).
        cs.MCPToolName.EXTRACT,
        cs.MCPToolName.INLINE,
        # Graph-native symbol CRUD edits run their own scoped re-ingest and
        # postcondition check, matching MOVE/EXTRACT/INLINE (#3867).
        cs.MCPToolName.ADD_SYMBOL,
        cs.MCPToolName.REPLACE_SYMBOL,
        cs.MCPToolName.DELETE_SYMBOL,
        cs.MCPToolName.SURGICAL_REPLACE_CODE,
        cs.MCPToolName.READ_FILE,
        cs.MCPToolName.AUTHOR_MARKDOWN,
        cs.MCPToolName.WRITE_FILE,
        cs.MCPToolName.DELETE_FILE,
        cs.MCPToolName.MOVE_FILE,
        cs.MCPToolName.EDITS_SHOW,
        cs.MCPToolName.EDITS_UNDO,
        cs.MCPToolName.LIST_DIRECTORY,
        cs.MCPToolName.FIND_FILES,
        cs.MCPToolName.SEARCH_TEXT,
        cs.MCPToolName.STRUCTURAL_SEARCH,
        cs.MCPToolName.STRUCTURAL_REPLACE,
    }
)

# Every graph reader, derived. `_READS_THE_GRAPH` below is the subset routed
# through `_graph_query`; the rest call `_incomplete_refusal` themselves.
_GRAPH_READING_TOOLS = frozenset(cs.MCPToolName) - _NOT_GRAPH_READERS

_READS_THE_GRAPH = frozenset(
    {
        cs.MCPToolName.INTELLIGENT_CODE_SEARCH,
        cs.MCPToolName.RESOLVE,
        cs.MCPToolName.DEFINITION,
        cs.MCPToolName.CALLERS,
        cs.MCPToolName.CALLEES,
        cs.MCPToolName.IMPLEMENTORS,
        cs.MCPToolName.OVERRIDES,
        cs.MCPToolName.IMPORTERS,
        cs.MCPToolName.TESTS_REACHING,
        *cs.MCP_DEPLOYMENT_TOOLS,
        *cs.MCP_TOPIC_TOOLS,
        *cs.MCP_SCHEMA_TOOLS,
        cs.MCPToolName.ENDPOINTS,
        cs.MCPToolName.ENDPOINT_CALLERS,
        cs.MCPToolName.REMOTE_DEPENDENCIES,
        # `annotate` writes, but it READS first: the subject is resolved
        # against the graph, and on a partial graph a missing sibling makes
        # an ambiguous name look unique, so the note lands on the wrong
        # definition with no refusal. Guarded like the readers (#1808).
        cs.MCPToolName.ANNOTATE,
        cs.MCPToolName.GLOSSES,
        cs.MCPToolName.DELETE_GLOSS,
        cs.MCPToolName.DEAD_CODE,
        cs.MCPToolName.FIND_PATH,
        # A pure READER, unlike the edit operations in `_NOT_GRAPH_READERS`:
        # it ranks and excerpts, and writes nothing. It is routed through
        # `_graph_query` like the deterministic readers above, so it belongs
        # here rather than being exempted -- a partial graph would silently
        # drop callers, callees and reaching tests from the slice, and the
        # budget would be spent on a context that is quietly incomplete
        # (issue #1536).
        cs.MCPToolName.CONTEXT,
    }
)

# The relationships each tool needs for a non-empty answer:
# every one its queries MATCH, not the ones they only count or optionally
# join. All sit in opt-in groups, so on a project synced without one
# an empty answer means "never recorded", not "none" (issue #2521).
_CAPTURE_READ_BY: dict[cs.MCPToolName, frozenset[cs.RelationshipType]] = {
    **dict.fromkeys(
        cs.MCP_TOPIC_TOOLS,
        frozenset(
            {cs.RelationshipType.PUBLISHES_TO, cs.RelationshipType.CONSUMES_FROM}
        ),
    ),
    **dict.fromkeys(cs.MCP_SCHEMA_TOOLS, cs.CAPTURE_GROUP_RELS[cs.CaptureGroup.SCHEMA]),
    cs.MCPToolName.ENDPOINTS: frozenset({cs.RelationshipType.EXPOSES}),
    # A caller reaches the handler's EXPOSES through its own READS_FROM or
    # WRITES_TO, by way of RESOLVES_TO for a URL: with any of them left out
    # some callers could never have been recorded (bot review on PR #2596).
    cs.MCPToolName.ENDPOINT_CALLERS: frozenset(
        {
            cs.RelationshipType.EXPOSES,
            cs.RelationshipType.READS_FROM,
            cs.RelationshipType.WRITES_TO,
            cs.RelationshipType.RESOLVES_TO,
        }
    ),
    cs.MCPToolName.REMOTE_DEPENDENCIES: frozenset(
        {cs.RelationshipType.READS_FROM, cs.RelationshipType.WRITES_TO}
    ),
}


async def _finish_shielded[T](work: asyncio.Future[T]) -> None:
    try:
        await asyncio.wait((work,))
    except asyncio.CancelledError:
        if not work.done():
            await _finish_shielded(work)
        raise


async def _await_to_completion[T](awaitable: Awaitable[T]) -> T:
    """Await `awaitable` in its own task so a cancelled request cannot outrun it.

    What is delivered once `work` finishes has to be the cancellation that
    arrived, never a new one. The server cancels a request through that
    request's anyio scope, which catches only its own cancellation: any other
    passed it, ended the session's task group, and shut the server down for
    every later call.
    """
    work = asyncio.ensure_future(awaitable)
    # anyio cancels a task again on every pass of the event loop until it
    # leaves the scope, which kept the loop spinning for as long as the work
    # ran. Shielded, the scope's cancellation waits for the checkpoint below;
    # `_finish_shielded` drains a plain `Task.cancel()`, which no shield holds
    # back, and re-raises it once `work` finishes.
    try:
        with anyio.CancelScope(shield=True):
            await _finish_shielded(work)
        await checkpoint_if_cancelled()
    except asyncio.CancelledError as exc:
        # The caller of a cancelled request gets its cancellation, not the
        # failure of work it no longer waits for (bot review on PR #2987);
        # that failure stays attached as the cancellation's cause.
        failure = None if work.cancelled() else work.exception()
        if failure is not None:
            raise exc from failure
        raise
    return work.result()


async def _run_in_thread[**P, T](
    fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> T:
    """`asyncio.to_thread` that a cancelled request cannot outrun.

    Cancelling a request cancels its handler, but no thread can be stopped:
    with a bare `to_thread` the handler unwound at once, its `async with
    self._ingestor_lock` released, and the next mutating call ran while the
    thread was still writing. A `delete_project` under a cancelled
    `index_repository` left 13,404 orphan nodes that every later sync and
    delete missed (issue #2920). The cancellation is delivered once the
    thread has ended, so a lock taken around this call is held as long as
    the work it guards runs.
    """
    return await _await_to_completion(asyncio.to_thread(fn, *args, **kwargs))


@asynccontextmanager
async def _on_cancel(action: Callable[[], None]) -> AsyncGenerator[None]:
    """Run `action` before a cancellation leaves the body."""
    try:
        yield
    except asyncio.CancelledError:
        action()
        raise


def _parse_error_lead(
    delta: sd.StructuralDelta, bases: dict[str, bytes | None] | None
) -> str:
    # The lead naming the files a write left unparsable (issue #3232).
    # Without the bases nothing was parsed, so there is nothing to lead.
    if bases is None or not delta["parse_errors"]:
        return ""
    return cs.MCP_PARSE_ERROR_LEAD.format(
        errors="; ".join(error["message"] for error in delta["parse_errors"])
    )


def _recording(
    callback: Callable[[list[str]], ReingestReport], calls: list[list[str]]
) -> Callable[[list[str]], ReingestReport]:
    def recorded(paths: list[str]) -> ReingestReport:
        calls.append(paths)
        return callback(paths)

    return recorded


def _not_indexed_hint(
    workspace: WorkspaceConfig,
    missing: list[WorkspaceRepo],
    roots: dict[str, str | None],
) -> str:
    """Which workspace projects the graph lacks, and for each repo whose
    code the graph holds under another project, which one (issue #2867)."""
    hint = cs.MCP_WORKSPACE_NOT_INDEXED.format(
        workspace=workspace.name,
        names=cs.SEPARATOR_COMMA_SPACE.join(r.project_name for r in missing),
    )
    windows = sys.platform == cs.PLATFORM_WINDOWS
    for repo in missing:
        # Forward slashes: `C:/...` reads the same in every shell. The project
        # name is quoted too: a workspace file does not constrain it, and the
        # command is meant to be pasted into a shell (PR #2964 review).
        path = _shell_argument(repo.repo_path().as_posix(), windows)
        project = _shell_argument(repo.project_name, windows)
        if path is None or project is None:
            hint += cs.MCP_WORKSPACE_INDEX_UNQUOTABLE.format(
                path=repo.repo_path().as_posix(), project=repo.project_name
            )
            continue
        hint += cs.MCP_WORKSPACE_INDEX_COMMAND.format(path=path, project=project)
    for repo in missing:
        holder = _project_holding(repo.repo_path(), roots)
        if holder is None:
            continue
        project, root = holder
        template = (
            cs.MCP_WORKSPACE_REPO_INDEXED_AS
            if root == repo.repo_path()
            else cs.MCP_WORKSPACE_REPO_INDEXED_INSIDE
        )
        hint += template.format(
            path=repo.repo_path(),
            project=project,
            root=root,
            expected=repo.project_name,
        )
    return hint


def _shell_argument(value: str, windows: bool) -> str | None:
    """`value` as one argument of a command pasted into this host's shell,
    or None when no quoting keeps it one.

    `shlex.quote` quotes for a POSIX shell only: cmd.exe reads its single
    quotes as ordinary characters, so a project named `alpha & whoami & rem `
    ran `whoami` there (Greptile review of PR #2964). Double quotes keep `&`,
    `|` and spaces literal in cmd.exe, PowerShell and Git Bash alike, but
    not the characters each still expands inside them.
    """
    if not windows:
        return shlex.quote(value)
    # Left bare when every shell reads it as one word, as `shlex.quote`
    # leaves a plain value bare.
    if cs.MCP_WINDOWS_SHELL_PLAIN.fullmatch(value):
        return value
    if any(c in cs.MCP_WINDOWS_SHELL_UNQUOTABLE or not c.isprintable() for c in value):
        return None
    return f'"{value}"'


def _project_holding(
    repo_path: Path, roots: dict[str, str | None]
) -> tuple[str, Path] | None:
    # The project indexed from the repo itself or from the closest directory
    # above it: that index is where the repo's code is.
    holders = [
        (name, root)
        for name, raw in roots.items()
        if raw
        and (root := _resolved_root(raw)) is not None
        and repo_path.is_relative_to(root)
    ]
    if not holders:
        return None
    return max(holders, key=lambda h: len(h[1].parts))


def _resolved_root(raw: str) -> Path | None:
    # Another project's stored root may since have become a link loop
    # (`resolve` raises RuntimeError for one on Python 3.12) or unreadable:
    # it holds none of the workspace's repos, and must not cost the listing
    # the projects already found (CodeRabbit, PR #2964).
    try:
        return Path(raw).resolve()
    except (OSError, RuntimeError):
        return None


def _resolution_section(resolution: "FrameResolutionRate") -> dict:
    # `rate` is a property, so `_asdict()` omits it; mapped explicitly
    # because the ratio is the number the caller acts on (issue #227).
    return {
        "total": resolution.total,
        "resolved": resolution.resolved,
        "rate": resolution.rate,
    }


def _explained_section(report: "TracebackReport") -> dict:
    """One exception of an explained traceback: the one that propagated, or
    a member of an ExceptionGroup, with members of its own (issue #3235)."""
    return {
        "exception_type": report.exception_type,
        "exception_message": report.exception_message,
        "frames": [frame._asdict() for frame in report.frames],
        "resolution": _resolution_section(report.resolution),
        "note": report.note,
        "members": [_explained_section(member) for member in report.members],
        "causes": [_explained_section(cause) for cause in report.causes],
        "omitted_causes": report.omitted_causes,
        **({"relation": report.relation} if report.relation else {}),
        "omitted_members": report.omitted_members,
    }


def _ranked_section(report: "RootCauseReport") -> dict:
    """One exception's ranking, as `_explained_section` lays it out."""
    return {
        "exception_type": report.exception_type,
        "exception_message": report.exception_message,
        "failing": report.failing,
        "anchor_is_crash_site": report.anchor_is_crash_site,
        "candidates": [candidate._asdict() for candidate in report.candidates],
        "resolution": _resolution_section(report.resolution),
        "note": report.note,
        "members": [_ranked_section(member) for member in report.members],
        "causes": [_ranked_section(cause) for cause in report.causes],
        "omitted_causes": report.omitted_causes,
        **({"relation": report.relation} if report.relation else {}),
        "omitted_members": report.omitted_members,
    }


def _apply_prefix_map(raw_path: str, path_prefix_map: dict[str, str] | None) -> str:
    """Apply longest-matching prefix rewrite from `path_prefix_map`."""
    if not path_prefix_map:
        return raw_path
    normalised = raw_path.replace("\\", "/")
    rules = sorted(
        (
            (k.replace("\\", "/").rstrip("/"), v)
            for k, v in path_prefix_map.items()
            if k
        ),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for src, dst in rules:
        if normalised == src:
            return dst
        if normalised.startswith(f"{src}/"):
            tail = normalised[len(src) + 1 :]
            return str(Path(dst) / tail)
    return raw_path


_STR_ITEMS: dict[str, str] = {cs.MCPSchemaField.TYPE: cs.MCPSchemaType.STRING}


def _prop(
    description: str,
    kind: cs.MCPSchemaType = cs.MCPSchemaType.STRING,
    *,
    default: str | int | float | bool | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
    min_items: int | None = None,
    max_items: int | None = None,
    items: dict[str, JsonValue] | None = None,
    additional_properties: dict[str, str] | None = None,
) -> MCPInputSchemaProperty:
    spec = MCPInputSchemaProperty(type=kind, description=description)
    if default is not None:
        spec["default"] = default
    if minimum is not None:
        spec["minimum"] = minimum
    if maximum is not None:
        spec["maximum"] = maximum
    if min_items is not None:
        spec["minItems"] = min_items
    if max_items is not None:
        spec["maxItems"] = max_items
    if items is not None:
        spec["items"] = items
    if additional_properties is not None:
        spec["additionalProperties"] = additional_properties
    return spec


def _str_array(description: str) -> MCPInputSchemaProperty:
    return _prop(description, cs.MCPSchemaType.ARRAY, items=dict(_STR_ITEMS))


# asyncio.to_thread carries the request's confidence floor into the graph read.
_RESOLUTION_FLOOR: ContextVar[str | None] = ContextVar(
    "mcp_resolution_floor", default=None
)
_SERVICE_SCOPE: ContextVar[str | None] = ContextVar("mcp_service", default=None)


@dataclass(frozen=True, slots=True)
class _DeploymentRead[T]:
    """Keep service selection and its report together until the lock is held."""

    service: str | None
    read: Callable[[str], T]

    def __call__(self, name: str) -> T:
        return self.read(name)


def _service_handler[T](
    handler: Callable[..., Awaitable[T]],
) -> Callable[..., Awaitable[T]]:
    """Carry the MCP-only alternative to project into the locked graph read.

    Each request has its own context, including while it waits for the
    ingestor. Resolving before that wait could use a superseded BUILDS edge.
    """

    async def read(
        *positional: JsonValue, service: str | None = None, **args: JsonValue
    ) -> T:
        token = _SERVICE_SCOPE.set(service)
        try:
            return await handler(*positional, **args)
        finally:
            _SERVICE_SCOPE.reset(token)

    return read


class MCPToolsRegistry:
    # Class-level defaults so registries built via `__new__` in test fixtures stay safe.
    _incomplete_project: str | None = None
    _incomplete_projects: Collection[str] = frozenset()
    _incomplete_unbounded: bool = False
    _indexing_status: IndexingStatusTracker | None = None
    workspace: WorkspaceConfig | None = None

    def __init__(
        self,
        project_root: str,
        ingestor: MemgraphIngestor,
        workspace: WorkspaceConfig | None = None,
    ) -> None:
        self.project_root = project_root
        self.ingestor = ingestor
        self.workspace = workspace
        self._ingestor_lock = asyncio.Lock()
        self._indexing_status = IndexingStatusTracker()
        self._live_updater: GraphUpdater | None = None
        self._graph_incomplete = False
        # Provenance of a failed marker clear so only its own recovery may heal it.
        self._flag_from_failed_clear: str | None = None
        # Per-instance run identity in durable :IncompleteRun markers.
        self._run_id: str = uuid.uuid4().hex
        self._incomplete_project: str | None = None
        self._incomplete_projects: set[str] = set()
        self._incomplete_unbounded: bool = False
        # The projects whose refresh stopped before its first graph write
        # during the current edit (`_refuse_unrefreshed_on_cancel`).
        self._unrefreshed_projects: set[str] = set()

        self.parsers, self.queries = load_parsers()

        self.code_retriever = CodeRetriever(project_root, ingestor)
        self.project_files = ProjectFiles(Path(project_root))
        self.file_editor = FileEditor(files=self.project_files)
        self.file_reader = FileReader(files=self.project_files)
        self.file_writer = FileWriter(files=self.project_files)
        self.directory_lister = DirectoryLister(project_root=project_root)
        self.ast_grep_service = AstGrepService(project_root=project_root)
        self._last_surgical_bases: dict[str, bytes | None] | None = None
        self._last_surgical_committed = False
        self._structural_written: list[str] = []
        self._structural_available = has_ast_grep()
        self._function_source_roots_cache: dict[str, dict[str, str | None]] = {}

        self._semantic_search_available = has_semantic_dependencies()
        if not self._semantic_search_available:
            logger.info(lg.MCP_SEMANTIC_NOT_AVAILABLE)

        self._tools: dict[str, ToolMetadata] = self._build_tools()

    def _tool(
        self,
        name: cs.MCPToolName,
        handler: MCPHandlerType,
        properties: Mapping[cs.MCPParamName, MCPInputSchemaProperty] | None = None,
        required: Sequence[str] | None = None,
        *,
        returns_json: bool = True,
        with_project: bool = False,
        project_desc: str | None = None,
    ) -> ToolMetadata:
        props: dict[str, MCPInputSchemaProperty] = {
            str(k): v for k, v in (properties or {}).items()
        }
        if with_project:
            props[cs.MCPParamName.PROJECT] = _prop(
                project_desc
                if project_desc is not None
                else self._project_default_description()
            )
        if name in cs.MCP_SERVICE_SCOPED_TOOLS:
            props[cs.MCPParamName.SERVICE] = _prop(td.MCP_PARAM_SERVICE)
            if name not in cs.MCP_DEPLOYMENT_TOOLS:
                handler = _service_handler(handler)
        return ToolMetadata(
            name=name,
            description=td.MCP_TOOLS[name],
            input_schema=MCPInputSchema(
                type=cs.MCPSchemaType.OBJECT,
                properties=props,
                required=list(required or ()),
            ),
            handler=handler,
            returns_json=returns_json,
        )

    def _build_tools(self) -> dict[str, ToolMetadata]:
        P = cs.MCPParamName
        T = cs.MCPToolName
        S = cs.MCPSchemaType
        proj_default = self._project_default_description()
        resolution_floor = MCPInputSchemaProperty(
            type=S.STRING,
            description=td.MCP_PARAM_MIN_RESOLUTION,
            enum=[floor.value for floor in cs.ResolutionFloor],
        )
        depth_limit_props = {
            P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
            P.DEPTH: _prop(td.MCP_PARAM_DEPTH, S.INTEGER),
            P.LIMIT: _prop(td.MCP_PARAM_GRAPH_LIMIT, S.INTEGER),
        }
        call_props = {**depth_limit_props, P.MIN_RESOLUTION: resolution_floor}
        tools: dict[str, ToolMetadata] = {
            T.LIST_PROJECTS: self._tool(T.LIST_PROJECTS, self.list_projects),
            T.DELETE_PROJECT: self._tool(
                T.DELETE_PROJECT,
                self.delete_project,
                {P.PROJECT_NAME: _prop(td.MCP_PARAM_PROJECT_NAME)},
                [P.PROJECT_NAME],
            ),
            T.WIPE_DATABASE: self._tool(
                T.WIPE_DATABASE,
                self.wipe_database,
                {P.CONFIRM: _prop(td.MCP_PARAM_CONFIRM, S.BOOLEAN)},
                [P.CONFIRM],
                returns_json=False,
            ),
            T.INDEX_REPOSITORY: self._tool(
                T.INDEX_REPOSITORY, self.index_repository, returns_json=False
            ),
            T.UPDATE_REPOSITORY: self._tool(
                T.UPDATE_REPOSITORY, self.update_repository, returns_json=False
            ),
            T.INDEXING_STATUS: self._tool(T.INDEXING_STATUS, self.indexing_status),
            T.REINGEST: self._tool(
                T.REINGEST,
                self.reingest,
                {
                    P.PATHS: _str_array(td.MCP_PARAM_REINGEST_PATHS),
                    P.DELETED: _str_array(td.MCP_PARAM_REINGEST_DELETED),
                },
                [P.PATHS],
            ),
            T.RESOLVE: self._tool(
                T.RESOLVE,
                self.resolve,
                {P.TARGET: _prop(td.MCP_PARAM_TARGET)},
                [P.TARGET],
                with_project=True,
            ),
            T.DEFINITION: self._tool(
                T.DEFINITION,
                self.definition,
                {P.QUALIFIED_NAME: _prop(td.MCP_PARAM_UNIQUE_NAME)},
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.CALLERS: self._tool(
                T.CALLERS,
                self.callers,
                {
                    **call_props,
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_UNIQUE_NAME),
                },
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.CALLEES: self._tool(
                T.CALLEES,
                self.callees,
                call_props,
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.IMPLEMENTORS: self._tool(
                T.IMPLEMENTORS,
                self.implementors,
                depth_limit_props,
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.OVERRIDES: self._tool(
                T.OVERRIDES,
                self.overrides,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.DEPTH: _prop(td.MCP_PARAM_DEPTH, S.INTEGER),
                },
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.ANNOTATE: self._tool(
                T.ANNOTATE,
                self.annotate,
                {
                    P.TARGET: _prop(td.MCP_PARAM_TARGET),
                    P.BODY: _prop(td.MCP_PARAM_GLOSS_BODY),
                    P.KIND: _prop(td.MCP_PARAM_GLOSS_KIND),
                    P.MENTIONS: _prop(td.MCP_PARAM_GLOSS_MENTIONS),
                    P.AUTHOR: _prop(td.MCP_PARAM_GLOSS_AUTHOR),
                },
                [P.TARGET, P.BODY, P.KIND],
                with_project=True,
            ),
            T.GLOSSES: self._tool(
                T.GLOSSES,
                self.glosses,
                {P.TARGET: _prop(td.MCP_PARAM_TARGET)},
                [P.TARGET],
                with_project=True,
            ),
            T.DELETE_GLOSS: self._tool(
                T.DELETE_GLOSS,
                self.delete_gloss,
                {P.QUALIFIED_NAME: _prop(td.MCP_PARAM_GLOSS_QN)},
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.DEAD_CODE: self._tool(
                T.DEAD_CODE,
                self.dead_code,
                {
                    P.INCLUDE_GENERATED: _prop(
                        td.MCP_PARAM_INCLUDE_GENERATED, S.BOOLEAN
                    ),
                    P.INCLUDE_TESTS: _prop(td.MCP_PARAM_INCLUDE_TESTS, S.BOOLEAN),
                    P.INCLUDE_CLASSES: _prop(td.MCP_PARAM_INCLUDE_CLASSES, S.BOOLEAN),
                    P.MIN_RESOLUTION: resolution_floor,
                    P.PUBLIC_ROOTS: _prop(td.MCP_PARAM_PUBLIC_ROOTS, S.BOOLEAN),
                    P.EXCLUDE: _str_array(td.MCP_PARAM_EXCLUDE_GLOBS),
                    P.LIMIT: _prop(td.MCP_PARAM_GRAPH_LIMIT, S.INTEGER, minimum=1),
                },
                with_project=True,
            ),
            T.CHECK: self._tool(
                T.CHECK,
                self.check,
                {
                    P.INCLUDE_GENERATED: _prop(
                        td.MCP_PARAM_INCLUDE_GENERATED, S.BOOLEAN
                    ),
                    P.BASE: _prop(td.MCP_PARAM_CHECK_BASE),
                    P.ISOLATED: _prop(td.MCP_PARAM_CHECK_ISOLATED, S.BOOLEAN),
                },
                with_project=True,
            ),
            T.GRAPH_STATS: self._tool(
                T.GRAPH_STATS,
                self.graph_stats,
                with_project=True,
                project_desc=(
                    proj_default if self.workspace is None else td.MCP_PARAM_PROJECT
                ),
            ),
            T.FIND_PATH: self._tool(
                T.FIND_PATH,
                self.find_path,
                {
                    P.SOURCE: _prop(td.MCP_PARAM_PATH_SOURCE),
                    P.SINK: _prop(td.MCP_PARAM_PATH_SINK),
                    P.MAX_DEPTH: _prop(
                        td.MCP_PARAM_PATH_MAX_DEPTH, S.INTEGER, minimum=1
                    ),
                    P.REL_TYPES: _str_array(td.MCP_PARAM_REL_TYPES),
                },
                [P.SOURCE, P.SINK],
                with_project=True,
            ),
            T.RUN_CYPHER: self._tool(
                T.RUN_CYPHER,
                self.run_cypher,
                {
                    P.CYPHER: _prop(td.MCP_PARAM_CYPHER),
                    P.LIMIT: _prop(td.MCP_PARAM_CYPHER_LIMIT, S.INTEGER, minimum=1),
                },
                [P.CYPHER],
                with_project=True,
            ),
            T.FIND_FILES: self._tool(
                T.FIND_FILES,
                self.find_files,
                {
                    P.PATTERN: _prop(td.MCP_PARAM_FILE_PATTERN),
                    P.DIRECTORY: _prop(td.MCP_PARAM_SEARCH_DIR),
                    P.MAX_RESULTS: _prop(
                        td.MCP_PARAM_MAX_RESULTS, S.INTEGER, minimum=1
                    ),
                    P.INCLUDE_IGNORED: _prop(td.MCP_PARAM_INCLUDE_IGNORED, S.BOOLEAN),
                },
                with_project=True,
            ),
            T.SEARCH_TEXT: self._tool(
                T.SEARCH_TEXT,
                self.search_text,
                {
                    P.PATTERN: _prop(td.MCP_PARAM_SEARCH_PATTERN),
                    P.DIRECTORY: _prop(td.MCP_PARAM_SEARCH_DIR),
                    P.FILE_GLOB: _prop(td.MCP_PARAM_FILE_GLOB),
                    P.REGEX: _prop(td.MCP_PARAM_REGEX, S.BOOLEAN),
                    P.CASE_SENSITIVE: _prop(td.MCP_PARAM_CASE_SENSITIVE, S.BOOLEAN),
                    P.MAX_RESULTS: _prop(
                        td.MCP_PARAM_MAX_RESULTS, S.INTEGER, minimum=1
                    ),
                },
                [P.PATTERN],
                with_project=True,
            ),
            T.IMPORTERS: self._tool(
                T.IMPORTERS,
                self.importers,
                {
                    P.MODULE_QN: _prop(td.MCP_PARAM_MODULE_QN),
                    P.THROUGH_REEXPORTS: _prop(
                        td.MCP_PARAM_THROUGH_REEXPORTS, S.BOOLEAN
                    ),
                    P.LIMIT: _prop(td.MCP_PARAM_GRAPH_LIMIT, S.INTEGER),
                },
                [P.MODULE_QN],
                with_project=True,
            ),
            T.TESTS_REACHING: self._tool(
                T.TESTS_REACHING,
                self.tests_reaching,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.MIN_RESOLUTION: resolution_floor,
                    P.MAX_DEPTH: _prop(td.MCP_PARAM_MAX_DEPTH, S.INTEGER),
                    P.LIMIT: _prop(td.MCP_PARAM_GRAPH_LIMIT, S.INTEGER),
                },
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.SERVICES: self._tool(T.SERVICES, self.services, with_project=True),
            T.CONFIG_READERS: self._tool(
                T.CONFIG_READERS,
                self.config_readers,
                {P.KEY: _prop(td.MCP_PARAM_KEY)},
                [P.KEY],
                with_project=True,
            ),
            T.CONFIG_DEFINITIONS: self._tool(
                T.CONFIG_DEFINITIONS,
                self.config_definitions,
                {P.KEY: _prop(td.MCP_PARAM_KEY)},
                [P.KEY],
                with_project=True,
            ),
            T.UNRESOLVED_CONFIG: self._tool(
                T.UNRESOLVED_CONFIG,
                self.unresolved_config,
                {P.ENVIRONMENT: _prop(td.MCP_PARAM_ENVIRONMENT)},
                with_project=True,
            ),
            T.TOPICS: self._tool(T.TOPICS, self.topics, with_project=True),
            T.TOPIC_CONSUMERS: self._tool(
                T.TOPIC_CONSUMERS,
                self.topic_consumers,
                {P.BROKER_TOPIC: _prop(td.MCP_PARAM_TOPIC)},
                [P.BROKER_TOPIC],
                with_project=True,
            ),
            T.TOPIC_PUBLISHERS: self._tool(
                T.TOPIC_PUBLISHERS,
                self.topic_publishers,
                {P.BROKER_TOPIC: _prop(td.MCP_PARAM_TOPIC)},
                [P.BROKER_TOPIC],
                with_project=True,
            ),
            T.TOPOLOGY: self._tool(T.TOPOLOGY, self.topology, with_project=True),
            T.TABLES: self._tool(T.TABLES, self.tables, with_project=True),
            T.COLUMNS: self._tool(
                T.COLUMNS,
                self.columns,
                {P.TABLE: _prop(td.MCP_PARAM_TABLE)},
                [P.TABLE],
                with_project=True,
            ),
            T.COLUMN_READERS: self._tool(
                T.COLUMN_READERS,
                self.column_readers,
                {P.COLUMN: _prop(td.MCP_PARAM_COLUMN)},
                [P.COLUMN],
                with_project=True,
            ),
            T.COLUMN_WRITERS: self._tool(
                T.COLUMN_WRITERS,
                self.column_writers,
                {P.COLUMN: _prop(td.MCP_PARAM_COLUMN)},
                [P.COLUMN],
                with_project=True,
            ),
            T.TABLE_FOR_MODEL: self._tool(
                T.TABLE_FOR_MODEL,
                self.table_for_model,
                {P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME)},
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.MIGRATION_IMPACT: self._tool(
                T.MIGRATION_IMPACT,
                self.migration_impact,
                {P.PATH: _prop(td.MCP_PARAM_MIGRATION_PATH)},
                [P.PATH],
                with_project=True,
            ),
            T.ENDPOINTS: self._tool(T.ENDPOINTS, self.endpoints, with_project=True),
            T.ENDPOINT_CALLERS: self._tool(
                T.ENDPOINT_CALLERS,
                self.endpoint_callers,
                {P.TARGET: _prop(td.MCP_PARAM_ENDPOINT_TARGET)},
                [P.TARGET],
                with_project=True,
            ),
            T.REMOTE_DEPENDENCIES: self._tool(
                T.REMOTE_DEPENDENCIES, self.remote_dependencies, with_project=True
            ),
            T.RENAME: self._tool(
                T.RENAME,
                self.rename,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.NEW_NAME: _prop(td.MCP_PARAM_NEW_NAME),
                    P.ALLOW_HEURISTIC: MCPInputSchemaProperty(
                        enum=[False, True, cs.HeuristicKind.UNIQUE_NAME.value],
                        description=td.MCP_PARAM_RENAME_ALLOW_HEURISTIC,
                    ),
                    P.ALLOW_EXTERNAL_OVERRIDE: _prop(
                        td.MCP_PARAM_ALLOW_EXTERNAL_OVERRIDE, S.BOOLEAN
                    ),
                    P.INCLUDE_DETAILS: _prop(
                        td.MCP_PARAM_RENAME_INCLUDE_DETAILS, S.BOOLEAN
                    ),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.QUALIFIED_NAME, P.NEW_NAME],
                with_project=True,
            ),
            T.CHANGE_SIGNATURE: self._tool(
                T.CHANGE_SIGNATURE,
                self.change_signature,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.NEW_PARAMS: _str_array(td.MCP_PARAM_NEW_PARAMS),
                    P.MAPPING: _prop(td.MCP_PARAM_MAPPING, S.OBJECT),
                    P.BODY_REPLACEMENTS: _prop(
                        (
                            "Optional exact text replacements within one Python function "
                            "body, committed together with signature and caller changes."
                        ),
                        S.OBJECT,
                        additional_properties={cs.MCPSchemaField.TYPE: S.STRING},
                    ),
                    P.INCLUDE_DETAILS: _prop(
                        "Include the complete diff and sites; false returns a short receipt.",
                        S.BOOLEAN,
                    ),
                    P.ALLOW_HEURISTIC: _prop(td.MCP_PARAM_ALLOW_HEURISTIC, S.BOOLEAN),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.QUALIFIED_NAME, P.NEW_PARAMS],
                with_project=True,
            ),
            T.MOVE: self._tool(
                T.MOVE,
                self.move,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.TARGET_MODULE: _prop(td.MCP_PARAM_TARGET_MODULE),
                    P.KEEP_ALIAS: _prop(td.MCP_PARAM_KEEP_ALIAS, S.BOOLEAN),
                    P.DRY_RUN: _prop(td.MCP_PARAM_MOVE_DRY_RUN, S.BOOLEAN),
                },
                [P.QUALIFIED_NAME, P.TARGET_MODULE],
                with_project=True,
            ),
            T.EXTRACT: self._tool(
                T.EXTRACT,
                self.extract,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.START_LINE: _prop(td.MCP_PARAM_START_LINE, S.INTEGER),
                    P.END_LINE: _prop(td.MCP_PARAM_END_LINE, S.INTEGER),
                    P.NEW_NAME: _prop(td.MCP_PARAM_NEW_NAME),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.QUALIFIED_NAME, P.START_LINE, P.END_LINE, P.NEW_NAME],
                with_project=True,
                project_desc=td.MCP_PARAM_PROJECT,
            ),
            T.INLINE: self._tool(
                T.INLINE,
                self.inline,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.QUALIFIED_NAME],
                with_project=True,
                project_desc=td.MCP_PARAM_PROJECT,
            ),
            T.ADD_SYMBOL: self._tool(
                T.ADD_SYMBOL,
                self.add_symbol,
                {
                    P.TARGET: _prop(td.MCP_PARAM_ADD_TARGET),
                    P.SOURCE: _prop(td.MCP_PARAM_CRUD_SOURCE),
                    P.IMPORTS: _str_array(td.MCP_PARAM_CRUD_IMPORTS),
                    P.ALLOW_DUPLICATES: _prop(td.MCP_PARAM_ALLOW_DUPLICATES, S.BOOLEAN),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.TARGET, P.SOURCE],
                with_project=True,
            ),
            T.REPLACE_SYMBOL: self._tool(
                T.REPLACE_SYMBOL,
                self.replace_symbol,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.SOURCE: _prop(td.MCP_PARAM_CRUD_SOURCE),
                    P.IMPORTS: _str_array(td.MCP_PARAM_CRUD_IMPORTS),
                    P.STRICT: _prop(td.MCP_PARAM_STRICT, S.BOOLEAN),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.QUALIFIED_NAME, P.SOURCE],
                with_project=True,
            ),
            T.DELETE_SYMBOL: self._tool(
                T.DELETE_SYMBOL,
                self.delete_symbol,
                {
                    P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
                    P.FORCE: _prop(td.MCP_PARAM_FORCE, S.BOOLEAN),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.QUALIFIED_NAME],
                with_project=True,
            ),
            T.INTELLIGENT_CODE_SEARCH: self._tool(
                T.INTELLIGENT_CODE_SEARCH,
                self.intelligent_code_search,
                {
                    P.NATURAL_LANGUAGE_QUERY: _prop(
                        td.MCP_PARAM_NATURAL_LANGUAGE_QUERY
                    ),
                    P.PLAN: _prop(
                        td.MCP_PARAM_RETRIEVAL_PLAN,
                        S.ARRAY,
                        min_items=1,
                        max_items=cs.RETRIEVAL_MAX_STEPS,
                        items=Hop.model_json_schema(),
                    ),
                    P.TOP_K: _prop(
                        td.MCP_PARAM_TOP_K,
                        S.INTEGER,
                        minimum=1,
                        maximum=cs.RETRIEVAL_MAX_K,
                        default=cs.RETRIEVAL_TOP_K,
                    ),
                    P.STOP_CONDITIONS: _prop(
                        td.MCP_PARAM_RETRIEVAL_STOPS,
                        S.ARRAY,
                        max_items=2,
                        items=dict(_STR_ITEMS),
                    ),
                    P.CONFIDENCE: _prop(
                        td.MCP_PARAM_RETRIEVAL_CONFIDENCE,
                        S.NUMBER,
                        minimum=0,
                        maximum=1,
                    ),
                },
                [P.NATURAL_LANGUAGE_QUERY],
                with_project=True,
            ),
            T.CONTEXT: self._tool(
                T.CONTEXT,
                self.context,
                {
                    P.TARGET: _prop(td.MCP_PARAM_CONTEXT_TARGET),
                    P.BUDGET_TOKENS: _prop(td.MCP_PARAM_BUDGET_TOKENS, S.INTEGER),
                },
                [P.TARGET],
                with_project=True,
            ),
            T.GET_CODE_SNIPPET: self._tool(
                T.GET_CODE_SNIPPET,
                self.get_code_snippet,
                {P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME)},
                [P.QUALIFIED_NAME],
            ),
            T.SURGICAL_REPLACE_CODE: self._tool(
                T.SURGICAL_REPLACE_CODE,
                self.surgical_replace_code,
                {
                    P.FILE_PATH: _prop(td.MCP_PARAM_FILE_PATH),
                    P.TARGET_CODE: _prop(td.MCP_PARAM_TARGET_CODE),
                    P.REPLACEMENT_CODE: _prop(td.MCP_PARAM_REPLACEMENT_CODE),
                },
                [P.FILE_PATH, P.TARGET_CODE, P.REPLACEMENT_CODE],
                returns_json=False,
            ),
            T.READ_FILE: self._tool(
                T.READ_FILE,
                self.read_file,
                {
                    P.FILE_PATH: _prop(td.MCP_PARAM_FILE_PATH),
                    P.OFFSET: _prop(
                        td.MCP_PARAM_OFFSET,
                        S.INTEGER,
                        minimum=cs.MCP_READ_OFFSET_MINIMUM,
                    ),
                    P.LIMIT: _prop(
                        td.MCP_PARAM_LIMIT, S.INTEGER, minimum=cs.MCP_READ_LIMIT_MINIMUM
                    ),
                },
                [P.FILE_PATH],
                returns_json=False,
                with_project=True,
            ),
            T.AUTHOR_MARKDOWN: self._tool(
                T.AUTHOR_MARKDOWN,
                self.author_markdown,
                {
                    **{
                        key: _prop(description)
                        for key, description in td.MCP_MARKDOWN_FIELDS.items()
                    },
                    P.PATHS: _str_array(td.MCP_MARKDOWN_PATHS),
                },
            ),
            T.WRITE_FILE: self._tool(
                T.WRITE_FILE,
                self.write_file,
                {
                    P.FILE_PATH: _prop(td.MCP_PARAM_FILE_PATH),
                    P.CONTENT: _prop(td.MCP_PARAM_CONTENT),
                },
                [P.FILE_PATH, P.CONTENT],
                returns_json=False,
            ),
            T.DELETE_FILE: self._tool(
                T.DELETE_FILE,
                self.delete_file,
                {
                    P.FILE_PATH: _prop(td.MCP_PARAM_FILE_PATH),
                    P.FORCE: _prop(td.MCP_PARAM_FORCE_FILE, S.BOOLEAN),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.FILE_PATH],
                with_project=True,
            ),
            T.MOVE_FILE: self._tool(
                T.MOVE_FILE,
                self.move_file,
                {
                    P.SOURCE_PATH: _prop(td.MCP_PARAM_SOURCE_PATH),
                    P.DEST_PATH: _prop(td.MCP_PARAM_DEST_PATH),
                    P.OVERWRITE: _prop(td.MCP_PARAM_OVERWRITE, S.BOOLEAN),
                    P.REWRITE_IMPORTS: _prop(td.MCP_PARAM_REWRITE_IMPORTS, S.BOOLEAN),
                    P.DRY_RUN: _prop(td.MCP_PARAM_RENAME_DRY_RUN, S.BOOLEAN),
                },
                [P.SOURCE_PATH, P.DEST_PATH],
                with_project=True,
            ),
            T.EDITS_SHOW: self._tool(
                T.EDITS_SHOW,
                self.edits_show,
                {
                    P.COUNT: _prop(td.MCP_PARAM_EDITS_COUNT, S.INTEGER, minimum=1),
                    P.INCLUDE_DIFF: _prop(td.MCP_PARAM_INCLUDE_DIFF, S.BOOLEAN),
                },
            ),
            T.EDITS_UNDO: self._tool(
                T.EDITS_UNDO,
                self.edits_undo,
                {P.COUNT: _prop(td.MCP_PARAM_EDITS_COUNT, S.INTEGER, minimum=1)},
                with_project=True,
            ),
            T.LIST_DIRECTORY: self._tool(
                T.LIST_DIRECTORY,
                self.list_directory,
                {
                    P.DIRECTORY_PATH: _prop(
                        td.MCP_PARAM_DIRECTORY_PATH, default=cs.MCP_DEFAULT_DIRECTORY
                    )
                },
                returns_json=False,
                with_project=True,
            ),
        }
        if self._semantic_search_available:
            tools[T.SEMANTIC_SEARCH] = self._tool(
                T.SEMANTIC_SEARCH,
                self.semantic_search,
                {
                    P.NATURAL_LANGUAGE_QUERY: _prop(
                        td.MCP_PARAM_NATURAL_LANGUAGE_QUERY
                    ),
                    P.TOP_K: _prop(td.MCP_PARAM_TOP_K, S.INTEGER, default=5),
                },
                [P.NATURAL_LANGUAGE_QUERY],
                returns_json=False,
                with_project=True,
                project_desc=td.MCP_PARAM_PROJECT,
            )
        if self._structural_available:
            tools[T.STRUCTURAL_SEARCH] = self._tool(
                T.STRUCTURAL_SEARCH,
                self.structural_search,
                {
                    P.PATTERN: _prop(td.MCP_PARAM_PATTERN),
                    P.LANGUAGE: _prop(td.MCP_PARAM_LANGUAGE),
                },
                [P.PATTERN],
                returns_json=False,
            )
            tools[T.STRUCTURAL_REPLACE] = self._tool(
                T.STRUCTURAL_REPLACE,
                self.structural_replace,
                {
                    P.PATTERN: _prop(td.MCP_PARAM_PATTERN),
                    P.REWRITE: _prop(td.MCP_PARAM_REWRITE),
                    P.LANGUAGE: _prop(td.MCP_PARAM_LANGUAGE),
                    P.DRY_RUN: _prop(td.MCP_PARAM_DRY_RUN, S.BOOLEAN, default=True),
                },
                [P.PATTERN, P.REWRITE],
                returns_json=False,
            )
        tools[T.FIND_DUPLICATE_CODE] = self._tool(
            T.FIND_DUPLICATE_CODE,
            self.find_duplicate_code,
            {
                P.PROJECT: _prop(proj_default),
                P.INCLUDE_GENERATED: _prop(
                    td.MCP_PARAM_INCLUDE_GENERATED, S.BOOLEAN, default=False
                ),
                P.THRESHOLD: _prop(
                    td.MCP_PARAM_THRESHOLD,
                    S.NUMBER,
                    default=cs.DUPLICATES_DEFAULT_THRESHOLD,
                ),
                P.MIN_SIZE: _prop(
                    td.MCP_PARAM_MIN_SIZE,
                    S.INTEGER,
                    default=cs.DUPLICATES_DEFAULT_MIN_NODES,
                ),
                P.LIMIT: _prop(
                    td.MCP_PARAM_DUPLICATES_LIMIT,
                    S.INTEGER,
                    default=cs.DUPLICATES_DEFAULT_GROUP_LIMIT,
                ),
            },
            returns_json=False,
        )
        tools[T.GET_FUNCTION_SOURCE] = self._tool(
            T.GET_FUNCTION_SOURCE,
            self.get_function_source,
            {
                P.NODE_ID: _prop(td.MCP_PARAM_NODE_ID, S.INTEGER),
                P.QUALIFIED_NAME: _prop(td.MCP_PARAM_QUALIFIED_NAME),
            },
            returns_json=False,
        )
        tools[T.FLOW_VERDICT] = self._tool(
            T.FLOW_VERDICT,
            self.flow_verdict,
            {
                P.SOURCE_QN: _prop(td.MCP_PARAM_SOURCE_QN),
                P.SINK_QN: _prop(td.MCP_PARAM_SINK_QN),
            },
            [P.SOURCE_QN, P.SINK_QN],
            with_project=True,
        )
        traceback_props = {
            P.TRACEBACK_TEXT: _prop(td.MCP_PARAM_TRACEBACK_TEXT),
            P.PATH_PREFIX_MAP: _prop(
                td.MCP_PARAM_PATH_PREFIX_MAP,
                S.OBJECT,
                additional_properties=dict(_STR_ITEMS),
            ),
        }
        tools[T.EXPLAIN_TRACEBACK] = self._tool(
            T.EXPLAIN_TRACEBACK,
            self.explain_traceback,
            traceback_props,
            [P.TRACEBACK_TEXT],
            with_project=True,
        )
        tools[T.RANK_ROOT_CAUSES] = self._tool(
            T.RANK_ROOT_CAUSES,
            self.rank_root_causes,
            traceback_props,
            [P.TRACEBACK_TEXT],
            with_project=True,
        )
        return tools

    def _workspace_name_refusal(
        self, qualified_name: str, indexed: list[str] | None = None
    ) -> str | None:
        """Why a qualified name is refused under a workspace: it belongs to
        no served project. The agent's source readers take a name, not a
        project, so the allow-list is applied to the name's project prefix
        (bot review on PR #1972). `indexed` is the graph's project list,
        read by the caller off the event loop; absent, it is read here."""
        if self.workspace is None:
            return None
        names = self.workspace.project_names()
        if indexed is None:
            indexed = self.ingestor.list_projects()
        owner = self._name_owner(qualified_name, [*names, *indexed])
        if owner is not None and owner in names:
            return None
        return cs.MCP_NAME_OUTSIDE_WORKSPACE.format(
            name=qualified_name,
            workspace=self.workspace.name,
            known=cs.SEPARATOR_COMMA_SPACE.join(names),
        )

    @staticmethod
    def _name_owner(qualified_name: str, projects: list[str]) -> str | None:
        # The name's project is the LONGEST indexed or served project name
        # it sits under, not the first served one that is a prefix: with
        # `foo` served and `foo.bar` indexed outside the workspace,
        # `foo.bar.pkg.fn` belongs to `foo.bar` (bot review on PR #1972,
        # the dotted-prefix class of issue #1970).
        owners = [
            (len(candidate), candidate)
            for candidate in set(projects)
            if qualified_name == candidate
            or qualified_name.startswith(f"{candidate}{cs.SEPARATOR_DOT}")
        ]
        return max(owners)[1] if owners else None

    def _workspace_source_refusal(self, qualified_name: str) -> str | None:
        """Why a source read of `qualified_name` is refused under a
        workspace: the name is outside it, or its project is served but the
        graph does not show it indexed from the workspace's checkout. The
        source readers read the graph-stored path, or fall back to this
        server's root, so a moved repo or a stale graph would otherwise serve
        an allowed name from outside the workspace; `definition` applies the
        same stored-root proof (Copilot, PR #1972). Reads the graph: call it
        off the event loop."""
        if self.workspace is None:
            return None
        indexed = self.ingestor.list_projects()
        refusal = self._workspace_name_refusal(qualified_name, indexed)
        if refusal is not None:
            return refusal
        names = self.workspace.project_names()
        owner = self._name_owner(qualified_name, [*names, *indexed])
        if owner is not None and self._source_root_for(owner) is not None:
            return None
        return cs.MCP_WORKSPACE_SOURCE_UNPROVEN.format(
            name=qualified_name, project=owner, workspace=self.workspace.name
        )

    async def flow_verdict(
        self,
        source_qualified_name: str,
        sink_qualified_name: str,
        project: str | None = None,
    ) -> dict:
        from codebase_rag.flow_verdict import flow_reachability_verdict

        resolved_project, workspace_refusal = self._resolve_flow_project(
            source_qualified_name, project
        )
        if resolved_project is None:
            return {cs.DICT_KEY_ERROR: workspace_refusal}
        # The edge scan and coverage read must see one consistent graph:
        # index/update handlers hold this lock while they delete and
        # rebuild, and an interleaved read would mix generations. The guard
        # is inside the lock for the same reason: a rebuild landing between
        # the check and the read leaves an approved read running against the
        # partial graph (Greptile, PR #1547).
        async with self._ingestor_lock:
            if refusal := await _run_in_thread(
                self._unindexed_refusal, resolved_project, project is not None
            ):
                return {cs.DICT_KEY_ERROR: refusal}
            if refusal := await _run_in_thread(
                self._incomplete_refusal,
                resolved_project,
                cs.MCPToolName.FLOW_VERDICT,
            ):
                return {cs.DICT_KEY_ERROR: refusal}
            if refusal := await _run_in_thread(
                self._flow_endpoint_refusal,
                resolved_project,
                source_qualified_name,
                sink_qualified_name,
            ):
                return {cs.DICT_KEY_ERROR: refusal}
            result = await _run_in_thread(
                flow_reachability_verdict,
                self.ingestor.fetch_all,
                resolved_project,
                source_qualified_name,
                sink_qualified_name,
            )
        return {
            **(
                {"terminating_column": result.path[-1]}
                if result.path and result.path[-1].startswith(cs.TABLE_QN_PREFIX)
                else {}
            ),
            "verdict": result.verdict,
            "path": list(result.path),
            "gaps": list(result.gaps),
            **(
                {"async_hops": [list(hop) for hop in result.async_hops]}
                if result.async_hops
                else {}
            ),
            # Where the path crosses a service boundary (issue #1603).
            "remote_hops": [list(hop) for hop in result.remote_hops],
        }

    async def explain_traceback(
        self,
        traceback_text: str,
        path_prefix_map: dict[str, str] | None = None,
        project: str | None = None,
    ) -> dict:
        from codebase_rag.crash_correlation import explain_traceback

        async with self._ingestor_lock:
            resolved_project, checkout_root, workspace_refusal = await _run_in_thread(
                self._resolve_traceback_project,
                traceback_text,
                path_prefix_map,
                project,
                cs.MCPToolName.EXPLAIN_TRACEBACK,
            )
            if resolved_project is None or checkout_root is None:
                return {cs.DICT_KEY_ERROR: workspace_refusal}
            if refusal := await _run_in_thread(
                self._unindexed_refusal, resolved_project, project is not None
            ):
                return {cs.DICT_KEY_ERROR: refusal}
            if refusal := await _run_in_thread(
                self._incomplete_refusal,
                resolved_project,
                cs.MCPToolName.EXPLAIN_TRACEBACK,
            ):
                return {cs.DICT_KEY_ERROR: refusal}
            excluded_projects = await _run_in_thread(
                self._nested_projects_for, resolved_project
            )
            report = await _run_in_thread(
                explain_traceback,
                self.ingestor.fetch_all,
                resolved_project,
                checkout_root,
                traceback_text,
                path_prefix_map,
                excluded_projects=excluded_projects,
            )
        return {
            **_explained_section(report),
            "flow_gaps": list(report.flow_gaps),
            "inferred_checkout_root": report.inferred_root,
        }

    async def rank_root_causes(
        self,
        traceback_text: str,
        path_prefix_map: dict[str, str] | None = None,
        project: str | None = None,
    ) -> dict:
        from codebase_rag.crash_correlation import rank_root_causes

        async with self._ingestor_lock:
            resolved_project, checkout_root, workspace_refusal = await _run_in_thread(
                self._resolve_traceback_project,
                traceback_text,
                path_prefix_map,
                project,
                cs.MCPToolName.RANK_ROOT_CAUSES,
            )
            if resolved_project is None or checkout_root is None:
                return {cs.DICT_KEY_ERROR: workspace_refusal}
            if refusal := await _run_in_thread(
                self._unindexed_refusal, resolved_project, project is not None
            ):
                return {cs.DICT_KEY_ERROR: refusal}
            if refusal := await _run_in_thread(
                self._incomplete_refusal,
                resolved_project,
                cs.MCPToolName.RANK_ROOT_CAUSES,
            ):
                return {cs.DICT_KEY_ERROR: refusal}
            excluded_projects = await _run_in_thread(
                self._nested_projects_for, resolved_project
            )
            report = await _run_in_thread(
                rank_root_causes,
                self.ingestor.fetch_all,
                resolved_project,
                checkout_root,
                traceback_text,
                path_prefix_map,
                excluded_projects=excluded_projects,
            )
        return {
            **_ranked_section(report),
            "flow_used": report.flow_used,
            "flow_gaps": list(report.flow_gaps),
            "inferred_checkout_root": report.inferred_root,
        }

    async def list_projects(self) -> ListProjectsResult:
        logger.info(lg.MCP_LISTING_PROJECTS)
        try:
            # Serialise against index/update, which delete and rebuild the
            # graph under this lock; an interleaved read mixes generations.
            async with self._ingestor_lock:
                projects = await _run_in_thread(self.ingestor.list_projects)
            if self.workspace is None:
                return ListProjectsSuccessResult(projects=projects, count=len(projects))
            # A workspace server lists the workspace's projects that are
            # indexed: a workspace repo not yet in the graph is not a project
            # a query can reach, and one outside the workspace is not served.
            allowed = set(self.workspace.project_names())
            indexed = set(projects)
            projects = [p for p in projects if p in allowed]
            missing = [r for r in self.workspace.repos if r.project_name not in indexed]
            if not missing:
                return ListProjectsSuccessResult(projects=projects, count=len(projects))
            # Named rather than dropped (issue #2867): with the repos' parent
            # directory indexed as one project, every workspace project was
            # missing and the answer was an unexplained empty list.
            async with self._ingestor_lock:
                roots = await _run_in_thread(self.ingestor.list_project_roots)
            return ListProjectsSuccessResult(
                projects=projects,
                count=len(projects),
                not_indexed=[r.project_name for r in missing],
                hint=_not_indexed_hint(self.workspace, missing, roots),
            )
        except Exception as e:
            logger.error(lg.MCP_ERROR_LIST_PROJECTS.format(error=e))
            return ListProjectsErrorResult(error=str(e), projects=[], count=0)

    def _get_project_node_ids(self, project_name: str) -> list[int]:
        rows = self.ingestor.fetch_all(
            cs.CYPHER_QUERY_PROJECT_NODE_IDS,
            {cs.KEY_PROJECT_NAME: project_name},
        )
        result: list[int] = []
        for row in rows:
            node_id = row.get(cs.KEY_NODE_ID)
            if isinstance(node_id, int):
                result.append(node_id)
        return result

    def _nested_projects(self, project_name: str) -> list[str]:
        # A project nested under this one (`svc.v2` under `svc`) keeps its
        # vectors, which the prefix-scoped node-id read also names.
        return nested_project_names(project_name, self.ingestor.list_projects())

    def _delete_project_sync(self, project_name: str) -> DeleteProjectResult:
        projects = self.ingestor.list_projects()
        if project_name not in projects:
            return DeleteProjectErrorResult(
                success=False,
                error=te.MCP_PROJECT_NOT_FOUND.format(
                    project_name=project_name, projects=projects
                ),
            )
        # Before the first write, not after: a delete that fails part way
        # has already removed graph data the retained updater still
        # describes, and the project may still be listed, so only the
        # incomplete flag stops the next reingest from resolving against
        # those definitions over what is left. After a completed delete the
        # project is gone and the not-indexed guard takes over.
        self._live_updater = None
        self._invalidate_graph_for(project_name)
        # Invariant (a). Nothing has been touched yet, so refusing costs
        # nothing; proceeding would leave a half-removed graph a fresh
        # registry cannot tell from a completed delete.
        # `writing=False` for the same reason as the index path: the
        # embedding purge is not a graph write (#1705 review).
        if (refusal := self._require_marker(project_name, writing=False)) is not None:
            return DeleteProjectErrorResult(success=False, error=refusal)
        self._cleanup_embeddings_then_begin_writing(project_name)
        self.ingestor.delete_project(project_name)
        # A Gloss is unreachable from the project-delete traversal by design:
        # that is what lets it survive an index's delete-then-rebuild, which
        # deletes and recreates the very symbols it annotates. So the orphan
        # sweep belongs HERE, on the deliberate delete, and not inside
        # `delete_project` itself -- `_index_repository_sync` calls that too,
        # and a sweep there would destroy every gloss on each reindex
        # (issue #1828; caught in review of #1856). Exactly the rule the
        # incomplete-run marker follows two lines below.
        if isinstance(self.ingestor, QueryProtocol):
            prune_orphaned_glosses(self.ingestor, project_name)
        # Invariant (b). The marker sits on its own node so `delete_project`
        # cannot reach it -- which is what lets it survive an index's
        # delete-then-rebuild -- so a deliberate delete must remove it. The
        # data is gone either way; reporting success while the marker remains
        # blocks every later reingest for a project that no longer exists.
        if (stuck := self._require_marker_cleared(project_name)) is not None:
            return DeleteProjectErrorResult(success=False, error=stuck)
        return DeleteProjectSuccessResult(
            success=True,
            project=project_name,
            message=cs.MCP_PROJECT_DELETED.format(project_name=project_name),
        )

    async def delete_project(self, project_name: str) -> DeleteProjectResult:
        logger.info(lg.MCP_DELETING_PROJECT.format(project_name=project_name))
        # A workspace server may delete only what it serves (bot review on
        # PR #1972): the destructive path takes the same allow-list as the
        # reads, before any lock or write.
        _scoped, scope_error = self._workspace_scope(project_name)
        if scope_error is not None:
            return DeleteProjectErrorResult(success=False, error=scope_error)
        try:
            async with self._ingestor_lock:
                return await _run_in_thread(self._delete_project_sync, project_name)
        except Exception as e:
            logger.error(lg.MCP_ERROR_DELETE_PROJECT.format(error=e))
            return DeleteProjectErrorResult(success=False, error=str(e))

    async def wipe_database(self, confirm: bool) -> str:
        if not confirm:
            return cs.MCP_WIPE_CANCELLED
        logger.warning(lg.MCP_WIPING_DATABASE)
        try:
            async with self._ingestor_lock:
                self._live_updater = None
                self._graph_incomplete = True
                # Not a stranded marker: this flag must not be healed by one.
                self._flag_from_failed_clear = None
                # A wipe spans EVERY project and writes no marker, so its
                # damage is attributable to none of them and no single
                # project's clear may settle it (issue #1774). Mark it
                # unbounded before starting so cancelling after graph
                # deletion leaves the guard intact; only the success path
                # below clears it once both stores are wiped.
                self._incomplete_project = None
                self._incomplete_unbounded = True
                await _run_in_thread(self.ingestor.clean_database)
                await _run_in_thread(clear_all_embeddings)
                self._graph_incomplete = False
                self._incomplete_project = None
                # A completed wipe spans every project, so it settles damage
                # to all of them -- the one clear that is entitled to retire a
                # widened flag.
                self._incomplete_projects = set()
                self._incomplete_unbounded = False
            return cs.MCP_WIPE_SUCCESS
        except Exception as e:
            # A wipe spans every project and writes no marker, so its damage
            # cannot be recorded under one project's name: an attribution
            # left over from an earlier failure would tell the guards every
            # OTHER project is healthy (greptile-local, PR #1547).
            self._incomplete_project = None
            # A half-done wipe is the broadest damage there is: it spans every
            # project and writes no marker, so the in-process flag is the only
            # record and NO single project's successful clear may retire it.
            self._incomplete_unbounded = True
            logger.error(lg.MCP_ERROR_WIPE.format(error=e))
            return cs.MCP_WIPE_ERROR.format(error=e)

    def _ignore_sets(self) -> tuple[frozenset[str] | None, frozenset[str] | None]:
        # The CLI resolves `.cgrignore` and the root `.gitignore` through
        # `load_ignore_patterns` before every ingest; MCP omitted it entirely,
        # so an MCP-driven run parsed what the ignore files exclude and built a
        # different graph from the CLI for the same repo (#1616). MCP has no
        # `--exclude` flag and no interactive setup, so that loader is the whole
        # contract here -- the CLI's extra `cli_excludes` union and
        # `prompt_for_unignored_directories` branch have no MCP counterpart.
        # `or None` mirrors the CLI's own `... or None` idiom and the
        # parameters' default. It is call-shape parity, not behaviour: every
        # consumer gates on truthiness (`if exclude_paths and ...` in
        # should_skip_path/should_skip_rel_file/should_keep_dir), so an empty
        # frozenset and None are indistinguishable downstream.
        patterns = load_ignore_patterns(Path(self.project_root))
        return patterns.exclude or None, patterns.unignore or None

    def _status_tracker(self) -> IndexingStatusTracker:
        if self._indexing_status is None:
            self._indexing_status = IndexingStatusTracker()
        return self._indexing_status

    async def indexing_status(self) -> IndexingStatusResult:
        """Non-blocking snapshot of the active or most recent indexing run."""
        return self._status_tracker().snapshot()

    def _sync_repository(self, *, clean_rebuild: bool) -> str:
        project_name = derive_project_name(Path(self.project_root))
        operation = str(
            cs.MCPToolName.INDEX_REPOSITORY
            if clean_rebuild
            else cs.MCPToolName.UPDATE_REPOSITORY
        )
        tracker = self._status_tracker()
        reporter = current_progress_reporter()
        tracker.start(operation=operation, project=project_name)
        if reporter is not None:
            reporter.attach_on_sent(tracker.note_notification_sent)

        def _emit(event: IndexingProgressEvent, *, force: bool = False) -> None:
            normalised = tracker.record(event)
            if reporter is not None:
                reporter.emit(normalised, force=force)

        try:
            if clean_rebuild:
                logger.info(lg.MCP_CLEARING_PROJECT.format(project_name=project_name))
                _emit(
                    IndexingProgressEvent(
                        phase=IndexingPhase.CLEARING,
                        elapsed_seconds=0.0,
                        detail=f"clearing project {project_name}",
                    ),
                    force=True,
                )
            else:
                _emit(
                    IndexingProgressEvent(
                        phase=IndexingPhase.PREPARING,
                        elapsed_seconds=0.0,
                    ),
                    force=True,
                )
            # Invalidate live updater and mark project incomplete before any write.
            self._live_updater = None
            self._invalidate_graph_for(project_name)
            stranded = stranded_runs(self.ingestor, project_name, self._run_id)
            if (
                refusal := self._require_marker(project_name, writing=not clean_rebuild)
            ) is not None:
                raise RuntimeError(refusal)
            if clean_rebuild:
                self._cleanup_embeddings_then_begin_writing(project_name)
                self.ingestor.delete_project(project_name)

            _emit(
                IndexingProgressEvent(
                    phase=IndexingPhase.PREPARING,
                    elapsed_seconds=0.0,
                    detail="ensuring constraints",
                )
            )
            self.ingestor.ensure_constraints()
            self.ingestor.flush_all()

            exclude_paths, unignore_paths = self._ignore_sets()
            updater = GraphUpdater(
                ingestor=self.ingestor,
                repo_path=Path(self.project_root),
                parsers=self.parsers,
                queries=self.queries,
                unignore_paths=unignore_paths,
                exclude_paths=exclude_paths,
                project_name=project_name,
                progress_callback=_emit,
            )
            rows_gate = getattr(updater, "_js_ts_rows", None)
            if isinstance(rows_gate, FilteringIngestor):
                tracker.set_live_counts(
                    lambda gate=rows_gate: (
                        gate.nodes_emitted,
                        gate.relationships_emitted,
                    )
                )
            if clean_rebuild:
                updater.run()
            else:
                if stranded:
                    logger.warning(
                        lg.REBUILD_OVER_STRANDED_RUNS.format(
                            project=project_name, count=len(stranded)
                        )
                    )
                updater.run(force=bool(stranded))
            snap = tracker.snapshot()
            _emit(
                IndexingProgressEvent(
                    phase=IndexingPhase.COMMITTING,
                    elapsed_seconds=snap["elapsed_seconds"],
                    files_processed=snap["files_processed"],
                    files_total=snap["files_total"],
                    items_processed=snap["items_processed"],
                    items_total=snap["items_total"],
                    nodes_created=snap["nodes_created"],
                    relationships_created=snap["relationships_created"],
                    detail="flushing graph",
                )
            )
            self.ingestor.flush_all()
            if (stuck := self._require_marker_cleared(project_name)) is not None:
                raise RuntimeError(stuck)
            retire_stranded_runs(self.ingestor, project_name, stranded)
            self._live_updater = updater
            completed = tracker.finish()
            if reporter is not None:
                reporter.emit(completed, force=True)
            if clean_rebuild:
                return cs.MCP_INDEX_SUCCESS_PROJECT.format(
                    path=self.project_root, project_name=project_name
                )
            return cs.MCP_UPDATE_SUCCESS.format(path=self.project_root)
        except Exception as exc:
            failed = tracker.finish(error=str(exc))
            if reporter is not None:
                reporter.emit(failed, force=True)
            raise
        finally:
            tracker.set_live_counts(None)
            if reporter is not None:
                reporter.attach_on_sent(None)

    def _index_repository_sync(self) -> str:
        return self._sync_repository(clean_rebuild=True)

    @staticmethod
    def _consume_task_exception(task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()

    async def _run_ingest(
        self,
        sync_fn: Callable[[], str],
        start_log: str,
        error_log: str,
        error_message: str,
    ) -> str:
        logger.info(start_log.format(path=self.project_root))
        reporter = current_progress_reporter()
        tracker = self._status_tracker()
        if reporter is not None and self._ingestor_lock.locked():
            reporter.emit(
                IndexingProgressEvent(
                    phase=IndexingPhase.PREPARING,
                    elapsed_seconds=0.0,
                    detail="waiting for active graph operation",
                ),
                force=True,
            )
        try:
            async with self._ingestor_lock:
                heartbeat: asyncio.Task[None] | None = None
                if reporter is not None:
                    interval = reporter.heartbeat_interval_s

                    async def _heartbeat_loop() -> None:
                        while True:
                            await asyncio.sleep(interval)
                            last = reporter.last_sent_at
                            if (
                                last is not None
                                and (time.monotonic() - last) < interval
                            ):
                                continue
                            event = tracker.heartbeat_event()
                            if event is not None:
                                reporter.emit(event, force=True)

                    heartbeat = asyncio.create_task(_heartbeat_loop())
                    heartbeat.add_done_callback(self._consume_task_exception)
                try:
                    return await _run_in_thread(self._under_sync_lock, sync_fn)
                finally:
                    if heartbeat is not None and not heartbeat.done():
                        heartbeat.cancel()
        except Exception as e:
            logger.error(error_log.format(error=e))
            return error_message.format(error=e)

    def _under_sync_lock(self, sync_fn: Callable[[], str]) -> str:
        root = Path(self.project_root)
        with repo_sync_lock(root, derive_project_name(root)):
            return sync_fn()

    async def index_repository(self) -> str:
        return await self._run_ingest(
            self._index_repository_sync,
            lg.MCP_INDEXING_REPO,
            lg.MCP_ERROR_INDEXING,
            cs.MCP_INDEX_ERROR,
        )

    def _update_repository_sync(self) -> str:
        return self._sync_repository(clean_rebuild=False)

    # The incomplete-run invariant, stated once and applied by every mutating
    # path (#1705 review, round 4). Three rounds of review each found the same
    # shape next to the previous fix, because the rule was being re-derived per
    # call site instead of written down:
    #
    #   (a) No destructive step starts unless the durable marker was
    #       persisted. A failed persist aborts BEFORE any cleanup, embedding
    #       purge, constraint migration or delete_project, and reports a
    #       retryable failure. Nothing has changed yet, so aborting is free.
    #   (b) Success is reported only after the marker is durably cleared. A
    #       failed clear after a successful operation is a retryable failure,
    #       never success with the marker retained -- that state blocks every
    #       later reingest and the user cannot see why.
    #   (c) The fresh scoped-reingest path is a destructive step too: its
    #       `ensure_constraints` runs the same migration that drops
    #       constraints and can purge, so it marks first like the others.
    #
    # `_require_marker` and `_require_marker_cleared` are the only two places
    # that decide what a marker failure means; call sites choose the failure
    # VALUE, not the policy.

    def _persist_incomplete(
        self, project_name: str, incomplete: bool, *, writing: bool = True
    ) -> bool:
        """Record (or clear) the incomplete-run marker on its own node.

        `writing` is the marker's phase (see `CYPHER_MARK_PROJECT_INCOMPLETE`):
        False while the run is still doing read-only or graph-external work,
        True from its first graph write. Ignored when clearing.

        `_graph_incomplete` lives on this registry, so it only ever covered
        the process that ran the failed update. A crash or an MCP restart
        left a fresh registry seeing a project that looks whole, hydrating a
        scoped updater from the partial graph and treating its missing
        definitions as authoritative (issue #1679). The marker survives that.

        Returns whether the write reached the store, and never raises itself;
        the CALLER decides what a failure means, because the two directions
        are not symmetric (#1705 review):

        * A failed MARK must abort before any destructive work. The marker is
          the only protection that survives a restart, so proceeding without
          it means a crash leaves a partial graph indistinguishable from a
          complete one. Nothing is lost by stopping: no state has changed.
        * A failed CLEAR must NOT fail a run that already succeeded. It
          leaves the graph marked incomplete, so the local flag follows the
          durable state and the next update retries the clear.

        Logged as well as returned, because a marker that never persists
        degrades this guard back to the old in-process behaviour and only the
        log would show it.
        """
        # Both the mark and the clear carry this registry's run id, so a
        # clear removes only the marker this registry wrote (issue #1709).
        # The READ deliberately does not: it asks whether ANY run is
        # outstanding, which is the same boolean question it always asked.
        params: dict[str, PropertyValue] = {
            cs.KEY_PROJECT_NAME: project_name,
            cs.KEY_RUN_ID: self._run_id,
        }
        if incomplete:
            # Naming this process lets a full rebuild retire the marker once
            # it has exited without clearing it (review of PR #3496).
            query = cq.CYPHER_MARK_RUN_INCOMPLETE
            params |= run_owner()
            params[cs.KEY_WRITING] = writing
        else:
            query = cq.CYPHER_CLEAR_PROJECT_INCOMPLETE
        try:
            self.ingestor.execute_write(query, params)
        except Exception as error:  # noqa: BLE001 -- see docstring
            logger.warning(
                lg.MCP_INCOMPLETE_MARKER_FAILED.format(
                    project=project_name, incomplete=incomplete, error=error
                )
            )
            return False
        if not incomplete:
            # A marker written before run ids existed has no `run_id`, so the
            # run-scoped clear above cannot match it while the read still sees
            # it -- the project would stay blocked forever after an upgrade
            # (#1850 review). A run completing for this project has
            # established the graph is whole, so clearing the legacy marker is
            # the same statement its own clear makes.
            #
            # BEST EFFORT, and deliberately outside the try above: this run's
            # own clear has already succeeded by here, so the run IS complete.
            # Letting a failure in optional compatibility cleanup return False
            # reported a completed operation as incomplete and raised the flag
            # for a graph that is whole (#1850 review, second finding). The
            # legacy marker simply stays for the next run to clear.
            try:
                self.ingestor.execute_write(
                    cq.CYPHER_CLEAR_LEGACY_PROJECT_INCOMPLETE,
                    {cs.KEY_PROJECT_NAME: project_name},
                )
            except Exception as error:  # noqa: BLE001 -- best effort; see above
                logger.warning(
                    lg.MCP_INCOMPLETE_MARKER_FAILED.format(
                        project=project_name, incomplete=False, error=error
                    )
                )
        return True

    def _recover_stranded_markers(self, project_name: str) -> bool:
        """Clear EVERY outstanding marker for the project, not just this run's.

        The ordinary clear is run-scoped so a concurrent run's marker outlives
        it (issue #1709). Recovery is the opposite case by definition: it
        clears a marker some OTHER run stranded, so a run-scoped delete would
        match nothing and leave the project blocked until a full update.

        Safe only because the caller has already established that EVERY
        outstanding marker says `writing=false` -- the graph is as those runs
        found it. Returns whether the write reached the store.
        """
        try:
            self.ingestor.execute_write(
                cq.CYPHER_RECOVER_PROJECT_INCOMPLETE,
                {cs.KEY_PROJECT_NAME: project_name},
            )
        except Exception as error:  # noqa: BLE001 -- same contract as _persist_incomplete
            logger.warning(
                lg.MCP_INCOMPLETE_MARKER_FAILED.format(
                    project=project_name, incomplete=False, error=error
                )
            )
            return False
        return True

    def _require_marker(self, project_name: str, *, writing: bool = True) -> str | None:
        """Invariant (a): mark before destructive work, or refuse to start.

        Returns None when the marker is down, or the message to fail with.
        `writing=False` marks a run that has not yet reached a graph write;
        it must call `_require_writing` before its first one.
        """
        if self._persist_incomplete(project_name, True, writing=writing):
            return None
        return cs.MCP_INCOMPLETE_MARKER_REQUIRED.format(project=project_name)

    def _require_writing(self, project_name: str) -> str | None:
        """Invariant (a), second half: say WRITING before the first graph write.

        A run marked `writing=False` has told a fresh process it may clear the
        marker and carry on. Once this run is about to change the graph that
        is no longer true, and it must be recorded durably BEFORE the change:
        if the record cannot be written the run stops here, with the graph
        untouched and the marker still honest. Returns None or the refusal.
        """
        return self._require_marker(project_name, writing=True)

    def _abandon_before_writing(self, project_name: str) -> None:
        """A run stopped before its first graph write: take its marker off.

        Nothing was written, so the marker is a lie about a run that changed
        nothing, and left in place it refuses every later scoped reingest
        until a full update runs. Best effort, never raising: the caller's
        own error stays primary. A clear that FAILS is logged rather than
        discarded, and leaves a `writing=False` marker that a later process
        clears for itself (`_persisted_incomplete`).

        This run wrote NOTHING, so it must not touch the in-process flag or
        its attribution at all -- neither to set them nor to clear them. It
        deliberately does not go through `_require_marker_cleared`, which
        assigns both unconditionally:

        * setting them relabels damage another failure recorded. A failed
          wipe leaves `_graph_incomplete=True` with NO attribution, because
          no marker records it; a later run that stops before writing then
          stamped its own project onto that flag, and the next reingest
          healed it against a recoverable marker -- discarding the wipe's
          refusal and hydrating over a half-wiped graph (#1705 review).
        * clearing them outright is the same bug from the other side: it
          would discard an earlier run's damage just as readily.

        So the flag is restored to whatever it was on entry.

        The captured values are read HERE rather than saved by each caller:
        a caller-side save is defeated by the next caller that forgets one,
        which leaves a stale value in the slot and restores something
        arbitrary. Capturing at entry cannot be bypassed that way.

        The scenario needs the abandoning run to name the SAME project as the
        later reingest -- that is what makes `recoverable_here` true at the
        guard. A run abandoning a DIFFERENT project reads as a near-miss and
        refuses correctly, so a test written that way passes with or without
        this fix (measured both ways).
        """
        flag_before = self._graph_incomplete
        attributed_before = self._flag_from_failed_clear
        incomplete_project_before = self._incomplete_project
        cleared = self._persist_incomplete(project_name, False)
        # A failed clear strands a marker, so the flag must go up: this
        # process has to know later reingests will refuse. But the
        # ATTRIBUTION -- the licence to heal that flag from the marker -- is
        # only this run's to grant when the flag is this run's to explain.
        #
        # If the flag was ALREADY set on entry it records damage some earlier
        # failure found, and a wipe records damage no marker can describe.
        # Claiming it here is what let a recoverable marker lift a wipe's
        # refusal (#1705 review). So attribute only when this run raised the
        # flag from clean; otherwise leave the earlier owner in place, and
        # the stranded marker stays unhealable until a full update clears it.
        if not cleared:
            self._graph_incomplete = True
            # The attribution narrows the same way the flag setters do: a
            # broader owner already in place (unattributed, or a different
            # project) still describes damage this run did not cause, and
            # replacing it would tell the guards those projects are healthy.
            if not flag_before:
                self._incomplete_project = project_name
                self._flag_from_failed_clear = project_name
            elif incomplete_project_before not in (None, project_name):
                self._incomplete_project = None
                # Widened for the same reason as `_invalidate_graph_for`, so
                # it must be recorded the same way: BOTH names go in, because
                # both are outstanding and the flag settles when the last one
                # is repaired.
                self._note_outstanding(incomplete_project_before, project_name)
        else:
            self._graph_incomplete = flag_before
            self._incomplete_project = incomplete_project_before
            self._flag_from_failed_clear = attributed_before
        if not cleared:
            logger.warning(
                lg.MCP_INCOMPLETE_MARKER_STUCK_AFTER_ABORT.format(project=project_name)
            )

    def _cleanup_embeddings_then_begin_writing(self, project_name: str) -> None:
        """The step between a `writing=False` mark and the first destructive write.

        The embedding purge has a READ half and a DELETE half, and the phase
        advances between them (#1705 review, both directions):

        * Reading the project's node ids touches nothing. A failure there
          leaves graph and vectors as they were, so the marker comes off (or,
          failing that, stays `writing=False`) rather than strand a fresh
          process behind a marker for a run that never changed anything.
        * Deleting the vectors IS destructive: a scoped reingest restores
          vectors only for its own paths, so a crash mid-purge followed by a
          fresh process clearing a `writing=False` marker would leave every
          unselected path without embeddings. The phase therefore says
          WRITING before the first vector goes, and a refusal there stops the
          run with nothing deleted.
        """
        try:
            node_ids = self._get_project_node_ids(project_name)
            nested = self._nested_projects(project_name)
        except Exception:
            self._abandon_before_writing(project_name)
            raise
        if (refusal := self._require_writing(project_name)) is not None:
            raise RuntimeError(refusal)
        delete_project_embeddings(project_name, node_ids, nested)

    def _invalidate_graph_for(self, project_name: str) -> None:
        """Raise the incomplete flag and attribute it to `project_name`.

        The attribution only ever NARROWS to a project when nothing broader
        already holds the flag. An unattributed flag means the damage could
        not be pinned to one project -- a wipe spans them all, and a failure
        before the name was known could have touched anything -- so writing a
        project name over it would tell the reingest and read guards that
        every OTHER project is healthy, which is precisely what the
        unattributed flag denies (Greptile, PR #1547). A flag already owned
        by a DIFFERENT project widens to unattributed for the same reason:
        two projects are damaged and the pair cannot be named in one field.

        `_flag_from_failed_clear` is cleared unconditionally: none of these
        callers stranded a marker, so no marker recovery may heal what they
        set, whichever attribution ends up in place. The rollback site was
        briefly split out to preserve an existing licence; it turned out a
        same-project rollback then authorised the clear of its own damage,
        so it revokes like every other caller and the split is gone
        (Greptile, PR #1547). Two functions that must stay in step is the
        divergence that produced that bug.
        """
        already_flagged = self._graph_incomplete
        owner = self._incomplete_project
        self._graph_incomplete = True
        if not already_flagged:
            self._incomplete_project = project_name
            self._incomplete_projects = set()
        elif owner is not None and owner != project_name:
            self._incomplete_project = None
            # Two named projects are damaged. The None written here is the
            # BROAD state, and the outstanding set records WHICH projects, so
            # a later clear cannot mistake it for the never-attributed one and
            # repairing both can still settle it.
            self._note_outstanding(owner, project_name)
        elif owner is None and self._incomplete_projects:
            # A THIRD project damaged while the flag is already broad. It
            # keeps the unattributed attribution, but it is outstanding like
            # the other two and must be recorded or the flag settles once
            # they are repaired while this one is still partial (Greptile,
            # PR #1547): A, B and C damaged, A and B repaired, and C's reads
            # reopen onto a graph nothing finished.
            #
            # Guarded on the set being non-empty so a project damaged under an
            # UNBOUNDED flag (a failed wipe) does not turn that into a
            # settleable named set -- a wipe spans projects this process has
            # never seen, and no enumeration of repairs can retire it.
            self._note_outstanding(project_name)
        # An existing flag attributed to this same project, or already
        # unattributed with nothing outstanding, keeps the attribution it has.
        self._flag_from_failed_clear = None

    def _note_outstanding(self, *project_names: str | None) -> None:
        """Record projects whose damage is still outstanding.

        Additive: an earlier name must survive, because the flag settles only
        when the LAST outstanding project is repaired.
        """
        self._incomplete_projects = {
            *self._incomplete_projects,
            *(name for name in project_names if name),
        }

    def _require_marker_cleared(self, project_name: str) -> str | None:
        """Invariant (b): a run is complete only once its marker is gone.

        Also syncs the in-process flag to the durable state, so this process
        and the next agree. Returns None on success, or the failure message.
        """
        flag_before = self._graph_incomplete
        owner_before = self._incomplete_project
        cleared = self._persist_incomplete(project_name, False)
        if not cleared:
            self._graph_incomplete = True
            # Attribute the flag to this project's stranded marker, so the
            # recovery in `_hydrate_reingest_updater` heals only the flag it
            # explains -- but only when this run raised the flag from clean.
            # A flag already up records damage an earlier failure found, and
            # claiming it here would let this project's recoverable marker
            # lift a refusal earned elsewhere (`_abandon_before_writing`
            # takes the same care for the same reason).
            if not flag_before:
                self._incomplete_project = project_name
                self._flag_from_failed_clear = project_name
            else:
                self._incomplete_project = owner_before
            return cs.MCP_INCOMPLETE_MARKER_STUCK.format(project=project_name)
        # A successful clear is evidence about THIS project only. A flag
        # attributed to a different one is the sole record that the other
        # project is partial whenever the damaging failure could not write
        # its durable marker, so healing it here would open reads onto a
        # partial graph (Greptile, PR #1547).
        #
        # An UNATTRIBUTED flag is not this project's to settle either, and
        # reading it as "owned by nobody, so mine to clear" was a bug (4-55,
        # #1547 review). `_invalidate_graph_for` widens the attribution to
        # None precisely BECAUSE a second project is damaged, and a wipe is
        # unattributed because it spans every project. None is therefore the
        # BROADEST state, not the narrowest: it says the damage could not be
        # pinned to one project, so evidence about one project cannot retire
        # it. The two functions read the same field oppositely, and the
        # `_abandon_before_writing` docstring records that letting them
        # diverge is what produced the previous bug here.
        #
        # Only the run that owns the flag settles it -- plus the genuinely
        # unattributed single-project case, where the run that earned the flag
        # is the run clearing it and no other project was ever implicated.
        # The outstanding set is what separates that from the broad None: a
        # repair discards this project, and the flag settles only once nothing
        # is left outstanding. A BOOLEAN here could never be lowered -- no
        # sequence of successful repairs retires a flag that counts nothing --
        # which latched every project's reads, including projects never
        # damaged, for the life of the process (greptile-local, PR #1547).
        self._incomplete_projects = {
            name for name in self._incomplete_projects if name != project_name
        }
        if not self._incomplete_unbounded and (
            self._incomplete_project == project_name
            or (self._incomplete_project is None and not self._incomplete_projects)
        ):
            self._graph_incomplete = False
            self._incomplete_project = None
            self._flag_from_failed_clear = None
        elif self._flag_from_failed_clear == project_name:
            # This project's stranded marker is gone, so the reason recorded
            # for the flag no longer holds; the flag itself belongs to the
            # other project and stays.
            self._flag_from_failed_clear = None
        return None

    def _incomplete_refusal(
        self, project_name: str, tool: cs.MCPToolName
    ) -> str | None:
        """The refusal for a graph read while the graph is known partial.

        Returns the message, or None to proceed. The eight tools behind
        `_graph_query` share its guard; these handlers each dispatch
        directly and have three different return shapes between them, so
        the shared part is the DECISION and the message, and each call site
        wraps it in whatever it returns (Greptile, PR #1547).
        """
        in_process = self._graph_incomplete and self._incomplete_project in (
            None,
            project_name,
        )
        if in_process or self._marker_says_incomplete(project_name):
            return cs.MCP_QUERY_AFTER_FAILED_RUN.format(project=project_name, tool=tool)
        return None

    def _marker_says_incomplete(self, project_name: str) -> bool:
        """`_persisted_incomplete`, but an unreachable store is not a verdict.

        That method returns True when it cannot tell, so a reingest refuses
        rather than starting on an unknown graph. A READ wants the opposite
        default: a store that is down should surface as the store being down,
        not as a spurious incomplete-graph refusal that hides it.
        """
        try:
            self.ingestor.fetch_all(
                cq.CYPHER_PROJECT_IS_INCOMPLETE,
                {cs.KEY_PROJECT_NAME: project_name},
            )
        # Any failure to reach the marker means no verdict: let the read
        # itself report why the store could not be reached.
        except Exception:  # noqa: BLE001
            return False
        return self._persisted_incomplete(project_name)

    def _marker_rows(self, project_name: str) -> list[dict] | None:
        """Outstanding marker rows for the project, or None if unreadable.

        Split out so the post-recovery re-check reads the same way the first
        read does; `None` means the store could not answer, which every
        caller must treat as "refuse" rather than "nothing outstanding".
        """
        try:
            return list(
                self.ingestor.fetch_all(
                    cq.CYPHER_PROJECT_IS_INCOMPLETE,
                    {cs.KEY_PROJECT_NAME: project_name},
                )
                or []
            )
        except Exception as error:  # noqa: BLE001 -- same contract as the caller
            logger.warning(
                lg.MCP_INCOMPLETE_MARKER_UNREADABLE.format(
                    project=project_name, error=error
                )
            )
            return None

    def _persisted_incomplete(self, project_name: str) -> bool:
        """Whether a previous process left this project mid-update.

        An absent property means complete, so a project indexed before this
        marker existed reads exactly like one whose run finished and no
        migration is needed. A store that cannot answer returns True: "I
        cannot tell" and "the last run finished" are different answers and
        only refusing is safe to act on; update_repository recovers either
        way (#1705 review). A marker whose run never reached a graph write
        (`writing=false`) is cleared here and does not refuse.
        """
        try:
            rows = self.ingestor.fetch_all(
                cq.CYPHER_PROJECT_IS_INCOMPLETE,
                {cs.KEY_PROJECT_NAME: project_name},
            )
        except Exception as error:  # noqa: BLE001 -- see docstring
            logger.warning(
                lg.MCP_INCOMPLETE_MARKER_UNREADABLE.format(
                    project=project_name, error=error
                )
            )
            # Refuse rather than assume complete. "I cannot tell" and "the
            # last run finished" are different answers, and only one of them
            # is safe to act on: treating an unreadable marker as absent
            # hydrates a scoped reingest from a graph that may be partial,
            # which is the failure this guard exists to prevent. An
            # update_repository recovers either way (#1705 review).
            return True
        for row in rows or []:
            if not row.get("run_incomplete"):
                continue
            # The marker's phase decides. A run that reached its first graph
            # write may have left the graph partial: refuse. One that stopped
            # before it -- an aborted prologue, a failed embedding purge, a
            # crash in either -- left the graph as it found it and simply
            # could not (or did not live to) clear its own marker. That marker
            # is safe to clear here, and clearing it is what stops a no-write
            # abort from blocking every later process until someone runs a
            # full update (#1705 review). An absent phase reads as writing, so
            # a marker from before the phase existed stays fail-closed.
            if row.get("writing", True):
                return True
            if not self._recover_stranded_markers(project_name):
                # Could not clear it. The store refused a write, so the run
                # that would follow could not mark itself either; refuse now
                # and let the next attempt retry.
                return True
            # The recovery is CONDITIONAL (it deletes only markers still
            # read-only), and a write reports no affected-row count, so
            # "the write succeeded" does not mean "the marker is gone". A run
            # that promoted its own marker between this method's read and
            # that delete leaves a row the delete skipped, and returning
            # False here would let a scoped reingest proceed over a graph
            # being written (raised by CodeRabbit on #1850). Re-read and
            # refuse if anything is still outstanding.
            remaining = self._marker_rows(project_name)
            if remaining is None or remaining:
                return True
            logger.warning(
                lg.MCP_INCOMPLETE_MARKER_RECOVERED.format(project=project_name)
            )
        return False

    def _begin_writing_or_refuse(self, project_name: str) -> None:
        """`before_write` for `GraphUpdater.reingest`: advance the phase or stop.

        Raising here is caught by the updater and re-raised as
        `ReingestAborted` with the graph untouched, which `_reingest_sync`
        then classifies as "nothing changed" and clears the marker.
        """
        if (refusal := self._require_writing(project_name)) is not None:
            raise RuntimeError(refusal)

    @staticmethod
    def _reingest_mutated(updater: object, exc: BaseException) -> bool:
        """Whether a failed reingest got as far as writing.

        Classifies by WHAT HAPPENED rather than by exception type: the updater
        sets `reingest_mutated` at the exact point its read-only prologue
        ends, so a future abort raised mid-run is still classified as partial
        (#1705 review). Split out of `_reingest_sync` to keep that function
        under the cognitive-complexity limit.
        """
        flag = getattr(updater, "reingest_mutated", None)
        if isinstance(flag, bool):
            return flag
        # No usable flag (an updater predating it, or a test double). Fall
        # back to the exception type, which carries the same information less
        # precisely: `GraphUpdater.reingest` converts EVERY prologue failure to
        # `ReingestAborted` and rejects bad paths with `ValueError` before
        # touching anything, so any other exception means writing had begun.
        #
        # `isinstance` on the flag rather than `getattr(..., True)`: any
        # attribute of a MagicMock is a truthy child mock, which would classify
        # every failure as mutated (measured).
        return not isinstance(exc, ValueError | ReingestAborted)

    def _drop_outdated_updater(self, exc: Exception) -> None:
        """Forget an updater whose capture selection another sync replaced.

        It refuses every later re-ingest; the next call builds one that takes
        the saved selection.
        """
        if isinstance(exc, CaptureChangedError):
            self._live_updater = None

    def _recover_then_persisted_incomplete(self, project_name: str) -> bool:
        """Recover a stranded marker, then report the durable state.

        Shared by the hydrating and the retained-updater paths. It has to be
        shared rather than restated: reading the latch WITHOUT first letting
        `_persisted_incomplete` clear a recoverable `writing=false` marker
        makes the same project refuse on a warm updater and proceed on a cold
        one, for identical state -- the warm/cold asymmetry this PR already
        fixed once, arriving back in the refusing direction (Greptile,
        PR #1547).

        A widened flag records damage to a SECOND project and this recovery
        is evidence about one, so it may not retire a refusal another project
        earned -- the same rule as the clear in `_require_marker_cleared`.
        """
        recoverable_here = self._flag_from_failed_clear == project_name
        persisted_incomplete = self._persisted_incomplete(project_name)
        if (
            not persisted_incomplete
            and recoverable_here
            and not self._incomplete_unbounded
            and not self._incomplete_projects
        ):
            self._graph_incomplete = False
            self._incomplete_project = None
            self._flag_from_failed_clear = None
        return persisted_incomplete

    def _hydrate_reingest_updater(
        self, project_name: str, purged: list[int | None] | None = None
    ) -> GraphUpdater:
        """Build a scoped updater when none is retained.

        Split out of `_reingest_sync` to keep it under the
        cognitive-complexity limit; the guards and their reasoning are
        unchanged. Raises rather than returning on a refusal, exactly as
        it did inline. `purged` receives how many legacy structure nodes the
        constraint migration removed, or None when the ingestor cannot say.
        """
        # A scoped re-ingest completes a graph; it cannot stand in for
        # the first index. After delete_project or wipe_database the
        # project is gone, and hydrating from nothing would leave every
        # unrelated definition missing.
        # The persisted marker is what makes this survive the process
        # that earned it: with no retained updater this may be a fresh
        # registry after a crash, where `_graph_incomplete` is False
        # because nothing in THIS process failed (issue #1679).
        # The durable check runs FIRST and unconditionally, because
        # `_persisted_incomplete` is also what CLEARS a recoverable
        # `writing=false` marker. Short-circuiting on `_graph_incomplete`
        # skipped that recovery: after a read-only abort whose marker clear
        # failed transiently, `_require_marker_cleared` left the flag True and
        # this process refused every later scoped reingest, even once the
        # store became writable again, until a full update or a restart
        # (#1705 review).
        #
        # Its answer does NOT override the local flag, it joins it. The flag
        # can be the only evidence there is: a failure that could not persist
        # a marker at all leaves the durable state clean while this process
        # knows the graph is partial, and dropping the flag would accept
        # scoped work over it. The flag is cleared only when the recovery
        # above actually cleared the marker, which is exactly the wedged case.
        # Cleared first so the flag reports only THIS call's recovery. As a
        # process-lifetime latch it would go on authorising a clear long after
        # the recovery that set it: an earlier recovered marker, then a later
        # failure that could not persist a marker at all, and the next
        # reingest would drop a `_graph_incomplete` that is the only record
        # the graph is partial.
        persisted_incomplete = self._recover_then_persisted_incomplete(project_name)
        # Scoped exactly as `_incomplete_refusal` scopes a read: a latch
        # attributed to ANOTHER project says nothing about this one, and a
        # scoped reingest is how a project recovers, so refusing here would
        # remove a healthy project's only route back to a complete graph
        # (Greptile, PR #1547). An unattributed latch still blocks every
        # project, because a wipe-shaped failure could have touched anything.
        latched_here = self._graph_incomplete and self._incomplete_project in (
            None,
            project_name,
        )
        if latched_here or persisted_incomplete:
            raise ValueError(
                cs.MCP_REINGEST_AFTER_FAILED_RUN.format(project=project_name)
            )
        if project_name not in self.ingestor.list_projects():
            raise ValueError(cs.MCP_REINGEST_NEEDS_INDEX.format(project=project_name))
        # Marked after the guards above -- they ask whether a PREVIOUS run
        # left the graph partial, so marking first would make every
        # reingest refuse on its own marker -- and before
        # `ensure_constraints`, which runs the same destructive migration
        # the index and update paths mark before. Invariant (c).
        if (refusal := self._require_marker(project_name)) is not None:
            raise RuntimeError(refusal)
        removed = self.ingestor.ensure_constraints()
        if purged is not None:
            purged.append(removed if isinstance(removed, int) else None)
        # The same exclusion set the index and update paths use, or an
        # agent-named path under a CLI-excluded directory would be
        # indexed here and kept by every later update.
        exclude_paths, unignore_paths = self._ignore_sets()
        updater = GraphUpdater(
            ingestor=self.ingestor,
            repo_path=Path(self.project_root),
            parsers=self.parsers,
            queries=self.queries,
            unignore_paths=unignore_paths,
            exclude_paths=exclude_paths,
            project_name=project_name,
        )
        self._live_updater = updater
        return updater

    def _reingest_sync(
        self, paths: list[str], deleted: list[str]
    ) -> ReingestToolResult:
        updater = self._live_updater
        # Invariant (a) for EVERY reingest, before either branch does anything.
        # Both branches reach `updater.reingest` below, which mutates, and the
        # hydrating branch additionally runs `ensure_constraints` -- the same
        # destructive migration the index and update paths mark before. The
        # mark used to live INSIDE `if updater is None:`, so a reingest through
        # a retained updater ran entirely unmarked and an interruption left a
        # partial graph a restarted process could not tell from a complete one
        # (#1705 review, round 6).
        #
        # Marking here rather than in each branch is the same lesson as the
        # helpers: enumerate the paths once, at the point they share.
        # The refusal guard must run BEFORE this call marks anything: it asks
        # whether a PREVIOUS run left the graph partial, and marking first
        # would make every reingest refuse on its own marker.
        project_name = derive_project_name(Path(self.project_root))
        marked_here: str | None = None
        if updater is None:
            updater = self._hydrate_reingest_updater(project_name)
            marked_here = project_name
        else:
            # The RETAINED-updater branch reaches the same mutating call below
            # but skipped every marker step, because the mark lived inside the
            # hydration branch. An interruption here left a partially mutated
            # graph a restarted process could not tell from a complete one
            # (#1705 review, round 6). Same invariant, fifth path.
            #
            # `writing=False` because the updater's prologue is read-only:
            # the phase advances through `before_write` below, at the exact
            # point the updater is about to issue its first delete. Until
            # then the marker tells a fresh process the graph is untouched
            # (#1705 review).
            if (
                refusal := self._require_marker(project_name, writing=False)
            ) is not None:
                raise RuntimeError(refusal)
            marked_here = project_name
        try:
            report = updater.reingest(
                paths,
                deleted=deleted,
                before_write=lambda: self._begin_writing_or_refuse(project_name),
            )
        except Exception as exc:
            # One classification for every failure, by WHAT HAPPENED rather
            # than by exception type (#1705 review, round 7):
            #
            #   nothing written -> the graph is exactly as it was, so the
            #     marker this call created is a lie about a run that changed
            #     nothing. Clear it, or a fresh process refuses scoped
            #     reingests against a complete graph until someone runs a
            #     full update.
            #   something written -> the graph may be partial. The marker
            #     stays, and the retained updater goes, because it describes
            #     a graph that no longer exists.
            #
            # `reingest_mutated` is set inside `GraphUpdater.reingest` at the
            # exact point its read-only prologue ends. Classifying on
            # ReingestAborted instead would misread a future abort raised
            # mid-run as "nothing changed" and clear a marker that is
            # protecting a partial graph.
            self._drop_outdated_updater(exc)
            mutated = self._reingest_mutated(updater, exc)
            if mutated:
                self._live_updater = None
                self._invalidate_graph_for(project_name)
                #
                # Load-bearing across PROCESSES, which is easy to miss: this
                # project's marker is `writing=true` by now, so within one
                # registry `_persisted_incomplete` refuses on its own. But
                # another process completing a full update clears that marker
                # durably, and a stale attribution from an earlier failed
                # clear would then satisfy `recoverable_here`, heal the flag,
                # and let a scoped reingest run over the partial graph this
                # very branch left (#1705 review, final round).
                #
                # `_invalidate_graph_for` above performs the attribution,
                # including the "claim only when raising from clean" rule
                # (#1846 review) that a single owner field expressed as
                # `if not flag_before`. It records WHICH projects are
                # outstanding rather than one owner, so a second damaged
                # project is not dropped (#1867).
                self._flag_from_failed_clear = None
            elif marked_here is not None:
                # Nothing was written, so the marker this call created is a
                # lie about a run that changed nothing and must come off.
                #
                # The caller's real error (a bad path, an abort) stays
                # primary -- replacing it with a marker error would hide why
                # the reingest actually failed. But a FAILED clear cannot be
                # discarded either: it leaves the project marked incomplete,
                # so every later scoped reingest is refused until a full
                # update runs, for a run that touched nothing (#1705 review).
                #
                # `_abandon_before_writing` syncs `_graph_incomplete` to the
                # durable state, so this process stops believing the graph is
                # clean, and the warning it logs is what tells an operator
                # why later reingests refuse. The marker it could not clear
                # still says `writing=False`, so a later process clears it
                # for itself rather than refusing forever (#1705 review).
                self._abandon_before_writing(marked_here)
            raise
        if marked_here is not None:
            # Invariant (b), same as every other path: the hydration above
            # marked before its destructive migration, so a completed reingest
            # must lift that or this path refuses every later call -- and if
            # the clear FAILS, this is a retryable failure, not a success with
            # the marker retained.
            #
            # This site was hand-written in round 3 rather than routed through
            # the helper, and that is exactly why it kept the old
            # report-success-anyway behaviour when every other path had been
            # fixed. Going through `_require_marker_cleared` is the point of
            # having the helper (#1705 review, round 5).
            if (stuck := self._require_marker_cleared(marked_here)) is not None:
                raise RuntimeError(stuck)
        return ReingestToolResult(
            reparsed=list(report.reparsed),
            affected=list(report.affected),
            removed=list(report.removed),
            skipped=list(report.skipped),
            elapsed_ms=round(report.elapsed_ms, 1),
        )

    async def reingest(
        self, paths: list[str], deleted: list[str] | None = None
    ) -> ReingestToolResult:
        logger.info(lg.MCP_REINGESTING.format(count=len(paths)))
        try:
            async with self._ingestor_lock:
                return await _run_in_thread(
                    self._reingest_sync, list(paths), list(deleted or ())
                )
        except Exception as e:
            logger.error(lg.MCP_ERROR_REINGEST.format(error=e))
            return ReingestToolResult(
                error=cs.MCP_REINGEST_ERROR.format(error=e),
                reparsed=[],
                affected=[],
                removed=[],
                skipped=[],
                elapsed_ms=0.0,
            )

    async def update_repository(self) -> str:
        return await self._run_ingest(
            self._update_repository_sync,
            lg.MCP_UPDATING_REPO,
            lg.MCP_ERROR_UPDATING,
            cs.MCP_UPDATE_ERROR,
        )

    async def semantic_search(
        self, natural_language_query: str, top_k: int = 5, project: str | None = None
    ) -> str:
        assert self._semantic_search_available
        logger.info(lg.MCP_SEMANTIC_SEARCH.format(query=natural_language_query))
        # The underlying tool already accepted `project` and passes it to
        # `search_embeddings`, which filters in the vector store. Only this
        # handler failed to forward it, so scoping here is plumbing rather
        # than a second filter (issue #1494).
        project, scope_error = self._workspace_scope(project)
        if scope_error is not None:
            return scope_error
        if project is not None:
            known = await _run_in_thread(self.ingestor.list_projects)
            if project not in known:
                return self._unknown_project_error(project, known)
        # The vector store is searched first, but the hits are hydrated from
        # the GRAPH, so a partial graph loses matches the embeddings still
        # know about.
        search_project = project or derive_project_name(Path(self.project_root))
        # Serialise against index/update, which delete and rebuild the graph
        # under this lock; an interleaved read mixes generations. The guard
        # is inside the lock for the same reason: an update landing between
        # the check and the read would leave an approved read running against
        # the partial graph (Greptile, PR #1547).
        async with self._ingestor_lock:
            if refusal := await _run_in_thread(
                self._incomplete_refusal, search_project, cs.MCPToolName.SEMANTIC_SEARCH
            ):
                return refusal
            result = await semantic_search_functions(
                self.ingestor,
                query=natural_language_query,
                top_k=top_k,
                project=project,
            )
        return str(result)

    async def find_duplicate_code(
        self,
        project: str | None = None,
        threshold: float = cs.DUPLICATES_DEFAULT_THRESHOLD,
        min_size: int = cs.DUPLICATES_DEFAULT_MIN_NODES,
        limit: int = cs.DUPLICATES_DEFAULT_GROUP_LIMIT,
        include_generated: bool = False,
    ) -> str:
        """Report structurally duplicated functions (issue #1342).

        Duplicate detection spans several graph reads -- fingerprints, then
        skipped-symbol coverage -- so it takes the lock for the same reason
        `flow_verdict` does: index/update delete and rebuild while holding it,
        and an interleaved read would report groups from one generation with
        coverage from another.
        """
        project, scope_error = self._workspace_scope(project)
        if scope_error is not None:
            return scope_error
        dup_project = project or derive_project_name(Path(self.project_root))
        async with self._ingestor_lock:
            if refusal := await _run_in_thread(
                self._incomplete_refusal,
                dup_project,
                cs.MCPToolName.FIND_DUPLICATE_CODE,
            ):
                return refusal
            # The same default the other graph tools take (issue #2757). Left
            # as None, the tool refused on any multi-project graph with every
            # project's name.
            result = await run_find_duplicate_code(
                self.ingestor,
                project=dup_project,
                threshold=threshold,
                min_size=min_size,
                limit=limit,
                include_generated=include_generated,
            )
        if isinstance(result, te.ToolFailure):
            return result
        return str(result)

    def _function_source_guard_project(self, qualified_name: str | None) -> str:
        """Resolve which project's completeness marker guards `get_function_source`."""
        if qualified_name is not None:
            candidates = list(self.ingestor.list_projects())
            if self.workspace is not None:
                candidates.extend(self.workspace.project_names())
            if self._incomplete_project is not None:
                candidates.append(self._incomplete_project)
            if owner := self._name_owner(qualified_name, candidates):
                return owner
            prefix = qualified_name.split(cs.SEPARATOR_DOT, 1)[0]
            if prefix and self._marker_says_incomplete(prefix):
                return prefix
        if self.workspace is not None and (
            default := self._workspace_default_project()
        ):
            return default
        return derive_project_name(Path(self.project_root))

    def _resolve_function_source_node_id(
        self, qualified_name: str
    ) -> tuple[int | None, str | None]:
        """Resolve a definition `qualified_name` to its graph `node_id` (#2758)."""
        rows = self.ingestor.fetch_all(
            cq.CYPHER_GET_DEFINITION_NODE_ID,
            {cs.KEY_QN: qualified_name},
        )
        node_id = rows[0].get(cs.KEY_NODE_ID) if rows else None
        if type(node_id) is not int:
            return None, te.failure(
                cs.MCP_FUNCTION_SOURCE_QN_NOT_FOUND.format(
                    qualified_name=qualified_name
                )
            )
        return node_id, None

    def _prepare_function_source_call(
        self, node_id: int | None, qualified_name: str | None
    ) -> tuple[int | None, str | None]:
        """Validate workspace/completeness and resolve `qualified_name` under lock."""
        if qualified_name is not None and (
            (refusal := self._workspace_source_refusal(qualified_name)) is not None
        ):
            return None, te.ToolFailure(refusal)
        guard_project = self._function_source_guard_project(qualified_name)
        if refusal := self._incomplete_refusal(
            guard_project, cs.MCPToolName.GET_FUNCTION_SOURCE
        ):
            return None, refusal
        if node_id is not None:
            if self.workspace is not None:
                rows = self.ingestor.fetch_all(
                    cq.CYPHER_GET_FUNCTION_SOURCE_LOCATION,
                    {cs.KEY_NODE_ID: node_id},
                )
                name = rows[0].get(cs.KEY_QUALIFIED_NAME) if rows else None
                if isinstance(name, str) and (
                    (refusal := self._workspace_source_refusal(name)) is not None
                ):
                    return None, te.ToolFailure(refusal)
            return node_id, None
        assert qualified_name is not None
        return self._resolve_function_source_node_id(qualified_name)

    async def get_function_source(
        self,
        node_id: int | None = None,
        qualified_name: str | None = None,
    ) -> str:
        """Fetch a definition's source by graph node id or qualified name (#1342, #2758).

        A node id is only meaningful within one generation of the graph, so
        the lookup must not straddle a rebuild that could reassign it.
        """
        if node_id is None and not qualified_name:
            return te.failure(cs.MCP_FUNCTION_SOURCE_TARGET_REQUIRED)
        if node_id is not None and qualified_name is not None:
            return te.failure(cs.MCP_FUNCTION_SOURCE_TARGET_EXCLUSIVE)
        # A node id or name from a partial graph may name a node that the
        # completed index would not have produced at all.
        async with self._ingestor_lock:
            resolved_id, err = await _run_in_thread(
                self._prepare_function_source_call, node_id, qualified_name
            )
            if err is not None:
                return err
            assert resolved_id is not None
            result = await get_function_source_by_id(
                self.ingestor,
                resolved_id,
                roots_cache=self._function_source_roots_cache,
            )
        if isinstance(result, te.ToolFailure):
            return result
        return str(result)

    async def structural_search(self, pattern: str, language: str | None = None) -> str:
        result = await run_structural_search(
            self.ast_grep_service, pattern=pattern, language=language
        )
        if isinstance(result, te.ToolFailure):
            return result
        return str(result)

    async def structural_replace(
        self,
        pattern: str,
        rewrite: str,
        language: str | None = None,
        dry_run: bool = True,
    ) -> str:
        # The write and the re-ingest that follows it share the lock, so a
        # rebuild cannot land between the two (issue #1525).
        async with self._ingestor_lock, self._refuse_unrefreshed_on_cancel():
            self._structural_written = []
            try:
                result = await _await_to_completion(
                    run_structural_replace(
                        self.ast_grep_service,
                        pattern=pattern,
                        rewrite=rewrite,
                        language=language,
                        dry_run=dry_run,
                        on_changes=self._note_structural_changes,
                    )
                )
            except asyncio.CancelledError:
                if not dry_run and self._structural_written:
                    written = list(self._structural_written)
                    with anyio.CancelScope(shield=True):
                        await _run_in_thread(self._delta_after_write, written)
                raise
            written = list(self._structural_written)
            if isinstance(result, te.ToolFailure):
                return result
            if dry_run or not written:
                return str(result)
            return str(result) + await _run_in_thread(self._delta_after_write, written)

    def _note_structural_changes(self, changes: list[StructuralReplaceChange]) -> None:
        self._structural_written = [c["file"] for c in changes if c["applied"]]

    def _base_sources(self, paths: list[str]) -> dict[str, bytes | None]:
        """Each path's content before a write: what a new parse error is
        measured against (None for a file the write creates).

        This runs before the write tool checks the path, so it reads only a
        regular file inside the root, as `read_file` does: a `..` path or a
        link out of the root is never opened, whether to a secret or to
        `/dev/zero`, whose read would never end. The write refuses those.
        """
        root = Path(self.project_root)
        real_root = root.resolve()
        bases: dict[str, bytes | None] = {}
        for rel in sd.normalise_paths(paths, root):
            try:
                target = (real_root / rel).resolve()
                target.relative_to(real_root)
            except (ValueError, RuntimeError, OSError):
                continue
            try:
                bases[rel] = target.read_bytes() if target.is_file() else None
            except OSError:
                bases[rel] = None
        return bases

    def _refuse_unrefreshed_on_cancel(self) -> AbstractAsyncContextManager[None]:
        """Entered with the lock by a tool that edits files and refreshes them.

        A refresh that aborts before its first write leaves the old graph up
        and says so in the tool's result. A cancelled caller never receives
        that result while its edit stays on disk, so the graph's reads refuse
        instead of answering from the old definitions (#4268 review).
        """
        unrefreshed: set[str] = set()
        self._unrefreshed_projects = unrefreshed

        def refuse() -> None:
            for project in sorted(unrefreshed):
                # A retained updater refreshes only what it is given, so the
                # next edit would clear the mark with this one still missing.
                # Without it, scoped refreshes refuse until a whole update.
                self._live_updater = None
                self._invalidate_graph_for(project)
                # The aborted refresh took its durable marker off, so a server
                # started after this one would answer from the old definitions.
                self._persist_incomplete(project, True)

        return _on_cancel(refuse)

    def _delta_after_write(self, paths: list[str]) -> str:
        """The structural delta of a write, as text to append to its result."""
        _lead, text = self._write_delta(paths)
        return text

    def _check_retained_delta_ready(
        self, target_project: str, explicit_project: bool
    ) -> None:
        if explicit_project:
            persisted_incomplete = self._recover_then_persisted_incomplete(
                target_project
            )
            latched_here = self._graph_incomplete and (
                self._incomplete_project in (None, target_project)
            )
            if latched_here or persisted_incomplete:
                raise ValueError(
                    cs.MCP_REINGEST_AFTER_FAILED_RUN.format(project=target_project)
                )
        if (refusal := self._require_marker(target_project, writing=False)) is not None:
            raise RuntimeError(refusal)

    def _resolve_delta_target(
        self, root: Path, project_name: str | None
    ) -> tuple[str, GraphUpdater | None]:
        """Resolve `(target_project, retained_updater)` so updater and marker agree."""
        if project_name is not None:
            return project_name, self._retained_updater_for(project_name)
        retained = self._live_updater
        if retained is None:
            return derive_project_name(root), None
        retained_root = getattr(retained, "repo_path", None)
        if isinstance(retained_root, Path | str):
            try:
                if Path(retained_root).resolve() != root.resolve():
                    return derive_project_name(root), None
            except OSError:
                return derive_project_name(root), None
        retained_name = getattr(retained, "project_name", None)
        if isinstance(retained_name, str) and retained_name:
            return retained_name, retained
        return derive_project_name(root), retained

    def _observe_delta_sync(
        self,
        paths: list[str],
        bases: dict[str, bytes | None] | None = None,
        project_name: str | None = None,
    ) -> tuple[sd.StructuralDelta | None, str | None]:
        """Run a guarded scoped re-ingest and return `(delta, error_message)`."""
        root = Path(self.project_root)
        relative = sd.normalise_paths(paths, root)
        explicit = project_name is not None
        target_project, retained = self._resolve_delta_target(root, project_name)
        marked_here: str | None = None
        try:
            if retained is None and target_project not in self.ingestor.list_projects():
                return None, None
            if retained is not None:
                self._check_retained_delta_ready(target_project, explicit)
                updater = retained
                marked_here = target_project
            else:
                marked_here = target_project
                updater = self._hydrate_reingest_updater(marked_here)
            deleted = [p for p in relative if not (root / p).exists()]
            changed = [p for p in relative if p not in deleted]
            delta = sd.observe(
                self.ingestor.fetch_all,
                updater.project_name,
                relative,
                lambda: updater.reingest(
                    changed,
                    deleted=deleted,
                    before_write=lambda: self._begin_writing_or_refuse(target_project),
                ),
                repo_root=root,
                base_source=bases.get if bases is not None else None,
                include_generated=True,
            )
        except (ValueError, ReingestAborted) as e:
            logger.warning(lg.MCP_DELTA_FAILED.format(error=e))
            self._drop_outdated_updater(e)
            if marked_here is not None:
                self._abandon_before_writing(marked_here)
                self._unrefreshed_projects.add(marked_here)
            return None, cs.MCP_DELTA_ERROR.format(error=e)
        except Exception as e:
            logger.warning(lg.MCP_DELTA_FAILED.format(error=e))
            self._live_updater = None
            self._invalidate_graph_for(target_project)
            self._flag_from_failed_clear = None
            return None, cs.MCP_DELTA_ERROR.format(error=e)
        if marked_here is not None:
            if (stuck := self._require_marker_cleared(marked_here)) is not None:
                logger.warning(lg.MCP_DELTA_FAILED.format(error=stuck))
                return None, cs.MCP_DELTA_ERROR.format(error=stuck)
        return delta, None

    def _write_delta(
        self, paths: list[str], bases: dict[str, bytes | None] | None = None
    ) -> tuple[str, str]:
        """The structural delta of a write: a lead for its result, and the
        text to append to it."""
        delta, error = self._observe_delta_sync(paths, bases)
        if error is not None:
            return "", "\n\n" + error
        if delta is None:
            return "", ""
        return _parse_error_lead(delta, bases), (
            "\n\n"
            + cs.MCP_DELTA_HEADER
            + "\n"
            + json.dumps(delta, indent=cs.MCP_JSON_INDENT)
        )

    # --- deterministic graph queries (issue #1523) -------------------------------

    @staticmethod
    def _named_service(
        tool: cs.MCPToolName, project: str | None, run: object
    ) -> str | None:
        """The service whose project a read asks for, if it names one."""
        service = (
            run.service if isinstance(run, _DeploymentRead) else _SERVICE_SCOPE.get()
        )
        if service is None or tool not in cs.MCP_SERVICE_SCOPED_TOOLS:
            return None
        if project is not None:
            raise DeploymentError("Choose one scope, service or project.")
        return service

    async def _graph_query[T](
        self,
        tool: cs.MCPToolName,
        project: str | None,
        run: Callable[[str], T],
        target: str | None = None,
        *,
        min_resolution: str | None = None,
    ) -> T | dict[str, JsonValue]:
        # Every path that reads the graph, the project check included, runs
        # under the ingestor lock so an index/update rebuild cannot tear the
        # read (issue #1471). A typo in `project` would otherwise read as a
        # genuine empty result; the default is the project this server's
        # root derives to. `target` is the qualified name the query walks
        # from: an empty answer for a name the graph never saw is refused,
        # not returned as "nothing calls it" (issue #2461).
        try:
            async with self._ingestor_lock:
                if (
                    min_resolution is not None
                    and min_resolution not in cs.ResolutionFloor
                ):
                    return {
                        cs.DICT_KEY_ERROR: cs.MCP_RESOLUTION_INVALID.format(
                            choices=cs.SEPARATOR_COMMA_SPACE.join(cs.ResolutionFloor)
                        )
                    }
                try:
                    service = self._named_service(tool, project, run)
                    if service is not None:
                        project = await _run_in_thread(
                            self._service_project, service, tool
                        )
                except DeploymentError as exc:
                    return {cs.DICT_KEY_ERROR: str(exc)}
                # The workspace allow-list is checked FIRST and narrows only:
                # a name outside it is refused with the workspace's names,
                # and a name inside it is still held to the graph's own
                # check below, so an unindexed workspace repo reads as
                # unknown rather than as a second, weaker path (issue #1494).
                project, scope_error = self._workspace_scope(project)
                if scope_error is not None:
                    return {cs.DICT_KEY_ERROR: scope_error}
                known = await _run_in_thread(self.ingestor.list_projects)
                if project is not None and project not in known:
                    return {
                        cs.DICT_KEY_ERROR: self._unknown_project_error(project, known)
                    }
                project_name = project or derive_project_name(Path(self.project_root))
                # The derived default is held to the same check: a server
                # rooted in a directory that was never indexed answered every
                # read with nothing (issue #2461).
                if project_name not in known:
                    return {
                        cs.DICT_KEY_ERROR: await _run_in_thread(
                            self._root_not_indexed_error, project_name, known
                        )
                    }
                # A read is as wrong as a reingest when the graph is known
                # partial: a failed run (or a rollback whose re-ingest
                # failed) leaves definitions and edges missing, and every
                # tool here would report that absence as fact. `_reingest`
                # already refuses on this flag; the read paths dispatched
                # regardless, so a caller could not tell a restored graph
                # from a complete one.
                # The durable marker is consulted only when this process has
                # no opinion. `_persisted_incomplete` answers True when the
                # store cannot be reached -- right for a reingest, which must
                # not start on an unknown state, but wrong here: it would
                # report every store outage as "graph incomplete" and bury
                # the real error the caller needs to see. A read that cannot
                # reach the store fails below as itself.
                # The same project-scoped decision the direct readers use:
                # reading the bare flag here refused project B because
                # project A's recovery failed (Greptile, PR #1547).
                #
                # Evaluated INSIDE the lock, with the read, because they must
                # serialise: an update that lands between an approval and the
                # read sets the graph incomplete and the approved read then
                # runs against the partial graph.
                if tool in _READS_THE_GRAPH and (
                    refusal := await _run_in_thread(
                        self._incomplete_refusal, project_name, tool
                    )
                ):
                    return {cs.DICT_KEY_ERROR: refusal}
                token = _RESOLUTION_FLOOR.set(min_resolution)
                try:
                    result = await _run_in_thread(run, project_name)
                finally:
                    _RESOLUTION_FLOOR.reset(token)
                if target is not None and _found_nothing(result):
                    return await _run_in_thread(
                        lambda: self._checked_target_result(
                            project_name, target, result
                        )
                    )
                return result
        except Exception as e:
            logger.error(lg.MCP_GRAPH_QUERY_ERROR.format(tool=tool, error=e))
            return {
                cs.DICT_KEY_ERROR: cs.MCP_GRAPH_QUERY_ERROR.format(tool=tool, error=e)
            }

    def _nameable(self, projects: Collection[str]) -> list[str]:
        """The `projects` a refusal may name: under a workspace, only the
        ones it serves; without one, all of them.

        The graph is shared, and a workspace project that is not indexed
        passes the allow-list and is refused as unknown, so its "did you
        mean" and its fallback list were drawn from every indexed project and
        named ones outside the workspace (CodeRabbit, PR #2562; CWE-200).
        """
        if self.workspace is None:
            return list(projects)
        served = set(self.workspace.project_names())
        return [name for name in projects if name in served]

    def _unknown_project_error(self, project: str, known: list[str]) -> str:
        # The close matches when there are any; a shared graph lists dozens
        # of `<dir>__<hash>` names, and the one meant is the one to name.
        known = self._nameable(known)
        close = graph_query.close_project_names(project, known)
        if close:
            return cs.MCP_UNKNOWN_PROJECT_NAMED.format(
                project=project
            ) + graph_query.did_you_mean(close)
        listed = cs.SEPARATOR_COMMA_SPACE.join(known)
        if self.workspace is None:
            return cs.MCP_UNKNOWN_PROJECT.format(project=project, known=listed)
        # Labelled as the workspace's, so a short list does not read as the
        # whole graph, and an empty one is said rather than left blank.
        if not known:
            return cs.MCP_UNKNOWN_WORKSPACE_PROJECT_NONE_INDEXED.format(
                project=project, workspace=self.workspace.name
            )
        return cs.MCP_UNKNOWN_WORKSPACE_PROJECT.format(
            project=project, workspace=self.workspace.name, known=listed
        )

    def _root_not_indexed_error(
        self,
        project_name: str,
        known: list[str],
        message: str = cs.MCP_ROOT_NOT_INDEXED,
    ) -> str:
        root = Path(self.project_root)
        # A repository indexed under a name of its own is the likeliest
        # meaning, then names spelled close to the derived one; both only
        # among the projects this server may name.
        rooted = self._nameable(
            graph_query.projects_rooted_at(self.ingestor.list_project_roots(), root)
        )
        close = graph_query.close_project_names(project_name, self._nameable(known))
        return message.format(path=root.resolve()) + graph_query.did_you_mean(
            list(dict.fromkeys([*rooted, *close]))
        )

    def _flow_endpoint_refusal(
        self, project_name: str, source: str, sink: str
    ) -> str | None:
        """Why `flow_verdict` cannot answer for these names (issue #2939).

        A name that is no node has no flow edges, so the walk found no path
        and, on a fully covered project, answered NO_FLOW: the verified
        absence a taint question reads as safe, for a typo. The source must
        also be this project's own, or a resource no project owns: only this
        project's flow edges are walked from it. A sink may sit across a
        service boundary, in another project.
        """
        problems = [
            cs.MCP_FLOW_ENDPOINT.format(side=side, problem=problem)
            for side, qualified_name in (
                (cs.MCP_FLOW_SOURCE, source),
                (cs.MCP_FLOW_SINK, sink),
            )
            if (problem := self._unknown_target_error(project_name, qualified_name))
        ]
        if not problems and (owner := self._other_owner(project_name, source)):
            problems.append(
                cs.MCP_FLOW_SOURCE_ELSEWHERE.format(
                    qualified_name=source, owner=owner, project=project_name
                )
            )
        return " ".join(problems) or None

    def _other_owner(self, project_name: str, qualified_name: str) -> str | None:
        # The longest registered project the name sits under, when it is not
        # this one: project names may contain dots, so a name under this
        # project's prefix can still belong to `<project>.v2`.
        owner = self._name_owner(
            qualified_name, [*self.ingestor.list_projects(), project_name]
        )
        return owner if owner != project_name else None

    def _unknown_target_error(
        self,
        project_name: str,
        target: str,
        *,
        owner_check: graph_query.OwnerCheck | None = None,
    ) -> str | None:
        fetch_all = self.ingestor.fetch_all
        if graph_query.node_exists(fetch_all, target):
            return None
        close = graph_query.similar_targets(
            fetch_all, project_name, target, owner_check=owner_check
        )
        return cs.MCP_UNKNOWN_TARGET.format(qualified_name=target) + (
            graph_query.did_you_mean(close) if close else cs.MCP_UNKNOWN_TARGET_HINT
        )

    def _checked_target_result[T](
        self,
        project_name: str,
        target: str,
        result: T,
        *,
        owner_check: graph_query.OwnerCheck | None = None,
    ) -> T | dict[str, JsonValue]:
        if _found_nothing(result) and (
            unknown := self._unknown_target_error(
                project_name, target, owner_check=owner_check
            )
        ):
            # Keep the `found: false` fields for clients that inspect them.
            if isinstance(result, dict):
                return {**result, cs.DICT_KEY_ERROR: unknown}
            return {cs.DICT_KEY_ERROR: unknown}
        return result

    def _read_named_target(
        self,
        project_name: str,
        target: str,
        run: Callable[[str, graph_query.OwnerCheck | None], object],
    ) -> object:
        # Called inside _graph_query's scope, completeness check and lock.
        # A project-prefixed name might also be a source suffix, e.g.
        # app.handler in a project named app. Try the exact read first;
        # the common nonempty canonical read needs no extra graph query.
        if graph_query.parse_location(target) is not None:
            return self._checked_target_result(project_name, target, run(target, None))
        result = (
            run(target, None)
            if target.startswith(project_name + cs.SEPARATOR_DOT)
            else None
        )
        if result is not None and not _found_nothing(result):
            return result
        # Preserve existing literal nodes, including external targets and
        # known definitions with no callers, before attempting suffix lookup.
        if graph_query.node_exists(self.ingestor.fetch_all, target):
            return run(target, None) if result is None else result
        # One verified owner view covers resolution, walk and missing-name
        # suggestions. A second failed project-list read must not widen scope.
        owner_check = graph_query.verified_owner_check(
            self.ingestor.fetch_all, project_name
        )
        matches = graph_query.resolve_one(
            self.ingestor.fetch_all,
            project_name,
            target,
            strict_ownership=True,
            owner_check=owner_check,
        )
        if not isinstance(matches, list):
            return matches
        if len(matches) > 1:
            return {
                cs.DICT_KEY_ERROR: cs.MCP_AMBIGUOUS_TARGET.format(
                    target=target,
                    count=len(matches),
                    candidates=cs.SEPARATOR_COMMA_SPACE.join(
                        matches[: cs.GRAPH_AMBIGUOUS_LIST_LIMIT]
                    ),
                )
            }
        if matches:
            return self._checked_target_result(
                project_name,
                matches[0],
                run(matches[0], owner_check),
                owner_check=owner_check,
            )
        return self._checked_target_result(
            project_name,
            target,
            run(target, owner_check) if result is None else result,
            owner_check=owner_check,
        )

    @staticmethod
    def _depth(depth: int | None) -> int:
        return max(1, min(int(depth or 1), cs.GRAPH_QUERY_MAX_DEPTH))

    @staticmethod
    def _bounded[Row](rows: list[Row], limit: int | None) -> list[Row] | GraphRowsPage:
        """`rows` as they are, or the first `limit` of them and what was cut.

        The graph tools sort nearest first, so a capped answer keeps the
        closest rows; an agent told the total can ask again for more instead
        of receiving an answer its host rejects or truncates (issue #2815).
        """
        cap = cs.MCP_GRAPH_ROW_LIMIT if limit is None else max(1, int(limit))
        if len(rows) <= cap:
            return rows
        return GraphRowsPage(
            rows=rows[:cap],
            total=len(rows),
            truncated=True,
            hint=cs.MCP_GRAPH_TRUNCATED_HINT.format(shown=cap, total=len(rows)),
        )

    async def resolve(self, target: str, project: str | None = None) -> object:
        return await self._graph_query(
            cs.MCPToolName.RESOLVE,
            project,
            lambda name: self._resolve_rows(name, target),
        )

    def _resolve_rows(self, project_name: str, target: str) -> object:
        # A line no file can have is refused as such (issue #3244); the
        # graph would only be asked about it to overflow a Bolt integer.
        location = graph_query.parse_location(target)
        if location is not None and location[1] > cs.GRAPH_MAX_SOURCE_LINE:
            path, line = location
            return {
                cs.DICT_KEY_ERROR: cs.MCP_RESOLVE_LINE_OUT_OF_RANGE.format(
                    path=path, line=line
                )
            }
        return graph_query.resolve_or_refuse(
            self.ingestor.fetch_all, project_name, target
        )

    def _project_default_description(self) -> str:
        """The `project` description for a tool that reads one project: it
        names the project an omitted argument means (issue #2757)."""
        if self.workspace is None:
            default = td.MCP_PROJECT_DEFAULT_SERVER.format(
                project=derive_project_name(Path(self.project_root))
            )
        else:
            default = td.MCP_PROJECT_DEFAULT_WORKSPACE
        return td.MCP_PARAM_PROJECT_DEFAULT.format(default=default)

    def _workspace_scope(self, project: str | None) -> tuple[str | None, str | None]:
        """(the project a request means, why it is refused) under a workspace.

        The one decision every project-taking tool applies (issue #1494,
        local review): a name outside the workspace is refused with the
        workspace's names; a bare request takes the workspace default or is
        refused naming the choices. Without a workspace nothing changes. The
        graph's own unknown-project check still follows in every caller, so
        an unindexed workspace repo reads as unknown, never as served.
        """
        if self.workspace is None:
            return project, None
        names = self.workspace.project_names()
        if project is not None:
            if project in names:
                return project, None
            return None, cs.MCP_PROJECT_OUTSIDE_WORKSPACE.format(
                project=project,
                workspace=self.workspace.name,
                known=cs.SEPARATOR_COMMA_SPACE.join(names),
            )
        default = self._workspace_default_project()
        if default is None:
            return None, cs.MCP_WORKSPACE_DEFAULT_AMBIGUOUS.format(
                workspace=self.workspace.name,
                count=len(names),
                known=cs.SEPARATOR_COMMA_SPACE.join(names),
            )
        return default, None

    def _workspace_repo_root(self, project_name: str) -> Path:
        if self.workspace is not None:
            for repo in self.workspace.repos:
                if repo.project_name == project_name:
                    return repo.repo_path()
        return Path(self.project_root)

    def _match_absolute_workspace_repo(
        self, candidate_path: Path
    ) -> list[tuple[str, Path]]:
        assert self.workspace is not None
        try:
            resolved = candidate_path.resolve()
        except OSError:
            return []
        matches = [
            (len(root.parts), repo.project_name, root)
            for repo in self.workspace.repos
            if resolved.is_relative_to(root := repo.repo_path().resolve())
        ]
        if not matches:
            return []
        _depth, proj, root = max(matches, key=lambda item: item[0])
        return [(proj, root)]

    def _match_workspace_repos_for_path(
        self, raw_path: str, path_prefix_map: dict[str, str] | None
    ) -> list[tuple[str, Path]]:
        assert self.workspace is not None
        raw_candidate = Path(raw_path)
        if raw_candidate.is_absolute():
            # Preserve paths already inside a workspace repo before applying
            # remote prefix rewrites, matching PathRebase semantics.
            if local := self._match_absolute_workspace_repo(raw_candidate):
                return local
        candidate_path = Path(_apply_prefix_map(raw_path, path_prefix_map))
        if candidate_path.is_absolute():
            return self._match_absolute_workspace_repo(candidate_path)
        relative_matches: list[tuple[str, Path]] = []
        for repo in self.workspace.repos:
            root = repo.repo_path().resolve()
            try:
                resolved = (root / candidate_path).resolve()
            except OSError:
                continue
            if resolved.is_relative_to(root) and resolved.is_file():
                relative_matches.append((repo.project_name, root))
        return relative_matches

    def _nested_projects_for(self, project_name: str) -> tuple[str, ...]:
        """Separately indexed projects whose names extend `project_name`."""
        return tuple(nested_project_names(project_name, self.ingestor.list_projects()))

    def _workspace_repo_infers_root(
        self,
        repo_project: str,
        root: Path,
        frames: "list[FramePoint]",
        indexed: set[str],
    ) -> bool:
        from codebase_rag.crash_correlation import _anchored
        from codebase_rag.trace.ingest import load_callables
        from codebase_rag.trace.resolution import FrameResolver

        prefix = f"{repo_project}{cs.SEPARATOR_DOT}"
        excluded = tuple(nested_project_names(repo_project, indexed))
        nodes = load_callables(
            self.ingestor.fetch_all, prefix, excluded_projects=excluded
        )
        if not nodes:
            return False
        resolver = FrameResolver(root, nodes)
        anchored = [_anchored(frame, root) for frame in frames]
        return resolver.infer_recorded_root(anchored) is not None

    def _ambiguous_traceback_refusal(self, matched: Collection[str]) -> str:
        assert self.workspace is not None
        names = sorted(matched)
        return cs.MCP_WORKSPACE_DEFAULT_AMBIGUOUS.format(
            workspace=self.workspace.name,
            count=len(names),
            known=cs.SEPARATOR_COMMA_SPACE.join(names),
        )

    def _infer_workspace_traceback_by_graph(
        self, frames: "list[FramePoint]", tool: cs.MCPToolName
    ) -> tuple[str | None, Path | None, str | None]:
        assert self.workspace is not None
        if not frames:
            return None, None, None
        try:
            indexed = set(self.ingestor.list_projects())
        except Exception as error:  # noqa: BLE001
            return None, None, str(error)
        candidates = [
            repo for repo in self.workspace.repos if repo.project_name in indexed
        ]
        for repo in candidates:
            if refusal := self._incomplete_refusal(repo.project_name, tool):
                return None, None, refusal
        matches: list[tuple[str, Path]] = []
        for repo in candidates:
            root = repo.repo_path().resolve()
            try:
                matched = self._workspace_repo_infers_root(
                    repo.project_name, root, frames, indexed
                )
            except Exception as error:  # noqa: BLE001
                return None, None, str(error)
            if matched:
                matches.append((repo.project_name, root))
        if len(matches) == 1:
            return matches[0][0], matches[0][1], None
        if len(matches) > 1:
            return (
                None,
                None,
                self._ambiguous_traceback_refusal([proj for proj, _ in matches]),
            )
        return None, None, None

    def _infer_workspace_traceback_repo(
        self,
        traceback_text: str,
        path_prefix_map: dict[str, str] | None,
        tool: cs.MCPToolName,
    ) -> tuple[str | None, Path | None, str | None]:
        from codebase_rag.crash_correlation import _every_frame, parse_python_traceback

        if self.workspace is None:
            return None, None, None
        parsed = parse_python_traceback(traceback_text)
        frames = _every_frame(parsed)
        found: dict[str, Path] = {}
        for frame in frames:
            for proj, root in self._match_workspace_repos_for_path(
                frame.path, path_prefix_map
            ):
                found[proj] = root
        if len(found) == 1:
            proj, root = next(iter(found.items()))
            return proj, root, None
        if len(found) > 1:
            return None, None, self._ambiguous_traceback_refusal(found)
        return self._infer_workspace_traceback_by_graph(frames, tool)

    def _resolve_traceback_project(
        self,
        traceback_text: str,
        path_prefix_map: dict[str, str] | None,
        project: str | None,
        tool: cs.MCPToolName = cs.MCPToolName.EXPLAIN_TRACEBACK,
    ) -> tuple[str, Path, None] | tuple[None, None, str]:
        """Resolve `(project, checkout_root, error)` for traceback tools (#3009)."""
        if project is not None:
            if self.workspace is not None:
                scoped, refusal = self._workspace_scope(project)
                if scoped is None:
                    return None, None, refusal or ""
                return scoped, self._workspace_repo_root(scoped), None
            return project, Path(self.project_root), None
        inferred_proj, inferred_root, infer_error = (
            self._infer_workspace_traceback_repo(traceback_text, path_prefix_map, tool)
        )
        if infer_error is not None:
            return None, None, infer_error
        if inferred_proj is not None and inferred_root is not None:
            return inferred_proj, inferred_root, None
        default, refusal = self._fixed_root_project()
        if default is None:
            return None, None, refusal or ""
        return default, self._workspace_repo_root(default), None

    def _match_workspace_flow_source(self, source_qualified_name: str) -> str | None:
        if self.workspace is None:
            return None
        for candidate in sorted(self.workspace.project_names(), key=len, reverse=True):
            if source_qualified_name.startswith(f"{candidate}{cs.SEPARATOR_DOT}"):
                return candidate
        return None

    def _resolve_flow_project(
        self,
        source_qualified_name: str,
        project: str | None,
    ) -> tuple[str, None] | tuple[None, str]:
        """Resolve `(project, error)` for `flow_verdict` (#3009)."""
        if project is not None:
            if self.workspace is None:
                return project, None
            scoped, refusal = self._workspace_scope(project)
            return (None, refusal or "") if scoped is None else (scoped, None)
        if matched := self._match_workspace_flow_source(source_qualified_name):
            return matched, None
        return self._fixed_root_project()

    def _fixed_root_project(self) -> tuple[str, None] | tuple[None, str]:
        """(project, refusal) for a handler that takes no `project` argument.

        flow_verdict, explain_traceback and rank_root_causes derive their
        project from this server's directory. Without a workspace that is
        the whole world and the derivation stands. UNDER a workspace it is
        not: `TARGET_REPO_PATH` may point at an indexed repo the workspace
        does not serve, and a bare call would then answer from outside the
        boundary. The workspace default applies, and an ambiguous one
        refuses rather than guessing (Copilot, PR #1972).
        """
        if self.workspace is None:
            return derive_project_name(Path(self.project_root)), None
        default = self._workspace_default_project()
        if default is not None:
            return default, None
        names = self.workspace.project_names()
        return None, cs.MCP_WORKSPACE_DEFAULT_AMBIGUOUS.format(
            workspace=self.workspace.name,
            count=len(names),
            known=cs.SEPARATOR_COMMA_SPACE.join(names),
        )

    def _unindexed_refusal(self, project: str, explicit: bool = False) -> str | None:
        """Why a fixed-root handler must not read `project`, or None.

        `_fixed_root_project` derives the name without asking the graph. A
        project the graph does not hold has no FLOWS_TO edge and no Module
        to report as uncovered, so flow_verdict answered NO_FLOW, the
        verified absence, and the traceback tools resolved nothing with no
        note (issue #3193). The check `_graph_query` makes, with its
        messages: a workspace default is a named project, a derived one is
        the server's root.
        """
        known = self.ingestor.list_projects()
        if project in known:
            return None
        if self.workspace is not None or explicit:
            return self._unknown_project_error(project, known)
        return self._root_not_indexed_error(
            project, known, cs.MCP_FIXED_ROOT_NOT_INDEXED
        )

    def _workspace_default_project(self) -> str | None:
        """The workspace project a request without `project` means.

        The repo rooted at this server's directory, if the workspace has
        one; else the only project, if it has one; else nothing, and the
        caller must say which. Never a guess between several.
        """
        assert self.workspace is not None
        root = Path(self.project_root).resolve()
        for repo in self.workspace.repos:
            if repo.repo_path() == root:
                return repo.project_name
        names = self.workspace.project_names()
        return names[0] if len(names) == 1 else None

    def _candidate_root_for(self, project_name: str) -> Path:
        candidate = Path(self.project_root)
        if self.workspace is not None:
            for repo in self.workspace.repos:
                if repo.project_name == project_name:
                    return repo.repo_path()
        return candidate

    def _source_root_for(self, project_name: str) -> Path | None:
        # Source is read from disk only when the selected project was indexed
        # from this server's repository (its Project node's stored root):
        # another project's definition carries a relative path that may also
        # exist here and would read the wrong file, and a matching name alone
        # does not prove the root, so its span is answered without source.
        # A workspace names each repo's root, so its projects are answered
        # from their own checkouts under the same stored-root proof.
        return graph_query.source_root_for(
            self.ingestor.fetch_all,
            project_name,
            self._candidate_root_for(project_name),
        )

    def _uncaptured_refusal[T](
        self, tool: cs.MCPToolName, project_name: str, rows: list[T]
    ) -> list[T] | dict[str, str]:
        # Only an EMPTY answer is questioned, so a project with rows pays no
        # extra read, and a graph with no recorded capture keeps its `[]`.
        if rows:
            return rows
        gap = graph_query.capture_gap(
            self.ingestor.fetch_all, project_name, _CAPTURE_READ_BY[tool]
        )
        if gap is None:
            return rows
        return {
            cs.DICT_KEY_ERROR: cs.MCP_CAPTURE_GROUP_MISSING.format(
                tool=tool,
                project=project_name,
                groups=cs.CHAR_COMMA.join(gap["groups"]),
                relationships=cs.SEPARATOR_COMMA_SPACE.join(gap["relationships"]),
                root=gap["root_path"] or cs.MCP_DEFAULT_DIRECTORY,
            )
        }

    async def definition(
        self, qualified_name: str, project: str | None = None
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.DEFINITION,
            project,
            lambda name: self._read_named_target(
                name,
                qualified_name,
                lambda target, owner_check: graph_query.definition(
                    self.ingestor.fetch_all,
                    name,
                    target,
                    self._source_root_for(name),
                    owner_check=owner_check,
                ),
            ),
        )

    def _service_project(self, service: str, tool: cs.MCPToolName) -> str:
        inventory = Inventory(self.ingestor.fetch_all)
        allowed = frozenset(self.workspace.project_names()) if self.workspace else None
        qn = service_id(inventory, service, allowed)
        owner = inventory.units[qn].project
        if refusal := self._incomplete_refusal(owner, tool):
            raise DeploymentError(refusal)
        if qn not in inventory.builds and tool not in cs.MCP_DEPLOYMENT_TOOLS:
            raise DeploymentError("No indexed project matches this service.")
        return inventory.builds.get(qn, owner)

    def _topic_read(
        self, project: str, tool: cs.MCPToolName, topic: str | None = None
    ) -> _TopicResponse:
        from codebase_rag.messaging.queries import TopicError, Topics

        allowed = frozenset(self.workspace.project_names()) if self.workspace else None
        index = Topics(self.ingestor.fetch_all, allowed)
        if project not in index.projects:
            gap = self._uncaptured_refusal(tool, project, [])
            if isinstance(gap, dict):
                return {cs.DICT_KEY_ERROR: gap[cs.DICT_KEY_ERROR]}
        for linked in sorted(index.related(project) - {project}):
            if refusal := self._incomplete_refusal(linked, tool):
                return {cs.DICT_KEY_ERROR: refusal}
        if topic is None:
            return index.rows(project)
        role = (
            cs.RelationshipType.CONSUMES_FROM
            if tool == cs.MCPToolName.TOPIC_CONSUMERS
            else cs.RelationshipType.PUBLISHES_TO
        )
        try:
            return index.sites(project, topic, role)
        except TopicError as exc:
            return {cs.DICT_KEY_ERROR: str(exc)}

    async def topics(self, project: str | None = None) -> _TopicResponse:
        return await self._graph_query(
            cs.MCPToolName.TOPICS,
            project,
            lambda name: self._topic_read(name, cs.MCPToolName.TOPICS),
        )

    async def topic_consumers(
        self, topic: str, project: str | None = None
    ) -> _TopicResponse:
        return await self._graph_query(
            cs.MCPToolName.TOPIC_CONSUMERS,
            project,
            lambda name: self._topic_read(name, cs.MCPToolName.TOPIC_CONSUMERS, topic),
        )

    async def topic_publishers(
        self, topic: str, project: str | None = None
    ) -> _TopicResponse:
        return await self._graph_query(
            cs.MCPToolName.TOPIC_PUBLISHERS,
            project,
            lambda name: self._topic_read(name, cs.MCPToolName.TOPIC_PUBLISHERS, topic),
        )

    def _deployment_read[T](
        self,
        tool: cs.MCPToolName,
        service: str | None,
        query: Callable[[Reports], T],
    ) -> _DeploymentRead[T | dict[str, JsonValue]]:
        def read(name: str) -> T | dict[str, JsonValue]:
            try:
                index = Inventory(self.ingestor.fetch_all)
                allowed = (
                    frozenset(self.workspace.project_names())
                    if self.workspace
                    else None
                )
                qn = (
                    service_id(index, service, allowed) if service is not None else None
                )
                view = Reports(index, name, service=qn, allowed=allowed)
                projects = view.require_capture(
                    reads=tool
                    not in (cs.MCPToolName.SERVICES, cs.MCPToolName.CONFIG_DEFINITIONS),
                    topology=tool == cs.MCPToolName.TOPOLOGY,
                )
                for linked in sorted(projects - {name}):
                    if refusal := self._incomplete_refusal(linked, tool):
                        return {cs.DICT_KEY_ERROR: refusal}
                return query(view)
            except DeploymentError as exc:
                return {cs.DICT_KEY_ERROR: str(exc)}

        return _DeploymentRead(service, read)

    async def services(
        self, project: str | None = None, service: str | None = None
    ) -> list[ServiceRow] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.SERVICES,
            project,
            self._deployment_read(
                cs.MCPToolName.SERVICES,
                service,
                Reports.services,
            ),
        )

    async def config_readers(
        self, key: str, project: str | None = None, service: str | None = None
    ) -> list[Read] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.CONFIG_READERS,
            project,
            self._deployment_read(
                cs.MCPToolName.CONFIG_READERS,
                service,
                lambda view: view.readers(key),
            ),
        )

    async def config_definitions(
        self, key: str, project: str | None = None, service: str | None = None
    ) -> list[KeyRow] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.CONFIG_DEFINITIONS,
            project,
            self._deployment_read(
                cs.MCPToolName.CONFIG_DEFINITIONS,
                service,
                lambda view: view.definitions(key),
            ),
        )

    async def unresolved_config(
        self,
        project: str | None = None,
        environment: str | None = None,
        service: str | None = None,
    ) -> list[Missing] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.UNRESOLVED_CONFIG,
            project,
            self._deployment_read(
                cs.MCPToolName.UNRESOLVED_CONFIG,
                service,
                lambda view: view.unresolved(environment),
            ),
        )

    async def topology(
        self, project: str | None = None, service: str | None = None
    ) -> Topology | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.TOPOLOGY,
            project,
            self._deployment_read(
                cs.MCPToolName.TOPOLOGY,
                service,
                topology,
            ),
        )

    def _schema_read[T](
        self,
        tool: cs.MCPToolName,
        name: str,
        query: Callable[[Schema], list[T]],
    ) -> list[T] | dict[str, str]:
        try:
            rows = query(Schema(self.ingestor.fetch_all, name))
        except SchemaError as exc:
            return self._uncaptured_refusal(tool, name, []) or {
                cs.DICT_KEY_ERROR: str(exc)
            }
        return self._uncaptured_refusal(tool, name, rows)

    async def tables(
        self, project: str | None = None
    ) -> list[ResultRow] | dict[str, str] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.TABLES,
            project,
            lambda name: self._schema_read(
                cs.MCPToolName.TABLES,
                name,
                lambda schema: schema.tables,
            ),
        )

    async def columns(
        self, table: str, project: str | None = None
    ) -> list[ResultRow] | dict[str, str] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.COLUMNS,
            project,
            lambda name: self._schema_read(
                cs.MCPToolName.COLUMNS,
                name,
                lambda schema: schema.columns(table),
            ),
        )

    async def column_readers(
        self, column: str, project: str | None = None
    ) -> list[Use] | dict[str, str] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.COLUMN_READERS,
            project,
            lambda name: self._schema_read(
                cs.MCPToolName.COLUMN_READERS,
                name,
                lambda schema: [u for u in schema.impact(column) if not u["write"]],
            ),
        )

    async def column_writers(
        self, column: str, project: str | None = None
    ) -> list[Use] | dict[str, str] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.COLUMN_WRITERS,
            project,
            lambda name: self._schema_read(
                cs.MCPToolName.COLUMN_WRITERS,
                name,
                lambda schema: [u for u in schema.impact(column) if u["write"]],
            ),
        )

    async def table_for_model(
        self, qualified_name: str, project: str | None = None
    ) -> list[ResultRow] | dict[str, str] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.TABLE_FOR_MODEL,
            project,
            lambda name: self._schema_read(
                cs.MCPToolName.TABLE_FOR_MODEL,
                name,
                lambda schema: schema.for_model(qualified_name),
            ),
        )

    async def migration_impact(
        self, path: str, project: str | None = None
    ) -> list[MigrationImpact] | dict[str, str] | dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.MIGRATION_IMPACT,
            project,
            lambda name: self._schema_read(
                cs.MCPToolName.MIGRATION_IMPACT,
                name,
                lambda schema: schema.migration(path),
            ),
        )

    async def endpoints(self, project: str | None = None) -> object:
        return await self._graph_query(
            cs.MCPToolName.ENDPOINTS,
            project,
            lambda name: self._uncaptured_refusal(
                cs.MCPToolName.ENDPOINTS,
                name,
                graph_query.endpoints(self.ingestor.fetch_all, name),
            ),
        )

    async def endpoint_callers(self, target: str, project: str | None = None) -> object:
        return await self._graph_query(
            cs.MCPToolName.ENDPOINT_CALLERS,
            project,
            lambda name: self._endpoint_callers(name, target),
        )

    def _endpoint_callers(self, project_name: str, target: str) -> object:
        # A target that names no endpoint is refused, as `callers` refuses an
        # unknown name: `[]` means the endpoint exists and nothing reaches it
        # (issue #3186). A project synced without what the tool reads holds no
        # endpoint at all, so that refusal names the missing capture instead.
        tool = cs.MCPToolName.ENDPOINT_CALLERS
        try:
            rows = graph_query.endpoint_callers(
                self.ingestor.fetch_all, project_name, target
            )
        except graph_query.UnknownEndpointError as unknown:
            return self._uncaptured_refusal(tool, project_name, []) or {
                cs.DICT_KEY_ERROR: str(unknown)
            }
        return self._uncaptured_refusal(tool, project_name, rows)

    async def remote_dependencies(self, project: str | None = None) -> object:
        return await self._graph_query(
            cs.MCPToolName.REMOTE_DEPENDENCIES,
            project,
            lambda name: self._uncaptured_refusal(
                cs.MCPToolName.REMOTE_DEPENDENCIES,
                name,
                graph_query.remote_dependencies(
                    self.ingestor.fetch_all,
                    name,
                    allowed=frozenset(self.workspace.project_names())
                    if self.workspace
                    else None,
                ),
            ),
        )

    async def callers(
        self,
        qualified_name: str,
        depth: int | None = None,
        project: str | None = None,
        limit: int | None = None,
        min_resolution: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.CALLERS,
            project,
            lambda name: self._read_named_target(
                name,
                qualified_name,
                lambda target, owner_check: self._bounded(
                    graph_query.callers(
                        self.ingestor.fetch_all,
                        name,
                        target,
                        self._depth(depth),
                        self._source_root_for(name),
                        owner_check=owner_check,
                        min_resolution=_RESOLUTION_FLOOR.get(),
                    ),
                    limit,
                ),
            ),
            min_resolution=min_resolution,
        )

    async def callees(
        self,
        qualified_name: str,
        depth: int | None = None,
        project: str | None = None,
        limit: int | None = None,
        min_resolution: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.CALLEES,
            project,
            lambda name: self._bounded(
                graph_query.callees(
                    self.ingestor.fetch_all,
                    name,
                    qualified_name,
                    self._depth(depth),
                    self._source_root_for(name),
                    min_resolution=_RESOLUTION_FLOOR.get(),
                ),
                limit,
            ),
            target=qualified_name,
            min_resolution=min_resolution,
        )

    async def implementors(
        self,
        qualified_name: str,
        project: str | None = None,
        depth: int | None = None,
        limit: int | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.IMPLEMENTORS,
            project,
            lambda name: self._bounded(
                graph_query.implementors(
                    self.ingestor.fetch_all, name, qualified_name, self._depth(depth)
                ),
                limit,
            ),
            target=qualified_name,
        )

    async def overrides(
        self, qualified_name: str, project: str | None = None, depth: int | None = None
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.OVERRIDES,
            project,
            lambda name: graph_query.overrides(
                self.ingestor.fetch_all, name, qualified_name, self._depth(depth)
            ),
            target=qualified_name,
        )

    async def importers(
        self,
        module_qualified_name: str,
        project: str | None = None,
        through_reexports: bool = False,
        limit: int | None = None,
    ) -> object:
        # A single `return await` keeps the handler a pure delegation to the
        # locked `_graph_query`, so the read is serialised against a rebuild
        # (issue #1471) whichever query the flag picks.
        return await self._graph_query(
            cs.MCPToolName.IMPORTERS,
            project,
            lambda name: self._bounded(
                (
                    graph_query.importers_through_reexports
                    if through_reexports
                    else graph_query.importers
                )(
                    self.ingestor.fetch_all,
                    name,
                    module_qualified_name,
                    self._source_root_for(name),
                ),
                limit,
            ),
            target=module_qualified_name,
        )

    async def tests_reaching(
        self,
        qualified_name: str,
        project: str | None = None,
        max_depth: int | None = None,
        limit: int | None = None,
        min_resolution: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.TESTS_REACHING,
            project,
            lambda name: self._bounded(
                graph_query.tests_reaching(
                    self.ingestor.fetch_all,
                    name,
                    qualified_name,
                    None if max_depth is None else max(1, int(max_depth)),
                    min_resolution=_RESOLUTION_FLOOR.get(),
                ),
                limit,
            ),
            target=qualified_name,
            min_resolution=min_resolution,
        )

    # --- graph-driven edit operations (issue #1532) ------------------------------

    # --- agent-authored notes (issue #1808) -----------------------------------

    def _commit_sha_for(self, project_name: str) -> str | None:
        # Recorded only when the graph project was indexed from this server's
        # checkout: another project's HEAD is not this repository's HEAD, and
        # a note stamped with the wrong commit is worse than one without.
        root = self._source_root_for(project_name)
        return head_commit(root) if root is not None else None

    async def annotate(
        self,
        target: str,
        body: str,
        kind: str,
        mentions: str | None = None,
        author: str | None = None,
        project: str | None = None,
    ) -> object:
        # Runs under the ingestor lock like every graph read, so the write
        # cannot interleave with an index or reingest deleting its subject.
        return await self._graph_query(
            cs.MCPToolName.ANNOTATE,
            project,
            lambda name: gloss.write_gloss(
                self.ingestor.fetch_all,
                self.ingestor.execute_write,
                name,
                target,
                body,
                kind,
                mentions,
                author,
                self._commit_sha_for(name),
                self._source_reader_for(name),
            ),
        )

    def _source_reader_for(self, project_name: str) -> SourceReader | None:
        # The note's text-quote anchor needs the subject's file, read from
        # disk only under the same rule as `definition`'s source: the
        # project must have been indexed from this server's checkout.
        root = self._source_root_for(project_name)
        if root is None:
            return None

        def read(project: str, path: str) -> ParsedSource | None:
            if project != project_name:
                return None
            target = (root / path).resolve()
            if root not in (target, *target.parents):
                return None
            try:
                text = target.read_text(encoding=cs.ENCODING_UTF8, errors="replace")
            except OSError:
                return None
            return ParsedSource(text, parse_source(self.parsers, target, text))

        return read

    async def glosses(self, target: str, project: str | None = None) -> object:
        return await self._graph_query(
            cs.MCPToolName.GLOSSES,
            project,
            lambda name: gloss.glosses_for(self.ingestor.fetch_all, name, target),
        )

    async def delete_gloss(
        self, qualified_name: str, project: str | None = None
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.DELETE_GLOSS,
            project,
            lambda name: gloss.delete_gloss(
                self.ingestor.fetch_all,
                self.ingestor.execute_write,
                name,
                qualified_name,
                nested_projects=tuple(self._nested_projects(name)),
            ),
        )

    def _run_dead_code(
        self,
        project_name: str,
        include_tests: bool,
        include_classes: bool,
        public_roots: bool,
        exclude: list[str],
        limit: int,
        include_generated: bool = False,
    ) -> object:
        from fnmatch import fnmatch

        from codebase_rag.dead_code import (
            DeadCodeConfig,
            collect_dead_code_with_coverage,
        )

        if limit < 1:
            return {cs.DICT_KEY_ERROR: cs.REPO_SEARCH_LIMIT_INVALID.format(limit=limit)}
        config = DeadCodeConfig(
            include_tests=include_tests,
            include_classes=include_classes,
            root_decorators=frozenset(d.lower() for d in cs.DEFAULT_ROOT_DECORATORS),
            entry_points=(),
            min_resolution=_RESOLUTION_FLOOR.get(),
            public_roots=public_roots,
            include_generated=include_generated,
        )
        nested = tuple(
            p
            for p in self.ingestor.list_projects()
            if p.startswith(f"{project_name}{cs.SEPARATOR_DOT}")
        )
        generated_skips: set[str] = set()
        rows, skipped = collect_dead_code_with_coverage(
            self.ingestor,
            project_name,
            config,
            nested_projects=nested,
            generated_skips=generated_skips,
        )
        if exclude:
            rows = [
                row
                for row in rows
                if not any(
                    fnmatch(str(row.get(cs.KEY_PATH) or ""), pat) for pat in exclude
                )
            ]
        formatted = [
            {
                cs.KEY_LABEL: str(row.get(cs.KEY_LABEL, "")),
                cs.KEY_NAME: str(row.get(cs.KEY_NAME, "")),
                cs.KEY_QUALIFIED_NAME: str(row.get(cs.KEY_QUALIFIED_NAME, "")),
                cs.KEY_PATH: str(row.get(cs.KEY_PATH) or ""),
                cs.KEY_START_LINE: row.get(cs.KEY_START_LINE, 0),
                **({"reason": row["reason"]} if "reason" in row else {}),
                cs.KEY_END_LINE: row.get(cs.KEY_END_LINE, 0),
            }
            for row in rows
        ]
        return {
            cs.KEY_PROJECT: project_name,
            "candidates": formatted[:limit],
            "total": len(formatted),
            "truncated": len(formatted) > limit,
            "structural_tier_skipped": skipped,
            cs.KEY_GENERATED_SYMBOLS: len(generated_skips),
        }

    async def dead_code(
        self,
        include_tests: bool = True,
        include_classes: bool = False,
        public_roots: bool = True,
        exclude: list[str] | None = None,
        limit: int = cs.MCP_GRAPH_ROW_LIMIT,
        min_resolution: str | None = None,
        project: str | None = None,
        include_generated: bool = False,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.DEAD_CODE,
            project,
            lambda name: self._run_dead_code(
                name,
                include_tests,
                include_classes,
                public_roots,
                exclude or [],
                limit,
                include_generated,
            ),
            min_resolution=min_resolution,
        )

    def _resolve_check_target(
        self, project: str | None
    ) -> tuple[Path, str] | dict[str, str]:
        scoped, scope_error = self._workspace_scope(project)
        if scope_error is not None:
            return {cs.DICT_KEY_ERROR: scope_error}
        name = scoped or derive_project_name(Path(self.project_root).resolve())
        if name not in self.ingestor.list_projects():
            return {cs.DICT_KEY_ERROR: cs.CHECK_NOT_INDEXED.format(project=name)}
        if refusal := self._incomplete_refusal(name, cs.MCPToolName.CHECK):
            return {cs.DICT_KEY_ERROR: refusal}
        verified_root = self._source_root_for(name)
        if verified_root is None:
            return {cs.DICT_KEY_ERROR: cs.RENAME_WRONG_ROOT.format(project=name)}
        return verified_root, name

    def _run_check_sync(
        self,
        base: str,
        isolated: bool,
        project: str | None,
        include_generated: bool = False,
    ) -> object:
        from codebase_rag.structural_check import CheckError, indexed_scope, run_check

        resolved = self._resolve_check_target(project)
        if isinstance(resolved, dict):
            return resolved
        root, name = resolved
        marked = False
        marker_refusal: str | None = None

        def _mark_before_write() -> None:
            nonlocal marked, marker_refusal
            if (refusal := self._require_marker(name, writing=True)) is not None:
                marker_refusal = refusal
                raise CheckError(refusal)
            marked = True

        try:
            exclude_paths, unignore_paths = indexed_scope(
                root, name, explicit=project is not None
            )
            delta = run_check(
                root,
                base,
                name,
                self.ingestor,
                self.parsers,
                self.queries,
                exclude_paths=exclude_paths,
                unignore_paths=unignore_paths,
                project_named=project is not None,
                isolated=isolated,
                include_generated=include_generated,
                before_write=None if isolated else _mark_before_write,
            )
        except CheckError as error:
            if marked:
                self._invalidate_graph_for(name)
            return {cs.DICT_KEY_ERROR: marker_refusal or str(error)}
        except Exception:
            if marked:
                self._invalidate_graph_for(name)
            raise
        finally:
            self._live_updater = None
        if marked and (stuck := self._require_marker_cleared(name)) is not None:
            return {cs.DICT_KEY_ERROR: stuck}
        return delta

    async def check(
        self,
        base: str = "HEAD",
        isolated: bool = True,
        project: str | None = None,
        include_generated: bool = False,
    ) -> object:
        async with self._ingestor_lock:
            return await _run_in_thread(
                self._run_check_sync, base, isolated, project, include_generated
            )

    @staticmethod
    def _empty_stats_payload() -> dict[str, object]:
        return {
            "scope": [],
            "nodes": {},
            "total_nodes": 0,
            "relationships": {},
            "total_relationships": 0,
            "per_project": [],
        }

    def _resolve_stats_scope(
        self, project: str | None, projects: list[str]
    ) -> tuple[list[str], dict[str, object] | None]:
        if project is not None:
            scoped, scope_error = self._workspace_scope(project)
            if scope_error is not None:
                return [], {cs.DICT_KEY_ERROR: scope_error}
            target = scoped or project
            if target not in projects:
                return [], {
                    cs.DICT_KEY_ERROR: te.MCP_PROJECT_NOT_FOUND.format(
                        project_name=target, projects=self._nameable(projects)
                    )
                }
            return [target], None
        if self.workspace is not None:
            allowed = set(self.workspace.project_names())
            requested = [p for p in projects if p in allowed]
            if not requested:
                return [], self._empty_stats_payload()
            return requested, None
        default_project = derive_project_name(Path(self.project_root))
        if default_project not in projects:
            if refusal := self._incomplete_refusal(
                default_project, cs.MCPToolName.GRAPH_STATS
            ):
                return [], {cs.DICT_KEY_ERROR: refusal}
            return [], self._empty_stats_payload()
        return [default_project], None

    def _fetch_stats_rows(
        self, requested: list[str]
    ) -> tuple[list[ResultRow], list[ResultRow], list[ResultRow]]:
        params = {cs.KEY_PROJECT_NAMES: requested}
        node_rows = self.ingestor.fetch_all(cq.CYPHER_STATS_PROJECT_NODE_COUNTS, params)
        rel_rows = self.ingestor.fetch_all(
            cq.CYPHER_STATS_PROJECT_RELATIONSHIP_COUNTS, params
        )
        if len(requested) <= 1:
            return node_rows, rel_rows, []
        allowed = set(requested)
        breakdown = [
            row
            for row in self.ingestor.fetch_all(cq.CYPHER_STATS_PER_PROJECT)
            if row.get(cs.KEY_PROJECT) in allowed
        ]
        return node_rows, rel_rows, breakdown

    @staticmethod
    def _format_stats_node_counts(node_rows: list[ResultRow]) -> dict[str, int]:
        nodes: dict[str, int] = {}
        for row in node_rows:
            raw_labels = row.get("labels")
            label_key = (
                ":".join(str(lbl) for lbl in raw_labels)
                if isinstance(raw_labels, list) and raw_labels
                else cs.CLI_STATS_UNKNOWN
            )
            raw_count = row.get("count", 0)
            nodes[label_key] = (
                int(raw_count) if isinstance(raw_count, int | float) else 0
            )
        return nodes

    @staticmethod
    def _format_stats_rel_counts(rel_rows: list[ResultRow]) -> dict[str, int]:
        return {
            str(row.get("type", cs.CLI_STATS_UNKNOWN)): int(c)
            if isinstance(c := row.get("count", 0), int | float)
            else 0
            for row in rel_rows
        }

    def _graph_stats_sync(self, project: str | None) -> object:
        projects = list(self.ingestor.list_projects())
        requested, early = self._resolve_stats_scope(project, projects)
        if early is not None:
            return early
        for target in requested:
            if refusal := self._incomplete_refusal(target, cs.MCPToolName.GRAPH_STATS):
                return {cs.DICT_KEY_ERROR: refusal}
        node_rows, rel_rows, breakdown = self._fetch_stats_rows(requested)
        nodes = self._format_stats_node_counts(node_rows)
        rels = self._format_stats_rel_counts(rel_rows)
        return {
            "scope": requested,
            "nodes": nodes,
            "total_nodes": sum(nodes.values()),
            "relationships": rels,
            "total_relationships": sum(rels.values()),
            "per_project": breakdown,
        }

    async def graph_stats(self, project: str | None = None) -> object:
        async with self._ingestor_lock:
            return await _run_in_thread(self._graph_stats_sync, project)

    async def find_path(
        self,
        source: str,
        sink: str,
        max_depth: int = 6,
        rel_types: list[str] | None = None,
        project: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.FIND_PATH,
            project,
            lambda name: graph_query.find_path(
                self.ingestor.fetch_all,
                name,
                source,
                sink,
                max_depth=max_depth,
                rel_types=rel_types,
            ),
        )

    @staticmethod
    def _cypher_scope_refusal(
        query: str,
        target: str,
        nested_projects: tuple[str, ...],
        has_other_projects: bool,
    ) -> str | None:
        from codebase_rag.tools.codebase_query import (
            _return_clause,
            _without_inert_text,
            aggregate_is_grouped_by_all_matches,
            every_matched_entity_restricted,
            has_aggregate_call,
            has_cypher_pagination,
            has_duplicate_return_columns,
            requires_project_evidence,
            unscopeable_message,
        )

        if has_duplicate_return_columns(query):
            return cs.MCP_RUN_CYPHER_DUPLICATE_COLUMN
        evidence = requires_project_evidence(query, target)
        if not evidence:
            return unscopeable_message(evidence, target)
        if nested_projects:
            projection = _return_clause(_without_inert_text(query))
            has_agg = has_aggregate_call(projection)
            if has_agg and not aggregate_is_grouped_by_all_matches(query):
                return cs.MCP_RUN_CYPHER_NESTED_AGGREGATE_REFUSED.format(
                    project=target, nested=", ".join(nested_projects)
                )
        if has_other_projects and has_cypher_pagination(query):
            if nested_projects or not every_matched_entity_restricted(query, target):
                return cs.MCP_RUN_CYPHER_PAGINATION_UNSCOPED.format(project=target)
        return None

    def _validate_run_cypher_query(
        self,
        query: str,
        limit: int,
        target: str,
        nested_projects: tuple[str, ...],
        has_other_projects: bool,
    ) -> str | None:
        from codebase_rag.services.cypher_guard import (
            validate_call_procedures,
            validate_cypher_read_only,
            validate_no_memory_limit_override,
            validate_no_unbounded_paths,
        )

        if not query:
            return cs.MCP_RUN_CYPHER_EMPTY
        if limit < 1 or limit > 1000:
            return cs.MCP_RUN_CYPHER_LIMIT_INVALID.format(limit=limit)
        try:
            validate_cypher_read_only(query)
            validate_no_memory_limit_override(query)
            validate_no_unbounded_paths(query)
            validate_call_procedures(query)
        except Exception as error:  # noqa: BLE001
            return str(error)
        return self._cypher_scope_refusal(
            query, target, nested_projects, has_other_projects
        )

    def _run_cypher_sync(
        self, cypher: str, limit: int, project: str | None = None
    ) -> object:
        from codebase_rag.tools.codebase_query import (
            _return_clause,
            _without_inert_text,
            has_aggregate_call,
            projected_entity_attribution,
            scope_rows_to_project,
        )

        if self.workspace is not None:
            return {cs.DICT_KEY_ERROR: cs.MCP_RUN_CYPHER_WORKSPACE_DISABLED}
        known = list(self.ingestor.list_projects())
        target = project or derive_project_name(Path(self.project_root))
        if target not in known:
            err = (
                self._unknown_project_error(target, known)
                if project is not None
                else self._root_not_indexed_error(
                    target, known, cs.MCP_FIXED_ROOT_NOT_INDEXED
                )
            )
            return {cs.DICT_KEY_ERROR: err}
        nested = tuple(p for p in known if p.startswith(f"{target}{cs.SEPARATOR_DOT}"))
        query = cypher.strip()
        if err := self._validate_run_cypher_query(
            query, limit, target, nested, has_other_projects=len(known) > 1
        ):
            return {cs.DICT_KEY_ERROR: err}
        if refusal := self._incomplete_refusal(target, cs.MCPToolName.RUN_CYPHER):
            return {cs.DICT_KEY_ERROR: refusal}
        try:
            rows = self.ingestor.fetch_read_only(query)
        except Exception as error:  # noqa: BLE001
            return {cs.DICT_KEY_ERROR: str(error)}
        projection = _return_clause(_without_inert_text(query))
        terms = [t.strip() for t in projection.split(cs.CHAR_COMMA) if t.strip()]
        # `requires_project_evidence` already proved every contributing alias of
        # an all-aggregate projection is restricted to `target` in WHERE.
        all_aggs = bool(terms) and all(has_aggregate_call(term) for term in terms)
        entity_cols = projected_entity_attribution(query)
        scoped_rows = scope_rows_to_project(
            rows,
            target,
            known_projects=known,
            require_positive=not all_aggs,
            entity_columns=entity_cols or None,
        )
        return {
            cs.KEY_PROJECT: target,
            "rows": scoped_rows[:limit],
            "total": len(scoped_rows),
            "truncated": len(scoped_rows) > limit,
        }

    async def run_cypher(
        self,
        cypher: str,
        limit: int = cs.MCP_GRAPH_ROW_LIMIT,
        project: str | None = None,
    ) -> object:
        async with self._ingestor_lock:
            return await _run_in_thread(self._run_cypher_sync, cypher, limit, project)

    def _resolve_read_root(self, project: str | None) -> tuple[Path | None, str | None]:
        """Resolve the filesystem root for read-only file/search/list tools (#3937)."""
        if self.workspace is not None:
            scoped, scope_error = self._workspace_scope(project)
            if scope_error is not None or scoped is None:
                return None, scope_error or ""
            return self._workspace_repo_root(scoped), None
        root = Path(self.project_root)
        if project is None or project == derive_project_name(root):
            return root, None
        return None, cs.RENAME_WRONG_ROOT.format(project=project)

    async def find_files(
        self,
        pattern: str = "**/*",
        directory: str = cs.MCP_DEFAULT_DIRECTORY,
        max_results: int = cs.MCP_GRAPH_ROW_LIMIT,
        include_ignored: bool = False,
        project: str | None = None,
    ) -> object:
        from codebase_rag.tools.repo_search import RepoSearchError, find_files

        target_root, root_error = self._resolve_read_root(project)
        if root_error is not None or target_root is None:
            return {cs.DICT_KEY_ERROR: root_error or ""}
        try:
            return await _run_in_thread(
                find_files,
                target_root,
                pattern,
                directory=directory,
                max_results=max_results,
                include_ignored=include_ignored,
                allow_sensitive=settings.ALLOW_SENSITIVE_READS,
            )
        except RepoSearchError as error:
            return {cs.DICT_KEY_ERROR: str(error)}

    async def search_text(
        self,
        pattern: str,
        directory: str = cs.MCP_DEFAULT_DIRECTORY,
        file_glob: str | None = None,
        regex: bool = False,
        case_sensitive: bool = True,
        max_results: int = 100,
        project: str | None = None,
    ) -> object:
        from codebase_rag.tools.repo_search import (
            RepoSearchError,
            SearchTextOptions,
            search_text,
        )

        target_root, root_error = self._resolve_read_root(project)
        if root_error is not None or target_root is None:
            return {cs.DICT_KEY_ERROR: root_error or ""}
        opts = SearchTextOptions(
            directory=directory,
            file_glob=file_glob,
            regex=regex,
            case_sensitive=case_sensitive,
            max_results=max_results,
            allow_sensitive=settings.ALLOW_SENSITIVE_READS,
        )
        try:
            return await _run_in_thread(search_text, target_root, pattern, opts)
        except RepoSearchError as error:
            return {cs.DICT_KEY_ERROR: str(error)}

    async def intelligent_code_search(
        self,
        natural_language_query: str,
        plan: list[RetrievalHopInput] | None = None,
        top_k: int = cs.RETRIEVAL_TOP_K,
        stop_conditions: list[str] | None = None,
        confidence: float | None = None,
        project: str | None = None,
    ) -> dict[str, JsonValue]:
        return await self._graph_query(
            cs.MCPToolName.INTELLIGENT_CODE_SEARCH,
            project,
            lambda name: search_response(
                self.ingestor,
                name,
                natural_language_query,
                plan,
                top_k,
                stop_conditions,
                confidence,
            ),
        )

    async def context(
        self,
        target: str,
        budget_tokens: int = cs.CONTEXT_DEFAULT_BUDGET,
        project: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.CONTEXT,
            project,
            lambda name: self._run_context(name, target, budget_tokens),
        )

    def _run_context(
        self, project_name: str, target: str, budget_tokens: int
    ) -> object:
        from codebase_rag.context_slice import context as build_context

        # The CLI enforces this with typer's min=1; without the same check an
        # MCP caller's zero or negative budget returns an empty slice that
        # reads as success. Checked here rather than in `context` so that
        # handler stays a pure delegation to the locked `_graph_query`.
        if budget_tokens < 1:
            return {
                cs.DICT_KEY_ERROR: cs.MCP_CONTEXT_BUDGET_INVALID.format(
                    budget=budget_tokens
                )
            }

        # Scoped to the project `_graph_query` resolved, not the optional
        # argument: an omitted `project` would otherwise search every project
        # and resolve to a name the project-scoped reads cannot find.
        def search(text: str) -> list[SemanticSearchResult]:
            return semantic_code_search(self.ingestor, text, project=project_name)

        candidate_root = self._candidate_root_for(project_name)
        source_root = graph_query.read_source_root_for(
            self.ingestor.fetch_all, project_name, candidate_root
        )
        source_warning: str | None = None
        if source_root is None and (
            stored := graph_query.stored_root_for(self.ingestor.fetch_all, project_name)
        ):
            source_warning = cs.CONTEXT_SOURCE_UNAVAILABLE_WARNING.format(
                repo_path=candidate_root.resolve(),
                project=project_name,
                stored_root=stored,
            )

        return build_context(
            self.ingestor.fetch_all,
            project_name,
            target,
            budget_tokens,
            source_root,
            search=search if self._semantic_search_available else None,
            source_warning=source_warning,
        )

    async def move(
        self,
        qualified_name: str,
        target_module: str,
        keep_alias: bool = False,
        dry_run: bool = False,
        project: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.MOVE,
            project,
            lambda name: self._run_move(
                name, qualified_name, target_module, keep_alias, dry_run
            ),
        )

    def _run_guarded_edit[ReportT](
        self,
        project_name: str,
        dry_run: bool,
        run_fn: Callable[[Path, Callable[[list[str]], ReingestReport] | None], ReportT],
        *,
        wrong_root_payload: dict[str, object] | None = None,
        before_reingest: Callable[[], object | None] | None = None,
    ) -> tuple[ReportT | None, object | None]:
        root = graph_query.source_root_for(
            self.ingestor.fetch_all, project_name, Path(self.project_root)
        )
        if root is None:
            return None, (
                wrong_root_payload
                if wrong_root_payload is not None
                else {
                    cs.DICT_KEY_ERROR: cs.RENAME_WRONG_ROOT.format(project=project_name)
                }
            )
        if before_reingest is not None and (early := before_reingest()) is not None:
            return None, early
        reingest, release = (
            (None, None) if dry_run else self._signature_reingest(project_name)
        )
        try:
            return run_fn(root, reingest), None
        finally:
            if release is not None:
                release()

    def _run_move(
        self,
        project_name: str,
        qualified_name: str,
        target_module: str,
        keep_alias: bool,
        dry_run: bool,
    ) -> object:
        from codebase_rag.editing.move import MoveRefused, move

        try:
            report, err = self._run_guarded_edit(
                project_name,
                dry_run,
                lambda root, reingest: move(
                    root,
                    self.ingestor.fetch_all,
                    project_name,
                    qualified_name,
                    target_module,
                    keep_alias=keep_alias,
                    dry_run=dry_run,
                    reingest=reingest,
                ),
                wrong_root_payload={
                    cs.DICT_KEY_ERROR: cs.MOVE_WRONG_ROOT.format(project=project_name),
                    cs.KEY_CYCLE: [],
                },
            )
        except MoveRefused as refused:
            return {cs.DICT_KEY_ERROR: str(refused), cs.KEY_CYCLE: list(refused.cycle)}
        if err is not None or report is None:
            return err
        return self._edit_payload(project_name, report)

    async def extract(
        self,
        qualified_name: str,
        start_line: int,
        end_line: int,
        new_name: str,
        dry_run: bool = False,
        project: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.EXTRACT,
            project,
            lambda name: self._run_extract(
                name, qualified_name, start_line, end_line, new_name, dry_run
            ),
        )

    def _run_extract(
        self,
        project_name: str,
        qualified_name: str,
        start_line: int,
        end_line: int,
        new_name: str,
        dry_run: bool,
    ) -> object:
        from codebase_rag.editing.extract import ExtractRefused, extract

        try:
            report, err = self._run_guarded_edit(
                project_name,
                dry_run,
                lambda root, reingest: extract(
                    root,
                    self.ingestor.fetch_all,
                    project_name,
                    qualified_name,
                    (start_line, end_line),
                    new_name,
                    dry_run=dry_run,
                    reingest=reingest,
                ),
            )
        except ExtractRefused as refused:
            return {cs.DICT_KEY_ERROR: str(refused)}
        if err is not None or report is None:
            return err
        return self._edit_payload(project_name, report)

    async def inline(
        self, qualified_name: str, dry_run: bool = False, project: str | None = None
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.INLINE,
            project,
            lambda name: self._run_inline(name, qualified_name, dry_run),
        )

    def _run_inline(
        self, project_name: str, qualified_name: str, dry_run: bool
    ) -> object:
        from codebase_rag.editing.extract import InlineRefused, inline

        try:
            report, err = self._run_guarded_edit(
                project_name,
                dry_run,
                lambda root, reingest: inline(
                    root,
                    self.ingestor.fetch_all,
                    project_name,
                    qualified_name,
                    dry_run=dry_run,
                    reingest=reingest,
                ),
            )
        except InlineRefused as refused:
            return {cs.DICT_KEY_ERROR: str(refused), cs.KEY_SITES: list(refused.sites)}
        if err is not None or report is None:
            return err
        return self._edit_payload(project_name, report)

    async def add_symbol(
        self,
        target: str,
        source: str,
        imports: list[str] | None = None,
        allow_duplicates: bool = False,
        dry_run: bool = False,
        project: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.ADD_SYMBOL,
            project,
            lambda name: self._run_add_symbol(
                name, target, source, imports or [], allow_duplicates, dry_run
            ),
        )

    def _format_crud_result(
        self,
        project_name: str,
        report: AddSymbolReport | ReplaceSymbolReport | DeleteSymbolReport | None,
        refusal: Exception | None,
        marker_error: str | None,
        *,
        include_usages: bool,
    ) -> object:
        if refusal is not None:
            err_text = " ".join(part for part in (str(refusal), marker_error) if part)
            if include_usages:
                usages = getattr(refusal, "usages", ())
                return {cs.DICT_KEY_ERROR: err_text, cs.KEY_USAGES: list(usages)}
            return {cs.DICT_KEY_ERROR: err_text}
        if report is None:
            return {cs.DICT_KEY_ERROR: marker_error or cs.MCP_REINGEST_UNAVAILABLE}
        return self._edit_payload(project_name, report, marker_error=marker_error)

    def _execute_crud_locked(
        self,
        project_name: str,
        root: Path,
        dry_run: bool,
        reingest: Callable[[list[str]], ReingestReport] | None,
        release: Callable[..., str | None] | None,
        runner: Callable[
            [Path, Callable[[list[str]], ReingestReport] | None],
            AddSymbolReport | ReplaceSymbolReport | DeleteSymbolReport,
        ],
    ) -> tuple[
        AddSymbolReport | ReplaceSymbolReport | DeleteSymbolReport | None,
        Exception | None,
        str | None,
    ]:
        from codebase_rag.editing.crud import CrudRefused

        edits_remain: bool | None = False if dry_run else None
        graph_incomplete: bool | None = False if dry_run else None
        release_err: str | None = None
        refusal: CrudRefused | None = None
        report: AddSymbolReport | ReplaceSymbolReport | DeleteSymbolReport | None = None
        try:
            report = runner(root, reingest)
            edits_remain = report.applied
            graph_incomplete = report.graph_incomplete
        except CrudRefused as refused:
            refusal = refused
            edits_remain = False
            graph_incomplete = False
        finally:
            if release is not None:
                release_err = release(edits_remain, graph_incomplete=graph_incomplete)
        purged_msg = cs.MCP_HYDRATION_PURGED_INCOMPLETE.format(project=project_name)
        if (
            report is not None
            and not report.graph_incomplete
            and release_err == purged_msg
        ):
            report = report._replace(graph_incomplete=True)
        return report, refusal, release_err

    def _run_crud_op(
        self,
        project_name: str,
        tool_name: cs.MCPToolName,
        dry_run: bool,
        runner: Callable[
            [Path, Callable[[list[str]], ReingestReport] | None],
            AddSymbolReport | ReplaceSymbolReport | DeleteSymbolReport,
        ],
        *,
        include_usages: bool = False,
    ) -> object:
        from contextlib import ExitStack

        from codebase_rag.sync_lock import SyncLockError, repo_sync_lock

        root = graph_query.source_root_for(
            self.ingestor.fetch_all, project_name, Path(self.project_root)
        )
        if root is None:
            return {
                cs.DICT_KEY_ERROR: cs.RENAME_WRONG_ROOT.format(project=project_name)
            }
        held = ExitStack()
        if not dry_run:
            try:
                held.enter_context(repo_sync_lock(root, project_name, wait=True))
            except SyncLockError as lock_err:
                return {cs.DICT_KEY_ERROR: str(lock_err)}
        with held:
            if refusal_msg := self._incomplete_refusal(project_name, tool_name):
                return {cs.DICT_KEY_ERROR: refusal_msg}
            clear_errors: list[str] = []
            reingest, release = (
                (None, None)
                if dry_run
                else self._signature_reingest(
                    project_name, clear_errors, defer_clear=True
                )
            )
            if not dry_run and reingest is None:
                return {
                    cs.DICT_KEY_ERROR: (
                        clear_errors[-1]
                        if clear_errors
                        else cs.MCP_REINGEST_UNAVAILABLE
                    )
                }
            report, refusal, release_err = self._execute_crud_locked(
                project_name, root, dry_run, reingest, release, runner
            )
        marker_error = release_err or (clear_errors[-1] if clear_errors else None)
        return self._format_crud_result(
            project_name,
            report,
            refusal,
            marker_error,
            include_usages=include_usages,
        )

    def _run_add_symbol(
        self,
        project_name: str,
        target: str,
        source: str,
        imports: list[str],
        allow_duplicates: bool,
        dry_run: bool,
    ) -> object:
        from codebase_rag.editing.crud import add_symbol

        return self._run_crud_op(
            project_name,
            cs.MCPToolName.ADD_SYMBOL,
            dry_run,
            lambda root, reingest: add_symbol(
                root,
                self.ingestor.fetch_all,
                project_name,
                target,
                source,
                imports=imports,
                allow_duplicates=allow_duplicates,
                dry_run=dry_run,
                reingest=reingest,
            ),
        )

    async def replace_symbol(
        self,
        qualified_name: str,
        source: str,
        imports: list[str] | None = None,
        strict: bool = False,
        dry_run: bool = False,
        project: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.REPLACE_SYMBOL,
            project,
            lambda name: self._run_replace_symbol(
                name, qualified_name, source, imports or [], strict, dry_run
            ),
        )

    def _run_replace_symbol(
        self,
        project_name: str,
        qualified_name: str,
        source: str,
        imports: list[str],
        strict: bool,
        dry_run: bool,
    ) -> object:
        from codebase_rag.editing.crud import replace_symbol

        return self._run_crud_op(
            project_name,
            cs.MCPToolName.REPLACE_SYMBOL,
            dry_run,
            lambda root, reingest: replace_symbol(
                root,
                self.ingestor.fetch_all,
                project_name,
                qualified_name,
                source,
                imports=imports,
                strict=strict,
                dry_run=dry_run,
                reingest=reingest,
            ),
        )

    async def delete_symbol(
        self,
        qualified_name: str,
        force: bool = False,
        dry_run: bool = False,
        project: str | None = None,
    ) -> object:
        return await self._graph_query(
            cs.MCPToolName.DELETE_SYMBOL,
            project,
            lambda name: self._run_delete_symbol(name, qualified_name, force, dry_run),
        )

    def _run_delete_symbol(
        self,
        project_name: str,
        qualified_name: str,
        force: bool,
        dry_run: bool,
    ) -> object:
        from codebase_rag.editing.crud import delete_symbol

        return self._run_crud_op(
            project_name,
            cs.MCPToolName.DELETE_SYMBOL,
            dry_run,
            lambda root, reingest: delete_symbol(
                root,
                self.ingestor.fetch_all,
                project_name,
                qualified_name,
                force=force,
                dry_run=dry_run,
                reingest=reingest,
            ),
            include_usages=True,
        )

    def _edit_payload(
        self,
        project_name: str,
        report: (
            ExtractReport
            | InlineReport
            | AddSymbolReport
            | ReplaceSymbolReport
            | DeleteSymbolReport
            | MoveReport
            | SignatureReport
        ),
        *,
        marker_error: str | None = None,
        extra: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Convert an edit report to JSON and record a partial graph on incomplete rollback."""
        payload = dict(report._asdict())
        if extra:
            payload.update(extra)
        payload[cs.KEY_VERDICT] = report.verdict._asdict() if report.verdict else None
        payload_error = marker_error
        if report.graph_incomplete:
            self._live_updater = None
            self._invalidate_graph_for(project_name)
            payload_error = (
                self._require_marker(project_name, writing=True) or payload_error
            )
        if payload_error is not None:
            payload[cs.DICT_KEY_ERROR] = payload_error
        return payload

    async def rename(
        self,
        qualified_name: str,
        new_name: str,
        allow_heuristic: bool | Literal["unique_name"] = False,
        dry_run: bool = False,
        project: str | None = None,
        allow_external_override: bool = False,
        include_details: bool | None = None,
    ) -> object:
        # The graph read and the edit share the ingestor lock (taken by
        # `_graph_query`): a rebuild landing between planning and writing
        # would rewrite stale sites.
        return await self._graph_query(
            cs.MCPToolName.RENAME,
            project,
            lambda name: rename_receipt(
                self._run_rename(
                    name,
                    qualified_name,
                    new_name,
                    allow_heuristic,
                    dry_run,
                    allow_external_override,
                ),
                dry_run=dry_run,
                include_details=include_details,
            ),
        )

    def _retained_updater_for(self, project_name: str) -> GraphUpdater | None:
        """The warm updater a rename re-ingests through, if this project has one.

        Without one the rename hydrates a cold updater, which marks the
        project before it builds (`_hydrate_reingest_updater`).
        """
        retained = self._live_updater
        if retained is None or retained.project_name != project_name:
            return None
        return retained

    def _rename_reingest_updater(
        self, project_name: str, purged: list[int | None] | None = None
    ) -> GraphUpdater:
        """The updater the rename re-ingests through, refusing a partial graph.

        A retained updater for THIS project is reused as-is: it is warm, and
        the guarded callback does its own marking. Otherwise hydrate through
        the marker-reading helper, never a flag-only one -- `_updater_for_
        reingest` was deleted under #1783 precisely because its guard reads
        `_graph_incomplete` alone, which dies with the process, so a fresh
        registry after a crash hydrated from a graph a previous run left
        partial (#1679).

        The reuse therefore has to carry the same refusal itself. Skipping it
        re-created that very defect on this path: `_require_marker` WRITES a
        marker and never reads one, and `_hydrate_reingest_updater` is the
        only place `_persisted_incomplete` is consulted, so a warm updater
        re-ingested over a graph a PEER REGISTRY left partial -- identical
        incomplete state giving opposite outcomes purely on whether an updater
        happened to be warm. Two registries per project is a real
        configuration (#1709), and RENAME sits outside `_READS_THE_GRAPH`, so
        the read guard does not cover it either (greptile-local, PR #1547).

        Split out of `_guarded_rename_reingest` to keep it under the
        cognitive-complexity limit; choosing the updater and refusing over a
        partial graph is one decision, and wrapping the call is another.
        """
        retained = self._retained_updater_for(project_name)
        if retained is None:
            return self._hydrate_reingest_updater(project_name, purged)
        # Recovery FIRST, then the latch: reading the latch before
        # `_persisted_incomplete` can clear a stranded recoverable marker left
        # this path refusing a rename the cold path allows.
        persisted_incomplete = self._recover_then_persisted_incomplete(project_name)
        latched_here = self._graph_incomplete and self._incomplete_project in (
            None,
            project_name,
        )
        if latched_here or persisted_incomplete:
            raise ValueError(
                cs.MCP_REINGEST_AFTER_FAILED_RUN.format(project=project_name)
            )
        return retained

    def _guarded_rename_reingest(
        self,
        project_name: str,
        clear_errors: list[str] | None = None,
        purged: list[int | None] | None = None,
        *,
        defer_clear: bool = False,
    ) -> Callable[[list[str]], ReingestReport] | None:
        """The rename's re-ingest callback, behind the incomplete-run marker.

        Returns None when the project has no graph to measure against.

        The callback was previously passed RAW, so a process death part way
        through it left a partial graph that a restarted server treated as
        complete -- the exact failure the marker exists to prevent, on the one
        path that did not use it (Greptile, PR #1547). Same shape as
        `_reingest_sync`: mark before the first write, clear after, and refuse
        rather than start if the marker cannot be written.

        `writing=False` at the mark, because the updater's prologue is
        read-only; `before_write` advances the phase at the exact point the
        first delete is about to be issued.

        A clear that fails is appended to `clear_errors`, so the rename
        reports it rather than reading as a clean success (CodeRabbit, PR
        #2900). A hydration's purge count goes to `purged`.
        """
        if (
            self._live_updater is None
            and project_name not in self.ingestor.list_projects()
        ):
            return None
        updater = self._rename_reingest_updater(project_name, purged)

        def guarded(paths: list[str]) -> ReingestReport:
            if (
                refusal := self._require_marker(project_name, writing=defer_clear)
            ) is not None:
                raise RuntimeError(refusal)
            try:
                report = updater.reingest(
                    paths,
                    before_write=lambda: self._begin_writing_or_refuse(project_name),
                )
            except Exception as exc:
                self._drop_outdated_updater(exc)
                # Classified exactly as `_reingest_sync` does, which is what
                # "same shape" above is supposed to mean. Clearing in a
                # blanket `finally` was the bug: the rename recovers this
                # signal only on the ROLLBACK path, where the report carries
                # `graph_incomplete` and `_run_rename` re-marks durably. The
                # INITIAL postcondition re-ingest fails inside `measure()`,
                # which returns `verdict=None` and sets no such flag, so a
                # mutating failure there dropped the durable marker, raised
                # nothing, and returned `applied` over a possibly-partial
                # graph (found by a peer review session, PR #1547).
                if self._reingest_mutated(updater, exc):
                    # The marker STAYS: the graph may be partial and it is the
                    # only record that survives this process. The retained
                    # updater goes because it describes a graph that is gone,
                    # and the healing licence is revoked for the same reason
                    # as the rollback site -- an earlier failed clear does not
                    # explain damage this call just did.
                    self._live_updater = None
                    self._invalidate_graph_for(project_name)
                    self._flag_from_failed_clear = None
                elif not defer_clear:
                    # Nothing was written, so the marker this call created is
                    # a lie about a run that changed nothing: leaving it up
                    # would refuse every later run for a failure already
                    # reported. This direction is not a nicety -- an earlier
                    # round of this PR shipped a marker with no expressible
                    # exit and refused every later run for the process
                    # lifetime, which was worse than the leak it replaced.
                    record_clear()
                raise
            if not defer_clear:
                record_clear()
            return report

        def record_clear() -> None:
            stuck = self._require_marker_cleared(project_name)
            if stuck is not None and clear_errors is not None:
                clear_errors.append(stuck)

        return guarded

    def _run_rename(
        self,
        project_name: str,
        qualified_name: str,
        new_name: str,
        allow_heuristic: bool | Literal["unique_name"],
        dry_run: bool,
        allow_external_override: bool = False,
    ) -> object:
        from codebase_rag.editing.rename import RenameRefused, rename, sites_for

        # The selected project's relative paths are meaningful only under
        # the root it was indexed from; another project's paths must not be
        # edited beneath this server's repository (issue #1542).
        root = graph_query.source_root_for(
            self.ingestor.fetch_all, project_name, Path(self.project_root)
        )
        if root is None:
            return {
                cs.DICT_KEY_ERROR: cs.RENAME_WRONG_ROOT.format(project=project_name)
            }
        # Hydrating a cold updater puts this run's marker down before the
        # rename knows whether it will re-ingest at all, and only the
        # re-ingest callback clears it. A preview or a refusal never calls
        # it, so the marker outlived the call and every graph tool refused
        # the project as incomplete, for good (issue #2801). Hydration stays
        # up front: it is what refuses a rename over a partial graph, or one
        # whose marker cannot be written, before any file changes.
        hydrates = self._retained_updater_for(project_name) is None
        guarded: Callable[[list[str]], ReingestReport] | None = None
        reingested: list[list[str]] = []
        clear_errors: list[str] = []
        # What hydration's constraint migration purged. Counted, not probed
        # beforehand: with a legacy constraint in force it removes every
        # Folder/File two projects own, which no probe sees for projects over
        # one root (CodeRabbit, PR #2900).
        hydration_purged: list[int | None] = []
        # None until the rename says what it left on disk: an exception out
        # of a commit can leave a written file behind when its restore fails
        # too (CodeRabbit, PR #2900), so only a returned report or a refusal,
        # raised before any edit, settles it. A preview stages in memory and
        # never commits, so it leaves nothing whatever it raises; a failed
        # preview keeping the marker would refuse a healthy project (Greptile,
        # PR #2900).
        edits_remain: bool | None = False if dry_run else None
        marker_error: str | None = None
        refusal: RenameRefused | None = None
        try:
            # The applied rename is held to its postcondition contract through
            # the scoped re-ingest (issue #1531); a project that is not indexed
            # has no graph to measure against and skips it.
            # The selected project was verified to be indexed from this
            # root above, and the guarded callback rejects a cached updater
            # built for a different project, so the delta is measured under
            # the same name the re-ingest writes.
            guarded = self._guarded_rename_reingest(
                project_name, clear_errors, hydration_purged
            )
            reingest = None if guarded is None else _recording(guarded, reingested)
            report = rename(
                root,
                self.ingestor.fetch_all,
                project_name,
                qualified_name,
                new_name,
                allow_heuristic=allow_heuristic is True,
                dry_run=dry_run,
                reingest=reingest,
                allow_unique_heuristic=allow_heuristic == cs.HeuristicKind.UNIQUE_NAME,
                heuristic_opt_in=cs.MCPParamName.ALLOW_HEURISTIC,
                allow_external_override=allow_external_override,
            )
            edits_remain = report.applied
        except RenameRefused as refused:
            refusal = refused
            edits_remain = False
        finally:
            # The callback, once called, settles the marker itself (cleared,
            # or kept over a graph it may have written). Uncalled, nothing
            # touched the graph after hydration, so the run is complete -- if
            # hydration purged nothing and no edit is left on disk. A rename
            # that committed its edits but never re-ingested (its graph read
            # failed) leaves a graph behind the tree, and the marker stays
            # rather than coming off until the re-mark below (CodeRabbit, PR
            # #2900). A failed clear raises the in-process flag and is
            # reported in the result, never dropped.
            if (
                hydrates
                and guarded is not None
                and not reingested
                and hydration_purged == [0]
                and edits_remain is False
            ):
                marker_error = self._require_marker_cleared(project_name)
        if marker_error is None and clear_errors:
            marker_error = clear_errors[-1]
        if refusal is not None:
            return {
                cs.DICT_KEY_ERROR: " ".join(
                    part for part in (str(refusal), marker_error) if part
                ),
                cs.KEY_AMBIGUOUS: sites_for(refusal.ambiguous),
                cs.KEY_UNLOCATABLE: list(refusal.unlocatable),
                cs.KEY_UNPLANNED: sites_for(refusal.unplanned),
            }
        payload_marker_error: str | None = marker_error
        if getattr(report, "graph_incomplete", False):
            # The rollback's re-ingest failed: the same invalidation the
            # scoped re-ingest applies, so no later call reuses a partial graph.
            self._live_updater = None
            # Narrows to this project only when nothing broader holds the
            # flag, and revokes any healing licence: the rollback's damage
            # is new, so no earlier failed clear explains it.
            self._invalidate_graph_for(project_name)
            # ...and DURABLY, because that flag dies with this process while
            # the half-restored graph does not. A fresh registry would see a
            # project that looks whole, serve reads from it and hydrate a
            # scoped updater from the partial graph (Greptile, PR #1547).
            # `writing=True`: the failed re-ingest had already begun mutating.
            payload_marker_error = self._require_marker(project_name, writing=True)
        payload = dict(report._asdict())
        payload[cs.KEY_SITES] = sites_for(report.sites)
        payload[cs.KEY_AMBIGUOUS] = sites_for(report.ambiguous)
        payload[cs.KEY_UNPLANNED] = sites_for(report.unplanned)
        payload["verdict"] = report.verdict._asdict() if report.verdict else None
        if payload_marker_error is not None:
            # The graph is partial AND the record of it could not be written.
            # Reported, never swallowed: this needs operational recovery and
            # a restarted process cannot infer it.
            payload[cs.DICT_KEY_ERROR] = payload_marker_error
        return payload

    async def change_signature(
        self,
        qualified_name: str,
        new_params: list[str],
        mapping: dict[str, str] | None = None,
        allow_heuristic: bool = False,
        dry_run: bool = False,
        project: str | None = None,
        body_replacements: dict[str, str] | None = None,
        include_details: bool | None = None,
    ) -> object:
        # Under the ingestor lock for the same reason as `rename`: a rebuild
        # landing between planning and writing would rewrite stale sites.
        return await self._graph_query(
            cs.MCPToolName.CHANGE_SIGNATURE,
            project,
            lambda name: self._run_change_signature(
                name,
                qualified_name,
                new_params,
                mapping,
                allow_heuristic,
                dry_run,
                body_replacements,
                include_details,
            ),
        )

    @dataclass(slots=True)
    class _ReingestSession:
        hydrated: bool
        pre_marked: bool
        hydration_purged: list[int | None]
        defer_clear: bool
        ran: bool = False
        succeeded: bool = False
        last_succeeded: bool = False

    @staticmethod
    def _check_reingest_accounted(
        paths: list[str], report: ReingestReport, *, prior_succeeded: bool
    ) -> None:
        if not isinstance(report, ReingestReport):
            return
        expected = {Path(p).as_posix() for p in paths}
        accounted = set(report.reparsed) | set(report.removed)
        missing = sorted(expected - accounted)
        if not missing:
            return
        from codebase_rag.editing.crud_shared import ReingestSkippedError

        msg = cs.CRUD_REINGEST_SKIPPED.format(paths=", ".join(missing))
        pre_write = (
            not prior_succeeded
            and not report.reparsed
            and not report.affected
            and not report.removed
        )
        raise ReingestSkippedError(msg, pre_write=pre_write)

    def _release_signature_marker(
        self,
        project_name: str,
        state: "_ReingestSession",
        edits_remain: bool | None,
        graph_incomplete: bool | None,
    ) -> str | None:
        if state.hydrated and any(
            isinstance(count, int) and count > 0 for count in state.hydration_purged
        ):
            self._live_updater = None
            self._invalidate_graph_for(project_name)
            return (
                cs.MCP_HYDRATION_PURGED_INCOMPLETE.format(project=project_name)
                if edits_remain
                else None
            )
        if not state.ran:
            if (state.hydrated or state.pre_marked) and edits_remain is False:
                return self._require_marker_cleared(project_name)
            return None
        if not state.defer_clear or graph_incomplete is not False:
            return None
        if state.last_succeeded:
            return self._require_marker_cleared(project_name)
        if self._graph_incomplete and self._incomplete_project in (None, project_name):
            return None
        return self._require_marker_cleared(project_name)

    def _signature_reingest(
        self,
        project_name: str,
        clear_errors: list[str] | None = None,
        *,
        defer_clear: bool = False,
    ) -> tuple[
        Callable[[list[str]], ReingestReport] | None,
        Callable[..., str | None],
    ]:
        """The guarded re-ingest callback for an applied edit, and a release to
        run once the edit returns.

        Built before planning, as for `rename`, so a graph left partial by an
        earlier run refuses the edit before any file is written. Hydrating
        a cold updater marks the project mid-update, and only the callback
        clears that mark; an edit refused before it re-ingests (a bad
        parameter list, an unmapped hierarchy) would otherwise leave the
        project marked and every later read refusing. The release clears the
        mark this call made only when the callback never ran, hydration purged
        zero legacy Folder/File structure, and no edit remains on disk. When
        `defer_clear` is set, the callback keeps `:IncompleteRun` down across
        any postcondition rollback re-ingest and `release` clears it once the
        final outcome settles with `graph_incomplete=False`.
        """
        before = self._live_updater
        hydration_purged: list[int | None] = []
        guarded = self._guarded_rename_reingest(
            project_name,
            clear_errors,
            hydration_purged,
            defer_clear=defer_clear,
        )
        if guarded is None:
            return None, lambda *_args, **_kwargs: None
        hydrated = self._live_updater is not before
        pre_marked = False
        if defer_clear:
            if (
                refusal := self._require_marker(project_name, writing=True)
            ) is not None:
                if clear_errors is not None:
                    clear_errors.append(refusal)
                return None, lambda *_args, **_kwargs: None
            pre_marked = True
        state = self._ReingestSession(
            hydrated=hydrated,
            pre_marked=pre_marked,
            hydration_purged=hydration_purged,
            defer_clear=defer_clear,
        )

        def reingest(paths: list[str]) -> ReingestReport:
            state.ran = True
            state.last_succeeded = False
            report = guarded(paths)
            self._check_reingest_accounted(
                paths, report, prior_succeeded=state.succeeded
            )
            state.succeeded = True
            state.last_succeeded = True
            return report

        def release(
            edits_remain: bool | None = False,
            *,
            graph_incomplete: bool | None = None,
        ) -> str | None:
            return self._release_signature_marker(
                project_name, state, edits_remain, graph_incomplete
            )

        return reingest, release

    def _resolve_signature_target(
        self, project_name: str, qualified_name: str
    ) -> tuple[str | None, object | None]:
        if qualified_name.startswith(project_name + cs.SEPARATOR_DOT):
            return qualified_name, None
        matches = graph_query.resolve_one(
            self.ingestor.fetch_all, project_name, qualified_name
        )
        if not isinstance(matches, list):
            return None, matches
        if len(matches) > 1:
            return None, {
                cs.DICT_KEY_ERROR: (
                    f"Signature target {qualified_name!r} is ambiguous: "
                    + ", ".join(matches[:8])
                )
            }
        return (matches[0] if matches else qualified_name), None

    def _run_change_signature(
        self,
        project_name: str,
        qualified_name: str,
        new_params: list[str],
        mapping: dict[str, str] | None,
        allow_heuristic: bool,
        dry_run: bool,
        body_replacements: dict[str, str] | None = None,
        include_details: bool | None = None,
    ) -> object:
        from codebase_rag.editing.signature import change_signature
        from codebase_rag.editing.signature_spec import (
            SignatureRefused,
            sites_for,
            unmapped_for,
        )
        from codebase_rag.mcp.signature_receipt import signature_receipt

        resolved_qn = qualified_name

        def resolve_target() -> object | None:
            nonlocal resolved_qn
            resolved, target_err = self._resolve_signature_target(
                project_name, qualified_name
            )
            if target_err is not None or resolved is None:
                return target_err
            resolved_qn = resolved
            return None

        extra_kwargs = (
            {"body_replacements": body_replacements} if body_replacements else {}
        )
        try:
            report, err = self._run_guarded_edit(
                project_name,
                dry_run,
                lambda root, reingest: change_signature(
                    root,
                    self.ingestor.fetch_all,
                    project_name,
                    resolved_qn,
                    new_params,
                    mapping,
                    allow_heuristic=allow_heuristic,
                    dry_run=dry_run,
                    reingest=reingest,
                    allow_sensitive=settings.ALLOW_SENSITIVE_WRITES,
                    allow_sensitive_reads=settings.ALLOW_SENSITIVE_READS,
                    **extra_kwargs,
                ),
                before_reingest=resolve_target,
            )
        except SignatureRefused as refused:
            return {cs.DICT_KEY_ERROR: str(refused)}
        if err is not None or report is None:
            return err
        payload = self._edit_payload(
            project_name,
            report,
            extra={
                cs.KEY_SITES: sites_for(report.sites),
                cs.KEY_UNMAPPED: unmapped_for(report.unmapped),
            },
        )
        return signature_receipt(
            payload, dry_run=dry_run, include_details=include_details
        )

    async def get_code_snippet(self, qualified_name: str) -> CodeSnippetResultDict:
        logger.info(lg.MCP_GET_CODE_SNIPPET.format(name=qualified_name))
        try:
            # Serialise against index/update, which delete and rebuild the
            # graph under this lock; an interleaved read mixes generations.
            # The guard is inside the lock so an update cannot land between
            # the check and the read (Greptile, PR #1547).
            async with self._ingestor_lock:
                project_name = derive_project_name(Path(self.project_root))
                if refusal := await _run_in_thread(
                    self._incomplete_refusal,
                    project_name,
                    cs.MCPToolName.GET_CODE_SNIPPET,
                ):
                    return CodeSnippetResultDict(
                        error=refusal, found=False, error_message=refusal
                    )
                if self.workspace is not None:
                    ws_refusal = await _run_in_thread(
                        self._workspace_source_refusal, qualified_name
                    )
                    if ws_refusal is not None:
                        return CodeSnippetResultDict(
                            error=ws_refusal, found=False, error_message=ws_refusal
                        )
                snippet = await self.code_retriever.find_code_snippet(qualified_name)
                result: CodeSnippetResultDict | None = snippet.model_dump()
                if result is None:
                    return CodeSnippetResultDict(
                        error=te.MCP_TOOL_RETURNED_NONE,
                        found=False,
                        error_message=te.MCP_INVALID_RESPONSE,
                    )
                if result.get(cs.MCP_KEY_FOUND) is False:
                    # No snippet is a refusal, worded as `callers` words an
                    # unknown name when the graph has none (issue #3244).
                    unknown = await _run_in_thread(
                        self._unknown_target_error, project_name, qualified_name
                    )
                    result[cs.DICT_KEY_ERROR] = (
                        unknown
                        or result.get(cs.MCP_KEY_ERROR_MESSAGE)
                        or te.CODE_ENTITY_NOT_FOUND
                    )
            return result
        except Exception as e:
            logger.error(lg.MCP_ERROR_CODE_SNIPPET.format(error=e))
            return CodeSnippetResultDict(
                error=str(e),
                found=False,
                error_message=str(e),
            )

    def _canonical_target(self, file_path: str) -> tuple[Path, str] | None:
        """Resolve `file_path` once inside the pinned root and return `(canonical, rel)`."""
        try:
            canonical = self.project_files.resolve_path(file_path)
            rel = canonical.relative_to(self.project_files.root).as_posix()
        except (ValueError, RuntimeError, OSError):
            return None
        return canonical, rel

    def _strict_base_source(
        self,
        file_path: str,
        *,
        target: tuple[Path, str] | None = None,
    ) -> dict[str, bytes | None]:
        """Snapshot `file_path` strictly before mutating it for undo history.

        Unlike `_base_sources`, an existing file that cannot be read raises
        before any write runs rather than being treated as absent (`None`).
        """
        resolved = target if target is not None else self._canonical_target(file_path)
        if resolved is None:
            return {}
        canonical, rel = resolved
        try:
            return {rel: self.project_files.read_bytes(canonical, resolve=False)}
        except FileNotFoundError:
            return {rel: None}
        except IsADirectoryError as exc:
            raise OSError(cs.FILE_OP_IS_DIR.format(path=rel)) from exc

    def _surgical_replace_and_record(
        self, file_path: str, target_code: str, replacement_code: str
    ) -> tuple[dict[str, bytes | None], str]:
        from codebase_rag.editing.transaction import repo_write_lock

        self.project_files.verify_root_unchanged()
        root = self.project_files.root
        with repo_write_lock(root):
            self.project_files.verify_root_unchanged()
            target = self._canonical_target(file_path)
            bases = self._strict_base_source(file_path, target=target)
            edit_path = target[1] if target is not None else file_path
            edit_result = self.file_editor.apply_code_block(
                edit_path, target_code, replacement_code
            )
            if not edit_result.success:
                return bases, te.ToolFailure(
                    edit_result.error_message
                    or cs.MSG_SURGICAL_FAILED.format(path=file_path)
                )
            if target is not None:
                self._record_external_write(target[0], target[1], bases)
            self._last_surgical_bases = bases
            self._last_surgical_committed = True
            return bases, cs.MSG_SURGICAL_SUCCESS.format(path=file_path)

    async def surgical_replace_code(
        self, file_path: str, target_code: str, replacement_code: str
    ) -> str:
        logger.info(lg.MCP_SURGICAL_REPLACE.format(path=file_path))
        if refused := self._sensitive_write_refused(file_path):
            return refused
        try:
            async with self._ingestor_lock, self._refuse_unrefreshed_on_cancel():
                self._last_surgical_bases = None
                self._last_surgical_committed = False
                try:
                    bases, outcome = await _run_in_thread(
                        self._surgical_replace_and_record,
                        file_path,
                        target_code,
                        replacement_code,
                    )
                except asyncio.CancelledError:
                    if self._last_surgical_committed:
                        bases = self._last_surgical_bases
                        delta_paths = list(bases) if bases else [file_path]
                        with anyio.CancelScope(shield=True):
                            await _run_in_thread(self._write_delta, delta_paths, bases)
                    raise
                finally:
                    self._last_surgical_bases = None
                    self._last_surgical_committed = False
                if isinstance(outcome, te.ToolFailure):
                    return outcome
                delta_paths = list(bases) if bases else [file_path]
                lead, delta = await _run_in_thread(
                    self._write_delta, delta_paths, bases
                )
                return lead + str(outcome) + delta
        except Exception as e:
            logger.error(lg.MCP_ERROR_REPLACE.format(error=e))
            return te.failure(e)

    async def read_file(
        self,
        file_path: str,
        offset: int | None = None,
        limit: int | None = None,
        project: str | None = None,
    ) -> str:
        logger.info(lg.MCP_READ_FILE.format(path=file_path, offset=offset, limit=limit))
        if offset is not None and offset < cs.MCP_READ_OFFSET_MINIMUM:
            return te.failure(cs.MCP_READ_OFFSET_NEGATIVE.format(offset=offset))
        if limit is not None and limit < cs.MCP_READ_LIMIT_MINIMUM:
            return te.failure(cs.MCP_READ_LIMIT_NOT_POSITIVE.format(limit=limit))
        target_root, root_error = self._resolve_read_root(project)
        if root_error is not None or target_root is None:
            return te.failure(root_error or "")
        # Compare configured paths without resolving so replacing the
        # initialized project root with a symlink cannot trigger re-pinning
        # a fresh reader to the replacement destination.
        configured_root = Path(self.project_root)
        same_root = target_root in (configured_root, self.project_files.root) or (
            os.path.normpath(os.path.abspath(target_root))
            == os.path.normpath(os.path.abspath(configured_root))
        )
        reader: FileReader | None = None
        try:
            if same_root:
                reader = self.file_reader
            else:
                self.project_files.verify_root_unchanged()
                reader = FileReader(project_root=str(target_root))
            if not settings.ALLOW_SENSITIVE_READS and reader.is_sensitive(file_path):
                return te.failure(cs.MCP_READ_SENSITIVE_REFUSED.format(path=file_path))
            return await _read_file_body(reader, file_path, offset, limit)
        except Exception as e:
            logger.error(lg.MCP_ERROR_READ.format(error=e))
            return te.failure(e)
        finally:
            if reader is not None and not same_root:
                reader.files.close()

    def _sensitive_write_refused(self, file_path: str) -> te.ToolFailure | None:
        if settings.ALLOW_SENSITIVE_WRITES or not self.file_reader.is_sensitive(
            file_path
        ):
            return None
        return te.failure(cs.MCP_WRITE_SENSITIVE_REFUSED.format(path=file_path))

    def _write_file_and_record(
        self, file_path: str, content: str
    ) -> tuple[dict[str, bytes | None], te.ToolFailure | None]:
        from codebase_rag.editing.transaction import repo_write_lock

        self.project_files.verify_root_unchanged()
        root = self.project_files.root
        with repo_write_lock(root):
            self.project_files.verify_root_unchanged()
            target = self._canonical_target(file_path)
            bases = self._strict_base_source(file_path, target=target)
            if target is not None:
                result = self.file_writer._write_validated(target[0], content)
            else:
                result = self.file_writer.create_file_sync(file_path, content)
            if not result.success:
                return bases, te.failure(result.error_message)
            if target is not None:
                self._record_external_write(target[0], target[1], bases)
            return bases, None

    def _write_file_and_delta(self, file_path: str, content: str) -> str:
        bases, err = self._write_file_and_record(file_path, content)
        if err is not None:
            return err
        delta_paths = list(bases) if bases else [file_path]
        lead, delta = self._write_delta(delta_paths, bases)
        return lead + cs.MCP_WRITE_SUCCESS.format(path=file_path) + delta

    async def write_file(self, file_path: str, content: str) -> str:
        logger.info(lg.MCP_WRITE_FILE.format(path=file_path))
        if refused := self._sensitive_write_refused(file_path):
            return refused
        try:
            async with self._ingestor_lock, self._refuse_unrefreshed_on_cancel():
                return await _run_in_thread(
                    self._write_file_and_delta, file_path, content
                )
        except Exception as e:
            logger.error(lg.MCP_ERROR_WRITE.format(error=e))
            return te.failure(e)

    def _edited_project(self, root: Path) -> str | None:
        """The project an edit in `root` is recorded under, for its undo."""
        if self.workspace is not None:
            return self._workspace_default_project()
        return self._resolve_delta_target(root, None)[0]

    def _record_external_write(
        self, canonical: Path, rel: str, bases: dict[str, bytes | None]
    ) -> None:
        """Record a locked write_file / surgical_replace_code in edit history,
        or put the file back: an edit without a history entry has no undo."""
        from codebase_rag.editing.transaction import record_file_mutation

        root = self.project_files.root
        if rel not in bases:
            return
        before = bases.get(rel)
        try:
            after = self._written_bytes(canonical)
            if after is None or before == after:
                return
            recorded_project = self._edited_project(root)
            self.project_files.verify_root_unchanged()
            record_file_mutation(
                root, rel, before, after, _lock=False, project=recorded_project
            )
        except Exception:
            if before is None:
                self.project_files.unlink(canonical, missing_ok=True, resolve=False)
            else:
                self.project_files.write_bytes(
                    canonical, before, create=True, resolve=False
                )
            raise

    def _written_bytes(self, canonical: Path) -> bytes | None:
        """What an edit left at `canonical`; None where no file is."""
        try:
            return self.project_files.read_bytes(canonical, resolve=False)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            return None

    async def author_markdown(
        self, **options: Unpack[markdown_authoring.AuthorOptions]
    ) -> markdown_authoring.Review:
        request = markdown_authoring.build_request(options)
        async with self._ingestor_lock, self._refuse_unrefreshed_on_cancel():
            return await _run_in_thread(self._author_and_refresh, request)

    def _author_and_refresh(
        self, request: markdown_authoring.Request
    ) -> markdown_authoring.Review:
        """`author`, with the graph brought up to an edit that landed: its
        links would otherwise be answered from the old text (CodeRabbit,
        PR #4295)."""
        review = markdown_authoring.author(
            self.project_files, request, self._edited_project(self.project_files.root)
        )
        if review.get("status") != markdown_authoring.APPLIED:
            return review
        delta, error = self._observe_delta_sync(review["files"])
        review["graph_synced"] = delta is not None
        if delta is not None:
            review["delta"] = delta
        if error is not None:
            review["graph_error"] = error
        return review

    def _rooted_indexed_projects(self, projects: list[str], root: Path) -> list[str]:
        return [
            p
            for p in self._nameable(projects)
            if graph_query.source_root_for(self.ingestor.fetch_all, p, root) is not None
        ]

    def _resolve_unlisted_file_op_project(
        self,
        project: str | None,
        name: str,
        projects: list[str],
        root: Path,
    ) -> tuple[str, bool, str | None]:
        if project is not None:
            return (
                "",
                False,
                te.MCP_PROJECT_NOT_FOUND.format(
                    project_name=name, projects=self._nameable(projects)
                ),
            )
        try:
            matched = self._rooted_indexed_projects(projects, root)
        except Exception as error:  # noqa: BLE001
            return "", False, str(error)
        if len(matched) > 1:
            return (
                "",
                False,
                cs.FILE_OP_AMBIGUOUS_PROJECTS.format(projects=", ".join(matched)),
            )
        if not matched:
            return name, False, None
        return matched[0], True, None

    def _file_op_project_context(
        self, project: str | None, tool: cs.MCPToolName
    ) -> tuple[str, bool, str | None]:
        scoped, scope_error = self._workspace_scope(project)
        if scope_error is not None:
            return "", False, scope_error
        root = Path(self.project_root)
        name = scoped or derive_project_name(root)
        try:
            projects = self.ingestor.list_projects()
        except Exception as error:  # noqa: BLE001
            return "", False, str(error)
        if name not in projects:
            name, indexed, err = self._resolve_unlisted_file_op_project(
                project, name, projects, root
            )
            if err is not None or not indexed:
                return name, False, err
        if refusal := self._incomplete_refusal(name, tool):
            return "", False, refusal
        same_root = (
            graph_query.source_root_for(self.ingestor.fetch_all, name, root) is not None
        )
        if not same_root:
            return "", False, cs.RENAME_WRONG_ROOT.format(project=name)
        return name, True, None

    @staticmethod
    def _redact_lifecycle_diff(root: Path, files: tuple[str, ...], diff: str) -> str:
        """Apply sensitive-read policy to `delete_file` / `move_file` diff output."""
        from codebase_rag.sensitive_paths import is_sensitive_path

        if settings.ALLOW_SENSITIVE_READS or not diff:
            return diff
        sensitive = {rel for rel in files if is_sensitive_path((root / rel).resolve())}
        if not sensitive:
            return diff
        sections = re.split(r"(?=^--- )", diff, flags=re.MULTILINE)
        parts: list[str] = []
        for section in sections:
            if not section:
                continue
            header_lines = section.splitlines()[:2]
            matched = next(
                (
                    rel
                    for rel in sensitive
                    if any(
                        line.startswith((f"--- a/{rel}", f"+++ b/{rel}"))
                        for line in header_lines
                    )
                ),
                None,
            )
            if matched is not None:
                parts.append(cs.MCP_DIFF_SENSITIVE_REDACTED.format(path=matched) + "\n")
            else:
                parts.append(section)
        return "".join(parts)

    def _delete_file_sync(
        self,
        file_path: str,
        force: bool,
        dry_run: bool,
        project: str | None,
    ) -> object:
        from codebase_rag.editing.file_ops import (
            FileOpContext,
            FileOpRefused,
            delete_file,
        )

        name, indexed, scope_error = self._file_op_project_context(
            project, cs.MCPToolName.DELETE_FILE
        )
        if scope_error is not None:
            return {cs.DICT_KEY_ERROR: scope_error}
        root = Path(self.project_root)
        ctx = FileOpContext(
            repo_root=root,
            fetch_all=self.ingestor.fetch_all if indexed else None,
            project_name=name if indexed else None,
            allow_sensitive=settings.ALLOW_SENSITIVE_WRITES,
        )
        try:
            report = delete_file(ctx, file_path, force=force, dry_run=dry_run)
        except FileOpRefused as refused:
            return {
                cs.DICT_KEY_ERROR: str(refused),
                cs.KEY_USAGES: list(refused.usages),
            }
        payload = dict(report._asdict())
        payload["diff"] = self._redact_lifecycle_diff(
            root.resolve(), report.files, report.diff
        )
        if report.applied and indexed:
            delta, sync_error = self._observe_delta_sync(
                list(report.files), project_name=name
            )
            payload[cs.KEY_DELTA] = delta
            if sync_error is not None:
                payload[cs.DICT_KEY_ERROR] = sync_error
        return payload

    async def delete_file(
        self,
        file_path: str,
        force: bool = False,
        dry_run: bool = False,
        project: str | None = None,
    ) -> object:
        async with self._ingestor_lock, self._refuse_unrefreshed_on_cancel():
            return await _run_in_thread(
                self._delete_file_sync, file_path, force, dry_run, project
            )

    def _move_file_sync(
        self,
        source_path: str,
        dest_path: str,
        overwrite: bool,
        rewrite_imports: bool,
        dry_run: bool,
        project: str | None,
    ) -> object:
        from codebase_rag.editing.file_ops import (
            FileOpContext,
            FileOpRefused,
            move_file,
        )

        name, indexed, scope_error = self._file_op_project_context(
            project, cs.MCPToolName.MOVE_FILE
        )
        if scope_error is not None:
            return {cs.DICT_KEY_ERROR: scope_error}
        root = Path(self.project_root)
        ctx = FileOpContext(
            repo_root=root,
            fetch_all=self.ingestor.fetch_all if indexed else None,
            project_name=name if indexed else None,
            allow_sensitive=settings.ALLOW_SENSITIVE_WRITES,
        )
        try:
            report = move_file(
                ctx,
                source_path,
                dest_path,
                overwrite=overwrite,
                rewrite_imports=rewrite_imports,
                dry_run=dry_run,
            )
        except FileOpRefused as refused:
            return {cs.DICT_KEY_ERROR: str(refused)}
        payload = dict(report._asdict())
        payload["diff"] = self._redact_lifecycle_diff(
            root.resolve(), report.files, report.diff
        )
        if report.applied and indexed:
            delta, sync_error = self._observe_delta_sync(
                list(report.files), project_name=name
            )
            payload[cs.KEY_DELTA] = delta
            if sync_error is not None:
                payload[cs.DICT_KEY_ERROR] = sync_error
        return payload

    async def move_file(
        self,
        source_path: str,
        dest_path: str,
        overwrite: bool = False,
        rewrite_imports: bool = True,
        dry_run: bool = False,
        project: str | None = None,
    ) -> object:
        async with self._ingestor_lock, self._refuse_unrefreshed_on_cancel():
            return await _run_in_thread(
                self._move_file_sync,
                source_path,
                dest_path,
                overwrite,
                rewrite_imports,
                dry_run,
                project,
            )

    async def edits_show(self, count: int = 5, include_diff: bool = False) -> object:
        if count < 1:
            return {cs.DICT_KEY_ERROR: cs.MCP_EDITS_COUNT_INVALID.format(count=count)}
        return await _run_in_thread(self._edits_show_sync, count, include_diff)

    def _safe_entry_diff(self, root: Path, entry: dict) -> str:
        """Render a history entry's diff, redacting sensitive files when denied."""
        from codebase_rag.editing.transaction import entry_files, unified_diff
        from codebase_rag.sensitive_paths import is_sensitive_path

        parts: list[str] = []
        for staged in entry_files(entry):
            candidate = (root / staged.path).resolve()
            if not settings.ALLOW_SENSITIVE_READS and is_sensitive_path(candidate):
                parts.append(
                    cs.MCP_DIFF_SENSITIVE_REDACTED.format(path=staged.path) + "\n"
                )
            else:
                parts.append(unified_diff(staged))
        return "".join(parts)

    def _edits_show_sync(self, count: int, include_diff: bool) -> object:
        from codebase_rag.editing.transaction import (
            entry_interrupted,
            entry_project,
            load_history,
        )

        root = Path(self.project_root).resolve()
        entries = load_history(root)
        selected = list(reversed(entries[-count:]))
        items = []
        for entry in selected:
            verification = entry.get(cs.EDIT_KEY_VERIFICATION, {})
            item = {
                cs.EDIT_KEY_ID: entry.get(cs.EDIT_KEY_ID, ""),
                cs.EDIT_KEY_AT: entry.get(cs.EDIT_KEY_AT, ""),
                cs.EDIT_KEY_FILES: [
                    staged.get(cs.KEY_PATH, "")
                    for staged in entry.get(cs.EDIT_KEY_FILES, [])
                ],
                cs.EDIT_KEY_OK: verification.get(cs.EDIT_KEY_OK, True),
                cs.EDIT_KEY_MESSAGE: verification.get(cs.EDIT_KEY_MESSAGE, ""),
            }
            if recorded_project := entry_project(entry):
                item[cs.EDIT_KEY_PROJECT] = recorded_project
            if entry_interrupted(entry):
                item[cs.EDIT_KEY_INTERRUPTED] = True
            if include_diff:
                item["diff"] = self._safe_entry_diff(root, entry)
            items.append(item)
        return {
            "count": len(items),
            "total": len(entries),
            cs.KEY_TRANSACTIONS: items,
        }

    async def edits_undo(self, count: int = 1, project: str | None = None) -> object:
        if count < 1:
            return {cs.DICT_KEY_ERROR: cs.MCP_EDITS_COUNT_INVALID.format(count=count)}
        async with self._ingestor_lock, self._refuse_unrefreshed_on_cancel():
            return await _run_in_thread(self._edits_undo_sync, count, project)

    def _validate_undo_graph_target(
        self, root: Path, name: str, *, explicit: bool
    ) -> tuple[bool, str | None]:
        """Confirm `name` is indexed and belongs to `root` before syncing it.

        Returns `(should_sync, error)`. An unindexed checkout when `project`
        was omitted skips graph sync cleanly (`(False, None)`) so disk undo is
        not misreported as a failed tool call.
        """
        try:
            projects = self.ingestor.list_projects()
        except Exception as error:  # noqa: BLE001
            return False, str(error)
        if name not in projects:
            if not explicit:
                return False, None
            return False, cs.CHECK_NOT_INDEXED.format(project=name)
        try:
            source_root = graph_query.source_root_for(
                self.ingestor.fetch_all, name, root
            )
        except Exception as error:  # noqa: BLE001
            return False, str(error)
        if source_root is None:
            return False, cs.RENAME_WRONG_ROOT.format(project=name)
        return True, None

    def _undo_target_belongs_elsewhere(self, root: Path, name: str) -> str | None:
        """Refuse up front only when the graph confirms `name` belongs to another checkout."""
        try:
            if name not in self.ingestor.list_projects():
                return None
            if graph_query.source_root_for(self.ingestor.fetch_all, name, root) is None:
                return cs.RENAME_WRONG_ROOT.format(project=name)
        except Exception:  # noqa: BLE001
            return None
        return None

    def _sync_undone_files(
        self, root: Path, name: str, restored_sorted: list[str], *, explicit: bool
    ) -> tuple[sd.StructuralDelta | None, bool, str | None]:
        if not restored_sorted:
            return None, False, None
        should_sync, sync_error = self._validate_undo_graph_target(
            root, name, explicit=explicit
        )
        delta: sd.StructuralDelta | None = None
        if should_sync and sync_error is None:
            delta, sync_error = self._observe_delta_sync(
                restored_sorted, project_name=name
            )
        return delta, delta is not None and sync_error is None, sync_error

    def _resolve_undo_sync_project(
        self, explicit: str | None, recorded: str | None, default_name: str
    ) -> str:
        if explicit is not None:
            return explicit
        if recorded is None:
            return default_name
        if self.workspace is not None:
            scoped, scope_error = self._workspace_scope(recorded)
            return scoped if scope_error is None and scoped else default_name
        return recorded

    def _sync_undone_by_project(
        self,
        root: Path,
        restored_by_project: dict[str, set[str]],
        *,
        explicit: bool,
    ) -> tuple[sd.StructuralDelta | None, bool, str | None]:
        if not restored_by_project:
            return None, False, None
        delta: sd.StructuralDelta | None = None
        all_synced = True
        first_error: str | None = None
        for target, paths in restored_by_project.items():
            proj_delta, synced, err = self._sync_undone_files(
                root, target, sorted(paths), explicit=explicit
            )
            if proj_delta is not None:
                delta = proj_delta
            if not synced:
                all_synced = False
            if err is not None and first_error is None:
                first_error = err
        return delta, all_synced, first_error

    def _resolve_undo_context(
        self, project: str | None
    ) -> tuple[Path, str, str | None, str | None]:
        scoped, scope_error = self._workspace_scope(project)
        root = self.project_files.root
        if scope_error is not None:
            return root, "", None, scope_error
        try:
            self.project_files.verify_root_unchanged()
        except OSError as error:
            return root, "", None, str(error)
        default_name = scoped or derive_project_name(root)
        explicit_target = scoped if project is not None else None
        if explicit_target is not None:
            wrong_root = self._undo_target_belongs_elsewhere(root, explicit_target)
            if wrong_root is not None:
                return root, default_name, explicit_target, wrong_root
        return root, default_name, explicit_target, None

    def _edits_undo_sync(self, count: int, project: str | None) -> object:
        from codebase_rag.editing.transaction import (
            TransactionConflict,
            TransactionError,
            undo_steps,
        )

        # Undo operates on disk history, never on graph answers: an incomplete
        # graph or backend outage must NOT prevent reversing a broken edit,
        # while a project proven to belong to another checkout is refused.
        root, default_name, explicit_target, context_error = self._resolve_undo_context(
            project
        )
        if context_error is not None:
            return {cs.DICT_KEY_ERROR: context_error}
        undone = []
        restored: set[str] = set()
        restored_by_project: dict[str, set[str]] = {}
        error_msg: str | None = None
        graph_synced = False
        delta: sd.StructuralDelta | None = None
        restored_sorted: list[str] = []
        try:
            for outcome in undo_steps(root, count):
                item: dict[str, object] = {
                    cs.EDIT_KEY_ID: outcome.transaction_id,
                    "applied": outcome.applied,
                    cs.EDIT_KEY_FILES: list(outcome.files),
                    cs.EDIT_KEY_MESSAGE: outcome.message,
                }
                if outcome.project is not None:
                    item[cs.EDIT_KEY_PROJECT] = outcome.project
                undone.append(item)
                if outcome.applied:
                    target = self._resolve_undo_sync_project(
                        explicit_target, outcome.project, default_name
                    )
                    restored_by_project.setdefault(target, set()).update(outcome.files)
                    restored.update(outcome.files)
                else:
                    error_msg = outcome.message
        except (TransactionConflict, TransactionError, OSError) as error:
            error_msg = str(error)
        finally:
            restored_sorted = sorted(restored)
            delta, graph_synced, sync_error = self._sync_undone_by_project(
                root, restored_by_project, explicit=explicit_target is not None
            )
            if sync_error is not None and error_msg is None:
                error_msg = sync_error
        payload = {
            cs.KEY_UNDONE: undone,
            cs.KEY_RESTORED_FILES: restored_sorted,
            cs.KEY_GRAPH_SYNCED: graph_synced,
            cs.KEY_DELTA: delta,
        }
        if error_msg is not None:
            payload[cs.DICT_KEY_ERROR] = error_msg
        return payload

    async def list_directory(
        self,
        directory_path: str = cs.MCP_DEFAULT_DIRECTORY,
        project: str | None = None,
    ) -> str:
        logger.info(lg.MCP_LIST_DIR.format(path=directory_path))
        target_root, root_error = self._resolve_read_root(project)
        if root_error is not None or target_root is None:
            return te.failure(root_error or "")
        try:
            lister = (
                self.directory_lister
                if target_root.resolve() == Path(self.project_root).resolve()
                else DirectoryLister(project_root=str(target_root))
            )
            return await _run_in_thread(lister.list_directory_contents, directory_path)
        except Exception as e:
            logger.error(lg.MCP_ERROR_LIST_DIR.format(error=e))
            return te.failure(e)

    def get_tool_schemas(self) -> list[MCPToolSchema]:
        return [
            MCPToolSchema(
                name=metadata.name,
                description=metadata.description,
                inputSchema=metadata.input_schema,
            )
            for metadata in self._tools.values()
            if self.serves(metadata.name)
        ]

    def serves(self, name: str) -> bool:
        """Whether this server offers `name`: every tool, or under read-only
        mode only those that never write (issue #3458)."""
        return not settings.MCP_READ_ONLY or name in cs.MCP_READ_ONLY_TOOLS

    def get_tool_handler(self, name: str) -> tuple[MCPHandlerType, bool] | None:
        metadata = self._tools.get(name)
        return None if metadata is None else (metadata.handler, metadata.returns_json)


def tool_annotations(name: str) -> ToolAnnotations:
    """What a client may assume of tool `name` before calling it, so its own
    approval rules can tell `callers` from `wipe_database` (issue #3458).
    Every tool works on this server's graph and files, never the open web."""
    return ToolAnnotations(
        read_only_hint=name in cs.MCP_READ_ONLY_TOOLS,
        destructive_hint=name in cs.MCP_DESTRUCTIVE_TOOLS,
        idempotent_hint=name in cs.MCP_IDEMPOTENT_TOOLS,
        open_world_hint=False,
    )


def create_mcp_tools_registry(
    project_root: str,
    ingestor: MemgraphIngestor,
    workspace: WorkspaceConfig | None = None,
) -> MCPToolsRegistry:
    return MCPToolsRegistry(
        project_root=project_root,
        ingestor=ingestor,
        workspace=workspace,
    )
