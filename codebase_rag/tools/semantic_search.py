from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Protocol

from loguru import logger
from pydantic_ai import Tool

from .. import constants as cs
from .. import exceptions as ex
from .. import logs as ls
from .. import tool_errors as te
from ..cypher_queries import (
    CYPHER_GET_FUNCTION_SOURCE_LOCATION,
    CYPHER_LIST_PROJECTS,
    build_nodes_by_ids_query,
)
from ..source_freshness import changed_since_sync
from ..taint import ReadContentRecord
from ..types_defs import SemanticSearchResult
from ..utils.dependencies import has_semantic_dependencies
from ..utils.path_utils import (
    SourceMiss,
    locate_node_source,
    project_roots_from_rows,
)
from . import tool_descriptions as td

if TYPE_CHECKING:
    from ..services import QueryProtocol


class _EmbeddingSearch(Protocol):
    def __call__(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        project: str | None = None,
    ) -> list[tuple[int, float]]: ...


def semantic_code_search(
    ingestor: QueryProtocol,
    query: str,
    top_k: int = 5,
    project: str | None = None,
) -> list[SemanticSearchResult]:
    """`semantic_matches`, with no matches where the search fails."""
    if not has_semantic_dependencies():
        logger.warning(ex.SEMANTIC_EXTRA)
        return []

    try:
        from ..vector_store import search_embeddings

        return _named_matches(ingestor, query, top_k, project, search_embeddings)
    except Exception as e:
        logger.error(f"Semantic search failed for query '{query}': {e}")
        return []


def semantic_matches(
    ingestor: QueryProtocol,
    query: str,
    top_k: int = 5,
    project: str | None = None,
) -> list[SemanticSearchResult]:
    """The definitions nearest `query`, best first; raises where the embedder
    or the vector store fails, so that a failure is not read as no matches."""
    from ..vector_store import find_embeddings

    return _named_matches(ingestor, query, top_k, project, find_embeddings)


def _named_matches(
    ingestor: QueryProtocol,
    query: str,
    top_k: int,
    project: str | None,
    search: _EmbeddingSearch,
) -> list[SemanticSearchResult]:
    from ..embedder import embed_code

    search_results = search(embed_code(query), top_k=top_k, project=project)

    if not search_results:
        logger.info(f"No semantic matches found for query: {query}")
        return []

    node_ids = [node_id for node_id, _ in search_results]

    cypher_query = build_nodes_by_ids_query(node_ids)
    params = {str(i): node_id for i, node_id in enumerate(node_ids)}
    results = ingestor.fetch_all(cypher_query, params)

    results_map = {
        node_id: res
        for res in results
        if isinstance((node_id := res.get("node_id")), int)
    }

    formatted_results: list[SemanticSearchResult] = []
    for node_id, score in search_results:
        if node_id in results_map:
            result = results_map[node_id]
            result_type = result.get("type")
            first_label = (
                result_type[0]
                if isinstance(result_type, list) and result_type
                else None
            )
            type_str = first_label if isinstance(first_label, str) else "Unknown"
            formatted_results.append(
                SemanticSearchResult(
                    node_id=node_id,
                    qualified_name=str(result.get("qualified_name", "")),
                    name=str(result.get("name", "")),
                    type=type_str,
                    score=round(score, 3),
                )
            )

    logger.info(f"Found {len(formatted_results)} semantic matches for: {query}")
    return formatted_results


def _resolve_project_roots(
    ingestor: QueryProtocol,
    roots_cache: dict[str, dict[str, str | None]] | None,
) -> dict[str, str | None]:
    if roots_cache is not None and "roots" in roots_cache:
        return roots_cache["roots"]
    roots = project_roots_from_rows(ingestor.fetch_all(CYPHER_LIST_PROJECTS))
    if roots_cache is not None:
        roots_cache["roots"] = roots
    return roots


def get_function_source_code(
    ingestor: QueryProtocol,
    node_id: int,
    roots_cache: dict[str, dict[str, str | None]] | None = None,
) -> str | None:
    try:
        from ..utils.source_extraction import (
            extract_source_lines,
            validate_source_location,
        )

        results = ingestor.fetch_all(
            CYPHER_GET_FUNCTION_SOURCE_LOCATION, {"node_id": node_id}
        )

        if not results:
            logger.warning(f"No node found with ID: {node_id}")
            return None

        result = results[0]
        file_path = result.get("path")
        start_line = result.get("start_line")
        end_line = result.get("end_line")
        if (
            not isinstance(file_path, str)
            or type(start_line) is not int
            or type(end_line) is not int
        ):
            logger.warning(ls.SEMANTIC_INVALID_LOCATION.format(id=node_id))
            return None

        is_valid, file_path_obj = validate_source_location(
            file_path, start_line, end_line
        )
        if not is_valid or file_path_obj is None:
            logger.warning(ls.SEMANTIC_INVALID_LOCATION.format(id=node_id))
            return None

        # The recorded absolute_path is authoritative: a same-named file in
        # the process CWD must not shadow the indexed node. The relative
        # path covers stale node paths and old graphs without the property
        # (issue #425), but must satisfy the same known-project boundary.
        qualified_name = str(result.get("qualified_name", ""))
        project_roots = _resolve_project_roots(ingestor, roots_cache)
        absolute_path = result.get("absolute_path")
        located = locate_node_source(
            qualified_name,
            absolute_path if isinstance(absolute_path, str) else None,
            file_path_obj,
            project_roots,
            None,
        )
        if located.path is None:
            if located.miss == SourceMiss.STALE_ROOT:
                logger.warning(
                    f"No source for node {node_id}: project '{located.project}' was indexed at '{located.root}', which no longer exists; re-index the project"
                )
            else:
                logger.warning(ls.SEMANTIC_INVALID_LOCATION.format(id=node_id))
            return None
        file_path_obj = located.path

        source = extract_source_lines(file_path_obj, start_line, end_line)
        if located.root is not None and changed_since_sync(
            located.root, file_path, file_path_obj
        ):
            return te.ToolFailure(te.CODE_CHANGED_SINCE_SYNC.format(path=file_path))
        if source is None:
            return None
        # The text `get_code_snippet` returns for the same span: it reads in
        # text mode, whose universal newlines fold "\r\n" and a lone "\r" to
        # "\n", while the shared reader keeps the file's own endings. Fold
        # "\r\n" first, or each CRLF break would become two.
        return source.replace(cs.CRLF, cs.LINE_FEED).replace(
            cs.CARRIAGE_RETURN, cs.LINE_FEED
        )

    except Exception as e:
        logger.error(f"Failed to get source code for node {node_id}: {e}")
        return None


def create_semantic_search_tool(ingestor: QueryProtocol) -> Tool:
    """Build the `semantic_search` tool.

    It returns an index of qualified names and scores, never source, so it
    does not feed the egress taint record (issue #1128).
    """

    async def semantic_search_functions(
        query: str, top_k: int = 5, project: str | None = None
    ) -> str:
        """Find functions by intent, returning qualified names and scores."""
        logger.info(f"[Tool:SemanticSearch] Searching for: '{query}'")

        results = await asyncio.to_thread(
            semantic_code_search, ingestor, query, top_k, project
        )

        if not results:
            return f"No semantic matches found for query: '{query}'. This could mean:\n1. No functions match this description\n2. Semantic search dependencies are not installed\n3. No embeddings have been generated yet"

        formatted_results = []
        for i, result in enumerate(results, 1):
            formatted_results.append(
                f"{i}. {result['qualified_name']} (type: {result['type']}, "
                f"score: {result['score']}, node_id: {result['node_id']})"
            )

        response = f"Found {len(results)} semantic matches for '{query}':\n\n"
        response += "\n".join(formatted_results)
        response += "\n\nUse the qualified names or node IDs above with get_function_source or other tools to get more details or source code."

        return response

    return Tool(
        semantic_search_functions,
        name=td.AgenticToolName.SEMANTIC_SEARCH,
        description=td.SEMANTIC_SEARCH,
    )


def create_get_function_source_tool(
    ingestor: QueryProtocol, read_record: ReadContentRecord | None = None
) -> Tool:
    """Build the `get_function_source` tool, recording returned source in
    `read_record` so it feeds the egress taint gate (issue #1128)."""
    # ponytail: tool-lifetime roots cache; a project indexed after the first
    # lookup is treated as unknown (permissive) until a new tool instance.
    roots_cache: dict[str, dict[str, str | None]] = {}

    async def get_function_source_by_id(node_id: int) -> str:
        """Fetch a function's source by node id, recording what it returns."""
        logger.info(
            f"[Tool:GetFunctionSource] Retrieving source for node ID: {node_id}"
        )

        source_code = await asyncio.to_thread(
            get_function_source_code, ingestor, node_id, roots_cache
        )

        if isinstance(source_code, te.ToolFailure):
            return source_code
        if source_code is None:
            # A ToolFailure, so the MCP server reports it with `isError:
            # true`; an agent reads the same text (issue #3677).
            return te.ToolFailure(cs.MSG_SEMANTIC_SOURCE_UNAVAILABLE.format(id=node_id))

        if read_record is not None:
            # Feed the egress taint gate (issue #1128).
            read_record.record(source_code)
        return cs.MSG_SEMANTIC_SOURCE_FORMAT.format(id=node_id, code=source_code)

    return Tool(
        get_function_source_by_id,
        name=td.AgenticToolName.GET_FUNCTION_SOURCE,
        description=td.GET_FUNCTION_SOURCE,
    )
