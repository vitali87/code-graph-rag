"""Pair this server with a planner another connected MCP server offers."""

from __future__ import annotations

import anyio
from mcp import ClientSession
from mcp.types import CallToolResult, TextContent

from codebase_rag import constants as cs
from codebase_rag.tools.retrieval_plan import RetrievalPlan
from codebase_rag.types_defs import MCPToolArguments


def _retrieval_plan(reply: CallToolResult) -> RetrievalPlan | None:
    if reply.is_error:
        return None
    if reply.structured_content is not None:
        return RetrievalPlan.model_validate(reply.structured_content)
    if len(reply.content) == 1 and isinstance(content := reply.content[0], TextContent):
        return RetrievalPlan.model_validate_json(content.text)
    return None


async def planned_search(
    server: ClientSession,
    planner: ClientSession,
    planner_tool: str,
    question: str,
    *,
    project: str | None = None,
    top_k: int = cs.RETRIEVAL_TOP_K,
) -> CallToolResult:
    """Ask an already connected planner for steps. It receives only the question.

    Neither server nor project scope is chosen by the planner. If it is
    unavailable or returns no valid plan, use the server's local fallback.
    """
    try:
        # The read timeout covers the call alone. The session may then ask for
        # the planner's tool list to check the answer, with no limit.
        with anyio.fail_after(cs.RETRIEVAL_PLANNER_TIMEOUT):
            reply = await planner.call_tool(
                planner_tool,
                {cs.KEY_QUERY: question},
                read_timeout_seconds=cs.RETRIEVAL_PLANNER_TIMEOUT,
            )
        strategy = _retrieval_plan(reply)
    except Exception:
        strategy = None
    arguments: MCPToolArguments = {
        cs.MCPParamName.NATURAL_LANGUAGE_QUERY: question,
        cs.MCPParamName.TOP_K: top_k,
    }
    if project is not None:
        arguments[cs.MCPParamName.PROJECT] = project
    if strategy is not None:
        arguments[cs.MCPParamName.PLAN] = [
            hop.model_dump(exclude_none=True) for hop in strategy.plan
        ]
        arguments[cs.MCPParamName.STOP_CONDITIONS] = strategy.stop_conditions
        if strategy.confidence is not None:
            arguments[cs.MCPParamName.CONFIDENCE] = strategy.confidence
    return await server.call_tool(cs.MCPToolName.INTELLIGENT_CODE_SEARCH, arguments)
