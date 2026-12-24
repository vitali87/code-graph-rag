import asyncio
import io
import json
import os
import sys

import anyio
import typer
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import CallToolResult, TextContent

from codebase_rag import constants as cs
from codebase_rag.tools.retrieval_plan import RetrievalPlan
from codebase_rag.types_defs import MCPToolArguments

app = typer.Typer()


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


async def _query_with_errlog(question: str, errlog: io.TextIOWrapper) -> dict[str, str]:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "codebase_rag.cli", "mcp-server"],
    )

    async with (
        stdio_client(server=server_params, errlog=errlog) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.call_tool(
            cs.MCPToolName.ASK_AGENT,
            {cs.MCPParamName.QUESTION: question},
        )

        first = result.content[0] if result.content else None
        # Only a text item carries an answer; an image or resource first
        # item is treated like an empty result.
        if isinstance(first, TextContent):
            response_text = first.text
            try:
                parsed = json.loads(response_text)
                if isinstance(parsed, dict):
                    return parsed
                return {"output": str(parsed)}
            except json.JSONDecodeError:
                return {"output": response_text}
        return {"output": "No response from server"}


def query_mcp_server(question: str) -> dict[str, str]:
    with open(os.devnull, "w") as devnull:  # noqa: SIM115
        return asyncio.run(_query_with_errlog(question, devnull))


@app.command()
def main(
    question: str = typer.Option(
        ..., "--ask-agent", "-a", help="Question to ask about the codebase"
    ),
) -> None:
    try:
        result = query_mcp_server(question)
        if isinstance(result, dict) and "output" in result:
            print(result["output"])  # noqa: T201
        else:
            print(json.dumps(result))  # noqa: T201
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)  # noqa: T201
        sys.exit(1)


if __name__ == "__main__":
    app()
