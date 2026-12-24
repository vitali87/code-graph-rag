from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from loguru import logger
from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    DeferredToolResults,
    Tool,
    ToolDenied,
)
from pydantic_ai.agent import AgentRetries, AgentRunResult
from pydantic_ai.exceptions import ModelAPIError

from .. import constants as cs
from .. import exceptions as ex
from .. import logs as ls
from ..config import ModelConfig, load_cgr_instructions, settings
from ..prompts import (
    build_cypher_repair_request,
    build_cypher_system_prompt,
    build_local_cypher_system_prompt,
    build_rag_orchestrator_prompt,
    build_research_agent_prompt,
)
from ..providers.base import get_provider_from_config
from .cypher_guard import is_allowed_procedure, mask_literals_and_comments

if TYPE_CHECKING:
    from pydantic_ai.models import Model


def _create_provider_model(config: ModelConfig) -> Model:
    provider = get_provider_from_config(config)
    return provider.create_model(config.model_id)


def _fenced_block(query: str) -> str | None:
    """The query inside a ``` fence, or None if there is no complete fence.

    An opening fence with no closing one leaves fewer than three parts; that is
    not a fence, so the caller keeps the text as it stands rather than treating
    the remainder as code.
    """
    parts = query.split(cs.CYPHER_FENCE)
    if len(parts) < 3:
        return None
    block = parts[1]
    if block.lower().startswith(cs.CYPHER_PREFIX):
        block = block[len(cs.CYPHER_PREFIX) :]
    return block.strip()


def _strip_bold_spans(query: str) -> str:
    """Drop `**...**` labels, and the `:` that usually follows one."""
    while cs.CYPHER_BOLD in query:
        start = query.index(cs.CYPHER_BOLD)
        end = query.find(cs.CYPHER_BOLD, start + len(cs.CYPHER_BOLD))
        if end == -1:
            break
        after = end + len(cs.CYPHER_BOLD)
        if after < len(query) and query[after] == ":":
            after += 1
        query = query[:start] + query[after:].lstrip()
    return query


def _strip_markdown(query: str) -> str:
    """Remove the decoration an unfenced response carries.

    Order matters: the leading-`cypher` check runs on the text left after the
    bold spans go, so `**Q:** cypher MATCH ...` loses both.
    """
    query = _strip_bold_spans(query)
    query = query.replace(cs.CYPHER_BACKTICK, "")
    if query.lower().startswith(cs.CYPHER_PREFIX):
        query = query[len(cs.CYPHER_PREFIX) :].strip()
    return query


def _clean_cypher_response(response_text: str) -> str:
    query = response_text.strip()

    if cs.CYPHER_FENCE in query:
        # `is not None`, never `or`: an empty fence yields "", which is a
        # successful extraction and must not fall back to the raw text.
        block = _fenced_block(query)
        query = query if block is None else block
    else:
        query = _strip_markdown(query)

    if not query.endswith(cs.CYPHER_SEMICOLON):
        query += cs.CYPHER_SEMICOLON
    return query


_COMMENT_OR_WS = r"(?:\s|//[^\n]*|/\*.*?\*/)+"


def _build_keyword_pattern(keyword: str) -> re.Pattern[str]:
    parts = keyword.split()
    if len(parts) == 1:
        return re.compile(rf"\b{re.escape(parts[0])}\b")
    joined = _COMMENT_OR_WS.join(re.escape(p) for p in parts)
    return re.compile(rf"\b{joined}\b", re.DOTALL)


_CYPHER_DANGEROUS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (kw, _build_keyword_pattern(kw)) for kw in cs.CYPHER_DANGEROUS_KEYWORDS
]


# Relationship bracket openers (`-[...]` and `<-[...]`), variable-length
# bounds after `*`, and quantified relationship suffixes (`]->+`, `]->*`,
# `]->{1,}`, `]->{1,500}`, and undirected/incoming equivalents). Brackets are
# matched with a nesting-aware scan so list literals inside predicates
# (`-[r:R WHERE 1 IN [1]]->+`) do not terminate the bracket early.
_REL_BRACKET_OPEN = re.compile(r"-\s*\[")
_VARLEN_BOUNDS = re.compile(r"\s*(\d*)\s*(\.\.\s*(\d*))?")
_REL_ARROW_QUANTIFIER = re.compile(r"\s*->?\s*(?:([+*])|\{([0-9,\s]*)\})")
# Match a Cypher relationship between node patterns inside a QPP:
# `(a)-[:R]->(b)`, `(a)<-[:R]-(b)`, `(a)-[:R]-(b)`, `(a)-->(b)`, `(a)<--(b)`,
# `(a)--(b)`. Uses `-{2}` rather than a literal HTML-comment closer so static
# HTML-filter heuristics do not flag a Cypher arrow.
_QPP_BARE_REL_PATTERN = re.compile(r"\)\s*<?-{2}>?\s*\(")
_QPP_NODE_REL_OPEN = re.compile(r"\)\s*<?-\s*\[")
_QPP_REL_CLOSE_NODE = re.compile(r"\s*->?\s*\(")
_QPP_QUANTIFIER_PATTERN = re.compile(r"\s*(?:([+*])|\{([0-9,\s]*)\})")
_QPP_PRECEDING_KEYWORDS = frozenset(
    {
        "MATCH",
        "OPTIONAL",
        "WHERE",
        "AND",
        "OR",
        "XOR",
        "NOT",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "RETURN",
        "WITH",
        "DISTINCT",
        "AS",
        "BY",
        "IN",
        "ON",
        "UNION",
        "UNWIND",
        "YIELD",
        "CALL",
        "EXISTS",
        "SHORTEST",
        "ALL",
        "ANY",
        "GROUPS",
        "PATH",
        "PATHS",
    }
)
_PRECEDING_IDENTIFIER = re.compile(r"([A-Za-z_]\w*)\s*$")
_MEMORY_LIMIT_CLAUSE_PATTERN = _build_keyword_pattern("QUERY MEMORY LIMIT")
# Runs on masked text, where comments are spaces and backtick identifiers
# are bare, so `CALL /*x*/ `mg.x`()` is seen as `CALL mg.x()`. Whitespace
# around the dots is legal Cypher and removed before the allowlist check.
_PROCEDURE_CALL_PATTERN = re.compile(r"\bCALL\s+(\w+(?:\s*\.\s*\w+)*)", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")


def _validate_cypher_read_only(query: str) -> None:
    upper_query = mask_literals_and_comments(query).upper()
    for keyword, pattern in _CYPHER_DANGEROUS_PATTERNS:
        if pattern.search(upper_query):
            raise ex.LLMGenerationError(
                f"LLM generated a destructive Cypher query (found '{keyword}'). Query rejected: {query}"
            )


def _validate_no_memory_limit_override(query: str) -> None:
    upper_query = mask_literals_and_comments(query).upper()
    if _MEMORY_LIMIT_CLAUSE_PATTERN.search(upper_query):
        raise ex.LLMGenerationError(
            f"LLM generated a QUERY MEMORY LIMIT clause; query rejected: {query}"
        )


def _check_quantifier_bounds(
    star_or_plus: str | None,
    braced_body: str | None,
    query: str,
) -> None:
    if star_or_plus is not None:
        raise ex.LLMGenerationError(ex.LLM_UNBOUNDED_PATH.format(query=query))
    if braced_body is None:
        return
    parts = [part.strip() for part in braced_body.split(",")]
    if len(parts) > 2 or any(part and not part.isdigit() for part in parts):
        return
    lower_raw = parts[0]
    upper_raw = parts[1] if len(parts) == 2 else parts[0]
    if not upper_raw or int(upper_raw) > cs.CYPHER_MAX_PATH_HOPS:
        raise ex.LLMGenerationError(ex.LLM_UNBOUNDED_PATH.format(query=query))
    if lower_raw and int(lower_raw) > cs.CYPHER_MAX_PATH_HOPS:
        raise ex.LLMGenerationError(ex.LLM_UNBOUNDED_PATH.format(query=query))


def _match_brackets(text: str) -> dict[int, int]:
    """Map each `[` index to its matching `]` index in linear time."""
    stack: list[int] = []
    pairs: dict[int, int] = {}
    for idx, ch in enumerate(text):
        if ch == "[":
            stack.append(idx)
        elif ch == "]" and stack:
            pairs[stack.pop()] = idx
    return pairs


def _first_top_level_star(body: str) -> int:
    """Return the first `*` outside nested `[...]` / `{...}` in a bracket body."""
    depth = 0
    for idx, ch in enumerate(body):
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth = max(0, depth - 1)
        elif ch == "*" and depth == 0:
            return idx
    return -1


def _check_varlen_bounds(body: str, star_idx: int, query: str) -> None:
    bounds = _VARLEN_BOUNDS.match(body, star_idx + 1)
    if bounds is None:
        lower_str = ""
        upper_str = ""
    else:
        lower_str = bounds.group(1)
        upper_str = bounds.group(3) if bounds.group(2) else bounds.group(1)
    if not upper_str or int(upper_str) > cs.CYPHER_MAX_PATH_HOPS:
        raise ex.LLMGenerationError(ex.LLM_UNBOUNDED_PATH.format(query=query))
    if lower_str and int(lower_str) > cs.CYPHER_MAX_PATH_HOPS:
        raise ex.LLMGenerationError(ex.LLM_UNBOUNDED_PATH.format(query=query))


def _is_function_call_open(masked: str, open_idx: int) -> bool:
    # A Cypher QPP can follow punctuation or a clause keyword (`MATCH ((a)...)+`),
    # whereas an arbitrary identifier right before `(` (`size((a)...)*2`) is a call.
    match = _PRECEDING_IDENTIFIER.search(masked, 0, open_idx)
    return match is not None and match.group(1).upper() not in _QPP_PRECEDING_KEYWORDS


def _has_qpp_relationship(
    masked: str, start: int, end: int, bracket_pairs: dict[int, int]
) -> bool:
    if _QPP_BARE_REL_PATTERN.search(masked, start, end):
        return True
    for match in _QPP_NODE_REL_OPEN.finditer(masked, start, end):
        rel_close = bracket_pairs.get(match.end() - 1)
        if (
            rel_close is not None
            and rel_close < end
            and _QPP_REL_CLOSE_NODE.match(masked, rel_close + 1, end)
        ):
            return True
    return False


def _check_qpp_span(
    masked: str,
    open_idx: int,
    close_idx: int,
    bracket_pairs: dict[int, int],
    query: str,
) -> None:
    inner = masked[open_idx + 1 : close_idx]
    if not inner.lstrip().startswith("("):
        return
    if _is_function_call_open(masked, open_idx):
        return
    if not _has_qpp_relationship(masked, open_idx + 1, close_idx, bracket_pairs):
        return
    if quant := _QPP_QUANTIFIER_PATTERN.match(masked, close_idx + 1):
        _check_quantifier_bounds(quant.group(1), quant.group(2), query)


def _check_quantified_path_patterns(
    masked: str, bracket_pairs: dict[int, int], query: str
) -> None:
    stack: list[int] = []
    for idx, ch in enumerate(masked):
        if ch == "(":
            stack.append(idx)
        elif ch == ")" and stack:
            _check_qpp_span(masked, stack.pop(), idx, bracket_pairs, query)


def _validate_no_unbounded_paths(query: str) -> None:
    # Masked text, so a `*` inside a string literal or a backtick name is never
    # read as the operator, nor a `]` in one as the bracket closing. A bare
    # `*`, an open range (`*1..`, `*..`), a huge upper bound (> CYPHER_MAX_PATH_HOPS),
    # a quantified relationship, or a quantified path pattern without a small
    # upper bound is refused.
    masked = mask_literals_and_comments(query, unquote_identifiers=False)
    bracket_pairs = _match_brackets(masked)
    for match in _REL_BRACKET_OPEN.finditer(masked):
        open_idx = match.end() - 1
        close_idx = bracket_pairs.get(open_idx)
        if close_idx is None:
            continue
        body = masked[open_idx + 1 : close_idx]
        star_idx = _first_top_level_star(body)
        if star_idx != -1:
            _check_varlen_bounds(body, star_idx, query)
        if quant := _REL_ARROW_QUANTIFIER.match(masked, close_idx + 1):
            _check_quantifier_bounds(quant.group(1), quant.group(2), query)
    _check_quantified_path_patterns(masked, bracket_pairs, query)


def _validate_call_procedures(query: str) -> None:
    for match in _PROCEDURE_CALL_PATTERN.finditer(mask_literals_and_comments(query)):
        name = _WHITESPACE.sub("", match.group(1))
        if not is_allowed_procedure(name):
            raise ex.LLMGenerationError(
                f"LLM generated a CALL to procedure '{name}' which is outside the read-only MAGE allowlist. Query rejected: {query}"
            )


class CypherAgent(Protocol):
    """The one call CypherGenerator makes on its agent, so a wrapper can
    stand in for it (the agentic QA eval meters its token spend)."""

    async def run(self, user_prompt: str) -> AgentRunResult[str]: ...


class CypherGenerator:
    __slots__ = ("agent",)

    def __init__(self, active_projects: list[str] | None = None) -> None:
        """Build the Cypher agent, scoped to the given projects if any."""
        try:
            config = settings.active_cypher_config
            llm = _create_provider_model(config)

            system_prompt = (
                build_local_cypher_system_prompt(active_projects)
                if config.provider == cs.Provider.OLLAMA
                else build_cypher_system_prompt(active_projects)
            )

            self.agent: CypherAgent = Agent(
                model=llm,
                system_prompt=system_prompt,
                output_type=str,
                retries=settings.AGENT_RETRIES,
            )
        except Exception as e:
            raise ex.LLMGenerationError(ex.LLM_INIT_CYPHER.format(error=e)) from e

    async def generate(self, natural_language_query: str) -> str:
        """Translate a natural-language question into a read-only Cypher query."""
        logger.info(
            f"  [CypherGenerator] Generating query for: '{natural_language_query}'"
        )
        try:
            result = await self.agent.run(natural_language_query)
            if (
                not isinstance(result.output, str)
                or "MATCH" not in result.output.upper()
            ):
                raise ex.LLMGenerationError(
                    f"LLM did not generate a valid query. Output: {result.output}"
                )

            query = _clean_cypher_response(result.output)
            _validate_cypher_read_only(query)
            _validate_no_memory_limit_override(query)
            _validate_no_unbounded_paths(query)
            _validate_call_procedures(query)
            logger.info(f"  [CypherGenerator] Generated Cypher: {query}")
            return query
        except ModelAPIError as e:
            # The request never got an answer: the provider was unreachable,
            # refused the key, or has no such model. Nothing was translated,
            # so this is the same refusal as a model that could not be built
            # (issue #2518), not a translation that went wrong.
            logger.error(ls.CYPHER_ERROR.format(error=e))
            raise ex.CypherModelUnavailableError(
                ex.LLM_CYPHER_UNAVAILABLE.format(error=e)
            ) from e
        except Exception as e:
            logger.error(ls.CYPHER_ERROR.format(error=e))
            raise ex.LLMGenerationError(f"Cypher generation failed: {e}") from e

    async def repair(
        self, natural_language_query: str, failed_query: str, error: str
    ) -> str:
        """Ask for a new query after the database rejected `failed_query`."""
        return await self.generate(
            build_cypher_repair_request(natural_language_query, failed_query, error)
        )


class CypherQueryGenerator(Protocol):
    """What the graph-query tool needs from a generator, so the MCP server
    can hand it one that builds its model on first use."""

    async def generate(self, natural_language_query: str) -> str: ...

    async def repair(
        self, natural_language_query: str, failed_query: str, error: str
    ) -> str: ...


class LazyCypherGenerator:
    """A CypherGenerator built on the first query instead of up front.

    Only natural-language queries need the Cypher model; the MCP server's
    indexing and deterministic tools do not, and building the model at
    start-up let an unreachable provider stop the whole server (issue
    #2518). A failed build is not kept, so a provider started later is
    picked up on the next query without a restart.
    """

    __slots__ = ("_active_projects", "_generator")

    def __init__(self, active_projects: list[str] | None = None) -> None:
        self._active_projects = active_projects
        self._generator: CypherGenerator | None = None

    async def generate(self, natural_language_query: str) -> str:
        if self._generator is None:
            try:
                # Building probes the provider over the network (Ollama's
                # health check), which must not stall the server's event loop.
                self._generator = await asyncio.to_thread(
                    CypherGenerator, active_projects=self._active_projects
                )
            except ex.LLMGenerationError as e:
                raise ex.CypherModelUnavailableError(
                    ex.LLM_CYPHER_UNAVAILABLE.format(error=e)
                ) from e
        return await self._generator.generate(natural_language_query)

    async def repair(
        self, natural_language_query: str, failed_query: str, error: str
    ) -> str:
        return await self.generate(
            build_cypher_repair_request(natural_language_query, failed_query, error)
        )


def create_research_agent(tools: list[Tool]) -> Agent:
    """Build the leaf research sub-agent, the trust boundary for external web
    content (issue #1128).

    This agent holds ONLY the external-content tools it is handed: no
    repository reads, no shell, so a poisoned page has no repository tool to
    steer. Its transcript never reaches the orchestrator; only the final
    summary crosses back, wrapped as data by the research tool.
    """
    try:
        config = settings.active_orchestrator_config
        llm = _create_provider_model(config)
        return Agent(
            model=llm,
            system_prompt=build_research_agent_prompt(),
            tools=tools,
            retries=settings.AGENT_RETRIES,
            output_type=str,
        )
    except Exception as e:
        raise ex.LLMGenerationError(
            f"Failed to initialize research sub-agent: {e}"
        ) from e


async def run_to_text_answer(
    agent: Agent[None, str | DeferredToolRequests],
    prompt: str,
    *,
    approve: bool,
    denial: str,
) -> str:
    """Run `agent` until it answers in text, settling every approval request
    without an operator: all approved, or all denied with `denial`, which the
    model reads as the tool's result and can answer around.

    Only the chat loop can ask the user. A run that stopped at the first
    `DeferredToolRequests` handed its repr back as the answer, with nothing
    applied and nothing to say so (issue #2657).
    """
    result = await agent.run(prompt, message_history=[])
    output = result.output
    rounds = 0
    while isinstance(output, DeferredToolRequests):
        if rounds == cs.NONINTERACTIVE_APPROVAL_ROUNDS:
            raise RuntimeError(
                f"The agent still requested tool approval after {rounds} rounds of answers; stopped without a text answer."
            )
        rounds += 1
        settled = DeferredToolResults()
        for call in output.approvals:
            settled.approvals[call.tool_call_id] = (
                True if approve else ToolDenied(denial)
            )
        result = await agent.run(
            message_history=result.all_messages(), deferred_tool_results=settled
        )
        output = result.output
    return output


def create_rag_orchestrator(
    tools: list[Tool[None]],
    project_root: Path | None = None,
    load_instructions: bool = True,
    active_projects: list[str] | None = None,
    backend: str | None = None,
) -> tuple[Agent[None, str | DeferredToolRequests], str]:
    """Build the main agent and return it with its system prompt."""
    try:
        config = settings.active_orchestrator_config
        llm = _create_provider_model(config)

        project_instructions = (
            load_cgr_instructions(project_root) if load_instructions else None
        )
        system_prompt = build_rag_orchestrator_prompt(
            tools,
            project_instructions=project_instructions,
            active_projects=active_projects,
            backend=backend,
        )

        # Specialised explicitly: the checker cannot infer the output type
        # from a list of output types.
        agent = Agent[None, str | DeferredToolRequests](
            model=llm,
            system_prompt=system_prompt,
            tools=tools,
            retries=AgentRetries(
                tools=settings.AGENT_RETRIES,
                output=settings.ORCHESTRATOR_OUTPUT_RETRIES,
            ),
            output_type=[str, DeferredToolRequests],
        )
        return agent, system_prompt
    except Exception as e:
        raise ex.LLMGenerationError(
            f"Failed to initialize RAG Orchestrator: {e}"
        ) from e
