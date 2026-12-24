"""Interactive agent loop: turn natural-language questions into graph queries."""

from __future__ import annotations

import asyncio
import difflib
import json
import mimetypes
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import deque
from collections.abc import Callable, Coroutine, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
from functools import lru_cache
from html import escape as html_escape
from pathlib import Path
from typing import IO, TYPE_CHECKING

from loguru import logger
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import History, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.shortcuts import print_formatted_text
from prompt_toolkit.styles import Style
from pydantic_ai import (
    BinaryContent,
    DeferredToolRequests,
    DeferredToolResults,
    ToolDenied,
)
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
)
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from . import constants as cs
from . import exceptions as ex
from . import logs as ls
from .cli_runtime import app_context, connect_memgraph, dim, style
from .config import (
    CGRIGNORE_FILENAME,
    ModelConfig,
    approve_repo_instructions,
    excludes_once_kept,
    load_ignore_patterns,
    provider_env_api_key,
    repo_instructions,
    settings,
    trim_ignore_line,
)
from .context_pruning import describe_prune, prune_old_tool_results
from .editing.transaction import repo_write_lock
from .models import AppContext
from .prompts import OPTIMIZATION_PROMPT, OPTIMIZATION_PROMPT_WITH_REFERENCE
from .providers.base import get_provider_from_config
from .services import ReadOnlyQueryProtocol
from .services.graph_service import MemgraphIngestor
from .services.llm import (
    CypherGenerator,
    create_rag_orchestrator,
    create_research_agent,
    run_to_text_answer,
)
from .taint import ReadContentRecord
from .tools import tool_descriptions as td
from .tools.ast_grep_service import AstGrepService
from .tools.code_retrieval import CodeRetriever, create_code_retrieval_tool
from .tools.codebase_query import create_query_tool
from .tools.directory_lister import DirectoryLister, create_directory_lister_tool
from .tools.duplicate_detection import create_find_duplicates_tool
from .tools.file_editor import FileEditor, create_file_editor_tool
from .tools.file_reader import FileReader, create_file_reader_tool
from .tools.file_writer import FileWriter, create_file_writer_tool
from .tools.graph_refresh import GraphRefresher
from .tools.research import create_research_tool
from .tools.semantic_search import (
    create_get_function_source_tool,
    create_semantic_search_tool,
)
from .tools.shell_command import ShellCommander, create_shell_command_tool
from .tools.structural_editor import create_structural_editor_tool
from .tools.structural_search import create_structural_search_tool
from .tools.web_search import create_web_search_tool, make_web_searcher
from .types_defs import (
    CHAT_LOOP_UI,
    OPTIMIZATION_LOOP_UI,
    AfterWrite,
    AgentLoopUI,
    CancelledResult,
    ConfirmationToolNames,
    CreateFileArgs,
    GraphMetadata,
    QueryJsonOutput,
    RawToolArgs,
    ReadFileArgs,
    ReplaceCodeArgs,
    ShellCommandArgs,
    StructuralReplaceArgs,
    ToolArgs,
)
from .utils.interruptible_thread import run_in_interruptible_thread
from .utils.path_utils import (
    derive_project_name,
    exclusions_matching,
    is_symlink_entry,
    ordered_block_lines,
)
from .utils.rich_markdown import LeftAlignedMarkdown
from .utils.token_utils import estimate_message_tokens

if TYPE_CHECKING:
    from prompt_toolkit.key_binding import KeyPressEvent
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.models import Model
    from pydantic_ai.usage import RunUsage

# The chat UI's prompt style. It lives here rather than in types_defs because
# building it imports prompt_toolkit, which only the interactive loop needs
# (issue #2253).
ORANGE_STYLE = Style.from_dict(
    {
        "": "#ff8c00",
        "bottom-toolbar": "noreverse fg:#888888",
        "bottom-toolbar.text": "noreverse fg:#888888",
    }
)


def init_session_log(project_root: Path) -> Path:
    log_dir = project_root / cs.TMP_DIR
    log_dir.mkdir(exist_ok=True)
    app_context.session.log_file = (
        log_dir / f"{'session_'}{uuid.uuid4().hex[:8]}{'.log'}"
    )
    with open(app_context.session.log_file, "w", encoding=cs.ENCODING_UTF8) as f:
        f.write("=== CODE-GRAPH RAG SESSION LOG ===\n\n")
    return app_context.session.log_file


def log_session_event(event: str) -> None:
    if app_context.session.log_file:
        with open(app_context.session.log_file, "a", encoding=cs.ENCODING_UTF8) as f:
            f.write(f"{event}\n")


def get_session_context() -> str:
    if app_context.session.log_file and app_context.session.log_file.exists():
        content = app_context.session.log_file.read_text(encoding="utf-8")
        return f"{cs.SESSION_CONTEXT_START}{content}{cs.SESSION_CONTEXT_END}"
    return ""


def _autowrap_diff_blocks(text: str) -> str:
    if cs.DIFF_GIT_HEADER not in text:
        return text
    out: list[str] = []
    in_fence = False
    in_diff = False
    for line in text.split("\n"):
        emitted, in_fence, in_diff = _autowrap_line(line, in_fence, in_diff)
        out.extend(emitted)

    if in_diff:
        out.append(cs.MARKDOWN_FENCE)
    return "\n".join(out)


def _autowrap_line(
    line: str, in_fence: bool, in_diff: bool
) -> tuple[list[str], bool, bool]:
    """One line of `_autowrap_diff_blocks`: (lines to emit, in_fence, in_diff).

    An existing fence toggles fencing (closing an open diff first); a
    `diff --git` header outside any fence opens a ```diff block, which stays
    open until a line that cannot continue a diff.
    """
    if line.startswith(cs.MARKDOWN_FENCE):
        emitted = [cs.MARKDOWN_FENCE, line] if in_diff else [line]
        return emitted, not in_fence, False
    if in_fence:
        return [line], in_fence, in_diff
    if not in_diff and line.startswith(cs.DIFF_GIT_HEADER):
        return ["```diff", line], in_fence, True
    if in_diff and not _is_diff_continuation(line):
        return [cs.MARKDOWN_FENCE, line], in_fence, False
    return [line], in_fence, in_diff


def _is_diff_continuation(line: str) -> bool:
    return line == "" or line.startswith(cs.DIFF_CONTINUATION_PREFIXES)


def _print_unified_diff(target: str, replacement: str, path: str) -> None:
    separator = dim(cs.HORIZONTAL_SEPARATOR)
    app_context.console.print(f"\n{f'[bold cyan]File: {path}[/bold cyan]'}")
    app_context.console.print(separator)

    diff = difflib.unified_diff(
        target.splitlines(keepends=True),
        replacement.splitlines(keepends=True),
        fromfile="before",
        tofile="after",
        lineterm="",
    )

    for line in diff:
        line = line.rstrip("\n")
        match line[:1]:
            case cs.DiffMarker.ADD | cs.DiffMarker.DEL if line.startswith(
                cs.DiffMarker.HEADER_ADD
            ) or line.startswith(cs.DiffMarker.HEADER_DEL):
                app_context.console.print(dim(line))
            case cs.DiffMarker.HUNK:
                app_context.console.print(
                    style(line, cs.Color.CYAN, cs.StyleModifier.NONE)
                )
            case cs.DiffMarker.ADD:
                app_context.console.print(
                    style(line, cs.Color.GREEN, cs.StyleModifier.NONE)
                )
            case cs.DiffMarker.DEL:
                app_context.console.print(
                    style(line, cs.Color.RED, cs.StyleModifier.NONE)
                )
            case _:
                app_context.console.print(line)

    app_context.console.print(separator)


def _print_new_file_content(path: str, content: str) -> None:
    separator = dim(cs.HORIZONTAL_SEPARATOR)
    app_context.console.print(f"\n{f'[bold cyan]New file: {path}[/bold cyan]'}")
    app_context.console.print(separator)

    for line in content.splitlines():
        app_context.console.print(
            style(f"{cs.DiffMarker.ADD} {line}", cs.Color.GREEN, cs.StyleModifier.NONE)
        )

    app_context.console.print(separator)


def _to_tool_args(
    tool_name: str, raw_args: RawToolArgs, tool_names: ConfirmationToolNames
) -> ToolArgs:
    match tool_name:
        case tool_names.replace_code:
            return ReplaceCodeArgs(
                file_path=raw_args.file_path,
                target_code=raw_args.target_code,
                replacement_code=raw_args.replacement_code,
            )
        case tool_names.create_file:
            return CreateFileArgs(
                file_path=raw_args.file_path,
                content=raw_args.content,
            )
        case tool_names.shell_command:
            return ShellCommandArgs(command=raw_args.command)
        case td.AgenticToolName.READ_FILE:
            return ReadFileArgs(file_path=raw_args.file_path)
        case tool_names.structural_replace:
            return StructuralReplaceArgs(
                pattern=raw_args.pattern,
                rewrite=raw_args.rewrite,
                language=raw_args.language,
                dry_run=raw_args.dry_run,
            )
        case _:
            return ShellCommandArgs()


def _display_tool_call_diff(
    tool_name: str,
    tool_args: ToolArgs,
    tool_names: ConfirmationToolNames,
    file_path: str | None = None,
) -> None:
    match tool_name:
        case tool_names.replace_code:
            target = str(tool_args.get("target_code", ""))
            replacement = str(tool_args.get("replacement_code", ""))
            path = str(tool_args.get(cs.ARG_FILE_PATH, file_path or "file"))
            _print_unified_diff(target, replacement, path)

        case tool_names.create_file:
            path = str(tool_args.get(cs.ARG_FILE_PATH, ""))
            content = str(tool_args.get("content", ""))
            _print_new_file_content(path, content)

        case tool_names.shell_command:
            command = tool_args.get("command", "")
            app_context.console.print(f"\n{'[bold cyan]Shell command:[/bold cyan]'}")
            app_context.console.print(
                style(f"$ {command}", cs.Color.YELLOW, cs.StyleModifier.NONE)
            )

        case td.AgenticToolName.READ_FILE:
            app_context.console.print(
                f"\n{'[bold cyan]Read a file that may hold credentials (its content goes to the model provider):[/bold cyan]'}"
            )
            # Literal text, never markup: the model chose this path, and markup
            # in it could hide part of what the operator approves.
            app_context.console.print(
                Text(
                    _visible(str(tool_args.get(cs.ARG_FILE_PATH, ""))),
                    style=cs.Color.YELLOW,
                )
            )

        case tool_names.structural_replace:
            pattern = str(tool_args.get("pattern", ""))
            rewrite = str(tool_args.get("rewrite", ""))
            dry_run = tool_args.get("dry_run", True)
            app_context.console.print(f"\n{'Structural replace'}")
            app_context.console.print(
                style(
                    f"pattern:  {pattern}",
                    cs.Color.YELLOW,
                    cs.StyleModifier.NONE,
                )
            )
            app_context.console.print(
                style(
                    f"rewrite:  {rewrite}",
                    cs.Color.YELLOW,
                    cs.StyleModifier.NONE,
                )
            )
            app_context.console.print(
                style(
                    f"dry_run:  {dry_run}",
                    cs.Color.YELLOW,
                    cs.StyleModifier.NONE,
                )
            )

        case _:
            app_context.console.print(
                f"    Arguments: {json.dumps(tool_args, indent=cs.JSON_INDENT)}"
            )


async def _process_tool_approvals(
    requests: DeferredToolRequests,
    approval_prompt: str,
    denial_default: str,
    tool_names: ConfirmationToolNames,
) -> DeferredToolResults:
    deferred_results = DeferredToolResults()

    for call in requests.approvals:
        tool_args = _to_tool_args(
            call.tool_name, RawToolArgs(**call.args_as_dict()), tool_names
        )
        will_prompt = (
            app_context.session.confirm_edits and not app_context.session.is_yolo()
        )

        if will_prompt:
            app_context.console.print(
                f"\n{f"[bold yellow]⚠️  Tool '{call.tool_name}' requires approval:[/bold yellow]"}"
            )
        _display_tool_call_diff(call.tool_name, tool_args, tool_names)

        if not will_prompt:
            deferred_results.approvals[call.tool_call_id] = True
            continue

        if await _confirm_with_toggle(approval_prompt):
            deferred_results.approvals[call.tool_call_id] = True
        elif app_context.session.is_yolo():
            deferred_results.approvals[call.tool_call_id] = True
        else:
            feedback = await _prompt_with_toggle(
                "Feedback (why rejected, or press Enter to skip)"
            )
            denial_msg = feedback.strip() or denial_default
            deferred_results.approvals[call.tool_call_id] = ToolDenied(denial_msg)

    return deferred_results


def _approval_keybindings() -> KeyBindings:
    bindings = KeyBindings()

    @bindings.add(cs.KeyBinding.SHIFT_TAB)
    def _toggle(event: KeyPressEvent) -> None:
        app_context.session.cycle_permission_mode()
        if app_context.session.is_yolo():
            event.app.exit(result="y")
        else:
            event.app.invalidate()

    @bindings.add(cs.KeyBinding.CTRL_C)
    def _interrupt(event: KeyPressEvent) -> None:
        event.app.exit(exception=KeyboardInterrupt)

    return bindings


async def _confirm_with_toggle(question: str) -> bool:
    bindings = _approval_keybindings()
    prompt_text = HTML(
        f'<style fg="ansicyan">{html_escape(question)}</style> [y/n] (Y): '
    )
    session: PromptSession[str] = PromptSession()
    while True:
        try:
            answer = await session.prompt_async(
                prompt_text,
                key_bindings=bindings,
                style=ORANGE_STYLE,
                bottom_toolbar=_status_bar_label,
                refresh_interval=0.5,
            )
        except (KeyboardInterrupt, EOFError):
            return False
        if app_context.session.is_yolo():
            return True
        normalized = (answer or "").strip().lower()
        if normalized in cs.YES_ANSWERS:
            return True
        if normalized in cs.NO_ANSWERS:
            return False


async def _prompt_with_toggle(question: str) -> str:
    bindings = _approval_keybindings()
    prompt_text = HTML(
        f'<style fg="ansiyellow"><b>{html_escape(question)}</b></style>: '
    )
    session: PromptSession[str] = PromptSession()
    try:
        answer = await session.prompt_async(
            prompt_text,
            key_bindings=bindings,
            style=ORANGE_STYLE,
            bottom_toolbar=_status_bar_label,
            refresh_interval=0.5,
        )
    except (KeyboardInterrupt, EOFError):
        return ""
    return answer or ""


def _rich_log_sink(message: object) -> None:
    app_context.console.print(str(message), end="", markup=False, highlight=False)


def _setup_common_initialization(repo_path: str) -> Path:
    logger.remove()
    logger.add(
        _rich_log_sink,
        format=cs.LOG_FORMAT,
        colorize=False,
        backtrace=False,
        diagnose=False,
        level=os.environ.get(cs.ENV_LOGURU_LEVEL, cs.LOG_LEVEL_INFO),
    )

    project_root = Path(repo_path).resolve()
    tmp_dir = project_root / cs.TMP_DIR
    if tmp_dir.exists():
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir)
        else:
            tmp_dir.unlink()
    tmp_dir.mkdir()

    app_context.session.target_repo = project_root
    return project_root


def _create_configuration_table(
    repo_path: str,
    title: str = "Code-Graph-RAG Initializing...",
    language: str | None = None,
) -> Table:
    table = Table(title=style(title, cs.Color.GREEN))
    table.add_column("Configuration", style=cs.Color.CYAN)
    table.add_column("Value", style=cs.Color.MAGENTA)

    if language:
        table.add_row("Target Language", language)

    orchestrator_config = settings.active_orchestrator_config
    table.add_row(
        "Orchestrator Model",
        f"{orchestrator_config.model_id} ({orchestrator_config.provider})",
    )

    cypher_config = settings.active_cypher_config
    table.add_row(
        "Cypher Model",
        f"{cypher_config.model_id} ({cypher_config.provider})",
    )

    orch_endpoint = (
        orchestrator_config.endpoint
        if orchestrator_config.provider == cs.Provider.OLLAMA
        else None
    )
    cypher_endpoint = (
        cypher_config.endpoint if cypher_config.provider == cs.Provider.OLLAMA else None
    )

    if orch_endpoint and cypher_endpoint and orch_endpoint == cypher_endpoint:
        table.add_row("Ollama Endpoint", orch_endpoint)
    else:
        if orch_endpoint:
            table.add_row("Ollama Endpoint (Orchestrator)", orch_endpoint)
        if cypher_endpoint:
            table.add_row("Ollama Endpoint (Cypher)", cypher_endpoint)

    confirmation_status = (
        "Enabled" if app_context.session.confirm_edits else "Disabled (YOLO Mode)"
    )
    table.add_row("Edit Confirmation", confirmation_status)
    table.add_row("Target Repository", repo_path)

    return table


async def run_optimization_loop(
    rag_agent: Agent[None, str | DeferredToolRequests],
    message_history: list[ModelMessage],
    project_root: Path,
    language: str,
    tool_names: ConfirmationToolNames,
    reference_document: str | None = None,
) -> None:
    app_context.console.print(
        f"[bold green]Starting {language} optimization session...[/bold green]"
    )
    document_info = (
        f" using the reference document: {reference_document}"
        if reference_document
        else ""
    )
    app_context.console.print(
        Panel(
            f"[bold yellow]The agent will analyze your codebase{document_info} and propose specific optimizations. You'll be asked to approve each suggestion before implementation. Type 'exit' or 'quit' to end the session.[/bold yellow]",
            border_style=cs.Color.YELLOW,
        )
    )

    initial_question = (
        OPTIMIZATION_PROMPT_WITH_REFERENCE.format(
            language=language, reference_document=reference_document
        )
        if reference_document
        else OPTIMIZATION_PROMPT.format(language=language)
    )

    await _run_interactive_loop(
        rag_agent,
        message_history,
        project_root,
        OPTIMIZATION_LOOP_UI,
        style("Your response", cs.Color.CYAN),
        tool_names,
        initial_question,
    )


async def run_with_cancellation[T](
    coro: Coroutine[None, None, T],
) -> T | CancelledResult:
    task = asyncio.create_task(coro)

    try:
        return await task
    except (asyncio.CancelledError, KeyboardInterrupt):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        app_context.console.print(f"\n{style('Thinking cancelled.', cs.Color.YELLOW)}")
        return CancelledResult(cancelled=True)


def _cancel_orphaned_tool_calls(message_history: list[ModelMessage]) -> None:
    if not message_history:
        return
    last = message_history[-1]
    if not isinstance(last, ModelResponse):
        return
    tool_calls = [p for p in last.parts if isinstance(p, ToolCallPart)]
    if not tool_calls:
        return
    message_history.append(
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name=p.tool_name,
                    content=cs.MSG_TOOL_CALL_CANCELLED,
                    tool_call_id=p.tool_call_id,
                )
                for p in tool_calls
            ]
        )
    )


def _price_current_run(
    usage: RunUsage, model_config: ModelConfig | None
) -> Decimal | None:
    """Price a run's usage, defaulting to the active orchestrator config.

    Returns None when pricing is unavailable; pricing is display-only and
    never fatal.
    """
    if model_config is None:
        try:
            model_config = settings.active_orchestrator_config
        except Exception:  # noqa: BLE001  # pricing is display-only, never fatal
            return None
    from .services.usage_cost import price_run

    return price_run(usage, model_config.provider, model_config.model_id)


def _absorb_research_usage(usage: RunUsage) -> None:
    """Fold research sub-agent token usage into the session totals.

    Sub-agent runs happen inside a tool call, outside the turn's own
    `response.usage` (#1128). The sub-agent reuses the orchestrator model, so
    orchestrator pricing holds.
    """
    session = app_context.session
    session.total_input_tokens += usage.input_tokens
    session.total_output_tokens += usage.output_tokens
    cost = _price_current_run(usage, None)
    if cost is not None:
        session.total_cost_usd += cost
    else:
        session.cost_incomplete = True


def _record_and_print_turn_usage(
    turn_input: int, turn_output: int, turn_cost: Decimal, turn_priced: bool
) -> None:
    """Fold one turn's tokens and cost into the session totals and show them."""
    session = app_context.session
    session.total_input_tokens += turn_input
    session.total_output_tokens += turn_output
    session.total_cost_usd += turn_cost
    if not turn_priced:
        session.cost_incomplete = True
    line = f"tokens · turn {turn_input:,}→{turn_output:,} · session {session.total_input_tokens:,}→{session.total_output_tokens:,}"
    if turn_priced:
        template = (
            " · ${tc:.4f} turn · ${sc:.4f}+ session (partial)"
            if session.cost_incomplete
            else " · ${tc:.4f} turn · ${sc:.4f} session"
        )
        line += template.format(tc=turn_cost, sc=session.total_cost_usd)
    app_context.console.print(dim(line))


def _compact_context_if_needed(
    message_history: list[ModelMessage],
    context_pct: float,
    app_context: AppContext,
) -> None:
    """Drop old tool output when the context is critical, and say so (#1500).

    Extracted from `_run_agent_response_loop` rather than inlined: the two
    guards below added enough nesting to take that function past SonarCloud's
    cognitive-complexity limit (S3776, 19 against 15 allowed), and the loop is
    about driving the agent, not about compaction policy.

    The setting gates the WHOLE block, not just the pruner. Passing
    `enabled=False` further down still costs a full `list()` copy and a
    `describe_prune` walk of the entire history on every turn above the
    threshold -- measured at 2.5ms per turn on an 8000-message history, paid
    only by users who turned the feature off, and growing with exactly the
    history that opting out leaves unbounded (Copilot, #2106).
    """
    if not (
        settings.CONTEXT_COMPACTION_ENABLED
        and context_pct >= cs.TOKEN_THRESHOLD_CRITICAL
    ):
        return

    # `enabled=` is redundant under the guard above and kept deliberately: the
    # pruner must refuse on its own, so a future edit to the guard cannot
    # silently re-enable compaction for a user who declined it.
    pruned_history = prune_old_tool_results(
        message_history,
        enabled=settings.CONTEXT_COMPACTION_ENABLED,
    )
    # A DECLINED prune returns the very same list, and comparing it against a
    # snapshot walks the whole history to discover what identity already
    # proves: nothing changed. Measured at 2.27ms per turn on an 8000-message
    # history, and paid on EVERY turn above the threshold until the floor is
    # finally met -- which is most of them, since the floor is what holds
    # compaction back (Copilot, #2106). The snapshot cannot serve as the
    # identity check itself: `list()` always builds a new object, so
    # `describe_prune`'s own `after is before` shortcut can never fire here.
    if pruned_history is not message_history:
        # Snapshot before the rewrite: `describe_prune` compares the two, and
        # the slice assignment below overwrites what it would compare against.
        # A shallow copy is enough because the pruner replaces parts rather
        # than mutating them in place. Taken INSIDE the branch so a declined
        # prune copies nothing.
        before_prune = list(message_history)
        # Assign THROUGH the slice: callers hold this same list and the loop
        # mutates it in place, so rebinding would prune a copy and leave the
        # conversation untouched -- a call site that satisfies a reachability
        # check while doing nothing.
        message_history[:] = pruned_history
        # Say so. Compaction the user cannot see is indistinguishable from the
        # agent forgetting, and they cannot report or work around what they
        # were never told about (#1500).
        prune_report = describe_prune(before_prune, message_history)
        if prune_report.pruned:
            app_context.console.print(
                cs.COMPACTION_NOTICE.format(
                    parts=prune_report.dropped_parts,
                    tokens=prune_report.recovered_tokens,
                )
            )


async def _run_agent_response_loop(
    rag_agent: Agent[None, str | DeferredToolRequests],
    message_history: list[ModelMessage],
    question_with_context: str | list[UserContent],
    config: AgentLoopUI,
    tool_names: ConfirmationToolNames,
    model_override: Model | None = None,
    model_override_config: ModelConfig | None = None,
) -> None:
    deferred_results: DeferredToolResults | None = None
    pending_prompt: str | list[UserContent] | None = question_with_context
    turn_input = turn_output = 0
    turn_cost = Decimal(0)
    turn_priced = False

    while True:
        with _thinking_with_status_bar(config.status_message):
            response = await run_with_cancellation(
                rag_agent.run(
                    pending_prompt,
                    message_history=message_history,
                    deferred_tool_results=deferred_results,
                    model=model_override,
                ),
            )
        pending_prompt = None

        if isinstance(response, CancelledResult):
            log_session_event(config.cancelled_log)
            app_context.session.cancelled = True
            _cancel_orphaned_tool_calls(message_history)
            break

        message_history.extend(response.new_messages())

        run_usage = response.usage
        turn_input += run_usage.input_tokens
        turn_output += run_usage.output_tokens
        run_cost = _price_current_run(run_usage, model_override_config)
        if run_cost is not None:
            turn_cost += run_cost
            turn_priced = True

        if isinstance(response.output, DeferredToolRequests):
            deferred_results = await _process_tool_approvals(
                response.output,
                config.approval_prompt,
                config.denial_default,
                tool_names,
            )
            continue

        # Bound the context BEFORE the counter snapshots it. The refresh below
        # is handed `list(message_history)` at spawn time, so pruning after it
        # would count the pre-prune history and write that total back: the next
        # turn would re-trigger on a number this prune already invalidated.
        #
        # The threshold is `TOKEN_THRESHOLD_CRITICAL`, the level this project
        # already calls critical for this exact quantity (it drives the status
        # line). Inheriting it means the shipped default is a decision the
        # repository made rather than one chosen to satisfy a review.
        #
        # DELIBERATELY TIMID, and issue #1500 owns the policy.
        # `prune_old_tool_results` still refuses below its own recovery floor,
        # so a mechanism that discards data stays inert until it would buy
        # something real.
        #
        # It is no longer inert for want of a measurement, though. This used
        # to read 0 for every provider whose counter never ran, which meant
        # compaction was Anthropic-only without saying so; the counter now
        # falls back to a local estimate, so the threshold is reachable
        # whatever the session is talking to.
        _, _, context_pct = _token_usage()
        _compact_context_if_needed(message_history, context_pct, app_context)

        _spawn_context_refresh(list(message_history))

        output_text = response.output
        if not isinstance(output_text, str):
            continue
        markdown_response = LeftAlignedMarkdown(_autowrap_diff_blocks(output_text))
        app_context.console.print(
            Panel(
                markdown_response,
                title=config.panel_title,
                border_style=cs.Color.GREEN,
            )
        )

        log_session_event(f"{'ASSISTANT: '}{output_text}")
        _record_and_print_turn_usage(turn_input, turn_output, turn_cost, turn_priced)
        break


def _find_multimodal_paths(question: str) -> list[Path]:
    try:
        if os.name == "nt":
            tokens = shlex.split(question, posix=False)
        else:
            tokens = shlex.split(question)
    except ValueError:
        tokens = question.split()

    paths: list[Path] = []
    for token in tokens:
        token = token.strip("'\"")
        if token.lower().endswith(cs.MULTIMODAL_EXTENSIONS):
            p = Path(token)
            if p.is_absolute() or token.startswith("/") or token.startswith("\\"):
                paths.append(p)
    return paths


def _path_variants(path_str: str) -> tuple[str, ...]:
    return (
        f"'{path_str}'",
        f'"{path_str}"',
        path_str.replace(" ", r"\ "),
        path_str,
    )


def _guess_media_type(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or cs.MIME_TYPE_FALLBACK


def _build_user_prompt(question: str) -> str | list[UserContent]:
    paths = _find_multimodal_paths(question)
    if not paths:
        return question

    content: list[UserContent] = []
    remaining = question
    for path in paths:
        if not path.exists() or not path.is_file():
            logger.warning(f"Multimodal path referenced but not found: {path}")
            continue
        match_token = next(
            (v for v in _path_variants(str(path)) if v in remaining), None
        )
        if match_token is None:
            logger.warning(
                f"Could not locate path token in user message for attachment: {path}"
            )
            continue
        before, _, after = remaining.partition(match_token)
        if before.strip():
            content.append(before.strip())
        try:
            content.append(
                BinaryContent(
                    data=path.read_bytes(), media_type=_guess_media_type(path)
                )
            )
            logger.info(f"Attached multimodal content: {path}")
        except Exception as e:
            logger.error(f"Failed to read multimodal file '{path}': {e}")
            content.append(match_token)
        remaining = after

    if remaining.strip():
        content.append(remaining.lstrip())

    return content or question


def _permission_mode_label() -> str:
    return (
        "● YOLO mode (auto-approve, allowlist off)"
        if app_context.session.is_yolo()
        else "● Normal mode (asks before destructive)"
    )


def _git_state() -> tuple[str, bool] | None:
    repo = app_context.session.target_repo
    if repo is None or not repo.exists():
        return None
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--branch"],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            timeout=1.0,
            check=True,
            cwd=repo,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    lines = result.stdout.splitlines()
    if not lines or not lines[0].startswith("## "):
        return None
    header = lines[0][3:].split("...", 1)[0].split(" ", 1)[0]
    if header in ("HEAD", "No"):
        return None
    is_dirty = any(lines[1:])
    return header, is_dirty


def _terminal_columns() -> int:
    return shutil.get_terminal_size((80, 24)).columns


def _format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _token_color(pct: float) -> str:
    if pct >= cs.TOKEN_THRESHOLD_CRITICAL:
        return "red"
    if pct >= cs.TOKEN_THRESHOLD_WARNING:
        return "yellow"
    return "green"


def _token_usage() -> tuple[int, int, float]:
    try:
        used = int(app_context.session.context_tokens)
    except (TypeError, ValueError):
        used = 0
    try:
        model_id = settings.active_orchestrator_config.model_id or ""
    except Exception:
        model_id = ""
    bare = model_id.split(":", 1)[-1]
    max_ctx = cs.MODEL_CONTEXT_WINDOWS.get(bare, cs.DEFAULT_CONTEXT_WINDOW)
    pct = (used / max_ctx * 100) if max_ctx > 0 else 0.0
    return used, max_ctx, pct


_background_tasks: set[asyncio.Task[None]] = set()

# The context estimate runs on a DAEMON thread, not on `asyncio.to_thread`'s
# default executor. That executor registers an atexit hook that JOINS its
# threads, so a cancelled refresh still made shutdown wait out an in-flight
# estimate -- seconds on a large history (Greptile, PR #1832). A daemon thread
# is never joined, so an abandoned estimate cannot delay exit.
#
# Safe precisely because the estimate is pure and its result is discarded on
# cancellation: it reads a message list and returns a number, touching no file
# and no connection, so a thread killed at exit leaves nothing half-written.
# Do NOT run anything that writes this way.


_context_refresh_task: asyncio.Task[None] | None = None


def _spawn_context_refresh(messages: list[ModelMessage]) -> None:
    """Start a context refresh, superseding any still in flight.

    Only the NEWEST count is wanted -- it is a percentage on a status line and
    a compaction trigger, and an older history's total is stale the moment a
    turn completes. Without this, several turns in quick succession each
    started a full-history tokenisation and they ran CONCURRENTLY: measured at
    5 simultaneous estimates from 5 refreshes (Greptile, PR #1832).

    Cancelling is safe because the estimate is pure and its result is
    discarded: `_settle` already ignores a future nobody holds.
    """
    global _context_refresh_task
    if _context_refresh_task is not None and not _context_refresh_task.done():
        _context_refresh_task.cancel()
    task = asyncio.create_task(_refresh_context_tokens(messages))
    _context_refresh_task = task
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _spawn_background(coro: Coroutine[None, None, None]) -> None:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _settle(
    loop: asyncio.AbstractEventLoop,
    future: asyncio.Future[int],
    *,
    value: int | None = None,
    error: BaseException | None = None,
) -> None:
    """Resolve `future` from another thread, ignoring an already-settled one.

    A cancelled refresh leaves the future done before the daemon thread
    finishes, and setting a result on a cancelled future raises.
    """

    def apply() -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(value or 0)

    try:
        loop.call_soon_threadsafe(apply)
    except RuntimeError:
        # The loop closed while the daemon thread was still estimating, which
        # is the normal shape of shutdown: nothing is awaiting this future any
        # more, and `call_soon_threadsafe` raises "Event loop is closed" on a
        # thread with no handler, surfacing as an uncaught exception at exit
        # (Greptile, PR #1832).
        #
        # Dropping the result is correct rather than merely quiet. The
        # estimate is pure and its only consumer is the future nobody holds;
        # there is nothing to retry, flush or report. This is the one case
        # where "the answer no longer matters" is literally true.
        return


# One estimate at a time. Cancelling the awaiting TASK does not stop a daemon
# thread already tokenising, so several turns in quick succession each started
# a full-history walk and they ran concurrently -- measured at 5 simultaneous
# estimates (Greptile, PR #1832). The lock makes a later estimate wait, and the
# generation check below makes it exit instead: only the newest count is wanted.
_estimate_lock = threading.Lock()
_estimate_generation = 0


async def _estimate_off_loop(messages: list[ModelMessage]) -> int:
    """`estimate_message_tokens` on a daemon thread, awaited without blocking."""
    global _estimate_generation
    loop = asyncio.get_running_loop()
    future: asyncio.Future[int] = loop.create_future()
    _estimate_generation += 1
    mine = _estimate_generation

    def run() -> None:
        with _estimate_lock:
            if mine != _estimate_generation:
                # Superseded while queued: a newer history is already the
                # answer, so tokenising this one is pure waste. Left unsettled
                # on purpose -- the awaiting task was cancelled with it.
                return
            try:
                result = estimate_message_tokens(messages)
            except Exception as exc:  # noqa: BLE001 - relayed to the awaiter
                # `Exception`, not `BaseException` (SonarCloud S5754). A
                # tokenisation failure belongs to the awaiter; a
                # KeyboardInterrupt or SystemExit does not -- relaying one
                # would report a shutdown signal as an estimation error, and
                # this thread is a daemon that the interpreter is entitled to
                # stop without ceremony.
                _settle(loop, future, error=exc)
            else:
                _settle(loop, future, value=result)

    threading.Thread(target=run, name="cgr-context-estimate", daemon=True).start()
    return await future


async def _refresh_context_tokens(messages: list[ModelMessage]) -> None:
    """Update the session's context-token count, for ANY provider.

    The local estimate is written FIRST and unconditionally, then upgraded to
    the provider's exact count where one is obtainable. That order is the fix
    for #1500: this function is the only writer of `context_tokens`, and the
    pruning trigger reads a percentage derived from it, so every path that
    returned without writing left compaction switched off.

    Leaving the value at 0 is not a neutral failure. Zero renders as "0% of
    the context used", which is indistinguishable from a genuinely empty
    session and looks like abundant headroom. An approximate number is worth
    far more here than an exact absence.

    The estimate runs in a THREAD. A coroutine runs synchronously until its
    first await, so tokenising here inline blocked the interactive loop for as
    long as it took -- measured at 3.3s on a twelve-message tool-call history,
    with the whole UI frozen for the duration (Greptile, PR #1832). This is
    a background refresh feeding a status line and a compaction trigger, so
    it must never be the reason a keystroke waits.
    """
    try:
        config = settings.active_orchestrator_config
    except Exception:
        # No config at all still deserves a number: the estimate needs only
        # the messages, and the count drives compaction rather than billing.
        app_context.session.context_tokens = await _estimate_off_loop(messages)
        return

    app_context.session.context_tokens = await _estimate_off_loop(messages)

    # An exact count beats the estimate where it exists -- it accounts for
    # tool definitions and system-prompt overhead that tiktoken over a message
    # list cannot see. Anthropic is the only provider exposing one today, so
    # this is an upgrade to the line above, never a precondition for it.
    if config.provider != cs.Provider.ANTHROPIC or not config.api_key:
        return
    try:
        from .services.anthropic_token_counter import (
            TokenCountAuthError,
            count_anthropic_context,
        )

        count = await count_anthropic_context(config.api_key, config.model_id, messages)
        app_context.session.context_tokens = count
    except TokenCountAuthError as e:
        # A rejected key recurs on EVERY refresh and silently disables the
        # token counter for the whole session, so debug is the wrong level:
        # the user has to change something and would otherwise never know
        # (issue #1493). Warned once per session rather than per refresh --
        # the counter runs in the background on each turn, and repeating an
        # unactionable-until-restart message would bury the rest of the log.
        if not app_context.session.token_auth_warned:
            app_context.session.token_auth_warned = True
            logger.warning(f"Context token counting disabled for this session: {e}")
    except Exception as e:
        # Transient failures stay at debug. The next refresh probably works,
        # and a background retry is not something the user must act on.
        logger.debug(f"Context token count failed: {e}")


def _prime_context_token_counter(system_prompt: str) -> None:
    if not system_prompt:
        return
    from pydantic_ai.messages import ModelRequest, SystemPromptPart

    baseline_messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content=system_prompt)])
    ]
    _spawn_context_refresh(baseline_messages)


def _short_model_id() -> tuple[str, str]:
    try:
        orch = settings.active_orchestrator_config.model_id or ""
    except Exception:
        orch = ""
    try:
        cyph = settings.active_cypher_config.model_id or ""
    except Exception:
        cyph = ""
    return orch.split(":", 1)[-1], cyph.split(":", 1)[-1]


def _abbreviated_repo(p: Path | None) -> str:
    if p is None:
        return ""
    try:
        home = Path.home()
        return (
            f"~/{p.relative_to(home).as_posix()}"
            if p.is_relative_to(home)
            else p.as_posix()
        )
    except (ValueError, OSError, RuntimeError):
        return p.as_posix()


def _config_segments() -> list[tuple[str, str]]:
    orch, cyph = _short_model_id()
    segments: list[tuple[str, str]] = []
    if orch:
        segments.append((cs.STATUS_BAR_CONFIG_LABEL_O, orch))
    if cyph:
        segments.append((cs.STATUS_BAR_CONFIG_LABEL_C, cyph))
    segments.append(
        (
            cs.STATUS_BAR_CONFIG_LABEL_EDIT,
            cs.STATUS_BAR_EDIT_ON
            if app_context.session.confirm_edits
            else cs.STATUS_BAR_EDIT_OFF,
        )
    )
    segments.append(
        (
            cs.STATUS_BAR_CONFIG_LABEL_INSTRUCTIONS,
            cs.STATUS_BAR_EDIT_ON
            if app_context.session.load_cgr_instructions
            else cs.STATUS_BAR_EDIT_OFF,
        )
    )
    repo = _abbreviated_repo(app_context.session.target_repo)
    if repo:
        segments.append((cs.STATUS_BAR_CONFIG_LABEL_REPO, repo))
    return segments


def _config_status_html() -> str:
    parts = [
        f'<style fg="{cs.STATUS_BAR_CONFIG_LABEL_COLOR}">{html_escape(label)}:</style>'
        f'<style fg="{cs.STATUS_BAR_CONFIG_COLOR}">{html_escape(value)}</style>'
        for label, value in _config_segments()
    ]
    return cs.STATUS_BAR_CONFIG_SEPARATOR.join(parts)


def _config_status_plain() -> str:
    parts = [f"{label}:{value}" for label, value in _config_segments()]
    return cs.STATUS_BAR_CONFIG_SEPARATOR.join(parts)


def _config_status_rich() -> Text:
    line = Text()
    segments = _config_segments()
    for i, (label, value) in enumerate(segments):
        if i > 0:
            line.append(cs.STATUS_BAR_CONFIG_SEPARATOR, style="dim")
        line.append(f"{label}:", style=f"bold {cs.STATUS_BAR_CONFIG_LABEL_COLOR}")
        line.append(value, style=cs.STATUS_BAR_CONFIG_COLOR)
    return line


def _branch_chip_html_and_plain(state: tuple[str, bool] | None) -> tuple[str, str]:
    if state is None:
        return "", ""
    branch, is_dirty = state
    html_template = (
        '<style bg="ansiyellow" fg="ansiblack"> ⎇ {branch} ± </style>'
        if is_dirty
        else '<style bg="ansigreen" fg="ansiblack"> ⎇ {branch} </style>'
    )
    plain_template = " ⎇ {branch} ± " if is_dirty else " ⎇ {branch} "
    return (
        html_template.format(branch=html_escape(branch)),
        plain_template.format(branch=branch),
    )


def _branch_chip_rich(state: tuple[str, bool] | None) -> Text:
    if state is None:
        return Text()
    branch, is_dirty = state
    marker = " ±" if is_dirty else ""
    chip_style = "black on yellow" if is_dirty else "black on green"
    chip = Text()
    chip.append(
        f" ⎇ {branch}{marker} ",
        style=chip_style,
    )
    return chip


def _status_bar_label() -> HTML | str:
    mode = _permission_mode_label()
    state = _git_state()
    columns = _terminal_columns()
    sep_html = (
        f'<style fg="{cs.STATUS_BAR_SEPARATOR_COLOR}">'
        f"{cs.STATUS_BAR_SEPARATOR_CHAR * columns}"
        f"</style>"
    )

    used, max_ctx, pct = _token_usage()
    used_str = _format_tokens(used)
    max_str = _format_tokens(max_ctx)
    pct_str = f"{pct:.1f}%"
    token_html = (
        f'  <style fg="{_token_color(pct)}">{used_str} / {max_str} ({pct_str})</style>'
    )
    token_plain = f"  {used_str} / {max_str} ({pct_str})"
    body_html = html_escape(mode) + token_html
    body_plain = mode + token_plain

    config_html = _config_status_html()
    config_plain = _config_status_plain()
    branch_html, branch_plain = _branch_chip_html_and_plain(state)

    config_with_branch_html = config_html
    config_with_branch_plain = config_plain
    if branch_html:
        if config_html:
            config_with_branch_html = f"{config_html}  {branch_html}"
            config_with_branch_plain = f"{config_plain}  {branch_plain}"
        else:
            config_with_branch_html = branch_html
            config_with_branch_plain = branch_plain

    if not config_with_branch_plain:
        return HTML(f"{sep_html}\n{body_html}")
    inline_sep = "  "
    if len(body_plain) + len(inline_sep) + len(config_with_branch_plain) <= columns:
        return HTML(f"{sep_html}\n{body_html}{inline_sep}{config_with_branch_html}")
    return HTML(f"{sep_html}\n{config_with_branch_html}\n{body_html}")


def _rich_status_bar() -> Text:
    body = Text()
    body.append(_permission_mode_label(), style="dim")
    used, max_ctx, pct = _token_usage()
    body.append("  ")
    body.append(
        f"{_format_tokens(used)} / {_format_tokens(max_ctx)} ({pct:.1f}%)",
        style=_token_color(pct),
    )

    config_line = _config_status_rich()
    branch_chip = _branch_chip_rich(_git_state())
    if config_line.plain and branch_chip.plain:
        config_line.append("  ")
        config_line.append_text(branch_chip)
    elif branch_chip.plain:
        config_line = branch_chip

    if not config_line.plain:
        return body

    inline_sep = "  "
    if (
        len(body.plain) + len(inline_sep) + len(config_line.plain)
        <= _terminal_columns()
    ):
        body.append(inline_sep)
        body.append_text(config_line)
        return body
    return Text("\n").join([config_line, body])


@contextmanager
def _shift_tab_listener():
    if sys.platform == "win32" or not sys.stdin.isatty():
        yield
        return
    try:
        import termios
    except ImportError:
        yield
        return
    fd = sys.stdin.fileno()
    try:
        original = termios.tcgetattr(fd)
    except (termios.error, OSError):
        yield
        return
    try:
        new_attrs = termios.tcgetattr(fd)
        new_attrs[3] &= ~(termios.ICANON | termios.ECHO)
        new_attrs[6][termios.VMIN] = 0
        new_attrs[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, new_attrs)
        loop = asyncio.get_running_loop()
        buffer = bytearray()

        def on_input() -> None:
            try:
                data = os.read(fd, 1024)
            except OSError:
                return
            if not data:
                return
            buffer.extend(data)
            while cs.SHIFT_TAB_ESCAPE in buffer:
                idx = buffer.index(cs.SHIFT_TAB_ESCAPE)
                del buffer[idx : idx + len(cs.SHIFT_TAB_ESCAPE)]
                app_context.session.cycle_permission_mode()

        loop.add_reader(fd, on_input)
        try:
            yield
        finally:
            try:
                loop.remove_reader(fd)
            except Exception:  # noqa: S110 - best-effort; the terminal restore below must still run
                pass
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, original)
        except (termios.error, OSError):
            pass


@contextmanager
def _thinking_with_status_bar(message: str):
    spinner = Spinner("dots", text=Text.from_markup(message))
    separator = Text(
        cs.STATUS_BAR_SEPARATOR_CHAR * _terminal_columns(),
        style=cs.STATUS_BAR_SEPARATOR_COLOR,
    )

    def render() -> Group:
        return Group(separator, spinner, _rich_status_bar())

    with (
        Live(
            render(),
            console=app_context.console,
            refresh_per_second=4,
            transient=True,
        ) as live,
        _shift_tab_listener(),
    ):

        async def _refresh_bar() -> None:
            while True:
                live.update(render())
                await asyncio.sleep(0.25)

        refresh_task = asyncio.get_running_loop().create_task(_refresh_bar())
        try:
            yield live
        finally:
            refresh_task.cancel()


def _input_keybindings() -> KeyBindings:
    bindings = KeyBindings()

    @bindings.add(cs.KeyBinding.CTRL_J)
    def submit(event: KeyPressEvent) -> None:
        event.app.exit(result=event.app.current_buffer.text)

    @bindings.add(cs.KeyBinding.CTRL_E)
    def submit_ctrl_e(event: KeyPressEvent) -> None:
        event.app.exit(result=event.app.current_buffer.text)

    @bindings.add(cs.KeyBinding.ENTER)
    def new_line(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    @bindings.add(cs.KeyBinding.CTRL_C)
    def keyboard_interrupt(event: KeyPressEvent) -> None:
        event.app.exit(exception=KeyboardInterrupt)

    @bindings.add(cs.KeyBinding.SHIFT_TAB)
    def toggle_permission_mode(event: KeyPressEvent) -> None:
        app_context.session.cycle_permission_mode()
        event.app.invalidate()

    # This prompt is multiline, so the arrow keys belong to the buffer while
    # there is somewhere to move. Only on the first (or last) row do they
    # fall through to history -- binding them unconditionally would make a
    # half-written multiline question uneditable (issue #1495).
    @bindings.add(cs.KeyBinding.UP)
    def history_previous(event: KeyPressEvent) -> None:
        buffer = event.current_buffer
        if buffer.document.cursor_position_row == 0:
            buffer.history_backward(count=event.arg)
        else:
            buffer.cursor_up(count=event.arg)

    @bindings.add(cs.KeyBinding.DOWN)
    def history_next(event: KeyPressEvent) -> None:
        buffer = event.current_buffer
        if buffer.document.cursor_position_row == buffer.document.line_count - 1:
            buffer.history_forward(count=event.arg)
        else:
            buffer.cursor_down(count=event.arg)

    return bindings


@lru_cache(maxsize=1)
def _input_history() -> History:
    """The chat history, owned separately from the prompt that reads it.

    Kept apart from `_input_session` deliberately. Persistence across turns
    is the property that matters (issue #1495), and holding it here lets it
    be exercised without constructing a `PromptSession` -- which attaches to
    the console and, on a headless CI runner, can block until the job times
    out.
    """
    return InMemoryHistory()


def _input_session() -> PromptSession[str]:
    """The chat prompt, built fresh each turn over the persistent history.

    `get_multiline_input` previously called the bare `prompt()` function,
    whose own docstring says it "will create a new PromptSession" and which
    passes `history=None`. Every turn therefore started with an empty
    history and the up arrow had nothing to recall (issue #1495). Passing
    `_input_history()` is what fixes that; the session itself is deliberately
    NOT cached.

    `PromptSession` binds its `Application` to the ambient app session's
    input and output at construction, so a cached one keeps reading the
    console it was born under. Across two app sessions that means the
    second prompt reads the first one's input; when that input is a closed
    pipe, POSIX returns EOF but a Win32 pipe blocks, which timed out the
    Windows CI job at thirty minutes. Rebuilding per turn is what the bare
    `prompt()` did all along and costs nothing at human typing speed.
    """
    return PromptSession(history=_input_history())


def _remember_input(history: History, text: str) -> None:
    """Append `text` to `history`, skipping blanks and immediate repeats.

    Blank entries would push the real previous message out of reach for
    anyone holding Ctrl+J on an empty buffer, and a repeated question
    should not cost two up-arrows to recall.
    """
    stripped = text.strip()
    if not stripped:
        return
    if stripped in list(history.get_strings())[-1:]:
        return
    history.append_string(stripped)


def get_multiline_input(prompt_text: str = cs.PROMPT_ASK_QUESTION) -> str:
    session = _input_session()
    clean_prompt = Text.from_markup(prompt_text).plain

    print_formatted_text(
        HTML(
            "<ansigreen><b>{prompt}</b></ansigreen> <ansiyellow>{hint}</ansiyellow>: ".format(
                prompt=clean_prompt,
                hint="(Press Ctrl+J or Ctrl+E to submit, Enter for new line, Shift+Tab to toggle mode)",
            )
        )
    )

    result = session.prompt(
        "",
        multiline=True,
        key_bindings=_input_keybindings(),
        wrap_lines=True,
        style=ORANGE_STYLE,
        bottom_toolbar=_status_bar_label,
        refresh_interval=0.5,
    )
    if result is None:
        raise EOFError
    stripped: str = result.strip()
    _remember_input(session.history, stripped)
    return stripped


def _switched_model_config(
    base_config: ModelConfig, provider_name: str, model_id: str
) -> ModelConfig:
    if provider_name == base_config.provider:
        config = replace(base_config, model_id=model_id)
    else:
        # The endpoint, key and project settings belong to the previous
        # provider: carried across, an OpenAI model would be sent to a local
        # Ollama endpoint, so a new provider starts from its own defaults.
        # The key is the one the provider itself falls back to, so the token
        # counter, which reads `api_key` directly, sends that same key rather
        # than none (issue #2195).
        config = ModelConfig(
            provider=provider_name,
            model_id=model_id,
            api_key=provider_env_api_key(provider_name),
        )
    # An env-configured Ollama role may leave its endpoint unset.
    if provider_name == cs.Provider.OLLAMA and not config.endpoint:
        config = replace(
            config, endpoint=settings.ollama_endpoint, api_key=cs.DEFAULT_API_KEY
        )
    return config


def _create_model_from_string(
    model_string: str, current_override_config: ModelConfig | None = None
) -> tuple[Model, str, ModelConfig]:
    base_config = current_override_config or settings.active_orchestrator_config

    if cs.CHAR_COLON not in model_string:
        raise ValueError(ex.MODEL_FORMAT_INVALID)
    provider_name, model_id = (
        p.strip() for p in settings.parse_model_string(model_string)
    )
    if not model_id:
        raise ValueError(ex.MODEL_ID_EMPTY)
    if not provider_name:
        raise ValueError(ex.PROVIDER_EMPTY)

    config = _switched_model_config(base_config, provider_name, model_id)

    canonical_string = f"{provider_name}{cs.CHAR_COLON}{model_id}"
    provider = get_provider_from_config(config)
    return provider.create_model(model_id), canonical_string, config


def _handle_model_command(
    command: str,
    current_model: Model | None,
    current_model_string: str | None,
    current_config: ModelConfig | None,
) -> tuple[Model | None, str | None, ModelConfig | None]:
    parts = command.strip().split(maxsplit=1)
    arg = parts[1].strip() if len(parts) > 1 else None

    if not arg:
        if current_model_string:
            display_model = current_model_string
        else:
            config = settings.active_orchestrator_config
            display_model = f"{config.provider}{cs.CHAR_COLON}{config.model_id}"
        app_context.console.print(
            f"[bold cyan]Current model: {display_model}[/bold cyan]"
        )
        return current_model, current_model_string, current_config

    if arg.lower() == "help":
        app_context.console.print(
            "[bold yellow]Usage: /model <provider:model> (e.g., /model google:gemini-3.1-pro-preview)[/bold yellow]"
        )
        return current_model, current_model_string, current_config

    try:
        new_model, canonical_model_string, new_config = _create_model_from_string(
            arg, current_config
        )
        logger.info(f"Model switched to: {canonical_model_string}")
        app_context.console.print(
            f"[bold green]Model switched to: {canonical_model_string}[/bold green]"
        )
        return new_model, canonical_model_string, new_config
    except (ValueError, AssertionError) as e:
        logger.error(f"Failed to switch model: {e}")
        app_context.console.print(f"[bold red]Failed to switch model: {e}[/bold red]")
        return current_model, current_model_string, current_config


def _dispatch_local_command(
    stripped_question: str,
    command: str,
    current: tuple[Model | None, str | None, ModelConfig | None],
) -> tuple[Model | None, str | None, ModelConfig | None] | None:
    """Run a slash command handled in-process; None means not a local command."""
    if command == cs.MODEL_COMMAND_PREFIX:
        return _handle_model_command(stripped_question, *current)
    if command == cs.HELP_COMMAND:
        app_context.console.print(cs.UI_HELP_COMMANDS)
        return current
    return None


def _session_question_text(question: str) -> str:
    if not app_context.session.cancelled:
        return question
    question_text = question + get_session_context()
    app_context.session.reset_cancelled()
    return question_text


async def _run_interactive_loop(
    rag_agent: Agent[None, str | DeferredToolRequests],
    message_history: list[ModelMessage],
    project_root: Path,
    config: AgentLoopUI,
    input_prompt: str,
    tool_names: ConfirmationToolNames,
    initial_question: str | None = None,
) -> None:
    init_session_log(project_root)
    question = initial_question or ""
    model_override: Model | None = None
    model_override_string: str | None = None
    model_override_config: ModelConfig | None = None

    while True:
        try:
            if not initial_question or question != initial_question:
                question = await asyncio.to_thread(get_multiline_input, input_prompt)

            stripped_question = question.strip()
            stripped_lower = stripped_question.lower()

            if stripped_lower in cs.EXIT_COMMANDS:
                break

            if not stripped_question:
                initial_question = None
                continue

            handled = _dispatch_local_command(
                stripped_question,
                stripped_lower.split(maxsplit=1)[0],
                (model_override, model_override_string, model_override_config),
            )
            if handled is not None:
                model_override, model_override_string, model_override_config = handled
                initial_question = None
                continue

            log_session_event(f"{'USER: '}{question}")

            user_prompt: str | list[UserContent] = _build_user_prompt(
                _session_question_text(question)
            )

            await _run_agent_response_loop(
                rag_agent,
                message_history,
                user_prompt,
                config,
                tool_names,
                model_override,
                model_override_config,
            )

            initial_question = None

        # Ctrl+D on an empty prompt, or the terminal's input closing, raises
        # EOFError: leave as Ctrl+C does. Reported as an unexpected error, it
        # printed a traceback and re-prompted, forever once input had closed
        # (issue #2917).
        except (KeyboardInterrupt, EOFError):
            break
        except Exception as e:
            logger.exception(ls.UNEXPECTED.format(error=e))
            app_context.console.print(
                f"[bold red]An unexpected error occurred: {e}[/bold red]"
            )


async def run_chat_loop(
    rag_agent: Agent[None, str | DeferredToolRequests],
    message_history: list[ModelMessage],
    project_root: Path,
    tool_names: ConfirmationToolNames,
) -> None:
    await _run_interactive_loop(
        rag_agent,
        message_history,
        project_root,
        CHAT_LOOP_UI,
        style(cs.PROMPT_ASK_QUESTION, cs.Color.CYAN),
        tool_names,
    )


def _update_single_model_setting(role: cs.ModelRole, model_string: str) -> None:
    provider, model = settings.parse_model_string(model_string)

    match role:
        case cs.ModelRole.ORCHESTRATOR:
            current_config = settings.active_orchestrator_config
            set_method = settings.set_orchestrator
        case cs.ModelRole.CYPHER:
            current_config = settings.active_cypher_config
            set_method = settings.set_cypher

    config = _switched_model_config(current_config, provider, model)
    set_method(config.provider, config.model_id, **config.to_update_kwargs())


def update_model_settings(
    orchestrator: str | None,
    cypher: str | None,
) -> None:
    if orchestrator:
        _update_single_model_setting(cs.ModelRole.ORCHESTRATOR, orchestrator)
    if cypher:
        _update_single_model_setting(cs.ModelRole.CYPHER, cypher)


def _stream_rows(f: IO[str], rows: Iterable[dict]) -> int:
    """Write *rows* as compact JSON array elements; return how many there were."""
    count = 0
    for row in rows:
        if count:
            f.write(", ")
        f.write(json.dumps(row, ensure_ascii=False))
        count += 1
    return count


def _write_graph_json(
    ingestor: MemgraphIngestor, output_path: Path, project_names: Sequence[str]
) -> GraphMetadata:
    """Write the export one id-range page at a time (issue #3149).

    A finished export replaces the file in one step, so a failed or a second
    export never leaves half of one behind. What is no regular file (a pipe,
    `/dev/stdout`) cannot be replaced and is written straight to.
    """
    try:
        target = output_path.stat().st_mode
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        target_mode = 0o666 & ~umask
    else:
        if not stat.S_ISREG(target):
            # By the path as given: `/dev/stdout` leads to a pipe that has no
            # path of its own to resolve to.
            with open(output_path, "w", encoding=cs.ENCODING_UTF8) as f:
                return _write_graph_rows(f, ingestor, project_names)
        target_mode = stat.S_IMODE(target)
    # The file a symbolic link names is what an export writes, not the link.
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=".cgr-export-",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=cs.ENCODING_UTF8) as f:
            metadata = _write_graph_rows(f, ingestor, project_names)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, target_mode)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return metadata


def _write_graph_rows(
    f: IO[str], ingestor: MemgraphIngestor, project_names: Sequence[str]
) -> GraphMetadata:
    """The export's JSON, in the shape ``graph_loader`` and the SDK snippet read
    ({"nodes": [...], "relationships": [...], "metadata": {...}}).

    The rows stream from the ingestor in bounded pages instead of being
    collected in memory first, and the metadata, whose totals are only known
    once every row is written, closes the object.
    """
    f.write('{"nodes": [')
    total_nodes = _stream_rows(f, ingestor.iter_export_nodes(project_names))
    f.write('], "relationships": [')
    total_relationships = _stream_rows(
        f, ingestor.iter_export_relationships(project_names)
    )
    metadata = ingestor.export_graph_metadata(
        project_names, total_nodes, total_relationships
    )
    f.write('], "metadata": ')
    f.write(json.dumps(metadata, ensure_ascii=False))
    f.write("}")
    return metadata


def export_graph_to_file(
    ingestor: MemgraphIngestor, output: str, project_names: Sequence[str] = ()
) -> bool:
    output_path = Path(output)

    try:
        metadata = _write_graph_json(ingestor, output_path, project_names)
        app_context.console.print(
            f"[bold green]Graph exported successfully to: {output_path.absolute()}[/bold green]"
        )
        app_context.console.print(
            f"[bold cyan]Export contains {metadata[cs.KEY_TOTAL_NODES]} nodes and {metadata[cs.KEY_TOTAL_RELATIONSHIPS]} relationships[/bold cyan]"
        )
        return True

    except Exception as e:
        app_context.console.print(f"[bold red]Failed to export graph: {e}[/bold red]")
        # The one line above is the report; a traceback at ERROR was ~200
        # lines of frames and locals for a mistyped path (issue #2410).
        logger.opt(exception=e).debug(ls.EXPORT_ERROR.format(error=e))
        return False


def detect_excludable_directories(repo_path: Path) -> set[str]:
    detected: set[str] = set()
    queue: deque[tuple[Path, int]] = deque([(repo_path, 0)])
    while queue:
        current, depth = queue.popleft()
        if depth > cs.INTERACTIVE_BFS_MAX_DEPTH:
            continue
        try:
            entries = list(current.iterdir())
        except PermissionError:
            continue
        for path in entries:
            # Only directories the walk can reach are offered: it follows no
            # link (issue #2451).
            if not path.is_dir() or is_symlink_entry(path):
                continue
            if path.name in cs.IGNORE_PATTERNS:
                detected.add(path.relative_to(repo_path).as_posix())
            else:
                queue.append((path, depth + 1))
    return detected


def _get_grouping_key(path: str) -> str:
    parts = Path(path).parts
    if not parts:
        return "."
    for part in parts:
        if part in cs.IGNORE_PATTERNS:
            return part
    return parts[0]


def _group_paths_by_pattern(paths: set[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for path in paths:
        key = _get_grouping_key(path)
        if key not in groups:
            groups[key] = []
        groups[key].append(path)
    for group_paths in groups.values():
        group_paths.sort()
    return groups


def _format_nested_count(count: int) -> str:
    template = "{count} dir" if count == 1 else "{count} dirs"
    return template.format(count=count)


def _display_grouped_table(groups: dict[str, list[str]]) -> list[str]:
    sorted_roots = sorted(groups.keys())
    table = Table(
        title=style(
            "Detected Directories (will be excluded unless kept)", cs.Color.CYAN
        )
    )
    table.add_column(cs.INTERACTIVE_COL_NUM, style=cs.Color.YELLOW, width=4)
    table.add_column("Pattern")
    table.add_column("Nested", style="dim")

    for i, root in enumerate(sorted_roots, 1):
        nested_count = len(groups[root])
        table.add_row(str(i), root, _format_nested_count(nested_count))

    app_context.console.print(table)
    app_context.console.print(
        style(
            "These directories would normally be excluded. Options: 'all' (keep all), 'none' (keep none), numbers like '1,3' (keep groups), or '1e' to expand group 1",
            cs.Color.YELLOW,
            cs.StyleModifier.NONE,
        )
    )
    return sorted_roots


def _display_nested_table(pattern: str, paths: list[str]) -> None:
    title = f"Nested paths in '{pattern}'"
    table = Table(title=style(title, cs.Color.CYAN))
    table.add_column(cs.INTERACTIVE_COL_NUM, style=cs.Color.YELLOW, width=4)
    table.add_column("Path")

    for i, path in enumerate(paths, 1):
        table.add_row(str(i), path)

    app_context.console.print(table)
    prompt_tpl = (
        "Select paths to keep from '{pattern}'. "
        "Options: 'all', 'none', or numbers like '1,3'"
    )
    app_context.console.print(
        style(
            prompt_tpl.format(pattern=pattern),
            cs.Color.YELLOW,
            cs.StyleModifier.NONE,
        )
    )


def _prompt_nested_selection(pattern: str, paths: list[str]) -> set[str]:
    _display_nested_table(pattern, paths)

    response = Prompt.ask(
        style(cs.INTERACTIVE_PROMPT_KEEP, cs.Color.CYAN),
        default=cs.INTERACTIVE_KEEP_NONE,
    )

    if response.lower() == cs.INTERACTIVE_KEEP_ALL:
        return set(paths)
    if response.lower() == cs.INTERACTIVE_KEEP_NONE:
        return set()

    selected: set[str] = set()
    for part in response.split(","):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            idx = int(part) - 1
            if 0 <= idx < len(paths):
                selected.add(paths[idx])
            else:
                logger.warning(ls.EXCLUDE_INVALID_INDEX.format(index=part))
        else:
            logger.warning(ls.EXCLUDE_INVALID_INPUT.format(input=part))

    return selected


def _parse_keep_selection(response: str) -> tuple[list[int], list[int]]:
    """Split a keep-prompt answer into zero-based expand and plain indices."""
    expand_requests: list[int] = []
    regular_selections: list[int] = []

    for raw_part in response.split(","):
        part = raw_part.strip().lower()
        if not part:
            continue

        if part.endswith(cs.INTERACTIVE_EXPAND_SUFFIX) and part[:-1].isdigit():
            expand_requests.append(int(part[:-1]) - 1)
        elif part.isdigit():
            regular_selections.append(int(part) - 1)
        else:
            logger.warning(ls.EXCLUDE_INVALID_INPUT.format(input=part))

    return expand_requests, regular_selections


def _selected_roots(indices: list[int], sorted_roots: list[str]) -> list[str]:
    roots: list[str] = []
    for idx in indices:
        if 0 <= idx < len(sorted_roots):
            roots.append(sorted_roots[idx])
        else:
            logger.warning(ls.EXCLUDE_INVALID_INDEX.format(index=idx + 1))
    return roots


def prompt_for_unignored_directories(
    repo_path: Path,
    cli_excludes: list[str] | None = None,
) -> frozenset[str]:
    detected = detect_excludable_directories(repo_path)
    cgrignore = load_ignore_patterns(repo_path)
    cli_patterns = frozenset(cli_excludes) if cli_excludes else frozenset()
    # An ordered .gitignore block is offered by its exclude lines, as before.
    exclude_lines = frozenset(
        line
        for pattern in cgrignore.exclude
        for line in ordered_block_lines(pattern)
        if not line.startswith("!")
    )
    pre_excluded = cli_patterns | exclude_lines

    if not detected and not pre_excluded:
        return cgrignore.unignore

    all_candidates = detected | pre_excluded
    groups = _group_paths_by_pattern(all_candidates)
    sorted_roots = _display_grouped_table(groups)

    response = Prompt.ask(
        style(cs.INTERACTIVE_PROMPT_KEEP, cs.Color.CYAN),
        default=cs.INTERACTIVE_KEEP_NONE,
    )

    if response.lower() == cs.INTERACTIVE_KEEP_ALL:
        kept = frozenset(all_candidates)
    elif response.lower() == cs.INTERACTIVE_KEEP_NONE:
        kept = frozenset()
    else:
        expand_requests, regular_selections = _parse_keep_selection(response)
        selected: set[str] = set()
        for root in _selected_roots(expand_requests, sorted_roots):
            selected.update(_prompt_nested_selection(root, groups[root]))
        for root in _selected_roots(regular_selections, sorted_roots):
            selected.update(groups[root])
        kept = frozenset(selected)

    # A path both excluded and unignored in `.cgrignore` is still excluded
    # (its excludes win), so it counts as new.
    _offer_to_save_keeps(
        repo_path, kept - (cgrignore.unignore - exclude_lines), exclude_lines
    )
    return kept | cgrignore.unignore


def _offer_to_save_keeps(
    repo_path: Path, new_keeps: frozenset[str], exclude_lines: frozenset[str]
) -> None:
    """Offer to save new keeps to `.cgrignore` so later syncs keep them too.

    Otherwise a choice made here holds for this run only: the next ordinary
    sync reads the exclusions from `.cgrignore` alone and removes the kept
    directories from the graph again (#2448). A kept path that `.cgrignore`
    itself excludes needs that line removed, not a `!` line beside it:
    `.cgrignore` excludes beat its `!` lines (review of PR 2510).
    """
    blocked = _keeps_still_excluded(repo_path, new_keeps)
    if blocked:
        listing = cs.SEPARATOR_COMMA_SPACE.join(
            f"{path} (excluded by {cs.SEPARATOR_COMMA_SPACE.join(patterns)})"
            for path, patterns in blocked.items()
        )
        app_context.console.print(
            style(
                f"Not kept: {listing}. Each is still excluded by the line shown in .cgrignore or .gitignore, and an exclusion wins over any keep. To keep one, narrow or remove that line.",
                cs.Color.YELLOW,
            )
        )
        new_keeps = new_keeps - frozenset(blocked)
    if not new_keeps:
        return
    lines = [f"{'!'}{path}" for path in sorted(new_keeps)]
    listing = cs.SEPARATOR_COMMA_SPACE.join(lines)
    lifted = sorted(new_keeps & exclude_lines)
    lifted_listing = cs.SEPARATOR_COMMA_SPACE.join(lifted)
    prompt = f"Save {listing} to .cgrignore so every later sync keeps them too?"
    if lifted:
        prompt = f"Save {listing} to .cgrignore and remove its {lifted_listing} exclusion, so every later sync keeps them too?"
    ignore_file = repo_path / CGRIGNORE_FILENAME
    if not Confirm.ask(style(prompt, cs.Color.CYAN), default=True):
        declined = f"Kept for this run only: the next sync without --interactive-setup excludes them again. To keep them, add {listing} to {CGRIGNORE_FILENAME}."
        if lifted:
            declined = f"{lifted_listing} is still excluded: {CGRIGNORE_FILENAME} excludes it, and its exclusions win over any keep. To keep it, remove that line from {CGRIGNORE_FILENAME}."
        app_context.console.print(style(declined, cs.Color.YELLOW))
        return
    try:
        with repo_write_lock(repo_path):
            _merge_keeps_into_ignore_file(ignore_file, lines, frozenset(lifted))
    except OSError as e:
        app_context.console.print(
            style(
                f"Could not write {CGRIGNORE_FILENAME} ({e}); the choice is kept for this run only.",
                cs.Color.YELLOW,
            )
        )
        return
    saved = f"Saved {listing} to {CGRIGNORE_FILENAME}; every later sync keeps them."
    if lifted:
        saved = f"Saved {listing} to {CGRIGNORE_FILENAME} and removed its {lifted_listing} exclusion; every later sync keeps them."
    app_context.console.print(style(saved, cs.Color.GREEN))


def _keeps_still_excluded(
    repo_path: Path, new_keeps: frozenset[str]
) -> dict[str, list[str]]:
    """The keeps an exclusion other than their own line still matches.

    Saving lifts only an exclusion written exactly as the kept path. Another
    one that matches it (`bin/` for a kept `app/bin`, or `generated/` for a
    kept `generated/node_modules`, since a `!` line cannot keep a path inside
    an excluded directory) still wins after the save, on this run and every
    later sync, so the keep must not be reported saved (Greptile review of
    PR 2510). Removing that line instead would also bring in every other
    path it excludes, which nobody chose. The ignore files are read as a
    later sync reads them, so a `.gitignore` with `!` lines is judged line
    by line too. A blocked keep's own line stays, and may in turn block
    another, hence the loop.
    """
    blocked: dict[str, list[str]] = {}
    while True:
        remaining = excludes_once_kept(repo_path, new_keeps - frozenset(blocked))
        found = {
            keep: patterns
            for keep in sorted(new_keeps)
            if (patterns := _exclusions_of_kept_dir(keep, remaining))
        }
        if found.keys() == blocked.keys():
            return found
        blocked = found


def _exclusions_of_kept_dir(keep: str, excludes: frozenset[str]) -> list[str]:
    directory = f"{keep.strip().strip(cs.SEPARATOR_SLASH)}{cs.SEPARATOR_SLASH}"
    return sorted(exclusions_matching(directory, excludes))


def _merge_keeps_into_ignore_file(
    ignore_file: Path, keep_lines: list[str], lifted: frozenset[str]
) -> None:
    """Add `keep_lines` to `ignore_file` and drop its `lifted` exclusions.

    Called under the tree's write lock, and reads the file there rather than
    reusing what the prompt saw: two setups saving at once each read the old
    file before either replaced it, so the later save dropped the other's
    keep (Greptile review of PR 2510).

    Each line is read as a sync reads it, past a byte-order mark and with an
    escaped trailing space kept, so a lifted exclusion is found (#3723, #3724).
    """
    existing = (
        ignore_file.read_text(encoding=cs.ENCODING_UTF8_SIG)
        if ignore_file.is_file()
        else ""
    )
    original = existing.splitlines()
    lines = [line for line in original if trim_ignore_line(line) not in lifted]
    present = {trim_ignore_line(line) for line in lines}
    added = [line for line in keep_lines if line not in present]
    if added:
        lines += ["# Kept by `cgr --interactive-setup`", *added]
    if lines != original:
        _replace_ignore_file(ignore_file, "".join(f"{line}\n" for line in lines))


def _replace_ignore_file(ignore_file: Path, content: str) -> None:
    """Replace `ignore_file` with `content`, or leave it as it was.

    Written beside it and then moved over it: writing in place truncates
    first, so a write that failed part-way (a full disk) would lose the
    rules already there (review of PR 2510).
    """
    # Created exclusively under a fresh name: a fixed name could already be
    # a link the repository ships, and writing through it would overwrite
    # whatever it points at (review of PR 2510, CWE-377).
    fd, temp_name = tempfile.mkstemp(
        prefix=f"{ignore_file.name}.", suffix=cs.TMP_EXTENSION, dir=ignore_file.parent
    )
    temp_file = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding=cs.ENCODING_UTF8) as handle:
            handle.write(content)
        # mkstemp makes the file 0600; keep the mode a checkout file has.
        mode = (
            stat.S_IMODE(ignore_file.stat().st_mode)
            if ignore_file.is_file()
            else cs.CGRIGNORE_FILE_MODE
        )
        temp_file.chmod(mode)
        os.replace(temp_file, ignore_file)
    except OSError:
        temp_file.unlink(missing_ok=True)
        raise


def _validate_provider_config(role: cs.ModelRole, config: ModelConfig) -> None:
    """Fail fast at startup when a model role is misconfigured."""
    from .providers.base import get_provider_from_config, validate_model_id

    try:
        provider = get_provider_from_config(config)
        provider.validate_config()
        # Credentials only get you as far as a 404: `validate_config` takes
        # no model id, so a typo used to surface as a raw provider error at
        # the first query instead of here (issue #1492).
        validate_model_id(config)
    except Exception as e:
        raise ValueError(f"{role.value.title()} configuration error: {e}") from e


def _cli_query_scope(active_projects: list[str] | None) -> str | None:
    """The project a CLI session's graph queries are restricted to, if any.

    EXACTLY one active project, not the first of several: a session that
    activated more than one asked for all of them, and narrowing to one
    would silently drop results the user deliberately included.

    The CLI shares the cross-project bleed the MCP server had (issue
    #1494); it is simply less visible when a session points at one repo.
    """
    if not active_projects or len(active_projects) != 1:
        return None
    return active_projects[0]


def _initialize_services_and_agent(
    repo_path: str,
    ingestor: ReadOnlyQueryProtocol,
    active_projects: list[str] | None = None,
    after_write: AfterWrite | None = None,
) -> tuple[Agent[None, str | DeferredToolRequests], ConfirmationToolNames, str]:
    """Build the orchestrator, its tools, and the shared session services.

    Tools returning repository content share one `ReadContentRecord`, and web
    search is deliberately absent from the orchestrator: it belongs to the
    research sub-agent instead (issue #1128).
    """
    # Fail closed: `None` is a session with no scope at all (`cgr optimize`),
    # but an empty list is a scope that came out empty, such as a workspace
    # with no repositories, and the prompts and the query tool below would
    # read it as every project in the graph (Greptile review of PR 2507).
    if active_projects is not None and not active_projects:
        raise ValueError(
            "The assistant has no project to work on: an empty project scope would cover every project in the graph."
        )
    _validate_provider_config(
        cs.ModelRole.ORCHESTRATOR, settings.active_orchestrator_config
    )
    _validate_provider_config(cs.ModelRole.CYPHER, settings.active_cypher_config)

    cypher_generator = CypherGenerator(active_projects=active_projects)
    code_retriever = CodeRetriever(project_root=repo_path, ingestor=ingestor)
    file_reader = FileReader(project_root=repo_path)
    file_writer = FileWriter(files=file_reader.files)
    file_editor = FileEditor(files=file_reader.files)
    shell_commander = ShellCommander(
        project_root=repo_path,
        timeout=settings.SHELL_COMMAND_TIMEOUT,
        is_yolo=app_context.session.is_yolo,
    )
    directory_lister = DirectoryLister(project_root=repo_path)
    ast_grep_service = AstGrepService(project_root=repo_path)

    # Tools returning raw repository content feed this record; the web search
    # egress gate refuses queries carrying verbatim spans of it (issue #1128).
    read_record = ReadContentRecord()

    query_tool = create_query_tool(
        ingestor,
        cypher_generator,
        app_context.console,
        project_name=_cli_query_scope(active_projects),
    )
    code_tool = create_code_retrieval_tool(code_retriever, read_record)
    file_reader_tool = create_file_reader_tool(file_reader, read_record)
    file_writer_tool = create_file_writer_tool(file_writer, after_write)
    file_editor_tool = create_file_editor_tool(file_editor, after_write)
    shell_command_tool = create_shell_command_tool(shell_commander, read_record)
    directory_lister_tool = create_directory_lister_tool(directory_lister)
    semantic_search_tool = create_semantic_search_tool(ingestor)
    function_source_tool = create_get_function_source_tool(ingestor, read_record)
    structural_search_tool = create_structural_search_tool(
        ast_grep_service, read_record
    )
    structural_editor_tool = create_structural_editor_tool(
        ast_grep_service, read_record
    )
    find_duplicates_tool = create_find_duplicates_tool(ingestor)

    agentic_tools = [
        query_tool,
        code_tool,
        file_reader_tool,
        file_writer_tool,
        file_editor_tool,
        shell_command_tool,
        directory_lister_tool,
        semantic_search_tool,
        function_source_tool,
        structural_search_tool,
        structural_editor_tool,
        find_duplicates_tool,
    ]

    # Web search is deliberately NOT an orchestrator tool (issue #1128): it
    # lives alone in a leaf research sub-agent, so external web content never
    # shares a context with repository reads and shell. The orchestrator gets
    # a `research` delegation tool whose summary crosses back as data. The
    # search backend registers unconditionally as before: keyless DuckDuckGo
    # by default, WEB_SEARCH_PROVIDER=serpdive (with SERPDIVE_API_KEY) opt-in.
    # Built lazily on first research call: constructing the sub-agent's model
    # validates the provider (an Ollama liveness probe, for one), which
    # ordinary sessions should not pay for when they never research anything.
    def _build_research_agent() -> Agent:
        """Construct the research sub-agent with web_search as its only tool."""
        return create_research_agent(
            [create_web_search_tool(make_web_searcher(), read_record)]
        )

    agentic_tools.append(
        create_research_tool(
            _build_research_agent, read_record, on_usage=_absorb_research_usage
        )
    )

    confirmation_tool_names = ConfirmationToolNames(
        replace_code=file_editor_tool.name,
        create_file=file_writer_tool.name,
        shell_command=shell_command_tool.name,
        structural_replace=structural_editor_tool.name,
    )

    rag_agent, system_prompt = create_rag_orchestrator(
        tools=agentic_tools,
        project_root=Path(repo_path),
        load_instructions=app_context.session.load_cgr_instructions,
        active_projects=active_projects,
    )
    return rag_agent, confirmation_tool_names, system_prompt


def main_single_query(
    repo_path: str,
    batch_size: int,
    question: str,
    active_projects: list[str] | None = None,
    output_format: cs.QueryFormat = cs.QueryFormat.TABLE,
) -> None:
    _setup_common_initialization(repo_path)
    # Override logger to stderr so stdout is clean for scripted output
    logger.remove()
    logger.add(
        sys.stderr,
        level="ERROR",
        format=cs.LOG_FORMAT,
        backtrace=False,
        diagnose=False,
    )

    with connect_memgraph(batch_size) as ingestor:
        rag_agent, _, _ = _initialize_services_and_agent(
            repo_path, ingestor, active_projects=active_projects
        )
        # The same rule as the chat loop's prompt, with no one to prompt:
        # --no-confirm (or YOLO) approves, anything else is denied.
        approve = not app_context.session.confirm_edits or app_context.session.is_yolo()
        answer = asyncio.run(
            run_to_text_answer(
                rag_agent,
                question,
                approve=approve,
                denial=cs.ASK_AGENT_APPROVAL_DENIED,
            )
        )
        if output_format == cs.QueryFormat.JSON:
            payload = QueryJsonOutput(query=question, response=answer)
            print(json.dumps(payload, ensure_ascii=False))  # noqa: T201
        else:
            print(answer)  # noqa: T201


def _visible(text: str) -> str:
    return "".join(
        ch
        if ch in "\n\t" or ch.isprintable()
        else cs.UI_ESCAPED_CHAR.format(code=ord(ch))
        for ch in text
    )


def _confirm_repo_instructions(repo_path: Path) -> None:
    """Ask before the repository's .cgr.md reaches the system prompt.

    Whoever can commit to the repository wrote it, and GHSA-2rr7-8xrw-gmhr
    used it to plant a git backdoor. The approval is pinned to the content,
    so a changed file is shown again; declining keeps the session going
    without it (issue #3456).
    """
    if not app_context.session.load_cgr_instructions:
        return
    if (repo := repo_instructions(repo_path)) is None or repo.trusted:
        return
    title = (
        "{path}: changed since you approved it"
        if repo.approved
        else "{path}: project instructions, not approved yet"
    )
    app_context.console.print(
        Panel(
            Text(_visible(repo.body)),
            # The repository's folder and the file: the configuration table
            # above already names the full path.
            title=Text(title.format(path=Path(repo.path.parent.name, repo.path.name))),
            border_style=cs.Color.YELLOW,
        )
    )
    try:
        approved = Confirm.ask(
            style(
                "This file comes from the repository and goes into the agent's system prompt. Load it",
                cs.Color.CYAN,
            ),
            default=False,
            console=app_context.console,
        )
    except EOFError:
        approved = False
    if approved:
        approve_repo_instructions(repo)
    else:
        app_context.console.print(
            style(
                "Continuing without the repository's .cgr.md. You will be asked again next session.",
                cs.Color.YELLOW,
            )
        )


async def main_async(
    repo_path: str,
    batch_size: int,
    active_projects: list[str] | None = None,
    show_config_table: bool = True,
    pre_chat_sync: Callable[[], None] | None = None,
    pre_chat_sync_message: str = cs.MSG_SYNCING_KNOWLEDGE_GRAPH,
    project_name: str | None = None,
    project_named: bool = False,
) -> None:
    project_root = _setup_common_initialization(repo_path)

    if show_config_table:
        table = _create_configuration_table(repo_path)
        app_context.console.print(table)

    _confirm_repo_instructions(project_root)

    async with connect_memgraph(batch_size) as ingestor:
        app_context.console.print(style(cs.MSG_CONNECTED_MEMGRAPH, cs.Color.GREEN))
        app_context.console.print(
            Panel(
                style(
                    "Ask questions about your codebase graph. Type 'exit' or 'quit' to end.",
                    cs.Color.YELLOW,
                ),
                border_style=cs.Color.YELLOW,
            )
        )

        # The agent's approved writes reach the graph the way the MCP edit
        # tools' do, so later questions read the edited code (issue #2916).
        refresher = GraphRefresher(
            ingestor,
            project_root,
            project_name or derive_project_name(project_root),
            project_named,
        )
        rag_agent, tool_names, system_prompt = _initialize_services_and_agent(
            repo_path,
            ingestor,
            active_projects=active_projects,
            after_write=refresher.after_write,
        )
        _prime_context_token_counter(system_prompt)

        if pre_chat_sync is not None:
            await _run_pre_chat_sync(pre_chat_sync, pre_chat_sync_message)

        await run_chat_loop(rag_agent, [], project_root, tool_names)


async def _run_pre_chat_sync(task: Callable[[], None], message: str) -> None:
    logger.disable("codebase_rag")
    try:
        with _thinking_with_status_bar(message):
            await run_in_interruptible_thread(task)
    finally:
        logger.enable("codebase_rag")


async def main_optimize_async(
    language: str,
    target_repo_path: str,
    reference_document: str | None = None,
    orchestrator: str | None = None,
    cypher: str | None = None,
    batch_size: int | None = None,
) -> None:
    project_root = _setup_common_initialization(target_repo_path)

    update_model_settings(orchestrator, cypher)

    app_context.console.print(
        f"[bold cyan]Initializing optimization session for {language} codebase: {project_root}[/bold cyan]"
    )

    table = _create_configuration_table(
        str(project_root), "Optimization Session Configuration", language
    )
    app_context.console.print(table)

    effective_batch_size = settings.resolve_batch_size(batch_size)

    _confirm_repo_instructions(project_root)

    async with connect_memgraph(effective_batch_size) as ingestor:
        app_context.console.print(style(cs.MSG_CONNECTED_MEMGRAPH, cs.Color.GREEN))

        rag_agent, tool_names, system_prompt = _initialize_services_and_agent(
            target_repo_path, ingestor
        )
        _prime_context_token_counter(system_prompt)
        await run_optimization_loop(
            rag_agent, [], project_root, language, tool_names, reference_document
        )
