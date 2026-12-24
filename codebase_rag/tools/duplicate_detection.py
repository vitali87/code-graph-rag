"""Agentic tool exposing structural duplicate detection.

Runs the same engine as `cgr duplicates` and returns a text report the agent
can act on (read the members, propose the shared implementation).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from loguru import logger
from pydantic_ai import Tool

from .. import constants as cs
from .. import logs as ls
from .. import tool_errors as te
from ..cypher_queries import CYPHER_LIST_PROJECTS
from ..duplicates import collect_duplicates_with_coverage, default_duplicates_config
from ..types_defs import DuplicateGroup, DuplicatesReport
from . import tool_descriptions as td

if TYPE_CHECKING:
    from ..services import QueryProtocol


def _project_names(ingestor: QueryProtocol) -> list[str]:
    return [
        str(row.get(cs.KEY_NAME) or "")
        for row in ingestor.fetch_all(CYPHER_LIST_PROJECTS)
    ]


def _group_heading(number: int, group: DuplicateGroup) -> str:
    kind = group["kind"]
    low = cs.MSG_DUPLICATES_GROUP.format(
        number=number, kind=kind, similarity=group["similarity"]
    )
    high = cs.MSG_DUPLICATES_GROUP.format(
        number=number, kind=kind, similarity=group["max_similarity"]
    )
    # A `similar` cluster's members are linked through each other (issue
    # #2473), so one score would hide how far apart its links are.
    if low == high:
        return low
    return "{number}. {kind} ({similarity:.0%}-{max_similarity:.0%} similar):".format(
        number=number,
        kind=kind,
        similarity=group["similarity"],
        max_similarity=group["max_similarity"],
    )


def _exact_subgroup_lines(group: DuplicateGroup) -> list[str]:
    if group["kind"] != cs.KIND_SIMILAR:
        return []
    return [
        cs.MSG_DUPLICATES_EXACT_SUBGROUP.format(
            names=cs.SEPARATOR_COMMA_SPACE.join(names)
        )
        for names in group["exact_subgroups"]
    ]


def _format_groups(groups: list[DuplicateGroup], limit: int) -> list[str]:
    lines: list[str] = []
    for number, group in enumerate(groups[:limit], start=1):
        lines.append(_group_heading(number, group))
        lines.extend(
            "   - {qualified_name}  {path}:{start}-{end}".format(
                qualified_name=member["qualified_name"],
                path=member["path"],
                start=member["start_line"],
                end=member["end_line"],
            )
            for member in group["members"]
        )
        lines.extend(_exact_subgroup_lines(group))
    if len(groups) > limit:
        lines.append(
            f"... {len(groups) - limit} more group(s); raise limit to see them."
        )
    return lines


def _validation_error(threshold: float, min_size: int, limit: int) -> str | None:
    if not 0 <= threshold <= 1:
        return cs.MSG_DUPLICATES_BAD_THRESHOLD.format(threshold=threshold)
    if min_size < 1:
        return f"min_size must be at least 1; got {min_size}."
    if limit < 1:
        return f"limit must be at least 1; got {limit}."
    return None


def _render_report(
    report: DuplicatesReport,
    resolved: str,
    threshold: float,
    min_size: int,
    limit: int,
) -> str:
    groups = report.groups
    if not groups:
        response = f"No duplicated functions or methods found in project '{resolved}' (threshold {threshold}, min size {min_size})."
    else:
        lines = [
            f"Found {len(groups)} duplicate group(s) in project '{resolved}' (largest first; each function is in one group; 'exact' groups are certain copies, 'similar' groups link near-copies and carry a score range):",
            *_format_groups(groups, limit),
        ]
        response = "\n".join(lines)
    if report.skipped_symbols:
        skipped_line = f"{report.skipped_symbols} symbol(s) had no structural fingerprint and were not analyzed."
        response = f"{response}\n{skipped_line}"
    if report.generated_symbols:
        notice = cs.MSG_GENERATED_SYMBOLS.format(count=report.generated_symbols)
        response = f"{response}\n{notice}"
    if report.truncated:
        response = f"{response}\n{'Similar-group enumeration reached its cap; some qualifying groups may be missing. Narrow the scan with a higher threshold or min_size.'}"
    return response


async def _find_duplicates(
    ingestor: QueryProtocol,
    project: str | None,
    threshold: float,
    min_size: int,
    limit: int,
    include_generated: bool = False,
) -> str:
    # Every refusal is a ToolFailure, so the MCP server reports it with
    # `isError: true`; an agent reads the same text (issue #2785).
    error = _validation_error(threshold, min_size, limit)
    if error is not None:
        return te.ToolFailure(error)
    projects = await asyncio.to_thread(_project_names, ingestor)
    if not projects:
        return te.ToolFailure(
            "No projects are indexed in the graph; index a repository first."
        )
    if project is not None and project not in projects:
        return te.ToolFailure(
            cs.MSG_DUPLICATES_UNKNOWN_PROJECT.format(project=project, projects=projects)
        )
    resolved = project or (projects[0] if len(projects) == 1 else None)
    if resolved is None:
        return te.ToolFailure(
            f"Multiple projects are indexed: {projects}. Pass project=<name> to pick one."
        )

    logger.info(ls.DUPLICATES_SCANNING.format(project_name=resolved))
    config = default_duplicates_config(
        threshold=threshold, min_nodes=min_size, include_generated=include_generated
    )
    report = await asyncio.to_thread(
        collect_duplicates_with_coverage, ingestor, resolved, config
    )
    return _render_report(report, resolved, threshold, min_size, limit)


def create_find_duplicates_tool(ingestor: QueryProtocol) -> Tool:
    async def find_duplicate_code(
        project: str | None = None,
        threshold: float = cs.DUPLICATES_DEFAULT_THRESHOLD,
        min_size: int = cs.DUPLICATES_DEFAULT_MIN_NODES,
        limit: int = cs.DUPLICATES_DEFAULT_GROUP_LIMIT,
        include_generated: bool = False,
    ) -> str:
        return await _find_duplicates(
            ingestor, project, threshold, min_size, limit, include_generated
        )

    return Tool(
        find_duplicate_code,
        name=td.AgenticToolName.FIND_DUPLICATE_CODE,
        description=td.FIND_DUPLICATE_CODE,
    )
