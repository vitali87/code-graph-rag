"""Convert V8 CPU profiles (``node --cpu-prof``) to the trace interchange format.

A ``.cpuprofile`` encodes every observed call stack as a tree: each node is a
function frame, each parent/child link a caller/callee relationship the
sampler actually saw. That makes the tree a genuine (if sampled) dynamic call
graph: edges through registries, event emitters, and dynamic ``import()`` are
present whenever a sample landed inside them. Counts are sample counts, not
call counts; they order edges by weight but do not enumerate invocations.

Runtime-internal frames (``node:``), files outside the repository, and
excluded directories such as ``node_modules`` are not project code; edges see
through them to the nearest project ancestor, mirroring the JVM agent's stack
walk, so ``list.forEach(callback)`` attributes the callback to the code that
scheduled it.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections import Counter
from os.path import normcase
from pathlib import Path
from urllib.parse import unquote, urlparse

from loguru import logger

from .. import constants as cs
from .records import (
    FramePoint,
    TraceFormatError,
    read_bounded_trace_text,
    write_edge_trace,
)
from .sourcemap import SourceMapIndex, SourceMapOutcome


def _aggregate_project_edges(
    frames: dict[int, FramePoint | None],
    children: dict[int, list[int]],
    subtree: dict[int, int],
    roots: list[int],
) -> dict[tuple[FramePoint, FramePoint], int]:
    """Weighted caller/callee pairs between project frames, seeing through non-project glue."""
    edges: dict[tuple[FramePoint, FramePoint], int] = {}
    stack: list[tuple[int, FramePoint | None]] = [(root, None) for root in roots]
    while stack:
        node_id, ancestor = stack.pop()
        frame = frames[node_id]
        if frame is not None:
            if ancestor is not None:
                key = (ancestor, frame)
                edges[key] = edges.get(key, 0) + max(subtree[node_id], 1)
            ancestor = frame
        stack.extend((child, ancestor) for child in children[node_id])
    return edges


_DRIVE_LETTER = re.compile(r"^/[A-Za-z]:/")


def _url_to_path(url: str) -> str:
    """Convert a ``file://`` URL to a POSIX path (stripping leading slash before Windows drives)."""
    parsed = urlparse(url)
    path = unquote(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        path = f"//{parsed.netloc}{path}"
    elif _DRIVE_LETTER.match(path):
        path = path[1:]
    return Path(path).as_posix()


def _as_index(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _is_lexically_in_root(path: str, root_prefix: str) -> bool:
    """Whether ``path`` stays lexically inside ``root_prefix`` (rejecting mismatched UNC hosts)."""
    if not path or "\x00" in path:
        return False
    is_unc = path.startswith(cs.TRACE_UNC_PREFIX)
    root_is_unc = root_prefix.startswith(cs.TRACE_UNC_PREFIX)
    if is_unc != root_is_unc:
        return False
    if is_unc:
        normalised = cs.TRACE_UNC_PREFIX + posixpath.normpath(
            path[len(cs.TRACE_UNC_PREFIX) :]
        ).lstrip("/")
    else:
        normalised = posixpath.normpath(path)
    return normcase(normalised).startswith(normcase(root_prefix))


def _project_frame(
    call_frame: dict[object, object],
    root_prefix: str,
    source_maps: SourceMapIndex,
    stats: Counter[SourceMapOutcome],
) -> FramePoint | None:
    url = call_frame.get("url")
    if not isinstance(url, str) or not url.startswith("file://"):
        return None
    generated_path = _url_to_path(url)
    # Gate out-of-root, UNC-host, and excluded-dir URLs before any source-map lookup.
    if not _is_lexically_in_root(generated_path, root_prefix):
        return None
    if not cs.TRACE_EXCLUDED_DIR_NAMES.isdisjoint(Path(normcase(generated_path)).parts):
        return None
    line = _as_index(call_frame.get("lineNumber"))
    if line is None:
        return None
    name = call_frame.get("functionName")
    if not isinstance(name, str) or not name:
        # V8 reports module toplevels as nameless at line 0; other nameless frames are anonymous.
        name = cs.TRACE_QUALNAME_MODULE if line == 0 else cs.TRACE_QUALNAME_ANONYMOUS
    column = _as_index(call_frame.get("columnNumber"))
    if column is not None:
        remapped, outcome = source_maps.remap_detailed(generated_path, line, column)
    else:
        remapped, outcome = None, SourceMapOutcome.NO_MAP
    if remapped is not None:
        path, source_line = remapped
    else:
        path, source_line = generated_path, line + 1
    if not _is_lexically_in_root(path, root_prefix):
        return None
    if not cs.TRACE_EXCLUDED_DIR_NAMES.isdisjoint(Path(normcase(path)).parts):
        return None
    stats[outcome] += 1
    return FramePoint(path=path, qualname=name, line=source_line)


def _as_int_ids(values: object) -> list[int] | None:
    """Return a list of plain (non-bool) ints, or None if invalid."""
    if not isinstance(values, list):
        return None
    ids: list[int] = []
    for item in values:
        if not isinstance(item, int) or isinstance(item, bool):
            return None
        ids.append(item)
    return ids


def _parse_nodes(
    nodes: list[object],
    root_prefix: str,
    profile_path: Path,
    source_maps: SourceMapIndex,
    stats: Counter[SourceMapOutcome],
) -> tuple[dict[int, FramePoint | None], dict[int, list[int]], dict[int, int]]:
    """Validate each profile node and index frames, children, and hit counts."""
    frames: dict[int, FramePoint | None] = {}
    children: dict[int, list[int]] = {}
    hits: dict[int, int] = {}
    for raw_node in nodes:
        if not isinstance(raw_node, dict):
            raise TraceFormatError(
                cs.TRACE_ERR_BAD_CPUPROFILE.format(path=profile_path)
            )
        node_id = raw_node.get("id")
        call_frame = raw_node.get("callFrame")
        child_ids = _as_int_ids(raw_node.get("children", []))
        if (
            not isinstance(node_id, int)
            or isinstance(node_id, bool)
            or node_id in children
            or not isinstance(call_frame, dict)
            or child_ids is None
        ):
            raise TraceFormatError(
                cs.TRACE_ERR_BAD_CPUPROFILE.format(path=profile_path)
            )
        frames[node_id] = _project_frame(call_frame, root_prefix, source_maps, stats)
        children[node_id] = child_ids
        hit_count = raw_node.get("hitCount", 0)
        hits[node_id] = hit_count if isinstance(hit_count, int) else 0
    return frames, children, hits


def _report_resolution(stats: Counter[SourceMapOutcome]) -> None:
    """Log the source-map resolution rate and categorise any failures."""
    total = sum(stats.values())
    if not total:
        return
    resolved = stats[SourceMapOutcome.RESOLVED]
    logger.info(
        "source-map resolution: {resolved}/{total} project frames resolved to source ({rate})".format(
            resolved=resolved, total=total, rate=f"{resolved / total:.0%}"
        )
    )
    for outcome in SourceMapOutcome:
        count = stats[outcome]
        if outcome is not SourceMapOutcome.RESOLVED and count:
            logger.info(f"  source_map[{outcome.value}]={count}")


def convert_cpuprofile(
    profile_path: Path,
    repo_root: Path,
    output: Path,
    workload: str | None = None,
) -> int:
    """Write ``profile_path``'s project call edges to ``output``; returns count."""
    try:
        raw = json.loads(read_bounded_trace_text(profile_path))
    except json.JSONDecodeError as e:
        raise TraceFormatError(
            cs.TRACE_ERR_BAD_CPUPROFILE.format(path=profile_path)
        ) from e
    nodes = raw.get("nodes") if isinstance(raw, dict) else None
    if not isinstance(nodes, list) or not nodes:
        raise TraceFormatError(cs.TRACE_ERR_BAD_CPUPROFILE.format(path=profile_path))

    resolved_root = repo_root.resolve()
    root_prefix = resolved_root.as_posix() + "/"
    resolution: Counter[SourceMapOutcome] = Counter()
    frames, children, hits = _parse_nodes(
        nodes,
        root_prefix,
        profile_path,
        SourceMapIndex(repo_root=resolved_root),
        resolution,
    )
    _report_resolution(resolution)

    # Validate forest structure (no shared children or dangling ids).
    all_children = [c for kids in children.values() for c in kids]
    child_ids = set(all_children)
    if len(all_children) != len(child_ids) or not child_ids.issubset(frames):
        raise TraceFormatError(cs.TRACE_ERR_BAD_CPUPROFILE.format(path=profile_path))
    roots = [node_id for node_id in frames if node_id not in child_ids]

    # Iterative post-order traversal to compute subtree hits (avoids recursion limit) and reject cycles.
    order: list[int] = []
    stack = list(roots)
    while stack:
        node_id = stack.pop()
        order.append(node_id)
        stack.extend(children[node_id])
    if len(order) != len(frames):
        raise TraceFormatError(cs.TRACE_ERR_BAD_CPUPROFILE.format(path=profile_path))
    subtree: dict[int, int] = {}
    for node_id in reversed(order):
        subtree[node_id] = hits[node_id] + sum(subtree[c] for c in children[node_id])

    edges = _aggregate_project_edges(frames, children, subtree, roots)
    return write_edge_trace(
        output,
        edges,
        language=cs.TRACE_LANGUAGE_JS,
        repo_root=repo_root,
        tracer="cgr-trace-cpuprofile",
        sampled=True,
        workload=workload,
    )
