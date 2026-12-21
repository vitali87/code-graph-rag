"""HTTP handlers above a call site, including indirect callers within the project."""

from . import constants as cs
from .graph_query import QueryFn

_HANDLERS = """
MATCH (h)-[:EXPOSES]->(e:Resource {kind:'ENDPOINT'})
WHERE h.qualified_name IN $qns AND e.project = $project
RETURN h.qualified_name AS handler,e.name AS endpoint
"""
_CALLERS = """
MATCH (caller)-[:CALLS]->(f)
WHERE f.qualified_name IN $qns AND caller.qualified_name STARTS WITH $project_prefix
RETURN DISTINCT caller.qualified_name AS caller
"""


def handlers(fetch: QueryFn, project: str, start: str) -> list[str]:
    seen: set[str] = set()
    found: set[str] = set()
    pending = {start}
    while pending:
        current = sorted(pending)
        seen.update(current)
        for row in fetch(_HANDLERS, {cs.KEY_PROJECT: project, cs.KEY_QNS: current}):
            found.add(f"{row['handler']} ({row['endpoint']})")
        pending = {
            str(row["caller"])
            for row in fetch(
                _CALLERS, {cs.KEY_QNS: current, cs.KEY_PROJECT_PREFIX: project + "."}
            )
        } - seen
    return sorted(found)
