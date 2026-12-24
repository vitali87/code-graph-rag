"""Refine URL links with deployment hostnames, including earlier projects."""

from collections import defaultdict
from urllib.parse import urlparse

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from ..parsers import endpoints as ep
from ..services import QueryingIngestorProtocol
from ..types_defs import PropertyDict
from .inventory import Inventory

_DELETE = """
MATCH (n:Resource {kind:'NETWORK'})-[r:RESOLVES_TO]->(:Resource {kind:'ENDPOINT'})
WHERE n.qualified_name IN $qns DELETE r
"""
_MARK = """
MATCH (:Resource {kind:'NETWORK'})-[r:RESOLVES_TO]->(:Resource {kind:'ENDPOINT'})
SET r.resolution = 'heuristic'
"""
_COUNT = """
MATCH (:Resource {kind:'NETWORK'})-[r:RESOLVES_TO]->(:Resource {kind:'ENDPOINT'})
RETURN count(r) AS count
"""
type Endpoints = dict[str, tuple[str, str | None]]


def _projects(inventory: Inventory) -> dict[str, set[str]]:
    projects: dict[str, set[str]] = defaultdict(set)
    for service, project in inventory.builds.items():
        for host in inventory.units[service].hosts:
            projects[host.lower().rstrip(".")].add(project)
    return projects


def _match(
    url: str, directions: frozenset[str], endpoints: Endpoints
) -> list[tuple[str, PropertyDict]]:
    direct: list[tuple[str, PropertyDict]] = []
    suffix: dict[str, str] = {}
    mounts: dict[str, str] = {}
    for qn, (identity, _) in endpoints.items():
        method, _, template = identity.partition(" ")
        if not (
            template
            and ep._direction_compatible(directions, method)
            and ep._has_literal_segment(template)
        ):
            continue
        if ep.url_matches_template(url, template):
            direct.append((qn, {}))
        elif lead := ep.url_suffix_match_lead(url, template):
            suffix[qn] = lead
        elif mount := ep.template_mount_lead(url, template):
            mounts[qn] = mount
    if direct:
        return direct
    return [
        (qn, {key: lead})
        for qn, key, lead in ep._resolve_inferred_matches(suffix, mounts, endpoints)
    ]


def refine(graph: QueryingIngestorProtocol, inventory: Inventory) -> None:
    """Reconsider every URL on a known host, even one with no heuristic match."""
    projects = _projects(inventory)
    networks, endpoints = ep._collect_live_resources(graph)
    if not networks:
        return
    targets: dict[str, Endpoints] = defaultdict(dict)
    for qn, entry in endpoints.items():
        if owner := entry[1]:
            targets[owner][qn] = entry
    replacements: dict[str, list[tuple[str, PropertyDict]]] = {}
    for network, (url, directions, _) in networks.items():
        hostname = (urlparse(url).hostname or "").rstrip(".")
        candidates = projects.get(hostname)
        if candidates and len(candidates) == 1:
            project = next(iter(candidates))
            replacements[network] = _match(url, directions, targets[project])
    if replacements:
        graph.execute_write(_DELETE, {cs.KEY_QNS: sorted(replacements)})
    graph.execute_write(_MARK)
    counted = graph.fetch_all(_COUNT)
    count = counted[0].get(cs.KEY_COUNT) if counted else 0
    heuristic = count if isinstance(count, int) else 0
    exact = 0
    for network, matches in sorted(replacements.items()):
        for endpoint, properties in sorted(matches):
            properties[cs.KEY_RESOLUTION] = cs.EdgeResolution.EXACT
            graph.ensure_relationship_batch(
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, network),
                cs.RelationshipType.RESOLVES_TO,
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, endpoint),
                properties,
            )
            exact += 1
    graph.flush_all()
    logger.info(ls.DEPLOYED_CLIENT_URLS, exact + heuristic, exact, heuristic)
