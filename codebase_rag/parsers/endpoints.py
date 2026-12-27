"""Route-decorator parsing and URL/template matching (issue #425 phase 3).

Handler decorators are stored verbatim on Function/Method nodes (e.g.
``@app.get("/users/{id}")``); this module turns them into
``(METHOD, /path/template)`` pairs and matches literal client URLs against
those templates so cross-project request edges can resolve to handlers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import ParseResult, urlparse

from .. import constants as cs
from .endpoint_prefixes import UNKNOWN_LEAD_SEGMENT
from .endpoint_routes import METHOD_ANY

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from ..services import IngestorProtocol, QueryingIngestorProtocol, QueryProtocol
    from ..types_defs import ResultRow, ResultValue

    # (label, handler qn, route decorators, module qn)
    PendingEndpoint = tuple[cs.NodeLabel, str, list[str], str | None]
    PrefixResolver = Callable[[str, str, str], "list[str] | None"]

# Anchoring on live sink/EXPOSES edges keeps resources whose caller or
# handler was deleted from relinking; delete-then-relink makes the pass
# idempotent so changed URLs or routes drop their stale RESOLVES_TO edges.
CYPHER_LIVE_NETWORK_RESOURCES = (
    "MATCH (f)-[e:READS_FROM|WRITES_TO]->(r:Resource {kind: 'NETWORK'}) "
    "RETURN r.qualified_name AS qualified_name, "
    "r.name AS name, r.kind AS kind, "
    "collect(DISTINCT coalesce(e.method, type(e))) AS directions, "
    # A rootful URL is same-origin, so its candidates are scoped to the
    # projects that issued it: the sink sources' leading qn segment.
    "collect(DISTINCT head(split(f.qualified_name, '.'))) AS caller_projects"
)
CYPHER_LIVE_ENDPOINT_RESOURCES = (
    "MATCH ()-[:EXPOSES]->(r:Resource {kind: 'ENDPOINT'}) "
    "RETURN DISTINCT r.qualified_name AS qualified_name, "
    "r.name AS name, r.kind AS kind, r.project AS project"
)
# Scoped to URL resolutions: RESOLVES_TO has other owners (a DISPATCH
# deployment-suffix link, issue #913) whose edges must survive the relink.
CYPHER_DELETE_RESOLVES_TO = (
    "MATCH (:Resource {kind: 'NETWORK'})-[r:RESOLVES_TO]->() DELETE r"
)

KEY_PROJECT = "project"
_PROJECT_HASH_SEPARATOR = "__"

_HTTP_METHOD_NAMES = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "websocket"}
)
_ROUTE_NAME = "route"
_DEFAULT_ROUTE_METHOD = "GET"

# ponytail: decorators arrive as raw text, so this is a text parse, not an
# AST walk. The literal must open the argument list (a leading quote), which
# rejects computed paths like (prefix + "/users"). The receiver names the
# router variable the route hangs off, for mount-prefix resolution.
_DECORATOR_CALL_RE = re.compile(
    r"^@(?:(?P<receiver>\w+(?:\.\w+)*)\.)?(?P<name>\w+)"
    r"\(\s*(?P<quote>['\"])(?P<path>/[^'\"]*)(?P=quote)",
)
_METHODS_KWARG_RE = re.compile(r"methods\s*=\s*[\[({](?P<items>[^\])}]*)[\])}]")
_METHOD_ITEM_RE = re.compile(r"['\"](\w+)['\"]")


def parse_route_decorator(decorator_text: str) -> list[tuple[str, str]]:
    """Return ``(METHOD, path_template)`` pairs for a route decorator.

    Non-route decorators, computed paths, and pathless calls yield ``[]``.
    """
    match = _DECORATOR_CALL_RE.match(decorator_text.strip())
    if match is None:
        return []
    name = match.group("name").lower()
    path = match.group("path")
    if name in _HTTP_METHOD_NAMES:
        return [(name.upper(), path)]
    if name != _ROUTE_NAME:
        return []
    methods_match = _METHODS_KWARG_RE.search(decorator_text)
    if methods_match is None:
        return [(_DEFAULT_ROUTE_METHOD, path)]
    methods = _METHOD_ITEM_RE.findall(methods_match.group("items"))
    return [(m.upper(), path) for m in methods]


def decorator_receiver(decorator_text: str) -> str | None:
    """The variable a route decorator hangs off (``router`` in ``@router.get``)."""
    match = _DECORATOR_CALL_RE.match(decorator_text.strip())
    return match.group("receiver") if match is not None else None


# A URL combines the methods of all its callers. Only an access without
# a known verb adds a whole direction to the candidate set.
_KEY_DIRECTIONS = "directions"
_KEY_CALLER_PROJECTS = "caller_projects"


def _direction_compatible(directions: frozenset[str], method: str) -> bool:
    """True when the URL's sink directions can reach a METHOD endpoint.

    An empty set means the graph predates the aggregated query (or a fake
    omitted it) and stays permissive.
    """
    if not directions or method == METHOD_ANY:
        # A method-agnostic route (net/http HandleFunc) serves every verb.
        return True
    required = (
        cs.RelationshipType.WRITES_TO.value
        if method in cs.HTTP_WRITE_VERBS
        else cs.RelationshipType.READS_FROM.value
    )
    return method in directions or required in directions


# FastAPI-style {id}, Flask-style <user_id> / <int:user_id>, and
# Express/gin-style :id variables.
_TEMPLATE_PARAM_RE = re.compile(r"^(\{[^/]+\}|<[^/]+>|:[^/]+)$")


def _dynamic_target() -> str:
    from .io_access.constants import DYNAMIC_TARGET

    return DYNAMIC_TARGET


def _is_template_param(segment: str) -> bool:
    return segment != _dynamic_target() and bool(_TEMPLATE_PARAM_RE.match(segment))


def _parse_url(url: str) -> ParseResult | None:
    """Parse a client URL literal, returning None for malformed netlocs/IPv6."""
    try:
        parsed = urlparse(url)
        _ = parsed.hostname
    except ValueError:
        return None
    return parsed


_REST = re.compile(r"^{\.\.\.[\w-]+(\?)?}$")
_MIXED_SEGMENT = re.compile(r"^([^/{}]*){[\w-]+}([^/{}]*)$")


def segment_shape(segment: str) -> str:
    """What a route segment matches, without the names of its parameters."""
    if rest := _REST.match(segment):
        return f"{{...{rest[1] or ''}}}"
    if mixed := _MIXED_SEGMENT.match(segment):
        return f"{mixed[1]}{{}}{mixed[2]}"
    return "{}" if _is_template_param(segment) else segment


def _matches_affixes(actual: str, prefix: str, suffix: str) -> bool:
    return (
        len(actual) > len(prefix) + len(suffix)
        and actual.startswith(prefix)
        and actual.endswith(suffix)
    )


def _segment_matches(actual: str, expected: str) -> bool:
    if mixed := _MIXED_SEGMENT.match(expected):
        return _matches_affixes(actual, mixed[1], mixed[2])
    return _is_template_param(expected) or expected == actual


def _matches_catch_all(url: list[str], template: list[str], optional: bool) -> bool:
    unknown = template[0] == UNKNOWN_LEAD_SEGMENT
    prefix = template[int(unknown) : -1]
    extra = len(url) - len(prefix) - int(not optional)
    return extra >= 0 and any(
        all(_segment_matches(url[start + i], part) for i, part in enumerate(prefix))
        for start in range(extra + 1 if unknown else 1)
    )


def url_matches_template(url: str, template: str) -> bool:
    """Match a literal request URL's path against a route template.

    Template segments like ``{id}`` match exactly one path segment; the
    comparison ignores scheme, host, port, query, and a trailing slash. A
    template opening with the unknown-lead marker (``/**/users/{id}``) has
    an unresolvable mount prefix and matches the URL path's tail instead.

    A rootful relative URL (``/api/users``) is a same-origin request and
    qualifies on its path alone (issue #908); a schemeless fragment without
    a leading slash could be anything, and a protocol-relative
    ``//cdn.example.com/x`` is an external reference; both stay rejected.
    """
    parsed = _parse_url(url)
    if parsed is None:
        return False
    is_absolute = bool(parsed.scheme and parsed.netloc)
    is_rooted = not parsed.netloc and url.startswith("/")
    if not (is_absolute or is_rooted):
        return False
    url_segments = [s for s in parsed.path.split("/") if s]
    template_segments = [s for s in template.split("/") if s]
    if _dynamic_target() in template_segments:
        return False
    if template_segments and (rest := _REST.match(template_segments[-1])):
        return _matches_catch_all(url_segments, template_segments, bool(rest[1]))
    if template_segments and template_segments[0] == UNKNOWN_LEAD_SEGMENT:
        template_segments = template_segments[1:]
        if len(url_segments) < len(template_segments):
            return False
        url_segments = url_segments[len(url_segments) - len(template_segments) :]
    elif len(url_segments) != len(template_segments):
        return False
    return all(
        _segment_matches(actual, expected)
        for actual, expected in zip(url_segments, template_segments, strict=True)
    )


# Bounded suffix mode (issue #911): ingress mounts (`/y/<service>/review` to
# `POST /review`) and proxy rewrites (`/api/cases` to `GET /cases`) put
# infrastructure lead segments on the client path. At most this many are
# stripped, and only when exactly one candidate endpoint matches.
_MAX_SUFFIX_LEAD_SEGMENTS = 2
KEY_LEAD_PREFIX = "lead_prefix"


def url_suffix_match_lead(url: str, template: str) -> str | None:
    """The stripped lead when ``template`` matches a proper tail of ``url``.

    ``/y/some-service/review`` against ``/review`` yields
    ``/y/some-service``. Gated: one or two stripped lead segments only, and
    a template carrying the unknown-lead marker already tail-matches in
    :func:`url_matches_template`, so it stays out of this mode.
    """
    parsed = _parse_url(url)
    if parsed is None:
        return None
    is_absolute = bool(parsed.scheme and parsed.netloc)
    is_rooted = not parsed.netloc and url.startswith("/")
    if not (is_absolute or is_rooted):
        return None
    url_segments = [s for s in parsed.path.split("/") if s]
    template_segments = [s for s in template.split("/") if s]
    if (
        not template_segments
        or template_segments[0] == UNKNOWN_LEAD_SEGMENT
        or _dynamic_target() in template_segments
    ):
        return None
    if _REST.match(template_segments[-1]):
        return None
    lead = len(url_segments) - len(template_segments)
    if not 1 <= lead <= _MAX_SUFFIX_LEAD_SEGMENTS:
        return None
    matches = all(
        _segment_matches(actual, expected)
        for actual, expected in zip(url_segments[lead:], template_segments, strict=True)
    )
    return "/" + "/".join(url_segments[:lead]) if matches else None


KEY_MOUNT_PREFIX = "mount_prefix"


def _anchored_url_segments(url: str) -> list[str]:
    # Path segments of an absolute or root-relative URL; a bare relative
    # URL has no anchor to match a mount against, so it yields none.
    parsed = _parse_url(url)
    if parsed is None:
        return []
    is_absolute = bool(parsed.scheme and parsed.netloc)
    is_rooted = not parsed.netloc and url.startswith("/")
    if not (is_absolute or is_rooted):
        return []
    return [s for s in parsed.path.split("/") if s]


def template_mount_lead(url: str, template: str) -> str | None:
    """The template's mount prefix when the URL matches its proper tail.

    ``/api/v1/otp/verify`` against ``/admin/api/v1/otp/verify`` yields
    ``/admin`` (issue #923): routers mounted under an infrastructure prefix
    register a template the client never speaks. The mirror of
    :func:`url_suffix_match_lead`, gated the same way: one or two stripped
    template segments, every one of them literal (a parameter mount would
    match anything), and a matched tail that keeps at least one literal
    segment as evidence.
    """
    url_segments = _anchored_url_segments(url)
    template_segments = [s for s in template.split("/") if s]
    if (
        not url_segments
        # A marker inside a segment too: an unknown prefix joined to a child
        # route gives `<dynamic>users`, which is no literal mount.
        or any(_dynamic_target() in segment for segment in template_segments)
        or (template_segments and template_segments[0] == UNKNOWN_LEAD_SEGMENT)
    ):
        return None
    if template_segments and _REST.match(template_segments[-1]):
        return None
    lead = len(template_segments) - len(url_segments)
    if not 1 <= lead <= _MAX_SUFFIX_LEAD_SEGMENTS:
        return None
    mount = template_segments[:lead]
    tail = template_segments[lead:]
    if any(_is_template_param(segment) for segment in mount) or all(
        _is_template_param(segment) for segment in tail
    ):
        return None
    matches = all(
        _segment_matches(actual, expected)
        for actual, expected in zip(url_segments, tail, strict=True)
    )
    return "/" + "/".join(mount) if matches else None


def _has_literal_segment(template: str) -> bool:
    """True when at least one path segment is not a template parameter.

    An all-parameter template (``/{id}/``, ``/<path:path>``, or the bare
    root ``/``) matches any URL of the right shape, so linking it to a
    literal URL carries no evidence and only fabricates traces. The
    unknown-lead and dynamic markers are not evidence either.
    """
    dynamic = _dynamic_target()
    return any(
        not _is_template_param(segment)
        for segment in template.split("/")
        if segment and segment not in (UNKNOWN_LEAD_SEGMENT, dynamic)
    )


def queue_endpoints(
    pending: list[PendingEndpoint],
    label: cs.NodeLabel,
    qualified_name: str,
    decorators: object,
    module_qn: str | None,
) -> None:
    """Defer a handler's endpoint emission until mount prefixes can resolve.

    Only handlers with at least one route decorator queue; everything else
    is dropped here so the pending list stays proportional to real routes.
    """
    if not isinstance(decorators, list):
        return
    route_decorators = [
        d for d in decorators if isinstance(d, str) and parse_route_decorator(d)
    ]
    if route_decorators:
        pending.append((label, qualified_name, route_decorators, module_qn))


def emit_endpoints(
    ingestor: IngestorProtocol,
    label: cs.NodeLabel,
    qualified_name: str,
    decorators: object,
    *,
    module_qn: str | None = None,
    prefix_resolver: PrefixResolver | None = None,
) -> None:
    """Emit an ENDPOINT Resource plus an EXPOSES edge per route decorator.

    With a resolver, each decorator's receiver variable is looked up and the
    route path is prepended with every mount prefix of that router (a route
    mounted twice yields one endpoint per mount). An unknown receiver keeps
    the bare decorator path.
    """
    # Imported lazily: parsers.utils imports this module, and the io_access
    # package init pulls extract, which imports parsers.utils back.

    # A filtering sink that would drop the EXPOSES edge must not receive the
    # Resource node either, or selective capture leaves an orphaned endpoint.
    rel_gate = getattr(ingestor, "rel_enabled", None)
    if callable(rel_gate) and not rel_gate(cs.RelationshipType.EXPOSES):
        return
    if not isinstance(decorators, list):
        return
    for decorator in decorators:
        if not isinstance(decorator, str):
            continue
        pairs = parse_route_decorator(decorator)
        if not pairs:
            continue
        prefixes = _decorator_prefixes(
            decorator, qualified_name, module_qn, prefix_resolver
        )
        for method, path in pairs:
            for prefix in prefixes:
                _emit_endpoint(
                    ingestor, label, qualified_name, f"{method} {prefix}{path}"
                )


def _handler_scope(qualified_name: str, module_qn: str) -> str:
    # The handler's lexical scope (qn segments between module and leaf)
    # picks the right same-named router when factories shadow a
    # module-level one.
    prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
    if not qualified_name.startswith(prefix):
        return ""
    rest = qualified_name[len(prefix) :]
    return rest.rsplit(cs.SEPARATOR_DOT, 1)[0] if cs.SEPARATOR_DOT in rest else ""


def _decorator_prefixes(
    decorator: str,
    qualified_name: str,
    module_qn: str | None,
    prefix_resolver: PrefixResolver | None,
) -> list[str]:
    if prefix_resolver is None or module_qn is None:
        return [""]
    receiver = decorator_receiver(decorator)
    if receiver is None:
        return [""]
    resolved = prefix_resolver(
        module_qn, receiver, _handler_scope(qualified_name, module_qn)
    )
    return resolved if resolved else [""]


def _emit_endpoint(
    ingestor: IngestorProtocol,
    label: cs.NodeLabel,
    qualified_name: str,
    identity: str,
    *,
    origin: str | None = None,
) -> None:
    from .io_access.constants import KEY_KIND, RESOURCE_QN_FORMAT, ResourceKind

    # The qn is scoped by owning project (EXPOSES always comes from within
    # one), so same-template endpoints in different services stay distinct
    # nodes and host-aware linking can tell them apart (#879).
    project = qualified_name.split(cs.SEPARATOR_DOT, 1)[0]
    resource_qn = RESOURCE_QN_FORMAT.format(
        kind=ResourceKind.ENDPOINT.value, identity=f"{project}::{identity}"
    )
    ingestor.ensure_node_batch(
        cs.NodeLabel.RESOURCE,
        {
            cs.KEY_QUALIFIED_NAME: resource_qn,
            cs.KEY_NAME: identity,
            KEY_KIND: ResourceKind.ENDPOINT.value,
            KEY_PROJECT: project,
        },
    )
    handler = (label, cs.KEY_QUALIFIED_NAME, qualified_name)
    resource = (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, resource_qn)
    if origin:
        ingestor.ensure_relationship_batch(
            handler, cs.RelationshipType.EXPOSES, resource, properties={origin: True}
        )
    else:
        ingestor.ensure_relationship_batch(
            handler, cs.RelationshipType.EXPOSES, resource
        )


def _collect_live_resources(
    ingestor: QueryProtocol,
) -> tuple[
    dict[str, tuple[str, frozenset[str], frozenset[str]]],
    dict[str, tuple[str, str | None]],
]:
    networks: dict[str, tuple[str, frozenset[str], frozenset[str]]] = {}
    endpoints: dict[str, tuple[str, str | None]] = {}
    for query in (CYPHER_LIVE_NETWORK_RESOURCES, CYPHER_LIVE_ENDPOINT_RESOURCES):
        for row in ingestor.fetch_all(query):
            _collect_live_resource_row(row, networks, endpoints)
    return networks, endpoints


def _collect_live_resource_row(
    row: ResultRow,
    networks: dict[str, tuple[str, frozenset[str], frozenset[str]]],
    endpoints: dict[str, tuple[str, str | None]],
) -> None:
    from .io_access.constants import DYNAMIC_TARGET, KEY_KIND, ResourceKind

    qn = row.get(cs.KEY_QUALIFIED_NAME)
    name = row.get(cs.KEY_NAME)
    if not isinstance(qn, str) or not isinstance(name, str):
        return
    kind = row.get(KEY_KIND)
    if kind == ResourceKind.NETWORK.value and name != DYNAMIC_TARGET:
        networks[qn] = (
            name,
            _str_frozenset(row.get(_KEY_DIRECTIONS)),
            _str_frozenset(row.get(_KEY_CALLER_PROJECTS)),
        )
    elif kind == ResourceKind.ENDPOINT.value:
        project = row.get(KEY_PROJECT)
        endpoints[qn] = (name, project if isinstance(project, str) else None)


def _str_frozenset(value: ResultValue) -> frozenset[str]:
    # The string members of a list-valued row column; anything else is empty.
    if not isinstance(value, list):
        return frozenset()
    return frozenset(item for item in value if isinstance(item, str))


def _project_stem(project: str) -> str:
    # `user-service__2adc9027` deploys as host `user-service` (compose and
    # cluster DNS use the service name); underscores and dashes are
    # interchangeable across compose file and directory conventions. Only
    # the LAST separator is the hash suffix; a base name may contain `__`.
    return project.rsplit(_PROJECT_HASH_SEPARATOR, 1)[0].lower().replace("_", "-")


def link_endpoints(ingestor: QueryingIngestorProtocol) -> int:
    """Resolve literal client request URLs to matching ENDPOINT resources.

    Endpoint identities are ``METHOD /path/template``; a NETWORK resource
    links to every endpoint whose template matches its URL path and whose
    method is reachable from the URL's sink directions (a read-only URL
    cannot hit a write-only route). Templates without a literal segment are
    skipped entirely; they would match any same-length URL path. When the
    URL's hostname names an indexed project, only that project's endpoints
    are candidates; an unmatched host keeps the full fan-out. A rootful
    relative URL is same-origin, so its candidates are the caller
    projects' endpoints, never a global fan-out (issue #908). A URL with no
    exact match may still resolve through the bounded suffix mode (#911),
    recording the stripped lead on the edge. Returns the number of edges
    emitted.
    """
    ingestor.execute_write(CYPHER_DELETE_RESOLVES_TO)
    return link_endpoint_resources(ingestor, *_collect_live_resources(ingestor))


def link_endpoint_resources(
    writer: IngestorProtocol,
    networks: dict[str, tuple[str, frozenset[str], frozenset[str]]],
    endpoints: dict[str, tuple[str, str | None]],
) -> int:
    """Match client URLs using the same rules for live and exported graphs."""
    index = _EndpointIndex(endpoints)
    created = 0
    for network_qn, (url, directions, caller_projects) in networks.items():
        matches = index.match(url, directions, caller_projects)
        for endpoint_qn in matches.exact:
            writer.ensure_relationship_batch(
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, network_qn),
                cs.RelationshipType.RESOLVES_TO,
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, endpoint_qn),
            )
            created += 1
        if matches.exact:
            continue
        for endpoint_qn, key, lead in _resolve_inferred_matches(
            matches.suffix, matches.mounts, endpoints
        ):
            writer.ensure_relationship_batch(
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, network_qn),
                cs.RelationshipType.RESOLVES_TO,
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, endpoint_qn),
                properties={key: lead},
            )
            created += 1
    return created


class _Endpoint(NamedTuple):
    qn: str
    method: str
    project: str | None


@dataclass(slots=True)
class _Routes:
    # Stored from the end of the template. A parameter consumes exactly
    # one segment, so its branch and the literal branch can both match.
    children: dict[str, _Routes] = field(default_factory=dict)
    affixes: dict[tuple[str, str], _Routes] = field(default_factory=dict)
    direct: list[_Endpoint] = field(default_factory=list)
    rest: list[tuple[_Endpoint, bool]] = field(default_factory=list)
    unknown_lead: list[_Endpoint] = field(default_factory=list)
    mounts: list[tuple[_Endpoint, str]] = field(default_factory=list)

    def child(self, part: str) -> _Routes:
        # Empty segments are discarded, leaving "" for parameters.
        if (mixed := _MIXED_SEGMENT.match(part)) and (mixed[1] or mixed[2]):
            pair = (mixed[1], mixed[2])
            if pair not in self.affixes:
                self.affixes[pair] = _Routes()
            return self.affixes[pair]
        key = "" if _is_template_param(part) else part
        if key not in self.children:
            self.children[key] = _Routes()
        return self.children[key]

    def descendant(self, parts: Iterable[str]) -> _Routes:
        node = self
        for part in parts:
            node = node.child(part)
        return node

    def matches(self, part: str) -> Iterator[_Routes]:
        for key in (part, ""):
            if (match := self.children.get(key)) is not None:
                yield match
        for (prefix, suffix), match in self.affixes.items():
            if _matches_affixes(part, prefix, suffix):
                yield match


@dataclass(slots=True)
class _Matches:
    exact: list[str] = field(default_factory=list)
    suffix: dict[str, str] = field(default_factory=dict)
    mounts: dict[str, str] = field(default_factory=dict)


class _Request(NamedTuple):
    """One URL lookup, with the matches it has found so far."""

    directions: frozenset[str]
    callers: frozenset[str]
    rootful: bool
    host: str | None
    """The URL's host, when it is the name of an indexed project."""
    local: _Matches
    other: _Matches


def _rest_nodes(
    parts: list[str], root: _Routes, unknown: bool
) -> Iterator[tuple[_Routes, bool]]:
    """The nodes a URL's leading segments reach, and whether segments remain."""
    nodes = []
    for i, part in enumerate(parts):
        if unknown or not i:
            nodes.append(root)
        nodes = [child for node in nodes for child in node.matches(part)]
        if not nodes and not unknown:
            return
        for node in nodes:
            yield node, i + 1 < len(parts)


class _EndpointIndex:
    def __init__(self, endpoints: dict[str, tuple[str, str | None]]) -> None:
        self._root = _Routes()
        self._rest: dict[bool, _Routes] = {}
        self._hosts: dict[str, str] = {}
        for qn, (identity, project) in endpoints.items():
            # Even a project with no usable templates pins its hostname.
            if project is not None and project not in self._hosts:
                self._hosts[project] = _project_stem(project)
            method, _, template = identity.partition(" ")
            if template and _has_literal_segment(template):
                self._add(_Endpoint(qn, method, project), template)
        self._stems = set(self._hosts.values())

    def _add(self, endpoint: _Endpoint, template: str) -> None:
        parts = [part for part in template.split(cs.SEPARATOR_SLASH) if part]
        dynamic = _dynamic_target()
        # A route with an unknown segment in it matches no URL.
        if dynamic in parts:
            return
        unknown = parts[0] == UNKNOWN_LEAD_SEGMENT
        if unknown:
            parts = parts[1:]
        # An unknown prefix joined to a child route (`<dynamic>users`) is no
        # literal mount.
        mountable = not unknown and dynamic not in template
        # A final catch-all has no fixed tail. Index its fixed prefix
        # forwards and require a full match before accepting the rest.
        if rest := _REST.match(parts[-1]):
            node = self._rest.setdefault(unknown, _Routes()).descendant(parts[:-1])
            node.rest.append((endpoint, bool(rest[1])))
            return
        node = self._root
        literal = False
        for remaining in reversed(range(len(parts))):
            part = parts[remaining]
            node = node.child(part)
            literal = literal or not _is_template_param(part)
            # Register only proper tails with a literal witness of their
            # own. A parameter in the omitted mount is never evidence.
            if mountable and literal and 1 <= remaining <= _MAX_SUFFIX_LEAD_SEGMENTS:
                prefix = parts[:remaining]
                if not any(_is_template_param(segment) for segment in prefix):
                    node.mounts.append((endpoint, "/" + "/".join(prefix)))
        if unknown:
            node.unknown_lead.append(endpoint)
        else:
            node.direct.append(endpoint)

    def _tails(self, parts: list[str]) -> Iterator[tuple[int, _Routes]]:
        nodes = [self._root]
        for remaining in reversed(range(len(parts))):
            nodes = [
                match for node in nodes for match in node.matches(parts[remaining])
            ]
            if not nodes:
                break
            for node in nodes:
                yield remaining, node

    def _rest_routes(self, parts: list[str]) -> Iterator[_Endpoint]:
        for unknown, root in self._rest.items():
            seen: set[_Endpoint] = set()
            for node, more in _rest_nodes(parts, root, unknown):
                for route, optional in node.rest:
                    if (optional or more) and route not in seen:
                        seen.add(route)
                        yield route

    def match(
        self, url: str, directions: frozenset[str], callers: frozenset[str]
    ) -> _Matches:
        parsed = _parse_url(url)
        if parsed is None:
            return _Matches()
        rootful = not parsed.netloc and url.startswith("/")
        if not rootful and not (parsed.scheme and parsed.netloc):
            return _Matches()
        host = parsed.hostname.lower().replace("_", "-") if parsed.hostname else None
        request = _Request(
            directions,
            callers,
            rootful,
            host if host in self._stems else None,
            _Matches(),
            _Matches(),
        )
        parts = [part for part in parsed.path.split(cs.SEPARATOR_SLASH) if part]
        self._add_exact(request, self._rest_routes(parts))
        for remaining, node in self._tails(parts):
            self._add_exact(request, node.unknown_lead)
            if remaining:
                self._add_suffixes(request, node, parts[:remaining])
            else:
                self._add_exact(request, node.direct)
                self._add_mounts(request, node)
        # A rootful URL widens to cross-project inference only when the
        # same-origin search has no candidates, even before tie breaking.
        local = request.local
        found = local.exact or local.suffix or local.mounts
        return local if found else request.other

    def _reached(self, request: _Request, route: _Endpoint) -> _Matches | None:
        """The matches a route belongs to; None when the request cannot mean it."""
        if not _direction_compatible(request.directions, route.method):
            return None
        if route.project is None:
            return request.local
        if request.rootful:
            own = route.project in request.callers
            return request.local if own else request.other
        known = request.host is not None and self._hosts[route.project] != request.host
        return None if known else request.local

    def _add_exact(self, request: _Request, routes: Iterable[_Endpoint]) -> None:
        local = request.local
        local.exact.extend(
            route.qn for route in routes if self._reached(request, route) is local
        )

    def _add_mounts(self, request: _Request, node: _Routes) -> None:
        for route, mount in node.mounts:
            if (matches := self._reached(request, route)) is not None:
                matches.mounts[route.qn] = mount

    def _add_suffixes(
        self, request: _Request, node: _Routes, omitted: list[str]
    ) -> None:
        if len(omitted) > _MAX_SUFFIX_LEAD_SEGMENTS:
            return
        for route in node.direct:
            if (matches := self._reached(request, route)) is not None:
                matches.suffix[route.qn] = "/" + "/".join(omitted)


def inferred_route_identities(
    url: str, method: str, identities: Iterable[str], project: str
) -> list[str]:
    """The `project` routes a `method` request to `url` reaches only by the
    linker's bounded inference: a proxy lead on the URL (`/api/cases` to
    `GET /cases`, #911) or a router mount on the template (#923), with the
    same tie rules, so a lookup names the route the linker linked."""
    endpoints: dict[str, tuple[str, str | None]] = {}
    suffix: dict[str, str] = {}
    mounts: dict[str, str] = {}
    for identity in identities:
        route_method, _, template = identity.partition(" ")
        template = template.strip()
        if not (
            template
            and route_method.upper() in (method, METHOD_ANY)
            and _has_literal_segment(template)
        ):
            continue
        endpoints[identity] = (identity, project)
        if (lead := url_suffix_match_lead(url, template)) is not None:
            suffix[identity] = lead
        elif (mount := template_mount_lead(url, template)) is not None:
            mounts[identity] = mount
    return sorted(
        identity
        for identity, _key, _lead in _resolve_inferred_matches(
            suffix, mounts, endpoints
        )
    )


def _resolve_inferred_matches(
    suffix: dict[str, str],
    mounts: dict[str, str],
    endpoints: dict[str, tuple[str, str | None]],
) -> list[tuple[str, str, str]]:
    # URL-side suffix inference outranks template-side mount inference: a
    # client-visible lead is stronger evidence than a mount the client
    # never speaks.
    matches = _resolve_suffix_matches(suffix, endpoints)
    if matches:
        return [(qn, KEY_LEAD_PREFIX, lead) for qn, lead in matches]
    return [
        (qn, KEY_MOUNT_PREFIX, mount)
        for qn, mount in _resolve_mount_matches(mounts, endpoints)
    ]


def _same_path_group(
    matches: dict[str, str], endpoints: dict[str, tuple[str, str | None]]
) -> list[tuple[str, str]]:
    # Several methods on ONE template path in ONE project are the same
    # resource, not an ambiguity; the group links exactly like an exact
    # match would (#925). The same path exposed by two projects stays a
    # genuine tie.
    paths = {endpoints[qn][0].partition(" ")[2] for qn in matches}
    projects = {endpoints[qn][1] for qn in matches}
    if len(paths) == 1 and len(projects) == 1:
        return list(matches.items())
    return []


def _resolve_suffix_matches(
    suffix: dict[str, str], endpoints: dict[str, tuple[str, str | None]]
) -> list[tuple[str, str]]:
    # Suffix matches are an inference: a unique match or a same-path method
    # group links; any other tie is dropped instead of guessed unless the
    # stripped lead itself names exactly one candidate's project
    # (`/y/some-service/review`).
    group = _same_path_group(suffix, endpoints)
    if group:
        return group
    named = [
        (qn, lead)
        for qn, lead in suffix.items()
        if (project := endpoints[qn][1]) is not None
        and _project_stem(project) in _lead_stems(lead)
    ]
    return named if len(named) == 1 else []


def _resolve_mount_matches(
    mounts: dict[str, str], endpoints: dict[str, tuple[str, str | None]]
) -> list[tuple[str, str]]:
    # Mounts link only when unique or a same-path method group; no
    # tie-breaking beyond that.
    return _same_path_group(mounts, endpoints)


def _lead_stems(lead: str) -> set[str]:
    return {segment.lower().replace("_", "-") for segment in lead.split("/") if segment}
