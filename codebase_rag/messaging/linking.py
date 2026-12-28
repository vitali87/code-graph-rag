"""Derive broker routes from the current declarations and live message sites."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Collection, Iterable
from typing import NamedTuple

from .. import constants as cs
from .. import cypher_queries as cq
from ..budget import Budget
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.constants import DYNAMIC_TARGET, ResourceKind
from ..parsers.io_access.resource_names import resource_qn
from ..services import IngestorProtocol, QueryProtocol
from ..types_defs import ResultValue
from .catalog import Catalog
from .constants import CONSUME, PUBLISH
from .facts import Binding, File, Topic, parse_topic
from .infrastructure import workspace_rules

_R = cs.RelationshipType
_N = cs.NodeLabel
_QN = cs.KEY_QUALIFIED_NAME
_SET_RULES = """
MATCH (p:Project {name:$project}) SET p._topic_bindings = $bindings
"""
_SITES = """
MATCH ()-[s:PUBLISHES_TO|CONSUMES_FROM]->(t:Resource {kind:'TOPIC'})
RETURN DISTINCT t.name AS topic, type(s) AS role, s.env AS env
"""
# A callback can outlive the module that registered it. The handler owns
# its summaries, so deleting only that module does not retract them.
_STALE_DELIVERIES = """
MATCH (t:Resource {kind:'TOPIC'})-[f:FLOWS_TO]->()
OPTIONAL MATCH (h)-[s:CONSUMES_FROM]->(t)
WHERE h.qualified_name = f.scope AND s.parameter IS NOT NULL
WITH f,count(s) AS registrations WHERE registrations=0 DELETE f
"""
_WILD = re.compile(r"[*#]")
# About ten seconds of comparing routing keys with patterns.
COMPARISONS = 3_000_000
_TOO_MANY = (
    "The projects declare too many routing keys and wildcard bindings to compare "
    "in pairs. Some links between queues and exchanges are left out."
)
_CLEAR_LINKS = """
MATCH (:Resource {kind:'TOPIC'})-[s:RESOLVES_TO]->(:Resource) DELETE s
"""


class Address(NamedTuple):
    topic: Topic
    role: cs.RelationshipType
    env: str = ""


class _Route:
    """The words of a routing key, by where they stand."""

    __slots__ = ("end", "places", "text")

    def __init__(self, text: str) -> None:
        self.text = text
        words = text.split(".") if text else []
        self.places: dict[str, int] = defaultdict(int)
        for i, word in enumerate(words):
            self.places[word] |= 1 << i
        self.end = 1 << len(words)

    def fits(self, pattern: str) -> bool:
        """RabbitMQ topic exchanges match dot-delimited words. A # may take
        none, and a * takes one."""
        if pattern == self.text:
            return True
        # Bit i is set while the words before i match the tokens so far.
        reached = 1
        for token in pattern.split("."):
            if token == "#":
                reached = (self.end << 1) - (reached & -reached)
            else:
                here = self.end - 1 if token == "*" else self.places.get(token, 0)
                reached = (reached & here) << 1
            if not reached:
                return False
        return bool(reached & self.end)


def matches(pattern: str, route: str) -> bool:
    return _Route(route).fits(pattern)


def bindings(files: Iterable[File], catalog: Catalog) -> set[Binding]:
    result: set[Binding] = set()
    for file in files:
        result.update(rule._replace(path=file.path) for rule in file.bindings)
        for queue, exchange, key in file.routes:
            q = catalog.resolve(file, queue).literal
            e = catalog.resolve(file, exchange).literal
            k = catalog.resolve(file, key).literal
            if q and e and k:
                result.add(
                    Binding(
                        Topic(Broker.RABBITMQ, q),
                        Topic(Broker.RABBITMQ, f"{e}::{k}"),
                        file.path,
                    )
                )
    return result


def _binding(entry: ResultValue) -> Binding | None:
    """One route as `encode` writes it."""
    if not isinstance(entry, str):
        return None
    try:
        parts = json.loads(entry)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parts, list) or len(parts) != 3:
        return None
    if not all(isinstance(part, str) for part in parts):
        return None
    receiver, source = map(parse_topic, parts[:2])
    return Binding(receiver, source, parts[2]) if receiver and source else None


def stored(graph: QueryProtocol) -> dict[str, set[Binding]]:
    rules: dict[str, set[Binding]] = {}
    for row in graph.fetch_all(cq.CYPHER_TOPIC_BINDINGS):
        project, entries = row.get(cs.KEY_PROJECT), row.get("bindings")
        if isinstance(project, str) and isinstance(entries, list):
            rules.setdefault(project, set()).update(
                filter(None, map(_binding, entries))
            )
    return rules


def encode(rules: set[Binding]) -> list[str]:
    return [
        json.dumps([r.identity, s.identity, path], separators=(",", ":"))
        for r, s, path in sorted(rules)
    ]


def save(graph: QueryProtocol, project: str, rules: set[Binding] | None) -> None:
    graph.execute_write(
        _SET_RULES,
        {
            cs.KEY_PROJECT: project,
            "bindings": encode(rules) if rules is not None else None,
        },
    )


_SQS_URL = re.compile(
    r"https://sqs\.([a-z0-9-]+)\.amazonaws\.com(\.cn)?/([0-9]{12})/([\w-]+(?:\.fifo)?)",
    re.ASCII,
)


def _queue(topic: Topic) -> Topic:
    """SDKs send to URLs. Lambda event sources and SNS endpoints use ARNs."""
    if topic.broker != Broker.SQS or not (match := _SQS_URL.fullmatch(topic.name)):
        return topic
    region, china, account, name = match.groups()
    if bool(china) != region.startswith("cn-"):
        return topic
    partition = "aws-cn" if china else "aws"
    if region.startswith("us-gov-"):
        partition = "aws-us-gov"
    return Topic(Broker.SQS, f"arn:{partition}:sqs:{region}:{account}:{name}")


def _named(sites: Iterable[Address], role: cs.RelationshipType) -> set[Topic]:
    return {
        site.topic
        for site in sites
        if site.role == role and site.topic.name != DYNAMIC_TARGET
    }


class _Links:
    """Which queue or subscription takes the messages of which topic."""

    def __init__(self, sites: set[Address]) -> None:
        self.readers = _named(sites, CONSUME)
        self.writers = _named(sites, PUBLISH)
        self.found: set[Binding] = set()
        self.budget = Budget(COMPARISONS, _TOO_MANY)
        self.queues: dict[Topic, set[Topic]] = defaultdict(set)
        for topic in self.readers:
            if topic.broker == Broker.SQS:
                self.queues[_queue(topic)].add(topic)
        self.exchanges: dict[str, list[tuple[_Route, Topic]]] = defaultdict(list)
        for topic in self.writers:
            exchange, sep, route = topic.name.partition("::")
            if topic.broker == Broker.RABBITMQ and sep:
                self.exchanges[exchange].append((_Route(route), topic))

    def _join(self, receivers: Iterable[Topic], source: Topic) -> None:
        self.found.update(Binding(r, source) for r in receivers if r != source)

    def _receivers(self, declared: Topic) -> set[Topic]:
        if declared.broker == Broker.SQS:
            return self.queues.get(_queue(declared), set())
        return {declared} & self.readers

    def same_queue(self) -> None:
        for topic in self.writers:
            if topic.broker == Broker.SQS:
                self._join(self.queues.get(_queue(topic), ()), topic)

    def bind(self, rules: Iterable[Binding]) -> None:
        patterns: dict[tuple[str, str], set[Topic]] = defaultdict(set)
        for declared, source, _ in rules:
            receivers = self._receivers(declared)
            if not receivers:
                continue
            if source in self.writers:
                self._join(receivers, source)
            exchange, sep, pattern = source.name.partition("::")
            if source.broker == Broker.RABBITMQ and sep and _WILD.search(pattern):
                patterns[exchange, pattern] |= receivers
        for (exchange, pattern), receivers in sorted(patterns.items()):
            self._match(self.exchanges.get(exchange, []), pattern, receivers)

    def _match(
        self,
        routes: list[tuple[_Route, Topic]],
        pattern: str,
        receivers: set[Topic],
    ) -> None:
        # Each pattern is compared with each route, and each match joins
        # every queue of the pattern.
        if self.budget.spend(len(routes) * (pattern.count(".") + len(receivers))):
            for route, topic in routes:
                if route.fits(pattern):
                    self._join(receivers, topic)


def _targets(sites: set[Address], rules: Iterable[Binding]) -> set[Binding]:
    links = _Links(sites)
    links.same_queue()
    links.bind(rules)
    return links.found


def shared_rules(projects: Collection[str]) -> set[Binding]:
    """The routes of every workspace that has one of the projects."""
    return {
        rule
        for workspace in workspace_rules()
        if not set(workspace.projects).isdisjoint(projects)
        for rule in workspace.bindings
    }


def link(sink: IngestorProtocol, sites: set[Address], rules: Iterable[Binding]) -> None:
    links = {(r.qn, s.qn) for r, s, _ in _targets(sites, rules)}
    for address in sorted(sites):
        if key := address.env:
            env = resource_qn(ResourceKind.ENV, key, None)
            sink.ensure_node_batch(
                _N.RESOURCE,
                {_QN: env, cs.KEY_NAME: key, cs.KEY_KIND: ResourceKind.ENV.value},
            )
            links.add((address.topic.qn, env))
    for source, target in sorted(links):
        sink.ensure_relationship_batch(
            (_N.RESOURCE, _QN, source), _R.RESOLVES_TO, (_N.RESOURCE, _QN, target)
        )
    sink.flush_all()


def refresh(
    graph: QueryProtocol, sink: IngestorProtocol, rules: dict[str, set[Binding]]
) -> None:
    sites: set[Address] = set()
    for row in graph.fetch_all(_SITES):
        identity, role = row.get("topic"), row.get("role")
        if not isinstance(identity, str) or role not in (PUBLISH, CONSUME):
            continue
        broker, sep, name = identity.partition("::")
        if sep and broker in Broker:
            sites.add(
                Address(
                    Topic(Broker(broker), name), _R(role), str(row.get("env") or "")
                )
            )
    graph.execute_write(_STALE_DELIVERIES)
    graph.execute_write(_CLEAR_LINKS)
    effective = {r for group in rules.values() for r in group}
    link(sink, sites, effective | shared_rules(rules.keys()))
