"""Derive broker routes from the current declarations and live message sites."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from typing import NamedTuple

from .. import constants as cs
from .. import cypher_queries as cq
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.constants import DYNAMIC_TARGET, ResourceKind
from ..parsers.io_access.resource_names import resource_qn
from ..services import IngestorProtocol, QueryProtocol
from .catalog import Catalog
from .facts import CONSUME, PUBLISH, Binding, File, Topic, parse_topic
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
_CLEAR_LINKS = """
MATCH (:Resource {kind:'TOPIC'})-[s:RESOLVES_TO]->(:Resource) DELETE s
"""


class Address(NamedTuple):
    topic: Topic
    role: cs.RelationshipType
    env: str = ""


def matches(pattern: str, route: str) -> bool:
    """RabbitMQ topic exchanges match dot-delimited words. A # may take none."""
    if pattern == route:
        return True
    parts = route.split(".") if route else []
    positions = {0}
    for token in pattern.split("."):
        if not positions:
            return False
        if token == "#":
            positions = set(range(min(positions), len(parts) + 1))
        else:
            positions = {
                i + 1 for i in positions if i < len(parts) and token in ("*", parts[i])
            }
    return len(parts) in positions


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


def stored(graph: QueryProtocol) -> dict[str, set[Binding]]:
    rules: dict[str, set[Binding]] = {}
    for row in graph.fetch_all(cq.CYPHER_TOPIC_BINDINGS):
        project, entries = row.get(cs.KEY_PROJECT), row.get("bindings")
        if not isinstance(project, str) or not isinstance(entries, list):
            continue
        current = rules.setdefault(project, set())
        for entry in entries:
            if not isinstance(entry, str):
                continue
            try:
                pair = json.loads(entry)
            except (ValueError, RecursionError):
                continue
            if (
                isinstance(pair, list)
                and len(pair) == 3
                and all(isinstance(n, str) for n in pair)
            ):
                receiver, source = map(parse_topic, pair[:2])
                if receiver and source:
                    current.add(Binding(receiver, source, pair[2]))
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
    partition = (
        "aws-cn" if china else "aws-us-gov" if region.startswith("us-gov-") else "aws"
    )
    return Topic(Broker.SQS, f"arn:{partition}:sqs:{region}:{account}:{name}")


def _targets(sites: set[Address], rules: Iterable[Binding]) -> set[Binding]:
    readers = {
        s.topic for s in sites if s.role == CONSUME and s.topic.name != DYNAMIC_TARGET
    }
    writers = {
        s.topic for s in sites if s.role == PUBLISH and s.topic.name != DYNAMIC_TARGET
    }
    exchanges: dict[str, list[tuple[str, Topic]]] = defaultdict(list)
    for topic in writers:
        if topic.broker == Broker.RABBITMQ:
            exchange, sep, route = topic.name.partition("::")
            if sep:
                exchanges[exchange].append((route, topic))
    result: set[Binding] = set()
    queues: dict[Topic, set[Topic]] = defaultdict(set)
    for topic in readers:
        if topic.broker == Broker.SQS:
            queues[_queue(topic)].add(topic)
    for topic in writers:
        if topic.broker == Broker.SQS:
            result.update(
                Binding(r, topic) for r in queues.get(_queue(topic), ()) if r != topic
            )
    for declared, source, _ in rules:
        receivers = (
            queues.get(_queue(declared), set())
            if declared.broker == Broker.SQS
            else {declared} & readers
        )
        if not receivers:
            continue
        if source in writers:
            result.update(Binding(r, source) for r in receivers if r != source)
        if source.broker == Broker.RABBITMQ:
            exchange, sep, pattern = source.name.partition("::")
            if sep and ("*" in pattern or "#" in pattern):
                result.update(
                    Binding(receiver, topic)
                    for route, topic in exchanges.get(exchange, ())
                    if matches(pattern, route)
                    for receiver in receivers
                    if receiver != topic
                )
    return result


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
    for workspace in workspace_rules():
        if rules.keys() & set(workspace.projects):
            effective.update(workspace.bindings)
    link(sink, sites, effective)
