"""Compute pod-to-pod paths admitted by Kubernetes NetworkPolicy rules."""

from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import permutations
from typing import NamedTuple

from ..types_defs import JsonValue
from .facts import DYNAMIC, PAIR, Plan, Route, Service
from .manifest import Document, items, mapping, named_rows, text


@dataclass(slots=True)
class Pod:
    service: Service
    namespace: str
    labels: Document
    listeners: dict[str, set[int]] = field(default_factory=dict)
    named_ports: dict[str, int] = field(default_factory=dict)

    def listen(self, raw: str, protocol: str, name: str = "") -> None:
        port = self.number(raw)
        if port:
            self.listeners.setdefault(protocol, set()).add(port)
            if name:
                self.named_ports[name] = port

    def number(self, raw: str) -> int:
        if raw.isascii() and raw.isdigit() and len(raw) <= 5:
            return int(raw)
        return self.named_ports.get(raw, 0)


class Policy(NamedTuple):
    namespace: str
    spec: Document


class Ports(NamedTuple):
    protocol: str
    first: int
    last: int


_ALL = (Ports("TCP", 1, 65535), Ports("UDP", 1, 65535), Ports("SCTP", 1, 65535))


def _satisfies(rule: Document, labels: Document) -> bool:
    key = text(rule.get("key"))
    match rule.get("operator"):
        case "In":
            return key in labels and labels[key] in items(rule.get("values"))
        case "NotIn":
            return key not in labels or labels[key] not in items(rule.get("values"))
        case "Exists":
            return key in labels
        case "DoesNotExist":
            return key not in labels
    return False


def matches(selector: Document, labels: Document) -> bool:
    if set(selector) - {"matchLabels", "matchExpressions"}:
        return False
    for key, value in mapping(selector.get("matchLabels")).items():
        if value == DYNAMIC or key not in labels or labels[key] != value:
            return False
    return all(
        _satisfies(rule, labels)
        for rule in named_rows(selector.get("matchExpressions"))
    )


def _peer(
    peer: Document, local: Pod, remote: Pod, namespaces: dict[str, Document]
) -> bool:
    if "ipBlock" in peer:
        return False
    selector = peer.get("namespaceSelector")
    if isinstance(selector, dict):
        labels = namespaces.get(remote.namespace, {}).copy()
        labels["kubernetes.io/metadata.name"] = remote.namespace
        if not matches(selector, labels):
            return False
    elif "podSelector" in peer and local.namespace != remote.namespace:
        return False
    return matches(mapping(peer.get("podSelector")), remote.labels)


def _ports(ports: JsonValue, target: Pod) -> Iterator[Ports]:
    if not ports:
        yield from _ALL
    for row in named_rows(ports):
        protocol = text(row.get("protocol")) or "TCP"
        if "port" not in row:
            yield Ports(protocol, 1, 65535)
            continue
        first = target.number(text(row["port"]))
        last = target.number(text(row["endPort"])) if "endPort" in row else first
        if 1 <= first <= last <= 65535:
            yield Ports(protocol, first, last)


def _applies(policy: Policy, pod: Pod, direction: str) -> bool:
    if policy.namespace != pod.namespace:
        return False
    spec = policy.spec
    types = items(spec.get("policyTypes"))
    if types:
        active = direction.title() in types
    else:
        active = direction == "ingress" or bool(spec.get("egress"))
    return active and matches(mapping(spec.get("podSelector")), pod.labels)


def _size(value: JsonValue) -> int:
    """How many values a policy holds, which bounds what one check of it costs."""
    if isinstance(value, dict):
        return 1 + sum(map(_size, value.values()))
    return 1 + sum(map(_size, value)) if isinstance(value, list) else 1


class Rules(NamedTuple):
    """The rules of the policies that isolate a pod in one direction, or None
    where no policy does and all traffic is let through."""

    rows: list[Document] | None
    size: int


def _rules(pod: Pod, policies: list[Policy], direction: str) -> Rules:
    applied = [p.spec.get(direction) for p in policies if _applies(p, pod, direction)]
    if not applied:
        return Rules(None, 0)
    return Rules(
        [row for rows in applied for row in named_rows(rows)],
        sum(map(_size, applied)),
    )


def _allow(
    rules: Rules,
    local: Pod,
    remote: Pod,
    namespaces: dict[str, Document],
    direction: str,
) -> set[Ports]:
    if rules.rows is None:
        return set(_ALL)
    allowed: set[Ports] = set()
    inbound = direction == "ingress"
    target = local if inbound else remote
    for rule in rules.rows:
        peers = rule.get("from" if inbound else "to")
        if not peers or any(
            _peer(p, local, remote, namespaces) for p in named_rows(peers)
        ):
            allowed.update(_ports(rule.get("ports"), target))
    return allowed


def _joined(ports: set[Ports]) -> list[Ports]:
    """The same ports in order, with no two ranges that overlap."""
    result: list[Ports] = []
    for item in sorted(ports):
        last = result[-1] if result else None
        if last and last.protocol == item.protocol and item.first <= last.last:
            result[-1] = last._replace(last=max(last.last, item.last))
        else:
            result.append(item)
    return result


def _common(left: list[Ports], right: list[Ports]) -> Iterator[Ports]:
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        if a.protocol == b.protocol:
            first, last = max(a.first, b.first), min(a.last, b.last)
            if first <= last:
                yield Ports(a.protocol, first, last)
        if (a.protocol, a.last) < (b.protocol, b.last):
            i += 1
        else:
            j += 1


def _path(outgoing: set[Ports], incoming: set[Ports], target: Pod) -> bool:
    for protocol, first, last in _common(_joined(outgoing), _joined(incoming)):
        if not target.listeners:
            return True
        listening = sorted(target.listeners.get(protocol, set()))
        at = bisect_left(listening, first)
        if at < len(listening) and listening[at] <= last:
            return True
    return False


def connect(
    plan: Plan, pods: list[Pod], policies: list[Policy], namespaces: dict[str, Document]
) -> None:
    others = len(pods) - 1
    if not plan.budget.spend(len(pods) * (len(policies) + PAIR * others)):
        return
    outward = [_rules(pod, policies, "egress") for pod in pods]
    inward = [_rules(pod, policies, "ingress") for pod in pods]
    if not plan.budget.spend(others * sum(rules.size for rules in outward + inward)):
        return
    via = "networkpolicy" if policies else "k8s"
    for i, j in permutations(range(len(pods)), 2):
        caller, target = pods[i], pods[j]
        if caller.service.identity == target.service.identity:
            continue
        outgoing = _allow(outward[i], caller, target, namespaces, "egress")
        incoming = _allow(inward[j], target, caller, namespaces, "ingress")
        if _path(outgoing, incoming, target):
            plan.routes.add(
                Route(caller.service.identity, target.service.identity, via)
            )
