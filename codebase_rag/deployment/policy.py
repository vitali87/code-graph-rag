"""Compute pod-to-pod paths admitted by Kubernetes NetworkPolicy rules."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import permutations
from typing import NamedTuple

from ..types_defs import JsonValue
from .facts import DYNAMIC, Plan, Route, Service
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


def matches(selector: Document, labels: Document) -> bool:
    if set(selector) - {"matchLabels", "matchExpressions"}:
        return False
    for key, value in mapping(selector.get("matchLabels")).items():
        if value == DYNAMIC or key not in labels or labels[key] != value:
            return False
    for rule in named_rows(selector.get("matchExpressions")):
        key = text(rule.get("key"))
        values = items(rule.get("values"))
        match rule.get("operator"):
            case "In":
                ok = key in labels and labels[key] in values
            case "NotIn":
                ok = key not in labels or labels[key] not in values
            case "Exists":
                ok = key in labels
            case "DoesNotExist":
                ok = key not in labels
            case _:
                return False
        if not ok:
            return False
    return True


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


def _allow(
    local: Pod,
    remote: Pod,
    policies: list[Policy],
    namespaces: dict[str, Document],
    direction: str,
) -> set[Ports]:
    isolated = False
    allowed: set[Ports] = set()
    inbound = direction == "ingress"
    target = local if inbound else remote
    for policy in policies:
        if not _applies(policy, local, direction):
            continue
        isolated = True
        for rule in named_rows(policy.spec.get(direction)):
            peers = rule.get("from" if inbound else "to")
            if not peers or any(
                _peer(p, local, remote, namespaces) for p in named_rows(peers)
            ):
                allowed.update(_ports(rule.get("ports"), target))
    return allowed if isolated else set(_ALL)


def _path(outgoing: set[Ports], incoming: set[Ports], target: Pod) -> bool:
    for outbound in outgoing:
        for inbound in incoming:
            if outbound.protocol != inbound.protocol:
                continue
            first = max(outbound.first, inbound.first)
            last = min(outbound.last, inbound.last)
            if first <= last and (
                not target.listeners
                or any(
                    first <= port <= last
                    for port in target.listeners.get(inbound.protocol, set())
                )
            ):
                return True
    return False


def connect(
    plan: Plan, pods: list[Pod], policies: list[Policy], namespaces: dict[str, Document]
) -> None:
    for caller, target in permutations(pods, 2):
        if caller.service.identity == target.service.identity:
            continue
        outgoing = _allow(caller, target, policies, namespaces, "egress")
        incoming = _allow(target, caller, policies, namespaces, "ingress")
        if _path(outgoing, incoming, target):
            plan.routes.add(
                Route(
                    caller.service.identity,
                    target.service.identity,
                    "networkpolicy" if policies else "k8s",
                )
            )
