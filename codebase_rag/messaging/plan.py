"""Share broker arguments with the existing interprocedural flow pass."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from .. import constants as cs
from ..capture import CaptureSelection
from ..parsers.flow_access.constants import VIA_ARG_FORMAT, VIA_KW_FORMAT
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.constants import ResourceKind
from .catalog import Catalog
from .constants import TOPIC_PREFIX, MessageVia, message_via
from .facts import CONSUME, File, Name, Site, TaskArguments, Topic


class Payload(NamedTuple):
    identity: str
    channels: tuple[str, ...]
    nested: tuple[Name, ...]
    arguments: TaskArguments | None


class Reached(NamedTuple):
    """A resource that a handler's message goes on to, and the functions the
    message is handed to on the way."""

    kind: str
    name: str
    via: MessageVia
    through: tuple[str, ...] = ()


class Summaries(NamedTuple):
    """What the flow pass found out about the functions it walked."""

    walked: frozenset[str] = frozenset()
    # The names of each function's positional parameters.
    params: Mapping[str, list[str | None]] = {}
    # (function, parameter) -> the sinks it reaches: kind, name, how it is
    # sent there and the HTTP method.
    sinks: Mapping[tuple[str, str], set[tuple[ResourceKind, str, str, str]]] = {}
    # (handler, parameter) -> the functions the parameter is handed on to.
    chains: Mapping[tuple[str, str], frozenset[str]] = {}
    # What the graph held of the walked handlers' deliveries before.
    prior: Mapping[str, frozenset[Reached]] = {}


def prior_delivery(row: Mapping[str, object]) -> Reached | None:
    """A message's way to a resource, as an edge of the graph records it."""
    source, kind, name = (str(row.get(key) or "") for key in ("src", "kind", "name"))
    via = message_via(row.get(cs.KEY_VIA))
    if via is None or not source.startswith(TOPIC_PREFIX) or not kind:
        return None
    through = row.get(cs.KEY_THROUGH)
    chain = through if isinstance(through, (list, tuple)) else ()
    return Reached(kind, name, via, tuple(map(str, chain)))


class Plan:
    def __init__(
        self,
        root: Path,
        paths: Sequence[tuple[Path, str]],
        files: list[File],
        catalog: Catalog,
        capture: CaptureSelection,
        selected: frozenset[str] | None = None,
    ) -> None:
        self.paths = paths
        # The one file a sync of it replaces the messages of; None for all.
        self.selected = selected
        self.files = files
        self.catalog = catalog
        self.capture = capture
        self.flow_enabled = capture.rel_enabled(cs.RelationshipType.FLOWS_TO)
        self.celery_decorators: dict[Path, frozenset[int]] = {}
        self.payloads: dict[Path, dict[tuple[int, int], list[Payload]]] = {}
        self.in_file: dict[tuple[int, int], list[Payload]] = {}
        # The names of the functions that may take a message.
        self.handlers: set[str] = set()
        self._summaries = Summaries()
        for file in files:
            file.sites = list(self._sites(file))
            if lines := frozenset(
                site.span.line
                for site in file.sites
                if site.role == CONSUME and site.broker == Broker.CELERY
            ):
                self.celery_decorators[root / file.path] = lines
            if self.flow_enabled and (payloads := self._payloads(file)):
                self.payloads[root / file.path] = payloads

    def _sites(self, file: File) -> Iterable[Site]:
        for site in file.sites:
            if not self.capture.rel_enabled(site.role):
                yield site
            elif site.role == CONSUME:
                handler = site.handler or file.callbacks.get(site.receiver, "")
                self.handlers.add(handler.rpartition(".")[2])
                yield from self.catalog.subscriptions(file, site)
            else:
                yield site

    def _payloads(self, file: File) -> dict[tuple[int, int], list[Payload]]:
        """What each publishing call of a file sends, by where the call is."""
        locations: dict[tuple[int, int], list[Payload]] = defaultdict(list)
        for site in file.sites:
            if site.role == CONSUME or not self.capture.rel_enabled(site.role):
                continue
            key = self.catalog.topic(file, site)
            if key and key.literal:
                locations[site.span.line, site.span.col].append(
                    Payload(
                        Topic(site.broker, key.literal).identity,
                        site.channels,
                        site.payload,
                        site.arguments,
                    )
                )
        return locations

    def select(self, path: Path) -> None:
        self.in_file = self.payloads.get(path, {})

    def summarize(self, summaries: Summaries) -> None:
        self._summaries = summaries

    @property
    def walked(self) -> frozenset[str]:
        """The functions this run read, and so knows the parameters of."""
        return self._summaries.walked

    def parameters(self, handler: str, site: Site) -> list[int]:
        """The places of the parameters a delivery at `site` fills."""
        if site.broker != Broker.CELERY:
            return [site.parameter]
        names = self._summaries.params.get(handler, [])
        return list(range(site.parameter, len(names))) or [site.parameter]

    def reached(self, handler: str, site: Site) -> set[Reached]:
        """The resources a message that `handler` gets at `site` goes on to."""
        names = self._summaries.params.get(handler, [])
        found: set[Reached] = set()
        for index in self.parameters(handler, site):
            name = names[index] if index < len(names) else None
            if name is not None:
                found |= self._goes_on(handler, name, _ways(index, name, site))
        return found

    def _goes_on(self, handler: str, name: str, takes: frozenset[str]) -> set[Reached]:
        known = self._summaries
        chain = known.chains.get((handler, name), frozenset())
        through = tuple(sorted(chain))
        found = {
            # Only a task tells the arguments it is sent apart.
            Reached(
                kind,
                target,
                MessageVia(takes, via if kind == ResourceKind.TOPIC else ""),
                through,
            )
            for kind, target, via, _verb in known.sinks.get((handler, name), ())
        }
        # A function in a file this run left as it was may still pass it on.
        unread = chain - known.walked
        found.update(
            prior
            for prior in known.prior.get(handler, ())
            if prior.via.takes == takes and not unread.isdisjoint(prior.through)
        )
        return found


def _ways(index: int, name: str, site: Site) -> frozenset[str]:
    if site.broker != Broker.CELERY:
        return frozenset()
    place = VIA_ARG_FORMAT.format(index=index - site.parameter)
    return frozenset({place, VIA_KW_FORMAT.format(name=name)})
