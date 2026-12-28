"""Share broker arguments with the existing interprocedural flow pass."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from .. import constants as cs
from ..capture import CaptureSelection
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.constants import ResourceKind
from .catalog import Catalog
from .facts import CONSUME, File, Name, Topic


class Payload(NamedTuple):
    identity: str
    channels: tuple[str, ...]
    nested: tuple[Name, ...]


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
        self.flow_enabled = capture.rel_enabled(cs.RelationshipType.FLOWS_TO)
        self.celery_decorators: dict[Path, frozenset[int]] = {}
        self.payloads: dict[Path, dict[tuple[int, int], list[Payload]]] = {}
        self.handlers: dict[
            tuple[str, int], tuple[str, set[tuple[ResourceKind, str]]]
        ] = {}
        self.in_file: dict[tuple[int, int], list[Payload]] = {}
        self.has_handlers = False
        for file in files:
            file.sites = [
                expanded
                for site in file.sites
                for expanded in (
                    self.catalog.subscriptions(file, site)
                    if site.role == CONSUME
                    else (site,)
                )
            ]
            if lines := frozenset(
                site.span.line
                for site in file.sites
                if site.role == CONSUME and site.broker == Broker.CELERY
            ):
                self.celery_decorators[root / file.path] = lines
            if not self.flow_enabled:
                continue
            locations: dict[tuple[int, int], list[Payload]] = defaultdict(list)
            for site in file.sites:
                if not capture.rel_enabled(site.role):
                    continue
                if site.role == CONSUME:
                    self.has_handlers = True
                    continue
                key = self.catalog.topic(file, site)
                if not key or not key.literal:
                    continue
                identity = Topic(site.broker, key.literal).identity
                locations[site.span.line, site.span.col].append(
                    Payload(identity, site.channels, site.payload)
                )
            if locations:
                self.payloads[root / file.path] = locations

    def select(self, path: Path) -> None:
        self.in_file = self.payloads.get(path, {})

    def summarize(
        self,
        params: Mapping[str, list[str | None]],
        sinks: Mapping[tuple[str, str], set[tuple[ResourceKind, str, str, str]]],
    ) -> None:
        if self.has_handlers:
            for (owner, param), targets in sinks.items():
                names = params.get(owner, [])
                if param in names:
                    # A delivery says where the message goes on to, not by
                    # which channel or HTTP method.
                    reached = {(kind, name) for kind, name, _via, _verb in targets}
                    self.handlers[owner, names.index(param)] = (param, reached)
