"""Rebuild a project's message sites after code definitions are queryable."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Parser

from .. import constants as cs
from ..capture import CaptureSelection
from ..language_spec import get_language_for_extension
from ..parsers.flow_access.constants import (
    KEY_SCOPE,
    KEY_THROUGH,
    VIA_ARG_FORMAT,
    FlowKind,
)
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.constants import ResourceKind
from ..parsers.io_access.resource_names import resource_qn
from ..secure_files import ProjectFiles
from ..services import IngestorProtocol, QueryingIngestorProtocol
from ..source_symbols import SourceSymbols, Symbol
from ..types_defs import PropertyDict
from ..utils.source_encoding import is_binary_source
from . import linking
from .catalog import Catalog
from .constants import CONSUME, MESSAGE_VIA
from .facts import Binding, File, Site, Topic
from .infrastructure import read_manifest
from .kotlin import read_kotlin
from .plan import Plan, Reached, prior_delivery
from .python_reader import read_python
from .reader import read_tree

_N = cs.NodeLabel
_L = cs.SupportedLanguage
_MAX_BYTES = 8 * 1024 * 1024
_CLEAR = """
MATCH ()-[s:PUBLISHES_TO|CONSUMES_FROM]->(:Resource {kind:'TOPIC'})
WHERE s.project = $project
"""
CLEAR_PATHS = _CLEAR + " AND s.path IN $paths DELETE s"
CLEAR_PROJECT = _CLEAR + " DELETE s"
_ORPHANS = """
MATCH (t:Resource {kind:'TOPIC'})
OPTIONAL MATCH ()-[s:PUBLISHES_TO|CONSUMES_FROM]->(t)
WITH t,count(s) AS sites WHERE sites = 0 DETACH DELETE t
"""
# A subscription can move to another topic while its handler's file, and so the
# handler's deliveries, stay as they were.
_ENDED = f"""
MATCH (t:Resource {{kind:'TOPIC'}})-[f:FLOWS_TO]->(d)
WHERE f.scope STARTS WITH $project_prefix
  AND (f.via STARTS WITH '{MESSAGE_VIA}' OR f.scope = d.qualified_name)
OPTIONAL MATCH (h)-[s:CONSUMES_FROM]->(t) WHERE h.qualified_name = f.scope
WITH f,count(s) AS sites WHERE sites = 0 DELETE f
"""
_PRIOR_DELIVERIES = """
MATCH (t:Resource {kind:'TOPIC'})-[f:FLOWS_TO]->(r:Resource)
WHERE f.scope IN $handlers
RETURN f.scope AS scope,t.qualified_name AS src,r.kind AS kind,r.name AS name,
       f.via AS via,f.through AS through
"""

_LANGUAGES = frozenset({_L.PYTHON, _L.GO, _L.JAVA, _L.JS, _L.TS, _L.TSX, _L.CSHARP})
_YAML = (".yaml", ".yml")
_KOTLIN = (".kt", ".kts")


def _source(reader: ProjectFiles, root: Path, path: str) -> bytes:
    try:
        with reader.open_bytes(root / path, resolve=False) as stream:
            data = stream.read(_MAX_BYTES + 1)
    except OSError:
        return b""
    return data if len(data) <= _MAX_BYTES else b""


def _candidate(data: bytes) -> bool:
    # Avoid a second parse of ordinary source files. Modules imported by
    # broker sites are loaded below even when they only define constants.
    lower = data.lower()
    return any(
        marker in lower
        for marker in (
            b"produc",
            b"send",
            b"subscrib",
            b"publish",
            b"receive",
            b"listener",
            b"xadd",
            b"xread",
            b"agent",
            b"consum",
            b"writer",
            b"reader",
            b"queue",
            b"task",
            b"delay",
            b"apply_async",
            b"putevents",
            b"put_events",
            b"celery",
            b"kafka",
            b"message",
            b".run(",
            b".bind(",
        )
    )


def _parse(
    file: File, data: bytes, parsers: Mapping[cs.SupportedLanguage, Parser]
) -> None:
    if is_binary_source(data):
        return
    suffix = Path(file.path).suffix.lower()
    lang = get_language_for_extension(suffix)
    if suffix in _KOTLIN:
        read_kotlin(data, file)
    elif lang == _L.PYTHON:
        read_python(data, file)
    elif lang and lang in parsers:
        read_tree(parsers[lang].parse(data).root_node, file)


class _Collector:
    """The message facts of `selected`, or of every file, and the modules
    their names resolve in: another file is read once one imports it."""

    def __init__(
        self,
        root: Path,
        parsers: Mapping[cs.SupportedLanguage, Parser],
        selected: Collection[str] | None,
        *,
        deployment: bool,
    ) -> None:
        self.root = root.resolve()
        self.parsers = parsers
        self.selected = selected
        self.deployment = deployment
        self.files: list[File] = []
        self.parsed: set[str] = set()

    def _chosen(self, path: str) -> bool:
        return self.selected is None or path in self.selected

    def _reads(self, suffix: str) -> bool:
        lang = get_language_for_extension(suffix)
        return suffix in _KOTLIN or (lang in _LANGUAGES and lang in self.parsers)

    def _manifest(self, reader: ProjectFiles, path: str) -> File | None:
        manual = Path(path).name in ("topics.yaml", "topics.yml")
        if not self._chosen(path) or not (self.deployment or manual):
            return None
        file = File(path)
        data = _source(reader, self.root, path)
        read_manifest(data, file, deployment=self.deployment)
        return file if file.sites or file.bindings else None

    def _read(self, reader: ProjectFiles, file: File, data: bytes | None) -> None:
        if data is None:
            data = _source(reader, self.root, file.path)
        _parse(file, data, self.parsers)
        self.parsed.add(file.path)

    def _open(self, reader: ProjectFiles, path: str, suffix: str) -> File | None:
        if suffix in _YAML:
            return self._manifest(reader, path)
        if not self._reads(suffix):
            return None
        file = File(path)
        if self._chosen(path):
            data = _source(reader, self.root, path)
            if _candidate(data):
                self._read(reader, file, data)
        return file

    def read(self, files: Sequence[tuple[Path, str]]) -> tuple[list[File], Catalog]:
        with closing(ProjectFiles(self.root)) as reader:
            for source, path in sorted(files, key=lambda pair: pair[1]):
                if file := self._open(reader, path, source.suffix.lower()):
                    self.files.append(file)
            pending = [file for file in self.files if file.sites or file.routes]
            catalog = Catalog(self.files if pending else ())
            self._follow_imports(reader, catalog, pending)
        facts = [
            file
            for file in self.files
            if self._chosen(file.path) and (file.sites or file.routes or file.bindings)
        ]
        return facts, catalog

    def _follow_imports(
        self, reader: ProjectFiles, catalog: Catalog, pending: list[File]
    ) -> None:
        visited: set[str] = set()
        while pending:
            file = pending.pop()
            if file.path in visited:
                continue
            visited.add(file.path)
            for alias in file.imports:
                if owner := catalog.lookup(file, f"{alias}.*"):
                    target, _ = owner
                    if target.path not in self.parsed:
                        self._read(reader, target, None)
                    pending.append(target)


def prepare(
    root: Path,
    paths: Sequence[tuple[Path, str]],
    parsers: Mapping[cs.SupportedLanguage, Parser],
    capture: CaptureSelection,
    selected: frozenset[str] | None = None,
) -> Plan:
    """What the run reads of topics in `paths`, of those `selected` alone when
    it syncs one file."""
    files, catalog = _Collector(
        root, parsers, selected, deployment=capture.node_enabled(_N.SERVICE)
    ).read(paths)
    return Plan(root, paths, files, catalog, capture, selected)


def _handler(file: File, site: Site) -> str:
    if site.role != CONSUME:
        return ""
    return site.handler or file.callbacks.get(site.receiver, "")


def _caller(
    catalog: Catalog, symbols: SourceSymbols, file: File, site: Site
) -> tuple[Symbol | None, bool]:
    """The function a site belongs to, and whether it is a known handler."""
    callback = _handler(file, site)
    if callback and (target := catalog.lookup(file, callback)):
        owner, handler = target
        if fn := symbols.function(
            owner.path, handler, site.span.line if owner is file else 0
        ):
            return fn, True
    return symbols.caller(file.path, site.span.line), False


def clear_topics(graph: IngestorProtocol, project: str) -> None:
    if not isinstance(graph, QueryingIngestorProtocol):
        return
    rules = linking.stored(graph)
    if rules.pop(project, None) is not None:
        graph.execute_write(CLEAR_PROJECT, {cs.KEY_PROJECT: project})
        graph.execute_write(_ORPHANS)
        linking.save(graph, project, None)
        linking.refresh(graph, graph, rules)


class _Delivery(NamedTuple):
    topic: Topic
    handler: Symbol
    site: Site


class _Writer:
    """Writes the message sites and deliveries of one project."""

    def __init__(
        self,
        sink: IngestorProtocol,
        project: str,
        plan: Plan,
        symbols: SourceSymbols,
    ) -> None:
        self.sink = sink
        self.project = project
        self.plan = plan
        self.symbols = symbols
        capture = plan.capture
        self.resolve = capture.rel_enabled(cs.RelationshipType.RESOLVES_TO)
        self.addresses: set[linking.Address] = set()
        self.deliveries: dict[_Delivery, None] = {}

    def write_sites(self) -> None:
        for file in self.plan.files:
            for site in file.sites:
                if self.plan.capture.rel_enabled(site.role):
                    self._site(file, site)

    def _site(self, file: File, site: Site) -> None:
        catalog = self.plan.catalog
        key = catalog.topic(file, site)
        caller, resolved = _caller(catalog, self.symbols, file, site)
        if not key or not caller:
            return
        topic = Topic(site.broker, key.value)
        self._resource(topic.qn, topic.identity, ResourceKind.TOPIC.value)
        props = site.span.properties()
        props[cs.KEY_PROJECT] = self.project
        props[cs.KEY_PATH] = file.path
        if key.env and self.resolve:
            props["env"] = key.env
        delivered = site.role == CONSUME and key.literal and resolved
        if delivered and self.plan.flow_enabled:
            props["parameter"] = site.parameter
            self.deliveries[_Delivery(topic, caller, site)] = None
        self.addresses.add(linking.Address(topic, site.role, key.env))
        self.sink.ensure_relationship_batch(
            caller.ref(),
            site.role,
            (_N.RESOURCE, cs.KEY_QUALIFIED_NAME, topic.qn),
            props,
        )

    def _resource(self, qn: str, name: str, kind: str) -> None:
        self.sink.ensure_node_batch(
            _N.RESOURCE,
            {cs.KEY_QUALIFIED_NAME: qn, cs.KEY_NAME: name, cs.KEY_KIND: kind},
        )

    def write_deliveries(self, graph: IngestorProtocol) -> None:
        """Lead each message into its handler's parameters, and on to what
        they reach.

        Only sinks a parameter of the message reaches count. Other writes in
        the handler's body do not establish a continuation of its value.
        """
        handlers = {delivery.handler.qn for delivery in self.deliveries}
        prior = _prior_deliveries(graph, handlers - self.plan.walked)
        for topic, handler, site in self.deliveries:
            source = (_N.RESOURCE, cs.KEY_QUALIFIED_NAME, topic.qn)
            for index in self.plan.parameters(handler.qn, site):
                self.sink.ensure_relationship_batch(
                    source,
                    cs.RelationshipType.FLOWS_TO,
                    handler.ref(),
                    {
                        cs.KEY_KIND: FlowKind.ARG.value,
                        KEY_SCOPE: handler.qn,
                        cs.KEY_VIA: VIA_ARG_FORMAT.format(index=index),
                    },
                )
            reached = self.plan.reached(handler.qn, site) | {
                known
                for known in prior.get(handler.qn, ())
                if bool(known.via.takes) == (site.broker == Broker.CELERY)
            }
            for kind, name, via, through in sorted(reached, key=str):
                qn = resource_qn(ResourceKind(kind), name, self.project)
                self._resource(qn, name, kind)
                self.sink.ensure_relationship_batch(
                    source,
                    cs.RelationshipType.FLOWS_TO,
                    (_N.RESOURCE, cs.KEY_QUALIFIED_NAME, qn),
                    {
                        cs.KEY_KIND: FlowKind.RESOURCE.value,
                        cs.KEY_VIA: str(via),
                        KEY_SCOPE: handler.qn,
                        KEY_THROUGH: list(through),
                    },
                )


def _prior_deliveries(
    graph: IngestorProtocol, handlers: Collection[str]
) -> dict[str, set[Reached]]:
    """What the graph says of handlers in files this run left as they were."""
    result: dict[str, set[Reached]] = defaultdict(set)
    if handlers and isinstance(graph, QueryingIngestorProtocol):
        for row in graph.fetch_all(_PRIOR_DELIVERIES, {"handlers": sorted(handlers)}):
            if reached := prior_delivery(row):
                result[str(row["scope"])].add(reached)
    return result


def _save_rules(
    graph: QueryingIngestorProtocol,
    project: str,
    plan: Plan,
    rules: dict[str, set[Binding]],
    local: set[Binding],
    *,
    active: bool,
) -> None:
    """Store the project's routes and link every project's topics again."""
    selected = plan.selected
    if selected is not None:
        local = local | {
            rule for rule in rules.get(project, set()) if rule.path not in selected
        }
    if active or selected is not None:
        rules[project] = local
        linking.save(graph, project, local)
    else:
        rules.pop(project, None)
        linking.save(graph, project, None)
    linking.refresh(graph, graph, rules)


def index_topics(
    sink: IngestorProtocol,
    graph: IngestorProtocol,
    project: str,
    plan: Plan,
    symbols: SourceSymbols,
    *,
    owns: Callable[[str], bool] | None = None,
) -> None:
    """Replace the message sites of the plan's files. `owns` is given when
    `symbols` still lacks the definitions of the files the run left alone."""
    writer = _Writer(sink, project, plan, symbols)
    local = linking.bindings(plan.files, plan.catalog) if writer.resolve else set()
    active = bool(local) or any(file.sites for file in plan.files)
    store = graph if isinstance(graph, QueryingIngestorProtocol) else None
    rules = linking.stored(store) if store else {}
    if not active and project not in rules:
        return
    if store:
        if owns is not None and active:
            symbols.load(store, project, owns)
        params: PropertyDict = {cs.KEY_PROJECT: project}
        if plan.selected is None:
            store.execute_write(CLEAR_PROJECT, params)
        else:
            params["paths"] = sorted(plan.selected)
            store.execute_write(CLEAR_PATHS, params)
    writer.write_sites()
    writer.write_deliveries(graph)
    sink.flush_all()
    if store:
        store.execute_write(_ENDED, {cs.KEY_PROJECT_PREFIX: f"{project}."})
        store.execute_write(_ORPHANS)
        _save_rules(store, project, plan, rules, local, active=active)
    elif writer.resolve:
        linking.link(sink, writer.addresses, local | linking.shared_rules({project}))
