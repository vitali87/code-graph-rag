"""Rebuild a project's message sites after code definitions are queryable."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import closing
from pathlib import Path

from tree_sitter import Parser

from .. import constants as cs
from ..capture import CaptureSelection
from ..language_spec import get_language_for_extension
from ..parsers.flow_access.constants import KEY_SCOPE, VIA_ARG_FORMAT, FlowKind
from ..parsers.io_access.constants import ResourceKind
from ..parsers.io_access.resource_names import resource_qn
from ..secure_files import ProjectFiles
from ..services import IngestorProtocol, QueryProtocol
from ..source_symbols import SourceSymbols, Symbol
from . import linking
from .catalog import Catalog
from .constants import MESSAGE_VIA
from .facts import File, Site, Topic
from .infrastructure import read_manifest, workspace_rules
from .kotlin import read_kotlin
from .plan import Plan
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
    suffix = Path(file.path).suffix.lower()
    lang = get_language_for_extension(suffix)
    if suffix in _KOTLIN:
        read_kotlin(data, file)
    elif lang == _L.PYTHON:
        read_python(data, file)
    elif lang and lang in parsers:
        read_tree(parsers[lang].parse(data).root_node, file)


def _collect(
    root: Path,
    files: Sequence[tuple[Path, str]],
    parsers: Mapping[cs.SupportedLanguage, Parser],
    selected: Collection[str] | None,
    *,
    deployment: bool = False,
) -> tuple[list[File], Catalog]:
    """The message facts of `selected`, or of every file, and the modules
    their names resolve in: another file is read once one imports it."""
    result: list[File] = []
    pending: list[File] = []
    parsed: set[str] = set()
    root = root.resolve()
    with closing(ProjectFiles(root)) as reader:
        for source, path in sorted(files, key=lambda pair: pair[1]):
            suffix = source.suffix.lower()
            chosen = selected is None or path in selected
            if suffix in _YAML:
                if not chosen:
                    continue
                if deployment or source.name in ("topics.yaml", "topics.yml"):
                    file = File(path)
                    read_manifest(
                        _source(reader, root, path), file, deployment=deployment
                    )
                    if file.sites or file.bindings:
                        result.append(file)
                    if file.sites:
                        pending.append(file)
                continue
            lang = get_language_for_extension(suffix)
            if suffix not in _KOTLIN and (
                not lang or lang not in _LANGUAGES or lang not in parsers
            ):
                continue
            file = File(path)
            result.append(file)
            if chosen and _candidate(data := _source(reader, root, path)):
                _parse(file, data, parsers)
                parsed.add(path)
                if file.sites or file.routes:
                    pending.append(file)
        modules = Catalog(result if pending else ())
        visited: set[str] = set()
        while pending:
            file = pending.pop()
            if file.path in visited:
                continue
            visited.add(file.path)
            for alias in file.imports:
                if owner := modules.lookup(file, f"{alias}.*"):
                    target, _ = owner
                    if target.path not in parsed:
                        _parse(target, _source(reader, root, target.path), parsers)
                        parsed.add(target.path)
                    pending.append(target)
    facts = [
        file
        for file in result
        if (selected is None or file.path in selected)
        and (file.sites or file.routes or file.bindings)
    ]
    return facts, modules


def prepare(
    root: Path,
    paths: Sequence[tuple[Path, str]],
    parsers: Mapping[cs.SupportedLanguage, Parser],
    capture: CaptureSelection,
    selected: frozenset[str] | None = None,
) -> Plan:
    """What the run reads of topics in `paths`, of those `selected` alone when
    it syncs one file."""
    files, catalog = _collect(
        root, paths, parsers, selected, deployment=capture.node_enabled(_N.SERVICE)
    )
    return Plan(root, paths, files, catalog, capture, selected)


def _caller(
    catalog: Catalog, symbols: SourceSymbols, file: File, site: Site
) -> tuple[Symbol | None, bool]:
    callback = site.handler or (
        file.callbacks.get(site.receiver, "")
        if site.role == cs.RelationshipType.CONSUMES_FROM
        else ""
    )
    if callback and (target := catalog.lookup(file, callback)):
        owner, handler = target
        if fn := symbols.function(
            owner.path, handler, site.span.line if owner is file else 0
        ):
            return fn, True
    return symbols.caller(file.path, site.span.line), False


def clear_topics(graph: IngestorProtocol, project: str) -> None:
    if not isinstance(graph, QueryProtocol):
        return
    rules = linking.stored(graph)
    if rules.pop(project, None) is not None:
        graph.execute_write(CLEAR_PROJECT, {cs.KEY_PROJECT: project})
        graph.execute_write(_ORPHANS)
        linking.save(graph, project, None)
        linking.refresh(graph, graph, rules)


def _delivery(
    sink: IngestorProtocol,
    plan: Plan,
    topic: Topic,
    handler: Symbol,
    parameter: int,
    project: str,
) -> None:
    ref = (_N.RESOURCE, cs.KEY_QUALIFIED_NAME, topic.qn)
    sink.ensure_relationship_batch(
        ref,
        cs.RelationshipType.FLOWS_TO,
        handler.ref(),
        {
            cs.KEY_KIND: FlowKind.ARG.value,
            KEY_SCOPE: handler.qn,
            cs.KEY_VIA: VIA_ARG_FORMAT.format(index=parameter),
        },
    )
    # Only sinks the handler's message parameter reaches. Other writes in
    # its body do not establish a continuation of the incoming value.
    if summary := plan.handlers.get((handler.qn, parameter)):
        _, targets = summary
        for kind, name in sorted(targets):
            qn = resource_qn(kind, name, project)
            sink.ensure_node_batch(
                _N.RESOURCE,
                {cs.KEY_QUALIFIED_NAME: qn, cs.KEY_NAME: name, cs.KEY_KIND: kind.value},
            )
            sink.ensure_relationship_batch(
                ref,
                cs.RelationshipType.FLOWS_TO,
                (_N.RESOURCE, cs.KEY_QUALIFIED_NAME, qn),
                {
                    cs.KEY_KIND: FlowKind.RESOURCE.value,
                    cs.KEY_VIA: MESSAGE_VIA,
                    KEY_SCOPE: handler.qn,
                },
            )


def index_topics(
    sink: IngestorProtocol,
    graph: IngestorProtocol,
    project: str,
    root: Path,
    paths: Sequence[tuple[Path, str]],
    parsers: Mapping[cs.SupportedLanguage, Parser],
    symbols: SourceSymbols,
    *,
    load_existing: bool,
    owns: Callable[[str], bool],
    capture: CaptureSelection,
    plan: Plan | None,
) -> None:
    plan = plan or prepare(root, paths, parsers, capture)
    files = plan.files
    catalog = plan.catalog
    selected = plan.selected
    resolve = capture.rel_enabled(cs.RelationshipType.RESOLVES_TO)
    local = linking.bindings(files, catalog) if resolve else set()
    sites: set[linking.Address] = set()
    active = bool(local) or any(file.sites for file in files)
    rules = linking.stored(graph) if isinstance(graph, QueryProtocol) else {}
    if not active and project not in rules:
        return
    if isinstance(graph, QueryProtocol):
        if load_existing and active:
            symbols.load(graph, project, owns)
        if selected is not None:
            graph.execute_write(
                CLEAR_PATHS, {cs.KEY_PROJECT: project, "paths": sorted(selected)}
            )
        else:
            graph.execute_write(CLEAR_PROJECT, {cs.KEY_PROJECT: project})
    for file in files:
        for site in file.sites:
            if not capture.rel_enabled(site.role):
                continue
            key = catalog.topic(file, site)
            caller, resolved = _caller(catalog, symbols, file, site)
            if not key or not caller:
                continue
            topic = Topic(site.broker, key.value)
            sink.ensure_node_batch(
                _N.RESOURCE,
                {
                    cs.KEY_QUALIFIED_NAME: topic.qn,
                    cs.KEY_NAME: topic.identity,
                    cs.KEY_KIND: ResourceKind.TOPIC.value,
                },
            )
            props = site.span.properties()
            props[cs.KEY_PROJECT] = project
            props[cs.KEY_PATH] = file.path
            if key.env and resolve:
                props["env"] = key.env
            if (
                site.role == cs.RelationshipType.CONSUMES_FROM
                and capture.rel_enabled(cs.RelationshipType.FLOWS_TO)
                and key.literal
                and resolved
            ):
                props["parameter"] = site.parameter
                _delivery(sink, plan, topic, caller, site.parameter, project)
            sites.add(linking.Address(topic, site.role, key.env))
            sink.ensure_relationship_batch(
                caller.ref(),
                site.role,
                (_N.RESOURCE, cs.KEY_QUALIFIED_NAME, topic.qn),
                props,
            )
    sink.flush_all()
    if isinstance(graph, QueryProtocol):
        graph.execute_write(_ORPHANS)
        if selected is not None:
            local.update(
                rule for rule in rules.get(project, set()) if rule.path not in selected
            )
        if active or selected is not None:
            rules[project] = local
            linking.save(graph, project, local)
        else:
            rules.pop(project, None)
            linking.save(graph, project, None)
        linking.refresh(graph, graph, rules)
    elif resolve:
        for workspace in workspace_rules():
            if project in workspace.projects:
                local.update(workspace.bindings)
        linking.link(sink, sites, local)
