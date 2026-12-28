"""Explicit workspace routes and finite SNS, SQS and EventBridge declarations."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import closing
from itertools import islice, product
from pathlib import Path
from typing import NamedTuple

from ..deployment.manifest import (
    Document,
    documents,
    field_line,
    items,
    mapping,
    named_rows,
    text,
)
from ..parsers.io_access.brokers.base import Broker
from ..secure_files import ProjectFiles
from ..types_defs import JsonValue
from ..workspaces.storage import (
    WorkspaceError,
    list_workspaces,
    load_workspace,
    workspaces_dir,
)
from .constants import CONSUME
from .facts import Binding, File, Name, Site, Span, Topic, parse_topic

_HANDLERS = {"AWS::Lambda::Function", "AWS::Serverless::Function"}
_AWS_NAMES = {
    "AWS::SQS::Queue": (Broker.SQS, "QueueName"),
    "AWS::SNS::Topic": (Broker.SNS, "TopicName"),
}
_SERVERLESS_EVENTS = {"sqs": "SQS", "sns": "SNS", "eventBridge": "eventBridge"}
_PATH = re.compile(r"[\w$./-]+\.[\w$]+")
_MAX_RULES = 4096


class WorkspaceRules(NamedTuple):
    name: str
    projects: tuple[str, ...]
    bindings: tuple[Binding, ...]


def _explicit(data: Document) -> Iterator[Binding]:
    for entry in named_rows(data.get("bindings")):
        source = parse_topic(text(entry.get("from")))
        receiver = parse_topic(text(entry.get("to")))
        if source and receiver:
            yield Binding(receiver, source)


def workspace_rules() -> Iterator[WorkspaceRules]:
    directory = workspaces_dir().resolve()
    for name in sorted(list_workspaces()):
        path = directory / name / "topics.yaml"
        try:
            with (
                closing(ProjectFiles(directory)) as reader,
                reader.open_bytes(path, resolve=False) as stream,
            ):
                body = stream.read(1024 * 1024 + 1)
            if len(body) > 1024 * 1024:
                continue
            workspace = load_workspace(name)
        except (OSError, WorkspaceError):
            continue
        rules = {
            r
            for doc in documents(path.name, body.decode("utf-8", errors="replace"))
            for r in _explicit(doc.data)
        }
        if rules:
            yield WorkspaceRules(
                name, tuple(sorted(workspace.project_names())), tuple(sorted(rules))
            )


def _reference(value: JsonValue) -> str:
    obj = mapping(value)
    attr = obj.get("Fn::GetAtt")
    seq = items(attr)
    raw = text(obj.get("Ref")) or text(seq[0] if seq else attr) or text(value)
    return raw.removesuffix(".Arn")


def _static(name: str) -> str:
    return "" if "${" in name or "{{" in name else name


def _events(pattern: Document, bus: str) -> Iterator[Topic]:
    sources = items(pattern.get("source"))
    details = items(pattern.get("detail-type"))
    for source, detail in islice(product(sources, details), _MAX_RULES):
        if _static(text(source)) and _static(text(detail)) and _static(bus):
            yield Topic(Broker.EVENTBRIDGE, f"{bus}::{source}::{detail}")


class Infrastructure:
    def __init__(self, file: File) -> None:
        self.file = file
        self.topics: dict[str, Topic] = {}
        self.handlers: dict[str, str] = {}

    def consume(self, handler: str, topic: Topic, line: int) -> None:
        handler = handler.replace("/", ".").lstrip(".")
        if not _PATH.fullmatch(handler) or not _static(topic.name):
            return
        head = handler.split(".")[0]
        self.file.imports[head] = head
        self.file.sites.append(
            Site(
                CONSUME,
                topic.broker,
                Name(topic.name),
                Span(line, 0, line, 0),
                handler=handler,
            )
        )

    def address(self, broker: Broker, value: JsonValue) -> Topic | None:
        ref = _reference(value)
        if ref in self.topics:
            return self.topics[ref]
        if name := _static(ref):
            return Topic(broker, name)
        return None

    def subscription(self, props: Document) -> None:
        if text(props.get("Protocol")).lower() != "sqs":
            return
        source = self.address(Broker.SNS, props.get("TopicArn"))
        receiver = self.address(Broker.SQS, props.get("Endpoint"))
        if source and receiver:
            self.file.bindings.append(Binding(receiver, source))

    def event(self, handler: str, kind: str, config: JsonValue, line: int) -> None:
        options = mapping(config)
        if kind in ("SQS", "SNS"):
            target = options.get("Queue" if kind == "SQS" else "Topic")
            topic = self.address(
                Broker(kind.lower()), target or options.get("arn") or config
            )
            if topic:
                self.consume(handler, topic, line)
        elif kind in ("EventBridgeRule", "CloudWatchEvent", "eventBridge"):
            pattern = mapping(options.get("Pattern") or options.get("pattern"))
            bus = (
                text(options.get("EventBusName") or options.get("eventBus"))
                or "default"
            )
            for event in _events(pattern, bus):
                self.consume(handler, event, line)

    def rule(self, props: Document) -> None:
        pattern = mapping(props.get("EventPattern"))
        bus = text(props.get("EventBusName")) or "default"
        line = field_line(props, "EventPattern")
        for event, target in islice(
            product(_events(pattern, bus), named_rows(props.get("Targets"))), _MAX_RULES
        ):
            name = _reference(target.get("Arn"))
            if handler := self.handlers.get(name):
                self.consume(handler, event, line)
            elif receiver := self.topics.get(name):
                self.file.bindings.append(Binding(receiver, event))

    def _name(self, name: str, kind: str, props: Document) -> None:
        """Note what a resource's logical name stands for."""
        if kind in _AWS_NAMES:
            broker, key = _AWS_NAMES[kind]
            if destination := _static(text(props.get(key))):
                self.topics[name] = Topic(broker, destination)
        elif kind in _HANDLERS:
            self.handlers[name] = text(props.get("Handler"))

    def _connect(self, name: str, kind: str, props: Document) -> None:
        """Read which messages a resource takes."""
        if kind in _HANDLERS:
            for raw in mapping(props.get("Events")).values():
                item = mapping(raw)
                self.event(
                    self.handlers[name],
                    text(item.get("Type")),
                    item.get("Properties"),
                    field_line(item, "Type"),
                )
        elif kind == "AWS::SNS::Subscription":
            self.subscription(props)
        elif kind == "AWS::SNS::Topic":
            for obj in named_rows(props.get("Subscription")):
                self.subscription({**obj, "TopicArn": name})
        elif kind == "AWS::Events::Rule":
            self.rule(props)
        elif kind == "AWS::Lambda::EventSourceMapping":
            target = _reference(props.get("FunctionName"))
            if handler := self.handlers.get(target):
                source = props.get("EventSourceArn")
                self.event(handler, "SQS", source, field_line(props, "EventSourceArn"))

    def _function(self, config: Document) -> None:
        """Read the events of one function of a Serverless Framework file."""
        for obj in named_rows(config.get("events")):
            for event, kind in _SERVERLESS_EVENTS.items():
                if event in obj:
                    line = field_line(obj, event)
                    self.event(text(config.get("handler")), kind, obj[event], line)

    def read(self, data: Document) -> None:
        resources = mapping(
            data.get("Resources") or mapping(data.get("resources")).get("Resources")
        )
        declared = [
            (name, text(obj.get("Type")), mapping(obj.get("Properties")))
            for name, obj in ((name, mapping(raw)) for name, raw in resources.items())
        ]
        for resource in declared:
            self._name(*resource)
        for resource in declared:
            self._connect(*resource)
        for function in mapping(data.get("functions")).values():
            self._function(mapping(function))


def read_manifest(data: bytes, file: File, *, deployment: bool) -> None:
    manual = Path(file.path).name in ("topics.yaml", "topics.yml")
    if not manual and (
        not deployment or (b"AWS::" not in data and b"functions:" not in data)
    ):
        return
    for document in documents(file.path, data.decode("utf-8", errors="replace")):
        if manual:
            file.bindings.extend(_explicit(document.data))
        else:
            Infrastructure(file).read(document.data)
