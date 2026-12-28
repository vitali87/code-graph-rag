"""Location-preserving message facts, independent of a graph backend."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass, field
from typing import NamedTuple

from .. import constants as cs
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.constants import DYNAMIC_TARGET, ResourceKind
from ..parsers.io_access.resource_names import resource_qn
from ..types_defs import PropertyDict
from .constants import TOPIC_PREFIX

PUBLISH = cs.RelationshipType.PUBLISHES_TO
CONSUME = cs.RelationshipType.CONSUMES_FROM
# The longest name a broker takes is a 2048-character ARN. A longer one is not
# a destination, and one of a megabyte would be compared with every other.
MAX_NAME = 2048


class Topic(NamedTuple):
    broker: Broker
    name: str

    @property
    def identity(self) -> str:
        return f"{self.broker}::{self.name}"

    @property
    def qn(self) -> str:
        return resource_qn(ResourceKind.TOPIC, self.identity, None)


def parse_topic(identity: str) -> Topic | None:
    broker, sep, name = identity.removeprefix(TOPIC_PREFIX).partition("::")
    if not sep or not name or name == DYNAMIC_TARGET or len(name) > MAX_NAME:
        return None
    try:
        return Topic(Broker(broker), name)
    except ValueError:
        return None


class Name(NamedTuple):
    literal: str = ""
    reference: str = ""
    env: str = ""
    empty: bool = False

    @property
    def value(self) -> str:
        return self.literal or DYNAMIC_TARGET

    def bounded(self) -> Name:
        """This name, or an unknown one when it is too long to be a topic's."""
        longest = max(len(self.literal), len(self.reference), len(self.env))
        return self if longest <= MAX_NAME else Name()


class Span(NamedTuple):
    line: int
    col: int
    end_line: int
    end_col: int

    def properties(self) -> PropertyDict:
        return {
            cs.KEY_LINE: self.line,
            cs.KEY_COL: self.col,
            cs.KEY_END_LINE: self.end_line,
            cs.KEY_END_COL: self.end_col,
        }


class Binding(NamedTuple):
    receiver: Topic
    source: Topic
    path: str = ""


class TaskArguments(NamedTuple):
    """The arguments of a call that hold a task's: every one of them, or the
    list and the mapping named by position or keyword."""

    every: bool = False
    positional: frozenset[str] = frozenset()
    named: frozenset[str] = frozenset()


class Site(NamedTuple):
    role: cs.RelationshipType
    broker: Broker
    topic: Name
    span: Span
    handler: str = ""
    task: str = ""
    prefix: tuple[Name, ...] = ()
    channels: tuple[str, ...] = ()
    parameter: int = 0
    payload: tuple[Name, ...] = ()
    # Which client registers, so that one `consumer` is not taken for another.
    receiver: str = ""
    # How the call holds a task's own arguments, for a broker that sends a
    # list of them and not one message.
    arguments: TaskArguments | None = None


def module_name(path: str) -> str:
    return posixpath.splitext(path)[0].removesuffix("/__init__").replace("/", ".")


@dataclass(slots=True)
class File:
    path: str
    imports: dict[str, str] = field(default_factory=dict)
    constants: dict[str, Name] = field(default_factory=dict)
    sequences: dict[str, tuple[Name, ...]] = field(default_factory=dict)
    tasks: dict[str, Name] = field(default_factory=dict)
    # The handler each registering client runs, by `Site.receiver`.
    callbacks: dict[str, str] = field(default_factory=dict)
    sites: list[Site] = field(default_factory=list)
    routes: list[tuple[Name, Name, Name]] = field(default_factory=list)
    bindings: list[Binding] = field(default_factory=list)

    @property
    def module(self) -> str:
        return module_name(self.path)

    def expand(self, name: str) -> str:
        head, dot, rest = name.partition(".")
        return self.imports.get(head, head) + dot + rest
