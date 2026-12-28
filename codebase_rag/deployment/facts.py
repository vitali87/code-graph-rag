"""Deployment facts. No configuration value crosses the parser boundary."""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

from loguru import logger

DYNAMIC = "<dynamic>"
DEFAULT_NAMESPACE = "default"
# About ten seconds of work, or 300,000 pairs of services with no policies.
COMPARISONS = 3_000_000
PAIR = 10
_KEY = re.compile(r"[-a-zA-Z0-9_.]{1,253}")
_IMAGE = re.compile(r"[-a-zA-Z0-9_.:/]+(?:@sha256:[0-9a-fA-F]{64})?")


class Source(StrEnum):
    COMPOSE = "compose"
    K8S = "k8s"
    HELM = "helm"
    DOTENV = "dotenv"
    DOCKERFILE = "dockerfile"
    CI = "ci"


class Kind(StrEnum):
    ENV = "env"
    CONFIG_MAP = "configmap"
    SECRET = "secret"
    HELM_VALUE = "helm_value"
    DOCKERFILE = "dockerfile"
    CI = "ci"


def name(text: str) -> str:
    return text if _KEY.fullmatch(text) else DYNAMIC


def image_name(text: str) -> str:
    return text if _IMAGE.fullmatch(text) else ""


def relative(path: str, value: str) -> str:
    if (
        not value
        or value.startswith(("/", "~"))
        or any(s in value for s in ("$", "{", ":", "\\"))
    ):
        return ""
    return posixpath.normpath(posixpath.join(posixpath.dirname(path), value))


class Environment(NamedTuple):
    name: str
    source: Source
    path: str
    line: int


class Config(NamedTuple):
    environment: str
    key: str
    kind: Kind
    path: str
    line: int
    has_value: bool
    origin: str = ""


class Identity(NamedTuple):
    """`workload` is the Kubernetes kind, as a Deployment and a Job of one
    name are two services. Compose has one kind and leaves it empty."""

    environment: str
    name: str
    workload: str = ""


class Sidecar(NamedTuple):
    """The variables of a pod's second or later container, which the code of
    its image reads and not the service's own."""

    container: str
    image: str
    injections: dict[str, Config]


@dataclass(slots=True)
class Service:
    environment: str
    name: str
    source: Source
    path: str
    line: int
    image: str = ""
    build_context: str = ""
    hostnames: set[str] = field(default_factory=set)
    ports: set[str] = field(default_factory=set)
    injections: dict[str, Config] = field(default_factory=dict)
    workload: str = ""
    sidecars: list[Sidecar] = field(default_factory=list)

    @property
    def identity(self) -> Identity:
        return Identity(self.environment, self.name, self.workload)


class Route(NamedTuple):
    caller: Identity
    target: Identity
    via: str


@dataclass(slots=True)
class Plan:
    environments: dict[str, Environment] = field(default_factory=dict)
    services: dict[Identity, Service] = field(default_factory=dict)
    keys: set[Config] = field(default_factory=set)
    routes: set[Route] = field(default_factory=set)
    budget: int = COMPARISONS

    def environment(self, source: Source, scope: str, path: str, line: int = 1) -> str:
        key = f"{source}:{scope}"
        self.environments.setdefault(key, Environment(key, source, path, line))
        return key

    def service(self, service: Service) -> None:
        self.services[service.identity] = service
        self.keys.update(service.injections.values())
        for sidecar in service.sidecars:
            self.keys.update(sidecar.injections.values())

    def spend(self, work: int) -> bool:
        """Whether `work` more comparisons fit in what one project gets.

        Services are compared with each other and with policies in pairs, so
        manifests that declare thousands would keep an index busy for hours.
        Past the limit a project's paths between services are left out.
        """
        if work <= self.budget:
            self.budget -= work
            return True
        if self.budget:
            logger.warning(
                "The deployment files declare too many services or policies to "
                "compare in pairs. Some network paths between them are left out."
            )
            self.budget = 0
        return False
