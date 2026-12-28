"""Compose networks, service aliases, env_file and explicit overrides."""

import posixpath
import re
from collections.abc import Callable, Iterator
from itertools import permutations

from ..types_defs import JsonValue
from .facts import (
    DYNAMIC,
    Config,
    Kind,
    Plan,
    Route,
    Service,
    Source,
    image_name,
    name,
    relative,
)
from .manifest import Document, Manifest, field_line, items, line_of, mapping, text

_ASSIGNMENT = re.compile(r"\s*(?:export\s+)?([a-zA-Z_][a-zA-Z0-9_.-]*)\s*=\s*")
_REFERENCE = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")
_COMPOSE = re.compile(r"(?:docker-)?compose(?:[.-][\w.-]+)?\.ya?ml")
_PORT = re.compile(r"[0-9]+(?:-[0-9]+)?")
_DEFAULT = "default"


def dotenv(plan: Plan, path: str, source: str) -> dict[str, Config]:
    env = plan.environment(Source.DOTENV, path, path)
    result: dict[str, Config] = {}
    quote = ""
    for number, line in enumerate(source.splitlines(), 1):
        if not quote:
            match = _ASSIGNMENT.match(line)
            if match is None:
                continue
            key = match.group(1)
            rest = line[match.end() :]
            present = bool(rest and rest not in ("''", '""'))
            result[key] = Config(env, key, Kind.ENV, path, number, present)
            if not rest.startswith(("'", '"')):
                continue
            quote, line = rest[0], rest[1:]
        escape = False
        for character in line:
            if character == quote and not escape:
                quote = ""
                break
            escape = not escape and character == "\\"
    plan.keys.update(result.values())
    return result


def _networks(service: Service, row: Document) -> set[str]:
    if row.get("network_mode"):
        return set()
    raw = row.get("networks")
    networks = set(mapping(raw)) | {text(n) for n in items(raw)}
    for network in mapping(raw).values():
        service.hostnames.update(
            text(a)
            for a in items(mapping(network).get("aliases"))
            if name(text(a)) != DYNAMIC
        )
    return (
        {n for n in networks if name(n) != DYNAMIC} if raw is not None else {_DEFAULT}
    )


def _ports(row: Document) -> set[str]:
    ports: set[str] = set()
    for port in [*items(row.get("ports")), *items(row.get("expose"))]:
        literal = text(mapping(port).get("target")) or text(port)
        target = literal.rsplit(":", 1)[-1].partition("/")[0]
        if _PORT.fullmatch(target):
            ports.add(target)
    return ports


def _entries(raw: JsonValue) -> Iterator[tuple[str, str, int]]:
    for key, value in mapping(raw).items():
        yield name(key), text(value), line_of(key)
    for item in items(raw):
        if isinstance(item, str):
            key, _, value = item.partition("=")
            yield name(key), value, line_of(item)


def _inject(
    service: Service, row: Document, read_env: Callable[[str], dict[str, Config]]
) -> None:
    files = row.get("env_file")
    for item in items(files) if isinstance(files, list) else [files]:
        file = text(item) or text(mapping(item).get("path"))
        path = relative(service.path, file)
        if path:
            service.injections.update(read_env(path))
    for key, value, line in _entries(row.get("environment")):
        if match := _REFERENCE.fullmatch(value):
            variable = match.group(1) or match.group(2)
            reference = read_env(relative(service.path, ".env")).get(variable)
            if reference:
                service.injections[key] = reference
                continue
        service.injections[key] = Config(
            service.environment,
            key,
            Kind.ENV,
            service.path,
            line,
            bool(value),
            service.name,
        )


def compose(
    plan: Plan,
    manifest: Manifest,
    read_env: Callable[[str], dict[str, Config]],
    defaults: dict[str, dict[str, Config]],
) -> None:
    path, data, _ = manifest
    services = mapping(data.get("services"))
    if not services or not _COMPOSE.fullmatch(posixpath.basename(path)):
        return
    project = text(data.get("name"))
    scope = (
        project
        if name(project) != DYNAMIC
        else (
            _DEFAULT
            if path
            in (
                "compose.yaml",
                "compose.yml",
                "docker-compose.yaml",
                "docker-compose.yml",
            )
            else path
        )
    )
    env = plan.environment(Source.COMPOSE, scope, path, field_line(data, "services"))
    networks: dict[str, set[str]] = {}
    for key, raw in services.items():
        row = mapping(raw)
        if not row:
            continue
        service = Service(env, name(key), Source.COMPOSE, path, line_of(key))
        service.hostnames.update(
            n
            for n in (key, text(row.get("container_name")), text(row.get("hostname")))
            if name(n) != DYNAMIC
        )
        service.image = image_name(text(row.get("image")))
        build = row.get("build")
        context = text(build) or text(mapping(build).get("context"))
        if context or isinstance(build, dict):
            service.build_context = relative(path, context or ".")
            if service.build_context:
                file = text(mapping(build).get("dockerfile")) or "Dockerfile"
                key = posixpath.normpath(posixpath.join(service.build_context, file))
                service.injections.update(defaults.get(key, {}))
        service.ports = _ports(row)
        networks[service.name] = _networks(service, row)
        _inject(service, row, read_env)
        plan.service(service)
    for caller, target in permutations(networks, 2):
        if networks[caller] & networks[target]:
            plan.routes.add(Route((env, caller), (env, target), "compose"))
