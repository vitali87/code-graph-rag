"""Compose networks, service aliases, env_file and explicit overrides."""

import posixpath
import re
from collections.abc import Callable, Iterator
from itertools import permutations

from ..types_defs import JsonValue
from .facts import (
    DYNAMIC,
    PAIR,
    Config,
    Identity,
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
from .settings import Stages

_ASSIGNMENT = re.compile(r"\s*(?:export\s+)?([a-zA-Z_][a-zA-Z0-9_.-]*)\s*=\s*")
_REFERENCE = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")
_COMPOSE = re.compile(r"(?:docker-)?compose(?:[.-][\w.-]+)?\.ya?ml")
_PORT = re.compile(r"\d+(?:-\d+)?", re.ASCII)
_DEFAULT = "default"
_DEFAULT_FILES = frozenset(
    {"compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"}
)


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
            line = line[match.end() :]
            present = line not in ("", "''", '""')
            result[key] = Config(env, key, Kind.ENV, path, number, present)
            if not line.startswith(("'", '"')):
                continue
            quote, line = line[0], line[1:]
        if _closes(line, quote):
            quote = ""
    plan.keys.update(result.values())
    return result


def _closes(line: str, quote: str) -> bool:
    escape = False
    for character in line:
        if character == quote and not escape:
            return True
        escape = not escape and character == "\\"
    return False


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


def _entries(raw: JsonValue) -> Iterator[tuple[str, str | None, int]]:
    """Each variable with its value, None for one that is passed through."""
    for key, value in mapping(raw).items():
        yield name(key), None if value is None else text(value), line_of(key)
    for item in items(raw):
        if isinstance(item, str):
            key, assigned, value = item.partition("=")
            yield name(key), value if assigned else None, line_of(item)


def _env_files(service: Service, row: Document) -> Iterator[str]:
    files = row.get("env_file")
    for item in items(files) if isinstance(files, list) else [files]:
        if path := relative(
            service.path, text(item) or text(mapping(item).get("path"))
        ):
            yield path


def _inject(
    service: Service, row: Document, read_env: Callable[[str], dict[str, Config]]
) -> None:
    for path in _env_files(service, row):
        service.injections.update(read_env(path))
    for key, value, line in _entries(row.get("environment")):
        variable = key if value is None else ""
        if match := _REFERENCE.fullmatch(value or ""):
            variable = match.group(1) or match.group(2)
        own = read_env(relative(service.path, ".env")) if variable else {}
        if found := own.get(variable):
            service.injections[key] = found
        elif value is None:
            # Compose passes on what its own environment holds, and takes the
            # variable away from the container where that has none.
            service.injections.pop(key, None)
        else:
            service.injections[key] = Config(
                service.environment,
                key,
                Kind.ENV,
                service.path,
                line,
                bool(value),
                service.name,
            )


def _scope(path: str, project: str) -> str:
    if name(project) != DYNAMIC:
        return project
    return _DEFAULT if path in _DEFAULT_FILES else path


def _build(service: Service, row: Document, defaults: dict[str, Stages]) -> None:
    build = row.get("build")
    context = text(build) or text(mapping(build).get("context"))
    if not context and not isinstance(build, dict):
        return
    service.build_context = relative(service.path, context or ".")
    if service.build_context:
        file = text(mapping(build).get("dockerfile")) or "Dockerfile"
        key = posixpath.normpath(posixpath.join(service.build_context, file))
        stage = text(mapping(build).get("target")).lower()
        service.injections.update(defaults.get(key, {}).get(stage, {}))


def compose(
    plan: Plan,
    manifest: Manifest,
    read_env: Callable[[str], dict[str, Config]],
    defaults: dict[str, Stages],
) -> None:
    path, data, _ = manifest
    services = mapping(data.get("services"))
    if not services or not _COMPOSE.fullmatch(posixpath.basename(path)):
        return
    scope = _scope(path, text(data.get("name")))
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
        _build(service, row, defaults)
        service.ports = _ports(row)
        networks[service.name] = _networks(service, row)
        _inject(service, row, read_env)
        plan.service(service)
    if not plan.budget.spend(PAIR * len(networks) * (len(networks) - 1)):
        return
    for caller, target in permutations(networks, 2):
        if networks[caller] & networks[target]:
            plan.routes.add(
                Route(Identity(env, caller), Identity(env, target), "compose")
            )
