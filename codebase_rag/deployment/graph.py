"""Replace one project's deployment metadata after planning the entire input."""

from collections import Counter

from .. import constants as cs
from ..services import IngestorProtocol, QueryProtocol
from ..types_defs import PropertyDict, PropertyValue
from .facts import Config, Identity, Plan

_N = cs.NodeLabel
_R = cs.RelationshipType
type Ref = tuple[str, str, PropertyValue]
_CLEAR = tuple(
    f"MATCH (d:{label} {{project: $project}}) DETACH DELETE d"
    for label in (_N.SERVICE, _N.ENVIRONMENT, _N.CONFIG_KEY)
)


def clear(graph: QueryProtocol, project: str) -> None:
    for query in _CLEAR:
        graph.execute_write(query, {cs.KEY_PROJECT: project})


def _config_ids(plan: Plan, project: str) -> dict[Config, str]:
    # Multiple services may set a different value under the same spelling.
    # Disambiguate the declarations by origin, never by their values.
    counts = Counter((c.environment, c.key) for c in plan.keys)
    result: dict[Config, str] = {}
    for c in plan.keys:
        scope = c.environment
        if counts[c.environment, c.key] > 1:
            scope += f"::{c.origin or c.path}:{c.line}"
        result[c] = f"config::{project}::{scope}::{c.key}"
    return result


def publish(sink: IngestorProtocol, plan: Plan, project: str) -> None:
    owner: Ref = _N.PROJECT, cs.KEY_NAME, project
    environments: dict[str, Ref] = {}
    configs: dict[Config, Ref] = {}
    services: dict[Identity, Ref] = {}

    def emit(label: cs.NodeLabel, qn: str, props: PropertyDict) -> Ref:
        props[cs.KEY_QUALIFIED_NAME] = qn
        props[cs.KEY_PROJECT] = project
        sink.ensure_node_batch(label, props)
        return label, cs.KEY_QUALIFIED_NAME, qn

    for env in sorted(plan.environments.values()):
        ref = emit(
            _N.ENVIRONMENT,
            f"environment::{project}::{env.name}",
            {
                cs.KEY_NAME: env.name,
                "source": env.source,
                cs.KEY_PATH: env.path,
                cs.KEY_START_LINE: env.line,
            },
        )
        sink.ensure_relationship_batch(owner, _R.HAS_ENVIRONMENT, ref)
        environments[env.name] = ref

    ids = _config_ids(plan, project)
    for config in sorted(plan.keys):
        props: PropertyDict = {
            "key": config.key,
            cs.KEY_KIND: config.kind,
            "environment": config.environment,
            cs.KEY_PATH: config.path,
            cs.KEY_START_LINE: config.line,
            "has_value": config.has_value,
        }
        if config.origin:
            props["origin"] = config.origin
        ref = emit(_N.CONFIG_KEY, ids[config], props)
        sink.ensure_relationship_batch(
            environments[config.environment], _R.HAS_CONFIG, ref
        )
        configs[config] = ref

    counts = Counter(service.name for service in plan.services.values())
    for identity, service in sorted(plan.services.items()):
        stem = (
            service.name
            if counts[service.name] == 1
            else f"{service.environment}::{service.name}"
        )
        props = {
            cs.KEY_NAME: service.name,
            "source": service.source,
            "environment": service.environment,
            cs.KEY_PATH: service.path,
            cs.KEY_START_LINE: service.line,
            "hostnames": sorted(service.hostnames),
            "ports": sorted(service.ports),
        }
        if service.build_context:
            props["build_context"] = service.build_context
        if service.image:
            props["image"] = service.image
        ref = emit(_N.SERVICE, f"service::{project}::{stem}", props)
        services[identity] = ref
        sink.ensure_relationship_batch(owner, _R.HAS_SERVICE, ref)
        sink.ensure_relationship_batch(
            environments[service.environment], _R.DEPLOYS, ref
        )
        for variable, config in sorted(service.injections.items()):
            sink.ensure_relationship_batch(
                ref, _R.INJECTS, configs[config], {cs.KEY_AS_NAME: variable}
            )
    for route in sorted(plan.routes):
        sink.ensure_relationship_batch(
            services[route.caller],
            _R.MAY_REACH,
            services[route.target],
            {"via": route.via},
        )
    sink.flush_all()
