"""Replace one project's deployment metadata after planning the entire input."""

from collections import Counter

from .. import constants as cs
from ..services import IngestorProtocol, QueryProtocol
from ..types_defs import PropertyDict, PropertyValue
from .facts import Config, Identity, Plan, Service, Sidecar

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


def _service_names(plan: Plan) -> dict[Identity, str]:
    """Each service by its own name, with its environment where two share it,
    and with its kind where two of one environment do."""
    everywhere = Counter(name for _, name, _ in plan.services)
    inside = Counter((env, name) for env, name, _ in plan.services)
    result: dict[Identity, str] = {}
    for identity in plan.services:
        env, name, workload = identity
        if inside[env, name] > 1:
            result[identity] = f"{env}::{workload}/{name}"
        elif everywhere[name] > 1:
            result[identity] = f"{env}::{name}"
        else:
            result[identity] = name
    return result


class _Publisher:
    """Writes one project's deployment nodes and the links between them."""

    def __init__(self, sink: IngestorProtocol, plan: Plan, project: str) -> None:
        self.sink = sink
        self.plan = plan
        self.project = project
        self.owner: Ref = _N.PROJECT, cs.KEY_NAME, project
        self.environments: dict[str, Ref] = {}
        self.configs: dict[Config, Ref] = {}
        self.services: dict[Identity, Ref] = {}

    def _emit(self, label: cs.NodeLabel, qn: str, props: PropertyDict) -> Ref:
        props[cs.KEY_QUALIFIED_NAME] = qn
        props[cs.KEY_PROJECT] = self.project
        self.sink.ensure_node_batch(label, props)
        return label, cs.KEY_QUALIFIED_NAME, qn

    def add_environments(self) -> None:
        for env in sorted(self.plan.environments.values()):
            ref = self._emit(
                _N.ENVIRONMENT,
                f"environment::{self.project}::{env.name}",
                {
                    cs.KEY_NAME: env.name,
                    "source": env.source,
                    cs.KEY_PATH: env.path,
                    cs.KEY_START_LINE: env.line,
                },
            )
            self.sink.ensure_relationship_batch(self.owner, _R.HAS_ENVIRONMENT, ref)
            self.environments[env.name] = ref

    def add_configs(self) -> None:
        ids = _config_ids(self.plan, self.project)
        for config in sorted(self.plan.keys):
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
            ref = self._emit(_N.CONFIG_KEY, ids[config], props)
            self.sink.ensure_relationship_batch(
                self.environments[config.environment], _R.HAS_CONFIG, ref
            )
            self.configs[config] = ref

    def add_services(self) -> None:
        stems = _service_names(self.plan)
        for identity, service in sorted(self.plan.services.items()):
            props: PropertyDict = {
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
            qn = f"service::{self.project}::{stems[identity]}"
            ref = self.services[identity] = self._emit(_N.SERVICE, qn, props)
            self.sink.ensure_relationship_batch(self.owner, _R.HAS_SERVICE, ref)
            self.sink.ensure_relationship_batch(
                self.environments[service.environment], _R.DEPLOYS, ref
            )
            self._inject(ref, service)

    def _inject(self, ref: Ref, service: Service) -> None:
        for container, image, injections in (
            Sidecar("", "", service.injections),
            *service.sidecars,
        ):
            for variable, config in sorted(injections.items()):
                props: PropertyDict = {cs.KEY_AS_NAME: variable}
                if container:
                    props[cs.KEY_CONTAINER] = container
                if image:
                    props["image"] = image
                self.sink.ensure_relationship_batch(
                    ref, _R.INJECTS, self.configs[config], props
                )

    def add_routes(self) -> None:
        for route in sorted(self.plan.routes):
            self.sink.ensure_relationship_batch(
                self.services[route.caller],
                _R.MAY_REACH,
                self.services[route.target],
                {"via": route.via},
            )


def publish(sink: IngestorProtocol, plan: Plan, project: str) -> None:
    publisher = _Publisher(sink, plan, project)
    publisher.add_environments()
    publisher.add_configs()
    publisher.add_services()
    publisher.add_routes()
    sink.flush_all()
