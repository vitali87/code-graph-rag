"""Join Kubernetes objects within a namespace, including multi-document YAML."""

from collections.abc import Iterator
from typing import NamedTuple

from .facts import (
    DEFAULT_NAMESPACE,
    DYNAMIC,
    Config,
    Kind,
    Plan,
    Service,
    Sidecar,
    Source,
    image_name,
    name,
)
from .manifest import (
    Document,
    Manifest,
    field_line,
    line_of,
    mapping,
    named_rows,
    text,
)
from .policy import Pod, Policy, connect, matches
from .settings import VALUE_PREFIX

_OBJECT_KINDS = {"ConfigMap": Kind.CONFIG_MAP, "Secret": Kind.SECRET}
_WORKLOADS = {
    "Deployment",
    "Pod",
    "DaemonSet",
    "ReplicaSet",
    "StatefulSet",
    "Job",
    "CronJob",
    "ReplicationController",
}
_SUPPORTED = (
    _WORKLOADS
    | set(_OBJECT_KINDS)
    | {"Service", "Namespace", "NetworkPolicy", "Ingress"}
)
_ENV_SOURCES = (
    ("configMapRef", "configMapKeyRef", "ConfigMap"),
    ("secretRef", "secretKeyRef", "Secret"),
)
type Variables = dict[str, Config]
type Objects = dict[tuple[str, str, str], Variables]
type Backends = dict[tuple[str, str], list[Pod]]


class Resource(NamedTuple):
    manifest: Manifest
    namespace: str
    kind: str
    name: str
    environment: str


def _resources(plan: Plan, manifests: list[Manifest], chart: str) -> Iterator[Resource]:
    for manifest in manifests:
        path, doc, line = manifest
        kind = text(doc.get("kind"))
        metadata = mapping(doc.get("metadata"))
        if (
            not doc.get("apiVersion")
            or kind not in _SUPPORTED
            or not metadata.get("name")
        ):
            continue
        resource = name(text(metadata["name"]))
        namespace = name(text(metadata.get("namespace")) or DEFAULT_NAMESPACE)
        if kind == "Namespace":
            yield Resource(manifest, namespace, kind, resource, "")
            continue
        scope = f"{chart}:{namespace}" if chart else namespace
        env = plan.environment(Source.HELM if chart else Source.K8S, scope, path, line)
        yield Resource(manifest, namespace, kind, resource, env)


def _objects(plan: Plan, resources: list[Resource]) -> Objects:
    objects: Objects = {}
    for res in resources:
        if res.kind not in _OBJECT_KINDS:
            continue
        path, doc, line = res.manifest
        keys: dict[str, Config] = {}
        for section in ("data", "binaryData", "stringData"):
            for key, value in mapping(doc.get(section)).items():
                keys[key] = Config(
                    res.environment,
                    name(key),
                    _OBJECT_KINDS[res.kind],
                    path,
                    line_of(key, line),
                    bool(value),
                    f"{res.kind}/{res.name}",
                )
        if DYNAMIC not in (res.name, res.namespace):
            objects[res.namespace, res.kind, res.name] = keys
        plan.keys.update(keys.values())
    return objects


def _imported(res: Resource, container: Document, objects: Objects) -> Variables:
    result: Variables = {}
    for ref in named_rows(container.get("envFrom")):
        prefix = text(ref.get("prefix"))
        for group, _, kind in _ENV_SOURCES:
            target = text(mapping(ref.get(group)).get("name"))
            found = objects.get((res.namespace, kind, target), {})
            result.update((name(prefix + key), config) for key, config in found.items())
    return result


def _referenced(res: Resource, source: Document, objects: Objects) -> Config | None:
    """The declaration a `valueFrom` names, the last one where it names two."""
    found = None
    for _, single, kind in _ENV_SOURCES:
        selector = mapping(source.get(single))
        keys = objects.get((res.namespace, kind, text(selector.get("name"))), {})
        found = keys.get(text(selector.get("key"))) or found
    return found


def _variables(
    res: Resource, container: Document, objects: Objects, values: Variables
) -> Variables:
    result = _imported(res, container, objects)
    for entry in named_rows(container.get("env")):
        variable = name(text(entry.get("name")))
        source = mapping(entry.get("valueFrom"))
        if source and not ("fieldRef" in source or "resourceFieldRef" in source):
            result.pop(variable, None)
            if definition := _referenced(res, source, objects):
                result[variable] = definition
            continue
        literal = text(entry.get("value"))
        if literal.startswith(VALUE_PREFIX) and literal.endswith(">"):
            if chosen := values.get(literal[len(VALUE_PREFIX) : -1]):
                result[variable] = chosen
                continue
        result[variable] = Config(
            res.environment,
            variable,
            Kind.ENV,
            res.manifest.path,
            field_line(entry, "name", res.manifest.line),
            bool(literal or source),
            res.name,
        )
    return result


def _template(res: Resource) -> Document:
    doc = res.manifest.data
    if res.kind == "Pod":
        return doc
    spec = mapping(doc.get("spec"))
    if res.kind == "CronJob":
        spec = mapping(mapping(spec.get("jobTemplate")).get("spec"))
    return mapping(spec.get("template"))


def _listen(pod: Pod, container: Document) -> None:
    for port in named_rows(container.get("ports")):
        number = text(port.get("containerPort"))
        protocol = text(port.get("protocol")) or "TCP"
        pod.listen(number, protocol, text(port.get("name")))
        if number.isdigit():
            pod.service.ports.add(number)


def _pod(res: Resource, objects: Objects, values: Variables) -> Pod:
    template = _template(res)
    spec = mapping(template.get("spec"))
    service = Service(
        res.environment,
        res.name,
        Source.HELM if res.environment.startswith("helm:") else Source.K8S,
        res.manifest.path,
        res.manifest.line,
        workload=res.kind,
    )
    pod = Pod(
        service, res.namespace, mapping(mapping(template.get("metadata")).get("labels"))
    )
    for number, container in enumerate(named_rows(spec.get("containers"))):
        _listen(pod, container)
        image = image_name(text(container.get("image")))
        variables = _variables(res, container, objects, values)
        if not number:
            service.image = image
        if not number or (image and image == service.image):
            service.injections.update(variables)
        elif variables:
            label = name(text(container.get("name")))
            service.sidecars.append(Sidecar(label, image, variables))
    return pod


def _hosts(res: Resource, pod: Pod) -> None:
    service = pod.service
    if DYNAMIC not in (res.name, res.namespace):
        short = f"{res.name}.{res.namespace}"
        service.hostnames.update(
            {res.name, short, f"{short}.svc", f"{short}.svc.cluster.local"}
        )
    for port in named_rows(mapping(res.manifest.data.get("spec")).get("ports")):
        number = text(port.get("port"))
        if number.isdigit():
            service.ports.add(number)
        pod.listen(
            text(port.get("targetPort")) or number, text(port.get("protocol")) or "TCP"
        )


def _ingress(plan: Plan, res: Resource, backends: Backends) -> None:
    for rule in named_rows(mapping(res.manifest.data.get("spec")).get("rules")):
        host = name(text(rule.get("host")))
        if host == DYNAMIC:
            continue
        for path in named_rows(mapping(rule.get("http")).get("paths")):
            backend = mapping(path.get("backend"))
            target = text(mapping(backend.get("service")).get("name")) or text(
                backend.get("serviceName")
            )
            pods = backends.get((res.namespace, target), [])
            if not plan.budget.spend(len(pods)):
                return
            for pod in pods:
                pod.service.hostnames.add(host)


def _selected(res: Resource, selector: Document, pods: list[Pod]) -> list[Pod]:
    if not selector:
        return []
    return [
        pod
        for pod in pods
        if pod.namespace == res.namespace
        and matches({"matchLabels": selector}, pod.labels)
    ]


def _expose(plan: Plan, resources: list[Resource], pods: list[Pod]) -> None:
    """Give each pod the names and ports of the Services and Ingresses that
    lead to it. A Service that selects no pod known here is a service itself."""
    known = {(p.service.environment, p.service.name) for p in pods}
    backends: Backends = {}
    for res in (r for r in resources if r.kind == "Service"):
        selector = mapping(mapping(res.manifest.data.get("spec")).get("selector"))
        if not plan.budget.spend(len(pods) * (1 + len(selector))):
            return
        selected = _selected(res, selector, pods)
        if not selected:
            selected = [_pod(res, {}, {})]
            if (res.environment, res.name) not in known:
                plan.service(selected[0].service)
        for pod in selected:
            _hosts(res, pod)
        backends[res.namespace, res.name] = selected
    for res in resources:
        if res.kind == "Ingress":
            _ingress(plan, res, backends)


def kubernetes(
    plan: Plan,
    manifests: list[Manifest],
    *,
    chart: str = "",
    values: Variables | None = None,
) -> None:
    resources = list(_resources(plan, manifests, chart))
    objects = _objects(plan, resources)
    pods = [_pod(r, objects, values or {}) for r in resources if r.kind in _WORKLOADS]
    _expose(plan, resources, pods)
    for pod in pods:
        plan.service(pod.service)
    policies = [
        Policy(res.namespace, mapping(res.manifest.data.get("spec")))
        for res in resources
        if res.kind == "NetworkPolicy"
    ]
    namespaces = {
        res.name: mapping(mapping(res.manifest.data.get("metadata")).get("labels"))
        for res in resources
        if res.kind == "Namespace"
    }
    connect(plan, pods, policies, namespaces)
