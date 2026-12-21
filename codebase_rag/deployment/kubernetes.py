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
type Objects = dict[tuple[str, str, str], dict[str, Config]]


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


def _variables(
    res: Resource, container: Document, objects: Objects, values: dict[str, Config]
) -> dict[str, Config]:
    result: dict[str, Config] = {}
    for ref in named_rows(container.get("envFrom")):
        prefix = text(ref.get("prefix"))
        for group, _, kind in _ENV_SOURCES:
            target = text(mapping(ref.get(group)).get("name"))
            for field, definition in objects.get(
                (res.namespace, kind, target), {}
            ).items():
                result[name(prefix + field)] = definition
    for entry in named_rows(container.get("env")):
        variable = name(text(entry.get("name")))
        source = mapping(entry.get("valueFrom"))
        if source and not ("fieldRef" in source or "resourceFieldRef" in source):
            result.pop(variable, None)
            for _, single, kind in _ENV_SOURCES:
                selector = mapping(source.get(single))
                target = text(selector.get("name"))
                key = text(selector.get("key"))
                if definition := objects.get((res.namespace, kind, target), {}).get(
                    key
                ):
                    result[variable] = definition
            continue
        literal = text(entry.get("value"))
        if values and literal.startswith(VALUE_PREFIX) and literal.endswith(">"):
            key = literal[len(VALUE_PREFIX) : -1]
            if key in values:
                result[variable] = values[key]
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


def _pod(res: Resource, objects: Objects, values: dict[str, Config]) -> Pod:
    template = _template(res)
    spec = mapping(template.get("spec"))
    service = Service(
        res.environment,
        res.name,
        Source.HELM if res.environment.startswith("helm:") else Source.K8S,
        res.manifest.path,
        res.manifest.line,
    )
    pod = Pod(
        service, res.namespace, mapping(mapping(template.get("metadata")).get("labels"))
    )
    for container in named_rows(spec.get("containers")):
        if not service.image:
            service.image = image_name(text(container.get("image")))
        for port in named_rows(container.get("ports")):
            number = text(port.get("containerPort"))
            protocol = text(port.get("protocol")) or "TCP"
            pod.listen(number, protocol, text(port.get("name")))
            if number.isdigit():
                service.ports.add(number)
        service.injections.update(_variables(res, container, objects, values))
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


def _ingress(res: Resource, backends: dict[tuple[str, str], list[Pod]]) -> None:
    for rule in named_rows(mapping(res.manifest.data.get("spec")).get("rules")):
        host = name(text(rule.get("host")))
        if host == DYNAMIC:
            continue
        for path in named_rows(mapping(rule.get("http")).get("paths")):
            backend = mapping(path.get("backend"))
            target = text(mapping(backend.get("service")).get("name")) or text(
                backend.get("serviceName")
            )
            for pod in backends.get((res.namespace, target), []):
                pod.service.hostnames.add(host)


def kubernetes(
    plan: Plan,
    manifests: list[Manifest],
    *,
    chart: str = "",
    values: dict[str, Config] | None = None,
) -> None:
    resources = list(_resources(plan, manifests, chart))
    objects = _objects(plan, resources)
    pods = [_pod(r, objects, values or {}) for r in resources if r.kind in _WORKLOADS]
    policies: list[Policy] = []
    namespaces: dict[str, Document] = {}
    backends: dict[tuple[str, str], list[Pod]] = {}
    for res in resources:
        doc = res.manifest.data
        spec = mapping(doc.get("spec"))
        if res.kind == "Namespace":
            namespaces[res.name] = mapping(mapping(doc.get("metadata")).get("labels"))
        elif res.kind == "NetworkPolicy":
            policies.append(Policy(res.namespace, spec))
        elif res.kind == "Service":
            selector = mapping(spec.get("selector"))
            selected = [
                p
                for p in pods
                if p.namespace == res.namespace
                and selector
                and matches({"matchLabels": selector}, p.labels)
            ]
            if not selected:
                selected = [_pod(res, objects, {})]
                for pod in selected:
                    if pod.service.identity not in {p.service.identity for p in pods}:
                        plan.service(pod.service)
            for pod in selected:
                _hosts(res, pod)
            backends[res.namespace, res.name] = selected
    for res in resources:
        if res.kind == "Ingress":
            _ingress(res, backends)
    for pod in pods:
        plan.service(pod.service)
    connect(plan, pods, policies, namespaces)
