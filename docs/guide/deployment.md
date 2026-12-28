---
description: "Find missing deployment configuration, trace keys to handlers and compare service calls with declared network paths."
---

# Deployment

The UI and API both read `RATE_LIMIT`. Compose supplies it only to the API.
Check that before deploying, then use the graph to find the affected code.

## Check a deployment

Index the source and manifest directories into the same graph. The example
uses three sibling directories. `infra/compose.yaml` builds `api` from
`../backend` and runs `ui` from the image `site:0.1`. The frontend uses
`fetch("http://api:8000/users")`. Install the `treesitter-full` extra for
JavaScript.

```bash
cgr start --repo-path backend --project-name backend --update-graph --capture +deployment,+io
cgr start --repo-path frontend --project-name site --update-graph --capture +deployment,+io
cgr start --repo-path infra --project-name infra --update-graph --capture +deployment,+io
cgr config unresolved -p infra --strict
```

```text
compose:default  service::infra::ui  RATE_LIMIT  site.client.users
```

Exit status 1 means at least one read lacks a definition in the selected
environment. A program may have a fallback. Use `--environment compose:default`
to gate just that deployment. An unknown environment, missing capture or
incomplete index produces an error instead of a clean report.

## Trace a key

```bash
cgr config impact RATE_LIMIT -p infra
cgr config unused --secret -p infra
cgr config unused --dockerfile -p infra
```

Impact shows the definition, services receiving it and readers, including
readers missing a definition. It follows calls up to indexed handlers.
In the example, changing `RATE_LIMIT` affects `backend.server.limit` behind
`GET /users` and the UI also reads that name. Key matching is case-sensitive.
Unused secrets are candidates for review before rotation. A script outside the
indexed projects can still use a key.

`deployment` records names, source locations and whether the declaration
has a value. It never stores the values from dotenv files, Secret data,
environment assignments or Helm values. It reads eligible files in the
checkout, including referenced `env_file` paths, subject to the usual ignore
rules. Keep real credentials out of version control. Test with example
manifests. Each file is limited to 2 MiB. Malformed, inaccessible and
oversized inputs may leave gaps. A single-file code sync relinks readers
against the previous deployment. Sync the directory to refresh manifests.

| Source | What the index uses |
| --- | --- |
| Compose and dotenv | Services, build context, image, container and network names, aliases, ports, `env_file` and `environment`. Explicit settings take precedence over file and Dockerfile defaults. |
| Kubernetes | Workloads, Services, Ingress hosts, ConfigMap and Secret key names, `env`, `envFrom` and NetworkPolicy. Kustomize resource lists point to files. Patches are skipped. |
| Helm | A chart's `values.yaml` and direct references such as `{{ .Values.config.origin | quote }}`. Use rendered manifests for nested templates and overlay logic. |
| Dockerfile | Build arguments and final-stage `ENV` defaults. Build-only arguments do not supply runtime reads. |
| GitHub Actions | Workflow and job defaults and step-specific names under `.github/workflows`. |

Environments keep separate evidence for Compose, Kubernetes namespaces,
charts, dotenv files and CI jobs. An injected alias records both the original
key and the spelling read by code. Unsupported expressions can produce a
`<dynamic>` key. Topology reports the count. No chart, workflow or application
code runs.

## Compare network paths

```bash
cgr topology -p infra
cgr topology -p infra --json
cgr topology -p infra --dot > services.dot
```

| Status | Example and interpretation |
| --- | --- |
| `both` | The UI calls `api` and they share a network. |
| `declared_only` | The API can reach the UI, but the graph finds no corresponding call. |
| `observed_only` | The code calls a service without a known network path. Inspect isolation rules and missing manifests. |

Observed calls come from static URL resolution. Declared paths are an
estimate. Any two members of a shared
[Compose network](https://docs.docker.com/compose/how-tos/networking/)
can reach each other in this model. For Kubernetes, the index matches workloads
and [Service DNS names](https://kubernetes.io/docs/concepts/services-networking/dns-pod-service/).
It compares the union of allowed egress on the source with allowed ingress on
the destination, including protocol and port overlap under
[NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/).
A path means some compatible traffic is possible. IP blocks, external
firewalls, plugin behavior and the live cluster can change the outcome.

A unique host-to-project mapping takes precedence over name heuristics.
Check the `resolution` property on `RESOLVES_TO` for `exact` or `heuristic`.
The service table identifies unmatched images. Index their source roots
and check the project names. In a monorepo a relative build context narrows
reads to its subtree.

To investigate a shared database, add `+schema` to the code projects.
Two services injecting `DATABASE_URL` from the same declaration can connect
matching tables across projects. See [Database schema](schema.md) and the
[graph relationships](../architecture/graph-schema.md#deployment-and-configuration).
