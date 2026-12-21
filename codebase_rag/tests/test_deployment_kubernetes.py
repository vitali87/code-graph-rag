"""Kubernetes objects can arrive in any order, even across files and namespaces."""

from pathlib import Path

import pytest

from codebase_rag.deployment.sources import discover
from codebase_rag.tests.test_database_schema import _build, _db

_CLUSTER = """apiVersion: v1
kind: Namespace
metadata: {name: public, labels: {tier: edge}}
---
apiVersion: apps/v1
kind: Deployment
metadata: {name: api, namespace: private}
spec:
  template:
    metadata: {labels: {app: api}}
    spec:
      containers:
        - name: api
          image: acme/backend:3
          ports: [{name: http, containerPort: 8080}]
          envFrom:
            - configMapRef: {name: limits}
              prefix: API_
          env:
            - name: DB_PASSWORD
              valueFrom:
                secretKeyRef: {name: db, key: password}
            - name: MISSING
              valueFrom:
                secretKeyRef: {name: other, key: missing}
---
apiVersion: v1
kind: Pod
metadata: {name: ui, namespace: public, labels: {app: web}}
spec:
  containers: [{name: ui, image: ui}]
---
apiVersion: v1
kind: Service
metadata: {name: users, namespace: private}
spec:
  selector: {app: api}
  ports: [{port: 80, targetPort: http}]
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata: {name: ingress, namespace: private}
spec:
  rules:
    - host: users.example.org
      http:
        paths:
          - path: /
            backend:
              service: {name: users, port: {number: 80}}
---
apiVersion: v1
kind: ConfigMap
metadata: {name: limits, namespace: private}
data: {RATE: "25"}
---
apiVersion: v1
kind: Secret
metadata: {name: db, namespace: private}
stringData: {password: do-not-export-123}
---
apiVersion: v1
kind: Secret
metadata: {name: other, namespace: public}
stringData: {missing: wrong-namespace}
"""
_RULES = """apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: backend, namespace: private}
spec:
  podSelector: {matchLabels: {app: api}}
  policyTypes: [Ingress, Egress]
  ingress:
    - from:
        - namespaceSelector: {matchLabels: {tier: edge}}
          podSelector: {matchExpressions: [{key: app, operator: In, values: [web]}]}
      ports: [{port: http}]
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: outbound, namespace: public}
spec:
  podSelector: {}
  policyTypes: [Egress]
  egress:
    - to:
        - namespaceSelector: {matchLabels: {kubernetes.io/metadata.name: private}}
      ports: [{port: 8000, endPort: 8100}]
"""
_FILES = {
    "infra/workloads.yaml": _CLUSTER,
    "infra/kustomization.yaml": "resources: [workloads.yaml, ./policies.manifest]\n",
    "infra/policies.manifest": _RULES,
}


def test_injection_and_routing_use_the_workload_namespace(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "infra", db, "infra", "+deployment", _FILES)
        assert db.fetch_all(
            "MATCH (s:Service {name:'api'}) RETURN s.hostnames AS hosts,s.image AS image,s.ports AS ports"
        ) == [
            {
                "image": "acme/backend:3",
                "ports": ["80", "8080"],
                "hosts": [
                    "users",
                    "users.example.org",
                    "users.private",
                    "users.private.svc",
                    "users.private.svc.cluster.local",
                ],
            }
        ]
        assert db.fetch_all(
            "MATCH (:Service {name:'api'})-[i:INJECTS]->(k:ConfigKey) "
            "RETURN i.as_name AS variable,k.key AS key,k.origin AS origin ORDER BY variable"
        ) == [
            {"variable": "API_RATE", "key": "RATE", "origin": "ConfigMap/limits"},
            {"variable": "DB_PASSWORD", "key": "password", "origin": "Secret/db"},
        ]
        assert db.fetch_all(
            "MATCH (s:Service)-[r:MAY_REACH]->(t:Service) RETURN s.name AS caller,t.name AS target,r.via AS via"
        ) == [{"caller": "ui", "target": "api", "via": "networkpolicy"}]
        exported = str(db.export_graph_to_dict())
        assert "do-not-export-123" not in exported
        assert "wrong-namespace" not in exported


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("tier: edge", "tier: internal"),
        ("values: [web]", "values: [job]"),
        ("port: http", "port: admin"),
        ("endPort: 8100", "endPort: 8079"),
        ("port: 8000", "protocol: UDP, port: 8000"),
        (
            "namespaceSelector: {matchLabels: {tier: edge}}\n          podSelector:",
            "podSelector:",
        ),
    ],
)
def test_policy_requires_both_directions_on_the_same_port(
    tmp_path: Path, old: str, new: str
) -> None:
    rules = _RULES.replace(old, new)
    manifest = tmp_path / "pods.yaml"
    manifest.write_text(_CLUSTER + "---\n" + rules)
    plan = discover(tmp_path, [(manifest, "pods.yaml")])
    assert len(plan.services) == 2
    assert not plan.routes


def test_permissive_rule_in_one_policy_survives_another_default_deny(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "pods.yml"
    manifest.write_text(
        _CLUSTER
        + "---\n"
        + _RULES
        + """---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: deny, namespace: private}
spec: {podSelector: {}, policyTypes: [Ingress], ingress: []}
"""
    )
    result = discover(tmp_path, [(manifest, "pods.yml")])
    assert [(r.caller[1], r.target[1]) for r in result.routes] == [("ui", "api")]
