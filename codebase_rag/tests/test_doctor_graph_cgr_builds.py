"""Issue #2536: `cgr doctor` accepts every graph cgr itself builds.

#2431 covered `LINKS_TO`, `IncompleteRun` and `CALLS->Class`. Three more
shapes still failed the structural audit on a graph only cgr had written:

* TypeScript heritage onto a `type` alias. `interface X extends Alias` and
  `class Y implements Alias` are legal and common (zod's `ZodError.ts`), and
  the indexer resolves the heritage to the alias's `Type` node, which
  `RELATIONSHIP_SCHEMAS` did not list as a target.
* The `project` property an ENDPOINT `Resource` carries, which the endpoint
  linker reads back to scope URL matches, but `NODE_SCHEMAS` did not list.
* Finding nodes (`Pattern`, `CodeSmell`, `SecurityIssue`) left behind when a
  sync drops the `findings` capture group. The module re-parse deleted their
  edges but not the nodes, so each one became an orphan.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_audit as ga
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.conftest import get_relationships
from codebase_rag.types_defs import GraphNodeRecord, GraphRelRecord, ResultRow
from evals.cgr_graph import _StatefulIngestor

# The issue's repro, plus the ordinary interface-to-interface shapes the fix
# must leave alone.
ISSUES_TS = """export type IssueBase = { path: string[] };
export interface InvalidType extends IssueBase { expected: string }
export type ParseInput = { data: unknown };
export class LazyPath implements ParseInput { data: unknown = null; }

export interface Named { name: string }
export interface Labelled extends Named { label: string }
export class Tag implements Named { name = "tag"; }
"""

ROUTES_PY = """from flask import Flask

app = Flask(__name__)


@app.get("/items")
def list_items():
    return []
"""

# The route is an ENDPOINT resource (project-scoped); the environment read is
# an ENV resource, shared across projects and so without one.
ROUTES_WITH_ENV_PY = """import os

from flask import Flask

app = Flask(__name__)


@app.get("/items")
def list_items():
    return os.environ.get("ITEMS_DIR")
"""

# `_instance = None` in a class is a Pattern (singleton) and `eval` on a
# parameter a SecurityIssue under the shipped rules; the fixture guards below
# fail loudly if either stops matching, rather than passing on an empty set.
FINDINGS_PY = """class Config:
    _instance = None


def run(data):
    return eval(data)
"""
PLAIN_PY = "def helper():\n    return 1\n"
# The group the issue toggles. `--capture all` reaches it too, but also turns
# on I/O, whose endpoint link queries the stateful double does not emulate;
# the live-graph transition from `all` is the integration test's.
_WITH_FINDINGS = [f"{cs.CAPTURE_ADD_PREFIX}{cs.CaptureGroup.FINDINGS.value}"]

_FINDING_LABELS = frozenset(
    {
        cs.NodeLabel.PATTERN.value,
        cs.NodeLabel.CODE_SMELL.value,
        cs.NodeLabel.SECURITY_ISSUE.value,
    }
)
_FINDING_RELS = frozenset(
    rel.value for rel in cs.CAPTURE_GROUP_RELS[cs.CaptureGroup.FINDINGS]
)


def _records(
    mock_ingestor: MagicMock,
) -> tuple[list[GraphNodeRecord], list[GraphRelRecord]]:
    nodes = [
        GraphNodeRecord(str(c.args[0]), c.args[1])
        for c in mock_ingestor.ensure_node_batch.call_args_list
    ]
    rels = [
        GraphRelRecord(c.args[0], str(c.args[1]), c.args[2])
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
    ]
    return nodes, rels


def _heritage(mock_ingestor: MagicMock, rel_type: str) -> set[tuple[str, str, str]]:
    """(child simple name, parent label, parent simple name) per edge."""
    return {
        (
            str(c.args[0][2]).rsplit(".", 1)[-1],
            str(c.args[2][0]),
            str(c.args[2][2]).rsplit(".", 1)[-1],
        )
        for c in get_relationships(mock_ingestor, rel_type)
    }


def _index(repo: Path, ingestor: MagicMock, tokens: list[str] | None = None) -> None:
    # GraphUpdater directly, not `run_updater`: that helper asserts the same
    # audit, and these tests want to see WHICH part of it fails.
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=resolve_capture(tokens or []),
    ).run()


# --- TypeScript heritage onto a type alias ----------------------------------


def test_typescript_heritage_onto_type_alias_audit(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    triples = ga.documented_relationship_triples()
    assert (
        cs.NodeLabel.INTERFACE.value,
        cs.RelationshipType.INHERITS.value,
        cs.NodeLabel.TYPE.value,
    ) in triples
    assert (
        cs.NodeLabel.CLASS.value,
        cs.RelationshipType.IMPLEMENTS.value,
        cs.NodeLabel.TYPE.value,
    ) in triples

    (temp_repo / "src").mkdir()
    (temp_repo / "src" / "issues.ts").write_text(ISSUES_TS)
    _index(temp_repo, mock_ingestor)
    assert ga.collect_violations(*_records(mock_ingestor)) == []

    inherits = _heritage(mock_ingestor, cs.RelationshipType.INHERITS)
    implements = _heritage(mock_ingestor, cs.RelationshipType.IMPLEMENTS)
    assert ("InvalidType", cs.NodeLabel.TYPE, "IssueBase") in inherits
    assert ("LazyPath", cs.NodeLabel.TYPE, "ParseInput") in implements
    assert ("Labelled", cs.NodeLabel.INTERFACE, "Named") in inherits
    assert ("Tag", cs.NodeLabel.INTERFACE, "Named") in implements

    def rel(src: cs.NodeLabel, rel_type: cs.RelationshipType) -> GraphRelRecord:
        return GraphRelRecord(
            (src, cs.KEY_QUALIFIED_NAME, "proj.a.Child"),
            rel_type,
            (cs.NodeLabel.TYPE, cs.KEY_QUALIFIED_NAME, "proj.a.Alias"),
        )

    assert [
        v.check
        for v in ga.find_relationship_violations(
            [
                rel(cs.NodeLabel.CLASS, cs.RelationshipType.INHERITS),
                rel(cs.NodeLabel.INTERFACE, cs.RelationshipType.IMPLEMENTS),
            ]
        )
    ] == [
        cs.AuditCheck.UNDOCUMENTED_RELATIONSHIP,
        cs.AuditCheck.UNDOCUMENTED_RELATIONSHIP,
    ]


def _live(rows: dict[str, list[ResultRow]]) -> Callable[[str], list[ResultRow]]:
    def fetch_all(query: str) -> list[ResultRow]:
        return rows.get(query, [])

    return fetch_all


def _exported_resources(repo: Path, out: Path) -> dict[str, pb.Resource]:
    out.mkdir()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=ProtobufFileIngestor(str(out), split_index=False),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=resolve_capture([cs.CAPTURE_TOKEN_ALL]),
    ).run()
    index = pb.GraphCodeIndex()
    index.ParseFromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    return {
        node.resource.qualified_name: node.resource
        for node in index.nodes
        if node.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF) == cs.ONEOF_RESOURCE
    }


def test_endpoint_resource_project_property_audit_and_export(
    temp_repo: Path, mock_ingestor: MagicMock, tmp_path: Path
) -> None:
    assert (
        ga.documented_node_properties()[cs.NodeLabel.RESOURCE.value].get(cs.KEY_PROJECT)
        is False
    )

    (temp_repo / "routes.py").write_text(ROUTES_PY)
    _index(temp_repo, mock_ingestor, [cs.CAPTURE_TOKEN_ALL])
    nodes, _rels = _records(mock_ingestor)
    endpoints = [
        n
        for n in nodes
        if n.label == cs.NodeLabel.RESOURCE and n.properties.get("kind") == "ENDPOINT"
    ]
    assert endpoints
    assert all(n.properties.get(cs.KEY_PROJECT) for n in endpoints)
    assert ga.find_property_violations(endpoints) == []

    fetch = _live(
        {
            cq.CYPHER_AUDIT_LABELS: [{"label": cs.NodeLabel.RESOURCE.value}],
            cq.CYPHER_AUDIT_LABEL_PROPS: [
                {"label": cs.NodeLabel.RESOURCE.value, "key": key}
                for key in (
                    cs.KEY_QUALIFIED_NAME,
                    cs.KEY_NAME,
                    "kind",
                    cs.KEY_PROJECT,
                )
            ],
        }
    )
    assert ga.collect_live_violations(fetch) == []

    shared = GraphNodeRecord(
        cs.NodeLabel.RESOURCE.value,
        {
            cs.KEY_QUALIFIED_NAME: "resource:ENV:HOME",
            cs.KEY_NAME: "HOME",
            "kind": "ENV",
        },
    )
    assert ga.find_property_violations([shared]) == []
    bad = GraphNodeRecord(
        cs.NodeLabel.RESOURCE.value,
        {**shared.properties, "owner": "someone"},
    )
    assert [v.check for v in ga.find_property_violations([bad])] == [
        cs.AuditCheck.UNDOCUMENTED_PROPERTY
    ]

    # Protobuf export keeps `project` on ENDPOINT resources and omits it on shared ENV resources.
    export_repo = tmp_path / "exp_repo"
    export_repo.mkdir()
    (export_repo / "routes.py").write_text(ROUTES_WITH_ENV_PY)
    resources = _exported_resources(export_repo, tmp_path / "export")
    exp_endpoints = [r for r in resources.values() if r.kind == "ENDPOINT"]
    exp_shared = [r for r in resources.values() if r.kind == "ENV"]
    assert exp_endpoints
    assert [r.project for r in exp_endpoints] == [export_repo.name]
    assert exp_shared
    assert all(
        cs.KEY_PROJECT not in {field.name for field, _ in r.ListFields()}
        for r in exp_shared
    )


def _write(repo: Path, files: dict[str, str]) -> None:
    for name, source in files.items():
        (repo / name).write_text(source)


def _sync(store: _StatefulIngestor, repo: Path, tokens: list[str]) -> None:
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=resolve_capture(tokens),
    ).run()


def _findings(store: _StatefulIngestor) -> set[str]:
    return {
        str(props[cs.KEY_QUALIFIED_NAME])
        for (label, _uid), props in store.nodes.items()
        if label in _FINDING_LABELS
    }


def _attached_findings(store: _StatefulIngestor) -> set[str]:
    return {
        str(target)
        for _sl, _src, rel, target_label, target in store.edges
        if target_label in _FINDING_LABELS and rel in _FINDING_RELS
    }


def test_findings_lifecycle_across_capture_edits_and_deletes(tmp_path: Path) -> None:
    # Dropping findings deletes nodes; re-enabling restores attached; editing sibling preserves unchanged module.
    r1 = tmp_path / "r1"
    r1.mkdir()
    _write(r1, {"app.py": FINDINGS_PY, "other.py": PLAIN_PY})
    s1 = _StatefulIngestor()
    _sync(s1, r1, _WITH_FINDINGS)
    labels = {label for (label, _uid) in s1.nodes if label in _FINDING_LABELS}
    assert {cs.NodeLabel.PATTERN.value, cs.NodeLabel.SECURITY_ISSUE.value} <= labels
    first = _findings(s1)
    assert any(qn.endswith(".eval_use") for qn in first)

    _write(r1, {"other.py": PLAIN_PY + "\n\ndef more():\n    return 2\n"})
    _sync(s1, r1, _WITH_FINDINGS)
    assert _findings(s1) == first
    assert _attached_findings(s1) == first

    _sync(s1, r1, [])
    assert _findings(s1) == set()
    _sync(s1, r1, _WITH_FINDINGS)
    assert _findings(s1) == first
    assert _attached_findings(s1) == first

    # Removing the offending call deletes only that finding.
    _write(r1, {"app.py": FINDINGS_PY.replace("eval(data)", "data")})
    _sync(s1, r1, _WITH_FINDINGS)
    after = _findings(s1)
    assert not any(qn.endswith(".eval_use") for qn in after)
    assert after == _attached_findings(s1)

    # Identical findings in two modules stay distinct nodes and outlive deleting one module.
    r2 = tmp_path / "r2"
    r2.mkdir()
    _write(r2, {"app.py": FINDINGS_PY, "twin.py": FINDINGS_PY})
    s2 = _StatefulIngestor()
    _sync(s2, r2, _WITH_FINDINGS)
    holders: dict[str, set[str]] = {}
    for _sl, source, rel, target_label, target in s2.edges:
        if target_label in _FINDING_LABELS and rel in _FINDING_RELS:
            holders.setdefault(str(target), set()).add(str(source))
    twin = f"{r2.name}.twin"
    twin_findings = {qn for qn, modules in holders.items() if modules == {twin}}
    assert twin_findings
    assert all(len(modules) == 1 for modules in holders.values())

    (r2 / "app.py").unlink()
    _sync(s2, r2, _WITH_FINDINGS)
    assert _findings(s2) == twin_findings
    assert _attached_findings(s2) == twin_findings
