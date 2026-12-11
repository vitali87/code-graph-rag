# Structural integrity audit over recorded graph batches. Codifies the
# checks from the gdotv knowledge-graph analysis (issue #646): orphan
# nodes, required-property completeness, and conformance of labels,
# properties, and relationship endpoint triples against the documented
# schema in types_defs.NODE_SCHEMAS / RELATIONSHIP_SCHEMAS.
from __future__ import annotations

import collections

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_audit as ga
from codebase_rag.types_defs import GraphNodeRecord, GraphRelRecord, PropertyDict

QN = cs.UniqueKeyType.QUALIFIED_NAME.value


def _project(name: str = "proj") -> GraphNodeRecord:
    return GraphNodeRecord(cs.NodeLabel.PROJECT.value, {"name": name})


def _module(qn: str) -> GraphNodeRecord:
    props: PropertyDict = {
        "qualified_name": qn,
        "name": qn.rsplit(".", 1)[-1],
        "path": "src/mod.py",
        "absolute_path": "/repo/src/mod.py",
    }
    return GraphNodeRecord(cs.NodeLabel.MODULE.value, props)


def _function(qn: str) -> GraphNodeRecord:
    props: PropertyDict = {
        "qualified_name": qn,
        "name": qn.rsplit(".", 1)[-1],
        "modifiers": [],
        "decorators": [],
        "path": "src/mod.py",
        "absolute_path": "/repo/src/mod.py",
    }
    return GraphNodeRecord(cs.NodeLabel.FUNCTION.value, props)


def _rel(
    from_label: str, from_qn: str, rel_type: str, to_label: str, to_qn: str
) -> GraphRelRecord:
    return GraphRelRecord((from_label, QN, from_qn), rel_type, (to_label, QN, to_qn))


def _contains_module(project_name: str, module_qn: str) -> GraphRelRecord:
    return GraphRelRecord(
        (cs.NodeLabel.PROJECT.value, cs.UniqueKeyType.NAME.value, project_name),
        cs.RelationshipType.CONTAINS_MODULE.value,
        (cs.NodeLabel.MODULE.value, QN, module_qn),
    )


def _clean_graph() -> tuple[list[GraphNodeRecord], list[GraphRelRecord]]:
    nodes = [_project(), _module("proj.mod"), _function("proj.mod.fn")]
    rels = [
        _contains_module("proj", "proj.mod"),
        _rel(
            cs.NodeLabel.MODULE.value,
            "proj.mod",
            cs.RelationshipType.DEFINES.value,
            cs.NodeLabel.FUNCTION.value,
            "proj.mod.fn",
        ),
    ]
    return nodes, rels


class TestLabelConformance:
    def test_undocumented_label_is_flagged(self) -> None:
        nodes, rels = _clean_graph()
        nodes.append(GraphNodeRecord("Widget", {"qualified_name": "proj.mod.w"}))
        checks = {v.check for v in ga.collect_violations(nodes, rels)}
        assert cs.AuditCheck.UNDOCUMENTED_LABEL in checks


class TestPropertyConformance:
    def test_undocumented_property_is_flagged(self) -> None:
        nodes, rels = _clean_graph()
        nodes[0].properties["is_external"] = True
        violations = ga.collect_violations(nodes, rels)
        assert [v.check for v in violations] == [cs.AuditCheck.UNDOCUMENTED_PROPERTY]
        assert "is_external" in violations[0].detail

    def test_missing_required_property_is_flagged(self) -> None:
        nodes, rels = _clean_graph()
        del nodes[1].properties["name"]
        violations = ga.collect_violations(nodes, rels)
        assert [v.check for v in violations] == [
            cs.AuditCheck.MISSING_REQUIRED_PROPERTY
        ]


class TestDanglingRelationships:
    def test_edge_to_missing_node_is_flagged_and_not_connectivity(self) -> None:
        # Live Memgraph silently drops an edge whose endpoint has no node,
        # so the mock audit must flag the dangling edge AND still report
        # the emitted node as an orphan.
        nodes, rels = _clean_graph()
        nodes.append(_function("proj.mod.lam"))
        rels.append(
            _rel(
                cs.NodeLabel.FUNCTION.value,
                "proj.mod.GHOST",
                cs.RelationshipType.DEFINES.value,
                cs.NodeLabel.FUNCTION.value,
                "proj.mod.lam",
            )
        )
        violations = ga.collect_violations(nodes, rels)
        checks = collections.Counter(v.check for v in violations)
        assert checks[cs.AuditCheck.DANGLING_RELATIONSHIP] == 1
        assert checks[cs.AuditCheck.ORPHAN_NODE] == 1
        dangling = next(
            v for v in violations if v.check == cs.AuditCheck.DANGLING_RELATIONSHIP
        )
        assert "proj.mod.GHOST" in dangling.detail


class TestRelationshipConformance:
    def test_undocumented_endpoint_triple_is_flagged(self) -> None:
        nodes, rels = _clean_graph()
        rels.append(
            _rel(
                cs.NodeLabel.MODULE.value,
                "proj.mod",
                cs.RelationshipType.CALLS.value,
                cs.NodeLabel.CLASS.value,
                "proj.mod.Klass",
            )
        )
        violations = ga.collect_violations(nodes, rels)
        checks = [v.check for v in violations]
        assert cs.AuditCheck.UNDOCUMENTED_RELATIONSHIP in checks
        flagged = next(
            v for v in violations if v.check == cs.AuditCheck.UNDOCUMENTED_RELATIONSHIP
        )
        assert cs.RelationshipType.CALLS.value in flagged.detail


JS_EXPORT_PATTERNS = """
const fs = require("fs");

function helper() {
    return fs.constants;
}

const obj = {
    getValue() {
        return 1;
    },
    computed: () => 2,
};

function Person(name) {
    this.name = name;
}

Person.prototype.getAge = function() {
    return 30;
};

module.exports.helper = helper;
exports.inline = function inlineExport() {
    return obj.getValue();
};

export function es6Helper() {
    return helper();
}
"""


class TestIndexedJsGraphIntegrity:
    def test_js_side_channel_functions_are_complete(
        self, temp_repo, mock_ingestor
    ) -> None:
        from codebase_rag.tests.conftest import run_updater

        (temp_repo / "app.js").write_text(JS_EXPORT_PATTERNS)
        run_updater(temp_repo, mock_ingestor)

        nodes = [
            GraphNodeRecord(str(c.args[0]), c.args[1])
            for c in mock_ingestor.ensure_node_batch.call_args_list
        ]
        rels = [
            GraphRelRecord(c.args[0], str(c.args[1]), c.args[2])
            for c in mock_ingestor.ensure_relationship_batch.call_args_list
        ]
        assert ga.collect_violations(nodes, rels) == []


class TestLiveGraphAudit:
    def _fetch_factory(self, rows_by_query_marker: dict[str, list[dict]]):
        def fetch_all(query: str) -> list[dict]:
            for marker, rows in rows_by_query_marker.items():
                if marker in query:
                    return rows
            return []

        return fetch_all

    def test_clean_live_graph_passes(self) -> None:
        fetch = self._fetch_factory(
            {
                cq.CYPHER_AUDIT_ORPHANS: [],
                "UNWIND labels(n)": [],
                "type(r)": [],
            }
        )
        assert ga.collect_live_violations(fetch) == []

    def test_live_undocumented_label_and_triple_flagged(self) -> None:
        fetch = self._fetch_factory(
            {
                "UNWIND labels(n) AS label RETURN DISTINCT label": [
                    {"label": "Widget"}
                ],
                "type(r)": [
                    {"src": "Module", "rel": "CALLS", "dst": "Class"},
                ],
            }
        )
        checks = {v.check for v in ga.collect_live_violations(fetch)}
        assert cs.AuditCheck.UNDOCUMENTED_LABEL in checks
        assert cs.AuditCheck.UNDOCUMENTED_RELATIONSHIP in checks


JS_EXPORT_NAME_COLLISION = """
class Service {
    helper() {
        return 1;
    }
}

module.exports.helper = function() {
    return new Service().helper();
};
"""


class TestExportNameCollision:
    def test_export_sharing_a_method_name_is_still_ingested(
        self, temp_repo, mock_ingestor
    ) -> None:
        # The nested-export guard must not skip a legitimate top-level
        # export just because a class method elsewhere in the module
        # shares its simple name.
        from codebase_rag.tests.conftest import run_updater

        (temp_repo / "svc.js").write_text(JS_EXPORT_NAME_COLLISION)
        run_updater(temp_repo, mock_ingestor)

        function_qns = {
            c.args[1]["qualified_name"]
            for c in mock_ingestor.ensure_node_batch.call_args_list
            if str(c.args[0]) == cs.NodeLabel.FUNCTION.value
        }
        module_level = [
            qn
            for qn in function_qns
            if qn.endswith(".helper") and ".Service." not in qn
        ]
        assert module_level, function_qns
