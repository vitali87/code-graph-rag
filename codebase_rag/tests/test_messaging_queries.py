"""Consumer and publisher searches respect the request's graph scope."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.messaging.queries import TopicError, Topics
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_deployment_reports import _run
from codebase_rag.workspaces import WorkspaceConfig, WorkspaceRepo

_CAPTURE = "+io,+deployment"
_BILLING = {
    "orders.py": """def submit(body, producer, nc):
    producer.send("orders",body)
    producer.send("orders",body)
    producer.send(f"{body}.updates",body)
    nc.publish("orders",body)
"""
}
_MAIL = {
    "mail.py": """def receive(message):
    forward(message)
def forward(message):
    nc.publish("receipts", message)
def listen(consumer):
    consumer.subscribe(["orders"])
def abandoned(consumer):
    consumer.subscribe(["unused"])
"""
}
_WORKER = {
    "audit.py": """def save(message): pass
def start(nc):
    nc.subscribe("receipts",cb=save)
"""
}
_INFRA = {
    "compose.yml": """services:
  billing:
    build: ../billing
  email:
    build: ../mail
  audit:
    build: ../audit
"""
}


def _stack(root: Path, db: MemgraphIngestor) -> None:
    _build(root / "billing", db, "billing", _CAPTURE, _BILLING)
    _build(root / "mail", db, "mail", _CAPTURE, _MAIL)
    _build(root / "audit", db, "audit", _CAPTURE, _WORKER)
    _build(root / "infra", db, "infra", _CAPTURE, _INFRA)


def test_scoped_counts_and_ambiguous_cross_broker_names(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        index = Topics(db.fetch_all)
        with pytest.raises(TopicError, match="Multiple brokers"):
            index.identity("billing", "orders")
        with pytest.raises(TopicError, match="No topic"):
            index.identity("audit", "orders")
    rows = json.loads(_run(tmp_path, "topics", project="billing"))
    assert [
        (row["topic"], row["publishers"], row["consumers"], row["status"])
        for row in rows
    ] == [
        ("kafka::<dynamic>", {"billing": 1}, {}, "dynamic"),
        ("kafka::orders", {"billing": 2}, {"mail": 1}, "matched"),
        ("nats::orders", {"billing": 1}, {}, "no consumers indexed"),
    ]
    assert json.loads(_run(tmp_path, "topics", "--dead", project="billing")) == [
        rows[-1]
    ]
    assert "no publishers indexed" in _run(
        tmp_path, "topics", "--dead", project="mail", json_output=False
    )
    assert "nats::receipts" not in _run(
        tmp_path, "topics", project="billing", json_output=False
    )


def test_impact_follows_local_calls_between_deliveries(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(
            tmp_path / "billing",
            db,
            "billing",
            _CAPTURE,
            {"app.py": 'def emit(message):\n    nc.publish("orders",message)\n'},
        )
        _build(
            tmp_path / "mail",
            db,
            "mail",
            _CAPTURE,
            {
                "mail.py": _MAIL["mail.py"]
                + 'def sub(nc):\n    nc.subscribe("orders",cb=receive)\n'
            },
        )
        _build(tmp_path / "audit", db, "audit", _CAPTURE, _WORKER)
    rows = json.loads(_run(tmp_path, "topics", "--impact", "orders", project="billing"))
    assert [(h["via"], h["depth"], h["publisher"], h["consumer"]) for h in rows] == [
        ("async", 1, "billing.app.emit", "mail.mail.receive"),
        ("async", 2, "mail.mail.forward", "audit.audit.save"),
    ]


@pytest.mark.anyio
async def test_topic_tools_cannot_escape_their_workspace(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        tools = MCPToolsRegistry(
            project_root=str(tmp_path / "billing"), ingestor=db, cypher_gen=MagicMock()
        )
        assert cs.MCP_TOPIC_TOOLS <= cs.MCP_READ_ONLY_TOOLS
        assert cs.MCP_TOPIC_TOOLS <= {s.name for s in tools.get_tool_schemas()}
        assert await tools.topics(project="billing") == Topics(db.fetch_all).rows(
            "billing"
        )
        assert "error" in await tools.topic_publishers("orders", "billing")
        publishers = await tools.topic_publishers("orders", "mail")
        assert [r["line"] for r in publishers] == [2, 3]
        consumers = await tools.topic_consumers("kafka::orders", "billing")
        assert [r["caller"] for r in consumers] == ["mail.mail.listen"]
        tools.workspace = WorkspaceConfig(
            name="only",
            repos=[
                WorkspaceRepo(path=str(tmp_path / "billing"), project_name="billing")
            ],
        )
        assert not await tools.topic_consumers("kafka::orders", "billing")
        assert "mail" not in str(await tools.topics(project="billing"))
        assert "error" in await tools.topic_consumers("orders", "mail")


@pytest.mark.anyio
async def test_topic_queries_distinguish_no_capture_from_no_results(
    tmp_path: Path,
) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "billing", db, "billing", "", _BILLING)
        tools = MCPToolsRegistry(
            project_root=str(tmp_path / "billing"), ingestor=db, cypher_gen=MagicMock()
        )
        assert "error" in await tools.topics(project="billing")
    assert "+io" in _run(tmp_path, "topics", project="billing", code=2)


@pytest.mark.anyio
async def test_dead_code_distinguishes_consumers_with_no_indexed_publisher(
    tmp_path: Path,
) -> None:
    from codebase_rag.dead_code import collect_dead_code, default_dead_code_config

    config = default_dead_code_config(False, False)
    with _db(tmp_path) as db:
        _build(
            tmp_path / "mail",
            db,
            "mail",
            "+io",
            {
                "jobs.py": """from celery import shared_task
@shared_task(name="orders")
def process(order): pass

@shared_task(name="other")
def external(message): pass
"""
            },
        )

        def waiting() -> set[str]:
            rows = collect_dead_code(db, "mail", config)
            return {
                str(r["name"])
                for r in rows
                if r.get("reason") == "no publishers indexed"
            }

        assert waiting() == {"process", "external"}
        _build(
            tmp_path / "out",
            db,
            "out",
            "+io",
            {"emit.py": 'def send(event):\n    app.send_task("orders",args=[event])\n'},
        )
        assert waiting() == {"external"}
        tools = MCPToolsRegistry(
            project_root=str(tmp_path / "mail"), ingestor=db, cypher_gen=MagicMock()
        )
        result = await tools.dead_code(project="mail")
        assert [r["reason"] for r in result["candidates"]] == ["no publishers indexed"]
        assert db.delete_project("out")
        assert waiting() == {"process", "external"}


def test_topology_and_remote_dependencies_keep_async_hops_distinct(
    tmp_path: Path,
) -> None:
    from codebase_rag.graph_query import remote_dependencies

    with _db(tmp_path) as db:
        _stack(tmp_path, db)
        deps = remote_dependencies(db.fetch_all, "billing")
        assert [
            d["handler"]
            for d in deps
            if d["via"] == "async" and d["url"] == "kafka::orders"
        ] == ["mail.mail.listen"] * 2
        assert not any(d["handler"] for d in deps if d["url"] != "kafka::orders")
    data = json.loads(_run(tmp_path, "topology"))
    assert [
        (edge["caller"], edge["target"], edge["topics"])
        for edge in data["edges"]
        if edge["via"] == "async"
    ] == [
        ("service::infra::billing", "service::infra::email", ["kafka::orders"]),
        ("service::infra::email", "service::infra::audit", ["nats::receipts"]),
    ]
    assert "async kafka::orders" in _run(
        tmp_path, "topology", "--dot", json_output=False
    )
