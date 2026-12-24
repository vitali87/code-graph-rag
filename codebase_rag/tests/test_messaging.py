"""A message is addressed to a broker and name, with one edge per site."""

import json
from pathlib import Path

from codebase_rag.graph_audit import collect_live_violations
from codebase_rag.graph_loader import GraphLoader
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.test_database_schema import _build, _db
from codec import schema_pb2 as pb

_CELERY = {
    "jobs.py": """from celery import Celery, shared_task
from prefect import task
app = Celery("jobs")

@app.task(name="orders")
def reserve(order):
    return order

@shared_task
def receipt(order):
    return order

@task(name="orders")
def cleanup(): pass
""",
    "orders.py": """from jobs import reserve, receipt
from celery import Celery
app = Celery("orders")
TOPIC = "orders"

def submit(order):
    app.send_task(TOPIC, args=[order])
    reserve.delay(order)
    reserve.apply_async(args=[order])
    receipt.delay(order)

def unrelated(task):
    task.delay(1)
""",
}
_SITES = """
MATCH (f)-[s:PUBLISHES_TO|CONSUMES_FROM]->(r:Resource {kind:'TOPIC'})
RETURN f.qualified_name AS caller,type(s) AS role,r.qualified_name AS topic,
       s.line AS line,s.col AS col ORDER BY caller,line,col,topic
"""


def test_named_and_default_celery_tasks_meet_their_publishers(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "+io", _CELERY)
        rows = db.fetch_all(_SITES)
        assert [(r["caller"], r["role"], r["topic"], r["line"]) for r in rows] == [
            (
                "app.jobs.receipt",
                "CONSUMES_FROM",
                "resource::TOPIC::celery::jobs.receipt",
                9,
            ),
            ("app.jobs.reserve", "CONSUMES_FROM", "resource::TOPIC::celery::orders", 5),
            ("app.orders.submit", "PUBLISHES_TO", "resource::TOPIC::celery::orders", 7),
            ("app.orders.submit", "PUBLISHES_TO", "resource::TOPIC::celery::orders", 8),
            ("app.orders.submit", "PUBLISHES_TO", "resource::TOPIC::celery::orders", 9),
            (
                "app.orders.submit",
                "PUBLISHES_TO",
                "resource::TOPIC::celery::jobs.receipt",
                10,
            ),
        ]
        assert db.fetch_all(
            "MATCH (f)-[:EXPOSES]->(:Resource {kind:'DISPATCH'}) RETURN f.name AS name"
        ) == [{"name": "cleanup"}]


def test_site_columns_and_dedicated_types_survive_export(tmp_path: Path) -> None:
    root = tmp_path / "app"
    files = {
        "client.py": """def emit(order):
    app.send_task("orders", args=[order]); app.send_task("orders", args=[order])
"""
    }
    with _db(tmp_path) as db:
        _build(root, db, "app", "+io", files)
        assert not collect_live_violations(db.fetch_all)
        saved = tmp_path / "graph.json"
        saved.write_text(json.dumps(db.export_graph_to_dict(["app"])))
        graph = GraphLoader(str(saved))
        assert sorted(
            (r.properties["line"], r.properties["col"])
            for r in graph.relationships
            if r.type == "PUBLISHES_TO"
        ) == [(2, 4), (2, 43)]
    target = tmp_path / "snapshot"
    target.mkdir()
    _build(
        root,
        ProtobufFileIngestor(str(target), repo_path=str(root)),
        "app",
        "+io",
        files,
        force=True,
    )
    index = pb.GraphCodeIndex.FromString((target / "index.bin").read_bytes())
    assert sorted(
        (r.target_id, r.properties["line"], r.properties["col"])
        for r in index.relationships
        if r.type == pb.Relationship.PUBLISHES_TO
    ) == [("resource::TOPIC::celery::orders", 2, col) for col in (4, 43)]


def test_topic_captures_are_opt_in_and_independent(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        root = tmp_path / "app"
        _build(root, db, "app", "", _CELERY)
        assert not db.fetch_all(_SITES)
        _build(root, db, "app", "+io,-publishes_to", _CELERY, force=True)
        assert [s["role"] for s in db.fetch_all(_SITES)] == ["CONSUMES_FROM"] * 2
        _build(root, db, "app", "+io,-consumes_from", _CELERY, force=True)
        assert [s["role"] for s in db.fetch_all(_SITES)] == ["PUBLISHES_TO"] * 4


def test_unedited_publishers_follow_imported_names(tmp_path: Path) -> None:
    root = tmp_path / "app"
    topic = "shared/constants.py"
    publish = "client.py"
    with _db(tmp_path) as db:
        updater = _build(
            root,
            db,
            "app",
            "+io",
            {
                topic: 'ORDERS = "orders.v1"\n',
                publish: "from shared import constants as TOPICS\ndef submit(order):\n    producer.send(TOPICS.ORDERS, order)\n",
            },
        )
        assert [r["topic"] for r in db.fetch_all(_SITES)] == [
            "resource::TOPIC::kafka::orders.v1"
        ]
        (root / topic).write_text('ORDERS = "orders.v2"\n')
        updater.reingest([root / topic])
        assert [r["topic"] for r in db.fetch_all(_SITES)] == [
            "resource::TOPIC::kafka::orders.v2"
        ]
        topics = "MATCH (t:Resource {kind:'TOPIC'}) RETURN t.name AS name"
        assert db.fetch_all(topics) == [{"name": "kafka::orders.v2"}]
        (root / publish).write_text("def submit(order): pass\n")
        updater.reingest([root / publish])
        assert not db.fetch_all(topics)


def test_celery_aliases_do_not_also_register_as_dispatch(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(
            tmp_path / "app",
            db,
            "app",
            "+io",
            {
                "jobs.py": """from celery import Celery as Server, shared_task as task
import prefect
jobs = Server("worker")

@jobs.task
def publish(order): pass

@task(name="restock")
def purchase(order): pass

@prefect.task(name="restock")
def cleanup(order): pass
"""
            },
        )
        assert sorted(s["caller"] for s in db.fetch_all(_SITES)) == [
            "app.jobs.publish",
            "app.jobs.purchase",
        ]
        assert db.fetch_all(
            "MATCH (f)-[:EXPOSES]->(:Resource {kind:'DISPATCH'}) RETURN f.name AS name"
        ) == [{"name": "cleanup"}]
