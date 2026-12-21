"""A delivery carries only its body into the handler's message parameter."""

from pathlib import Path

from codebase_rag.tests.test_database_schema import _build, _db

_SEND = {
    "send.py": """import os

def post(producer):
    value=os.getenv("USER_INPUT")
    producer.send("audit",value=value)
    producer.send("fixed","always")
    producer.send("metadata","constant",key=os.getenv("ID"))
    producer.send(os.getenv("ROUTE"),"body")

def emit(producer,payload):
    producer.send("receipt",payload)
"""
}
_RECEIVE = {
    "worker.py": """import faust
app = faust.App("service")
@app.agent("audit")
async def save(message):
    print(message)

@app.agent("fixed")
async def other(message):
    print("fixed")
"""
}

_FLOWS = """
MATCH (a)-[s:FLOWS_TO]->(b)
RETURN a.qualified_name AS src,b.qualified_name AS dst,s.via AS via,s.scope AS scope
ORDER BY src,dst
"""
_TOPIC = "resource::TOPIC::kafka::"
_SOURCE = "resource::ENV::USER_INPUT"


def test_only_payload_arguments_flow_across_broker_sites(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "billing", db, "billing", "+io", _SEND)
        _build(tmp_path / "mail", db, "mail", "+io", _RECEIVE)
        rows = db.fetch_all(_FLOWS)
        links = [
            (r["src"], r["dst"])
            for r in rows
            if _TOPIC in r["src"] or _TOPIC in r["dst"]
        ]
        assert (_SOURCE, _TOPIC + "audit") in links, links
        assert ("billing.send.emit", _TOPIC + "receipt") in links, links
        assert (_TOPIC + "audit", "mail.worker.save") in links, links
        assert any(
            a == _TOPIC + "audit" and b.startswith("resource::STDOUT::")
            for a, b in links
        ), links
        assert not any(
            a == _TOPIC + "fixed" and b.startswith("resource::STDOUT::")
            for a, b in links
        )
        assert not any(
            a in ("resource::ENV::ROUTE", "resource::ENV::ID") for a, b in links
        )


def test_verdict_reports_delivery_and_message_parameter_continuation(
    tmp_path: Path,
) -> None:
    from codebase_rag.flow_verdict import flow_reachability_verdict

    with _db(tmp_path) as db:
        _build(tmp_path / "mail", db, "mail", "+io", _RECEIVE)
        _build(tmp_path / "billing", db, "billing", "+io", _SEND)
        dst = next(
            row["dst"] for row in db.fetch_all(_FLOWS) if row["via"] == "message"
        )
        result = flow_reachability_verdict(db.fetch_all, "billing", _SOURCE, dst)
        assert result.path == (_SOURCE, _TOPIC + "audit", "mail.worker.save", dst), (
            result
        )
        assert (
            result.remote_hops
            == result.async_hops
            == ((_TOPIC + "audit", "mail.worker.save"),)
        )
        direct = flow_reachability_verdict(
            db.fetch_all, "billing", _SOURCE, "mail.worker.save"
        )
        assert direct.async_hops == result.async_hops
        fixed = flow_reachability_verdict(
            db.fetch_all, "billing", _TOPIC + "fixed", dst
        )
        assert not fixed.path


def test_env_to_celery_task_through_forwarding_parameter(tmp_path: Path) -> None:
    from codebase_rag.flow_verdict import flow_reachability_verdict

    with _db(tmp_path) as db:
        _build(
            tmp_path / "orders",
            db,
            "orders",
            "+io",
            {
                "app.py": """import os
def submit(value):
    app.send_task("reserve",args=[value])
def start():
    submit(os.getenv("ORDER"))
"""
            },
        )
        _build(
            tmp_path / "stock",
            db,
            "stock",
            "+io",
            {
                "worker.py": """from celery import shared_task
@shared_task(name="reserve")
def reserve(order):
    print(order)
"""
            },
        )
        result = flow_reachability_verdict(
            db.fetch_all, "orders", "resource::ENV::ORDER", "stock.worker.reserve"
        )
        assert result.path == (
            "resource::ENV::ORDER",
            "resource::TOPIC::celery::reserve",
            "stock.worker.reserve",
        ), db.fetch_all(_FLOWS)


def test_an_imported_rename_retargets_existing_payload_flow(tmp_path: Path) -> None:
    root = tmp_path / "sender"
    files = {
        "names.py": 'AUDIT="audit"\n',
        "post.py": """import os
from names import AUDIT
def emit(producer):
    producer.send(AUDIT, os.getenv("USER_INPUT"))
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "mail", db, "mail", "+io", _RECEIVE)
        updater = _build(root, db, "sender", "+io", files)

        def targets() -> list[str]:
            return [row["dst"] for row in db.fetch_all(_FLOWS) if row["src"] == _SOURCE]

        assert targets() == [_TOPIC + "audit"]
        (root / "names.py").write_text('AUDIT="changed"\n')
        updater.reingest([root / "names.py"])
        assert targets() == [_TOPIC + "changed"]


def test_removing_a_registration_with_an_imported_callback_retracts_its_flow(
    tmp_path: Path,
) -> None:
    root = tmp_path / "mail"
    site = root / "main.py"
    files = {
        "consumer.py": "def save(body): print(body)\n",
        "main.py": 'from consumer import save\ndef connect(nc): nc.subscribe("logs",cb=save)\n',
    }
    with _db(tmp_path) as db:
        _build(
            tmp_path / "post",
            db,
            "post",
            "+io",
            {"emit.py": 'def emit(nc,payload): nc.publish("logs",payload)\n'},
        )
        updater = _build(root, db, "mail", "+io", files)

        def hops() -> list[str]:
            return [
                row["dst"]
                for row in db.fetch_all(_FLOWS)
                if row["src"] == "resource::TOPIC::nats::logs"
            ]

        assert "mail.consumer.save" in hops()
        site.write_text("def connect(nc): pass\n")
        updater.reingest([site])
        assert not hops()


def test_unresolved_callback_does_not_deliver_to_the_registrar(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(
            tmp_path / "mail",
            db,
            "mail",
            "+io",
            {
                "main.py": """from external import missing
def connect(nc):
    nc.subscribe("logs",cb=missing)
"""
            },
        )
        assert db.fetch_all(
            "MATCH (h)-[:CONSUMES_FROM]->(:Resource {kind:'TOPIC'}) RETURN h.name AS handler"
        ) == [{"handler": "connect"}]
        assert not [
            row
            for row in db.fetch_all(_FLOWS)
            if row["src"] == "resource::TOPIC::nats::logs"
        ]


def test_rabbit_delivery_reaches_only_the_body_parameter(tmp_path: Path) -> None:
    from codebase_rag.flow_verdict import flow_reachability_verdict

    with _db(tmp_path) as db:
        _build(
            tmp_path / "billing",
            db,
            "billing",
            "+io",
            {
                "send.py": """import os
def emit(channel):
    channel.basic_publish("audit","order.new",os.getenv("USER_INPUT"))
"""
            },
        )
        _build(
            tmp_path / "mail",
            db,
            "mail",
            "+io",
            {
                "jobs.py": """def save(channel, method, headers, body):
    print(body)
def start(channel):
    channel.queue_bind("mail","audit","order.*")
    channel.basic_consume("mail",save)
"""
            },
        )
        flows = db.fetch_all(_FLOWS)
        dst = next(row["dst"] for row in flows if row["via"] == "message")
        assert any(
            row["via"] == "arg:3" and row["dst"] == "mail.jobs.save" for row in flows
        )
        result = flow_reachability_verdict(db.fetch_all, "billing", _SOURCE, dst)
        topic = "resource::TOPIC::rabbitmq::audit::order.new"
        assert result.path == (_SOURCE, topic, "mail.jobs.save", dst)
        assert result.async_hops == ((topic, "mail.jobs.save"),)
