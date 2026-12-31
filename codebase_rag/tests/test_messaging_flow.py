"""A delivery carries only its body into the handler's message parameter."""

from pathlib import Path

import pytest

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


_TASK = """from celery import shared_task
@shared_task(name="save")
def save(first, second):
    print(first)
"""


@pytest.mark.parametrize(
    ("call", "reaches"),
    [
        ('save.delay("fixed", secret)', False),
        ('save.delay(secret, "fixed")', True),
        ('save.delay(second=secret, first="fixed")', False),
        ('save.delay(second="fixed", first=secret)', True),
        ('save.apply_async(args=["fixed", secret])', False),
        ('save.apply_async(args=[secret, "fixed"])', True),
        ('save.apply_async(kwargs={"first": "fixed", "second": secret})', False),
        ('save.apply_async(kwargs={"first": secret, "second": "fixed"})', True),
    ],
)
def test_a_task_argument_reaches_only_its_own_parameter(
    tmp_path: Path, call: str, reaches: bool
) -> None:
    from codebase_rag.flow_verdict import FLOW_VERDICT_FOUND, flow_reachability_verdict

    source = f"""import os
from jobs import save
def start():
    secret = os.getenv("USER_INPUT")
    {call}
"""
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "+io", {"jobs.py": _TASK, "go.py": source})
        flows = db.fetch_all(_FLOWS)
        dst = next(r["dst"] for r in flows if str(r["via"]).startswith("message"))
        result = flow_reachability_verdict(db.fetch_all, "app", _SOURCE, dst)
        assert (result.verdict == FLOW_VERDICT_FOUND) is reaches, flows


def test_a_task_argument_keeps_its_place_through_a_second_task(tmp_path: Path) -> None:
    from codebase_rag.flow_verdict import FLOW_VERDICT_FOUND, flow_reachability_verdict

    source = """import os
from celery import shared_task
@shared_task(name="show")
def show(label, text):
    print(text)
@shared_task(name="forward")
def forward(value, note):
    show.delay(note, value)
def first():
    forward.delay(os.getenv("USER_INPUT"), "note")
def second():
    forward.delay("value", os.getenv("OTHER"))
"""
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "+io", {"jobs.py": source})
        flows = db.fetch_all(_FLOWS)
        dst = next(r["dst"] for r in flows if "STDOUT" in r["dst"])
        found = flow_reachability_verdict(db.fetch_all, "app", _SOURCE, dst)
        assert found.path == (
            _SOURCE,
            "resource::TOPIC::celery::forward",
            "app.jobs.forward",
            "resource::TOPIC::celery::show",
            "app.jobs.show",
            dst,
        ), flows
        other = flow_reachability_verdict(
            db.fetch_all, "app", "resource::ENV::OTHER", dst
        )
        assert other.verdict != FLOW_VERDICT_FOUND, flows


def test_a_changed_topic_keeps_the_payload_path_of_an_unchanged_handler(
    tmp_path: Path,
) -> None:
    root = tmp_path / "mail"
    main = 'from consumer import save\ndef connect(nc): nc.subscribe("{}",cb=save)\n'
    files = {
        "consumer.py": "def save(body): print(body)\n",
        "main.py": main.format("logs"),
        "emit.py": 'def emit(nc,payload):\n    nc.publish("logs",payload)\n'
        '    nc.publish("audit",payload)\n',
    }
    with _db(tmp_path) as db:
        updater = _build(root, db, "mail", "+io", files)

        def hops() -> dict[str, list[str]]:
            found: dict[str, list[str]] = {}
            for row in db.fetch_all(_FLOWS):
                if row["src"].startswith("resource::TOPIC::"):
                    found.setdefault(row["src"], []).append(row["dst"])
            return found

        before = hops()["resource::TOPIC::nats::logs"]
        assert len(before) == 2
        (root / "main.py").write_text(main.format("audit"))
        updater.reingest([root / "main.py"])
        assert hops() == {"resource::TOPIC::nats::audit": before}


# The same program in languages whose calls the Rust engine can walk.
_NATS_SENDS = {
    "main.go": """package main

import (
	"os"

	"github.com/nats-io/nats.go"
)

func post(nc *nats.Conn) {
	value := os.Getenv("USER_INPUT")
	nc.Publish("audit", []byte(value))
}

func emit(nc *nats.Conn, payload []byte) {
	nc.Publish("receipt", payload)
}
""",
    "main.js": """const { connect } = require("nats");
async function post(nc) {
  const value = process.env.USER_INPUT;
  nc.publish("audit", value);
}
async function emit(nc, payload) {
  nc.publish("receipt", payload);
}
""",
}


@pytest.mark.parametrize("name", sorted(_NATS_SENDS))
def test_a_payload_flows_to_its_topic(name: str, tmp_path: Path) -> None:
    # The Python file is walked before and after: what it sends is not taken
    # for what a call at the same place in another file sends.
    files = {
        name: _NATS_SENDS[name],
        "a.py": "import nats\nasync def go(nc, held):\n    await nc.publish('a', held)\n",
        "z.py": "import nats\nasync def go(nc, held):\n    await nc.publish('z', held)\n",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "billing", db, "billing", "+io", files)

        links = {(row["src"], row["dst"]) for row in db.fetch_all(_FLOWS)}

    topic = "resource::TOPIC::nats::"
    assert {link for link in links if topic in link[1]} == {
        (_SOURCE, f"{topic}audit"),
        ("billing.main.emit", f"{topic}receipt"),
        ("billing.a.go", f"{topic}a"),
        ("billing.z.go", f"{topic}z"),
    }
