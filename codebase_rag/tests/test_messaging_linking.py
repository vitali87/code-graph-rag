"""Linking after incremental updates and across independent checkouts."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.messaging.constants import CONSUME, PUBLISH
from codebase_rag.messaging.facts import Binding, Topic
from codebase_rag.messaging.linking import matches
from codebase_rag.parsers.io_access.brokers.base import Broker
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.time_bounds import cpu_time

_LINKS = """
MATCH (t:Resource {kind:'TOPIC'})-[:RESOLVES_TO]->(r:Resource)
RETURN t.name AS receiver,r.qualified_name AS target ORDER BY receiver,target
"""
_PUBLISH = {
    "emit.py": """def send(channel, payload):
    channel.basic_publish(exchange="audit", routing_key="order.new", body=payload)
    channel.basic_publish("audit","order.new.local",payload)
    channel.basic_publish("audit","order",payload)
    channel.basic_publish("other","order.new",payload)
"""
}
_SUBSCRIBE = {
    "take.py": """def process(channel, method, headers, body): pass
def listen(channel):
    channel.basic_consume("emails", process)
    channel.basic_consume(queue="save", on_message_callback=process)
"""
}
_BIND = {
    "queues.py": """def setup(channel):
    channel.queue_bind(exchange="audit",queue="emails",routing_key="order.*")
    channel.queue_bind("save","audit","order.#")
"""
}


@pytest.mark.parametrize(
    ("pattern", "route", "expected"),
    [
        ("a.*", "a.b.c", False),
        ("a.*", "a.b", True),
        ("a.#", "a", True),
        ("#.b.#", "a.b.d", True),
        ("a.#.b", "a.b", True),
        ("*", "", False),
        ("#", "", True),
        ("a.#.b", "a.b.c", False),
        ("a.b", "ab", False),
    ],
)
def test_rabbitmq_matches_complete_words(
    pattern: str, route: str, expected: bool
) -> None:
    assert matches(pattern, route) is expected


@pytest.mark.parametrize("reversed_order", [False, True])
def test_live_bindings_are_owned_by_the_declaring_project(
    tmp_path: Path, reversed_order: bool
) -> None:
    sources = [("send", _PUBLISH), ("bind", _BIND), ("sub", _SUBSCRIBE)]
    if reversed_order:
        sources.reverse()
    with _db(tmp_path) as db:
        for project, files in sources:
            _build(tmp_path / project, db, project, "+io", files)
        assert db.fetch_all(_LINKS) == [
            {
                "receiver": "rabbitmq::" + queue,
                "target": "resource::TOPIC::rabbitmq::audit::" + route,
            }
            for queue, route in (
                ("emails", "order.new"),
                ("save", "order"),
                ("save", "order.new"),
                ("save", "order.new.local"),
            )
        ]
        assert db.delete_project("bind")
        assert not db.fetch_all(_LINKS)
        _build(tmp_path / "bind", db, "bind", "+io", _BIND, force=True)
        assert len(db.fetch_all(_LINKS)) == 4
        _build(tmp_path / "bind", db, "bind", "", _BIND, force=True)
        assert not db.fetch_all(_LINKS)


def test_environment_targets_keep_only_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORDERS_TOPIC", "private-value")
    with _db(tmp_path) as db:
        _build(
            tmp_path / "app",
            db,
            "app",
            "+io",
            {
                "post.py": """import os
TOPIC = os.getenv("ORDERS_TOPIC")
def send(producer, body):
    producer.send(TOPIC,body)
    producer.send(f"{body}.channel",body)
"""
            },
        )
        assert db.fetch_all(_LINKS) == [
            {"receiver": "kafka::<dynamic>", "target": "resource::ENV::ORDERS_TOPIC"}
        ]
        assert "private-value" not in str(db.export_graph_to_dict())


def test_incremental_eval_store_rebuilds_site_evidence(tmp_path: Path) -> None:
    from codebase_rag.messaging.queries import Topics
    from evals.cgr_graph import _StatefulIngestor

    db = _StatefulIngestor()
    root = tmp_path / "app"
    path = root / "emit.py"
    updater = _build(
        root,
        db,
        "app",
        "+publishes_to,+consumes_from",
        {
            "emit.py": 'def send(producer,value): producer.send("orders",value); producer.send("status",value)\n',
            "take.py": 'def listen(consumer): consumer.subscribe(["orders","status"])\n',
        },
    )
    assert len(list(Topics(db.fetch_all).deliveries())) == 2
    path.write_text('def send(producer,value): producer.send("orders",value)\n')
    updater.reingest([path])
    assert len(list(Topics(db.fetch_all).deliveries())) == 1
    assert [t["topic"] for t in Topics(db.fetch_all).rows("app", dead=True)] == [
        "kafka::status"
    ]


def test_single_file_replaces_only_its_own_routes(tmp_path: Path) -> None:
    from codebase_rag.capture import resolve_capture
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers

    root = tmp_path / "app"
    routes = {
        "mail.py": 'channel.queue_bind("emails","audit","order.*")\n',
        "logs.py": 'channel.queue_bind("save","audit","order.#")\n',
    }
    with _db(tmp_path) as db:
        _build(root, db, "app", "+io", {**_PUBLISH, **_SUBSCRIBE, **routes})
        assert len(db.fetch_all(_LINKS)) == 4
        (root / "mail.py").write_text("# no bindings\n")
        parsers, queries = load_parsers()
        GraphUpdater(
            db,
            root / "mail.py",
            parsers,
            queries,
            project_name="app",
            capture=resolve_capture(["+io"]),
        ).run()
        assert [s["receiver"] for s in db.fetch_all(_LINKS)] == ["rabbitmq::save"] * 3


def test_syncing_one_file_reads_the_topics_it_imports(tmp_path: Path) -> None:
    from codebase_rag.capture import resolve_capture
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers

    root = tmp_path / "app"
    files = {
        "names.py": 'ORDERS = "orders"\n',
        "emit.py": "from names import ORDERS\n"
        "def send(producer, value): producer.send(ORDERS, value)\n",
        "take.py": "from names import ORDERS\n"
        "def listen(consumer): consumer.subscribe([ORDERS])\n",
    }
    query = (
        "MATCH (f)-[s:PUBLISHES_TO|CONSUMES_FROM]->(t:Resource {kind:'TOPIC'}) "
        "RETURN f.name AS name, t.name AS topic ORDER BY name"
    )
    with _db(tmp_path) as db:
        _build(root, db, "app", "+io", files)
        before = db.fetch_all(query)
        assert before == [
            {"name": "listen", "topic": "kafka::orders"},
            {"name": "send", "topic": "kafka::orders"},
        ]
        (root / "emit.py").write_text(files["emit.py"] + "# touched\n")
        parsers, queries = load_parsers()
        GraphUpdater(
            db,
            root / "emit.py",
            parsers,
            queries,
            project_name="app",
            capture=resolve_capture(["+io"]),
        ).run()
        assert db.fetch_all(query) == before


def test_forced_rebuild_defers_topic_cleanup_when_the_graph_is_unreadable(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    def unavailable(query: str, params: dict | None = None) -> list:
        if query in (cs.CYPHER_PROJECT_MODULE_PATHS, cq.CYPHER_TOPIC_BINDINGS):
            raise RuntimeError("graph down")
        return []

    mock_ingestor.fetch_all.side_effect = unavailable
    updater = _build(
        tmp_path / "app", mock_ingestor, capture="", files=_PUBLISH, force=True
    )
    assert updater.committed
    assert all(
        call.args[0] != cq.CYPHER_TOPIC_BINDINGS
        for call in mock_ingestor.fetch_all.call_args_list
    )


@pytest.mark.parametrize(
    ("pattern", "route", "fits"),
    [
        ("orders.*", "orders.new", True),
        ("orders.*", "orders", False),
        ("orders.*", "orders.new.eu", False),
        ("orders.#", "orders", True),
        ("orders.#", "orders.new.eu", True),
        ("#.eu", "orders.new.eu", True),
        ("#.eu", "eu.orders", False),
        ("#.new.#", "a.b.new.c", True),
        ("#.new.*.#", "a.b.new", False),
        ("*.*", "a.b", True),
        ("#", "", True),
        ("*", "", False),
        ("a.a.*", "a.a.a", True),
        ("orders.*", "orders.*", True),
    ],
)
def test_wildcards_match_whole_words(pattern: str, route: str, fits: bool) -> None:
    assert matches(pattern, route) is fits


def test_long_routing_keys_are_compared_in_one_pass() -> None:
    with cpu_time() as spent:
        assert matches("#.b." * 250 + "#", "b." * 1000 + "b")
        assert not matches("#.b." * 250 + "c", "b." * 1000 + "b")
        assert spent() < 1


def test_the_number_of_compared_routes_has_a_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag.messaging import linking

    queues = [Topic(Broker.RABBITMQ, f"q{i}") for i in range(30)]
    routes = [Topic(Broker.RABBITMQ, f"x::a.r{i}") for i in range(30)]
    sites = {linking.Address(topic, CONSUME) for topic in queues}
    sites |= {linking.Address(topic, PUBLISH) for topic in routes}
    rules = [Binding(q, Topic(Broker.RABBITMQ, "x::a.*")) for q in queues]
    assert len(linking._targets(sites, rules)) == 900
    monkeypatch.setattr(linking, "COMPARISONS", 100)
    assert not linking._targets(sites, rules)
