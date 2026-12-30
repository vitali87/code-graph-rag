"""A topic, a client and a handler are read by the names a function sees."""

from pathlib import Path

import pytest

from codebase_rag.messaging.catalog import Catalog
from codebase_rag.messaging.facts import MAX_NAME, File, Name, parse_topic
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.time_bounds import cpu_time

_SITES = """
MATCH (f)-[s:PUBLISHES_TO|CONSUMES_FROM]->(r:Resource {kind:'TOPIC'})
RETURN f.qualified_name AS caller,r.name AS topic ORDER BY caller,topic
"""


def _sites(tmp_path: Path, files: dict[str, str]) -> list[tuple[str, str]]:
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "+io", files)
        return [(row["caller"], row["topic"]) for row in db.fetch_all(_SITES)]


def test_a_local_name_hides_the_topic_of_the_module(tmp_path: Path) -> None:
    source = """TOPIC = "orders"
def shared(producer, body):
    producer.send(TOPIC, body)
def local(producer, body):
    TOPIC = "audit"
    producer.send(TOPIC, body)
def given(producer, body, TOPIC):
    producer.send(TOPIC, body)
def nested(producer, body):
    TOPIC = "outer"
    def inner():
        producer.send(TOPIC, body)
    return inner
"""
    assert _sites(tmp_path, {"send.py": source}) == [
        ("app.send.given", "kafka::<dynamic>"),
        ("app.send.local", "kafka::audit"),
        ("app.send.nested.inner", "kafka::outer"),
        ("app.send.shared", "kafka::orders"),
    ]


def test_a_reassigned_topic_is_the_one_last_given(tmp_path: Path) -> None:
    source = """def send(producer, body):
    topic = "first"
    producer.send(topic, body)
    topic = "second"
    producer.send(topic, body)
"""
    assert _sites(tmp_path, {"send.py": source}) == [
        ("app.send.send", "kafka::first"),
        ("app.send.send", "kafka::second"),
    ]


def test_a_block_hides_a_topic_only_inside_it(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_javascript")
    source = """const { Kafka } = require("kafkajs")
const producer = new Kafka({}).producer()
const TOPIC = "orders"
async function inside(body) {
  const TOPIC = "audit"
  await producer.send({ topic: TOPIC, messages: [{ value: body }] })
}
async function after(body) {
  { const TOPIC = "hidden" }
  await producer.send({ topic: TOPIC, messages: [{ value: body }] })
}
"""
    assert _sites(tmp_path, {"send.js": source}) == [
        ("app.send.after", "kafka::orders"),
        ("app.send.inside", "kafka::audit"),
    ]


def test_a_client_parameter_ends_with_its_method(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_java")
    source = """import org.springframework.kafka.core.KafkaTemplate;
class Send {
    void kafka(KafkaTemplate template, String body) { template.send("orders", body); }
    void mail(MailSender template, String body) { template.send("inbox", body); }
}
"""
    sites = _sites(tmp_path, {"Send.java": source})
    assert [topic for _, topic in sites] == ["kafka::orders"]


def test_a_client_field_is_known_in_each_method(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_java")
    source = """import org.springframework.kafka.core.KafkaTemplate;
class Send {
    private final KafkaTemplate template;
    void first(String body) { this.template.send("orders", body); }
    void second(String body) { template.send("audit", body); }
    void other(MailSender template, String body) { template.send("inbox", body); }
}
"""
    sites = _sites(tmp_path, {"Send.java": source})
    assert sorted(topic for _, topic in sites) == ["kafka::audit", "kafka::orders"]


_CONSUMERS = """const { Kafka } = require("kafkajs")
const kafka = new Kafka({})
function saveOrder(message) { console.log(message) }
function saveMail(message) { console.log(message) }
async function orders() {
  const consumer = kafka.consumer({ groupId: "a" })
  await consumer.subscribe({ topic: "orders" })
  await consumer.run({ eachMessage: saveOrder })
}
async function mails() {
  const consumer = kafka.consumer({ groupId: "b" })
  await consumer.subscribe({ topic: "mails" })
  await consumer.run({ eachMessage: saveMail })
}
"""


def test_each_consumer_keeps_its_own_handler(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_javascript")
    assert _sites(tmp_path, {"take.js": _CONSUMERS}) == [
        ("app.take.saveMail", "kafka::mails"),
        ("app.take.saveOrder", "kafka::orders"),
    ]


def test_a_redis_stream_is_not_the_channel_of_its_name(tmp_path: Path) -> None:
    source = """import redis
client = redis.Redis()
def add(body): client.xadd("orders", {"body": body})
def read(): client.xread({"orders": "$"})
def listen():
    channel = client.pubsub()
    channel.subscribe("orders")
"""
    assert _sites(tmp_path, {"streams.py": source}) == [
        ("app.streams.add", "redis-stream::orders"),
        ("app.streams.listen", "redis::orders"),
        ("app.streams.read", "redis-stream::orders"),
    ]


def test_a_name_longer_than_any_topic_is_not_kept() -> None:
    name = "a." * 500_000 + "b"
    file = File("app.py", imports={"a": "other"})
    catalog = Catalog([file, File("other.py")])
    with cpu_time() as spent:
        catalog.lookup(file, name)
        assert spent() < 1
    assert Name(reference=name).bounded() == Name()
    assert parse_topic(f"kafka::{'x' * (MAX_NAME + 1)}") is None
