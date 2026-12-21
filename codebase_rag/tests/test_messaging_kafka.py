"""Equivalent Kafka clients in each frontend produce the same topic identity."""

from pathlib import Path

import pytest

from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_messaging import _SITES

_KAFKA = "resource::TOPIC::kafka::orders"
_CASES = {
    "worker.py": """from aiokafka import AIOKafkaConsumer
from confluent_kafka import Producer
import faust
app = faust.App("app")
orders = app.topic("orders")

def emit(producer, event):
    producer.produce("orders",value=event)
    producer.send("orders",event)
    consumer.subscribe(["orders"])
    socket.send("not-kafka")

@app.agent(orders)
async def process(events): pass
""",
    "Worker.java": """import org.springframework.kafka.annotation.KafkaListener;
class Worker {
    static final String ORDERS = "orders";
    @KafkaListener(topics = {ORDERS})
    public void take(String event) {}
    public void send(String event) {
        kafkaTemplate.send(ORDERS,event);
        producer.send(new ProducerRecord<>(ORDERS,event));
        consumer.subscribe(List.of("orders"));
    }
}""",
    "worker.go": """package service
import "github.com/segmentio/kafka-go"
import "github.com/IBM/sarama"
const orders = "orders"
func emit() {
    w := &kafka.Writer{Topic:orders}
    r := kafka.NewReader(kafka.ReaderConfig{Topic:orders})
    consumer.SubscribeTopics([]string{"orders"}, nil)
    message := &sarama.ProducerMessage{Topic: "orders"}
}
""",
    "worker.js": """const {Kafka} = require("kafkajs")
const topic = "orders"
async function handle(message) { return message }
async function work(message) {
  await producer.send({topic, messages: [{value:message}]})
  await consumer.subscribe({topic:"orders"})
  await consumer.run({eachMessage:handle})
}
""",
    "worker.ts": """import {Kafka} from "kafkajs"
import { ORDERS as topic } from "./topics"
async function work(message:string) {
    await producer.send({topic, messages: [{value:message}]})
    await consumer.subscribe({topic:"orders"})
}
""",
    "Worker.cs": """using Confluent.Kafka;
class Worker {
    const string ORDERS = "orders";
    void Submit() {
        producer.ProduceAsync(ORDERS, new Message<string,string> { Value = body });
        consumer.Subscribe("orders");
    }
}""",
    "Worker.kt": """import org.springframework.kafka.annotation.KafkaListener
class Worker {
    @KafkaListener(topics = ["orders"])
    fun process(event: String) {}
    fun send(event: String) { kafkaTemplate.send("orders",event) }
}
""",
}


@pytest.mark.parametrize("path", _CASES)
def test_clients_share_one_broker_qualified_name(tmp_path: Path, path: str) -> None:
    ext = Path(path).suffix
    pytest.importorskip(
        {
            ".py": "tree_sitter_python",
            ".js": "tree_sitter_javascript",
            ".ts": "tree_sitter_typescript",
            ".java": "tree_sitter_java",
            ".go": "tree_sitter_go",
            ".cs": "tree_sitter_c_sharp",
            ".kt": "ast_grep_py",
        }[ext]
    )
    files = {path: _CASES[path]}
    if ext == ".ts":
        files["topics.ts"] = 'export const ORDERS="orders"\n'
    with _db(tmp_path) as db:
        _build(tmp_path / "service", db, "service", "+io", files)
        sites = db.fetch_all(_SITES)
        assert {r["topic"] for r in sites} == {_KAFKA}, sites
        assert len(sites) == (4 if ext in (".py", ".java", ".go") else 2), sites
        assert {r["role"] for r in sites} == {"PUBLISHES_TO", "CONSUMES_FROM"}
        if ext == ".js":
            assert [r["caller"] for r in sites if r["role"] == "CONSUMES_FROM"] == [
                "service.worker.handle"
            ]
        if ext in (".kt", ".py", ".java"):
            assert any(
                str(r["caller"]).partition("(")[0].endswith((".take", ".process"))
                and r["role"] == "CONSUMES_FROM"
                for r in sites
            ), sites


def test_spring_template_and_streams_follow_declared_receivers(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_java")
    with _db(tmp_path) as db:
        _build(
            tmp_path / "app",
            db,
            "app",
            "+io",
            {
                "Receiver.java": """import org.apache.kafka.streams.StreamsBuilder;
class Receiver {
    private KafkaTemplate<Long,Order> template;
    void build(StreamsBuilder builder, Mail mail) {
        template.send("orders",42L,order);
        KStream<Long,Order> stream=builder.stream("orders");
        stream.peek(log).to("events");
        mail.send("unrelated",body);
        mail.to("email");
    }
}"""
            },
        )
        assert [(r["role"], r["topic"]) for r in db.fetch_all(_SITES)] == [
            ("PUBLISHES_TO", _KAFKA),
            ("CONSUMES_FROM", _KAFKA),
            ("PUBLISHES_TO", "resource::TOPIC::kafka::events"),
        ]


def test_subscription_list_resolves_constants_in_its_own_module(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(
            tmp_path / "app",
            db,
            "app",
            "+io",
            {
                "names.py": 'NEW="orders.new"\nALL=(NEW,"orders.paid")\n',
                "worker.py": 'from names import ALL as TOPICS\nNEW="elsewhere"\ndef listen(consumer): consumer.subscribe(TOPICS)\n',
            },
        )
        assert [s["topic"] for s in db.fetch_all(_SITES)] == [
            "resource::TOPIC::kafka::orders.new",
            "resource::TOPIC::kafka::orders.paid",
        ]
