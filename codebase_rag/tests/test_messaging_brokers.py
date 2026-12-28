"""Common SDK forms use the same sink tables and graph identities."""

from collections import Counter
from pathlib import Path

import pytest

from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_messaging import _SITES

_SDK = {
    "clients.py": """import boto3
import redis
import pika
import nats
from google.cloud import pubsub_v1

sqs = boto3.client("sqs")
sns = boto3.client("sns")
events = boto3.client("events")
db = redis.Redis()
channels = db.pubsub()
publisher = pubsub_v1.PublisherClient()
subscriber = pubsub_v1.SubscriberClient()
path = publisher.topic_path("store","orders")
subscription = subscriber.subscription_path("store","emails")

async def receive(message): pass

async def worker(nc,channel,body):
    sqs.send_message(QueueUrl="orders",MessageBody=body)
    sqs.receive_message(QueueUrl="orders")
    sns.publish(TopicArn="orders", Message=body)
    events.put_events(Entries=[{"EventBusName":"sales","Source":"app","DetailType":"order","Detail":body},
                              {"Source":"app","DetailType":"return","Detail":body}])
    publisher.publish(path,body)
    subscriber.subscribe(subscription,callback=receive)
    channel.basic_publish(exchange="",routing_key="orders",body=body)
    channel.basic_consume(queue="orders",on_message_callback=receive)
    await nc.publish("orders",body)
    await nc.subscribe("orders",cb=receive)
    db.xadd("orders", {"body":body})
    db.xreadgroup("app","consumer",streams={"orders":">"})
    db.publish("orders",body)
    channels.subscribe("orders")
""",
    "clients.js": """import { SQSClient, SendMessageCommand, ReceiveMessageCommand } from "@aws-sdk/client-sqs"
import { PublishCommand } from "@aws-sdk/client-sns"
import { PubSub } from "@google-cloud/pubsub"
import Redis from "ioredis"
const pubsub = new PubSub()
const redis = new Redis()
const topic = pubsub.topic("orders")
const subscription = pubsub.subscription("emails")
async function receive(message) { return message }
async function work(body) {
    await sqs.send(new SendMessageCommand({QueueUrl:"orders",MessageBody:body}))
    await sqs.send(new ReceiveMessageCommand({QueueUrl:"orders"}))
    await sns.send(new PublishCommand({TopicArn:"orders", Message:body}))
    await events.putEvents({Entries:[{Source:"app", DetailType:"order", EventBusName:"sales", Detail:body}]})
    await topic.publishMessage({data:body})
    subscription.on("message",receive)
    channel.publish("audit","orders",body)
    channel.consume("emails",receive)
    nc.publish("orders",body)
    nc.subscribe("orders",{callback:receive})
    redis.xadd("orders","*","data",body)
    redis.xreadgroup("GROUP","app","worker","STREAMS","orders",">")
    redis.publish("orders",body)
    redis.subscribe("orders")
}
""",
    "Clients.java": """import org.springframework.amqp.rabbit.annotation.RabbitListener;
class Clients {
    @RabbitListener(queues = {"emails"})
    public void receive(String msg) {}
    void work(String body) {
        sqs.sendMessage(SendMessageRequest.builder().queueUrl("orders").messageBody(body).build());
        sqs.receiveMessage(ReceiveMessageRequest.builder().queueUrl("orders").build());
        sns.publish(PublishRequest.builder().topicArn("orders").message(body).build());
        events.putEvents(PutEventsRequest.builder().entries(PutEventsRequestEntry.builder().eventBusName("sales").source("app").detailType("order").detail(body).build()).build());
        rabbitTemplate.convertAndSend("audit","orders",body);
    }
}""",
    "clients.go": """package clients
import "github.com/redis/go-redis/v9"
import "cloud.google.com/go/pubsub"
import "github.com/aws/aws-sdk-go-v2/service/sqs"
import "github.com/aws/aws-sdk-go-v2/service/sns"
import "github.com/aws/aws-sdk-go-v2/service/eventbridge"
import "github.com/nats-io/nats.go"
func receive(m Message) {}
func work() {
    queue.SendMessage(ctx, &sqs.SendMessageInput{QueueUrl: aws.String("orders"), MessageBody: body})
    queue.ReceiveMessage(ctx,&sqs.ReceiveMessageInput{QueueUrl: aws.String("orders")})
    notice.Publish(ctx,&sns.PublishInput{TopicArn: aws.String("orders"),Message:body})
    events.PutEvents(ctx,&eventbridge.PutEventsInput{Entries: []types.PutEventsRequestEntry{{EventBusName:aws.String("sales"),Source:aws.String("app"),DetailType:aws.String("order"),Detail:body}}})
    topic := client.Topic("orders")
    sub := client.Subscription("emails")
    topic.Publish(ctx, &pubsub.Message{Data:body})
    sub.Receive(ctx,receive)
    ch.Publish("audit","orders",false,false,amqp.Publishing{Body:body})
    ch.Consume("emails","consumer",false,false,false,false,nil)
    nc.Publish("orders",body)
    nc.QueueSubscribe("orders","group",receive)
    rdb.XAdd(ctx,&redis.XAddArgs{Stream:"orders",Values: map[string]any{"data":body}})
    rdb.XReadGroup(ctx,&redis.XReadGroupArgs{Group:"app",Streams:[]string{"orders",">"}})
    rdb.Publish(ctx,"orders",body)
    rdb.Subscribe(ctx,"orders")
}
""",
}


@pytest.mark.parametrize("path", _SDK)
def test_language_clients(tmp_path: Path, path: str) -> None:
    suffix = Path(path).suffix
    pytest.importorskip(
        {
            ".py": "tree_sitter_python",
            ".js": "tree_sitter_javascript",
            ".java": "tree_sitter_java",
            ".go": "tree_sitter_go",
        }[suffix]
    )
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "+io", {path: _SDK[path]})
        sites = db.fetch_all(_SITES)

        def names(role: str) -> Counter[str]:
            return Counter(
                str(s["topic"]).removeprefix("resource::TOPIC::")
                for s in sites
                if s["role"] == role
            )

        pubs = ["sqs::orders", "sns::orders", "eventbridge::sales::app::order"]
        subs = ["sqs::orders"]
        if suffix == ".py":
            pubs += [
                "eventbridge::default::app::return",
                "pubsub::projects/store/topics/orders",
                "rabbitmq::orders",
            ]
            subs += ["pubsub::projects/store/subscriptions/emails", "rabbitmq::orders"]
        else:
            pubs += ["rabbitmq::audit::orders"]
            subs += ["rabbitmq::emails"]
            if suffix != ".java":
                pubs += ["pubsub::orders"]
                subs += ["pubsub::emails"]
        if suffix != ".java":
            for group in (pubs, subs):
                group += ["nats::orders", "redis::orders", "redis-stream::orders"]
        assert names("PUBLISHES_TO") == Counter(pubs)
        assert names("CONSUMES_FROM") == Counter(subs)


def test_local_clients_and_explicit_exchange_names(tmp_path: Path) -> None:
    source = """import redis
import aio_pika

async def handle(message): pass

async def listen(channel, body):
    client = redis.Redis()
    streams = client.pubsub()
    streams.subscribe("notices")
    client.publish("notices", body)
    exchange = await channel.declare_exchange("events")
    q = await channel.declare_queue("emails")
    await q.bind(exchange, routing_key="orders.*")
    await q.consume(handle)
    await exchange.publish(body, routing_key="orders.new")

def undecidable(channel, body):
    channel.basic_publish(exchange=choose(),routing_key="orders",body=body)
    streams.subscribe("unrelated")
"""
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "+io", {"local.py": source})
        assert sorted(
            (s["role"], s["topic"].removeprefix("resource::TOPIC::"))
            for s in db.fetch_all(_SITES)
        ) == [
            ("CONSUMES_FROM", "rabbitmq::emails"),
            ("CONSUMES_FROM", "redis::notices"),
            ("PUBLISHES_TO", "rabbitmq::<dynamic>"),
            ("PUBLISHES_TO", "rabbitmq::events::orders.new"),
            ("PUBLISHES_TO", "redis::notices"),
        ]
        assert db.fetch_all("""MATCH (q:Resource {kind:'TOPIC'})-[:RESOLVES_TO]->(e:Resource)
          RETURN q.name AS queue,e.name AS exchange""") == [
            {"queue": "rabbitmq::emails", "exchange": "rabbitmq::events::orders.new"}
        ]


def test_arbitrary_tasks_and_receivers_do_not_register_brokers(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(
            tmp_path / "app",
            db,
            "app",
            "+io",
            {
                "tasks.py": """from prefect import task

@pipeline.task(name="cron")
def job(): pass

def submit(rediscover, snapshots, socket):
    job.delay(42)
    rediscover.publish("unrelated",42)
    snapshots.publish("another",42)
    socket.send("payload")
"""
            },
        )
        assert db.fetch_all(_SITES) == []


def test_java_pubsub_builder_keeps_the_project_in_the_address(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_java")
    source = """import com.google.cloud.pubsub.v1.Publisher;
import com.google.cloud.pubsub.v1.Subscriber;
class Sample {
    void setup() {
        TopicName topic = TopicName.of("store","orders");
        Publisher writer = Publisher.newBuilder(topic).build();
        writer.publish(message);
        Subscriber subscriber = Subscriber.newBuilder(ProjectSubscriptionName.of("store","emails"),receiver).build();
        subscriber.startAsync();
    }
}"""
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "+io", {"Sample.java": source})
        assert [(s["role"], s["topic"]) for s in db.fetch_all(_SITES)] == [
            ("PUBLISHES_TO", "resource::TOPIC::pubsub::projects/store/topics/orders"),
            (
                "CONSUMES_FROM",
                "resource::TOPIC::pubsub::projects/store/subscriptions/emails",
            ),
        ]
