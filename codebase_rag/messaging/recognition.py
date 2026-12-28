"""Select one broker before interpreting an argument as a topic."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from .. import constants as cs
from ..parsers.io_access.brokers.base import Broker, TopicSink
from ..parsers.io_access.constants import IODirection
from ..parsers.io_access.registry import TOPIC_SINKS
from .arguments import Call, Value, normalized
from .constants import CONSUME, PUBLISH
from .facts import Name, Site
from .scopes import Scopes

_RULES: dict[str, dict[Broker, TopicSink]] = defaultdict(dict)
for _rule in TOPIC_SINKS:
    _RULES[normalized(_rule.sink.callee)].setdefault(_rule.broker, _rule)

_AWS_COMMANDS = {
    "sendmessagecommand": "sendmessage",
    "receivemessagecommand": "receivemessage",
    "publishcommand": "publish",
    "puteventscommand": "putevents",
}
_BINDINGS = frozenset({"queuebind", "bindqueue"})
METHODS = _BINDINGS | frozenset(_RULES) | frozenset(_AWS_COMMANDS) | {"run"}
# These methods name their broker whatever they are called on.
_METHOD_BROKERS = {
    method: kind
    for kind, methods in (
        (
            Broker.KAFKA,
            (
                "kafkalistener",
                "kafkaconsumer",
                "aiokafkaconsumer",
                "subscribetopics",
                "sendandwait",
            ),
        ),
        (
            Broker.RABBITMQ,
            ("basicconsume", "basicpublish", "rabbitlistener", "sendtoqueue"),
        ),
        (Broker.SQS, ("sqslistener",)),
        (Broker.REDIS_STREAM, ("xadd", "xread", "xreadgroup")),
    )
    for method in methods
}
# So do these with the given argument.
_MEMBER_BROKERS = {
    "sendmessage": ("QueueUrl", Broker.SQS),
    "receivemessage": ("QueueUrl", Broker.SQS),
    "publish": ("TopicArn", Broker.SNS),
    "putevents": ("Entries", Broker.EVENTBRIDGE),
}
_CLIENTS = {
    tag: kind
    for kind, tags in (
        (
            Broker.KAFKA,
            (
                "kafka",
                "kafkajs",
                "aiokafka",
                "sarama",
                "faust",
                "kafkatemplate",
                "kafkaconsumer",
                "kafkaproducer",
                "aiokafkaconsumer",
                "aiokafkaproducer",
            ),
        ),
        (Broker.CELERY, ("celery",)),
        (
            Broker.RABBITMQ,
            (
                "rabbit",
                "rabbitmq",
                "rabbittemplate",
                "amqp",
                "amqplib",
                "amqptemplate",
                "pika",
            ),
        ),
        (Broker.REDIS, ("redis", "ioredis", "redisclient")),
        (Broker.NATS, ("nats",)),
        (Broker.PUBSUB, ("pubsub",)),
        (Broker.SQS, ("sqs", "sqsclient")),
        (Broker.SNS, ("sns", "snsclient")),
        (Broker.EVENTBRIDGE, ("eventbridge", "eventbridgeclient", "cloudwatchevents")),
    )
    for tag in tags
}
_KAFKA_SENDS = frozenset({"produce", "produceasync", "send", "subscribe"})
_KAFKA_CLIENTS = frozenset({"producer", "consumer", "kafkatemplate"})
_KAFKA_RECORDS = frozenset(
    {"writer", "writerconfig", "reader", "readerconfig", "message", "producermessage"}
)
_NATS_CLIENTS = frozenset({"nc", "jsm", "nats"})
_PUBSUB_CLIENTS = frozenset({"publisher", "subscriber", "topic", "subscription", "sub"})
_PUBSUB_CALLS = frozenset({"publish", "subscribe", "receive"})
_RABBIT_CLIENTS = frozenset({"channel", "ch", "exchange"})
_RABBIT_CALLS = frozenset(
    {"publish", "publishwithcontext", "consume", "consumewithcontext"}
)
_ANY_CLIENTS = frozenset({"client", "bus", "conn", "rdb", "pub", "sub", "ps"})


def broker(path: str) -> Broker | None:
    for word in re.split(r"[^a-z]+", path.lower()):
        if kind := _CLIENTS.get(word):
            return kind
    return None


def library(scopes: Scopes, constructor: str) -> Broker | None:
    """The broker a constructor's client talks to, noted as one in use."""
    client = broker(scopes.file.expand(constructor))
    if client:
        scopes.add_library(client)
    return client


def _by_name(scopes: Scopes, call: Call, method: str) -> Broker | None:
    """The broker a method, or a method and one of its arguments, implies."""
    if kind := _METHOD_BROKERS.get(method):
        return kind
    if named := _MEMBER_BROKERS.get(method):
        member, kind = named
        if call.member(member):
            return kind
    if method == "agent" and (
        normalized(call.receiver.rpartition(".")[2]) == "app"
        or scopes.uses(Broker.KAFKA)
    ):
        return Broker.KAFKA
    return None


def _is_kafka(scopes: Scopes, call: Call, method: str, client: str) -> bool:
    return method in _KAFKA_SENDS and (
        client in _KAFKA_CLIENTS
        or (
            method in ("send", "subscribe")
            and scopes.uses(Broker.KAFKA)
            and call.member("topic", "topics") is not None
        )
    )


def _by_convention(scopes: Scopes, call: Call, method: str) -> Broker | None:
    """The broker a receiver's usual name stands for."""
    client = normalized(call.receiver.rpartition(".")[2])
    if _is_kafka(scopes, call, method, client):
        return Broker.KAFKA
    if client in ("rdb", "redisclient") and scopes.uses(Broker.REDIS):
        return Broker.REDIS
    if scopes.uses(Broker.PUBSUB) and scopes.handle(call.receiver) is not None:
        return Broker.PUBSUB
    if client in _NATS_CLIENTS or method == "queuesubscribe":
        return Broker.NATS
    if client in _PUBSUB_CLIENTS and method in _PUBSUB_CALLS:
        return Broker.PUBSUB
    if client in _RABBIT_CLIENTS and method in _RABBIT_CALLS:
        return Broker.RABBITMQ
    return scopes.only_library() if client in _ANY_CLIENTS else None


def _infer(scopes: Scopes, call: Call, method: str) -> Broker | None:
    return (
        _by_name(scopes, call, method)
        or scopes.client(call.receiver)
        or broker(scopes.file.expand(call.receiver))
        or _by_convention(scopes, call, method)
    )


def payload_names(value: Value | None) -> tuple[Name, ...]:
    if not value:
        return ()
    stack = [value]
    out: list[Name] = []
    while stack:
        current = stack.pop()
        stack.extend(current.items)
        stack.extend(current.fields.values())
        if current.name.reference or current.name.env:
            out.append(current.name)
    return tuple(out)


def _bind(scopes: Scopes, call: Call) -> None:
    """A queue that takes the messages of an exchange on some routes."""
    queue = call.arg(0, "queue")
    if normalized(call.method) == "bindqueue":
        exchange, route = call.arg(1, "exchange"), call.arg(2, "pattern")
    elif call.method == "QueueBind":
        exchange, route = call.arg(2), call.arg(1)
    else:
        exchange, route = call.arg(1, "exchange"), call.arg(2, "routing_key")
    if queue and exchange and route:
        scopes.file.routes.append(
            (
                scopes.topic(queue.name),
                scopes.topic(exchange.name),
                scopes.topic(route.name),
            )
        )


def _put_events(scopes: Scopes, call: Call, entries: Value | None) -> None:
    if not entries:
        return
    for entry in entries.items or [entries]:
        bus = entry.get("EventBusName") or Value(Name("default"))
        source = entry.get("Source") or Value()
        detail = entry.get("DetailType") or Value()
        scopes.file.sites.append(
            Site(
                PUBLISH,
                Broker.EVENTBRIDGE,
                scopes.topic(detail.name),
                call.span,
                prefix=(scopes.topic(bus.name), scopes.topic(source.name)),
                payload=payload_names(entry.get("Detail")),
            )
        )


@dataclass(slots=True)
class _Message:
    """What a call sends or takes, corrected step by step for its broker."""

    scopes: Scopes
    call: Call
    method: str
    role: cs.RelationshipType
    target: Value | None
    body: Value | None
    handler: str
    prefix: tuple[Name, ...] = ()


# Each of these corrects a message for its broker, or drops its target when the
# call is of another kind.
def _kafka(message: _Message) -> None:
    call, method = message.call, message.method
    topic = call.member("topic", "topics")
    if method in _KAFKA_RECORDS and not call.member("topic"):
        message.target = None
        return
    message.target = topic or message.target
    if message.role != PUBLISH:
        return
    if (
        method == "send"
        and len(call.args) >= 3
        and message.scopes.file.path.endswith((".java", ".kt", ".kts"))
    ):
        message.body = call.args[-1]
    message.body = call.member("messages", "value") or message.body


def _rabbitmq(message: _Message) -> None:
    handle = message.scopes.handle(message.call.receiver)
    if message.role == PUBLISH:
        _rabbitmq_publish(message, handle)
    elif handle is not None:
        args = message.call.args
        message.target = Value(handle)
        message.handler = args[0].name.reference if args else ""


def _rabbitmq_publish(message: _Message, handle: Name | None) -> None:
    call, method = message.call, message.method
    if method == "sendtoqueue":
        return
    source = call.arg(1 if method == "publishwithcontext" else 0, "exchange")
    if method == "convertandsend" and len(call.args) == 2:
        message.target, message.body = source, call.arg(1)
    elif handle is not None and method == "publish":
        message.prefix = (handle,)
        message.body = call.arg(0, "message")
    elif source:
        message.prefix = (message.scopes.topic(source.name),)
        if call.method == "Publish" and len(call.args) >= 5:
            message.body = call.arg(4)


def _streams(call: Call) -> Value | None:
    """The streams a read names, without the position it reads each from."""
    if streams := call.member("streams"):
        if call.method in ("XReadGroup", "XRead"):
            return Value(items=streams.items[: len(streams.items) // 2])
        return streams
    for i, arg in enumerate(call.args):
        if arg.name.literal.upper() == "STREAMS":
            rest = call.args[i + 1 :]
            return Value(items=rest[: len(rest) // 2])
    return None


def _redis_stream(message: _Message) -> None:
    call = message.call
    if message.method != "xadd":
        if streams := _streams(call):
            message.target = streams
    elif stream := call.member("stream"):
        message.target, message.body = stream, call.member("values")
    elif len(call.args) > 2:
        message.body = Value(items=call.args[2:])


def _redis(message: _Message) -> None:
    call = message.call
    if call.method in ("Publish", "Subscribe") and len(call.args) > 1:
        message.target, message.body = call.arg(1), call.arg(2)


def _aws(message: _Message) -> None:
    call = message.call
    target, body = (
        ("TopicArn", "Message")
        if message.method == "publish"
        else ("QueueUrl", "MessageBody")
    )
    message.target = call.member(target) or message.target
    message.body = call.member(body) or message.body


def _pubsub(message: _Message) -> None:
    call = message.call
    if message.method == "on" and (
        not call.args or call.args[0].name.literal != "message"
    ):
        message.target = None
        return
    handle = message.scopes.handle(call.receiver)
    if handle is not None:
        message.target = Value(handle)
        sends = message.role == PUBLISH and bool(call.args)
        message.body = call.args[-1] if sends else None


_BROKERS: dict[Broker, Callable[[_Message], None]] = {
    Broker.KAFKA: _kafka,
    Broker.RABBITMQ: _rabbitmq,
    Broker.REDIS: _redis,
    Broker.REDIS_STREAM: _redis_stream,
    Broker.SQS: _aws,
    Broker.SNS: _aws,
    Broker.PUBSUB: _pubsub,
}


def _channels(call: Call, body: Value | None) -> tuple[str, ...]:
    """The arguments of the call that are its message."""
    if body is None:
        return ()
    return (
        *(f"arg:{i}" for i, arg in enumerate(call.args) if arg is body),
        *(f"kw:{key}" for key, arg in call.kwargs.items() if arg is body),
    )


def _parameter(message: _Message, kind: Broker) -> int:
    """Which of a handler's parameters the message arrives in."""
    if message.method == "basicconsume":
        return 3
    subscribed = message.method == "subscribe" and kind == Broker.NATS
    options = subscribed and message.call.member("callback") is not None
    return int(options or message.method == "receive")


def _message(scopes: Scopes, call: Call, method: str, rule: TopicSink) -> _Message:
    callback = call.member("callback") or call.arg(rule.callback, rule.callback_kw)
    return _Message(
        scopes=scopes,
        call=call,
        method=method,
        role=PUBLISH if rule.sink.direction == IODirection.WRITE else CONSUME,
        target=call.arg(rule.sink.target_arg, rule.sink.target_kw),
        body=call.arg(rule.payload, rule.payload_kw),
        handler=callback.name.reference if callback else "",
    )


def _add_sites(message: _Message, kind: Broker) -> None:
    if message.target is None:
        return
    scopes, call = message.scopes, message.call
    body = message.body if message.role == PUBLISH else None
    # A decorated function is its own handler, whatever the variables say.
    handler = call.handler or scopes.handler(message.handler)
    for name in scopes.topics(message.target):
        scopes.file.sites.append(
            Site(
                message.role,
                kind,
                name,
                call.span,
                handler=handler,
                prefix=message.prefix,
                channels=_channels(call, body),
                parameter=_parameter(message, kind),
                payload=payload_names(body),
                receiver=scopes.registration(call.receiver),
            )
        )


def record(scopes: Scopes, call: Call) -> None:
    """Add the sites of a call that sends to a topic or takes from one."""
    method = normalized(call.method)
    if method in _BINDINGS:
        _bind(scopes, call)
        return
    if method == "run":
        if callback := call.member("eachMessage", "eachBatch"):
            scopes.callback(call.receiver, callback.name.reference)
        return
    if replacement := _AWS_COMMANDS.get(method):
        method = call.method = replacement
    rules = _RULES.get(method)
    kind = _infer(scopes, call, method) if rules else None
    if not rules or not kind or kind not in rules or kind == Broker.CELERY:
        return
    message = _message(scopes, call, method, rules[kind])
    if kind == Broker.EVENTBRIDGE:
        _put_events(scopes, call, call.member("Entries") or message.target)
        return
    if correct := _BROKERS.get(kind):
        correct(message)
    _add_sites(message, kind)
