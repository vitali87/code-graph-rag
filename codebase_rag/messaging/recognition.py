"""Select one broker before interpreting an argument as a topic."""

from __future__ import annotations

import re
from collections import defaultdict

from ..parsers.io_access.brokers.base import Broker, TopicSink
from ..parsers.io_access.constants import IODirection
from ..parsers.io_access.registry import TOPIC_SINKS
from .arguments import Call, Value, normalized
from .facts import CONSUME, PUBLISH, File, Name, Site

_RULES: dict[str, list[TopicSink]] = defaultdict(list)
for _rule in TOPIC_SINKS:
    _RULES[normalized(_rule.sink.callee)].append(_rule)

METHODS = frozenset(_RULES) | {
    "queuebind",
    "bindqueue",
    "run",
    "sendmessagecommand",
    "receivemessagecommand",
    "publishcommand",
    "puteventscommand",
}
_KAFKA_CALLS = frozenset(
    {
        "kafkalistener",
        "kafkaconsumer",
        "aiokafkaconsumer",
        "subscribetopics",
        "sendandwait",
    }
)
_RABBIT_CALLS = frozenset(
    {
        "basicconsume",
        "basicpublish",
        "rabbitlistener",
        "sendtoqueue",
        "queuebind",
        "bindqueue",
    }
)
_AWS_COMMANDS = {
    "sendmessagecommand": "sendmessage",
    "receivemessagecommand": "receivemessage",
    "publishcommand": "publish",
    "puteventscommand": "putevents",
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


def broker(path: str) -> Broker | None:
    for word in re.split(r"[^a-z]+", path.lower()):
        if kind := _CLIENTS.get(word):
            return kind
    return None


def bind_client(file: File, key: str, constructor: str) -> None:
    client = broker(file.expand(constructor))
    if client:
        file.clients[key] = client
        file.libraries.add(client)


def _infer(file: File, call: Call) -> Broker | None:
    name = normalized(call.method)
    target = call.receiver
    client = target.rsplit(".", 1)[-1]
    key = normalized(client)
    if name in _KAFKA_CALLS:
        return Broker.KAFKA
    if name in _RABBIT_CALLS:
        return Broker.RABBITMQ
    if name == "sqslistener" or (
        name in ("sendmessage", "receivemessage") and call.member("QueueUrl")
    ):
        return Broker.SQS
    if name == "publish" and call.member("TopicArn"):
        return Broker.SNS
    if name == "putevents" and call.member("Entries"):
        return Broker.EVENTBRIDGE
    if name in ("xadd", "xreadgroup", "xread"):
        return Broker.REDIS
    if name == "agent" and (key == "app" or Broker.KAFKA in file.libraries):
        return Broker.KAFKA
    if (
        known := file.clients.get(target)
        or file.clients.get(client)
        or broker(file.expand(target))
    ):
        return known
    if name in ("produce", "produceasync", "send", "subscribe"):
        if key in ("producer", "consumer", "kafkatemplate") or (
            name in ("send", "subscribe")
            and call.member("topic", "topics")
            and Broker.KAFKA in file.libraries
        ):
            return Broker.KAFKA
    if key in ("rdb", "redisclient") and Broker.REDIS in file.libraries:
        return Broker.REDIS
    if target in file.handles and Broker.PUBSUB in file.libraries:
        return Broker.PUBSUB
    if key in ("nc", "jsm", "nats") or name == "queuesubscribe":
        return Broker.NATS
    if key in ("publisher", "subscriber", "topic", "subscription", "sub") and name in (
        "publish",
        "subscribe",
        "receive",
    ):
        return Broker.PUBSUB
    if key in ("channel", "ch", "exchange") and name in (
        "publish",
        "publishwithcontext",
        "consume",
        "consumewithcontext",
    ):
        return Broker.RABBITMQ
    if len(file.libraries) == 1 and key in (
        "client",
        "bus",
        "conn",
        "rdb",
        "pub",
        "sub",
        "ps",
    ):
        return next(iter(file.libraries))
    return None


def _payload(value: Value | None) -> tuple[Name, ...]:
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


def _binding(file: File, call: Call) -> None:
    queue = call.arg(0, "queue")
    if normalized(call.method) == "bindqueue":
        exchange, route = call.arg(1, "exchange"), call.arg(2, "pattern")
    elif call.method == "QueueBind":
        exchange, route = call.arg(2), call.arg(1)
    else:
        exchange, route = call.arg(1, "exchange"), call.arg(2, "routing_key")
    if not queue or not exchange or not route:
        return
    file.routes.append((queue.name, exchange.name, route.name))


def _events(file: File, call: Call, entries: Value | None) -> None:
    if not entries:
        return
    for entry in entries.items or [entries]:
        bus = entry.get("EventBusName") or Value(Name("default"))
        source = entry.get("Source") or Value()
        detail = entry.get("DetailType") or Value()
        file.sites.append(
            Site(
                PUBLISH,
                Broker.EVENTBRIDGE,
                detail.name,
                call.span,
                prefix=(bus.name, source.name),
                payload=_payload(entry.get("Detail")),
            )
        )


def _redis(
    call: Call, method: str, target: Value | None, body: Value | None
) -> tuple[Value | None, Value | None]:
    if method in ("xread", "xreadgroup"):
        if streams := call.member("streams"):
            if call.method in ("XReadGroup", "XRead"):
                return Value(items=streams.items[: len(streams.items) // 2]), None
            return streams, None
        for i, arg in enumerate(call.args):
            if arg.name.literal.upper() == "STREAMS":
                rest = call.args[i + 1 :]
                return Value(items=rest[: len(rest) // 2]), None
    if method == "xadd":
        if stream := call.member("stream"):
            return stream, call.member("values")
        if len(call.args) > 2:
            return target, Value(items=call.args[2:])
    if call.method in ("Publish", "Subscribe") and len(call.args) > 1:
        return call.arg(1), call.arg(2)
    return target, body


def record(file: File, call: Call) -> None:
    method = normalized(call.method)
    if method in ("queuebind", "bindqueue"):
        _binding(file, call)
        return
    if method == "run":
        if callback := call.member("eachMessage", "eachBatch"):
            file.callbacks[call.receiver] = callback.name.reference
        return
    if replacement := _AWS_COMMANDS.get(method):
        method = replacement
        call.method = replacement
    candidates = _RULES.get(method)
    if not candidates:
        return
    kind = _infer(file, call)
    spec = next(
        (candidate for candidate in candidates if candidate.broker == kind), None
    )
    if not spec or not kind or kind == Broker.CELERY:
        return
    role = PUBLISH if spec.sink.direction == IODirection.WRITE else CONSUME
    target = call.arg(spec.sink.target_arg, spec.sink.target_kw)
    body = call.arg(spec.payload, spec.payload_kw)
    callback = call.arg(spec.callback, spec.callback_kw)
    callback = call.member("callback") or callback
    handler = call.handler or (callback.name.reference if callback else "")
    prefix: tuple[Name, ...] = ()
    if kind == Broker.KAFKA:
        target = call.member("topic", "topics") or target
        if role == PUBLISH:
            if (
                method == "send"
                and len(call.args) >= 3
                and file.path.endswith((".java", ".kt", ".kts"))
            ):
                body = call.args[-1]
            body = call.member("messages", "value") or body
        if method in (
            "writer",
            "writerconfig",
            "reader",
            "readerconfig",
            "message",
            "producermessage",
        ) and not call.member("topic"):
            return
    elif kind == Broker.RABBITMQ and role == PUBLISH and method != "sendtoqueue":
        source = call.arg(1 if method == "publishwithcontext" else 0, "exchange")
        if method == "convertandsend" and len(call.args) == 2:
            target, body = source, call.arg(1)
        elif call.receiver in file.handles and method == "publish":
            prefix = (file.handles[call.receiver],)
            body = call.arg(0, "message")
        elif source:
            prefix = (source.name,)
            if call.method == "Publish" and len(call.args) >= 5:
                body = call.arg(4)
    elif kind == Broker.RABBITMQ and call.receiver in file.handles:
        target = Value(file.handles[call.receiver])
        handler = call.args[0].name.reference if call.args else ""
    elif kind == Broker.EVENTBRIDGE:
        _events(file, call, call.member("Entries") or target)
        return
    elif kind == Broker.REDIS:
        target, body = _redis(call, method, target, body)
    elif kind in (Broker.SQS, Broker.SNS):
        target = call.member(spec.sink.target_kw or "") or target
        body = call.member(spec.payload_kw) or body
    elif kind == Broker.PUBSUB:
        if method == "on" and (not call.args or call.args[0].name.literal != "message"):
            return
        if call.receiver in file.handles:
            target = Value(file.handles[call.receiver])
            body = call.args[-1] if call.args and role == PUBLISH else None
    if target is None:
        return
    channels = []
    if body and role == PUBLISH:
        channels.extend(f"arg:{i}" for i, arg in enumerate(call.args) if arg is body)
        channels.extend(f"kw:{key}" for key, arg in call.kwargs.items() if arg is body)
    parameter = (
        3
        if method == "basicconsume"
        else 1
        if method == "receive"
        or (method == "subscribe" and call.member("callback") and kind == Broker.NATS)
        else 0
    )
    for name in target.names():
        file.sites.append(
            Site(
                role,
                kind,
                name,
                call.span,
                handler=handler,
                prefix=prefix,
                channels=tuple(channels),
                parameter=parameter,
                payload=_payload(body),
                receiver=call.receiver,
            )
        )
