"""Broker-specific arguments extend the ordinary IO sink descriptor."""

from enum import StrEnum
from typing import NamedTuple

from ..constants import IODirection, ResourceKind
from ..models import IOSink


class Broker(StrEnum):
    CELERY = "celery"
    KAFKA = "kafka"
    RABBITMQ = "rabbitmq"
    NATS = "nats"
    SQS = "sqs"
    SNS = "sns"
    PUBSUB = "pubsub"
    REDIS = "redis"
    # A stream and a channel of one name hold different messages.
    REDIS_STREAM = "redis-stream"
    EVENTBRIDGE = "eventbridge"


class TopicSink(NamedTuple):
    broker: Broker
    sink: IOSink
    payload: int | None = None
    payload_kw: str = ""
    callback: int | None = None
    callback_kw: str = ""


def publish(
    broker: Broker,
    method: str,
    arg: int | None = 0,
    key: str | None = None,
    payload: int | None = 1,
    payload_kw: str = "",
) -> TopicSink:
    return TopicSink(
        broker,
        IOSink(
            method, ResourceKind.TOPIC, IODirection.WRITE, target_arg=arg, target_kw=key
        ),
        payload,
        payload_kw,
    )


def consume(
    broker: Broker,
    method: str,
    arg: int | None = 0,
    key: str | None = None,
    callback: int | None = None,
    callback_kw: str = "",
) -> TopicSink:
    return TopicSink(
        broker,
        IOSink(
            method, ResourceKind.TOPIC, IODirection.READ, target_arg=arg, target_kw=key
        ),
        callback=callback,
        callback_kw=callback_kw,
    )
