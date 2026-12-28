"""NATS subject sends and handler registrations."""

from .base import Broker, consume, publish

SINKS = (
    publish(Broker.NATS, "publish", 0, "subject", 1, "payload"),
    consume(Broker.NATS, "subscribe", 0, "subject", 1, "cb"),
    consume(Broker.NATS, "queue_subscribe", 0, "subject", 2, "cb"),
)
