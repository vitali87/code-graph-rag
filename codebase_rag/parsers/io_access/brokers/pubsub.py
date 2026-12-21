"""Google Cloud Pub/Sub topics and subscriptions."""

from .base import Broker, consume, publish

SINKS = (
    publish(Broker.PUBSUB, "publish", 0, "topic", 1, "data"),
    consume(Broker.PUBSUB, "subscribe", 0, "subscription", 1, "callback"),
    publish(Broker.PUBSUB, "publish_message", None, payload=0),
    consume(Broker.PUBSUB, "on", None, callback=1),
    consume(Broker.PUBSUB, "receive", 0, "subscription", 1, "callback"),
)
