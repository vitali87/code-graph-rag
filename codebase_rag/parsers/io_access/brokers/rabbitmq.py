"""Queue declarations, direct queue sends and exchange producers."""

from .base import Broker, consume, publish

_R = Broker.RABBITMQ
SINKS = (
    publish(_R, "basic_publish", 1, "routing_key", 2, "body"),
    publish(_R, "convert_and_send", 1, "routing_key", 2),
    publish(_R, "publish", 1, "routing_key", 2),
    publish(_R, "publish_with_context", 2, "routing_key", 5),
    publish(_R, "send_to_queue", 0, "queue"),
    consume(_R, "basic_consume", 0, "queue", 1, "on_message_callback"),
    consume(_R, "rabbit_listener", 0, "queues"),
    consume(_R, "consume", 0, "queue", 1, "callback"),
    consume(_R, "consume_with_context", 1, "queue"),
)
