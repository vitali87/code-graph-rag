"""SQS queue URLs and queue names."""

from .base import Broker, consume, publish

SINKS = (
    publish(Broker.SQS, "send_message", 0, "QueueUrl", 1, "MessageBody"),
    consume(Broker.SQS, "receive_message", 0, "QueueUrl"),
    consume(Broker.SQS, "sqs_listener", 0, "value"),
)
