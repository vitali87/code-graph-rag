"""SNS topics from an ARN or topic name."""

from .base import Broker, publish

SINKS = (publish(Broker.SNS, "publish", 0, "TopicArn", 1, "Message"),)
