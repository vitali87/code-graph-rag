"""EventBridge entries are addressed to a bus, source and detail type."""

from .base import Broker, publish

SINKS = (publish(Broker.EVENTBRIDGE, "put_events", 0, "Entries", 0, "Entries"),)
