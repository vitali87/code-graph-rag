"""Redis streams and pub/sub."""

from .base import Broker, consume, publish

SINKS = (
    publish(Broker.REDIS_STREAM, "xadd", 0, "name", 1, "fields"),
    publish(Broker.REDIS, "publish", 0, "channel", 1, "message"),
    consume(Broker.REDIS_STREAM, "xreadgroup", 2, "streams"),
    consume(Broker.REDIS_STREAM, "xread", 0, "streams"),
    consume(Broker.REDIS, "subscribe", 0, "channel"),
)
