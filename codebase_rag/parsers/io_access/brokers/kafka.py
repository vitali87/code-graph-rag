"""kafka-python, confluent, aiokafka, Faust, KafkaJS, Sarama and JVM clients."""

from .base import Broker, consume, publish

_K = Broker.KAFKA
SINKS = (
    publish(_K, "produce", key="topic", payload_kw="value"),
    publish(_K, "produce_async", key="topic"),
    publish(_K, "send", key="topic", payload_kw="value"),
    publish(_K, "send_and_wait", key="topic", payload_kw="value"),
    publish(_K, "producer_message", key="topic", payload_kw="value"),
    publish(_K, "writer", key="topic"),
    publish(_K, "writer_config", key="topic"),
    publish(_K, "message", key="topic", payload_kw="value"),
    publish(_K, "to", payload=None),
    consume(_K, "stream"),
    consume(_K, "subscribe", key="topics"),
    consume(_K, "subscribe_topics", key="topics"),
    consume(_K, "agent", key="topic"),
    consume(_K, "kafka_listener", key="topics"),
    consume(_K, "kafka_consumer"),
    consume(_K, "aio_kafka_consumer"),
    consume(_K, "reader", key="topic"),
    consume(_K, "reader_config", key="topic"),
)
