from . import celery, eventbridge, kafka, nats, pubsub, rabbitmq, redis, sns, sqs

SINKS = (
    *celery.SINKS,
    *kafka.SINKS,
    *eventbridge.SINKS,
    *nats.SINKS,
    *pubsub.SINKS,
    *rabbitmq.SINKS,
    *redis.SINKS,
    *sns.SINKS,
    *sqs.SINKS,
)
