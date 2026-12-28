---
description: "Find publishers and consumers across projects, trace message payloads and check for unmatched topics."
---

# Messaging

Before changing an order event, check which handlers consume it. Index the
producer and the workers in one graph with `+io`. The order of the runs does
not matter.

```bash
cgr start --repo-path billing --project-name billing --update-graph --capture +io
cgr start --repo-path mail --project-name mail --update-graph --capture +io
cgr topics -p billing
cgr topics -p billing --impact kafka::orders
```

If `billing` sends two records to `orders` from different call sites and
`mail` subscribes once, the report counts two sites and one registration.

```text
TOPIC          PUBLISHERS   CONSUMERS  STATUS
kafka::orders  billing (2)  mail (1)   matched
```

`--impact` lists the publisher, topic and receiving handler, once for each
pair of a sending site and a subscription, with the file and line of both.
Each delivery counts as one async hop. A report stops at 10,000 deliveries
and says so. When the handler calls a helper that republishes
the message, the walk follows local `CALLS` edges to find the next delivery.
The walk reports possible dependencies. It cannot prove that a given record
passes a filter or that the worker runs in production.

## Find unmatched destinations

```bash
cgr topics -p billing --dead --json
cgr topics -p mail --dead
cgr dead-code -p mail
```

`--dead` selects topics with **no consumers indexed** or **no publishers
indexed**. Check the other services' capture settings before removing code.
A consumer with a matching publisher is a dead-code root. An unmatched
consumer can still be reached through calls or another entry point.

A project's report starts with destinations used in that project. Counts
include matching sites in other indexed projects. The JSON fields
`publishers` and `consumers` map project names to counts. A site is identified
by path, line and column. Repeating a call at runtime does not change its
count. A Kafka topic and an SNS topic called `orders` have different identities.
Use `broker::name` when a bare name is ambiguous.

## What the index recognizes

Install the grammars for the languages in use. Kotlin uses the optional
structural parser. Topic names can be literals or constants. An imported
name must lead to a unique declaration, and a local variable hides a constant
of the same name. The graph keeps unresolved names as
`<dynamic>`, excludes them from matching and `--dead`, and links environment
lookups to the `ENV` key without reading its value.

| Broker | Examples of recognized sites |
|---|---|
| Kafka | Python producer calls and Faust agents, Spring templates and listeners, Kafka Streams, Go writer and reader configs, KafkaJS objects, Confluent.Kafka in C# |
| Celery | `@app.task`, `@shared_task`, `send_task`, `delay` and `apply_async` on known tasks. A task without an explicit name uses its module and function name. |
| RabbitMQ | Pika publish and consume calls, Spring AMQP listeners, amqplib, Go and explicit queue bindings |
| SNS and SQS | Topic ARNs, queue URLs, SDK command objects and Lambda event sources |
| EventBridge | One identity per entry, combining bus, source and detail type. The default bus is `default`. |
| Pub/Sub | Topic and subscription names or paths, including Java publisher and subscriber builders. Declare their relationship when the names differ. |
| NATS | Subject publishes, subscriptions and queue subscriptions |
| Redis | Channel publish and subscribe calls as `redis::name`, and stream writes and reads as `redis-stream::name`: a subscription does not receive what is added to a stream of the same name |

When a client registers a named callback, its function is the consumer.
A polling client without a visible callback points at the registration
site. Custom wrappers, runtime names, generated clients and external
subscriptions can leave the picture incomplete.

## Connect queues and topics

RabbitMQ publishes to `rabbitmq::exchange::routing_key`. A binding joins
the queue to each matching destination. A star matches one dot-separated
word and a hash matches zero or more, following
[RabbitMQ topic exchange rules](https://www.rabbitmq.com/tutorials/tutorial-five-python).
A send on the empty exchange uses the queue name directly.

For an explicit mapping put `topics.yaml` at the project root. To share
bindings across a named workspace, put the same file at
`$CGR_HOME/workspaces/<workspace>/topics.yaml`.

```yaml
bindings:
  - from: sns::orders
    to: sqs::emails
  - from: pubsub::projects/store/topics/orders
    to: pubsub::projects/store/subscriptions/analytics
```

Use the names printed by `cgr topics`. In the graph the queue or subscription
`RESOLVES_TO` its source. Removing the binding and re-indexing retracts the
link. Both sides need a live site.

Use `--capture +deployment,+io` to read Serverless and SAM function events,
CloudFormation SNS subscriptions and literal EventBridge rules. A handler
such as `worker.take` must resolve to a function in the indexed source.
The reader handles simple resource references and finite lists of
[EventBridge entry fields](https://docs.aws.amazon.com/eventbridge/latest/APIReference/API_PutEventsRequestEntry.html).
It does not evaluate templates or infer arbitrary event patterns. Run
`cgr topology -p infra` to see async paths between uniquely mapped services.

For SQS, a standard [queue URL](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-queue-message-identifiers.html)
and a [queue ARN](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonsqs.html)
can identify the same destination. The index checks the partition, region,
account and queue name. A bare name alone does not identify a URL.

For Java Pub/Sub, the index follows [publisher](https://docs.cloud.google.com/pubsub/docs/samples/pubsub-publish-with-error-handler)
and [subscriber](https://docs.cloud.google.com/pubsub/docs/samples/pubsub-subscriber-async-pull)
builders with literal project and destination names. Use the full paths
when writing the binding.

## Query handlers and payloads

The [MCP server](mcp-server.md) exposes three read-only tools.

```text
topics(project="billing")
topic_consumers(project="billing", topic="kafka::orders")
topic_publishers(project="mail", topic="kafka::orders")
```

Use `flow_verdict` for a value-flow question. For example, start at
`resource::ENV::ORDER` and ask whether its value reaches the task handler.
A sender's payload can carry taint to a topic. A known callback receives
the message as an argument. A trace continues to a sink only when the
parameter summary shows that the incoming value can reach that sink.
Address arguments alone do not supply the payload. A Celery task gets its
arguments one by one, so a value sent as the second argument reaches only the
second parameter. The result includes
`async_hops` when a path crosses a broker. Parameter and callback coverage
depends on the frontend. Check `gaps` before interpreting a missing path.
