"""Broker calls, struct initializers and listener attributes in Tree-sitter."""

from __future__ import annotations

import posixpath
import re

from tree_sitter import Node

from ..database_schema.code import call_info, string_value, unwrap
from ..database_schema.trees import text, walk
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.constants import DYNAMIC_TARGET
from .arguments import Call, Value, normalized
from .facts import File, Name, Span
from .recognition import METHODS, bind_client, broker, record

_IDENTIFIERS = frozenset(
    {
        "identifier",
        "property_identifier",
        "shorthand_property_identifier",
        "member_expression",
        "member_access_expression",
        "selector_expression",
        "field_access",
        "scoped_identifier",
        "simple_identifier",
    }
)
_SEQUENCE = frozenset(
    {
        "array",
        "array_initializer",
        "element_value_array_initializer",
        "initializer_expression",
        "literal_value",
        "collection_expression",
    }
)
_PAIRS = frozenset(
    {"pair", "keyed_element", "assignment_expression", "element_value_pair"}
)
_ENV = frozenset({"getenv", "getenvvariable", "getenvironmentvariable", "lookupenv"})
_CONSTRUCTORS = frozenset(
    {
        "producerrecord",
        "message",
        "sendmessagerequest",
        "receivemessagerequest",
        "publishrequest",
        "puteventsrequest",
    }
)
_LISTENERS = frozenset({"kafkalistener", "rabbitlistener", "sqslistener"})
_GO_BROKER_STRUCT = frozenset(
    {
        "writer",
        "writerconfig",
        "reader",
        "readerconfig",
        "producermessage",
        "message",
    }
)
_REFERENCE = re.compile(r"^[\w$]+(?:\.[\w$]+)*$")
_ENV_MEMBER = re.compile(r"^process\.env\.([a-zA-Z_]\w*)$")


def span(node: Node) -> Span:
    start, end = node.start_point, node.end_point
    return Span(start.row + 1, start.column, end.row + 1, end.column)


def _unwrap(node: Node) -> Node:
    while (
        node.type
        in (
            "literal_element",
            "argument",
            "parenthesized_expression",
            "unary_expression",
            "expression_list",
            "await_expression",
            "as_expression",
        )
        and node.named_child_count == 1
    ):
        node = node.named_children[0]
    return node


def _field_name(key: Node) -> str:
    return string_value(key) or text(key).strip()


def _value(node: Node, depth: int = 0) -> Value:
    if depth > 12:
        return Value()
    node = _unwrap(node)
    if node.type in _IDENTIFIERS:
        path = text(node)
        if env := _ENV_MEMBER.fullmatch(path):
            return Value(Name(env=env[1]))
        return Value(Name(reference=path)) if _REFERENCE.fullmatch(path) else Value()
    if (
        node.type == "subscript_expression"
        and text(node.child_by_field_name("object")) == "process.env"
    ):
        key = node.child_by_field_name("index")
        return Value(Name(env=string_value(key))) if key else Value()
    if node.type == "composite_literal":
        if body := node.child_by_field_name("body"):
            return _value(body, depth + 1)
    if node.type in _SEQUENCE or node.type == "object":
        result = Value()
        for part in node.named_children:
            if part.type in _PAIRS:
                key = part.child_by_field_name("key") or part.child_by_field_name(
                    "left"
                )
                item = part.child_by_field_name("value") or part.child_by_field_name(
                    "right"
                )
                if key and item:
                    result.fields[normalized(_field_name(_unwrap(key)))] = _value(
                        item, depth + 1
                    )
            elif part.type == "shorthand_property_identifier":
                result.fields[normalized(text(part))] = _value(part, depth + 1)
            elif part.type != "comment":
                result.items.append(_value(part, depth + 1))
        return result
    if node.type in (
        "object_creation_expression",
        "implicit_object_creation_expression",
    ):
        if initializer := node.child_by_field_name("initializer"):
            return _value(initializer, depth + 1)
    if inner := call_info(node):
        method = normalized(inner.name.partition("<")[0])
        if method in _ENV and inner.args:
            return Value(Name(env=string_value(inner.args[0])))
        if (
            method == "of"
            and inner.receiver
            in ("TopicName", "SubscriptionName", "ProjectSubscriptionName")
            and len(inner.args) == 2
        ):
            project, item = (string_value(a) for a in inner.args)
            if project and item:
                kind = "topics" if inner.receiver == "TopicName" else "subscriptions"
                return Value(Name(f"projects/{project}/{kind}/{item}"))
            return Value()
        if method in ("of", "aslist", "singletonlist", "singleton", "setof", "listof"):
            return Value(items=[_value(a, depth + 1) for a in inner.args])
        if (
            method
            in (
                "producerrecord",
                "string",
                "tostring",
                "stringify",
                "getbytes",
                "bytes",
                "topic",
                "subscription",
            )
            and inner.args
        ):
            if method == "producerrecord":
                return Value(
                    fields={
                        "topic": _value(inner.args[0], depth + 1),
                        "value": _value(inner.args[-1], depth + 1),
                    }
                )
            return _value(inner.args[0], depth + 1)
        if inner.args and method in _CONSTRUCTORS:
            return _value(inner.args[0], depth + 1)
        if method == "build" or method in (
            "topicarn",
            "queueurl",
            "messagebody",
            "message",
            "entries",
            "source",
            "detailtype",
            "eventbusname",
        ):
            fields: dict[str, Value] = {}
            current: Node | None = node
            while current and (info := call_info(current)):
                if info.args:
                    fields[normalized(info.name)] = _value(info.args[0], depth + 1)
                current = current.child_by_field_name("object")
            return Value(fields=fields)
    literal = string_value(node)
    if DYNAMIC_TARGET in literal or "${" in literal:
        return Value()
    return Value(
        Name(literal, empty=not literal and text(node) in ('""', "''", "@T@@T@"))
    )


def _import(file: File, node: Node) -> None:
    source = node.child_by_field_name("source") or node.child_by_field_name("path")
    path = string_value(source) if source else text(node)
    if kind := broker(path):
        file.libraries.add(kind)
    if not source:
        return
    prefix = path
    if path.startswith("."):
        prefix = posixpath.normpath(posixpath.join(posixpath.dirname(file.path), path))
        if prefix.endswith((".ts", ".js", ".tsx", ".jsx")):
            prefix = posixpath.splitext(prefix)[0]
    prefix = prefix.replace("/", ".")
    for item in walk(node):
        if item.type == "import_specifier":
            name = text(item.child_by_field_name("name"))
            alias = text(item.child_by_field_name("alias")) or name
            file.imports[alias] = f"{prefix}.{name}"
        elif item.type == "namespace_import" and item.named_children:
            file.imports[text(item.named_children[-1])] = prefix


def _typed_client(file: File, node: Node) -> None:
    # Declarations distinguish template.send from an ordinary object's
    # send, and KStream.to from an arbitrary fluent API.
    kind = text(node.child_by_field_name("type")).partition("<")[0].split(".")[-1]
    if not kind:
        return
    if kind in ("KStream", "StreamsBuilder", "KTable"):
        if Broker.KAFKA not in file.libraries:
            return
        family = Broker.KAFKA
    elif kind in ("KafkaTemplate", "KafkaProducer", "KafkaConsumer"):
        family = Broker.KAFKA
    elif kind in ("RabbitTemplate", "AmqpTemplate"):
        family = Broker.RABBITMQ
    else:
        return
    for item in node.named_children if node.type != "formal_parameter" else (node,):
        if name := text(item.child_by_field_name("name")):
            file.clients[name] = family


def _assign(file: File, node: Node) -> None:
    key = node.child_by_field_name("name") or node.child_by_field_name("left")
    expr = node.child_by_field_name("value") or node.child_by_field_name("right")
    if node.type == "variable_declarator" and node.named_child_count > 1 and not expr:
        expr = node.named_children[-1]
    if not key or not expr:
        return
    name = text(_unwrap(key))
    if not name or not _REFERENCE.fullmatch(name):
        return
    expr = _unwrap(expr)
    if info := call_info(expr):
        bind_client(file, name, f"{info.receiver}.{info.name}")
        if normalized(info.name) in ("topic", "subscription") and info.args:
            file.handles[name] = _value(info.args[0]).name
        if info.name == "require" and info.args:
            bind_client(file, name, string_value(info.args[0]))
        if info.name == "build" and Broker.PUBSUB in file.libraries:
            owner = expr.child_by_field_name("object")
            builder = call_info(owner) if owner else None
            if (
                builder
                and builder.name == "newBuilder"
                and builder.receiver == "Publisher"
                and builder.args
            ):
                file.clients[name] = Broker.PUBSUB
                file.handles[name] = _value(builder.args[0]).name
    value = _value(expr)
    if value.items:
        file.sequences[name] = tuple(item.name for item in value.items)
    if value.name != Name():
        previous = file.constants.get(name, value.name)
        file.constants[name] = value.name if previous == value.name else Name()
    if expr.type == "object":
        for item in expr.named_children:
            if (
                item.type == "pair"
                and (key := item.child_by_field_name("key"))
                and (member := item.child_by_field_name("value"))
            ):
                file.constants[f"{name}.{_field_name(key)}"] = _value(member).name


def _annotation(file: File, node: Node) -> None:
    name = text(node.child_by_field_name("name")).rsplit(".", 1)[-1]
    if normalized(name) not in _LISTENERS:
        return
    args = node.child_by_field_name("arguments")
    target = node.parent
    while target and target.type not in ("method_declaration", "function_declaration"):
        target = target.parent
    if not args or not target:
        return
    handler = text(target.child_by_field_name("name"))
    call = Call("", name, span(node), handler=handler)
    for arg in args.named_children:
        key = arg.child_by_field_name("key")
        value = arg.child_by_field_name("value")
        if key and value:
            call.kwargs[normalized(text(key))] = _value(value)
        else:
            call.args.append(_value(unwrap(arg)))
    if "value" in call.kwargs:
        call.args.append(call.kwargs["value"])
    record(file, call)


def _struct(file: File, node: Node) -> None:
    kind = text(node.child_by_field_name("type"))
    receiver, _, name = kind.rpartition(".")
    if normalized(name) in _GO_BROKER_STRUCT and receiver:
        record(file, Call(receiver, name, span(node), [_value(node)]))


def read_tree(root: Node, file: File) -> None:
    for node in walk(root):
        if node.type in (
            "import_statement",
            "import_spec",
            "import_declaration",
            "using_directive",
        ):
            _import(file, node)
        elif node.type in (
            "variable_declarator",
            "var_spec",
            "const_spec",
            "short_var_declaration",
        ):
            _assign(file, node)
        elif node.type in (
            "field_declaration",
            "formal_parameter",
            "local_variable_declaration",
        ):
            _typed_client(file, node)
        elif node.type == "annotation":
            _annotation(file, node)
        elif node.type == "composite_literal":
            _struct(file, node)
        elif info := call_info(node):
            if (
                info.name == "newBuilder"
                and info.receiver == "Subscriber"
                and Broker.PUBSUB in file.libraries
                and len(info.args) >= 2
            ):
                record(
                    file,
                    Call(
                        "subscriber",
                        "subscribe",
                        span(node),
                        [_value(arg) for arg in info.args],
                    ),
                )
                continue
            if normalized(info.name) not in METHODS:
                continue
            args = [_value(arg) for arg in info.args]
            receiver = info.receiver
            if info.name in ("stream", "to"):
                receiver = receiver.split(".", 1)[0].strip()
                if file.clients.get(receiver) != Broker.KAFKA or not args:
                    continue
            record(file, Call(receiver, info.name, span(node), args))
