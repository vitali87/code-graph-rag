"""Broker calls, struct initializers and listener attributes in Tree-sitter."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Iterator

from tree_sitter import Node

from ..database_schema.code import FUNCTIONS, call_info, string_value, unwrap
from ..database_schema.code import Call as CallInfo
from ..database_schema.trees import text, walk
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.constants import DYNAMIC_TARGET
from .arguments import Call, Value, normalized
from .facts import MAX_NAME, File, Name, Span
from .recognition import METHODS, broker, library, record
from .scopes import Meaning, Scopes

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
_WRAPPED = frozenset(
    {
        "literal_element",
        "argument",
        "parenthesized_expression",
        "unary_expression",
        "expression_list",
        "await_expression",
        "as_expression",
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
_CREATIONS = frozenset(
    {"object_creation_expression", "implicit_object_creation_expression"}
)
_ENV = frozenset({"getenv", "getenvvariable", "getenvironmentvariable", "lookupenv"})
_TOPIC_OWNERS = {
    "TopicName": "topics",
    "SubscriptionName": "subscriptions",
    "ProjectSubscriptionName": "subscriptions",
}
_LISTS = frozenset({"of", "aslist", "singletonlist", "singleton", "setof", "listof"})
# A call of one of these stands for its first argument.
_ENCODERS = frozenset(
    {
        "string",
        "tostring",
        "stringify",
        "getbytes",
        "bytes",
        "topic",
        "subscription",
        "message",
        "sendmessagerequest",
        "receivemessagerequest",
        "publishrequest",
        "puteventsrequest",
    }
)
_BUILDER = frozenset(
    {
        "build",
        "topicarn",
        "queueurl",
        "messagebody",
        "message",
        "entries",
        "source",
        "detailtype",
        "eventbusname",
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
_TYPED_CLIENTS = {
    "KafkaTemplate": Broker.KAFKA,
    "KafkaProducer": Broker.KAFKA,
    "KafkaConsumer": Broker.KAFKA,
    "RabbitTemplate": Broker.RABBITMQ,
    "AmqpTemplate": Broker.RABBITMQ,
}
_KAFKA_STREAMS = frozenset({"KStream", "StreamsBuilder", "KTable"})
_REFERENCE = re.compile(r"^[\w$]+(?:\.[\w$]+)*$")
_ENV_MEMBER = re.compile(r"^process\.env\.([a-zA-Z_]\w*)$")
_MAX_DEPTH = 12

_IMPORTS = frozenset(
    {"import_statement", "import_spec", "import_declaration", "using_directive"}
)
_DECLARATORS = frozenset(
    {
        "variable_declarator",
        "var_spec",
        "const_spec",
        "short_var_declaration",
        "resource",
    }
)
_ASSIGNMENTS = frozenset(
    {
        "assignment_expression",
        "assignment_statement",
        "augmented_assignment_expression",
    }
)
# What a declaration or an import may be wrapped in at the top of its body.
_WRAPPERS = frozenset(
    {
        "ambient_declaration",
        "const_declaration",
        "export_statement",
        "field_declaration",
        "global_statement",
        "import_declaration",
        "import_spec_list",
        "lexical_declaration",
        "local_declaration_statement",
        "var_declaration",
        "var_spec_list",
        "variable_declaration",
    }
)
_TYPED = frozenset(
    {"field_declaration", "local_variable_declaration", "variable_declaration"}
)
# What may follow a declared name beside its value.
_NO_VALUE = frozenset({"bracketed_argument_list", "dimensions", "type_annotation"})
_MEMBERS = frozenset({"class_body", "declaration_list", "enum_body", "interface_body"})
_LOOPS = {
    "enhanced_for_statement": "name",
    "for_in_statement": "left",
    "foreach_statement": "left",
    "range_clause": "left",
}
_BLOCKS = frozenset(
    {
        "block",
        "catch_clause",
        "constructor_body",
        "do_statement",
        "enhanced_for_statement",
        "expression_switch_statement",
        "for_in_statement",
        "for_statement",
        "foreach_statement",
        "if_statement",
        "statement_block",
        "switch_body",
        "try_with_resources_statement",
        "type_switch_statement",
        "using_statement",
        "while_statement",
    }
)
_SCOPES = FUNCTIONS | _MEMBERS | _BLOCKS
# The names a parameter or a destructuring pattern binds.
_BINDERS = frozenset({"identifier", "shorthand_property_identifier_pattern"})
_BOUND_PART = {
    "assignment_pattern": "left",
    "object_assignment_pattern": "left",
    "pair_pattern": "value",
}


def span(node: Node) -> Span:
    start, end = node.start_point, node.end_point
    return Span(start.row + 1, start.column, end.row + 1, end.column)


def _unwrap(node: Node) -> Node:
    while node.type in _WRAPPED and node.named_child_count == 1:
        node = node.named_children[0]
    return node


def _field_name(key: Node) -> str:
    return string_value(key) or text(key).strip()


def _reference(node: Node) -> Value:
    if node.end_byte - node.start_byte > MAX_NAME:
        return Value()
    path = text(node)
    if env := _ENV_MEMBER.fullmatch(path):
        return Value(Name(env=env[1]))
    return Value(Name(reference=path)) if _REFERENCE.fullmatch(path) else Value()


def _entries(node: Node, depth: int) -> Value:
    """The items of a list, or the fields of an object or a struct."""
    result = Value()
    for part in node.named_children:
        if part.type in _PAIRS:
            key = part.child_by_field_name("key") or part.child_by_field_name("left")
            item = part.child_by_field_name("value") or part.child_by_field_name(
                "right"
            )
            if key and item:
                name = normalized(_field_name(_unwrap(key)))
                result.fields[name] = _value(item, depth + 1)
        elif part.type == "shorthand_property_identifier":
            result.fields[normalized(text(part))] = _value(part, depth + 1)
        elif part.type != "comment":
            result.items.append(_value(part, depth + 1))
    return result


def _literal(node: Node) -> Value:
    literal = string_value(node)
    if DYNAMIC_TARGET in literal or "${" in literal:
        return Value()
    empty = not literal and text(node) in ('""', "''", "``")
    return Value(Name(literal, empty=empty).bounded())


def _value(node: Node, depth: int = 0) -> Value:
    if depth > _MAX_DEPTH:
        return Value()
    node = _unwrap(node)
    if node.type in _IDENTIFIERS:
        return _reference(node)
    if node.type == "subscript_expression":
        key = node.child_by_field_name("index")
        owner = node.child_by_field_name("object")
        named = key and owner and text(owner) == "process.env"
        return Value(Name(env=string_value(key)).bounded()) if named else Value()
    if node.type == "composite_literal" and (body := node.child_by_field_name("body")):
        return _value(body, depth + 1)
    if node.type in _SEQUENCE or node.type == "object":
        return _entries(node, depth)
    if node.type in _CREATIONS and (
        initializer := node.child_by_field_name("initializer")
    ):
        return _value(initializer, depth + 1)
    if (inner := call_info(node)) and (value := _called(node, inner, depth)):
        return value
    return _literal(node)


def _called(node: Node, call: CallInfo, depth: int) -> Value | None:
    """What a call that names, encodes or builds its arguments stands for."""
    method = normalized(call.name.partition("<")[0])
    if method in _ENV and call.args:
        return Value(Name(env=string_value(call.args[0])).bounded())
    if method == "of" and call.receiver in _TOPIC_OWNERS and len(call.args) == 2:
        project, item = (string_value(arg) for arg in call.args)
        path = f"projects/{project}/{_TOPIC_OWNERS[call.receiver]}/{item}"
        return Value(Name(path).bounded()) if project and item else Value()
    if method in _LISTS:
        return Value(items=[_value(arg, depth + 1) for arg in call.args])
    if method == "producerrecord" and call.args:
        topic, value = (_value(call.args[i], depth + 1) for i in (0, -1))
        return Value(fields={"topic": topic, "value": value})
    if method in _ENCODERS and call.args:
        return _value(call.args[0], depth + 1)
    return _built(node, depth) if method in _BUILDER else None


def _built(node: Node, depth: int) -> Value:
    """The fields a chain of builder calls sets."""
    fields: dict[str, Value] = {}
    current: Node | None = node
    while current and (info := call_info(current)):
        if info.args:
            fields[normalized(info.name)] = _value(info.args[0], depth + 1)
        current = current.child_by_field_name("object")
    return Value(fields=fields)


def _bound(node: Node) -> Iterator[str]:
    """The variables a declared name or a destructuring pattern stands for."""
    pending = [node]
    while pending:
        part = pending.pop()
        if part.type in _BINDERS:
            yield text(part)
        elif field := _BOUND_PART.get(part.type):
            if inner := part.child_by_field_name(field):
                pending.append(inner)
        else:
            pending.extend(reversed(part.named_children))


def _parameters(fn: Node) -> Iterator[tuple[str, Node | None]]:
    """Each parameter of a function with its declared type."""
    groups = [
        fn.child_by_field_name(field)
        for field in ("receiver", "parameters", "parameter")
    ]
    for group in filter(None, groups):
        for param in [group] if group.type in _BINDERS else group.named_children:
            names = param.children_by_field_name("name") or [
                param.child_by_field_name("pattern") or param
            ]
            kind = param.child_by_field_name("type")
            for name in names:
                yield from ((bound, kind) for bound in _bound(name))


def _declared(node: Node) -> tuple[list[Node], Node | None]:
    """The names a declaration gives, and the expression they are given."""
    names = node.children_by_field_name("name")
    if left := node.child_by_field_name("left"):
        names = left.named_children
    expr = node.child_by_field_name("value") or node.child_by_field_name("right")
    if node.type == "variable_declarator" and not expr:
        # C# writes the value with no field name.
        last = node.named_children[-1]
        expr = None if last in names or last.type in _NO_VALUE else last
    return names, expr


def _declared_type(node: Node) -> Node | None:
    kind = node.child_by_field_name("type")
    if not kind and node.parent and node.parent.type in _TYPED:
        return node.parent.child_by_field_name("type")
    return kind


class _Reader:
    def __init__(self, file: File) -> None:
        self.file = file
        self.scopes = Scopes(file)
        self.visits: dict[str, Callable[[Node], None]] = {
            **dict.fromkeys(_DECLARATORS, self._declare),
            **dict.fromkeys(_ASSIGNMENTS, self._assign),
            **dict.fromkeys(_LOOPS, self._loop),
            "annotation": self._annotation,
            "composite_literal": self._struct,
        }

    def read(self, root: Node) -> None:
        self._ahead(root)
        pending: list[Node | None] = [root]
        while pending:
            node = pending.pop()
            if node is None:
                self.scopes.leave()
                continue
            if node.type in _SCOPES:
                self._enter(node)
                pending.append(None)
            if visit := self.visits.get(node.type):
                visit(node)
            elif info := call_info(node):
                self._call(node, info)
            pending.extend(reversed(node.named_children))

    def _enter(self, node: Node) -> None:
        self.scopes.enter(member=node.type in _MEMBERS)
        if self.scopes.member:
            self._ahead(node)
        elif node.type in FUNCTIONS:
            for name, kind in _parameters(node):
                self.scopes.declare(name, Meaning(client=self._family(kind)))

    def _ahead(self, body: Node) -> None:
        """Read the imports, constants and fields of a module or a class,
        which its functions see wherever they are declared."""
        pending = list(reversed(body.named_children))
        while pending:
            node = pending.pop()
            if node.type in _IMPORTS:
                self._import(node)
            if node.type in _DECLARATORS:
                self._variables(node)
            elif node.type in _WRAPPERS:
                pending.extend(reversed(node.named_children))

    def _import(self, node: Node) -> None:
        source = node.child_by_field_name("source") or node.child_by_field_name("path")
        path = string_value(source) if source else text(node)
        if kind := broker(path):
            self.scopes.add_library(kind)
        if not source:
            return
        prefix = path
        if path.startswith("."):
            prefix = posixpath.normpath(
                posixpath.join(posixpath.dirname(self.file.path), path)
            )
            if prefix.endswith((".ts", ".js", ".tsx", ".jsx")):
                prefix = posixpath.splitext(prefix)[0]
        prefix = prefix.replace("/", ".")
        for item in walk(node):
            if item.type == "import_specifier":
                name = text(item.child_by_field_name("name"))
                alias = text(item.child_by_field_name("alias")) or name
                self.file.imports[alias] = f"{prefix}.{name}"
            elif item.type == "namespace_import" and item.named_children:
                self.file.imports[text(item.named_children[-1])] = prefix

    def _family(self, kind: Node | None) -> Broker | None:
        """The broker of a declared type, which tells `template.send` from an
        ordinary object's `send`, and `KStream.to` from any fluent call."""
        name = text(kind).strip(": *?").partition("<")[0].rpartition(".")[2]
        if name in _KAFKA_STREAMS:
            return Broker.KAFKA if self.scopes.uses(Broker.KAFKA) else None
        return _TYPED_CLIENTS.get(name)

    def _declare(self, node: Node) -> None:
        # `_ahead` has read those of a module or a class.
        if not self.scopes.member:
            self._variables(node)

    def _variables(self, node: Node) -> None:
        names, expr = _declared(node)
        client = self._family(_declared_type(node))
        for name, given in zip(names, self._given(names, expr), strict=True):
            meaning = given or Meaning()
            meaning.client = meaning.client or client
            if name.type in _BINDERS:
                self.scopes.declare(text(name), meaning, given=given is not None)
            else:
                for bound in _bound(name):
                    self.scopes.declare(bound)

    def _given(self, names: list[Node], expr: Node | None) -> list[Meaning | None]:
        """What each of the declared names is given."""
        if expr is None:
            return [None] * len(names)
        values = expr.named_children if expr.type == "expression_list" else [expr]
        given: list[Meaning | None] = [Meaning() for _ in names]
        if len(values) == len(names):
            given = [self._meaning(value) for value in values]
        elif names and values:
            # `client, err := pubsub.NewClient(ctx)`
            given[0] = self._meaning(values[0])
        return given

    def _meaning(self, node: Node) -> Meaning:
        expr = _unwrap(node)
        if expr.type in FUNCTIONS:
            return Meaning(value=None)
        value = _value(expr)
        meaning = Meaning(value.name, items=tuple(item.name for item in value.items))
        if expr.type == "object":
            for item in expr.named_children:
                key = item.child_by_field_name("key")
                member = item.child_by_field_name("value")
                if item.type == "pair" and key and member:
                    meaning.fields[_field_name(key)] = _value(member).name
        if info := call_info(expr):
            self._constructed(meaning, expr, info)
        return meaning

    def _constructed(self, meaning: Meaning, node: Node, call: CallInfo) -> None:
        """Note the client or the topic object that a call returns."""
        path = f"{call.receiver}.{call.name}"
        if call.name == "require" and call.args:
            path = string_value(call.args[0])
        meaning.client = library(self.scopes, path)
        if normalized(call.name) in ("topic", "subscription") and call.args:
            meaning.handle = _value(call.args[0]).name
        if call.name == "build" and self.scopes.uses(Broker.PUBSUB):
            owner = node.child_by_field_name("object")
            builder = call_info(owner) if owner else None
            if builder and builder.args and _creates(builder, "Publisher"):
                meaning.client = Broker.PUBSUB
                meaning.handle = _value(builder.args[0]).name

    def _assign(self, node: Node) -> None:
        # In an initializer the left side is a field, not a variable.
        if node.parent and node.parent.type in _SEQUENCE:
            return
        left = node.child_by_field_name("left")
        if not left:
            return
        names = left.named_children if left.type == "expression_list" else [left]
        plain = text(node.child_by_field_name("operator")) in ("", "=")
        right = node.child_by_field_name("right") if plain else None
        for name, given in zip(names, self._given(names, right), strict=True):
            if name.type == "identifier":
                self.scopes.assign(text(name), given or Meaning(), inherited=False)

    def _loop(self, node: Node) -> None:
        if name := node.child_by_field_name(_LOOPS[node.type]):
            for bound in _bound(name):
                self.scopes.declare(bound)

    def _annotation(self, node: Node) -> None:
        name = text(node.child_by_field_name("name")).rpartition(".")[2]
        if normalized(name) not in _LISTENERS:
            return
        args = node.child_by_field_name("arguments")
        target = node.parent
        while target and target.type not in (
            "method_declaration",
            "function_declaration",
        ):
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
        record(self.scopes, call)

    def _struct(self, node: Node) -> None:
        kind = text(node.child_by_field_name("type"))
        receiver, _, name = kind.rpartition(".")
        if normalized(name) in _GO_BROKER_STRUCT and receiver:
            record(self.scopes, Call(receiver, name, span(node), [_value(node)]))

    def _call(self, node: Node, info: CallInfo) -> None:
        receiver, method = info.receiver, info.name
        if (
            _creates(info, "Subscriber")
            and self.scopes.uses(Broker.PUBSUB)
            and len(info.args) >= 2
        ):
            receiver, method = "subscriber", "subscribe"
        elif normalized(method) not in METHODS:
            return
        elif method in ("stream", "to"):
            receiver = receiver.partition(".")[0].strip()
            if self.scopes.client(receiver) != Broker.KAFKA or not info.args:
                return
        args = [_value(arg) for arg in info.args]
        record(self.scopes, Call(receiver, method, span(node), args))


def _creates(call: CallInfo, owner: str) -> bool:
    return call.name == "newBuilder" and call.receiver == owner


def read_tree(root: Node, file: File) -> None:
    _Reader(file).read(root)
