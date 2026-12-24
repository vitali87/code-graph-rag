"""Python task registrations, imports and static broker arguments."""

from __future__ import annotations

import ast
from dataclasses import replace

from ..parsers.io_access.brokers import celery
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.registry import TOPIC_SINKS
from .arguments import Call, Value, normalized
from .facts import CONSUME, PUBLISH, File, Name, Site, Span
from .recognition import METHODS, _payload, bind_client, record

_CELERY = {s.sink.callee: s for s in TOPIC_SINKS if s.broker == Broker.CELERY}


def _path(node: ast.AST | None) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    return ".".join((node.id, *reversed(parts)))


def _span(node: ast.expr) -> Span:
    return Span(
        node.lineno,
        node.col_offset,
        node.end_lineno or node.lineno,
        node.end_col_offset or node.col_offset,
    )


def _arg(call: ast.Call, pos: int | None, key: str | None) -> ast.expr | None:
    if key:
        for kw in call.keywords:
            if kw.arg == key:
                return kw.value
    return call.args[pos] if pos is not None and pos < len(call.args) else None


def _literal(node: ast.AST | None) -> str:
    return (
        node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        else ""
    )


def _name(node: ast.AST | None) -> Name:
    if isinstance(node, ast.Call) and _path(node.func) in (
        "os.getenv",
        "os.environ.get",
        "getenv",
    ):
        return Name(env=_literal(_arg(node, 0, "key")))
    if isinstance(node, ast.Subscript) and _path(node.value) == "os.environ":
        return Name(env=_literal(node.slice))
    return Name(
        _literal(node),
        _path(node),
        empty=isinstance(node, ast.Constant) and node.value == "",
    )


def _value(node: ast.expr, depth: int = 0) -> Value:
    if depth > 12:
        return Value()
    if isinstance(node, ast.Call):
        key = _path(node.func).rsplit(".", 1)[-1]
        if key in ("topic", "Topic", "Subscription", "subscription"):
            if arg := _arg(node, 0, "name"):
                return _value(arg, depth + 1)
        if key in ("topic_path", "subscription_path") and len(node.args) == 2:
            project, item = map(_literal, node.args)
            if project and item:
                kind = key.removesuffix("_path") + "s"
                return Value(Name(f"projects/{project}/{kind}/{item}"))
        if key in ("dumps", "encode", "str", "bytes") and node.args:
            return _value(node.args[0], depth + 1)
        if key == "encode" and isinstance(node.func, ast.Attribute):
            return _value(node.func.value, depth + 1)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return Value(items=[_value(item, depth + 1) for item in node.elts])
    if isinstance(node, ast.Dict):
        return Value(
            fields={
                normalized(_literal(k)): _value(v, depth + 1)
                for k, v in zip(node.keys, node.values, strict=True)
            }
        )
    return Value(name=_name(node))


def _client(file: File, key: str, node: ast.expr | None) -> Name:
    if isinstance(node, ast.Await):
        node = node.value
    if isinstance(node, ast.Call):
        path = _path(node.func)
        method = path.rsplit(".", 1)[-1]
        typename = (
            _literal(_arg(node, 0, "service_name"))
            if method in ("client", "resource")
            else path
        )
        bind_client(file, key, typename)
        if method == "pubsub" and path.partition(".")[0] in file.clients:
            file.clients[key] = file.clients[path.partition(".")[0]]
        if method in ("declare_exchange", "get_exchange", "declare_queue", "get_queue"):
            file.clients[key] = Broker.RABBITMQ
            file.handles[key] = _name(_arg(node, 0, "name"))
        if method in ("topic", "topic_path", "subscription_path", "subscription"):
            name = _value(node).name
            file.handles[key] = name
            return name
    return _name(node)


def _imports(file: File, node: ast.Import | ast.ImportFrom) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            key = alias.name.partition(".")[0]
            file.imports[alias.asname or key] = alias.name if alias.asname else key
        return
    base = file.module.split(".")[: -node.level] if node.level else []
    prefix = ".".join([*base, *([node.module] if node.module else [])])
    for alias in node.names:
        file.imports[alias.asname or alias.name] = (
            f"{prefix}.{alias.name}" if prefix else alias.name
        )


def _register(file: File, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
    for decorator in fn.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        path = file.expand(_path(call.func if call else decorator))
        if call and path.endswith(".agent"):
            record(
                file,
                Call(
                    path.rpartition(".")[0],
                    "agent",
                    _span(decorator),
                    [_value(arg) for arg in call.args],
                    handler=fn.name,
                ),
            )
            continue
        if not celery.registrar(
            path, client=file.clients.get(path.rpartition(".")[0]) == Broker.CELERY
        ):
            continue
        explicit = _arg(call, None, "name") if call else None
        topic = _name(explicit) if explicit else Name(f"{file.module}.{fn.name}")
        file.tasks[fn.name] = topic
        file.sites.append(
            Site(
                CONSUME,
                Broker.CELERY,
                topic,
                _span(decorator),
                handler=fn.name,
                parameter=int(
                    bool(
                        call
                        and any(
                            kw.arg == "bind"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                            for kw in call.keywords
                        )
                    )
                ),
            )
        )


def _assign(file: File, key: str, node: ast.expr | None) -> None:
    file.constants[key] = _client(file, key, node)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        file.sequences[key] = tuple(_name(n) for n in node.elts)


def _calls(tree: ast.Module, file: File) -> None:
    # Handles such as local Redis subscriptions must not leak across functions.
    stack: list[tuple[ast.AST, File]] = [(tree, file)]
    while stack:
        node, scope = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = replace(
                scope,
                clients=scope.clients.copy(),
                handles=scope.handles.copy(),
                libraries=scope.libraries.copy(),
            )
            for param in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ):
                scope.clients.pop(param.arg, None)
                scope.handles.pop(param.arg, None)
        elif scope is not file and isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            ):
                if isinstance(target, ast.Name):
                    scope.clients.pop(target.id, None)
                    scope.handles.pop(target.id, None)
                    _client(scope, target.id, node.value)
        elif isinstance(node, ast.Call):
            _call(scope, node)
        stack.extend(
            (child, scope) for child in reversed(list(ast.iter_child_nodes(node)))
        )


def _call(file: File, call: ast.Call) -> None:
    receiver, _, method = _path(call.func).rpartition(".")
    if (
        method == "bind"
        and receiver in file.handles
        and file.clients.get(receiver) == Broker.RABBITMQ
    ):
        exchange = _name(_arg(call, 0, "exchange"))
        route = _name(_arg(call, 1, "routing_key"))
        file.routes.append(
            (
                file.handles[receiver],
                file.handles.get(exchange.reference, exchange),
                route,
            )
        )
        return
    if normalized(method) not in METHODS or method == "agent":
        return
    if descriptor := _CELERY.get(method):
        sink = descriptor.sink
        topic = _name(_arg(call, sink.target_arg, sink.target_kw))
        task = receiver if sink.target_arg is None else ""
        arg = _arg(call, descriptor.payload, descriptor.payload_kw)
        if task or sink.target_arg is not None:
            file.sites.append(
                Site(
                    PUBLISH,
                    Broker.CELERY,
                    topic,
                    _span(call),
                    task=task,
                    channels=("*",)
                    if method == "delay"
                    else (f"arg:{descriptor.payload}", "kw:args", "kw:kwargs"),
                    payload=_payload(_value(arg)) if arg else (),
                )
            )
        return
    kwargs = {normalized(kw.arg): _value(kw.value) for kw in call.keywords if kw.arg}
    args = [_value(arg) for arg in call.args]
    if method in ("xread", "xreadgroup"):
        if streams := _arg(call, 2 if method == "xreadgroup" else 0, "streams"):
            if isinstance(streams, ast.Dict):
                kwargs["streams"] = Value(items=[_value(k) for k in streams.keys if k])
    for value in (*args, *kwargs.values()):
        if value.name.reference in file.handles:
            value.name = file.handles[value.name.reference]
    record(file, Call(receiver, method, _span(call), args, kwargs))


def read_python(data: bytes, file: File) -> None:
    try:
        tree = ast.parse(data)
    except (SyntaxError, ValueError, RecursionError):
        return
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _imports(file, node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    _assign(file, target.id, node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            _assign(file, node.target.id, node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _register(file, node)
        elif isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for attr in stmt.targets:
                        if isinstance(attr, ast.Name):
                            file.constants[f"{node.name}.{attr.id}"] = _name(stmt.value)
    for key, path in file.imports.items():
        bind_client(file, key, path)
    _calls(tree, file)
