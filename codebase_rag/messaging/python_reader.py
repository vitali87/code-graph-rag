"""Python task registrations, imports and static broker arguments."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator, Sequence
from enum import Enum, auto

from ..parsers.io_access.brokers import celery
from ..parsers.io_access.brokers.base import Broker
from ..parsers.io_access.registry import TOPIC_SINKS
from .arguments import Call, Value, normalized
from .constants import CONSUME, PUBLISH
from .facts import File, Name, Site, Span, TaskArguments
from .recognition import METHODS, library, payload_names, record
from .scopes import Meaning, Scopes

_CELERY = {s.sink.callee: s for s in TOPIC_SINKS if s.broker == Broker.CELERY}
_ENVIRONMENT = frozenset({"os.getenv", "os.environ.get", "getenv"})
_TOPIC_CALLS = frozenset({"topic", "Topic", "Subscription", "subscription"})
_TOPIC_PATHS = {"topic_path": "topics", "subscription_path": "subscriptions"}
_ENCODERS = frozenset({"dumps", "encode", "str", "bytes"})
_OBJECTS = _TOPIC_PATHS.keys() | {"topic", "subscription"}
_DECLARATIONS = frozenset(
    {"declare_exchange", "get_exchange", "declare_queue", "get_queue"}
)
_MAX_DEPTH = 12

type _Function = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_OWN_SCOPE = (*_FUNCTIONS, *_COMPREHENSIONS)
_CAPTURES = (ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.MatchMapping)
_SEQUENCES = (ast.List, ast.Tuple, ast.Set)
# The bodies of these may not run, or may run more than once.
_BRANCHES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.TryStar,
    ast.ExceptHandler,
    ast.match_case,
)
_ASSIGNMENTS = (
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.NamedExpr,
    ast.withitem,
)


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
    if isinstance(node, ast.Call) and _path(node.func) in _ENVIRONMENT:
        return Name(env=_literal(_arg(node, 0, "key"))).bounded()
    if isinstance(node, ast.Subscript) and _path(node.value) == "os.environ":
        return Name(env=_literal(node.slice)).bounded()
    return Name(
        _literal(node),
        _path(node),
        empty=isinstance(node, ast.Constant) and node.value == "",
    ).bounded()


def _wrapped(node: ast.Call, depth: int) -> Value | None:
    """What a call that only names or encodes its argument stands for."""
    key = _path(node.func).rpartition(".")[2]
    if key in _TOPIC_CALLS and (arg := _arg(node, 0, "name")):
        return _value(arg, depth + 1)
    if key in _TOPIC_PATHS and len(node.args) == 2:
        project, item = map(_literal, node.args)
        if project and item:
            path = f"projects/{project}/{_TOPIC_PATHS[key]}/{item}"
            return Value(Name(path).bounded())
    if key in _ENCODERS and node.args:
        return _value(node.args[0], depth + 1)
    if key == "encode" and isinstance(node.func, ast.Attribute):
        return _value(node.func.value, depth + 1)
    return None


def _value(node: ast.expr, depth: int = 0) -> Value:
    if depth > _MAX_DEPTH:
        return Value()
    if isinstance(node, ast.Call) and (value := _wrapped(node, depth)):
        return value
    if isinstance(node, _SEQUENCES):
        return Value(items=[_value(item, depth + 1) for item in node.elts])
    if isinstance(node, ast.Dict):
        return Value(
            fields={
                normalized(_literal(k)): _value(v, depth + 1)
                for k, v in zip(node.keys, node.values, strict=True)
            }
        )
    return Value(name=_name(node))


def _class_constants(node: ast.ClassDef) -> Iterator[tuple[str, Name]]:
    for stmt in node.body:
        if isinstance(stmt, ast.Assign):
            value = _name(stmt.value)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    yield target.id, value


def _imported(
    file: File, node: ast.Import | ast.ImportFrom
) -> Iterator[tuple[str, str]]:
    """The names an import gives, each with the path it stands for."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            key = alias.name.partition(".")[0]
            yield alias.asname or key, alias.name if alias.asname else key
        return
    base = file.module.split(".")[: -node.level] if node.level else []
    prefix = ".".join([*base, *([node.module] if node.module else [])])
    for alias in node.names:
        path = f"{prefix}.{alias.name}" if prefix else alias.name
        yield alias.asname or alias.name, path


def _parameters(fn: _Function) -> Iterator[str]:
    args = fn.args
    for param in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        yield param.arg
    for param in (args.vararg, args.kwarg):
        if param:
            yield param.arg


def _stored(node: ast.AST) -> str:
    """The name a node binds, if it binds one."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        return node.id
    if isinstance(node, ast.MatchMapping):
        return node.rest or ""
    return (node.name or "") if isinstance(node, _CAPTURES) else ""


def _targets(nodes: Iterable[ast.AST]) -> Iterator[str]:
    for node in nodes:
        for part in ast.walk(node):
            if name := _stored(part):
                yield name


def _locals(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """The variables an assignment anywhere in the function makes its own."""
    names: set[str] = set()
    shared: set[str] = set()
    pending: list[ast.AST] = list(fn.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (*_OWN_SCOPE, ast.ClassDef)):
            continue
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            shared.update(node.names)
        elif name := _stored(node):
            names.add(name)
        pending.extend(ast.iter_child_nodes(node))
    return names - shared


class _Mark(Enum):
    ENTER = auto()
    CLASS = auto()
    LEAVE = auto()


# A node to read, a block's edge, or a node whose parts have been read.
type _Step = ast.AST | _Mark | tuple[ast.AST]


def _steps(node: ast.AST) -> Iterator[_Step]:
    """The parts of a node, each body that may be skipped as a block."""
    for name, value in ast.iter_fields(node):
        if isinstance(value, ast.AST):
            yield value
        elif isinstance(value, list):
            block = isinstance(node, _BRANCHES) and name in ("body", "orelse")
            if block:
                yield _Mark.ENTER
            yield from (part for part in value if isinstance(part, ast.AST))
            if block:
                yield _Mark.LEAVE


def _outside(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return list(node.decorator_list)
    return []


class _Reader:
    def __init__(self, file: File) -> None:
        self.file = file
        self.scopes = Scopes(file)
        # The functions and classes of the module.
        self.defined: set[str] = set()
        # The statements read ahead of the walk, by id.
        self.done: set[int] = set()
        # Per open block, whether it belongs to a class body, whose names
        # the methods do not see.
        self.classes = [False]

    def read(self, tree: ast.Module) -> None:
        # A function runs once the module is loaded, so it sees all of these.
        for node in tree.body:
            self._module(node)
        pending: list[_Step] = list(reversed(list(_steps(tree))))
        while pending:
            step = pending.pop()
            if isinstance(step, _Mark):
                self._edge(step)
            elif isinstance(step, tuple):
                self._finish(step[0])
            else:
                pending.extend(reversed(list(self._visit(step))))

    def _edge(self, mark: _Mark) -> None:
        if mark is _Mark.LEAVE:
            self.classes.pop()
            self.scopes.leave()
            return
        self.classes.append(mark is _Mark.CLASS or self.classes[-1])
        self.scopes.enter()

    def _finish(self, node: ast.AST) -> None:
        if isinstance(node, _OWN_SCOPE):
            self.classes.append(False)
            self.scopes.enter()
            self._open(node)
        else:
            self._bind(node)

    def _module(self, node: ast.stmt) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self.done.add(id(node))
            for name, path in _imported(self.file, node):
                self.file.imports[name] = path
                library(self.scopes, path)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            self.done.add(id(node))
            self._bind(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.defined.add(node.name)
            self._register(node)
        elif isinstance(node, ast.ClassDef):
            self.defined.add(node.name)
            for name, value in _class_constants(node):
                self.file.constants[f"{node.name}.{name}"] = value

    def _visit(self, node: ast.AST) -> Iterator[_Step]:
        """Read a node and say what to read next."""
        if isinstance(node, _OWN_SCOPE):
            # Decorators and defaults run outside the function.
            outside = _outside(node)
            yield from outside
            yield (node,)
            known = set(map(id, outside))
            yield from (step for step in _steps(node) if id(step) not in known)
            yield _Mark.LEAVE
            return
        if isinstance(node, ast.ClassDef):
            yield _Mark.CLASS
            yield from _steps(node)
            yield _Mark.LEAVE
            return
        if isinstance(node, ast.Call):
            self._call(node)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            self._forget(_targets((node.target,)))
        elif isinstance(node, _CAPTURES):
            self._forget(filter(None, (_stored(node),)))
        elif id(node) not in self.done:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._import(node)
            elif isinstance(node, _ASSIGNMENTS):
                yield from _steps(node)
                yield (node,)
                return
        yield from _steps(node)

    def _open(self, node: ast.AST) -> None:
        """Declare what a function or a comprehension has of its own."""
        if isinstance(node, _COMPREHENSIONS):
            for name in _targets(part.target for part in node.generators):
                self.scopes.declare(name)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for name in _locals(node):
                self.scopes.declare(name, given=False)
        if isinstance(node, _FUNCTIONS):
            for name in _parameters(node):
                self.scopes.declare(name)

    def _forget(self, names: Iterable[str]) -> None:
        for name in names:
            self._assign(name, Meaning())

    def _assign(self, name: str, meaning: Meaning) -> None:
        if not self.classes[-1]:
            self.scopes.assign(name, meaning)

    def _import(self, node: ast.Import | ast.ImportFrom) -> None:
        """An import inside a function or a branch counts for the file,
        unless the module gives the name to something else."""
        file = self.file
        for name, path in _imported(file, node):
            taken = name in self.defined or name in file.constants
            if not taken and file.imports.setdefault(name, path) == path:
                library(self.scopes, path)
            else:
                self.scopes.declare(name)

    def _bind(self, node: ast.AST) -> None:
        targets: Sequence[ast.expr] = ()
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.withitem) and node.optional_vars:
            targets, value = [node.optional_vars], node.context_expr
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
            targets, value = [node.target], node.value
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                self._assign(target.id, self._meaning(value))
            else:
                self._forget(_targets((target,)))

    def _meaning(self, node: ast.expr | None) -> Meaning:
        if isinstance(node, ast.Await):
            node = node.value
        if isinstance(node, _SEQUENCES):
            return Meaning(items=tuple(_name(item) for item in node.elts))
        if not isinstance(node, ast.Call):
            return Meaning(value=_name(node))
        path = _path(node.func)
        owner, _, method = path.rpartition(".")
        if method in ("client", "resource"):
            path = _literal(_arg(node, 0, "service_name"))
        meaning = Meaning(value=_name(node), client=library(self.scopes, path))
        if method == "pubsub" and (client := self.scopes.client(owner)):
            meaning.client = client
        elif method in _DECLARATIONS:
            meaning.client = Broker.RABBITMQ
            meaning.handle = _name(_arg(node, 0, "name"))
        elif method in _OBJECTS:
            meaning.handle = _value(node).name
        return meaning

    def _register(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in fn.decorator_list:
            call = decorator if isinstance(decorator, ast.Call) else None
            path = self.file.expand(_path(call.func if call else decorator))
            owner, _, method = path.rpartition(".")
            if call and owner and method == "agent":
                args = [_value(arg) for arg in call.args]
                agent = Call(owner, method, _span(decorator), args, handler=fn.name)
                record(self.scopes, agent)
            elif celery.registrar(
                path, client=self.scopes.client(owner) == Broker.CELERY
            ):
                self._task(fn, decorator, call)

    def _task(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        decorator: ast.expr,
        call: ast.Call | None,
    ) -> None:
        explicit = _arg(call, None, "name") if call else None
        bound = _arg(call, None, "bind") if call else None
        topic = _name(explicit) if explicit else Name(f"{self.file.module}.{fn.name}")
        self.file.tasks[fn.name] = topic
        self.file.sites.append(
            Site(
                CONSUME,
                Broker.CELERY,
                topic,
                _span(decorator),
                handler=fn.name,
                # A bound task gets itself before its arguments.
                parameter=int(isinstance(bound, ast.Constant) and bound.value is True),
            )
        )

    def _call(self, call: ast.Call) -> None:
        receiver, _, method = _path(call.func).rpartition(".")
        if method == "bind" and self.scopes.client(receiver) == Broker.RABBITMQ:
            self._route(call, receiver)
        elif method in _CELERY:
            self._send_task(call, receiver, method)
        elif normalized(method) in METHODS and method != "agent":
            args = [_value(arg) for arg in call.args]
            kwargs = {
                normalized(kw.arg): _value(kw.value) for kw in call.keywords if kw.arg
            }
            if method in ("xread", "xreadgroup"):
                streams = _arg(call, 2 if method == "xreadgroup" else 0, "streams")
                if isinstance(streams, ast.Dict):
                    keys = [_value(key) for key in streams.keys if key]
                    kwargs["streams"] = Value(items=keys)
            record(self.scopes, Call(receiver, method, _span(call), args, kwargs))

    def _route(self, call: ast.Call, receiver: str) -> None:
        if queue := self.scopes.handle(receiver):
            exchange = self.scopes.topic(_name(_arg(call, 0, "exchange")))
            route = self.scopes.topic(_name(_arg(call, 1, "routing_key")))
            self.file.routes.append((queue, exchange, route))

    def _send_task(self, call: ast.Call, receiver: str, method: str) -> None:
        rule = _CELERY[method]
        named = rule.sink.target_arg is not None
        task = "" if named else self.scopes.handler(receiver)
        if not named and not task:
            return
        first = rule.payload or 0
        body = _arg(call, rule.payload, rule.payload_kw)
        self.file.sites.append(
            Site(
                PUBLISH,
                Broker.CELERY,
                self.scopes.topic(
                    _name(_arg(call, rule.sink.target_arg, rule.sink.target_kw))
                ),
                _span(call),
                task=task,
                payload=payload_names(_value(body)) if body else (),
                arguments=TaskArguments(every=True)
                if method == "delay"
                else TaskArguments(
                    positional=frozenset({f"arg:{first}", "kw:args"}),
                    named=frozenset({f"arg:{first + 1}", "kw:kwargs"}),
                ),
            )
        )


def read_python(data: bytes, file: File) -> None:
    try:
        tree = ast.parse(data)
    except (SyntaxError, ValueError, RecursionError):
        return
    _Reader(file).read(tree)
