"""Follow static Django URLconfs and DRF router registrations without importing user code."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from .. import constants as cs
from .endpoint_prefixes import _import_targets
from .endpoint_routes import _HTTP_METHODS, METHOD_ANY

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from tree_sitter import Node

# Django routes can disappear from an unchanged view when an include is
# removed. Only clear edges this pass owns, leaving other frameworks intact.
ORIGIN = "django_urlconf"
CYPHER_PREVIOUS = (
    "MATCH (f)-[e:EXPOSES]->(:Resource {kind: 'ENDPOINT'}) "
    "WHERE f.qualified_name STARTS WITH $project_prefix AND e.django_urlconf = true "
    "RETURN DISTINCT f.qualified_name AS qualified_name"
)
CYPHER_DROP = (
    "MATCH (f)-[e:EXPOSES]->(:Resource {kind: 'ENDPOINT'}) "
    "WHERE f.qualified_name IN $qns AND e.django_urlconf = true DELETE e"
)
_PATTERNS = "urlpatterns"
_ROOT = "ROOT_URLCONF"
_MARKERS = (b"urlpatterns", b"ROOT_URLCONF")
_PATH = "path"
_REGEX = "re_path"
_INCLUDE = "include"
_AS_VIEW = "as_view"
_ROUTER_TYPES = frozenset({"DefaultRouter", "SimpleRouter"})
_REGISTER = "register"
_URLS = "urls"
_ACTION = "action"
_DETAIL = "detail"
_METHODS = "methods"
_URL_PATH = "url_path"
_PK = "{pk}/"
_DISPATCH = "dispatch"
_REQUIRE = {
    "require_GET": ("GET",),
    "require_POST": ("POST",),
    "require_safe": ("GET", "HEAD"),
}
_METHOD_DECORATORS = frozenset({"require_http_methods", "api_view"})
_ACTIONS = {
    "list": ("GET", ""),
    "create": ("POST", ""),
    "retrieve": ("GET", _PK),
    "update": ("PUT", _PK),
    "partial_update": ("PATCH", _PK),
    "destroy": ("DELETE", _PK),
}
_NAMED_GROUP = re.compile(r"\(\?P<([a-zA-Z_]\w*)>[^()]+\)")
_MAX_DEPTH = 64

type _Function = ast.FunctionDef | ast.AsyncFunctionDef


class Endpoint(NamedTuple):
    label: cs.NodeLabel
    handler: str
    identity: str


def candidate(root: Node) -> bool:
    text = root.text
    return bool(text and any(marker in text for marker in _MARKERS))


def _text(node: ast.expr | None) -> str | None:
    return (
        node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        else None
    )


def _arg(call: ast.Call, name: str, position: int | None = None) -> ast.expr | None:
    if position is not None and position < len(call.args):
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _verbs(node: ast.expr | None) -> tuple[str, ...]:
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return ()
    return tuple(
        verb
        for item in node.elts
        if (verb := (_text(item) or "").upper()) in _HTTP_METHODS
    )


def _route(prefix: str, route: ast.expr | None, regex: bool = False) -> str:
    from .io_access.constants import DYNAMIC_TARGET

    text = _text(route)
    if text is None:
        text = DYNAMIC_TARGET
    if regex:
        text = _NAMED_GROUP.sub(r"{\1}", text.removeprefix("^").removesuffix("$"))
    return prefix + text.lstrip("/")


@dataclass
class _Module:
    name: str
    imports: dict[str, str] = field(default_factory=dict)
    definitions: dict[str, _Function | ast.ClassDef] = field(default_factory=dict)
    values: dict[str, list[ast.expr]] = field(default_factory=dict)
    registrations: dict[str, list[ast.Call]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def read(self, root: Node, package: bool) -> None:
        try:
            tree = ast.parse(root.text or b"")
        except (SyntaxError, ValueError, RecursionError):
            return
        for item in root.named_children:
            self.imports.update(_import_targets(self.name, item, package))
        for statement in tree.body:
            match statement:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    self.definitions[statement.name] = statement
                case (
                    ast.Assign(targets=[ast.Name(id=name)], value=value)
                    | ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value)
                ):
                    self.values[name] = [value]
                case ast.AugAssign(target=ast.Name(id=name), op=ast.Add(), value=value):
                    self.values.setdefault(name, []).append(value)
                case ast.Expr(
                    value=ast.Call(
                        func=ast.Attribute(value=ast.Name(id=receiver), attr=method)
                    ) as call
                ) if method == _REGISTER:
                    self.registrations[receiver].append(call)

    def dotted(self, expr: ast.expr | None) -> str:
        parts = []
        while isinstance(expr, ast.Attribute):
            parts.append(expr.attr)
            expr = expr.value
        if not isinstance(expr, ast.Name):
            return ""
        head = self.imports.get(expr.id, expr.id)
        return ".".join([head, *reversed(parts)])

    def short(self, expr: ast.expr | None) -> str:
        return self.dotted(expr).rpartition(".")[2]


class _Method(NamedTuple):
    owner: _Module
    qn: str
    function: _Function


def _function_verbs(module: _Module, function: _Function) -> tuple[str, ...]:
    for item in function.decorator_list:
        if isinstance(item, ast.Call):
            name = module.short(item.func)
            if name == "api_view" and not item.args and not item.keywords:
                return ("GET",)
            if name in _METHOD_DECORATORS:
                return _verbs(_arg(item, _METHODS, 0)) or (METHOD_ANY,)
        elif verbs := _REQUIRE.get(module.short(item)):
            return verbs
    return (METHOD_ANY,)


def _decorator_action_routes(
    method: _Method, deco: ast.Call, prefix: str
) -> Iterator[Endpoint]:
    detail = _arg(deco, _DETAIL, 1)
    if not isinstance(detail, ast.Constant) or not isinstance(detail.value, bool):
        return
    base = prefix + (_PK if detail.value else "")
    custom = _arg(deco, _URL_PATH)
    path = _route(base, custom, True) if custom else base + method.function.name
    verbs = _arg(deco, _METHODS, 0)
    allowed = _verbs(verbs) if verbs else ("GET",)
    for verb in allowed:
        yield Endpoint(cs.NodeLabel.METHOD, method.qn, f"{verb} {path.rstrip('/')}/")


def _action_routes(method: _Method, prefix: str) -> Iterator[Endpoint]:
    fn = method.function
    if fn.name in _ACTIONS:
        verb, suffix = _ACTIONS[fn.name]
        yield Endpoint(cs.NodeLabel.METHOD, method.qn, f"{verb} {prefix}{suffix}")
        return
    for deco in fn.decorator_list:
        if isinstance(deco, ast.Call) and method.owner.short(deco.func) == _ACTION:
            yield from _decorator_action_routes(method, deco, prefix)


class _Registry:
    def __init__(self, roots: Mapping[str, Node], packages: frozenset[str]) -> None:
        self.roots = roots
        self.packages = packages
        self.cache: dict[str, _Module] = {}
        self.names: dict[str, set[str]] = defaultdict(set)
        for qn in roots:
            parts = qn.split(".")
            for i in range(len(parts)):
                self.names[".".join(parts[i:])].add(qn)

    def module(self, name: str) -> _Module | None:
        if name in self.roots:
            qn = name
        else:
            choices = self.names.get(name)
            if not choices or len(choices) != 1:
                return None
            qn = next(iter(choices))
        if qn not in self.cache:
            module = _Module(qn)
            module.read(self.roots[qn], qn in self.packages)
            self.cache[qn] = module
        return self.cache[qn]

    def symbol(
        self, owner: _Module, expr: ast.expr | None
    ) -> tuple[_Module | None, str]:
        head, _, name = owner.dotted(expr).rpartition(".")
        return (self.module(head) if head else owner, name)

    def methods(self, owner: _Module, view: ast.ClassDef) -> dict[str, _Method]:
        methods: dict[str, _Method] = {}
        stack = [(owner, view)]
        seen = set()
        while stack:
            module, cls = stack.pop()
            qn = f"{module.name}.{cls.name}"
            if qn in seen:
                continue
            seen.add(qn)
            for statement in cls.body:
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.setdefault(
                        statement.name,
                        _Method(module, f"{qn}.{statement.name}", statement),
                    )
            for base in reversed(cls.bases):
                parent, name = self.symbol(module, base)
                if parent and isinstance(
                    definition := parent.definitions.get(name), ast.ClassDef
                ):
                    stack.append((parent, definition))
        return methods

    def _class_view_routes(
        self, module: _Module, definition: ast.ClassDef, path: str
    ) -> Iterator[Endpoint]:
        methods = self.methods(module, definition)
        emitted = False
        for method, info in methods.items():
            if method.upper() in _HTTP_METHODS and method.islower():
                emitted = True
                yield Endpoint(cs.NodeLabel.METHOD, info.qn, f"{method.upper()} {path}")
        if not emitted and (fallback := methods.get(_DISPATCH)):
            yield Endpoint(cs.NodeLabel.METHOD, fallback.qn, f"{METHOD_ANY} {path}")

    def view(self, owner: _Module, expr: ast.expr, path: str) -> Iterator[Endpoint]:
        class_view = False
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == _AS_VIEW
        ):
            class_view = True
            expr = expr.func.value
        module, name = self.symbol(owner, expr)
        if not module:
            return
        definition = module.definitions.get(name)
        if (
            isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not class_view
        ):
            for verb in _function_verbs(module, definition):
                yield Endpoint(
                    cs.NodeLabel.FUNCTION, f"{module.name}.{name}", f"{verb} {path}"
                )
        elif isinstance(definition, ast.ClassDef) and class_view:
            yield from self._class_view_routes(module, definition, path)

    def router(self, owner: _Module, expr: ast.expr, prefix: str) -> Iterator[Endpoint]:
        module, router = self.symbol(owner, expr)
        if not module:
            return
        values = module.values.get(router, [])
        if not any(
            isinstance(value, ast.Call) and module.short(value.func) in _ROUTER_TYPES
            for value in values
        ):
            return
        for registration in module.registrations.get(router, []):
            path = _route(prefix, _arg(registration, "prefix", 0)).rstrip("/") + "/"
            source, view = self.symbol(module, _arg(registration, "viewset", 1))
            if source and isinstance(cls := source.definitions.get(view), ast.ClassDef):
                for method in self.methods(source, cls).values():
                    yield from _action_routes(method, path)

    def included(self, owner: _Module, expr: ast.expr) -> _Module | None:
        return self.module(_text(expr) or owner.dotted(expr))

    def _expand_call(
        self,
        module: _Module,
        expr: ast.Call,
        prefix: str,
        seen: frozenset[tuple[str, str]],
        depth: int,
    ) -> Iterator[Endpoint]:
        factory = module.short(expr.func)
        if factory not in (_PATH, _REGEX):
            return
        dotted = module.dotted(expr.func)
        if dotted in module.definitions or (
            "." in dotted and not dotted.startswith("django.")
        ):
            return
        route_key = "route" if factory == _PATH else "regex"
        path = _route(prefix, _arg(expr, route_key, 0), factory == _REGEX)
        view = _arg(expr, "view", 1)
        if isinstance(view, ast.Call) and module.short(view.func) == _INCLUDE:
            if not view.args:
                return
            target = view.args[0]
            if included := self.included(module, target):
                yield from self.patterns(included, _PATTERNS, path, seen, depth + 1)
            else:
                yield from self.expand(module, target, path, seen, depth + 1)
        elif view:
            yield from self.view(module, view, path)

    def expand(
        self,
        module: _Module,
        expr: ast.expr,
        prefix: str,
        seen: frozenset[tuple[str, str]],
        depth: int,
    ) -> Iterator[Endpoint]:
        if depth > _MAX_DEPTH:
            return
        if isinstance(expr, (ast.List, ast.Tuple)):
            for item in expr.elts:
                yield from self.expand(module, item, prefix, seen, depth + 1)
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            for side in (expr.left, expr.right):
                yield from self.expand(module, side, prefix, seen, depth + 1)
        elif isinstance(expr, ast.Attribute) and expr.attr == _URLS:
            yield from self.router(module, expr.value, prefix)
        elif isinstance(expr, (ast.Name, ast.Attribute)):
            source, name = self.symbol(module, expr)
            if source:
                yield from self.patterns(source, name, prefix, seen, depth + 1)
        elif isinstance(expr, ast.Call):
            yield from self._expand_call(module, expr, prefix, seen, depth)

    def patterns(
        self,
        module: _Module,
        name: str,
        prefix: str,
        seen: frozenset[tuple[str, str]],
        depth: int,
    ) -> Iterator[Endpoint]:
        key = (module.name, name)
        if key in seen:
            return
        for value in module.values.get(name, []):
            yield from self.expand(module, value, prefix, seen | {key}, depth + 1)

    def _included_modules(self, module: _Module) -> Iterator[str]:
        for value in module.values[_PATTERNS]:
            for node in ast.walk(value):
                if (
                    isinstance(node, ast.Call)
                    and module.short(node.func) == _INCLUDE
                    and node.args
                    and (target := self.included(module, node.args[0]))
                ):
                    yield target.name

    def roots_of_routes(self) -> list[_Module]:
        configs: dict[str, _Module] = {}
        configured: set[str] = set()
        included: set[str] = set()
        for name, root in self.roots.items():
            if not candidate(root) or not (module := self.module(name)):
                continue
            for value in module.values.get(_ROOT, []):
                if (path := _text(value)) and (entry := self.module(path)):
                    configured.add(entry.name)
            if _PATTERNS not in module.values:
                continue
            configs[name] = module
            included.update(self._included_modules(module))
        return [
            m
            for name, m in configs.items()
            if name in configured or (not configured and name not in included)
        ]


def collect(roots: Mapping[str, Node], packages: frozenset[str]) -> list[Endpoint]:
    if not any(candidate(root) for root in roots.values()):
        return []
    registry = _Registry(roots, packages)
    return sorted(
        {
            endpoint
            for module in registry.roots_of_routes()
            for endpoint in registry.patterns(module, _PATTERNS, "/", frozenset(), 0)
        }
    )
