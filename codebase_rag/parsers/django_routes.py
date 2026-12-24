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
    from collections.abc import Iterator, Mapping, Sequence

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
_PK_SEGMENT = "{pk}"
_DISPATCH = "dispatch"
_HTTP_METHOD_NAMES = "http_method_names"
_REQUIRE = {
    "require_GET": ("GET",),
    "require_POST": ("POST",),
    "require_safe": ("GET", "HEAD"),
}
_METHOD_DECORATORS = frozenset({"require_http_methods", "api_view"})
_ACTIONS = {
    "list": ("GET", ""),
    "create": ("POST", ""),
    "retrieve": ("GET", _PK_SEGMENT),
    "update": ("PUT", _PK_SEGMENT),
    "partial_update": ("PATCH", _PK_SEGMENT),
    "destroy": ("DELETE", _PK_SEGMENT),
}
_NAMED_GROUP = re.compile(r"\(\?P<([a-zA-Z_]\w*)>[^()]+\)")
_MAX_DEPTH = 64
_MAX_VISITS = 20_000

type _Function = ast.FunctionDef | ast.AsyncFunctionDef


class Endpoint(NamedTuple):
    label: cs.NodeLabel
    handler: str
    identity: str


def has_candidate_bytes(raw: bytes) -> bool:
    return any(marker in raw for marker in _MARKERS)


def candidate(root: Node) -> bool:
    text = root.text
    return bool(text and has_candidate_bytes(text))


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


def _join_slash(base: str, suffix: str, trailing_slash: bool) -> str:
    clean_base = base.rstrip("/")
    clean_suffix = suffix.strip("/")
    joined = f"{clean_base}/{clean_suffix}" if clean_suffix else clean_base
    if not joined:
        return "/"
    return f"{joined}/" if trailing_slash else joined


def _unwrap_include(expr: ast.expr) -> ast.expr:
    if (
        isinstance(expr, ast.Tuple)
        and len(expr.elts) == 2
        and _text(expr.elts[1]) is not None
    ):
        return expr.elts[0]
    return expr


@dataclass
class _Module:
    name: str
    imports: dict[str, str] = field(default_factory=dict)
    definitions: dict[str, _Function | ast.ClassDef] = field(default_factory=dict)
    values: dict[str, list[ast.expr]] = field(default_factory=dict)
    registrations: dict[str, list[ast.Call]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def read(self, root: Node, package: bool) -> bool:
        """Whether Python's own parser took the source: nothing is known of a
        module it refuses."""
        try:
            tree = ast.parse(root.text or b"")
        except (SyntaxError, ValueError, RecursionError):
            return False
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
        return True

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


def _class_key(pair: tuple[_Module, ast.ClassDef]) -> str:
    return f"{pair[0].name}.{pair[1].name}"


def _c3_merge(
    seqs: list[list[tuple[_Module, ast.ClassDef]]],
) -> list[tuple[_Module, ast.ClassDef]]:
    order: list[tuple[_Module, ast.ClassDef]] = []
    seen: set[str] = set()
    active = [list(seq) for seq in seqs if seq]
    while active:
        tails = {_class_key(item) for seq in active for item in seq[1:]}
        chosen = next(
            (seq[0] for seq in active if _class_key(seq[0]) not in tails),
            active[0][0],
        )
        key = _class_key(chosen)
        if key not in seen:
            seen.add(key)
            order.append(chosen)
        active = [
            rem
            for seq in active
            if (rem := [item for item in seq if _class_key(item) != key])
        ]
    return order


def _class_http_method_names(cls: ast.ClassDef) -> ast.expr | None:
    found: ast.expr | None = None
    for statement in cls.body:
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if (
                name == _HTTP_METHOD_NAMES
            ):
                found = value
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value) if (
                name == _HTTP_METHOD_NAMES
            ):
                found = value
    return found


def _allowed_http_methods(
    mro: list[tuple[_Module, ast.ClassDef]], as_view_call: ast.Call | None = None
) -> frozenset[str]:
    override = _arg(as_view_call, _HTTP_METHOD_NAMES) if as_view_call else None
    if isinstance(override, (ast.List, ast.Tuple, ast.Set)):
        return frozenset(_verbs(override))
    for _mod, cls in mro:
        declared = _class_http_method_names(cls)
        if isinstance(declared, (ast.List, ast.Tuple, ast.Set)):
            return frozenset(_verbs(declared))
    return frozenset(_HTTP_METHODS)


def _as_view_actions(as_view_call: ast.Call) -> list[tuple[str, str]] | None:
    actions = _arg(as_view_call, "actions", 0)
    if not isinstance(actions, ast.Dict):
        return None
    pairs: list[tuple[str, str]] = []
    for key, value in zip(actions.keys, actions.values, strict=False):
        verb = (_text(key) or "").upper()
        handler = _text(value)
        if verb in _HTTP_METHODS and handler:
            pairs.append((verb, handler))
    return pairs


def _router_trailing_slash(module: _Module, values: list[ast.expr]) -> bool | None:
    for value in reversed(values):
        if isinstance(value, ast.Call) and module.short(value.func) in _ROUTER_TYPES:
            flag = _arg(value, "trailing_slash", 0)
            if isinstance(flag, ast.Constant) and isinstance(flag.value, bool):
                return flag.value
            return True
    return None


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
    method: _Method, deco: ast.Call, prefix: str, trailing_slash: bool
) -> Iterator[tuple[str, str]]:
    detail = _arg(deco, _DETAIL, 1)
    if not isinstance(detail, ast.Constant) or not isinstance(detail.value, bool):
        return
    base = _join_slash(prefix, _PK_SEGMENT, True) if detail.value else prefix
    custom = _arg(deco, _URL_PATH)
    raw = (
        _route(base, custom, True)
        if custom
        else f"{base.rstrip('/')}/{method.function.name}"
    )
    identity_path = _join_slash(raw, "", trailing_slash)
    verbs = _arg(deco, _METHODS, 0)
    allowed = _verbs(verbs) if verbs else ("GET",)
    for verb in allowed:
        yield verb, identity_path


def _action_routes(
    method: _Method, prefix: str, trailing_slash: bool
) -> Iterator[tuple[str, str]]:
    # The HTTP method and path of each route a router gives `method`.
    fn = method.function
    if fn.name in _ACTIONS:
        verb, suffix = _ACTIONS[fn.name]
        yield verb, _join_slash(prefix, suffix, trailing_slash)
        return
    for deco in fn.decorator_list:
        if isinstance(deco, ast.Call) and method.owner.short(deco.func) == _ACTION:
            yield from _decorator_action_routes(method, deco, prefix, trailing_slash)


class _Registry:
    def __init__(self, roots: Mapping[str, Node], packages: frozenset[str]) -> None:
        self.roots = roots
        self.packages = packages
        self.cache: dict[str, _Module] = {}
        self.names: dict[str, set[str]] = defaultdict(set)
        self._mro_cache: dict[str, list[tuple[_Module, ast.ClassDef]]] = {}
        self._visits = 0
        self._budget_exceeded = False
        self.all_parsed = True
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
            if not module.read(self.roots[qn], qn in self.packages):
                self.all_parsed = False
            self.cache[qn] = module
        return self.cache[qn]

    def symbol(
        self, owner: _Module, expr: ast.expr | None
    ) -> tuple[_Module | None, str]:
        head, _, name = owner.dotted(expr).rpartition(".")
        return (self.module(head) if head else owner, name)

    def _direct_bases(
        self, owner: _Module, view: ast.ClassDef
    ) -> list[tuple[_Module, ast.ClassDef]]:
        bases: list[tuple[_Module, ast.ClassDef]] = []
        for base in view.bases:
            parent, name = self.symbol(owner, base)
            if parent and isinstance(
                definition := parent.definitions.get(name), ast.ClassDef
            ):
                bases.append((parent, definition))
        return bases

    def _c3_mro_bounded(
        self,
        owner: _Module,
        view: ast.ClassDef,
        visiting: frozenset[str],
        depth: int,
        partial: dict[str, list[tuple[_Module, ast.ClassDef]]],
    ) -> tuple[list[tuple[_Module, ast.ClassDef]], bool]:
        # `partial` holds the orders this one walk cut short. They are no
        # answer for another walk, which may start nearer to the class, but
        # without them a class above the cut is worked out again on every path
        # that leads to it, which doubles with each diamond.
        if depth > _MAX_DEPTH:
            return [(owner, view)], False
        qn = f"{owner.name}.{view.name}"
        if qn in visiting:
            return [], False
        if (cached := self._mro_cache.get(qn)) is not None:
            return cached, True
        if (cut := partial.get(qn)) is not None:
            return cut, False
        bases = self._direct_bases(owner, view)
        if not bases:
            result = [(owner, view)]
            self._mro_cache[qn] = result
            return result, True
        next_visiting = visiting | {qn}
        seqs: list[list[tuple[_Module, ast.ClassDef]]] = []
        complete = True
        for parent, defn in bases:
            seq, sub_complete = self._c3_mro_bounded(
                parent, defn, next_visiting, depth + 1, partial
            )
            complete = complete and sub_complete
            if seq:
                seqs.append(seq)
        seqs.append(list(bases))
        result = [(owner, view), *_c3_merge(seqs)]
        (self._mro_cache if complete else partial)[qn] = result
        return result, complete

    def _c3_mro(
        self,
        owner: _Module,
        view: ast.ClassDef,
    ) -> list[tuple[_Module, ast.ClassDef]]:
        return self._c3_mro_bounded(owner, view, frozenset(), 0, {})[0]

    @staticmethod
    def _methods_from_mro(
        mro: list[tuple[_Module, ast.ClassDef]],
    ) -> dict[str, _Method]:
        methods: dict[str, _Method] = {}
        for module, cls in mro:
            qn = f"{module.name}.{cls.name}"
            for statement in cls.body:
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.setdefault(
                        statement.name,
                        _Method(module, f"{qn}.{statement.name}", statement),
                    )
        return methods

    @staticmethod
    def _action_map_routes(
        action_map: list[tuple[str, str]],
        methods: Mapping[str, _Method],
        allowed: frozenset[str],
        path: str,
    ) -> Iterator[Endpoint]:
        for verb, target_name in action_map:
            if verb in allowed and (info := methods.get(target_name)):
                yield Endpoint(cs.NodeLabel.METHOD, info.qn, f"{verb} {path}")

    def _class_view_routes(
        self,
        module: _Module,
        definition: ast.ClassDef,
        path: str,
        as_view_call: ast.Call,
    ) -> Iterator[Endpoint]:
        mro = self._c3_mro(module, definition)
        methods = self._methods_from_mro(mro)
        allowed = _allowed_http_methods(mro, as_view_call)
        if (action_map := _as_view_actions(as_view_call)) is not None:
            yield from self._action_map_routes(action_map, methods, allowed, path)
            return
        http_handlers = [
            (method.upper(), info)
            for method, info in methods.items()
            if method.islower() and method.upper() in _HTTP_METHODS
        ]
        if http_handlers:
            for verb, info in http_handlers:
                if verb in allowed:
                    yield Endpoint(cs.NodeLabel.METHOD, info.qn, f"{verb} {path}")
        elif allowed and (fallback := methods.get(_DISPATCH)):
            yield Endpoint(cs.NodeLabel.METHOD, fallback.qn, f"{METHOD_ANY} {path}")

    def view(self, owner: _Module, expr: ast.expr, path: str) -> Iterator[Endpoint]:
        as_view_call: ast.Call | None = None
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == _AS_VIEW
        ):
            as_view_call = expr
            expr = expr.func.value
        module, name = self.symbol(owner, expr)
        if not module:
            return
        definition = module.definitions.get(name)
        if (
            isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
            and as_view_call is None
        ):
            for verb in _function_verbs(module, definition):
                yield Endpoint(
                    cs.NodeLabel.FUNCTION, f"{module.name}.{name}", f"{verb} {path}"
                )
        elif isinstance(definition, ast.ClassDef) and as_view_call is not None:
            yield from self._class_view_routes(module, definition, path, as_view_call)

    def router(self, owner: _Module, expr: ast.expr, prefix: str) -> Iterator[Endpoint]:
        module, router = self.symbol(owner, expr)
        if not module:
            return
        trailing_slash = _router_trailing_slash(module, module.values.get(router, []))
        if trailing_slash is None:
            return
        for registration in module.registrations.get(router, []):
            path = _route(prefix, _arg(registration, "prefix", 0)).rstrip("/") + "/"
            source, view = self.symbol(module, _arg(registration, "viewset", 1))
            if source and isinstance(cls := source.definitions.get(view), ast.ClassDef):
                yield from self._viewset_routes(source, cls, path, trailing_slash)

    def _viewset_routes(
        self, source: _Module, cls: ast.ClassDef, path: str, trailing_slash: bool
    ) -> Iterator[Endpoint]:
        mro = self._c3_mro(source, cls)
        allowed = _allowed_http_methods(mro)
        for method in self._methods_from_mro(mro).values():
            for verb, route in _action_routes(method, path, trailing_slash):
                if verb in allowed:
                    yield Endpoint(cs.NodeLabel.METHOD, method.qn, f"{verb} {route}")

    def included(self, owner: _Module, expr: ast.expr) -> _Module | None:
        target = _unwrap_include(expr)
        return self.module(_text(target) or owner.dotted(target))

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
            raw_target = _arg(view, "arg", 0)
            if raw_target is None:
                return
            target = _unwrap_include(raw_target)
            if included := self.included(module, target):
                yield from self.patterns(included, _PATTERNS, path, seen, depth + 1)
            else:
                yield from self.expand(module, target, path, seen, depth + 1)
        elif view:
            yield from self.view(module, view, path)

    def _expand_all(
        self,
        module: _Module,
        items: Sequence[ast.expr],
        prefix: str,
        seen: frozenset[tuple[str, str]],
        depth: int,
    ) -> Iterator[Endpoint]:
        for item in items:
            yield from self.expand(module, item, prefix, seen, depth + 1)

    def _expand_symbol(
        self,
        module: _Module,
        expr: ast.Name | ast.Attribute,
        prefix: str,
        seen: frozenset[tuple[str, str]],
        depth: int,
    ) -> Iterator[Endpoint]:
        if isinstance(expr, ast.Attribute) and expr.attr == _URLS:
            yield from self.router(module, expr.value, prefix)
            return
        source, name = self.symbol(module, expr)
        if source:
            yield from self.patterns(source, name, prefix, seen, depth + 1)

    def expand(
        self,
        module: _Module,
        expr: ast.expr,
        prefix: str,
        seen: frozenset[tuple[str, str]],
        depth: int,
    ) -> Iterator[Endpoint]:
        if depth > _MAX_DEPTH or self._budget_exceeded:
            return
        self._visits += 1
        if self._visits > _MAX_VISITS:
            self._budget_exceeded = True
            return
        if isinstance(expr, (ast.List, ast.Tuple)):
            yield from self._expand_all(module, expr.elts, prefix, seen, depth)
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            yield from self._expand_all(
                module, (expr.left, expr.right), prefix, seen, depth
            )
        elif isinstance(expr, (ast.Name, ast.Attribute)):
            yield from self._expand_symbol(module, expr, prefix, seen, depth)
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
        if key in seen or self._budget_exceeded:
            return
        for value in module.values.get(name, []):
            yield from self.expand(module, value, prefix, seen | {key}, depth + 1)

    def _included_from_expr(
        self,
        module: _Module,
        expr: ast.expr,
        seen: set[tuple[str, str]],
        depth: int,
    ) -> Iterator[str]:
        if depth > _MAX_DEPTH:
            return
        if isinstance(expr, (ast.List, ast.Tuple)):
            for item in expr.elts:
                yield from self._included_from_expr(module, item, seen, depth + 1)
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            for side in (expr.left, expr.right):
                yield from self._included_from_expr(module, side, seen, depth + 1)
        elif isinstance(expr, (ast.Name, ast.Attribute)):
            source, name = self.symbol(module, expr)
            if source:
                yield from self._included_modules(source, name, seen, depth + 1)
        elif isinstance(expr, ast.Call):
            yield from self._included_from_call(module, expr, seen, depth)

    def _included_from_call(
        self,
        module: _Module,
        expr: ast.Call,
        seen: set[tuple[str, str]],
        depth: int,
    ) -> Iterator[str]:
        factory = module.short(expr.func)
        if factory == _INCLUDE:
            if (raw_target := _arg(expr, "arg", 0)) is None:
                return
            if target := self.included(module, raw_target):
                yield target.name
            else:
                yield from self._included_from_expr(
                    module, _unwrap_include(raw_target), seen, depth + 1
                )
            return
        if factory in (_PATH, _REGEX):
            view = _arg(expr, "view", 1)
            if isinstance(view, ast.Call) and module.short(view.func) == _INCLUDE:
                yield from self._included_from_call(module, view, seen, depth + 1)

    def _included_modules(
        self,
        module: _Module,
        name: str = _PATTERNS,
        seen: set[tuple[str, str]] | None = None,
        depth: int = 0,
    ) -> Iterator[str]:
        if depth > _MAX_DEPTH:
            return
        visited = seen if seen is not None else set()
        key = (module.name, name)
        if key in visited:
            return
        visited.add(key)
        for value in module.values.get(name, []):
            yield from self._included_from_expr(module, value, visited, depth + 1)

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


class Collected(NamedTuple):
    endpoints: list[Endpoint]
    # False when the walk stopped at its budget.
    complete: bool
    # False when a module it asked for does not parse, as one does in the
    # middle of an edit: its routes are unknown, not gone.
    parsed: bool = True


def collect_checked(roots: Mapping[str, Node], packages: frozenset[str]) -> Collected:
    if not any(candidate(root) for root in roots.values()):
        return Collected([], True)
    registry = _Registry(roots, packages)
    endpoints = sorted(
        {
            endpoint
            for module in registry.roots_of_routes()
            for endpoint in registry.patterns(module, _PATTERNS, "/", frozenset(), 0)
        }
    )
    return Collected(endpoints, not registry._budget_exceeded, registry.all_parsed)


def collect(roots: Mapping[str, Node], packages: frozenset[str]) -> list[Endpoint]:
    return collect_checked(roots, packages).endpoints
