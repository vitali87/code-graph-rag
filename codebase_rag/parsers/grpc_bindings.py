"""Application calls and servicers that meet at a generated gRPC operation."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..types_defs import FunctionRegistryTrieProtocol, NodeType
from .contracts import discover_contract_operations
from .import_processor import ImportProcessor
from .io_access.processor import _RPC_PACKAGE_SUFFIX
from .utils import safe_decode_text

_L = cs.SupportedLanguage
_JS = (_L.JS, _L.TS, _L.TSX)
_PY_STUB = re.compile(r"(?:^|\.)\w+_pb2_grpc\.([A-Z]\w*)Stub$")
_PY_BASE = re.compile(r"(?:^|\.)\w+_pb2_grpc\.([A-Z]\w*)Servicer$")
_PY_ADD = re.compile(r"(?:^|\.)\w+_pb2_grpc\.add_([A-Z]\w*)Servicer_to_server$")
_JAVA_STUB = re.compile(
    r"(?:^|\.)([A-Z]\w*)Grpc\.new(?:Blocking|Future|BlockingV2)?Stub$"
)
_JAVA_BASE = re.compile(r"(?:^|\.)([A-Z]\w*)Grpc\.\1ImplBase$")
_GO_STUB = re.compile(r"^(\w+)\.New([A-Z]\w*)Client$")
_JS_SERVICE = re.compile(r"^(?:\w+\.)*([A-Z]\w*)\.service$")
_JS_CLIENT = re.compile(r"^(?:\w+\.)+([A-Z]\w*)$")
_JS_ADD = "addService"
_JS_CREDENTIALS = "credentials"
_JS_IMPORTS = ("@grpc.grpc-js", "grpc", "@grpc.proto-loader")
_PY_SUFFIX = "_pb2_grpc"
_GO_FILE = "_grpc.pb.go"
_GO_FACTORY = "New{}Client"
_GO_REGISTER = "Register{}Server"
_JAVA_OVERRIDE = "@Override"
_GRPC = b"Grpc"
_JS_GRPC = "grpc"
_CALLS = (cs.TS_PY_CALL, cs.TS_CALL_EXPRESSION, cs.TS_JAVA_METHOD_INVOCATION)
_DECLARATIONS = (cs.TS_VARIABLE_DECLARATOR, cs.TS_GO_VAR_SPEC)
_ASSIGNMENTS = (
    cs.TS_GO_SHORT_VAR_DECLARATION,
    cs.TS_GO_ASSIGNMENT_STATEMENT,
    cs.TS_ASSIGNMENT_EXPRESSION,
    cs.TS_PY_ASSIGNMENT,
)
_SCOPES = (
    cs.TS_PY_FUNCTION_DEFINITION,
    cs.TS_PY_CLASS_DEFINITION,
    cs.TS_FUNCTION_DECLARATION,
    cs.TS_METHOD_DECLARATION,
    cs.TS_METHOD_DEFINITION,
    cs.TS_GO_FUNC_LITERAL,
    cs.TS_FUNCTION_EXPRESSION,
    cs.TS_ARROW_FUNCTION,
)
type Source = tuple[str, str, str]


class RpcEdge(NamedTuple):
    source: Source
    stem: str
    operation: str
    exposes: bool = False


def _field(node: Node, key: str) -> str:
    return safe_decode_text(node.child_by_field_name(key)) or ""


def _expand(name: str, imports: Mapping[str, str]) -> str:
    first, sep, tail = name.partition(cs.SEPARATOR_DOT)
    return imports.get(first, first) + sep + tail


def _one(node: Node | None) -> Node | None:
    if node is not None and node.type == cs.TS_GO_EXPRESSION_LIST:
        return node.named_children[0] if node.named_child_count == 1 else None
    return node


def _call(node: Node) -> tuple[Node | None, str]:
    if node.type == cs.TS_JAVA_METHOD_INVOCATION:
        return node.child_by_field_name(cs.FIELD_OBJECT), _field(node, cs.FIELD_NAME)
    callee = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if callee is None:
        return None, ""
    if callee.type == cs.TS_GO_SELECTOR_EXPRESSION:
        return callee.child_by_field_name(cs.FIELD_OPERAND), _field(
            callee, cs.TS_GO_FIELD_FIELD
        )
    receiver = callee.child_by_field_name(cs.FIELD_OBJECT)
    if receiver is None:
        return None, safe_decode_text(callee) or ""
    return receiver, _field(callee, cs.FIELD_PROPERTY) or _field(
        callee, cs.TS_PY_FIELD_ATTRIBUTE
    )


def _qualified_call(node: Node) -> str:
    receiver, method = _call(node)
    if receiver is None:
        return method
    return f"{safe_decode_text(receiver)}.{method}"


def _visits(
    caller: Node, has_own_pass: Callable[[Node], bool]
) -> Iterator[tuple[Node, int]]:
    body = caller.child_by_field_name(cs.FIELD_BODY) or caller
    pending = [(body, body.end_byte)]
    while pending:
        node, end = pending.pop()
        if (
            node != body
            and node.type in _SCOPES
            and (node.type == cs.TS_PY_CLASS_DEFINITION or has_own_pass(node))
        ):
            continue
        if node.type in (cs.TS_GO_BLOCK, cs.TS_STATEMENT_BLOCK):
            end = node.end_byte
        if (
            node.type in _CALLS
            or node.type in _ASSIGNMENTS
            or node.type in _DECLARATIONS
        ):
            yield node, end
        pending.extend((child, end) for child in reversed(node.named_children))


class _BindingCtx(NamedTuple):
    lang: cs.SupportedLanguage
    module: str
    imports: Mapping[str, str]
    bindings: dict[str, Node | None]


def _has_js_credentials(node: Node, imports: Mapping[str, str]) -> bool:
    args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.named_child_count < 2:
        return False
    credentials = args.named_children[1]
    if credentials.type != cs.TS_CALL_EXPRESSION:
        return False
    parts = _qualified_call(credentials).split(cs.SEPARATOR_DOT)
    return (
        len(parts) == 3
        and parts[1] == _JS_CREDENTIALS
        and imports.get(parts[0]) in _JS_IMPORTS
    )


def _may_use_grpc(
    caller: Node,
    source: Source,
    lang: cs.SupportedLanguage,
    imports: Mapping[str, str],
) -> bool:
    text = caller.text or b""
    if lang == _L.PYTHON:
        return any(_PY_SUFFIX in target for target in imports.values())
    if lang in _JS:
        return (
            any(
                target in _JS_IMPORTS or _JS_GRPC in target
                for target in imports.values()
            )
            or _JS_ADD.encode() in text
        )
    if lang == _L.JAVA:
        return source[0] == cs.NodeLabel.METHOD or _GRPC in text
    if lang == _L.GO:
        return bool(imports) and b"Client" in text
    return False


def _init_param_bindings(
    caller: Node, lang: cs.SupportedLanguage
) -> dict[str, Node | None]:
    bindings: dict[str, Node | None] = {}
    params = caller.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return bindings
    for param in params.named_children:
        if param.type == cs.TS_IDENTIFIER:
            bindings[safe_decode_text(param) or ""] = None
            continue
        _bind_param_identifiers(param, lang, bindings)
    return bindings


def _bind_param_identifiers(
    param: Node, lang: cs.SupportedLanguage, bindings: dict[str, Node | None]
) -> None:
    for child in param.named_children:
        if child.type == cs.TS_IDENTIFIER:
            bindings[safe_decode_text(child) or ""] = None
            if lang != _L.GO:
                return


def _is_block_declaration(node: Node, lang: cs.SupportedLanguage) -> bool:
    if lang == _L.PYTHON:
        return False
    if node.type == cs.TS_VARIABLE_DECLARATOR:
        return node.parent is None or node.parent.type != cs.TS_VARIABLE_DECLARATION
    return node.type in (cs.TS_GO_VAR_SPEC, cs.TS_GO_SHORT_VAR_DECLARATION)


def _record_binding(
    node: Node,
    end: int,
    lang: cs.SupportedLanguage,
    bindings: dict[str, Node | None],
    expires: list[tuple[int, str, Node | None]],
) -> None:
    if node.type in _DECLARATIONS:
        key = _field(node, cs.FIELD_NAME)
        value = _one(node.child_by_field_name(cs.FIELD_VALUE))
    else:
        key = safe_decode_text(_one(node.child_by_field_name(cs.FIELD_LEFT))) or ""
        value = _one(node.child_by_field_name(cs.FIELD_RIGHT))
    if not key:
        return
    if _is_block_declaration(node, lang):
        expires.append((end, key, bindings.get(key)))
    if value and value.type == cs.TS_IDENTIFIER:
        value = bindings.get(safe_decode_text(value) or "")
    bindings[key] = value


def _is_registration_call(
    method: str, lang: cs.SupportedLanguage, imports: Mapping[str, str]
) -> bool:
    if method == _JS_ADD:
        return True
    return lang == _L.PYTHON and "Servicer_to_server" in _expand(method, imports)


class GrpcBindings:
    def __init__(
        self,
        imports: ImportProcessor,
        registry: FunctionRegistryTrieProtocol,
        go_package: Callable[[str, str], tuple[str | None, list[str]]],
    ) -> None:
        self._imports = imports
        self._registry = registry
        self._go_package = go_package
        self._methods: dict[str, set[str]] | None = None

    def reset(self) -> None:
        self._methods = None

    def methods(self, stem: str) -> set[str]:
        # Load only on evidence of a stub or server. The same exclusions as
        # contract linking apply, including user-rescued generated trees.
        if self._methods is None:
            self._methods = {}
            for op in discover_contract_operations(
                self._imports.repo_path,
                self._imports.exclude_paths,
                self._imports.unignore_paths,
                proto_only=True,
            ):
                service = op.contract.rsplit(cs.SEPARATOR_DOT, 1)[-1]
                self._methods.setdefault(service, set()).add(op.operation)
        return self._methods.get(stem, set())

    def _go_service_members(self, members: list[str], stem: str) -> bool:
        for member in members:
            path = self._imports.module_qn_to_file_path.get(member)
            if path is None or not path.name.endswith(_GO_FILE):
                continue
            if any(
                f"{member}.{pattern.format(stem)}" in self._registry
                for pattern in (_GO_FACTORY, _GO_REGISTER)
            ):
                return True
        return not members and bool(self.methods(stem))

    def go_service(self, module: str, qualifier: str, stem: str) -> bool:
        _, members = self._go_package(module, qualifier)
        return self._go_service_members(members, stem)

    def _js_client(self, node: Node, imports: Mapping[str, str]) -> str | None:
        match = _JS_CLIENT.fullmatch(_field(node, cs.FIELD_CONSTRUCTOR))
        if not match:
            return None
        if self.methods(match[1]):
            return match[1]
        # A dynamic grpc-js load may read the proto at runtime. A
        # qualified constructor by itself could instantiate any class.
        return match[1] if _has_js_credentials(node, imports) else None

    def _go_client(self, name: str, module: str) -> str | None:
        match = _GO_STUB.fullmatch(name)
        if not match:
            return None
        package_dir, members = self._go_package(module, match[1])
        if (
            package_dir is not None
            and not package_dir.endswith(_RPC_PACKAGE_SUFFIX)
            and self._go_service_members(members, match[2])
        ):
            return match[2]
        return None

    def _client(self, node: Node | None, ctx: _BindingCtx) -> str | None:
        if node is None:
            return None
        if ctx.lang in _JS and node.type == cs.TS_NEW_EXPRESSION:
            return self._js_client(node, ctx.imports)
        if node.type not in _CALLS:
            return None
        name = _qualified_call(node)
        if name.partition(cs.SEPARATOR_DOT)[0] in ctx.bindings:
            return None
        if ctx.lang == _L.GO:
            return self._go_client(name, ctx.module)
        if ctx.lang == _L.PYTHON and (
            match := _PY_STUB.search(_expand(name, ctx.imports))
        ):
            return match[1]
        if ctx.lang == _L.JAVA and (
            match := _JAVA_STUB.search(_expand(name, ctx.imports))
        ):
            return match[1]
        return None

    def _operation(
        self, stem: str, name: str, lang: cs.SupportedLanguage
    ) -> str | None:
        methods = self.methods(stem)
        if name in methods:
            return name
        if lang in (*_JS, _L.JAVA) and name:
            upper = name[0].upper() + name[1:]
            if upper in methods or not methods:
                return upper
        if methods or not name[:1].isupper():
            return None
        return name

    def _py_subclass(
        self, owner: Node, method: str, source: Source, imports: Mapping[str, str]
    ) -> Iterator[RpcEdge]:
        bases = owner.child_by_field_name(cs.FIELD_SUPERCLASSES)
        if bases is None:
            return
        for base in bases.named_children:
            match = _PY_BASE.search(_expand(safe_decode_text(base) or "", imports))
            if match and (op := self._operation(match[1], method, _L.PYTHON)):
                yield RpcEdge(source, match[1], op, True)

    def _java_subclass(
        self,
        owner: Node,
        caller: Node,
        method: str,
        source: Source,
        imports: Mapping[str, str],
    ) -> Iterator[RpcEdge]:
        base = owner.child_by_field_name(cs.FIELD_SUPERCLASS)
        if base is None or not base.named_children:
            return
        name = safe_decode_text(base.named_children[0]) or ""
        match = _JAVA_BASE.search(_expand(name, imports))
        if not match:
            return
        if not self.methods(match[1]) and _JAVA_OVERRIDE not in (
            safe_decode_text(caller.named_children[0]) or ""
        ):
            return
        if op := self._operation(match[1], method, _L.JAVA):
            yield RpcEdge(source, match[1], op, True)

    def _subclass(
        self, caller: Node, source: Source, imports: Mapping[str, str]
    ) -> Iterator[RpcEdge]:
        body = caller.parent
        if body is not None and body.type == cs.TS_PY_DECORATED_DEFINITION:
            body = body.parent
        owner = body.parent if body else None
        if owner is None:
            return
        method = _field(caller, cs.FIELD_NAME)
        if owner.type == cs.TS_PY_CLASS_DEFINITION:
            yield from self._py_subclass(owner, method, source, imports)
        elif owner.type == cs.TS_CLASS_DECLARATION:
            yield from self._java_subclass(owner, caller, method, source, imports)

    @staticmethod
    def _module_object(node: Node, name: str) -> Node | None:
        while (parent := node.parent) is not None:
            node = parent
        for statement in node.named_children:
            for declaration in statement.named_children:
                if (
                    declaration.type == cs.TS_VARIABLE_DECLARATOR
                    and _field(declaration, cs.FIELD_NAME) == name
                ):
                    return declaration.child_by_field_name(cs.FIELD_VALUE)
        return None

    def _py_registered(
        self, node: Node, first: Node, ctx: _BindingCtx
    ) -> Iterator[RpcEdge]:
        match = _PY_ADD.search(_expand(_qualified_call(node), ctx.imports))
        if not match:
            return
        impl = ctx.bindings.get(safe_decode_text(first) or "", first)
        if impl is None or impl.type != cs.TS_PY_CALL:
            return
        ctor = _qualified_call(impl)
        owner = (
            _expand(ctor, ctx.imports)
            if ctor.split(cs.SEPARATOR_DOT)[0] in ctx.imports
            else f"{ctx.module}.{ctor}"
        )
        prefix = owner + cs.SEPARATOR_DOT
        for qn, label in self._registry.find_with_prefix(owner):
            if label != NodeType.METHOD or cs.SEPARATOR_DOT in qn[len(prefix) :]:
                continue
            if op := self._operation(match[1], qn[len(prefix) :], ctx.lang):
                yield RpcEdge((label, cs.KEY_QUALIFIED_NAME, qn), match[1], op, True)

    def _js_prop_edge(
        self, prop: Node, service_name: str, scope: str, ctx: _BindingCtx
    ) -> RpcEdge | None:
        name = (
            _field(prop, cs.FIELD_KEY)
            or _field(prop, cs.FIELD_NAME)
            or safe_decode_text(prop)
            or ""
        )
        value = prop.child_by_field_name(cs.FIELD_VALUE)
        inline = value is not None and value.type in (
            cs.TS_FUNCTION_EXPRESSION,
            cs.TS_ARROW_FUNCTION,
        )
        target = name if inline else safe_decode_text(value) or name
        qn = f"{scope}.{target}"
        if qn not in self._registry:
            qn = ctx.imports.get(target, f"{ctx.module}.{target}")
        label = self._registry.get(qn)
        if label in (NodeType.FUNCTION, NodeType.METHOD) and (
            op := self._operation(service_name, name, ctx.lang)
        ):
            return RpcEdge((label, cs.KEY_QUALIFIED_NAME, qn), service_name, op, True)
        return None

    def _js_registered(
        self, node: Node, args: tuple[Node, Node], scope: str, ctx: _BindingCtx
    ) -> Iterator[RpcEdge]:
        first, second = args
        service = _JS_SERVICE.fullmatch(safe_decode_text(first) or "")
        key = safe_decode_text(second) or ""
        impl = ctx.bindings.get(key, second)
        if impl == second and second.type == cs.TS_IDENTIFIER:
            impl = self._module_object(node, key)
            scope = ctx.module
        if service is None or impl is None or impl.type != cs.TS_OBJECT:
            return
        for prop in impl.named_children:
            if edge := self._js_prop_edge(prop, service[1], scope, ctx):
                yield edge

    def _registered(
        self, node: Node, ctx: _BindingCtx, scope: str
    ) -> Iterator[RpcEdge]:
        arguments = node.child_by_field_name(cs.FIELD_ARGUMENTS)
        if arguments is None or arguments.named_child_count < 2:
            return
        first, second = arguments.named_children[:2]
        if ctx.lang == _L.PYTHON:
            yield from self._py_registered(node, first, ctx)
        elif ctx.lang in _JS and _call(node)[1] == _JS_ADD:
            yield from self._js_registered(node, (first, second), scope, ctx)

    def _call_edges(
        self, node: Node, source: Source, ctx: _BindingCtx
    ) -> Iterator[RpcEdge]:
        recv, method = _call(node)
        if _is_registration_call(method, ctx.lang, ctx.imports):
            yield from self._registered(node, ctx, source[2])
        if recv is None:
            return
        value = ctx.bindings.get(safe_decode_text(recv) or "", recv)
        stem = self._client(value, ctx)
        if stem and (op := self._operation(stem, method, ctx.lang)):
            yield RpcEdge(source, stem, op)

    def edges(
        self,
        caller: Node,
        source: Source,
        module: str,
        lang: cs.SupportedLanguage,
        has_own_pass: Callable[[Node], bool],
    ) -> Iterator[RpcEdge]:
        imports = self._imports.import_mapping.get(module, {})
        if not _may_use_grpc(caller, source, lang, imports):
            return
        if source[0] == cs.NodeLabel.METHOD and lang in (_L.PYTHON, _L.JAVA):
            yield from self._subclass(caller, source, imports)
        if (
            lang == _L.JAVA
            and _GRPC not in (caller.text or b"")
            and not any(_GRPC.decode() in target for target in imports.values())
        ):
            return
        ctx = _BindingCtx(lang, module, imports, _init_param_bindings(caller, lang))
        expires: list[tuple[int, str, Node | None]] = []
        for node, end in _visits(caller, has_own_pass):
            while expires and expires[-1][0] <= node.start_byte:
                _, key, old = expires.pop()
                ctx.bindings[key] = old
            if node.type not in _CALLS:
                _record_binding(node, end, lang, ctx.bindings, expires)
                continue
            yield from self._call_edges(node, source, ctx)
