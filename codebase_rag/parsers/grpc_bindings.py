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


class GrpcBindings:
    def __init__(
        self,
        imports: ImportProcessor,
        registry: FunctionRegistryTrieProtocol,
        go_members: Callable[[str, str], list[str]],
    ) -> None:
        self._imports = imports
        self._registry = registry
        self._go_members = go_members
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

    def go_service(self, module: str, qualifier: str, stem: str) -> bool:
        members = self._go_members(module, qualifier)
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

    def _client(
        self,
        node: Node | None,
        lang: cs.SupportedLanguage,
        module: str,
        imports: Mapping[str, str],
        bindings: Mapping[str, Node | None],
    ) -> str | None:
        if node is None:
            return None
        if lang in _JS and node.type == cs.TS_NEW_EXPRESSION:
            match = _JS_CLIENT.fullmatch(_field(node, cs.FIELD_CONSTRUCTOR))
            if not match:
                return None
            if self.methods(match[1]):
                return match[1]
            # A dynamic grpc-js load may read the proto at runtime. A
            # qualified constructor by itself could instantiate any class.
            args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
            if args and args.named_child_count >= 2:
                credentials = args.named_children[1]
                if credentials.type == cs.TS_CALL_EXPRESSION:
                    parts = _qualified_call(credentials).split(cs.SEPARATOR_DOT)
                    if (
                        len(parts) == 3
                        and parts[1] == _JS_CREDENTIALS
                        and imports.get(parts[0]) in _JS_IMPORTS
                    ):
                        return match[1]
            return None
        if node.type not in _CALLS:
            return None
        name = _qualified_call(node)
        if name.partition(cs.SEPARATOR_DOT)[0] in bindings:
            return None
        if lang == _L.GO:
            match = _GO_STUB.fullmatch(name)
            if (
                match
                and match[1] in imports
                and not imports[match[1]].endswith(_RPC_PACKAGE_SUFFIX)
                and self.go_service(module, match[1], match[2])
            ):
                return match[2]
            return None
        if lang == _L.PYTHON and (match := _PY_STUB.search(_expand(name, imports))):
            return match[1]
        if lang == _L.JAVA and (match := _JAVA_STUB.search(_expand(name, imports))):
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

    def _subclass(
        self, caller: Node, source: Source, imports: Mapping[str, str]
    ) -> Iterator[RpcEdge]:
        body = caller.parent
        owner = body.parent if body else None
        if owner is None:
            return
        method = _field(caller, cs.FIELD_NAME)
        if owner.type == cs.TS_PY_CLASS_DEFINITION:
            bases = owner.child_by_field_name(cs.FIELD_SUPERCLASSES)
            for base in bases.named_children if bases else ():
                if match := _PY_BASE.search(
                    _expand(safe_decode_text(base) or "", imports)
                ):
                    if op := self._operation(match[1], method, _L.PYTHON):
                        yield RpcEdge(source, match[1], op, True)
        if owner.type == cs.TS_CLASS_DECLARATION:
            base = owner.child_by_field_name(cs.FIELD_SUPERCLASS)
            if base is None or not base.named_children:
                return
            name = safe_decode_text(base.named_children[0]) or ""
            if match := _JAVA_BASE.search(_expand(name, imports)):
                if not self.methods(match[1]) and _JAVA_OVERRIDE not in (
                    safe_decode_text(caller.named_children[0]) or ""
                ):
                    return
                if op := self._operation(match[1], method, _L.JAVA):
                    yield RpcEdge(source, match[1], op, True)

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

    def _registered(
        self,
        node: Node,
        lang: cs.SupportedLanguage,
        module: str,
        imports: Mapping[str, str],
        bindings: dict[str, Node | None],
        scope: str,
    ) -> Iterator[RpcEdge]:
        arguments = node.child_by_field_name(cs.FIELD_ARGUMENTS)
        if arguments is None or arguments.named_child_count < 2:
            return
        first, second = arguments.named_children[:2]
        if lang == _L.PYTHON:
            match = _PY_ADD.search(_expand(_qualified_call(node), imports))
            if not match:
                return
            impl = bindings.get(safe_decode_text(first) or "", first)
            if impl is None or impl.type != cs.TS_PY_CALL:
                return
            ctor = _qualified_call(impl)
            owner = (
                _expand(ctor, imports)
                if ctor.split(cs.SEPARATOR_DOT)[0] in imports
                else f"{module}.{ctor}"
            )
            prefix = owner + cs.SEPARATOR_DOT
            for qn, label in self._registry.find_with_prefix(owner):
                if (
                    label == NodeType.METHOD
                    and cs.SEPARATOR_DOT not in qn[len(prefix) :]
                ):
                    if op := self._operation(match[1], qn[len(prefix) :], lang):
                        yield RpcEdge(
                            (label, cs.KEY_QUALIFIED_NAME, qn), match[1], op, True
                        )
        elif lang in _JS and _call(node)[1] == _JS_ADD:
            service = _JS_SERVICE.fullmatch(safe_decode_text(first) or "")
            key = safe_decode_text(second) or ""
            impl = bindings.get(key, second)
            if impl == second and second.type == cs.TS_IDENTIFIER:
                impl = self._module_object(node, key)
                scope = module
            if service is None or impl is None or impl.type != cs.TS_OBJECT:
                return
            for prop in impl.named_children:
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
                    qn = imports.get(target, f"{module}.{target}")
                label = self._registry.get(qn)
                if label in (NodeType.FUNCTION, NodeType.METHOD) and (
                    op := self._operation(service[1], name, lang)
                ):
                    yield RpcEdge(
                        (label, cs.KEY_QUALIFIED_NAME, qn), service[1], op, True
                    )

    def edges(
        self,
        caller: Node,
        source: Source,
        module: str,
        lang: cs.SupportedLanguage,
        has_own_pass: Callable[[Node], bool],
    ) -> Iterator[RpcEdge]:
        imports = self._imports.import_mapping.get(module, {})
        if lang == _L.PYTHON:
            if not any(_PY_SUFFIX in target for target in imports.values()):
                return
        elif lang in _JS:
            if not any(
                target in _JS_IMPORTS or _JS_GRPC in target
                for target in imports.values()
            ) and _JS_ADD.encode() not in (caller.text or b""):
                return
        elif lang == _L.JAVA:
            if source[0] != cs.NodeLabel.METHOD and _GRPC not in (caller.text or b""):
                return
        elif lang == _L.GO:
            if not imports or b"Client" not in (caller.text or b""):
                return
        else:
            return
        if source[0] == cs.NodeLabel.METHOD and lang in (_L.PYTHON, _L.JAVA):
            yield from self._subclass(caller, source, imports)
        if (
            lang == _L.JAVA
            and _GRPC not in (caller.text or b"")
            and not any(_GRPC.decode() in target for target in imports.values())
        ):
            return
        bindings: dict[str, Node | None] = {}
        params = caller.child_by_field_name(cs.FIELD_PARAMETERS)
        for param in params.named_children if params else ():
            if param.type == cs.TS_IDENTIFIER:
                bindings[safe_decode_text(param) or ""] = None
            else:
                for child in param.named_children:
                    if child.type == cs.TS_IDENTIFIER:
                        bindings[safe_decode_text(child) or ""] = None
                        if lang != _L.GO:
                            break
        expires: list[tuple[int, str, Node | None]] = []
        for node, end in _visits(caller, has_own_pass):
            while expires and expires[-1][0] <= node.start_byte:
                _, key, old = expires.pop()
                bindings[key] = old
            if node.type not in _CALLS:
                if node.type in _DECLARATIONS:
                    key = _field(node, cs.FIELD_NAME)
                    value = _one(node.child_by_field_name(cs.FIELD_VALUE))
                else:
                    key = (
                        safe_decode_text(_one(node.child_by_field_name(cs.FIELD_LEFT)))
                        or ""
                    )
                    value = _one(node.child_by_field_name(cs.FIELD_RIGHT))
                if key:
                    if lang != _L.PYTHON:
                        expires.append((end, key, bindings.get(key)))
                    if value and value.type == cs.TS_IDENTIFIER:
                        value = bindings.get(safe_decode_text(value) or "")
                    bindings[key] = value
                continue
            recv, method = _call(node)
            if (
                method == _JS_ADD
                or lang == _L.PYTHON
                and "Servicer_to_server" in _expand(method, imports)
            ):
                yield from self._registered(
                    node, lang, module, imports, bindings, source[2]
                )
            if recv is None:
                continue
            value = bindings.get(safe_decode_text(recv) or "", recv)
            stem = self._client(value, lang, module, imports, bindings)
            if stem and (op := self._operation(stem, method, lang)):
                yield RpcEdge(source, stem, op)
