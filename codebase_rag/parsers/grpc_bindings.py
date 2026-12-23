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
_JS_SERVICE = re.compile(r"^(?:\w+\.)*([A-Z]\w*?)(?:\.service|Service)$")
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


def _is_named_scope(node: Node, lang: cs.SupportedLanguage) -> bool:
    if node.type in (
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_FUNCTION_DECLARATION,
    ):
        return True
    return lang in _JS and node.type == cs.TS_CLASS_DECLARATION


def _is_nested_scope(node: Node, lang: cs.SupportedLanguage) -> bool:
    return node.type in _SCOPES or (
        lang in _JS and node.type == cs.TS_CLASS_DECLARATION
    )


def _skips_nested_body(node: Node, has_own_pass: Callable[[Node], bool]) -> bool:
    return node.type in (
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_CLASS_DECLARATION,
    ) or has_own_pass(node)


def _is_visit_target(node: Node) -> bool:
    return (
        node.type in _CALLS or node.type in _ASSIGNMENTS or node.type in _DECLARATIONS
    )


def _visits(
    caller: Node,
    lang: cs.SupportedLanguage,
    has_own_pass: Callable[[Node], bool],
) -> Iterator[tuple[Node, int]]:
    body = caller.child_by_field_name(cs.FIELD_BODY) or caller
    pending = [(body, body.end_byte)]
    while pending:
        node, end = pending.pop()
        if node != body and _is_nested_scope(node, lang):
            if _is_named_scope(node, lang):
                yield node, end
            if _skips_nested_body(node, has_own_pass):
                continue
        if node.type in (cs.TS_GO_BLOCK, cs.TS_STATEMENT_BLOCK):
            end = node.end_byte
        if _is_visit_target(node):
            yield node, end
        pending.extend((child, end) for child in reversed(node.named_children))


class _BindingCtx(NamedTuple):
    lang: cs.SupportedLanguage
    module: str
    imports: Mapping[str, str]
    bindings: dict[str, Node | None]
    enclosing: Mapping[str, Node | None]


_JS_LOAD_METHODS = ("loadPackageDefinition", "load")
_JS_UNWRAP_EXPR = (
    cs.TS_PARENTHESIZED_EXPRESSION,
    cs.TS_AS_EXPRESSION,
    cs.TS_NON_NULL_EXPRESSION,
    cs.TS_SATISFIES_EXPRESSION,
)
_SIMPLE_TARGETS = (
    cs.TS_IDENTIFIER,
    cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN,
    cs.TS_PY_ATTRIBUTE,
    cs.TS_MEMBER_EXPRESSION,
    cs.TS_GO_SELECTOR_EXPRESSION,
)
_IGNORED_TARGETS = (
    cs.TS_PY_SUBSCRIPT,
    cs.TS_SUBSCRIPT_EXPRESSION,
    cs.TS_GO_INDEX_EXPRESSION,
)
type _Expiry = tuple[int, str, bool, Node | None]


def _target_keys(node: Node) -> Iterator[str]:
    if node.type in _SIMPLE_TARGETS:
        if text := safe_decode_text(node):
            yield text
        return
    if node.type == cs.TS_PAIR_PATTERN:
        if (val := node.child_by_field_name(cs.FIELD_VALUE)) is not None:
            yield from _target_keys(val)
        return
    if node.type in (cs.TS_ASSIGNMENT_PATTERN, cs.TS_OBJECT_ASSIGNMENT_PATTERN):
        if (left := node.child_by_field_name(cs.FIELD_LEFT)) is not None:
            yield from _target_keys(left)
        return
    if node.type in _IGNORED_TARGETS:
        return
    for child in node.named_children:
        yield from _target_keys(child)


def _js_require_target(node: Node | None) -> str | None:
    if node is None or node.type != cs.TS_CALL_EXPRESSION:
        return None
    recv, method = _call(node)
    if recv is not None or method != "require":
        return None
    args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.named_child_count != 1:
        return None
    raw = safe_decode_text(args.named_children[0]) or ""
    if len(raw) >= 2 and raw[0] in ("'", '"') and raw[-1] == raw[0]:
        return raw[1:-1]
    return None


def _is_grpc_import_spec(spec: str | None) -> bool:
    return spec is not None and spec.replace("/", ".") in _JS_IMPORTS


def _js_is_grpc_module_binding(name: str, ctx: _BindingCtx, *, local: bool) -> bool:
    if local and name in ctx.bindings:
        return _is_grpc_import_spec(
            _js_require_target(_unwrap_js_base(ctx.bindings[name]))
        )
    return ctx.imports.get(name) in _JS_IMPORTS


def _js_is_grpc_member_binding(
    name: str, member: str, ctx: _BindingCtx, *, local: bool
) -> bool:
    if local and name in ctx.bindings:
        return _is_grpc_import_spec(
            _js_require_target(_unwrap_js_base(ctx.bindings[name]))
        )
    target = ctx.imports.get(name, "")
    return any(target == f"{imp}.{member}" for imp in _JS_IMPORTS)


def _has_js_credentials(node: Node, ctx: _BindingCtx) -> bool:
    args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.named_child_count < 2:
        return False
    credentials = args.named_children[1]
    if credentials.type != cs.TS_CALL_EXPRESSION:
        return False
    parts = _qualified_call(credentials).split(cs.SEPARATOR_DOT)
    if len(parts) == 3 and parts[1] == _JS_CREDENTIALS:
        return _js_is_grpc_module_binding(parts[0], ctx, local=True)
    if len(parts) == 2:
        return _js_is_grpc_member_binding(parts[0], _JS_CREDENTIALS, ctx, local=True)
    return False


def _unwrap_js_base(node: Node | None) -> Node | None:
    while node is not None:
        if node.type == cs.TS_MEMBER_EXPRESSION:
            node = node.child_by_field_name(cs.FIELD_OBJECT)
        elif node.type in _JS_UNWRAP_EXPR and node.named_children:
            node = node.named_children[0]
        else:
            return node
    return None


def _is_js_grpc_load_call(node: Node, ctx: _BindingCtx, *, local: bool) -> bool:
    if node.type != cs.TS_CALL_EXPRESSION:
        return False
    recv, method = _call(node)
    if method not in _JS_LOAD_METHODS:
        return False
    if recv is None:
        return _js_is_grpc_member_binding(method, method, ctx, local=local)
    recv_name = safe_decode_text(recv) or ""
    return _js_is_grpc_module_binding(recv_name, ctx, local=local)


def _root_node(node: Node) -> Node:
    while (parent := node.parent) is not None:
        node = parent
    return node


def _may_use_grpc(
    caller: Node,
    source: Source,
    lang: cs.SupportedLanguage,
    imports: Mapping[str, str],
    root_has_client: Callable[[], bool],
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
        return bool(imports) and (b"Client" in text or root_has_client())
    return False


def _is_excluded_block(
    node: Node, body: Node, target_span: tuple[int, int] | None
) -> bool:
    if node == body or node.type not in (cs.TS_GO_BLOCK, cs.TS_STATEMENT_BLOCK):
        return False
    if target_span is None:
        return True
    return not (node.start_byte <= target_span[0] and target_span[1] <= node.end_byte)


def _is_enclosing_scope(node: Node, lang: cs.SupportedLanguage) -> bool:
    if node.parent is None:
        return True
    if node.type in _SCOPES and node.type != cs.TS_PY_CLASS_DEFINITION:
        return True
    return lang == _L.JAVA and node.type == cs.TS_CLASS_DECLARATION


def _lookup_frame_binding(
    ident: str,
    chain: list[int],
    frames: dict[int, dict[str, Node | None]],
    outer: Mapping[str, Node | None],
) -> tuple[bool, Node | None]:
    for blk in reversed(chain):
        if ident in frames[blk]:
            return True, frames[blk][ident]
    if ident in outer:
        return True, outer[ident]
    return False, None


def _binding_pairs(
    node: Node,
    lang: cs.SupportedLanguage,
    chain: list[int],
    frames: dict[int, dict[str, Node | None]],
    outer: Mapping[str, Node | None],
) -> list[tuple[str, Node | None]]:
    targets, rhs = _assignment_targets(node)
    if not targets:
        return []
    if len(targets) == 1 and targets[0].type in _SIMPLE_TARGETS:
        key = safe_decode_text(targets[0]) or ""
        if not key:
            return []
        value = _one(rhs)
        if value is not None and value.type == cs.TS_IDENTIFIER:
            found, resolved = _lookup_frame_binding(
                safe_decode_text(value) or "", chain, frames, outer
            )
            if found:
                value = resolved
        return [(key, value)]
    bound_value = (
        rhs
        if lang in _JS
        and node.type == cs.TS_VARIABLE_DECLARATOR
        and _js_require_target(rhs) is not None
        else None
    )
    return [(key, bound_value) for target in targets for key in _target_keys(target)]


class _ScopeFrames(NamedTuple):
    frames: dict[int, dict[str, Node | None]]
    ancestors: dict[int, list[int]]
    order: list[int]
    excluded: set[int]


def _enter_scope_block(
    node: Node,
    block_id: int,
    body: Node,
    target_span: tuple[int, int] | None,
    state: _ScopeFrames,
) -> int:
    excluded = block_id in state.excluded or _is_excluded_block(node, body, target_span)
    state.ancestors[node.id] = [*state.ancestors[block_id], node.id]
    state.frames[node.id] = {}
    if excluded:
        state.excluded.add(node.id)
    else:
        state.order.append(node.id)
    return node.id


def _record_nested_scope_name(
    node: Node, lang: cs.SupportedLanguage, frame: dict[str, Node | None]
) -> None:
    if _is_named_scope(node, lang) and (name := _field(node, cs.FIELD_NAME)):
        frame[name] = None


def _apply_scope_binding(
    node: Node,
    lang: cs.SupportedLanguage,
    block_id: int,
    state: _ScopeFrames,
    outer: Mapping[str, Node | None],
) -> None:
    chain = state.ancestors[block_id]
    pairs = _binding_pairs(node, lang, chain, state.frames, outer)
    if not pairs:
        return
    is_block = _is_block_declaration(node, lang)
    in_excluded = block_id in state.excluded
    for key, val in pairs:
        blk = (
            chain[-1]
            if is_block
            else next((b for b in reversed(chain) if key in state.frames[b]), chain[0])
        )
        if in_excluded and blk not in state.excluded:
            state.frames[blk][key] = None
        else:
            state.frames[blk][key] = None if key in state.frames[blk] else val


def _scan_scope_bindings(
    scope: Node,
    lang: cs.SupportedLanguage,
    bindings: dict[str, Node | None],
    target_span: tuple[int, int] | None = None,
) -> None:
    body = scope.child_by_field_name(cs.FIELD_BODY) or scope
    root_frame: dict[str, Node | None] = (
        _init_param_bindings(scope, lang) if scope.parent is not None else {}
    )
    state = _ScopeFrames({body.id: root_frame}, {body.id: [body.id]}, [body.id], set())
    pending: list[tuple[Node, int]] = [(body, body.id)]
    while pending:
        node, block_id = pending.pop()
        if node != body and _is_nested_scope(node, lang):
            _record_nested_scope_name(node, lang, state.frames[block_id])
            continue
        if node != body and node.type in (cs.TS_GO_BLOCK, cs.TS_STATEMENT_BLOCK):
            block_id = _enter_scope_block(node, block_id, body, target_span, state)
        if node.type in _ASSIGNMENTS or node.type in _DECLARATIONS:
            _apply_scope_binding(node, lang, block_id, state, bindings)
            continue
        pending.extend((child, block_id) for child in reversed(node.named_children))
    for blk in state.order:
        bindings.update(state.frames[blk])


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


def _bind_none_keys(node: Node, bindings: dict[str, Node | None]) -> None:
    for key in _target_keys(node):
        bindings[key] = None


def _bind_param_identifiers(
    param: Node, lang: cs.SupportedLanguage, bindings: dict[str, Node | None]
) -> None:
    if lang == _L.GO:
        for name in param.children_by_field_name(cs.FIELD_NAME):
            _bind_none_keys(name, bindings)
        return
    target = param.child_by_field_name(cs.FIELD_PATTERN) or param.child_by_field_name(
        cs.FIELD_NAME
    )
    if target is not None:
        _bind_none_keys(target, bindings)
        return
    if lang in _JS:
        _bind_none_keys(param, bindings)
        return
    for child in param.named_children:
        if child.type == cs.TS_IDENTIFIER:
            bindings[safe_decode_text(child) or ""] = None
            return


def _is_block_declaration(node: Node, lang: cs.SupportedLanguage) -> bool:
    if lang == _L.PYTHON:
        return False
    if node.type == cs.TS_VARIABLE_DECLARATOR:
        return node.parent is None or node.parent.type != cs.TS_VARIABLE_DECLARATION
    return node.type in (cs.TS_GO_VAR_SPEC, cs.TS_GO_SHORT_VAR_DECLARATION)


def _set_binding(
    key: str,
    value: Node | None,
    end: int,
    is_block: bool,
    bindings: dict[str, Node | None],
    expires: list[_Expiry],
) -> None:
    if not key:
        return
    if is_block:
        expires.append((end, key, key in bindings, bindings.get(key)))
    bindings[key] = value


def _assignment_targets(node: Node) -> tuple[list[Node], Node | None]:
    if node.type in _DECLARATIONS:
        return node.children_by_field_name(cs.FIELD_NAME), node.child_by_field_name(
            cs.FIELD_VALUE
        )
    left = node.child_by_field_name(cs.FIELD_LEFT)
    rhs = node.child_by_field_name(cs.FIELD_RIGHT)
    if left is None:
        return [], rhs
    if left.type == cs.TS_GO_EXPRESSION_LIST:
        return list(left.named_children), rhs
    return [left], rhs


def _resolve_simple_binding(
    rhs: Node | None, bindings: dict[str, Node | None]
) -> Node | None:
    value = _one(rhs)
    if value is not None and value.type == cs.TS_IDENTIFIER:
        ident = safe_decode_text(value) or ""
        if ident in bindings:
            return bindings[ident]
    return value


def _record_binding(
    node: Node,
    end: int,
    lang: cs.SupportedLanguage,
    bindings: dict[str, Node | None],
    expires: list[_Expiry],
) -> None:
    if _is_named_scope(node, lang):
        _set_binding(
            _field(node, cs.FIELD_NAME), None, end, lang in _JS, bindings, expires
        )
        return
    targets, rhs = _assignment_targets(node)
    if not targets:
        return
    is_block = _is_block_declaration(node, lang)
    if len(targets) == 1 and targets[0].type in _SIMPLE_TARGETS:
        key = safe_decode_text(targets[0]) or ""
        value = _resolve_simple_binding(rhs, bindings)
        _set_binding(key, value, end, is_block, bindings, expires)
        return
    bound_value = (
        rhs
        if lang in _JS
        and node.type == cs.TS_VARIABLE_DECLARATOR
        and _js_require_target(rhs) is not None
        else None
    )
    for key in (k for target in targets for k in _target_keys(target)):
        _set_binding(key, bound_value, end, is_block, bindings, expires)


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
        self._active_root: Node | None = None
        self._root_tokens: tuple[bool, bool] | None = None
        self._module_bindings: (
            tuple[cs.SupportedLanguage, dict[str, Node | None]] | None
        ) = None

    def reset(self) -> None:
        self._methods = None
        self._active_root = None
        self._root_tokens = None
        self._module_bindings = None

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

    def _is_js_grpc_expr(
        self,
        expr: Node | None,
        anchor: Node,
        ctx: _BindingCtx,
        seen: set[str],
        *,
        local: bool,
    ) -> bool:
        base = _unwrap_js_base(expr)
        if base is None:
            return False
        if _is_js_grpc_load_call(base, ctx, local=local):
            return True
        if base.type != cs.TS_IDENTIFIER:
            return False
        ident = safe_decode_text(base) or ""
        return bool(ident) and self._js_has_grpc_provenance(
            ident, anchor, ctx, seen, local=local
        )

    def _js_has_grpc_provenance(
        self,
        root: str,
        anchor: Node,
        ctx: _BindingCtx,
        seen: set[str],
        *,
        local: bool,
    ) -> bool:
        if root in seen:
            return False
        next_seen = seen | {root}
        if local and root in ctx.bindings:
            bound = ctx.bindings[root]
            req = _js_require_target(_unwrap_js_base(bound))
            if req is not None and not _is_grpc_import_spec(req):
                return True
            return self._is_js_grpc_expr(bound, anchor, ctx, next_seen, local=True)
        if root in ctx.imports:
            return True
        found, mod_val = self._module_binding(anchor, root)
        if found:
            return self._is_js_grpc_expr(mod_val, anchor, ctx, next_seen, local=False)
        return False

    def _normalize_js_stem(self, name: str) -> str:
        if not self.methods(name) and name.endswith("Client"):
            trimmed = name.removesuffix("Client")
            if trimmed:
                return trimmed
        return name

    def _js_client(self, node: Node, ctx: _BindingCtx) -> str | None:
        ctor = _field(node, cs.FIELD_CONSTRUCTOR)
        match = _JS_CLIENT.fullmatch(ctor)
        if not match:
            return None
        stem = self._normalize_js_stem(match[1])
        root = ctor.partition(cs.SEPARATOR_DOT)[0]
        if not self._js_has_grpc_provenance(root, node, ctx, set(), local=True):
            if root in ctx.bindings or self._module_binding(node, root)[0]:
                return None
            return stem if _has_js_credentials(node, ctx) else None
        if self.methods(stem):
            return stem
        # A dynamic grpc-js load may read the proto at runtime. A
        # qualified constructor by itself could instantiate any class.
        return stem if _has_js_credentials(node, ctx) else None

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
            return self._js_client(node, ctx)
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
    def _module_declarators(node: Node) -> Iterator[Node]:
        while (parent := node.parent) is not None:
            node = parent
        for statement in node.named_children:
            target = (
                statement.child_by_field_name(cs.FIELD_DECLARATION)
                if statement.type == cs.TS_EXPORT_STATEMENT
                else statement
            )
            if target is None:
                continue
            for declaration in target.named_children:
                if declaration.type == cs.TS_VARIABLE_DECLARATOR:
                    yield declaration

    @classmethod
    def _module_binding(cls, node: Node, name: str) -> tuple[bool, Node | None]:
        found = False
        value: Node | None = None
        for declaration in cls._module_declarators(node):
            name_node = declaration.child_by_field_name(cs.FIELD_NAME)
            if name_node is not None and name in _target_keys(name_node):
                found = True
                value = declaration.child_by_field_name(cs.FIELD_VALUE)
        return found, value

    @classmethod
    def _module_object(cls, node: Node, name: str) -> Node | None:
        for declaration in cls._module_declarators(node):
            if _field(declaration, cs.FIELD_NAME) == name:
                return declaration.child_by_field_name(cs.FIELD_VALUE)
        return None

    def _py_registered(
        self, node: Node, first: Node, ctx: _BindingCtx
    ) -> Iterator[RpcEdge]:
        callee = _qualified_call(node)
        head = callee.partition(cs.SEPARATOR_DOT)[0]
        if head in ctx.bindings or head in ctx.enclosing:
            return
        match = _PY_ADD.search(_expand(callee, ctx.imports))
        if not match:
            return
        key = safe_decode_text(first) or ""
        impl = (
            ctx.bindings[key] if key in ctx.bindings else ctx.enclosing.get(key, first)
        )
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
        if key in ctx.bindings:
            impl = ctx.bindings[key]
        elif key in ctx.enclosing:
            impl = ctx.enclosing[key]
            scope = ctx.module
        elif second.type == cs.TS_IDENTIFIER:
            impl = self._module_object(node, key)
            scope = ctx.module
        else:
            impl = second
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

    def _sync_root(self, root: Node) -> None:
        if self._active_root != root:
            self._active_root = root
            self._root_tokens = None
            self._module_bindings = None

    def _root_token_flags(self, caller: Node) -> tuple[bool, bool]:
        root = _root_node(caller)
        self._sync_root(root)
        if self._root_tokens is None:
            raw = root.text or b""
            self._root_tokens = (b"Client" in raw, _GRPC in raw)
        return self._root_tokens

    def _cached_module_bindings(
        self, root: Node, lang: cs.SupportedLanguage
    ) -> dict[str, Node | None]:
        self._sync_root(root)
        if self._module_bindings is not None and self._module_bindings[0] == lang:
            return self._module_bindings[1]
        cached: dict[str, Node | None] = {}
        _scan_scope_bindings(root, lang, cached)
        self._module_bindings = (lang, cached)
        return cached

    def _enclosing_bindings(
        self, caller: Node, lang: cs.SupportedLanguage
    ) -> dict[str, Node | None]:
        scopes: list[Node] = []
        in_block = False
        parent = caller.parent
        while parent is not None:
            if parent.type in (cs.TS_GO_BLOCK, cs.TS_STATEMENT_BLOCK):
                in_block = True
            if _is_enclosing_scope(parent, lang):
                scopes.append(parent)
            parent = parent.parent
        if not scopes:
            return {}
        scopes.reverse()
        if len(scopes) == 1 and not in_block:
            return self._cached_module_bindings(scopes[0], lang)
        bindings: dict[str, Node | None] = {}
        span = (caller.start_byte, caller.end_byte)
        for scope in scopes:
            if scope.parent is not None:
                bindings.update(_init_param_bindings(scope, lang))
            _scan_scope_bindings(scope, lang, bindings, span)
        return bindings

    @staticmethod
    def _resolve_receiver(
        recv: Node, ctx: _BindingCtx
    ) -> tuple[Node | None, _BindingCtx]:
        key = safe_decode_text(recv) or ""
        if key in ctx.bindings:
            val = ctx.bindings[key]
            if (
                val is not None
                and val.type == cs.TS_IDENTIFIER
                and (ident := safe_decode_text(val) or "") not in ctx.bindings
                and ident in ctx.enclosing
            ):
                return (
                    ctx.enclosing[ident],
                    ctx._replace(bindings=dict(ctx.enclosing)),
                )
            return val, ctx
        if key in ctx.enclosing:
            return ctx.enclosing[key], ctx._replace(bindings=dict(ctx.enclosing))
        return recv, ctx

    def _call_edges(
        self, node: Node, source: Source, ctx: _BindingCtx
    ) -> Iterator[RpcEdge]:
        recv, method = _call(node)
        if _is_registration_call(method, ctx.lang, ctx.imports):
            yield from self._registered(node, ctx, source[2])
        if recv is None:
            return
        value, eval_ctx = self._resolve_receiver(recv, ctx)
        stem = self._client(value, eval_ctx)
        if stem and (op := self._operation(stem, method, ctx.lang)):
            yield RpcEdge(source, stem, op)

    def _skip_java_body(self, caller: Node, imports: Mapping[str, str]) -> bool:
        return (
            _GRPC not in (caller.text or b"")
            and not any(_GRPC.decode() in target for target in imports.values())
            and not self._root_token_flags(caller)[1]
        )

    @staticmethod
    def _expire_bindings(
        expires: list[_Expiry], bindings: dict[str, Node | None], pos: int
    ) -> None:
        while expires and expires[-1][0] <= pos:
            _, key, had_key, old = expires.pop()
            if had_key:
                bindings[key] = old
            else:
                bindings.pop(key, None)

    def edges(
        self,
        caller: Node,
        source: Source,
        module: str,
        lang: cs.SupportedLanguage,
        has_own_pass: Callable[[Node], bool],
    ) -> Iterator[RpcEdge]:
        imports = self._imports.import_mapping.get(module, {})
        if not _may_use_grpc(
            caller, source, lang, imports, lambda: self._root_token_flags(caller)[0]
        ):
            return
        if source[0] == cs.NodeLabel.METHOD and lang in (_L.PYTHON, _L.JAVA):
            yield from self._subclass(caller, source, imports)
        if lang == _L.JAVA and self._skip_java_body(caller, imports):
            return
        ctx = _BindingCtx(
            lang,
            module,
            imports,
            _init_param_bindings(caller, lang),
            self._enclosing_bindings(caller, lang),
        )
        expires: list[_Expiry] = []
        for node, end in _visits(caller, lang, has_own_pass):
            self._expire_bindings(expires, ctx.bindings, node.start_byte)
            if node.type not in _CALLS:
                _record_binding(node, end, lang, ctx.bindings, expires)
                continue
            yield from self._call_edges(node, source, ctx)
