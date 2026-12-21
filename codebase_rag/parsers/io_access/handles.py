"""Lean (non-Python) resource-handle resolution shared by io_access and flow_access."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import cpp_declarator_name, safe_decode_text
from .constants import DYNAMIC_TARGET, IODirection, ResourceKind
from .descriptor import LanguageDescriptor
from .extract import (
    call_name,
    literal_target,
    positional_arg_node,
    rust_unwrap_result,
    string_literal,
)
from .models import ArgHandleSink, HandleBinding, HandleConstructor
from .registry import (
    IO_ARG_HANDLE_SINKS,
    IO_CALL_HANDLE_WRAPPERS,
    IO_HANDLE_DERIVES,
    IO_IDENTITY_UNWRAP_CALLS,
    IO_IDENTITY_UNWRAP_NEW_TYPES,
    IO_LEAN_HANDLE_CONSTRUCTORS,
    IO_LEAN_HANDLE_METHODS,
    IO_NEW_HANDLE_CONSTRUCTORS,
    IO_NEW_HANDLE_WRAPPERS,
    IO_TYPE_HANDLE_CONSTRUCTORS,
)
from .shared import resolve_sink


class LeanHandleTables(NamedTuple):
    """Per-language registry tables for lean handle resolution."""

    ctors: dict[str, HandleConstructor]
    new_ctors: dict[str, HandleConstructor]
    new_wrappers: frozenset[str]
    call_wrappers: dict[str, str]
    type_ctors: dict[str, ResourceKind]
    methods: dict[ResourceKind, dict[str, IODirection]]
    identity_calls: frozenset[str]
    identity_new_types: dict[str, ResourceKind]
    arg_sinks: dict[str, ArgHandleSink]

    @property
    def has_ctors(self) -> bool:
        return bool(self.ctors or self.new_ctors or self.type_ctors)


def lean_handle_tables(language: cs.SupportedLanguage) -> LeanHandleTables:
    return LeanHandleTables(
        ctors={c.callee: c for c in IO_LEAN_HANDLE_CONSTRUCTORS.get(language, ())},
        new_ctors=IO_NEW_HANDLE_CONSTRUCTORS.get(language, {}),
        new_wrappers=IO_NEW_HANDLE_WRAPPERS.get(language, frozenset()),
        call_wrappers=IO_CALL_HANDLE_WRAPPERS.get(language, {}),
        type_ctors=IO_TYPE_HANDLE_CONSTRUCTORS.get(language, {}),
        methods=IO_LEAN_HANDLE_METHODS.get(language, {}),
        identity_calls=IO_IDENTITY_UNWRAP_CALLS.get(language, frozenset()),
        identity_new_types=IO_IDENTITY_UNWRAP_NEW_TYPES.get(language, {}),
        arg_sinks=IO_ARG_HANDLE_SINKS.get(language, {}),
    )


class HandleResolveEnv(NamedTuple):
    """Parameters governing handle resolution for one walk context.

    `io_access` resolves single bindings with call wrappers, derives, RPC
    clients, and READ-only handles enabled; `flow_access` resolves multi-valued
    branch-merged handle sets and filters out READ-only handles.
    """

    descriptor: LanguageDescriptor
    tables: LeanHandleTables
    import_map: dict[str, str]
    local_names: Collection[str]
    lookup: Callable[[str], frozenset[HandleBinding]]
    skip_read_only: bool = False
    sinks_require_import: bool = False
    case_insensitive: bool = False
    follow_call_wrappers: bool = False
    follow_derives: bool = False
    allow_unnamed_new_type: bool = False
    rpc_fallback: Callable[[str], HandleBinding | None] | None = None


def new_type_node(node: Node, *, allow_unnamed_fallback: bool = True) -> Node | None:
    """Constructed type node of a `new` expression (with Scala fallback)."""
    type_node = node.child_by_field_name(cs.TS_FIELD_TYPE)
    if type_node is not None or not allow_unnamed_fallback:
        return type_node
    args = node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    return next(
        (
            c
            for c in node.named_children
            if (args is None or c.id != args.id) and c.type != cs.TS_COMMENT
        ),
        None,
    )


def first_string_arg(args: Node | None, descriptor: LanguageDescriptor) -> str:
    """First string literal inside a constructor argument list, else `<dynamic>`."""
    if args is None:
        return DYNAMIC_TARGET
    for child in args.named_children:
        if child.type == descriptor.string_type:
            return string_literal(
                child, descriptor.string_type, descriptor.string_content_type
            )
    return DYNAMIC_TARGET


def decl_type_is_handle(decl: Node | None, type_ctors: dict[str, ResourceKind]) -> bool:
    """Whether `decl` is a C++ declaration whose written type is a handle ctor."""
    if decl is None or decl.type != cs.TS_CPP_DECLARATION:
        return False
    type_name = safe_decode_text(decl.child_by_field_name(cs.TS_FIELD_TYPE))
    return type_name is not None and type_name in type_ctors


def type_decl_handle_bindings(
    node: Node,
    descriptor: LanguageDescriptor,
    type_ctors: dict[str, ResourceKind],
) -> list[tuple[str, HandleBinding]]:
    """`(name, HandleBinding)` pairs for C++ declaration-constructor streams.

    Handles `std::ifstream in("x.txt")` (init_declarator) and the most-vexing-parse
    form `std::ifstream dyn(path)` (function_declarator -> `<dynamic>`).
    """
    type_name = safe_decode_text(node.child_by_field_name(cs.TS_FIELD_TYPE))
    kind = type_ctors.get(type_name) if type_name is not None else None
    if kind is None:
        return []
    out: list[tuple[str, HandleBinding]] = []
    for child in node.named_children:
        if child.type == cs.TS_CPP_INIT_DECLARATOR:
            identity = first_string_arg(
                child.child_by_field_name(cs.FIELD_VALUE), descriptor
            )
        elif child.type == cs.TS_CPP_FUNCTION_DECLARATOR:
            identity = DYNAMIC_TARGET
        else:
            continue
        name = cpp_declarator_name(child.child_by_field_name(cs.FIELD_DECLARATOR))
        if name is not None:
            out.append((name, HandleBinding(kind=kind, identity=identity)))
    return out


def _is_identity_carrier(
    arg: Node,
    descriptor: LanguageDescriptor,
    tables: LeanHandleTables,
    import_map: dict[str, str],
    *,
    allow_unnamed_new_type: bool,
) -> bool:
    if tables.identity_calls and arg.type == descriptor.call_type:
        raw = call_name(arg)
        # Includes static-imported bare factories (`Path.of` -> `of("cfg")`).
        # Membership is intentionally not shadow-aware in this lightweight path (#1216).
        if raw is not None and (
            raw in tables.identity_calls or import_map.get(raw) in tables.identity_calls
        ):
            return True
    if tables.identity_new_types and arg.type == descriptor.new_expression_type:
        inner = new_type_node(arg, allow_unnamed_fallback=allow_unnamed_new_type)
        inner_name = safe_decode_text(inner)
        return inner_name is not None and inner_name in tables.identity_new_types
    return False


def ctor_identity(
    call_node: Node,
    ctor: HandleConstructor,
    descriptor: LanguageDescriptor,
    tables: LeanHandleTables,
    import_map: dict[str, str],
    *,
    allow_unnamed_new_type: bool = True,
) -> str:
    """Resolve a constructor's literal target, unwrapping one factory/`new File` level."""
    identity = literal_target(
        call_node, ctor.target_arg, ctor.target_kw, descriptor=descriptor
    )
    if identity != DYNAMIC_TARGET or ctor.target_arg != 0:
        return identity
    arg = positional_arg_node(call_node, 0, None)
    if arg is not None and _is_identity_carrier(
        arg,
        descriptor,
        tables,
        import_map,
        allow_unnamed_new_type=allow_unnamed_new_type,
    ):
        return literal_target(arg, 0, descriptor=descriptor)
    return identity


def resolve_lean_handles(
    value: Node | None, env: HandleResolveEnv
) -> frozenset[HandleBinding]:
    """Resolve the resource handle(s) an RHS expression yields."""
    if value is None:
        return frozenset()
    node = rust_unwrap_result(value)
    d = env.descriptor
    if node.type == d.call_type:
        return _handles_from_call(node, env)
    if d.new_expression_type is not None and node.type == d.new_expression_type:
        return _handles_from_new(node, env)
    if node.type == d.identifier_type and (name := safe_decode_text(node)) is not None:
        return env.lookup(name)
    return frozenset()


def _resolve_in_env[T](
    raw: str, mapping: dict[str, T], env: HandleResolveEnv
) -> T | None:
    return resolve_sink(
        raw,
        env.import_map,
        mapping,
        env.local_names,
        sinks_require_import=env.sinks_require_import,
        scope_separator=env.descriptor.scope_separator,
        case_insensitive=env.case_insensitive,
    )


def _derived_handles(raw: str, env: HandleResolveEnv) -> frozenset[HandleBinding]:
    receiver, sep, method = raw.rpartition(cs.SEPARATOR_DOT)
    if not sep:
        return frozenset()
    return frozenset(
        parent
        for parent in env.lookup(receiver)
        if method in IO_HANDLE_DERIVES.get(parent.kind, frozenset())
    )


def _handles_from_call(node: Node, env: HandleResolveEnv) -> frozenset[HandleBinding]:
    raw = call_name(node)
    if raw is None:
        return frozenset()
    if (
        env.follow_call_wrappers
        and env.tables.call_wrappers
        and _resolve_in_env(raw, env.tables.call_wrappers, env) is not None
    ):
        return resolve_lean_handles(positional_arg_node(node, 0, None), env)
    if env.follow_derives and (derived := _derived_handles(raw, env)):
        return derived
    if env.rpc_fallback is not None and (rpc := env.rpc_fallback(raw)) is not None:
        return frozenset({rpc})
    ctor = _resolve_in_env(raw, env.tables.ctors, env)
    if ctor is None or (env.skip_read_only and ctor.direction == IODirection.READ):
        return frozenset()
    identity = ctor_identity(
        node,
        ctor,
        env.descriptor,
        env.tables,
        env.import_map,
        allow_unnamed_new_type=env.allow_unnamed_new_type,
    )
    return frozenset({HandleBinding(kind=ctor.kind, identity=identity)})


def _handles_from_new(node: Node, env: HandleResolveEnv) -> frozenset[HandleBinding]:
    d = env.descriptor
    type_name = safe_decode_text(
        new_type_node(node, allow_unnamed_fallback=env.allow_unnamed_new_type)
    )
    if type_name is None:
        return frozenset()
    if type_name in env.tables.new_wrappers:
        inner = resolve_lean_handles(positional_arg_node(node, 0, None), env)
        if inner:
            return inner
    ctor = env.tables.new_ctors.get(type_name)
    if ctor is None:
        kind = env.tables.identity_new_types.get(type_name)
        if kind is None:
            return frozenset()
        return frozenset(
            {HandleBinding(kind=kind, identity=literal_target(node, 0, descriptor=d))}
        )
    if env.skip_read_only and ctor.direction == IODirection.READ:
        return frozenset()
    if ctor.handle_arg is not None:
        inner = positional_arg_node(node, ctor.handle_arg, d.argument_wrapper_type)
        parents = resolve_lean_handles(inner, env)
        if not parents:
            return frozenset({HandleBinding(kind=ctor.kind, identity=DYNAMIC_TARGET)})
        return frozenset(
            HandleBinding(kind=ctor.kind, identity=p.identity) for p in parents
        )
    identity = ctor_identity(
        node,
        ctor,
        d,
        env.tables,
        env.import_map,
        allow_unnamed_new_type=env.allow_unnamed_new_type,
    )
    return frozenset({HandleBinding(kind=ctor.kind, identity=identity)})
