from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...capture import CaptureSelection
from ...language_spec import decode_node_text
from ...services import IngestorProtocol
from ...types_defs import ASTCacheProtocol, PropertyDict
from ..dart.utils import (
    dart_binding_name_and_rhs,
    dart_body_node,
    dart_call_name,
    dart_first_string_arg,
)
from ..import_processor import ImportProcessor
from ..utils import safe_decode_text
from .constants import (
    DYNAMIC_TARGET,
    HTTP_METHOD_OPTION_KEY,
    HTTP_METHOD_OPTION_KEY_URL,
    HTTP_VERB_DIRECTIONS,
    KEY_KIND,
    PY_SCOPE_BOUNDARIES,
    WRITABLE_MEMBER_KINDS,
    IODirection,
    ResourceKind,
)
from .descriptor import LANGUAGE_DESCRIPTORS, LanguageDescriptor
from .env_bindings import (
    EnvAliases,
    destructured_pattern,
    env_mapping_kind,
    object_pattern_reads,
)
from .extract import (
    binding_targets_values,
    call_name,
    definition_header_nodes,
    first_token_arg_string,
    format_call_target,
    head_is_genuine_module,
    is_inline_callback,
    is_require_alias,
    iter_token_tree_calls,
    literal_target,
    mode_direction,
    positional_arg_node,
    python_globally_rebound_before,
    python_lambda_local_names,
    python_locally_assigned_names,
    registry_match,
    scope_seed_nodes,
    string_literal,
)
from .handles import (
    HandleResolveEnv,
    LeanHandleTables,
    lean_handle_tables,
    resolve_lean_handles,
    type_decl_handle_bindings,
)
from .models import (
    PYTHON_URL_GRAMMAR,
    HandleBinding,
    HandleConstructor,
    IOSink,
)
from .py_handles import (
    HandleEnv,
    inherited_python_handle_sets,
    inline_python_handle,
    python_bindings_from_node,
    python_http_method,
    python_receiver_handles,
    python_request_binding,
    python_sends_body,
    python_stream_targets,
    python_walrus_may_not_run,
    sql_direction,
)
from .registry import (
    IO_HANDLE_CONSTRUCTORS,
    IO_HANDLE_METHODS,
    IO_MACRO_SINKS,
    IO_MEMBER_READS,
    IO_SINKS,
    IO_STREAM_SINKS,
    LIBC_STD_STREAMS,
)
from .resource_names import resource_qn
from .shared import (
    binding_pattern_names,
    callable_param_names,
    dart_selector_is_call,
    dart_unwrap_rhs,
    match_member_read,
    match_py_env_subscript,
    resolve_sink,
    stream_chain,
)
from .url_resolution import RequestUrls


class _PyScopeCtx(NamedTuple):
    caller_node: Node
    caller_spec: tuple[str, str, str]
    import_map: dict[str, str]
    sink_by_name: dict[str, IOSink]
    ctor_by_name: dict[str, HandleConstructor]


_DIRECTION_REL = {
    IODirection.READ: cs.RelationshipType.READS_FROM,
    IODirection.WRITE: cs.RelationshipType.WRITES_TO,
}

_LEAN_ASSIGNMENT_TYPES = frozenset(
    {cs.TS_ASSIGNMENT_EXPRESSION, cs.TS_GO_ASSIGNMENT_STATEMENT}
)
_DART_BINDING_TYPES = frozenset(
    {cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION, cs.TS_DART_ASSIGNMENT_EXPRESSION}
)
_PY_BINDING_NODES = frozenset(
    {cs.TS_PY_ASSIGNMENT, cs.TS_PY_NAMED_EXPRESSION, cs.TS_PY_AS_PATTERN}
)
# A node of the Python walk: whether it is a binding to apply after its
# children, and for one, its receiver's handles from before they ran.
type _PyWalkItem = tuple[bool, Node, Mapping[str, Collection[HandleBinding]] | None]
_PY_BRANCH_HEADER_FIELDS: dict[str, str] = {
    cs.TS_PY_WHILE_STATEMENT: cs.TS_FIELD_CONDITION,
    cs.TS_PY_FOR_STATEMENT: cs.TS_FIELD_RIGHT,
    cs.TS_PY_MATCH_STATEMENT: cs.FIELD_SUBJECT,
}
_TS_PY_EXCEPT_GROUP_CLAUSE = "except_group_clause"
_PY_EXCEPT_CLAUSES = frozenset({cs.TS_PY_EXCEPT_CLAUSE, _TS_PY_EXCEPT_GROUP_CLAUSE})
_PY_BRANCHING_STMTS = frozenset(
    {
        cs.TS_PY_IF_STATEMENT,
        cs.TS_PY_FOR_STATEMENT,
        cs.TS_PY_WHILE_STATEMENT,
        cs.TS_PY_TRY_STATEMENT,
        cs.TS_PY_MATCH_STATEMENT,
    }
)


def _is_py_except_group(node: Node) -> bool:
    return node.type == _TS_PY_EXCEPT_GROUP_CLAUSE or any(
        child.type == "*" for child in node.children
    )


# The call hop `dart_call_name` keeps in a receiver (`File().read`).
_DART_CALL_HOP = "()"


def _always_own_pass(_node: Node) -> bool:
    return True


class _LeanHandles(NamedTuple):
    """Per-caller mutable handle state for the lean non-Python walk."""

    tables: LeanHandleTables
    bindings: dict[str, HandleBinding]
    # Go connect-go generated clients (`<pkg>connect.New<Stem>Client`).
    rpc_clients: bool
    # Package struct fields declared with a generated client type: field -> stem.
    rpc_fields: dict[str, str]


class _WalkCtx(NamedTuple):
    """Per-caller immutable context threaded through the lean I/O walk."""

    caller_spec: tuple[str, str, str]
    import_map: dict[str, str]
    sink_by_name: dict[str, IOSink]
    macro_sinks: dict[str, IOSink]
    stream_sinks: dict[str, IOSink]
    member_reads: tuple[tuple[str, ResourceKind], ...]
    descriptor: LanguageDescriptor
    lean_handles: _LeanHandles | None


class _Visit(NamedTuple):
    """Nodes sharing an in-scope shadow set (`body_extra` seeds loop body blocks)."""

    nodes: list[Node]
    in_scope: frozenset[str]
    body_extra: frozenset[str]


class _ScopeEnd(NamedTuple):
    """Restores enclosing handle bindings when a child lexical scope exits."""

    bindings: dict[str, HandleBinding]


type _PendingItem = Iterator[_Visit] | _Visit | _ScopeEnd


def _pop_next_visit(
    pending: list[_PendingItem], lean_handles: _LeanHandles | None
) -> _Visit | None:
    item = pending.pop()
    if isinstance(item, _ScopeEnd):
        if lean_handles is not None:
            lean_handles.bindings.clear()
            lean_handles.bindings.update(item.bindings)
        return None
    if isinstance(item, _Visit):
        return item
    visit = next(item, None)
    if visit is not None:
        pending.append(item)
    return visit


def _open_handle_scope(
    lean_handles: _LeanHandles | None, unbound: Iterable[str] = ()
) -> _ScopeEnd | None:
    # Child lexical scope (nested block or inline callback): snapshot bindings
    # so inner rebinds/kills do not leak out, and unbind shadowed parameters.
    if lean_handles is None:
        return None
    snapshot = dict(lean_handles.bindings)
    for name in unbound:
        lean_handles.bindings.pop(name, None)
    return _ScopeEnd(snapshot)


# connect-go constructor `New<Stem>Client` qualified by a `*connect` package.
_RPC_CLIENT_RE = re.compile(r"^New([A-Z]\w*)Client$")
_RPC_CLIENT_TYPE_RE = re.compile(r"^([A-Z]\w*)Client$")
_RPC_PACKAGE_SUFFIX = "connect"

_HTTP_METHOD_ALIASES = {
    "PostForm": "POST",
    "GetStringAsync": "GET",
    "GetByteArrayAsync": "GET",
    "GetStreamAsync": "GET",
}


def _http_method(kind: ResourceKind, callee: str) -> str | None:
    """Read the verb only from a registered NETWORK sink or client method."""
    if kind != ResourceKind.NETWORK:
        return None
    name = callee.rpartition(cs.SEPARATOR_DOT)[2]
    verb = _HTTP_METHOD_ALIASES.get(name, name.removesuffix("Async").upper())
    return verb if verb in HTTP_VERB_DIRECTIONS else None


_CLIENT_RECEIVER_NAME = "client"


def _rpc_qualifier_resolves(qualifier: str, import_map: dict[str, str]) -> bool:
    resolved = import_map.get(qualifier)
    return resolved is not None and resolved.rsplit("/", 1)[-1].endswith(
        _RPC_PACKAGE_SUFFIX
    )


def _collect_go_param_bindings(
    parameter: Node, import_map: dict[str, str], bindings: dict[str, HandleBinding]
) -> None:
    stem = _go_client_type_stem(
        parameter.child_by_field_name(cs.FIELD_TYPE), import_map
    )
    if stem is None:
        return
    for child in parameter.named_children:
        if child.type == cs.TS_GO_IDENTIFIER and child.text is not None:
            bindings[decode_node_text(child.text)] = HandleBinding(
                kind=ResourceKind.RPC, identity=stem
            )


def _same_go_package(
    sibling_qn: str, path: Path, requester_dir: Path | None, package_qn: str
) -> bool:
    if requester_dir is not None:
        return path.parent == requester_dir
    return sibling_qn.rsplit(cs.SEPARATOR_DOT, 1)[0] == package_qn


def _collect_go_file_fields(
    root: Node,
    import_map: dict[str, str],
    fields: dict[str, str],
    conflicted: set[str],
) -> None:
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_GO_FIELD_DECLARATION:
            _collect_go_field_stems(node, import_map, fields, conflicted)
        stack.extend(node.named_children)


def _collect_go_field_stems(
    node: Node,
    import_map: dict[str, str],
    fields: dict[str, str],
    conflicted: set[str],
) -> None:
    stem = _go_client_type_stem(node.child_by_field_name(cs.FIELD_TYPE), import_map)
    if stem is None:
        return
    for child in node.named_children:
        if child.type == cs.TS_GO_FIELD_IDENTIFIER and child.text is not None:
            name = decode_node_text(child.text)
            if fields.get(name, stem) != stem:
                conflicted.add(name)
            fields[name] = stem


def _go_client_type_stem(
    type_node: Node | None, import_map: dict[str, str]
) -> str | None:
    if type_node is not None and type_node.type == cs.TS_GO_POINTER_TYPE:
        type_node = next(iter(type_node.named_children), None)
    if (
        type_node is None
        or type_node.type != cs.TS_GO_QUALIFIED_TYPE
        or type_node.text is None
    ):
        return None
    qualifier, sep, name = decode_node_text(type_node.text).rpartition(cs.SEPARATOR_DOT)
    if not sep or not _rpc_qualifier_resolves(qualifier, import_map):
        return None
    match = _RPC_CLIENT_TYPE_RE.match(name)
    return match.group(1) if match else None


def _rpc_client_binding(
    raw: str, import_map: dict[str, str], in_scope: frozenset[str]
) -> HandleBinding | None:
    qualifier, sep, func = raw.rpartition(cs.SEPARATOR_DOT)
    if not sep or qualifier in in_scope:
        return None
    if not _rpc_qualifier_resolves(qualifier, import_map):
        return None
    match = _RPC_CLIENT_RE.match(func)
    if match is None:
        return None
    return HandleBinding(kind=ResourceKind.RPC, identity=match.group(1))


def _lean_handles_for(language: cs.SupportedLanguage) -> _LeanHandles | None:
    tables = lean_handle_tables(language)
    if not tables.has_ctors:
        return None
    return _LeanHandles(
        tables=tables,
        bindings={},
        rpc_clients=language is cs.SupportedLanguage.GO,
        rpc_fields={},
    )


class IOAccessProcessor:
    """Detects I/O reads/writes in a function body and emits READS_FROM /
    WRITES_TO edges to synthetic Resource nodes."""

    def __init__(
        self,
        ingestor: IngestorProtocol,
        import_processor: ImportProcessor,
        selection: CaptureSelection,
        module_paths: Mapping[str, Path] | None = None,
        ast_cache: ASTCacheProtocol | None = None,
        go_package_names: Mapping[str, str] | None = None,
        project_name: str | None = None,
    ) -> None:
        self.ingestor = ingestor
        self._project_name = project_name
        self._import_processor = import_processor
        self._selection = selection
        self._enabled = selection.io_enabled
        # Held as given: populated after this processor is constructed.
        self._module_paths = module_paths if module_paths is not None else {}
        self._ast_cache = ast_cache
        # Go module qn -> `package` clause; separates `package svc_test` from `svc`.
        self._go_package_names: Mapping[str, str] = (
            go_package_names if go_package_names is not None else {}
        )
        # (package_qn, sorted file root ids) -> {field: stem}; root ids invalidate
        # stale entries when any sibling file is re-parsed.
        self._rpc_field_cache: dict[tuple[str, tuple[int, ...]], dict[str, str]] = {}
        self._env_aliases: EnvAliases | None = None
        self._has_own_pass: Callable[[Node], bool] = _always_own_pass
        self.urls = RequestUrls(self._module_paths, self._ast_cache)

    def process_io_for_caller(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        language: cs.SupportedLanguage,
        has_own_pass: Callable[[Node], bool] | None = None,
    ) -> None:
        if not self._enabled:
            return
        self._has_own_pass = has_own_pass or _always_own_pass
        sinks = IO_SINKS.get(language, ())
        constructors = IO_HANDLE_CONSTRUCTORS.get(language, ())
        if not sinks and not constructors:
            return
        import_map = self._import_processor.import_mapping.get(module_qn, {})
        sink_by_name = {s.callee: s for s in sinks}
        if language != cs.SupportedLanguage.PYTHON:
            self._process_lean_caller(
                caller_node, caller_spec, module_qn, language, import_map, sink_by_name
            )
            return
        self._process_py_caller(
            caller_node,
            caller_spec,
            import_map,
            sink_by_name,
            {c.callee: c for c in constructors},
        )

    def _process_py_caller(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        import_map: dict[str, str],
        sink_by_name: dict[str, IOSink],
        ctor_by_name: dict[str, HandleConstructor],
    ) -> None:
        # Inherited plain names reassigned anywhere in this body are local to the
        # whole function in Python; drop them before DFS so only post-assignment
        # uses resolve. Attribute keys (`self.x`) are never locals.
        handles = HandleEnv.from_sets(
            inherited_python_handle_sets(caller_node, import_map, ctor_by_name)
        )
        locally_assigned = self._locally_assigned_names(caller_node)
        for name in locally_assigned:
            if cs.SEPARATOR_DOT not in name:
                handles.pop(name)
        ctx = _PyScopeCtx(
            caller_node, caller_spec, import_map, sink_by_name, ctor_by_name
        )
        self._walk_py_nodes(
            scope_seed_nodes(caller_node), ctx, handles, locally_assigned
        )

    def _walk_py_nodes(
        self,
        seeds: list[Node],
        ctx: _PyScopeCtx,
        handles: HandleEnv,
        locally_assigned: set[str],
        breaks: list[HandleEnv] | None = None,
    ) -> None:
        # Forward source-order DFS over caller's own scope; nested defs contribute
        # only their definition-time headers (defaults/annotations/bases/decorators),
        # and lambdas walk their defaults in the enclosing scope and their body
        # with an isolated handle map (Greptile P1, #4045). Bindings apply in
        # post-order so `(p := Path(p.read_text()))` evaluates its RHS against
        # the previous handle before replacing it (Codex P2, #4045).
        stack: list[_PyWalkItem] = [(False, node, None) for node in reversed(seeds)]
        while stack:
            bind_after, node, receiver = stack.pop()
            if bind_after:
                self._apply_py_binding(node, ctx, handles, receiver)
            else:
                self._step_py_node(node, ctx, handles, locally_assigned, breaks, stack)

    def _step_py_node(
        self,
        node: Node,
        ctx: _PyScopeCtx,
        handles: HandleEnv,
        locally_assigned: set[str],
        breaks: list[HandleEnv] | None,
        stack: list[_PyWalkItem],
    ) -> None:
        if node.type in PY_SCOPE_BOUNDARIES:
            stack.extend(
                (False, child, None)
                for child in reversed(definition_header_nodes(node))
            )
            return
        if node.type == cs.TS_PY_BREAK_STATEMENT:
            if breaks is not None:
                breaks.append(handles.fork())
            return
        if node.type == cs.TS_PY_LAMBDA:
            self._walk_py_lambda(node, ctx, handles, locally_assigned, breaks)
            return
        if node.type in _PY_BRANCHING_STMTS:
            self._walk_py_branch(node, ctx, handles, locally_assigned, breaks)
            return
        if node.type in _PY_BINDING_NODES:
            # The receiver as the call reads it, before its arguments run.
            stack.append((True, node, python_receiver_handles(node, handles.mapping)))
        elif node.type == cs.TS_PY_CALL:
            self._emit_call(
                node,
                ctx.caller_spec,
                ctx.import_map,
                ctx.sink_by_name,
                handles.mapping,
                ctx.ctor_by_name,
            )
        elif node.type == cs.TS_PY_SUBSCRIPT:
            self._emit_py_env_subscript(
                node,
                ctx.caller_spec,
                ctx.import_map,
                ctx.caller_node,
                locally_assigned,
            )
        stack.extend((False, child, None) for child in reversed(node.children))

    def _walk_py_if(
        self,
        if_node: Node,
        ctx: _PyScopeCtx,
        handles: HandleEnv,
        locally_assigned: set[str],
        breaks: list[HandleEnv] | None,
    ) -> None:
        if (cond := if_node.child_by_field_name(cs.TS_FIELD_CONDITION)) is not None:
            self._walk_py_nodes([cond], ctx, handles, locally_assigned, breaks)
        fallthrough = handles.fork()
        arms: list[HandleEnv] = []
        if (body := if_node.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)) is not None:
            arm = fallthrough.fork()
            self._walk_py_nodes([body], ctx, arm, locally_assigned, breaks)
            arms.append(arm)
        has_else = False
        for child in if_node.named_children:
            if child.type == cs.TS_PY_ELIF_CLAUSE:
                if (ec := child.child_by_field_name(cs.TS_FIELD_CONDITION)) is not None:
                    self._walk_py_nodes(
                        [ec], ctx, fallthrough, locally_assigned, breaks
                    )
                arm = fallthrough.fork()
                if (
                    eb := child.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)
                ) is not None:
                    self._walk_py_nodes([eb], ctx, arm, locally_assigned, breaks)
                arms.append(arm)
            elif child.type == cs.TS_PY_ELSE_CLAUSE:
                has_else = True
                arm = fallthrough.fork()
                self._walk_py_nodes([child], ctx, arm, locally_assigned, breaks)
                arms.append(arm)
        if not has_else:
            arms.append(fallthrough)
        handles.merge_from(arms)

    def _walk_py_try(
        self,
        try_node: Node,
        ctx: _PyScopeCtx,
        handles: HandleEnv,
        locally_assigned: set[str],
        breaks: list[HandleEnv] | None,
    ) -> None:
        outer_journal = handles.journal
        before = handles.fork()
        except_entry = before.borrow()
        try_end = before.fork()
        try_end.set_journal(except_entry)
        if (body := try_node.child_by_field_name(cs.FIELD_BODY)) is not None:
            self._walk_py_nodes([body], ctx, try_end, locally_assigned, breaks)
        if outer_journal is not None:
            outer_journal.absorb(except_entry)
        try_end.set_journal(outer_journal)
        normal_exit = try_end.fork()
        except_arms: list[HandleEnv] = []
        finally_clause: Node | None = None
        for child in try_node.named_children:
            if child.type == cs.TS_PY_ELSE_CLAUSE:
                self._walk_py_nodes([child], ctx, normal_exit, locally_assigned, breaks)
            elif child.type in _PY_EXCEPT_CLAUSES:
                arm = except_entry.borrow(outer_journal)
                self._walk_py_nodes([child], ctx, arm, locally_assigned, breaks)
                except_arms.append(arm)
                if _is_py_except_group(child):
                    except_entry.absorb(arm)
            elif child.type == cs.TS_PY_FINALLY_CLAUSE:
                finally_clause = child
        handles.merge_from([normal_exit, *except_arms])
        if finally_clause is not None:
            self._walk_py_nodes(
                [finally_clause], ctx, handles, locally_assigned, breaks
            )

    def _walk_py_loop(
        self,
        loop_node: Node,
        ctx: _PyScopeCtx,
        handles: HandleEnv,
        locally_assigned: set[str],
        breaks: list[HandleEnv] | None,
    ) -> None:
        header_field = _PY_BRANCH_HEADER_FIELDS.get(loop_node.type)
        header = (
            loop_node.child_by_field_name(header_field)
            if header_field is not None
            else None
        )
        if header is not None:
            self._walk_py_nodes([header], ctx, handles, locally_assigned, breaks)
        before = handles.fork()
        body_end = before.fork()
        loop_breaks: list[HandleEnv] = []
        else_clause = next(
            (c for c in loop_node.named_children if c.type == cs.TS_PY_ELSE_CLAUSE),
            None,
        )
        excluded_ids = {c.id for c in (header, else_clause) if c is not None}
        body_nodes = [c for c in loop_node.children if c.id not in excluded_ids]
        self._walk_py_nodes(body_nodes, ctx, body_end, locally_assigned, loop_breaks)
        if else_clause is None:
            handles.merge_from([before, body_end, *loop_breaks])
            return
        else_handles = HandleEnv({}, journal=handles.journal)
        else_handles.merge_from([before, body_end])
        self._walk_py_nodes([else_clause], ctx, else_handles, locally_assigned, breaks)
        handles.merge_from([else_handles, *loop_breaks])

    def _walk_py_branch(
        self,
        node: Node,
        ctx: _PyScopeCtx,
        handles: HandleEnv,
        locally_assigned: set[str],
        breaks: list[HandleEnv] | None,
    ) -> None:
        if node.type == cs.TS_PY_IF_STATEMENT:
            self._walk_py_if(node, ctx, handles, locally_assigned, breaks)
            return
        if node.type == cs.TS_PY_TRY_STATEMENT:
            self._walk_py_try(node, ctx, handles, locally_assigned, breaks)
            return
        if node.type in (cs.TS_PY_FOR_STATEMENT, cs.TS_PY_WHILE_STATEMENT):
            self._walk_py_loop(node, ctx, handles, locally_assigned, breaks)
            return
        header_field = _PY_BRANCH_HEADER_FIELDS.get(node.type)
        header = (
            node.child_by_field_name(header_field) if header_field is not None else None
        )
        if header is not None:
            self._walk_py_nodes([header], ctx, handles, locally_assigned, breaks)
        before = handles.fork()
        arm = before.fork()
        rest = [c for c in node.children if header is None or c.id != header.id]
        self._walk_py_nodes(rest, ctx, arm, locally_assigned, breaks)
        handles.merge_from([before, arm])

    @staticmethod
    def _apply_py_binding(
        node: Node,
        ctx: _PyScopeCtx,
        handles: HandleEnv,
        receiver: Mapping[str, Collection[HandleBinding]] | None = None,
    ) -> None:
        bound = python_bindings_from_node(
            node,
            ctx.import_map,
            ctx.ctor_by_name,
            handles.mapping if receiver is None else receiver,
        )
        if bound is None:
            return
        var, bindings = bound
        if node.type == cs.TS_PY_NAMED_EXPRESSION and python_walrus_may_not_run(node):
            handles.add(var, bindings)
        else:
            handles.assign(var, bindings)

    def _walk_py_lambda(
        self,
        lambda_node: Node,
        ctx: _PyScopeCtx,
        handles: HandleEnv,
        locally_assigned: set[str],
        breaks: list[HandleEnv] | None,
    ) -> None:
        if (params := lambda_node.child_by_field_name(cs.FIELD_PARAMETERS)) is not None:
            self._walk_py_nodes([params], ctx, handles, locally_assigned, breaks)
        if (body := lambda_node.child_by_field_name(cs.FIELD_BODY)) is None:
            return
        lambda_locals = python_lambda_local_names(lambda_node)
        lambda_handles = handles.without(lambda_locals)
        self._walk_py_nodes(
            [body], ctx, lambda_handles, locally_assigned | lambda_locals
        )

    def _locally_assigned_names(self, caller_node: Node) -> set[str]:
        return python_locally_assigned_names(caller_node)

    def _emit_direct_sinks(self, caller_node: Node, ctx: _WalkCtx) -> None:
        pending: list[_PendingItem] = [
            self._callable_visits(caller_node, frozenset(), ctx)
        ]
        self._walk_stmt_sinks(pending, ctx)

    def _callable_visits(
        self, caller_node: Node, inherited: frozenset[str], ctx: _WalkCtx
    ) -> Iterator[_Visit]:
        descriptor = ctx.descriptor
        body = caller_node.child_by_field_name(cs.FIELD_BODY) or dart_body_node(
            caller_node
        )
        if body is None:
            statements = list(caller_node.named_children)
        elif body.type == descriptor.block_scope_type:
            statements = list(body.named_children)
        else:
            statements = [body]
        params = inherited | callable_param_names(
            caller_node, descriptor, include_dart=True
        )
        if descriptor.enclosing_scope_shadows:
            params |= self._enclosing_scope_names(caller_node, descriptor)

        def head_is_live(head: str) -> bool:
            return head not in params and head_is_genuine_module(
                ctx.import_map.get(head), head
            )

        # Alias `process` heads are checked at the binding site, so pass imports only.
        self._env_aliases = EnvAliases(
            caller_node,
            descriptor,
            ctx.member_reads,
            lambda head: head_is_genuine_module(ctx.import_map.get(head), head),
        )
        self._emit_param_env_reads(caller_node, ctx, head_is_live)
        return self._scope_visits(statements, frozenset(params), descriptor)

    def _scope_visits(
        self,
        statements: list[Node],
        inherited: frozenset[str],
        descriptor: LanguageDescriptor,
    ) -> Iterator[_Visit]:
        # Unwrap Go `statement_list` so per-statement shadowing sees real boundaries.
        if descriptor.statement_container_type is not None:
            statements = [
                child
                for stmt in statements
                for child in (
                    stmt.named_children
                    if stmt.type == descriptor.statement_container_type
                    else (stmt,)
                )
            ]
        if descriptor.hoisted_declarations:
            in_scope = inherited | self._block_declarations(statements, descriptor)
            return (_Visit([stmt], in_scope, frozenset()) for stmt in statements)
        return self._declare_at_point_visits(statements, inherited, descriptor)

    def _declare_at_point_visits(
        self,
        statements: list[Node],
        inherited: frozenset[str],
        descriptor: LanguageDescriptor,
    ) -> Iterator[_Visit]:
        # Grow shadow set in source order; loop-clause vars seed only the body via
        # `body_extra` so the iterable header still sees outer globals.
        live = inherited
        for stmt in statements:
            loop_vars = self._loop_declarations(stmt, descriptor)
            plain = self._block_declarations([stmt], descriptor) - loop_vars
            after = live | plain if plain else live
            if (
                descriptor.declaration_statement_type is not None
                and stmt.type == descriptor.declaration_statement_type
            ):
                yield from self._declaration_ordered_visits(stmt, live, descriptor)
            else:
                pre = after if descriptor.decl_in_own_initializer else live
                yield _Visit([stmt], pre, loop_vars)
            live = after

    def _declaration_ordered_visits(
        self, stmt: Node, base_scope: frozenset[str], descriptor: LanguageDescriptor
    ) -> Iterator[_Visit]:
        # Java multi-declarator (`T a = sink(), System = ...`): each declarator
        # enters scope for itself and later declarators only (JLS 6.3).
        cur = base_scope
        for child in stmt.named_children:
            if child.type != descriptor.declarator_type:
                continue
            names = self._declarator_names(child, descriptor)
            if names:
                cur = cur | names
            yield _Visit([child], cur, frozenset())

    def _loop_declarations(
        self, stmt: Node, descriptor: LanguageDescriptor
    ) -> frozenset[str]:
        names: set[str] = set()
        stack = [stmt]
        while stack:
            node = stack.pop()
            if (
                node.type in descriptor.nested_scope_types
                or node.type == descriptor.block_scope_type
            ):
                continue
            if node.type in descriptor.loop_declarator_types:
                names |= self._declarator_names(node, descriptor)
            stack.extend(node.named_children)
        return frozenset(names)

    def _walk_stmt_sinks(self, pending: list[_PendingItem], ctx: _WalkCtx) -> None:
        # Iterative scope stack (no recursion per block; avoids stack overflow on
        # deeply nested generated chains like Lua `else if`).
        while pending:
            visit = _pop_next_visit(pending, ctx.lean_handles)
            if visit is None:
                continue
            entered = self._walk_visit(visit, ctx)
            if entered is None:
                continue
            child, end = entered
            if visit.nodes:
                pending.append(visit)
            if end is not None:
                pending.append(end)
            pending.append(child)

    def _walk_visit(
        self, visit: _Visit, ctx: _WalkCtx
    ) -> tuple[Iterator[_Visit], _ScopeEnd | None] | None:
        nodes, in_scope, body_extra = visit
        descriptor = ctx.descriptor
        while nodes:
            node = nodes.pop()
            if node.type in descriptor.nested_scope_types:
                if not is_inline_callback(node, descriptor, self._has_own_pass):
                    continue
                end = _open_handle_scope(
                    ctx.lean_handles,
                    callable_param_names(node, descriptor, include_dart=True),
                )
                child = self._callable_visits(node, in_scope | body_extra, ctx)
                return child, end
            if node.type == descriptor.block_scope_type:
                end = _open_handle_scope(ctx.lean_handles)
                child = self._scope_visits(
                    list(node.named_children), in_scope | body_extra, descriptor
                )
                return child, end
            if ctx.lean_handles is not None:
                self._maybe_bind_lean_handle(node, in_scope, ctx)
            if self._emit_node_sinks(node, in_scope, ctx):
                nodes.extend(reversed(node.named_children))
        return None

    def _emit_node_sinks(
        self, node: Node, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> bool:
        # Returns False only for macros, whose token-stream body _emit_macro consumes.
        descriptor = ctx.descriptor
        if node.type == descriptor.call_type:
            self._emit_direct_call(node, in_scope, ctx)
            if ctx.member_reads and node.type == cs.TS_DART_SELECTOR:
                self._emit_member_read(node, in_scope, ctx)
        elif descriptor.macro_type is not None and node.type == descriptor.macro_type:
            self._emit_macro(node, in_scope, ctx)
            return False
        elif (
            (ctx.stream_sinks or ctx.lean_handles is not None)
            and descriptor.stream_sink_type is not None
            and node.type == descriptor.stream_sink_type
        ):
            self._emit_stream_sink(node, ctx)
        elif ctx.member_reads and node.type in (
            descriptor.member_expression_type,
            descriptor.subscript_type,
        ):
            self._emit_member_read(node, in_scope, ctx)
        elif node.type in descriptor.keyword_stdout_write_types:
            self._emit(
                ctx.caller_spec, IODirection.WRITE, ResourceKind.STDOUT, DYNAMIC_TARGET
            )
        return True

    def _emit_stream_sink(self, node: Node, ctx: _WalkCtx) -> None:
        chain = stream_chain(node, ctx.descriptor, include_extract=True)
        if chain is None:
            return
        op, base_text, _operands = chain
        if op == ctx.descriptor.stream_sink_operator:
            sink = ctx.stream_sinks.get(base_text)
            if sink is not None:
                self._emit(ctx.caller_spec, sink.direction, sink.kind, DYNAMIC_TARGET)
                return
        if ctx.lean_handles is None:
            return
        binding = ctx.lean_handles.bindings.get(base_text)
        if binding is None:
            return
        direction = (
            IODirection.WRITE
            if op == ctx.descriptor.stream_sink_operator
            else IODirection.READ
        )
        self._emit(ctx.caller_spec, direction, binding.kind, binding.identity)

    def _emit_macro(self, node: Node, in_scope: frozenset[str], ctx: _WalkCtx) -> None:
        macro = node.child_by_field_name(cs.TS_RS_FIELD_MACRO)
        if macro is None or macro.text is None:
            return
        sink = ctx.macro_sinks.get(decode_node_text(macro.text))
        if sink is not None:
            self._emit(ctx.caller_spec, sink.direction, sink.kind, DYNAMIC_TARGET)
        for child in node.named_children:
            if child.type == cs.TS_RS_TOKEN_TREE:
                self._scan_token_tree_calls(child, in_scope, ctx)

    def _scan_token_tree_calls(
        self, token_tree: Node, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> None:
        for raw, args in iter_token_tree_calls(
            token_tree, cs.TS_RS_TOKEN_SCOPE, cs.TS_IDENTIFIER, cs.TS_RS_TOKEN_TREE
        ):
            self._emit_token_tree_call(raw, args, in_scope, ctx)

    def _emit_token_tree_call(
        self, raw: str, args: Node, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> None:
        sink = self._resolve_in_ctx(raw, ctx.sink_by_name, in_scope, ctx)
        if sink is None:
            return
        identity = (
            first_token_arg_string(
                args, cs.TS_RS_STRING_LITERAL, cs.TS_RS_STRING_CONTENT
            )
            if sink.target_arg == 0
            else DYNAMIC_TARGET
        )
        self._emit(ctx.caller_spec, sink.direction, sink.kind, identity)

    def _emit_param_env_reads(
        self,
        caller_node: Node,
        ctx: _WalkCtx,
        head_is_live: Callable[[str], bool],
    ) -> None:
        # `function f({ PORT } = process.env)`: default sits outside the body walk.
        params = caller_node.child_by_field_name(ctx.descriptor.params_field)
        if params is None or not ctx.member_reads:
            return
        for param in params.named_children:
            for slot in param.named_children:
                self._emit_env_destructure(slot, ctx, head_is_live)

    def _emit_env_destructure(
        self, node: Node, ctx: _WalkCtx, head_is_live: Callable[[str], bool]
    ) -> bool:
        pattern = destructured_pattern(node)
        if pattern is None:
            return False
        kind = env_mapping_kind(node, ctx.member_reads, head_is_live)
        if kind is None:
            return False
        for _local, key in object_pattern_reads(pattern):
            self._emit(ctx.caller_spec, IODirection.READ, kind, key)
        return True

    def _emit_member_read(
        self, node: Node, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> None:
        def head_is_live(head: str) -> bool:
            return head not in in_scope and head_is_genuine_module(
                ctx.import_map.get(head), head
            )

        if self._emit_env_destructure(node, ctx, head_is_live):
            return
        alias_kind = (
            self._env_aliases.kind_of if self._env_aliases is not None else None
        )
        hit = match_member_read(
            node,
            ctx.member_reads,
            ctx.descriptor,
            alias_kind,
            head_is_live,
            allow_dart=True,
        )
        if hit is not None:
            kind, identity = hit
            self._emit_member_access(node, kind, identity, ctx)

    def _emit_member_access(
        self, node: Node, kind: ResourceKind, identity: str, ctx: _WalkCtx
    ) -> None:
        for direction in self._member_directions(node, ctx.descriptor):
            # Assigning `$_GET["q"]` mutates only a local copy; only ENV writes persist.
            if direction == IODirection.WRITE and kind not in WRITABLE_MEMBER_KINDS:
                continue
            self._emit(ctx.caller_spec, direction, kind, identity)

    @staticmethod
    def _member_directions(
        node: Node, descriptor: LanguageDescriptor
    ) -> list[IODirection]:
        # Member on assignment LHS writes; augmented/update forms read and write.
        parent = node.parent
        if parent is None or parent.type not in (
            descriptor.assignment_type,
            descriptor.augmented_assignment_type,
            descriptor.update_expression_type,
        ):
            return [IODirection.READ]
        target_field = (
            cs.TS_JS_FIELD_ARGUMENT
            if parent.type == descriptor.update_expression_type
            else cs.FIELD_LEFT
        )
        target = parent.child_by_field_name(target_field)
        if target is None or target.id != node.id:
            return [IODirection.READ]
        if parent.type == descriptor.assignment_type:
            return [IODirection.WRITE]
        return [IODirection.READ, IODirection.WRITE]

    def _block_declarations(
        self, statements: list[Node], descriptor: LanguageDescriptor
    ) -> set[str]:
        names: set[str] = set()
        stack = list(statements)
        while stack:
            node = stack.pop()
            if node.type in descriptor.nested_scope_types:
                if (name := self._named_child_text(node, descriptor)) is not None:
                    names.add(name)
                continue
            if node.type == descriptor.block_scope_type:
                continue
            if (
                node.type == descriptor.declarator_type
                and not is_require_alias(node, descriptor.call_type)
            ) or node.type in descriptor.extra_declarator_types:
                names |= self._declarator_names(node, descriptor)
            stack.extend(node.named_children)
        return names

    @staticmethod
    def _declarator_names(declarator: Node, descriptor: LanguageDescriptor) -> set[str]:
        names: set[str] = set()
        for name in declarator.children_by_field_name(cs.TS_FIELD_NAME):
            binding_pattern_names(name, descriptor, names)
        if (left := declarator.child_by_field_name(cs.FIELD_LEFT)) is not None:
            binding_pattern_names(left, descriptor, names)
        for pattern in declarator.children_by_field_name(cs.TS_FIELD_PATTERN):
            binding_pattern_names(pattern, descriptor, names)
        return names

    def _enclosing_scope_names(
        self, caller_node: Node, descriptor: LanguageDescriptor
    ) -> set[str]:
        # Sibling definitions/bindings at ancestor levels (Scala).
        names: set[str] = set()
        ancestor = caller_node.parent
        while ancestor is not None:
            for sibling in ancestor.named_children:
                if sibling.id == caller_node.id:
                    continue
                if sibling.type in descriptor.nested_scope_types:
                    if (
                        name := self._named_child_text(sibling, descriptor)
                    ) is not None:
                        names.add(name)
                elif (
                    sibling.type == descriptor.declarator_type
                    or sibling.type in descriptor.extra_declarator_types
                ):
                    names |= self._declarator_names(sibling, descriptor)
            ancestor = ancestor.parent
        return names

    @staticmethod
    def _named_child_text(node: Node, descriptor: LanguageDescriptor) -> str | None:
        name = node.child_by_field_name(cs.TS_FIELD_NAME)
        if name is not None and name.type == descriptor.identifier_type and name.text:
            return decode_node_text(name.text)
        return None

    def _emit_direct_call(
        self, node: Node, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> None:
        descriptor = ctx.descriptor
        if descriptor.object_url_client_calls and self._emit_object_url_client_call(
            node, ctx
        ):
            return
        raw = call_name(node)
        if raw is None:
            self._emit_dart_call(node, in_scope, ctx)
            return
        if request := self.urls.client_request(
            node, raw, descriptor.url_grammar, ctx.import_map
        ):
            direction, url, verb = request
            self._emit(ctx.caller_spec, direction, ResourceKind.NETWORK, url, verb)
            return
        if ctx.lean_handles is not None and (
            self._emit_lean_handle_method(node, raw, ctx)
            or self._emit_arg_handle_sink(node, raw, ctx)
        ):
            return
        sink = self._resolve_in_ctx(raw, ctx.sink_by_name, in_scope, ctx)
        if sink is None:
            return
        identity = self._direct_call_identity(node, sink, ctx)
        direction, method = self._direct_call_direction(node, sink, descriptor)
        self._emit(ctx.caller_spec, direction, sink.kind, identity, method)

    def _direct_call_identity(self, node: Node, sink: IOSink, ctx: _WalkCtx) -> str:
        descriptor = ctx.descriptor
        identity = self.urls.target_identity(node, sink, descriptor, ctx.import_map)
        if (
            identity == DYNAMIC_TARGET
            and descriptor.format_call_names
            and sink.target_arg is not None
        ):
            formatted = format_call_target(
                positional_arg_node(
                    node, sink.target_arg, descriptor.argument_wrapper_type
                ),
                descriptor,
                ctx.import_map,
            )
            if formatted is not None:
                return formatted
        return identity

    def _direct_call_direction(
        self, node: Node, sink: IOSink, descriptor: LanguageDescriptor
    ) -> tuple[IODirection, str | None]:
        method = _http_method(sink.kind, sink.callee)
        direction = sink.direction
        if sink.mode_arg is not None:
            direction = mode_direction(node, sink, descriptor)
        if sink.method_options_arg is not None:
            method = self._options_method(node, sink, descriptor)
            direction = (
                HTTP_VERB_DIRECTIONS[method] if method else IODirection.READ_WRITE
            )
        return direction, method

    def _emit_dart_call(
        self, node: Node, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> None:
        if not dart_selector_is_call(node):
            return
        raw = dart_call_name(node)
        if raw is None:
            return
        if ctx.lean_handles is not None and (
            self._emit_dart_inline_handle(node, raw, in_scope, ctx)
            or self._emit_lean_handle_method(node, raw, ctx)
        ):
            return
        sink = self._resolve_in_ctx(raw, ctx.sink_by_name, in_scope, ctx)
        if sink is None:
            return
        identity = (
            dart_first_string_arg(node, DYNAMIC_TARGET)
            if sink.target_arg == 0
            else DYNAMIC_TARGET
        )
        self._emit(
            ctx.caller_spec,
            sink.direction,
            sink.kind,
            identity,
            _http_method(sink.kind, sink.callee),
        )

    def _emit_dart_inline_handle(
        self, node: Node, raw: str, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> bool:
        # `File('a.txt').readAsStringSync()` -> `File().readAsStringSync`:
        # the constructor's call selector sits two siblings back.
        lean_handles = ctx.lean_handles
        if lean_handles is None:
            return False
        receiver, sep, method = raw.rpartition(cs.SEPARATOR_DOT)
        ctor_name = receiver.removesuffix(_DART_CALL_HOP)
        if not sep or ctor_name == receiver or _DART_CALL_HOP in ctor_name:
            return False
        ctor = self._resolve_in_ctx(ctor_name, lean_handles.tables.ctors, in_scope, ctx)
        if ctor is None:
            return False
        direction = lean_handles.tables.methods.get(ctor.kind, {}).get(method)
        member = node.prev_named_sibling
        ctor_call = member.prev_named_sibling if member is not None else None
        if direction is None or ctor_call is None:
            return False
        identity = (
            dart_first_string_arg(ctor_call, DYNAMIC_TARGET)
            if ctor.target_arg == 0
            else DYNAMIC_TARGET
        )
        self._emit(ctx.caller_spec, direction, ctor.kind, identity)
        return True

    def _emit_object_url_client_call(self, node: Node, ctx: _WalkCtx) -> bool:
        # `(options?.client ?? this.client).get({ url: '/x', ... })`:
        descriptor = ctx.descriptor
        func = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if func is None or func.type != descriptor.member_expression_type:
            return False
        verb = safe_decode_text(func.child_by_field_name(descriptor.property_field))
        direction = HTTP_VERB_DIRECTIONS.get((verb or "").upper())
        receiver = func.child_by_field_name(descriptor.object_field)
        if (
            direction is None
            or receiver is None
            or not self._names_client(receiver, descriptor)
        ):
            return False
        arguments = node.child_by_field_name(cs.FIELD_ARGUMENTS)
        first = (
            arguments.named_children[0]
            if arguments is not None and arguments.named_children
            else None
        )
        if first is None or first.type != descriptor.object_literal_type:
            return False
        url = self._object_pair_string(first, descriptor)
        if url is None:
            return False
        self._emit(
            ctx.caller_spec,
            direction,
            ResourceKind.NETWORK,
            url,
            verb.upper() if verb else None,
        )
        return True

    @classmethod
    def _names_client(cls, receiver: Node, descriptor: LanguageDescriptor) -> bool:
        # Immediate receiver (and every operand of `??`/`||`/ternary) must be
        # client-shaped; iterative so long `a || b || ...` chains do not overflow.
        pending = [receiver]
        while pending:
            node = pending.pop()
            if (operands := cls._client_operands(node)) is not None:
                if not operands:
                    return False
                pending.extend(operands)
            elif not cls._is_client_name(node, descriptor):
                return False
        return True

    @staticmethod
    def _client_operands(node: Node) -> list[Node] | None:
        if node.type in (cs.TS_PARENTHESIZED_EXPRESSION, cs.TS_NON_NULL_EXPRESSION):
            return node.named_children[:1]
        if node.type == cs.TS_BINARY_EXPRESSION:
            return node.named_children
        if node.type == cs.TS_JS_TERNARY_EXPRESSION:
            return node.named_children[1:]
        return None

    @staticmethod
    def _is_client_name(node: Node, descriptor: LanguageDescriptor) -> bool:
        if node.type == descriptor.identifier_type:
            return safe_decode_text(node) == _CLIENT_RECEIVER_NAME
        if node.type == descriptor.member_expression_type:
            prop = node.child_by_field_name(descriptor.property_field)
            return safe_decode_text(prop) == _CLIENT_RECEIVER_NAME
        return False

    @staticmethod
    def _object_pair_string(obj: Node, descriptor: LanguageDescriptor) -> str | None:
        for pair in obj.named_children:
            if pair.type != descriptor.pair_type:
                continue
            key = safe_decode_text(pair.child_by_field_name(cs.FIELD_KEY))
            if key is None or key.strip("'\"") != HTTP_METHOD_OPTION_KEY_URL:
                continue
            return string_literal(
                pair.child_by_field_name(cs.FIELD_VALUE),
                descriptor.string_type,
                descriptor.string_content_type,
                template_type=descriptor.template_string_type,
                substitution_type=descriptor.template_substitution_type,
            )
        return None

    @staticmethod
    def _options_method(
        call_node: Node, sink: IOSink, descriptor: LanguageDescriptor
    ) -> str | None:
        # fetch defaults to GET. A spread or computed property can override
        # an earlier method, and a later literal can in turn override it.
        options = positional_arg_node(
            call_node, sink.method_options_arg or 0, descriptor.argument_wrapper_type
        )
        if options is None:
            return "GET"
        if options.type != cs.TS_OBJECT:
            return None
        method: str | None = "GET"
        for child in options.named_children:
            if child.type == cs.TS_COMMENT:
                continue
            if child.type != cs.TS_PAIR:
                method = None
                continue
            key = safe_decode_text(child.child_by_field_name(cs.FIELD_KEY))
            if key is None or key.startswith("["):
                method = None
            elif key.strip("'\"") == HTTP_METHOD_OPTION_KEY:
                verb = string_literal(
                    child.child_by_field_name(cs.FIELD_VALUE),
                    descriptor.string_type,
                    descriptor.string_content_type,
                ).upper()
                method = verb if verb in HTTP_VERB_DIRECTIONS else None
        return method

    def _emit_arg_handle_sink(
        self, call_node: Node, raw_name: str, ctx: _WalkCtx
    ) -> bool:
        lean_handles = ctx.lean_handles
        if lean_handles is None:
            return False
        sink = lean_handles.tables.arg_sinks.get(raw_name)
        if sink is None:
            return False
        arguments = call_node.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
        handle: Node | None = None
        if arguments is not None:
            args = [
                child
                for child in arguments.named_children
                if child.type != cs.TS_COMMENT
            ]
            if 0 <= sink.handle_arg < len(args):
                handle = args[sink.handle_arg]
        text = safe_decode_text(handle)
        if text is not None:
            if (binding := lean_handles.bindings.get(text)) is not None:
                self._emit(
                    ctx.caller_spec, sink.direction, binding.kind, binding.identity
                )
                return True
            if (stream_kind := LIBC_STD_STREAMS.get(text)) is not None:
                self._emit(ctx.caller_spec, sink.direction, stream_kind, DYNAMIC_TARGET)
                return True
        self._emit(ctx.caller_spec, sink.direction, ResourceKind.FILE, DYNAMIC_TARGET)
        return True

    def _process_lean_caller(
        self,
        caller_node: Node,
        caller_spec: tuple[str, str, str],
        module_qn: str,
        language: cs.SupportedLanguage,
        import_map: dict[str, str],
        sink_by_name: dict[str, IOSink],
    ) -> None:
        descriptor = LANGUAGE_DESCRIPTORS.get(language)
        if descriptor is None:
            return
        # Dart module root owns no body of its own (every function body is a sibling).
        if (
            language == cs.SupportedLanguage.DART
            and dart_body_node(caller_node) is None
        ):
            return
        lean_handles = _lean_handles_for(language)
        if lean_handles is not None and lean_handles.rpc_clients:
            self._seed_go_rpc_evidence(caller_node, module_qn, import_map, lean_handles)
        ctx = _WalkCtx(
            caller_spec=caller_spec,
            import_map=import_map,
            sink_by_name=sink_by_name,
            macro_sinks=IO_MACRO_SINKS.get(language, {}),
            stream_sinks=IO_STREAM_SINKS.get(language, {}),
            member_reads=IO_MEMBER_READS.get(language, ()),
            descriptor=descriptor,
            lean_handles=lean_handles,
        )
        self._emit_direct_sinks(caller_node, ctx)

    def _seed_go_rpc_evidence(
        self,
        caller_node: Node,
        module_qn: str,
        import_map: dict[str, str],
        lean_handles: _LeanHandles,
    ) -> None:
        parameters = caller_node.child_by_field_name(cs.FIELD_PARAMETERS)
        for parameter in parameters.named_children if parameters is not None else []:
            _collect_go_param_bindings(parameter, import_map, lean_handles.bindings)
        lean_handles.rpc_fields.update(
            self._go_rpc_fields(caller_node, module_qn, import_map)
        )

    def _go_rpc_fields(
        self, caller_node: Node, module_qn: str, import_map: dict[str, str]
    ) -> dict[str, str]:
        root = caller_node
        while root.parent is not None:
            root = root.parent
        package_qn = module_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        sources = self._go_rpc_field_sources(root, module_qn, import_map)
        key = (package_qn, tuple(sorted(node.id for node, _imports in sources)))
        cached = self._rpc_field_cache.get(key)
        if cached is not None:
            return cached
        fields: dict[str, str] = {}
        conflicted: set[str] = set()
        for source_root, source_imports in sources:
            _collect_go_file_fields(source_root, source_imports, fields, conflicted)
        # Drop ambiguous field names typed to different services in the same package.
        for name in conflicted:
            fields.pop(name, None)
        self._rpc_field_cache[key] = fields
        return fields

    def _go_rpc_field_sources(
        self, root: Node, module_qn: str, import_map: dict[str, str]
    ) -> list[tuple[Node, dict[str, str]]]:
        # Group siblings by directory when known (handles extension-disambiguated qns).
        requester = self._module_paths.get(module_qn)
        requester_dir = requester.parent if requester is not None else None
        package_qn = module_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        requester_package = self._go_package_names.get(module_qn)
        sources: list[tuple[Node, dict[str, str]]] = []
        if requester is None or not requester.stem.endswith(cs.GO_TEST_FILE_SUFFIX):
            sources.append((root, import_map))
        for sibling_qn, path in self._module_paths.items():
            if sibling_qn == module_qn or not self._go_sibling_contributes(
                sibling_qn, path, requester_dir, package_qn, requester_package
            ):
                continue
            entry = self._ast_cache.load(path) if self._ast_cache else None
            if entry is None or entry[1] is not cs.SupportedLanguage.GO:
                continue
            sources.append(
                (entry[0], self._import_processor.import_mapping.get(sibling_qn, {}))
            )
        return sources

    def _go_sibling_contributes(
        self,
        sibling_qn: str,
        path: Path,
        requester_dir: Path | None,
        package_qn: str,
        requester_package: str | None,
    ) -> bool:
        if path.stem.endswith(cs.GO_TEST_FILE_SUFFIX):
            return False
        if not _same_go_package(sibling_qn, path, requester_dir, package_qn):
            return False
        sibling_package = self._go_package_names.get(sibling_qn)
        return (
            requester_package is None
            or sibling_package is None
            or sibling_package == requester_package
        )

    def _emit_rpc_field_method(
        self,
        receiver: str,
        method: str,
        caller_spec: tuple[str, str, str],
        lean_handles: _LeanHandles,
    ) -> bool:
        if cs.SEPARATOR_DOT not in receiver or not method[:1].isupper():
            return False
        stem = lean_handles.rpc_fields.get(receiver.rsplit(cs.SEPARATOR_DOT, 1)[-1])
        if stem is None:
            return False
        self._emit(
            caller_spec,
            IODirection.READ_WRITE,
            ResourceKind.RPC,
            f"{stem}{cs.SEPARATOR_DOT}{method}",
        )
        return True

    def _emit_lean_handle_method(
        self, call_node: Node, raw_name: str, ctx: _WalkCtx
    ) -> bool:
        lean_handles = ctx.lean_handles
        if lean_handles is None:
            return False
        receiver, sep, method = raw_name.rpartition(
            ctx.descriptor.handle_method_separator
        )
        if not sep:
            return False
        binding = lean_handles.bindings.get(receiver)
        if binding is None:
            return self._emit_rpc_field_method(
                receiver, method, ctx.caller_spec, lean_handles
            )
        if binding.kind == ResourceKind.RPC:
            if not method[:1].isupper():
                return False
            self._emit(
                ctx.caller_spec,
                IODirection.READ_WRITE,
                ResourceKind.RPC,
                f"{binding.identity}{cs.SEPARATOR_DOT}{method}",
            )
            return True
        direction = lean_handles.tables.methods.get(binding.kind, {}).get(method)
        if direction is None:
            return False
        if (
            direction == IODirection.READ_WRITE
            and binding.kind == ResourceKind.DATABASE
        ):
            direction = sql_direction(call_node, direction, ctx.descriptor)
        identity = self.urls.handle_identity(call_node, binding, ctx.descriptor, method)
        self._emit(
            ctx.caller_spec,
            direction,
            binding.kind,
            identity,
            _http_method(binding.kind, method),
        )
        return True

    def _maybe_bind_lean_handle(
        self, node: Node, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> None:
        lean_handles = ctx.lean_handles
        if lean_handles is None:
            return
        if lean_handles.tables.type_ctors and node.type == cs.TS_CPP_DECLARATION:
            for name, binding in type_decl_handle_bindings(
                node, ctx.descriptor, lean_handles.tables.type_ctors
            ):
                lean_handles.bindings[name] = binding
            return
        if (
            node.type in _DART_BINDING_TYPES
            and ctx.descriptor.declarator_type
            == cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION
        ):
            self._bind_dart_handle(node, in_scope, ctx)
            return
        if (
            node.type != ctx.descriptor.declarator_type
            and node.type not in _LEAN_ASSIGNMENT_TYPES
            and node.type not in ctx.descriptor.extra_declarator_types
        ):
            return
        targets, values = binding_targets_values(node, ctx.descriptor)
        for name, value in self._paired_binding_values(targets, values):
            self._apply_lean_binding(name, value, in_scope, ctx)

    def _bind_dart_handle(
        self, node: Node, in_scope: frozenset[str], ctx: _WalkCtx
    ) -> None:
        lean_handles = ctx.lean_handles
        if lean_handles is None:
            return
        name, rhs = dart_binding_name_and_rhs(node)
        if name is None:
            return
        rhs = dart_unwrap_rhs(rhs)
        alias = (
            lean_handles.bindings.get(safe_decode_text(rhs[0]) or "")
            if len(rhs) == 1 and rhs[0].type == cs.TS_DART_IDENTIFIER
            else None
        )
        lean_handles.bindings.pop(name, None)
        if alias is not None:
            lean_handles.bindings[name] = alias
            return
        call = rhs[-1] if rhs else None
        if call is None or call.type != cs.TS_DART_SELECTOR:
            return
        raw = dart_call_name(call)
        ctor = (
            None
            if raw is None
            else self._resolve_in_ctx(raw, lean_handles.tables.ctors, in_scope, ctx)
        )
        if ctor is None:
            return
        identity = (
            dart_first_string_arg(call, DYNAMIC_TARGET)
            if ctor.target_arg == 0
            else DYNAMIC_TARGET
        )
        lean_handles.bindings[name] = HandleBinding(kind=ctor.kind, identity=identity)

    @staticmethod
    def _paired_binding_values(
        targets: list[str | None], values: list[Node]
    ) -> Iterator[tuple[str, Node | None]]:
        # Multi-target single-RHS (`f, err := os.Open(..)`): handle is return 0 only.
        spread = len(values) == 1 and len(targets) > 1
        for index, name in enumerate(targets):
            if name is None:
                continue
            if spread:
                value = values[0] if index == 0 else None
            else:
                value = values[index] if index < len(values) else None
            yield name, value

    def _apply_lean_binding(
        self,
        name: str,
        value: Node | None,
        in_scope: frozenset[str],
        ctx: _WalkCtx,
    ) -> None:
        # C++ declaration-constructor (`std::ifstream in("x")`) has an argument_list
        # value and is owned by type_decl_handle_bindings: neither bind nor kill here.
        lean_handles = ctx.lean_handles
        if lean_handles is None or (
            value is not None and value.type == cs.TS_ARGUMENT_LIST
        ):
            return

        def _lookup(key: str) -> frozenset[HandleBinding]:
            bound = lean_handles.bindings.get(key)
            return frozenset({bound}) if bound is not None else frozenset()

        env = HandleResolveEnv(
            urls=self.urls,
            descriptor=ctx.descriptor,
            tables=lean_handles.tables,
            import_map=ctx.import_map,
            local_names=in_scope,
            lookup=_lookup,
            sinks_require_import=ctx.descriptor.sinks_require_import,
            follow_call_wrappers=True,
            follow_derives=True,
            allow_unnamed_new_type=True,
            rpc_fallback=(
                (lambda raw: _rpc_client_binding(raw, ctx.import_map, in_scope))
                if lean_handles.rpc_clients
                else None
            ),
        )
        binding = next(iter(resolve_lean_handles(value, env)), None)
        if binding is not None:
            lean_handles.bindings[name] = binding
        else:
            lean_handles.bindings.pop(name, None)

    @staticmethod
    def _resolve_in_ctx[T](
        raw: str, mapping: dict[str, T], in_scope: frozenset[str], ctx: _WalkCtx
    ) -> T | None:
        return resolve_sink(
            raw,
            ctx.import_map,
            mapping,
            in_scope,
            sinks_require_import=ctx.descriptor.sinks_require_import,
            scope_separator=ctx.descriptor.scope_separator,
        )

    def _emit_call(
        self,
        node: Node,
        caller_spec: tuple[str, str, str],
        import_map: dict[str, str],
        sink_by_name: dict[str, IOSink],
        handles: Mapping[str, Collection[HandleBinding]],
        ctor_by_name: dict[str, HandleConstructor],
    ) -> None:
        raw = call_name(node)
        if raw is None:
            return
        bindings = self._method_receiver_handles(
            node, raw, handles, import_map, ctor_by_name
        )
        if bindings and self._emit_handle_methods(
            node, caller_spec, raw, bindings, import_map
        ):
            return
        sink = registry_match(sink_by_name, raw, import_map)
        if sink is None:
            return
        if sink.stream_kw is not None:
            for stream in python_stream_targets(node, sink, import_map, ctor_by_name):
                self._emit(caller_spec, sink.direction, *stream)
            return
        mode = (
            literal_target(node, sink.mode_arg, sink.mode_kw)
            if sink.mode_arg is not None or sink.mode_kw is not None
            else None
        )
        mode_literal = None if mode == DYNAMIC_TARGET else mode
        direction = sink.effective_direction(mode_literal)
        method = python_http_method(node, sink.kind, sink.callee)
        if method:
            direction = HTTP_VERB_DIRECTIONS[method]
        identity = self.urls.network_identity(
            node,
            sink,
            PYTHON_URL_GRAMMAR,
            import_map,
            keyword_arg_type=cs.TS_PY_KEYWORD_ARGUMENT,
            wrapper_type=None,
        )
        if identity is None:
            identity = literal_target(node, sink.target_arg, sink.target_kw)
        self._emit(
            caller_spec,
            direction,
            sink.kind,
            identity,
            method,
            python_sends_body(node, method),
        )

    def _emit_py_env_subscript(
        self,
        node: Node,
        caller_spec: tuple[str, str, str],
        import_map: dict[str, str],
        scope_node: Node,
        in_scope: set[str],
    ) -> None:
        # `os.environ['K']` reads (or writes on assignment LHS) ENV::K when `os`
        # is imported and not shadowed by a local or prior `global` rebind.
        at_byte = node.start_byte or 0
        matched = match_py_env_subscript(
            node,
            import_map,
            IO_MEMBER_READS.get(cs.SupportedLanguage.PYTHON, ()),
            is_shadowed=lambda head: (
                head in in_scope
                or python_globally_rebound_before(scope_node, head, at_byte)
            ),
        )
        if matched is not None:
            self._emit(
                caller_spec,
                self._py_subscript_direction(node),
                matched.kind,
                matched.identity,
            )

    @staticmethod
    def _py_subscript_direction(node: Node) -> IODirection:
        parent = node.parent
        if parent is None:
            return IODirection.READ
        if parent.type == cs.TS_PY_AUGMENTED_ASSIGNMENT:
            direction = IODirection.READ_WRITE
        elif parent.type == cs.TS_PY_ASSIGNMENT:
            direction = IODirection.WRITE
        else:
            return IODirection.READ
        left = parent.child_by_field_name(cs.FIELD_LEFT)
        return (
            direction if left is not None and left.id == node.id else IODirection.READ
        )

    @staticmethod
    def _method_receiver_handles(
        call_node: Node,
        raw_name: str,
        handles: Mapping[str, Collection[HandleBinding]],
        import_map: dict[str, str],
        ctor_by_name: dict[str, HandleConstructor],
    ) -> Collection[HandleBinding]:
        receiver, sep, _method = raw_name.rpartition(cs.SEPARATOR_DOT)
        if not sep:
            return ()
        bound = handles.get(receiver)
        if bound:
            return bound
        inline = inline_python_handle(call_node, import_map, ctor_by_name)
        return (inline,) if inline is not None else ()

    def _emit_handle_methods(
        self,
        call_node: Node,
        caller_spec: tuple[str, str, str],
        raw_name: str,
        bindings: Collection[HandleBinding],
        import_map: dict[str, str],
    ) -> bool:
        emitted = False
        for binding in bindings:
            if self._emit_handle_method(
                call_node, caller_spec, raw_name, binding, import_map
            ):
                emitted = True
        return emitted

    def _emit_handle_method(
        self,
        call_node: Node,
        caller_spec: tuple[str, str, str],
        raw_name: str,
        binding: HandleBinding,
        import_map: dict[str, str],
    ) -> bool:
        method = raw_name.rpartition(cs.SEPARATOR_DOT)[2]
        direction = IO_HANDLE_METHODS.get(binding.kind, {}).get(method)
        if direction is None:
            return False
        if binding.kind == ResourceKind.DATABASE and method.startswith("execute"):
            direction = sql_direction(call_node, direction)
        if binding.kind == ResourceKind.NETWORK:
            constants = self.urls.constants(call_node, PYTHON_URL_GRAMMAR, import_map)
            binding = python_request_binding(call_node, method, binding, constants)
        verb = python_http_method(call_node, binding.kind, method)
        if verb:
            direction = HTTP_VERB_DIRECTIONS[verb]
        self._emit(
            caller_spec,
            direction,
            binding.kind,
            binding.identity,
            verb,
            python_sends_body(call_node, verb),
        )
        return True

    def _emit(
        self,
        caller_spec: tuple[str, str, str],
        direction: IODirection,
        kind: ResourceKind,
        identity: str,
        method: str | None = None,
        sends_body: bool = False,
    ) -> None:
        # Skip the Resource node when no edge is enabled so selective capture leaves
        # no orphaned nodes.
        rels = [r for r in self._rels(direction) if self._selection.rel_enabled(r)]
        if not rels:
            return
        qualified_name = resource_qn(kind, identity, self._project_name)
        self.ingestor.ensure_node_batch(
            cs.NodeLabel.RESOURCE,
            {
                cs.KEY_QUALIFIED_NAME: qualified_name,
                cs.KEY_NAME: identity,
                KEY_KIND: kind.value,
            },
        )
        for rel in rels:
            props: PropertyDict = {cs.KEY_HTTP_METHOD: method} if method else {}
            if sends_body and rel == cs.RelationshipType.WRITES_TO:
                props[cs.KEY_SENDS_BODY] = True
            self.ingestor.ensure_relationship_batch(
                caller_spec,
                rel,
                (cs.NodeLabel.RESOURCE, cs.KEY_QUALIFIED_NAME, qualified_name),
                properties=props or None,
            )

    @staticmethod
    def _rels(direction: IODirection) -> list[cs.RelationshipType]:
        if direction == IODirection.READ_WRITE:
            return [
                cs.RelationshipType.READS_FROM,
                cs.RelationshipType.WRITES_TO,
            ]
        return [_DIRECTION_REL[direction]]
