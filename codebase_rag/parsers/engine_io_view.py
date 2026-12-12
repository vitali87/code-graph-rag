"""The I/O group's view of the Go files the Rust engine indexes, until phase
5 moves that group (docs/reports/PHASE3_GO.md, section 5).

With the `io` group on, Python's I/O access, RPC exposure and flow walks
still run on each Go caller, but what Go's analysis knows of the caller is
the engine's: its call pass lists each caller where Python's call pass
would reach it (`GoCaller`), with its local variable types, its positional
parameter slots and the callee `resolve_function_call` binds each call
under it to. Python finds the caller's node in its own tree of the file by
its span (`find_caller`), `CallProcessor.walk_engine_callers` runs the
three walks on it, and the resolver answers a Go call the flow walk asks
of from the caller's table, by the call's key (`site_key`).
"""

from __future__ import annotations

from pathlib import Path

from tree_sitter import Node

from .. import constants as cs
from ..types_defs import GoCaller
from .frontends.protocol import CallSiteKey
from .semantic_call_join import call_site_key
from .utils import safe_decode_text


def find_caller(root: Node, caller: GoCaller) -> Node | None:
    """The caller's node in `root`'s tree: the node of its kind spanning
    exactly its bytes, reached from the smallest node spanning them, which
    may be a child that spans them too."""
    node = root.descendant_for_byte_range(caller.start_byte, caller.end_byte)
    while node is not None and (
        node.type != caller.kind
        or node.start_byte != caller.start_byte
        or node.end_byte != caller.end_byte
    ):
        node = node.parent
    return node


def _name_token(callee: Node | None) -> Node | None:
    # The callee's name token, as the Go type checker names a site's.
    if callee is None:
        return None
    if callee.type == cs.TS_GO_IDENTIFIER:
        return callee
    if callee.type == cs.TS_GO_SELECTOR_EXPRESSION:
        return callee.child_by_field_name(cs.FIELD_FIELD)
    if callee.type == cs.TS_GO_INDEX_EXPRESSION:
        return _name_token(callee.child_by_field_name(cs.FIELD_OPERAND))
    if callee.type == cs.TS_PARENTHESIZED_EXPRESSION:
        inner = callee.named_children
        return _name_token(inner[0] if inner else None)
    return None


def site_key(
    call_node: Node,
    module_qn: str,
    module_paths: dict[str, Path],
    repo_path: Path,
) -> CallSiteKey | None:
    """Where a Go call sits, as the engine keys its callees: by its callee's
    name token, as the type checker keys a site, or, for a callee with none
    (a function literal, a call's result), by where the callee starts and
    its whole text. None for a call with no callee, or in no module."""
    callee = call_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if callee is None:
        return None
    token = _name_token(callee)
    node = callee if token is None else token
    return call_site_key(
        node, safe_decode_text(node) or "", module_qn, module_paths, repo_path
    )
