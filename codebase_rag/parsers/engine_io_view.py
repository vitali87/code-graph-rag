"""The I/O group's view of the files whose calls the Rust engine walks, until
phase 5 moves that group (docs/reports/PHASE3_GO.md, section 5, for Go;
docs/reports/PHASE4_JSTS.md, section 6, for JavaScript and TypeScript;
docs/reports/PHASE4_PYTHON.md, section 6, for Python).

With the `io` group on, Python's I/O access, RPC exposure and flow walks
still run on each caller, but what the language's analysis knows of the
caller is the engine's: its call pass lists each caller where Python's call
pass would reach it (`GoCaller`, `SpanCaller`), with the callee
`resolve_function_call` binds each call under it to, and for Go its local
variable types and its positional parameter slots, which the walks read off
another language's caller themselves. Python finds the caller's node in its own
tree of the file by its span (`find_caller`),
`CallProcessor.walk_engine_callers` runs the three walks on it, and the
resolver answers a call the flow walk asks of from the caller's table: a Go
call by its key (`site_key`), one of another language by its span.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..engine_frame import RawSpanCaller
from ..types_defs import GoCaller, NodeType, SpanCaller
from .frontends.protocol import CallSiteKey
from .semantic_call_join import call_site_key
from .utils import safe_decode_text

type EngineCaller = GoCaller | SpanCaller


class EngineIoFile(NamedTuple):
    """A file the engine walked the calls of, as the I/O group's walks take
    it: its path from the root and, when the run holds it, on disk, its
    language, its module, its callers and the md5 of the bytes the engine
    read."""

    key: str
    path: Path | None
    language: cs.SupportedLanguage
    module_qn: str
    callers: Sequence[EngineCaller]
    digest: str | None


def span_caller(raw: RawSpanCaller) -> SpanCaller:
    """A JS/TS or a Python caller as the engine hands it over."""
    kind, start, end, qualified_name, label, callees = raw
    return SpanCaller(
        kind=kind,
        start_byte=start,
        end_byte=end,
        qualified_name=qualified_name,
        label=label,
        callees={
            span: None if callee is None else (NodeType(callee[0]), callee[1])
            for span, callee in callees
        },
    )


def find_caller(root: Node, caller: EngineCaller) -> Node | None:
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
