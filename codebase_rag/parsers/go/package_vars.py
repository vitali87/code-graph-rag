"""What a Go package's variables hold, on the Python side of the fallback.

The Rust engine reads the same (`package_bindings` in `engine/go/extract.rs`);
the two answer alike.
"""

from __future__ import annotations

from collections.abc import Iterable

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text

_FUNCTION_NAMES = frozenset({cs.TS_GO_IDENTIFIER, cs.TS_GO_SELECTOR_EXPRESSION})


def package_functions(files: Iterable[tuple[str, Node]]) -> dict[str, tuple[str, str]]:
    """Each package variable that holds one function for good: the module that
    declares it and the function its initializer names (`f`, `pkg.F`). One
    declared twice, started as anything else or assigned to anywhere in the
    package is left out; a local of the same name counts as the variable,
    which costs an edge at most."""
    roots: list[Node] = []
    held: dict[str, tuple[str, str] | None] = {}
    for module_qn, root in files:
        roots.append(root)
        for name, function in _declared(root):
            held[name] = (
                (module_qn, function) if function and name not in held else None
            )
    functions = {name: value for name, value in held.items() if value is not None}
    for root in roots if functions else ():
        for name in _assigned(root):
            functions.pop(name, None)
    return functions


def _declared(root: Node) -> Iterable[tuple[str, str | None]]:
    stack = [c for c in root.named_children if c.type == cs.TS_GO_VAR_DECLARATION]
    while stack:
        node = stack.pop()
        if node.type != cs.TS_GO_VAR_SPEC:
            stack.extend(node.named_children)
            continue
        value = node.child_by_field_name(cs.FIELD_VALUE)
        values = value.named_children if value is not None else []
        for at, name in enumerate(node.children_by_field_name(cs.FIELD_NAME)):
            started = values[at] if at < len(values) else None
            yield (
                safe_decode_text(name) or "",
                safe_decode_text(started)
                if started is not None and started.type in _FUNCTION_NAMES
                else None,
            )


def _assigned(root: Node) -> Iterable[str]:
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.named_children)
        if node.type != cs.TS_GO_ASSIGNMENT_STATEMENT:
            continue
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        for target in left.named_children if left is not None else ():
            if target.type == cs.TS_GO_IDENTIFIER and (
                name := safe_decode_text(target)
            ):
                yield name
