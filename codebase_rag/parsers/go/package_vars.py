"""What a Go package's variables hold, on the Python side of the fallback.

The Rust engine reads the same (`package_bindings` in `engine/go/extract.rs`);
the two answer alike.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text

_FUNCTION_NAMES = frozenset({cs.TS_GO_IDENTIFIER, cs.TS_GO_SELECTOR_EXPRESSION})
# A line that can start an exported variable as a name: `var Hook = f`, alone
# or in a group. The rest of a package is not parsed to look for one.
_STARTS_AS_A_NAME = re.compile(
    rb"^[ \t]*(?:var[ \t]+)?[A-Z][^=:\n]*=[ \t]*[A-Za-z_][\w., \t]*(?://.*)?\r?$",
    re.MULTILINE,
)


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
        for name, function in declared_variables(root):
            held[name] = (
                (module_qn, function) if function and name not in held else None
            )
    functions = {name: value for name, value in held.items() if value is not None}
    for root in roots if functions else ():
        for name in assigned_names(root):
            functions.pop(name, None)
    return functions


def declared_variables(root: Node) -> Iterable[tuple[str, str | None]]:
    """Each name a package-level `var` declares, with the function name its
    initializer is (`f`, `pkg.F`) or None."""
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


def assigned_names(root: Node) -> Iterable[str]:
    """Each bare name a file assigns to with `=`, wherever it stands."""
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


def exported_functions(
    changed: Mapping[str, bytes],
    unchanged: Mapping[str, bytes],
    parse: Callable[[bytes], Node],
) -> tuple[set[str], bool]:
    """The exported variables of one package that start as a function, and
    whether a changed file declares or assigns to one of them. Another package
    calls `p.Hook()`, and the edge ends at the function, so a sync asks here
    whether such a call may run another function now."""
    held: set[str] = set()
    touched: set[str] = set()
    for source in changed.values():
        root = parse(source)
        variables = _exported_variables(root)
        held |= {name for name, function in variables.items() if function}
        touched |= variables.keys()
        touched.update(assigned_names(root))
    for source in unchanged.values():
        if _STARTS_AS_A_NAME.search(source) is not None:
            variables = _exported_variables(parse(source))
            held |= {name for name, function in variables.items() if function}
    return held, not held.isdisjoint(touched)


def _exported_variables(root: Node) -> dict[str, bool]:
    """Each exported variable of a file, and whether a declaration starts it
    as a function."""
    found: dict[str, bool] = {}
    for name, function in declared_variables(root):
        if name[:1].isupper():
            found[name] = found.get(name, False) or function is not None
    return found
