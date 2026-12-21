"""Index single-declaration macros, without running a preprocessor."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

from ... import constants as cs
from ...language_spec import systemverilog_name
from ...types_defs import NodeType, PropertyDict
from ..utils import safe_decode_text
from .syntax import children, identifiers, owners

if TYPE_CHECKING:
    from pathlib import Path

    from tree_sitter import Node, Parser

    from ...services import IngestorProtocol
    from ...types_defs import FunctionRegistryTrieProtocol, SimpleNameLookup
    from .imports import Project


class Include(NamedTuple):
    path: str


class _Template(NamedTuple):
    design: bool
    name: str
    formals: tuple[str, ...]


class _Define(NamedTuple):
    name: str
    template: _Template | None


class _Undef(NamedTuple):
    name: str | None


class _Invoke(NamedTuple):
    macro: str
    args: tuple[str, ...]
    scope: tuple[str, ...]
    start: tuple[int, int]
    end: tuple[int, int]


type Directive = Include | _Define | _Undef | _Invoke


def _template(node: Node, head: Node, parser: Parser) -> _Template | None:
    body = next(children(node, cs.SV_MACRO_TEXT), None)
    if body is None or body.end_byte - body.start_byte > cs.SV_MACRO_MAX_BYTES:
        return None
    source = body.text
    if not source or b"`" in source:
        return None
    params = next(children(head, cs.SV_MACRO_FORMALS), None)
    formals: list[str] = []
    if params:
        for param in children(params, cs.SV_MACRO_FORMAL):
            names = identifiers(param)
            if len(names) != 1 or names[0] in formals:
                return None
            formals.append(names[0])
    # Parse the template itself. No substitution can inject an expression,
    # extra declaration or recursive invocation into this tree.
    root = parser.parse(
        source.replace(b"\\\r\n", b"\n").replace(b"\\\n", b"\n")
    ).root_node
    decl = root.named_child(0)
    if root.has_error or root.named_child_count != 1 or decl is None:
        return None
    design = decl.type in cs.SV_DESIGN_UNITS
    if not design and decl.type not in cs.SV_ROUTINES:
        return None
    if name := systemverilog_name(decl):
        return _Template(design, name, tuple(formals))
    return None


def read(node: Node, module: str, parser: Parser) -> Directive | None:
    if node.type == cs.SV_UNDEF_ALL:
        return _Undef(None)
    if node.type == cs.SV_DEFINE:
        head = next(children(node, cs.SV_MACRO_NAME), None)
        if head and (names := identifiers(head)):
            return _Define(names[0], _template(node, head, parser))
        return None
    names = identifiers(node)
    if not names:
        return None
    if node.type == cs.SV_UNDEF:
        return _Undef(names[0])
    if (
        node.parent is None
        or node.parent.type not in cs.SV_MACRO_ITEM_SCOPES
        or node.end_byte - node.start_byte > cs.SV_MACRO_MAX_BYTES
        or node.has_error
    ):
        return None
    args: list[str] = []
    if params := next(children(node, cs.SV_MACRO_ACTUALS), None):
        for arg in children(params, cs.SV_MACRO_ARGUMENT):
            value = safe_decode_text(arg)
            if not value or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_$]*", value):
                return None
            args.append(value)
    return _Invoke(
        names[0], tuple(args), owners(node, module), node.start_point, node.end_point
    )


def _declarations(project: Project, module: str) -> Iterator[tuple[_Invoke, str, bool]]:
    # Include order matters to `undef. Visit each header once, even when
    # include guards are absent or a pair of headers include each other.
    seen = {module}
    active: dict[str, _Template | None] = {}
    stack = [(module, iter(project.directives[module]))]
    while stack:
        path, items = stack[-1]
        item = next(items, None)
        if item is None:
            stack.pop()
        elif isinstance(item, Include):
            if (header := project.header(path, item.path)) and header not in seen:
                seen.add(header)
                stack.append((header, iter(project.directives[header])))
        elif isinstance(item, _Define):
            active[item.name] = item.template if item.name not in active else None
        elif isinstance(item, _Undef):
            if item.name:
                active.pop(item.name, None)
            else:
                active.clear()
        elif path == module and (template := active.get(item.macro)):
            if len(item.args) != len(template.formals):
                continue
            name = template.name
            if name in template.formals:
                name = item.args[template.formals.index(name)]
            if not template.design or len(item.scope) == 1:
                yield item, name, template.design


def materialize(
    project: Project,
    root: Path,
    ingestor: IngestorProtocol,
    registry: FunctionRegistryTrieProtocol,
    lookup: SimpleNameLookup,
) -> None:
    for module, items in project.directives.items():
        if not any(isinstance(item, _Invoke) for item in items):
            continue
        path = project.paths[module]
        for site, name, design in _declarations(project, module):
            owner = cs.SEPARATOR_DOT.join(site.scope)
            if design:
                project.designs[name].append(module)
            kinds = (
                (NodeType.CLASS, NodeType.METHOD)
                if design
                else (NodeType.METHOD if len(site.scope) > 1 else NodeType.FUNCTION,)
            )
            for kind in kinds:
                qn = f"{owner}.{name}"
                if qn in registry:
                    break
                props: PropertyDict = {
                    cs.KEY_NAME: name,
                    cs.KEY_QUALIFIED_NAME: qn,
                    cs.KEY_PATH: path,
                    cs.KEY_ABSOLUTE_PATH: (root / path).as_posix(),
                    cs.KEY_START_LINE: site.start[0] + 1,
                    cs.KEY_START_COL: site.start[1],
                    cs.KEY_END_LINE: site.end[0] + 1,
                    cs.KEY_END_COL: site.end[1],
                    cs.KEY_GENERATED: True,
                    cs.KEY_GENERATOR: site.macro,
                    cs.KEY_IS_EXPORTED: True,
                }
                ingestor.ensure_node_batch(kind.value, props)
                registry[qn] = kind
                registry.mark_language(qn, cs.SupportedLanguage.SYSTEMVERILOG)
                lookup[name].add(qn)
                method = kind == NodeType.METHOD
                label = cs.NodeLabel.CLASS if method else cs.NodeLabel.MODULE
                ingestor.ensure_relationship_batch(
                    (label, cs.KEY_QUALIFIED_NAME, owner),
                    cs.RelationshipType.DEFINES_METHOD
                    if method
                    else cs.RelationshipType.DEFINES,
                    (kind.value, cs.KEY_QUALIFIED_NAME, qn),
                )
                owner = qn
