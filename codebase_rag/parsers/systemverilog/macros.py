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


def _formals(head: Node) -> tuple[str, ...] | None:
    """The names of a macro's parameters, None when they cannot be told apart."""
    params = next(children(head, cs.SV_MACRO_FORMALS), None)
    names = [
        identifiers(param)
        for param in (children(params, cs.SV_MACRO_FORMAL) if params else ())
    ]
    formals = tuple(name[0] for name in names if len(name) == 1)
    return formals if len(set(formals)) == len(names) else None


def _template(node: Node, head: Node, parser: Parser) -> _Template | None:
    body = next(children(node, cs.SV_MACRO_TEXT), None)
    if body is None or body.end_byte - body.start_byte > cs.SV_MACRO_MAX_BYTES:
        return None
    source = body.text
    if not source or b"`" in source:
        return None
    formals = _formals(head)
    if formals is None:
        return None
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
        return _Template(design, name, formals)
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
    params = next(children(node, cs.SV_MACRO_ACTUALS), None)
    args = tuple(
        safe_decode_text(arg) or ""
        for arg in (children(params, cs.SV_MACRO_ARGUMENT) if params else ())
    )
    if not all(re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_$]*", arg) for arg in args):
        return None
    return _Invoke(
        names[0], args, owners(node, module), node.start_point, node.end_point
    )


def _ordered(project: Project, module: str) -> Iterator[tuple[str, Directive]]:
    """The directives a file sees, with the file each stands in."""
    # Include order matters to `undef. Visit each header once, even when
    # include guards are absent or a pair of headers include each other.
    seen = {module}
    stack = [(module, iter(project.directives[module]))]
    while stack:
        path, items = stack[-1]
        item = next(items, None)
        if item is None:
            stack.pop()
        elif not isinstance(item, Include):
            yield path, item
        elif (header := project.header(path, item.path)) and header not in seen:
            seen.add(header)
            stack.append((header, iter(project.directives[header])))


def _declarations(project: Project, module: str) -> Iterator[tuple[_Invoke, str, bool]]:
    active: dict[str, _Template | None] = {}
    for path, item in _ordered(project, module):
        match item:
            case _Define():
                active[item.name] = item.template if item.name not in active else None
            case _Undef(name=None):
                active.clear()
            case _Undef():
                active.pop(item.name, None)
            case _Invoke() if path == module and (template := active.get(item.macro)):
                if name := _declared_name(template, item):
                    yield item, name, template.design


def _declared_name(template: _Template, call: _Invoke) -> str | None:
    if len(call.args) != len(template.formals):
        return None
    if template.design and len(call.scope) > 1:
        return None
    if template.name in template.formals:
        return call.args[template.formals.index(template.name)]
    return template.name


def materialize(
    project: Project,
    root: Path,
    ingestor: IngestorProtocol,
    registry: FunctionRegistryTrieProtocol,
    lookup: SimpleNameLookup,
) -> None:
    used = [
        module
        for module, items in project.directives.items()
        if any(isinstance(item, _Invoke) for item in items)
    ]
    for module in used:
        path = project.paths[module]
        for site, name, design in _declarations(project, module):
            if design:
                project.designs[name].append(module)
            owner = cs.SEPARATOR_DOT.join(site.scope)
            for kind in _kinds(site, design):
                qn = f"{owner}.{name}"
                if qn in registry:
                    break
                registry[qn] = kind
                registry.mark_language(qn, cs.SupportedLanguage.SYSTEMVERILOG)
                lookup[name].add(qn)
                _emit(
                    ingestor, owner, kind, _generated_props(site, name, qn, path, root)
                )
                owner = qn


def _emit(
    ingestor: IngestorProtocol, owner: str, kind: NodeType, props: PropertyDict
) -> None:
    ingestor.ensure_node_batch(kind.value, props)
    label, relation = cs.NodeLabel.MODULE, cs.RelationshipType.DEFINES
    if kind == NodeType.METHOD:
        label, relation = cs.NodeLabel.CLASS, cs.RelationshipType.DEFINES_METHOD
    ingestor.ensure_relationship_batch(
        (label, cs.KEY_QUALIFIED_NAME, owner),
        relation,
        (kind.value, cs.KEY_QUALIFIED_NAME, props[cs.KEY_QUALIFIED_NAME]),
    )


def _kinds(site: _Invoke, design: bool) -> list[NodeType]:
    """A design unit is a type with a routine of its own name inside."""
    if design:
        return [NodeType.CLASS, NodeType.METHOD]
    return [NodeType.METHOD if len(site.scope) > 1 else NodeType.FUNCTION]


def _generated_props(
    site: _Invoke, name: str, qn: str, path: str, root: Path
) -> PropertyDict:
    return {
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
