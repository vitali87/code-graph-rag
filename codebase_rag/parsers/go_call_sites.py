"""The arguments an edit of a Go file may hand a receiver anew (issue #3781).

A flow edge `Apply -> A` starts in the file defining Apply, which invokes
its parameter, and is written from the walk of the file whose call hands `A`
on. An edit of that call handing Apply another function moves the edge, and
Apply's file must walk with it. Python's and JS/TS's interface fingerprints
say when an edit can have; Go has none, and taking every Go edit as one
re-parsed half of golang/tools for a comment. The graph keeps what each of
the file's functions was before the edit, its `anchor_hash`: its code with
comments and layout left out. A call in a function keeping its hash hands on
what it did, so only the calls of the functions whose hash moved are read.

Of their arguments, those the call pass can bind as a function of the
project, read without types: a bare name the function does not bind itself
(a parameter or local holds no function of the project), or a member of a
project package the file imports (`p.A`). Not a member of any other value,
as a field reads as a method value does and field names are method names
everywhere (`x.Name`). Nor any argument of a call into a package outside the
project: the closure finds a receiver by its name alone, and the project's
own `Errorf` forwards its arguments on to every logger it has, where
`fmt.Errorf` invokes none.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from .anchor_hash import anchor_hash
from .utils import safe_decode_text

_DECLARATIONS = frozenset({cs.TS_GO_FUNCTION_DECLARATION, cs.TS_GO_METHOD_DECLARATION})
# Where a function binds names of its own: each declaration's names, and the
# field holding what a statement declares.
_DECLARING = frozenset(
    {
        cs.TS_GO_PARAMETER_DECLARATION,
        cs.TS_GO_VARIADIC_PARAMETER_DECLARATION,
        cs.TS_GO_VAR_SPEC,
        cs.TS_GO_CONST_SPEC,
    }
)
_DECLARED_IN = {
    cs.TS_GO_SHORT_VAR_DECLARATION: cs.FIELD_LEFT,
    cs.TS_GO_RANGE_CLAUSE: cs.FIELD_LEFT,
    cs.TS_GO_RECEIVE_STATEMENT: cs.FIELD_LEFT,
    cs.TS_GO_TYPE_SWITCH_STATEMENT: cs.FIELD_ALIAS,
}


class MovedArgument(NamedTuple):
    # An argument of a call in a function whose code moved: the callee by its
    # simple name, the argument's position, the function it names, and
    # whether it names it bare, as a function of the file's own package.
    callee: str
    position: int
    name: str
    bare: bool


def moved_arguments(
    root: Node, old_hashes: Collection[str], in_project: Callable[[str], bool]
) -> tuple[MovedArgument, ...]:
    """The arguments that may name a function, of the calls in the file's
    top-level functions and methods whose `anchor_hash` is not among
    `old_hashes`, those of its functions before the edit. `in_project` says
    whether an import path is a package of the project."""
    imports = _imported_packages(root, in_project)
    found: list[MovedArgument] = []
    for declaration in root.named_children:
        if declaration.type not in _DECLARATIONS or (
            anchor_hash(declaration) in old_hashes
        ):
            continue
        bound = _bound_names(declaration)
        for call in _calls(declaration):
            found.extend(_call_arguments(call, imports, bound))
    return tuple(found)


def _imported_packages(
    root: Node, in_project: Callable[[str], bool]
) -> dict[str, bool]:
    """Each name the file imports a package by, and whether the package is
    the project's."""
    packages: dict[str, bool] = {}
    for spec in _nodes(root, frozenset({cs.TS_IMPORT_SPEC})):
        path_node = spec.child_by_field_name(cs.TS_GO_FIELD_PATH)
        if path_node is None or not (
            path := (safe_decode_text(path_node) or "").strip(cs.GO_IMPORT_QUOTES)
        ):
            continue
        alias = spec.child_by_field_name(cs.FIELD_NAME)
        # As the import pass names it (`_parse_go_import_spec`).
        name = (
            safe_decode_text(alias)
            if alias is not None
            else path.rpartition(cs.SEPARATOR_SLASH)[2]
        )
        if name:
            packages[name] = in_project(path)
    return packages


def _bound_names(declaration: Node) -> frozenset[str]:
    """Every name `declaration` binds itself, anywhere in it: what it hands
    on by such a name is its own value, not the project's function by that
    name."""
    names: set[str] = set()
    for node in _nodes(declaration, frozenset({*_DECLARING, *_DECLARED_IN})):
        field = _DECLARED_IN.get(node.type)
        held = node.child_by_field_name(field) if field else node
        if held is not None:
            names.update(_identifiers(held))
    return frozenset(names)


def _identifiers(node: Node) -> Iterator[str]:
    # The names a declaration lists: its own identifier children, or those of
    # the expression list it declares, or the identifier it is.
    if node.type == cs.TS_GO_IDENTIFIER:
        if text := safe_decode_text(node):
            yield text
        return
    for child in node.named_children:
        if child.type == cs.TS_GO_IDENTIFIER and (text := safe_decode_text(child)):
            yield text


def _calls(declaration: Node) -> Iterator[Node]:
    return _nodes(declaration, frozenset({cs.TS_GO_CALL_EXPRESSION}))


def _nodes(root: Node, types: frozenset[str]) -> Iterator[Node]:
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in types:
            yield node
        stack.extend(node.named_children)


def _call_arguments(
    call: Node, imports: Mapping[str, bool], bound: Collection[str]
) -> list[MovedArgument]:
    callee = call.child_by_field_name(cs.FIELD_FUNCTION)
    arguments = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if callee is None or arguments is None or _package_of(callee, imports) is False:
        return []
    if not (name := _member_name(callee)):
        return []
    found: list[MovedArgument] = []
    # Counted as the call pass counts them (`callable_flow_scope._arguments`):
    # among the argument list's named children, a comment included.
    for position, argument in enumerate(arguments.named_children):
        if argument.type == cs.TS_GO_IDENTIFIER:
            text = safe_decode_text(argument)
            if text and text not in bound:
                found.append(MovedArgument(name, position, text, True))
        elif _package_of(argument, imports) and (member := _member_name(argument)):
            found.append(MovedArgument(name, position, member, False))
    return found


def _package_of(node: Node, imports: Mapping[str, bool]) -> bool | None:
    """For a member of an imported package (`pkg.Name`), whether the package
    is the project's; None for anything else."""
    if node.type != cs.TS_GO_SELECTOR_EXPRESSION:
        return None
    operand = node.child_by_field_name(cs.FIELD_OPERAND)
    if operand is None or operand.type != cs.TS_GO_IDENTIFIER:
        return None
    return imports.get(safe_decode_text(operand) or "")


def _member_name(node: Node) -> str | None:
    # The simple name a callee or argument is written with: `Apply`, or the
    # member of `p.Apply`.
    if node.type == cs.TS_GO_SELECTOR_EXPRESSION:
        member = node.child_by_field_name(cs.TS_GO_FIELD_FIELD)
        return safe_decode_text(member) if member is not None else None
    return safe_decode_text(node) if node.type == cs.TS_GO_IDENTIFIER else None


def dropped_values(
    key: str, source: bytes, values: Iterable[tuple[str, str]]
) -> frozenset[tuple[str, str]]:
    """Of the functions the file at `key` named as values before its edit
    (`values`, as (path, name), from its old REFERENCES edges), those of
    other files whose name it no longer writes, now `source`: a callback it
    handed may be gone, and a receiver's edge to it with it. A name still
    written anywhere, if only in a comment, is taken as still named. A
    function of its own file needs no rule: an edge into it is an edge into
    the re-parsed file, and the rules for those bring its receiver in."""
    foreign = {(path, name) for path, name in values if path != key}
    if not foreign:
        return frozenset()
    text = source.decode(cs.ENCODING_UTF8, errors=cs.DECODE_ERRORS_REPLACE)
    written = set(cs.GO_WRITTEN_NAME.findall(text))
    return frozenset((path, name) for path, name in foreign if name not in written)
