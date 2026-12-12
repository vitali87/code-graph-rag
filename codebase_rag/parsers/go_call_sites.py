"""What an edit of a Go file may have moved at its call sites (issue #3781).

A flow edge `Apply -> A` starts in the file defining Apply, which invokes
its parameter, and is written from the walk of the file whose call hands `A`
on. An edit of that call handing Apply another function moves the edge, and
Apply's file must walk with it. Python's and JS/TS's interface fingerprints
say when an edit can have; Go has none, and taking every Go edit as one
re-parsed half of golang/tools for a comment. The graph keeps what each of
the file's functions was before the edit: its `anchor_hash`, its code with
comments and layout left out, and the functions its code named as values
(its REFERENCES edges, a function literal's in the function holding it). So
only the functions whose hash moved are read (`read_go_edit`).

Each such function's calls bring in the receivers of every function of the
project they hand on (`handed_functions`), whatever the function handed
before: what the graph says it named cannot tell a callback from a name the
call pass resolved past a local of the same name, and a callback hidden so
would keep its old edge. About 1.5% of golang/tools' functions hand one
on, so a body edit elsewhere brings in nothing. A function of
another file a changed function named and no longer names brings in the
receivers holding a flow edge into it (`dropped_values`): its callback may
be gone.

A function is known by its package and name, as the call pass binds it: a
bare name no scope around the call binds (`binds_locally`: a parameter or
local holds no function of the project) is its own package's, and a member
of a project package the file imports is that package's, whatever the file
calls the import. Not a member of any other value, as a field reads as a
method value does and field names are method names everywhere (`x.Name`).
Nor any argument of a call into a package outside the project: the closure
finds a receiver by its name alone, and the project's own `Errorf` forwards
its arguments on to every logger it has, where `fmt.Errorf` invokes none.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from pathlib import PurePosixPath
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from .anchor_hash import anchor_hash
from .go.utils import binds_locally
from .utils import safe_decode_text

_DECLARATIONS = frozenset({cs.TS_GO_FUNCTION_DECLARATION, cs.TS_GO_METHOD_DECLARATION})
_NAMES = frozenset({cs.TS_GO_IDENTIFIER, cs.TS_GO_FIELD_IDENTIFIER})


class HandedValue(NamedTuple):
    # A function of the project a call hands on: the callee by its simple
    # name, the argument's position, and the function by the dotted
    # directory of its package and its name.
    callee: str
    position: int
    package: str
    name: str


class ChangedFunction(NamedTuple):
    # A top-level function or method of the edited file whose code moved: its
    # name, the functions its calls hand on, and each name it writes with the
    # packages it writes it through (None for a bare name, a member of a
    # value or of a package outside the project, which the graph may have
    # resolved to any function by that name).
    name: str
    handed: tuple[HandedValue, ...]
    written: Mapping[str, frozenset[str | None]]

    def still_names(self, package: str, name: str) -> bool:
        """Whether the function may still name `package`'s function `name`:
        it writes the name other than as a member of another project
        package."""
        through = self.written.get(name, frozenset())
        return None in through or package in through


class GoFileEdit(NamedTuple):
    # The anchor hashes of the edited file's top-level functions and
    # methods, and those whose hash the graph did not hold.
    hashes: frozenset[str]
    changed: tuple[ChangedFunction, ...]


def read_go_edit(
    root: Node,
    old_hashes: Collection[str],
    own_package: str,
    package_of: Callable[[str], str | None],
) -> GoFileEdit:
    """The edited file at `root` against `old_hashes`, its functions' anchor
    hashes before the edit. `own_package` is the dotted directory of the
    file's package, and `package_of` gives that of an import path, or None
    for a package outside the project."""
    imports = _imported_packages(root, package_of)
    hashes: set[str] = set()
    changed: list[ChangedFunction] = []
    for declaration in root.named_children:
        if declaration.type not in _DECLARATIONS:
            continue
        hashes.add(digest := anchor_hash(declaration))
        name_node = declaration.child_by_field_name(cs.FIELD_NAME)
        if digest in old_hashes or not (name := safe_decode_text(name_node)):
            continue
        reader = _Reader(declaration, imports, own_package)
        changed.append(ChangedFunction(name, reader.handed(), reader.written()))
    return GoFileEdit(frozenset(hashes), tuple(changed))


def _imported_packages(
    root: Node, package_of: Callable[[str], str | None]
) -> dict[str, str | None]:
    """Each name the file imports a package by, with the package's dotted
    directory, None for one outside the project."""
    packages: dict[str, str | None] = {}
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
            packages[name] = package_of(path)
    return packages


class _Reader:
    """One changed function's calls and names, each read in the scope it is
    written in."""

    __slots__ = ("_declaration", "_imports", "_own")

    def __init__(
        self,
        declaration: Node,
        imports: Mapping[str, str | None],
        own_package: str,
    ) -> None:
        self._declaration = declaration
        self._imports = imports
        self._own = own_package

    def handed(self) -> tuple[HandedValue, ...]:
        found: list[HandedValue] = []
        for call in _nodes(self._declaration, frozenset({cs.TS_GO_CALL_EXPRESSION})):
            found.extend(self._call_values(call))
        return tuple(found)

    def written(self) -> dict[str, frozenset[str | None]]:
        through: dict[str, set[str | None]] = {}
        for node in _nodes(self._declaration, _NAMES):
            if name := safe_decode_text(node):
                through.setdefault(name, set()).add(self._written_through(node))
        return {name: frozenset(packages) for name, packages in through.items()}

    def _written_through(self, node: Node) -> str | None:
        # The project package a member is written through (`p.A`), None for
        # anything else.
        parent = node.parent
        if (
            parent is None
            or parent.type != cs.TS_GO_SELECTOR_EXPRESSION
            or parent.child_by_field_name(cs.TS_GO_FIELD_FIELD) != node
        ):
            return None
        return self._package(parent)

    def _call_values(self, call: Node) -> list[HandedValue]:
        callee = call.child_by_field_name(cs.FIELD_FUNCTION)
        arguments = call.child_by_field_name(cs.FIELD_ARGUMENTS)
        if callee is None or arguments is None or self._outside(callee):
            return []
        if not (callee_name := _member_name(callee)):
            return []
        found: list[HandedValue] = []
        # Counted as the call pass counts them (`callable_flow_scope._arguments`):
        # among the argument list's named children, a comment included.
        for position, argument in enumerate(arguments.named_children):
            if (value := self._value(argument)) is not None:
                found.append(HandedValue(callee_name, position, *value))
        return found

    def _value(self, argument: Node) -> tuple[str, str] | None:
        """The package and name of the project function `argument` names."""
        if argument.type == cs.TS_GO_IDENTIFIER:
            name = safe_decode_text(argument)
            if name and not binds_locally(argument, name):
                return self._own, name
            return None
        package = self._package(argument)
        member = _member_name(argument)
        return (package, member) if package is not None and member else None

    def _package(self, selector: Node) -> str | None:
        """The project package a member is read from (`pkg.Name`)."""
        operand = selector.child_by_field_name(cs.FIELD_OPERAND)
        if selector.type != cs.TS_GO_SELECTOR_EXPRESSION or operand is None:
            return None
        if operand.type != cs.TS_GO_IDENTIFIER or not (
            alias := safe_decode_text(operand)
        ):
            return None
        if binds_locally(operand, alias):
            return None
        return self._imports.get(alias)

    def _outside(self, callee: Node) -> bool:
        # A call into a package outside the project (`fmt.Errorf`).
        if callee.type != cs.TS_GO_SELECTOR_EXPRESSION:
            return False
        operand = callee.child_by_field_name(cs.FIELD_OPERAND)
        alias = safe_decode_text(operand) if operand is not None else None
        return (
            alias is not None
            and alias in self._imports
            and self._imports[alias] is None
            and not binds_locally(callee, alias)
        )


def _nodes(root: Node, types: frozenset[str]) -> Iterator[Node]:
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in types:
            yield node
        stack.extend(node.named_children)


def _member_name(node: Node) -> str | None:
    # The simple name a callee or argument is written with: `Apply`, or the
    # member of `p.Apply`.
    if node.type == cs.TS_GO_SELECTOR_EXPRESSION:
        member = node.child_by_field_name(cs.TS_GO_FIELD_FIELD)
        return safe_decode_text(member) if member is not None else None
    return safe_decode_text(node) if node.type == cs.TS_GO_IDENTIFIER else None


class GoFunctionBefore(NamedTuple):
    # A function or method of the edited file as the graph held it: its name,
    # its anchor hash, and the functions it named as values, as (path, name).
    name: str
    anchor_hash: str
    values: frozenset[tuple[str, str]]


def package_dir(path: str) -> str:
    """The dotted directory of the package holding the file at `path`, as
    `resolve_go_import_path` names a project import's."""
    return cs.SEPARATOR_DOT.join(PurePosixPath(path).parent.parts)


def handed_functions(
    edit: GoFileEdit, defined: Collection[tuple[str, str]]
) -> list[HandedValue]:
    """The functions the edited file's changed functions hand on that the
    project defines (`defined`, as (package, name))."""
    return [
        value
        for function in edit.changed
        for value in function.handed
        if (value.package, value.name) in defined
    ]


def dropped_values(
    key: str, edit: GoFileEdit, before: Iterable[GoFunctionBefore]
) -> set[tuple[str, str]]:
    """The functions of other files, as (path, name), that a function of the
    file at `key` named as a value before its edit and no longer may: its
    code moved, and the function by its name, if any is left, no longer
    writes the name but as a member of another package. A receiver's edge
    to such a callback may be gone. A function of the file's own needs no
    rule: an edge into it is an edge into the re-parsed file, and the rules
    for those bring its receiver in."""
    dropped: set[tuple[str, str]] = set()
    for function in before:
        if function.anchor_hash in edit.hashes:
            continue
        now = [later for later in edit.changed if later.name == function.name]
        dropped.update(
            (path, name)
            for path, name in function.values
            if path != key
            and not any(later.still_names(package_dir(path), name) for later in now)
        )
    return dropped
