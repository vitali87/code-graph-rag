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
another file a changed function named and no longer hands on brings in the
receivers holding a flow edge into it (`dropped_values`): its callback may
be gone. What it names but hands on to nothing counts as gone, as the graph
cannot tell such a name from a callback either, and a receiver walked again
for it loses no edge. A function whose code held but which now hands on a
function of the project it never named counts as changed (`rebound`): an
import its code reads binds another package now.

A function is known by its package and name, as the call pass binds it: a
bare name no scope around the call binds (`binds_locally`: a parameter or
local holds no function of the project) is its own package's, or that of a
project package the file imports with a dot; a member of a project package
the file imports is that package's, whatever the file calls the import. Not
a member of any other value, as a field reads as a method value does and
field names are method names everywhere (`x.Name`). Nor any argument of a
call into a package outside the project: the closure finds a receiver by
its name alone, and the project's own `Errorf` forwards its arguments on to
every logger it has, where `fmt.Errorf` invokes none.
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


class HandedValue(NamedTuple):
    # A function of the project a call hands on: the callee by its simple
    # name, the argument's position, and the function by the dotted
    # directory of its package and its name.
    callee: str
    position: int
    package: str
    name: str


class ChangedFunction(NamedTuple):
    # A top-level function or method of the edited file: its name, the
    # functions its calls hand on (a bare name once for each package it may
    # bind in), the import aliases (or None for a bare callee) of calls that
    # pass candidate callbacks, and each (receiver_pkg, receiver_name,
    # callback_pkg, callback_name) handoff whose receiver package is known.
    name: str
    handed: tuple[HandedValue, ...]
    callee_aliases: frozenset[str | None] = frozenset()
    handed_to: frozenset[tuple[str, str, str, str]] = frozenset()

    def hands_on(self, package: str, name: str) -> bool:
        """Whether one of the function's calls hands `package`'s function
        `name` on."""
        return any(
            (value.package, value.name) == (package, name) for value in self.handed
        )

    def hands_to(
        self, receiver_package: str, receiver_name: str, package: str, name: str
    ) -> bool:
        """Whether one of the function's calls hands `package`'s `name` to
        `receiver_package`'s `receiver_name`."""
        return (receiver_package, receiver_name, package, name) in self.handed_to


class GoFileEdit(NamedTuple):
    # The anchor hashes of the edited file's top-level functions and
    # methods, those whose hash the graph did not hold, and, by its hash,
    # each whose hash it did, plus the file's project import bindings.
    hashes: frozenset[str]
    changed: tuple[ChangedFunction, ...]
    held: tuple[tuple[str, ChangedFunction], ...] = ()
    imports: frozenset[tuple[str | None, str]] = frozenset()

    def functions(self) -> Iterator[ChangedFunction]:
        """Every function of the file, changed or held."""
        yield from self.changed
        for _digest, function in self.held:
            yield function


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
    imports = _Imports(root, package_of)
    hashes: set[str] = set()
    changed: list[ChangedFunction] = []
    held: list[tuple[str, ChangedFunction]] = []
    for declaration in root.named_children:
        if declaration.type not in _DECLARATIONS:
            continue
        hashes.add(digest := anchor_hash(declaration))
        name_node = declaration.child_by_field_name(cs.FIELD_NAME)
        if not (name := safe_decode_text(name_node)):
            continue
        handed, callee_aliases, handed_to = _Reader(
            declaration, imports, own_package
        ).scan()
        function = ChangedFunction(name, handed, callee_aliases, handed_to)
        if digest in old_hashes:
            held.append((digest, function))
        else:
            changed.append(function)
    return GoFileEdit(
        frozenset(hashes), tuple(changed), tuple(held), imports.bindings()
    )


class _Imports:
    """Each name the file imports a package by, with the package's dotted
    directory, None for one outside the project; and the project packages it
    imports with a dot, whose names it writes bare."""

    __slots__ = ("dotted", "named")

    def __init__(self, root: Node, package_of: Callable[[str], str | None]) -> None:
        self.named: dict[str, str | None] = {}
        dotted: list[str] = []
        for spec in _nodes(root, frozenset({cs.TS_IMPORT_SPEC})):
            path_node = spec.child_by_field_name(cs.TS_GO_FIELD_PATH)
            if path_node is None or not (
                path := (safe_decode_text(path_node) or "").strip(cs.GO_IMPORT_QUOTES)
            ):
                continue
            alias = spec.child_by_field_name(cs.FIELD_NAME)
            if alias is not None and alias.type == cs.TS_GO_DOT:
                if (package := package_of(path)) is not None:
                    dotted.append(package)
                continue
            # As the import pass names it (`_parse_go_import_spec`).
            name = (
                safe_decode_text(alias)
                if alias is not None
                else path.rpartition(cs.SEPARATOR_SLASH)[2]
            )
            if name:
                self.named[name] = package_of(path)
        self.dotted = tuple(dict.fromkeys(dotted))

    def bindings(self) -> frozenset[tuple[str | None, str]]:
        """Each project import binding as (alias, package), with None for a
        dot import and blank `_` imports omitted."""
        return frozenset(
            {
                *(
                    (alias, pkg)
                    for alias, pkg in self.named.items()
                    if pkg is not None and alias != "_"
                ),
                *((None, pkg) for pkg in self.dotted),
            }
        )


class _Reader:
    """One function's calls, each read in the scope it is written in."""

    __slots__ = ("_declaration", "_imports", "_own")

    def __init__(self, declaration: Node, imports: _Imports, own_package: str) -> None:
        self._declaration = declaration
        self._imports = imports
        self._own = own_package

    def scan(
        self,
    ) -> tuple[
        tuple[HandedValue, ...],
        frozenset[str | None],
        frozenset[tuple[str, str, str, str]],
    ]:
        found: list[HandedValue] = []
        callee_aliases: set[str | None] = set()
        handed_to: set[tuple[str, str, str, str]] = set()
        for call in _nodes(self._declaration, frozenset({cs.TS_GO_CALL_EXPRESSION})):
            self._scan_call(call, found, callee_aliases, handed_to)
        return tuple(found), frozenset(callee_aliases), frozenset(handed_to)

    def _scan_call(
        self,
        call: Node,
        found: list[HandedValue],
        callee_aliases: set[str | None],
        handed_to: set[tuple[str, str, str, str]],
    ) -> None:
        callee = call.child_by_field_name(cs.FIELD_FUNCTION)
        arguments = call.child_by_field_name(cs.FIELD_ARGUMENTS)
        if callee is None or arguments is None:
            return
        # Counted as the call pass counts them (`callable_flow_scope._arguments`):
        # among the argument list's named children, a comment included.
        arg_values = [
            (position, package, name)
            for position, argument in enumerate(arguments.named_children)
            for package, name in self._values(argument)
        ]
        if not arg_values:
            return
        has_alias, alias = self._callee_alias(callee)
        if has_alias:
            callee_aliases.add(alias)
        if self._outside(callee) or not (callee_name := _member_name(callee)):
            return
        callee_pkgs = self._callee_packages(callee)
        for position, package, name in arg_values:
            found.append(HandedValue(callee_name, position, package, name))
            for callee_pkg in callee_pkgs:
                handed_to.add((callee_pkg, callee_name, package, name))

    @staticmethod
    def _callee_alias(callee: Node) -> tuple[bool, str | None]:
        """(True, alias) for a selector whose operand is an unshadowed identifier,
        (True, None) for an unshadowed bare callee (affected by dot imports),
        or (False, None) otherwise."""
        if callee.type == cs.TS_GO_IDENTIFIER:
            name = safe_decode_text(callee)
            return (
                (True, None)
                if name and not binds_locally(callee, name)
                else (False, None)
            )
        if callee.type != cs.TS_GO_SELECTOR_EXPRESSION:
            return False, None
        operand = callee.child_by_field_name(cs.FIELD_OPERAND)
        if (
            operand is not None
            and operand.type == cs.TS_GO_IDENTIFIER
            and (alias := safe_decode_text(operand))
            and not binds_locally(operand, alias)
        ):
            return True, alias
        return False, None

    def _callee_packages(self, callee: Node) -> tuple[str, ...]:
        """The project packages `callee` can bind in when statically known from
        imports alone; empty for a selector on a local/expression receiver."""
        if callee.type == cs.TS_GO_IDENTIFIER:
            name = safe_decode_text(callee)
            if name and not binds_locally(callee, name):
                return (self._own, *self._imports.dotted)
            return ()
        pkg = self._package(callee)
        return (pkg,) if pkg is not None else ()

    def _values(self, argument: Node) -> list[tuple[str, str]]:
        """The package and name of each project function `argument` may
        name: a bare name its own package's, or a dot import's, as only the
        project's definitions say."""
        if argument.type == cs.TS_GO_IDENTIFIER:
            name = safe_decode_text(argument)
            if name and not binds_locally(argument, name):
                return [
                    (package, name) for package in (self._own, *self._imports.dotted)
                ]
            return []
        package = self._package(argument)
        member = _member_name(argument)
        return [(package, member)] if package is not None and member else []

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
        return self._imports.named.get(alias)

    def _outside(self, callee: Node) -> bool:
        # A call into a package outside the project (`fmt.Errorf`).
        if callee.type != cs.TS_GO_SELECTOR_EXPRESSION:
            return False
        operand = callee.child_by_field_name(cs.FIELD_OPERAND)
        alias = safe_decode_text(operand) if operand is not None else None
        named = self._imports.named
        return (
            alias is not None
            and alias in named
            and named[alias] is None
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


def _function_rebound(
    function: ChangedFunction,
    old_named: Collection[tuple[str, str]],
    defined: Collection[tuple[str, str]],
    changed_packages: frozenset[str] | None,
    changed_aliases: frozenset[str | None] | None,
) -> bool:
    handed_defined = {
        (value.package, value.name)
        for value in function.handed
        if (value.package, value.name) in defined
    }
    if any(pair not in old_named for pair in handed_defined):
        return True
    if changed_packages is not None:
        if any(pkg in changed_packages for pkg, _name in handed_defined) or any(
            pkg in changed_packages for pkg, _name in old_named
        ):
            return True
        return bool(
            (handed_defined or old_named)
            and changed_aliases
            and (changed_aliases & function.callee_aliases)
        )
    return bool(handed_defined) and (
        len(handed_defined) > 1 or any(pair not in handed_defined for pair in old_named)
    )


def rebound(
    edit: GoFileEdit,
    before: Iterable[GoFunctionBefore],
    defined: Collection[tuple[str, str]],
    before_imports: Collection[tuple[str | None, str]] | None = None,
) -> GoFileEdit:
    """`edit` with each function whose code held counted as changed when its
    calls may hand on another function of the project (`defined`, as
    (package, name)) than before: it now hands on one it never named, or an
    import binding of a package it touches or calls through changed (so
    swapping aliases or retargeting a receiver import re-walks receivers even
    when the callback stays the same, CodeRabbit & Greptile on PR #3986). When
    `before_imports` is absent, falls back conservatively if stored references
    cannot distinguish a handoff from an assignment. The others keep their
    fast path."""
    named: dict[str, set[tuple[str, str]]] = {}
    for function in before:
        named.setdefault(function.anchor_hash, set()).update(
            (package_dir(path), name) for path, name in function.values
        )
    import_diff = (
        None if before_imports is None else edit.imports ^ frozenset(before_imports)
    )
    changed_packages = (
        None if import_diff is None else frozenset(pkg for _alias, pkg in import_diff)
    )
    changed_aliases = (
        None if import_diff is None else frozenset(alias for alias, _pkg in import_diff)
    )
    moved = {
        digest
        for digest, function in edit.held
        if _function_rebound(
            function, named.get(digest, ()), defined, changed_packages, changed_aliases
        )
    }
    if not moved:
        return edit
    return GoFileEdit(
        edit.hashes - moved,
        (
            *edit.changed,
            *(function for digest, function in edit.held if digest in moved),
        ),
        tuple(held for held in edit.held if held[0] not in moved),
        edit.imports,
    )


def dropped_values(
    key: str, edit: GoFileEdit, before: Iterable[GoFunctionBefore]
) -> set[tuple[str, str]]:
    """The functions of other files, as (path, name), that a function of the
    file at `key` named as a value before its edit and no longer hands on:
    its code moved, and no call of the function by its name, if any is
    left, hands the function on (CodeRabbit on PR #3986). A receiver's edge
    to such a callback may be gone. A name the function writes but hands on
    to nothing counts too: the graph cannot tell it from a callback, and a
    receiver walked again loses no edge. A function of the file's own needs
    no rule: an edge into it is an edge into the re-parsed file, and the
    rules for those bring its receiver in."""
    dropped: set[tuple[str, str]] = set()
    for function in before:
        if function.anchor_hash in edit.hashes:
            continue
        now = [later for later in edit.changed if later.name == function.name]
        dropped.update(
            (path, name)
            for path, name in function.values
            if path != key
            and not any(later.hands_on(package_dir(path), name) for later in now)
        )
    return dropped


def changed_callbacks(
    key: str, edit: GoFileEdit, before: Iterable[GoFunctionBefore]
) -> set[tuple[str, str]]:
    """The functions of other files, as (path, name), named as values by a
    changed or rebound function of `key`."""
    return {
        (path, name)
        for function in before
        if function.anchor_hash not in edit.hashes
        for path, name in function.values
        if path != key
    }


def _stale_for_function(
    key: str,
    values: Collection[tuple[str, str]],
    now: Collection[ChangedFunction],
    receivers_by_callback: Mapping[tuple[str, str], Collection[tuple[str, str]]],
) -> Iterator[str]:
    for path, name in values:
        if path == key:
            continue
        cb_pkg = package_dir(path)
        for recv_path, recv_name in receivers_by_callback.get((path, name), ()):
            if not any(
                later.hands_to(package_dir(recv_path), recv_name, cb_pkg, name)
                for later in now
            ):
                yield recv_path


def dropped_receivers(
    key: str,
    edit: GoFileEdit,
    before: Iterable[GoFunctionBefore],
    receivers_by_callback: Mapping[tuple[str, str], Collection[tuple[str, str]]],
) -> set[str]:
    """Receiver files holding a flow edge into a callback named by a changed
    or rebound function of `key` that no longer hands that callback to that
    receiver (Greptile P1 on PR #3986)."""
    stale: set[str] = set()
    for function in before:
        if function.anchor_hash in edit.hashes:
            continue
        now = [later for later in edit.changed if later.name == function.name]
        stale.update(
            _stale_for_function(key, function.values, now, receivers_by_callback)
        )
    return stale
