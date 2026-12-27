"""Possible targets of indirect C and C++ calls (#3113).

Remember declarations and stores by translation unit, without retaining trees.
Join them after discovery so a caller can precede the file storing its target.
"""

import hashlib
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

from loguru import logger
from tree_sitter import Node

from ... import constants as cs
from ... import logs as ls
from ...types_defs import PropertyDict
from ...utils import qn_markers
from ..utils import node_site_properties, safe_decode_text
from .function_values import c_function_value_identifiers, designated_identifiers
from .included_tables import (
    MacroSlots,
    TableReader,
    define_macro,
    dropped_parameters,
    include_literal,
    initializer_declaration,
)
from .type_inference import pointer_declaration
from .utils import extract_function_name

_FUNCTION = cs.TS_CPP_FUNCTION_DECLARATOR
_FUNCTION_WRAPPER = "function<"
_DESIGNATOR = "designator"
_IDENTIFIERS = frozenset(
    {
        cs.TS_CPP_IDENTIFIER,
        cs.CppNodeType.FIELD_IDENTIFIER,
        cs.CppNodeType.TYPE_IDENTIFIER,
    }
)
# Kinds without a named child, that say nothing on their own.
_LEAVES = _IDENTIFIERS | {
    cs.TS_COMMENT,
    cs.TS_CPP_NUMBER_LITERAL,
    cs.CppNodeType.PRIMITIVE_TYPE,
    cs.TS_CPP_STORAGE_CLASS_SPECIFIER,
}
# The kinds `_Unit._read` takes something from.
_READ = cs.CPP_PREPROC_DEFINE_TYPES | {
    cs.CppNodeType.TYPE_DEFINITION,
    cs.CppNodeType.ALIAS_DECLARATION,
    cs.TS_CPP_DECLARATION,
    cs.TS_EXPRESSION_STATEMENT,
    cs.TS_CPP_CONDITION_CLAUSE,
    cs.TS_CPP_ASSIGNMENT_EXPRESSION,
    cs.TS_CPP_CALL_EXPRESSION,
    cs.TS_PREPROC_CALL,
    cs.TS_PREPROC_INCLUDE,
    cs.TS_ERROR,
}
# The kinds `_Unit._entered` opens a scope for.
_ENTERED = cs.CPP_HEADER_SCOPED_STATEMENTS | {
    cs.CppNodeType.NAMESPACE_DEFINITION,
    cs.TS_CPP_FUNCTION_DEFINITION,
    cs.TS_STRUCT_SPECIFIER,
    cs.CppNodeType.CLASS_SPECIFIER,
    cs.TS_CPP_COMPOUND_STATEMENT,
}


class PointerFile(NamedTuple):
    """What the next sync needs to know of a C or C++ file. An empty `code`
    never matches, so the file counts as changed."""

    module: str
    code: str = ""
    participates: bool = True
    dispatches: bool = True


def code_digest(source: bytes) -> str:
    """Equal for two versions whose blank and whole-line `//` comment lines
    alone differ. A `//` line that can end or continue past itself is kept."""
    lines = (line.strip() for line in source.splitlines())
    return hashlib.md5(
        b"\n".join(
            line
            for line in lines
            if line
            and not (
                line.startswith(b"//") and b"*/" not in line and line[-1:] != b"\\"
            )
        ),
        usedforsecurity=False,
    ).hexdigest()


# A crafted file can store thousands of functions in one pointer and call it as
# often. Past this many edges a pointer names no target at all, and past this
# many copies of one another no further pointer is read.
_MAX_POINTER_EDGES = 50_000
_MAX_POINTER_COPIES = 256


class _Type(NamedTuple):
    """A type name and the namespaces and classes it is written in."""

    path: str
    name: str


class _Member(NamedTuple):
    owner: _Type | None
    path: tuple[str, ...]
    field: str | int
    offset: int = 0


# An integer identifies a variable by declaration offset. A string value
# names a function in the storing unit, even for a call from another unit.
type _Place = int | _Member
type _Value = int | str
type _Slot = tuple[str, int | tuple[str, str]]
# A call through a pointer: its module, start and end byte.
type _Site = tuple[str, int, int]
# Where a function starts: a recorded line and a column.
type _Start = tuple[int, int]


@dataclass(slots=True)
class _Scope:
    """The variables a block declares, and where the block stands."""

    outer: "_Scope | None" = None
    # The namespaces, classes and functions around it, each ending in `::`.
    path: str = ""
    function: _Start | None = None
    # Inside a function or a lambda, whose variables start anew at each call.
    local: bool = False
    names: dict[str, int] = field(default_factory=dict)

    def inner(self, step: str = "") -> "_Scope":
        return _Scope(self, self.path + step, self.function, self.local)

    def get(self, name: str | None) -> int | None:
        scope: _Scope | None = self
        while scope is not None:
            if name in scope.names:
                return scope.names[name]
            scope = scope.outer
        return None


class _Function(NamedTuple):
    """The pointers a function takes, by position."""

    starts: tuple[_Start, ...]
    params: dict[int, int]
    fits: Callable[[int], bool]


def _field(node: Node, name: str) -> str | None:
    return safe_decode_text(node.child_by_field_name(name))


def _declared_type(node: Node) -> str:
    spec = node.child_by_field_name(cs.FIELD_TYPE)
    if spec is None:
        return ""
    if spec.type in cs.CPP_CLASS_TYPES:
        return _field(spec, cs.FIELD_NAME) or ""
    name = safe_decode_text(spec) or ""
    return _FUNCTION if _FUNCTION_WRAPPER in name else name


def _declarator(decl: Node, declared: str) -> tuple[str, str] | None:
    current: Node | None = decl
    while current is not None:
        if current.type in _IDENTIFIERS:
            name = safe_decode_text(current)
            return (name, declared) if name else None
        inner = current.child_by_field_name(cs.FIELD_DECLARATOR)
        if current.type == cs.TS_CPP_FUNCTION_DECLARATOR:
            # A method has a bare name here, a pointer has (*name).
            if inner is None or inner.type != cs.CppNodeType.PARENTHESIZED_DECLARATOR:
                return None
            declared = _FUNCTION
        current = inner or next(iter(current.named_children), None)
    return None


def _strip(node: Node | None) -> Node | None:
    while node is not None:
        if node.type == cs.TS_PARENTHESIZED_EXPRESSION:
            node = next(iter(node.named_children), None)
        elif node.type in (
            cs.TS_CPP_POINTER_EXPRESSION,
            cs.TS_CPP_SUBSCRIPT_EXPRESSION,
        ):
            node = node.child_by_field_name(cs.CPP_FIELD_ARGUMENT)
        else:
            break
    return node


def _values(value: Node, scope: _Scope) -> Iterator[_Value]:
    for ident in designated_identifiers(value):
        if name := safe_decode_text(ident):
            place = scope.get(name)
            yield name if place is None else place


def _initial_values(part: Node) -> Iterator[Node]:
    """What a declarator starts with: its value, or an array's elements."""
    value = part.child_by_field_name(cs.FIELD_VALUE)
    if value is None:
        return
    if value.type == cs.TS_CPP_INITIALIZER_LIST and any(
        n.type == cs.CppNodeType.ARRAY_DECLARATOR for n in _declarator_chain(part)
    ):
        yield from _elements(value)
    else:
        yield value


def _field_name(place: _Member, fields: tuple[str, ...]) -> str | None:
    """The field a place names, by name or by its position in the record."""
    key = place.field
    if isinstance(key, str):
        if not place.offset:
            return key
        if key not in fields:
            return None
        key = fields.index(key)
    key += place.offset
    return fields[key] if key < len(fields) else None


@dataclass(slots=True)
class _Unit:
    # Records and aliases by name, the namespaces and classes around included.
    records: dict[str, dict[str, _Type]] = field(default_factory=dict)
    aliases: dict[str, _Type] = field(default_factory=dict)
    types: dict[int, _Type] = field(default_factory=dict)
    # Variables that start anew at each call of their function.
    locals: set[int] = field(default_factory=set)
    functions: list[_Function] = field(default_factory=list)
    stores: list[tuple[_Place, _Value, int]] = field(default_factory=list)
    # Calls by name, and calls through a pointer, with what each passes on.
    arguments: list[tuple[str, int, dict[int, list[_Value]]]] = field(
        default_factory=list
    )
    passed: dict[tuple[int, int], tuple[int, dict[int, list[_Value]]]] = field(
        default_factory=dict
    )
    calls: dict[tuple[int, int], _Place] = field(default_factory=dict)

    spellings: dict[str, str] = field(default_factory=dict)
    macros: MacroSlots = field(default_factory=dict)
    # The arguments each function-like macro leaves out, by position.
    dropped: dict[str, frozenset[int]] = field(default_factory=dict)
    fragments: set[str] = field(default_factory=set)
    # Per included table: its site, the function holding it, what it names.
    references: list[tuple[PropertyDict, _Start | None, list[str]]] = field(
        default_factory=list
    )
    namespaces: dict[str, _Scope] = field(default_factory=dict)

    def scan(
        self, root: Node, reader: TableReader | None = None, path: str = ""
    ) -> None:
        stack: list[tuple[Node, _Scope]] = [(root, _Scope(path=path))]
        range_bodies: dict[Node, Node] = {}
        while stack:
            node, scope = stack.pop()
            # In `for (auto cb : cb())` the range still calls the outer
            # pointer. Only the body sees the item, even without braces.
            if range_bodies and (loop := range_bodies.pop(node, None)) is not None:
                self._declaration(loop, scope)
            kind = node.type
            # Nearly half of a file's nodes are these.
            if kind in _LEAVES:
                continue
            if kind == cs.TS_CPP_LAMBDA_EXPRESSION:
                stack.extend(self._lambda_parts(node, scope))
                continue
            if kind in _READ:
                self._read(node, scope, reader)
            elif kind == cs.TS_CPP_FOR_RANGE_LOOP and (
                body := node.child_by_field_name(cs.FIELD_BODY)
            ):
                range_bodies[body] = node
            if kind in _ENTERED:
                scope = self._entered(node, scope)
            stack.extend([(child, scope) for child in reversed(node.named_children)])

    def _lambda_parts(self, node: Node, scope: _Scope) -> Iterator[tuple[Node, _Scope]]:
        # Initializers see the enclosing scope, while the body sees the newly
        # captured values and lambda parameters.
        body = node.child_by_field_name(cs.KEY_BODY)
        inner = self._lambda_scope(node, scope)
        for child in reversed(node.named_children):
            yield child, inner if child == body else scope

    def _entered(self, node: Node, scope: _Scope) -> _Scope:
        """The scope the children of `node` stand in."""
        match node.type:
            case cs.CppNodeType.NAMESPACE_DEFINITION:
                # Reopening a namespace brings back what it declared.
                opened = scope.inner(_step(_field(node, cs.FIELD_NAME)))
                return self.namespaces.setdefault(opened.path, opened)
            case cs.TS_CPP_FUNCTION_DEFINITION:
                start = node.start_point
                # A local type is another function's in the next one.
                scope = scope.inner(
                    f"{_member_scope(node)}{_step(f'{start.row}:{start.column}')}"
                )
                scope.function = scope.function or (start.row + 1, start.column)
                scope.local = True
                self._parameters(node, scope)
            case cs.TS_STRUCT_SPECIFIER | cs.CppNodeType.CLASS_SPECIFIER:
                if name := _field(node, cs.FIELD_NAME):
                    self._record(name, node, scope)
                    return scope.inner(_step(name))
            case kind if (
                kind == cs.TS_CPP_COMPOUND_STATEMENT
                or kind in cs.CPP_HEADER_SCOPED_STATEMENTS
            ):
                # `if (auto fp = pick(); fp)` hides an outer `fp` until its
                # last branch ends. A C++20 `for` init-statement binds names
                # in the range and body, but leaves the enclosing scope be.
                return scope.inner()
        return scope

    def _read(self, node: Node, scope: _Scope, reader: TableReader | None) -> None:
        """Take in what a declaration, store, call, macro or include says."""
        match node.type:
            case cs.TS_PREPROC_INCLUDE | cs.TS_ERROR:
                if reader and (literal := include_literal(node)):
                    self._include(literal, reader, scope)
            case cs.CppNodeType.TYPE_DEFINITION | cs.CppNodeType.ALIAS_DECLARATION:
                self._alias(node, scope)
            case cs.TS_CPP_DECLARATION:
                self._declaration(node, scope)
            case cs.TS_EXPRESSION_STATEMENT | cs.TS_CPP_CONDITION_CLAUSE:
                self._misread_declaration(node, scope)
            case cs.TS_CPP_ASSIGNMENT_EXPRESSION:
                left = self._place(node.child_by_field_name(cs.FIELD_LEFT), scope)
                right = node.child_by_field_name(cs.FIELD_RIGHT)
                if left is not None and right is not None:
                    self._store(left, right, scope)
            case cs.TS_CPP_CALL_EXPRESSION:
                self._call(node, scope)
            case kind if kind in cs.CPP_PREPROC_DEFINE_TYPES:
                define_macro(node, self.macros, self.spellings)
                self._drop_arguments(node)
            case cs.TS_PREPROC_CALL if _field(node, "directive") == "#undef":
                self.dropped.pop((_field(node, "argument") or "").strip(), None)

    def _include(self, literal: Node, reader: TableReader, scope: _Scope) -> None:
        key = reader.key(literal)
        if not key:
            return
        # Remember missing tables too, so creation and restoration count.
        self.fragments.add(key)
        decl = initializer_declaration(literal)
        owner = self.types.get(decl.start_byte) if decl else None
        fragment = reader.parse(key, owner.name if owner else None)
        if fragment is None:
            return
        names = {
            name
            for ident in c_function_value_identifiers(
                fragment, frozenset({cs.TS_CPP_FUNCTION_DEFINITION})
            )
            if (name := safe_decode_text(ident)) and self._row_keeps(ident)
        }
        self.references.append(
            (node_site_properties(literal), scope.function, sorted(names))
        )
        # The fragment's offsets and locals are private to this parse.
        # Carry only file-scope stores back into the including unit.
        table = _Unit(macros=self.macros.copy(), spellings=self.spellings.copy())
        table.scan(fragment, path=scope.path)
        for dest, source, _ in table.stores:
            if not isinstance(source, str):
                continue
            if isinstance(dest, _Member):
                self.stores.append((dest, source, 0))
            elif decl and owner:
                self.stores.append((decl.start_byte, source, 0))

    def _drop_arguments(self, define: Node) -> None:
        if name := _field(define, cs.FIELD_NAME):
            # Each branch of an `#ifdef` may leave out others.
            dropped = dropped_parameters(define)
            self.dropped[name] = self.dropped.get(name, dropped) & dropped

    def _row_keeps(self, ident: Node) -> bool:
        # `#define ROW(id, fn) {fn},` drops the first argument of each row.
        arg, args = ident, ident.parent
        while args is not None:
            row = args.parent
            if (
                args.type == cs.TS_ARGUMENT_LIST
                and row is not None
                and row.type == cs.TS_CPP_CALL_EXPRESSION
            ):
                dropped = self.dropped.get(_field(row, cs.TS_FIELD_FUNCTION) or "", ())
                if dropped and any(
                    element == arg and index in dropped
                    for index, element in enumerate(_elements(args))
                ):
                    return False
            arg, args = args, row
        return True

    def _record(self, name: str, spec: Node, scope: _Scope) -> None:
        body = spec.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return
        inside = f"{scope.path}{_step(name)}"
        fields = self.records[f"{scope.path}{name}"] = {}
        for member in body.named_children:
            if member.type != cs.TS_CPP_FIELD_DECLARATION:
                continue
            declared = _declared_type(member)
            defaults = member.children_by_field_name("default_value")
            for decl in member.children_by_field_name(cs.FIELD_DECLARATOR):
                if entry := _declarator(decl, declared):
                    fields[entry[0]] = _Type(inside, entry[1])
                    if (value := decl.next_named_sibling) and value in defaults:
                        owner = _Type(scope.path, name)
                        self._store(_Member(owner, (), entry[0]), value, scope)

    def _alias(self, node: Node, scope: _Scope) -> None:
        decl = node.child_by_field_name(cs.FIELD_DECLARATOR)
        spec = node.child_by_field_name(cs.FIELD_TYPE)
        if spec is None:
            return
        if decl is None:
            name = _field(node, cs.FIELD_NAME)
            inner = spec.child_by_field_name(cs.FIELD_DECLARATOR)
            target = (
                _FUNCTION
                if inner and inner.type == cs.TS_CPP_ABSTRACT_FUNCTION_DECLARATOR
                else _declared_type(spec)
            )
        elif decl.type == _FUNCTION:
            # Both typedef R (*fn)(T) and typedef R fn(T) with fn *p.
            name = next(
                (
                    safe_decode_text(part)
                    for part in _declarator_chain(decl)
                    if part.type == cs.CppNodeType.TYPE_IDENTIFIER
                ),
                None,
            )
            target = _FUNCTION
        else:
            entry = _declarator(decl, _declared_type(node))
            if not entry:
                return
            name, target = entry
        if name and target and name != target:
            self.aliases[f"{scope.path}{name}"] = _Type(scope.path, target)
        elif name and spec.type in cs.CPP_CLASS_TYPES:
            self._record(name, spec, scope)

    def _lambda_scope(self, node: Node, scope: _Scope) -> _Scope:
        inner = scope.inner()
        inner.local = True
        captures = node.child_by_field_name("captures")
        if captures is not None:
            for capture in _elements(captures):
                if capture.type != "lambda_capture_initializer":
                    continue
                name = _field(capture, cs.FIELD_LEFT)
                value = capture.child_by_field_name(cs.FIELD_RIGHT)
                if name and value is not None:
                    inner.names[name] = capture.start_byte
                    self.types[capture.start_byte] = _Type("", _FUNCTION)
                    self._store(capture.start_byte, value, scope)
        self._parameters(node, inner)
        return inner

    def _parameters(self, function: Node, scope: _Scope) -> None:
        is_lambda = function.type == cs.TS_CPP_LAMBDA_EXPRESSION
        decl = function.child_by_field_name(cs.FIELD_DECLARATOR)
        if decl is None or not (is_lambda or extract_function_name(function)):
            return
        args = next(
            (
                n.child_by_field_name(cs.FIELD_PARAMETERS)
                for n in _declarator_chain(decl)
                if n.type in (_FUNCTION, cs.TS_CPP_ABSTRACT_FUNCTION_DECLARATOR)
            ),
            None,
        )
        if args is None:
            return
        params: dict[int, int] = {}
        for index, param in enumerate(_elements(args)):
            if (part := param.child_by_field_name(cs.FIELD_DECLARATOR)) and (
                entry := _declarator(part, _declared_type(param))
            ):
                self._declare(entry, part, scope)
                params[index] = part.start_byte
        if params and not is_lambda:
            starts = [function]
            if (
                wrapper := function.parent
            ) and wrapper.type == cs.CppNodeType.TEMPLATE_DECLARATION:
                starts.append(wrapper)
            self.functions.append(
                _Function(
                    tuple(
                        (n.start_point.row + 1, n.start_point.column) for n in starts
                    ),
                    params,
                    _argument_check(args),
                )
            )

    def _misread_declaration(self, statement: Node, scope: _Scope) -> None:
        # A local `int (*fp)() = f;` parses as an assignment to a call.
        if (found := pointer_declaration(statement)) is None:
            return
        node = next(child for child in statement.named_children if not child.is_extra)
        self._declare((found[1], _FUNCTION), node, scope)
        if value := node.child_by_field_name(cs.FIELD_RIGHT):
            self._store(node.start_byte, value, scope)

    def _declare(self, entry: tuple[str, str], part: Node, scope: _Scope) -> None:
        name, declared = entry
        scope.names[name] = part.start_byte
        self.types[part.start_byte] = _Type(scope.path, declared)
        if scope.local:
            self.locals.add(part.start_byte)

    def _declaration(self, node: Node, scope: _Scope) -> None:
        declared = _declared_type(node)
        declared = self.spellings.get(declared, declared)
        static = any(
            child.type == cs.TS_CPP_STORAGE_CLASS_SPECIFIER
            and safe_decode_text(child) == cs.CPP_KEYWORD_STATIC
            for child in node.children
        )
        for part in node.children_by_field_name(cs.FIELD_DECLARATOR):
            if entry := _declarator(part, declared):
                self._declare(entry, part, scope)
                if static:
                    # It keeps its value from one call to the next.
                    self.locals.discard(part.start_byte)
                for value in _initial_values(part):
                    self._store(part.start_byte, value, scope)

    def _place(self, node: Node | None, scope: _Scope) -> _Place | None:
        node = _strip(node)
        fields: list[str] = []
        while node is not None and node.type == cs.TS_CPP_FIELD_EXPRESSION:
            if not (member := _field(node, cs.FIELD_FIELD)):
                return None
            fields.append(member)
            node = _strip(node.child_by_field_name(cs.CPP_FIELD_ARGUMENT))
        var = (
            scope.get(safe_decode_text(node))
            if node and node.type == cs.TS_CPP_IDENTIFIER
            else None
        )
        if not fields:
            return var
        owner = self.types.get(var) if var is not None else None
        return _Member(owner, tuple(reversed(fields[1:])), fields[0])

    def _store(self, dest: _Place, value: Node, scope: _Scope) -> None:
        if isinstance(dest, int) and value.type == cs.TS_CPP_INITIALIZER_LIST:
            self._aggregate(self.types[dest], value, scope)
        for source in _values(value, scope):
            self.stores.append((dest, source, value.end_byte))

    def _aggregate(self, owner: _Type, init: Node, scope: _Scope) -> None:
        # In C a positional entry after .field continues at the next
        # member. Its ordinal may only become known after a header is read.
        key: str | int = 0
        offset = 0
        for item in _elements(init):
            value = item
            if item.type == cs.TS_CPP_INITIALIZER_PAIR:
                designator = item.child_by_field_name(_DESIGNATOR)
                if designator is None or not (
                    name := safe_decode_text(
                        next(iter(designator.named_children), None)
                    )
                ):
                    continue
                key = name
                offset = 0
                value = item.child_by_field_name(cs.FIELD_VALUE) or item
            for source in _values(value, scope):
                self.stores.append((_Member(owner, (), key, offset), source, 0))
            offset += 1

    def _call(self, node: Node, scope: _Scope) -> None:
        callee = _strip(node.child_by_field_name(cs.TS_FIELD_FUNCTION))
        args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
        if callee is None:
            return
        elements = list(_elements(args)) if args is not None else []
        place = self._place(callee, scope)
        name = None
        if place is not None:
            self.calls[node.start_byte, node.end_byte] = place
        elif callee.type != cs.TS_CPP_IDENTIFIER or not (
            name := safe_decode_text(callee)
        ):
            return
        passed = {
            index: values
            for index, arg in enumerate(elements)
            if (values := list(_values(arg, scope)))
        }
        if name:
            self._row(name, node, elements, scope)
            if passed:
                self.arguments.append((name, len(elements), passed))
        elif passed:
            self.passed[node.start_byte, node.end_byte] = len(elements), passed

    def _row(self, name: str, node: Node, args: list[Node], scope: _Scope) -> None:
        # A table row written through a macro stores the arguments it keeps.
        if not (slots := self.macros.get(name)) or not (
            decl := initializer_declaration(node)
        ):
            return
        if not (owner := self.types.get(decl.start_byte)):
            return
        for ordinal, index in slots:
            if index < len(args):
                self._store(_Member(owner, (), ordinal), args[index], scope)
                if len(slots) == 1 and ordinal == 0:
                    self._store(decl.start_byte, args[index], scope)


def _step(name: str | None) -> str:
    return f"{name}{cs.SEPARATOR_DOUBLE_COLON}" if name else ""


def _member_scope(function: Node) -> str:
    # `void Pool::run() {` stands inside `Pool` for the types it names.
    decl = function.child_by_field_name(cs.FIELD_DECLARATOR)
    for part in _declarator_chain(decl) if decl is not None else ():
        if part.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
            written = "".join((safe_decode_text(part) or "").split())
            qualifier = written.rpartition(cs.SEPARATOR_DOUBLE_COLON)[0]
            return _step(qualifier.removeprefix(cs.SEPARATOR_DOUBLE_COLON))
    return ""


def _argument_check(params: Node) -> Callable[[int], bool]:
    """Whether a call with this many arguments fits the parameter list."""
    elements = list(_elements(params))
    optional = sum(
        param.type == cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION
        for param in elements
    )
    variadic = any(child.type == cs.LANG_ELLIPSIS for child in params.children) or any(
        param.type == cs.CppNodeType.VARIADIC_PARAMETER_DECLARATION
        for param in elements
    )
    most = len(elements)
    return lambda count: most - optional <= count and (variadic or count <= most)


def _elements(node: Node) -> Iterator[Node]:
    return (child for child in node.named_children if not child.is_extra)


def _declarator_chain(node: Node) -> Iterator[Node]:
    current: Node | None = node
    while current is not None:
        yield current
        current = current.child_by_field_name(cs.FIELD_DECLARATOR) or next(
            iter(current.named_children), None
        )


type _Lookup = Callable[[str, str], tuple[list[str], str]]
# The registered function starting at a line and column of a module.
type _Located = Callable[[str, int, int], str | None]


class PointerCalls:
    def __init__(self, includes: Callable[[str], frozenset[str]]) -> None:
        self.units: dict[str, _Unit] = {}
        self.participants: set[str] = set()
        self._codes: dict[str, str] = {}
        self._dispatchers: set[str] = set()
        self._includes = includes
        self._types: dict[str, set[str]] = defaultdict(set)
        # The full names a type's bare name may stand for.
        self._leaves: dict[str, set[str]] = defaultdict(set)
        self._owners: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.targets: dict[tuple[str, int, int], list[str]] = {}
        self.dispatched: set[tuple[str, str, int, int]] = set()

    def collect(
        self, module: str, root: Node, reader: TableReader | None = None
    ) -> None:
        unit = _Unit()
        unit.scan(root, reader)
        if unit.fragments:
            self.participants.add(module)
        self.units[module] = unit
        self._codes[module] = code_digest(root.text or b"")

    def files(self) -> dict[str, PointerFile]:
        return {
            module: PointerFile(
                module,
                self._codes[module],
                module in self.participants,
                module in self._dispatchers,
            )
            for module in self.units
        }

    def _definition(self, module: str, written: _Type) -> tuple[str, str]:
        # A record's own name, else what the last alias stands for.
        seen: set[tuple[str, _Type]] = set()
        while (module, written) not in seen and (
            owner := self._declaring(module, written)
        ):
            seen.add((module, written))
            module, name = owner
            target = self.units[module].aliases.get(name)
            if not target:
                return owner
            written = target
        return module, written.name

    def _declaring(self, module: str, written: _Type) -> tuple[str, str] | None:
        """The unit and full name of the type a name stands for."""
        if written.name == _FUNCTION:
            return None
        rooted = written.name.startswith(cs.SEPARATOR_DOUBLE_COLON)
        name = written.name.removeprefix(cs.SEPARATOR_DOUBLE_COLON)
        path = "" if rooted else written.path
        while True:
            if owners := self._types.get(path + name):
                if owner := self._visible(module, owners):
                    return owner, path + name
                if len(owners.intersection(self._includes(module))) > 1:
                    return None
            if not path:
                break
            path = _step(path[:-2].rpartition(cs.SEPARATOR_DOUBLE_COLON)[0])
        # A using-directive can bring in the one type of that name.
        found = {
            (owner, full)
            for full in self._leaves.get(name, ())
            if (owner := self._visible(module, self._types[full]))
        }
        return found.pop() if len(found) == 1 and not rooted else None

    def _visible(self, module: str, owners: set[str]) -> str | None:
        if module in owners:
            return module
        visible = owners.intersection(self._includes(module))
        return next(iter(visible)) if len(visible) == 1 else None

    def _slot(self, module: str, place: _Place) -> _Slot | None:
        if isinstance(place, int):
            typ = self.units[module].types[place]
            named = self._definition(module, typ)[1]
            return (module, place) if named == _FUNCTION else None
        if (record := self._record_of(module, place)) is None:
            return None
        module, owner = record
        fields = self.units[module].records.get(owner)
        key = _field_name(place, tuple(fields or ()))
        if (
            not fields
            or key not in fields
            or self._definition(module, fields[key])[1] != _FUNCTION
        ):
            return None
        return module, (owner, key)

    def _record_of(self, module: str, place: _Member) -> tuple[str, str] | None:
        """The module and name of the record a member place reads."""
        if place.owner:
            module, owner = self._definition(module, place.owner)
        elif (
            isinstance(place.field, str)
            and len(owners := self._owners.get(place.field, ())) == 1
        ):
            module, owner = next(iter(owners))
        else:
            return None
        for member in place.path:
            typ = self.units[module].records.get(owner, {}).get(member)
            if not typ:
                return None
            module, owner = self._definition(module, typ)
        return module, owner

    def bind(self, resolve: _Lookup, located: _Located) -> None:
        for module, unit in self.units.items():
            for name in (*unit.aliases, *unit.records):
                self._types[name].add(module)
                if cs.SEPARATOR_DOUBLE_COLON in name:
                    leaf = name.rpartition(cs.SEPARATOR_DOUBLE_COLON)[2]
                    self._leaves[leaf].add(name)
            for owner, members in unit.records.items():
                for member in members:
                    self._owners[member].add((module, owner))

        # A previously unbound slot also participates. Its first store
        # may appear in a newly added translation unit on the next run.
        for module, unit in self.units.items():
            if any(
                self._definition(module, target)[1] == _FUNCTION
                for target in unit.aliases.values()
            ) or any(
                self._definition(module, typ)[1] == _FUNCTION
                for fields in unit.records.values()
                for typ in fields.values()
            ):
                self.participants.add(module)
        stores = _Stores(self, resolve, located)
        self.targets = stores.targets()


class _Stores:
    """What every pointer of the project may hold, and where it is called."""

    def __init__(
        self, calls: PointerCalls, resolve: _Lookup, located: _Located
    ) -> None:
        self._calls = calls
        self._resolve = resolve
        # A function's pointer parameters, and whether a count of arguments
        # fits it. Overloads are functions of their own.
        self._params: dict[str, dict[int, _Slot]] = {}
        self._fits: dict[str, Callable[[int], bool]] = {}
        self._takers: set[str] = set()
        self._functions: dict[_Slot, dict[tuple[str, str], int]] = defaultdict(dict)
        self._copies: dict[_Slot, dict[_Slot, int]] = defaultdict(dict)
        self._collect_parameters(located)
        self._collect_stores()

    def _collect_parameters(self, located: _Located) -> None:
        for module, unit in self._calls.units.items():
            for function in unit.functions:
                qn = next(
                    (
                        found
                        for line, column in function.starts
                        if (found := located(module, line, column))
                    ),
                    None,
                )
                slots = {
                    index: slot
                    for index, place in function.params.items()
                    if (slot := self._calls._slot(module, place))
                }
                if qn is None or not slots:
                    continue
                self._params[qn] = slots
                self._fits[qn] = function.fits
                natural = qn_markers.natural_qn(qn)
                self._takers.add(natural.rpartition(cs.SEPARATOR_DOT)[2])
                self._calls.participants.add(module)

    def _collect_stores(self) -> None:
        # A store uses the translation unit's own linkage rules. In
        # particular a static function can travel through a shared field.
        for module, unit in self._calls.units.items():
            for dest, value, point in unit.stores:
                if slot := self._calls._slot(module, dest):
                    self._add(slot, module, value, point)
                    if isinstance(dest, _Member):
                        self._calls.participants.add(module)
            for name, count, passed in unit.arguments:
                if name in self._takers:
                    self._pass_on(self._resolve(name, module)[0], module, count, passed)

    def _add(self, slot: _Slot, module: str, value: _Value, point: int) -> bool:
        # A value stored twice counts from its first store on.
        if isinstance(value, int):
            source = module, value
            copies = self._copies[slot]
            if source not in copies and len(copies) >= _MAX_POINTER_COPIES:
                return False
            fresh = source not in copies
            copies[source] = min(point, copies.get(source, point))
            return fresh
        name = module, value
        functions = self._functions[slot]
        fresh = name not in functions
        functions[name] = min(point, functions.get(name, point))
        return fresh

    def _pass_on(
        self,
        callees: Iterable[str],
        module: str,
        count: int,
        passed: dict[int, list[_Value]],
    ) -> bool:
        """Store a call's arguments in its callees' parameters."""
        takers = [qn for qn in callees if qn in self._params]
        changed = False
        for qn in [qn for qn in takers if self._fits[qn](count)] or takers:
            for index, slot in self._params[qn].items():
                for value in passed.get(index, ()):
                    changed |= self._add(slot, module, value, 0)
                    self._calls.participants.add(module)
        return changed

    def targets(self) -> dict[tuple[str, int, int], list[str]]:
        sites = {
            (module, *span): (slot, isinstance(place, _Member))
            for module, unit in self._calls.units.items()
            for span, place in unit.calls.items()
            if (slot := self._calls._slot(module, place))
        }
        for (module, _start, _end), (_slot, member) in sites.items():
            self._calls._dispatchers.add(module)
            if member:
                self._calls.participants.add(module)
        # `p = invoke; p(handler);` hands `handler` to `invoke`, whose own
        # parameter may be called or passed on in turn.
        passing = [
            (site, *self._calls.units[site[0]].passed[site[1:]])
            for site in sites
            if site[1:] in self._calls.units[site[0]].passed
        ]
        found = self._targets(sites)
        for _ in range(cs.CPP_MAX_ALIAS_HOPS):
            if not any(
                [
                    self._pass_on(found.get(site, ()), site[0], count, passed)
                    for site, count, passed in passing
                ]
            ):
                break
            found = self._targets(sites)
        return found

    def _targets(
        self, sites: dict[_Site, tuple[_Slot, bool]]
    ) -> dict[_Site, list[str]]:
        reached = self._reached(sites)
        crowded = self._crowded(sites, reached)
        names: dict[_Slot, set[str]] = {}
        shared: dict[_Slot, list[str]] = {}
        found: dict[_Site, list[str]] = {}
        for site, (point, chain) in reached.items():
            slot = sites[site][0]
            targets = shared.get(slot) if point is None else None
            if targets is None:
                parts = [part for part in chain if part not in crowded]
                held = self._held(parts, names)
                if point is None:
                    targets = shared[slot] = sorted(held)
                else:
                    own = self._named(slot, point) if slot not in crowded else set()
                    targets = sorted(held | own)
            if targets:
                found[site] = targets
        return found

    def _held(self, parts: list[_Slot], names: dict[_Slot, set[str]]) -> set[str]:
        """What the slots hold together; `names` keeps each slot's answer."""
        held: set[str] = set()
        for part in parts:
            if part not in names:
                names[part] = self._named(part, None)
            held |= names[part]
        return held

    def _reached(
        self, sites: dict[_Site, tuple[_Slot, bool]]
    ) -> dict[_Site, tuple[int | None, list[_Slot]]]:
        """Per call, the last store before it and the slots it may read."""
        whole: dict[_Slot, list[_Slot]] = {}
        reached: dict[_Site, tuple[int | None, list[_Slot]]] = {}
        for site, (slot, _member) in sites.items():
            point = self._last_store(slot, site[1])
            if point is not None:
                copies = self._copies.get(slot, {})
                chain = self._chain([s for s, at in copies.items() if at <= point])
            else:
                if slot not in whole:
                    whole[slot] = self._chain([slot])
                chain = whole[slot]
            reached[site] = point, chain
        return reached

    def _crowded(
        self,
        sites: dict[_Site, tuple[_Slot, bool]],
        reached: dict[_Site, tuple[int | None, list[_Slot]]],
    ) -> set[_Slot]:
        uses: dict[_Slot, int] = defaultdict(int)
        for site, (point, chain) in reached.items():
            if point is not None:
                uses[sites[site][0]] += 1
            for part in chain:
                uses[part] += 1
        crowded = {
            slot
            for slot, count in uses.items()
            if count * len(self._functions.get(slot, ())) > _MAX_POINTER_EDGES
        }
        if crowded:
            logger.warning(ls.POINTER_TARGETS_SKIPPED, count=len(crowded))
        return crowded

    def _last_store(self, slot: _Slot, point: int) -> int | None:
        # Only a function's own variable is stored in source order: any other
        # pointer may be set by a function further down, run earlier.
        module, place = slot
        if isinstance(place, int) and place in self._calls.units[module].locals:
            return point
        return None

    def _chain(self, pending: Collection[_Slot]) -> list[_Slot]:
        # The pointers copied from, terminating on cycles.
        order = list(dict.fromkeys(pending))
        seen = set(order)
        for slot in order:
            for source in self._copies.get(slot, ()):
                if source not in seen and len(order) < _MAX_POINTER_COPIES:
                    seen.add(source)
                    order.append(source)
        return order

    def _named(self, slot: _Slot, point: int | None) -> set[str]:
        return {
            target
            for (module, name), start in self._functions.get(slot, {}).items()
            if point is None or start <= point
            for target in self._resolve(name, module)[0]
        }
