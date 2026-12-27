"""Possible targets of indirect C and C++ calls (#3113).

Remember declarations and stores by translation unit, without retaining trees.
Join them after discovery so a caller can precede the file storing its target.
"""

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import PropertyDict
from ..utils import node_site_properties, safe_decode_text
from .function_values import c_function_value_identifiers, designated_identifiers
from .included_tables import (
    MacroSlots,
    TableReader,
    define_macro,
    include_literal,
    initializer_declaration,
)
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


class _Member(NamedTuple):
    owner: str | None
    path: tuple[str, ...]
    field: str | int
    offset: int = 0


# An integer identifies a variable by declaration offset. A string value
# names a function in the storing unit, even for a call from another unit.
type _Place = int | _Member
type _Value = int | str
type _Scope = dict[str, int]
type _Slot = tuple[str, int | tuple[str, str]]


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
            yield scope.get(name, name)


@dataclass(slots=True)
class _Unit:
    records: dict[str, dict[str, str]] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    types: dict[int, str] = field(default_factory=dict)
    params: dict[tuple[str, int], int] = field(default_factory=dict)
    stores: list[tuple[_Place, _Value, int]] = field(default_factory=list)
    arguments: list[tuple[str, int, _Value]] = field(default_factory=list)
    calls: dict[tuple[int, int], _Place] = field(default_factory=dict)

    spellings: dict[str, str] = field(default_factory=dict)
    macros: MacroSlots = field(default_factory=dict)
    fragments: set[str] = field(default_factory=set)
    references: list[tuple[PropertyDict, list[str]]] = field(default_factory=list)

    def scan(self, root: Node, reader: TableReader | None = None) -> None:
        stack: list[tuple[Node, _Scope]] = [(root, {})]
        range_bodies: dict[Node, Node] = {}
        while stack:
            node, scope = stack.pop()
            # In `for (auto cb : cb())` the range still calls the outer
            # pointer. Only the body sees the item, even without braces.
            if range_bodies and (loop := range_bodies.pop(node, None)) is not None:
                self._declaration(loop, scope)
            match node.type:
                case cs.TS_PREPROC_INCLUDE | cs.TS_ERROR:
                    if reader and (literal := include_literal(node)):
                        self._include(literal, reader)
                case cs.TS_CPP_FUNCTION_DEFINITION:
                    scope = scope.copy()
                    self._parameters(node, scope)
                case cs.TS_CPP_LAMBDA_EXPRESSION:
                    # Initializers see the enclosing scope, while the body
                    # sees the newly captured values and lambda parameters.
                    body = node.child_by_field_name(cs.KEY_BODY)
                    inner = self._lambda_scope(node, scope)
                    stack.extend(
                        (child, inner if child == body else scope)
                        for child in reversed(node.named_children)
                    )
                    continue
                case cs.TS_CPP_FOR_RANGE_LOOP:
                    # A C++20 init-statement binds names in the range and
                    # body, but must leave the enclosing scope untouched.
                    scope = scope.copy()
                    if body := node.child_by_field_name(cs.FIELD_BODY):
                        range_bodies[body] = node
                case cs.TS_CPP_COMPOUND_STATEMENT | cs.TS_CPP_FOR_STATEMENT:
                    scope = scope.copy()
                case cs.CppNodeType.TYPE_DEFINITION | cs.CppNodeType.ALIAS_DECLARATION:
                    self._alias(node, scope)
                case cs.TS_STRUCT_SPECIFIER | cs.CppNodeType.CLASS_SPECIFIER:
                    if name := _field(node, cs.FIELD_NAME):
                        self._record(name, node, scope)
                case cs.TS_CPP_DECLARATION:
                    self._declaration(node, scope)
                case cs.TS_CPP_ASSIGNMENT_EXPRESSION:
                    left = self._place(node.child_by_field_name(cs.FIELD_LEFT), scope)
                    right = node.child_by_field_name(cs.FIELD_RIGHT)
                    if left is not None and right is not None:
                        self._store(left, right, scope)
                case cs.TS_CPP_CALL_EXPRESSION:
                    self._call(node, scope)
                case kind if kind in cs.CPP_PREPROC_DEFINE_TYPES:
                    define_macro(node, self.macros, self.spellings)
            stack.extend((child, scope) for child in reversed(node.named_children))

    def _include(self, literal: Node, reader: TableReader) -> None:
        key = reader.key(literal)
        if not key:
            return
        # Remember missing tables too, so creation and restoration count.
        self.fragments.add(key)
        decl = initializer_declaration(literal)
        owner = self.types.get(decl.start_byte) if decl else None
        fragment = reader.parse(key, owner)
        if fragment is None:
            return
        names = {
            name
            for ident in c_function_value_identifiers(
                fragment, frozenset({cs.TS_CPP_FUNCTION_DEFINITION})
            )
            if (name := safe_decode_text(ident))
        }
        self.references.append((node_site_properties(literal), sorted(names)))
        # The fragment's offsets and locals are private to this parse.
        # Carry only file-scope stores back into the including unit.
        table = _Unit(macros=self.macros.copy(), spellings=self.spellings.copy())
        table.scan(fragment)
        for dest, source, _ in table.stores:
            if not isinstance(source, str):
                continue
            if isinstance(dest, _Member):
                self.stores.append((dest, source, 0))
            elif decl and owner:
                self.stores.append((decl.start_byte, source, 0))

    def _record(self, name: str, spec: Node, scope: _Scope) -> None:
        body = spec.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return
        fields = self.records[name] = {}
        for member in body.named_children:
            if member.type != cs.TS_CPP_FIELD_DECLARATION:
                continue
            declared = _declared_type(member)
            defaults = member.children_by_field_name("default_value")
            for decl in member.children_by_field_name(cs.FIELD_DECLARATOR):
                if entry := _declarator(decl, declared):
                    fields[entry[0]] = entry[1]
                    if (value := decl.next_named_sibling) and value in defaults:
                        self._store(_Member(name, (), entry[0]), value, scope)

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
            self.aliases[name] = target
        elif name and spec.type in cs.CPP_CLASS_TYPES:
            self._record(name, spec, scope)

    def _lambda_scope(self, node: Node, scope: _Scope) -> _Scope:
        inner = scope.copy()
        captures = node.child_by_field_name("captures")
        if captures is not None:
            for capture in _elements(captures):
                if capture.type != "lambda_capture_initializer":
                    continue
                name = _field(capture, cs.FIELD_LEFT)
                value = capture.child_by_field_name(cs.FIELD_RIGHT)
                if name and value is not None:
                    inner[name] = capture.start_byte
                    self.types[capture.start_byte] = _FUNCTION
                    self._store(capture.start_byte, value, scope)
        self._parameters(node, inner)
        return inner

    def _parameters(self, function: Node, scope: _Scope) -> None:
        is_lambda = function.type == cs.TS_CPP_LAMBDA_EXPRESSION
        name = None if is_lambda else extract_function_name(function)
        decl = function.child_by_field_name(cs.FIELD_DECLARATOR)
        if decl is None or (not name and not is_lambda):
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
        for index, param in enumerate(_elements(args)):
            if (part := param.child_by_field_name(cs.FIELD_DECLARATOR)) and (
                entry := _declarator(part, _declared_type(param))
            ):
                scope[entry[0]] = part.start_byte
                self.types[part.start_byte] = entry[1]
                if name:
                    self.params[name, index] = part.start_byte

    def _declaration(self, node: Node, scope: _Scope) -> None:
        declared = _declared_type(node)
        declared = self.spellings.get(declared, declared)
        for part in node.children_by_field_name(cs.FIELD_DECLARATOR):
            if entry := _declarator(part, declared):
                scope[entry[0]] = part.start_byte
                self.types[part.start_byte] = entry[1]
                if value := part.child_by_field_name(cs.FIELD_VALUE):
                    if value.type == cs.TS_CPP_INITIALIZER_LIST and any(
                        n.type == cs.CppNodeType.ARRAY_DECLARATOR
                        for n in _declarator_chain(part)
                    ):
                        for element in _elements(value):
                            self._store(part.start_byte, element, scope)
                    else:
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
            scope.get(safe_decode_text(node) or "")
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

    def _aggregate(self, owner: str, init: Node, scope: _Scope) -> None:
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
        if callee is None:
            return
        place = self._place(callee, scope)
        if place is not None:
            self.calls[node.start_byte, node.end_byte] = place
        elif callee.type == cs.TS_CPP_IDENTIFIER and (name := safe_decode_text(callee)):
            args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
            if args:
                if (slots := self.macros.get(name)) and (
                    decl := initializer_declaration(node)
                ):
                    values = list(_elements(args))
                    if owner := self.types.get(decl.start_byte):
                        for ordinal, index in slots:
                            if index < len(values):
                                self._store(
                                    _Member(owner, (), ordinal), values[index], scope
                                )
                                if len(slots) == 1 and ordinal == 0:
                                    self._store(decl.start_byte, values[index], scope)
                for index, arg in enumerate(_elements(args)):
                    for source in _values(arg, scope):
                        self.arguments.append((name, index, source))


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


class PointerCalls:
    def __init__(self, includes: Callable[[str], frozenset[str]]) -> None:
        self.units: dict[str, _Unit] = {}
        self.participants: set[str] = set()
        self._codes: dict[str, str] = {}
        self._dispatchers: set[str] = set()
        self._includes = includes
        self._types: dict[str, set[str]] = defaultdict(set)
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

    def _definition(self, module: str, name: str) -> tuple[str, str]:
        seen: set[tuple[str, str]] = set()
        while (module, name) not in seen and (owners := self._types.get(name)):
            seen.add((module, name))
            if module not in owners:
                visible = owners.intersection(self._includes(module))
                if len(visible) != 1:
                    break
                module = next(iter(visible))
            target = self.units[module].aliases.get(name)
            if not target:
                break
            name = target
        return module, name

    def _slot(self, module: str, place: _Place) -> _Slot | None:
        if isinstance(place, int):
            typ = self.units[module].types[place]
            return (
                (module, place)
                if self._definition(module, typ)[1] == _FUNCTION
                else None
            )
        owner = place.owner
        key = place.field
        if not owner:
            if (
                not isinstance(key, str)
                or len(owners := self._owners.get(key, ())) != 1
            ):
                return None
            module, owner = next(iter(owners))
        for member in place.path:
            module, owner = self._definition(module, owner)
            if not (owner := self.units[module].records.get(owner, {}).get(member)):
                return None
        module, owner = self._definition(module, owner)
        fields = self.units[module].records.get(owner)
        if not fields:
            return None
        if place.offset and isinstance(key, str):
            if key not in fields:
                return None
            key = tuple(fields).index(key)
        if isinstance(key, int):
            key += place.offset
            if key >= len(fields):
                return None
            key = tuple(fields)[key]
        if self._definition(module, fields.get(key, ""))[1] != _FUNCTION:
            return None
        return module, (owner, key)

    def bind(self, resolve: _Lookup) -> None:
        for module, unit in self.units.items():
            for name in (*unit.aliases, *unit.records):
                self._types[name].add(module)
            for owner, members in unit.records.items():
                for member in members:
                    self._owners[member].add((module, owner))

        # A previously unbound slot also participates. Its first store
        # may appear in a newly added translation unit on the next run.
        for module, unit in self.units.items():
            if any(
                self._definition(module, name)[1] == _FUNCTION for name in unit.aliases
            ) or any(
                self._definition(module, typ)[1] == _FUNCTION
                for fields in unit.records.values()
                for typ in fields.values()
            ):
                self.participants.add(module)

        params: dict[tuple[str, int], _Slot] = {}
        positions: set[tuple[str, int]] = set()
        for module, unit in self.units.items():
            for (name, index), place in unit.params.items():
                if slot := self._slot(module, place):
                    params[f"{module}{cs.SEPARATOR_DOT}{name}", index] = slot
                    positions.add((name, index))
                    self.participants.add(module)

        # A store uses the translation unit's own linkage rules. In
        # particular a static function can travel through a shared field.
        sources: dict[_Slot, list[tuple[str, _Value, int]]] = defaultdict(list)
        for module, unit in self.units.items():
            for dest, value, point in unit.stores:
                if slot := self._slot(module, dest):
                    sources[slot].append((module, value, point))
                    if isinstance(dest, _Member):
                        self.participants.add(module)
            for name, index, value in unit.arguments:
                if (name, index) not in positions:
                    continue
                for callee in resolve(name, module)[0]:
                    if slot := params.get((callee, index)):
                        sources[slot].append((module, value, 0))
                        self.participants.add(module)

        for module, unit in self.units.items():
            for (point, end), site in unit.calls.items():
                if slot := self._slot(module, site):
                    self._dispatchers.add(module)
                    if isinstance(site, _Member):
                        self.participants.add(module)
                    targets = _targets(slot, point, sources, resolve)
                    if targets:
                        self.targets[module, point, end] = sorted(targets)


def _targets(
    slot: _Slot,
    point: int,
    sources: dict[_Slot, list[tuple[str, _Value, int]]],
    resolve: _Lookup,
) -> set[str]:
    # Follow copies and forwarded parameters, terminating on cycles. Only
    # local assignments have an order relative to the dispatch site.
    found: set[str] = set()
    pending = [slot]
    seen: set[_Slot] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for module, value, start in sources.get(current, ()):
            if current == slot and isinstance(slot[1], int) and start > point:
                continue
            if isinstance(value, int):
                pending.append((module, value))
            else:
                found.update(resolve(value, module)[0])
    return found
