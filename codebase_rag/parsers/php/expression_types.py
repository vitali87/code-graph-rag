"""The class a PHP expression holds where it is written.

A receiver has the class that its parameter, property, method or function
declares, that `new` builds, or, for a local variable, that all the values
given to it agree on. Anything else has none: a guess would send the call to a
class that only shares the method's name.
"""

from collections.abc import Callable
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text, unparenthesized
from . import class_names as php_class_names
from .callables import declared_class, relative_scope
from .class_names import ClassPath
from .member_types import EXTERNAL, MemberTypes, PhpType

# How deep the sources of one receiver are followed: the variable a value was
# assigned to, what that was called on, and so on. A chain of calls counts
# once, however long it is.
_MAX_DEPTH = 24
_FUNCTIONS = frozenset(cs.FQN_PHP_FUNCTION_TYPES)
_PROPERTY_READS = frozenset(
    {
        cs.TS_PHP_MEMBER_ACCESS_EXPRESSION,
        cs.TS_PHP_NULLSAFE_MEMBER_ACCESS_EXPRESSION,
    }
)
# Values that are no object: a call on the variable never meets them.
_NO_OBJECTS = frozenset(
    {
        cs.TS_PHP_NULL,
        cs.TS_PHP_BOOLEAN,
        cs.TS_PHP_INTEGER,
        cs.TS_PHP_FLOAT,
        cs.TS_STRING,
        cs.TS_PHP_ENCAPSED_STRING,
        cs.TS_PHP_ARRAY_CREATION_EXPRESSION,
        cs.TS_PHP_THROW_EXPRESSION,
    }
)
# Operations with the value of their one operand.
_PASSES_ON = frozenset(
    {cs.TS_PHP_CLONE_EXPRESSION, cs.TS_PHP_ERROR_SUPPRESSION_EXPRESSION}
)


# The span of an expression and its node type, or of a scope and the name of a
# variable in it, which starts with `$`.
_Key = tuple[int, int, str]


class _Header(NamedTuple):
    """What the header of a function says about one of its variables."""

    is_bound: bool
    class_qn: str | None


_NOT_BOUND = _Header(False, None)


def receiver(call: Node) -> Node | None:
    """What a method is called on, None for `$this` and a written class."""
    if call.type == cs.TS_PHP_SCOPED_CALL_EXPRESSION:
        scope = call.child_by_field_name(cs.FIELD_SCOPE)
        if scope is None or scope.type == cs.TS_PHP_RELATIVE_SCOPE:
            return None
        return None if scope.type in php_class_names.WRITTEN_CLASS_TYPES else scope
    if call.type not in cs.PHP_MEMBER_CALL_TYPES:
        return None
    held = unparenthesized(call.child_by_field_name(cs.FIELD_OBJECT))
    return None if safe_decode_text(held) == cs.PHP_THIS else held


class ExpressionTypes:
    """The classes held by the expressions of one class in one file.

    An answer is a qualified name, EXTERNAL for a class outside the project,
    or None when the class is not known. Each expression is read once.
    """

    def __init__(
        self,
        members: MemberTypes,
        module_qn: str,
        class_qn: str | None,
        note: Callable[[str], None],
    ) -> None:
        self._members = members
        self._module_qn = module_qn
        self._class_qn = class_qn
        # The file is read again once a declaration noted here moves.
        self._note = note
        self._known: dict[_Key, str | None] = {}
        self._values: dict[tuple[int, int], dict[str, list[Node | None]]] = {}
        self._depth = 0

    def class_of(self, node: Node) -> str | None:
        # A chain of calls is as long as its author likes, so it is walked,
        # not recursed into.
        calls: list[Node] = []
        node = unparenthesized(node) or node
        while node.type in cs.PHP_MEMBER_CALL_TYPES and _key(node) not in self._known:
            calls.append(node)
            held = unparenthesized(node.child_by_field_name(cs.FIELD_OBJECT))
            if held is None:
                return None
            node = held
        owner = self._read(node)
        for call in reversed(calls):
            owner = self._returned(owner, call)
            self._known[_key(call)] = owner
        return owner

    def _read(self, node: Node) -> str | None:
        key = _key(node)
        if key in self._known:
            return self._known[key]
        if self._depth >= _MAX_DEPTH:
            return None
        self._depth += 1
        try:
            self._known[key] = found = self._source(node)
        finally:
            self._depth -= 1
        return found

    def _source(self, node: Node) -> str | None:
        match node.type:
            case cs.TS_PHP_VARIABLE_NAME:
                return self._variable(node)
            case cs.TS_PHP_OBJECT_CREATION_EXPRESSION:
                return self._created(node)
            case cs.TS_PHP_SCOPED_CALL_EXPRESSION:
                return self._returned(self._scope(node), node)
            case cs.TS_PHP_FUNCTION_CALL_EXPRESSION:
                return self._function(node)
            case cs.TS_PHP_SCOPED_PROPERTY_ACCESS_EXPRESSION:
                name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
                return self._property(self._scope(node), name)
            case kind if kind in _PROPERTY_READS:
                return self._property_read(node)
        return self._one_class(_operands(node))

    def _one_class(self, values: list[Node | None]) -> str | None:
        """The class that all the values which are objects have."""
        owner: str | None = None
        for value in values:
            if value is not None and _is_no_object(value):
                continue
            found = self.class_of(value) if value is not None else None
            if found is None or (owner is not None and found != owner):
                return None
            owner = found
        return owner

    def _variable(self, variable: Node) -> str | None:
        name = safe_decode_text(variable)
        if not name:
            return None
        if name == cs.PHP_THIS:
            return self._class_qn
        return self._held(name, php_class_names.variable_scope(variable))

    def _held(self, name: str, scope: Node) -> str | None:
        """The class of everything `scope` lets the variable `name` hold."""
        key = (scope.start_byte, scope.end_byte, name)
        if key in self._known:
            return self._known[key]
        self._known[key] = None
        header = self._header(name, scope)
        if header.is_bound and header.class_qn is None:
            return None
        self._known[key] = header.class_qn
        read_before = len(self._known)
        if not self._agree(key, self._scope_values(scope).get(name, [])):
            # What was read from the variable meanwhile is wrong with it.
            while len(self._known) > read_before:
                self._known.popitem()
            self._known[key] = None
        return self._known[key]

    def _agree(self, key: _Key, values: list[Node | None]) -> bool:
        """Whether a variable's values, and what it held before, are of one
        class. `$query = $query->where()` reads the variable it writes: each
        value is read while the variable has the class of those before it."""
        for value in values:
            if value is not None and _is_no_object(value):
                continue
            found = self.class_of(value) if value is not None else None
            if found is None or self._known[key] not in (None, found):
                return False
            self._known[key] = found
        return True

    def _header(self, name: str, scope: Node) -> _Header:
        """What a parameter or a captured variable brings into `scope`."""
        if scope.type not in _FUNCTIONS:
            return _NOT_BOUND
        params = scope.child_by_field_name(cs.FIELD_PARAMETERS)
        for param in params.named_children if params else ():
            if safe_decode_text(param.child_by_field_name(cs.FIELD_NAME)) != name:
                continue
            if param.type == cs.TS_PHP_VARIADIC_PARAMETER:
                return _Header(True, None)
            return _Header(True, self._class_named(declared_class(param)))
        captured = php_class_names.captured_variable(scope, name)
        if captured is None or scope.parent is None:
            return _NOT_BOUND
        if captured.by_reference:
            return _Header(True, None)
        found = self._held(name, php_class_names.variable_scope(scope.parent))
        # An arrow function may also give a variable of its own a value.
        return _Header(found is not None or not captured.implicit, found)

    def _scope_values(self, scope: Node) -> dict[str, list[Node | None]]:
        key = (scope.start_byte, scope.end_byte)
        if (values := self._values.get(key)) is None:
            values = self._values[key] = php_class_names.assigned_values(scope)
        return values

    def _created(self, creation: Node) -> str | None:
        written = next(iter(creation.named_children), None)
        if written is None or written.type not in php_class_names.WRITTEN_CLASS_TYPES:
            return None
        return self._class_named(written)

    def _scope(self, node: Node) -> str | None:
        """The class before `::`."""
        written = node.child_by_field_name(cs.FIELD_SCOPE)
        if written is None:
            return None
        if (
            written.type == cs.TS_PHP_RELATIVE_SCOPE
            or written.type in php_class_names.WRITTEN_CLASS_TYPES
        ):
            return self._class_named(written)
        return self.class_of(written)

    def _class_named(self, written: Node | None) -> str | None:
        if written is None:
            return None
        if scope := relative_scope(safe_decode_text(written) or ""):
            return self._relative(scope, self._class_qn)
        path = php_class_names.written_class_path(written)
        return self._class_at(path, self._module_qn) if path else None

    def _class_at(self, path: ClassPath, module_qn: str) -> str:
        self._note(php_class_names.declared_name(path))
        return self._members.class_at(path, module_qn) or EXTERNAL

    def _relative(self, scope: cs.PhpRelativeScope, class_qn: str | None) -> str | None:
        if class_qn and scope == cs.PhpRelativeScope.PARENT:
            return self._members.parent_class(class_qn)
        return class_qn

    def _function(self, call: Node) -> str | None:
        for path in php_class_names.function_paths(call):
            self._note(php_class_names.declared_name(path))
            if found := self._members.functions_at(path, self._module_qn):
                (first, *others) = found
                return (
                    None
                    if others
                    else self._typed(self._members.function_return(first), first, None)
                )
        return None

    def _property_read(self, access: Node) -> str | None:
        name = access.child_by_field_name(cs.FIELD_NAME)
        held = access.child_by_field_name(cs.FIELD_OBJECT)
        if held is None or name is None or name.type != cs.TS_PHP_NAME:
            return None
        return self._property(self.class_of(held), f"${safe_decode_text(name)}")

    def _property(self, owner: str | None, name: str | None) -> str | None:
        if not owner or not name:
            return None
        found = self._members.property_type(owner, name, self._note)
        if found is None:
            return None
        return self._typed(found.written, found.class_qn, owner)

    def _returned(self, owner: str | None, call: Node) -> str | None:
        """The class a method of `owner` says it returns."""
        name = call.child_by_field_name(cs.FIELD_NAME)
        if not owner or name is None or name.type != cs.TS_PHP_NAME:
            return None
        method = self._members.method_at(owner, safe_decode_text(name) or "")
        if method is None:
            return None
        scope = call.child_by_field_name(cs.FIELD_SCOPE)
        if scope is not None and scope.type == cs.TS_PHP_RELATIVE_SCOPE:
            # `parent::make()` still runs for the class it is written in.
            owner = self._class_qn
        declaring = method.rpartition(cs.SEPARATOR_DOT)[0]
        return self._typed(self._members.method_return(method), declaring, owner)

    def _typed(
        self, written: PhpType | None, declaring: str, owner: str | None
    ) -> str | None:
        """The class of a type that `declaring` writes and `owner` is read by."""
        if written is None:
            return None
        if not isinstance(written, cs.PhpRelativeScope):
            return self._class_at(
                written, self._members.module_of(declaring) or self._module_qn
            )
        if owner is None or written == cs.PhpRelativeScope.STATIC:
            return owner
        return self._relative(written, self._members.self_class(declaring, owner))


def _operands(node: Node) -> list[Node | None]:
    """The operands of which an operation hands one on as its value."""
    if node.type in _PASSES_ON:
        return list(node.named_children[-1:])
    if node.type == cs.TS_PHP_ASSIGNMENT_EXPRESSION:
        return [node.child_by_field_name(cs.FIELD_RIGHT)]
    if node.type == cs.TS_PHP_CONDITIONAL_EXPRESSION:
        # `$a ?: $b` has no middle, and hands its condition on instead.
        middle = node.child_by_field_name(cs.FIELD_BODY)
        return [
            middle or node.child_by_field_name(cs.TS_FIELD_CONDITION),
            node.child_by_field_name(cs.FIELD_ALTERNATIVE),
        ]
    if node.type == cs.TS_BINARY_EXPRESSION and any(
        child.type == cs.PHP_NULL_COALESCING for child in node.children
    ):
        return [
            node.child_by_field_name(cs.FIELD_LEFT),
            node.child_by_field_name(cs.FIELD_RIGHT),
        ]
    return []


def _is_no_object(value: Node) -> bool:
    return (unparenthesized(value) or value).type in _NO_OBJECTS


def _key(node: Node) -> _Key:
    return node.start_byte, node.end_byte, node.type
