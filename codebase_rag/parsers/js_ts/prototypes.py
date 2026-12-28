"""Recognise prototype installations and the constructor owning a literal (#3095)."""

from collections import defaultdict
from collections.abc import Mapping
from functools import lru_cache
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from .utils import js_ts_pattern_names

# The blocks around the code being read, and the modules whose prototypes a
# call asks about; bounded because every entry keeps its parse tree alive.
_BLOCK_CACHE_SIZE = 64
_MODULE_CACHE_SIZE = 16
_FUNCTION_DECLARATIONS = frozenset(
    {cs.TS_FUNCTION_DECLARATION, cs.TS_GENERATOR_FUNCTION_DECLARATION}
)
_FUNCTION_VALUES = frozenset({cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION})


class Member(NamedTuple):
    """A function installed on a constructor's prototype: the constructor's
    name, the member's, and the constructor itself when an enclosing function
    declares it (the module's own needs no pointing out)."""

    owner: str
    key: str
    constructor: Node | None


def _receiver(node: Node | None, prop: str) -> Node | None:
    if (
        node is not None
        and node.type == cs.TS_MEMBER_EXPRESSION
        and (key := node.child_by_field_name(cs.FIELD_PROPERTY))
        and safe_decode_text(key) == prop
    ):
        return node.child_by_field_name(cs.FIELD_OBJECT)
    return None


def _arguments(node: Node) -> list[Node]:
    args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
    return [n for n in args.named_children if not n.is_extra] if args else []


def _object_call(node: Node, method: str) -> bool:
    owner = _receiver(node.child_by_field_name(cs.FIELD_FUNCTION), method)
    return owner is not None and safe_decode_text(owner) == cs.JS_OBJECT_NAME


def _util_loader(owner: Node, imports: dict[str, str]) -> bool:
    if owner.type == cs.TS_IDENTIFIER:
        return imports.get(safe_decode_text(owner) or "") in cs.JS_UTIL_MODULES
    if (
        owner.type == cs.TS_CALL_EXPRESSION
        and (callee := owner.child_by_field_name(cs.FIELD_FUNCTION))
        and safe_decode_text(callee) == cs.IMPORT_REQUIRE
        and (args := _arguments(owner))
        and args[0].type == cs.TS_STRING
    ):
        return (safe_decode_text(args[0]) or "").strip("'\"") in cs.JS_UTIL_MODULES
    return False


def prototype_link(node: Node, imports: dict[str, str]) -> tuple[Node, Node] | None:
    """The constructor and the base as written, without either prototype suffix."""
    child: Node | None = None
    base: Node | None = None
    if node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
        child, base = _assigned_link(node)
    elif node.type == cs.TS_CALL_EXPRESSION:
        child, base = _called_link(node, imports)
    if (
        child is None
        or child.type != cs.TS_IDENTIFIER
        or base is None
        or base.type not in (cs.TS_IDENTIFIER, cs.TS_MEMBER_EXPRESSION)
    ):
        return None
    return child, base


def _assigned_link(assignment: Node) -> tuple[Node | None, Node | None]:
    """`C.prototype = Object.create(B.prototype)` or `= new B()`, and
    `C.prototype.__proto__ = B.prototype`."""
    left = assignment.child_by_field_name(cs.FIELD_LEFT)
    right = assignment.child_by_field_name(cs.FIELD_RIGHT)
    if right is None:
        return None, None
    if target := _receiver(left, "__proto__"):
        return (
            _receiver(target, cs.JS_PROTOTYPE_KEYWORD),
            _receiver(right, cs.JS_PROTOTYPE_KEYWORD),
        )
    child = _receiver(left, cs.JS_PROTOTYPE_KEYWORD)
    if right.type == cs.TS_NEW_EXPRESSION:
        return child, right.child_by_field_name(cs.FIELD_CONSTRUCTOR)
    if _object_call(right, "create") and (args := _arguments(right)):
        return child, _receiver(args[0], cs.JS_PROTOTYPE_KEYWORD)
    return child, None


def _called_link(
    call: Node, imports: dict[str, str]
) -> tuple[Node | None, Node | None]:
    """`Object.setPrototypeOf(C.prototype, B.prototype)` or
    `util.inherits(C, B)`."""
    args = _arguments(call)
    if len(args) != 2:
        return None, None
    child, base = args
    if _object_call(call, "setPrototypeOf"):
        return (
            _receiver(child, cs.JS_PROTOTYPE_KEYWORD),
            _receiver(base, cs.JS_PROTOTYPE_KEYWORD),
        )
    owner = _receiver(call.child_by_field_name(cs.FIELD_FUNCTION), "inherits")
    if owner is None or not _util_loader(owner, imports):
        return None, None
    return child, base


def _declared(holder: Node) -> dict[str, Node | None]:
    names: dict[str, Node | None] = {}
    for child in holder.named_children:
        if child.type in _FUNCTION_DECLARATIONS or child.type in cs.JS_TS_CLASS_NODES:
            if name := safe_decode_text(child.child_by_field_name(cs.FIELD_NAME)):
                names[name] = child if child.type in _FUNCTION_DECLARATIONS else None
        elif child.type in (cs.TS_LEXICAL_DECLARATION, cs.TS_VARIABLE_DECLARATION):
            for declarator in child.named_children:
                names.update(_declarator_names(declarator))
    return names


def _declarator_names(declarator: Node) -> dict[str, Node | None]:
    value = declarator.child_by_field_name(cs.FIELD_VALUE)
    function = value is not None and value.type in _FUNCTION_VALUES
    names = js_ts_pattern_names(declarator.child_by_field_name(cs.FIELD_NAME))
    return dict.fromkeys(names, value if function else None)


@lru_cache(maxsize=_BLOCK_CACHE_SIZE)
def _bindings(scope: Node) -> Mapping[str, Node | None]:
    """The names `scope`, a block or a function, binds itself, each with the
    function it is declared as, or None for any other value."""
    if scope.type == cs.TS_STATEMENT_BLOCK:
        return _declared(scope)
    names: set[str] = set()
    for field in (cs.FIELD_PARAMETERS, cs.FIELD_PARAMETER):
        if (params := scope.child_by_field_name(field)) is not None:
            for param in params.named_children or [params]:
                pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN) or param
                names |= js_ts_pattern_names(pattern)
    return dict.fromkeys(names)


def _constructor(reference: Node, name: str) -> tuple[bool, Node | None]:
    """Whether `name` at `reference` can be a constructor, and the function an
    enclosing one declares it as; a parameter or another local is neither."""
    scope = reference.parent
    while scope is not None and scope.parent is not None:
        if (
            scope.type == cs.TS_STATEMENT_BLOCK or scope.type in cs.JS_TS_FUNCTION_NODES
        ) and name in (bound := _bindings(scope)):
            return bound[name] is not None, bound[name]
        scope = scope.parent
    return True, None


def _installed(func: Node) -> tuple[Node, Node] | None:
    """The object literal `func` is a direct member of, and its key."""
    host = func.parent
    if host is None:
        return None
    if host.type == cs.TS_PAIR and host.child_by_field_name(cs.FIELD_VALUE) == func:
        name = host.child_by_field_name(cs.FIELD_KEY)
        host = host.parent
    elif func.type == cs.TS_METHOD_DEFINITION:
        name = func.child_by_field_name(cs.FIELD_NAME)
    else:
        return None
    if (
        host is None
        or host.type != cs.TS_OBJECT
        or name is None
        or name.type != cs.TS_PROPERTY_IDENTIFIER
    ):
        return None
    return host, name


def _written_to(literal: Node) -> Node | None:
    """What `literal` is assigned to, or copied into by `Object.assign`."""
    parent = literal.parent
    if parent is None:
        return None
    if parent.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
        return parent.child_by_field_name(cs.FIELD_LEFT)
    if (
        parent.type == cs.TS_ARGUMENTS
        and (call := parent.parent)
        and _object_call(call, cs.JS_OBJECT_ASSIGN_METHOD)
        and (args := _arguments(call))
        and literal in args[1:]
    ):
        return args[0]
    return None


def literal_member(func: Node) -> Member | None:
    """Only direct members of a literal written to C.prototype belong to C."""
    if (
        func.type != cs.TS_METHOD_DEFINITION
        and func.type not in cs.JS_PAIR_FUNCTION_VALUE_TYPES
    ):
        return None
    if (installed := _installed(func)) is None:
        return None
    literal, name = installed
    constructor = _receiver(_written_to(literal), cs.JS_PROTOTYPE_KEYWORD)
    if (
        constructor is None
        or constructor.type != cs.TS_IDENTIFIER
        or not (owner := safe_decode_text(constructor))
        or not (key := safe_decode_text(name))
    ):
        return None
    known, declared = _constructor(constructor, owner)
    return Member(owner, key, declared) if known else None


def _assigned_member(node: Node) -> tuple[str, str] | None:
    """The constructor and member `C.prototype.m = ...` names."""
    left = node.child_by_field_name(cs.FIELD_LEFT)
    if left is None or left.type != cs.TS_MEMBER_EXPRESSION:
        return None
    owner = _receiver(
        left.child_by_field_name(cs.FIELD_OBJECT), cs.JS_PROTOTYPE_KEYWORD
    )
    if owner is None or owner.type != cs.TS_IDENTIFIER:
        return None
    name = safe_decode_text(owner)
    member = safe_decode_text(left.child_by_field_name(cs.FIELD_PROPERTY))
    return (name, member) if name and member else None


@lru_cache(maxsize=_MODULE_CACHE_SIZE)
def prototype_members(root: Node) -> Mapping[str, frozenset[str]]:
    """The members a module gives each constructor's prototype, by the
    constructor's name. A function nested in the constructor shares the
    members' qualified names and is none of them."""
    members: defaultdict[str, set[str]] = defaultdict(set)
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if slot := literal_member(node):
            members[slot.owner].add(slot.key)
        elif node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION and (
            assigned := _assigned_member(node)
        ):
            members[assigned[0]].add(assigned[1])
        stack.extend(node.named_children)
    return {owner: frozenset(names) for owner, names in members.items()}


def in_literal_arrow(root: Node, point: int) -> bool:
    """Whether the `this` at byte `point` is read by an arrow a prototype
    literal holds: the scope around the literal's, not the instance."""
    node = root.named_descendant_for_byte_range(point, point)
    while node is not None and node.type not in cs.JS_TS_FUNCTION_NODES:
        node = node.parent
    while node is not None and node.type == cs.TS_ARROW_FUNCTION:
        if literal_member(node) is not None:
            return True
        node = node.parent
        while node is not None and node.type not in cs.JS_TS_FUNCTION_NODES:
            node = node.parent
    return False
