"""What cgr still reads of a JavaScript or TypeScript tree in Python: the name a
function or class is held under, the names a pattern binds and what `this` is,
for the I/O walks, the edit tools and the analyses. The Rust engine indexes the
family (docs/reports/PHASE4_JSTS.md)."""

from tree_sitter import Node

from .. import constants as cs
from .utils import safe_decode_text

# Callables that bind a `this` of their own; an arrow takes the one around it.
_OWN_THIS_CALLABLES = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_GENERATOR_FUNCTION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
    }
)
# Class members whose `this` is the class when they are static.
_CLASS_THIS_MEMBERS = frozenset(
    {cs.TS_METHOD_DEFINITION, cs.TS_PUBLIC_FIELD_DEFINITION, cs.TS_JS_FIELD_DEFINITION}
)


def is_static_member(member: Node) -> bool:
    # The `static` keyword is an anonymous token among the member's own
    # children; a free function never has one.
    return any(child.type == cs.TS_STATIC for child in member.children)


def this_names_class_at(root: Node, point: int) -> bool | None:
    """What `this` written at byte `point` is: the class itself (``True``,
    inside a static method, field initialiser or static block), an instance
    (``False``), or neither (``None``: a plain function's or an object
    literal method's own `this`, or none at all). An arrow reads `this` from
    where it is written."""
    node = root.named_descendant_for_byte_range(point, point)
    while node is not None:
        if node.type == cs.TS_CLASS_STATIC_BLOCK:
            return True
        if node.type in _CLASS_THIS_MEMBERS:
            # A shorthand method, getter or setter of an object literal binds
            # `this` to that object; only a member of a class body is the
            # class's, so the walk never climbs past it to the class around.
            in_class = node.parent is not None and node.parent.type == cs.TS_CLASS_BODY
            return is_static_member(node) if in_class else None
        if node.type in _OWN_THIS_CALLABLES:
            return None
        node = node.parent
    return None


def callable_property(member: Node) -> bool:
    """A property declared with a function type, including optional methods."""
    if member.type != cs.TS_PROPERTY_SIGNATURE:
        return False
    annotation = member.child_by_field_name(cs.FIELD_TYPE)
    while annotation is not None and annotation.type in (
        cs.TS_TYPE_ANNOTATION,
        cs.TS_PARENTHESIZED_TYPE,
    ):
        annotation = next(
            (c for c in annotation.named_children if c.type != cs.TS_COMMENT), None
        )
    return annotation is not None and annotation.type == cs.TS_FUNCTION_TYPE


_BINDING_WRAPPER_TYPES = cs.TS_CAST_WRAPPER_TYPES | {cs.TS_PARENTHESIZED_EXPRESSION}
# The targets an assigned function takes its name from: `run = ...` and
# `exports.run = ...`, not `exports['run'] = ...`.
_NAMED_TARGET_TYPES = frozenset({cs.TS_IDENTIFIER, cs.TS_MEMBER_EXPRESSION})


def arrow_binding_name(func_node: Node) -> str | None:
    # An arrow / function expression has no `name` field. Recover the binding
    # name for the two named forms whose VALUE is the arrow: a module/local
    # `const f = () => ...` (variable_declarator) and a class field
    # `helper = () => ...` (JS or TS field). Both the definition pass
    # (registering the arrow's qn) and the call pass (attributing the body's
    # calls) must derive the SAME name, or the caller qn is a phantom and the
    # arrow's body callbacks report dead; sharing this one helper keeps them in
    # step. Anonymous / destructured arrows, and arrows that are merely an
    # argument to a call bound to a name (`const m = useMutation(() => {})`),
    # stay unnamed: the arrow is not the binding's own value there.
    if func_node.type not in (
        cs.TS_ARROW_FUNCTION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_GENERATOR_FUNCTION,
    ):
        return None
    return _value_binding_name(func_node)


def _value_binding_name(node: Node) -> str | None:
    # JS stores a field key in `property`; TS and declarators use `name`.
    # The node may sit behind transparent wrappers (parens, TS casts:
    # `export const create = ((s) => ...) as Create`); climb them first so the
    # node is recognised as the binding's value.
    parent = node.parent
    while parent is not None and parent.type in _BINDING_WRAPPER_TYPES:
        node = parent
        parent = node.parent
    if parent is None:
        return None
    # `==` not `is`: py-tree-sitter returns a fresh Node wrapper per access, so
    # identity comparison always fails.
    if parent.child_by_field_name(cs.FIELD_VALUE) != node:
        return None
    field = (
        cs.FIELD_PROPERTY if parent.type == cs.TS_JS_FIELD_DEFINITION else cs.FIELD_NAME
    )
    name_node = parent.child_by_field_name(field)
    if name_node is None or name_node.type not in (
        cs.TS_IDENTIFIER,
        cs.TS_PROPERTY_IDENTIFIER,
    ):
        return None
    return safe_decode_text(name_node)


def _held_value(func_node: Node) -> tuple[Node, Node | None]:
    """A function expression with the casts and parentheses around it, and
    the node that holds them."""
    value, holder = func_node, func_node.parent
    while holder is not None and holder.type in _BINDING_WRAPPER_TYPES:
        value, holder = holder, holder.parent
    return value, holder


def named_expression_binding(node: Node) -> str | None:
    """The public name of a named function stored under a local or member."""
    if node.type not in (cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION):
        return None
    if node.child_by_field_name(cs.FIELD_NAME) is None:
        return None
    value, holder = _held_value(node)
    if holder is None or _holds_module_export(holder, value):
        return None
    if holder.type == cs.TS_JS_FIELD_DEFINITION:
        prop = holder.child_by_field_name(cs.FIELD_PROPERTY)
        if prop is not None and holder.child_by_field_name(cs.FIELD_VALUE) == value:
            return safe_decode_text(prop)
    if target := _assignment_target(holder, value):
        if target.type not in _NAMED_TARGET_TYPES:
            return None
        # Constructor-parented prototype members have a dedicated pass.
        if cs.SEPARATOR_PROTOTYPE in (safe_decode_text(target) or ""):
            return None
    return _stored_under_name(holder, value)


def _holds_module_export(holder: Node, value: Node) -> bool:
    # `export default (function f () {})`, `module.exports = ...`, and the
    # `module.exports = exports = ...` chain's inner link.
    if holder.type == cs.TS_EXPORT_STATEMENT:
        return True
    target = _assignment_target(holder, value)
    if target is None:
        return False
    if target.type == cs.TS_IDENTIFIER:
        return safe_decode_text(target) == cs.JS_EXPORTS_KEYWORD
    if target.type != cs.TS_MEMBER_EXPRESSION:
        return False
    owner = target.child_by_field_name(cs.FIELD_OBJECT)
    member = target.child_by_field_name(cs.FIELD_PROPERTY)
    return (
        owner is not None
        and member is not None
        and safe_decode_text(owner) == cs.JS_MODULE_KEYWORD
        and safe_decode_text(member) == cs.JS_EXPORTS_KEYWORD
    )


def _assignment_target(holder: Node, value: Node) -> Node | None:
    if (
        holder.type != cs.TS_JS_ASSIGNMENT_EXPRESSION
        or holder.child_by_field_name(cs.FIELD_RIGHT) != value
    ):
        return None
    return holder.child_by_field_name(cs.FIELD_LEFT)


def _stored_under_name(holder: Node, value: Node) -> str | None:
    # The name `holder` stores `value` under: an object key, an assignment
    # target (its property, for `a.b = ...`), or a declarator / class field.
    if holder.type == cs.TS_PY_PAIR:
        key = holder.child_by_field_name(cs.FIELD_KEY)
        if key is None or holder.child_by_field_name(cs.FIELD_VALUE) != value:
            return None
        return safe_decode_text(key)
    if holder.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
        target = _assignment_target(holder, value)
        if target is not None and target.type == cs.TS_MEMBER_EXPRESSION:
            target = target.child_by_field_name(cs.FIELD_PROPERTY)
        return safe_decode_text(target) if target is not None else None
    return _value_binding_name(value)


def registered_function_name(func_node: Node) -> str:
    """The simple name the definition passes register a function under: its
    own, that of what it is stored in (`const run = function () {}`, a class
    field, an object's key, `exports.run = () => {}`), or its position's. A
    default export and a whole module's (`module.exports = () => {}`) have
    no name but their own."""
    if name := named_expression_binding(func_node):
        return name
    own = func_node.child_by_field_name(cs.FIELD_NAME)
    if own is not None and (name := safe_decode_text(own)):
        return name
    value, holder = _held_value(func_node)
    if holder is not None and not _holds_module_export(holder, value):
        target = _assignment_target(holder, value)
        is_named = target is None or target.type in _NAMED_TARGET_TYPES
        if is_named and (name := _stored_under_name(holder, value)):
            return name
    row, column = func_node.start_point
    return f"{cs.PREFIX_ANONYMOUS}{row}_{column}"


def class_binding_name(class_node: Node) -> str | None:
    # An anonymous CLASS EXPRESSION (`static Proxy = class {...}`,
    # `const Proxy = class {...}`) has no `name` field. Recover the field /
    # declarator binding name so its methods attribute to `Outer.Proxy.<method>`
    # and are enumerated as callers; without it the class expression is skipped
    # in the caller pass and every callback inside its methods reports dead
    # (issue #970). A NAMED class expression (`class Named {}`) keeps its own
    # name. Non-class nodes return None.
    #
    # A class with no binding still needs a name, or it gets no Class node,
    # its members no Method nodes, and closures in them hang off a parent that
    # does not exist (issue #2567). The definition pass (via `_js_get_name`),
    # the caller pass and the closure-path walk all name the class here, so
    # they agree on its qn.
    if class_node.type != cs.TS_CLASS_EXPRESSION:
        return None
    name_node = class_node.child_by_field_name(cs.FIELD_NAME)
    if name_node is not None and name_node.text:
        return safe_decode_text(name_node)
    if (bound := _value_binding_name(class_node)) is not None:
        return bound
    if _is_default_export_value(class_node):
        return cs.JS_DEFAULT_EXPORT_NAME
    # Same position-based name as an anonymous function, so it is stable
    # across re-indexes of an unchanged file.
    row, col = class_node.start_point
    return f"{cs.PREFIX_ANONYMOUS}{row}_{col}"


def _is_default_export_value(node: Node) -> bool:
    # `export default class {...}`: the class is the statement's `value`. A
    # class merely nested in a default export (`export default function () {
    # return class {} }`) is not the default export and keeps a positional name.
    parent = node.parent
    while parent is not None and parent.type in _BINDING_WRAPPER_TYPES:
        node = parent
        parent = node.parent
    return (
        parent is not None
        and parent.type == cs.TS_EXPORT_STATEMENT
        and parent.child_by_field_name(cs.FIELD_VALUE) == node
        and any(child.type == cs.TS_EXPORT_DEFAULT for child in parent.children)
    )


_JS_TS_PATTERN_CONTAINERS = frozenset(
    {
        cs.TS_OBJECT_PATTERN,
        cs.TS_ARRAY_PATTERN,
        cs.TS_REST_PATTERN,
        cs.TS_JS_FORMAL_PARAMETERS,
    }
)


_JS_TS_PATTERN_FIELD_BY_TYPE: dict[str, str] = {
    cs.TS_ASSIGNMENT_PATTERN: cs.FIELD_LEFT,
    cs.TS_OBJECT_ASSIGNMENT_PATTERN: cs.FIELD_LEFT,
    cs.TS_PAIR_PATTERN: cs.FIELD_VALUE,
}


def _js_ts_pattern_children(node: Node) -> list[Node]:
    if (field := _JS_TS_PATTERN_FIELD_BY_TYPE.get(node.type)) is not None:
        child = node.child_by_field_name(field)
        return [child] if child is not None else []
    if (pattern := node.child_by_field_name(cs.TS_FIELD_PATTERN)) is not None:
        return [pattern]
    return node.named_children if node.type in _JS_TS_PATTERN_CONTAINERS else []


def js_ts_pattern_names(target: Node | None) -> set[str]:
    # The names a binding target binds. Binding positions only: a default's
    # right side, a computed key and a pair key read the enclosing scope.
    if target is None:
        return set()
    names: set[str] = set()
    stack: list[Node] = [target]
    while stack:
        node = stack.pop()
        if node.type in (
            cs.TS_IDENTIFIER,
            cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN,
        ):
            if name := safe_decode_text(node):
                names.add(name)
        else:
            stack.extend(_js_ts_pattern_children(node))
    return names
