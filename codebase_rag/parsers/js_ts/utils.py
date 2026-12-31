from collections import defaultdict
from collections.abc import Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Language, Node

from ... import constants as cs
from ..utils import safe_decode_text
from .commonjs_exports import LocalBindings

if TYPE_CHECKING:
    from ...types_defs import (
        FunctionRegistryTrieProtocol,
        LanguageQueries,
        PropertyDict,
    )


def get_js_ts_language_obj(
    language: cs.SupportedLanguage,
    queries: Mapping[cs.SupportedLanguage, "LanguageQueries"],
) -> Language | None:
    if language not in cs.JS_TS_LANGUAGES:
        return None

    lang_queries = queries[language]
    return lang_queries.get(cs.QUERY_LANGUAGE)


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


def _extract_class_qn(method_qn: str) -> str | None:
    qn_parts = method_qn.split(cs.SEPARATOR_DOT)
    return cs.SEPARATOR_DOT.join(qn_parts[:-1]) if len(qn_parts) >= 2 else None


def receiver_operand(node: Node | None) -> Node | None:
    while node is not None and node.type in cs.TS_TYPE_KEEPING_WRAPPERS:
        node = next((c for c in node.named_children if c.type != cs.TS_COMMENT), None)
    return node


def extract_method_call(member_expr_node: Node) -> str | None:
    # `a?.b!.m` looks up the same binding as `a.b.m`. Read property
    # tokens, leaving arguments, strings and computed keys intact (#3090).
    parts: list[str] = []
    member = member_expr_node
    while member.type == cs.TS_MEMBER_EXPRESSION:
        prop = safe_decode_text(member.child_by_field_name(cs.FIELD_PROPERTY))
        obj = member.child_by_field_name(cs.FIELD_OBJECT)
        receiver = receiver_operand(obj)
        if not prop or receiver is None:
            return None
        parts.append(prop)
        if receiver.type == cs.TS_MEMBER_EXPRESSION:
            member = receiver
            continue
        # construction_at needs the original byte span, wrappers included.
        root = (
            receiver
            if receiver.type
            in (cs.TS_IDENTIFIER, cs.TS_THIS, cs.KEYWORD_SUPER, cs.TS_CALL_EXPRESSION)
            else obj
        )
        if not (name := safe_decode_text(root)):
            return None
        parts.append(name)
        return cs.SEPARATOR_DOT.join(reversed(parts))
    return None


def find_method_in_class_body(class_body_node: Node, method_name: str) -> Node | None:
    for child in class_body_node.children:
        if child.type == cs.TS_METHOD_DEFINITION:
            name_node = child.child_by_field_name(cs.FIELD_NAME)
            if name_node and name_node.text:
                found_name = safe_decode_text(name_node)
                if found_name == method_name:
                    return child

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


def named_type_methods(body: Node) -> list[Node]:
    """Only object literals contributing members directly to the named type.

    A literal inside a property, a parameter or a union arm does not describe
    the named type itself. In an intersection each constituent contributes.
    """
    methods: list[Node] = []
    stack = [body]
    while stack:
        node = stack.pop()
        if node.type in (cs.TS_INTERSECTION_TYPE, cs.TS_PARENTHESIZED_TYPE):
            stack.extend(reversed(node.named_children))
        elif node.type in (cs.TS_OBJECT_TYPE, cs.TS_INTERFACE_BODY):
            methods.extend(
                child
                for child in node.named_children
                if child.type == cs.TS_METHOD_SIGNATURE or callable_property(child)
            )
    return methods


def repeats_member_signature(member_node: Node, seen_names: set[str]) -> bool:
    # An overloaded interface or abstract member is one signature per overload,
    # but a single member: only the first names it, so a later one registering
    # would mint an `@line` duplicate no call can bind and dead code reports.
    # `seen_names` is the caller's per-body record of names already declared.
    if member_node.type not in cs.TS_BODILESS_METHOD_TYPES:
        return False
    name = safe_decode_text(member_node.child_by_field_name(cs.FIELD_NAME))
    if name is None:
        return False
    if name in seen_names:
        return True
    seen_names.add(name)
    return False


_ANNOTATED_PARAMETER_TYPES = frozenset(
    {cs.TS_REQUIRED_PARAMETER, cs.TS_OPTIONAL_PARAMETER}
)


def annotated_parameter_types(function_node: Node) -> list[tuple[str, str]]:
    """(name, written type name) for each plainly named, annotated parameter.

    The type name is the one a member call can dispatch on: `Repo`, the head of
    `Repo<T>`, or the one non-nullish member of `Repo | undefined`. A
    destructured parameter, or any other type shape, is left out.
    """
    parameters = function_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if parameters is None:
        return []
    found: list[tuple[str, str]] = []
    for parameter in parameters.named_children:
        if parameter.type not in _ANNOTATED_PARAMETER_TYPES:
            continue
        pattern = parameter.child_by_field_name(cs.TS_FIELD_PATTERN)
        annotation = parameter.child_by_field_name(cs.FIELD_TYPE)
        if pattern is None or pattern.type != cs.TS_IDENTIFIER or annotation is None:
            continue
        name = safe_decode_text(pattern)
        type_name = _dispatch_type_name(next(iter(annotation.named_children), None))
        if name and type_name:
            found.append((name, type_name))
    return found


def _dispatch_type_name(type_node: Node | None) -> str | None:
    if type_node is not None and type_node.type == cs.TS_UNION_TYPE:
        members = [
            member
            for member in type_node.named_children
            if (safe_decode_text(member) or "") not in cs.TS_NULLISH_TYPE_TEXTS
        ]
        type_node = members[0] if len(members) == 1 else None
    if type_node is not None and type_node.type == cs.TS_GENERIC_TYPE:
        type_node = type_node.child_by_field_name(cs.FIELD_NAME)
    if type_node is None or type_node.type != cs.TS_TYPE_IDENTIFIER:
        return None
    return safe_decode_text(type_node)


_CLASS_BODY_CACHE: dict[str, Node | None] = {}
# The OWNER is a strong reference, never a bare id(): a freed tree's heap
# address gets recycled, so an integer owner could masquerade as current and
# serve Node values from a dead tree (the xdist worker-distribution flake,
# issue #1042). Holding the reference pins the owner's tree, so no live tree
# can alias its address — which is what makes NODE EQUALITY sound here, and
# equality (not identity) is required because each `tree.root_node` access
# mints a fresh wrapper object over the same tree node. Pins exactly one
# tree, the one the cache describes.
_CLASS_BODY_CACHE_OWNER: Node | None = None


def find_method_in_ast(
    root_node: Node, class_name: str, method_name: str
) -> Node | None:
    global _CLASS_BODY_CACHE_OWNER
    if _CLASS_BODY_CACHE_OWNER != root_node:
        _CLASS_BODY_CACHE.clear()
        _CLASS_BODY_CACHE_OWNER = root_node
    cache_key = class_name
    if cache_key in _CLASS_BODY_CACHE:
        body_node = _CLASS_BODY_CACHE[cache_key]
        if body_node is not None:
            return find_method_in_class_body(body_node, method_name)
        return None

    declaration = _class_declaration_named(root_node, class_name)
    body_node = (
        declaration.child_by_field_name(cs.FIELD_BODY)
        if declaration is not None
        else None
    )
    _CLASS_BODY_CACHE[cache_key] = body_node
    if body_node:
        return find_method_in_class_body(body_node, method_name)
    return None


# Statements that wrap a declaration without opening a scope: `export`,
# `export default`, `declare`, and the expression statement the grammar
# parses a bare `namespace N {}` as.
_DECLARATION_WRAPPERS = frozenset(
    {cs.TS_EXPORT_STATEMENT, cs.TS_AMBIENT_DECLARATION, cs.TS_EXPRESSION_STATEMENT}
)
_CLASS_DECLARATIONS = frozenset(
    {cs.TS_CLASS_DECLARATION, cs.TS_ABSTRACT_CLASS_DECLARATION}
)
# What may hold a class on its qn path: a namespace or `declare module`
# block, a function, a class, or one of a class's methods.
_CLASS_PATH_HOLDERS = _CLASS_DECLARATIONS | {
    cs.TS_INTERNAL_MODULE,
    cs.TS_MODULE,
    cs.TS_FUNCTION_DECLARATION,
    cs.TS_GENERATOR_FUNCTION_DECLARATION,
    cs.TS_METHOD_DEFINITION,
}


def find_class_body_at(root_node: Node, path: list[str]) -> Node | None:
    """The body of the class a qn names, `path` being its segments below
    the module: each but the last names the namespace, function, class or
    method declaring the next, read in that scope alone. A same-named class
    declared anywhere else in the file is a different class and never
    answers, so a function-local `Box` does not stand in for the module's.
    """
    scope: Node | None = root_node
    for index, name in enumerate(path):
        wanted = _CLASS_DECLARATIONS if index == len(path) - 1 else _CLASS_PATH_HOLDERS
        member = _scope_member(scope, name, wanted) if scope is not None else None
        scope = member.child_by_field_name(cs.FIELD_BODY) if member else None
    return scope


# A block also declares names through `const` / `let` / `var` statements.
_BINDING_WRAPPERS = _DECLARATION_WRAPPERS | {
    cs.TS_LEXICAL_DECLARATION,
    cs.TS_VARIABLE_DECLARATION,
}
# What binds a name a type annotation or a `new` reads.
# TypeScript keeps types and values in separate namespaces. In a type
# position only a type declaration shadows (a class, interface, type alias or
# enum; a type parameter, read separately); a namespace is no type, and a
# `const` or plain `function` is a value. In a value position (`new X()`) any
# value declaration shadows: a class, function, variable, enum or namespace.
_TYPE_BINDINGS = _CLASS_DECLARATIONS | {
    cs.TS_INTERFACE_DECLARATION,
    cs.TS_TYPE_ALIAS_DECLARATION,
    cs.TS_ENUM_DECLARATION,
}
_VALUE_BINDINGS = _CLASS_DECLARATIONS | {
    cs.TS_FUNCTION_DECLARATION,
    cs.TS_GENERATOR_FUNCTION_DECLARATION,
    cs.TS_VARIABLE_DECLARATOR,
    cs.TS_ENUM_DECLARATION,
    cs.TS_INTERNAL_MODULE,
}
# Nodes a declaration's qn path passes through without a segment of its own.
_PATH_TRANSPARENT = _DECLARATION_WRAPPERS | {cs.TS_STATEMENT_BLOCK, cs.TS_CLASS_BODY}


def enclosing_type_declaration(site: Node, name: str) -> Node | None:
    """The declaration a type name read at `site` binds to below module
    level: the nearest enclosing block's own type declaration of it, or a
    type parameter of an enclosing class, function or method. ``None`` when
    only the module, an import, or nothing declares it."""
    return _enclosing_binding(site, name, _TYPE_BINDINGS, type_parameters=True)


def enclosing_value_declaration(site: Node, name: str) -> Node | None:
    """The nearest enclosing block's own value declaration of `name`, read
    at `site`, below module level. Parameters, hoisted `var`s and catch or
    loop bindings are left to the callable's binding index."""
    return _enclosing_binding(site, name, _VALUE_BINDINGS, type_parameters=False)


def declaring_block(declaration: Node) -> Node | None:
    """The block a declaration's name is bound in (past `export`/`const`)."""
    node = declaration.parent
    while node is not None and node.type != cs.TS_STATEMENT_BLOCK:
        node = node.parent
    return node


def _enclosing_binding(
    site: Node, name: str, kinds: frozenset[str], type_parameters: bool
) -> Node | None:
    node = site.parent
    while node is not None and node.type != cs.TS_PROGRAM:
        if node.type == cs.TS_STATEMENT_BLOCK and (
            found := _scope_member(node, name, kinds, _BINDING_WRAPPERS)
        ):
            return found
        if type_parameters and (param := _type_parameter(node, name)) is not None:
            return param
        node = node.parent
    return None


def _type_parameter(node: Node, name: str) -> Node | None:
    type_params = node.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS)
    if type_params is None:
        return None
    return next(
        (p for p in type_params.named_children if _declared_name(p) == name), None
    )


def class_qn_path(declaration: Node) -> list[str] | None:
    """A class declaration's qn segments below its module, the inverse of
    `find_class_body_at`; ``None`` for anything but a class, or when a scope
    holding it has no name a qn can carry (an arrow, an `if` block)."""
    if declaration.type not in _CLASS_DECLARATIONS:
        return None
    path: list[str] = []
    node: Node | None = declaration
    while node is not None and node.type != cs.TS_PROGRAM:
        if node.type in _CLASS_PATH_HOLDERS:
            if not (segment := _declared_name(node)):
                return None
            path.append(segment)
        elif node.type not in _PATH_TRANSPARENT:
            return None
        node = node.parent
    return path[::-1]


def _scope_member(
    scope: Node,
    name: str,
    wanted: frozenset[str],
    wrappers: frozenset[str] = _DECLARATION_WRAPPERS,
) -> Node | None:
    # The first declaration of `name` among the scope's own statements.
    stack = list(reversed(scope.named_children))
    while stack:
        node = stack.pop()
        if node.type in wrappers:
            stack.extend(reversed(node.named_children))
        elif node.type in wanted and _declared_name(node) == name:
            return node
    return None


def _declared_name(node: Node) -> str | None:
    # `declare module "x"` names its block with a string literal.
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    if name_node is None:
        return None
    fragment = next(
        (c for c in name_node.named_children if c.type == cs.TS_STRING_FRAGMENT),
        None,
    )
    return safe_decode_text(fragment or name_node)


def _class_declaration_named(root_node: Node, class_name: str) -> Node | None:
    # The first `class_declaration` named `class_name`, in source order.
    stack: list[Node] = [root_node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_CLASS_DECLARATION:
            name_node = current.child_by_field_name(cs.FIELD_NAME)
            if (
                name_node
                and name_node.text
                and safe_decode_text(name_node) == class_name
            ):
                return current
        stack.extend(reversed(current.children))
    return None


def find_return_statements(node: Node, return_nodes: list[Node]) -> None:
    """Every `return` under `node`, in source order. A walk, not a query: a
    query holds one grammar's node ids, and `node` may be of any of the
    three."""
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_RETURN_STATEMENT:
            return_nodes.append(current)
        stack.extend(reversed(current.children))


_CONSTRUCTOR_WRAPPER_TYPES = cs.TS_CAST_WRAPPER_TYPES | {cs.TS_PARENTHESIZED_EXPRESSION}
_NAMED_CONSTRUCTOR_TYPES = frozenset({cs.TS_IDENTIFIER, cs.TS_MEMBER_EXPRESSION})


def constructor_of(new_expr_node: Node) -> Node | None:
    """The constructor a `new` expression names, under any parentheses or casts.

    `new (X)(...)`, `new (X as any)(...)`, `new (X satisfies T)(...)` and
    `new (X!)(...)` all construct `X`, as `new X(...)` does; reading the
    sub-expression as written named nothing (zod's
    `new (Internals as any)(def)`, issue #2874). Unwrapping stops at a name
    or a member path: `new (getCtor())()` or `new (flag ? A : B)()`
    constructs a computed value, so the node is returned as written.
    """
    constructor_node = new_expr_node.child_by_field_name(cs.FIELD_CONSTRUCTOR)
    current = constructor_node
    while current is not None and current.type in _CONSTRUCTOR_WRAPPER_TYPES:
        current = next(
            (c for c in current.named_children if c.type != cs.TS_COMMENT), None
        )
    if current is not None and current.type in _NAMED_CONSTRUCTOR_TYPES:
        return current
    return constructor_node


def extract_constructor_name(new_expr_node: Node) -> str | None:
    if new_expr_node.type != cs.TS_NEW_EXPRESSION:
        return None

    constructor_node = constructor_of(new_expr_node)
    if constructor_node and constructor_node.type == cs.TS_IDENTIFIER:
        constructor_text = constructor_node.text
        if constructor_text:
            return safe_decode_text(constructor_node)

    return None


def construction_at(root: Node, start: int, text: str) -> Node | None:
    # A call name carries a chain's receiver as text that starts where the
    # call does. Finding that span in the file's own tree, rather than
    # parsing the text alone, keeps the scopes around it, so `new Box()`
    # reads the `Box` bound there. Only a receiver that IS the construction,
    # under any parentheses, is returned: `(new Box() || other)` can
    # evaluate to something else.
    text = text.rstrip()
    if not text.lstrip("( \t\r\n").startswith(cs.JS_NEW_KEYWORD):
        return None
    end = start + len(text.encode(cs.ENCODING_UTF8))
    node = root.named_descendant_for_byte_range(start, end)
    if node is None or node.start_byte != start or node.end_byte != end:
        return None
    node = receiver_operand(node)
    return node if node is not None and node.type == cs.TS_NEW_EXPRESSION else None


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


def name_is_body_scoped(func_node: Node) -> bool:
    # A named callback with no binding (a call argument or return value)
    # keeps a name that only its own body can call (issue #2402).
    if func_node.type not in (cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION):
        return False
    name_node = func_node.child_by_field_name(cs.FIELD_NAME)
    if name_node is None:
        return False
    value, holder = _held_value(func_node)
    if holder is None:
        return True
    # When the definition is registered under its binding, that name is
    # reachable outside the body. The internal name is resolved by span.
    if _holds_module_export(holder, value) or named_expression_binding(func_node):
        return False
    return safe_decode_text(name_node) != _stored_under_name(holder, value)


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


def is_object_literal_method(func_node: Node) -> bool:
    # `{delay () {...}}` (getters and setters too): a method written in an
    # object literal, which binds no name in any scope.
    parent = func_node.parent
    if parent is not None and parent.type == cs.TS_PAIR:
        return named_expression_binding(func_node) is not None
    return (
        func_node.type == cs.TS_METHOD_DEFINITION
        and parent is not None
        and parent.type == cs.TS_OBJECT
    )


# Wrappers a TS object literal can sit in without changing which binding holds
# it: `const api = { ... } as const`, `satisfies Api`, `({ ... })`.
_OBJECT_LITERAL_WRAPPERS = frozenset(
    {cs.TS_AS_EXPRESSION, cs.TS_SATISFIES_EXPRESSION, cs.TS_PARENTHESIZED_EXPRESSION}
)


class JsBareBinding(NamedTuple):
    """The source range where a declaration binds a bare name. A parameter
    shadows a function there without naming a known target; a local `require`
    names what the module's import table holds for it. In a file the grammar
    could not read whole, the range may start too late or end too early."""

    start: int
    end: int
    target: str | None
    imported: bool = False
    may_be_cut_off: bool = False


JsBareBindings = dict[str, list[JsBareBinding]]


class JsLocalIntro(NamedTuple):
    """One introduction of a name by a function: the byte span it governs,
    whether the name binds an object literal there whose members are reached
    through it (issue #2763), and where the function owning it starts (its
    literals share one binding)."""

    start: int
    end: int
    object_literal: bool
    owner: int = -1


# A caller's introductions, its own and those of every function around it, by
# name.
JsLocalIntros = dict[str, tuple[JsLocalIntro, ...]]


# The function values an object literal's `pair` member registers as.
_OBJECT_MEMBER_FUNCTIONS = frozenset(
    {cs.TS_ARROW_FUNCTION, cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION}
)


def binds_object_literal(value: Node | None) -> bool:
    """Whether `value` is an object literal (`{ ... }`, also under `as
    const`, `satisfies T` or parentheses) that some member is reached
    through its holder's name from (issue #2763). A `let` written again, or
    a literal whose every member a later key or spread replaces, binds none:
    a call through that name reads no literal's member, and must not reach
    one bound further out (Greptile, PR #3118)."""
    while value is not None and value.type in _OBJECT_LITERAL_WRAPPERS:
        value = value.named_child(0)
    if value is None or value.type != cs.TS_OBJECT:
        return False
    for member in value.named_children:
        func = (
            member.child_by_field_name(cs.FIELD_VALUE)
            if member.type == cs.TS_PAIR
            else member
        )
        if (
            func is not None
            and (
                func.type == cs.TS_METHOD_DEFINITION
                or func.type in _OBJECT_MEMBER_FUNCTIONS
            )
            and object_literal_binding(func) is not None
        ):
            return True
    return False


def object_literal_binding(func_node: Node) -> str | None:
    """The name an object literal holding this function is bound to.

    `const api = { fetchUser() {} }` and `{ build: () => 2 }` assigned to
    `tools` give `api` and `tools`; `export default { run() {} }` gives
    `default` (issue #2763). A nested object, or one that is passed,
    returned or assigned to a property, has no name of its own: None.
    """
    member = func_node
    obj = func_node.parent
    if obj is not None and obj.type == cs.TS_PAIR:
        value = obj.child_by_field_name(cs.FIELD_VALUE)
        if value is None or value.id != func_node.id:
            return None
        member = obj
        obj = obj.parent
    if obj is None or obj.type != cs.TS_OBJECT:
        return None
    if _overridden_later(obj, member):
        return None
    return _object_holder_name(obj, _member_key(member))


def _member_key(member: Node) -> str | None:
    # The key a `pair`, a method or a shorthand (`{ run }`) of an object
    # literal names; a quoted key (`"run": ...`) names what it spells.
    if member.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER:
        return safe_decode_text(member)
    field = cs.FIELD_KEY if member.type == cs.TS_PAIR else cs.FIELD_NAME
    key = member.child_by_field_name(field)
    if key is not None and key.type == cs.TS_STRING:
        key = next(
            (c for c in key.named_children if c.type == cs.TS_STRING_FRAGMENT), key
        )
    return safe_decode_text(key)


def _overridden_later(obj: Node, member: Node) -> bool:
    # Whether a later spread (`...base`), a later member with the same key,
    # or a later computed key (`[k]: ...`) may replace this member's value:
    # the binding's key then holds what is not known here (bot review on
    # PR #3118).
    key = _member_key(member)
    later = False
    for child in obj.named_children:
        if child.id == member.id:
            later = True
        elif later and (
            child.type == cs.TS_SPREAD_ELEMENT
            or (key is not None and _member_key(child) == key)
            or _computed_key(child)
        ):
            return True
    return False


def _computed_key(member: Node) -> bool:
    field = cs.FIELD_KEY if member.type == cs.TS_PAIR else cs.FIELD_NAME
    key = member.child_by_field_name(field)
    return key is not None and key.type == cs.TS_JS_COMPUTED_PROPERTY_NAME


def _object_holder_name(obj: Node, key: str | None) -> str | None:
    # The name the declarator or default export holding an object literal
    # (through any TS wrapper) binds it to; None for any other holder.
    holder = obj.parent
    while holder is not None and holder.type in _OBJECT_LITERAL_WRAPPERS:
        holder = holder.parent
    if holder is None:
        return None
    if holder.type == cs.TS_VARIABLE_DECLARATOR:
        name = holder.child_by_field_name(cs.TS_FIELD_NAME)
        if (
            name is not None
            and name.type == cs.TS_IDENTIFIER
            and (text := safe_decode_text(name))
            and not _written_again(holder, name, key)
        ):
            return text
        return None
    if holder.type == cs.TS_EXPORT_STATEMENT and any(
        child.type == cs.TS_EXPORT_DEFAULT for child in holder.children
    ):
        return cs.TS_EXPORT_DEFAULT
    return None


def _written_again(declarator: Node, identifier: Node, key: str | None) -> bool:
    # Reassigning a `let` or `var` can replace every member. Even a `const`
    # can lose an individual property, through `api.run = ...` or `delete`.
    declaration = declarator.parent
    kind = (
        declaration.child_by_field_name(cs.FIELD_KIND)
        if declaration is not None
        else None
    )
    root = declarator
    while root.parent is not None:
        root = root.parent
    return _file_bindings(root).member_written(
        identifier, key, mutable=kind is None or kind.type != cs.JS_CONST_KEYWORD
    )


# Each caller's introductions ask about the literals around it. Reuse the
# same scope and write indexes for every member of a tree.
_WRITTEN_NAMES_CACHE_SIZE = 8


@lru_cache(maxsize=_WRITTEN_NAMES_CACHE_SIZE)
def _file_bindings(root: Node) -> LocalBindings:
    return LocalBindings(root)


def object_binding_qn(func_node: Node, member_qn: str) -> str | None:
    """The qualified name of the binding an object member is reached through.

    A member registers under the scope its object is written in
    (`<scope>.<key>`, or a duplicate variant of it), and so does the
    object's binding: `const api = { fetchUser() {} }` in module `m` gives
    `m.api` for member `m.fetchUser` (issue #2763).
    """
    binding = object_literal_binding(func_node)
    if binding is None:
        return None
    natural = member_qn.split(cs.DUP_QN_MARKER, 1)[0]
    scope, sep, _key = natural.rpartition(cs.SEPARATOR_DOT)
    return f"{scope}{cs.SEPARATOR_DOT}{binding}" if sep else None


def mark_js_ts_object_binding(
    registry: "FunctionRegistryTrieProtocol",
    props: "PropertyDict",
    qualified_name: str,
    func_node: Node,
) -> None:
    # The binding the member's object is reached through, recorded in the
    # registry and on the node, which carries it to an incremental run's
    # rehydrated registry (the is_object_member pattern).
    binding_qn = object_binding_qn(func_node, qualified_name)
    key = props.get(cs.KEY_NAME)
    if binding_qn is None or not isinstance(key, str):
        return
    props[cs.KEY_OBJECT_BINDING] = binding_qn
    registry.mark_object_binding(qualified_name, binding_qn, key)


def analyze_return_expression(expr_node: Node, method_qn: str) -> str | None:
    match expr_node.type:
        case cs.TS_NEW_EXPRESSION:
            return extract_constructor_name(expr_node)

        case cs.TS_THIS:
            return _extract_class_qn(method_qn)

        case cs.TS_MEMBER_EXPRESSION:
            object_node = expr_node.child_by_field_name(cs.FIELD_OBJECT)
            if not object_node:
                return None

            match object_node.type:
                case cs.TS_THIS:
                    return _extract_class_qn(method_qn)
                case cs.TS_IDENTIFIER:
                    if object_node.text:
                        object_name = safe_decode_text(object_node)
                        qn_parts = method_qn.split(cs.SEPARATOR_DOT)
                        if len(qn_parts) >= 2 and object_name == qn_parts[-2]:
                            return cs.SEPARATOR_DOT.join(qn_parts[:-1])
            return None

        case _:
            return None


_JS_TS_DECLARATION_NAMED = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_CLASS_DECLARATION,
    }
)
# `const cb = function r() {}`: the expression binds `r` inside itself only.
_JS_TS_SELF_NAMED_FUNCTIONS = frozenset(
    {cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION}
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


def js_ts_own_scope_names(func_node: Node) -> frozenset[str]:
    """Every name a function binds itself rather than reads from the
    function around it: a function expression's own name, its parameters,
    its declarations, loop and catch variables, the functions and classes
    it declares, and a plain name it assigns (which may hold another type
    by the time it is read). Nested functions are their own scopes and are
    not entered (issue #3200)."""
    names: set[str] = set()
    if func_node.type in _JS_TS_SELF_NAMED_FUNCTIONS and (
        (name_node := func_node.child_by_field_name(cs.FIELD_NAME)) is not None
        and (own_name := safe_decode_text(name_node))
    ):
        names.add(own_name)
    for field in (cs.FIELD_PARAMETERS, cs.TS_FIELD_PARAMETER):
        if (params := func_node.child_by_field_name(field)) is not None:
            names |= js_ts_pattern_names(params)
    body = func_node.child_by_field_name(cs.FIELD_BODY)
    stack: list[Node] = (
        [c for c in body.named_children if c.named_child_count > 0]
        if body is not None
        else []
    )
    while stack:
        node = stack.pop()
        names |= _js_ts_names_bound_by(node)
        # A nested function binds its own name here, the rest in its scope.
        if node.type not in cs.JS_TS_FUNCTION_NODES:
            stack.extend(c for c in node.named_children if c.named_child_count > 0)
    return frozenset(names)


_NAME_WRITES = frozenset(
    {
        cs.TS_JS_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_UPDATE_EXPRESSION,
        cs.TS_JS_FOR_IN_STATEMENT,
    }
)
# The functions holding the variables of the file being read, nested ones too.
_WRITE_INDEX_CACHE_SIZE = 64


def _written_target(write: Node) -> Node | None:
    if write.type == cs.TS_JS_UPDATE_EXPRESSION:
        return write.child_by_field_name(cs.TS_JS_FIELD_ARGUMENT)
    if (
        write.type == cs.TS_JS_FOR_IN_STATEMENT
        and write.child_by_field_name(cs.FIELD_KIND) is not None
    ):
        return None
    return write.child_by_field_name(cs.FIELD_LEFT)


@lru_cache(maxsize=_WRITE_INDEX_CACHE_SIZE)
def js_ts_writes(owner: Node) -> Mapping[str, tuple[Node, ...]]:
    """The targets that `owner`, a function or a module, and the functions in
    it write each name through after its declaration, in source order."""
    found: defaultdict[str, list[Node]] = defaultdict(list)
    stack = [owner]
    while stack:
        node = stack.pop()
        if node.type in _NAME_WRITES and (target := _written_target(node)) is not None:
            for name in js_ts_pattern_names(target):
                found[name].append(target)
        stack.extend(node.named_children)
    return {
        name: tuple(sorted(targets, key=lambda target: target.start_byte))
        for name, targets in found.items()
    }


def js_ts_assigned_names(func_node: Node) -> frozenset[str]:
    """Every plain name a function assigns in its own body (`r = v`), its
    nested functions not entered (Greptile on #3331)."""
    names: set[str] = set()
    body = func_node.child_by_field_name(cs.FIELD_BODY)
    stack: list[Node] = (
        [c for c in body.named_children if c.named_child_count > 0]
        if body is not None
        else []
    )
    while stack:
        node = stack.pop()
        if node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
            left = node.child_by_field_name(cs.FIELD_LEFT)
            if (
                left is not None
                and left.type == cs.TS_IDENTIFIER
                and (name := safe_decode_text(left))
            ):
                names.add(name)
        if node.type not in cs.JS_TS_FUNCTION_NODES:
            stack.extend(c for c in node.named_children if c.named_child_count > 0)
    return frozenset(names)


# The node types that bind every name of a pattern, and the field holding it.
_JS_TS_PATTERN_FIELDS = {
    cs.TS_VARIABLE_DECLARATOR: cs.FIELD_NAME,
    cs.TS_JS_FOR_IN_STATEMENT: cs.FIELD_LEFT,
    cs.TS_JS_CATCH_CLAUSE: cs.FIELD_PARAMETER,
}


def _js_ts_names_bound_by(node: Node) -> set[str]:
    # The names one node binds in the scope it sits in.
    names: set[str] = set()
    if node.type in _JS_TS_DECLARATION_NAMED:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and (name := safe_decode_text(name_node)):
            names.add(name)
    if (field := _JS_TS_PATTERN_FIELDS.get(node.type)) is not None:
        if (target := node.child_by_field_name(field)) is not None:
            names |= js_ts_pattern_names(target)
    elif node.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
        left = node.child_by_field_name(cs.FIELD_LEFT)
        if (
            left is not None
            and left.type == cs.TS_IDENTIFIER
            and (name := safe_decode_text(left))
        ):
            names.add(name)
    return names
