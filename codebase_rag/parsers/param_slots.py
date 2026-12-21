"""Canonical per-language parameter-slot extraction over tree-sitter ASTs.

Unifies language-specific tree-sitter parameter grammar quirks in one place:
- Python: splats nested inside `typed_parameter`, separators (`*`, `/`).
- Go: multi-name declarations (`a, b int`), type-only slots, variadic `...T`.
- JS/TS: `required_parameter` / `optional_parameter` wrappers, `assignment_pattern`,
  `rest_pattern`, `this_parameter`, single-parameter arrows (`x => x`).
- C/C++: template wrappers, abstract lambda declarators, nested pointer/reference/
  array/function/variadic declarators.
- Java: `spread_parameter` with modifiers + nested `variable_declarator`,
  `receiver_parameter`.
- C#: `params T[] rest` inlined as bare `array_type` + `identifier`, extension
  `this` modifier, default `=` token.
- Rust: `self_parameter`, `self: Box<Self>`, `ref`/`mut`/`&` wrapping patterns,
  foreign `variadic_parameter`, closure bare patterns and anonymous `_`.
- PHP: `variable_name` (`$x`) vs inner `name` (`x`), property promotion, variadic.
- Lua: bare identifiers and trailing `vararg_expression`.
- Scala: curried parameter lists, `repeated_parameter_type`, `default_value`.
- Dart: `optional_formal_parameters` flattening, sibling `=`/`:` defaults,
  initialising formals (`this.x` / `super.x`), pre-name type slicing.

Each downstream consumer (`parameter_nodes`, `positional_params`, `type_facts`,
`parsers/utils`, `csharp/utils`) projects the exact view it needs from `ParamSlot`.
"""

from collections.abc import Callable, Iterator
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..language_spec import decode_node_text


class ParamSlot(NamedTuple):
    """One formal parameter slot in declaration order."""

    raw_node: Node
    name_node: Node | None = None
    pattern_node: Node | None = None
    type_node: Node | None = None
    type_text: str | None = None
    is_variadic: bool = False
    has_default: bool = False
    is_optional: bool = False
    is_receiver: bool = False
    is_unreadable: bool = False


def _node_text(node: Node | None) -> str | None:
    if node is None or (raw := node.text) is None:
        return None
    return decode_node_text(raw)


def first_named_child(node: Node, node_type: str) -> Node | None:
    return next((c for c in node.named_children if c.type == node_type), None)


def has_anonymous_token(node: Node, token: str) -> bool:
    return any(not c.is_named and c.type == token for c in node.children)


def is_comment_node(node: Node) -> bool:
    return cs.AST_FP_COMMENT_SUBSTRING in node.type


def _param_list(
    func_node: Node, list_type: str | None, require_list_type: bool
) -> Node | None:
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return None
    if require_list_type and list_type is not None and params.type != list_type:
        return None
    return params


# --- Python ------------------------------------------------------------------

_PY_SEPARATORS = frozenset({cs.TS_PY_KEYWORD_SEPARATOR, cs.TS_PY_POSITIONAL_SEPARATOR})
_PY_NAMED_PARAMETER_TYPES = frozenset(
    {
        cs.TS_PY_IDENTIFIER,
        cs.TS_PY_TYPED_PARAMETER,
        cs.TS_PY_DEFAULT_PARAMETER,
        cs.TS_PY_TYPED_DEFAULT_PARAMETER,
        cs.TS_PY_LIST_SPLAT_PATTERN,
        cs.TS_PY_DICTIONARY_SPLAT_PATTERN,
    }
)
_PY_TYPED_TYPES = frozenset(
    {cs.TS_PY_TYPED_PARAMETER, cs.TS_PY_TYPED_DEFAULT_PARAMETER}
)
_PY_VARIADIC_TYPES = frozenset(
    {cs.TS_PY_LIST_SPLAT_PATTERN, cs.TS_PY_DICTIONARY_SPLAT_PATTERN}
)
_PY_DEFAULTED_TYPES = frozenset(
    {cs.TS_PY_DEFAULT_PARAMETER, cs.TS_PY_TYPED_DEFAULT_PARAMETER}
)


def _py_binding(param: Node) -> tuple[Node | None, bool]:
    # `(identifier node, is_variadic)`: `*args: int` parses as
    # `typed_parameter(list_splat_pattern, type)`, so the splat sits one level
    # down; the variadic flag comes from the node carrying the star.
    if param.type == cs.TS_PY_IDENTIFIER:
        return param, False
    if param.type in _PY_VARIADIC_TYPES:
        return first_named_child(param, cs.TS_PY_IDENTIFIER), True
    if (name := param.child_by_field_name(cs.TS_FIELD_NAME)) is not None:
        return name, False
    # `typed_parameter` has no `name` field: its first named child is the
    # binding, which may itself be a splat pattern.
    inner = next(iter(param.named_children), None)
    if inner is not None and inner.type in _PY_VARIADIC_TYPES:
        return _py_binding(inner)
    return next(
        (c for c in param.children if c.type == cs.TS_PY_IDENTIFIER), None
    ), False


def python_param_slots(func_node: Node) -> list[ParamSlot] | None:
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return None
    slots: list[ParamSlot] = []
    for child in params.named_children:
        if child.type in _PY_SEPARATORS:
            continue
        if child.type not in _PY_NAMED_PARAMETER_TYPES:
            slots.append(ParamSlot(raw_node=child, is_unreadable=True))
            continue
        name_node, is_variadic = _py_binding(child)
        type_node = (
            child.child_by_field_name(cs.TS_FIELD_TYPE)
            if child.type in _PY_TYPED_TYPES
            else None
        )
        slots.append(
            ParamSlot(
                raw_node=child,
                name_node=name_node,
                pattern_node=name_node,
                type_node=type_node,
                is_variadic=is_variadic,
                has_default=child.type in _PY_DEFAULTED_TYPES,
            )
        )
    return slots


# --- Go ----------------------------------------------------------------------


def go_param_slots(
    func_node: Node, *, require_list_type: bool = False
) -> list[ParamSlot] | None:
    params = _param_list(func_node, cs.TS_GO_PARAMETER_LIST, require_list_type)
    if params is None:
        return None
    slots: list[ParamSlot] = []
    for decl in params.named_children:
        if is_comment_node(decl):
            continue
        if decl.type == cs.TS_GO_PARAMETER_DECLARATION:
            type_node = decl.child_by_field_name(cs.FIELD_TYPE)
            idents = [c for c in decl.children if c.type == cs.TS_IDENTIFIER]
            if not idents:
                slots.append(ParamSlot(raw_node=decl, type_node=type_node))
            else:
                slots.extend(
                    ParamSlot(
                        raw_node=decl,
                        name_node=ident,
                        pattern_node=ident,
                        type_node=type_node,
                    )
                    for ident in idents
                )
        elif decl.type == cs.TS_GO_VARIADIC_PARAMETER_DECLARATION:
            type_node = decl.child_by_field_name(cs.FIELD_TYPE)
            ident = next((c for c in decl.children if c.type == cs.TS_IDENTIFIER), None)
            slots.append(
                ParamSlot(
                    raw_node=decl,
                    name_node=ident,
                    pattern_node=ident,
                    type_node=type_node,
                    is_variadic=True,
                )
            )
        else:
            slots.append(ParamSlot(raw_node=decl, is_unreadable=True))
    return slots


# --- JavaScript / TypeScript -------------------------------------------------

_JS_TS_UNBOUND_PATTERNS = frozenset({cs.TS_OBJECT_PATTERN, cs.TS_ARRAY_PATTERN})


def _js_ts_slot_from_node(
    node: Node,
    *,
    raw_node: Node,
    type_node: Node | None = None,
    has_default: bool = False,
    is_optional: bool = False,
) -> ParamSlot:
    node_type = node.type
    if node_type in cs.JS_TS_TYPED_PARAMETER_TYPES:
        return _js_ts_typed_slot(
            node, raw_node=raw_node, has_default=has_default, is_optional=is_optional
        )
    name_node: Node | None = None
    pattern_node: Node | None = node
    is_variadic = is_receiver = is_unreadable = False
    if node_type == cs.TS_IDENTIFIER:
        name_node = node
    elif node_type == cs.TS_THIS_PARAMETER:
        is_receiver = True
    elif node_type == cs.TS_ASSIGNMENT_PATTERN:
        pattern_node = node.child_by_field_name(cs.TS_FIELD_LEFT)
        if pattern_node is not None and pattern_node.type == cs.TS_IDENTIFIER:
            name_node = pattern_node
        has_default = True
    elif node_type == cs.TS_REST_PATTERN:
        name_node = first_named_child(node, cs.TS_IDENTIFIER)
        pattern_node = node.named_children[0] if node.named_children else None
        is_variadic = True
    elif node_type not in _JS_TS_UNBOUND_PATTERNS:
        is_unreadable = True
    return ParamSlot(
        raw_node=raw_node,
        name_node=name_node,
        pattern_node=pattern_node,
        type_node=type_node,
        is_variadic=is_variadic,
        has_default=has_default,
        is_optional=is_optional,
        is_receiver=is_receiver,
        is_unreadable=is_unreadable,
    )


def _js_ts_typed_slot(
    node: Node,
    *,
    raw_node: Node,
    has_default: bool,
    is_optional: bool,
) -> ParamSlot:
    ann = node.child_by_field_name(cs.FIELD_TYPE)
    opt = is_optional or node.type == cs.TS_OPTIONAL_PARAMETER
    defaulted = has_default or node.child_by_field_name(cs.FIELD_VALUE) is not None
    pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
    if pattern is None:
        return ParamSlot(
            raw_node=raw_node,
            type_node=ann,
            has_default=defaulted,
            is_optional=opt,
        )
    return _js_ts_slot_from_node(
        pattern,
        raw_node=raw_node,
        type_node=ann,
        has_default=defaulted,
        is_optional=opt,
    )


def _js_ts_single_param_slot(
    func_node: Node, *, include_non_ident: bool
) -> list[ParamSlot] | None:
    single = func_node.child_by_field_name(cs.TS_FIELD_PARAMETER)
    if single is None:
        return None
    if single.type == cs.TS_IDENTIFIER:
        return [ParamSlot(raw_node=single, name_node=single, pattern_node=single)]
    if include_non_ident:
        return [ParamSlot(raw_node=single, pattern_node=single)]
    return []


def js_ts_param_slots(
    func_node: Node,
    *,
    require_list_type: bool = False,
    include_single_param: bool = True,
    include_non_ident_single: bool = False,
    include_comments: bool = False,
) -> list[ParamSlot] | None:
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return (
            _js_ts_single_param_slot(
                func_node, include_non_ident=include_non_ident_single
            )
            if include_single_param
            else None
        )
    if require_list_type and params.type != cs.TS_JS_FORMAL_PARAMETERS:
        return None
    slots: list[ParamSlot] = []
    for child in params.named_children:
        if is_comment_node(child):
            if include_comments:
                slots.append(
                    ParamSlot(raw_node=child, pattern_node=child, is_unreadable=True)
                )
            continue
        slots.append(_js_ts_slot_from_node(child, raw_node=child))
    return slots


# --- C / C++ -----------------------------------------------------------------

_C_FAMILY_DEFINITIONS = frozenset(
    {cs.CppNodeType.FUNCTION_DEFINITION, cs.TS_CPP_DECLARATION}
)
_C_FAMILY_NAME_NODES = frozenset(
    {cs.CppNodeType.IDENTIFIER, cs.CppNodeType.FIELD_IDENTIFIER}
)


def _first_descendant(node: Node, node_type: str) -> Node | None:
    # Pre-order, so the OUTERMOST function_declarator wins over one nested in
    # a function-pointer parameter.
    if node.type == node_type:
        return node
    for child in node.children:
        found = _first_descendant(child, node_type)
        if found is not None:
            return found
    return None


def c_family_parameter_list(
    func_node: Node,
    *,
    unwrap_template: bool = True,
    allow_abstract: bool = True,
) -> Node | None:
    node = func_node
    if unwrap_template and node.type == cs.TS_CPP_TEMPLATE_DECLARATION:
        # `template<...> void f(...)`: the definition is the wrapped child.
        node = next(
            (c for c in node.named_children if c.type in _C_FAMILY_DEFINITIONS), node
        )
    declarator = node.child_by_field_name(cs.FIELD_DECLARATOR)
    if declarator is None:
        return None
    if allow_abstract and declarator.type == cs.TS_CPP_ABSTRACT_FUNCTION_DECLARATOR:
        # A lambda's declarator carries the list directly.
        return declarator.child_by_field_name(cs.KEY_PARAMETERS)
    function_declarator = _first_descendant(
        declarator, cs.CppNodeType.FUNCTION_DECLARATOR
    )
    if function_declarator is None:
        return None
    return function_declarator.child_by_field_name(cs.KEY_PARAMETERS)


def c_family_declarator_name_node(
    declarator: Node | None, *, include_bare_ident_child: bool = True
) -> Node | None:
    """Unwrap pointer/reference/parenthesized/array/function/variadic
    declarators down to the bound identifier node."""
    current = declarator
    while current is not None:
        if current.type in _C_FAMILY_NAME_NODES:
            return current
        if (inner := current.child_by_field_name(cs.FIELD_DECLARATOR)) is not None:
            current = inner
            continue
        current = next(
            (
                child
                for child in current.children
                if child.is_named
                and (
                    cs.CPP_DECLARATOR_SUFFIX in child.type
                    or (include_bare_ident_child and child.type in _C_FAMILY_NAME_NODES)
                )
            ),
            None,
        )
    return None


def c_cpp_param_slots(
    func_node: Node,
    *,
    unwrap_template: bool = True,
    allow_abstract: bool = True,
    include_bare_ident_child: bool = True,
) -> list[ParamSlot] | None:
    params = c_family_parameter_list(
        func_node, unwrap_template=unwrap_template, allow_abstract=allow_abstract
    )
    if params is None:
        return None
    slots: list[ParamSlot] = []
    for decl in params.named_children:
        if decl.type == cs.CppNodeType.VARIADIC_PARAMETER:
            slots.append(ParamSlot(raw_node=decl, is_variadic=True))
        elif decl.type in cs.CPP_PARAMETER_DECLARATION_TYPES:
            name_node = c_family_declarator_name_node(
                decl.child_by_field_name(cs.FIELD_DECLARATOR),
                include_bare_ident_child=include_bare_ident_child,
            )
            slots.append(
                ParamSlot(
                    raw_node=decl,
                    name_node=name_node,
                    pattern_node=name_node,
                    type_node=decl.child_by_field_name(cs.FIELD_TYPE),
                    is_variadic=decl.type
                    == cs.CppNodeType.VARIADIC_PARAMETER_DECLARATION,
                    has_default=decl.type
                    == cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION,
                )
            )
    return slots


# --- Java --------------------------------------------------------------------

_JAVA_NOT_ELEMENT_TYPES = frozenset({cs.TS_MODIFIERS, cs.TS_VARIABLE_DECLARATOR})


def _java_spread_slot(child: Node) -> ParamSlot:
    # `final String... xs` / `@NonNull T... ys`: the first named child
    # is `modifiers`, not the element type.
    element = next(
        (c for c in child.named_children if c.type not in _JAVA_NOT_ELEMENT_TYPES),
        None,
    )
    declarator = first_named_child(child, cs.TS_VARIABLE_DECLARATOR)
    name_node = (
        declarator.child_by_field_name(cs.FIELD_NAME)
        if declarator is not None
        else None
    )
    return ParamSlot(
        raw_node=child,
        name_node=name_node,
        pattern_node=name_node,
        type_node=element,
        is_variadic=True,
    )


def java_param_slots(
    func_node: Node, *, require_list_type: bool = False
) -> list[ParamSlot] | None:
    params = _param_list(func_node, cs.TS_FORMAL_PARAMETERS, require_list_type)
    if params is None:
        return None
    slots: list[ParamSlot] = []
    for child in params.named_children:
        if is_comment_node(child):
            continue
        if child.type == cs.TS_FORMAL_PARAMETER:
            name_node = child.child_by_field_name(cs.FIELD_NAME)
            slots.append(
                ParamSlot(
                    raw_node=child,
                    name_node=name_node,
                    pattern_node=name_node,
                    type_node=child.child_by_field_name(cs.FIELD_TYPE),
                )
            )
        elif child.type == cs.TS_SPREAD_PARAMETER:
            slots.append(_java_spread_slot(child))
        elif child.type == "receiver_parameter":
            slots.append(ParamSlot(raw_node=child, is_receiver=True))
        else:
            slots.append(ParamSlot(raw_node=child, is_unreadable=True))
    return slots


# --- C# ----------------------------------------------------------------------


def _csharp_is_extension_this(param: Node) -> bool:
    return any(
        child.type == cs.TS_CSHARP_MODIFIER and _node_text(child) == cs.TS_CSHARP_THIS
        for child in param.children
    )


def csharp_param_slots(
    func_node: Node, *, require_list_type: bool = False
) -> list[ParamSlot] | None:
    params = _param_list(func_node, cs.TS_CSHARP_PARAMETER_LIST, require_list_type)
    if params is None:
        return None
    children = [c for c in params.named_children if not is_comment_node(c)]
    slots: list[ParamSlot] = []
    index = 0
    while index < len(children):
        child = children[index]
        if child.type == cs.TS_CSHARP_PARAMETER:
            name_node = child.child_by_field_name(cs.FIELD_NAME)
            slots.append(
                ParamSlot(
                    raw_node=child,
                    name_node=name_node,
                    pattern_node=name_node,
                    type_node=child.child_by_field_name(cs.FIELD_TYPE),
                    has_default=has_anonymous_token(child, cs.CHAR_EQUALS),
                    is_receiver=_csharp_is_extension_this(child),
                )
            )
            index += 1
        elif child.type == cs.TS_CSHARP_ARRAY_TYPE:
            # `params T[] rest` is not wrapped in a `parameter`: the grammar
            # inlines a bare `array_type` followed by a bare `identifier`.
            ident: Node | None = None
            if (
                index + 1 < len(children)
                and children[index + 1].type == cs.TS_IDENTIFIER
            ):
                ident = children[index + 1]
                index += 2
            else:
                index += 1
            slots.append(
                ParamSlot(
                    raw_node=child,
                    name_node=ident,
                    pattern_node=ident,
                    type_node=child,
                    is_variadic=True,
                )
            )
        else:
            slots.append(ParamSlot(raw_node=child, is_unreadable=True))
            index += 1
    return slots


# --- Rust --------------------------------------------------------------------

_RUST_WRAPPING_PATTERNS = frozenset(
    {cs.TS_RS_REFERENCE_PATTERN, cs.TS_RS_REF_PATTERN, cs.TS_RS_MUT_PATTERN}
)


def unwrap_rust_pattern(pattern: Node | None) -> Node | None:
    """Unwrap `&x`, `&mut x`, `ref x` and `mut x` to the inner pattern."""
    while pattern is not None and pattern.type in _RUST_WRAPPING_PATTERNS:
        pattern = next(
            (c for c in pattern.named_children if c.type != cs.TS_RS_MUTABLE_SPECIFIER),
            None,
        )
    return pattern


def _rust_pattern_slot(
    raw_node: Node, pattern: Node | None, type_node: Node | None = None
) -> ParamSlot:
    unwrapped = unwrap_rust_pattern(pattern)
    name_node = (
        unwrapped
        if unwrapped is not None and unwrapped.type == cs.TS_IDENTIFIER
        else None
    )
    return ParamSlot(
        raw_node=raw_node,
        name_node=name_node,
        pattern_node=unwrapped,
        type_node=type_node,
    )


def _rust_slot(param: Node, *, is_closure: bool) -> ParamSlot | None:
    if not param.is_named:
        return (
            ParamSlot(raw_node=param, pattern_node=param)
            if param.type == cs.CHAR_UNDERSCORE
            else None
        )
    if is_comment_node(param) or param.type == cs.TS_RS_ATTRIBUTE_ITEM:
        return None
    if param.type == cs.TS_RS_SELF_PARAMETER:
        return ParamSlot(raw_node=param, pattern_node=param, is_receiver=True)
    if param.type == cs.TS_RS_PARAMETER:
        pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN)
        type_node = param.child_by_field_name(cs.FIELD_TYPE)
        if pattern is not None and pattern.type == cs.TS_RS_SELF:
            return ParamSlot(
                raw_node=param,
                pattern_node=pattern,
                type_node=type_node,
                is_receiver=True,
            )
        return _rust_pattern_slot(param, pattern, type_node)
    if param.type == "variadic_parameter":
        return ParamSlot(raw_node=param, is_variadic=True)
    if is_closure:
        return _rust_pattern_slot(param, param)
    return ParamSlot(raw_node=param, is_unreadable=True)


def rust_param_slots(
    func_node: Node, *, require_list_type: bool = False
) -> list[ParamSlot] | None:
    params = _param_list(func_node, "parameters", require_list_type)
    if params is None:
        return None
    is_closure = params.type != "parameters"
    slots: list[ParamSlot] = []
    # `children`, not `named_children`: a closure's `_` is an anonymous token.
    for child in params.children:
        if (slot := _rust_slot(child, is_closure=is_closure)) is not None:
            slots.append(slot)
    return slots


# --- PHP ---------------------------------------------------------------------

_PHP_NAMED_PARAMETERS = frozenset(
    {
        cs.TS_PHP_SIMPLE_PARAMETER,
        cs.TS_PHP_PROPERTY_PROMOTION_PARAMETER,
        cs.TS_PHP_VARIADIC_PARAMETER,
    }
)


def php_param_slots(
    func_node: Node,
    *,
    require_list_type: bool = False,
    include_comments: bool = False,
) -> list[ParamSlot] | None:
    params = _param_list(func_node, cs.TS_FORMAL_PARAMETERS, require_list_type)
    if params is None:
        return None
    slots: list[ParamSlot] = []
    for param in params.named_children:
        if is_comment_node(param):
            if include_comments:
                slots.append(ParamSlot(raw_node=param, is_unreadable=True))
            continue
        if param.type not in _PHP_NAMED_PARAMETERS:
            slots.append(ParamSlot(raw_node=param, is_unreadable=True))
            continue
        variable = param.child_by_field_name(cs.FIELD_NAME)
        bare = (
            first_named_child(variable, cs.TS_PHP_NAME)
            if variable is not None
            else None
        )
        slots.append(
            ParamSlot(
                raw_node=param,
                name_node=bare,
                pattern_node=variable,
                type_node=param.child_by_field_name(cs.FIELD_TYPE),
                is_variadic=param.type == cs.TS_PHP_VARIADIC_PARAMETER,
                has_default=param.child_by_field_name(cs.TS_PHP_FIELD_DEFAULT_VALUE)
                is not None,
            )
        )
    return slots


# --- Lua ---------------------------------------------------------------------


def lua_param_slots(func_node: Node) -> list[ParamSlot] | None:
    params = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return None
    slots: list[ParamSlot] = []
    for param in params.named_children:
        if param.type == cs.TS_LUA_IDENTIFIER:
            slots.append(ParamSlot(raw_node=param, name_node=param, pattern_node=param))
        elif param.type == cs.TS_LUA_VARARG_EXPRESSION:
            slots.append(ParamSlot(raw_node=param, is_variadic=True))
    return slots


# --- Scala -------------------------------------------------------------------


def scala_param_slots(
    func_node: Node, *, all_lists: bool = True
) -> list[ParamSlot] | None:
    if all_lists:
        plists = [c for c in func_node.named_children if c.type == "parameters"]
    else:
        first = func_node.child_by_field_name(cs.FIELD_PARAMETERS)
        if first is None:
            return None
        plists = [first]
    slots: list[ParamSlot] = []
    for plist in plists:
        for param in plist.named_children:
            if param.type != cs.TS_SCALA_PARAMETER:
                continue
            type_node = param.child_by_field_name(cs.FIELD_TYPE)
            name_node = param.child_by_field_name(cs.FIELD_NAME)
            slots.append(
                ParamSlot(
                    raw_node=param,
                    name_node=name_node,
                    pattern_node=name_node,
                    type_node=type_node,
                    is_variadic=type_node is not None
                    and type_node.type == cs.TS_SCALA_REPEATED_PARAMETER_TYPE,
                    has_default=param.child_by_field_name("default_value") is not None,
                )
            )
    return slots


# --- Dart --------------------------------------------------------------------

_DART_INITIALISING_FORMALS = ("constructor_param", "super_formal_parameter")
# `{int b = 1}` and the older, still legal `{int b: 1}`.
_DART_DEFAULT_SEPARATORS = frozenset({cs.CHAR_EQUALS, cs.CHAR_COLON})


def _dart_non_field_name(param: Node) -> Node | None:
    # `this.x` / `super.x`: the name is the field's, inside the initialiser.
    for initialiser_type in _DART_INITIALISING_FORMALS:
        initialiser = first_named_child(param, initialiser_type)
        if initialiser is not None:
            return next(
                (
                    c
                    for c in reversed(initialiser.children)
                    if c.type == cs.TS_DART_IDENTIFIER
                ),
                None,
            )
    # An old-style function-typed parameter (`void cb(int i)`) has no `name`
    # field: the identifier before its own parameter list is the name.
    return first_named_child(param, cs.TS_DART_IDENTIFIER)


def _dart_type_text(param: Node, name_node: Node) -> str | None:
    # The type is not a field: it is what precedes the name, minus any
    # annotation (`@Deprecated('x')`) and any `final` / `covariant` keyword.
    kept = [
        c
        for c in param.children
        if c.end_byte <= name_node.start_byte
        and c.type != cs.TS_DART_ANNOTATION
        and _node_text(c) not in cs.DART_PARAMETER_MODIFIERS
    ]
    if not kept or param.text is None:
        return None
    raw = param.text[
        kept[0].start_byte - param.start_byte : kept[-1].end_byte - param.start_byte
    ]
    return " ".join(raw.decode(cs.ENCODING_UTF8, errors="replace").split()) or None


def _dart_slot(param: Node) -> ParamSlot:
    following = param.next_sibling
    has_default = following is not None and following.type in _DART_DEFAULT_SEPARATORS
    direct_name = param.child_by_field_name(cs.TS_FIELD_NAME)
    if direct_name is not None:
        return ParamSlot(
            raw_node=param,
            name_node=direct_name,
            pattern_node=direct_name,
            type_text=_dart_type_text(param, direct_name),
            has_default=has_default,
        )
    return ParamSlot(
        raw_node=param,
        name_node=_dart_non_field_name(param),
        pattern_node=None,
        has_default=has_default,
    )


def dart_param_slots(func_node: Node) -> list[ParamSlot] | None:
    plist = first_named_child(func_node, cs.TS_DART_FORMAL_PARAMETER_LIST)
    if plist is None:
        return None
    slots: list[ParamSlot] = []
    for entry in plist.named_children:
        if entry.type == cs.TS_DART_FORMAL_PARAMETER:
            slots.append(_dart_slot(entry))
        elif entry.type == cs.TS_DART_OPTIONAL_FORMAL_PARAMETERS:
            slots.extend(
                _dart_slot(inner)
                for inner in entry.named_children
                if inner.type == cs.TS_DART_FORMAL_PARAMETER
            )
    return slots


# --- Dispatcher --------------------------------------------------------------

_SLOT_EXTRACTORS: dict[
    cs.SupportedLanguage, Callable[[Node], list[ParamSlot] | None]
] = {
    cs.SupportedLanguage.PYTHON: python_param_slots,
    cs.SupportedLanguage.GO: go_param_slots,
    cs.SupportedLanguage.JS: js_ts_param_slots,
    cs.SupportedLanguage.TS: js_ts_param_slots,
    cs.SupportedLanguage.TSX: js_ts_param_slots,
    cs.SupportedLanguage.C: c_cpp_param_slots,
    cs.SupportedLanguage.CPP: c_cpp_param_slots,
    cs.SupportedLanguage.JAVA: java_param_slots,
    cs.SupportedLanguage.CSHARP: csharp_param_slots,
    cs.SupportedLanguage.RUST: rust_param_slots,
    cs.SupportedLanguage.PHP: php_param_slots,
    cs.SupportedLanguage.LUA: lua_param_slots,
    cs.SupportedLanguage.SCALA: scala_param_slots,
    cs.SupportedLanguage.DART: dart_param_slots,
}


def param_slots(
    func_node: Node, language: cs.SupportedLanguage | None
) -> list[ParamSlot] | None:
    """Canonical parameter slots for `func_node`, or None if no parameter list."""
    extractor = _SLOT_EXTRACTORS.get(language) if language is not None else None
    return extractor(func_node) if extractor is not None else None


def iter_param_slots(
    func_node: Node, language: cs.SupportedLanguage | None
) -> Iterator[ParamSlot]:
    """Iterate canonical parameter slots in declaration order."""
    if (slots := param_slots(func_node, language)) is not None:
        yield from slots
