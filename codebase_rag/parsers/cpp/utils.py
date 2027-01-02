import re
from collections.abc import Iterator

from tree_sitter import Node

from ... import constants as cs
from ..utils import (
    safe_decode_text,
    safe_decode_with_fallback,
    strip_angle_type_arguments,
)


def convert_operator_symbol_to_name(symbol: str) -> str:
    return cs.CPP_OPERATOR_SYMBOL_MAP.get(
        symbol,
        f"{cs.OPERATOR_PREFIX}{cs.CHAR_UNDERSCORE}{symbol.replace(cs.CHAR_SPACE, cs.CHAR_UNDERSCORE)}",
    )


def cpp_include_spec(include_node: Node) -> tuple[str, bool] | None:
    """(include path, is a system include) from a `preproc_include`, or None.

    The LAST string child wins, as it always did; a quoted path is stripped
    of its quotes and an angle-bracket path of its brackets.
    """
    spec: tuple[str, bool] | None = None
    for child in include_node.children:
        if child.type == cs.TS_STRING_LITERAL:
            spec = (safe_decode_with_fallback(child).strip('"'), False)
        elif child.type == cs.TS_SYSTEM_LIB_STRING:
            spec = (safe_decode_with_fallback(child).strip("<>"), True)
    return spec if spec is not None and spec[0] else None


def cpp_include_local_name(include_path: str) -> str:
    """The name an include binds locally: the header's stem for `.h`/`.hpp`,
    the bare last path segment otherwise (`<vector>`).

    Shared by the tree-sitter include parser and the libclang frontend, whose
    IMPORTS edges for one `#include` must carry the same alias to MERGE into
    one edge (issue #2944).
    """
    header_name = include_path.rsplit(cs.SEPARATOR_SLASH, maxsplit=1)[-1]
    if header_name.endswith(cs.EXT_H) or header_name.endswith(cs.EXT_HPP):
        return header_name.split(cs.SEPARATOR_DOT)[0]
    return header_name


def build_qualified_name(node: Node, module_qn: str, name: str) -> str:
    module_parts = module_qn.split(cs.SEPARATOR_DOT)

    is_module_file = len(module_parts) >= 3 and (
        bool(cs.CPP_MODULE_PATH_MARKERS & set(module_parts))
        or any(part.endswith(cs.CPP_MODULE_EXTENSIONS) for part in module_parts)
    )

    if is_module_file:
        project_name = module_parts[0]
        filename = module_parts[-1]

        return cs.SEPARATOR_DOT.join([project_name, filename, name])

    path_parts = extract_namespace_path(node)

    if path_parts:
        return cs.SEPARATOR_DOT.join([module_qn, *path_parts, name])
    return cs.SEPARATOR_DOT.join([module_qn, name])


def anonymous_typedef_name(node: Node) -> str | None:
    """The first direct alias for a tagless definition, as in
    `typedef struct { ... } *pointer, value;`. A pointer, array or function
    declarator names a different type.
    """
    if (
        (parent := node.parent) is None
        or parent.type != cs.CppNodeType.TYPE_DEFINITION
        or node.child_by_field_name(cs.FIELD_BODY) is None
        or node.child_by_field_name(cs.FIELD_NAME) is not None
        or node != parent.child_by_field_name(cs.FIELD_TYPE)
    ):
        return None
    for declarator in parent.children_by_field_name(cs.FIELD_DECLARATOR):
        if declarator.type == cs.TS_TYPE_IDENTIFIER and declarator.text:
            return safe_decode_text(declarator)
    return None


def type_name_text(name_node: Node) -> str | None:
    """The single-line name a class's `name` node spells (issue #2434).

    A specialization is named by a `template_type` (`Box<T*, int>`) whose
    raw text keeps the source's line breaks, indentation and comments, so a
    reformat renamed the node. It is rendered from its tokens instead: one
    space after each comma, between two words the source kept apart, and
    between two tokens that written together would lex as others
    (`a + ++b` is not `a+++b`, which reads `a++ + b`), none elsewhere. A `.`
    in the arguments (`decltype(x.data())`, `Ts...`) would read as a
    qualified-name separator, so it becomes CPP_TEMPLATE_ARG_DOT. A plain
    identifier is its own text.
    """
    if name_node.child_count == 0:
        return safe_decode_text(name_node)
    parts: list[str] = []
    previous: Node | None = None
    for token in _name_tokens(name_node):
        text = _token_text(token)
        if not text:
            continue
        if previous is not None and _keeps_apart(previous, parts[-1], token, text):
            parts.append(cs.CHAR_SPACE)
        parts.append(text)
        previous = token
    name = "".join(parts)
    return name.replace(cs.SEPARATOR_DOT, cs.CPP_TEMPLATE_ARG_DOT) or None


def _keeps_apart(previous: Node, previous_text: str, token: Node, text: str) -> bool:
    if previous_text == cs.CHAR_COMMA:
        return True
    if _is_word_char(previous_text[-1]) and _is_word_char(text[0]):
        return token.start_byte > previous.end_byte
    if _joins_template_lists(previous, token, text):
        return False
    # Maximal munch: written together, the two would lex as other tokens
    # (review of PR 3356).
    return _spells_punctuator(previous_text, text) or _continues_pp_number(
        previous, previous_text, text
    )


def _joins_template_lists(previous: Node, token: Node, text: str) -> bool:
    # Two template-list delimiters (`A<B<C>>` closes two lists however the
    # source spaced it), or a list's `<` before a leading `::` (`A<::T>`),
    # read as written. Any other `>` or `<` is an operator and is kept apart.
    return _is_template_delimiter(previous) and (
        _is_template_delimiter(token) or text == cs.SEPARATOR_DOUBLE_COLON
    )


def _is_template_delimiter(token: Node) -> bool:
    parent = token.parent
    return (
        token.type in cs.CPP_TEMPLATE_LIST_DELIMITERS
        and parent is not None
        and parent.type in cs.CPP_TEMPLATE_LIST_TYPES
    )


def _spells_punctuator(left: str, right: str) -> bool:
    # An end of `left` and a start of `right` spell a multi-character
    # punctuator or comment opener (`+` `++`, `<=` `>`), or `right` begins
    # its rest (`.` `.` before a third `.`).
    return any(
        left.endswith(punctuator[:cut])
        and (right.startswith(punctuator[cut:]) or punctuator[cut:].startswith(right))
        for punctuator in cs.CPP_MULTI_CHAR_PUNCTUATORS
        for cut in range(1, len(punctuator))
    )


def _continues_pp_number(previous: Node, previous_text: str, text: str) -> bool:
    # `0x1E` then `+1` would lex as the one preprocessing number `0x1E+1`.
    return (
        previous.type in cs.CPP_PP_NUMBER_TOKEN_TYPES
        and previous_text[-1] in cs.CPP_PP_NUMBER_EXPONENTS
        and text[0] in cs.CPP_PP_NUMBER_SIGNS
    )


def _token_text(token: Node) -> str:
    raw = safe_decode_text(token) or ""
    if token.type in cs.CPP_LITERAL_ARGUMENT_TYPES:
        # Its spaces are part of the argument's value; only a line break or
        # tab is escaped, to keep the name on one line. A raw literal's own
        # backslashes are escaped first, so `R"(a\nb)"` and a raw literal
        # holding a real line break stay two names.
        if token.type == cs.TS_CPP_RAW_STRING_LITERAL:
            # A CRLF checkout's line break is the same one new-line as an LF
            # checkout's (translation phase 1), so both give one name.
            raw = raw.replace("\r\n", "\n").replace("\\", "\\\\")
        # A dot leader the literal already holds is written as its escape, so
        # it never reads as a `.` that CPP_TEMPLATE_ARG_DOT stands in for.
        raw = raw.replace(cs.CPP_TEMPLATE_ARG_DOT, "\\u2024")
        return raw.translate(_LITERAL_LINE_ESCAPES)
    return cs.CHAR_SPACE.join(raw.split())


_LITERAL_LINE_ESCAPES = str.maketrans(cs.CPP_LITERAL_LINE_ESCAPES)


def _name_tokens(node: Node) -> Iterator[Node]:
    # The leaves under `node` in source order, comments left out; a literal
    # argument is one token, kept whole.
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_COMMENT:
            continue
        if current.child_count == 0 or current.type in cs.CPP_LITERAL_ARGUMENT_TYPES:
            yield current
        else:
            stack.extend(reversed(current.children))


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == cs.CHAR_UNDERSCORE


def extract_namespace_path(node: Node) -> list[str]:
    """Names of the namespace blocks enclosing *node*, outermost first.

    C++17 nested syntax (`namespace a::b {`) parses as ONE namespace node
    named `a::b`; split it so both spellings of the same namespaces yield
    identical qn segments (`a.b`), matching classic nesting and the libclang
    frontend's nested cursors.
    """
    path_parts: list[str] = []
    current = node.parent

    while current and current.type != cs.CppNodeType.TRANSLATION_UNIT:
        if current.type == cs.CppNodeType.NAMESPACE_DEFINITION and (
            namespace_name := _namespace_name(current)
        ):
            path_parts.extend(reversed(namespace_name.split(cs.SEPARATOR_DOUBLE_COLON)))
        current = current.parent

    path_parts.reverse()
    return path_parts


def _namespace_name(namespace: Node) -> str | None:
    # The `name` field, else the first identifier child (older grammars).
    name_node = namespace.child_by_field_name(cs.KEY_NAME)
    if name_node and name_node.text:
        return safe_decode_text(name_node)
    for child in namespace.children:
        if (
            child.type
            in (cs.CppNodeType.NAMESPACE_IDENTIFIER, cs.CppNodeType.IDENTIFIER)
            and child.text
        ):
            return safe_decode_text(child)
    return None


_EXPORT_CANDIDATE_TYPES = frozenset(
    {
        cs.CppNodeType.EXPORT,
        cs.CppNodeType.EXPORT_KEYWORD,
        cs.CppNodeType.IDENTIFIER,
        cs.CppNodeType.PRIMITIVE_TYPE,
    }
)

_EXPORT_STOP_TYPES = frozenset(
    {
        cs.CppNodeType.DECLARATION,
        cs.CppNodeType.FUNCTION_DEFINITION,
        cs.CppNodeType.TEMPLATE_DECLARATION,
        cs.CppNodeType.CLASS_SPECIFIER,
        cs.CppNodeType.TRANSLATION_UNIT,
    }
)


def is_exported(node: Node) -> bool:
    current = node
    export_text = cs.CppNodeType.EXPORT
    while current.parent:
        parent = current.parent

        for child in parent.children:
            if child == current:
                break
            if (
                child.type in _EXPORT_CANDIDATE_TYPES
                and child.text
                and safe_decode_text(child) == export_text
            ):
                return True

        if current.type in _EXPORT_STOP_TYPES:
            break
        current = current.parent

    return False


def extract_exported_class_name(class_node: Node) -> str | None:
    return next(
        (
            safe_decode_text(child)
            for child in class_node.children
            if child.type == cs.CppNodeType.IDENTIFIER and child.text
        ),
        None,
    )


def extract_operator_name(operator_node: Node) -> str:
    if not operator_node.text:
        return cs.CPP_FALLBACK_OPERATOR

    operator_text = safe_decode_with_fallback(operator_node).strip()

    if operator_text.startswith(cs.CPP_OPERATOR_TEXT_PREFIX):
        symbol = operator_text[len(cs.CPP_OPERATOR_TEXT_PREFIX) :].strip()
        return convert_operator_symbol_to_name(symbol)

    return cs.CPP_FALLBACK_OPERATOR


def extract_destructor_name(destructor_node: Node) -> str:
    for child in destructor_node.children:
        if child.type == cs.CppNodeType.IDENTIFIER and child.text:
            class_name = safe_decode_text(child)
            return f"{cs.CPP_DESTRUCTOR_PREFIX}{class_name}"
    return "~destructor"


_NAME_HOLDERS = (
    cs.CppNodeType.POINTER_DECLARATOR,
    cs.CppNodeType.REFERENCE_DECLARATOR,
    cs.CppNodeType.FUNCTION_DECLARATOR,
    cs.CppNodeType.PARENTHESIZED_DECLARATOR,
    # A macro-attributed ctor buries its REAL declarator inside
    # the ERROR while the base-initializer (`: exception(...)`)
    # survives as a sibling declarator; depth-first source order
    # must enter the ERROR so the ctor's own name wins.
    cs.TS_ERROR,
)


def _extract_name_from_function_definition(node: Node) -> str | None:
    if node.type == cs.CppNodeType.FUNCTION_DECLARATOR:
        return extract_function_name(node)
    for child in node.children:
        name = None
        if child.type == cs.CppNodeType.OPERATOR_CAST:
            name = _operator_cast_name(child)
        elif child.type in _NAME_HOLDERS:
            name = _extract_name_from_function_definition(child)
        if name:
            return name
    return None


def _operator_cast_name(cast: Node) -> str | None:
    target = cast.child_by_field_name(cs.FIELD_TYPE)
    name = type_name_text(target) if target else None
    return convert_operator_symbol_to_name(name) if name else None


def _extract_name_from_declaration(func_node: Node) -> str | None:
    return next(
        (
            extract_function_name(child)
            for child in func_node.children
            if child.type == cs.CppNodeType.FUNCTION_DECLARATOR
        ),
        None,
    )


def _extract_name_from_field_declaration(func_node: Node) -> str | None:
    for child in func_node.children:
        if child.type != cs.CppNodeType.FUNCTION_DECLARATOR:
            continue
        if (name := _function_declarator_field_name(child)) is not None:
            return name
    return None


def _function_declarator_field_name(declarator_node: Node) -> str | None:
    """The field identifier a `function_declarator` names: its `declarator`
    field when that is one, else the first field-identifier child."""
    declarator = declarator_node.child_by_field_name(cs.FIELD_DECLARATOR)
    if (
        declarator
        and declarator.type == cs.CppNodeType.FIELD_IDENTIFIER
        and declarator.text
    ):
        return safe_decode_text(declarator)
    for grandchild in declarator_node.children:
        if grandchild.type == cs.CppNodeType.FIELD_IDENTIFIER and grandchild.text:
            return safe_decode_text(grandchild)
    return None


def _extract_name_from_function_declarator(func_node: Node) -> str | None:
    for child in func_node.children:
        if (
            child.type
            in (
                cs.CppNodeType.IDENTIFIER,
                cs.CppNodeType.FIELD_IDENTIFIER,
            )
            and child.text
        ):
            return safe_decode_text(child)
        if child.type == cs.TS_CPP_TEMPLATE_FUNCTION:
            return type_name_text(child)
        if child.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
            return _find_rightmost_name(child)
        if child.type == cs.CppNodeType.OPERATOR_NAME:
            return extract_operator_name(child)
        if child.type == cs.CppNodeType.DESTRUCTOR_NAME:
            return extract_destructor_name(child)
    return None


def _find_rightmost_name(node: Node) -> str | None:
    # Handle out-of-class method definitions like Calculator::add
    # or deeply nested like Outer::Inner::MyClass::method
    last_name = None
    for qchild in node.children:
        match qchild.type:
            case cs.CppNodeType.IDENTIFIER | cs.CppNodeType.FIELD_IDENTIFIER:
                last_name = safe_decode_text(qchild)
            case cs.TS_CPP_TEMPLATE_FUNCTION:
                last_name = type_name_text(qchild)
            case cs.CppNodeType.OPERATOR_NAME:
                last_name = extract_operator_name(qchild)
            case cs.CppNodeType.DESTRUCTOR_NAME:
                last_name = extract_destructor_name(qchild)
            case cs.CppNodeType.QUALIFIED_IDENTIFIER:
                if nested := _find_rightmost_name(qchild):
                    last_name = nested
    return last_name


def _extract_name_from_template_declaration(func_node: Node) -> str | None:
    return next(
        (
            extract_function_name(child)
            for child in func_node.children
            if child.type
            in (
                cs.CppNodeType.FUNCTION_DEFINITION,
                cs.CppNodeType.FUNCTION_DECLARATOR,
                cs.CppNodeType.DECLARATION,
            )
        ),
        None,
    )


def _enclosing_class(node: Node) -> Node | None:
    current = node.parent
    while current is not None and current.type not in cs.CPP_TYPE_SPECIFIER_NODE_TYPES:
        current = current.parent
    return current


def _enclosing_class_name(node: Node) -> str | None:
    enclosing = _enclosing_class(node)
    name = enclosing and enclosing.child_by_field_name(cs.FIELD_NAME)
    if name is None:
        return None
    # A specialization's name (`formatter<T, char>`) is a template_type; the
    # ctor identifier repeats only the bare name.
    if name.type == cs.CppNodeType.TEMPLATE_TYPE:
        inner = name.child_by_field_name(cs.FIELD_NAME)
        return safe_decode_text(inner) if inner is not None else None
    return safe_decode_text(name)


def _has_named_parameter(declarator: Node) -> bool:
    # A macro invocation's "parameters" are expressions (`(...)`, bare
    # identifiers parsed as type-only declarations, or call shapes), so none
    # carries a NAMED declarator. A real definition's `int fd` / `const S& s`
    # does. One named parameter is proof of a genuine declaration even when
    # recovery orphaned it from its class.
    params = declarator.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return False
    for param in params.children:
        if param.type not in (
            cs.CppNodeType.PARAMETER_DECLARATION,
            cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION,
        ):
            continue
        inner = param.child_by_field_name(cs.FIELD_DECLARATOR)
        if inner is not None and _declarator_declares_identifier(inner):
            return True
    return False


def _declarator_declares_identifier(node: Node) -> bool:
    # Follow only the declarator-field spine (plus the two wrapper nodes
    # holding their declarator as a bare child): identifiers reachable
    # ONLY off that path are array bounds (`int[MAX_SIZE]`) or an inner
    # fn-ptr's parameter names (`void (*)(int x)`), not names of THIS
    # parameter.
    if node.type in (cs.CppNodeType.IDENTIFIER, cs.CppNodeType.FIELD_IDENTIFIER):
        return True
    inner = node.child_by_field_name(cs.FIELD_DECLARATOR)
    if inner is not None:
        return _declarator_declares_identifier(inner)
    if node.type in (
        cs.CppNodeType.REFERENCE_DECLARATOR,
        cs.CppNodeType.PARENTHESIZED_DECLARATOR,
    ):
        return any(
            _declarator_declares_identifier(child)
            for child in node.children
            if child.is_named
        )
    return False


def is_recovery_artifact_shape(func_node: Node) -> bool:
    # `FMT_CATCH(...) {}` (a macro invocation followed by a block) parses as a
    # TYPE-LESS function_definition (or declaration, when member-init recovery
    # sweeps it into a class body) named after the macro. Valid C++ only omits
    # the return type on a constructor, whose plain-identifier declarator
    # repeats the enclosing class name; every OTHER type-less plain-identifier
    # definition shares one shape with two meanings: a macro invocation, or a
    # real definition recovery orphaned from its class or stripped of its type.
    # The registered-class tiebreak and named-parameter evidence (see
    # is_macro_invocation_artifact) decide.
    if func_node.type not in (
        cs.CppNodeType.FUNCTION_DEFINITION,
        cs.CppNodeType.DECLARATION,
    ):
        return False
    if func_node.child_by_field_name(cs.FIELD_TYPE) is not None:
        return False
    declarator = func_node.child_by_field_name(cs.FIELD_DECLARATOR)
    if declarator is None or declarator.type != cs.CppNodeType.FUNCTION_DECLARATOR:
        return False
    inner = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
    if inner is None or inner.type != cs.CppNodeType.IDENTIFIER or not inner.text:
        return False
    return safe_decode_text(inner) != _enclosing_class_name(func_node)


def has_named_parameter(func_node: Node) -> bool:
    declarator = func_node.child_by_field_name(cs.FIELD_DECLARATOR)
    return declarator is not None and _has_named_parameter(declarator)


def is_macro_invocation_artifact(func_node: Node) -> bool:
    # A macro invocation's "parameters" are expressions, so the artifact shape
    # WITH a named parameter is proof of a genuine (recovery-mangled)
    # definition; without one, only a registered class bearing the name (an
    # orphaned zero-param ctor) saves the node from being dropped.
    return is_recovery_artifact_shape(func_node) and not has_named_parameter(func_node)


def c_macro_split_declaration(func_node: Node) -> Node | None:
    # tree-sitter-c has no rule for an annotation macro between the return
    # type and the name. For `int CJSON_CDECL main(void)`, whose parameter
    # list is one bare identifier (`(void)`, `(int)`), and whose macro is too
    # long for an ERROR node to be the cheaper repair, recovery closes a
    # declaration after the macro (`int CJSON_CDECL` + a MISSING `;`) and
    # reads `main(void) {...}` as a definition whose `type` is the real name
    # and whose declarator is the parameter list as a parenthesized
    # declarator. That MISSING `;` is the only thing separating this from a
    # block macro (`START_TEST(name) {...}`), which yields the same
    # definition with nothing split off before it, so it is required.
    if func_node.type != cs.CppNodeType.FUNCTION_DEFINITION:
        return None
    name_node = func_node.child_by_field_name(cs.FIELD_TYPE)
    params = func_node.child_by_field_name(cs.FIELD_DECLARATOR)
    if (
        name_node is None
        or name_node.type != cs.CppNodeType.TYPE_IDENTIFIER
        or params is None
        or params.type != cs.CppNodeType.PARENTHESIZED_DECLARATOR
        # `T (f(void)) {...}` wraps a real declarator that names the function
        or any(
            child.type == cs.CppNodeType.FUNCTION_DECLARATOR
            for child in params.named_children
        )
    ):
        return None
    split = func_node.prev_sibling
    if (
        split is None
        or split.type != cs.CppNodeType.DECLARATION
        or split.child_count == 0
    ):
        return None
    terminator = split.children[-1]
    if not terminator.is_missing or terminator.type != cs.CHAR_SEMICOLON:
        return None
    macro = split.child_by_field_name(cs.FIELD_DECLARATOR)
    while macro is not None and macro.type == cs.CppNodeType.POINTER_DECLARATOR:
        macro = macro.child_by_field_name(cs.FIELD_DECLARATOR)
    if macro is None or macro.type != cs.CppNodeType.IDENTIFIER:
        return None
    return split


def c_macro_split_function_name(func_node: Node) -> str | None:
    if c_macro_split_declaration(func_node) is None:
        return None
    return safe_decode_text(func_node.child_by_field_name(cs.FIELD_TYPE))


def extract_function_name(func_node: Node) -> str | None:
    name = _extract_function_name_by_type(func_node)
    # A reserved keyword in declarator position is an error-recovery
    # artifact (macro access-label + `const decltype(MACRO_)` members), not
    # a definition; registering it mints a phantom Method (reader.decltype).
    if name in cs.CPP_RESERVED_DEF_NAMES:
        return None
    return name


def _extract_function_name_by_type(func_node: Node) -> str | None:
    match func_node.type:
        case (
            cs.CppNodeType.FUNCTION_DEFINITION
            | cs.CppNodeType.CONSTRUCTOR_OR_DESTRUCTOR_DEFINITION
            | cs.CppNodeType.INLINE_METHOD_DEFINITION
            | cs.CppNodeType.OPERATOR_CAST_DEFINITION
        ):
            return _extract_name_from_function_definition(func_node)
        case (
            cs.CppNodeType.DECLARATION
            | cs.CppNodeType.CONSTRUCTOR_OR_DESTRUCTOR_DECLARATION
        ):
            return _extract_name_from_declaration(func_node)
        case cs.CppNodeType.FIELD_DECLARATION:
            name = _extract_name_from_declaration(func_node)
            return name or _extract_name_from_field_declaration(func_node)
        case cs.CppNodeType.FUNCTION_DECLARATOR:
            return _extract_name_from_function_declarator(func_node)
        case cs.CppNodeType.TEMPLATE_DECLARATION:
            return _extract_name_from_template_declaration(func_node)
        case _:
            return None


def _get_inner_function_node(node: Node) -> Node:
    if node.type == cs.CppNodeType.TEMPLATE_DECLARATION:
        for child in node.children:
            if child.type == cs.CppNodeType.FUNCTION_DEFINITION:
                return child
    return node


def _scope_segment_name(scope: Node) -> str | None:
    # The name of one scope segment of a qualified return type. A namespace or
    # plain type reads directly, but a TEMPLATE_TYPE scope (`Outer<T>::Inner`)
    # must reduce to its `type_identifier`: the raw text carries `<T>` template
    # arguments that no registry class QN holds, so it would never suffix-match.
    if scope.type == cs.CppNodeType.TEMPLATE_TYPE:
        name = scope.child_by_field_name(cs.FIELD_NAME)
        return safe_decode_text(name) if name is not None else None
    return safe_decode_text(scope)


def _return_type_path(type_node: Node) -> str | None:
    # Reduce a return-type node to a dotted namespace-qualified class path:
    # `::nlohmann::detail::parser<...>` -> "nlohmann.detail.parser", a bare
    # `Widget` -> "Widget". Descend a qualified_identifier's `name` field,
    # collecting each `scope` namespace, and unwrap a template_type to its
    # `type_identifier`. A primitive/auto/other return type has no class name
    # and yields None so a chained hop off it stays unresolved. The qualified
    # path disambiguates a factory-returned class from a same-named factory
    # method (nlohmann's basic_json has both).
    parts: list[str] = []
    current: Node | None = type_node
    while current is not None:
        match current.type:
            case cs.CppNodeType.TYPE_IDENTIFIER:
                if name := safe_decode_text(current):
                    parts.append(name)
                break
            case cs.CppNodeType.TEMPLATE_TYPE:
                current = current.child_by_field_name(cs.FIELD_NAME)
            case cs.CppNodeType.QUALIFIED_IDENTIFIER:
                scope = current.child_by_field_name(cs.FIELD_SCOPE)
                if scope is not None and (scope_name := _scope_segment_name(scope)):
                    parts.append(scope_name)
                current = current.child_by_field_name(cs.FIELD_NAME)
            case _:
                return None
    return cs.SEPARATOR_DOT.join(parts) if parts else None


def _allocates_pointers(new_expression: Node) -> bool:
    # The grammar ends `new Item*[n]` at the type and leaves the `*` to
    # whatever follows. No object is built, and a real product cannot start
    # with a `new`: its value is a pointer.
    node: Node | None = new_expression
    while node is not None and node.next_sibling is None:
        node = node.parent
    follows = node.next_sibling if node is not None else None
    return follows is not None and (follows.text or b"").startswith(b"*")


def new_expression_class_path(type_node: Node) -> str | None:
    # The dotted class path a `new_expression`'s `type` field constructs.
    # Shares the return-type reducer so template arguments reduce
    # structurally: `Outer<int>::Inner` -> "Outer.Inner" (a textual cut at
    # the first `<` would drop the `::Inner` suffix, issue #896 review), a
    # primitive type yields None and the allocation stays silent.
    if type_node.parent is not None and _allocates_pointers(type_node.parent):
        return None
    return _return_type_path(type_node)


def builds_pointers(new_expression: Node) -> bool:
    """Whether `new Item*[n]` makes room for pointers, which builds no Item.

    The grammar ends the expression at the type and leaves the `*` outside.
    """
    if new_expression.child_by_field_name(cs.TS_FIELD_ARGUMENTS) is not None:
        return False
    node: Node | None = new_expression
    while node is not None and node.next_sibling is None:
        node = node.parent
    after = safe_decode_text(node.next_sibling) if node is not None else None
    return bool(after) and after.startswith(cs.CPP_POINTER_DECLARATOR)


def element_type(type_name: str | None, containers: frozenset[str]) -> str | None:
    if type_name:
        outer, _, rest = type_name.partition(cs.CHAR_ANGLE_OPEN)
        if outer in containers and rest.endswith(cs.CHAR_ANGLE_CLOSE):
            return rest[:-1]
    return None


def iterated_type(collection: str | None) -> str | None:
    """What a loop over a standard container gives: a map gives pairs."""
    if element := element_type(collection, cs.CPP_STD_RANGES):
        return element
    mapped = element_type(collection, cs.CPP_STD_MAPS)
    return f"{cs.CPP_STD_PAIR}<{mapped}>" if mapped else None


def iterator_type(collection: str | None) -> str | None:
    element = iterated_type(collection)
    return f"{cs.CPP_STD_ITERATOR}<{element}>" if element else None


def _iterated_template(node: Node) -> Node | None:
    # The `vector<Item*>` of `vector<Item*>::const_iterator`.
    if node.type != cs.CppNodeType.QUALIFIED_IDENTIFIER:
        return None
    template = node.child_by_field_name(cs.FIELD_SCOPE)
    member = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
    if (
        template is None
        or template.type != cs.CppNodeType.TEMPLATE_TYPE
        or member not in cs.CPP_STD_ITERATOR_NAMES
    ):
        return None
    return template


def std_receiver_type(node: Node, depth: int = 0) -> str | None:
    """Retain what a standard wrapper holds, including nested pointers: its
    first type argument, or the type a map maps to."""
    if (
        depth >= cs.MAX_RECEIVER_CHAIN_HOPS
        or node.type != cs.CppNodeType.QUALIFIED_IDENTIFIER
    ):
        return None
    scope = node.child_by_field_name(cs.FIELD_SCOPE)
    template = node.child_by_field_name(cs.FIELD_NAME)
    if safe_decode_text(scope) != cs.CPP_STD_NAMESPACE or template is None:
        return None
    if (iterated := _iterated_template(template)) is not None:
        return iterator_type(_std_container_type(iterated, depth))
    return _std_container_type(template, depth)


def _std_container_type(template: Node, depth: int) -> str | None:
    name = safe_decode_text(template.child_by_field_name(cs.FIELD_NAME))
    outer = f"{cs.CPP_STD_NAMESPACE}{cs.SEPARATOR_DOT}{name}"
    outer = cs.CPP_STD_FACTORIES.get(outer, outer)
    if outer not in cs.CPP_STD_RECEIVERS:
        return None
    position = int(outer in cs.CPP_STD_SECOND_ARGUMENT)
    element = type_argument(template, position, depth + 1)
    return f"{outer}<{element}>" if element else None


def type_argument(template: Node, position: int, depth: int = 0) -> str | None:
    """The class, or the standard wrapper, a template is given at `position`."""
    args = template.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.named_child_count <= position:
        return None
    given = args.named_children[position]
    inner = given.child_by_field_name(cs.FIELD_TYPE)
    if inner is None or given.type != cs.CppNodeType.TYPE_DESCRIPTOR:
        return None
    return held_type(inner, depth)


def held_type(node: Node, depth: int = 0) -> str | None:
    """A type with what it wraps: `std::vector<Node*>` and `Ptr<Node>`, which
    may be the project's own name for a standard wrapper, both keep `Node`."""
    if written := std_receiver_type(node, depth):
        return written
    if (path := _return_type_path(node)) is None:
        return None
    # `vector<Item>::iterator` keeps the argument of its container.
    template = _iterated_template(node) or node
    if (
        depth >= cs.MAX_RECEIVER_CHAIN_HOPS
        or template.type != cs.CppNodeType.TEMPLATE_TYPE
    ):
        return path
    # `map<K, V>` may be the standard one, under a `using`.
    name = safe_decode_text(template.child_by_field_name(cs.FIELD_NAME))
    outer = f"{cs.CPP_STD_NAMESPACE}{cs.SEPARATOR_DOT}{name}"
    position = int(outer in cs.CPP_STD_SECOND_ARGUMENT)
    held = type_argument(template, position, depth + 1)
    return f"{path}<{held}>" if held else path


def cast_type(func: Node) -> str | None:
    """What `dynamic_cast<T const*>` or `std::get_if<T>` is called to return."""
    template: Node | None = func
    if func.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
        template = func.child_by_field_name(cs.FIELD_NAME)
    if template is None or template.type != cs.TS_CPP_TEMPLATE_FUNCTION:
        return None
    name = (safe_decode_text(func) or "").partition(cs.CHAR_ANGLE_OPEN)[0]
    return type_argument(template, 0) if name.strip() in cs.CPP_CASTS else None


_CALLEE_PARTS = frozenset(
    {
        cs.CppNodeType.QUALIFIED_IDENTIFIER,
        cs.TS_CPP_FIELD_EXPRESSION,
        cs.CppNodeType.DEPENDENT_NAME,
    }
)


def called_template(callee: Node | None) -> Node | None:
    """The `make<int>` a callee ends in, as `Json::make<int>` does."""
    while callee is not None:
        match callee.type:
            case cs.TS_CPP_TEMPLATE_FUNCTION | cs.CppNodeType.TEMPLATE_METHOD:
                return callee
            case cs.CppNodeType.QUALIFIED_IDENTIFIER:
                callee = callee.child_by_field_name(cs.FIELD_NAME)
            case cs.TS_CPP_FIELD_EXPRESSION:
                callee = callee.child_by_field_name(cs.FIELD_FIELD)
            case cs.CppNodeType.DEPENDENT_NAME:
                # `template make<int>`
                callee = next(iter(callee.named_children), None)
            case _:
                return None
    return None


def _call_of(template: Node) -> Node | None:
    """The call whose callee ends in `template`, the other way round from
    `called_template`."""
    current = template.parent
    while current is not None and current.type in _CALLEE_PARTS:
        current = current.parent
    is_call = current is not None and current.type == cs.TS_CPP_CALL_EXPRESSION
    return current if is_call else None


def writes_template_arguments(call: Node) -> bool:
    """Whether `call` is one such as `make<int>(1)`, which runs a template."""
    return called_template(call.child_by_field_name(cs.TS_FIELD_FUNCTION)) is not None


def _is_comparison(template: Node) -> bool:
    # `low < a || b > (high)` parses as a call of `low<a || b>` with the one
    # argument it is compared with. `flag<a || b>()` is no comparison.
    call = _call_of(template)
    given = call and call.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    arguments = template.child_by_field_name(cs.TS_FIELD_ARGUMENTS)
    if arguments is None or (given is not None and given.named_child_count != 1):
        return False
    return any(
        safe_decode_text(argument.child_by_field_name(cs.FIELD_OPERATOR))
        in cs.CPP_LOGICAL_OPERATORS
        for argument in arguments.named_children
        if argument.type == cs.TS_CPP_BINARY_EXPRESSION
    )


def callee_name(callee: Node | None) -> str | None:
    """`Json::make` for `Json::make<int>`, `put` for `template put<int>`, and
    None for a cast or a comparison, which name no function."""
    if callee is None or (template := called_template(callee)) is None:
        return safe_decode_text(callee)
    written = safe_decode_text(callee) or ""
    before = written.removesuffix(safe_decode_text(template) or "")
    scope, colons, _ = before.rpartition(cs.SEPARATOR_DOUBLE_COLON)
    bare = safe_decode_text(template.child_by_field_name(cs.FIELD_NAME))
    name = f"{scope}{colons}{bare}"
    return None if name in cs.CPP_CASTS or _is_comparison(template) else name


def specialized_scope(callee: Node) -> str | None:
    """`ns.Box<int>` of `ns::Box<int>::make<int>`, spelled as the class of a
    specialization is registered; None where no class is written with
    template arguments."""
    scopes: list[Node] = []
    current: Node | None = callee
    while current is not None and current.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
        if (scope := current.child_by_field_name(cs.FIELD_SCOPE)) is not None:
            scopes.append(scope)
        current = current.child_by_field_name(cs.FIELD_NAME)
    if all(scope.type != cs.CppNodeType.TEMPLATE_TYPE for scope in scopes):
        return None
    return cs.SEPARATOR_DOT.join(type_name_text(scope) or "" for scope in scopes)


def extract_return_type_name(func_node: Node) -> str | None:
    # The qualified class path a C++ function/method returns, for chained-call
    # typing (`parser(...).parse(...)`). Unwraps a template_declaration to the
    # inner function_definition, then reduces its `type` field to a class path.
    inner = _get_inner_function_node(func_node)
    if inner.has_error and (qualified := _raw_qualified_declarator(inner)) is not None:
        if (split := _split_missing_scope(qualified)) is not None and split[0]:
            return split[0]
    type_node = inner.child_by_field_name(cs.FIELD_TYPE)
    if type_node is None:
        return None
    return std_receiver_type(type_node) or _return_type_path(type_node)


def _has_missing_scope_separator(node: Node) -> bool:
    return any(
        child.type == cs.SEPARATOR_DOUBLE_COLON and child.is_missing
        for child in node.children
    )


def _has_written_owner(qualified: Node) -> bool:
    current: Node | None = qualified
    has_scope = False
    while current is not None and current.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
        if _has_missing_scope_separator(current):
            return False
        if current.child_by_field_name(cs.FIELD_SCOPE) is not None:
            has_scope = True
        current = current.child_by_field_name(cs.FIELD_NAME)
    return has_scope


def _split_missing_scope(qualified: Node) -> tuple[str, Node | None] | None:
    # In `API ns::LongResult make()` or `API ns::LongResult Owner::make()`,
    # the grammar can read API as the type and insert a missing :: between the
    # return type and the function or owner name (#3022). Only inspect
    # separators on the name path, never inside template arguments.
    parts: list[str] = []
    current: Node | None = qualified
    while current is not None and current.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
        scope = current.child_by_field_name(cs.FIELD_SCOPE)
        if scope is not None and (name := _scope_segment_name(scope)):
            parts.append(name)
        if _has_missing_scope_separator(current):
            suffix = current.child_by_field_name(cs.FIELD_NAME)
            owner_qualified = (
                suffix
                if suffix is not None
                and suffix.type == cs.CppNodeType.QUALIFIED_IDENTIFIER
                and _has_written_owner(suffix)
                else None
            )
            return cs.SEPARATOR_DOT.join(parts), owner_qualified
        current = current.child_by_field_name(cs.FIELD_NAME)
    return None


def _find_qualified_identifier_in_declarator(func_node: Node) -> Node | None:
    qualified = _raw_qualified_declarator(func_node)
    if (
        qualified is not None
        and qualified.has_error
        and (split := _split_missing_scope(qualified)) is not None
    ):
        return split[1]
    return qualified


def _raw_qualified_declarator(func_node: Node) -> Node | None:
    inner_node = _get_inner_function_node(func_node)

    declarator = inner_node.child_by_field_name(cs.FIELD_DECLARATOR)
    # A pointer/reference-returning definition (`const wchar_t*
    # C::GetWindowClass()`) wraps the function_declarator in
    # pointer/reference_declarator layers; reference_declarator exposes no
    # `declarator` field, so fall back to scanning children (issue #896).
    while declarator is not None and declarator.type in (
        cs.CppNodeType.POINTER_DECLARATOR,
        cs.CppNodeType.REFERENCE_DECLARATOR,
        cs.CppNodeType.PARENTHESIZED_DECLARATOR,
    ):
        declarator = declarator.child_by_field_name(cs.FIELD_DECLARATOR) or next(
            (
                child
                for child in declarator.children
                if child.type
                in (
                    cs.CppNodeType.POINTER_DECLARATOR,
                    cs.CppNodeType.REFERENCE_DECLARATOR,
                    cs.CppNodeType.PARENTHESIZED_DECLARATOR,
                    cs.CppNodeType.FUNCTION_DECLARATOR,
                )
            ),
            None,
        )
    if not declarator:
        return None

    if declarator.type == cs.CppNodeType.FUNCTION_DECLARATOR:
        for child in declarator.children:
            if child.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
                return child
    return None


def out_of_class_qualified_name(func_node: Node) -> Node | None:
    """The `Class::method` qualified identifier an out-of-line definition names."""
    return _find_qualified_identifier_in_declarator(func_node)


def method_class_name(func_node: Node) -> str | None:
    """The simple name of the class a method is declared in, or defined for
    out of it (`A` of `template <class T> T ns::A<int>::get()`)."""
    qualified = _find_qualified_identifier_in_declarator(func_node)
    if qualified is None:
        return _enclosing_class_name(func_node)
    while (
        name := qualified.child_by_field_name(cs.FIELD_NAME)
    ) is not None and name.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
        qualified = name
    scope = qualified.child_by_field_name(cs.FIELD_SCOPE)
    return _scope_segment_name(scope) if scope is not None else None


def method_class_path(func_node: Node) -> tuple[str, ...]:
    """The namespaces and classes around a method, outermost first, and for
    one defined out of its class those its name is written with."""
    path: list[str] = []
    enclosing = _enclosing_class(func_node)
    while enclosing is not None:
        name = safe_decode_text(enclosing.child_by_field_name(cs.FIELD_NAME)) or ""
        path[:0] = strip_angle_type_arguments(name).split(cs.SEPARATOR_DOUBLE_COLON)
        enclosing = _enclosing_class(enclosing)
    qualified = _find_qualified_identifier_in_declarator(func_node)
    while (
        qualified is not None and qualified.type == cs.CppNodeType.QUALIFIED_IDENTIFIER
    ):
        scope = qualified.child_by_field_name(cs.FIELD_SCOPE)
        if scope is not None and (name := _scope_segment_name(scope)):
            path.append(name)
        qualified = qualified.child_by_field_name(cs.FIELD_NAME)
    return (*extract_namespace_path(func_node), *path)


def class_simple_name(class_qn: str) -> str:
    """The name a class is written with, of a qn that may name a
    specialization (`proj.a.Box<ns::A>` -> `Box`)."""
    return strip_angle_type_arguments(class_qn).rpartition(cs.SEPARATOR_DOT)[2]


def is_out_of_class_method_definition(func_node: Node) -> bool:
    if func_node.type == cs.CppNodeType.TEMPLATE_DECLARATION:
        inner = _get_inner_function_node(func_node)
        if inner.type != cs.CppNodeType.FUNCTION_DEFINITION:
            return False
    elif func_node.type not in (
        cs.CppNodeType.FUNCTION_DEFINITION,
        cs.CppNodeType.CONSTRUCTOR_OR_DESTRUCTOR_DEFINITION,
    ):
        return False

    return _find_qualified_identifier_in_declarator(func_node) is not None


def _extract_class_name_from_template_type(template_type_node: Node) -> str | None:
    for child in template_type_node.children:
        if child.type == cs.TS_TYPE_IDENTIFIER and child.text:
            return safe_decode_text(child)
    return None


def extract_class_name_from_out_of_class_method(func_node: Node) -> str | None:
    qualified_id = _find_qualified_identifier_in_declarator(func_node)
    if not qualified_id:
        return None

    has_nested_qualified = any(
        child.type == cs.CppNodeType.QUALIFIED_IDENTIFIER
        for child in qualified_id.children
    )

    if has_nested_qualified:
        return extract_class_name_from_out_of_class_method_qualified(qualified_id)

    for child in qualified_id.children:
        if child.type == cs.TS_TEMPLATE_TYPE:
            return _extract_class_name_from_template_type(child)
        if (
            child.type
            in (
                cs.CppNodeType.NAMESPACE_IDENTIFIER,
                cs.CppNodeType.IDENTIFIER,
                cs.TS_TYPE_IDENTIFIER,
            )
            and child.text
        ):
            return safe_decode_text(child)

    return None


def _collect_all_names_from_qualified_id(node: Node) -> list[str]:
    names: list[str] = []
    for child in node.children:
        if child.type in (
            cs.CppNodeType.NAMESPACE_IDENTIFIER,
            cs.CppNodeType.IDENTIFIER,
            cs.TS_TYPE_IDENTIFIER,
        ):
            if name := safe_decode_text(child):
                names.append(name)
        elif child.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
            names.extend(_collect_all_names_from_qualified_id(child))
    return names


def extract_class_name_from_out_of_class_method_qualified(
    qualified_id: Node,
) -> str | None:
    names = _collect_all_names_from_qualified_id(qualified_id)
    if len(names) >= 2:
        return cs.SEPARATOR_DOUBLE_COLON.join(names[:-1])
    return None


def _declarator_bound_name(declarator: Node) -> str | None:
    # Unwrap pointer/reference/init/array declarators to the bound identifier.
    current: Node | None = declarator
    while current is not None:
        if current.type in (
            cs.CppNodeType.IDENTIFIER,
            cs.CppNodeType.FIELD_IDENTIFIER,
        ):
            return safe_decode_text(current)
        if inner := current.child_by_field_name(cs.FIELD_DECLARATOR):
            current = inner
            continue
        # reference_declarator holds its identifier positionally.
        current = next(
            (
                child
                for child in current.named_children
                if child.type
                in (
                    cs.CppNodeType.IDENTIFIER,
                    cs.CppNodeType.FIELD_IDENTIFIER,
                )
                or child.type.endswith(cs.CPP_DECLARATOR_SUFFIX)
            ),
            None,
        )
    return None


def cpp_vexing_parse_argument_names(decl_node: Node) -> list[str]:
    # The bare "parameter type" names of a most-vexing-parse candidate
    # (`FlutterWindow window(project);` swallows each construction argument
    # as a nameless parameter_declaration whose sole content is a
    # type_identifier). Empty when the declaration is not candidate-shaped:
    # an empty parameter list is a function declaration by the standard, and
    # any typed/named parameter marks a genuine prototype.
    if decl_node.type != cs.CppNodeType.DECLARATION:
        return []
    declarator = next(
        (
            child
            for child in decl_node.children_by_field_name(cs.FIELD_DECLARATOR)
            if child.type == cs.CppNodeType.FUNCTION_DECLARATOR
        ),
        None,
    )
    if declarator is None:
        return []
    params = declarator.child_by_field_name(cs.KEY_PARAMETERS)
    if params is None:
        return []
    names: list[str] = []
    for param in params.named_children:
        if param.type != cs.CppNodeType.PARAMETER_DECLARATION:
            return []
        if param.child_by_field_name(cs.FIELD_DECLARATOR) is not None:
            return []
        type_node = param.child_by_field_name(cs.FIELD_TYPE)
        if (
            type_node is None
            or type_node.type != cs.CppNodeType.TYPE_IDENTIFIER
            or not (name := safe_decode_text(type_node))
        ):
            return []
        names.append(name)
    return names


def _is_function_prototype_declarator(declarator: Node) -> bool:
    # True when `declarator` declares a function (`void target(void);`,
    # `int *target(void);`, `void (target)(void);`) rather than an object or
    # function pointer variable (`void (*fp)(void);`).
    current: Node | None = declarator
    while current is not None:
        if current.type == cs.CppNodeType.FUNCTION_DECLARATOR:
            inner = current.child_by_field_name(cs.FIELD_DECLARATOR)
            while (
                inner is not None
                and inner.type == cs.CppNodeType.PARENTHESIZED_DECLARATOR
            ):
                inner = inner.named_child(0)
            if inner is not None and inner.type == cs.CppNodeType.IDENTIFIER:
                return True
            current = inner
            continue
        if current.type == cs.CppNodeType.PARENTHESIZED_DECLARATOR:
            current = current.named_child(0)
            continue
        current = current.child_by_field_name(cs.FIELD_DECLARATOR)
    return False


def _record_local_declarator(
    declarator: Node, names: set[str], functions: set[str] | None
) -> None:
    name = _declarator_bound_name(declarator)
    if not name:
        return
    if functions is not None and _is_function_prototype_declarator(declarator):
        if name not in names:
            functions.add(name)
        return
    if functions is None or name not in functions:
        names.add(name)


def cpp_enclosing_function_value_names(
    node: Node, *, exclude_functions: bool = False
) -> set[str]:
    # Parameter and local-variable names VISIBLE at `node`, the in-scope
    # evidence that disambiguates a most-vexing-parse construction from a
    # genuine local prototype. Lexical semantics matter (review round 1): a
    # later declaration or a sibling nested block's local is not visible at
    # the candidate site and must not reclassify it, so only declarations
    # that PRECEDE the node among the direct children of its ancestor chain
    # count (which also covers a for-init declaration when the node sits in
    # the loop body). Parameters come from the enclosing function's own
    # declarator. When `exclude_functions` is True (C local-shadowing checks),
    # block-scope function prototypes (`void target(void);`) are excluded and
    # shadow any outer-block local variable of the same name.
    names: set[str] = set()
    functions: set[str] | None = set() if exclude_functions else None
    current = node.parent
    while current is not None:
        _collect_preceding_declaration_names(current, node, names, functions)
        if current.type == cs.CppNodeType.FUNCTION_DEFINITION:
            params: set[str] = set()
            _collect_cpp_parameter_names(current, params)
            if functions is not None:
                params -= functions
            names |= params
            return names
        if current.type in cs.CPP_NESTED_SCOPE_NODE_TYPES:
            # A lambda or local-class member body opens its own scope; a
            # candidate inside one takes evidence only from that scope,
            # which for a lambda includes its parameters and captured
            # names. A default capture (`[=]`/`[&]`) pulls in every
            # enclosing local, so the walk continues outward instead.
            if current.type != cs.TS_CPP_LAMBDA_EXPRESSION:
                return names
            _collect_cpp_parameter_names(current, names)
            if not _lambda_captures_by_default(current, names):
                return names
        current = current.parent
    return set()


def _collect_preceding_declaration_names(
    scope: Node,
    node: Node,
    names: set[str],
    functions: set[str] | None = None,
) -> None:
    # Declared names among `scope`'s direct children that lexically precede
    # `node`. An if/switch condition declaration (`if (int p = 1)`) nests
    # one level down inside condition_clause yet scopes over the branch
    # body, so that wrapper's declarations count too.
    for sibling in scope.children:
        if sibling.start_byte >= node.start_byte:
            return
        if sibling.type == "condition_clause":
            _collect_preceding_declaration_names(sibling, node, names, functions)
            continue
        if sibling.type != cs.CppNodeType.DECLARATION:
            continue
        for declarator in sibling.children_by_field_name(cs.FIELD_DECLARATOR):
            _record_local_declarator(declarator, names, functions)


def lambda_this_owner(node: Node) -> Node | None:
    """The method whose object reaches a lambda through its capture list."""
    current: Node | None = node
    while current is not None:
        if current.type == cs.CppNodeType.FUNCTION_DEFINITION:
            return current
        if current.type == cs.TS_CPP_LAMBDA_EXPRESSION and not any(
            item.type in (cs.CppNodeType.THIS, cs.TS_CPP_LAMBDA_DEFAULT_CAPTURE)
            for captures in current.named_children
            if captures.type == cs.TS_CPP_LAMBDA_CAPTURE_SPECIFIER
            for item in captures.named_children
        ):
            return None
        current = current.parent
    return None


def _lambda_captures_by_default(lambda_node: Node, names: set[str]) -> bool:
    # Collect explicit capture names; True when a default capture
    # (`[=]` / `[&]`) is present, meaning every enclosing local is visible.
    has_default = False
    for child in lambda_node.children:
        if child.type != cs.TS_CPP_LAMBDA_CAPTURE_SPECIFIER:
            continue
        for cap in child.children:
            if cap.type == cs.TS_CPP_LAMBDA_DEFAULT_CAPTURE:
                has_default = True
            elif name := _lambda_capture_name(cap):
                names.add(name)
    return has_default


def _lambda_capture_name(cap: Node) -> str | None:
    if cap.type == cs.CppNodeType.IDENTIFIER:
        return safe_decode_text(cap) or None
    if cap.type == "lambda_capture_initializer":
        # `[project = expr]` binds its LEADING identifier.
        return next(
            (
                name
                for part in cap.children
                if part.type == cs.CppNodeType.IDENTIFIER
                and (name := safe_decode_text(part))
            ),
            None,
        )
    return None


def _collect_cpp_parameter_names(func_node: Node, names: set[str]) -> None:
    # A lambda's parameter list hangs off an abstract_function_declarator
    # (no name to declare); a function's off its function_declarator.
    declarator = func_node.child_by_field_name(cs.FIELD_DECLARATOR)
    while declarator is not None:
        if declarator.type in (
            cs.CppNodeType.FUNCTION_DECLARATOR,
            cs.TS_CPP_ABSTRACT_FUNCTION_DECLARATOR,
        ):
            break
        declarator = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
    if declarator is None:
        return
    params = declarator.child_by_field_name(cs.KEY_PARAMETERS)
    if params is None:
        return
    for param in params.named_children:
        if param.type not in (
            cs.CppNodeType.PARAMETER_DECLARATION,
            cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION,
        ):
            continue
        for decl in param.children_by_field_name(cs.FIELD_DECLARATOR):
            if name := _declarator_bound_name(decl):
                names.add(name)


def is_cpp_vexing_parse_construction(decl_node: Node) -> bool:
    # `FlutterWindow window(project);` inside a function body: tree-sitter
    # parses this stack-object construction as a function DECLARATION named
    # `window` returning FlutterWindow (issue #871). Conservative recovery:
    # every declarator argument must be a bare type-less identifier and at
    # least one must name an in-scope local or parameter, so genuine nested
    # prototypes keep working.
    names = cpp_vexing_parse_argument_names(decl_node)
    if not names:
        return False
    in_scope = cpp_enclosing_function_value_names(decl_node)
    return any(name in in_scope for name in names)


def cpp_has_static_storage(decl_node: Node) -> bool:
    return any(
        child.type == cs.TS_CPP_STORAGE_CLASS_SPECIFIER
        and child.text is not None
        and safe_decode_text(child) == cs.CPP_KEYWORD_STATIC
        for child in decl_node.children
    )


def cpp_declaration_has_internal_linkage(decl_node: Node) -> bool:
    # `static int helper();` or a declaration inside an anonymous
    # namespace: internal linkage marks a TU-local function, so no
    # cross-module definition can ever be its definition.
    if cpp_has_static_storage(decl_node):
        return True
    current = decl_node.parent
    while current is not None:
        if current.type == cs.CppNodeType.NAMESPACE_DEFINITION:
            name_node = current.child_by_field_name(cs.KEY_NAME)
            if name_node is None:
                return True
        current = current.parent
    return False


# What a braced return starts with: a brace, or a comment before it.
_BRACED_RETURN = re.compile(rb"\breturn\s*[{/]")


def braced_return(function: Node) -> Node | None:
    """A `return {...};` of the function's own, not of a lambda inside it."""
    # Few functions have one, and the search costs a small part of the walk.
    if not _BRACED_RETURN.search(function.text or b""):
        return None
    stack = list(function.named_children)
    while stack:
        node = stack.pop()
        if node.type == cs.TS_CPP_LAMBDA_EXPRESSION:
            continue
        children = node.named_children
        if node.type == cs.TS_RETURN_STATEMENT and any(
            child.type == cs.TS_CPP_INITIALIZER_LIST for child in children
        ):
            return node
        stack.extend(children)
    return None
