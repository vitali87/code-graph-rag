"""Request URLs built from module constants and concatenation (issue #2521).

`requests.get(f"{BASE}/users/{uid}")` over a module-level `BASE`,
`BASE + "/users"` and `"/orders/" + id` are the most common ways client code
builds a URL, and all three are statically resolvable. A module-level string
constant folds into the URL as literal text; any other operand of a `+`
renders as a `{expr}` placeholder, exactly as an f-string or template
literal substitution already does (#876, #884), so endpoint linking can
match the path.

A name must have just one binding. Local shadowing, another assignment
or a Python star import prevents substitution. Imported constants come
from their defining trees, so the constants capture group is optional.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import decode_node_text
from ...types_defs import ASTCacheProtocol
from ..go_bindings import bound_names
from ..js_bindings import js_ts_pattern_names
from ..utils import safe_decode_text
from .constants import (
    DYNAMIC_TARGET,
    JS_AXIOS_CREATE,
    JS_AXIOS_DATA_VERBS,
    JS_AXIOS_DEFAULT_CREATE,
    JS_BASE_URL,
    JS_CREATE,
    JS_DEFAULTS,
    URL_CONCAT_OPERATOR,
    URL_NETWORK_PATH,
    URL_PLACEHOLDER_START,
    URL_SCHEME_SEPARATOR,
    UrlSyntax,
)
from .extract import (
    call_name,
    normalise,
    placeholder,
    python_names_bound_by,
    string_parts,
    target_arg_node,
)
from .models import RenderedText, UrlGrammar


def url_target(
    node: Node | None, grammar: UrlGrammar, constants: Mapping[str, str]
) -> str:
    """The identity of a request-URL expression, or `<dynamic>`.

    A plain literal renders exactly as `string_literal` does; a `+` chain
    renders each operand in order. Placeholders alone carry no identity.
    """
    if node is None:
        return DYNAMIC_TARGET
    rendered = _render(node, grammar, constants)
    return rendered.text if rendered.literal else DYNAMIC_TARGET


def imported_url_constants(
    imports: Mapping[str, str],
    paths: Mapping[str, Path],
    cache: ASTCacheProtocol | None,
    grammar: UrlGrammar,
) -> dict[str, str]:
    """Read named first-party imports from syntax trees, independent of constants capture."""
    if cache is None or grammar.syntax not in (UrlSyntax.PYTHON, UrlSyntax.JS_TS):
        return {}
    result: dict[str, str] = {}
    sources: dict[str, dict[str, str]] = {}
    for local, target in imports.items():
        owner, _, name = target.rpartition(cs.SEPARATOR_DOT)
        if target in paths or not (path := paths.get(owner)):
            continue
        if owner not in sources:
            entry = cache.load(path)
            sources[owner] = module_url_constants(entry[0], grammar) if entry else {}
        if name in sources[owner]:
            result[local] = sources[owner][name]
    return result


def _go_candidates(root: Node) -> list[tuple[str, Node]]:
    return [
        candidate
        for statement in root.named_children
        if statement.type in cs.TS_GO_SPEC_DECLARATIONS
        for spec in statement.named_children
        if spec.type == cs.TS_GO_CONST_SPEC
        for candidate in _go_constants(spec)
    ]


def _go_constants(spec: Node) -> Iterator[tuple[str, Node]]:
    names = spec.children_by_field_name(cs.FIELD_NAME)
    values = spec.child_by_field_name(cs.FIELD_VALUE)
    if values and len(names) == len(values.named_children):
        for name, value in zip(names, values.named_children, strict=True):
            if text := safe_decode_text(name):
                yield text, value


def _go_names_bound_by(node: Node) -> set[str]:
    return set(bound_names(node))


def _class_candidates(root: Node, grammar: UrlGrammar) -> list[tuple[str, Node]]:
    """Only fields declared on the enclosing class, in source order."""
    body = root.child_by_field_name(cs.FIELD_BODY)
    java = grammar.syntax is UrlSyntax.JAVA
    constant = _java_constant if java else _csharp_constant
    return [
        candidate
        for field in (body.named_children if body else ())
        if field.type == cs.TS_FIELD_DECLARATION
        and (declaration := constant(field)) is not None
        for part in declaration.named_children
        if part.type == cs.TS_VARIABLE_DECLARATOR
        and (candidate := _class_constant(part, grammar))
    ]


def _java_constant(field: Node) -> Node | None:
    modifiers = {
        c.type
        for m in field.named_children
        if m.type == cs.TS_MODIFIERS
        for c in m.children
    }
    constant = {cs.JAVA_MODIFIER_STATIC, cs.JAVA_MODIFIER_FINAL} <= modifiers
    return field if constant else None


def _csharp_constant(field: Node) -> Node | None:
    """The variables a `const` field declares."""
    parts = field.named_children
    if not any(
        c.type == cs.TS_CSHARP_MODIFIER
        and safe_decode_text(c) == cs.CSHARP_CONST_MODIFIER
        for c in parts
    ):
        return None
    return next((c for c in parts if c.type == cs.TS_CSHARP_VARIABLE_DECLARATION), None)


def _class_constant(part: Node, grammar: UrlGrammar) -> tuple[str, Node] | None:
    name = safe_decode_text(part.child_by_field_name(cs.FIELD_NAME))
    value = part.child_by_field_name(cs.FIELD_VALUE)
    csharp = grammar.syntax is UrlSyntax.CSHARP
    if not value and csharp and part.named_child_count == 2:
        value = part.named_child(1)
    return (name, value) if name and value else None


def _class_names_bound_by(node: Node) -> set[str]:
    if node.type in (
        cs.TS_VARIABLE_DECLARATOR,
        cs.TS_CSHARP_PARAMETER,
        cs.TS_FORMAL_PARAMETER,
    ):
        if name := safe_decode_text(node.child_by_field_name(cs.FIELD_NAME)):
            return {name}
    return set()


def _candidates(
    root: Node, grammar: UrlGrammar
) -> tuple[list[tuple[str, Node]], Callable[[Node], set[str]]]:
    """The constants one syntax writes, and what a node of it binds."""
    match grammar.syntax:
        case UrlSyntax.PYTHON:
            return _python_candidates(root), python_names_bound_by
        case UrlSyntax.GO:
            return _go_candidates(root), _go_names_bound_by
        case UrlSyntax.JS_TS:
            return _js_candidates(root), _js_names_bound_by
    return _class_candidates(root, grammar), _class_names_bound_by


def module_url_constants(
    root: Node, grammar: UrlGrammar, imported: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Module-level string constants a request URL may fold, by name."""
    candidates, binder = _candidates(root, grammar)
    if not candidates and not imported:
        return {}
    bound: Counter[str] = Counter()
    for node in _walk(root):
        if _is_python_star_import(node):
            return {}
        bound.update(binder(node))
    constants = {
        name: value for name, value in (imported or {}).items() if bound[name] == 1
    }
    # Source order, so a constant built from an earlier one
    # (`API = HOST + "/api"`) folds too.
    for name, value in candidates:
        if bound[name] != 1:
            continue
        rendered = _render(value, grammar, constants)
        if rendered.literal and rendered.static:
            constants[name] = rendered.text
    return constants


def _walk(root: Node) -> Iterator[Node]:
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.named_children)


def _render(
    node: Node, grammar: UrlGrammar, constants: Mapping[str, str]
) -> RenderedText:
    parts: list[str] = []
    literal = False
    static = True
    for operand in _concat_operands(node, grammar):
        rendered = _render_operand(operand, grammar, constants)
        parts.append(rendered.text)
        literal = literal or rendered.literal
        static = static and rendered.static
    return RenderedText("".join(parts), literal, static)


def _render_operand(
    node: Node, grammar: UrlGrammar, constants: Mapping[str, str]
) -> RenderedText:
    text = decode_node_text(node.text) if node.text is not None else ""
    if (
        node.type in (cs.TS_IDENTIFIER, cs.TS_SHORTHAND_PROPERTY_IDENTIFIER)
        and text in constants
    ):
        return RenderedText(constants[text], True, True)
    if grammar.syntax is UrlSyntax.GO and node.type == cs.TS_GO_RAW_STRING:
        raw = string_parts(node, cs.TS_GO_RAW_STRING, cs.TS_GO_RAW_STRING_CONTENT)
        if raw is not None:
            return raw
    rendered = string_parts(
        node,
        grammar.string_type,
        grammar.content_type,
        template_type=grammar.template_type,
        substitution_type=grammar.substitution_type,
        constants=constants,
    )
    if rendered is not None:
        return rendered
    return RenderedText(placeholder(text), False, False)


def _concat_operands(node: Node, grammar: UrlGrammar) -> list[Node]:
    # `a + b + c` nests to the left; a parenthesised operand is one value.
    # Iterative, so a long generated chain cannot exhaust the stack.
    operands: list[Node] = []
    stack = [node]
    while stack:
        current = _unparenthesised(stack.pop())
        left = current.child_by_field_name(cs.FIELD_LEFT)
        right = current.child_by_field_name(cs.FIELD_RIGHT)
        operator = current.child_by_field_name(cs.FIELD_OPERATOR)
        if (
            current.type == grammar.concat_type
            and left is not None
            and right is not None
            and operator is not None
            and operator.type == URL_CONCAT_OPERATOR
        ):
            stack.extend((right, left))
        else:
            operands.append(current)
    return operands


def _unparenthesised(node: Node) -> Node:
    while node.type == cs.TS_PARENTHESIZED_EXPRESSION and len(node.named_children) == 1:
        node = node.named_children[0]
    return node


def _is_python_star_import(node: Node) -> bool:
    # Star imports may bind any name (including before a later module constant).
    return node.type == cs.TS_PY_IMPORT_FROM_STATEMENT and any(
        child.type == cs.TS_WILDCARD_IMPORT for child in node.named_children
    )


def _python_candidates(root: Node) -> list[tuple[str, Node]]:
    # `NAME = <value>` (optionally annotated) as a module-level statement.
    candidates: dict[str, Node] = {}
    for statement in root.named_children:
        if statement.type != cs.TS_PY_EXPRESSION_STATEMENT:
            continue
        assignments = statement.named_children
        if len(assignments) != 1 or assignments[0].type != cs.TS_PY_ASSIGNMENT:
            continue
        name = assignments[0].child_by_field_name(cs.FIELD_LEFT)
        value = assignments[0].child_by_field_name(cs.FIELD_RIGHT)
        if (
            name is not None
            and name.type == cs.TS_PY_IDENTIFIER
            and name.text is not None
            and value is not None
        ):
            candidates[decode_node_text(name.text)] = value
    return list(candidates.items())


def _js_candidates(root: Node) -> list[tuple[str, Node]]:
    # `const NAME = <value>` at module level, exported or not; a `let` or
    # `var` can be reassigned anywhere and never qualifies.
    candidates: list[tuple[str, Node]] = []
    for statement in root.named_children:
        declaration = _js_const_declaration(statement)
        if declaration is None:
            continue
        for declarator in declaration.named_children:
            if (binding := _js_declarator_binding(declarator)) is not None:
                candidates.append(binding)
    return candidates


def _js_const_declaration(statement: Node) -> Node | None:
    declaration = (
        statement.child_by_field_name(cs.FIELD_DECLARATION)
        if statement.type == cs.TS_EXPORT_STATEMENT
        else statement
    )
    if declaration is None or declaration.type != cs.TS_LEXICAL_DECLARATION:
        return None
    kind = declaration.child_by_field_name(cs.FIELD_KIND)
    if kind is None or kind.type != cs.JS_CONST_KEYWORD:
        return None
    return declaration


def _js_declarator_binding(declarator: Node) -> tuple[str, Node] | None:
    if declarator.type != cs.TS_VARIABLE_DECLARATOR:
        return None
    name = declarator.child_by_field_name(cs.FIELD_NAME)
    value = declarator.child_by_field_name(cs.FIELD_VALUE)
    if (
        name is None
        or name.type != cs.TS_IDENTIFIER
        or name.text is None
        or value is None
    ):
        return None
    return decode_node_text(name.text), value


_JS_NAMED_DEFINITIONS = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION,
        cs.TS_CLASS_DECLARATION,
        cs.TS_CLASS_EXPRESSION,
    }
)


# Fixed field holding the pattern a node binds.
_JS_BINDING_FIELDS: dict[str, str] = {
    cs.TS_VARIABLE_DECLARATOR: cs.FIELD_NAME,
    cs.TS_ARROW_FUNCTION: cs.FIELD_PARAMETER,
    cs.TS_JS_CATCH_CLAUSE: cs.FIELD_PARAMETER,
    cs.TS_JS_FOR_IN_STATEMENT: cs.FIELD_LEFT,
    cs.TS_JS_ASSIGNMENT_EXPRESSION: cs.FIELD_LEFT,
    **dict.fromkeys(_JS_NAMED_DEFINITIONS, cs.FIELD_NAME),
}


def _js_binding_field(node: Node) -> str | None:
    if node.type == cs.TS_IMPORT_SPECIFIER:
        return (
            cs.FIELD_ALIAS
            if node.child_by_field_name(cs.FIELD_ALIAS) is not None
            else cs.FIELD_NAME
        )
    return _JS_BINDING_FIELDS.get(node.type)


def _js_names_bound_by(node: Node) -> set[str]:
    # Names bound by one JS/TS node: declarators, parameters, definitions,
    # catch/loop targets, imports, and plain reassignments.
    field = _js_binding_field(node)
    if field is not None:
        target = node.child_by_field_name(field)
        return js_ts_pattern_names(target) if target is not None else set()
    if node.type == cs.TS_JS_FORMAL_PARAMETERS:
        names: set[str] = set()
        for parameter in node.named_children:
            pattern = parameter.child_by_field_name(cs.TS_FIELD_PATTERN) or parameter
            names |= js_ts_pattern_names(pattern)
        return names
    if node.type in (cs.TS_IMPORT_CLAUSE, cs.TS_NAMESPACE_IMPORT):
        return {
            decode_node_text(child.text)
            for child in node.named_children
            if child.type == cs.TS_IDENTIFIER and child.text is not None
        }
    return set()


def client_url(
    target: Node | None,
    base: Node | None,
    grammar: UrlGrammar,
    constants: Mapping[str, str],
) -> str:
    """Join a known relative path as HTTPX and axios do, keeping any base path."""
    path = url_target(target, grammar, constants)
    if (
        path == DYNAMIC_TARGET
        or URL_SCHEME_SEPARATOR in path
        or path.startswith(URL_NETWORK_PATH)
    ):
        return path
    if base is None:
        return DYNAMIC_TARGET
    prefix = url_target(base, grammar, constants)
    if prefix == DYNAMIC_TARGET or path.startswith(URL_PLACEHOLDER_START):
        return DYNAMIC_TARGET
    return (
        prefix.rstrip(cs.SEPARATOR_SLASH)
        + cs.SEPARATOR_SLASH
        + path.lstrip(cs.SEPARATOR_SLASH)
    )


def _changed_defaults(node: Node) -> str | None:
    if node.type not in (
        cs.TS_JS_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
    ):
        return None
    target = node.child_by_field_name(cs.TS_FIELD_LEFT)
    if target is None or target.type not in (
        cs.TS_MEMBER_EXPRESSION,
        cs.TS_SUBSCRIPT_EXPRESSION,
    ):
        return None
    # A const client still has mutable defaults. A write inside a callback
    # can precede any later request, regardless of source order.
    while target.type in (cs.TS_MEMBER_EXPRESSION, cs.TS_SUBSCRIPT_EXPRESSION):
        obj = target.child_by_field_name(cs.TS_FIELD_OBJECT)
        if obj is None:
            return None
        if obj.type == cs.TS_PY_IDENTIFIER:
            key = target.child_by_field_name(
                cs.FIELD_PROPERTY
            ) or target.child_by_field_name(cs.TS_FIELD_INDEX)
            if (safe_decode_text(key) or "").strip("\"'") == JS_DEFAULTS:
                return safe_decode_text(obj)
            return None
        target = obj
    return None


_AXIOS_CREATORS = (JS_AXIOS_CREATE, JS_AXIOS_DEFAULT_CREATE)


def axios_clients(
    root: Node, imports: dict[str, str]
) -> dict[str, tuple[Node, Node | None]]:
    """Single const bindings, with their lexical scope and baseURL expression."""
    factories = {
        name
        for name, module in imports.items()
        if module + cs.SEPARATOR_DOT + JS_CREATE in _AXIOS_CREATORS
    }
    if not factories:
        return {}
    clients: dict[str, tuple[Node, Node | None]] = {}
    changed: set[str] = set()
    counts: Counter[str] = Counter()
    for node in _walk(root):
        counts.update(_js_names_bound_by(node))
        if updated := _changed_defaults(node):
            changed.add(updated)
        if client := _axios_client(node, factories, imports):
            name, scope, base = client
            clients[name] = scope, base
    if any(counts[name] > 1 for name in factories):
        return {}
    return {
        name: (scope, None if name in changed else base)
        for name, (scope, base) in clients.items()
        if counts[name] == 1
    }


def _axios_client(
    node: Node, factories: set[str], imports: dict[str, str]
) -> tuple[str, Node, Node | None] | None:
    """The name, scope and base URL of one `const x = axios.create(…)`.

    A client without a known base still sends absolute URLs, and requests that
    name a base of their own.
    """
    if node.type != cs.TS_VARIABLE_DECLARATOR or not (
        binding := _js_declarator_binding(node)
    ):
        return None
    name, value = binding
    declaration = node.parent
    if not declaration or not _js_const_declaration(declaration):
        return None
    scope = declaration.parent
    if scope and scope.type == cs.TS_EXPORT_STATEMENT:
        scope = scope.parent
    if not scope or not _creates_axios(value, factories, imports):
        return None
    return name, scope, _axios_base(target_arg_node(value, 0), None)


def _creates_axios(value: Node, factories: set[str], imports: dict[str, str]) -> bool:
    if value.type != cs.TS_CALL_EXPRESSION or not (raw := call_name(value)):
        return False
    known = raw.partition(cs.SEPARATOR_DOT)[0] in factories
    return known and normalise(raw, imports) in _AXIOS_CREATORS


def _axios_base(options: Node | None, base: Node | None) -> Node | None:
    if options is None:
        return base
    if options.type != cs.TS_OBJECT:
        return None
    for field in options.named_children:
        match field.type:
            case cs.TS_SPREAD_ELEMENT:
                base = None
            case cs.TS_SHORTHAND_PROPERTY_IDENTIFIER:
                base = field if safe_decode_text(field) == JS_BASE_URL else base
            case cs.TS_PAIR:
                base = _pair_base(field, base)
    return base


def _pair_base(pair: Node, base: Node | None) -> Node | None:
    key = pair.child_by_field_name(cs.FIELD_KEY)
    if key is not None and key.type == cs.TS_JS_COMPUTED_PROPERTY_NAME:
        return None
    named = (safe_decode_text(key) or "").strip("\"'") == JS_BASE_URL
    return pair.child_by_field_name(cs.FIELD_VALUE) if named else base


def axios_request_base(call: Node, verb: str, base: Node | None) -> Node | None:
    config_index = 2 if verb in JS_AXIOS_DATA_VERBS else 1
    return _axios_base(target_arg_node(call, config_index), base)
