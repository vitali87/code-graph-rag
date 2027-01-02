"""Shared JS/TS tree-sitter AST helpers used across structural checks and parsers.

Lives under `codebase_rag.utils` (outside `codebase_rag.parsers`) so CLI
startup stays free of the parser package.
"""

from collections.abc import Iterator
from pathlib import Path

from tree_sitter import Node

from .. import constants as cs
from ..engine_frame import require_engine
from ..parser_loader import load_parsers

JS_FUNCTION_TYPES: frozenset[str] = frozenset(cs.JS_TS_FUNCTION_NODES)

JS_CLASS_TYPES: frozenset[str] = frozenset(
    {
        cs.TS_CLASS_DECLARATION,
        cs.TS_ABSTRACT_CLASS_DECLARATION,
        cs.TS_CLASS_EXPRESSION,
    }
)

JS_VALUE_DECLARATIONS: frozenset[str] = frozenset(
    {
        cs.TS_LEXICAL_DECLARATION,
        cs.TS_VARIABLE_DECLARATION,
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_CLASS_DECLARATION,
    }
)

JS_HOISTED_DECLARATIONS: frozenset[str] = frozenset(
    {cs.TS_FUNCTION_DECLARATION, cs.TS_GENERATOR_FUNCTION_DECLARATION}
)

JS_NAMED_DEFAULT_DECL_TYPES: frozenset[str] = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_CLASS_DECLARATION,
        cs.TS_ABSTRACT_CLASS_DECLARATION,
    }
)

JS_TOP_LEVEL_NODE_TYPES: frozenset[str] = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_CLASS_DECLARATION,
        cs.TS_ABSTRACT_CLASS_DECLARATION,
        cs.TS_INTERFACE_DECLARATION,
        cs.TS_TYPE_ALIAS_DECLARATION,
        cs.TS_ENUM_DECLARATION,
    }
)

_JS_NAMED_DECL_TYPES: frozenset[str] = JS_TOP_LEVEL_NODE_TYPES | {
    cs.TS_INTERNAL_MODULE,
    "module",
}

TS_DECLARATIONS_WITHOUT_VALUES: frozenset[str] = cs.TS_TYPE_ONLY_EXPORT_DECLARATIONS | {
    cs.TS_AMBIENT_DECLARATION
}

JS_RESOLVE_EXTS: tuple[str, ...] = (
    ".ts",
    ".tsx",
    ".d.ts",
    ".mts",
    ".d.mts",
    ".cts",
    ".d.cts",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".json",
)

JS_EXPLICIT_FILE_EXTS: frozenset[str] = frozenset(JS_RESOLVE_EXTS)


def node_text(node: Node | None) -> str:
    """UTF-8 text of `node`, or empty string when missing."""
    if node is None or node.text is None:
        return ""
    return node.text.decode(cs.ENCODING_UTF8, errors=cs.DECODE_ERRORS_REPLACE)


def field_text(node: Node, field: str) -> str:
    """Text of `node`'s named field child, or empty string when absent."""
    return node_text(node.child_by_field_name(field))


def source_specifier(stmt: Node) -> str:
    """Unquoted module specifier from an import/export statement's `source` field."""
    return field_text(stmt, cs.FIELD_SOURCE).strip("\"'`")


def parse_js_ts(
    text: str, language: cs.SupportedLanguage, *, allow_errors: bool = False
) -> Node | None:
    """Parse JS/TS source with tree-sitter, optionally rejecting syntax-error trees."""
    parser = load_parsers()[0].get(language)
    if parser is None:
        return None
    root = parser.parse(text.encode(cs.ENCODING_UTF8)).root_node
    return None if (not allow_errors and root.has_error) else root


def is_commonjs(text: str, language: cs.SupportedLanguage) -> bool:
    """Whether a JS/TS module publishes its values through CommonJS alone.

    An `import` or a type-only export beside `module.exports` leaves it
    CommonJS; any value export statement makes its ES exports its whole API.
    """
    return require_engine().js_ts_is_commonjs(text.encode(cs.ENCODING_UTF8), language)


def has_type_token(node: Node) -> bool:
    """Whether `node` carries TypeScript's `type` modifier as a direct child."""
    return any(child.type == cs.TS_TYPE_ONLY_TOKEN for child in node.children)


def is_default_export(statement: Node) -> bool:
    return any(child.type == cs.TS_EXPORT_DEFAULT for child in statement.children)


def is_star_reexport(stmt: Node) -> bool:
    return any(c.type == "*" for c in stmt.children) and not any(
        c.type == "namespace_export" for c in stmt.named_children
    )


def clause_specifier_pairs(clause: Node) -> Iterator[tuple[str, str]]:
    """Yield `(orig, alias_or_orig)` for each specifier in `named_imports` or `export_clause`."""
    for spec in clause.named_children:
        if orig := field_text(spec, cs.FIELD_NAME):
            bound = field_text(spec, cs.FIELD_ALIAS) or orig
            yield orig, bound


def _named_import_specifiers(import_clause: Node) -> Iterator[Node]:
    for part in import_clause.named_children:
        if part.type == cs.TS_NAMED_IMPORTS:
            yield from part.named_children


def specifier_nodes(statement: Node) -> Iterator[Node]:
    """Yield each `{ ... }` specifier node of an import or export statement."""
    for child in statement.named_children:
        if child.type == cs.TS_EXPORT_CLAUSE:
            yield from child.named_children
        elif child.type == cs.TS_IMPORT_CLAUSE:
            yield from _named_import_specifiers(child)


def statement_specifiers(statement: Node) -> Iterator[tuple[str, str, bool]]:
    """Yield `(orig, bound, type_only)` for each `{ ... }` specifier of `statement`."""
    for spec in specifier_nodes(statement):
        if name := field_text(spec, cs.FIELD_NAME):
            bound = field_text(spec, cs.FIELD_ALIAS) or name
            yield name, bound, has_type_token(spec)


def imported_specifier_nodes(statement: Node) -> Iterator[tuple[str, Node]]:
    """Yield `(orig_name, name_node)` for each `{ ... }` specifier of `statement`."""
    for spec in specifier_nodes(statement):
        name_node = spec.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and (name := node_text(name_node)):
            yield name, name_node


def namespace_identifier_names(node: Node) -> Iterator[str]:
    """Yield identifier names inside a `namespace_import` or `namespace_export` node."""
    for sub in node.named_children:
        if sub.type == cs.TS_IDENTIFIER and (name := node_text(sub)):
            yield name


def _import_clause_part_names(part: Node) -> Iterator[str]:
    match part.type:
        case cs.TS_IDENTIFIER:
            if name := node_text(part):
                yield name
        case cs.TS_NAMESPACE_IMPORT:
            yield from namespace_identifier_names(part)
        case cs.TS_NAMED_IMPORTS:
            for _orig, bound in clause_specifier_pairs(part):
                yield bound


def import_clause_local_names(statement: Node) -> Iterator[str]:
    """Yield every local name bound by an `import_statement`."""
    for child in statement.named_children:
        if child.type == cs.TS_IMPORT_CLAUSE:
            for part in child.named_children:
                yield from _import_clause_part_names(part)


def _import_clause_imported_names(clause: Node) -> Iterator[str]:
    for part in clause.named_children:
        if part.type == cs.TS_IDENTIFIER:
            yield cs.JS_DEFAULT_EXPORT_NAME
        elif part.type == cs.TS_NAMED_IMPORTS:
            for orig, _bound in clause_specifier_pairs(part):
                yield orig


def statement_imported_names(statement: Node) -> list[str]:
    """List exported names referenced by an import or re-export statement (including `default`)."""
    names: list[str] = []
    for child in statement.named_children:
        if child.type == cs.TS_IMPORT_CLAUSE:
            names.extend(_import_clause_imported_names(child))
        elif child.type == cs.TS_EXPORT_CLAUSE:
            names.extend(orig for orig, _bound in clause_specifier_pairs(child))
    return names


def js_pattern_names(node: Node | None) -> Iterator[str]:
    """Yield identifier names bound by a JS/TS binding/destructuring pattern."""
    if node is None:
        return
    if node.type in (
        cs.TS_IDENTIFIER,
        cs.TS_SHORTHAND_PROPERTY_IDENTIFIER_PATTERN,
        cs.TS_SHORTHAND_PROPERTY_IDENTIFIER,
    ):
        if name := node_text(node):
            yield name
        return
    if node.type == cs.TS_PAIR_PATTERN:
        yield from js_pattern_names(node.child_by_field_name(cs.FIELD_VALUE))
        return
    if node.type in (
        cs.TS_ASSIGNMENT_PATTERN,
        cs.TS_REQUIRED_PARAMETER,
        cs.TS_OPTIONAL_PARAMETER,
    ):
        pattern = node.child_by_field_name("pattern") or node.child_by_field_name(
            cs.FIELD_LEFT
        )
        yield from js_pattern_names(pattern)
        return
    if node.type in (cs.TS_OBJECT_PATTERN, cs.TS_ARRAY_PATTERN, cs.TS_REST_PATTERN):
        for child in node.named_children:
            yield from js_pattern_names(child)


def _var_decl_pattern_names(node: Node) -> Iterator[str]:
    for child in node.named_children:
        if child.type == cs.TS_VARIABLE_DECLARATOR:
            yield from js_pattern_names(child.child_by_field_name(cs.FIELD_NAME))


def js_decl_names(node: Node) -> Iterator[str]:
    """Yield all declared names (values, TS types, ambient, destructured vars) of `node`."""
    if node.type in _JS_NAMED_DECL_TYPES:
        if name := field_text(node, cs.FIELD_NAME):
            yield name
        return
    if node.type in (cs.TS_LEXICAL_DECLARATION, cs.TS_VARIABLE_DECLARATION):
        yield from _var_decl_pattern_names(node)
        return
    if node.type == cs.TS_AMBIENT_DECLARATION:
        for child in node.named_children:
            yield from js_decl_names(child)


def js_value_names(node: Node) -> Iterator[str]:
    """Yield runtime value names bound by a declaration or identifier (no destructuring)."""
    if node.type == cs.TS_IDENTIFIER:
        yield node_text(node)
        return
    if name := field_text(node, cs.FIELD_NAME):
        yield name
        return
    for declarator in node.named_children:
        target = declarator.child_by_field_name(cs.FIELD_NAME)
        if (
            declarator.type == cs.TS_VARIABLE_DECLARATOR
            and target is not None
            and target.type == cs.TS_IDENTIFIER
        ):
            yield node_text(target)


def js_default_decl_local_name(stmt: Node) -> str | None:
    """Local name of `export default function/class Name`, or None otherwise."""
    decl = stmt.child_by_field_name(cs.FIELD_DECLARATION)
    if decl is None or decl.type not in JS_NAMED_DEFAULT_DECL_TYPES:
        return None
    return field_text(decl, cs.FIELD_NAME) or None


def unwrap_js_expr(node: Node) -> Node:
    """Strip parentheses, TS casts (`as`, `satisfies`, `!`, `<T>x`), comma/assignment wrappers."""
    while (index := cs.JS_VALUE_WRAPPER_OPERAND.get(node.type)) is not None:
        operands = [c for c in node.named_children if c.type != cs.TS_COMMENT]
        if not operands:
            break
        node = operands[index]
    return node


def js_is_inert_value(node: Node) -> bool:
    """Whether `node` is a literal or primitive that cannot be called."""
    if node.type in cs.JS_INERT_VALUE_TYPES:
        return True
    operator = node.child_by_field_name(cs.FIELD_OPERATOR)
    return (
        node.type == cs.TS_BINARY_EXPRESSION
        and operator is not None
        and operator.type not in cs.JS_OPERAND_OPERATORS
    )


def js_default_value(statement: Node) -> Node | None:
    """The unwrapped expression of `export default <expression>`, or None."""
    value = statement.child_by_field_name(cs.FIELD_VALUE)
    if value is None or not is_default_export(statement):
        return None
    return unwrap_js_expr(value)


def js_relative_candidates(base: Path) -> list[Path]:
    """Candidate file paths for a relative or tsconfig-aliased JS/TS specifier."""
    candidates: list[Path] = []
    explicit_file = base.suffix in JS_EXPLICIT_FILE_EXTS
    if base.suffix:
        candidates.append(base)
        # TypeScript ESM lets `.ts` files import siblings as `./foo.js`.
        if base.suffix in (".js", ".mjs", ".cjs"):
            ts_ext = base.suffix.replace("j", "t")
            candidates.append(base.with_suffix(ts_ext))
            candidates.append(base.with_suffix(f".d{ts_ext}"))
            if base.suffix == ".js":
                candidates.append(base.with_suffix(".tsx"))
    if explicit_file:
        return candidates
    # Extensionless or non-JS dotted basenames like `./app.config`.
    base_str = str(base)
    candidates.extend(Path(f"{base_str}{ext}") for ext in JS_RESOLVE_EXTS)
    candidates.extend(base / f"index{ext}" for ext in JS_RESOLVE_EXTS)
    return candidates
