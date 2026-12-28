"""Named constants declared at module scope and on types (issue #1806).

The field and constant groups are independent. With both enabled, a Java
static final field has both labels under the same qualified name. A language
without an enumerator is not covered.

Python has no `const` keyword, so the enumerator is a naming heuristic plus an
explicit `Final` annotation. Measured on this repo by the issue's author:
**5,489 UPPER_CASE module-level assignments against 190 lowercase incidental
ones**, so the convention is followed closely enough to key on.
"""

from __future__ import annotations

import re
from collections.abc import Container, Iterator
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..services import IngestorProtocol
from .cpp.utils import extract_namespace_path
from .definition_docstring import extract_definition_docstring
from .field_nodes import (
    _ts_annotation_text,
    _type_text,
    dart_field_type,
    java_field_declarators,
)
from .js_ts.commonjs_exports import _pattern_identifiers
from .utils import safe_decode_text, safe_decode_with_fallback

# `MAX`, `MAX_SIZE`, `HTTP2_PREFACE`. A single leading uppercase letter, then
# uppercase, digits and underscores only -- so `Config` and `maxSize` are not
# constants while `X` is.
_UPPER_CASE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# `__all__`, `__version__`. Module dunders are machinery, not constants, and
# `__all__` in particular is a re-export list every module carries.
_DUNDER = re.compile(r"^__.*__$")
# `Final`, `Final[int]`, `typing.Final`, `t.Final[str]`. The annotation makes a
# constant regardless of case: `Final` is the language saying so explicitly,
# where UPPER_CASE is only a convention.
#
# The module prefix is matched loosely here and validated with
# `str.isidentifier()` below, rather than encoding Python's identifier rules in
# a character class. Identifiers may be non-ASCII (`café.Final` is legal), and
# an ASCII-only class silently refused one; but `[^\W\d]\w*` is still wrong,
# because `\w` rejects a combining mark, so the DECOMPOSED spelling of the same
# identifier (`cafe\u0301_mod`) failed while the precomposed one passed. Python
# accepts both and NFKC-normalises them to one name. `str.isidentifier()` is the
# authority; anything narrower is an approximation of it that drifts.
_FINAL_PREFIX = r"(?P<prefix>[^\s.\[\]]+(?:\.[^\s.\[\]]+)*\.)?"
_FINAL = re.compile(_FINAL_PREFIX + r"Final(?:\s*\[.*\])?$", re.DOTALL)
# The argument of a `Final[...]` wrapper, so `x: Final[int]` has type `int`.
_FINAL_ARG = re.compile(_FINAL_PREFIX + r"Final\s*\[(?P<arg>.*)\]$", re.DOTALL)


def _final_match(pattern: re.Pattern[str], annotation: str) -> re.Match[str] | None:
    """`pattern` matched against `annotation`, with the module prefix validated.

    The regex cannot decide what a Python identifier is -- that is
    `str.isidentifier()`, which accepts non-ASCII and decomposed forms alike.
    So the prefix is captured loosely and each dotted segment checked here; a
    prefix that is not a dotted run of identifiers is not a `Final` annotation.
    """
    match = pattern.match(annotation)
    if match is None:
        return None
    prefix = match.group("prefix")
    if prefix is not None and not all(
        segment.isidentifier() for segment in prefix.rstrip(".").split(".")
    ):
        return None
    return match


class DeclaredConstant(NamedTuple):
    name: str
    # Of the NAME: 1-based line, 0-based column, matching the owner node's own
    # convention and Parameter's and Field's.
    start_line: int
    start_col: int
    # The annotation as written with a `Final[...]` wrapper unwrapped, or None
    # when the assignment carries no annotation.
    type_name: str | None
    # The right-hand side as written and stripped, or None when it is longer
    # than `cs.CONSTANT_VALUE_MAX_CHARS`. Absent rather than truncated: a
    # truncated literal reads as a complete one, which is wrong in the
    # reassuring direction.
    value: str | None
    node: Node | None
    docstring: str | None = None
    # The namespaces around it in its file, written as in the names of the
    # functions beside it, so `a::MAX` and `b::MAX` stay two constants.
    namespace: str | None = None


def declared_constants(
    module_root: Node, language: cs.SupportedLanguage | None
) -> list[DeclaredConstant]:
    """Only direct declarations. Never descend into function or block scope."""
    if language == cs.SupportedLanguage.PYTHON:
        return python_declared_constants(module_root)
    if language == cs.SupportedLanguage.GO:
        return list(_go_constants(module_root))
    if language == cs.SupportedLanguage.RUST:
        return list(_rust_constants(module_root))
    if language == cs.SupportedLanguage.PHP:
        return list(_php_constants(module_root))
    if language == cs.SupportedLanguage.DART:
        return list(_dart_constants(module_root, member=False))
    if language == cs.SupportedLanguage.SCALA:
        return list(_scala_constants(module_root))
    if language == cs.SupportedLanguage.JULIA:
        return list(_julia_constants(module_root))
    if language == cs.SupportedLanguage.LUA:
        return list(_lua_constants(module_root))
    if language is not None and language in cs.C_FAMILY_LANGUAGES:
        return list(_c_family_constants(module_root, language, member=False))
    if language is not None and language in cs.JS_TS_LANGUAGES:
        return list(_js_ts_constants(module_root, language))
    return []


def _constant(
    statement: Node,
    name: Node,
    type_name: str | None,
    value: Node | None,
    doc: str | None,
    namespace: str | None = None,
) -> DeclaredConstant:
    return DeclaredConstant(
        safe_decode_with_fallback(name),
        name.start_point.row + 1,
        name.start_point.column,
        type_name,
        _value_text(value),
        statement,
        doc,
        namespace,
    )


def _go_constants(root: Node) -> Iterator[DeclaredConstant]:
    for group in root.named_children:
        if group.type == cs.TS_GO_CONST_DECLARATION:
            yield from _go_group_constants(group)


def _go_group_constants(group: Node) -> Iterator[DeclaredConstant]:
    shared = extract_definition_docstring(group, cs.SupportedLanguage.GO)
    type_name = None
    for spec in group.named_children:
        if spec.type != cs.TS_GO_CONST_SPEC:
            continue
        own = extract_definition_docstring(spec, cs.SupportedLanguage.GO)
        doc = "\n\n".join(text for text in (shared, own) if text) or None
        # An omitted expression list repeats the preceding spec's type.
        # Keep the source value absent: iota can change on every line.
        values: list[Node] = []
        if expressions := spec.child_by_field_name(cs.FIELD_VALUE):
            type_name = _type_text(spec.child_by_field_name(cs.FIELD_TYPE))
            values = _without_comments(expressions)
        names = [
            n
            for n in spec.children_by_field_name(cs.FIELD_NAME)
            if n.type == cs.TS_GO_IDENTIFIER
        ]
        for name, value in _paired(names, values):
            if not name.is_missing and safe_decode_text(name) != cs.GO_BLANK_IDENTIFIER:
                yield _constant(spec, name, type_name, value, doc)


def _without_comments(parent: Node) -> list[Node]:
    return [child for child in parent.named_children if child.type != cs.TS_COMMENT]


def _paired(
    names: list[Node], values: list[Node]
) -> Iterator[tuple[Node, Node | None]]:
    # One value for several names (a call's results) is no one name's own.
    if len(names) == len(values):
        yield from zip(names, values, strict=True)
    else:
        yield from ((name, None) for name in names)


def _rust_constants(root: Node) -> Iterator[DeclaredConstant]:
    for item in root.named_children:
        if item.type not in (cs.TS_RS_CONST_ITEM, cs.TS_RS_STATIC_ITEM):
            continue
        if any(c.type == cs.TS_RS_MUTABLE_SPECIFIER for c in item.named_children):
            continue
        name = item.child_by_field_name(cs.FIELD_NAME)
        if (
            name is None
            or name.is_missing
            or safe_decode_text(name) == cs.CHAR_UNDERSCORE
        ):
            continue
        yield _constant(
            item,
            name,
            _type_text(item.child_by_field_name(cs.FIELD_TYPE)),
            item.child_by_field_name(cs.FIELD_VALUE),
            extract_definition_docstring(item, cs.SupportedLanguage.RUST),
        )


def _js_ts_constants(
    root: Node, language: cs.SupportedLanguage
) -> Iterator[DeclaredConstant]:
    for outer in root.named_children:
        if (statement := _js_const_statement(outer)) is None:
            continue
        doc = extract_definition_docstring(statement, language)
        for binding in statement.named_children:
            if binding.type == cs.TS_VARIABLE_DECLARATOR:
                yield from _js_binding_constants(binding, doc)


def _js_const_statement(outer: Node) -> Node | None:
    """The `const` declaration a module-level statement is or wraps."""
    statement: Node | None = outer
    if outer.type == cs.TS_EXPORT_STATEMENT:
        statement = outer.child_by_field_name(cs.FIELD_DECLARATION)
    if statement is not None and statement.type == cs.TS_AMBIENT_DECLARATION:
        statement = _child(statement, cs.TS_LEXICAL_DECLARATION)
    if statement is None or statement.type != cs.TS_LEXICAL_DECLARATION:
        return None
    kind = statement.child_by_field_name(cs.FIELD_KIND)
    return statement if kind is not None and kind.type == cs.JS_CONST_KEYWORD else None


def _js_binding_constants(binding: Node, doc: str | None) -> Iterator[DeclaredConstant]:
    target = binding.child_by_field_name(cs.FIELD_NAME)
    # A destructuring pattern's initializer and annotation describe
    # the entire object, not any one of the names it binds.
    direct = target is not None and target.type == cs.TS_IDENTIFIER
    value = binding.child_by_field_name(cs.FIELD_VALUE) if direct else None
    type_name = _ts_annotation_text(binding) if direct else None
    for name in _pattern_identifiers(target):
        if not name.is_missing:
            yield _constant(binding, name, type_name, value, doc)


def _java_constants(owner: Node) -> Iterator[DeclaredConstant]:
    for field, declarator in java_field_declarators(owner):
        if not field.is_static or (
            field.node.type != cs.TS_JAVA_CONSTANT_DECLARATION
            and cs.JAVA_MODIFIER_FINAL not in field.modifiers
        ):
            continue
        yield DeclaredConstant(
            field.name,
            field.start_line,
            field.start_col,
            field.type_name,
            _value_text(declarator.child_by_field_name(cs.FIELD_VALUE)),
            field.node,
            extract_definition_docstring(field.node, cs.SupportedLanguage.JAVA),
        )


def _child(parent: Node, kind: str) -> Node | None:
    return next((c for c in parent.named_children if c.type == kind), None)


def _after_name(name: Node) -> Node | None:
    """An initializer that has no value field in its grammar."""
    value = name.next_named_sibling
    while value is not None and value.type == cs.TS_COMMENT:
        value = value.next_named_sibling
    return value


def _php_constants(
    scope: Node, namespace: str | None = None
) -> Iterator[DeclaredConstant]:
    for statement in scope.named_children:
        # `namespace App { ... }` holds its declarations; `namespace App;`
        # stands beside them and is no part of their names.
        if (
            statement.type == cs.TS_PHP_NAMESPACE_DEFINITION
            and (body := statement.child_by_field_name(cs.FIELD_BODY)) is not None
        ):
            name = statement.child_by_field_name(cs.FIELD_NAME)
            yield from _php_constants(body, safe_decode_text(name) if name else None)
            continue
        if statement.type != cs.TS_PHP_CONST_DECLARATION:
            continue
        doc = extract_definition_docstring(statement, cs.SupportedLanguage.PHP)
        type_name = _type_text(statement.child_by_field_name(cs.FIELD_TYPE))
        for entry in statement.named_children:
            if entry.type == cs.TS_PHP_CONST_ELEMENT and (
                name := _child(entry, cs.TS_PHP_NAME)
            ):
                yield _constant(
                    statement, name, type_name, _after_name(name), doc, namespace
                )


def _csharp_constants(body: Node) -> Iterator[DeclaredConstant]:
    for field in body.named_children:
        if field.type != cs.TS_CSHARP_FIELD_DECLARATION or not any(
            c.type == cs.TS_CSHARP_MODIFIER
            and safe_decode_text(c) == cs.CSHARP_CONST_MODIFIER
            for c in field.named_children
        ):
            continue
        declaration = _child(field, cs.TS_CSHARP_VARIABLE_DECLARATION)
        if declaration is None:
            continue
        doc = extract_definition_docstring(field, cs.SupportedLanguage.CSHARP)
        type_name = _type_text(declaration.child_by_field_name(cs.FIELD_TYPE))
        for binding in declaration.named_children:
            if binding.type == cs.TS_CSHARP_VARIABLE_DECLARATOR and (
                name := binding.child_by_field_name(cs.FIELD_NAME)
            ):
                yield _constant(field, name, type_name, _after_name(name), doc)


def _dart_constants(scope: Node, *, member: bool) -> Iterator[DeclaredConstant]:
    read = _dart_member_entries if member else _dart_module_entries
    for statement in scope.named_children:
        entries, type_name = read(statement)
        if entries is None or entries.type != cs.TS_DART_STATIC_FINAL_DECLARATION_LIST:
            continue
        doc = extract_definition_docstring(statement, cs.SupportedLanguage.DART)
        for binding in entries.named_children:
            if binding.type == cs.TS_DART_STATIC_FINAL_DECLARATION and (
                name := _child(binding, cs.TS_DART_IDENTIFIER)
            ):
                yield _constant(statement, name, type_name, _after_name(name), doc)


def _dart_member_entries(statement: Node) -> tuple[Node | None, str | None]:
    # Inside a class the declaration owns the marker, optional type and list.
    kinds = {c.type for c in statement.children}
    if (
        statement.type != cs.TS_DART_DECLARATION
        or cs.TS_STATIC not in kinds
        or kinds.isdisjoint((cs.TS_DART_CONST_BUILTIN, cs.TS_DART_FINAL_BUILTIN))
    ):
        return None, None
    return (
        _child(statement, cs.TS_DART_STATIC_FINAL_DECLARATION_LIST),
        dart_field_type(statement.children),
    )


def _dart_module_entries(statement: Node) -> tuple[Node | None, str | None]:
    # At module level the three are siblings.
    if statement.type != cs.TS_DART_CONST_BUILTIN:
        return None, None
    entries = statement.next_named_sibling
    annotation = []
    while entries is not None and entries.type in cs.DART_CONSTANT_TYPE_PARTS:
        annotation.append(entries)
        entries = entries.next_named_sibling
    return entries, dart_field_type(annotation)


def _scala_constants(scope: Node) -> Iterator[DeclaredConstant]:
    for declaration in scope.named_children:
        if declaration.type != cs.TS_SCALA_VAL_DEFINITION:
            continue
        modifiers = _child(declaration, cs.TS_MODIFIERS)
        if modifiers is None or not any(
            c.type == cs.SCALA_FINAL for c in modifiers.children
        ):
            continue
        name = declaration.child_by_field_name(cs.FIELD_PATTERN)
        if name is not None and name.type == cs.TS_SCALA_IDENTIFIER:
            yield _constant(
                declaration,
                name,
                _type_text(declaration.child_by_field_name(cs.FIELD_TYPE)),
                declaration.child_by_field_name(cs.FIELD_VALUE),
                extract_definition_docstring(declaration, cs.SupportedLanguage.SCALA),
            )


def _julia_constants(root: Node) -> Iterator[DeclaredConstant]:
    for statement in root.named_children:
        if statement.type != "const_statement":
            continue
        assignment = _child(statement, cs.TS_JULIA_ASSIGNMENT)
        if assignment is None or assignment.named_child_count < 3:
            continue
        name = assignment.named_children[0]
        type_name = None
        if name.type == cs.TS_JULIA_TYPED_EXPRESSION and name.named_child_count == 2:
            type_name = _type_text(name.named_children[1])
            name = name.named_children[0]
        if name.type == cs.TS_JULIA_IDENTIFIER:
            yield _constant(
                statement, name, type_name, assignment.named_children[-1], None
            )


def _lua_constants(root: Node) -> Iterator[DeclaredConstant]:
    for statement in root.named_children:
        if statement.type != cs.TS_LUA_VARIABLE_DECLARATION:
            continue
        assignment = _child(statement, cs.TS_LUA_ASSIGNMENT_STATEMENT)
        if assignment is None:
            continue
        targets = _child(assignment, cs.TS_LUA_VARIABLE_LIST)
        expressions = _child(assignment, cs.TS_LUA_EXPRESSION_LIST)
        if targets is None or expressions is None:
            continue
        doc = extract_definition_docstring(statement, cs.SupportedLanguage.LUA)
        names = [c for c in targets.named_children if c.type == cs.TS_LUA_IDENTIFIER]
        for name, value in _paired(names, _without_comments(expressions)):
            if _is_lua_const(name):
                yield _constant(statement, name, None, value, doc)


def _is_lua_const(name: Node) -> bool:
    """Whether the variable is marked `<const>`."""
    attr = _after_name(name)
    return (
        attr is not None
        and attr.type == cs.TS_ATTRIBUTE
        and safe_decode_text(_child(attr, cs.TS_LUA_IDENTIFIER))
        == cs.LUA_CONST_ATTRIBUTE
    )


def _c_family_constants(
    scope: Node, language: cs.SupportedLanguage, *, member: bool
) -> Iterator[DeclaredConstant]:
    pending = list(reversed(scope.named_children))
    while pending:
        declaration = pending.pop()
        if declaration.type in cs.CPP_CONSTANT_CONTAINER_TYPES:
            pending.extend(reversed(declaration.named_children))
        elif _is_c_family_constant(declaration, member):
            yield from _c_family_bindings(declaration, language, member)


def _has_specifier(declaration: Node, kind: str, words: Container[str | None]) -> bool:
    return any(
        c.type == kind and safe_decode_text(c) in words
        for c in declaration.named_children
    )


def _is_c_family_constant(declaration: Node, member: bool) -> bool:
    return (
        declaration.type in (cs.TS_CPP_DECLARATION, cs.TS_CPP_FIELD_DECLARATION)
        and _has_specifier(
            declaration, cs.TS_CPP_TYPE_QUALIFIER, cs.CPP_CONSTANT_QUALIFIERS
        )
        and (
            not member
            or _has_specifier(
                declaration, cs.TS_CPP_STORAGE_CLASS_SPECIFIER, (cs.CPP_KEYWORD_STATIC,)
            )
        )
    )


def _c_family_bindings(
    declaration: Node, language: cs.SupportedLanguage, member: bool
) -> Iterator[DeclaredConstant]:
    doc = extract_definition_docstring(declaration, language)
    type_name = _type_text(declaration.child_by_field_name(cs.FIELD_TYPE))
    # A member's class already names the namespaces around it.
    path = [] if member else extract_namespace_path(declaration)
    namespace = cs.SEPARATOR_DOT.join(path) or None
    for declarator in declaration.children_by_field_name(cs.FIELD_DECLARATOR):
        # In 'const int *p', const qualifies the pointee, not p.
        # Restrict this to simple bindings, excluding functions too.
        if declarator.type == cs.TS_CPP_INIT_DECLARATOR:
            name = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
            if name is not None and name.type == cs.TS_CPP_IDENTIFIER:
                value = declarator.child_by_field_name(cs.FIELD_VALUE)
                yield _constant(declaration, name, type_name, value, doc, namespace)
        elif member and declarator.type == cs.TS_CPP_FIELD_IDENTIFIER:
            value = _after_name(declarator)
            if value is not None and value.type == cs.TS_CPP_FIELD_IDENTIFIER:
                value = None
            yield _constant(declaration, declarator, type_name, value, doc)


def _member_constants(
    owner: Node, language: cs.SupportedLanguage
) -> Iterator[DeclaredConstant]:
    if language == cs.SupportedLanguage.JAVA:
        yield from _java_constants(owner)
        return
    body = owner.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return
    if language == cs.SupportedLanguage.CSHARP:
        yield from _csharp_constants(body)
    elif language == cs.SupportedLanguage.PHP:
        yield from _php_constants(body)
    elif language == cs.SupportedLanguage.DART:
        yield from _dart_constants(body, member=True)
    elif language == cs.SupportedLanguage.CPP:
        yield from _c_family_constants(body, language, member=True)
    elif (
        language == cs.SupportedLanguage.SCALA
        and owner.type == cs.TS_SCALA_OBJECT_DEFINITION
    ):
        yield from _scala_constants(body)


def python_declared_constants(root: Node) -> list[DeclaredConstant]:
    """Module-level constants of one Python module.

    MODULE SCOPE ONLY: direct children of the module node. A statement nested
    inside a module-level `if`, `try` or `with` is NOT included, even though it
    binds a module-level name -- a conditional definition has no single value,
    position or type, and picking one branch would be a silent choice. A
    constant declared inside a function or a class body is likewise out: a
    class member is a `Field` (issue #1805).

    A constant is an `expression_statement > assignment` whose target is a
    single bare identifier that is either

    * UPPER_CASE (`^[A-Z][A-Z0-9_]*$`), or
    * annotated `Final` / `Final[...]` / `typing.Final`, whatever its case.

    Skipped: tuple and list targets (`A, B = 1, 2` -- no one target owns the
    right-hand side), attribute targets (`obj.X = 1` binds no module name),
    augmented assignment (`X += 1` mutates, it does not declare), and dunders
    (`^__.*__$`, which covers `__all__` and `__version__`).
    """
    out: list[DeclaredConstant] = []
    for statement in root.children:
        assignment = _module_assignment(statement)
        if assignment is None:
            continue
        out.extend(_python_constants(assignment))
    return out


def _module_assignment(statement: Node) -> Node | None:
    """The `assignment` a module-level `expression_statement` holds, if any.

    `augmented_assignment` is a different node type and never matches, which
    is how `X += 1` is skipped.
    """
    if statement.type != cs.TS_PY_EXPRESSION_STATEMENT or not statement.children:
        return None
    assignment = statement.children[0]
    return assignment if assignment.type == cs.TS_PY_ASSIGNMENT else None


def _python_constants(assignment: Node) -> list[DeclaredConstant]:
    """Every constant a module-level assignment declares.

    Usually one. A CHAINED assignment (`MAX = MIN = 0`) declares several: the
    grammar nests a further `assignment` as the outer one's `right`, so each
    name binds the SAME innermost value. Walking the chain is what keeps
    `MAX.value` as `0` rather than the source text `MIN = 0` -- a malformed
    literal that reads as a valid one, which is the failure direction the
    value cap exists to avoid -- and what keeps `MIN` from being dropped
    entirely (local review).
    """
    names: list[Node] = []
    current = assignment
    while True:
        left = current.child_by_field_name(cs.FIELD_LEFT)
        if left is None:
            return []
        names.append(left)
        right = current.child_by_field_name(cs.FIELD_RIGHT)
        if right is None or right.type != cs.TS_PY_ASSIGNMENT:
            break
        current = right
    # The annotation belongs to the outermost target; a chained assignment
    # cannot carry one (`A: int = B = 1` is a syntax error), so reading it
    # from `assignment` is correct for both shapes.
    value = _value_text(current.child_by_field_name(cs.FIELD_RIGHT))
    out: list[DeclaredConstant] = []
    for left in names:
        constant = _python_constant(assignment, left, value)
        if constant is not None:
            out.append(constant)
    return out


def _python_constant(
    assignment: Node, left: Node, value: str | None
) -> DeclaredConstant | None:
    """One constant from one target of a module-level assignment."""
    # A tuple/list target or an `obj.X` attribute target is not a bare
    # identifier, so both fall out here.
    if left.type != cs.TS_PY_IDENTIFIER:
        return None
    name = safe_decode_text(left)
    if not name or _DUNDER.match(name):
        return None
    annotation = _annotation_text(assignment)
    is_final = annotation is not None and _final_match(_FINAL, annotation) is not None
    if not is_final and not _UPPER_CASE.match(name):
        return None
    return DeclaredConstant(
        name=name,
        start_line=left.start_point[0] + 1,
        start_col=left.start_point[1],
        type_name=_type_name(annotation),
        value=value,
        node=assignment,
    )


def _annotation_text(assignment: Node) -> str | None:
    """The annotation as written, or None when the assignment carries none."""
    type_node = assignment.child_by_field_name(cs.FIELD_TYPE)
    if type_node is None:
        return None
    return safe_decode_text(type_node) or None


def _type_name(annotation: str | None) -> str | None:
    """The declared type, with a `Final[...]` wrapper unwrapped to its argument.

    `x: Final[int]` declares an `int`; `x: Final` declares nothing, so it is
    None rather than the string "Final" -- a bare `Final` names no type and
    recording it would send `OF_TYPE` looking for a class called `Final`.
    """
    if annotation is None:
        return None
    match = _final_match(_FINAL_ARG, annotation)
    if match is not None:
        return match.group("arg").strip() or None
    if _final_match(_FINAL, annotation):
        return None
    return annotation


def _value_text(right: Node | None) -> str | None:
    """The right-hand side as written and stripped, capped by length.

    Over the cap the value is recorded as ABSENT rather than truncated: a
    generated lookup table can be megabytes on one line, and a truncated
    literal is indistinguishable from a complete one to every later reader.
    """
    if right is None:
        return None
    text = safe_decode_text(right)
    if not text:
        return None
    text = text.strip()
    if not text or len(text) > cs.CONSTANT_VALUE_MAX_CHARS:
        return None
    return text


# --- Emission -----------------------------------------------------------------
#
# The same shape as `field_nodes.emit_declared_fields`, with the Module as
# owner: gate on the capture selection, emit the node and its DEFINES_CONSTANT
# edge together (never one without the other, or the node orphans), and queue
# the annotation for the deferred OF_TYPE pass after Pass 2, when every project
# type is registered. Mirrored rather than shared so #1804's and #1805's
# modules are not edited from this branch; unifying the three is a follow-up.


class PendingConstantType(NamedTuple):
    """A constant's declared type, held until every file's types are registered."""

    constant_qn: str
    module_qn: str
    type_name: str
    # The owning file's relative path: scoped re-ingestion discards facts by
    # FILE, because two same-stem files (`foo.py`, `foo/__init__.py`) derive
    # one module qn from their paths (#1891 round 3, #1892).
    path: str


def emit_declared_constants(
    ingestor: IngestorProtocol,
    sink: list[PendingConstantType] | None,
    module_qn: str,
    module_root: Node,
    language: cs.SupportedLanguage | None,
    module_props: dict,
    *,
    owner_label: cs.NodeLabel = cs.NodeLabel.MODULE,
    owner_qn: str | None = None,
) -> int:
    """Constant nodes and DEFINES_CONSTANT edges for one module or class.

    Returns the count. Must be called AFTER the owner node is queued: a batch
    flush writes nodes before relationships, so an edge emitted first could
    match nothing (#1891's CodeRabbit finding at the method site).
    """
    rel_gate = getattr(ingestor, "rel_enabled", None)
    if callable(rel_gate) and not rel_gate(cs.RelationshipType.DEFINES_CONSTANT):
        return 0
    declared = (
        list(_member_constants(module_root, language))
        if owner_label != cs.NodeLabel.MODULE and language is not None
        else declared_constants(module_root, language)
    )
    return emit_constant_rows(
        ingestor,
        sink,
        module_qn,
        declared,
        module_props,
        owner_label=owner_label,
        owner_qn=owner_qn,
    )


def emit_constant_rows(
    ingestor: IngestorProtocol,
    sink: list[PendingConstantType] | None,
    module_qn: str,
    declared: list[DeclaredConstant],
    module_props: dict,
    *,
    owner_label: cs.NodeLabel = cs.NodeLabel.MODULE,
    owner_qn: str | None = None,
) -> int:
    """Write declarations from a Python tree or the engine's earlier Go read."""
    if not declared:
        return 0
    path = module_props.get(cs.KEY_PATH)
    absolute_path = module_props.get(cs.KEY_ABSOLUTE_PATH)
    owner_qn = owner_qn or module_qn
    owner = (owner_label.value, cs.KEY_QUALIFIED_NAME, owner_qn)
    # A repeated declaration (`THING: A = A()` then `THING = 1`) is ONE node:
    # the writes MERGE on the qualified name. But the merge is ADDITIVE, so
    # emitting both rows left the node carrying `type_name` from the first and
    # `value` from the second -- a state no source ever had (bot review). The
    # same applied to the type edge, which was emitted once per declaration.
    #
    # So collapse FIRST and emit once. Last in source order wins the whole
    # row, which is what the binding does at runtime, and an absent property
    # then genuinely clears rather than leaving the earlier one showing.
    final: dict[str, DeclaredConstant] = {}
    for constant in declared:
        if not constant.name:
            continue
        parts = (owner_qn, constant.namespace, constant.name)
        final[cs.SEPARATOR_DOT.join(part for part in parts if part)] = constant
    for constant_qn, constant in final.items():
        ingestor.ensure_node_batch(
            cs.NodeLabel.CONSTANT,
            _constant_props(constant, constant_qn, path, absolute_path),
        )
        ingestor.ensure_relationship_batch(
            owner,
            cs.RelationshipType.DEFINES_CONSTANT,
            (cs.NodeLabel.CONSTANT.value, cs.KEY_QUALIFIED_NAME, constant_qn),
        )
        if sink is not None and constant.type_name and isinstance(path, str):
            sink.append(
                PendingConstantType(constant_qn, module_qn, constant.type_name, path)
            )
    return len(final)


def _constant_props(
    constant: DeclaredConstant,
    constant_qn: str,
    path: object,
    absolute_path: object,
) -> dict:
    """The Constant node's properties; optional ones are absent, not None."""
    props: dict = {
        cs.KEY_QUALIFIED_NAME: constant_qn,
        cs.KEY_NAME: constant.name,
        cs.KEY_START_LINE: constant.start_line,
        cs.KEY_START_COL: constant.start_col,
    }
    if path is not None:
        props[cs.KEY_PATH] = path
    if absolute_path is not None:
        props[cs.KEY_ABSOLUTE_PATH] = absolute_path
    if constant.type_name:
        props[cs.KEY_TYPE_NAME] = constant.type_name
    if constant.docstring:
        props[cs.KEY_DOCSTRING] = constant.docstring
    if constant.value:
        props[cs.KEY_VALUE] = constant.value
    return props


__all__ = [
    "DeclaredConstant",
    "PendingConstantType",
    "declared_constants",
    "emit_declared_constants",
    "python_declared_constants",
]
