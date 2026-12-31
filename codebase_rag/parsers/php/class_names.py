"""The class a PHP `new` constructs, named the way PHP names it (issue #2466).

PHP resolves a class name at compile time from three things the call site
alone does not spell: the enclosing `namespace`, the `use` imports in force,
and a leading `\\` that opts out of both. These helpers apply those rules to
the syntax tree and hand back the fully qualified namespace path; the
resolver maps that path onto the module that declares it.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator, Mapping
from functools import lru_cache
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import LANGUAGE_FQN_SPECS
from ...utils.fqn_resolver import scoped_name_parts
from ..utils import safe_decode_text

ClassPath = tuple[str, ...]
# A scope's typed variables, keyed by the scope's byte span.
ScopeCache = dict[tuple[int, int], dict[str, ClassPath]]

# PHP folds A-Z only when comparing namespace, class and function names, so
# `use function app\text\FORMAT` binds to `App\Text\format`.
#
# NOT `str.casefold()`, which folds the full Unicode range: PHP treats
# identifiers differing outside ASCII as DISTINCT, so Unicode folding would
# match names the language does not, trading a missed binding for a wrong one.
# `str.lower()` has the same problem (Turkish dotless i, Kelvin sign).
_ASCII_FOLD = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")

WRITTEN_CLASS_TYPES = frozenset(
    {cs.TS_PHP_NAME, cs.TS_PHP_QUALIFIED_NAME, cs.TS_PHP_RELATIVE_NAME}
)
_USE_TARGET_TYPES = frozenset({cs.TS_PHP_NAME, cs.TS_PHP_QUALIFIED_NAME})
_DIRECTIVE_TYPES = frozenset(
    {cs.TS_PHP_NAMESPACE_DEFINITION, cs.TS_PHP_NAMESPACE_USE_DECLARATION}
)
# Bodies that open a variable scope of their own (or none, for a class).
_VARIABLE_SCOPE_TYPES = frozenset(cs.FQN_PHP_FUNCTION_TYPES)
_SCOPE_BARRIER_TYPES = _VARIABLE_SCOPE_TYPES | frozenset(cs.SPEC_PHP_CLASS_TYPES)
# The names of one file are asked for together, with a look into another file
# now and then. Few, as each entry keeps its file's whole tree in memory.
_SCOPES_KEPT = 8


def ascii_fold(name: str) -> str:
    """ASCII-lowercase `name` for PHP-style case-insensitive comparison."""
    return name.translate(_ASCII_FOLD)


def declared_name(path: ClassPath) -> str:
    """The absolute name PHP finds a function or class by, `\\app\\box`.

    A module waits on it wherever it wrote a name for one, bound or not: a
    declaration of the name in another file, a second one included, moves what
    the name binds to with no edge between the files to say so. It holds a
    namespace separator, so it is no simple name.
    """
    return ascii_fold(f"\\{'\\'.join(path)}")


def properties_of(declared: str) -> str:
    """The name a module waits on when it read a type from the properties of
    the class `declared_name` names. No edge says that it did, so every edit of
    a file that declares the class offers it."""
    return f"{declared}::$"


def name_token(node: Node) -> Node:
    """The parser's join point for a call or type, including qualified names."""
    if node.type == cs.TS_PHP_FUNCTION_CALL_EXPRESSION:
        node = node.child_by_field_name(cs.FIELD_FUNCTION) or node
    elif node.type == cs.TS_PHP_OBJECT_CREATION_EXPRESSION:
        node = next(
            (c for c in node.named_children if c.type in WRITTEN_CLASS_TYPES), node
        )
    elif (
        node.type in cs.PHP_MEMBER_CALL_TYPES
        or node.type == cs.TS_PHP_SCOPED_CALL_EXPRESSION
    ):
        node = node.child_by_field_name(cs.FIELD_NAME) or node
    if node.type in (cs.TS_PHP_QUALIFIED_NAME, cs.TS_PHP_RELATIVE_NAME):
        return next(
            (c for c in reversed(node.named_children) if c.type == cs.TS_PHP_NAME), node
        )
    return node


def new_expression_class_path(creation: Node) -> ClassPath | None:
    """The fully qualified path of the class `new` builds, `("App", "Box")`.

    None when the class is not written as a name: `new $cls`, `new class`,
    and `new self` / `static` / `parent`, which name a class by position.
    """
    written = next(
        (c for c in creation.named_children if c.type in WRITTEN_CLASS_TYPES), None
    )
    return written_class_path(written) if written is not None else None


class NameScope(NamedTuple):
    """What a class name written at one place is resolved with."""

    namespace: ClassPath
    imports: Mapping[str, ClassPath]


def name_scope(node: Node) -> NameScope:
    return _directives(_directive_holder(node)).before(node.start_byte)


def written_class_path(
    written: Node, names: NameScope | None = None
) -> ClassPath | None:
    """The fully qualified path a written class name compiles to.

    `Box` takes a `use` alias of its own namespace block or that block's
    namespace, `namespace\\Box` the block's namespace, `\\Box` is absolute.
    None for an empty name and for `self` / `static` / `parent`, which name a
    class by position. `names` spares a caller with many names of one place
    the search for what is in force there.
    """
    if written.type not in WRITTEN_CLASS_TYPES or not (
        text := safe_decode_text(written)
    ):
        return None
    segments = tuple(text.split(cs.PHP_NAMESPACE_SEPARATOR))
    if written.type == cs.TS_PHP_QUALIFIED_NAME and not segments[0]:
        return segments[1:]
    namespace, imports = names or name_scope(written)
    if written.type == cs.TS_PHP_RELATIVE_NAME:
        return (*namespace, *segments[1:])
    if written.type == cs.TS_PHP_NAME and (
        ascii_fold(text) in cs.PHP_RESERVED_CLASS_NAMES
    ):
        return None
    # Only the FIRST segment is looked up among the imports; a qualified
    # `Models\Box` extends whatever `Models` is bound to.
    if (imported := imports.get(ascii_fold(segments[0]))) is not None:
        return (*imported, *segments[1:])
    return (*namespace, *segments)


def declared_class_namespaces(root: Node, module_qn: str) -> dict[str, ClassPath]:
    """Each named class the file declares, keyed by the qn the definition pass
    registers it under, mapped to the namespace PHP declares it in.

    A file of braced blocks records no module-level namespace, and a class
    in one is registered under its block's name (`mod.Vendor.Box`), so only
    the declaration itself says which namespace a class belongs to.
    """
    spec = LANGUAGE_FQN_SPECS[cs.SupportedLanguage.PHP]
    declared: dict[str, ClassPath] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.TS_CLASS_DECLARATION and (
            parts := scoped_name_parts(node, spec, module_qn, None)
        ):
            qn = cs.SEPARATOR_DOT.join([module_qn, *parts])
            declared[qn] = name_scope(node).namespace
        stack.extend(node.named_children)
    return declared


def receiver_class_path(call: Node, scope_cache: ScopeCache) -> ClassPath | None:
    """The class a member call's receiver was built as, when the site shows it.

    `(new Box())->bump()` names it directly. `$b->bump()` does when every
    binding of `$b` in the enclosing callable is `$b = new Box(...)`; a
    parameter, a reassignment to anything else, or any other rebinding
    (`foreach`, `list()`, by-reference) leaves the receiver untyped.
    `scope_cache` holds each scope's answer, so one walk serves every call
    in it.
    """
    receiver = call.child_by_field_name(cs.FIELD_OBJECT)
    while receiver is not None and receiver.type == cs.TS_PARENTHESIZED_EXPRESSION:
        receiver = receiver.named_children[0] if receiver.named_children else None
    if receiver is None:
        return None
    if receiver.type == cs.TS_PHP_OBJECT_CREATION_EXPRESSION:
        return new_expression_class_path(receiver)
    if receiver.type != cs.TS_PHP_VARIABLE_NAME or not (
        name := _variable_identifier(receiver)
    ):
        return None
    scope = variable_scope(receiver)
    key = (scope.start_byte, scope.end_byte)
    if (classes := scope_cache.get(key)) is None:
        classes = scope_cache[key] = _scope_variable_classes(scope)
    return classes.get(name)


def _is_braced_namespace(node: Node) -> bool:
    return (
        node.type == cs.TS_PHP_NAMESPACE_DEFINITION
        and node.child_by_field_name(cs.FIELD_BODY) is not None
    )


def _directive_holder(node: Node) -> Node:
    """What holds the `namespace` and `use` statements in force at `node`: the
    braced `namespace A { ... }` around it, or the file."""
    holder = node
    while (parent := holder.parent) is not None:
        holder = parent
        if _is_braced_namespace(holder):
            break
    return holder


class _Directives:
    """The `namespace` and `use` statements of a file or a braced block.

    A statement `namespace A;` rules the file up to the next one, and its
    imports with it, and a `use` reaches only what is written after it. So
    what is in force depends on how many of them precede a place, and is read
    once for each such number.
    """

    __slots__ = ("_namespace", "_statements", "_starts", "_scopes")

    def __init__(self, holder: Node) -> None:
        self._namespace: ClassPath = ()
        statements = holder.named_children
        if _is_braced_namespace(holder):
            self._namespace = _declared_namespace(holder)
            body = holder.child_by_field_name(cs.FIELD_BODY)
            statements = body.named_children if body is not None else []
        self._statements = [s for s in statements if s.type in _DIRECTIVE_TYPES]
        self._starts = [s.start_byte for s in self._statements]
        self._scopes: dict[tuple[int, bool], NameScope] = {}

    def before(self, place: int, *, functions: bool = False) -> NameScope:
        """What is in force at the byte `place`, with the imports of classes or
        those of functions."""
        key = bisect_left(self._starts, place), functions
        if (scope := self._scopes.get(key)) is None:
            scope = self._scopes[key] = self._read(*key)
        return scope

    def _read(self, count: int, functions: bool) -> NameScope:
        namespace, uses = self._namespace, []
        for statement in self._statements[:count]:
            if statement.type == cs.TS_PHP_NAMESPACE_DEFINITION:
                namespace, uses = _declared_namespace(statement), []
            else:
                uses.append(statement)
        return NameScope(namespace, _imports(uses, functions=functions))


@lru_cache(maxsize=_SCOPES_KEPT)
def _directives(holder: Node) -> _Directives:
    return _Directives(holder)


def _declared_namespace(definition: Node) -> ClassPath:
    name = safe_decode_text(definition.child_by_field_name(cs.FIELD_NAME))
    return tuple(name.split(cs.PHP_NAMESPACE_SEPARATOR)) if name else ()


def global_import(clause: Node) -> tuple[str, str] | None:
    """An import without a module prefix may name a local declaration."""
    target = next(
        (c for c in clause.named_children if c.type in _USE_TARGET_TYPES), None
    )
    path = _path_of(target)
    if len(path) != 1:
        return None
    alias = safe_decode_text(clause.child_by_field_name(cs.FIELD_ALIAS))
    return path[0], alias or path[0]


def function_paths(call: Node) -> list[ClassPath]:
    """Candidates in lookup order for a literal PHP function call."""
    written = call.child_by_field_name(cs.FIELD_FUNCTION)
    if written is None or written.type not in WRITTEN_CLASS_TYPES:
        return []
    if written.type != cs.TS_PHP_NAME:
        # A qualified function uses the class/namespace imports for its
        # first segment. An absolute or namespace-relative name is fixed.
        path = written_class_path(written)
        return [path] if path else []
    name = safe_decode_text(written)
    if not name:
        return []
    namespace, imports = _directives(_directive_holder(written)).before(
        written.start_byte, functions=True
    )
    imported = imports.get(ascii_fold(name))
    if imported:
        return [imported]
    return [(*namespace, name), (name,)] if namespace else [(name,)]


def _imports(uses: list[Node], *, functions: bool) -> dict[str, ClassPath]:
    # Folded local name -> imported path, for class imports or function imports.
    imports: dict[str, ClassPath] = {}
    for declaration in uses:
        if _has_keyword(declaration, cs.TS_PHP_CONST):
            continue
        function_group = _has_keyword(declaration, cs.TS_PHP_FUNCTION)
        prefix, clauses = _use_clauses(declaration)
        for clause in clauses:
            if (
                _has_keyword(clause, cs.TS_PHP_CONST)
                or (function_group or _has_keyword(clause, cs.TS_PHP_FUNCTION))
                != functions
            ):
                continue
            target = next(
                (c for c in clause.named_children if c.type in _USE_TARGET_TYPES), None
            )
            if path := (*prefix, *_path_of(target)):
                alias = safe_decode_text(clause.child_by_field_name(cs.FIELD_ALIAS))
                imports[ascii_fold(alias or path[-1])] = path
    return imports


def _has_keyword(node: Node, keyword: str) -> bool:
    return any(child.type == keyword for child in node.children)


def _use_clauses(declaration: Node) -> tuple[ClassPath, list[Node]]:
    """The clauses of a `use`, and the prefix a group shares."""
    prefix: ClassPath = ()
    holder = declaration
    if (group := declaration.child_by_field_name(cs.FIELD_BODY)) is not None:
        # `use App\{Box, Models\Crate as C}`: the clauses extend the prefix.
        shared = (
            c for c in declaration.named_children if c.type == cs.TS_PHP_NAMESPACE_NAME
        )
        prefix, holder = _path_of(next(shared, None)), group
    return prefix, [
        clause
        for clause in holder.named_children
        if clause.type == cs.TS_PHP_NAMESPACE_USE_CLAUSE
    ]


def _path_of(node: Node | None) -> ClassPath:
    text = safe_decode_text(node)
    if not text:
        return ()
    # A `use` path is always resolved from the global namespace, so a
    # leading `\` changes nothing.
    return tuple(s for s in text.split(cs.PHP_NAMESPACE_SEPARATOR) if s)


def variable_scope(node: Node) -> Node:
    """The callable whose variables `node` names, or the file for top-level code."""
    scope = node
    while scope.parent is not None and scope.type not in _VARIABLE_SCOPE_TYPES:
        scope = scope.parent
    return scope


def variable_rebound(scope: Node, variable: Node) -> bool:
    """True when `scope`'s own body binds `variable` again.

    An assignment, a `foreach` target, a by-reference `use` and the like
    replace what the parameter held, so its declared type no longer says
    what the variable is (PR #3652 review).
    """
    body = scope.child_by_field_name(cs.FIELD_BODY)
    name = _variable_identifier(variable)
    if body is None or name is None:
        return False
    return name in _rebound_names(body)


@lru_cache(maxsize=_SCOPES_KEPT)
def _rebound_names(body: Node) -> frozenset[str]:
    return frozenset(
        name
        for variable in _scope_variables(body)
        if _is_bound(variable) and (name := _variable_identifier(variable))
    )


class Captured(NamedTuple):
    """How a closure takes a variable of the function it is written in."""

    by_reference: bool
    # An arrow function names none: it sees every variable around it.
    implicit: bool


def captured_variable(function: Node, name: str) -> Captured | None:
    """How `function` reads the outer variable `name`, None when it cannot."""
    if function.type == cs.TS_PHP_ARROW_FUNCTION:
        return Captured(False, True)
    for clause in function.named_children:
        if clause.type != cs.TS_PHP_CLOSURE_USE_CLAUSE:
            continue
        for child in clause.named_children:
            by_reference = child.type == cs.TS_PHP_BY_REF
            captured = next(iter(child.named_children), None) if by_reference else child
            if safe_decode_text(captured) == name:
                return Captured(by_reference, False)
    return None


def assigned_values(scope: Node) -> dict[str, list[Node | None]]:
    """What each variable of `scope`'s own body is given, in source order.

    None stands for a value the site does not show, as in a `foreach`.
    """
    values: dict[str, list[Node | None]] = {}
    body = _scope_body(scope)
    variables = _scope_variables(body) if body is not None else []
    for variable in sorted(variables, key=lambda found: found.start_byte):
        if (name := safe_decode_text(variable)) and _is_bound(variable):
            values.setdefault(name, []).append(_assigned_value(variable))
    return values


def _scope_body(scope: Node) -> Node | None:
    if scope.type in _VARIABLE_SCOPE_TYPES:
        return scope.child_by_field_name(cs.FIELD_BODY)
    return scope


def _scope_variable_classes(scope: Node) -> dict[str, ClassPath]:
    # Each variable every binding of which in `scope` is `$v = new C(...)` of
    # one class C, mapped to C's path.
    body = _scope_body(scope)
    if body is None:
        return {}
    untyped = _header_variable_names(scope, body)
    typed: dict[str, set[ClassPath]] = {}
    for name, bound in _variable_bindings(body):
        if bound:
            typed.setdefault(name, set()).add(bound)
        else:
            untyped.add(name)
    return {
        name: next(iter(paths))
        for name, paths in typed.items()
        if len(paths) == 1 and name not in untyped
    }


def _header_variable_names(scope: Node, body: Node) -> set[str]:
    # A parameter or a closure's `use ($v)` binds the variable from outside,
    # with a type this scope cannot see.
    if body is scope:
        return set()
    return {
        name
        for header in scope.named_children
        if header.start_byte < body.start_byte
        for variable in _scope_variables(header)
        if (name := _variable_identifier(variable))
    }


def _variable_bindings(body: Node) -> Iterator[tuple[str, ClassPath]]:
    # Each binding of a variable in `body`, with the class path it binds:
    # empty when it binds anything other than one named class.
    for variable in _scope_variables(body):
        if (name := _variable_identifier(variable)) is None:
            continue
        if (bound := _bound_class_path(variable)) is not None:
            yield name, bound


def _variable_identifier(variable: Node) -> str | None:
    name_node = next(
        (c for c in variable.named_children if c.type == cs.TS_PHP_NAME), None
    )
    return safe_decode_text(name_node)


def _scope_variables(node: Node) -> list[Node]:
    # Every `$var` under `node` in the same variable scope. A nested callable
    # has its own variables, except what its `use (&$var)` clause binds back.
    found: list[Node] = []
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PHP_VARIABLE_NAME:
            found.append(current)
            continue
        if current is not node and current.type in _SCOPE_BARRIER_TYPES:
            stack.extend(
                c
                for c in current.named_children
                if c.type == cs.TS_PHP_CLOSURE_USE_CLAUSE
            )
            continue
        stack.extend(current.named_children)
    return found


def _is_bound(occurrence: Node) -> bool:
    """Whether the variable is given a value here, not read."""
    parent = occurrence.parent
    if parent is None:
        return False
    if parent.type == cs.TS_PHP_FOREACH_STATEMENT:
        # `foreach ($rows as $row)` reads the first and binds the second.
        return parent.named_children[0] != occurrence
    if parent.type in cs.PHP_VARIABLE_REBINDING_PARENTS:
        return True
    return (
        parent.type in cs.PHP_ASSIGNMENT_TYPES
        and parent.child_by_field_name(cs.FIELD_LEFT) == occurrence
    )


def _assigned_value(occurrence: Node) -> Node | None:
    """The value a bound variable is given, None when the site hides it."""
    parent = occurrence.parent
    if parent is None or parent.type not in cs.PHP_ASSIGNMENT_TYPES:
        return None
    operator = parent.child_by_field_name(cs.FIELD_OPERATOR)
    if operator is not None and operator.type != cs.PHP_NULL_COALESCING_ASSIGNMENT:
        return None
    return parent.child_by_field_name(cs.FIELD_RIGHT)


def _bound_class_path(occurrence: Node) -> ClassPath | None:
    # None: this occurrence reads the variable. An empty path: it rebinds the
    # variable to something other than one named class. Otherwise the class
    # path `$var = new C(...)` binds.
    if not _is_bound(occurrence):
        return None
    value = _assigned_value(occurrence)
    if value is None or value.type != cs.TS_PHP_OBJECT_CREATION_EXPRESSION:
        return ()
    return new_expression_class_path(value) or ()
