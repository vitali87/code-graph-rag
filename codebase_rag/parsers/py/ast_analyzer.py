from __future__ import annotations

import re
from abc import abstractmethod
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING

from loguru import logger
from tree_sitter import Node, QueryCursor

from ... import constants as cs
from ... import logs as lg
from ...types_defs import (
    FunctionRegistryTrieProtocol,
    LanguageQueries,
    NativeScopeFacts,
    NodeType,
    ScopeFacts,
)
from .. import native_trees
from ..js_ts.utils import find_method_in_ast as find_js_method_in_ast
from ..utils import (
    follow_reexports,
    get_cached_query,
    module_qn_for_entity,
    safe_decode_text,
    sorted_captures,
)
from .definition_index import PythonDefinitionIndexes
from .utils import (
    annotation_text,
    call_head,
    literal_element_type,
    pattern_names,
    python_literal_type,
    unshadowed_literal_type,
)
from .utils import split_top_level as _split_top_level
from .with_analyzer import WithTarget

_WITH_STMT_CAPTURE = "with_stmt"
_COMPREHENSIONS = " ".join(f"({kind})" for kind in sorted(cs.PY_COMPREHENSION_TYPES))
_PY_TRAVERSE_QUERY = (
    f"({cs.TS_PY_ASSIGNMENT}) @assignment "
    f"[{_COMPREHENSIONS}] @comprehension "
    f"({cs.TS_PY_FOR_STATEMENT}) @for_stmt "
    f"({cs.TS_PY_WITH_STATEMENT}) @{_WITH_STMT_CAPTURE} "
    f"({cs.TS_PY_NAMED_EXPRESSION}) @named_expr "
    f"({cs.TS_PY_CASE_CLAUSE}) @case_clause"
)
# Deepest chain of unpacked names a value may follow (`a, b = c, d`;
# `c, d = e, f`): generated chains are cut here, not left unbounded.
_MAX_UNPACK_CHAIN = 8


def _unpacked_value_for(left: Node, right: Node, name: str) -> Node | None:
    """The value a literal-sequence unpacking pairs with `name` among its
    targets, or None when the positions do not correspond (a count mismatch,
    a splat in the values or more than one star target). A starred target
    collects a list and pairs no single value."""
    targets = [t for t in left.named_children if t.type != cs.TS_COMMENT]
    values = [v for v in right.named_children if v.type != cs.TS_COMMENT]
    stars = [
        i
        for i, target in enumerate(targets)
        if target.type in (cs.TS_PY_LIST_SPLAT_PATTERN, cs.TS_PY_LIST_SPLAT)
        or (target.type == cs.TS_PY_ATTRIBUTE and _is_starred_attribute(target))
    ]
    if any(
        node.type in (cs.TS_PY_LIST_SPLAT, cs.TS_PY_DICTIONARY_SPLAT)
        for value in values
        for node in (value, *value.named_children)
    ):
        return None
    if not stars:
        if len(values) != len(targets):
            return None
    elif len(stars) > 1 or len(values) < len(targets) - 1:
        return None
    # Python assigns targets left-to-right; a later nested or starred
    # target can also overwrite the name without pairing one value.
    for index in range(len(targets) - 1, -1, -1):
        target = targets[index]
        if not any(safe_decode_text(node) == name for node in pattern_names(target)):
            continue
        if target.type != cs.TS_PY_IDENTIFIER:
            return None
        if stars:
            star = stars[0]
            if index == star:
                return None
            if index < star:
                return values[index]
            tail = len(targets) - star - 1
            return values[len(values) - tail + (index - star - 1)]
        return values[index]
    return None


def _is_starred_attribute(node: Node) -> bool:
    obj = node.child_by_field_name(cs.FIELD_OBJECT)
    return obj is not None and obj.type == cs.TS_PY_LIST_SPLAT


def _identifier_type(node: Node, local_var_types: dict[str, str]) -> str | None:
    """The type a bare-name value holds in `local_var_types`: the copy a
    plain assignment gets from the alias pass, which the expression
    passes never read for an identifier."""
    if node.type != cs.TS_PY_IDENTIFIER:
        return None
    return local_var_types.get(safe_decode_text(node) or "")


def _walrus_scope_id(node: Node) -> int | None:
    """Id of the def, class, module or lambda whose body a walrus sits in
    directly. A lambda IS a scope for a walrus (PEP 572): only a
    comprehension leaks into the enclosing body, so `_scope_of`, which
    walks past lambdas, would wrongly give a lambda's walrus to the
    enclosing function."""
    current = node.parent
    while current is not None and current.type not in (
        *cs.PY_SCOPE_TYPES,
        cs.TS_PY_LAMBDA,
    ):
        current = current.parent
    return current.id if current is not None else None


def _walrus_belongs_to(walrus: Node, scope: Node) -> bool:
    """Whether a walrus binds into `scope`'s own names: it sits in
    `scope`'s body (a comprehension leaks into it), or in a nested def
    that declares its name `nonlocal` and resolves to `scope`, the rule
    `_belongs_to` applies to assignments (CodeRabbit review on #3585). A
    walrus directly in a lambda binds the lambda's own name: a lambda
    cannot declare `nonlocal`."""
    scope_id = _walrus_scope_id(walrus)
    if scope_id == scope.id:
        return True
    own = _own_scope(walrus)
    if own is None or own.id != scope_id:
        return False
    name, _ = _walrus_parts(walrus)
    return name is not None and name in _nonlocal_names(walrus, scope)


def _walrus_parts(node: Node) -> tuple[str | None, Node | None]:
    """(name, value) of a `named_expression`, or (None, None) when the
    grammar gives it no fields: the name is then the first named child,
    the value the second."""
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    value_node = node.child_by_field_name(cs.FIELD_VALUE)
    if name_node is None or value_node is None:
        children = node.named_children
        if len(children) >= 2:
            name_node, value_node = children[0], children[1]
    name = safe_decode_text(name_node) if name_node is not None else None
    return name, value_node


def _walrus_nodes_under(node: Node) -> Iterator[Node]:
    """`named_expression` nodes under `node`, not inside a nested def,
    class or lambda body: a walrus inside any of those binds there, not
    in the enclosing body."""
    stack = list(node.children)
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_NAMED_EXPRESSION:
            yield current
        if current.type not in (
            cs.TS_PY_FUNCTION_DEFINITION,
            cs.TS_PY_CLASS_DEFINITION,
            cs.TS_PY_LAMBDA,
        ):
            stack.extend(current.children)


def _references_any(node: Node, names: frozenset[str]) -> bool:
    """Whether any identifier under `node` names one of `names`: a walrus
    value reading a comprehension loop variable, for example."""
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_PY_IDENTIFIER and safe_decode_text(current) in names:
            return True
        stack.extend(current.children)
    return False


def _match_pattern_class(pattern: Node) -> str | None:
    """The class a case pattern matches, or None: exactly one
    `class_pattern`, or a union of class patterns naming the same class.
    A capture, a value pattern or a union of different classes names no
    single class, so the alias stays untyped."""
    if pattern.type == cs.TS_PY_CASE_PATTERN:
        children = pattern.named_children
        if len(children) != 1:
            return None
        return _match_pattern_class(children[0])
    if pattern.type == "class_pattern":
        if not pattern.named_children:
            return None
        class_name = safe_decode_text(pattern.named_children[0])
        return (
            class_name
            if class_name
            and all(part.isidentifier() for part in class_name.split(cs.SEPARATOR_DOT))
            else None
        )
    if pattern.type == cs.TS_PY_UNION_PATTERN:
        classes = {_match_pattern_class(child) for child in pattern.named_children}
        return classes.pop() if len(classes) == 1 else None
    if pattern.type == cs.TS_PY_AS_PATTERN:
        children = pattern.named_children
        return _match_pattern_class(children[0]) if children else None
    return None


def _with_aliases(statement: Node) -> Iterator[Node]:
    """The `as` targets of a with statement's items."""
    for clause in statement.named_children:
        for item in clause.named_children:
            value = item.child_by_field_name(cs.FIELD_VALUE)
            if value is None or value.type != cs.TS_PY_AS_PATTERN:
                continue
            alias = value.child_by_field_name(cs.FIELD_ALIAS)
            if alias is not None:
                yield alias


def _with_items(statement: Node) -> Iterator[WithTarget]:
    """The items of a with statement whose `as` target is one plain name.

    A destructuring target (`as (a, b)`) or an attribute (`as self.conn`)
    binds no single local to the entered value, so neither is yielded.
    """
    is_async = any(child.type == cs.TS_PY_ASYNC for child in statement.children)
    for clause in statement.named_children:
        for item in clause.named_children:
            value = item.child_by_field_name(cs.FIELD_VALUE)
            if value is None or value.type != cs.TS_PY_AS_PATTERN:
                continue
            alias = value.child_by_field_name(cs.FIELD_ALIAS)
            if (
                alias is None
                or alias.named_child_count != 1
                or not value.named_children
            ):
                continue
            target = alias.named_children[0]
            if target.type == cs.TS_PY_IDENTIFIER and (
                name := safe_decode_text(target)
            ):
                yield WithTarget(
                    name, value.named_children[0], is_async, target.start_byte
                )


def _except_aliases(clause: Node) -> Iterator[Node]:
    """The `as` target of an except clause."""
    for child in clause.named_children:
        if child.type == cs.TS_PY_AS_PATTERN:
            alias = child.child_by_field_name(cs.FIELD_ALIAS)
            if alias is not None:
                yield alias


def _import_targets(statement: Node) -> Iterator[Node]:
    """The identifiers an import binds: `a` for `import a.b`, `y` for
    `from m import y`, the alias for `... as z`; never a `from` module."""
    module = statement.child_by_field_name(cs.FIELD_MODULE_NAME)
    for child in statement.named_children:
        if module is not None and child.id == module.id:
            continue
        if child.type == cs.TS_ALIASED_IMPORT:
            alias = child.child_by_field_name(cs.FIELD_ALIAS)
            if alias is not None:
                yield alias
        elif child.type == cs.TS_DOTTED_NAME and child.named_children:
            yield child.named_children[0]


def _capture_targets(pattern: Node) -> Iterator[Node]:
    """The identifier a `case` pattern captures: a bare name, which is a
    one-segment `dotted_name`. `_` captures nothing; `Color.RED` matches a
    value."""
    for child in pattern.named_children:
        if (
            child.type == cs.TS_PY_DOTTED_NAME
            and len(child.named_children) == 1
            and safe_decode_text(child) != cs.TS_PY_WILDCARD_NODE
        ):
            yield child.named_children[0]


def _pattern_aliases(pattern: Node) -> Iterator[Node]:
    """The `as t` alias identifiers under a `case` pattern, at any depth:
    an alias binds its name even when the class it matches cannot be
    typed, so every binding census must see it or a later untypable
    alias leaves a stale earlier type in place (#3340). Only alias
    identifiers are yielded: class names inside a class pattern are
    matched values, not bindings."""
    stack = list(pattern.children)
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_AS_PATTERN:
            children = node.named_children
            if len(children) >= 2 and children[-1].type == cs.TS_PY_IDENTIFIER:
                yield children[-1]
        stack.extend(node.children)


def _case_patterns(case_clauses: list[Node]) -> list[tuple[Node, Node]]:
    """(clause, pattern) for each `case` clause that has a pattern."""
    found: list[tuple[Node, Node]] = []
    for clause in case_clauses:
        pattern = next(
            (
                child
                for child in clause.named_children
                if child.type == cs.TS_PY_CASE_PATTERN
            ),
            None,
        )
        if pattern is not None:
            found.append((clause, pattern))
    return found


def _match_last_bindings(scope: Node, case_clauses: list[Node]) -> dict[str, int]:
    """The latest byte at which `scope` binds each name, `case ... as`
    aliases included, for the match passes' last-binding rule."""
    last: dict[str, int] = {}
    for _binder, identifier in _bindings_in(scope):
        if name := safe_decode_text(identifier):
            last[name] = max(last.get(name, -1), identifier.start_byte)
    for name, position in _alias_positions(case_clauses).items():
        last[name] = max(last.get(name, -1), position)
    return last


class _BindingDecisions:
    """What the match passes decided for a name whose last binding is a
    `case` alias or capture, and what a with target a factory left
    untyped decided: a type, or None for none. `last` is where each
    name is last bound, `since` where each decision starts to hold: a
    name's first `case` binding, every one of which agrees with the
    decision, or the with target. A read before that (`a, b = t.pair()`
    ahead of a later `case t:`) still sees the type the map holds from
    the earlier binding (Greptile P1 on #3585). `apply` writes every
    decision into the map."""

    __slots__ = ("last", "since", "types")

    def __init__(
        self,
        last: dict[str, int],
        since: dict[str, int],
        types: dict[str, str | None],
    ) -> None:
        self.last = last
        self.since = since
        self.types = types

    def reads_at(
        self, local_var_types: dict[str, str], position: int
    ) -> dict[str, str]:
        """The map as a read at `position` sees it. Read only: with
        nothing decided it is the map itself."""
        if not self.types:
            return local_var_types
        view = dict(local_var_types)
        for name, decided in self.types.items():
            if position < self.since.get(name, -1):
                continue
            if decided:
                view[name] = decided
            else:
                view.pop(name, None)
        return view

    def apply(self, local_var_types: dict[str, str]) -> None:
        for name, decided in self.types.items():
            if decided:
                local_var_types[name] = decided
            else:
                local_var_types.pop(name, None)


def _pattern_nodes(pattern: Node) -> Iterator[Node]:
    """Every node under a `case` pattern, the pattern itself included."""
    stack = [pattern]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.named_children)


def _alias_parts(node: Node) -> tuple[Node, Node] | None:
    """(matched pattern, alias identifier) of a `... as t` pattern node,
    else None."""
    if node.type != cs.TS_PY_AS_PATTERN:
        return None
    children = node.named_children
    if len(children) >= 2 and children[-1].type == cs.TS_PY_IDENTIFIER:
        return children[0], children[-1]
    return None


def _pattern_binders(node: Node) -> list[Node]:
    """The identifiers one pattern node binds itself: a capture of a
    `case_pattern`, or the alias of an `as_pattern`."""
    if node.type == cs.TS_PY_CASE_PATTERN:
        return list(_capture_targets(node))
    alias = _alias_parts(node)
    return [alias[1]] if alias is not None else []


def _match_binding_positions(case_clauses: list[Node]) -> dict[str, set[int]]:
    """The bytes at which `case_clauses` bind each name, by an alias or a
    capture at any depth of a pattern."""
    positions: dict[str, set[int]] = {}
    for _clause, pattern in _case_patterns(case_clauses):
        for node in _pattern_nodes(pattern):
            for identifier in _pattern_binders(node):
                if name := safe_decode_text(identifier):
                    positions.setdefault(name, set()).add(identifier.start_byte)
    return positions


def _note_last(last: dict[str, int], identifier: Node) -> None:
    """Record `identifier` as its name's binding if it is the latest yet."""
    if name := safe_decode_text(identifier):
        last[name] = max(last.get(name, -1), identifier.start_byte)


def _case_patterns_in(scope: Node) -> Iterator[Node]:
    """The `case` patterns of `scope`'s own body, not a nested scope's."""
    stack = list(scope.children)
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_CASE_PATTERN:
            yield node
        elif node.type not in cs.PY_NESTED_SCOPE_TYPES:
            stack.extend(node.children)


def _comprehension_last_bindings(scope: Node) -> dict[str, int]:
    """The last byte at which `scope` binds each name, for the
    comprehension pass: it runs after the assignment passes, so without
    it a loop-derived walrus write would clobber a later rebinding of the
    same name. Pattern aliases are deliberately absent from the
    `_bindings_in` census (the native bridge's scope facts must match
    it), so they are merged here the way `_type_match_aliases` reads
    them, or a walrus before a `case C() as t` would clobber the alias
    it binds later."""
    last: dict[str, int] = {}
    for _binder, identifier in _bindings_in(scope):
        _note_last(last, identifier)
    for pattern in _case_patterns_in(scope):
        for alias in _pattern_aliases(pattern):
            _note_last(last, alias)
    return last


def _walrus_target_start(walrus: Node) -> int:
    """Where a walrus's target name starts: the point it binds from."""
    target = walrus.child_by_field_name(cs.FIELD_NAME)
    if target is None and walrus.named_children:
        target = walrus.named_children[0]
    return target.start_byte if target is not None else walrus.start_byte


def _alias_positions(case_clauses: list[Node]) -> dict[str, int]:
    """The latest byte at which each name is bound by a `case ... as t`
    alias in `case_clauses`, for the last-binding rule. Kept out of
    `binding_targets` on purpose: that census feeds `scope_facts`,
    which the native bridge must match, and the bridge does not count
    pattern aliases there; these maps are local to the type passes."""
    last: dict[str, int] = {}
    for clause in case_clauses:
        pattern = next(
            (
                child
                for child in clause.named_children
                if child.type == cs.TS_PY_CASE_PATTERN
            ),
            None,
        )
        if pattern is None:
            continue
        for alias in _pattern_aliases(pattern):
            if name := safe_decode_text(alias):
                last[name] = max(last.get(name, -1), alias.start_byte)
    return last


def binding_targets(node: Node) -> Iterator[Node]:
    """The targets ONE statement or expression binds, without its body:
    assignment, augmented assignment, `for`, `with ... as`, walrus,
    `except ... as`, `import`, a `case` capture, a nested def or class.
    Not modelled: `global` / `nonlocal` declarations and `del`."""
    if node.type in cs.PY_LEFT_BINDERS:
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        if left is not None:
            yield left
    elif node.type in cs.PY_NAME_BINDERS:
        name = node.child_by_field_name(cs.FIELD_NAME)
        if name is not None:
            yield name
    elif node.type == cs.TS_PY_WITH_STATEMENT:
        yield from _with_aliases(node)
    elif node.type == cs.TS_PY_EXCEPT_CLAUSE:
        yield from _except_aliases(node)
    elif node.type in cs.PY_IMPORT_TYPES:
        yield from _import_targets(node)
    elif node.type == cs.TS_PY_CASE_PATTERN:
        yield from _capture_targets(node)


def _parameter_names(function: Node) -> Iterator[str]:
    """Every name a def's parameter list binds, annotated or not."""
    parameters = function.child_by_field_name(cs.TS_FIELD_PARAMETERS)
    for parameter in parameters.named_children if parameters is not None else ():
        # `x`, `x: T`, `x=1`, `x: T = 1`, `*args`, `**kw`: the identifier is
        # the node itself or its first named child; a bare `/` or `*` has none.
        candidates = (parameter, *parameter.named_children)
        if (
            first := next(
                (c for c in candidates if c.type == cs.TS_PY_IDENTIFIER), None
            )
        ) is not None and (name := safe_decode_text(first)):
            yield name


def _scope_of(node: Node) -> int | None:
    """Id of the def, class or module whose body a node sits in directly."""
    current = node.parent
    while current is not None and current.type not in cs.PY_SCOPE_TYPES:
        current = current.parent
    return current.id if current is not None else None


def _names_bound_by_others(
    scope: Node, literal_binders: set[int], literal_names: set[str]
) -> set[str]:
    """The names of `literal_names` that a binding in `scope` other than the
    `literal_binders` binds too."""
    found: set[str] = set()
    for binder, identifier in _bindings_in(scope):
        name = safe_decode_text(identifier)
        if binder.id not in literal_binders and name in literal_names:
            found.add(name)
    return found


def _literal_position_blocked(scope: Node, assignment: Node, name: str) -> bool:
    """Whether some binding of `name` other than `assignment` gives it a
    value other than a literal. A literal position of an unpacking types
    like a plain literal assignment (`a = ""; a = ""` is still `str`):
    another literal binding, or another unpacking whose paired value for
    the name is a literal, keeps it; a call, a loop or with target, an
    import or a parameter makes the flat map's type uncertain. A named
    expression counts only when it sits in `scope`'s own body."""
    if name in _parameter_names_of(scope):
        return True
    scope_id = _scope_of(assignment)
    for binder, identifier in _bindings_in(scope):
        if binder.id == assignment.id or safe_decode_text(identifier) != name:
            continue
        if binder.type == cs.TS_PY_ASSIGNMENT:
            left = binder.child_by_field_name(cs.TS_FIELD_LEFT)
            right = binder.child_by_field_name(cs.TS_FIELD_RIGHT)
            if left is not None and left.type == cs.TS_PY_IDENTIFIER:
                if right is not None and python_literal_type(right) is not None:
                    continue
                return True
            if left is not None and right is not None:
                paired = _unpacked_value_for(left, right, name)
                if paired is not None and python_literal_type(paired) is not None:
                    continue
                return True
        if binder.type == cs.TS_PY_NAMED_EXPRESSION:
            if _walrus_scope_id(binder) != scope_id:
                continue
            _, value_node = _walrus_parts(binder)
            if value_node is not None and python_literal_type(value_node) is not None:
                continue
        return True
    return False


def _parameter_names_of(scope: Node) -> frozenset[str]:
    """The parameter names of `scope` when it is a def, else nothing."""
    if scope.type != cs.TS_PY_FUNCTION_DEFINITION:
        return frozenset()
    return frozenset(_parameter_names(scope))


def _last_binding_value(scope: Node, name: str) -> Node | None:
    """The value node of the binding that LAST binds `name` in `scope`'s
    body: a plain assignment's right-hand side, an unpacking's paired
    position, or a walrus value. None when the last binding has no single
    value (a loop target, an import, an unpaired splat)."""
    last: tuple[int, Node | None] | None = None
    for binder, identifier in _bindings_in(scope):
        if safe_decode_text(identifier) != name:
            continue
        position = identifier.start_byte
        if last is not None and position <= last[0]:
            continue
        value: Node | None = None
        if binder.type == cs.TS_PY_ASSIGNMENT:
            left = binder.child_by_field_name(cs.TS_FIELD_LEFT)
            right = binder.child_by_field_name(cs.TS_FIELD_RIGHT)
            if left is not None and left.type == cs.TS_PY_IDENTIFIER:
                value = right
            elif left is not None and right is not None:
                value = _unpacked_value_for(left, right, name)
        elif binder.type == cs.TS_PY_NAMED_EXPRESSION:
            _, value = _walrus_parts(binder)
        last = (position, value)
    return last[1] if last else None


def _deleted_names(statement: Node) -> Iterator[tuple[Node, Node]]:
    """(statement, identifier) for each name a `del a, b` unbinds."""
    for target in statement.named_children:
        names = (
            target.named_children
            if target.type == cs.TS_PY_EXPRESSION_LIST
            else [target]
        )
        for name in names:
            for identifier in pattern_names(name):
                yield statement, identifier


def _bindings_in(
    scope: Node, *, include_deletions: bool = False
) -> Iterator[tuple[Node, Node]]:
    """(binding node, identifier bound) for every name the statements
    directly in `scope` bind, without entering a nested def, class or
    lambda."""
    stack = list(scope.children)
    while stack:
        node = stack.pop()
        if include_deletions and node.type == cs.TS_PY_DELETE_STATEMENT:
            yield from _deleted_names(node)
        for target in binding_targets(node):
            for identifier in pattern_names(target):
                yield node, identifier
        if node.type not in cs.PY_NESTED_SCOPE_TYPES:
            stack.extend(node.children)


def _executing_class_body(call: Node) -> Node | None:
    child = call
    while (scope := child.parent) is not None:
        if scope.type in cs.PY_COMPREHENSION_TYPES:
            return None
        if (
            scope.type in cs.PY_NESTED_SCOPE_TYPES
            and scope.child_by_field_name(cs.FIELD_BODY) == child
        ):
            # A def's defaults run in the enclosing scope. Its body starts
            # a new scope that cannot see the class namespace (#3337).
            return child if scope.type == cs.TS_PY_CLASS_DEFINITION else None
        child = scope
    return None


def class_method_at(
    call: Node, name: str, cache: dict[int, dict[str, list[Node]]]
) -> Node | None:
    """A direct def already bound by the class body executing this call."""
    body = _executing_class_body(call)
    if body is None:
        return None
    if body.id not in cache:
        bindings: dict[str, list[Node]] = {}
        for binder, identifier in _bindings_in(body, include_deletions=True):
            if key := safe_decode_text(identifier):
                bindings.setdefault(key, []).append(binder)
        cache[body.id] = bindings
    previous = max(
        (
            node
            for node in cache[body.id].get(name, ())
            if node.end_byte <= call.start_byte
        ),
        key=lambda node: node.end_byte,
        default=None,
    )
    if previous is None or previous.type != cs.TS_PY_FUNCTION_DEFINITION:
        return None
    parent = previous.parent
    if parent and parent.type == cs.TS_PY_DECORATED_DEFINITION:
        parent = parent.parent
    return previous if parent == body else None


def _import_bound_leaf(item: Node, name: str, from_import: bool) -> str | None:
    """The path an import item binds `name` to, or None when it binds another
    name: the target of `x as name`, `name` itself in `from m import name`,
    the package `a` in `import a.b`."""
    if item.type == cs.TS_ALIASED_IMPORT:
        alias = item.child_by_field_name(cs.FIELD_ALIAS)
        target = item.child_by_field_name(cs.FIELD_NAME)
        if alias is None or target is None or safe_decode_text(alias) != name:
            return None
        return safe_decode_text(target) or None
    if item.type != cs.TS_DOTTED_NAME:
        return None
    text = safe_decode_text(item) or ""
    bound = text if from_import else text.split(cs.SEPARATOR_DOT)[0]
    return bound if bound == name else None


def _import_binding_path(statement: Node, name: str) -> str | None:
    """The dotted path a body-level import binds `name` to, leading dots
    dropped: `helpers.make_pair` for `from .helpers import make_pair`,
    `helpers` for `from . import helpers`, `os` for `import os as helpers`."""
    module = statement.child_by_field_name(cs.FIELD_MODULE_NAME)
    prefix = (safe_decode_text(module) or "").lstrip(cs.SEPARATOR_DOT) if module else ""
    for item in statement.named_children:
        if module is not None and item.id == module.id:
            continue
        if leaf := _import_bound_leaf(item, name, module is not None):
            return cs.SEPARATOR_DOT.join(part for part in (prefix, leaf) if part)
    return None


def _reimported(qn: str | None, paths: Iterable[str]) -> bool:
    """Whether the import map's `qn` for a name is what one of `paths` binds
    it to: then a body-level import of the name is a re-import the map
    resolves, not a shadow. The map keeps a module-level entry over a body
    import it could not place (`import os as helpers` under `from . import
    helpers`), so the two must agree on the path, or the name means
    something the project does not hold (CodeRabbit)."""
    if not qn:
        return False
    return any(
        path and (qn == path or qn.endswith(cs.SEPARATOR_DOT + path)) for path in paths
    )


def _guarded_try_body(binder: Node) -> Node | None:
    """The `try` body `binder` is the fallback of in an optional-import
    idiom, or None:

        try:
            from . import helpers
        except ImportError:
            helpers = None

    The handler's binding is real, but on the path where the name resolves
    to anything the graph can reach, the `try` body's import bound it. The
    union over both branches would otherwise put the name back into the
    shadow set and drop a call edge the module genuinely has (issue #1907
    review). Only a re-import the map already reflects counts
    (`_reimported`), so a handler guarding an import of something else still
    shadows.
    """
    node: Node | None = binder
    while node is not None and node.type != cs.TS_PY_FUNCTION_DEFINITION:
        if node.type == cs.TS_PY_EXCEPT_CLAUSE:
            try_statement = node.parent
            if try_statement is None:
                return None
            return try_statement.child_by_field_name(cs.FIELD_BODY)
        node = node.parent
    return None


def _excusing_paths(binder: Node, name: str) -> tuple[str, ...]:
    """The import paths that make `binder`'s binding of `name` a re-import
    when the import map holds one of them for the name: the path a
    body-level import binds it to, and those the imports it is the fallback
    of bind it to. Sorted, so equal facts compare equal."""
    paths: set[str] = set()
    if binder.type in cs.PY_IMPORT_TYPES and (
        path := _import_binding_path(binder, name)
    ):
        paths.add(path)
    if (body := _guarded_try_body(binder)) is not None:
        paths.update(
            path
            for statement in body.named_children
            if statement.type in cs.PY_IMPORT_TYPES
            and (path := _import_binding_path(statement, name))
        )
    return tuple(sorted(paths))


def _declared_non_local(scope: Node) -> set[str]:
    """Names a `global` or `nonlocal` statement declares in this scope.

    Such a name is NOT local however often the body assigns it: `global
    helpers` makes every `helpers = ...` write the module's binding, so an
    imported module of that name stays reachable and its calls still
    resolve. Treating the assignment as a shadow dropped a real edge
    (Greptile on #1907).
    """
    declared: set[str] = set()
    stack = [scope]
    while stack:
        node = stack.pop()
        for child in node.named_children:
            if child.type in cs.PY_NESTED_SCOPE_TYPES:
                # A nested scope's declarations bind in ITS scope, not here:
                # `class C: global helpers` inside a function leaves that
                # function's own `helpers = ...` an ordinary local. Uses the
                # same set as _bindings_in, so the two cannot disagree.
                continue
            if child.type in (
                cs.TS_PY_GLOBAL_STATEMENT,
                cs.TS_PY_NONLOCAL_STATEMENT,
            ):
                declared.update(
                    name
                    for identifier in child.named_children
                    if (name := safe_decode_text(identifier))
                )
            else:
                stack.append(child)
    return declared


def _declared_names(statement: Node) -> Iterator[str]:
    for identifier in statement.named_children:
        if identifier.type == cs.TS_PY_IDENTIFIER and (
            name := safe_decode_text(identifier)
        ):
            yield name


def _nonlocal_declarations(scope: Node) -> Iterator[str]:
    """The names `scope`'s own `nonlocal` statements declare: a nested def,
    class or lambda declares for itself."""
    stack: list[Node] = [scope]
    while stack:
        current = stack.pop()
        for child in current.named_children:
            if child.type in cs.PY_NESTED_SCOPE_TYPES:
                continue
            if child.type == cs.TS_PY_NONLOCAL_STATEMENT:
                yield from _declared_names(child)
            else:
                stack.append(child)


def python_scope_facts(scope: Node) -> ScopeFacts:
    """`scope`'s facts as the Python walks find them: what runs without the
    bridge, and the reference `TreeBridge.scope_facts` must match."""
    plain: set[str] = set()
    conditional: set[tuple[str, tuple[str, ...]]] = set()
    for binder, identifier in _bindings_in(scope):
        if not (name := safe_decode_text(identifier)):
            continue
        if paths := _excusing_paths(binder, name):
            conditional.add((name, paths))
        else:
            plain.add(name)
    return _scope_facts_record(
        _parameter_names(scope),
        plain,
        sorted(conditional),
        _declared_non_local(scope),
        _nonlocal_declarations(scope),
    )


def scope_facts_from_native(native: NativeScopeFacts) -> ScopeFacts:
    """`TreeBridge.scope_facts`'s answer as the record the walks read."""
    params, plain, conditional, declared, nonlocals = native
    return _scope_facts_record(
        params,
        plain,
        ((name, tuple(paths)) for name, paths in conditional),
        declared,
        nonlocals,
    )


def _scope_facts_record(
    params: Iterable[str],
    plain: Iterable[str],
    conditional: Iterable[tuple[str, tuple[str, ...]]],
    declared: Iterable[str],
    nonlocals: Iterable[str],
) -> ScopeFacts:
    plain_names = frozenset(plain)
    pairs = tuple(conditional)
    return ScopeFacts(
        params=tuple(params),
        bound=plain_names | {name for name, _paths in pairs},
        plain=plain_names,
        conditional=pairs,
        declared=frozenset(declared),
        nonlocals=frozenset(nonlocals),
    )


def _root_of(node: Node) -> Node:
    while (parent := node.parent) is not None:
        node = parent
    return node


class _TreeBoundedCache[T]:
    """One walk's answer per node, kept for the trees read last.

    A cached node keeps its whole tree alive where the AST cache's memory
    cap (`CACHE_MAX_MEMORY_MB`) cannot see it: on a repository larger than
    that cache, an entry would hold a tree the cache had evicted, or a
    second copy of one it re-parsed. So the bound is on trees, not nodes:
    the answers for the last `max_trees` trees read are kept, and letting go
    of a tree drops all of them. Indexing asks about one file's scopes
    together, so the repeated questions still find their answer.
    """

    __slots__ = ("_answers", "_max_trees", "_trees", "_walk")

    def __init__(self, walk: Callable[[Node], T], max_trees: int) -> None:
        self._walk = walk
        self._max_trees = max_trees
        self._answers: dict[Node, tuple[Node, T]] = {}
        # Each tree's root, least recently read first, with the nodes whose
        # answers it holds.
        self._trees: OrderedDict[Node, list[Node]] = OrderedDict()

    def __call__(self, node: Node) -> T:
        if (cached := self._answers.get(node)) is not None:
            root, answer = cached
            self._trees.move_to_end(root)
            return answer
        answer = self._walk(node)
        root = _root_of(node)
        if (held := self._trees.get(root)) is None:
            held = self._trees[root] = []
            while len(self._trees) > self._max_trees:
                for evicted in self._trees.popitem(last=False)[1]:
                    del self._answers[evicted]
        else:
            self._trees.move_to_end(root)
        held.append(node)
        self._answers[node] = (root, answer)
        return answer

    @property
    def trees(self) -> int:
        return len(self._trees)

    def clear(self) -> None:
        self._answers.clear()
        self._trees.clear()


def _walk_scope_facts(scope: Node) -> ScopeFacts:
    if (bridge := native_trees.scope_bridge()) is not None:
        try:
            return scope_facts_from_native(bridge.scope_facts(scope))
        except native_trees.NotBorrowed:
            pass
    return python_scope_facts(scope)


# What a scope's own body binds, walked once while its file is being read
# (issue #3473). Call resolution asks about each function twice (its
# shadowed imports and its locals), type inference asks about the scope of
# every assignment it reads, and each enclosing def is asked about again for
# every function inside it; each asking walked the body anew. The Rust
# bridge walks it when it can.
scope_facts = _TreeBoundedCache(_walk_scope_facts, cs.PY_SCOPE_CACHE_TREES)


def _locally_bound_names(
    caller: Node,
    import_map: dict[str, str],
) -> frozenset[str]:
    """Every name the caller's body reads as a local rather than as the
    module's: its parameters, whatever its own statements bind, and whatever
    each enclosing def binds (a closure's free names), typed or not. Python
    makes a name bound ANYWHERE in a body local for the whole body, so an
    imported module or function it shadows is unreachable there even before
    the binding runs (Greptile P1). An enclosing CLASS body is skipped, as
    Python skips it; a body-level import the import map reflects is a
    re-import, not a shadow."""
    names: set[str] = set()
    # What an inner def declares `global` is the module's name for it and for
    # the defs inside it, whatever the defs further out bind.
    module_names: set[str] = set()
    scope: Node | None = caller
    while scope is not None:
        if scope.id == caller.id or scope.type == cs.TS_PY_FUNCTION_DEFINITION:
            facts = scope_facts(scope)
            bound = {*facts.params, *(facts.plain - facts.declared)}
            bound.update(
                name
                for name, paths in facts.conditional
                if name not in facts.declared
                and not _reimported(import_map.get(name), paths)
            )
            names |= bound - module_names
            module_names |= facts.declared - facts.nonlocals - names
        scope = scope.parent
    return frozenset(names)


def rebound_receivers(caller: Node) -> frozenset[str]:
    """The receivers (`self`, `cls`) the caller's body, or an enclosing
    def's, binds anew (`self = factory()`): a call through one may run on
    the assigned value, not an instance of the enclosing class (CodeRabbit,
    PR #2908). A class body ends the walk; its methods' receivers are
    their own."""
    names: set[str] = set()
    scope: Node | None = caller
    while scope is not None and scope.type != cs.TS_PY_CLASS_DEFINITION:
        if scope.id == caller.id or scope.type == cs.TS_PY_FUNCTION_DEFINITION:
            names.update(scope_facts(scope).bound & cs.PY_RECEIVER_NAMES)
            names.update(_pattern_bound_receivers(scope))
        scope = scope.parent
    return frozenset(names)


def pattern_rebinds(scope: Node, name: str) -> bool:
    """A match alias binds its name even when the matched type is unknown."""
    body = scope.child_by_field_name(cs.FIELD_BODY)
    if body is None or not body.text or cs.PY_MATCH_KEYWORD not in body.text:
        return False
    return any(
        safe_decode_text(alias) == name
        for pattern in _case_patterns_in(scope)
        for alias in _pattern_aliases(pattern)
    )


def _pattern_bound_receivers(scope: Node) -> set[str]:
    # The receivers a `case` pattern of the scope's own body binds: an
    # alias (`case _ as self:`), a capture (`case self:`) or a star
    # (`case [*cls]:`), which the scope facts leave out (CodeRabbit, PR
    # #2908). Only a body holding a `match` is walked.
    body = scope.child_by_field_name(cs.FIELD_BODY)
    if body is None or not body.text or cs.PY_MATCH_KEYWORD not in body.text:
        return set()
    clauses: list[Node] = []
    stack = list(body.children)
    while stack:
        node = stack.pop()
        if node.type == cs.TS_PY_CASE_CLAUSE:
            clauses.append(node)
        if node.type not in cs.PY_NESTED_SCOPE_TYPES:
            stack.extend(node.children)
    names: set[str] = set()
    for _clause, pattern in _case_patterns(clauses):
        for node in _pattern_nodes(pattern):
            binders = (
                node.named_children
                if node.type == cs.TS_PY_SPLAT_PATTERN
                else _pattern_binders(node)
            )
            names.update(
                name
                for identifier in binders
                if identifier.type == cs.TS_PY_IDENTIFIER
                and (name := safe_decode_text(identifier)) in cs.PY_RECEIVER_NAMES
            )
    return names


def own_scope_names(function: Node) -> frozenset[str]:
    """Every name a def binds itself, and so does not read from the def
    around it: its parameters, whatever its own statements bind, and what it
    declares `global` or `nonlocal` (a name it may rebind, whose type is no
    longer the enclosing one's to lend). Unlike `_locally_bound_names`, the
    enclosing defs' names are not included: they are what a closure
    captures (issue #3200)."""
    facts = scope_facts(function)
    return frozenset((*facts.params, *facts.bound, *facts.declared))


def type_scope_depth(caller: Node, name: str) -> int:
    """How many functions out from `caller` the type of its variable `name`
    is written: 0 for one its own body binds, 1 for one of its parameters,
    whose annotation runs in the scope around it, or for one the function
    around it binds, and so on. A class body is no such scope and does not
    count."""
    depth = 0
    scope: Node | None = caller
    while scope is not None:
        if scope.id == caller.id or scope.type == cs.TS_PY_FUNCTION_DEFINITION:
            facts = scope_facts(scope)
            if name in facts.bound:
                return depth
            is_function = scope.type != cs.TS_PY_CLASS_DEFINITION
            if name in facts.params:
                return depth + is_function
            depth += is_function
        scope = scope.parent
    return 0


def names_bound_more_than_once(function: Node) -> frozenset[str]:
    """The names a def binds at more than one place, a parameter counting
    as one: a nested def may run after any of them, so the one type the
    def's flat map settles on is not the captured variable's (Greptile on
    #3331)."""
    counts = Counter(_parameter_names(function))
    counts.update(
        name
        for _binder, identifier in _bindings_in(function)
        if (name := safe_decode_text(identifier))
    )
    return frozenset(name for name, count in counts.items() if count > 1)


def _inner_scope_bindings(scope: Node) -> set[str]:
    """The names a comprehension's `for` targets or a lambda's parameters
    bind."""
    if scope.type == cs.TS_PY_LAMBDA:
        return set(_parameter_names(scope))
    names: set[str] = set()
    for clause in scope.named_children:
        if clause.type != cs.TS_PY_FOR_IN_CLAUSE:
            continue
        if (target := clause.child_by_field_name(cs.TS_FIELD_LEFT)) is not None:
            names.update(
                name
                for identifier in pattern_names(target)
                if (name := safe_decode_text(identifier))
            )
    return names


def _is_name_read(identifier: Node) -> bool:
    """Whether an identifier reads a variable: not the attribute of `x.name`
    and not the keyword of `f(name=...)`."""
    parent = identifier.parent
    if parent is None:
        return True
    if parent.type == cs.TS_PY_ATTRIBUTE:
        attribute = parent.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
        return attribute is None or attribute.id != identifier.id
    if parent.type == cs.TS_PY_KEYWORD_ARGUMENT:
        keyword = parent.child_by_field_name(cs.TS_FIELD_NAME)
        return keyword is None or keyword.id != identifier.id
    return True


def python_inner_scope_only_names(caller: Node) -> frozenset[str]:
    """Names a comprehension or lambda inside the caller binds, kept only
    when every read of the name in the caller sits inside a scope that binds
    it. `[Item(c) for c in values]` makes `c` the comprehension's own, but a
    comprehension variable does not leak in Python 3, so a `key(...)` after
    `[key for key in items]` still reads the module's `key`. Checking every
    read keeps the answer free of call positions, which the resolver does
    not have on every path."""
    bound: set[str] = set()
    read_outside: set[str] = set()
    stack: list[tuple[Node, frozenset[str]]] = [
        (child, frozenset()) for child in caller.children
    ]
    while stack:
        node, enclosing = stack.pop()
        if node.type in (cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION):
            continue
        if node.type in cs.PY_COMPREHENSION_TYPES or node.type == cs.TS_PY_LAMBDA:
            own = _inner_scope_bindings(node)
            bound.update(own)
            enclosing = enclosing | own
        elif node.type == cs.TS_PY_IDENTIFIER and _is_name_read(node):
            if (name := safe_decode_text(node)) and name not in enclosing:
                read_outside.add(name)
        stack.extend((child, enclosing) for child in node.children)
    return frozenset(bound - read_outside)


def _walk_inner_scope_only_names(caller: Node) -> frozenset[str]:
    if (bridge := native_trees.scope_bridge()) is not None:
        try:
            return frozenset(bridge.inner_scope_only_names(caller))
        except native_trees.NotBorrowed:
            pass
    return python_inner_scope_only_names(caller)


# `python_inner_scope_only_names`, walked once per caller while its file is
# being read, and in Rust when the bridge can.
_inner_scope_only_names = _TreeBoundedCache(
    _walk_inner_scope_only_names, cs.PY_SCOPE_CACHE_TREES
)


def _single_module_bindings(root: Node) -> dict[str, Node]:
    """The sole unconditional binding of a name, excluding later writes and deletes."""
    bindings: dict[str, Node] = {}
    seen: set[str] = set()
    for binder, identifier in _bindings_in(root, include_deletions=True):
        if not (name := safe_decode_text(identifier)):
            continue
        if name in seen:
            bindings.pop(name, None)
            continue
        seen.add(name)
        parent = binder.parent
        if parent and parent.type in (
            cs.TS_PY_EXPRESSION_STATEMENT,
            cs.TS_PY_DECORATED_DEFINITION,
        ):
            parent = parent.parent
        if parent == root:
            bindings[name] = binder
    if b"global" in (root.text or b""):
        for name in _declared_anywhere_in(root):
            bindings.pop(name, None)
    return bindings


_module_bindings = _TreeBoundedCache(_single_module_bindings, cs.PY_SCOPE_CACHE_TREES)


def _module_call(bindings: dict[str, Node], name: str) -> Node | None:
    binder = bindings.get(name)
    return _call_bound_by(binder) if binder is not None else None


def _makes_a_typevar(call: Node, bindings: dict[str, Node]) -> bool:
    """Whether a call is `TypeVar(...)` as the module imports it."""
    function = safe_decode_text(call.child_by_field_name(cs.FIELD_FUNCTION)) or ""
    head, dot, tail = function.partition(cs.SEPARATOR_DOT)
    imported = bindings.get(head)
    if imported is None or imported.type not in cs.PY_IMPORT_TYPES:
        return False
    module = imported.child_by_field_name(cs.FIELD_MODULE_NAME)
    if module and (safe_decode_text(module) or "").startswith(cs.SEPARATOR_DOT):
        return False
    path = _import_binding_path(imported, head)
    return bool(path) and f"{path}{dot}{tail}" in cs.PY_TYPEVAR_FUNCTIONS


def _typevar_bound(node: Node, name: str) -> str | None:
    scope = _own_scope(node)
    if (
        scope is None
        or scope.type != cs.TS_PY_MODULE
        or any(c.type == cs.TS_PY_TYPE_PARAMETER for c in node.named_children)
    ):
        return None
    bindings = _module_bindings(scope)
    call = _module_call(bindings, name)
    if call is None or not _makes_a_typevar(call, bindings):
        return None
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    for arg in args.named_children if args else []:
        if (
            arg.type == cs.TS_PY_KEYWORD_ARGUMENT
            and safe_decode_text(arg.child_by_field_name(cs.FIELD_NAME))
            == cs.PY_TYPEVAR_BOUND
        ):
            value = (
                safe_decode_text(arg.child_by_field_name(cs.FIELD_VALUE)) or ""
            ).strip("\"'")
            declared = bindings.get(value)
            if declared and declared.type == cs.TS_PY_CLASS_DEFINITION:
                return value
    return None


def module_instance_class(
    node: Node, name: str, module: str, imports: dict[str, str]
) -> str | None:
    """Constructor of an unshadowed module instance passed as `instance.method`."""
    scope = _own_scope(node)
    if (
        not scope
        or scope.type != cs.TS_PY_FUNCTION_DEFINITION
        or name in local_names(scope, imports)
        or _bound_around(node, name, scope)
    ):
        return None
    bindings = _module_bindings(_root_of(node))
    if not (call := _module_call(bindings, name)):
        return None
    constructor = safe_decode_text(call.child_by_field_name(cs.FIELD_FUNCTION)) or ""
    source = bindings.get(constructor)
    if source is None or source.start_byte >= call.start_byte:
        return None
    if source.type == cs.TS_PY_CLASS_DEFINITION:
        return f"{module}{cs.SEPARATOR_DOT}{constructor}"
    return imports.get(constructor) if source.type in cs.PY_IMPORT_TYPES else None


def clear_scope_facts() -> None:
    """Drop the cached scope walks, and with them the trees their keys hold."""
    scope_facts.clear()
    _inner_scope_only_names.clear()
    _module_bindings.clear()


def local_names(
    caller: Node,
    import_map: dict[str, str],
) -> frozenset[str]:
    """Every name a function's body reads as its own rather than the
    module's or the class's: parameters, what its statements bind, what an
    enclosing def binds, and what only its comprehensions and lambdas bind.
    `apply(key, item)` calling `key(item)` calls the argument, not a module
    function named `key` (issue #2666). The import map only tells a
    body-level re-import from a shadow."""
    return _locally_bound_names(caller, import_map) | _inner_scope_only_names(caller)


def names_bound_within(node: Node) -> frozenset[str]:
    """Every name anything under `node` binds: its statements' targets and,
    unlike `local_names`, everything its nested defs, lambdas and
    comprehensions bind, their parameters included."""
    names: set[str] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        names.update(_names_bound_by(current))
        stack.extend(current.children)
    return frozenset(names)


def _names_bound_by(node: Node) -> Iterator[str]:
    for target in binding_targets(node):
        for identifier in pattern_names(target):
            if name := safe_decode_text(identifier):
                yield name
    if node.type == cs.TS_PY_FUNCTION_DEFINITION:
        yield from _parameter_names(node)
    elif node.type == cs.TS_PY_LAMBDA or node.type in cs.PY_COMPREHENSION_TYPES:
        yield from _inner_scope_bindings(node)


def _call_bound_by(binder: Node) -> Node | None:
    """The call a plain `p = call()` binds to its WHOLE target, else None:
    `p, q = fw()`, `p += x`, `for p in xs`, `with cm as p`, `(p := x)` and
    an annotation alone all bind p to something other than a call."""
    if binder.type != cs.TS_PY_ASSIGNMENT:
        return None
    target = binder.child_by_field_name(cs.TS_FIELD_LEFT)
    value = binder.child_by_field_name(cs.TS_FIELD_RIGHT)
    if target is None or target.type != cs.TS_PY_IDENTIFIER:
        return None
    return value if value is not None and value.type == cs.TS_PY_CALL else None


def _bound_around(read: Node, name: str, scope: Node) -> bool:
    """Whether a lambda or a comprehension between the read and its def binds
    the name for itself."""
    current = read.parent
    while current is not None and current.id != scope.id:
        if (
            current.type == cs.TS_PY_LAMBDA or current.type in cs.PY_COMPREHENSION_TYPES
        ) and name in _inner_scope_bindings(current):
            return True
        current = current.parent
    return False


def sole_bound_call(name: Node) -> Node | None:
    """The call the name read at `name` holds, if it holds anything: the def
    the read sits in binds it once, by a plain `name = call()`, annotated or
    not. A read before that binding raises rather than reading another
    value, so where the one binding sits does not matter.

    None for a parameter, a name a `global` or `nonlocal` declares (in a
    nested def too, which rebinds it from there), one a lambda or
    comprehension around the read binds for itself, a second binding of any
    kind, or a name the def does not bind.
    """
    text = safe_decode_text(name)
    scope = _own_scope(name)
    if not text or scope is None or scope.type != cs.TS_PY_FUNCTION_DEFINITION:
        return None
    if _bound_around(name, text, scope):
        return None
    if text in _parameter_names(scope) or text in _declared_anywhere_in(scope):
        return None
    binders = [
        binder
        for binder, identifier in _bindings_in(scope)
        if safe_decode_text(identifier) == text
    ]
    return _call_bound_by(binders[0]) if len(binders) == 1 else None


def _declared_anywhere_in(scope: Node) -> set[str]:
    """Every name a `global` or `nonlocal` under `scope` declares, its nested
    defs' included: unlike `_declared_non_local`, which keeps to the scope's
    own body."""
    declared: set[str] = set()
    stack = [scope]
    while stack:
        node = stack.pop()
        if node.type in cs.PY_DECLARATION_TYPES:
            declared.update(_declared_names(node))
        else:
            stack.extend(node.named_children)
    return declared


def _binding_events(
    name: str, before: int, caller: Node
) -> list[tuple[int, Node | None]]:
    """(position, the call bound, or None for any other binding), for every
    binding of `name` in the caller's own scope before byte `before`."""
    return [
        (identifier.start_byte, _call_bound_by(binder))
        for binder, identifier in _bindings_in(caller)
        if identifier.end_byte <= before and safe_decode_text(identifier) == name
    ]


def _supersedes_annotation(name: str, before: int, caller: Node) -> bool:
    """Whether anything rebound `name` between its annotation and `before`.

    The stored text describes the value the name was ANNOTATED with, so it
    applies only while that value is still what the name holds. The nearest
    binding before this point decides. The annotation completes that
    binding in exactly two shapes: the annotated statement itself
    (`q: tuple[int, Banner] = untyped()`, where the call's return says
    nothing and the annotation is the only thing that can type it), and the
    assignment a bare `q: T` declaration was made for. Any other nearest
    binding -- `p = opaque()`, `p = supplied`, `p += x`, `for p in xs`,
    `with cm as p` -- is a value the annotation never described, so the
    text does not apply to it.

    A parameter has no binding node in the body at all, so a typed
    parameter keeps its annotation until something in the body rebinds it
    (greptile-local, #1900).

    Position matters and is why this lives here rather than in the pass
    that writes the map: a name rebound AFTER an unpack still held the
    annotated value at the unpack, and clearing the map entry would untype
    that earlier use (Greptile, #1919).
    """
    bindings = [
        (identifier.start_byte, binder)
        for binder, identifier in _bindings_in(caller)
        if identifier.end_byte <= before and safe_decode_text(identifier) == name
    ]
    if not bindings:
        # A typed parameter: nothing in the body has rebound it.
        return False
    _position, nearest = max(bindings, key=lambda event: event[0])
    # Only the NEAREST binding decides: it is what the name holds here.
    # The annotation completes it when that binding is the annotated
    # statement itself, or the assignment a bare declaration was made for
    # (a declaration binds nothing, so the nearest is that assignment and
    # the annotation is still the only thing that can type it).
    return not _annotates(nearest) and not _declared_before(name, nearest, caller)


def _declared_before(name: str, binder: Node, caller: Node) -> bool:
    """Whether `binder` is the assignment a bare `name: T` was declared for.

    A declaration binds no value, so the FIRST assignment after it is what
    it was declared for and the annotation is still the only thing that can
    type the name. Only that one: after `q: T; q = opaque(0); q = opaque(1)`
    the name holds the second call's result, which the declaration never
    described, so a later assignment supersedes it like any other rebinding
    (Greptile, #1919).
    """
    # The NEAREST declaration before this binding, not the earliest: a body
    # may declare the same name twice, and the later declaration is the one
    # describing the value bound after it (Greptile, #1919).
    declarations = [
        other.end_byte
        for other, identifier in _bindings_in(caller)
        if safe_decode_text(identifier) == name
        and _annotates(other)
        and other.child_by_field_name(cs.TS_FIELD_RIGHT) is None
        and other.end_byte <= binder.start_byte
    ]
    if not declarations:
        return False
    declared = max(declarations)
    # The first binding after THAT declaration, and nothing later.
    first = min(
        (
            other.start_byte
            for other, identifier in _bindings_in(caller)
            if safe_decode_text(identifier) == name
            and not _annotates(other)
            and other.start_byte >= declared
        ),
        default=None,
    )
    return first is not None and binder.start_byte == first


def _annotates(binder: Node) -> bool:
    """Whether a binding node carries the annotation it binds (`p: T = v`)."""
    return (
        binder.type == cs.TS_PY_ASSIGNMENT
        and binder.child_by_field_name(cs.TS_FIELD_TYPE) is not None
    )


def _enclosing_functions(own: Node, stop: Node) -> Iterator[Node]:
    """Function scopes ENCLOSING the scope `own`, innermost first, up to
    `stop`.

    `own` itself is skipped, whatever it is: a `nonlocal` never binds in the
    scope that declares it, and a class body's `nonlocal` binds the nearest
    enclosing FUNCTION (bot review).
    """
    current = own.parent
    while current is not None:
        if current.type == cs.TS_PY_FUNCTION_DEFINITION:
            yield current
        if current.id == stop.id:
            return
        current = current.parent


def _own_scope(node: Node) -> Node | None:
    """The def, class or module whose body a node sits in directly."""
    current = node.parent
    while current is not None and current.type not in cs.PY_SCOPE_TYPES:
        current = current.parent
    return current


def _returns_for(return_node: Node, function_node: Node) -> bool:
    """Whether a `return` under a Python def returns for that def rather than
    for a def or class nested in it; a JS/TS method is not filtered."""
    if function_node.type != cs.TS_PY_FUNCTION_DEFINITION:
        return True
    own = _own_scope(return_node)
    return own is not None and own.id == function_node.id


def _nonlocal_names(binding: Node, scope: Node) -> frozenset[str]:
    """The names `binding` rebinds in `scope` through a `nonlocal`.

    A `nonlocal x` makes an assignment to `x` in that body rebind the
    enclosing function's `x`, so the binding belongs to the enclosing map
    even though it sits in a nested scope (#1922). `global` is different:
    it binds the module's name, leaving the enclosing local alone.

    Decided per binding, from the binding's OWN body (#2124): a `nonlocal v`
    in `middle` does not reach an `inner` below it that declares nothing,
    whose `v = ...` binds inner's own local. And the declaration must
    resolve to `scope`: Python binds the NEAREST enclosing function scope
    that already binds the name, so an `inner` declaring `nonlocal v` under
    a `middle` that binds `v` rebinds middle's `v`, not outer's (Greptile,
    PR #1928).
    """
    own = _own_scope(binding)
    if own is None or own.id == scope.id:
        return frozenset()
    return frozenset(
        name for name in scope_facts(own).nonlocals if _owned_by(own, name, scope)
    )


def _owned_by(own: Node, name: str, scope: Node) -> bool:
    """Whether a `nonlocal name` in the scope `own` rebinds `scope`'s own."""
    for fn in _enclosing_functions(own, scope):
        facts = scope_facts(fn)
        # A parameter is a binding too: `nonlocal v` inside a def nested in
        # `middle(v)` names middle's parameter (bot review). A function that
        # itself declares the name `nonlocal` (or `global`) forwards it
        # rather than owning it, so the search continues outward past it
        # (bot review).
        if (name in facts.bound or name in facts.params) and (
            name not in facts.declared
        ):
            return fn.id == scope.id
    # No enclosing binder found: the declaration is unresolved (or `scope`
    # is the only candidate), so keep the previous behaviour and let `scope`
    # own it.
    return True


def _rebinds_nonlocal(binding: Node, scope: Node) -> bool:
    """Whether a nested assignment or `for` rebinds a name of `scope`'s that
    its own body declares `nonlocal`."""
    left = binding.child_by_field_name(cs.TS_FIELD_LEFT)
    if left is None:
        return False
    if not (declared := _nonlocal_names(binding, scope)):
        return False
    return any(
        safe_decode_text(identifier) in declared for identifier in pattern_names(left)
    )


def _belongs_to(binding: Node, scope: Node) -> bool:
    """Whether an assignment or `for` binds into `scope`'s own names: it sits
    in `scope`'s body, or rebinds one of them through `nonlocal`."""
    return _scope_of(binding) == scope.id or _rebinds_nonlocal(binding, scope)


def _own_bound_names(scope: Node) -> frozenset[str]:
    """Every name `scope`'s own body binds, parameters included."""
    facts = scope_facts(scope)
    return facts.bound.union(facts.params)


def _is_type_checking_guard(condition: Node | None) -> bool:
    """Whether an `if` condition is the `TYPE_CHECKING` flag itself, bare or
    qualified (`typing.TYPE_CHECKING`). `not typing.TYPE_CHECKING` guards
    the code that runs (Greptile, #2582), so any other expression is not."""
    if condition is not None and condition.type == cs.TS_PY_ATTRIBUTE:
        condition = condition.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
    return (
        condition is not None
        and condition.type == cs.TS_PY_IDENTIFIER
        and safe_decode_text(condition) == cs.PY_TYPE_CHECKING
    )


def under_type_checking(node: Node) -> bool:
    """Whether `node` sits in the body of an `if TYPE_CHECKING:` block."""
    current = node.parent
    while current is not None:
        if current.type == cs.TS_PY_IF_STATEMENT and _is_type_checking_guard(
            current.child_by_field_name(cs.TS_FIELD_CONDITION)
        ):
            body = current.child_by_field_name(cs.TS_FIELD_CONSEQUENCE)
            if body is not None and body.start_byte <= node.start_byte < body.end_byte:
                return True
        current = current.parent
    return False


def _binds_only_its_own_class(caller: Node, name: str) -> bool:
    """Whether `name` is a class the nearest def binding it defines, and that
    def gives the name no other value: calling it constructs that class."""
    scope: Node | None = caller
    while scope is not None:
        if scope.type == cs.TS_PY_FUNCTION_DEFINITION:
            if name in scope_facts(scope).params:
                return False
            binders = {
                binder.type
                for binder, identifier in _bindings_in(scope)
                if safe_decode_text(identifier) == name
            }
            if binders:
                return binders == {cs.TS_PY_CLASS_DEFINITION}
        scope = scope.parent
    return False


def _function_binds(scope: Node, name: str) -> bool:
    """Whether a def enclosing `scope` (or `scope` itself) binds `name`, an
    import included: Python skips class bodies, as `_locally_bound_names`
    does."""
    current: Node | None = scope
    while current is not None:
        if current.type == cs.TS_PY_FUNCTION_DEFINITION:
            facts = scope_facts(current)
            if name in facts.params or name in facts.bound:
                return True
        current = current.parent
    return False


def _with_targets(
    scope: Node, statements: list[Node], case_clauses: list[Node]
) -> list[WithTarget]:
    """The with targets `scope`'s own body binds, each only where no later
    binding in that body rebinds the name.

    The type map is flat per body, so it holds one type per name. A later
    `v = Other()` (or another `with ... as v`) describes the value from
    there on and keeps its type; the with target must not overwrite it,
    whichever pass happens to run first. An earlier binding is superseded by
    the with target, which is written over it. A later `case ... as v`
    alias rebinds the name the same way, even when the class it matches
    cannot be typed.
    """
    targets = [
        target
        for statement in statements
        if _scope_of(statement) == scope.id
        for target in _with_items(statement)
    ]
    if not targets:
        return []
    last: dict[str, int] = {}
    for _binder, identifier in _bindings_in(scope):
        if name := safe_decode_text(identifier):
            last[name] = max(last.get(name, -1), identifier.start_byte)
    for name, position in _alias_positions(case_clauses).items():
        last[name] = max(last.get(name, -1), position)
    return [target for target in targets if last.get(target.name) == target.binds_at]


def _comprehension_names(comprehension: Node) -> frozenset[str]:
    """The names a comprehension's `for ... in` clauses bind."""
    names: set[str] = set()
    for clause in comprehension.children:
        if clause.type != cs.TS_PY_FOR_IN_CLAUSE:
            continue
        left = clause.child_by_field_name(cs.TS_FIELD_LEFT)
        for identifier in pattern_names(left) if left is not None else ():
            if name := safe_decode_text(identifier):
                names.add(name)
    return frozenset(names)


def _homogeneous_element(name: str, inner: str) -> str | None:
    """The single element type a container annotation guarantees, else ``None``.

    ``tuple[Widget, Banner]`` guarantees nothing about a given element, so
    only ``tuple[Widget]`` and the homogeneous ``tuple[Widget, ...]`` pass;
    generators yield their first argument; every other container takes
    exactly one. A nested-generic first argument survives to the caller's
    trust check, which rejects it.
    """
    parts = [part.strip() for part in inner.split(cs.CHAR_COMMA)]
    if name in cs.PY_TUPLE_CONTAINERS:
        if len(parts) == 1 or (len(parts) == 2 and parts[1] == cs.PY_ELLIPSIS):
            return parts[0]
        return None
    if limit := cs.PY_GENERATOR_ARG_LIMITS.get(name):
        return parts[0] if len(parts) <= limit else None
    return parts[0] if len(parts) == 1 else None


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from ..factory import ASTCacheProtocol
    from ..import_processor import ImportProcessor
    from ..js_ts.type_inference import JsTypeInferenceEngine

    # A plain class, not a Protocol: a protocol's stub methods count as
    # abstract, and this base sits ahead of the mixins that implement them in
    # the engine's MRO. It exists for the checker only.
    class _AstAnalyzerDeps:
        import_processor: ImportProcessor

        def build_local_variable_type_map(
            self, caller_node: Node, module_qn: str, class_context: str | None = None
        ) -> dict[str, str]: ...

        def _extract_full_method_call(self, attr_node: Node) -> str | None: ...

        def _parameter_call_type(
            self, call: Node, callee: str, module_qn: str
        ) -> str | None: ...

        def _resolve_method_qualified_name(
            self,
            method_call: str,
            module_qn: str,
            local_var_types: dict[str, str] | None = None,
        ) -> str | None: ...

        def _analyze_comprehension(
            self, comp_node: Node, local_var_types: dict[str, str], module_qn: str
        ) -> None: ...

        def _analyze_for_loop(
            self, for_node: Node, local_var_types: dict[str, str], module_qn: str
        ) -> None: ...

        def _infer_instance_variable_types_from_assignments(
            self,
            assignments: list[Node],
            local_var_types: dict[str, str],
            module_qn: str,
        ) -> None: ...

        def _type_with_targets(
            self,
            targets: list[WithTarget],
            local_var_types: dict[str, str],
            module_qn: str,
            dropped: set[str] | None = None,
        ) -> list[WithTarget]: ...

    _AstBase: type = _AstAnalyzerDeps
else:
    _AstBase = object


def _in_first_comprehension_iterable(node: Node, comprehension: Node) -> bool:
    # In Python 3, only the outermost `for_in_clause`'s iterable expression is
    # evaluated in the enclosing scope; all comprehension targets shadow outer
    # names inside the body, filters, and subsequent clauses.
    first_for = next(
        (c for c in comprehension.named_children if c.type == cs.TS_PY_FOR_IN_CLAUSE),
        None,
    )
    if first_for is None:
        return False
    first_right = first_for.child_by_field_name(cs.FIELD_RIGHT)
    return (
        first_right is not None
        and first_right.start_byte <= node.start_byte
        and node.end_byte <= first_right.end_byte
    )


def _scope_bindings_if_active(
    scope: Node,
    child: Node,
    node: Node,
    import_map: dict[str, str],
    in_nested_fn: bool,
) -> tuple[set[str] | frozenset[str] | None, bool]:
    scope_type = scope.type
    if scope_type in cs.PY_COMPREHENSION_TYPES and not _in_first_comprehension_iterable(
        node, scope
    ):
        return _inner_scope_bindings(scope), True
    is_body = child == scope.child_by_field_name(cs.FIELD_BODY)
    if not is_body:
        return None, False
    if scope_type == cs.TS_PY_LAMBDA:
        return _inner_scope_bindings(scope), True
    if scope_type == cs.TS_PY_FUNCTION_DEFINITION:
        return _locally_bound_names(scope, import_map), True
    if scope_type == cs.TS_PY_CLASS_DEFINITION and not in_nested_fn:
        return _locally_bound_names(scope, import_map), False
    return None, False


class PythonAstAnalyzerMixin(_AstBase):
    __slots__ = ()

    def locally_bound_names(self, caller: Node, module_qn: str) -> frozenset[str]:
        """`local_names` under the caller's module's import map."""
        import_map = self.import_processor.import_mapping.get(module_qn) or {}
        return local_names(caller, import_map)

    def is_name_shadowed_at(self, node: Node, name: str, module_qn: str) -> bool:
        """Whether `name` at `node`'s position is shadowed by an enclosing
        comprehension, lambda, function, or class-body binding (Greptile P1,
        #4131)."""
        import_map = self.import_processor.import_mapping.get(module_qn) or {}
        in_nested_fn = False
        child = node
        scope = node.parent
        while scope is not None:
            bindings, enters_fn = _scope_bindings_if_active(
                scope, child, node, import_map, in_nested_fn
            )
            if bindings is not None and name in bindings:
                return True
            in_nested_fn = in_nested_fn or enters_fn
            child, scope = scope, scope.parent
        return False

    def rebound_receivers(self, caller: Node) -> frozenset[str]:
        """`rebound_receivers` of the caller."""
        return rebound_receivers(caller)

    def binder_names(self, node: Node) -> list[str]:
        """The names ONE statement or expression binds itself, by every
        binding form `binding_targets` knows (`for`, `with ... as`,
        unpacking, `except ... as`, `import`, a nested def or class, a
        `case` capture), for a census that must not miss a rebinding."""
        return [
            name
            for target in binding_targets(node)
            for identifier in pattern_names(target)
            if (name := safe_decode_text(identifier))
        ]

    def own_class_rebinds_import(
        self, module_qn: str, name: str, scope: Node | None = None
    ) -> bool:
        """Whether the module's own `class name` rebinds an imported `name`.

        Module-level code has run by the time a function reads the name, so
        the binding written last is the one it sees: a class defined after
        `import pkg` makes `pkg.Client` the class's attribute, an import
        written after the class makes it the package's again. A class under
        `if TYPE_CHECKING:` never runs, so it rebinds nothing. A function
        around `scope` that binds the name itself (`import pkg` again, a
        parameter) reads its own binding, never the module's. Read only when
        the module both imports the name and defines a class of it.
        """
        own_class = f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        if (
            name not in import_map
            or self.function_registry.get(own_class) != NodeType.CLASS
        ):
            return False
        file_path = self.module_qn_to_file_path.get(module_qn)
        if not file_path or not (entry := self.ast_cache.load(file_path)):
            return False
        if scope is not None and _function_binds(scope, name):
            return False
        last: tuple[int, str] | None = None
        for binder, identifier in _bindings_in(entry[0]):
            if (
                safe_decode_text(identifier) == name
                and not under_type_checking(binder)
                and (last is None or identifier.start_byte > last[0])
            ):
                last = (identifier.start_byte, binder.type)
        return last is not None and last[1] == cs.TS_PY_CLASS_DEFINITION

    def shadowed_import_names(self, caller: Node, module_qn: str) -> frozenset[str]:
        """The import-map names the caller's body binds as locals.

        `helpers = supplied` (or `def use(helpers)`, `for helpers in xs`, a
        `case [helpers]` capture, an enclosing def's local, ...) makes
        `helpers` local for the WHOLE body, so `helpers.make_pair()` can
        never reach the module the import map holds under that name
        (issue #1907). A body-level import the map reflects is a re-import,
        not a shadow, and stays out of the set.
        """
        import_map = self.import_processor.import_mapping.get(module_qn)
        if not import_map:
            return frozenset()
        return _locally_bound_names(caller, import_map) & frozenset(import_map)

    def shadowed_local_names(self, caller: Node, module_qn: str) -> frozenset[str]:
        """Every name bound locally in `caller` or any enclosing def, including
        shadows of same-module classes and functions (not only imported names).
        Body-level re-imports matching `import_map` stay out."""
        scope: Node | None = caller
        while scope is not None and scope.type != cs.TS_PY_FUNCTION_DEFINITION:
            scope = scope.parent
        if scope is None:
            return frozenset()
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        return _locally_bound_names(scope, import_map)

    queries: Mapping[cs.SupportedLanguage, LanguageQueries]
    module_qn_to_file_path: dict[str, Path]
    ast_cache: ASTCacheProtocol
    function_registry: FunctionRegistryTrieProtocol

    _js_type_inference_getter: Callable[[], JsTypeInferenceEngine]

    @abstractmethod
    def _infer_type_from_expression(
        self, node: Node, module_qn: str, scope: Node | None = None
    ) -> str | None: ...

    @abstractmethod
    def _infer_type_from_expression_simple(
        self, node: Node, module_qn: str
    ) -> str | None: ...

    @abstractmethod
    def _infer_type_from_expression_complex(
        self, node: Node, module_qn: str, local_var_types: dict[str, str]
    ) -> str | None: ...

    @abstractmethod
    def _infer_method_call_return_type(
        self,
        method_qn: str,
        module_qn: str,
        local_var_types: dict[str, str] | None,
        scope: Node | None = None,
    ) -> str | None: ...

    @abstractmethod
    def _find_class_in_scope(self, class_name: str, module_qn: str) -> str | None: ...

    @abstractmethod
    def _infer_free_function_return_type(
        self, callee: str, module_qn: str
    ) -> str | None: ...

    @abstractmethod
    def _resolved_type(self, type_name: str, module_qn: str) -> str | None: ...

    _definition_indexes: PythonDefinitionIndexes

    def _traverse_single_pass(
        self, node: Node, local_var_types: dict[str, str], module_qn: str
    ) -> tuple[list[Node], list[Node], _BindingDecisions]:
        """Types locals in one traversal; returns (comprehensions, for
        statements) so the coordinator can re-run loop inference after the
        attribute passes populate ``self.x`` types, and the match and
        with decisions, which it applies again after that run."""
        (
            assignments,
            comprehensions,
            for_statements,
            with_statements,
            named_expressions,
            case_clauses,
        ) = self._collect_traverse_nodes(node)

        # Only what THIS body binds. The captures above walk the whole
        # subtree, so a name bound inside a nested def or class body would
        # otherwise be recorded in this function's map and type an outer
        # receiver of the same name by the inner binding's class (#1922).
        # Python's scoping makes them different objects: an inner local is
        # local to the inner body, and a class body's names are attributes
        # reached through the class, never as a bare name in the function
        # around it. The unpacking and annotation passes apply the same rule
        # themselves, for the same reason.
        #
        # The exception is `nonlocal`: it makes a nested assignment rebind
        # THIS body's name rather than create one of its own, so that
        # binding does belong here (Greptile, #1922). `global` is not an
        # exception -- it binds the module name, and the enclosing
        # function's local of the same name is untouched.
        assignments = [a for a in assignments if _belongs_to(a, node)]
        # A walrus binds into the scope it sits in directly, like an
        # assignment; one inside a nested def, class or lambda body belongs
        # to that body, not this one. A walrus inside a comprehension binds
        # here too (PEP 572): the comprehension is no scope for it. A
        # `case` arm's captures belong to the `match`'s own body the same way.
        named_expressions = [
            w for w in named_expressions if _walrus_belongs_to(w, node)
        ]
        # A walrus a nested def rebinds through `nonlocal` reads its value
        # in that def's scope, not this one, so it never reads this map
        # (Greptile P1 on #3585).
        nested_walruses = {
            w.id for w in named_expressions if _walrus_scope_id(w) != node.id
        }
        case_clauses = [c for c in case_clauses if _scope_of(c) == node.id]
        # Every other writer into the map takes the same rule (#2124). A
        # nested `for` target is the nested body's local unless declared
        # `nonlocal` there. A comprehension is a scope of its own that
        # cannot declare `nonlocal`, so one in a nested body binds nothing
        # here; one in this body still types its variables for calls inside
        # it, except a name this body binds itself, whose type it must not
        # overwrite (`analyze_scoped_comprehensions`).
        for_statements = [f for f in for_statements if _belongs_to(f, node)]
        comprehensions = [c for c in comprehensions if _scope_of(c) == node.id]

        # Assignments and walrus expressions run in document order within
        # each pass: the flat map holds one type per name, and a later
        # binding of either form describes the value from there on. A
        # walrus types exactly as an assignment to the same value: the
        # simple pass first, the complex pass after the with targets, so
        # `(t := session.fork())` reads the entered type (#3340).
        binders = sorted((*assignments, *named_expressions), key=lambda n: n.start_byte)
        # A literal types a name only when every binding of it is one: the
        # type map is flat per function, so `x = Bag(); x.get(k); x = {}`,
        # or a later `x = make_bag()` or `(x := make_bag())`, must not let
        # the literal decide every call on `x` (bot review on PR #2912). A
        # parameter is such a binding too: `def f(x: Bag)` then `x = {}`
        # keeps the calls made through the argument (Greptile, PR #2912).
        rebound = self._names_bound_to_non_literals(node, binders)
        if node.type == cs.TS_PY_FUNCTION_DEFINITION:
            rebound.update(_parameter_names(node))
        self._type_binders_simple(
            binders, nested_walruses, local_var_types, module_qn, rebound
        )

        # Between the two assignment passes: a with target types from its
        # manager, which the simple pass may have typed, and the complex pass
        # types `r = conn.send()` from the target. A manager only the complex
        # pass types is retried after it.
        with_targets = _with_targets(node, with_statements, case_clauses)
        dropped_targets: set[str] = set()
        pending = self._type_with_targets(
            with_targets, local_var_types, module_qn, dropped_targets
        )
        self._type_binders_complex(binders, nested_walruses, local_var_types, module_qn)
        self._retry_with_targets(
            pending,
            assignments,
            [w for w in named_expressions if w.id not in nested_walruses],
            local_var_types,
            module_qn,
            dropped_targets,
        )
        decisions = self._decide_case_bindings(
            node,
            case_clauses,
            assignments,
            dropped_targets,
            local_var_types,
            module_qn,
        )
        # The decisions go into the map over whatever the passes above
        # wrote, so an annotation cannot restore a type an alias dropped
        # (CodeRabbit review on #3585). They go in again after the
        # comprehension and `for` passes, which also write the map
        # without the last-binding rule.
        decisions.apply(local_var_types)

        self.analyze_scoped_comprehensions(
            node, comprehensions, local_var_types, module_qn
        )

        for for_stmt in for_statements:
            self._analyze_for_loop(for_stmt, local_var_types, module_qn)
        decisions.apply(local_var_types)

        self._infer_instance_variable_types_from_assignments(
            assignments, local_var_types, module_qn
        )
        return comprehensions, for_statements, decisions

    def _type_binders_simple(
        self,
        binders: list[Node],
        nested_walruses: set[int],
        local_var_types: dict[str, str],
        module_qn: str,
        rebound: set[str] | None = None,
    ) -> None:
        """The simple pass over assignments and walruses, in document
        order. A walrus a nested def rebinds through `nonlocal` reads its
        value in that def's scope, not this one. `rebound`: the names some
        binding gives a value other than a literal, which a literal does
        not type."""
        for binder in binders:
            if binder.type == cs.TS_PY_ASSIGNMENT:
                self._process_assignment_simple(
                    binder, local_var_types, module_qn, rebound
                )
            elif binder.id in nested_walruses:
                self._process_nonlocal_walrus(binder, local_var_types, module_qn)
            else:
                self._process_walrus_simple(binder, local_var_types, module_qn, rebound)

    def _type_binders_complex(
        self,
        binders: list[Node],
        nested_walruses: set[int],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        """The complex pass over assignments and walruses, in document
        order; a nested def's `nonlocal` walrus never reads this map."""
        for binder in binders:
            if binder.type == cs.TS_PY_ASSIGNMENT:
                self._process_assignment_complex(binder, local_var_types, module_qn)
            elif binder.id not in nested_walruses:
                self._process_walrus_complex(binder, local_var_types, module_qn)

    def _retry_with_targets(
        self,
        pending: list[WithTarget],
        assignments: list[Node],
        walruses: list[Node],
        local_var_types: dict[str, str],
        module_qn: str,
        dropped_targets: set[str],
    ) -> None:
        """Type the with targets whose managers only the complex pass
        typed. The complex pass went by an assignment reading a target
        typed only by the retry (`forked = session.fork()`), so it runs
        again over the assignments and walruses whenever a retry types a
        manager; it types only names still untyped. Each round types at
        least one more manager, so the loop ends."""
        while pending:
            retried = self._type_with_targets(
                pending, local_var_types, module_qn, dropped_targets
            )
            if len(retried) == len(pending):
                return
            typed_now = [target for target in pending if target not in retried]
            pending = retried
            for assignment in assignments:
                self._retype_after_with_targets(
                    assignment, typed_now, local_var_types, module_qn
                )
            for walrus in walruses:
                self._retype_walrus_after_with_targets(
                    walrus, typed_now, local_var_types, module_qn
                )

    def _decide_case_bindings(
        self,
        node: Node,
        case_clauses: list[Node],
        assignments: list[Node],
        dropped_targets: set[str],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> _BindingDecisions:
        """What the match passes decide, with the annotation and unpacking
        passes that run between them.

        `case C(...) as t` types `t` as C (#3340), and a bare `case t:` as
        its subject's type. Like a with target a `@contextmanager` factory
        left untyped, such a binding decides its name's type only when it
        is the last binding, and only from the name's first `case` binding
        on: the decisions are kept aside until the comprehension and `for`
        passes, and the capture and unpacking passes read them by
        position. An unpacking in a case body (`a, b = t.pair()`) reads
        the alias's or capture's type, one before the `match` the earlier
        binding's (Greptile P1s on #3585)."""
        last_bindings = _match_last_bindings(node, case_clauses)
        decisions = _BindingDecisions(
            last_bindings,
            {
                name: min(positions)
                for name, positions in _match_binding_positions(case_clauses).items()
            }
            | {name: last_bindings.get(name, -1) for name in dropped_targets},
            dict.fromkeys(dropped_targets),
        )
        decisions.types |= self._type_match_aliases(node, case_clauses, module_qn)
        self._process_assignment_annotation(
            node, assignments, local_var_types, module_qn
        )
        # Bare captures run on both sides of the unpacking pass: a capture
        # whose subject only the unpacking types (`s, other =
        # make_pair()`) is typed after it. The unpacking pass fills only
        # untyped names, so running it again once such a capture is typed
        # fills what its body unpacks from it without overwriting anything.
        captured = self._type_match_captures(
            node, case_clauses, decisions, local_var_types, module_qn
        )
        decisions.types |= captured
        self._process_assignment_unpacking(
            node, assignments, local_var_types, module_qn, decisions
        )
        recaptured = self._type_match_captures(
            node, case_clauses, decisions, local_var_types, module_qn
        )
        if recaptured != captured:
            decisions.types |= recaptured
            self._process_assignment_unpacking(
                node, assignments, local_var_types, module_qn, decisions
            )
        return decisions

    def _retype_after_with_targets(
        self,
        assignment: Node,
        typed_now: list[WithTarget],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        """Re-run the complex pass on one assignment once a retry has typed
        `typed_now`, without the targets bound only after it: an assignment
        before `with pool as session` read the earlier `session`, not the
        entered value."""
        later = {
            target.name: local_var_types.pop(target.name)
            for target in typed_now
            if target.binds_at > assignment.start_byte
            and target.name in local_var_types
        }
        try:
            self._process_assignment_complex(assignment, local_var_types, module_qn)
        finally:
            local_var_types.update(later)

    def _retype_walrus_after_with_targets(
        self,
        walrus: Node,
        typed_now: list[WithTarget],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        """The walrus form of `_retype_after_with_targets`: a walrus
        reading a target typed only by the retry (`(w := session.fork())`)
        is retyped with the same later-binding guard."""
        later = {
            target.name: local_var_types.pop(target.name)
            for target in typed_now
            if target.binds_at > walrus.start_byte and target.name in local_var_types
        }
        try:
            self._process_walrus_complex(walrus, local_var_types, module_qn)
        finally:
            local_var_types.update(later)

    def _collect_traverse_nodes(
        self, node: Node
    ) -> tuple[list[Node], list[Node], list[Node], list[Node], list[Node], list[Node]]:
        """(assignments, comprehensions, for statements, with statements,
        named expressions, case clauses) under `node`.

        Uses the cached query when the Python grammar is loaded, and falls
        back to a plain tree walk when it is not or the query fails.
        """
        py_lang_queries = self.queries.get(cs.SupportedLanguage.PYTHON)
        py_lang_obj = py_lang_queries["language"] if py_lang_queries else None
        if py_lang_obj is not None:
            try:
                q = get_cached_query(py_lang_obj, _PY_TRAVERSE_QUERY)
                cursor = QueryCursor(q)
                captures = sorted_captures(cursor, node)
                return (
                    captures.get("assignment", []),
                    captures.get("comprehension", []),
                    captures.get("for_stmt", []),
                    captures.get(_WITH_STMT_CAPTURE, []),
                    captures.get("named_expr", []),
                    captures.get("case_clause", []),
                )
            except Exception:  # noqa: S110 - a failed query falls back to the walk below
                pass

        assignments: list[Node] = []
        comprehensions: list[Node] = []
        for_statements: list[Node] = []
        with_statements: list[Node] = []
        named_expressions: list[Node] = []
        case_clauses: list[Node] = []
        stack: list[Node] = [node]
        while stack:
            current = stack.pop()
            node_type = current.type

            if node_type == cs.TS_PY_ASSIGNMENT:
                assignments.append(current)
            elif node_type in cs.PY_COMPREHENSION_TYPES:
                comprehensions.append(current)
            elif node_type == cs.TS_PY_FOR_STATEMENT:
                for_statements.append(current)
            elif node_type == cs.TS_PY_WITH_STATEMENT:
                with_statements.append(current)
            elif node_type == cs.TS_PY_NAMED_EXPRESSION:
                named_expressions.append(current)
            elif node_type == cs.TS_PY_CASE_CLAUSE:
                case_clauses.append(current)

            stack.extend(reversed(current.children))
        return (
            assignments,
            comprehensions,
            for_statements,
            with_statements,
            named_expressions,
            case_clauses,
        )

    def analyze_scoped_comprehensions(
        self,
        scope: Node,
        comprehensions: list[Node],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        """Type `scope`'s comprehension targets, one target at a time.

        A target named like one of `scope`'s own bindings is skipped, since
        the comprehension's variable is a different object; the others keep
        their types. Skipping the whole comprehension on any overlap left a
        non-overlapping target untyped (#2201).
        """
        if not comprehensions:
            return
        own_names = _own_bound_names(scope)
        last = _comprehension_last_bindings(scope)
        for comp in comprehensions:
            scratch = dict(local_var_types)
            self._analyze_comprehension(comp, scratch, module_qn)
            self._type_comprehension_walrus(
                comp, scratch, local_var_types, module_qn, last
            )
            for name in _comprehension_names(comp) - own_names:
                if name in scratch:
                    local_var_types[name] = scratch[name]

    def _names_bound_to_non_literals(
        self, scope: Node, binders: list[Node]
    ) -> set[str]:
        # The assignments and walruses (`(x := make_bag())`) that bind a
        # name to anything but a literal, and, for a name a literal binds,
        # every other form that binds it: an unpacking (`x, n = pair()`), a
        # `for`, `with` or `except` target, an import (Greptile, PR #2912).
        names: set[str] = set()
        literal_binders: set[int] = set()
        literal_names: set[str] = set()
        for binder in binders:
            name, value = self._binder_name_and_value(binder)
            if not name or value is None:
                continue
            if python_literal_type(value) is None:
                names.add(name)
            else:
                literal_binders.add(binder.id)
                literal_names.add(name)
        if literal_names - names:
            names |= _names_bound_by_others(scope, literal_binders, literal_names)
        return names

    def _binder_name_and_value(self, binder: Node) -> tuple[str | None, Node | None]:
        # (name, value) of a plain assignment or a walrus.
        if binder.type != cs.TS_PY_ASSIGNMENT:
            return _walrus_parts(binder)
        left = binder.child_by_field_name(cs.TS_FIELD_LEFT)
        name = (
            self._extract_assignment_variable_name(left) if left is not None else None
        )
        return name, binder.child_by_field_name(cs.TS_FIELD_RIGHT)

    def _process_assignment_simple(
        self,
        assignment_node: Node,
        local_var_types: dict[str, str],
        module_qn: str,
        rebound: set[str] | None = None,
    ) -> None:
        left_node = assignment_node.child_by_field_name(cs.TS_FIELD_LEFT)
        right_node = assignment_node.child_by_field_name(cs.TS_FIELD_RIGHT)

        if not left_node or not right_node:
            return

        var_name = self._extract_assignment_variable_name(left_node)
        if not var_name:
            return

        if inferred_type := self._infer_type_from_expression_simple(
            right_node, module_qn
        ) or (
            None
            if rebound is not None and var_name in rebound
            else self._unannotated_literal_type(assignment_node, right_node, module_qn)
        ):
            local_var_types[var_name] = inferred_type
            logger.debug(lg.PY_TYPE_SIMPLE, var=var_name, type=inferred_type)

    def _unannotated_literal_type(
        self, assignment: Node, value: Node, module_qn: str
    ) -> str | None:
        """`d = {}`: the builtin the literal is, so `d.get(k)` is `dict.get` and
        not a first-party `get` that shares the name (issue #2859). An annotated
        assignment (`q: tuple[W, B] = (...)`) is left to its annotation, which
        says more than the literal does."""
        if assignment.child_by_field_name(cs.TS_FIELD_TYPE) is not None:
            return None
        return self._literal_type(value, module_qn)

    def _literal_type(self, value: Node, module_qn: str) -> str | None:
        """The builtin a literal is, with its element for a container of like
        constructors: `[Widget()]` is a `list[Widget]`."""
        builtin = unshadowed_literal_type(
            value, module_qn, self.import_processor, self.function_registry
        )
        if builtin and (element := self._literal_element_type(value, module_qn)):
            return f"{builtin}[{element}]"
        return builtin

    def _literal_element_type(self, literal: Node, module_qn: str) -> str | None:
        """The class a literal's elements all construct, unless its name is a
        parameter's or another local's there: `def show(Widget)` can hand
        over any class."""
        element = literal_element_type(literal)
        if element and self.is_name_shadowed_at(literal, element, module_qn):
            return None
        return element

    def _process_assignment_complex(
        self, assignment_node: Node, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        left_node = assignment_node.child_by_field_name(cs.TS_FIELD_LEFT)
        right_node = assignment_node.child_by_field_name(cs.TS_FIELD_RIGHT)

        if not left_node or not right_node:
            return

        var_name = self._extract_assignment_variable_name(left_node)
        if not var_name:
            return

        if var_name in local_var_types:
            return

        if inferred_type := self._infer_type_from_expression_complex(
            right_node, module_qn, local_var_types
        ):
            local_var_types[var_name] = inferred_type
            logger.debug(lg.PY_TYPE_COMPLEX, var=var_name, type=inferred_type)

    def _process_walrus_simple(
        self,
        walrus_node: Node,
        local_var_types: dict[str, str],
        module_qn: str,
        rebound: set[str] | None = None,
    ) -> None:
        """Type a walrus target from its value, exactly as an assignment
        to the same value: `(t := Thing())` types `t` as `Thing()` does
        for `t = Thing()` (#3340), and `(d := {})` as `d = {}` does (issue
        #2859). A bare-name value reads the name's type from the map built
        so far, the copy the alias pass makes for plain assignments, which
        never sees a walrus."""
        name, value_node = _walrus_parts(walrus_node)
        if not name or value_node is None:
            return
        inferred_type = (
            self._infer_type_from_expression_simple(value_node, module_qn)
            or _identifier_type(value_node, local_var_types)
            or (
                None
                if rebound is not None and name in rebound
                else self._literal_type(value_node, module_qn)
            )
        )
        if inferred_type:
            local_var_types[name] = inferred_type
            logger.debug(lg.PY_TYPE_SIMPLE, var=name, type=inferred_type)

    def _process_nonlocal_walrus(
        self, walrus_node: Node, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        """Type a walrus a nested def rebinds through `nonlocal`: its value
        is read in the nested def's scope, where this map's names may mean
        something else, so only a value read without any local (a
        constructor call) types it. Any other value makes the name
        unknown rather than copying a type from the wrong scope."""
        name, value_node = _walrus_parts(walrus_node)
        if not name or value_node is None:
            return
        # The nested def may bind the constructor's name itself (a
        # parameter `Thing`), and then calls its own binding (CodeRabbit
        # review on #3585).
        own = _own_scope(walrus_node)
        head = call_head(value_node)
        shadowed = (
            own is not None
            and head is not None
            and safe_decode_text(head) in self.locally_bound_names(own, module_qn)
        )
        if not shadowed and (
            inferred := self._infer_type_from_expression_simple(value_node, module_qn)
        ):
            local_var_types[name] = inferred
            logger.debug(lg.PY_TYPE_SIMPLE, var=name, type=inferred)
        else:
            local_var_types.pop(name, None)

    def _process_walrus_complex(
        self, walrus_node: Node, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        name, value_node = _walrus_parts(walrus_node)
        if not name or value_node is None or name in local_var_types:
            return
        inferred_type = self._infer_type_from_expression_complex(
            value_node, module_qn, local_var_types
        ) or _identifier_type(value_node, local_var_types)
        if inferred_type:
            local_var_types[name] = inferred_type
            logger.debug(lg.PY_TYPE_COMPLEX, var=name, type=inferred_type)

    def _type_match_aliases(
        self,
        scope: Node,
        case_clauses: list[Node],
        module_qn: str,
    ) -> dict[str, str | None]:
        """Type `case C(...) as t` aliases as `C`, resolved the way a
        constructor name is (#3340); `_type_match_captures` types the
        bare captures. Returns each name whose last binding an alias is,
        with the type it decided (None for none), for the caller to
        apply from the name's first `case` binding on, all of them
        agreeing. Only the alias or capture is typed:
        narrowing the matched subject, or a capture inside the pattern,
        is a flow-sensitive question this flat map cannot answer, and a
        union of different classes names no single class. A binding a
        later binding of the same name supersedes is not typed: the map
        holds one type per name, and a with target keeps the same rule.
        When the last binding of a name is an alias, every alias of that
        name in the scope must name the same class: the body of an
        earlier `case Thing() as t` reads the map too, so `Other` from a
        later `case Other() as t` would be wrong there. An alias or
        capture that is the last binding but types nothing drops the
        name's earlier type instead of leaving it to describe a value
        the pattern replaced (Codex review on #3585)."""
        last = _match_last_bindings(scope, case_clauses)
        # A class name the function binds itself (`Thing = Other`, a
        # parameter) is not the module's class: `case Thing()` matches
        # whatever the local holds, so such a pattern types nothing
        # (Greptile P1 on #3585).
        shadowed = (
            self.locally_bound_names(scope, module_qn)
            if scope.type == cs.TS_PY_FUNCTION_DEFINITION
            else frozenset()
        )
        alias_types, alias_last, captured = self._collect_match_aliases(
            case_clauses, shadowed, module_qn
        )
        # A capture of the name in another arm (`case t if flag:` before
        # `case Thing() as t`) binds whatever was matched there, so the
        # arms agree on no single class (CodeRabbit review on #3585).
        for name in captured & alias_types.keys():
            alias_types[name].add(None)
        decided: dict[str, str | None] = {}
        for name, types in alias_types.items():
            if last.get(name, -1) > alias_last[name]:
                continue
            typed = next(iter(types)) if len(types) == 1 else None
            decided[name] = typed
            if typed:
                logger.debug(lg.PY_TYPE_SIMPLE, var=name, type=typed)
        return decided

    def _collect_match_aliases(
        self, case_clauses: list[Node], shadowed: frozenset[str], module_qn: str
    ) -> tuple[dict[str, set[str | None]], dict[str, int], set[str]]:
        """For each name a `case ... as` alias binds: the classes its
        aliases name and the position of the last one; with the names a
        capture binds anywhere in the patterns."""
        alias_types: dict[str, set[str | None]] = {}
        alias_last: dict[str, int] = {}
        captured: set[str] = set()
        for _clause, pattern in _case_patterns(case_clauses):
            for node in _pattern_nodes(pattern):
                if node.type == cs.TS_PY_CASE_PATTERN:
                    captured.update(
                        name
                        for identifier in _capture_targets(node)
                        if (name := safe_decode_text(identifier))
                    )
                alias = _alias_parts(node)
                if alias is None or not (name := safe_decode_text(alias[1])):
                    continue
                alias_types.setdefault(name, set()).add(
                    self._alias_class_type(alias[0], shadowed, module_qn)
                )
                alias_last[name] = max(alias_last.get(name, -1), alias[1].start_byte)
        return alias_types, alias_last, captured

    def _type_match_captures(
        self,
        scope: Node,
        case_clauses: list[Node],
        decisions: _BindingDecisions,
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> dict[str, str | None]:
        """Type each bare capture `case t:` as its `match` subject's type,
        returning what each capture that is its name's last binding
        decided. As with aliases, every `case` binding of the name must
        agree: an alias, a capture inside a larger pattern, or a capture
        of a subject of another type leaves the name untyped (CodeRabbit
        review on #3585). The subject is read where it sits, with what is
        decided before it: a nested `match t: case u:` in a `case Thing()
        as t` body reads the alias type, and one in a `case t:` body the
        outer capture's, the captures being taken in document order. Run
        again after the unpacking pass, for a subject only an unpacking
        types (Greptile P1s on #3585)."""
        last = decisions.last
        seen = _BindingDecisions(last, decisions.since, dict(decisions.types))
        types: dict[str, set[str | None]] = {}
        bare: dict[str, set[int]] = {}
        for clause, pattern in sorted(
            _case_patterns(case_clauses), key=lambda found: found[1].start_byte
        ):
            capture = self._type_bare_capture(
                clause, pattern, seen, local_var_types, module_qn
            )
            if capture is None:
                continue
            name, position, inferred = capture
            types.setdefault(name, set()).add(inferred)
            bare.setdefault(name, set()).add(position)
            if last.get(name, -1) <= position:
                seen.types[name] = inferred
        bound = _match_binding_positions(case_clauses)
        decided: dict[str, str | None] = {}
        for name, found in types.items():
            if last.get(name, -1) > max(bare[name]):
                continue
            if bound.get(name, set()) - bare[name]:
                found.add(None)
            decided[name] = next(iter(found)) if len(found) == 1 else None
        return decided

    def _alias_class_type(
        self, pattern: Node, shadowed: frozenset[str], module_qn: str
    ) -> str | None:
        """The class a `case <pattern> as t` alias binds, or None when the
        pattern names no single class, or one the function rebinds."""
        class_name = _match_pattern_class(pattern)
        if not class_name or class_name.split(cs.SEPARATOR_DOT, 1)[0] in shadowed:
            return None
        return self._resolved_type(class_name, module_qn)

    def _type_bare_capture(
        self,
        clause: Node,
        pattern: Node,
        decisions: _BindingDecisions,
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> tuple[str, int, str | None] | None:
        """Type a bare capture `case t:` as the `match` subject's type:
        the capture binds the subject itself, so it takes whatever type
        the subject already has in the map. Only a whole-pattern single
        identifier counts: a dotted name is a value pattern, `_` binds
        nothing, and a capture inside a larger pattern is left to the
        flow pass. An untyped subject leaves the capture untyped, and
        so does a subject rebound after the `match`: the map holds the
        later type, and this pass runs after the assignment passes, so
        the type at the `match` is not recoverable from it. Left
        untyped as the name's last binding, the capture drops any
        earlier type of the name, which describes a value it replaced.
        Returns the capture's name, where it binds and its type, or None
        for a pattern that is no bare capture; the map is only read."""
        last = decisions.last
        children = pattern.named_children
        if len(children) != 1 or children[0].type != cs.TS_PY_DOTTED_NAME:
            return None
        parts = children[0].named_children
        if len(parts) != 1 or parts[0].type != cs.TS_PY_IDENTIFIER:
            return None
        name = safe_decode_text(parts[0])
        if not name:
            return None
        position = parts[0].start_byte
        statement = clause.parent
        while statement is not None and statement.type != cs.TS_PY_MATCH_STATEMENT:
            statement = statement.parent
        subject = (
            statement.child_by_field_name(cs.FIELD_SUBJECT)
            if statement is not None
            else None
        )
        if subject is None or statement is None:
            return name, position, None
        if (
            subject.type == cs.TS_PY_IDENTIFIER
            and (subject_name := safe_decode_text(subject))
            and last.get(subject_name, -1) > subject.end_byte
        ):
            # The subject is rebound after the `match` statement's
            # subject: the map already holds the later type, which is
            # not the value the capture binds, so it stays untyped. A
            # walrus inside the subject itself binds before its end, so
            # it does not trigger the skip.
            return name, position, None
        reads = decisions.reads_at(local_var_types, subject.start_byte)
        inferred = (
            self._infer_type_from_expression_simple(subject, module_qn)
            or self._infer_type_from_expression_complex(subject, module_qn, reads)
            or _identifier_type(subject, reads)
        )
        if inferred:
            logger.debug(lg.PY_TYPE_SIMPLE, var=name, type=inferred)
        return name, position, inferred

    def _type_comprehension_walrus(
        self,
        comprehension: Node,
        scratch: dict[str, str],
        local_var_types: dict[str, str],
        module_qn: str,
        last: dict[str, int],
    ) -> None:
        """Type walrus targets inside `comprehension` from `scratch`,
        which holds the comprehension's loop variables: a walrus leaks
        into the enclosing body (PEP 572), so its type belongs in the
        enclosing map, unlike a loop variable's. A name the enclosing
        body already types keeps its type -- except when the walrus
        value reads one of this comprehension's loop variables: the
        loop variable shadows the outer name inside the comprehension,
        so the enclosing-map type describes a different value and the
        scratch type wins. That win is only against the type the body
        held when the walrus runs: a binding of the same name after
        the walrus decides the map, typed or not, and the deferred
        write must not replace it. Walruses run in document order,
        each seeing the ones before it."""
        loop_names = _comprehension_names(comprehension)
        view = dict(scratch)
        for walrus in sorted(
            _walrus_nodes_under(comprehension), key=lambda node: node.start_byte
        ):
            name, value_node = _walrus_parts(walrus)
            if not name or value_node is None:
                continue
            if not (
                inferred := self._infer_type_from_expression_simple(
                    value_node, module_qn
                )
                or self._infer_type_from_expression_complex(value_node, module_qn, view)
                or _identifier_type(value_node, view)
            ):
                continue
            view[name] = inferred
            # A later binding of the name, typed or not, supersedes the
            # walrus: `t = opaque()` after the comprehension leaves `t`
            # unknown, not the loop variable's type (CodeRabbit review on
            # #3585).
            if last.get(name, -1) <= _walrus_target_start(walrus) and (
                name not in local_var_types or _references_any(value_node, loop_names)
            ):
                local_var_types[name] = inferred
                logger.debug(lg.PY_TYPE_COMPLEX, var=name, type=inferred)

    def _process_assignment_annotation(
        self,
        caller: Node,
        assignments: list[Node],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        """`q: T = ...`, or a bare `q: T`: the annotation types a name the
        value gave no type for (#1900).

        A last resort, not a pre-emption. Inference from the value keeps
        priority because it resolves further: `x: Base = Derived()` stays
        `Derived`. A declaration without a value has no right-hand side at
        all, and is typed here alone. The annotation is read the way a return
        annotation is, so `Optional[Banner]` is `Banner` and `List[Widget]`
        the `list[Widget]` marker a loop can unwrap, where the raw text would
        be unreadable downstream and cost the name the fallback edge it had
        untyped (local review P1); one that resolves to nothing types nothing.
        A `tuple[...]` alone keeps its text: it is what `_unpacked_elements`
        splits position by position, and what a typed parameter stores.

        The annotation must sit in the scope being analysed, the rule the
        unpacking pass already applies (#1919); one inside a nested def
        binds a name in that body, and recording it here would let an outer
        receiver of the same name resolve by the inner class.

        Supersession is NOT handled here. A name rebound later still holds
        the annotated value for every use before the rebinding, and this
        map is flat per function -- it cannot say "Banner until line 5,
        unknown after". Clearing the entry would untype the earlier uses
        too, which is what an earlier cut of this fix did (Greptile, #1919).
        The position test belongs where the value is read, so
        `_unpacked_elements` applies `_supersedes_annotation` at the unpack
        site, the way `_defining_call` already tests bindings before the
        site it is resolving.

        The scope rule is narrow on purpose. It keeps THIS pass from
        recording a nested body's annotation, but the value passes that run
        before it have the same defect and are not fixed here: a plain
        `v = Banner()` in a nested def reaches the enclosing map on `main`
        too, with no annotation involved (issue #1922).
        """
        # In document order, so that among SEVERAL annotations of one name
        # the last wins: a body may declare `q: A` and later `q: B`, and it
        # is the later one that describes the value bound after it
        # (Greptile, #1919). `written` tracks what THIS pass stored, so a
        # second annotation may replace its own earlier entry while an
        # inferred type from the value passes still wins over both.
        written: set[str] = set()
        for assignment in sorted(assignments, key=lambda node: node.start_byte):
            type_node = assignment.child_by_field_name(cs.TS_FIELD_TYPE)
            left = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
            if type_node is None or left is None:
                continue
            if _scope_of(assignment) != caller.id:
                continue
            var_name = self._extract_assignment_variable_name(left)
            if not var_name:
                continue
            if var_name in local_var_types and var_name not in written:
                continue
            annotation = annotation_text(type_node) or ""
            if annotated := self._type_of_annotated_name(annotation, module_qn):
                local_var_types[var_name] = annotated
                written.add(var_name)

    def _type_of_annotated_name(self, text: str, module_qn: str) -> str | None:
        text = text.strip().strip("\"'")
        if self._tuple_elements_from_text(text, "", module_qn):
            return text
        return self._annotation_type_from_text(text, "", module_qn)

    def _process_assignment_unpacking(
        self,
        caller: Node,
        assignments: list[Node],
        local_var_types: dict[str, str],
        module_qn: str,
        decisions: _BindingDecisions | None = None,
    ) -> None:
        """`_ol, _oc, inner = parsed`: bind each target to its element type.

        The single-name processors above ignore a `pattern_list` /
        `tuple_pattern` target, so an unpacked local had no type and a call on
        it fell to the bare-name fallback (issue #1896, the real shape of
        trace/sourcemap.py:225). The right-hand side is a call annotated
        `tuple[A, B, C]`, a local that was assigned such a call earlier in
        the same body, or -- when no call says anything -- a name whose own
        stored type is a `tuple[...]`: a typed parameter or an annotated local
        (#1900). The annotation is read RAW here because
        `_annotated_return_type` deliberately refuses a heterogeneous tuple,
        which is exactly what unpacking consumes position by position. The
        walk captures every assignment under the caller, including a nested
        def's, whose targets are that def's locals, not the caller's
        (CodeRabbit). Each unpacking reads the map as `decisions` say it
        stands where the unpacking is.
        """
        # `nonlocal` is the same exception the value passes make: an
        # unpacking in a nested body whose target is declared `nonlocal`
        # rebinds THIS caller's name, so it belongs here (CodeRabbit).
        unpackings = [
            assignment
            for assignment in assignments
            if _belongs_to(assignment, caller)
            and (left := assignment.child_by_field_name(cs.TS_FIELD_LEFT)) is not None
            and left.type in cs.PY_UNPACKING_TARGET_TYPES
        ]
        if not unpackings:
            return
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        bound = _locally_bound_names(caller, import_map)
        for assignment in unpackings:
            reads = (
                decisions.reads_at(local_var_types, assignment.start_byte)
                if decisions is not None
                else local_var_types
            )
            self._bind_unpacked_targets(
                assignment, caller, bound, reads, local_var_types, module_qn
            )

    def _bind_unpacked_targets(
        self,
        assignment: Node,
        caller: Node,
        bound: frozenset[str],
        reads: dict[str, str],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        """Bind the targets in `local_var_types`, reading the value's
        types from `reads`."""
        left = assignment.child_by_field_name(cs.TS_FIELD_LEFT)
        right = assignment.child_by_field_name(cs.TS_FIELD_RIGHT)
        if left is None or right is None:
            return
        nested = _scope_of(assignment) != caller.id
        elements = self._unpacked_elements(right, caller, bound, reads, module_qn)
        from_values = False
        if not elements and right.type in cs.PY_UNPACKING_VALUE_TYPES:
            # `r, w = Reader(), Writer()`: nothing annotates the right-hand
            # side, so each position takes the type of its own value (issue
            # #4369).
            elements = self._unpacked_value_elements(
                right, caller, bound, reads, module_qn, nested=nested
            )
            from_values = True
        targets = [t for t in left.named_children if t.type != cs.TS_COMMENT]
        if len(elements) == 1 and elements[0][1]:
            elements = [elements[0]] * len(targets)  # `tuple[T, ...]`
        if len(elements) != len(targets):
            return  # a count mismatch, or no tuple annotation at all
        # An assignment admitted only because a target is `nonlocal` binds
        # ONLY the declared names. Its siblings are locals of the nested
        # body: `nonlocal a` then `a, b = pair()` rebinds the enclosing
        # `a`, while `b` belongs to the inner scope and must not reach this
        # map (Greptile, #1922).
        declared = _nonlocal_names(assignment, caller) if nested else frozenset()
        values = (
            [v for v in right.named_children if v.type != cs.TS_COMMENT]
            if from_values
            else []
        )
        # RHS types are read before the assignment. Only the last write to
        # any name survives, even if the final value's type is unknown.
        last_target = {
            safe_decode_text(node): index
            for index, target in enumerate(targets)
            for node in pattern_names(target)
        }
        for index, (target, (element, _homogeneous)) in enumerate(
            zip(targets, elements, strict=True)
        ):
            # A nested pattern or a starred target binds no one type.
            name = (
                safe_decode_text(target) if target.type == cs.TS_PY_IDENTIFIER else None
            )
            if (
                not name
                or last_target.get(name) != index
                or (nested and name not in declared)
            ):
                continue
            if (
                not element
                and not nested
                and index < len(values)
                and not _literal_position_blocked(caller, assignment, name)
            ):
                # A literal value types its position like a plain assignment
                # does (`head, tail = "", ""`), unless another binding of the
                # name (or the parameter) gives it a non-literal value. The
                # last literal binding decides (`head, tail = "", ""` then
                # `head = 0` is `int`).
                last_value = _last_binding_value(caller, name)
                if last_value is not None and (
                    literal := self._literal_type(last_value, module_qn)
                ):
                    local_var_types[name] = literal
                continue
            if element:
                local_var_types.setdefault(name, element)

    def _unpacked_value_elements(
        self,
        right: Node,
        caller: Node,
        bound: frozenset[str],
        reads: dict[str, str],
        module_qn: str,
        *,
        nested: bool = False,
    ) -> list[tuple[str, bool]]:
        """(element type, False) per position of a literal sequence RHS
        (`r, w = Reader(), Writer()`). A position whose value cannot be typed
        keeps `""`, so the positions that can be typed still are. A splat in a
        value (`r, w = *xs, Writer()`, `r, w = (*xs,), Writer()`) shifts the
        positions, so the value gives no positional type at all.

        `nested`: the right-hand side sits in a nested def's body (a
        `nonlocal` unpacking), so its values are typed without this map's
        names, which may mean something else there (CodeRabbit, PR #4374)."""
        values = [
            child for child in right.named_children if child.type != cs.TS_COMMENT
        ]
        if any(
            node.type in (cs.TS_PY_LIST_SPLAT, cs.TS_PY_DICTIONARY_SPLAT)
            for value in values
            for node in (value, *value.named_children)
        ):
            return []
        return [
            (
                self._unpacked_value_type(
                    value, caller, bound, reads, module_qn, nested=nested
                )
                or "",
                False,
            )
            for value in values
        ]

    def _unpacked_value_type(
        self,
        value: Node,
        caller: Node,
        bound: frozenset[str],
        reads: dict[str, str],
        module_qn: str,
        *,
        nested: bool = False,
        depth: int = 0,
    ) -> str | None:
        """The type of one value of a literal sequence. A callee the function
        binds itself (`def pair(Reader): r, w = Reader(), Writer()`) is not the
        module's class or factory of that name, so only the parameter's own
        annotation can type its call. A class the function defines is what its
        name says.

        `nested`: the value is read in a nested def's body, where the map's
        names may mean something else. As the nonlocal walrus path does, only
        a value read without any local (a constructor call) types it."""
        callee = value.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if nested:
            own = _own_scope(value)
            head = call_head(value)
            if (
                own is not None
                and head is not None
                and safe_decode_text(head) in self.locally_bound_names(own, module_qn)
            ):
                return None
            return self._infer_type_from_expression_simple(value, module_qn)
        if (
            value.type == cs.TS_PY_CALL
            and callee is not None
            and callee.type == cs.TS_PY_IDENTIFIER
            and (name := safe_decode_text(callee)) in bound
            and name
            and not _binds_only_its_own_class(caller, name)
        ):
            return self._parameter_call_type(value, name, module_qn)
        if value.type == cs.TS_PY_IDENTIFIER:
            return self._identifier_type_at(
                value, caller, bound, reads, module_qn, depth=depth
            )
        return self._infer_type_from_expression_simple(
            value, module_qn
        ) or self._infer_type_from_expression_complex(value, module_qn, reads)

    def _identifier_type_at(
        self,
        value: Node,
        caller: Node,
        bound: frozenset[str],
        reads: dict[str, str],
        module_qn: str,
        depth: int = 0,
    ) -> str | None:
        """The type a bare-name value of an unpacking holds AT THE UNPACKING
        POSITION. `reads` is the function-wide map, which a later binding
        (`p = other()` after the unpack) may already have changed, so the
        binding that reaches the position decides: a call or literal from its
        own value, an annotated binding from its annotation, an unpacked
        target from its paired value, and any other binder from the map only
        when nothing binds the name later (CodeRabbit, PR #4374)."""
        name = safe_decode_text(value)
        if not name:
            return None
        if depth > _MAX_UNPACK_CHAIN:
            return None
        bindings = [
            (identifier.end_byte, binder)
            for binder, identifier in _bindings_in(caller)
            if identifier.end_byte <= value.start_byte
            and safe_decode_text(identifier) == name
        ]
        if not bindings:
            # A typed parameter: no binding node in the body rebinds it.
            return reads.get(name)
        _, nearest = max(bindings, key=lambda event: event[0])
        call = _call_bound_by(nearest)
        if call is not None:
            inferred = self._infer_type_from_expression_simple(
                call, module_qn
            ) or self._infer_type_from_expression_complex(call, module_qn, reads)
            if inferred:
                return inferred
            return self._annotation_type_of(nearest, module_qn)
        bound_value = (
            nearest.child_by_field_name(cs.TS_FIELD_RIGHT)
            if nearest.type == cs.TS_PY_ASSIGNMENT
            else None
        )
        if bound_value is not None:
            left = nearest.child_by_field_name(cs.TS_FIELD_LEFT)
            if left is not None and left.type in cs.PY_UNPACKING_TARGET_TYPES:
                paired = _unpacked_value_for(left, bound_value, name)
                if paired is None:
                    return None
                if python_literal_type(paired) is not None:
                    return self._literal_type(paired, module_qn)
                return self._unpacked_value_type(
                    paired, caller, bound, reads, module_qn, depth=depth + 1
                )
            if python_literal_type(bound_value) is not None:
                return self._literal_type(bound_value, module_qn)
            if bound_value.type == cs.TS_PY_IDENTIFIER:
                return self._identifier_type_at(
                    bound_value, caller, bound, reads, module_qn, depth=depth + 1
                )
            return self._annotation_type_of(nearest, module_qn)
        # Any other binder (a `for` or `with` target, an import, ...): the
        # map describes the name only if nothing bound it again after this
        # position.
        later = [
            identifier
            for binder, identifier in _bindings_in(caller)
            if identifier.end_byte > value.start_byte
            and safe_decode_text(identifier) == name
        ]
        if later:
            return None
        return self._annotation_type_of(nearest, module_qn) or reads.get(name)

    def _annotation_type_of(self, binding: Node, module_qn: str) -> str | None:
        """The declared type of an annotated binding (`p: T = ...` or a bare
        `p: T`) when the value itself says nothing, as the annotation pass
        reads it for a plain assignment."""
        annotation_node = binding.child_by_field_name(cs.TS_FIELD_TYPE)
        if annotation_node is None:
            return None
        annotation = annotation_text(annotation_node) or ""
        return self._type_of_annotated_name(annotation, module_qn) or None

    def _unpacked_elements(
        self,
        right: Node,
        caller: Node,
        bound: frozenset[str],
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> list[tuple[str, bool]]:
        """The positions of the tuple an unpacking's right-hand side carries:
        the defining call's return annotation, or -- when no call says
        anything -- the name's own stored `tuple[...]` type, a typed parameter
        or an annotated local (#1900). The stored text has no owner: `Self`
        inside it keeps its text rather than resolving the module qn as if it
        were a method's."""
        elements: list[tuple[str, bool]] = []
        if (call := self._defining_call(right, caller)) is not None:
            elements = self._tuple_return_elements(
                call, module_qn, local_var_types, bound
            )
        if elements or right.type != cs.TS_PY_IDENTIFIER:
            return elements
        name = safe_decode_text(right) or ""
        # The stored text describes the value the name was ANNOTATED with,
        # so a binding between that annotation and here supersedes it, the
        # same rule `_defining_call` applies to a call. Checked at the read
        # rather than at the write because a typed parameter is seeded into
        # the map before any assignment pass runs and so has no annotated
        # assignment node for the annotation pass to clear (greptile-local,
        # #1900): without this, `def use(p: tuple[int, Banner]): p =
        # opaque(); _n, b = p` unpacks a shape `p` no longer holds, while
        # the annotated-local twin is correctly left unbound.
        if _supersedes_annotation(name, right.start_byte, caller):
            return []
        stored = local_var_types.get(name)
        return self._tuple_elements_from_text(stored, "", module_qn) if stored else []

    def _defining_call(self, right: Node, caller: Node) -> Node | None:
        """The call an unpacking's right-hand side comes from, or None.

        Either the call itself, or -- for `parsed = f(); a, b = parsed` -- the
        call that the nearest earlier binding of the name IN THE SAME SCOPE
        gave it. A nearer binding to anything but a call clears it: after
        `p = fw(); p = supplied` (or `p += x`, `for p in xs`, `with cm as p`),
        `p` is not fw's result. Captures are not guaranteed to come back in
        document order, so the nearest binding is the max position, not the
        last seen.
        """
        if right.type == cs.TS_PY_CALL:
            return right
        if right.type != cs.TS_PY_IDENTIFIER or not (name := safe_decode_text(right)):
            return None
        events = _binding_events(name, right.start_byte, caller)
        if not events:
            return None
        return max(events, key=lambda event: event[0])[1]

    def _tuple_return_elements(
        self,
        call: Node,
        module_qn: str,
        local_var_types: dict[str, str],
        bound: frozenset[str],
    ) -> list[tuple[str, bool]]:
        """(element type, is `...`-homogeneous) per position of the callee's
        `tuple[...]` return annotation, Optional stripped; empty if the callee
        cannot be found or does not return a tuple."""
        callee = self._callee_definition(call, module_qn, local_var_types, bound)
        if callee is None:
            return []
        callee_node, callee_qn = callee
        type_node = callee_node.child_by_field_name(cs.FIELD_RETURN_TYPE)
        if type_node is None:
            return []
        return self._tuple_elements_from_text(
            annotation_text(type_node) or "", callee_qn, module_qn
        )

    def _tuple_elements_from_text(
        self, text: str, owner_qn: str, module_qn: str
    ) -> list[tuple[str, bool]]:
        """Split a `tuple[...]` annotation (Optional stripped) into positions;
        empty for anything else, including a union of two tuples."""
        text = text.strip().strip("\"'")
        members = [
            member
            for part in _split_top_level(text, cs.PY_UNION_SEPARATOR)
            if (member := part.strip()) and member != cs.PY_NONE
        ]
        if len(members) != 1:
            return []
        candidate = members[0]
        if optional := re.match(cs.PY_OPTIONAL_PATTERN, candidate):
            candidate = optional.group("inner").strip()
        container = re.match(cs.PY_GENERIC_CONTAINER_PATTERN, candidate)
        if container is None or container.group("name") not in cs.PY_TUPLE_CONTAINERS:
            return []
        parts = _split_top_level(container.group("inner"))
        if len(parts) == 2 and parts[1] == cs.PY_ELLIPSIS:
            return [(self._element_type(parts[0], owner_qn, module_qn), True)]
        return [
            (self._element_type(part, owner_qn, module_qn), False) for part in parts
        ]

    def _element_type(self, element: str, callee_qn: str, module_qn: str) -> str:
        # A name the scope resolves to a project class becomes that class;
        # anything else (`int`, `list[str]`) keeps its annotation text, which
        # is what a typed parameter stores too.
        element = element.strip().strip("\"'")
        return self._trusted_annotation_name(element, callee_qn, module_qn) or element

    def _callee_definition(
        self,
        call: Node,
        module_qn: str,
        local_var_types: dict[str, str],
        bound: frozenset[str],
    ) -> tuple[Node, str] | None:
        """(definition node, qualified name) of what a call invokes, or None.

        A name bound in the caller's own scope -- a parameter, an assignment,
        a loop or with target, typed or not -- is that local, never the
        imported module or function of the same name. An earlier guard asked
        the type map, which an untyped local never reaches (Greptile P1).
        """
        func = call.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if func is None:
            return None
        import_map = self.import_processor.import_mapping.get(module_qn, {})
        if func.type == cs.TS_PY_IDENTIFIER:
            return self._free_function_definition(func, module_qn, import_map, bound)
        if func.type == cs.TS_PY_ATTRIBUTE:
            return self._method_definition(
                func, module_qn, import_map, local_var_types, bound
            )
        return None

    def _free_function_definition(
        self,
        func: Node,
        module_qn: str,
        import_map: dict[str, str],
        bound: frozenset[str],
    ) -> tuple[Node, str] | None:
        name = safe_decode_text(func)
        if not name or name in bound:
            return None
        for qn in (import_map.get(name), f"{module_qn}{cs.SEPARATOR_DOT}{name}"):
            if qn and (node := self._find_function_ast_node(qn)) is not None:
                return node, qn
        return None

    def _method_definition(
        self,
        func: Node,
        module_qn: str,
        import_map: dict[str, str],
        local_var_types: dict[str, str],
        bound: frozenset[str],
    ) -> tuple[Node, str] | None:
        text = self._extract_full_method_call(func)
        if not text:
            return None
        # `helpers.make_pair()` / `pkg.make_pair()` / `pkg.child.make_pair()`:
        # resolve the head through the package root (for unaliased dotted
        # imports) and follow package re-exports (CodeRabbit, PR #4032).
        head, _, rest = text.partition(cs.SEPARATOR_DOT)
        if rest and head not in bound and (module := import_map.get(head)):
            qn = follow_reexports(
                f"{module}{cs.SEPARATOR_DOT}{rest}",
                self.import_processor.import_mapping,
                self.function_registry,
                self.import_processor.python_star_rules,
            )
            if (node := self._find_function_ast_node(qn)) is not None:
                return node, qn
        qn = self._resolve_method_qualified_name(text, module_qn, local_var_types)
        if qn and (node := self._find_method_ast_node(qn)) is not None:
            return node, qn
        return None

    def _extract_assignment_variable_name(self, node: Node) -> str | None:
        if node.type != cs.TS_PY_IDENTIFIER or node.text is None:
            return None
        return safe_decode_text(node) or None

    def _find_method_ast_node(self, method_qn: str) -> Node | None:
        qn_parts = method_qn.split(cs.SEPARATOR_DOT)
        if len(qn_parts) < 3:
            return None

        class_name = qn_parts[-2]
        method_name = qn_parts[-1]

        expected_module = cs.SEPARATOR_DOT.join(qn_parts[:-2])
        file_path = self.module_qn_to_file_path.get(expected_module)
        if not file_path or not (entry := self.ast_cache.load(file_path)):
            return None

        root_node, language = entry
        return self._find_method_in_ast(root_node, class_name, method_name, language)

    def _find_method_in_ast(
        self,
        root_node: Node,
        class_name: str,
        method_name: str,
        language: cs.SupportedLanguage,
    ) -> Node | None:
        match language:
            case cs.SupportedLanguage.PYTHON:
                return self._find_python_method_in_ast(
                    root_node, class_name, method_name
                )
            case (
                cs.SupportedLanguage.JS
                | cs.SupportedLanguage.TS
                | cs.SupportedLanguage.TSX
            ):
                return find_js_method_in_ast(root_node, class_name, method_name)
            case _:
                return None

    def _find_class_node(self, class_qn: str) -> Node | None:
        # Locate a class definition node from its qualified name (including
        # nested classes such as `module.Model.Status`) so cross-class
        # attribute/property/enum lookups resolve cleanly.
        module_qn, _, class_name = class_qn.rpartition(cs.SEPARATOR_DOT)
        if not module_qn:
            return None
        file_path = self.module_qn_to_file_path.get(module_qn)
        nested_parts: list[str] | None = None
        if not file_path:
            origin = module_qn_for_entity(class_qn, self.module_qn_to_file_path)
            if not origin:
                return None
            file_path = self.module_qn_to_file_path.get(origin)
            nested_parts = class_qn.removeprefix(f"{origin}{cs.SEPARATOR_DOT}").split(
                cs.SEPARATOR_DOT
            )
        if not file_path or not (entry := self.ast_cache.load(file_path)):
            return None
        root_node, language = entry
        if language != cs.SupportedLanguage.PYTHON:
            return None
        class_query = self.queries[cs.SupportedLanguage.PYTHON][cs.QUERY_KEY_CLASSES]
        if not class_query:
            return None
        index = self._definition_indexes(root_node)
        if nested_parts is not None:
            return index.qualified_class_node(nested_parts, class_query)
        return index.class_node(class_name, class_query)

    def _find_callable_ast_node(self, qn: str) -> Node | None:
        # Dispatch on the registry label: a FUNCTION qn is module.func (module is
        # everything before the LAST dot); anything else keeps the method-shaped
        # module.Class.method lookup.
        if self.function_registry.get(qn) == NodeType.FUNCTION:
            return self._find_function_ast_node(qn)
        return self._find_method_ast_node(qn)

    def _find_function_ast_node(self, fn_qn: str) -> Node | None:
        # Top-level function definition for `mod.func`.
        module_qn, _, fn_name = fn_qn.rpartition(cs.SEPARATOR_DOT)
        file_path = self.module_qn_to_file_path.get(module_qn)
        if not file_path or not (entry := self.ast_cache.load(file_path)):
            return None
        root_node, language = entry
        if language != cs.SupportedLanguage.PYTHON:
            return None
        fn_query = self.queries[cs.SupportedLanguage.PYTHON][cs.QUERY_KEY_FUNCTIONS]
        if not fn_query:
            return None
        return self._definition_indexes(root_node).top_level_function(fn_name, fn_query)

    def _find_python_method_in_ast(
        self, root_node: Node, class_name: str, method_name: str
    ) -> Node | None:
        lang_queries = self.queries[cs.SupportedLanguage.PYTHON]
        class_query = lang_queries[cs.QUERY_KEY_CLASSES]
        method_query = lang_queries[cs.QUERY_KEY_FUNCTIONS]
        if not class_query or not method_query:
            return None
        return self._definition_indexes(root_node).method(
            class_name, method_name, class_query, method_query
        )

    def _analyze_method_return_statements(
        self, method_node: Node, method_qn: str, module_qn: str | None = None
    ) -> str | None:
        # module_qn defaults to the method-shaped derivation (mod.Class.meth -> mod);
        # free-function callers pass their own (mod.func -> mod), which the [-2]
        # split cannot express.
        if module_qn is None:
            module_qn = cs.SEPARATOR_DOT.join(method_qn.split(cs.SEPARATOR_DOT)[:-2])
        if annotated := self._annotated_return_type(method_node, method_qn, module_qn):
            return annotated

        return_nodes: list[Node] = []
        self._find_return_statements(method_node, return_nodes)

        for return_node in return_nodes:
            # A nested helper's `return A()` comes first in document order
            # and would type the outer call as `A`.
            if not _returns_for(return_node, method_node):
                continue
            return_value = next(
                (
                    child
                    for child in return_node.children
                    if child.type not in ("return", "keyword")
                ),
                None,
            )
            if return_value and (
                inferred_type := self._analyze_return_expression(
                    return_value, method_qn, module_qn
                )
            ):
                return inferred_type

        return None

    def _returns_receiver(self, method: Node, name: str, factory: bool) -> bool:
        """Every return in the method itself is the receiver or, for a factory, cls()."""
        returns: list[Node] = []
        self._find_return_statements(method, returns)
        found = False
        for stmt in returns:
            if not _returns_for(stmt, method):
                continue
            if len(stmt.named_children) != 1:
                return False
            value = stmt.named_children[0]
            if factory and value.type == cs.TS_PY_CALL:
                if not (func := value.child_by_field_name(cs.FIELD_FUNCTION)):
                    return False
                value = func
            if value.type != cs.TS_PY_IDENTIFIER or safe_decode_text(value) != name:
                return False
            found = True
        return found

    def _annotated_return_type(
        self, method_node: Node, method_qn: str, module_qn: str
    ) -> str | None:
        # A declared `-> Widget` (or `-> Widget | None`, the quoted forward-ref
        # form, `-> Self`, or a homogeneous container like `-> list[Widget]`)
        # is the cheapest, most reliable return-type source; anything else
        # falls through to body inference. A container annotation produces the
        # canonical `list[<element>]` marker so loop-variable inference can
        # recover the element (issue #1304).
        type_node = method_node.child_by_field_name(cs.FIELD_RETURN_TYPE)
        if type_node is None or type_node.text is None:
            return None
        text = annotation_text(type_node) or ""
        if text.isidentifier() and method_node.type == cs.TS_PY_FUNCTION_DEFINITION:
            if bound := _typevar_bound(method_node, text):
                return f"{module_qn}{cs.SEPARATOR_DOT}{bound}"
        return self._annotation_type_from_text(text, method_qn, module_qn)

    def _annotation_type_from_text(
        self, text: str, owner_qn: str, module_qn: str
    ) -> str | None:
        """The type an annotation's text names, resolved in scope: a class,
        `Self` against `owner_qn` (a method's qn; none for a local), or the
        `list[<element>]` marker for a homogeneous container; ``None`` for
        anything the resolver could not read, including a heterogeneous
        tuple."""
        text = text.strip().strip("\"'")
        non_none = [
            member
            for part in text.split(cs.PY_UNION_SEPARATOR)
            if (member := part.strip()) and member != cs.PY_NONE
        ]
        if len(non_none) != 1:
            return None
        candidate = non_none[0]
        if optional := re.match(cs.PY_OPTIONAL_PATTERN, candidate):
            candidate = optional.group("inner").strip().strip("\"'")
        if container := re.match(cs.PY_GENERIC_CONTAINER_PATTERN, candidate):
            element_text = _homogeneous_element(
                container.group("name"), container.group("inner")
            )
            if element_text is None:
                return None
            element = self._trusted_annotation_name(
                element_text.strip("\"'"), owner_qn, module_qn
            )
            return cs.PY_LIST_TYPE_FORMAT.format(element=element) if element else None
        return self._trusted_annotation_name(candidate, owner_qn, module_qn)

    def _trusted_annotation_name(
        self, candidate: str, method_qn: str, module_qn: str
    ) -> str | None:
        """A simple or dotted annotation name resolved in scope, else ``None``."""
        if not all(part.isidentifier() for part in candidate.split(cs.SEPARATOR_DOT)):
            return None
        if candidate in cs.PY_RECEIVER_ANNOTATIONS:
            # `-> Self` names the enclosing class (the method qn minus its leaf,
            # kept fully qualified so cross-module receivers resolve); a free
            # function has none.
            qn_parts = method_qn.split(cs.SEPARATOR_DOT)
            if len(qn_parts) < 3:
                return None
            return cs.SEPARATOR_DOT.join(qn_parts[:-1])
        if cs.SEPARATOR_DOT in candidate:
            return candidate
        return self._find_class_in_scope(candidate, module_qn) or candidate

    def _find_return_statements(self, node: Node, return_nodes: list[Node]) -> None:
        py_lang_queries = self.queries.get(cs.SupportedLanguage.PYTHON)
        py_lang_obj = py_lang_queries["language"] if py_lang_queries else None
        if py_lang_obj is not None:
            try:
                q = get_cached_query(py_lang_obj, "(return_statement) @return_stmt")
                cursor = QueryCursor(q)
                captures = sorted_captures(cursor, node)
                return_nodes.extend(captures.get("return_stmt", []))
                return
            except Exception:  # noqa: S110 - a failed query falls back to the walk below
                pass
        stack: list[Node] = [node]
        while stack:
            current = stack.pop()
            if current.type == cs.TS_PY_RETURN_STATEMENT:
                return_nodes.append(current)
            stack.extend(reversed(current.children))

    def _analyze_return_expression(
        self, expr_node: Node, method_qn: str, module_qn: str
    ) -> str | None:
        match expr_node.type:
            case cs.TS_PY_CALL:
                return self._analyze_call_return(expr_node, method_qn, module_qn)
            case cs.TS_PY_IDENTIFIER:
                return self._analyze_identifier_return(expr_node, method_qn, module_qn)
            case cs.TS_PY_ATTRIBUTE:
                return self._analyze_attribute_return(expr_node, method_qn)
            case _:
                return None

    def _analyze_call_return(
        self, expr_node: Node, method_qn: str, module_qn: str
    ) -> str | None:
        func_node = expr_node.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if not func_node:
            return None

        if (
            func_node.type == cs.TS_PY_IDENTIFIER
            and func_node.text is not None
            and (class_name := safe_decode_text(func_node))
        ):
            if resolved := self._resolve_call_class_name(
                class_name, method_qn, module_qn
            ):
                return resolved
            # A lowercase callee is a factory-calls-factory hop (django's
            # get_resolver delegating to _get_cached_resolver): follow the
            # inner factory's own return type transitively.
            return self._infer_free_function_return_type(class_name, module_qn)

        if func_node.type == cs.TS_PY_ATTRIBUTE:
            if method_call_text := self._extract_method_call_from_attr(func_node):
                return self._infer_method_call_return_type(
                    method_call_text, module_qn, None, expr_node
                )

        return None

    def _resolve_call_class_name(
        self, class_name: str, method_qn: str, module_qn: str
    ) -> str | None:
        if class_name == cs.PY_KEYWORD_CLS:
            # `return cls(...)` names the enclosing class, fully qualified so
            # cross-module receivers resolve without a scope lookup.
            qn_parts = method_qn.split(cs.SEPARATOR_DOT)
            return cs.SEPARATOR_DOT.join(qn_parts[:-1]) if len(qn_parts) >= 3 else None

        if class_name[0].isupper():
            resolved_class = self._find_class_in_scope(class_name, module_qn)
            return resolved_class or class_name

        return None

    def _analyze_identifier_return(
        self, expr_node: Node, method_qn: str, module_qn: str
    ) -> str | None:
        if expr_node.text is None:
            return None

        identifier = safe_decode_text(expr_node)
        if not identifier:
            return None

        if identifier in (cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS):
            qn_parts = method_qn.split(cs.SEPARATOR_DOT)
            return qn_parts[-2] if len(qn_parts) >= 2 else None

        if method_node := self._find_callable_ast_node(method_qn):
            # The enclosing class, when there is one, so `w = self.parse();
            # return w` types the return the same way the call pass types
            # the body (issue #1901). The seed is inert for a free function.
            owner = method_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
            class_context = (
                owner if self.function_registry.get(owner) == NodeType.CLASS else None
            )
            local_vars = self.build_local_variable_type_map(
                method_node, module_qn, class_context
            )
            if identifier in local_vars:
                logger.debug(
                    "Found variable type from method context: {var} -> {type}",
                    var=identifier,
                    type=local_vars[identifier],
                )
                return local_vars[identifier]

        logger.debug("Cannot infer type for variable reference: {var}", var=identifier)
        return None

    def _analyze_attribute_return(self, expr_node: Node, method_qn: str) -> str | None:
        object_node = expr_node.child_by_field_name(cs.TS_FIELD_OBJECT)
        if (
            object_node
            and object_node.type == cs.TS_PY_IDENTIFIER
            and object_node.text is not None
            and (object_name := safe_decode_text(object_node))
            and object_name in (cs.PY_KEYWORD_CLS, cs.PY_KEYWORD_SELF)
        ):
            qn_parts = method_qn.split(cs.SEPARATOR_DOT)
            return qn_parts[-2] if len(qn_parts) >= 2 else None

        return None

    def _extract_method_call_from_attr(self, attr_node: Node) -> str | None:
        return safe_decode_text(attr_node) or None if attr_node.text else None
