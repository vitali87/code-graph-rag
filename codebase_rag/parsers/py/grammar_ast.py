"""`ast` nodes of a module, made from the tree cgr's own grammar reads.

Which import a name means where a call stands is read from `ast` nodes
(`parsers/call_resolver.py`), which `ast.parse` makes. It makes none for a file
the interpreter that runs cgr cannot read: Python 2, syntax newer than the
interpreter, a file somebody is in the middle of editing. The grammar reads
each of them, and takes the definitions and the calls out of it, so these nodes
are made from its tree where `ast.parse` gives up.

They are made for that one reader and hold what it asks: the statements and
what they bind, the functions, classes and lambdas, and where each stands. What
an expression holds of those is under a `Held`, which binds nothing itself. The
Rust engine lowers the same tree by the same rules
(`rust/cgr_graph_rs/src/engine/py/statements/lower.rs`).
"""

from __future__ import annotations

import ast
import codecs
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import decode_node_text

# How deep statements, lambdas and comprehensions may stand in one another:
# as deep as CPython's own parser lets blocks. What is deeper is left out.
MOST_NESTED = 100

# The form PEP 3131 brings every name to.
_NAMES_NORMAL_FORM = "NFKC"
# A run of ASCII's word characters and of anything beyond ASCII.
_WORD = re.compile(r"[^\x00-/:-@\[-^`{-\x7f]+")


# The one field of an expression that holds more of them.
_ONLY_WITHIN = {
    cs.TS_PY_NAMED_EXPRESSION: cs.FIELD_VALUE,
    cs.TS_PY_ATTRIBUTE: cs.FIELD_OBJECT,
    cs.TS_PY_KEYWORD_ARGUMENT: cs.FIELD_VALUE,
}


# The expressions whose last part takes an `as` that stands after them.
_TAKE_THE_AS = frozenset({cs.TS_PY_LAMBDA, cs.TS_PY_CONDITIONAL_EXPRESSION})


class Held(ast.expr):
    """An expression, as the nodes in it that the reader asks about. Code the
    grammar could not put together may hold statements too."""

    _fields = ("nodes",)

    def __init__(self, nodes: Sequence[ast.AST], **place: int) -> None:
        super().__init__(**place)
        self.nodes = [*nodes]


class _At(NamedTuple):
    """Where a node stands, as `ast` says it: lines from 1, columns in bytes."""

    lineno: int
    col_offset: int
    end_lineno: int
    end_col_offset: int


def _named(node: Node) -> list[Node]:
    return [child for child in node.named_children if child.type != cs.TS_COMMENT]


def _text(node: Node | None) -> str:
    return "" if node is None or node.text is None else decode_node_text(node.text)


def _dotted(node: Node | None) -> str:
    """`a . b` as `ast` has it, `a.b`."""
    if node is None:
        return ""
    if node.type != cs.TS_PY_DOTTED_NAME:
        return _text(node)
    return cs.SEPARATOR_DOT.join(map(_text, _named(node)))


def _as_pattern(value: Node | None) -> Node | None:
    """The `as` of an expression: the grammar puts that of `lambda: f() as x`
    and of `a if b else c as x` into the last part of the expression."""
    last = value
    while last is not None and last.type in _TAKE_THE_AS:
        last = next(reversed(_named(last)), None)
    return last if last is not None and last.type == cs.TS_PY_AS_PATTERN else None


def _held_as(value: Node | None) -> tuple[Node | None, Node | None]:
    """An expression and what its `as` binds."""
    if (pattern := _as_pattern(value)) is None:
        return value, None
    bound = pattern.child_by_field_name(cs.FIELD_ALIAS)
    return next(iter(_named(pattern)), None) if pattern is value else value, bound


def _holds_token(node: Node, token: str) -> bool:
    return any(child.type == token for child in node.children)


def _all_in(content: Node) -> str:
    """What a piece of a string holds, with the escapes that write a character
    of `__all__` read."""
    written = content.text or b""
    held, past = "", 0
    for escape in content.named_children:
        start = escape.start_byte - content.start_byte
        spelled = _text(escape)
        held += decode_node_text(written[past:start])
        held += cs.PY_DUNDER_ALL_ESCAPES.get(spelled.lower(), spelled)
        past = escape.end_byte - content.start_byte
    return held + decode_node_text(written[past:])


def spells_dunder_all(node: Node) -> bool:
    """Whether a string, or strings written side by side, hold just `__all__`,
    whole or between two of an f-string's expressions."""
    parts = _named(node) if node.type == cs.TS_PY_CONCATENATED_STRING else [node]
    held = ""
    for child in (child for part in parts for child in part.children):
        kind = child.type
        if kind == cs.TS_PY_STRING_START and "b" in _text(child).lower():
            return False
        if kind == cs.TS_PY_STRING_CONTENT:
            held += _all_in(child)
        elif kind == cs.TS_PY_INTERPOLATION:
            if held == cs.PY_DUNDER_ALL:
                # `{name=}` writes the name into the text before it.
                return not _holds_token(child, cs.CHAR_EQUALS)
            held = ""
    return held == cs.PY_DUNDER_ALL


class _Lowering:
    def __init__(self, bom_columns: int) -> None:
        self.bom_columns = bom_columns
        self.depth = 0
        self.statements: dict[str, Callable[[Node], ast.stmt]] = {
            cs.TS_PY_ASSIGNMENT: self._assignment,
            cs.TS_PY_AUGMENTED_ASSIGNMENT: self._augmented,
            cs.TS_PY_CLASS_DEFINITION: self._class,
            cs.TS_PY_DECORATED_DEFINITION: self._decorated,
            cs.TS_PY_DELETE_STATEMENT: self._delete,
            cs.TS_PY_EXPRESSION_STATEMENT: self._expression_statement,
            cs.TS_PY_FOR_STATEMENT: self._for,
            cs.TS_PY_FUNCTION_DEFINITION: self._function,
            cs.TS_PY_FUTURE_IMPORT_STATEMENT: self._import_from,
            cs.TS_PY_GLOBAL_STATEMENT: self._global,
            cs.TS_PY_IF_STATEMENT: self._if,
            cs.TS_PY_IMPORT_FROM_STATEMENT: self._import_from,
            cs.TS_PY_IMPORT_STATEMENT: self._import,
            cs.TS_PY_MATCH_STATEMENT: self._match,
            cs.TS_PY_NONLOCAL_STATEMENT: self._nonlocal,
            cs.TS_PY_RAISE_STATEMENT: self._raise,
            cs.TS_PY_TRY_STATEMENT: self._try,
            cs.TS_PY_TYPE_ALIAS_STATEMENT: self._type_alias,
            cs.TS_PY_WHILE_STATEMENT: self._while,
            cs.TS_PY_WITH_STATEMENT: self._with,
        }
        # What is one node of `ast` with all that is in it.
        self.whole: dict[str, Callable[[Node], ast.AST]] = {
            **self.statements,
            **dict.fromkeys(cs.PY_COMPREHENSION_TYPES, self._comprehension),
            cs.TS_PY_LAMBDA: self._lambda,
        }

    def at(self, node: Node, end: Node | None = None) -> _At:
        (row, column), (end_row, end_column) = (
            node.start_point,
            (end or node).end_point,
        )
        return _At(
            row + 1,
            column if row else max(column - self.bom_columns, 0),
            end_row + 1,
            end_column if end_row else max(end_column - self.bom_columns, 0),
        )

    # The expressions.

    def held(self, nodes: Iterable[Node | None]) -> Held:
        """What the expressions `nodes` hold, as one expression that stands
        where they do; one of nothing stands nowhere."""
        present = [node for node in nodes if node is not None]
        held = [found for node in present for found in self.found(node)]
        if not present:
            return Held(held)
        return Held(held, **self.at(present[0], present[-1])._asdict())

    def found(self, top: Node) -> list[ast.AST]:
        """The nodes under `top`, itself among them, the reader asks about."""
        found: list[ast.AST] = []
        pending = [top]
        while pending:
            node = pending.pop()
            if (made := self._made(node)) is not None:
                found.append(made)
            pending.extend(self._inside(node))
        return found

    def _made(self, node: Node) -> ast.AST | None:
        """What `found` has for `node` itself."""
        kind = node.type
        if (lower := self.whole.get(kind)) is not None:
            return self.nested(lower, node)
        if kind == cs.TS_PY_NAMED_EXPRESSION:
            name = node.child_by_field_name(cs.FIELD_NAME)
            return None if name is None else self.target(name)
        if kind in (cs.TS_PY_CALL, cs.TS_PY_AWAIT):
            # Only that there is one is asked: what it holds stands beside it,
            # so a long chain of calls is not a deep one.
            return ast.Call(Held([]), [], [])
        if kind == cs.TS_PY_IDENTIFIER and _text(node) == cs.PY_DUNDER_ALL:
            return ast.Name(cs.PY_DUNDER_ALL, ast.Load())
        if kind in cs.PY_STRING_LITERAL_TYPES and spells_dunder_all(node):
            return ast.Constant(cs.PY_DUNDER_ALL)
        return None

    def _inside(self, node: Node) -> list[Node]:
        """What of `node` stands beside it in `found`."""
        if node.type in self.whole:
            return []
        if (field := _ONLY_WITHIN.get(node.type)) is None:
            return _named(node)
        within = node.child_by_field_name(field)
        return [] if within is None else [within]

    def nested[T: ast.AST](self, lower: Callable[[Node], T], node: Node) -> T | None:
        if self.depth >= MOST_NESTED:
            return None
        self.depth += 1
        try:
            return lower(node)
        finally:
            self.depth -= 1

    def target(self, node: Node | None) -> ast.expr:
        """What an assignment, a loop, a `with` or a `del` binds or deletes."""
        if node is None:
            return Held([])
        kind = node.type
        if kind == cs.TS_PY_IDENTIFIER:
            return ast.Name(_text(node), ast.Store(), **self.at(node)._asdict())
        if kind in cs.PY_TARGET_LIST_TYPES:
            elts = [
                made
                for child in _named(node)
                if (made := self.nested(self.target, child)) is not None
            ]
            return ast.Tuple(elts, ast.Store(), **self.at(node)._asdict())
        if kind in cs.PY_TARGET_WRAPPER_TYPES:
            inner = next(iter(_named(node)), None)
            made = None if inner is None else self.nested(self.target, inner)
            return made or Held([])
        return self.held([node])

    def sole_target(self, node: Node | None) -> ast.Name | ast.Subscript:
        """What an annotated or an augmented assignment writes: a name, or
        something that binds none."""
        made = self.target(node)
        # The grammar takes a name in parentheses for a tuple of one.
        while isinstance(made, ast.Tuple) and len(made.elts) == 1:
            made = made.elts[0]
        if isinstance(made, ast.Name):
            return made
        place = {} if node is None else self.at(node)._asdict()
        return ast.Subscript(made, Held([]), ast.Store(), **place)

    def _lambda(self, node: Node) -> ast.Lambda:
        body = node.child_by_field_name(cs.FIELD_BODY)
        arguments = self.arguments(node.child_by_field_name(cs.FIELD_PARAMETERS))
        # An `as` after it is not its own.
        pattern = _as_pattern(node)
        end = None if pattern is None else next(iter(_named(pattern)), None)
        return ast.Lambda(arguments, self.held([body]), **self.at(node, end)._asdict())

    def _comprehension(self, node: Node) -> ast.SetComp:
        body: list[Node] = []
        clauses: list[ast.comprehension] = []
        for child in _named(node):
            if child.type == cs.TS_PY_FOR_IN_CLAUSE:
                target = self.target(child.child_by_field_name(cs.FIELD_LEFT))
                iterated = self.held(child.children_by_field_name(cs.FIELD_RIGHT))
                clauses.append(ast.comprehension(target, iterated, [], 0))
            elif child.type == cs.TS_PY_IF_CLAUSE and clauses:
                clauses[-1].ifs.append(self.held([child]))
            else:
                body.append(child)
        return ast.SetComp(self.held(body), clauses, **self.at(node)._asdict())

    def arguments(self, node: Node | None) -> ast.arguments:
        """The names a function or a lambda takes, and what defining it reads
        for them: the annotations and the defaults."""
        names: list[str] = []
        read: list[ast.expr] = []
        for child in _named(node) if node is not None else []:
            name: Node | None = child
            if child.type in cs.PY_PARAMETER_TYPES:
                name = child.child_by_field_name(cs.FIELD_NAME)
                if name is None:
                    name = next(iter(_named(child)), None)
                typed = child.child_by_field_name(cs.FIELD_TYPE)
                default = child.child_by_field_name(cs.FIELD_VALUE)
                read.extend(self.held([part]) for part in (typed, default) if part)
            elif child.type not in cs.PY_PARAMETER_NAME_TYPES:
                read.append(self.held([child]))
                continue
            names.extend(self._parameter_names(name))
        return ast.arguments(
            [], [ast.arg(name) for name in names], None, [], [], None, read
        )

    def _parameter_names(self, node: Node | None) -> list[str]:
        """The name of a parameter, or those of a Python 2 one in parentheses."""
        names: list[str] = []
        pending = [] if node is None else [node]
        while pending:
            inner = pending.pop()
            if inner.type == cs.TS_PY_IDENTIFIER:
                names.append(_text(inner))
            elif inner.type in cs.PY_PARAMETER_NAME_TYPES:
                pending.extend(reversed(_named(inner)))
        return names

    # The statements.

    def block(self, node: Node | None) -> list[ast.stmt]:
        return [] if node is None else [*map(self.statement, _named(node))]

    def statement(self, node: Node) -> ast.stmt:
        lower = self.statements.get(node.type)
        made = None if lower is None else self.nested(lower, node)
        if made is not None:
            return made
        value = self.held([node] if lower is None else [])
        return ast.Expr(value, **self.at(node)._asdict())

    def _expression_statement(self, node: Node) -> ast.stmt:
        children = _named(node)
        if len(children) == 1 and children[0].type in cs.PY_ASSIGNMENT_TYPES:
            return self.statements[children[0].type](children[0])
        return ast.Expr(self.held(children), **self.at(node)._asdict())

    def _assignment(self, node: Node) -> ast.stmt:
        targets = [node.child_by_field_name(cs.FIELD_LEFT)]
        value = node.child_by_field_name(cs.FIELD_RIGHT)
        if (annotation := node.child_by_field_name(cs.FIELD_TYPE)) is not None:
            return ast.AnnAssign(
                self.sole_target(targets[0]),
                self.held([annotation]),
                None if value is None else self.held([value]),
                1,
                **self.at(node)._asdict(),
            )
        while value is not None and value.type == cs.TS_PY_ASSIGNMENT:
            targets.append(value.child_by_field_name(cs.FIELD_LEFT))
            value = value.child_by_field_name(cs.FIELD_RIGHT)
        return ast.Assign(
            [*map(self.target, targets)], self.held([value]), **self.at(node)._asdict()
        )

    def _augmented(self, node: Node) -> ast.stmt:
        return ast.AugAssign(
            self.sole_target(node.child_by_field_name(cs.FIELD_LEFT)),
            ast.Add(),
            self.held([node.child_by_field_name(cs.FIELD_RIGHT)]),
            **self.at(node)._asdict(),
        )

    def _delete(self, node: Node) -> ast.stmt:
        targets = _named(node)
        if len(targets) == 1 and targets[0].type == cs.TS_PY_EXPRESSION_LIST:
            targets = _named(targets[0])
        return ast.Delete([*map(self.target, targets)], **self.at(node)._asdict())

    def _declared(self, node: Node) -> list[str]:
        names = (child for child in _named(node) if child.type == cs.TS_PY_IDENTIFIER)
        return [*map(_text, names)]

    def _global(self, node: Node) -> ast.stmt:
        return ast.Global(self._declared(node), **self.at(node)._asdict())

    def _nonlocal(self, node: Node) -> ast.stmt:
        return ast.Nonlocal(self._declared(node), **self.at(node)._asdict())

    def _raise(self, node: Node) -> ast.stmt:
        return ast.Raise(self.held(_named(node)), None, **self.at(node)._asdict())

    def _type_alias(self, node: Node) -> ast.stmt:
        left = node.child_by_field_name(cs.FIELD_LEFT)
        value = self.held([node.child_by_field_name(cs.FIELD_RIGHT)])
        name = None if left is None else next(iter(_named(left)), None)
        if name is not None and name.type == cs.TS_PY_GENERIC_TYPE:
            name = next(iter(_named(name)), None)
        if name is not None and name.type == cs.TS_PY_IDENTIFIER:
            stored = ast.Name(_text(name), ast.Store(), **self.at(name)._asdict())
            return ast.TypeAlias(stored, [], value, **self.at(node)._asdict())
        # `type(mock).spec = checked` is a call's member set, which the grammar
        # takes for an alias of that odd name.
        target = self.held([left])
        target.nodes.append(ast.Call(Held([]), [], []))
        return ast.Assign([target], value, **self.at(node)._asdict())

    def _aliases(self, node: Node) -> list[ast.alias]:
        return [
            ast.alias(
                _dotted(child.child_by_field_name(cs.FIELD_NAME)),
                _text(child.child_by_field_name(cs.FIELD_ALIAS)),
            )
            if child.type == cs.TS_PY_ALIASED_IMPORT
            else ast.alias(_dotted(child), None)
            for child in node.children_by_field_name(cs.FIELD_NAME)
        ]

    def _import(self, node: Node) -> ast.stmt:
        return ast.Import(self._aliases(node), **self.at(node)._asdict())

    def _import_from(self, node: Node) -> ast.stmt:
        module = node.child_by_field_name(cs.FIELD_MODULE_NAME)
        name: str | None
        level = 0
        if node.type == cs.TS_PY_FUTURE_IMPORT_STATEMENT:
            name = cs.PY_FUTURE_MODULE
        elif module is not None and module.type == cs.TS_RELATIVE_IMPORT:
            parts = _named(module)
            dots = [part for part in parts if part.type == cs.TS_PY_IMPORT_PREFIX]
            level = sum(_text(part).count(cs.SEPARATOR_DOT) for part in dots)
            named = [part for part in parts if part.type == cs.TS_PY_DOTTED_NAME]
            name = _dotted(named[0]) if named else None
        else:
            name = _dotted(module) or None
        names = self._aliases(node)
        if any(child.type == cs.TS_WILDCARD_IMPORT for child in node.named_children):
            names.append(ast.alias(cs.GLOB_ALL, None))
        return ast.ImportFrom(name, names, level, **self.at(node)._asdict())

    def _decorated(self, node: Node) -> ast.stmt:
        decorators = [
            self.held(_named(child))
            for child in _named(node)
            if child.type == cs.TS_PY_DECORATOR
        ]
        definition = node.child_by_field_name(cs.FIELD_DEFINITION)
        if definition is not None:
            if definition.type == cs.TS_PY_FUNCTION_DEFINITION:
                return self._function(definition, decorators)
            if definition.type == cs.TS_PY_CLASS_DEFINITION:
                return self._class(definition, decorators)
        return ast.Expr(Held([*decorators]), **self.at(node)._asdict())

    def _function(
        self, node: Node, decorators: Sequence[ast.expr] = ()
    ) -> ast.FunctionDef:
        returns = node.child_by_field_name(cs.FIELD_RETURN_TYPE)
        return ast.FunctionDef(
            _text(node.child_by_field_name(cs.FIELD_NAME)),
            self.arguments(node.child_by_field_name(cs.FIELD_PARAMETERS)),
            self.block(node.child_by_field_name(cs.FIELD_BODY)),
            list(decorators),
            None if returns is None else self.held([returns]),
            **self.at(node)._asdict(),
        )

    def _class(self, node: Node, decorators: Sequence[ast.expr] = ()) -> ast.ClassDef:
        bases = node.child_by_field_name(cs.FIELD_SUPERCLASSES)
        return ast.ClassDef(
            _text(node.child_by_field_name(cs.FIELD_NAME)),
            [self.held([base]) for base in _named(bases)] if bases is not None else [],
            [],
            self.block(node.child_by_field_name(cs.FIELD_BODY)),
            list(decorators),
            **self.at(node)._asdict(),
        )

    def _else(self, node: Node) -> list[ast.stmt]:
        """The body of the first `else` of `node`."""
        for child in _named(node):
            if child.type == cs.TS_PY_ELSE_CLAUSE:
                return self.block(child.child_by_field_name(cs.FIELD_BODY))
        return []

    def _if(self, node: Node) -> ast.stmt:
        orelse: list[ast.stmt] = []
        branches = node.children_by_field_name(cs.FIELD_ALTERNATIVE)
        for branch in reversed(branches):
            if branch.type == cs.TS_PY_ELSE_CLAUSE:
                orelse = self.block(branch.child_by_field_name(cs.FIELD_BODY))
            else:
                orelse = [self._branch(branch, node, orelse)]
        return self._branch(node, node, orelse)

    def _branch(self, node: Node, end: Node, orelse: list[ast.stmt]) -> ast.If:
        return ast.If(
            self.held([node.child_by_field_name(cs.TS_FIELD_CONDITION)]),
            self.block(node.child_by_field_name(cs.FIELD_CONSEQUENCE)),
            orelse,
            **self.at(node, end)._asdict(),
        )

    def _for(self, node: Node) -> ast.stmt:
        return ast.For(
            self.target(node.child_by_field_name(cs.FIELD_LEFT)),
            self.held([node.child_by_field_name(cs.FIELD_RIGHT)]),
            self.block(node.child_by_field_name(cs.FIELD_BODY)),
            self._else(node),
            **self.at(node)._asdict(),
        )

    def _while(self, node: Node) -> ast.stmt:
        return ast.While(
            self.held([node.child_by_field_name(cs.TS_FIELD_CONDITION)]),
            self.block(node.child_by_field_name(cs.FIELD_BODY)),
            self._else(node),
            **self.at(node)._asdict(),
        )

    def _with(self, node: Node) -> ast.stmt:
        clauses = [
            child for child in _named(node) if child.type == cs.TS_PY_WITH_CLAUSE
        ]
        items = [
            self._with_item(item.child_by_field_name(cs.FIELD_VALUE))
            for clause in clauses
            for item in _named(clause)
            if item.type == cs.TS_PY_WITH_ITEM
        ]
        body = self.block(node.child_by_field_name(cs.FIELD_BODY))
        return ast.With(items, body, **self.at(node)._asdict())

    def _with_item(self, value: Node | None) -> ast.withitem:
        item = value
        if item is not None and item.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
            # `with (f() as x):`
            item = next(iter(_named(item)), None)
        manager, bound = _held_as(item)
        if bound is None:
            return ast.withitem(self.held([value]), None)
        return ast.withitem(self.held([manager]), self.target(bound))

    def _try(self, node: Node) -> ast.stmt:
        body: list[ast.stmt] = []
        final: list[ast.stmt] = []
        handlers: list[ast.ExceptHandler] = []
        is_star = False
        for child in _named(node):
            if child.type == cs.TS_PY_EXCEPT_CLAUSE:
                handlers.append(self._handler(child))
                is_star = is_star or _holds_token(child, cs.GLOB_ALL)
            elif child.type == cs.TS_PY_FINALLY_CLAUSE:
                final = self.block(_block_of(child))
            elif child.type == cs.TS_PY_BLOCK:
                body = self.block(child)
        made = ast.TryStar if is_star else ast.Try
        return made(body, handlers, self._else(node), final, **self.at(node)._asdict())

    def _handler(self, node: Node) -> ast.ExceptHandler:
        caught = node.children_by_field_name(cs.FIELD_VALUE)
        name: str | None = None
        if len(caught) == 1:
            held, bound = _held_as(caught[0])
            names = _named(bound) if bound is not None else []
            if names and names[0].type == cs.TS_PY_IDENTIFIER:
                name = _text(names[0])
            caught = [] if held is None else [held]
        return ast.ExceptHandler(
            self.held(caught) if caught else None,
            name,
            self.block(_block_of(node)),
            **self.at(node)._asdict(),
        )

    # `match` and its patterns.

    def _match(self, node: Node) -> ast.stmt:
        subject = self.held(node.children_by_field_name(cs.FIELD_SUBJECT))
        body = node.child_by_field_name(cs.FIELD_BODY)
        clauses = _named(body) if body is not None else []
        cases = [
            self._case(clause)
            for clause in clauses
            if clause.type == cs.TS_PY_CASE_CLAUSE
        ]
        return ast.Match(subject, cases, **self.at(node)._asdict())

    def _case(self, node: Node) -> ast.match_case:
        patterns = [
            self.pattern(child)
            for child in _named(node)
            if child.type == cs.TS_PY_CASE_PATTERN
        ]
        guard = node.child_by_field_name(cs.TS_PY_FIELD_GUARD)
        whole = (
            patterns[0]
            if len(patterns) == 1 and not _holds_token(node, cs.CHAR_COMMA)
            else ast.MatchSequence(patterns)
        )
        return ast.match_case(
            whole,
            None if guard is None else self.held([guard]),
            self.block(node.child_by_field_name(cs.FIELD_CONSEQUENCE)),
        )

    def pattern(self, node: Node) -> ast.pattern:
        # Parentheses and `case_pattern` nodes around one pattern are that
        # pattern, however many there are.
        while True:
            parts = _named(node)
            is_group = node.type == cs.TS_PY_CASE_PATTERN or (
                node.type == cs.TS_PY_TUPLE_PATTERN
                and not _holds_token(node, cs.CHAR_COMMA)
            )
            if not is_group or len(parts) != 1:
                break
            node = parts[0]
        return self.nested(self._pattern, node) or ast.MatchAs()

    def _pattern(self, node: Node) -> ast.pattern:
        parts = _named(node)
        match node.type:
            case cs.TS_PY_CASE_PATTERN if not parts:
                return ast.MatchAs()
            case cs.TS_PY_DOTTED_NAME if len(parts) == 1:
                return ast.MatchAs(None, _text(parts[0]))
            case cs.TS_PY_AS_PATTERN if len(parts) > 1:
                return ast.MatchAs(self.pattern(parts[0]), _text(parts[-1]))
            case cs.TS_PY_SPLAT_PATTERN:
                return ast.MatchStar(_text(parts[0]) if parts else None)
            case cs.TS_PY_DICT_PATTERN:
                return self._mapping(node, parts)
            case cs.TS_PY_KEYWORD_PATTERN:
                return ast.MatchSequence([*map(self.pattern, parts[1:])])
            case cs.TS_PY_CLASS_PATTERN:
                named = self.held(parts[:1])
                return ast.MatchClass(named, [*map(self.pattern, parts[1:])], [], [])
            case kind if kind in cs.PY_PATTERN_LIST_TYPES:
                return ast.MatchSequence([*map(self.pattern, parts)])
            case _:
                return ast.MatchValue(self.held([node]))

    def _mapping(self, node: Node, parts: list[Node]) -> ast.pattern:
        rest = [part for part in parts if part.type == cs.TS_PY_SPLAT_PATTERN]
        rested = _named(rest[0]) if rest else []
        return ast.MatchMapping(
            [self.held([key]) for key in node.children_by_field_name(cs.FIELD_KEY)],
            [*map(self.pattern, node.children_by_field_name(cs.FIELD_VALUE))],
            _text(rested[0]) if rested else None,
        )


def _block_of(clause: Node) -> Node | None:
    return next((part for part in _named(clause) if part.type == cs.TS_PY_BLOCK), None)


def module_of(root: Node, has_bom: bool) -> ast.Module:
    """The module `root` is the tree of; `has_bom` says its source begins with
    a byte order mark, which `ast` counts no columns for."""
    lowering = _Lowering(len(codecs.BOM_UTF8) if has_bom else 0)
    return ast.Module(lowering.block(root), [])


def _as_written(view: bytes) -> str | None:
    """The text of `view` where `ast` names and places what is in it as the
    grammar does. It writes some names anew (PEP 3131 has it read `ﬁle` as
    `file`), and ends a line at a carriage return alone."""
    if view.count(b"\r") != view.count(b"\r\n"):
        return None
    text = view.decode(cs.ENCODING_UTF8)
    if text.isascii() or unicodedata.is_normalized(_NAMES_NORMAL_FORM, text):
        return text
    renamed = any(
        not word.isascii()
        and word.isidentifier()
        and not unicodedata.is_normalized(_NAMES_NORMAL_FORM, word)
        for word in _WORD.findall(text)
    )
    return None if renamed else text


def parsed_module(view: bytes, root: Callable[[], Node | None]) -> ast.Module | None:
    """The `ast` nodes of the module the grammar reads as `view`: those
    `ast.parse` makes, or those of `root`'s tree where the interpreter cannot
    read it. `ast.parse` is the faster of the two by far."""
    has_bom = view.startswith(codecs.BOM_UTF8)
    try:
        text = _as_written(view.removeprefix(codecs.BOM_UTF8))
        if text is not None:
            return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        pass
    tree = root()
    return None if tree is None else module_of(tree, has_bom)
