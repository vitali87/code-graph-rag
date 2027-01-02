"""What `CallResolver` reads off a module's `ast` nodes, written down so that
the nodes of two readers can be compared."""

from __future__ import annotations

import ast
import codecs
from bisect import bisect_right
from collections.abc import Iterable, Iterator

from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.parsers import call_resolver
from codebase_rag.parsers.py import name_facts

type Outline = tuple[str | int | bool | None | Outline, ...]

_EXECUTES = "executes"
_ASYNC = "Async"
_NO_CODE = frozenset({cs.TS_COMMENT, ";", "line_continuation"})
# The resolver does not tell these from an expression's statement.
_PLAIN = ast.Assert | ast.Break | ast.Continue | ast.Expr | ast.Pass | ast.Return
_SCOPES = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda


def _leaves(root: Node) -> Iterator[Node]:
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in _NO_CODE:
            continue
        if node.children:
            stack.extend(node.children)
        elif node.end_byte > node.start_byte:
            yield node


def _kind(node: ast.AST) -> str:
    """What the resolver takes `node` for: async or not makes no difference."""
    kind = ast.Expr if isinstance(node, _PLAIN) else type(node)
    return kind.__name__.removeprefix(_ASYNC)


def _names(targets: Iterable[ast.expr]) -> Outline:
    """The names an assignment to `targets` surely binds."""
    found: list[str] = []
    stack = list(targets)
    while stack:
        match stack.pop():
            case ast.Name(id=name):
                found.append(name)
            case ast.Tuple(elts=parts) | ast.List(elts=parts):
                stack.extend(parts)
            case ast.Starred(value=value):
                stack.append(value)
    return tuple(sorted(found))


class Outliner:
    """Writes the modules read from one source down."""

    def __init__(self, source: bytes, root: Node) -> None:
        columns = len(codecs.BOM_UTF8) if source.startswith(codecs.BOM_UTF8) else 0
        # The grammar ends a block after the comments that follow its last
        # statement, `ast` at the statement.
        self.ends = sorted(
            (row + 1, column if row else column - columns)
            for row, column in (leaf.end_point for leaf in _leaves(root))
        )

    def module(self, module: ast.Module) -> Outline:
        return tuple(map(self._statement, module.body))

    def _at(self, node: ast.stmt | ast.expr | ast.excepthandler) -> Outline:
        end = (node.end_lineno or 0, node.end_col_offset or 0)
        last = bisect_right(self.ends, end)
        return (node.lineno, node.col_offset, *self.ends[last - 1]) if last else ()

    def _body(self, statements: Iterable[ast.stmt]) -> Outline:
        return tuple(map(self._statement, statements))

    def _held(self, nodes: Iterable[ast.AST | None]) -> Outline:
        """What the expressions `nodes` hold, in no order."""
        found: list[Outline] = []
        for node in nodes:
            match node:
                case None | ast.expr_context():
                    continue
                case ast.Name(id=name, ctx=ast.Load()):
                    if name == cs.PY_DUNDER_ALL:
                        found.append((name,))
                case ast.Name(id=name):
                    found.append((name, True))
                case ast.Constant(value=value):
                    if value == cs.PY_DUNDER_ALL:
                        found.append((cs.PY_DUNDER_ALL, False))
                case ast.Lambda():
                    found.append(self._scope(node, [node.body]))
                case ast.stmt():
                    found.append(self._statement(node))
                case _:
                    if isinstance(node, ast.Call | ast.Await):
                        found.append((_EXECUTES,))
                    found.extend(
                        part
                        for part in self._held(ast.iter_child_nodes(node))
                        if isinstance(part, tuple)
                    )
        return tuple(sorted(found, key=repr))

    def _scope(self, node: _SCOPES, body: list[ast.expr] | None = None) -> Outline:
        outline: Outline = (
            _kind(node),
            self._at(node),
            self._held(name_facts.def_time_children(node)),
        )
        if not isinstance(node, ast.ClassDef):
            outline += (tuple(sorted(call_resolver._py_arg_names(node.args))),)
        if isinstance(node, ast.Lambda):
            return (*outline, self._held(body or []))
        decorators = tuple(part.lineno for part in node.decorator_list)
        return (*outline, node.name, decorators, self._body(node.body))

    def _handler(self, handler: ast.ExceptHandler) -> Outline:
        return (
            self._at(handler),
            handler.name,
            handler.type is None,
            self._held([handler.type]),
            self._body(handler.body),
        )

    def _case(self, case: ast.match_case) -> Outline:
        bound = {name_facts.bound_name(node) for node in ast.walk(case.pattern)}
        names = sorted(name for name in bound if name is not None)
        return (
            tuple(names),
            tuple(
                call_resolver._py_pattern_is_total_capture(case.pattern, name)
                for name in names
            ),
            case.guard is None,
            self._held([case.guard]),
            self._body(case.body),
        )

    def _blocks(self, node: ast.stmt) -> Outline:
        """The blocks of a compound statement, and what its header holds."""
        header: Outline
        blocks: list[Outline] = []
        match node:
            case ast.If(test=test) | ast.While(test=test):
                header = self._held([test])
                blocks += map(self._body, (node.body, node.orelse))
            case ast.For() | ast.AsyncFor():
                header = self._held([node.target, node.iter])
                blocks += map(self._body, (node.body, node.orelse))
            case ast.Try() | ast.TryStar():
                header = tuple(map(self._handler, node.handlers))
                blocks += map(self._body, (node.body, node.orelse, node.finalbody))
            case ast.With() | ast.AsyncWith():
                header = tuple(
                    (
                        self._held([item.context_expr, item.optional_vars]),
                        _names([item.optional_vars] if item.optional_vars else []),
                    )
                    for item in node.items
                )
                blocks.append(self._body(node.body))
            case ast.Match():
                header = self._held([node.subject])
                blocks += map(self._case, node.cases)
            case _:
                header = self._held(ast.iter_child_nodes(node))
        return header, tuple(blocks)

    def _statement(self, node: ast.stmt) -> Outline:
        written: Outline
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                return self._scope(node)
            case ast.Import(names=parts):
                written = tuple((part.name, part.asname or None) for part in parts)
            case ast.ImportFrom(names=parts):
                names = ((part.name, part.asname or None) for part in parts)
                written = (node.module, node.level, *names)
            case ast.Global(names=names) | ast.Nonlocal(names=names):
                written = tuple(names)
            case ast.Assign(targets=targets) | ast.Delete(targets=targets):
                written = _names(targets)
            case ast.AugAssign(target=target):
                written = _names([target])
            case ast.AnnAssign(target=target, value=value):
                written = (value is None, _names([target]))
            case ast.TypeAlias(name=name):
                written = _names([name])
            case _:
                written = ()
        return _kind(node), self._at(node), written, self._blocks(node)
