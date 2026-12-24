"""What a Python `ast` node does to names, read in one walk per node.

Call resolution asks the same questions of the same scopes for every name it
resolves: does this statement bind it, does this function declare it `global`.
A walk per name made indexing a file cost its calls times its size, so each
walk here collects the answer for every name at once and keeps it on the node
it walked. The answer lives as long as its tree does, and nothing edits a tree
after `ast.parse`.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping

from ... import constants as cs

type PyFunction = ast.FunctionDef | ast.AsyncFunctionDef
type PyDef = PyFunction | ast.ClassDef
type PyHeaded = PyDef | ast.Lambda

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DEFS = (*_FUNCTIONS, ast.ClassDef)
_HEADED = (*_DEFS, ast.Lambda)

_TOUCHED = "_cgr_touched_names"
_HEADER = "_cgr_header_names"
_SCOPE_DEFS = "_cgr_scope_defs"
_OUTER = "_cgr_outer_names"


def _arg_header_exprs(args: ast.arguments) -> list[ast.AST]:
    exprs: list[ast.AST] = [*args.defaults]
    exprs.extend(default for default in args.kw_defaults if default is not None)
    all_args = [
        *args.posonlyargs,
        *args.args,
        *args.kwonlyargs,
        *(arg for arg in (args.vararg, args.kwarg) if arg is not None),
    ]
    exprs.extend(arg.annotation for arg in all_args if arg.annotation is not None)
    return exprs


def def_time_children(node: PyHeaded) -> list[ast.AST]:
    """Expressions evaluated in the enclosing scope when `node` is defined."""
    if isinstance(node, ast.Lambda):
        return _arg_header_exprs(node.args)
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *node.keywords]
    exprs: list[ast.AST] = [*node.decorator_list, *_arg_header_exprs(node.args)]
    if node.returns is not None:
        exprs.append(node.returns)
    return exprs


def ann_assign_exprs(node: ast.AnnAssign) -> list[ast.AST]:
    exprs: list[ast.AST] = [node.annotation]
    if not isinstance(node.target, ast.Name):
        exprs.extend(ast.iter_child_nodes(node.target))
    return exprs


def bound_name(node: ast.AST) -> str | None:
    """The name `node` itself binds or deletes, `*` for a star import."""
    if isinstance(node, ast.Name):
        return node.id if isinstance(node.ctx, ast.Store | ast.Del) else None
    if isinstance(node, ast.alias):
        if node.name == cs.GLOB_ALL:
            return cs.GLOB_ALL
        return node.asname or node.name.split(cs.SEPARATOR_DOT)[0]
    if isinstance(node, (*_DEFS, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        return node.name
    return node.rest if isinstance(node, ast.MatchMapping) else None


def _class_globals(node: ast.ClassDef) -> set[str]:
    """Names the class body, run at import time, declares `global`."""
    names: set[str] = set()
    stack: list[ast.AST] = list(node.body)
    while stack:
        current = stack.pop()
        if isinstance(current, ast.Global):
            names.update(current.names)
        if isinstance(current, (*_FUNCTIONS, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(current))
    return names


def _names_touched(nodes: Iterable[ast.AST]) -> set[str]:
    names: set[str] = set()
    stack: list[ast.AST] = list(nodes)
    while stack:
        node = stack.pop()
        if (name := bound_name(node)) is not None:
            names.add(name)
        if isinstance(node, _HEADED):
            if isinstance(node, ast.ClassDef):
                names |= _class_globals(node)
            stack.extend(def_time_children(node))
        elif isinstance(node, ast.AnnAssign) and node.value is None:
            stack.extend(ann_assign_exprs(node))
        else:
            stack.extend(ast.iter_child_nodes(node))
    return names


def touched_names(node: ast.AST) -> frozenset[str]:
    """Names that evaluating `node`, without entering a deferred function
    body, may bind, import or delete; `*` stands for a star import's."""
    names: frozenset[str] | None = getattr(node, _TOUCHED, None)
    if names is None:
        names = frozenset(_names_touched((node,)))
        setattr(node, _TOUCHED, names)
    return names


def header_names(node: PyHeaded) -> frozenset[str]:
    """`touched_names` of what defining `node` evaluates, its own name left
    out: decorators, defaults, annotations and bases, and the `global`
    declarations of a class body."""
    names: frozenset[str] | None = getattr(node, _HEADER, None)
    if names is None:
        found = _names_touched(def_time_children(node))
        if isinstance(node, ast.ClassDef):
            found |= _class_globals(node)
        names = frozenset(found)
        setattr(node, _HEADER, names)
    return names


def scope_defs(stmt: ast.stmt) -> Mapping[str, list[PyDef]]:
    """The defs and classes `stmt` declares in its own scope, in source
    order, by name."""
    defs: dict[str, list[PyDef]] | None = getattr(stmt, _SCOPE_DEFS, None)
    if defs is None:
        defs = {}
        stack: list[ast.AST] = [stmt]
        while stack:
            node = stack.pop()
            if isinstance(node, _DEFS):
                defs.setdefault(node.name, []).append(node)
            elif not isinstance(node, ast.Lambda):
                stack.extend(reversed(list(ast.iter_child_nodes(node))))
        setattr(stmt, _SCOPE_DEFS, defs)
    return defs


def outer_declarations(fn: PyFunction) -> Mapping[str, str]:
    """`global` or `nonlocal` for each name `fn`'s own body declares so."""
    outer: dict[str, str] | None = getattr(fn, _OUTER, None)
    if outer is None:
        outer = {}
        stack: list[ast.AST] = list(fn.body)
        while stack:
            node = stack.pop()
            if isinstance(node, ast.Global | ast.Nonlocal):
                kind = "global" if isinstance(node, ast.Global) else "nonlocal"
                for name in node.names:
                    outer.setdefault(name, kind)
            elif not isinstance(node, _HEADED):
                stack.extend(ast.iter_child_nodes(node))
        setattr(fn, _OUTER, outer)
    return outer
