"""The per-name questions call resolution asks of a Python scope are answered
from facts read in one walk per statement, not by a walk per name.

`_Walked` holds the walk-per-name definitions the facts replaced, as the
reference every answer is compared with.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from codebase_rag.parsers import call_resolver as cr
from codebase_rag.parsers.py import name_facts

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DEFS = (*_FUNCTIONS, ast.ClassDef)
_HEADED = (*_DEFS, ast.Lambda)


class _Walked:
    """One walk per name, as the resolver asked before."""

    @staticmethod
    def binds(node: ast.AST, name: str) -> bool:
        if isinstance(node, ast.Name):
            return node.id == name and isinstance(node.ctx, ast.Store | ast.Del)
        if isinstance(node, ast.alias):
            return node.name == "*" or (node.asname or node.name.split(".")[0]) == name
        if isinstance(node, (*_DEFS, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            return node.name == name
        return isinstance(node, ast.MatchMapping) and node.rest == name

    @staticmethod
    def class_declares_global(node: ast.ClassDef, name: str) -> bool:
        stack: list[ast.AST] = list(node.body)
        while stack:
            current = stack.pop()
            if isinstance(current, ast.Global) and name in current.names:
                return True
            if isinstance(current, (*_FUNCTIONS, ast.Lambda)):
                continue
            stack.extend(ast.iter_child_nodes(current))
        return False

    @classmethod
    def touches(cls, nodes: Iterable[ast.AST], name: str) -> bool:
        stack: list[ast.AST] = list(nodes)
        while stack:
            node = stack.pop()
            if cls.binds(node, name):
                return True
            if isinstance(node, _HEADED):
                if isinstance(node, ast.ClassDef) and cls.class_declares_global(
                    node, name
                ):
                    return True
                stack.extend(name_facts.def_time_children(node))
                continue
            if isinstance(node, ast.AnnAssign) and node.value is None:
                stack.extend(name_facts.ann_assign_exprs(node))
                continue
            stack.extend(ast.iter_child_nodes(node))
        return False

    @classmethod
    def header_touches(cls, stmt: ast.AST, name: str) -> bool:
        if isinstance(stmt, ast.ClassDef) and cls.class_declares_global(stmt, name):
            return True
        assert isinstance(stmt, _HEADED)
        return cls.touches(name_facts.def_time_children(stmt), name)

    @staticmethod
    def scope_defs(body: Iterable[ast.stmt], name: str) -> list[ast.AST]:
        defs: list[ast.AST] = []
        stack: list[ast.AST] = list(reversed(list(body)))
        while stack:
            node = stack.pop()
            if isinstance(node, _DEFS):
                if node.name == name:
                    defs.append(node)
                continue
            if isinstance(node, ast.Lambda):
                continue
            stack.extend(reversed(list(ast.iter_child_nodes(node))))
        return defs

    @staticmethod
    def declares_outer(fn: ast.AST, name: str) -> str | None:
        assert isinstance(fn, _FUNCTIONS)
        stack: list[ast.AST] = list(fn.body)
        while stack:
            node = stack.pop()
            if isinstance(node, ast.Global) and name in node.names:
                return "global"
            if isinstance(node, ast.Nonlocal) and name in node.names:
                return "nonlocal"
            if isinstance(node, _HEADED):
                continue
            stack.extend(ast.iter_child_nodes(node))
        return None


# Every shape that binds, declares or only looks as if it does.
_SHAPES = """
import os.path, sys as system
from pkg import a as b, c
from other import *
x: int = 1
y: (w := int)
obj.attr: (z := int)
(t1, [t2, *t3]) = values
del gone
lam = lambda p=(lam_default := 1): (lam_body := 2)
print([(leak := i) for i in range(3)])
with open(f) as handle, ctx() as (h1, h2): in_with = 1
for i, j in pairs:
    def in_loop(): pass
else:
    after = 1
try:
    risky = 1
except* ValueError as err:
    def handler_def(): pass
match subject:
    case {"k": v, **rest}: pass
    case [first, *others] as whole: pass
    case Point(px=0) if (guard := 1): pass
if flag:
    def twice(a=(dflt := 1), *args: (ann := int), k=(kw := 2), **kws) -> (ret := int):
        inner = 1
        import buried
        def nested(): pass
    class Late(Base, metaclass=(meta := M)):
        global from_class
        body_name = 1
        def method(self):
            global from_method
        class Inner:
            global from_inner
else:
    @(deco := d)
    async def twice(): pass
def outer():
    global g1, both
    if cond:
        nonlocal_free = 1
        global g2
    def child():
        nonlocal n_child
        global g_child
    lambda: None
    class K:
        global g_class
def enclosing():
    n1 = both = 0
    def writer():
        nonlocal n1
        for _ in ():
            nonlocal both
        n1 = 2
"""

_REPO_SOURCES = (
    "parsers/call_resolver.py",
    "structural_delta.py",
    "embedded_graph/executor.py",
    "cli.py",
)


def _names(tree: ast.AST) -> set[str]:
    names = {"never_mentioned"}
    for node in ast.walk(tree):
        for value in (
            getattr(node, "id", None),
            getattr(node, "name", None),
            getattr(node, "asname", None),
            getattr(node, "arg", None),
            getattr(node, "rest", None),
            getattr(node, "attr", None),
        ):
            if isinstance(value, str):
                names.update((value, value.split(".")[0]))
        if isinstance(node, ast.Global | ast.Nonlocal):
            names.update(node.names)
    return names


def _assert_same_answers(source: str, names: set[str] | None = None) -> None:
    tree = ast.parse(source)
    asked = sorted(_names(tree) if names is None else names)
    nodes = list(ast.walk(tree))
    bodies = [node.body for node in nodes if isinstance(node, (ast.Module, *_DEFS))]
    for name in asked:
        for node in nodes:
            assert cr._py_node_binds_module_name(node, name) == _Walked.binds(
                node, name
            ), (name, ast.dump(node))
            if isinstance(node, ast.stmt):
                assert cr._py_nodes_touch_module_name((node,), name) == _Walked.touches(
                    (node,), name
                ), (name, ast.dump(node))
            if isinstance(node, _HEADED):
                assert cr._py_def_header_touches_module_name(
                    node, name
                ) == _Walked.header_touches(node, name), (name, ast.dump(node))
            if isinstance(node, _FUNCTIONS):
                assert cr._py_func_declares_outer(node, name) == _Walked.declares_outer(
                    node, name
                ), (name, ast.dump(node))
        for body in bodies:
            assert cr._py_scope_defs(body, name) == _Walked.scope_defs(body, name), name


def test_every_binding_shape_answers_as_a_walk_per_name_did() -> None:
    _assert_same_answers(_SHAPES)


@pytest.mark.parametrize("relative", _REPO_SOURCES)
def test_real_modules_answer_as_a_walk_per_name_did(relative: str) -> None:
    source = (Path(cr.__file__).parents[1] / relative).read_text(encoding="utf-8")
    names = sorted(_names(ast.parse(source)))
    # A spread of names: all of them against every node is minutes of the
    # reference's walks.
    _assert_same_answers(source, set(names[:: max(len(names) // 12, 1)]))


@pytest.mark.parametrize(
    "source",
    [
        "def f():\n    hidden = 1",
        "class C:\n    hidden = 1",
        "class C:\n    def m(self):\n        global hidden",
        "f = lambda: (hidden := 1)",
        "hidden: int",
        "obj.hidden = 1",
        "print(hidden)",
        "import pkg.hidden",
        "from hidden import other",
        "call(hidden=1)",
    ],
)
def test_a_name_the_module_does_not_bind_is_not_touched(source: str) -> None:
    # The control: the same statement does bind or read some name, so a
    # collector that found nothing at all would pass the assertion below.
    tree = ast.parse(source + "\nhidden = 1")
    assert cr._py_nodes_touch_module_name(tree.body, "hidden")
    assert not cr._py_nodes_touch_module_name(tree.body[:-1], "hidden")


def test_a_star_import_touches_every_name() -> None:
    (star,) = ast.parse("from pkg import *").body
    assert cr._py_nodes_touch_module_name((star,), "anything")
    # And only at the statement holding it.
    (plain,) = ast.parse("from pkg import one").body
    assert not cr._py_nodes_touch_module_name((plain,), "anything")


def test_facts_belong_to_one_tree() -> None:
    before = ast.parse("def f():\n    global g\n    g = 1")
    after = ast.parse("def f():\n    g = 1")
    assert isinstance(before.body[0], ast.FunctionDef)
    assert isinstance(after.body[0], ast.FunctionDef)
    assert cr._py_func_declares_outer(before.body[0], "g") == "global"
    assert cr._py_func_declares_outer(after.body[0], "g") is None


def _touch(tree: ast.Module, name: str) -> None:
    cr._py_nodes_touch_module_name(tree.body, name)


def _header(tree: ast.Module, name: str) -> None:
    for stmt in tree.body:
        if isinstance(stmt, _DEFS):
            cr._py_def_header_touches_module_name(stmt, name)


def _defs(tree: ast.Module, name: str) -> None:
    cr._py_scope_defs(tree.body, name)


def _outer(tree: ast.Module, name: str) -> None:
    for stmt in tree.body:
        if isinstance(stmt, _FUNCTIONS):
            cr._py_func_declares_outer(stmt, name)


@pytest.mark.parametrize("ask", [_touch, _header, _defs, _outer])
def test_asking_about_more_names_walks_no_more_nodes(
    ask: Callable[[ast.Module, str], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    statement = (
        "@deco(arg({i}))\n"
        "def f{i}(a=default({i})):\n    if a:\n        b = call(a, {i})\n"
        "if cond({i}):\n    v{i} = call(1, 2, 3)\n"
    )
    tree = ast.parse("".join(statement.format(i=i) for i in range(20)))
    walked = 0
    iter_child_nodes = ast.iter_child_nodes

    def counting(node: ast.AST) -> Iterable[ast.AST]:
        nonlocal walked
        walked += 1
        return iter_child_nodes(node)

    monkeypatch.setattr(ast, "iter_child_nodes", counting)
    ask(tree, "absent")
    first = walked
    assert first
    for i in range(50):
        ask(tree, f"absent_{i}")
    assert walked == first
