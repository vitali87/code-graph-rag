# Which import a name means where a call stands is read off `ast` nodes. A
# notebook and a file the interpreter cannot read had none, so their calls lost
# what their imports say. The nodes come from cgr's own grammar there, and have
# to be the ones `ast.parse` would make.
from __future__ import annotations

import ast
import codecs
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import tree_sitter_python
from tree_sitter import Language, Node, Parser

from codebase_rag import constants as cs
from codebase_rag.parsers.py import grammar_ast
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.python_ast_outline import Outliner

_PARSER = Parser(Language(tree_sitter_python.language()))
_PACKAGE = Path(grammar_ast.__file__).parents[2]


def _root(source: bytes) -> Node:
    return _PARSER.parse(source).root_node


def _assert_the_same(source: bytes) -> None:
    root = _root(source)
    outliner = Outliner(source, root)
    made = grammar_ast.module_of(root, source.startswith(codecs.BOM_UTF8))
    assert outliner.module(made) == outliner.module(ast.parse(source))


_SOURCES = {
    "imports": """
        import a, b.c, d as e, f . g as h
        from . import i
        from .. j import k as l, m
        from ... import (n, o as p,)
        from q.r import *
        from __future__ import annotations, division as div
    """,
    "definitions": """
        @first
        @second(x := 1, lambda y: y)
        async def f(a, /, b: int = call(), *args: str, c=2, **kw) -> out():
            def g[T: bound(), *Ts](self, *, d): return d
            return g
        @once
        class A(Base, metaclass=make(), *more):
            x = 1
            def m(self): pass
        class B: pass
        class C(): y = lambda: 0
    """,
    "writes": """
        a = b = c, (d, [e, *f]) = g.h = i[j] = k()
        l: int
        m: int = n()
        (o): int = 1
        p.q: int = 2
        r += s()
        del t, (u, v), w.x, y[0]
        type z = list[int]
        type aa[T: int] = dict[T, T]
        *ab, ac = ad
        (ae := af())
    """,
    "blocks": """
        if a(): b = 1
        elif c: d = 1
        elif e := 2:
            f = 1
        else: g = 1
        for h, (i, *j) in k(): l = 1
        else: m = 1
        while n(): o = 1; break
        else:
            p = 1
        async def q():
            async for r in s: pass
            async with t() as u, v as (w, x), y: z = await aa()
        with (ab() as ac, ad): pass
        with (ae, af): pass
        with (ag) as ah: pass
        with ai() as aj.ak, al() as am[0]: pass
        with (an() as ao): pass
        with (lambda: ap() as aq): pass
        with lambda: (lambda: 0) as ar, as_ if at else au() as av: pass
        with aw if ax else lambda: ay as (az, ba): pass
    """,
    "tries": """
        try: a = 1
        except b() as c: d = 1
        except (e, f): g = 1
        except: h = 1
        else: i = 1
        finally: j = 1
        try: k()
        except* l as m: n = 1
        try: p = 1
        except q if r else lambda: s as t: u = 1
        try: o()
        finally:
            raise p() from q
    """,
    "matches": """
        match a():
            case 1 | -2 | "x" | None: b = 1
            case [c, *d] | (c, *d): e = 1
            case {"f": g, **h} if i(g): j = 1
            case K(l, m=n) as o: p = 1
            case q.r: pass
            case [1, _] | {"s": _}: pass
            case t if u: pass
            case _ as v: pass
            case w: pass
        match = 1
        match, case = 1, 2
    """,
    "expressions": """
        [a for b, *c in d() if e(b) for f in g]
        {h: i for h, i in j.items()}
        {k async for k in l}
        (m(n) for n in o)
        lambda p, *q, r=s(), **t: (u := p)
        v if w() else [x := 1]
        f"{y(z)!r:>{aa()}} {[ab for ab in ac]}"
        print(*ad, **ae)
        assert af(), ag
        yield_ = [ah[ai:aj(), ak]]
        not al() and -am or ~an @ ao
    """,
    "scopes": """
        def a():
            global b, c
            def d():
                nonlocal e
                e = 1
            b = 1
    """,
    "dunder_all": """
        __all__ = ["a"]
        __all__ += ["b"]
        if c: __all__.append("d")
        globals()["__all__"] = e
        setattr(f, '__al' 'l__', g)
        h = b"__all__"
        i = f"__all__"
        j = f"__all__{k}"
        l = f"{__all__=}"
        m = "x__all__"
    """,
    "dunder_all_in_escapes": r"""
        globals()["\x5f_all__"] = a
        b = "\137\u005F\N{LATIN SMALL LETTER A}\U0000006Cl_\N{Low Line}"
        c = f"_\x5f\141\x6C\154__{d}"
        e = "__al\
        l__"
        f = r"\x5f_all__"
        g = "\\x5f_all__", "\x5e_all__", "__\all__", "__all__\n"
        h = "é\x5f_all__"
    """,
    "odd_lines": """
        a = 1; import b; c = 2 ;
        d = [1,
           lambda e:
              e]
        if f: \\
            import g; h()
        # a comment
        def i(
            j,  # another
        ):  # one more
            # and one
            return \\
                j
            # the last
        k = (l
             .m())
    """,
}


@pytest.mark.parametrize("name", _SOURCES)
def test_the_grammar_s_nodes_say_what_python_s_say(name: str) -> None:
    lines = _SOURCES[name].removeprefix("\n").split("\n")
    _assert_the_same("\n".join(line[8:] for line in lines).encode())


@pytest.mark.parametrize(
    "source",
    [
        "x = 1\nimport a\n",
        "import a\n",
        "def f():\n\treturn 'é', lambda: 1\n",
        "if a:\r\n    import b\r\nelse:\r\n    c = 1\r\n",
        "",
        "# nothing but a comment",
    ],
)
@pytest.mark.parametrize("mark", [b"", codecs.BOM_UTF8])
def test_lines_and_columns_are_counted_as_python_counts_them(
    source: str, mark: bytes
) -> None:
    _assert_the_same(mark + source.encode(cs.ENCODING_UTF8))


@pytest.mark.parametrize(
    "path", sorted(_PACKAGE.glob("parsers/py/*.py")), ids=lambda path: path.name
)
def test_cgr_s_own_files_read_alike(path: Path) -> None:
    _assert_the_same(path.read_bytes())


_LIB = "def run(): pass\n"
_BEFORE = """from lib import run
def go():
    from lib import run as other
"""
_AFTER = """    return other()
run()
"""
_UNREADABLE = {
    "python_2": _BEFORE + "    print 'x'\n" + _AFTER,
    "half_edited": _BEFORE + "    x = (1,\n" + "    )]\n" + _AFTER,
    "respelled_names": _BEFORE + "    \ufb01le = 1\n" + _AFTER,
    "lone_carriage_returns": "x = 1\r" + _BEFORE + "    y = 2\r    z = 3\n" + _AFTER,
}


def _calls(repo: Path, module: str) -> dict[str, set[str]]:
    """What each caller in `module` calls in `lib`, and how sure that is."""
    ingestor = MagicMock()
    create_and_run_updater(repo, ingestor)
    found: dict[str, set[str]] = {}
    for call in get_relationships(ingestor, cs.RelationshipType.CALLS.value):
        caller, target = call.args[0][2], call.args[2][2]
        assert target == f"{repo.name}.lib.run"
        how = call.kwargs[cs.KEY_PROPERTIES][cs.KEY_RESOLUTION]
        found.setdefault(caller.removeprefix(f"{repo.name}.{module}"), set()).add(how)
    return found


_BOTH_ARE_SURE = {"": {cs.EdgeResolution.EXACT}, ".go": {cs.EdgeResolution.EXACT}}


@pytest.mark.parametrize("name", _UNREADABLE)
def test_imports_count_in_a_file_python_cannot_read(temp_repo: Path, name: str) -> None:
    (temp_repo / "lib.py").write_text(_LIB, encoding=cs.ENCODING_UTF8)
    (temp_repo / "app.py").write_bytes(_UNREADABLE[name].encode(cs.ENCODING_UTF8))

    assert _calls(temp_repo, "app") == _BOTH_ARE_SURE


def test_imports_count_in_a_notebook(temp_repo: Path) -> None:
    cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": (_BEFORE + _AFTER).splitlines(keepends=True),
    }
    notebook = {
        "cells": [cell],
        "metadata": {"language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (temp_repo / "lib.py").write_text(_LIB, encoding=cs.ENCODING_UTF8)
    (temp_repo / "app.ipynb").write_text(
        json.dumps(notebook), encoding=cs.ENCODING_UTF8
    )

    assert _calls(temp_repo, "app.ipynb") == _BOTH_ARE_SURE


def test_a_file_too_deep_for_python_is_read_all_the_same(temp_repo: Path) -> None:
    (temp_repo / "lib.py").write_text(_LIB, encoding=cs.ENCODING_UTF8)
    (temp_repo / "app.py").write_text(_BEFORE + _AFTER, encoding=cs.ENCODING_UTF8)

    with patch.object(ast, "parse", side_effect=RecursionError):
        assert _calls(temp_repo, "app") == _BOTH_ARE_SURE


def test_nesting_past_the_limit_is_left_out() -> None:
    def nested(depth: int) -> bytes:
        lines = [f"{' ' * at}if a:" for at in range(depth)]
        return "\n".join([*lines, f"{' ' * depth}import b"]).encode()

    def holds_the_import(depth: int) -> bool:
        module = grammar_ast.module_of(_root(nested(depth)), False)
        return any(isinstance(node, ast.Import) for node in ast.walk(module))

    assert holds_the_import(grammar_ast.MOST_NESTED - 1)
    assert not holds_the_import(grammar_ast.MOST_NESTED + 1)
