# A Python class followed by a same-named `def` in a conditional block (a
# Sphinx/docs shim, networkx's `_dispatchable`) must follow the documented
# duplicate rule across labels: the first definition keeps the plain qualified
# name, the later one takes `@<start_line>`. Functions used to register before
# classes, so the shim took `m.Tool`, the class became `m.Tool@4`, and every
# construction bound to the shim alone (issue #2621).
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.types_defs import PropertyValue

# The issue's reproduction, verbatim: the class is on line 4, the shim on 12.
ISSUE_SRC = """import os


class Tool:
    def run(self):
        return 1


if os.environ.get("DOCS"):
    _orig = Tool

    def Tool(*a, **k):  # sphinx-friendly shim
        return _orig(*a, **k)


def use():
    return Tool().run()
"""

INIT_SRC = """import os


class Tool:
    def __init__(self):
        self.ready = True

    def run(self):
        return 1


if os.environ.get("DOCS"):

    def Tool(*a, **k):
        return 1


def use():
    tool = Tool()
    return tool.run()
"""

LOCAL_SRC = """import os


def outer():
    class Tool:
        def run(self):
            return 1

    if os.environ.get("DOCS"):

        def Tool(*a, **k):
            return 1

    return Tool
"""

COND_DEF_FIRST_SRC = """import os


if os.environ.get("DOCS"):

    def Tool(*a, **k):
        return 1


class Tool:
    def run(self):
        return 1


def use():
    return Tool().run()
"""

NESTED_SRC = """class Outer:
    class Tool:
        def run(self):
            return 1

    def Tool(self):
        return 1
"""

# networkx's shape: `_dispatchable` is a class, rebound to a docs-only shim,
# and applied as a bare decorator.
DECORATOR_SRC = """import os


class dispatch:
    def __init__(self, func):
        self.func = func


if os.environ.get("DOCS"):

    def dispatch(func):
        return func


@dispatch
def algo():
    return 1
"""

CLASS_DECORATOR_SRC = """class register:
    def __init__(self, func):
        self.func = func


@register
def algo():
    return 1
"""

PLAIN_SRC = """class Tool:
    def run(self):
        return 1


def use():
    return Tool().run()
"""

DEF_FIRST_SRC = """import os


def Tool(*a, **k):
    return 1


if os.environ.get("X"):

    class Tool:
        def run(self):
            return 1


def use():
    return Tool().run()


alias = Tool
"""

IF_ELSE_SRC = """import os


if os.environ.get("FLAG"):

    def impl():
        return "real"

else:

    def impl():
        return "stub"


def caller():
    return impl()
"""

TRY_IMPORT_SRC = """try:
    from _speedups import Tool
except ImportError:

    class Tool:
        def run(self):
            return 1


def use():
    return Tool().run()
"""

TRY_DEF_CLASS_SRC = """try:
    from _speedups import fast

    def Tool(*a):
        return fast(*a)

except ImportError:

    class Tool:
        def run(self):
            return 1


def use():
    return Tool().run()
"""

# The PR #2789 review case: the unconditional def written after the class is
# what every caller runs, and it returns a different class.
FACTORY_SRC = """class Product:
    def product_method(self):
        return 1


class factory:
    def product_method(self):
        return 2


def factory():
    return Product()


def use():
    return factory().product_method()


def use_var():
    v = factory()
    return v.product_method()
"""

# Either binding may be live, and they construct different classes.
DISAGREE_SRC = """import os


class Other:
    def run(self):
        return 2


class Tool:
    def run(self):
        return 1


if os.environ.get("DOCS"):

    def Tool():
        return Other()


def use():
    return Tool().run()


def use_var():
    tool = Tool()
    return tool.run()
"""

_Edge = tuple[str, str, str, PropertyValue]


def _index(repo: Path, mock: MagicMock, src: str) -> str:
    (repo / "m.py").write_text(src)
    create_and_run_updater(repo, mock)
    return f"{repo.name}.m"


def _defs(mock: MagicMock, name: str) -> set[tuple[str, str, PropertyValue]]:
    return {
        (
            str(c.args[0]),
            str(c.args[1][cs.KEY_QUALIFIED_NAME]),
            c.args[1].get(cs.KEY_START_LINE),
        )
        for c in mock.ensure_node_batch.call_args_list
        if str(c.args[0])
        in (cs.NodeLabel.CLASS, cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
        and c.args[1].get(cs.KEY_NAME) == name
    }


def _edges_from(mock: MagicMock, caller_qn: str) -> set[_Edge]:
    out: set[_Edge] = set()
    for c in mock.ensure_relationship_batch.call_args_list:
        rel = str(c.args[1])
        if rel not in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES):
            continue
        if c.args[0][2] != caller_qn:
            continue
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        out.add(
            (
                rel,
                str(c.args[2][0]),
                str(c.args[2][2]),
                (props or {}).get(cs.KEY_RESOLUTION),
            )
        )
    return out


def _references_from(mock: MagicMock, source_qn: str) -> set[tuple[str, str]]:
    return {
        (str(c.args[2][0]), str(c.args[2][2]))
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == cs.RelationshipType.REFERENCES
        and c.args[0][2] == source_qn
    }


def _fresh_index(base: Path, name: str, source: str) -> tuple[str, MagicMock]:
    repo = base / name
    repo.mkdir()
    ing = MagicMock()
    return _index(repo, ing, source), ing


class TestClassBeforeSameNamedDef:
    def test_issue_repro_and_init_class_before_def_bindings(
        self, tmp_path: Path
    ) -> None:
        m, ing = _fresh_index(tmp_path, "issue", ISSUE_SRC)
        assert _defs(ing, "Tool") == {
            (cs.NodeLabel.CLASS, f"{m}.Tool", 4),
            (cs.NodeLabel.FUNCTION, f"{m}.Tool{cs.DUP_QN_MARKER}12", 12),
        }
        assert _defs(ing, "run") == {(cs.NodeLabel.METHOD, f"{m}.Tool.run", 5)}
        edges = _edges_from(ing, f"{m}.use")
        overload = cs.EdgeResolution.OVERLOAD
        assert (
            cs.RelationshipType.INSTANTIATES,
            cs.NodeLabel.CLASS,
            f"{m}.Tool",
            overload,
        ) in edges
        assert (
            cs.RelationshipType.CALLS,
            cs.NodeLabel.FUNCTION,
            f"{m}.Tool{cs.DUP_QN_MARKER}12",
            overload,
        ) in edges
        assert _references_from(ing, m) == {
            (cs.NodeLabel.FUNCTION, f"{m}.Tool{cs.DUP_QN_MARKER}12")
        }
        method_callees = {
            qn
            for rel, label, qn, _ in edges
            if rel == cs.RelationshipType.CALLS and label == cs.NodeLabel.METHOD
        }
        assert method_callees == {f"{m}.Tool.run"}

        m_init, ing_init = _fresh_index(tmp_path, "init", INIT_SRC)
        assert {
            (rel, qn) for rel, _, qn, _ in _edges_from(ing_init, f"{m_init}.use")
        } == {
            (cs.RelationshipType.INSTANTIATES, f"{m_init}.Tool"),
            (cs.RelationshipType.CALLS, f"{m_init}.Tool.__init__"),
            (cs.RelationshipType.CALLS, f"{m_init}.Tool{cs.DUP_QN_MARKER}14"),
            (cs.RelationshipType.CALLS, f"{m_init}.Tool.run"),
        }

    def test_local_nested_and_decorator_class_def_twins(self, tmp_path: Path) -> None:
        m_loc, ing_loc = _fresh_index(tmp_path, "local", LOCAL_SRC)
        assert _defs(ing_loc, "Tool") == {
            (cs.NodeLabel.CLASS, f"{m_loc}.outer.Tool", 5),
            (cs.NodeLabel.FUNCTION, f"{m_loc}.outer.Tool{cs.DUP_QN_MARKER}11", 11),
        }

        m_nest, ing_nest = _fresh_index(tmp_path, "nested", NESTED_SRC)
        assert _defs(ing_nest, "Tool") == {
            (cs.NodeLabel.CLASS, f"{m_nest}.Outer.Tool", 2),
            (cs.NodeLabel.METHOD, f"{m_nest}.Outer.Tool{cs.DUP_QN_MARKER}6", 6),
        }

        m_dec, ing_dec = _fresh_index(tmp_path, "dec", DECORATOR_SRC)
        overload = cs.EdgeResolution.OVERLOAD
        assert _edges_from(ing_dec, m_dec) == {
            (
                cs.RelationshipType.INSTANTIATES,
                cs.NodeLabel.CLASS,
                f"{m_dec}.dispatch",
                overload,
            ),
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.METHOD,
                f"{m_dec}.dispatch.__init__",
                overload,
            ),
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.FUNCTION,
                f"{m_dec}.dispatch{cs.DUP_QN_MARKER}11",
                overload,
            ),
        }

        m_cdec, ing_cdec = _fresh_index(tmp_path, "cdec", CLASS_DECORATOR_SRC)
        exact = cs.EdgeResolution.EXACT
        assert _edges_from(ing_cdec, m_cdec) == {
            (
                cs.RelationshipType.INSTANTIATES,
                cs.NodeLabel.CLASS,
                f"{m_cdec}.register",
                exact,
            ),
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.METHOD,
                f"{m_cdec}.register.__init__",
                exact,
            ),
        }


class TestDefBeforeSameNamedClass:
    def test_def_first_conditional_and_try_except_class_fan_out(
        self, tmp_path: Path
    ) -> None:
        m, ing = _fresh_index(tmp_path, "def_first", DEF_FIRST_SRC)
        assert _defs(ing, "Tool") == {
            (cs.NodeLabel.FUNCTION, f"{m}.Tool", 4),
            (cs.NodeLabel.CLASS, f"{m}.Tool{cs.DUP_QN_MARKER}10", 10),
        }
        overload = cs.EdgeResolution.OVERLOAD
        assert _edges_from(ing, f"{m}.use") == {
            (cs.RelationshipType.CALLS, cs.NodeLabel.FUNCTION, f"{m}.Tool", overload),
            (
                cs.RelationshipType.INSTANTIATES,
                cs.NodeLabel.CLASS,
                f"{m}.Tool{cs.DUP_QN_MARKER}10",
                overload,
            ),
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.METHOD,
                f"{m}.Tool{cs.DUP_QN_MARKER}10.run",
                cs.EdgeResolution.EXACT,
            ),
        }
        assert _references_from(ing, m) == {(cs.NodeLabel.FUNCTION, f"{m}.Tool")}

        m_cond, ing_cond = _fresh_index(tmp_path, "cond_def", COND_DEF_FIRST_SRC)
        assert _defs(ing_cond, "Tool") == {
            (cs.NodeLabel.FUNCTION, f"{m_cond}.Tool", 6),
            (cs.NodeLabel.CLASS, f"{m_cond}.Tool{cs.DUP_QN_MARKER}10", 10),
        }
        assert {
            (rel, qn) for rel, _, qn, _ in _edges_from(ing_cond, f"{m_cond}.use")
        } == {
            (cs.RelationshipType.CALLS, f"{m_cond}.Tool"),
            (cs.RelationshipType.INSTANTIATES, f"{m_cond}.Tool{cs.DUP_QN_MARKER}10"),
            (cs.RelationshipType.CALLS, f"{m_cond}.Tool{cs.DUP_QN_MARKER}10.run"),
        }

        m_try, ing_try = _fresh_index(tmp_path, "try_def", TRY_DEF_CLASS_SRC)
        assert _defs(ing_try, "Tool") == {
            (cs.NodeLabel.FUNCTION, f"{m_try}.Tool", 4),
            (cs.NodeLabel.CLASS, f"{m_try}.Tool{cs.DUP_QN_MARKER}9", 9),
        }
        assert {
            (rel, qn) for rel, _, qn, _ in _edges_from(ing_try, f"{m_try}.use")
        } == {
            (cs.RelationshipType.CALLS, f"{m_try}.Tool"),
            (cs.RelationshipType.INSTANTIATES, f"{m_try}.Tool{cs.DUP_QN_MARKER}9"),
            (cs.RelationshipType.CALLS, f"{m_try}.Tool{cs.DUP_QN_MARKER}9.run"),
        }


class TestReceiverTypeFollowsTheLiveBinding:
    def test_factory_def_and_disagreeing_bindings_control_receiver_type(
        self, tmp_path: Path
    ) -> None:
        m_fac, ing_fac = _fresh_index(tmp_path, "factory", FACTORY_SRC)
        for caller in ("use", "use_var"):
            methods = {
                (qn, res)
                for rel, label, qn, res in _edges_from(ing_fac, f"{m_fac}.{caller}")
                if rel == cs.RelationshipType.CALLS and label == cs.NodeLabel.METHOD
            }
            assert methods == {
                (f"{m_fac}.Product.product_method", cs.EdgeResolution.EXACT)
            }, caller

        m_dis, ing_dis = _fresh_index(tmp_path, "disagree", DISAGREE_SRC)
        for caller in ("use", "use_var"):
            exact_methods = {
                qn
                for rel, label, qn, res in _edges_from(ing_dis, f"{m_dis}.{caller}")
                if rel == cs.RelationshipType.CALLS
                and label == cs.NodeLabel.METHOD
                and res == cs.EdgeResolution.EXACT
            }
            assert exact_methods == set(), caller


class TestNeighboursUnchanged:
    def test_plain_class_function_twins_and_import_fallback_unchanged(
        self, tmp_path: Path
    ) -> None:
        exact = cs.EdgeResolution.EXACT
        m_plain, ing_plain = _fresh_index(tmp_path, "plain", PLAIN_SRC)
        assert _defs(ing_plain, "Tool") == {(cs.NodeLabel.CLASS, f"{m_plain}.Tool", 1)}
        assert _edges_from(ing_plain, f"{m_plain}.use") == {
            (
                cs.RelationshipType.INSTANTIATES,
                cs.NodeLabel.CLASS,
                f"{m_plain}.Tool",
                exact,
            ),
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.METHOD,
                f"{m_plain}.Tool.run",
                exact,
            ),
        }

        m_if, ing_if = _fresh_index(tmp_path, "if_else", IF_ELSE_SRC)
        assert _defs(ing_if, "impl") == {
            (cs.NodeLabel.FUNCTION, f"{m_if}.impl", 6),
            (cs.NodeLabel.FUNCTION, f"{m_if}.impl{cs.DUP_QN_MARKER}11", 11),
        }
        overload = cs.EdgeResolution.OVERLOAD
        assert _edges_from(ing_if, f"{m_if}.caller") == {
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.FUNCTION,
                f"{m_if}.impl",
                overload,
            ),
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.FUNCTION,
                f"{m_if}.impl{cs.DUP_QN_MARKER}11",
                overload,
            ),
        }

        m_imp, ing_imp = _fresh_index(tmp_path, "try_imp", TRY_IMPORT_SRC)
        assert _defs(ing_imp, "Tool") == {(cs.NodeLabel.CLASS, f"{m_imp}.Tool", 5)}
        assert _edges_from(ing_imp, f"{m_imp}.use") == {
            (
                cs.RelationshipType.INSTANTIATES,
                cs.NodeLabel.CLASS,
                f"{m_imp}.Tool",
                exact,
            ),
            (
                cs.RelationshipType.CALLS,
                cs.NodeLabel.METHOD,
                f"{m_imp}.Tool.run",
                exact,
            ),
        }
