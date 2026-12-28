# Issue #2620: a Python class body can bind a method to a second member name
# (`run = _plain`, `__call__ = _fast if FAST else _slow`). The assignment is a
# real use of the method and the alias is a real member, but the indexer
# recorded neither: no REFERENCES edge reached `_plain`, a call through the
# alias (`obj.run()`, `obj()`) bound to nothing, and `cgr dead-code` reported
# every private implementation that sits behind such an alias (networkx's
# `_dispatchable._call_if_no_backends_installed`, the default dispatch path of
# nearly every networkx algorithm).
#
# The class body runs when its enclosing scope runs (module import for a
# top-level class), so the reference is that scope's, the way a call written
# in the class body (`prop = property(_get, _set)`) already is. A call through
# the alias binds to the aliased method; a conditional alias binds to every
# branch as `overload`, because the branch is chosen at runtime.
#
# The negative tests pin what must stay as it was: names the alias cannot see,
# a later redefinition, the truthiness-tested condition, plain data attributes,
# construction of the class itself, an untyped callable, other classes'
# same-named members, `super()` and the call-argument form the indexer
# already handled.
#
# Lookup stops at the first class in the C3 MRO whose body binds the name: a
# subclass's `run = None` hides the base's `run` (alias or def), a conditional
# `def run` beside `run = _impl` leaves both as candidates, and a call that
# runs after `self = Other()` on every path calls through the type it assigned,
# not its class's alias.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.types_defs import NodeType, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "aliasproj"
MODULE = f"{PROJECT}.pkg.disp"
CLS = f"{MODULE}.Dispatcher"

_REFERENCES = cs.RelationshipType.REFERENCES.value
_CALLS = cs.RelationshipType.CALLS.value
_MODULE = cs.NodeLabel.MODULE.value
_FUNCTION = cs.NodeLabel.FUNCTION.value
_METHOD = cs.NodeLabel.METHOD.value

# The issue's reproduction, verbatim.
_ISSUE_REPRO = (
    "import os\n"
    'FAST = bool(os.environ.get("FAST"))\n'
    "\n"
    "class Dispatcher:\n"
    "    def _fast(self, x):\n"
    "        return x\n"
    "    def _slow(self, x):\n"
    "        return x * 2\n"
    "    def _plain(self, x):\n"
    "        return x + 1\n"
    "    __call__ = _fast if FAST else _slow\n"
    "    run = _plain\n"
    "\n"
    "def use():\n"
    "    return Dispatcher()(1) + Dispatcher().run(2)\n"
)

# networkx/utils/backends.py: an annotated, parenthesised conditional alias.
_NETWORKX_SHAPE = (
    "import typing\n"
    "backends = {}\n"
    "\n"
    "class Dispatcher:\n"
    "    def _call_if_any_backends_installed(self, *args):\n"
    "        return args\n"
    "    def _call_if_no_backends_installed(self, *args):\n"
    "        return args\n"
    "    # Dispatch only if there exist any installed backend(s)\n"
    "    __call__: typing.Callable = (\n"
    "        _call_if_any_backends_installed if backends else "
    "_call_if_no_backends_installed\n"
    "    )\n"
)

_Edges = dict[tuple[str, str, str], str | None]


def _index_case(base_dir: Path, case_name: str, source: str) -> MagicMock:
    ingestor = MagicMock()
    root = base_dir / case_name / PROJECT
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "disp.py").write_text(source, encoding="utf-8")
    create_and_run_updater(root, ingestor, skip_if_missing="python")
    return ingestor


def _edges(mock_ingestor: MagicMock, rel: str) -> _Edges:
    """`rel` edges as (source label, source qn, target qn) -> resolution."""
    edges: _Edges = {}
    for c in mock_ingestor.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != rel:
            continue
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        resolution = (props or {}).get(cs.KEY_RESOLUTION)
        edges[(str(c.args[0][0]), str(c.args[0][2]), str(c.args[2][2]))] = (
            str(resolution) if resolution is not None else None
        )
    return edges


def _targets(edges: _Edges, source_qn: str) -> dict[str, str | None]:
    return {
        target: resolution
        for (_label, source, target), resolution in edges.items()
        if source == source_qn
    }


def _dead(mock_ingestor: MagicMock) -> set[str]:
    # The dead-code engine over the graph the indexer recorded, fetched the
    # way its two Cypher reads return it, so the verdict is the one
    # `cgr dead-code` prints for this source.
    labels = {_FUNCTION, _METHOD, cs.NodeLabel.CLASS.value, _MODULE}
    nodes: list[ResultRow] = []
    for c in mock_ingestor.ensure_node_batch.call_args_list:
        label, props = str(c.args[0]), c.args[1]
        if label not in labels:
            continue
        nodes.append(
            {
                cs.KEY_LABEL: label,
                cs.KEY_QUALIFIED_NAME: props.get(cs.KEY_QUALIFIED_NAME),
                cs.KEY_NAME: props.get(cs.KEY_NAME),
                cs.KEY_PATH: props.get(cs.KEY_PATH),
                cs.KEY_START_LINE: props.get(cs.KEY_START_LINE),
                cs.KEY_END_LINE: props.get(cs.KEY_END_LINE),
                cs.KEY_DECORATORS: props.get(cs.KEY_DECORATORS) or [],
            }
        )
    rels: list[ResultRow] = [
        {
            cs.KEY_FROM_LABEL: str(c.args[0][0]),
            cs.KEY_FROM_QN: str(c.args[0][2]),
            cs.KEY_REL_TYPE: str(c.args[1]),
            cs.KEY_TO_LABEL: str(c.args[2][0]),
            cs.KEY_TO_QN: str(c.args[2][2]),
            cs.KEY_RESOLUTION: (c.kwargs.get("properties") or {}).get(
                cs.KEY_RESOLUTION
            ),
        }
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if str(c.args[0][0]) in labels and c.args[0][1] == cs.KEY_QUALIFIED_NAME
    ]
    graph = MagicMock()
    graph.fetch_all = MagicMock(
        side_effect=lambda query, params=None: (
            nodes
            if query == cq.CYPHER_DEAD_CODE_NODES
            else rels
            if query == cq.CYPHER_DEAD_CODE_RELS
            else []
        )
    )
    config = default_dead_code_config(include_tests=True, include_classes=False)
    return {
        str(row[cs.KEY_QUALIFIED_NAME])
        for row in collect_dead_code(graph, PROJECT, config)
    }


# ---------------------------------------------------------------------------
# The class body's assignment references the method it binds
# ---------------------------------------------------------------------------


class TestAliasReferences:
    def test_alias_references_and_dead_code_across_forms(self, temp_repo: Path) -> None:
        # Issue reproduction: refs from module, none reported dead.
        ing = _index_case(temp_repo, "issue_repro", _ISSUE_REPRO)
        ref_edges = _edges(ing, _REFERENCES)
        refs = _targets(ref_edges, MODULE)
        for method in ("_fast", "_slow", "_plain"):
            assert f"{CLS}.{method}" in refs, refs
        assert (_MODULE, MODULE, f"{CLS}._plain") in ref_edges
        dead = _dead(ing)
        assert not {f"{CLS}._fast", f"{CLS}._slow", f"{CLS}._plain"} & dead, dead

        # networkx annotated, parenthesised conditional alias.
        ing = _index_case(temp_repo, "networkx", _NETWORKX_SHAPE)
        refs = _targets(_edges(ing, _REFERENCES), MODULE)
        any_qn = f"{CLS}._call_if_any_backends_installed"
        none_qn = f"{CLS}._call_if_no_backends_installed"
        assert {any_qn, none_qn} <= set(refs), refs
        assert not {any_qn, none_qn} & _dead(ing)

        # Boolean operator alias references both operands.
        ing = _index_case(
            temp_repo,
            "bool_op",
            "class Dispatcher:\n"
            "    def _a(self):\n"
            "        return 1\n"
            "    def _b(self):\n"
            "        return 2\n"
            "    run = _a or _b\n",
        )
        refs = _targets(_edges(ing, _REFERENCES), MODULE)
        assert {f"{CLS}._a", f"{CLS}._b"} <= set(refs), refs

        # Decorated method and chained alias (`a = b = _impl`, `go = run`).
        ing = _index_case(
            temp_repo,
            "chained",
            "class Dispatcher:\n"
            "    @staticmethod\n"
            "    def _impl(x):\n"
            "        return x\n"
            "    run = execute = _impl\n"
            "    go = run\n\n"
            "def use():\n"
            "    return Dispatcher().go(1) + Dispatcher().execute(2)\n",
        )
        assert f"{CLS}._impl" in _targets(_edges(ing, _REFERENCES), MODULE)
        assert (
            _targets(_edges(ing, _CALLS), f"{MODULE}.use").get(f"{CLS}._impl")
            == cs.EdgeResolution.EXACT
        )

        # Conditional block alias binds every branch as OVERLOAD.
        ing = _index_case(
            temp_repo,
            "cond_block",
            "FAST = True\n\n"
            "class Dispatcher:\n"
            "    def _fast(self):\n"
            "        return 1\n"
            "    def _slow(self):\n"
            "        return 2\n"
            "    if FAST:\n"
            "        run = _fast\n"
            "    else:\n"
            "        run = _slow\n\n"
            "def use():\n"
            "    return Dispatcher().run()\n",
        )
        refs = _targets(_edges(ing, _REFERENCES), MODULE)
        calls = _targets(_edges(ing, _CALLS), f"{MODULE}.use")
        assert {f"{CLS}._fast", f"{CLS}._slow"} <= set(refs), refs
        assert calls.get(f"{CLS}._fast") == cs.EdgeResolution.OVERLOAD, calls
        assert calls.get(f"{CLS}._slow") == cs.EdgeResolution.OVERLOAD, calls

        # Class inside a function references from that function, not the module.
        ing = _index_case(
            temp_repo,
            "fn_local_class",
            "def make():\n"
            "    class Local:\n"
            "        def _impl(self):\n"
            "            return 1\n"
            "        run = _impl\n"
            "    return Local\n",
        )
        ref_edges = _edges(ing, _REFERENCES)
        impl = f"{MODULE}.make.Local._impl"
        assert (_FUNCTION, f"{MODULE}.make", impl) in ref_edges, ref_edges
        assert (_MODULE, MODULE, impl) not in ref_edges, ref_edges


# ---------------------------------------------------------------------------
# A call through the alias reaches the method it names
# ---------------------------------------------------------------------------


class TestCallsThroughAlias:
    def test_calls_through_direct_self_inherited_and_dunder_call_aliases(
        self, temp_repo: Path
    ) -> None:
        # Member call, variable call, instance call via `__call__` alias, and subclass.
        ing = _index_case(
            temp_repo,
            "issue_plus_sub",
            _ISSUE_REPRO
            + "\nclass Sub(Dispatcher):\n    pass\n"
            + "\ndef use_var():\n    d = Dispatcher()\n    return d.run(3) + d(4)\n"
            + "\ndef use_sub():\n    return Sub().run(1)\n",
        )
        calls = _edges(ing, _CALLS)
        for caller in (f"{MODULE}.use", f"{MODULE}.use_var"):
            targets = _targets(calls, caller)
            assert targets.get(f"{CLS}._plain") == cs.EdgeResolution.EXACT, targets
            assert targets.get(f"{CLS}._fast") == cs.EdgeResolution.OVERLOAD, targets
            assert targets.get(f"{CLS}._slow") == cs.EdgeResolution.OVERLOAD, targets
        assert f"{CLS}._plain" in _targets(calls, f"{MODULE}.use_sub"), calls

        # `self.run()` through alias.
        ing = _index_case(
            temp_repo,
            "self_alias",
            "class Dispatcher:\n"
            "    def _plain(self):\n"
            "        return 1\n"
            "    run = _plain\n"
            "    def go(self):\n"
            "        return self.run()\n",
        )
        assert f"{CLS}._plain" in _targets(_edges(ing, _CALLS), f"{CLS}.go")

        # Defined `def __call__` resolves EXACT for both variable and direct instance call.
        ing = _index_case(
            temp_repo,
            "def_call",
            "class Dispatcher:\n"
            "    def __call__(self, x):\n"
            "        return x\n\n"
            "def use():\n"
            "    d = Dispatcher()\n"
            "    return d(1) + Dispatcher()(2)\n",
        )
        assert (
            _targets(_edges(ing, _CALLS), f"{MODULE}.use").get(f"{CLS}.__call__")
            == cs.EdgeResolution.EXACT
        )

    def test_incremental_runs_preserve_unchanged_aliases_and_subclass_values(
        self, temp_repo: Path
    ) -> None:
        parsers, queries = load_parsers()
        if cs.SupportedLanguage.PYTHON not in parsers:
            pytest.skip("python parser not available")

        def calls_from(store: _StatefulIngestor, caller: str) -> set[str]:
            return {
                str(target)
                for _, source, rel, _, target in store.edges
                if rel == _CALLS and str(source) == f"{PROJECT}.app.{caller}"
            }

        # 1) Unchanged alias survives rehydration when only caller changes.
        root1 = temp_repo / "inc_alias" / PROJECT
        (root1 / "pkg").mkdir(parents=True)
        (root1 / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root1 / "pkg" / "disp.py").write_text(_ISSUE_REPRO, encoding="utf-8")
        app1 = (
            "from pkg.disp import Dispatcher\n\n"
            "def caller():\n"
            "    d = Dispatcher()\n"
            "    return d.run(1) + d(2)\n"
        )
        (root1 / "app.py").write_text(app1, encoding="utf-8")
        store1 = _StatefulIngestor()
        GraphUpdater(
            ingestor=store1, repo_path=root1, parsers=parsers, queries=queries
        ).run(force=True)
        expected = {f"{CLS}._plain", f"{CLS}._fast", f"{CLS}._slow"}
        assert expected <= calls_from(store1, "caller")

        (root1 / "app.py").write_text(app1 + "# touched\n", encoding="utf-8")
        GraphUpdater(
            ingestor=store1, repo_path=root1, parsers=parsers, queries=queries
        ).run(force=False)
        assert expected <= calls_from(store1, "caller")

        # 2) Unchanged subclass `run = None` binding survives rehydration.
        root2 = temp_repo / "inc_shadow" / PROJECT
        (root2 / "pkg").mkdir(parents=True)
        (root2 / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root2 / "pkg" / "disp.py").write_text(
            _SHADOW_BASE + "class Sub(Base):\n    run = None\n", encoding="utf-8"
        )
        app2 = (
            "from pkg.disp import Base, Sub\n\n"
            "def use_sub():\n"
            "    return Sub().run()\n\n"
            "def use_base():\n"
            "    return Base().run()\n"
        )
        (root2 / "app.py").write_text(app2, encoding="utf-8")
        store2 = _StatefulIngestor()
        GraphUpdater(
            ingestor=store2, repo_path=root2, parsers=parsers, queries=queries
        ).run(force=True)
        assert f"{BASE}._plain" not in calls_from(store2, "use_sub")
        assert f"{BASE}._plain" in calls_from(store2, "use_base")

        (root2 / "app.py").write_text(app2 + "# touched\n", encoding="utf-8")
        GraphUpdater(
            ingestor=store2, repo_path=root2, parsers=parsers, queries=queries
        ).run(force=False)
        assert f"{BASE}._plain" not in calls_from(store2, "use_sub")
        assert f"{BASE}._plain" in calls_from(store2, "use_base")


# ---------------------------------------------------------------------------
# Negative tests: what must stay exactly as it was
# ---------------------------------------------------------------------------


class TestNeighboursUnchanged:
    def test_alias_negative_boundaries_and_super_call(self, temp_repo: Path) -> None:
        # Method defined after alias is not its target.
        ing = _index_case(
            temp_repo,
            "after_alias",
            "def _helper(x):\n    return x\n\n"
            "class Dispatcher:\n"
            "    run = _helper\n"
            "    def _helper(self):\n"
            "        return 1\n",
        )
        assert not any(
            target == f"{CLS}._helper" for _, _, target in _edges(ing, _REFERENCES)
        )
        assert f"{CLS}._helper" in _dead(ing)

        # Later `def` replaces the alias.
        ing = _index_case(
            temp_repo,
            "later_def",
            "class Dispatcher:\n"
            "    def _plain(self):\n        return 1\n"
            "    run = _plain\n"
            "    def run(self):\n        return 2\n\n"
            "def use():\n    return Dispatcher().run()\n",
        )
        calls = _targets(_edges(ing, _CALLS), f"{MODULE}.use")
        assert f"{CLS}.run" in calls
        assert f"{CLS}._plain" not in calls

        # Condition of a conditional alias is not referenced.
        ing = _index_case(
            temp_repo,
            "cond_probe",
            "class Dispatcher:\n"
            "    def _probe(self):\n        return True\n"
            "    def _fast(self):\n        return 1\n"
            "    def _slow(self):\n        return 2\n"
            "    run = _fast if _probe else _slow\n",
        )
        refs = _targets(_edges(ing, _REFERENCES), MODULE)
        assert {f"{CLS}._fast", f"{CLS}._slow"} <= set(refs)
        assert f"{CLS}._probe" not in refs

        # Plain data attributes add no REFERENCES edge.
        ing = _index_case(
            temp_repo,
            "plain_data",
            "LIMIT = 3\n\n"
            "class Dispatcher:\n"
            "    limit = 10\n"
            "    label = 'x'\n"
            "    other = LIMIT\n"
            "    def _impl(self):\n        return 1\n",
        )
        assert not any(
            target.startswith(CLS) for _, _, target in _edges(ing, _REFERENCES)
        )
        assert f"{CLS}._impl" in _dead(ing)

        # Constructing class, calling class object (`cls(1)`, `k(1)`), untyped `fn(1)`,
        # and other classes' members (`Other.run`, `Plain().run`) stay unchanged.
        body = (
            _ISSUE_REPRO.replace(
                "Dispatcher()(1) + Dispatcher().run(2)", "Dispatcher()"
            ).replace(
                "    run = _plain\n",
                "    run = _plain\n"
                "    @classmethod\n"
                "    def make(cls):\n"
                "        return cls(1)\n",
            )
            + "\ndef by_class_ref():\n    k = Dispatcher\n    return k(1)\n"
            + "\ndef apply(fn):\n    return fn(1)\n"
            + "\nclass Other:\n    def run(self):\n        return 0\n"
            + "\nclass Plain:\n    pass\n"
            + "\ndef use_other():\n    return Other().run()\n"
            + "\ndef use_plain():\n    return Plain().run()\n"
        )
        ing = _index_case(temp_repo, "ctor_and_others", body)
        calls = _edges(ing, _CALLS)
        instantiates = _targets(
            _edges(ing, cs.RelationshipType.INSTANTIATES.value), f"{MODULE}.use"
        )
        assert CLS in instantiates
        assert not any(
            target.startswith(f"{CLS}.") for target in _targets(calls, f"{MODULE}.use")
        )
        for caller in (f"{CLS}.make", f"{MODULE}.by_class_ref"):
            assert not {f"{CLS}._fast", f"{CLS}._slow"} & set(_targets(calls, caller))
        for caller in (f"{MODULE}.apply", f"{MODULE}.use_plain"):
            assert not any(
                target.startswith(f"{CLS}.") for target in _targets(calls, caller)
            )
        assert set(_targets(calls, f"{MODULE}.use_other")) == {f"{MODULE}.Other.run"}

        # `super().run()` skips subclass's own alias.
        ing = _index_case(
            temp_repo,
            "super_skip",
            "class Base:\n    def run(self):\n        return 1\n\n"
            "class Dispatcher(Base):\n"
            "    def _impl(self):\n        return super().run()\n"
            "    run = _impl\n",
        )
        calls = _targets(_edges(ing, _CALLS), f"{CLS}._impl")
        assert f"{MODULE}.Base.run" in calls
        assert f"{CLS}._impl" not in calls

        # Passing accessors to property keeps their heuristic references.
        ing = _index_case(
            temp_repo,
            "property_args",
            "class Dispatcher:\n"
            "    def _get(self):\n        return 1\n"
            "    def _set(self, value):\n        pass\n"
            "    prop = property(_get, _set)\n",
        )
        refs = _targets(_edges(ing, _REFERENCES), MODULE)
        calls = _targets(_edges(ing, _CALLS), MODULE)
        for accessor in (f"{CLS}._get", f"{CLS}._set"):
            assert refs.get(accessor) == cs.EdgeResolution.HEURISTIC
            assert accessor not in calls

    def test_registry_alias_and_non_method_cleanup(self) -> None:
        registry = FunctionRegistryTrie()
        registry[f"{CLS}._fast"] = NodeType.METHOD
        registry[f"{CLS}._slow"] = NodeType.METHOD
        registry.add_member_alias(f"{CLS}.__call__", f"{CLS}._fast")
        registry.add_member_alias(f"{CLS}.__call__", f"{CLS}._slow")
        registry.add_member_alias(f"{CLS}.run", f"{CLS}._fast")
        assert registry.alias_holders("run") == frozenset({CLS})

        del registry[f"{CLS}._fast"]
        assert registry.member_alias_targets(f"{CLS}.__call__") == (f"{CLS}._slow",)
        assert registry.member_alias_targets(f"{CLS}.run") == ()
        assert registry.alias_holders("run") == frozenset()
        assert registry.alias_holders("__call__") == frozenset({CLS})

        registry[SUB] = NodeType.CLASS
        registry.set_non_method_members(SUB, ("run",))
        assert registry.binds_non_method(SUB, "run")
        del registry[SUB]
        assert not registry.binds_non_method(SUB, "run")


# ---------------------------------------------------------------------------
# A subclass that binds the name to a value hides what it inherits
# ---------------------------------------------------------------------------

_SHADOW_BASE = (
    "FLAG = True\n\n"
    "class Base:\n"
    "    def _plain(self):\n"
    "        return 1\n"
    "    run = _plain\n\n"
)
BASE = f"{MODULE}.Base"
SUB = f"{MODULE}.Sub"


class TestSubclassBindingHidesInheritedMember:
    def test_subclass_value_hiding_and_inheritance_boundaries(
        self, temp_repo: Path
    ) -> None:
        # Subclass `run = None` hides inherited alias for both external and `self.run()`,
        # while `super().run()` still reaches `Base._plain`.
        ing = _index_case(
            temp_repo,
            "hide_alias",
            _SHADOW_BASE + "class Sub(Base):\n"
            "    run = None\n"
            "    def go(self):\n        return self.run()\n"
            "    def go_super(self):\n        return super().run()\n\n"
            "def use_sub():\n    return Sub().run()\n\n"
            "def use_base():\n    return Base().run()\n",
        )
        calls = _edges(ing, _CALLS)
        assert f"{BASE}._plain" not in _targets(calls, f"{MODULE}.use_sub")
        assert f"{BASE}._plain" not in _targets(calls, f"{SUB}.go")
        assert f"{BASE}._plain" in _targets(calls, f"{MODULE}.use_base")
        assert f"{BASE}._plain" in _targets(calls, f"{SUB}.go_super")

        # Subclass `run = None` hides an inherited `def run`.
        ing = _index_case(
            temp_repo,
            "hide_def",
            "class Base:\n    def run(self):\n        return 1\n\n"
            "class Sub(Base):\n"
            "    run = None\n"
            "    def go(self):\n        return self.run()\n\n"
            "def use_sub():\n    return Sub().run()\n\n"
            "def use_base():\n    return Base().run()\n",
        )
        calls = _edges(ing, _CALLS)
        assert f"{BASE}.run" not in _targets(calls, f"{MODULE}.use_sub")
        assert f"{BASE}.run" not in _targets(calls, f"{SUB}.go")
        assert f"{BASE}.run" in _targets(calls, f"{MODULE}.use_base")

        # Annotation-only `run: object` and conditional `if FLAG: run = None` keep base alias.
        for case_name, sub_body in (
            ("annotation_only", "    other = None\n    run: object\n"),
            ("conditional_none", "    if FLAG:\n        run = None\n"),
        ):
            ing = _index_case(
                temp_repo,
                case_name,
                _SHADOW_BASE + f"class Sub(Base):\n{sub_body}\n"
                "def use_sub():\n    return Sub().run()\n",
            )
            assert f"{BASE}._plain" in _targets(
                _edges(ing, _CALLS), f"{MODULE}.use_sub"
            ), case_name

        # Subclass's own alias resolves to its own target, not Base's.
        ing = _index_case(
            temp_repo,
            "sub_own_alias",
            _SHADOW_BASE + "class Sub(Base):\n"
            "    def _own(self):\n        return 2\n"
            "    run = _own\n\n"
            "def use_sub():\n    return Sub().run()\n",
        )
        sub_calls = _targets(_edges(ing, _CALLS), f"{MODULE}.use_sub")
        assert sub_calls.get(f"{SUB}._own") == cs.EdgeResolution.EXACT
        assert f"{BASE}._plain" not in sub_calls

        # `tidy = staticmethod(tidy)` rewrapping own def keeps the def as target.
        ing = _index_case(
            temp_repo,
            "rewrap_staticmethod",
            "class Dispatcher:\n"
            "    def tidy(value):\n        return value\n"
            "    tidy = staticmethod(tidy)\n\n"
            "def use():\n    return Dispatcher().tidy(1)\n",
        )
        assert f"{CLS}.tidy" in _targets(_edges(ing, _CALLS), f"{MODULE}.use")


# ---------------------------------------------------------------------------
# A def beside an alias of the same name
# ---------------------------------------------------------------------------

_CONDITIONAL_DEF_AFTER_ALIAS = (
    "FLAG = True\n\n"
    "class Dispatcher:\n"
    "    def _impl(self):\n        return 1\n"
    "    run = _impl\n"
    "    if FLAG:\n"
    "        def run(self):\n            return 2\n"
)
_CONDITIONAL_ALIAS_AFTER_DEF = (
    "FLAG = True\n\n"
    "class Dispatcher:\n"
    "    def _impl(self):\n        return 1\n"
    "    def run(self):\n        return 2\n"
    "    if FLAG:\n"
    "        run = _impl\n"
)
_CALLERS = (
    "    def go(self):\n        return self.run()\n\n"
    "def use():\n    return Dispatcher().run()\n"
)


class TestDefinitionBesideAlias:
    def test_conditional_and_unconditional_def_beside_alias(
        self, temp_repo: Path
    ) -> None:
        for case_name, body in (
            ("cond_def_after_alias", _CONDITIONAL_DEF_AFTER_ALIAS),
            ("cond_alias_after_def", _CONDITIONAL_ALIAS_AFTER_DEF),
        ):
            ing = _index_case(temp_repo, case_name, body + _CALLERS)
            calls = _edges(ing, _CALLS)
            for caller in (f"{CLS}.go", f"{MODULE}.use"):
                targets = _targets(calls, caller)
                assert targets.get(f"{CLS}.run") == cs.EdgeResolution.OVERLOAD, (
                    case_name,
                    targets,
                )
                assert targets.get(f"{CLS}._impl") == cs.EdgeResolution.OVERLOAD, (
                    case_name,
                    targets,
                )

        # Unconditional later alias replaces the earlier `def`.
        ing = _index_case(
            temp_repo,
            "later_alias_replaces_def",
            "class Dispatcher:\n"
            "    def run(self):\n        return 2\n"
            "    def _impl(self):\n        return 1\n"
            "    run = _impl\n" + _CALLERS,
        )
        calls = _edges(ing, _CALLS)
        for caller in (f"{CLS}.go", f"{MODULE}.use"):
            targets = _targets(calls, caller)
            assert targets.get(f"{CLS}._impl") == cs.EdgeResolution.EXACT, targets
            assert f"{CLS}.run" not in targets, targets


# ---------------------------------------------------------------------------
# A typed receiver resolves through its type, not the enclosing class's alias
# ---------------------------------------------------------------------------

_HOST = (
    "class Other:\n"
    "    def run(self):\n        return 3\n\n"
    "class Host:\n"
    "    def _own(self):\n        return 4\n"
    "    run = _own\n"
)
HOST = f"{MODULE}.Host"
OTHER = f"{MODULE}.Other"


class TestTypedReceiverBeforeEnclosingAlias:
    def test_rebound_self_vs_plain_self_and_typed_local(self, temp_repo: Path) -> None:
        ing = _index_case(
            temp_repo,
            "host_alias",
            _HOST + "    def rebound(self):\n"
            "        self = Other()\n"
            "        return self.run()\n"
            "    def plain(self):\n"
            "        return self.run()\n"
            "    def typed_local(self):\n"
            "        o: Other = Other()\n"
            "        return o.run()\n",
        )
        calls = _edges(ing, _CALLS)
        rebound = _targets(calls, f"{HOST}.rebound")
        assert f"{OTHER}.run" in rebound
        assert f"{HOST}._own" not in rebound
        plain = _targets(calls, f"{HOST}.plain")
        assert plain.get(f"{HOST}._own") == cs.EdgeResolution.EXACT
        assert f"{OTHER}.run" not in plain
        typed_local = _targets(calls, f"{HOST}.typed_local")
        assert f"{OTHER}.run" in typed_local
        assert f"{HOST}._own" not in typed_local

        # Rebound `self = Other()` also skips a plain `def run` on the enclosing class.
        ing = _index_case(
            temp_repo,
            "host_def",
            "class Other:\n    def run(self):\n        return 3\n\n"
            "class Host:\n"
            "    def run(self):\n        return 4\n"
            "    def go(self):\n"
            "        self = Other()\n"
            "        return self.run()\n",
        )
        go = _targets(_edges(ing, _CALLS), f"{HOST}.go")
        assert f"{OTHER}.run" in go
        assert f"{HOST}.run" not in go


# ---------------------------------------------------------------------------
# Which class binds the name first follows Python's MRO (C3)
# ---------------------------------------------------------------------------

_MRO_CLASSES = (
    "class Grandparent:\n    def run(self):\n        return 1\n\n"
    "class A(Grandparent):\n    pass\n\n"
    "class B:\n    run = None\n\n"
)
GRANDPARENT_RUN = f"{MODULE}.Grandparent.run"


class TestValueLookupFollowsTheMro:
    def test_value_and_def_lookup_follows_c3_mro(self, temp_repo: Path) -> None:
        # C(A, B) -> [C, A, Grandparent, B]; D(B, A) -> [D, B, A, Grandparent].
        ing = _index_case(
            temp_repo,
            "mro_c_and_d",
            _MRO_CLASSES + "class C(A, B):\n"
            "    def go(self):\n        return self.run()\n\n"
            "class D(B, A):\n    pass\n\n"
            "def via_c():\n    return C().run()\n\n"
            "def via_d():\n    return D().run()\n",
        )
        calls = _edges(ing, _CALLS)
        assert GRANDPARENT_RUN in _targets(calls, f"{MODULE}.via_c")
        assert GRANDPARENT_RUN in _targets(calls, f"{MODULE}.C.go")
        assert GRANDPARENT_RUN not in _targets(calls, f"{MODULE}.via_d")

        # C, A, V, B: V's `run = None` hides B's `def run`.
        ing = _index_case(
            temp_repo,
            "mro_deep_value",
            "class V:\n    run = None\n\n"
            "class A(V):\n    pass\n\n"
            "class B:\n    def run(self):\n        return 2\n\n"
            "class C(A, B):\n    pass\n\n"
            "def via_c():\n    return C().run()\n",
        )
        assert f"{MODULE}.B.run" not in _targets(_edges(ing, _CALLS), f"{MODULE}.via_c")


# ---------------------------------------------------------------------------
# Only a rebinding of `self` that runs before the call retypes it
# ---------------------------------------------------------------------------

_SUBHOST = "\nclass SubHost(Host):\n    def run(self):\n        return 5\n"
SUBHOST_RUN = f"{MODULE}.SubHost.run"


class TestReceiverRebindingIsPositional:
    def test_receiver_rebinding_is_positional_across_paths(
        self, temp_repo: Path
    ) -> None:
        # Call before rebinding keeps class alias + subclass targets, excludes Other.
        ing = _index_case(
            temp_repo,
            "before_rebind_alias",
            _HOST + "    def go(self):\n"
            "        result = self.run()\n"
            "        self = Other()\n"
            "        return result\n" + _SUBHOST,
        )
        go = _targets(_edges(ing, _CALLS), f"{HOST}.go")
        assert go.get(f"{HOST}._own") == cs.EdgeResolution.EXACT
        assert SUBHOST_RUN in go
        assert f"{OTHER}.run" not in go

        # Call before rebinding reaches class `def` and subclass override.
        ing = _index_case(
            temp_repo,
            "before_rebind_def",
            "class Other:\n    def run(self):\n        return 3\n\n"
            "class Host:\n"
            "    def run(self):\n        return 4\n"
            "    def go(self):\n"
            "        result = self.run()\n"
            "        self = Other()\n"
            "        return result\n" + _SUBHOST,
        )
        go = _targets(_edges(ing, _CALLS), f"{HOST}.go")
        assert f"{HOST}.run" in go
        assert SUBHOST_RUN in go

        # Partial-path rebinding (loop body or conditional) keeps both targets.
        for case_name, method in (
            (
                "later_in_loop",
                "    def go(self, items):\n"
                "        for _ in items:\n"
                "            self.run()\n"
                "            self = Other()\n",
            ),
            (
                "conditional_before",
                "    def go(self, flag):\n"
                "        if flag:\n"
                "            self = Other()\n"
                "        return self.run()\n",
            ),
        ):
            ing = _index_case(temp_repo, case_name, _HOST + method)
            go = _targets(_edges(ing, _CALLS), f"{HOST}.go")
            assert f"{HOST}._own" in go, (case_name, go)
            assert f"{OTHER}.run" in go, (case_name, go)

        # Unconditional rebinding in enclosing block retypes nested call alone.
        ing = _index_case(
            temp_repo,
            "enclosing_rebind",
            _HOST + "    def go(self, items):\n"
            "        self = Other()\n"
            "        for _ in items:\n"
            "            if items:\n"
            "                self.run()\n" + _SUBHOST,
        )
        go = _targets(_edges(ing, _CALLS), f"{HOST}.go")
        assert f"{OTHER}.run" in go
        assert f"{HOST}._own" not in go
        assert SUBHOST_RUN not in go


# ---------------------------------------------------------------------------
# A value the class binds ends the lookup even when no base binds the name
# ---------------------------------------------------------------------------

_VALUE_OVER_MODULE_FUNCTION = (
    "def execute():\n    return 0\n\nclass Base:\n    pass\n\n"
)
MODULE_EXECUTE = f"{MODULE}.execute"


class TestValueBindingEndsTheLookup:
    def test_value_binding_stops_module_fallback_without_breaking_bare_or_base_calls(
        self, temp_repo: Path
    ) -> None:
        # `execute = None` on Sub (with or without Base) stops `self.execute()` from
        # reaching module `execute`, while bare `execute()` still reaches it.
        for case_name, bases in (("no_base", ""), ("with_base", "(Base)")):
            ing = _index_case(
                temp_repo,
                case_name,
                _VALUE_OVER_MODULE_FUNCTION + f"class Sub{bases}:\n"
                "    execute = None\n"
                "    def use(self):\n        return self.execute()\n"
                "    def use_bare(self):\n        return execute()\n",
            )
            calls = _edges(ing, _CALLS)
            assert MODULE_EXECUTE not in _targets(calls, f"{SUB}.use"), case_name
            assert MODULE_EXECUTE in _targets(calls, f"{SUB}.use_bare"), case_name

        # Inherited `Mid.execute = None` also stops module fallback.
        ing = _index_case(
            temp_repo,
            "inherited_value",
            _VALUE_OVER_MODULE_FUNCTION + "class Mid(Base):\n    execute = None\n\n"
            "class Sub(Mid):\n"
            "    def use(self):\n        return self.execute()\n",
        )
        assert MODULE_EXECUTE not in _targets(_edges(ing, _CALLS), f"{SUB}.use")

        # Without a value binding, base `Mid.execute` def still resolves.
        ing = _index_case(
            temp_repo,
            "base_def",
            _VALUE_OVER_MODULE_FUNCTION
            + "class Mid(Base):\n    def execute(self):\n        return 1\n\n"
            "class Sub(Mid):\n"
            "    def use(self):\n        return self.execute()\n",
        )
        assert f"{MODULE}.Mid.execute" in _targets(_edges(ing, _CALLS), f"{SUB}.use")


# ---------------------------------------------------------------------------
# An inherited alias follows the C3 MRO even when no class binds a value
# ---------------------------------------------------------------------------

_ALIAS_BASE = (
    "class Base:\n    def _base_impl(self):\n        return 1\n    run = _base_impl\n\n"
)
_DEF_BASE = "class Base:\n    def run(self):\n        return 1\n\n"
_ALIAS_B = "class B:\n    def _b_impl(self):\n        return 2\n    run = _b_impl\n\n"
_DEF_B = "class B:\n    def run(self):\n        return 2\n\n"
_DIAMOND_TAIL = (
    "class A(Base):\n    pass\n\n"
    "class C(A, B):\n"
    "    def go(self):\n        return self.run()\n\n"
    "def via_c():\n    return C().run()\n"
)


class TestInheritedAliasFollowsTheMro:
    def test_inherited_alias_and_def_follow_c3_mro(self, temp_repo: Path) -> None:
        for case_name, base, b, wanted, unwanted in (
            ("alias_alias", _ALIAS_BASE, _ALIAS_B, "Base._base_impl", "B._b_impl"),
            ("alias_def", _ALIAS_BASE, _DEF_B, "Base._base_impl", "B.run"),
            ("def_alias", _DEF_BASE, _ALIAS_B, "Base.run", "B._b_impl"),
        ):
            ing = _index_case(temp_repo, case_name, base + b + _DIAMOND_TAIL)
            calls = _edges(ing, _CALLS)
            for caller in (f"{MODULE}.via_c", f"{MODULE}.C.go"):
                targets = _targets(calls, caller)
                assert f"{MODULE}.{wanted}" in targets, (case_name, caller, targets)
                assert f"{MODULE}.{unwanted}" not in targets, (
                    case_name,
                    caller,
                    targets,
                )

        # Swapped bases `D(B, A)` put B's alias ahead of Base's in the MRO.
        ing = _index_case(
            temp_repo,
            "swapped_bases",
            _ALIAS_BASE + _ALIAS_B + "class A(Base):\n    pass\n\n"
            "class D(B, A):\n    pass\n\n"
            "def via_d():\n    return D().run()\n",
        )
        via_d = _targets(_edges(ing, _CALLS), f"{MODULE}.via_d")
        assert f"{MODULE}.B._b_impl" in via_d
        assert f"{MODULE}.Base._base_impl" not in via_d
