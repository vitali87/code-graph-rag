# Untyped Python parameters were typed by fuzzy class-name matching (issue
# #2608): suffix and substring scores against every class in scope typed
# `self` as an imported `F` ("self".endswith("f")) and `cls` as `S`, so every
# `self.m()` / `cls.m()` in the module lost its CALLS edge, and `data` became
# class `A`, binding `data.count()` EXACTLY to `A.count`. The receiver is the
# enclosing class, never a name match; any other parameter is typed only when
# its whole name spells a class of three letters or more, and a call through
# such a guess is `heuristic`.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater

_ISSUE_EXPRESSIONS = """\
class A:
    def count(self, x): return 1
class S:
    def run(self): return 2
class Payload:
    def encode(self): return b""
"""

_ISSUE_QUERY = """\
from pkg.expressions import A, S, Payload

class Service:
    def _helper(self):
        return 0

    def handle(self, data, payload):
        payload.encode()
        return self._helper() + data.count(1)

    @classmethod
    def build(cls, args):
        return cls.make() + len(args)

    @classmethod
    def make(cls):
        return 1
"""

Edges = dict[tuple[str, str], set[str]]


def _index(
    repo: Path,
    mock: MagicMock,
    expressions: str,
    query: str,
    rels: tuple[str, ...] = ("CALLS",),
) -> Edges:
    pkg = repo / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "expressions.py").write_text(expressions)
    (pkg / "query.py").write_text(query)
    create_and_run_updater(repo, mock)
    found: Edges = {}
    for c in mock.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) not in rels:
            continue
        props = c.kwargs.get("properties") or {}
        caller = str(c.args[0][2]).split(".pkg.", 1)[-1]
        callee = str(c.args[2][2]).split(".pkg.", 1)[-1]
        found.setdefault((caller, callee), set()).add(str(props.get(cs.KEY_RESOLUTION)))
    return found


def _one_class(name: str) -> str:
    return f"class {name}:\n    def __init__(self): pass\n    def go(self): return 1\n"


def _receiver_query(imported: str) -> str:
    return (
        f"from pkg.expressions import {imported}\n\n"
        "class QuerySet:\n"
        "    def _chain(self):\n        return 0\n\n"
        "    def filter(self):\n        return self._chain()\n\n"
        "    @classmethod\n"
        "    def create(cls):\n        return cls()\n\n"
        "    @classmethod\n"
        "    def build(cls):\n        return cls.make()\n\n"
        "    @classmethod\n"
        "    def make(cls):\n        return 1\n"
    )


class TestIssueRepro:
    def test_issue_repro_self_cls_short_class_and_heuristic_payload(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        calls = _index(temp_repo, mock_ingestor, _ISSUE_EXPRESSIONS, _ISSUE_QUERY)
        assert ("query.Service.handle", "query.Service._helper") in calls
        assert ("query.Service.build", "query.Service.make") in calls
        assert cs.EdgeResolution.EXACT not in calls.get(
            ("query.Service.handle", "expressions.A.count"), set()
        )
        assert calls[("query.Service.handle", "expressions.Payload.encode")] == {
            cs.EdgeResolution.HEURISTIC
        }


class TestReceiverIsNeverTypedByName:
    def test_self_and_cls_survive_look_alike_imports_and_inherit(
        self, tmp_path: Path
    ) -> None:
        for imported in ("F", "S", "Elf", "C"):
            repo = tmp_path / f"recv_{imported}"
            repo.mkdir()
            edges = _index(
                repo,
                MagicMock(),
                _one_class(imported),
                _receiver_query(imported),
                ("INSTANTIATES", "CALLS"),
            )
            assert ("query.QuerySet.filter", "query.QuerySet._chain") in edges, imported
            assert ("query.QuerySet.build", "query.QuerySet.make") in edges, imported
            assert not any(
                callee.startswith(f"expressions.{imported}")
                for caller, callee in edges
                if caller == "query.QuerySet.create"
            ), imported

        repo_inh = tmp_path / "recv_inh"
        repo_inh.mkdir()
        query = (
            "from pkg.expressions import F\n\n"
            "class Base:\n    def inherited(self):\n        return 1\n\n"
            "class Child(Base):\n"
            "    def own(self):\n        return 0\n\n"
            "    def run(self):\n        return self.own() + self.inherited()\n"
        )
        calls = _index(repo_inh, MagicMock(), _one_class("F"), query)
        assert ("query.Child.run", "query.Child.own") in calls
        assert ("query.Child.run", "query.Base.inherited") in calls


class TestNameGuessIsStrict:
    def test_suffix_and_short_names_never_match_while_snake_case_guesses_heuristically(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "strict"
        repo.mkdir()
        expressions = (
            "class A:\n    def count(self, x): return 1\n"
            "class AppUser:\n    def greet(self): return 1\n"
            "class UserRepo:\n    def load(self): return 1\n"
        )
        query = (
            "from pkg.expressions import A, AppUser, UserRepo\n\n"
            "class Cache:\n    def load(self):\n        return 2\n\n"
            "def welcome(user):\n    return user.greet()\n\n"
            "def tally(a):\n    return a.count(1)\n\n"
            "def fetch(user_repo):\n    return user_repo.load()\n"
        )
        calls = _index(repo, MagicMock(), expressions, query)
        assert cs.EdgeResolution.EXACT not in calls.get(
            ("query.welcome", "expressions.AppUser.greet"), set()
        )
        assert cs.EdgeResolution.EXACT not in calls.get(
            ("query.tally", "expressions.A.count"), set()
        )
        assert calls.get(("query.fetch", "expressions.UserRepo.load")) == {
            cs.EdgeResolution.HEURISTIC
        }
        assert ("query.fetch", "query.Cache.load") not in calls

    def test_rebinding_to_unknown_value_never_binds_exactly(
        self, tmp_path: Path
    ) -> None:
        expressions = "class Payload:\n    def encode(self): return 1\n"
        rebindings = (
            ("assign", "    payload = unknown_factory()\n"),
            ("for_target", "    for payload in unknown_factory():\n        pass\n"),
            ("with_target", "    with unknown_factory() as payload:\n        pass\n"),
        )
        for name, rebinding in rebindings:
            repo = tmp_path / name
            repo.mkdir()
            query = (
                "from pkg.expressions import Payload\n"
                "from vendor import unknown_factory\n\n"
                f"def send(payload):\n{rebinding}    return payload.encode()\n"
            )
            calls = _index(repo, MagicMock(), expressions, query)
            assert cs.EdgeResolution.EXACT not in calls.get(
                ("query.send", "expressions.Payload.encode"), set()
            ), name


class TestTypedReceiversUnchanged:
    def test_annotated_constructed_and_default_receivers_bind_as_expected(
        self, temp_repo: Path, mock_ingestor: MagicMock
    ) -> None:
        expressions = (
            "class Widget:\n    def render(self): return 1\n"
            "class F:\n    def go(self): return 1\n"
        )
        query = (
            "from pkg.expressions import Widget, F\n\n"
            "def draw_ann(x: Widget, widget: F):\n"
            "    return x.render() + widget.go()\n\n"
            "def draw_ctor(widget):\n"
            "    widget = Widget()\n"
            "    return widget.render()\n\n"
            "def draw_default(w=Widget()):\n"
            "    return w.render()\n"
        )
        calls = _index(temp_repo, mock_ingestor, expressions, query)
        assert calls[("query.draw_ann", "expressions.Widget.render")] == {
            cs.EdgeResolution.EXACT
        }
        assert calls[("query.draw_ann", "expressions.F.go")] == {
            cs.EdgeResolution.EXACT
        }
        assert calls[("query.draw_ctor", "expressions.Widget.render")] == {
            cs.EdgeResolution.EXACT
        }
        assert ("query.draw_default", "expressions.Widget.render") in calls
