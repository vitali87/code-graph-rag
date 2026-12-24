"""An inherited Self return names the class at the call site (#3099)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.test_rename_op import _index, _write

BASE = """import typing
import typing_extensions
from typing import Self

class Query:
    @classmethod
    def new(cls) -> Self: return cls()
    @classmethod
    def build(cls): return cls()
    def where(self, text) -> "Self": return self
    def limit(self, n): return self
    def extra(self) -> typing_extensions.Self: return self
    def more(self) -> typing.Self: return self
    def reset(self) -> "Query": return Query()
    def plain(self): return Query()
    def run(self): return "base"

class Intermediate(Query): pass

class Users(Intermediate):
    def active(self) -> Self: return self
    def run(self): return "users"

class Orders(Query):
    def active(self) -> Self: return self
    def run(self): return "orders"
"""

USE = """from app.base import Users as UserQuery, Orders

def via_new():
    q = UserQuery.new()
    return q.run()

def via_build():
    q = UserQuery.build()
    return q.run()

def via_where():
    q = UserQuery().where("x")
    return q.run()

def via_limit():
    q = UserQuery().limit(2)
    return q.run()

def chained():
    return UserQuery().where("x").active().run()

def qualified():
    return Orders().more().extra().run()

def reused():
    u = UserQuery()
    q = u.limit(2)
    return q.run(), Orders().limit(1).run()

def fixed():
    return UserQuery().reset().run(), Orders().plain().run()
"""


def _calls(root: Path) -> set[tuple[str, str, str]]:
    graph = _index(root, MagicMock())
    return {
        (src.rsplit(".", 1)[-1], ".".join(dst.split(".")[-2:]), p["resolution"])
        for src, rel, dst, p in graph.edges
        if rel == "CALLS"
    }


def test_python_receiver_and_declaring_class_are_distinct(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(root, "app/__init__.py", "")
    _write(root, "app/base.py", BASE)
    _write(root, "app/use.py", USE)
    calls = _calls(root)
    assert {
        (caller, target, resolution)
        for caller, target, resolution in calls
        if target.endswith(".run")
    } == {
        (caller, f"{owner}.run", "exact")
        for caller, owner in (
            ("via_new", "Users"),
            ("via_build", "Users"),
            ("via_where", "Users"),
            ("via_limit", "Users"),
            ("chained", "Users"),
            ("qualified", "Orders"),
            ("reused", "Users"),
            ("reused", "Orders"),
            ("fixed", "Query"),
        )
    }
    assert {
        ("via_new", "Query.new", "exact"),
        ("via_build", "Query.build", "exact"),
        ("chained", "Query.where", "exact"),
        ("chained", "Users.active", "exact"),
        ("qualified", "Query.more", "exact"),
        ("qualified", "Query.extra", "exact"),
    } <= calls


def test_inherited_typescript_this_uses_the_concrete_receiver(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(
        root,
        "query.ts",
        """class Query {
    where(text: string): this { return this; }
    limit(n: number) { return this; }
    run() { return "base"; }
}
class Users extends Query { run() { return "users"; } }
class Orders extends Query { run() { return "orders"; } }
export function user() { return new Users().where("x").limit(1).run(); }
export function order() { const q = new Orders().limit(2); return q.run(); }
""",
    )
    assert {row for row in _calls(root) if row[1].endswith(".run")} == {
        ("user", "Users.run", "exact"),
        ("order", "Orders.run", "exact"),
    }
