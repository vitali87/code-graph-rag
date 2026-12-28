"""Name resolution retains the choices available at the original site."""

from pathlib import Path

from codebase_rag.tests.test_database_schema import _build, _db

_MODEL = """class Invoice:
    def release(self):
        return 1
    def show(self):
        return 2

class Receipt:
    def show(self):
        return 3

class Ticket:
    def show(self):
        return 4
"""
_SOURCES = {
    "models.py": _MODEL,
    "caller.py": """from models import Invoice

def consume(value):
    value.release()
    Invoice().release()
    value.release()

class View:
    def draw(self):
        self.show()
        self.show()
""",
}
_QUERY = """
MATCH (caller)-[r:CALLS]->(target)
RETURN caller.name AS caller,target.qualified_name AS target,r.line AS line,
       r.resolution AS resolution,r.candidates AS candidates,r.heuristic_kind AS heuristic_kind
ORDER BY line,target
"""


def test_counts_survive_a_cache_hit_and_do_not_leak_onto_exact_sites(
    tmp_path: Path,
) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", _SOURCES)
        rows = db.fetch_all(_QUERY)
        assert [(r["line"], r["target"], r["resolution"]) for r in rows] == [
            (4, "app.models.Invoice.release", "heuristic"),
            (5, "app.models.Invoice.release", "exact"),
            (6, "app.models.Invoice.release", "heuristic"),
            (10, "app.models.Invoice.show", "heuristic"),
            (11, "app.models.Invoice.show", "heuristic"),
        ]
        assert [(r["candidates"], r["heuristic_kind"]) for r in rows] == [
            (1, "unique_name"),
            (None, None),
            (1, "unique_name"),
            (3, "ranked"),
            (3, "ranked"),
        ]


def test_javascript_member_uses_eligible_methods(tmp_path: Path) -> None:
    source = """class Job { run() {} }
function run() {}
function use(x) { x.run() }
"""
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", {"m.js": source})
        rows = db.fetch_all(_QUERY)
        assert [(r["target"], r["candidates"], r["heuristic_kind"]) for r in rows] == [
            ("app.m.Job.run", 1, "unique_name")
        ]


def test_one_constructor_imported_from_a_scala_companion_is_still_a_wildcard(
    tmp_path: Path,
) -> None:
    files = {
        "Event.scala": """package app
sealed trait Event
object Event {
  case class Message(text: String) extends Event
}
""",
        "Runner.scala": """package app
import Event._
object Runner {
  def emit(): Event = Message("ready")
}
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", files)
        (row,) = db.fetch_all(_QUERY.replace(":CALLS", ":INSTANTIATES"))
        assert row["target"] == "app.Event.Event$.Message"
        assert row["resolution"] == "heuristic"
        assert row["heuristic_kind"] == "wildcard_import"
        assert row["candidates"] is None


def test_sql_fan_out_counts_all_targets_without_naming_a_winner(tmp_path: Path) -> None:
    from codebase_rag.tests.test_sql_routine_calls import _caller, _routine

    sql = {
        "b.sql": _routine("billing.fee"),
        "caller.sql": _caller("fee"),
        "a.sql": _routine("audit.fee"),
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", sql)
        rows = db.fetch_all(_QUERY)
        assert [(r["target"], r["candidates"], r["heuristic_kind"]) for r in rows] == [
            ("app.a.audit.fee", 2, "schema_fan_out"),
            ("app.b.billing.fee", 2, "schema_fan_out"),
        ]


def test_unimported_lean_name_lacks_scope_evidence(tmp_path: Path) -> None:
    files = {
        "A.lean": "def twice (x : Nat) := x + x\n",
        "Main.lean": "def use := twice 3\n",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", files)
        (row,) = db.fetch_all(_QUERY)
        assert row["heuristic_kind"] == "unimported"
        assert row["candidates"] is None


def test_csharp_unproved_overload_is_not_a_unique_name(tmp_path: Path) -> None:
    source = """class Worker : External { public void Send(string s) {} }
class Runner { public void Run(Worker w) { w.Send(); } }
"""
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", {"Worker.cs": source})
        (row,) = db.fetch_all(_QUERY)
        assert row["heuristic_kind"] == "overload_fallback"
        assert row["candidates"] is None


def test_a_callback_of_a_comprehension_item_is_not_the_module_instance(
    tmp_path: Path,
) -> None:
    source = """class Env:
    def send(self): pass
env = Env()
def register(callback): pass
def start(items):
    register(env.send)
    [register(env.send) for env in items]
    run = lambda env: register(env.send)
    [register(env.send) for item in items]
"""
    query = """
MATCH ({name:'start'})-[r:REFERENCES]->({name:'send'})
RETURN r.line AS line,r.resolution AS resolution ORDER BY line
"""
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", {"main.py": source})
        rows = db.fetch_all(query)
    assert [r["line"] for r in rows if r["resolution"] == "exact"] == [6, 9], rows
