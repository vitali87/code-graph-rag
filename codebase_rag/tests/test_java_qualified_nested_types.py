"""Cross-file Java member types and same-spelled value receivers (#3123)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_FILES = {
    "api/Input.java": """package api;
public class Input {
    public static class Tok {
        public static Tok of(String value) { return new Tok(); }
        public int length() { return 1; }
        public static class Point {
            public int length() { return 2; }
            public static int code() { return 4; }
        }
    }
    public enum Kind { FIRST; public int code() { return 3; } }
}
""",
    "api/Holder.java": """package api;
public class Holder {
    public Input.Tok token;
    public int size(Input.Tok t) { return t.length(); }
}
""",
    "consumer/Printer.java": """package consumer;
import api.Input;
import api.Input.Tok;
import api.Holder;
class Printer {
    Input.Tok first;
    int importedLevel() { return Tok.Point.code(); }
    int qualifiedLevel() { return Input.Tok.Point.code(); }
    int constant() { return Input.Kind.FIRST.code(); }
    int imported(Tok t) { return t.length(); }
    int local() { Input.Tok t = new Input.Tok(); return t.length(); }
    int field() { return first.length(); }
    int factory() { return Input.Tok.of("x").length(); }
    int level(Input.Tok.Point p) { return p.length(); }
    int kind(Input.Kind k) { return k.code(); }
    int qualified(api.Input.Tok t) { return t.length(); }
    int viaHolder(Holder h) { return h.token.length(); }
}
""",
    "consumer/Values.java": """package consumer;
import api.Input;
class Meter { int length() { return 7; } }
class Receiver { Meter Tok; }
class Values {
    int shadow(Receiver Input) { return Input.Tok.length(); }
    static class Outer {
        static class Inner { static int length() { return 8; } }
        static Meter Inner = new Meter();
    }
    int field() { return Outer.Inner.length(); }
}
""",
}


@pytest.mark.parametrize(
    ("caller", "targets"),
    [
        ("api.Holder.Holder.size", {"api.Input.Input.Tok.length()"}),
        ("consumer.Printer.Printer.imported", {"api.Input.Input.Tok.length()"}),
        ("consumer.Printer.Printer.local", {"api.Input.Input.Tok.length()"}),
        ("consumer.Printer.Printer.field", {"api.Input.Input.Tok.length()"}),
        (
            "consumer.Printer.Printer.factory",
            {"api.Input.Input.Tok.of(String)", "api.Input.Input.Tok.length()"},
        ),
        (
            "consumer.Printer.Printer.importedLevel",
            {"api.Input.Input.Tok.Point.code()"},
        ),
        (
            "consumer.Printer.Printer.qualifiedLevel",
            {"api.Input.Input.Tok.Point.code()"},
        ),
        ("consumer.Printer.Printer.constant", {"api.Input.Input.Kind.code()"}),
        ("consumer.Printer.Printer.level", {"api.Input.Input.Tok.Point.length()"}),
        ("consumer.Printer.Printer.kind", {"api.Input.Input.Kind.code()"}),
        ("consumer.Printer.Printer.qualified", {"api.Input.Input.Tok.length()"}),
        ("consumer.Printer.Printer.viaHolder", {"api.Input.Input.Tok.length()"}),
        ("consumer.Values.Values.shadow", {"consumer.Values.Meter.length()"}),
        ("consumer.Values.Values.field", {"consumer.Values.Meter.length()"}),
    ],
)
def test_nested_type_or_field(temp_repo: Path, caller: str, targets: set[str]) -> None:
    for filename, source in _FILES.items():
        dest = temp_repo / "src/main/java" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(temp_repo, mock, skip_if_missing="java")
    prefix = f"{temp_repo.name}.src.main.java."
    calls = set()
    for edge in get_relationships(mock, cs.RelationshipType.CALLS):
        if not edge.args[0][2].startswith(f"{prefix}{caller}("):
            continue
        target = edge.args[2][2].removeprefix(prefix)
        if target.endswith((".length()", ".code()", ".of(String)")):
            props = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
            calls.add((target, props[cs.KEY_RESOLUTION]))
    assert calls == {(target, "exact") for target in targets}


def test_a_member_type_comes_ahead_of_an_imported_namesake(temp_repo: Path) -> None:
    files = {
        "api/Outer.java": """package api;
public class Outer { public static class Inner { public void run() {} } }
""",
        "api/Step.java": "package api; public class Step { public void end() {} }\n",
        "app/App.java": """package app;
import api.Outer;
import api.Step;
public class App {
  static class Outer { static class Inner { void run() {} } }
  static class Step { Step next() { return this; } void end() {} }
  Outer.Inner held;
  void param(Outer.Inner x) { x.run(); }
  void local() { Outer.Inner y = null; y.run(); }
  void field() { held.run(); }
  void loop(java.util.List<Outer.Inner> xs) { for (Outer.Inner z : xs) z.run(); }
  void chain(App.Step s) { s.next().end(); }
}
""",
    }
    for filename, source in files.items():
        dest = temp_repo / filename
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(temp_repo, mock, skip_if_missing="java")
    app = f"{temp_repo.name}.app.App.App"
    calls = {
        (edge.args[0][2].removeprefix(f"{app}.").split("(")[0], edge.args[2][2])
        for edge in get_relationships(mock, cs.RelationshipType.CALLS)
    }
    run = f"{app}.Outer.Inner.run()"
    assert calls == {
        ("param", run),
        ("local", run),
        ("field", run),
        ("loop", run),
        ("chain", f"{app}.Step.next()"),
        ("chain", f"{app}.Step.end()"),
    }
