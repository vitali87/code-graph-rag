"""A bare Java call means a method of a class around it, never of any other
class in the file (#4368)."""

from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_PROJECT = "bare_calls"
_FILES = {
    "u/Use.java": """package u;
import java.util.ArrayList;
class Cursor {
    int count() { return -1; }
    int size() { return -1; }
    int start() { return -1; }
    int end() { return -1; }
    static int stat() { return -1; }
}
public class Use {
    class Inner {
        int total() { return count(); }
    }
    int count() { return 2; }
}
class Names extends ArrayList<String> {
    boolean none() { return size() == 0; }
    Runnable later() {
        return new Runnable() { public void run() { size(); } };
    }
    int missing() { return stat(); }
}
record Range(int start, int end) {
    int length() { return end() - start(); }
}
""",
    "u/Anon.java": """package u;
class Decoy {
    int own() { return -1; }
    int based() { return -1; }
    int local() { return -1; }
}
abstract class Base {
    int based() { return 1; }
    abstract Object go();
}
public class Anon {
    int own() { return 0; }
    int outer() { return 1; }
    Runnable direct() {
        return new Runnable() {
            int own() { return 2; }
            public void run() { own(); outer(); }
        };
    }
    Object nested() {
        return new Base() {
            int own() { return 2; }
            Object go() {
                return new Runnable() { public void run() { own(); based(); } };
            }
        };
    }
    int inMethod() {
        class First {
            int local() { return 3; }
            int second() {
                class Second { int use() { return local() + outer(); } }
                return new Second().use();
            }
        }
        return new First().second();
    }
}
""",
    "u/Supers.java": """package u;
import java.util.AbstractList;
class Other {
    int base() { return -1; }
    int mid() { return -1; }
}
interface Root { default int base() { return 1; } int size(); }
interface Mid extends Root { default int mid() { return base(); } }
enum Level implements Mid {
    LOW;
    public int size() { return 0; }
    int level() { return mid() + base(); }
}
record Point(int size) implements Mid {
    int point() { return mid() + base(); }
}
abstract class Parent implements Mid {}
abstract class Child extends Parent {
    int child() { return mid() + base(); }
}
abstract class Listed extends AbstractList<String> implements Mid {
    int listed() { return size(); }
}
""",
    # A compact source file declares its methods in no class.
    "Main.java": """int twice(int x) { return x * 2; }
class Box { int boxed() { return twice(3); } }
void main() { twice(1); }
""",
}


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, set[str]]:
    repo = tmp_path_factory.mktemp("bare") / _PROJECT
    for name, source in _FILES.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    ingestor = MagicMock()
    create_and_run_updater(repo, ingestor, skip_if_missing="java")
    found: dict[str, set[str]] = {}
    for call in get_relationships(ingestor, "CALLS"):
        caller, callee = (
            call.args[end][2].removeprefix(f"{_PROJECT}.") for end in (0, 2)
        )
        found.setdefault(caller, set()).add(callee)
    return found


@pytest.mark.parametrize(
    ("caller", "callees"),
    [
        pytest.param("u.Use.Use.Inner.total()", {"u.Use.Use.count()"}, id="outer"),
        pytest.param("u.Use.Names.none()", set(), id="library-superclass"),
        pytest.param("u.Use.Names.later.run", set(), id="around-anonymous"),
        pytest.param("u.Use.Names.missing()", set(), id="other-class-static"),
        pytest.param("u.Use.Range.length()", set(), id="record-accessors"),
        pytest.param(
            "u.Anon.Anon.direct.run",
            {"u.Anon.Anon.direct.own", "u.Anon.Anon.outer()"},
            id="anonymous-own",
        ),
        pytest.param(
            "u.Anon.Anon.nested.go.run",
            {"u.Anon.Anon.nested.own", "u.Anon.Base.based()"},
            id="anonymous-in-anonymous",
        ),
        pytest.param(
            "u.Anon.Anon.inMethod.First.second.Second.use()",
            {"u.Anon.Anon.inMethod.First.local()", "u.Anon.Anon.outer()"},
            id="local-in-local",
        ),
        pytest.param(
            "u.Supers.Mid.mid()", {"u.Supers.Root.base()"}, id="superinterface"
        ),
        pytest.param(
            "u.Supers.Level.level()",
            {"u.Supers.Mid.mid()", "u.Supers.Root.base()"},
            id="enum-interfaces",
        ),
        pytest.param(
            "u.Supers.Point.point()",
            {"u.Supers.Mid.mid()", "u.Supers.Root.base()"},
            id="record-interfaces",
        ),
        pytest.param(
            "u.Supers.Child.child()",
            {"u.Supers.Mid.mid()", "u.Supers.Root.base()"},
            id="superclass-interfaces",
        ),
        pytest.param("u.Supers.Listed.listed()", set(), id="library-superclass-wins"),
        pytest.param("Main.Box.boxed()", {"Main.twice"}, id="compact-file-class"),
        pytest.param("Main.main", {"Main.twice"}, id="compact-file"),
    ],
)
def test_a_bare_call_links_to_a_class_around_it(
    calls: dict[str, set[str]], caller: str, callees: set[str]
) -> None:
    assert calls.get(caller, set()) == callees
