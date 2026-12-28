"""A Java call on a construction resolves on the constructed type (#3283).

`new Maker().make()` named no variable, so the default frontend sent it down
the unqualified `this.make()` path: inside a class declaring its own `make()`
it bound `exact` to that one, a fake self-call, and otherwise it got no edge,
so a chain built on it (`new Maker().make().go()`, the builder idiom
`new GsonBuilder().setPrettyPrinting().create()`) lost every step. Here the
constructed classes live in another package than their callers.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_J = "src/main/java/"
_FILES = {
    _J + "web/Request.java": """package web;
public class Request {
    public static Builder builder() { return new Builder(); }
    public static class Builder {
        public Builder url(String u) { return this; }
        public Builder header(String key, String value) { return this; }
        public Request build() { return new Request(); }
    }
    public String url() { return ""; }
}
""",
    _J + "app/Client.java": """package app;
import web.Request;
public class Client {
    public String fetch() {
        return Request.builder().url("x").header("a", "b").build().url();
    }
}
""",
    _J + "other/Maker.java": (
        "package other;\n\npublic class Maker {\n"
        "    public Thing make() {\n        return new Thing();\n    }\n}\n"
    ),
    _J + "other/Thing.java": (
        "package other;\n\npublic class Thing {\n    public void go() {}\n}\n"
    ),
    _J + "other/Builder.java": (
        "package other;\n\npublic class Builder {\n"
        "    public Builder pretty() {\n        return this;\n    }\n\n"
        "    public Printer build() {\n        return new Printer();\n    }\n}\n"
    ),
    _J + "other/Printer.java": (
        "package other;\n\npublic class Printer {\n    public void write() {}\n}\n"
    ),
    # Declares its own `make()`: `new Maker().make()` is never `this.make()`.
    _J + "app/Own.java": (
        "package app;\n\nimport other.Maker;\n\npublic class Own {\n"
        "    Object make() {\n        return null;\n    }\n\n"
        "    void run() {\n        new Maker().make();\n    }\n}\n"
    ),
    _J + "app/Chain.java": (
        "package app;\n\nimport other.Maker;\n\npublic class Chain {\n"
        "    void run() {\n        new Maker().make().go();\n    }\n}\n"
    ),
    _J + "app/Init.java": (
        "package app;\n\nimport other.Builder;\nimport other.Printer;\n\n"
        "public class Init {\n    void run() {\n"
        "        Printer p = new Builder().pretty().build();\n"
        "        p.write();\n    }\n}\n"
    ),
    # `outer.new Inner()` creates the member type of `outer`'s class, never
    # the `other.Inner` this file imports (JLS 15.9.1).
    _J + "other/Inner.java": (
        "package other;\n\npublic class Inner {\n    public void m() {}\n}\n"
    ),
    _J + "app/Outer.java": (
        "package app;\n\npublic class Outer {\n"
        "    public class Inner {\n        public void m() {}\n    }\n\n"
        "    void self() {\n        this.new Inner().m();\n    }\n}\n"
    ),
    _J + "app/Qualified.java": (
        "package app;\n\nimport other.Inner;\n\npublic class Qualified {\n"
        "    void run(Outer outer) {\n        outer.new Inner().m();\n    }\n\n"
        "    void untyped() {\n        make().new Inner().m();\n    }\n\n"
        "    Object make() {\n        return null;\n    }\n}\n"
    ),
    # Negative: a construction of a type the project does not declare.
    _J + "app/Outside.java": (
        "package app;\n\npublic class Outside {\n"
        "    Object make() {\n        return null;\n    }\n\n"
        "    void run() {\n        new java.util.ArrayList<String>().size();\n"
        '        new StringBuilder().append("a").toString();\n    }\n}\n'
    ),
}


def _short(qn: str) -> str:
    return qn.split("java.", 1)[1] if "java." in qn else qn


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, set[tuple[str, str]]]:
    root = tmp_path_factory.mktemp("jctorchain")
    for rel, text in _FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock)
    out: dict[str, set[tuple[str, str]]] = {}
    for c in get_relationships(mock, cs.RelationshipType.CALLS.value):
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        out.setdefault(_short(str(c.args[0][2])), set()).add(
            (_short(str(c.args[2][2])), str(props.get(cs.KEY_RESOLUTION)))
        )
    return out


_EXACT = cs.EdgeResolution.EXACT


def test_construction_receiver_chains_and_outside_type_negative(
    calls: dict[str, set[tuple[str, str]]],
) -> None:
    for caller, expected in (
        ("app.Own.Own.run()", {("other.Maker.Maker.make()", _EXACT)}),
        (
            "app.Chain.Chain.run()",
            {("other.Maker.Maker.make()", _EXACT), ("other.Thing.Thing.go()", _EXACT)},
        ),
        (
            "app.Init.Init.run()",
            {
                ("other.Builder.Builder.pretty()", _EXACT),
                ("other.Builder.Builder.build()", _EXACT),
                ("other.Printer.Printer.write()", _EXACT),
            },
        ),
    ):
        assert calls.get(caller, set()) == expected, (caller, calls.get(caller))

    # Negative: JDK construction never binds an own same-named method.
    assert not {
        callee for callee, _ in calls.get("app.Outside.Outside.run()", set())
    } & {"app.Outside.Outside.make()"}


def test_qualified_construction_receiver_and_untyped_negative(
    calls: dict[str, set[tuple[str, str]]],
) -> None:
    for caller in ("app.Qualified.Qualified.run(Outer)", "app.Outer.Outer.self()"):
        assert calls.get(caller, set()) == {("app.Outer.Outer.Inner.m()", _EXACT)}, (
            caller,
            calls.get(caller),
        )

    # Negative: untyped enclosing receiver never binds imported other.Inner.
    assert "other.Inner.Inner.m()" not in {
        callee for callee, _ in calls.get("app.Qualified.Qualified.untyped()", set())
    }


def test_returns_from_nested_builder_methods_keep_the_chain(
    calls: dict[str, set[tuple[str, str]]],
) -> None:
    assert calls.get("app.Client.Client.fetch()") == {
        ("web.Request.Request.builder()", _EXACT),
        ("web.Request.Request.Builder.url(String)", _EXACT),
        ("web.Request.Request.Builder.header(String,String)", _EXACT),
        ("web.Request.Request.Builder.build()", _EXACT),
        ("web.Request.Request.url()", _EXACT),
    }
