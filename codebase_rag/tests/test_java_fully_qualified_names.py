"""Fully qualified Java names in calls, creations and annotations (#2661)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_FILES = {
    "com/acme/a/Util.java": """package com.acme.a;
public class Util { public static String slug(String s) { return s.toLowerCase(); } }
""",
    "com/acme/b/Util.java": """package com.acme.b;
public class Util { public static String slug(String s) { return s.toUpperCase(); } }
""",
    "com/acme/a/Box.java": """package com.acme.a;
public class Box { public Box() {} }
""",
    "com/acme/b/Box.java": """package com.acme.b;
public class Box<T> {
    public Box() {}
    public static class Item {}
}
""",
    "com/acme/app/Main.java": """package com.acme.app;
import com.acme.a.Box;
import com.acme.a.Util;

public class Main {
    String imported(String s) { return Util.slug(s); }
    String qualified(String s) { return com.acme.b.Util.slug(s); }
    Box local() { return new Box(); }
    com.acme.b.Box<String> make(com.acme.b.Box<String> in) {
        return new com.acme.b.Box<>();
    }
    com.acme.b.Box.Item nested(com.acme.b.Box.Item item) {
        return new com.acme.b.Box.Item();
    }
}
""",
}


def _index(temp_repo: Path, files: dict[str, str]) -> MagicMock:
    for name, source in files.items():
        dest = temp_repo / "src/main/java" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(temp_repo, mock, skip_if_missing="java", capture=ALL_ENABLED)
    return mock


def test_fully_qualified_receivers_and_types_win_over_imports(temp_repo: Path) -> None:
    graph = _index(temp_repo, _FILES)
    root = f"{temp_repo.name}.src.main.java.com.acme."
    main = f"{root}app.Main.Main."

    def targets(method: str, kind: str) -> set[str]:
        return {
            edge.args[2][2].removeprefix(root)
            for edge in get_relationships(graph, kind)
            if edge.args[0][2].startswith(f"{main}{method}(")
        }

    assert targets("imported", "CALLS") == {"a.Util.Util.slug(String)"}
    assert targets("qualified", "CALLS") == {"b.Util.Util.slug(String)"}
    assert targets("local", "INSTANTIATES") == {"a.Box.Box"}
    assert targets("make", "CALLS") == {"b.Box.Box.Box()"}
    for method, target in (("make", "b.Box.Box"), ("nested", "b.Box.Box.Item")):
        for kind in ("INSTANTIATES", "ACCEPTS", "RETURNS", "OF_TYPE"):
            assert targets(method, kind) == {target}
    for edge in get_relationships(graph, "INSTANTIATES"):
        if edge.args[0][2].startswith((f"{main}make(", f"{main}nested(")):
            props = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
            assert props[cs.KEY_RESOLUTION] == "exact"


def test_a_package_suffix_is_not_a_fully_qualified_java_name(temp_repo: Path) -> None:
    graph = _index(
        temp_repo,
        {
            "other/vendor/Box.java": "package other.vendor; public class Box {}",
            "app/Use.java": """package app;
class Use {
    vendor.Box make(vendor.Box input) { return new vendor.Box(); }
}
""",
        },
    )
    for kind in ("INSTANTIATES", "RETURNS", "ACCEPTS", "OF_TYPE"):
        assert not get_relationships(graph, kind)
