"""Fully qualified Java names in calls, creations and annotations (#2661)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED, resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from evals.cgr_graph import _StatefulIngestor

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


_P_BOX = "package p; public class Box { public Box() {} }\n"


def _edges_from(graph: MagicMock, holder: str) -> set[tuple[str, str]]:
    return {
        (kind, edge.args[2][2].split(".src.main.java.")[1])
        for kind in ("INSTANTIATES", "RETURNS", "ACCEPTS", "OF_TYPE")
        for edge in get_relationships(graph, kind)
        if f".{holder}." in edge.args[0][2]
    }


def test_a_class_in_scope_hides_a_package_of_its_name(temp_repo: Path) -> None:
    graph = _index(
        temp_repo,
        {
            "p/Box.java": _P_BOX,
            "app/Use.java": """package app;
class p { static class Box { Box() {} } }
class Use {
    p.Box echo(p.Box x) { return new p.Box(); }
}
""",
            "other/Far.java": """package other;
class Far {
    p.Box echo(p.Box x) { return new p.Box(); }
}
""",
        },
    )
    every_kind = ("INSTANTIATES", "RETURNS", "ACCEPTS", "OF_TYPE")
    assert _edges_from(graph, "Use.Use") == {
        (kind, "app.Use.p.Box") for kind in every_kind
    }
    assert _edges_from(graph, "Far.Far") == {(kind, "p.Box.Box") for kind in every_kind}


def test_a_dotted_annotation_reaches_an_inherited_member_type(temp_repo: Path) -> None:
    graph = _index(
        temp_repo,
        {
            "p/Base.java": "package p; public class Base { public static class Lid {} }\n",
            "p/Box.java": "package p; public class Box extends Base {}\n",
            "app/Use.java": """package app;
import p.Box;
class Use { Box.Lid lid; void close(Box.Lid with) {} }
""",
        },
    )
    assert _edges_from(graph, "Use.Use") == {
        ("ACCEPTS", "p.Base.Base.Lid"),
        ("OF_TYPE", "p.Base.Base.Lid"),
    }


def test_a_later_run_resolves_annotations_to_a_file_it_added(temp_repo: Path) -> None:
    # The same updater runs twice, so its Java engine must see the new file.
    use = "package app;\nclass Use {{ p.Box echo(p.Box x) {{ return x; }} }}{0}\n"
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.JAVA not in parsers:
        pytest.skip("java parser not available")

    def updater_of(store: _StatefulIngestor) -> GraphUpdater:
        return GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            capture=resolve_capture(["+parameters"]),
        )

    def write(name: str, source: str) -> None:
        dest = temp_repo / "src/main/java" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf-8")

    def typed(store: _StatefulIngestor) -> set[tuple[str, str]]:
        return {
            (str(edge[2]), str(edge[4]))
            for edge in store.keyed_edges
            if str(edge[2]) in {"RETURNS", "ACCEPTS", "OF_TYPE"}
        }

    write("app/Use.java", use.format(""))
    store = _StatefulIngestor()
    updater = updater_of(store)
    updater.run()
    assert typed(store) == set()
    write("p/Box.java", _P_BOX)
    write("app/Use.java", use.format(" // edited"))
    updater.run()
    box = f"{temp_repo.name}.src.main.java.p.Box.Box"
    assert typed(store) == {(rel, box) for rel in ("RETURNS", "ACCEPTS", "OF_TYPE")}
