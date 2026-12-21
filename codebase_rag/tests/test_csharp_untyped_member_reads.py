"""A member access passed as an argument is a method group only on a typed
receiver; an untyped receiver or a property read yields no edge
(issue #1998)."""

from __future__ import annotations

from pathlib import Path

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

FILES = {
    "src/Lib.cs": (
        "using System.Collections.Generic;\n\nnamespace Lib;\n\n"
        "public class EventProperty\n{\n    public string Value { get; set; }\n}\n\n"
        "public class Config\n{\n"
        "    public Config Override(string key, string value) { return this; }\n"
        "    public void Each(List<string> items, System.Action<string> f) { }\n}\n\n"
        "public class Printer\n{\n    public void Print(string s) { }\n}\n"
    ),
    "src/App.cs": (
        "using System.Collections.Generic;\nusing Lib;\n\nnamespace App;\n\n"
        "public class Bench\n{\n"
        "    public void Run(Dictionary<string, string> overrides, List<string> items)\n"
        "    {\n        var config = new Config();\n"
        "        foreach (var @override in overrides)\n        {\n"
        "            config = config.Override(@override.Key, @override.Value);\n"
        "        }\n"
        "        var printer = new Printer();\n"
        "        config.Each(items, printer.Print);\n"
        "    }\n}\n"
    ),
}


TYPED = {
    "src/Lib.cs": FILES["src/Lib.cs"],
    "src/App.cs": (
        "using Lib;\n\nnamespace App;\n\npublic class Bench\n{\n"
        "    public void Run()\n    {\n"
        "        var config = new Config();\n        var p = new EventProperty();\n"
        "        config.Override(p.Value, p.Value);\n"
        "    }\n}\n"
    ),
}


def _edges(root: Path, files: dict[str, str] = FILES) -> set[tuple[str, str]]:
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,  # type: ignore[arg-type]
        repo_path=root,
        parsers=parsers,
        queries=queries,
    ).run()
    return {
        (kind, str(target))
        for _sl, source, kind, _tl, target in store.edges
        if ".Bench.Run" in str(source) and kind in ("CALLS", "REFERENCES")
    }


def test_an_untyped_receivers_member_is_not_a_reference(tmp_path: Path) -> None:
    edges = _edges(tmp_path / "proj")
    assert not any(
        target.endswith(".EventProperty.Value") and kind == "REFERENCES"
        for kind, target in edges
    ), sorted(edges)


def test_a_typed_receivers_method_group_still_binds(tmp_path: Path) -> None:
    edges = _edges(tmp_path / "proj")
    assert any(target.endswith(".Printer.Print(string)") for _k, target in edges), (
        sorted(edges)
    )


def test_a_typed_receivers_property_read_is_a_reference(tmp_path: Path) -> None:
    edges = _edges(tmp_path / "proj", TYPED)
    assert ("REFERENCES", "proj.src.Lib.Lib.EventProperty.Value") in edges or (
        "REFERENCES",
        "proj.src.Lib.EventProperty.Value",
    ) in edges, sorted(edges)


SHAPES = {
    "src/Lib.cs": (
        "namespace Lib;\n\n"
        "public class BaseHandler\n{\n    public void Handle(string s) { }\n}\n\n"
        "public class Outer\n{\n    public static class Inner\n    {\n"
        "        public static void Go(string s) { }\n    }\n}\n\n"
        "public static class Util\n{\n    public static void Helper(string s) { }\n}\n\n"
        "public class Config\n{\n"
        "    public void Each(System.Action<string> f) { }\n}\n"
    ),
    "src/App.cs": (
        "using Lib;\n\nnamespace App;\n\npublic class Bench : BaseHandler\n{\n"
        "    public void Run()\n    {\n        var config = new Config();\n"
        "        config.Each(base.Handle);\n"
        "        config.Each(Outer.Inner.Go);\n"
        "        config.Each(Lib.Util.Helper);\n"
        "    }\n}\n"
    ),
}


def test_base_nested_and_namespace_qualified_method_groups_bind(tmp_path: Path) -> None:
    edges = _edges(tmp_path / "proj", SHAPES)
    targets = {target for _kind, target in edges}
    assert any(t.endswith(".BaseHandler.Handle(string)") for t in targets), sorted(
        targets
    )
    assert any(t.endswith(".Outer.Inner.Go(string)") for t in targets), sorted(targets)
    assert any(t.endswith(".Util.Helper(string)") for t in targets), sorted(targets)


FOREACH_SHADOW = {
    "src/Lib.cs": (
        "namespace Lib;\n\n"
        "public class Config { public static void Each() { } }\n\n"
        "public class Item { public void Ping() { } }\n"
    ),
    "src/App.cs": (
        "using System.Collections.Generic;\nusing Lib;\n\nnamespace App;\n\n"
        "public class Bench\n{\n"
        # Both loops live in Run: the edge helper filters on `.Bench.Run`,
        # so a second method's edges would be invisible to the control.
        "    public void Run(List<string> items, List<Item> typed)\n    {\n"
        "        foreach (var Config in items) { Config.Each(); }\n"
        "        foreach (Item it in typed) { it.Ping(); }\n"
        "    }\n}\n"
    ),
}


def test_a_foreach_var_shadowing_a_class_is_not_that_class(tmp_path: Path) -> None:
    """`foreach (var Config in items)` binds a LOCAL, not the class `Config`.

    Its element type is never inferred, so the name reached neither
    `local_var_types` nor any type check and fell through to the name trie,
    which bound `Config.Each()` to the registered `Lib.Config.Each` -- a
    confident edge onto a class the loop variable has nothing to do with
    (Copilot, #1998).
    """
    edges = _edges(tmp_path / "proj", FOREACH_SHADOW)

    assert not any(target.endswith("Config.Each") for _kind, target in edges), sorted(
        edges
    )
