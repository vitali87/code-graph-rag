"""C# class and struct primary constructor parameters are in scope inside members."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.csharp.utils import member_type_map, primary_parameter_types
from codebase_rag.tests.test_rename_op import _index, _write

pytest.importorskip("tree_sitter_c_sharp")


def test_primary_constructor_receivers_and_shadowing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "Code.cs",
        """
using System;
namespace Acme;
public class Audit { public void Log(string m) {} }
public class Logger { public void Log(string m) {} }
public record Person(string Name, Logger Sink) {
    public void Greet() => Sink.Log(Name);
}
public class Service(Logger logger) {
    public void Run() => logger.Log("run");
    public void Override(Audit logger) => logger.Log("audit");
    public void LocalShadow() {
        var logger = new Audit();
        logger.Log("audit");
    }
    public static void StaticCall() => logger.Log("static");
}
public struct Pt(int x, int y, Logger logger) {
    public void Draw() => logger.Log((x + y).ToString());
}
public interface IStore<T> { void Save(T item); }
public class Wrong { public void Save(string item) {} }
public class Repo<T>(IStore<T> store) {
    public void Put(T item) => store.Save(item);
}
public class Shadow(Logger logger) {
    private readonly Audit logger = new();
    public void Run() => logger.Log("audit");
}
public class Invoke(Func<int> f) { public int Read() => f(); }
public class Decoy { public int f() => 0; }
""",
    )
    graph = _index(tmp_path, MagicMock())
    calls = {
        (src.split(".Acme.")[-1], dst.split(".Acme.")[-1], props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
    }
    assert {
        ("Service.Run", "Logger.Log(string)", "exact"),
        ("Pt.Draw", "Logger.Log(string)", "exact"),
        ("Person.Greet", "Logger.Log(string)", "exact"),
        ("Service.Override(Audit)", "Audit.Log(string)", "exact"),
        ("Service.LocalShadow", "Audit.Log(string)", "exact"),
        ("Shadow.Run", "Audit.Log(string)", "exact"),
        ("Repo.Put(T)", "IStore.Save(T)", "exact"),
    } <= calls
    assert not any(src == "Invoke.Read" for src, _, _ in calls)
    assert not any(
        src == "Service.StaticCall" and dst == "Logger.Log(string)"
        for src, dst, _ in calls
    )
    assert not any(
        src in {"Service.Run", "Pt.Draw"} and dst == "Audit.Log(string)"
        for src, dst, _ in calls
    )


def test_primary_parameters_only_become_properties_on_records() -> None:
    parsers, _ = load_parsers()
    tree = parsers[cs.SupportedLanguage.CSHARP].parse(
        b"class Service(Logger sink) {} struct Pt(int x) {} record Item(Logger Sink);"
    )
    service, point, record = tree.root_node.named_children
    assert dict(primary_parameter_types(service)) == {"sink": "Logger"}
    assert dict(primary_parameter_types(point)) == {"x": "int"}
    assert "sink" not in member_type_map(service)
    assert "x" not in member_type_map(point)
    assert member_type_map(record)["Sink"] == "Logger"


def test_partial_declaration_member_shadows_primary_parameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex P2 & Greptile P1, PR #4137: a field/property declared in another
    # partial declaration of the same type must shadow a primary constructor
    # parameter of the same name.
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "Part1.cs",
        """
namespace Acme;
public class Audit { public void Log(string m) {} }
public class Logger { public void Log(string m) {} }
public partial class PartialShadow(Logger logger) {
    public void Run() => logger.Log("audit");
}
""",
    )
    _write(
        tmp_path,
        "Part2.cs",
        """
namespace Acme;
public partial class PartialShadow {
    private readonly Audit logger = new();
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    calls = {
        (src.split(".Acme.")[-1], dst.split(".Acme.")[-1], props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
    }
    assert ("PartialShadow.Run", "Audit.Log(string)", "exact") in calls
    assert not any(
        src == "PartialShadow.Run" and dst == "Logger.Log(string)"
        for src, dst, _ in calls
    )
