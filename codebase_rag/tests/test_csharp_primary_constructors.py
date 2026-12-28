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


def test_local_function_enclosing_bindings_shadow_primary_parameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "LocalFns.cs",
        """
namespace Acme;
public class Audit { public void Log(string m) {} }
public class Logger { public void Log(string m) {} }
public class EnclosingParam(Logger logger) {
    public void Run(Audit logger) {
        void Inner() => logger.Log("audit");
        Inner();
    }
}
public class EnclosingLocal(Logger logger) {
    public void Run() {
        var logger = new Audit();
        void Inner() => logger.Log("audit");
        Inner();
    }
}
public class NestedLocalFn(Logger logger) {
    public void Run() {
        void Outer(Audit logger) {
            void Inner() => logger.Log("audit");
            Inner();
        }
        Outer(new Audit());
    }
}
public class UnshadowedLocalFn(Logger logger) {
    public void Run() {
        void Inner() => logger.Log("primary");
        Inner();
    }
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    calls = {
        (src.split(".Acme.")[-1], dst.split(".Acme.")[-1], props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
    }
    assert ("UnshadowedLocalFn.Run.Inner", "Logger.Log(string)", "exact") in calls
    assert not any(
        src
        in {
            "EnclosingParam.Run.Inner",
            "EnclosingLocal.Run.Inner",
            "NestedLocalFn.Run.Outer.Inner",
        }
        and dst == "Logger.Log(string)"
        for src, dst, _ in calls
    )


def test_accessible_inherited_members_shadow_primary_parameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "Bases.cs",
        """
namespace Acme;
public class Audit { public void Log(string m) {} }
public class Logger { public void Log(string m) {} }
public class ProtectedBase {
    protected readonly Audit logger = new();
}
public class PropertyBase {
    public Audit logger => new();
}
public class PrivateProtectedBase {
    private protected Audit logger = new();
}
public class PrivateBase {
    private readonly Audit logger = new();
}
public class ImplicitPrivateBase {
    readonly Audit logger = new();
}
""",
    )
    _write(
        tmp_path,
        "Derived.cs",
        """
namespace Acme;
public class UsesProtected(Logger logger) : ProtectedBase {
    public void Run() => logger.Log("audit");
}
public class UsesProperty(Logger logger) : PropertyBase {
    public void Run() => logger.Log("audit");
}
public class UsesPrivateProtected(Logger logger) : PrivateProtectedBase {
    public void Run() => logger.Log("audit");
}
public class IgnoresPrivate(Logger logger) : PrivateBase {
    public void Run() => logger.Log("primary");
}
public class IgnoresImplicitPrivate(Logger logger) : ImplicitPrivateBase {
    public void Run() => logger.Log("primary");
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    calls = {
        (src.split(".Acme.")[-1], dst.split(".Acme.")[-1], props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
    }
    assert {
        ("UsesProtected.Run", "Audit.Log(string)", "exact"),
        ("UsesProperty.Run", "Audit.Log(string)", "exact"),
        ("UsesPrivateProtected.Run", "Audit.Log(string)", "exact"),
        ("IgnoresPrivate.Run", "Logger.Log(string)", "exact"),
        ("IgnoresImplicitPrivate.Run", "Logger.Log(string)", "exact"),
    } <= calls
    assert not any(
        src in {"UsesProtected.Run", "UsesProperty.Run", "UsesPrivateProtected.Run"}
        and dst == "Logger.Log(string)"
        for src, dst, _ in calls
    )
    assert not any(
        src in {"IgnoresPrivate.Run", "IgnoresImplicitPrivate.Run"}
        and dst == "Audit.Log(string)"
        for src, dst, _ in calls
    )


def test_primary_parameter_ignores_method_generic_parameter_of_same_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "GenericShadow.cs",
        """
namespace Acme;
public class Audit { public void Log(string m) {} }
public class Logger { public void Log(string m) {} }
public class Service(Logger logger) {
    public void Run<Logger>() where Logger : Audit {
        logger.Log("concrete");
    }
}
public class GenericService<T>(T item) where T : Logger {
    public void Run<T>() where T : Audit {
        item.Log("class-t");
    }
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    calls = {
        (src.split(".Acme.")[-1], dst.split(".Acme.")[-1], props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
    }
    assert ("Service.Run", "Logger.Log(string)", "exact") in calls
    assert ("GenericService.Run", "Logger.Log(string)", "exact") in calls
    assert not any(
        src in {"Service.Run", "GenericService.Run"} and dst == "Audit.Log(string)"
        for src, dst, _ in calls
    )


def test_primary_parameter_closed_generic_overload_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "ClosedGeneric.cs",
        """
namespace Acme;
public interface IStore<T> {
    void Save(T item);
    void Save(object item);
}
public class Service(IStore<string> store) {
    public void Put(object obj) => store.Save(obj);
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    calls = {
        (src.split(".Acme.")[-1], dst.split(".Acme.")[-1], props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
    }
    assert ("Service.Put(object)", "IStore.Save(object)", "exact") in calls
    assert not any(
        src == "Service.Put(object)" and dst == "IStore.Save(T)"
        for src, dst, _ in calls
    )


def test_partial_field_shadowing_applies_to_overload_argument_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "Part1.cs",
        """
namespace Acme;
public class Logger {}
public class Audit {}
public class Target {
    public void Use(Logger x) {}
    public void Use(Audit x) {}
}
public partial class Service(Logger logger) {
    private readonly Target target = new();
    public void Run() => target.Use(logger);
}
""",
    )
    _write(
        tmp_path,
        "Part2.cs",
        """
namespace Acme;
public partial class Service {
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
    assert ("Service.Run", "Target.Use(Audit)", "exact") in calls
    assert not any(
        src == "Service.Run" and dst == "Target.Use(Logger)" for src, dst, _ in calls
    )


def test_primary_parameter_closed_generic_receiver_uses_class_scope_not_method_generic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "GenericArgScope.cs",
        """
namespace Acme;
public class Logger {}
public class Audit {}
public interface IStore<T> {
    void Save(T item);
    void Save(object item);
}
public class Service(IStore<Logger> store) {
    public void Put<Logger>(Logger item) where Logger : Audit {
        store.Save(item);
    }
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    calls = {
        (src.split(".Acme.")[-1], dst.split(".Acme.")[-1], props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
    }
    assert ("Service.Put(Logger)", "IStore.Save(object)", "exact") in calls
    assert not any(
        src == "Service.Put(Logger)" and dst == "IStore.Save(T)"
        for src, dst, _ in calls
    )


def test_primary_parameter_argument_canonicalizes_in_declaration_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    _write(
        tmp_path,
        "ArgScopeCanonical.cs",
        """
namespace Acme;
public class Logger {}
public class Audit {}
public class Box<T> {}
public class Target {
    public void Use(Logger x) {}
    public void Use(Audit x) {}
    public void Use(object x) {}
    public void Wrap(Box<Logger> x) {}
    public void Wrap(object x) {}
}
public class Service(Logger logger, Box<Logger> box) {
    private readonly Target target = new();
    public void Run<Logger>(Logger local) where Logger : Audit {
        target.Use(logger);
        target.Wrap(box);
        target.Use(local);
    }
}
public class GenericService<T>(T item) where T : Logger {
    private readonly Target target = new();
    public void Run<T>() where T : Audit {
        target.Use(item);
    }
}
""",
    )
    graph = _index(tmp_path, MagicMock())
    calls = {
        (src.split(".Acme.")[-1], dst.split(".Acme.")[-1], props["resolution"])
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
    }
    assert ("Service.Run(Logger)", "Target.Use(Logger)", "exact") in calls
    assert ("Service.Run(Logger)", "Target.Wrap(Box<Logger>)", "exact") in calls
    assert ("Service.Run(Logger)", "Target.Use(Audit)", "exact") in calls
    assert ("GenericService.Run", "Target.Use(Logger)", "exact") in calls
    assert not any(
        src == "Service.Run(Logger)"
        and dst in {"Target.Use(object)", "Target.Wrap(object)"}
        for src, dst, _ in calls
    )
    assert not any(
        src == "GenericService.Run"
        and dst in {"Target.Use(Audit)", "Target.Use(object)"}
        for src, dst, _ in calls
    )
