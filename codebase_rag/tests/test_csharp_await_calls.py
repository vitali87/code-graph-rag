from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "c_sharp"
_EXACT = str(cs.EdgeResolution.EXACT)


@pytest.fixture
def csharp_project(temp_repo: Path) -> Path:
    project = temp_repo / "csharp_await"
    project.mkdir()
    return project


def _call_edges(mock_ingestor: MagicMock) -> list[tuple[str, str, str]]:
    edges: list[tuple[str, str, str]] = []
    for call in get_relationships(mock_ingestor, "CALLS"):
        src = str(call.args[0][2])
        dst = str(call.args[2][2])
        res = str(call.kwargs.get("properties", {}).get(cs.KEY_RESOLUTION, ""))
        edges.append((src, dst, res))
    return edges


def _targets_from(
    mock_ingestor: MagicMock, caller_suffix: str
) -> list[tuple[str, str]]:
    return [
        (dst, res)
        for src, dst, res in _call_edges(mock_ingestor)
        if src.split("(", 1)[0].endswith(caller_suffix)
    ]


def test_await_task_and_valuetask_local_and_direct_calls(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "AsyncCalls.cs").write_text(
        """
using System.Threading.Tasks;

namespace App;

public class Item
{
    public void Go() { }
}

public class Decoy
{
    public void Go() { }
}

public class Store
{
    public async Task<Item> Load() => new Item();
    public ValueTask<Item> LoadFast() => new ValueTask<Item>(new Item());
    public Task RunOnly() => Task.CompletedTask;
}

public class Runner
{
    private readonly Task<Item> _pending = Task.FromResult(new Item());

    public async Task VarLocal(Store s)
    {
        var i = await s.Load();
        i.Go();
    }

    public async Task DirectAwait(Store s)
    {
        (await s.Load()).Go();
    }

    public async Task ConfiguredLocal(Store s)
    {
        var i = await s.Load().ConfigureAwait(false);
        i.Go();
    }

    public async Task DirectConfigured(Store s)
    {
        (await s.Load().ConfigureAwait(false)).Go();
    }

    public async Task ValueTaskLocal(Store s)
    {
        var i = await s.LoadFast();
        i.Go();
    }

    public async Task ValueTaskConfigured(Store s)
    {
        (await s.LoadFast().ConfigureAwait(false)).Go();
    }

    public async Task TaskVarThenAwait(Store s)
    {
        var t = s.Load();
        var i = await t;
        i.Go();
    }

    public async Task TypedTaskParam(Task<Item> t)
    {
        var i = await t;
        i.Go();
    }

    public async Task FieldAwait()
    {
        var i = await _pending;
        i.Go();
    }

    public async Task NonGenericTask(Store s)
    {
        await s.RunOnly();
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    for caller in (
        "Runner.VarLocal",
        "Runner.DirectAwait",
        "Runner.ConfiguredLocal",
        "Runner.DirectConfigured",
        "Runner.ValueTaskLocal",
        "Runner.ValueTaskConfigured",
        "Runner.TaskVarThenAwait",
        "Runner.TypedTaskParam",
        "Runner.FieldAwait",
    ):
        go_edges = [
            (dst, conf)
            for dst, conf in _targets_from(mock_ingestor, caller)
            if dst.endswith(".Go")
        ]
        assert go_edges, f"{caller}: expected Go() edge"
        assert all(dst.endswith("App.Item.Go") for dst, _ in go_edges), (
            f"{caller}: unexpected Go() targets {go_edges}"
        )
        assert all(conf == "exact" for _, conf in go_edges), (
            f"{caller}: expected exact confidence, got {go_edges}"
        )

    non_generic = _targets_from(mock_ingestor, "Runner.NonGenericTask")
    assert any(dst.endswith("App.Store.RunOnly") for dst, _ in non_generic)
    assert not any(dst.endswith(".Go") for dst, _ in non_generic)


def test_await_nullable_generic_member_extension_and_overload(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "Advanced.cs").write_text(
        """
using System.Threading.Tasks;

namespace App;

public class Leaf
{
    public void Ping() { }
}

public class Wrapper
{
    public Leaf Child { get; } = new Leaf();
    public void Touch() { }
}

public class Decoy
{
    public void Touch() { }
    public void Ping() { }
}

public static class WrapperExt
{
    public static void Boost(this Wrapper w) { }
}

public class Repo
{
    public Task<Wrapper?> LoadNullable() => Task.FromResult<Wrapper?>(new Wrapper());
    public Task<T> Echo<T>(T value) => Task.FromResult(value);
    public Task<Task<Wrapper>> Nested() => Task.FromResult(Task.FromResult(new Wrapper()));
    public Task<Wrapper> Pending => Task.FromResult(new Wrapper());
}

public class Consumer
{
    public void Use(Wrapper w) { }
    public void Use(Decoy d) { }

    public async Task NullableAwait(Repo r)
    {
        var w = await r.LoadNullable();
        w!.Touch();
    }

    public async Task GenericAwait(Repo r, Wrapper seed)
    {
        var w = await r.Echo(seed);
        w.Touch();
    }

    public async Task MemberAfterAwait(Repo r)
    {
        (await r.LoadNullable())!.Child.Ping();
        var w = await r.LoadNullable();
        w!.Child.Ping();
    }

    public async Task ExtensionAfterAwait(Repo r)
    {
        var w = await r.LoadNullable();
        w!.Boost();
    }

    public async Task OverloadArgFromAwait(Repo r)
    {
        var w = await r.LoadNullable();
        Use(w!);
        Use((await r.LoadNullable())!);
    }

    public async Task MemberTaskProperty(Repo r)
    {
        var w = await r.Pending;
        w.Touch();
    }

    public async Task DoubleAwait(Repo r)
    {
        var w = await await r.Nested();
        w.Touch();
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    for caller in (
        "Consumer.NullableAwait",
        "Consumer.GenericAwait",
        "Consumer.MemberTaskProperty",
        "Consumer.DoubleAwait",
    ):
        touches = [
            (dst, conf)
            for dst, conf in _targets_from(mock_ingestor, caller)
            if dst.endswith(".Touch")
        ]
        assert touches, caller
        assert all(dst.endswith("App.Wrapper.Touch") for dst, _ in touches), (
            f"{caller}: {touches}"
        )

    pings = [
        dst
        for dst, _ in _targets_from(mock_ingestor, "Consumer.MemberAfterAwait")
        if dst.endswith(".Ping")
    ]
    assert pings
    assert all(dst.endswith("App.Leaf.Ping") for dst in pings), pings

    boosts = [
        dst
        for dst, _ in _targets_from(mock_ingestor, "Consumer.ExtensionAfterAwait")
        if ".Boost" in dst
    ]
    assert boosts
    assert all(dst.endswith("App.WrapperExt.Boost(Wrapper)") for dst in boosts), boosts

    uses = [
        dst
        for dst, _ in _targets_from(mock_ingestor, "Consumer.OverloadArgFromAwait")
        if ".Use" in dst
    ]
    assert len(uses) == 2
    assert all("Use(Wrapper)" in dst for dst in uses), uses


def test_await_cross_namespace_resolves_declaring_scope(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "Producer.cs").write_text(
        """
using System.Threading.Tasks;

namespace Domain
{
    public class Item
    {
        public void Go() { }
    }

    public class Service
    {
        public Task<Item> Load() => Task.FromResult(new Item());
    }
}
""",
        encoding="utf-8",
    )
    (csharp_project / "Caller.cs").write_text(
        """
using System.Threading.Tasks;

namespace CallerNs
{
    public class Item
    {
        public void Go() { }
    }

    public class Entry
    {
        public async Task Run(Domain.Service svc)
        {
            var item = await svc.Load();
            item.Go();
        }
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    go_edges = [
        (dst, conf)
        for dst, conf in _targets_from(mock_ingestor, "Entry.Run")
        if dst.endswith(".Go")
    ]
    assert go_edges, "expected Go() edge"
    assert all("Domain.Item.Go" in dst for dst, _ in go_edges), go_edges
    assert not any("CallerNs.Item.Go" in dst for dst, _ in go_edges), go_edges


def test_an_awaited_library_type_takes_the_projects_extension_methods(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "Ext.cs").write_text(
        """
using System.Net.Http;

namespace App;

public static class Ext
{
    public static void Tag(this HttpClient client) { }
    public static void Tag(this string text) { }
}
""",
        encoding="utf-8",
    )
    (csharp_project / "Use.cs").write_text(
        """
using System.Net.Http;
using System.Threading.Tasks;

namespace App;

public class Loader
{
    public async Task<HttpClient> Load() => new HttpClient();
    public async Task<HttpClient?> Maybe() => null;
    public HttpClient Now() => new HttpClient();

    public void Sync() { var c = Now(); c.Tag(); }
    public async Task Local() { var c = await Load(); c.Tag(); }
    public async Task Direct() { (await Load()).Tag(); }
    public async Task Nullable() { (await Maybe())!.Tag(); }
}
""",
        encoding="utf-8",
    )

    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    for caller in ("Sync", "Local", "Direct", "Nullable"):
        tagged = [
            link
            for link in _targets_from(mock_ingestor, f"Loader.{caller}")
            if ".Tag(" in link[0]
        ]
        assert [(dst.rpartition(".Tag")[2], how) for dst, how in tagged] == [
            ("(HttpClient)", _EXACT)
        ], caller


def test_an_awaited_library_type_is_not_the_callers_own_of_that_name(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "Loader.cs").write_text(
        """
using System.Net.Http;
using System.Threading.Tasks;

namespace Lib;

public class Loader
{
    public async Task<HttpClient> Load() => new HttpClient();
}
""",
        encoding="utf-8",
    )
    (csharp_project / "Use.cs").write_text(
        """
using System.Threading.Tasks;
using Lib;

namespace App;

public class HttpClient { }

public static class Ext
{
    public static void Tag(this HttpClient client) { }
}

public class Use
{
    public async Task Awaited(Loader loader)
    {
        var c = await loader.Load();
        c.Tag();
    }
}
""",
        encoding="utf-8",
    )

    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    assert [
        how
        for dst, how in _targets_from(mock_ingestor, "Use.Awaited")
        if ".Tag(" in dst and how == _EXACT
    ] == []


def test_an_awaited_type_parameter_is_no_class_of_its_name(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "Parameters.cs").write_text(
        """
using System.Threading.Tasks;

namespace App;

public class Base { public void Go() { } }
public class T { public void Go() { } }
public class Leaf { public void Go() { } }

public class Runner
{
    public async Task Direct<T>(Task<T> task) where T : Base { (await task).Go(); }
    public async Task Local<T>(Task<T> task) where T : Base
    {
        var item = await task;
        item.Go();
    }
    public async Task Open<T>(Task<T> task) { (await task).Go(); }
    public async Task OtherClass(Box<Leaf> box) { (await box.Held).Go(); }
    public async Task TheClass(Task<T> task) { (await task).Go(); }

    private void Take(Base item) { }
    private void Take<X>(X item) { }
    public async Task Passed<T>(Task<T> task) where T : Base { Take(await task); }
}
""",
        encoding="utf-8",
    )
    (csharp_project / "Box.cs").write_text(
        "using System.Threading.Tasks;\n"
        "namespace App;\n"
        "public class Box<T> { public Task<T> Held; }\n",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    def reached(caller: str) -> set[tuple[str, str]]:
        return {
            (dst.partition(".App.")[2], res)
            for dst, res in _targets_from(mock_ingestor, f"Runner.{caller}")
        }

    # A type parameter has the members of the type its `where` clause names.
    assert reached("Direct") == {("Base.Go", _EXACT)}
    assert reached("Local") == {("Base.Go", _EXACT)}
    assert ("T.Go", _EXACT) not in reached("Open") | reached("OtherClass")
    assert reached("TheClass") == {("T.Go", _EXACT)}
    # C# prefers the generic `Take` for a `T`, so `Base` must not pick here.
    assert ("Runner.Take(Base)", _EXACT) not in reached("Passed")


def test_a_task_member_of_another_file_is_awaited_as_declared(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # The explicit implementation stands first: the class's own `Pending` is
    # the one read, in its own file and in another.
    (csharp_project / "Service.cs").write_text(
        """
using System.Threading.Tasks;

namespace App;

public class Wrong { public void Go() { } }
public class Right { public void Go() { } }
public interface IService { Task<Wrong> Pending { get; } }

public class Service : IService
{
    Task<Wrong> IService.Pending => null;
    public Task<Right> Pending { get; }
    public ValueTask< Right >? Quick;

    public async Task Own() { (await this.Pending).Go(); }
}
""",
        encoding="utf-8",
    )
    (csharp_project / "User.cs").write_text(
        """
using System.Threading.Tasks;

namespace App;

public class User
{
    private Service mine;

    public async Task Direct(Service service) { (await service.Pending).Go(); }
    public async Task Local(Service service)
    {
        var item = await service.Quick;
        item.Go();
    }
    public async Task Field() { (await mine.Pending.ConfigureAwait(false)).Go(); }
    public async Task Through(IService service) { (await service.Pending).Go(); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)
    for caller, callee in {
        "Service.Own": "App.Right.Go",
        "User.Direct": "App.Right.Go",
        "User.Local": "App.Right.Go",
        "User.Field": "App.Right.Go",
        "User.Through": "App.Wrong.Go",
    }.items():
        reached = _targets_from(mock_ingestor, caller)
        assert [(dst.endswith(callee), res) for dst, res in reached] == [
            (True, _EXACT)
        ], f"{caller}: {reached}"


def test_a_configure_await_of_the_project_is_awaited_as_it_returns(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "Tagged.cs").write_text(
        """
using System.Threading.Tasks;

namespace App;

public class Plain { public void Go() { } }
public class Other { public void Go() { } }

public static class Extensions
{
    public static Task<Other> ConfigureAwait(this Task<Plain> task, string tag)
        => Task.FromResult(new Other());
}

public class User
{
    private Task<Plain> Load() => null;

    public async Task Literal() { (await Load().ConfigureAwait("tag")).Go(); }
    public async Task Named(string tag) { (await Load().ConfigureAwait(tag)).Go(); }
    public async Task Local()
    {
        var task = Load().ConfigureAwait("tag");
        (await task).Go();
    }
    public async Task Flag() { (await Load().ConfigureAwait(false)).Go(); }
    public async Task Variable(bool keep) { (await Load().ConfigureAwait(keep)).Go(); }
    public async Task Long(System.Boolean keep)
    {
        (await Load().ConfigureAwait(keep)).Go();
    }
    public async Task Options()
    {
        (await Load().ConfigureAwait(ConfigureAwaitOptions.None)).Go();
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)
    for caller, callee in {
        "User.Literal": "App.Other.Go",
        "User.Named": "App.Other.Go",
        "User.Local": "App.Other.Go",
        "User.Flag": "App.Plain.Go",
        "User.Variable": "App.Plain.Go",
        "User.Long": "App.Plain.Go",
        "User.Options": "App.Plain.Go",
    }.items():
        reached = [dst for dst, _ in _targets_from(mock_ingestor, caller)]
        assert [dst.split("App.")[-1] for dst in reached if dst.endswith(".Go")] == [
            callee.removeprefix("App.")
        ], f"{caller}: {reached}"
