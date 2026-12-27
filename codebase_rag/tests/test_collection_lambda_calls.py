"""Collection elements and lambda parameters retain their types at each site (#3102)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.tests.test_rename_op import _index, _write

JAVA = """package acme;
import java.util.*;
import java.util.concurrent.CompletableFuture;
class User { String name() { return ""; } void save() {} }
class Order { String name() { return ""; } void save() {} }
class Service {
    Order u;
    void run(List<User> users, List<Order> orders, Map<Order, User> entries,
             Optional<User> maybe, CompletableFuture<User> future) {
        for (User u : users) u.save();
        users.forEach(u -> u.save());
        orders.forEach(u -> u.save());
        users.forEach((User u) -> u.save());
        users.stream().filter(u -> !u.name().isEmpty()).map(u -> u.name());
        users.get(0).name();
        entries.forEach((k, v) -> { k.save(); v.save(); });
        maybe.ifPresent(u -> u.save());
        future.thenApply(u -> u.name());
        users.forEach(u -> orders.forEach(o -> { u.save(); o.save(); }));
        u.save();
    }
}
"""

CSHARP = """using System;
using System.Collections.Generic;
using System.Linq;
class User { public string Name() => ""; public void Save() {} }
class Order { public string Name() => ""; public void Save() {} }
class Service {
    private Order u = new Order();
    void Run(List<User> users, IEnumerable<Order> orders, dynamic unknown) {
        users.ForEach(u => u.Save());
        users.ForEach((User u) => u.Save());
        users.Select(u => u.Name()).ToList();
        orders.Where(u => u.Name() != "").First().Save();
        users[0].Name();
        users.First().Save();
        users.Where((u, i) => u.Name() != "").Last().Save();
        users.ForEach(u => { orders.Any(o => o.Name() == u.Name()); });
        u.Save();
        unknown.Save();
    }
}
"""


def _calls(root: Path, name: str, source: str) -> list[tuple[int, str, str]]:
    _write(root, name, source)
    graph = _index(root, MagicMock())
    return sorted(
        (int(props["line"]), dst.split(".")[-2], props["resolution"])
        for _, rel, dst, props in graph.edges
        if rel == "CALLS"
        and dst.rsplit(".", 1)[-1].split("(")[0].lower() in ("save", "name")
    )


def test_java_lambda_scopes_and_collection_receivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "JAVA_FRONTEND", cs.JavaFrontend.HEURISTIC)
    calls = _calls(tmp_path / "java", "acme/Service.java", JAVA)
    assert calls == sorted(
        [(n, "User", "exact") for n in (10, 11, 13, 14, 14, 15, 16, 17, 18, 19)]
        + [(n, "Order", "exact") for n in (12, 16, 19, 20)]
    )


def test_csharp_lambda_scopes_and_collection_receivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    calls = _calls(tmp_path / "cs", "Service.cs", CSHARP)
    assert calls == sorted(
        [(n, "User", "exact") for n in (9, 10, 11, 13, 14, 15, 15, 16)]
        + [(n, "Order", "exact") for n in (12, 12, 16, 17)]
    )


def test_indexed_csharp_element_beside_java_namesake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    root = tmp_path / "mixed"
    _write(root, "java/User.java", "package acme; public class User {}")
    _write(
        root,
        "cs/Model.cs",
        """namespace Acme;
public class User { public void Save() {} }
public class Order { public void Save() {} }
""",
    )
    calls = _calls(
        root,
        "cs/Service.cs",
        """using System.Collections.Generic;
namespace Acme;
class Service {
    void Run(List<User> users) {
        users[0].Save();
        users.ForEach(u => u.Save());
    }
}
""",
    )
    assert calls == [(5, "User", "exact"), (6, "User", "exact")]


def test_untyped_csharp_receiver_does_not_pick_a_namesake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    calls = _calls(
        tmp_path / "unknown",
        "Service.cs",
        """using System;
class A { public void Save() {} }
class B { public void Save() {} }
class Service {
    void Each(Action<A> fn) {}
    void Run() { Each(item => item.Save()); }
}
""",
    )
    assert calls == []


JAVA_BINDINGS = """package acme;
import java.util.*;
class User { void save() {} }
class Order { void save() {} }
class Service {
    List<Order> held;
    List<User> source(int id) { return null; }
    List<Order> source(int id, String... names) { return null; }
    List<Order> source(String a, String b) { return null; }
    List<User> same(int id) { return null; }
    List<User> same(String name) { return null; }
    Service() { List<User> held = null; held.forEach(x -> x.save()); }
    void overloads() {
        source(1).forEach(x -> x.save());
        source().forEach(x -> x.save());
        same(1).forEach(x -> x.save());
    }
    void loop(List<List<User>> batches) {
        for (List<User> held : batches) held.forEach(x -> x.save());
        for (var held : batches) held.forEach(x -> x.save());
        for (List<User> held = null; ;) held.forEach(x -> x.save());
    }
    void resource() {
        try (var held = open()) { held.forEach(x -> x.save()); }
        catch (RuntimeException held) { held.forEach(x -> x.save()); }
    }
    void parameters() {
        use(held -> held.forEach(x -> x.save()));
        use((List<User> held) -> held.forEach(x -> x.save()));
    }
    void pattern(Object o) {
        if (o instanceof Stock held) held.forEach(x -> x.save());
        held.forEach(x -> x.save());
        this.held.forEach(x -> x.save());
    }
    void spread(List<User>... held) { held.forEach(x -> x.save()); }
}
"""


def test_java_lambda_receiver_is_read_from_its_nearest_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "JAVA_FRONTEND", cs.JavaFrontend.HEURISTIC)
    calls = _calls(tmp_path / "java", "acme/Service.java", JAVA_BINDINGS)
    assert {(line, owner) for line, owner, _ in calls} == {
        (12, "User"),
        (16, "User"),
        (19, "User"),
        (21, "User"),
        (29, "User"),
        (33, "Order"),
        (34, "Order"),
    }


def test_a_project_class_named_like_a_collection_keeps_its_own_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "JAVA_FRONTEND", cs.JavaFrontend.HEURISTIC)
    calls = _calls(
        tmp_path / "java",
        "acme/Shop.java",
        """package acme;
import java.util.function.Consumer;
class User { void save() {} }
class Order { void save() {} }
class List<T> { void forEach(Consumer<Order> c) {} T get(int i) { return null; } }
class Shop {
    void run(List<User> users) { users.forEach(u -> u.save()); }
    void jdk(java.util.List<User> users) { users.forEach(u -> u.save()); }
}
""",
    )
    assert [(line, owner) for line, owner, _ in calls] == [(8, "User")]


def test_a_project_extension_types_its_own_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)
    calls = _calls(
        tmp_path / "csharp",
        "Service.cs",
        """using System; using System.Collections.Generic; using System.Linq.Expressions;
class User { public string Name() => ""; }
class Order { public string Name() => ""; }
class Bag {}
static class Ext {
  public static int Select(this List<User> xs, Func<Order, string> f) => 0;
  public static void ForEach<T>(this IEnumerable<T> xs, Action<T> f) {}
  public static int All<T>(this IQueryable<T> xs, Expression<Func<T, bool>> f) => 0;
  public static int Where(this Bag bag, Func<Order, bool> f) => 0;
  public static int Any(this string text, Func<char, bool> f) => 0;
}
class Service {
  void Run(List<User> users) {
    users.Select(x => x.Name());
    users.ForEach(x => x.Name());
    users.All(x => x.Name() == "");
    users.Where(x => x.Name() == "");
    users.Any(x => x.Name() == "");
  }
}
""",
    )
    assert calls == [(line, "User", "exact") for line in (15, 16, 17, 18)]
