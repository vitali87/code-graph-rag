# C# Phase 3 tail: extension-method call binding. A `recv.Ext()` call binds
# to a `static Ext(this T recv, ...)` on an unrelated static class, which the
# instance-hierarchy walk can never reach (the method is not on recv's type).


from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "c_sharp"


@pytest.fixture
def csharp_project(temp_repo: Path) -> Path:
    project = temp_repo / "csharp_ext"
    project.mkdir()
    return project


def _call_targets(mock_ingestor: MagicMock) -> set[str]:
    return {c.args[2][2] for c in get_relationships(mock_ingestor, "CALLS")}


def test_extension_on_first_party_type_binds(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "A.cs").write_text(
        """
namespace N;
public class Widget { }
public static class WidgetExt {
    public static void Poke(this Widget w) { }
}
public class App {
    public void Run() { var w = new Widget(); w.Poke(); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    targets = _call_targets(mock_ingestor)
    assert any(t.endswith("N.WidgetExt.Poke(Widget)") for t in targets), targets


def test_extension_with_args_binds_by_arity(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "B.cs").write_text(
        """
namespace N;
public static class StrExt {
    public static string Repeat(this string s, int n) => s;
}
public class App {
    public void Run(string name) { name.Repeat(3); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    targets = _call_targets(mock_ingestor)
    # The `this` receiver counts as parameter one, so `name.Repeat(3)` (one
    # argument) binds to the two-parameter `Repeat(string, int)`.
    assert any(t.endswith("N.StrExt.Repeat(string, int)") for t in targets), targets


def test_extension_wins_over_lone_same_name_instance_overload(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "E.cs").write_text(
        """
namespace N;
public class C { public void Foo() { } }
public static class CExt {
    public static void Foo(this C c, int x) { }
}
public class App {
    public void Run(C c) { c.Foo(5); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    # `c.Foo(5)` (one argument) is arity-compatible only with the extension
    # `Foo(this C, int)`, not the zero-arg instance `C.Foo()`. The extension
    # must win: instance name-only fallback runs AFTER the extension lookup,
    # so a lone same-name instance method can't shadow an arity-correct
    # extension.
    targets = _call_targets(mock_ingestor)
    assert any(t.endswith("N.CExt.Foo(C, int)") for t in targets), targets
    assert not any(t.endswith("N.C.Foo") for t in targets), targets


def test_cross_namespace_same_name_receiver_does_not_bind(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "G.cs").write_text(
        """
namespace N1 { public class Widget { } }
namespace N2 {
    public class Widget { }
    public static class WidgetExt {
        public static void Poke(this Widget w) { }
    }
}
namespace N3 {
    public class Decoy { public void Poke() { } }
    public class App3 {
        public void Run(N1.Widget w) { w.Poke(); }
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    # `w` is an `N1.Widget`, but the only indexed `Poke` extension is on
    # `N2.Widget`. Matching on the simple name `Widget` would bind it across
    # namespaces, which is wrong. With `Widget` registered in two namespaces the
    # match is ambiguous and must be refused. (Decoy.Poke blocks the generic fallback
    # so only the extension path could produce the edge.)
    targets = _call_targets(mock_ingestor)
    assert not any("WidgetExt.Poke" in t for t in targets), targets


def test_this_receiver_binds_exact_extension_despite_same_name_type(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # A `this.Poke()` call inside N1.Widget names the exact containing class,
    # so it must bind the `this N1.Widget` extension even though N2.Widget is
    # also registered; the qualification of `this` must be preserved, not
    # reduced to a bare `Widget`. (Decoy blocks the generic fallback.)
    (csharp_project / "K.cs").write_text(
        """
namespace N2 {
    public class Widget { }
    public class Decoy { public void Poke() { } }
}
namespace N1 {
    public static class WidgetExt {
        public static void Poke(this N1.Widget w) { }
    }
    public class Widget { public void Use() { this.Poke(); } }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    targets = _call_targets(mock_ingestor)
    assert any(t.endswith("N1.WidgetExt.Poke(N1.Widget)") for t in targets), targets


def test_type_name_receiver_does_not_bind_extension(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    (csharp_project / "D.cs").write_text(
        """
namespace N;
public class Widget { }
public static class WidgetExt {
    public static void Poke(this Widget w) { }
}
public class Decoy { public void Poke() { } }
public class App {
    public void Run() { Widget.Poke(); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    # `Widget.Poke()` is a static call on the TYPE, which C# does not permit
    # for an extension method (it binds on an instance only). The extension
    # resolver must not treat the type-name receiver as an instance and bind
    # it. The Decoy.Poke keeps the generic name-only fallback from resolving
    # it either, so a WidgetExt.Poke edge could only come from the extension
    # path this test guards.
    targets = _call_targets(mock_ingestor)
    assert not any(t.endswith("N.WidgetExt.Poke(Widget)") for t in targets), targets


def test_cast_receiver_binds_extension_method(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `((Widget)o).Poke()` types its receiver by the CAST target; the
    # extension path's receiver-type lookup must unwrap the cast like the
    # instance path does, or an extension-only method loses its CALLS edge.
    (csharp_project / "E.cs").write_text(
        """
namespace N;
public class Widget { }
public static class WidgetExt {
    public static void Poke(this Widget w) { }
}
public class App {
    public void Run(object o) { ((Widget)o).Poke(); }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    targets = _call_targets(mock_ingestor)
    assert any(t.endswith("N.WidgetExt.Poke(Widget)") for t in targets), targets
