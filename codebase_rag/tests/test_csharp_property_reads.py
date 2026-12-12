# C# property READS: a getter access is a member_access_expression, not an
# invocation, so without a read pass a heavily-read property has zero
# inbound edges and dead-code flags it (Polly's Context.WrappedDictionary
# and ResiliencePipeline<T>.Pipeline).


from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "c_sharp"


@pytest.fixture
def csharp_project(temp_repo: Path) -> Path:
    project = temp_repo / "csharp_prop_reads"
    project.mkdir()
    return project


def _reference_targets(mock_ingestor: MagicMock) -> set[str]:
    return {c.args[2][2] for c in get_relationships(mock_ingestor, "REFERENCES")}


def _call_targets(mock_ingestor: MagicMock) -> set[str]:
    return {c.args[2][2] for c in get_relationships(mock_ingestor, "CALLS")}


def test_receiver_position_property_read_is_referenced(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `WrappedDictionary.Keys` reads the property as the RECEIVER of a
    # member access; the read must land a REFERENCES edge on the property
    # node (REFERENCES, not CALLS: the call graph stays invocation-only).
    (csharp_project / "R.cs").write_text(
        """
namespace N;
public class Ctx {
    private int Size { get; }
    public string Show() => Size.ToString();
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    refs = _reference_targets(mock_ingestor)
    assert any(t.endswith("N.Ctx.Size") for t in refs), refs
    assert not any(t.endswith("N.Ctx.Size") for t in _call_targets(mock_ingestor))


def test_local_shadow_and_methods_are_not_referenced(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # Guards: a local variable shadowing a property name is NOT a property
    # read, and a same-name METHOD receiver stays out of the read pass.
    (csharp_project / "G.cs").write_text(
        """
namespace N;
public class Guard {
    private int Size { get; }
    public string Show() {
        var Size = 3;
        return Size.ToString();
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    refs = _reference_targets(mock_ingestor)
    assert not any(t.endswith("N.Guard.Size") for t in refs), refs


def test_explicit_this_property_read_is_referenced(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `this.Size` is always the member (locals can never shadow a
    # this-qualified read), so the read pass must record the NAME field
    # when the receiver is `this`.
    (csharp_project / "T.cs").write_text(
        """
namespace N;
public class Ctx {
    private int Size { get; }
    public string Show() => this.Size.ToString();
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    refs = _reference_targets(mock_ingestor)
    assert any(t.endswith("N.Ctx.Size") for t in refs), refs


def test_bare_identifier_property_reads_are_referenced(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # A property read need not be a member access: `return Size;`,
    # `Use(Size)`, and `var n = Size;` are bare identifier expressions
    # that read the getter just the same.
    (csharp_project / "B.cs").write_text(
        """
namespace N;
public class Bare {
    private int SizeR { get; }
    private int SizeA { get; }
    private int SizeI { get; }
    public int Ret() { return SizeR; }
    public void Arg() { Use(SizeA); }
    public int Init() { var n = SizeI; return n; }
    private void Use(int x) {}
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    refs = _reference_targets(mock_ingestor)
    for prop in ("N.Bare.SizeR", "N.Bare.SizeA", "N.Bare.SizeI"):
        assert any(t.endswith(prop) for t in refs), (prop, refs)


def test_class_qualified_static_property_read_is_referenced(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `Cfg.Value` reads a STATIC property through the class name; the NAME
    # field is the read, resolved against the receiver TYPE rather than
    # the caller's enclosing class.
    (csharp_project / "ST.cs").write_text(
        """
namespace N;
public class Cfg {
    private static int Value { get; }
    public static int Get() { return Cfg.Value; }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    refs = _reference_targets(mock_ingestor)
    assert any(t.endswith("N.Cfg.Value") for t in refs), refs


def test_typed_receiver_instance_property_read_is_referenced(
    csharp_project: Path, mock_ingestor: MagicMock
) -> None:
    # `w.Inner` on a local whose type is known reads Widget.Inner; resolve
    # the name field against the receiver's inferred type.
    (csharp_project / "TR.cs").write_text(
        """
namespace N;
public class Widget {
    internal int Inner { get; }
}
public class App {
    public int Run() {
        var w = new Widget();
        return w.Inner;
    }
}
""",
        encoding="utf-8",
    )
    run_updater(csharp_project, mock_ingestor, skip_if_missing=SKIP)

    refs = _reference_targets(mock_ingestor)
    assert any(t.endswith("N.Widget.Inner") for t in refs), refs
