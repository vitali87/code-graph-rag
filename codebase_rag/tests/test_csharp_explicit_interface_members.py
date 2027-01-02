# `IKey IBuilder.Key` is read through `IBuilder` alone. Written beside the
# class's own `Key`, it must not give that one its type: every call on it
# then went to the interface's method instead of the class's.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_TYPES = """\
namespace App;
public interface IKey { int Size(); }
public interface IBuilder { IKey Key { get; } }
public class Key : IKey {
    public int Size() => 1;
    int IKey.Size() => 2;
}
"""
_OWN = "    public Key Key { get; }\n"
_EXPLICIT = "    IKey IBuilder.Key => Key;\n"
_CALLS = """\
    public void Bare() { Key.Size(); }
    public void This() { this.Key.Size(); }
    public void Passed() { Take(Key); }
    private void Take(Key key) { }
    private void Take(IKey key) { }
"""
_USER = """\
namespace App;
public class User {
    private static Builder Make() => new Builder();
    public void Typed(Builder builder) { builder.Key.Size(); }
    public void Made() { var builder = Make(); builder.Key.Size(); }
    public void Through(IBuilder builder) { builder.Key.Size(); }
}
"""


def _called(root: Path, members: str) -> dict[str, set[str]]:
    root.mkdir()
    (root / "Types.cs").write_text(_TYPES, encoding="utf-8")
    (root / "Builder.cs").write_text(
        f"namespace App;\npublic class Builder : IBuilder {{\n{members}}}\n",
        encoding="utf-8",
    )
    (root / "User.cs").write_text(_USER, encoding="utf-8")
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor, skip_if_missing="c_sharp")
    called: dict[str, set[str]] = {}
    for call in get_relationships(ingestor, cs.RelationshipType.CALLS.value):
        caller, callee = (str(call.args[end][2]) for end in (0, 2))
        name = caller.partition("(")[0].rpartition(cs.SEPARATOR_DOT)[2]
        called.setdefault(name, set()).add(callee.partition(".App.")[2])
    return called


@pytest.mark.parametrize(
    "members",
    [_OWN + _EXPLICIT + _CALLS, _EXPLICIT + _OWN + _CALLS],
    ids=["own-first", "explicit-first"],
)
def test_the_own_property_gives_the_type(tmp_path: Path, members: str) -> None:
    called = _called(tmp_path / "proj", members)
    for caller in ("Bare", "This", "Typed"):
        assert called[caller] == {"Key.Size"}, caller
    assert called["Made"] == {"User.Make", "Key.Size"}
    assert called["Passed"] == {"Builder.Take(Key)"}
    assert called["Through"] == {"IKey.Size", "Key.IKey#Size"}


def test_alone_the_interface_still_gives_its_type(tmp_path: Path) -> None:
    # The class's own `Key` comes from a generic base: its type parameter
    # tells nothing, the interface's `IKey` at least the methods it has.
    called = _called(tmp_path / "proj", "    IKey IBuilder.Key => null;\n")
    assert called["Typed"] == {"IKey.Size", "Key.IKey#Size"}
