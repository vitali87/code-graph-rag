"""A C# local that sibling blocks declare again is typed by its own block."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_SOURCE = """
namespace App;

public class A { public void Go() { } }
public class B { public void Go() { } }

public class User
{
    string GetText() => "";
    B MakeB() => new B();
    void Use(int v) { }
    void Use(string v) { }

    void Bare()
    {
        { int value = 0; }
        { var value = GetText(); Use(value); }
    }
    void Reversed()
    {
        { var value = GetText(); Use(value); }
        { int value = 0; }
    }
    void ThroughThis()
    {
        { int value = 0; }
        { var value = GetText(); this.Use(value); }
    }
    void Written()
    {
        { int value = 0; Use(value); }
        { string value = GetText(); Use(value); }
    }
    void Receiver()
    {
        { A item = new A(); }
        { var item = MakeB(); item.Go(); }
    }
    void Both()
    {
        { A item = new A(); item.Go(); }
        { var item = MakeB(); item.Go(); }
    }
    void InLambda()
    {
        { A item = new A(); }
        { var item = MakeB(); System.Action run = () => item.Go(); }
    }
    void Same()
    {
        { A item = new A(); item.Go(); }
        { var item = new A(); item.Go(); }
    }
}
"""

_TARGETS = {
    "Bare": {"User.Use(string)"},
    "Reversed": {"User.Use(string)"},
    "ThroughThis": {"User.Use(string)"},
    "Written": {"User.Use(int)", "User.Use(string)"},
    "Receiver": {"B.Go"},
    "Both": {"A.Go", "B.Go"},
    "InLambda": {"B.Go"},
    "Same": {"A.Go"},
}


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    root = tmp_path_factory.mktemp("siblings") / "blocks"
    root.mkdir()
    Path(root / "User.cs").write_text(_SOURCE, encoding="utf-8")
    updater = create_and_run_updater(root, MagicMock(), skip_if_missing="c_sharp")
    links: dict[str, dict[str, str]] = {}
    for call in get_relationships(updater.ingestor, cs.RelationshipType.CALLS):
        caller = str(call.args[0][2]).split("(", 1)[0].rsplit(".", 1)[-1]
        target = str(call.args[2][2]).split("App.", 1)[-1]
        props = call.kwargs.get("properties") or {}
        links.setdefault(caller, {})[target] = str(props.get(cs.KEY_RESOLUTION))
    return links


@pytest.mark.parametrize(("caller", "targets"), _TARGETS.items())
def test_a_local_has_the_type_of_its_own_block(
    calls: dict[str, dict[str, str]], caller: str, targets: set[str]
) -> None:
    reached = {
        target: how
        for target, how in calls[caller].items()
        if target not in ("User.GetText", "User.MakeB")
    }
    assert reached == dict.fromkeys(targets, cs.EdgeResolution.EXACT)
