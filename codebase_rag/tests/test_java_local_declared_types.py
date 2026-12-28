"""What a Java local's declaration says when the call that fills it does not."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_BOX = """package a;
public class Box<T> {
    public T first() { return null; }
    static <T> T copyOf(final T given) { return given; }
}
"""
_USES = """package a;
class Uses {
    private static <T> T same(T given) { return given; }
    void run(Box<String> box) {
        BODY
    }
}
"""


def _callees(project: Path, body: str) -> set[str]:
    folder = project / "src" / "a"
    folder.mkdir(parents=True)
    (folder / "Box.java").write_text(_BOX, encoding="utf-8")
    (folder / "Uses.java").write_text(_USES.replace("BODY", body), encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(project, mock)
    return {
        call.args[2][2].rsplit(".a.", 1)[1]
        for call in get_relationships(mock, "CALLS")
        if ".Uses.run(" in call.args[0][2]
    }


@pytest.mark.parametrize(
    "body",
    [
        "Box<String> copy = Box.copyOf(box); copy.first();",
        "final Box<String> copy = same(box); copy.first();",
        "Box<String> copy; copy = Box.copyOf(box); copy.first();",
        "Box<String> copy = null; copy = same(box); copy.first();",
    ],
)
def test_a_generic_result_keeps_the_declared_type(tmp_path: Path, body: str) -> None:
    # The `T` a generic method returns names no type where it is called.
    called = _callees(tmp_path / "proj", body)
    assert "Box.Box.first()" in called
    assert called & {"Box.Box.copyOf(T)", "Uses.Uses.same(T)"}


def test_a_created_type_still_beats_the_declared_one(tmp_path: Path) -> None:
    body = (
        "class Big extends Box<String> { public String first() { return null; } } "
        "Box<String> made = new Big(); made.first();"
    )
    assert "Uses.Uses.run.Big.first()" in _callees(tmp_path / "proj", body)


@pytest.mark.parametrize(
    "call", ["sub(1, true /* add */)", "sub(1, // the first\n true)"]
)
def test_a_comment_is_no_argument(tmp_path: Path, call: str) -> None:
    # `sub` is overloaded, so its arity and types choose the one called.
    body = (
        f"{call}; }} void sub(int a, boolean b) {{}} "
        "void sub(int a, String b) {} void sub(int a, boolean b, int c) {"
    )
    assert _callees(tmp_path / "proj", body) == {"Uses.Uses.sub(int,boolean)"}
