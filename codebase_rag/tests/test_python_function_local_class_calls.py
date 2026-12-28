"""A method call on an instance of a class defined inside a function links to
that function's class, not to a same-named class of another function
(issue #4349)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import get_relationships, run_updater


def _calls(
    temp_repo: Path, mock_ingestor: MagicMock, source: str
) -> set[tuple[str, str]]:
    (temp_repo / "shapes.py").write_text(source, encoding="utf-8")
    run_updater(temp_repo, mock_ingestor)
    prefix = f"{temp_repo.name}."
    return {
        (str(c.args[0][2]).removeprefix(prefix), str(c.args[2][2]).removeprefix(prefix))
        for c in get_relationships(mock_ingestor, "CALLS")
    }


def test_each_function_calls_its_own_local_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """def first():
    class Item:
        def name(self):
            return "first"

    item = Item()
    return item.name()


def second():
    class Item:
        def name(self):
            return "second"

    item = Item()
    return item.name()
""",
    )
    assert ("shapes.first", "shapes.first.Item.name") in calls
    assert ("shapes.second", "shapes.second.Item.name") in calls
    assert ("shapes.second", "shapes.first.Item.name") not in calls


def test_a_local_class_shadows_the_module_class_only_for_its_own_instances(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """class Item:
    def name(self):
        return "module"


def make() -> Item:
    return Item()


def second():
    class Item:
        def name(self):
            return "second"

    made = make()
    mine = Item()
    return made.name(), mine.name()
""",
    )
    assert ("shapes.second", "shapes.second.Item.name") in calls
    # `make` returns the module's Item, which the local class does not rebind.
    assert ("shapes.second", "shapes.Item.name") in calls


def test_a_nested_function_sees_the_enclosing_functions_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """def first():
    class Item:
        def name(self):
            return "first"

    return Item()


def outer():
    class Item:
        def name(self):
            return "outer"

    def inner():
        item = Item()
        return item.name()

    return inner()
""",
    )
    assert ("shapes.outer.inner", "shapes.outer.Item.name") in calls
    assert ("shapes.outer.inner", "shapes.first.Item.name") not in calls
