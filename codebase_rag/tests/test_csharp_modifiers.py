"""What a C# definition's modifiers and decorators hold (PR 4342)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_nodes, run_updater

SKIP = "c_sharp"
SOURCE = """
class Tests {
    [Theory, MemberData(nameof(Cases))]
    public static void Should(int x) { }
    public int Count { get; }
    protected virtual string Name { get; set; }
}
"""


def test_accessors_are_no_modifiers_and_attributes_come_whole(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """The grammar's own query names `get`, `set` and a bare `MemberData`."""
    (temp_repo / "Tests.cs").write_text(SOURCE, encoding=cs.ENCODING_UTF8)
    run_updater(temp_repo, mock_ingestor, skip_if_missing=SKIP)

    found = {
        props[cs.KEY_NAME]: (props[cs.KEY_MODIFIERS], props[cs.KEY_DECORATORS])
        for props in (
            call.args[1] for call in get_nodes(mock_ingestor, cs.NodeLabel.METHOD)
        )
    }
    assert found == {
        "Should": (
            ["public", "static"],
            ["Theory", "MemberData(nameof(Cases))"],
        ),
        "Count": (["public"], []),
        "Name": (["protected", "virtual"], []),
    }
