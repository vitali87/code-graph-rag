"""A target of a literal-sequence unpacking takes the type of the value in its
position, and `self.<name>` attributes written in one unpacking take theirs
from position too (issue #4369). Before the fix, `r, w = Reader(), Writer()`
and `self.r, self.w = Reader(), Writer()` left every target untyped, so calls
on them were not linked when more than one class answered for the method."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import get_relationships, run_updater
from evals.cgr_graph import _StatefulIngestor

_SOURCE = """class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


def pair():
    r, w = Reader(), Writer()
    return r.close() + " " + w.close()


def apart():
    r = Reader()
    w = Writer()
    return r.close() + " " + w.close()


class Pipe:
    def __init__(self):
        self.r, self.w = Reader(), Writer()

    def stop(self):
        return self.w.close()

    def close(self):
        return self.r.close()
"""


def _calls(
    temp_repo: Path, mock_ingestor: MagicMock, source: str
) -> set[tuple[str, str]]:
    (temp_repo / "main.py").write_text(source, encoding="utf-8")
    run_updater(temp_repo, mock_ingestor)
    prefix = f"{temp_repo.name}."
    return {
        (
            str(c.args[0][2]).removeprefix(prefix),
            str(c.args[2][2]).removeprefix(prefix),
        )
        for c in get_relationships(mock_ingestor, "CALLS")
    }


def _functions(node: Node) -> Iterator[Node]:
    for child in node.children:
        if child.type == "function_definition":
            yield child
        yield from _functions(child)


def _local_types_map(tmp_path: Path, source: str) -> dict[str, dict[str, str]]:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "main.py").write_text(source, encoding="utf-8")
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(), repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(source.encode())
    engine = updater.factory.type_inference.python_type_inference
    return {
        (n.child_by_field_name("name").text or b"").decode(): (
            engine.build_local_variable_type_map(n, "proj.main")
        )
        for n in _functions(tree.root_node)
    }


def test_tuple_assignment_types_each_target_from_its_value(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(temp_repo, mock_ingestor, _SOURCE)
    assert ("main.pair", "main.Reader.close") in calls
    assert ("main.pair", "main.Writer.close") in calls
    # The control: separate assignments already resolved before the fix.
    assert ("main.apart", "main.Reader.close") in calls
    assert ("main.apart", "main.Writer.close") in calls


def test_tuple_assignment_to_self_attributes_types_each_attribute(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(temp_repo, mock_ingestor, _SOURCE)
    assert ("main.Pipe.stop", "main.Writer.close") in calls
    assert ("main.Pipe.close", "main.Reader.close") in calls


def test_local_type_map_holds_the_value_type_per_position(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "class Reader:\n    pass\n\n"
        "class Writer:\n    pass\n\n"
        "def pair():\n    r, w = Reader(), Writer()\n    return r, w\n\n"
        "def paren():\n    (r, w) = (Reader(), Writer())\n    return r, w\n\n"
        "def listy():\n    [r, w] = [Reader(), Writer()]\n    return r, w\n\n"
        "def partial(unknown):\n    r, w, u = Reader(), Writer(), unknown()\n"
        "    return r, w, u\n\n"
        "def splat_target():\n    r, *rest = Reader(), Writer()\n    return r, rest\n\n"
        "def splat_value(xs):\n    r, w = *xs, Writer()\n    return r, w\n\n"
        "def splat_nested(xs):\n    r, w = (*xs,), Writer()\n    return r, w\n\n"
        "def mismatch():\n    r, w = Reader(),\n    return r, w\n\n"
        "def from_name():\n    a = Reader()\n    b = Writer()\n"
        "    r, w = a, b\n    return r, w\n",
    )
    assert maps["pair"]["r"] == "Reader"
    assert maps["pair"]["w"] == "Writer"
    assert maps["paren"]["r"] == "Reader"
    assert maps["paren"]["w"] == "Writer"
    assert maps["listy"]["r"] == "Reader"
    assert maps["listy"]["w"] == "Writer"
    # A position whose value cannot be typed stays out; its typed siblings
    # still are.
    assert maps["partial"]["r"] == "Reader"
    assert maps["partial"]["w"] == "Writer"
    assert "u" not in maps["partial"]
    # The target before a starred target still holds the first value; a
    # splat inside the values shifts positions, so nothing is paired.
    assert maps["splat_target"]["r"] == "Reader"
    assert "rest" not in maps["splat_target"]
    assert "r" not in maps["splat_value"]
    assert "w" not in maps["splat_value"]
    assert "r" not in maps["splat_nested"]
    assert "w" not in maps["splat_nested"]
    assert "r" not in maps["mismatch"]
    assert maps["from_name"]["r"] == "Reader"
    assert maps["from_name"]["w"] == "Writer"


def test_documented_corner_values_keep_the_type_name_convention(
    tmp_path: Path,
) -> None:
    """A position whose value is an annotated parameter takes the parameter's
    stored type, the same text `r = x` gives it, so `x: Reader | None` gives
    `Reader`."""
    maps = _local_types_map(
        tmp_path,
        "class Reader:\n    pass\n\n"
        "class Writer:\n    pass\n\n"
        "def annotated(x: Reader | None):\n    r, w = x, Writer()\n    return r, w\n",
    )
    assert maps["annotated"]["r"] == "Reader"
    assert maps["annotated"]["w"] == "Writer"


_SHADOWED = """from collections.abc import Callable


class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


def make() -> Reader:
    return Reader()


def bare(Reader):
    r, w = Reader(), Writer()
    return r.close()


def annotated(Reader: Callable[[], Writer]):
    r, w = Reader(), make()
    return r.close()


def rebound():
    Reader = Writer
    r, w = Reader(), Writer()
    return r.close()


def own_factory():
    def make():
        return Writer()

    r, w = make(), Writer()
    return r.close()


def own_class():
    class Reader:
        def close(self):
            return "inner"

    r, w = Reader(), Writer()
    return r.close()


def closure():
    class Reader:
        def close(self):
            return "inner"

    def go():
        r, w = Reader(), Writer()
        return r.close()

    return go
"""


def test_value_called_by_a_name_the_function_binds_is_not_the_modules(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`def bare(Reader): r, w = Reader(), Writer()` calls whatever the caller
    passes, not the module's class `Reader` (Codex P2, PR #4415). A class the
    function defines itself is still what its name says."""
    closes = {
        (caller, callee)
        for caller, callee in _calls(temp_repo, mock_ingestor, _SHADOWED)
        if callee.endswith(".close")
    }
    assert closes == {
        ("main.annotated", "main.Writer.close"),
        ("main.own_class", "main.own_class.Reader.close"),
        ("main.closure.go", "main.closure.Reader.close"),
    }
