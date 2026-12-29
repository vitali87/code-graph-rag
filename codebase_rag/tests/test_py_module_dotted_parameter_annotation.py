"""Issue #4359: a parameter annotated `shapes.Square` under `import shapes`
is typed as that class, as an annotated local already is.

The annotation was stored as written, and nothing looked `shapes` up in the
file's imports afterwards, so a call on the parameter fell to the bare-name
fallback and bound to the first class of the module with such a method.
"""

from __future__ import annotations

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "pydotted"

SHAPES = """class Circle:
    def area(self):
        return "circle"


class Square:
    def area(self):
        return "square"
"""

MAIN = """import shapes
from shapes import Square


def dotted(x: shapes.Square):
    return x.area()


def optional(x: "shapes.Square | None"):
    return x.area()


def with_default(x: shapes.Square = None):
    return x.area()


def imported(x: Square):
    return x.area()


def local():
    x: shapes.Square = shapes.Square()
    return x.area()


def shadowed(shapes, x: shapes.Square):
    return x.area()
"""

SQUARE_AREA = f"{PROJECT}.shapes.Square.area"
CIRCLE_AREA = f"{PROJECT}.shapes.Circle.area"


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    root = tmp_path_factory.mktemp("repo") / PROJECT
    root.mkdir()
    (root / "shapes.py").write_text(SHAPES, encoding="utf-8")
    (root / "main.py").write_text(MAIN, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    out: dict[str, dict[str, str]] = {}
    for edge in store.keyed_edges:
        if edge[2] != cs.RelationshipType.CALLS.value:
            continue
        caller = str(edge[1]).removeprefix(f"{PROJECT}.main.")
        out.setdefault(caller, {})[str(edge[4])] = str(
            store.props_for(edge).get(cs.KEY_RESOLUTION)
        )
    return out


@pytest.mark.parametrize(
    "function", ["dotted", "optional", "with_default", "imported", "local"]
)
def test_module_dotted_annotation_binds_the_named_class(
    calls: dict[str, dict[str, str]], function: str
) -> None:
    found = {
        qn: res
        for qn, res in calls.get(function, {}).items()
        if qn in (SQUARE_AREA, CIRCLE_AREA)
    }
    assert found == {SQUARE_AREA: cs.EdgeResolution.EXACT.value}


def test_parameter_named_like_the_module_is_not_the_import(
    calls: dict[str, dict[str, str]],
) -> None:
    # `shapes` is the def's own parameter here, so `shapes.Square` names
    # nothing the file imports and the call is not bound exactly.
    assert calls.get("shadowed", {}).get(SQUARE_AREA) != cs.EdgeResolution.EXACT.value
