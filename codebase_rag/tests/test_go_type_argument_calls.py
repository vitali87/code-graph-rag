"""Single-argument Go instantiations can look like indexes or conversions."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.editing.rename import rename
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker
from codebase_rag.tests.test_rename_op import _index, _write

FILES = {
    "go.mod": """module example.com/m

go 1.22
""",
    "util/util.go": """package util
func Zero[T any]() T { var v T; return v }
func Max[T int | float64](a,b T) T { if a>b { return a }; return b }
func Identity[T any](x T) T { return x }
func Convert[T,U any](x T, f func(T)U) U { return f(x) }
type List[T any] []T
""",
    "main.go": """package main
import (
    "reflect"
    "example.com/m/util"
)
func local[T any](x T) T { return x }
func use(f func(int, int) int) int { return f(1, 2) }
func accept[T any](x T) T { return x }
func subject() {
    _ = local[int](3)
    _ = util.Zero[int]()
    _ = util.Max[int](1,2)
    _ = util.Identity[int](4)
    _ = local(5)
    _ = util.Convert[int,int](1, func(i int) int { return i })
    _ = use(util.Max[int])
    _ = accept[func(int) int](local[int])
    _ = util.Identity[[]int]([]int{1})
    _ = reflect.TypeFor[int]()
}
type List[T any] []T
func TypeFor[T any]() int { return 2 }
func conversions(xs []int) {
    _ = List[int](xs)
    _ = util.List[int](xs)
    _ = []int(xs)
}
func shadow() {
    local := []func(int) int{func(i int) int { return i }}
    i := 0
    _ = local[i](8)
}
func main(){ subject(); conversions(nil); shadow() }
""",
}

EXTERNAL_CALLBACKS = {
    "go.mod": FILES["go.mod"],
    "main.go": """package main

import "slices"

type List[T any] []T
type Ints []int

func compare(a, b int) int { return a - b }

func sorted(xs Ints)     { slices.SortFunc[Ints](xs, compare) }
func wrapped() any       { return slices.Values[int](compare) }
func converted(xs []int) { _ = List[int](xs) }
""",
}


@pytest.mark.parametrize("frontend", [cs.GoFrontend.TREESITTER, cs.GoFrontend.GOTYPES])
def test_explicit_calls_values_and_real_conversions(
    tmp_path: Path,
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    frontend: cs.GoFrontend,
) -> None:
    if frontend == cs.GoFrontend.GOTYPES:
        needs_go_type_checker()
    monkeypatch.setattr(settings, "GO_FRONTEND", frontend)
    root = tmp_path / "generic"
    for name, content in FILES.items():
        _write(root, name, content)
    updater = create_and_run_updater(root, mock_ingestor)
    if (
        frontend == cs.GoFrontend.GOTYPES
        and not updater.factory.definition_processor.go_call_sites
    ):
        pytest.skip("go/types helper is unavailable")
    calls = get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    seen = {
        (
            props[cs.KEY_LINE],
            props[cs.KEY_COL],
            edge.args[2][2],
            props[cs.KEY_ARG_COUNT],
            props[cs.KEY_RESOLUTION],
        )
        for edge in calls
        if edge.args[0][2] == "generic.main.subject"
        for props in [edge.kwargs["properties"]]
    }
    for line, name, target, count in (
        (10, "local", "main.local", 1),
        (11, "Zero", "util.util.Zero", 0),
        (12, "Max", "util.util.Max", 2),
        (13, "Identity", "util.util.Identity", 1),
        (14, "local", "main.local", 1),
        (15, "Convert", "util.util.Convert", 2),
        (16, "use", "main.use", 1),
        (17, "accept", "main.accept", 1),
        (18, "Identity", "util.util.Identity", 1),
    ):
        col = FILES["main.go"].splitlines()[line - 1].index(name)
        assert (line, col, f"generic.{target}", count, "exact") in seen
        if frontend == cs.GoFrontend.GOTYPES:
            facts = updater.factory.definition_processor.go_call_sites
            assert ("main.go", line, col, name) in facts
    assert not any(site[0] == 19 for site in seen)
    refs = get_relationships(mock_ingestor, cs.RelationshipType.REFERENCES)
    assert {
        (e.kwargs["properties"][cs.KEY_LINE], e.args[2][2])
        for e in refs
        if e.args[0][2] == "generic.main.subject"
    } == {(16, "generic.util.util.Max"), (17, "generic.main.local")}
    assert any(
        e.args[0][2] == "generic.main.use" and e.args[2][2] == "generic.util.util.Max"
        for e in calls
    )
    for kind in (
        cs.RelationshipType.CALLS,
        cs.RelationshipType.INSTANTIATES,
        cs.RelationshipType.REFERENCES,
    ):
        assert not any(
            e.args[0][2] in ("generic.main.conversions", "generic.main.shadow")
            for e in get_relationships(mock_ingestor, kind)
        )


@pytest.mark.parametrize(
    ("name", "new_name", "before", "after"),
    [
        ("main.local", "lookup", "local[int](3)", "lookup[int](3)"),
        ("util.util.Zero", "Empty", "util.Zero[int]()", "util.Empty[int]()"),
        ("util.util.Identity", "Same", "util.Identity[int](4)", "util.Same[int](4)"),
        ("util.util.Max", "Bigger", "util.Max[int](1,2)", "util.Bigger[int](1,2)"),
    ],
)
def test_rename_keeps_type_arguments(
    tmp_path: Path,
    mock_ingestor: MagicMock,
    name: str,
    new_name: str,
    before: str,
    after: str,
) -> None:
    root = tmp_path / "generic"
    for rel, content in FILES.items():
        _write(root, rel, content)
    graph = _index(root, mock_ingestor)
    report = rename(
        root, graph.fetch_all, graph.project, f"{graph.project}.{name}", new_name
    )
    assert report.applied
    source = (root / "main.go").read_text(encoding="utf-8")
    assert before not in source
    assert after in source
    assert "local[i](8)" in source
    if name == "main.local":
        assert "accept[func(int) int](lookup[int])" in source
    if name == "util.util.Max":
        assert "use(util.Bigger[int])" in source


def test_a_callback_of_an_external_generic_call_is_referenced(
    tmp_path: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = tmp_path / "callback"
    for rel, content in EXTERNAL_CALLBACKS.items():
        _write(root, rel, content)
    create_and_run_updater(root, mock_ingestor)
    referenced = {
        (edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.REFERENCES)
    }
    assert ("callback.main.sorted", "callback.main.compare") in referenced
    assert ("callback.main.wrapped", "callback.main.compare") in referenced
    assert not any(caller == "callback.main.converted" for caller, _ in referenced)
