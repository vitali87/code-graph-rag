"""Go's definitions in the project index, folded by the Rust engine.

docs/reports/PHASE3_GO.md, section 10, step 4b. With Go on the Rust engine
(a preview, until Go joins the engine's languages) the project index takes
what the Go files declare from the engine, which reads every file's
functions, types, interface methods and receiver methods from its own parse
and folds them in the order pass 2 registers them
(`cgr_graph_rs.Engine.go_index`): the definitions, each by the name the
registry gives it, their simple names, the methods' signatures, the
interfaces' declarations and the free functions' first results. These tests
index Go repositories whose declarations decide between names under both
selections and hold the two `index.txt` files to be the same, line for line.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from codebase_rag import engine_frame
from codebase_rag.tests.test_engine_go_file_facts import (
    _go_previewed,  # noqa: F401  (autouse: Go previewed on Rust)
    _index,
)
from codebase_rag.tests.test_graph_updater_index_engine import _write

# Two definitions of one name in a file (an `init` each, a type declared
# twice), a type declared again on one line, and generic, pointer and value
# receivers.
DUPLICATES = {
    "go.mod": "module example.com/dup\n",
    "dup.go": (
        "package dup\n\n"
        "func init() {}\n\n"
        "func init() {}\n\n"
        "type T struct{}\n\n"
        "type T int; type T string\n\n"
        "type Box[V any] struct{ v V }\n\n"
        "func (b *Box[V]) Get() V { return b.v }\n\n"
        "func (b Box[V]) Put(v V, rest ...V) (Box[V], error) { return b, nil }\n"
    ),
}
# One type each build declares again, a method of each in its own file and
# one in a file every build compiles, which lands on the first by name.
BUILD_VARIANT_RECEIVERS = {
    "go.mod": "module example.com/clock\n",
    "sys/wall_linux.go": "package sys\n\ntype wall struct{}\n",
    "sys/wall_windows.go": "package sys\n\ntype wall struct{}\n",
    "sys/now_linux.go": "package sys\n\nfunc (wall) Now() int { return 1 }\n",
    "sys/now_windows.go": "package sys\n\nfunc (wall) Now() int { return 2 }\n",
    "sys/shared.go": 'package sys\n\nfunc (w wall) Name() string { return "" }\n',
}
# A type of a test file, a method of it in another test file and one in a
# file built without the tests; the external test package's own type.
TEST_FILES = {
    "go.mod": "module example.com/tested\n",
    "p/fixture_test.go": "package p\n\ntype fixture struct{}\n",
    "p/use_test.go": "package p\n\nfunc (fixture) Use() {}\n",
    "p/lib.go": "package p\n\nfunc (fixture) Lib() {}\n",
    "p/ext_test.go": (
        "package p_test\n\ntype fixture struct{}\n\nfunc (fixture) Ext() {}\n"
    ),
}
# Interfaces with embeds and methods of every parameter shape; local types
# in a function body; a function whose first result is another package's.
SHAPES = {
    "go.mod": "module example.com/shapes\n",
    "shapes/shape.go": (
        'package shapes\n\nimport "io"\n\n'
        "type Shape interface {\n\tArea() float64\n}\n\n"
        "type Solid interface {\n\tShape\n\tio.Reader\n"
        "\tVolume(scale float64, names ...string) (v, w float64, ok bool)\n}\n\n"
        "type Number interface {\n\t~int | ~float64\n}\n\n"
        "func Open(path string) (*io.SectionReader, error) { return nil, nil }\n\n"
        "func local() {\n\ttype point struct{ x int }\n\ttype id = int\n}\n"
    ),
    "shapes/cube.go": (
        "package shapes\n\ntype Cube struct{ Side float64 }\n\n"
        "func (c Cube) Area() float64 { return 6 * c.Side * c.Side }\n\n"
        "func (c *Cube) Volume(scale float64, names ...string) "
        "(v, w float64, ok bool) { return }\n"
    ),
}

FIXTURES = {
    "duplicates": DUPLICATES,
    "build_variant_receivers": BUILD_VARIANT_RECEIVERS,
    "test_files": TEST_FILES,
    "shapes": SHAPES,
}


@pytest.fixture
def folded(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[list[str]]]:
    """The Go files each call asked the engine to fold, in its order."""
    calls: list[list[str]] = []
    original = engine_frame.go_index

    def recorded(repo_path: Path, files: list[tuple[str, str]]) -> engine_frame.GoIndex:
        calls.append([rel_path for _, rel_path in files])
        return original(repo_path, files)

    monkeypatch.setattr(engine_frame, "go_index", recorded)
    yield calls


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_definitions_are_the_same_with_go_on_either_engine(
    name: str, tmp_path: Path, folded: list[list[str]]
) -> None:
    repo = _write(tmp_path / "repo", FIXTURES[name])

    python = _index(repo, tmp_path / "python", "python")
    assert not folded
    rust = _index(repo, tmp_path / "rust", "go=rust")

    assert len(folded) == 1
    assert sorted(folded[0]) == sorted(
        rel for rel in FIXTURES[name] if rel.endswith(".go")
    )
    assert rust == python


def _lines(name: str, tmp_path: Path, kind: str) -> list[str]:
    repo = _write(tmp_path / "repo", FIXTURES[name])
    return [
        line
        for line in _index(repo, tmp_path, "go=rust")
        if line.startswith(f"{kind}\t")
    ]


def test_twins_take_their_line_then_their_column(tmp_path: Path) -> None:
    definitions = _lines("duplicates", tmp_path, "definition")

    assert definitions == [
        'definition\tdemo.dup.Box\t{"label":"Class"}',
        'definition\tdemo.dup.Box.Get\t{"label":"Method"}',
        'definition\tdemo.dup.Box.Put\t{"label":"Method"}',
        'definition\tdemo.dup.T\t{"label":"Class"}',
        'definition\tdemo.dup.T@9\t{"label":"Type"}',
        'definition\tdemo.dup.T@9_17\t{"label":"Type"}',
        'definition\tdemo.dup.init\t{"label":"Function"}',
        'definition\tdemo.dup.init@5\t{"label":"Function"}',
    ]


def test_a_method_of_a_type_each_build_declares_lands_on_its_own_build_s(
    tmp_path: Path,
) -> None:
    methods = [
        line.split("\t")[1]
        for line in _lines("build_variant_receivers", tmp_path, "definition")
        if '"Method"' in line
    ]

    assert methods == [
        "demo.sys.wall_linux.wall.Name",
        "demo.sys.wall_linux.wall.Now",
        "demo.sys.wall_windows.wall.Now",
    ]
