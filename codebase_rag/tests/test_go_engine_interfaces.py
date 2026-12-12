"""Go's interfaces on the Rust engine against Python's join and link.

docs/reports/PHASE3_GO.md, section 10 (step 6). Under a preview that puts Go
on Rust, a full build keeps the index the engine read for Go until stage 6,
where the engine joins the pairs the type checker proved and runs the
interface link; the run writes the link's rows and takes its tables in place
of Python's (`go_engine.py`). These tests index the same repository with Go
on Python and on the engine and compare the project index hand-offs and the
stored graphs line for line: every shape the link meets (value and pointer
receivers, other packages, imported and predeclared embeds, unknown and
type-set embeds, unexported methods, build variants, the cap on method sets,
an undecided constraint, a package's own `error`, the links between
interface methods, chains and diamonds), the type checker's facts on and
off, and every Go snippet the Go tests write. The link is the same on one
thread, two and every core, at another path and under another hash seed;
without a preview no run asks for it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, index_engine
from codebase_rag.canonical_graph import canonical, difference
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.go.builds import Expr
from codebase_rag.parsers.go_frontend import go_frontend_available
from codebase_rag.tests.test_engine_go import _go_snippets
from codebase_rag.tests.test_go_engine_index import (
    CORNERS,
    _embedded_graph,
    _write,
)
from codebase_rag.tests.test_handoff_go_sections import GO_SECTION_FIXTURES
from codebase_rag.types_defs import GoLinkParts

L = cs.SupportedLanguage
_PROJECT = "demo"
_INDEX = "index.txt"
_SHOWN = 20
_REPO_ROOT = Path(__file__).resolve().parents[2]
# A deadline for the child process, not a performance assertion.
_CHILD_TIMEOUT_SECONDS = 300
_GO_TYPES_MODULE = "module example.com/m\n\ngo 1.22\n"

_SHAPES = (
    "package shapes\n\ntype Shape interface {\n\tArea() float64\n}\n\n"
    "type Square struct{ S float64 }\n\nfunc (s Square) Area() float64 { return 1 }\n\n"
    "type Circle struct{ R float64 }\n\nfunc (c *Circle) Area() float64 { return 2 }\n\n"
    "type NotAShape struct{}\n\nfunc (n NotAShape) Perimeter() float64 { return 0 }\n\n"
    "func Total(xs []Shape) float64 {\n\tt := 0.0\n\tfor _, s := range xs {\n"
    "\t\tt += s.Area()\n\t}\n\treturn t\n}\n"
)
_NEGATIVES = (
    'package shapes\n\nimport "fmt"\n\n'
    "type Shape interface {\n\tArea() float64\n\tPerimeter() float64\n}\n\n"
    "type Scaler interface {\n\tScale(f float64)\n}\n\n"
    "type Anything interface{}\n\ntype Whatever interface {\n\tany\n}\n\n"
    "type Named interface {\n\tfmt.Stringer\n\tName() string\n}\n\n"
    "type Number interface {\n\t~int | ~float64\n\tString() string\n}\n\n"
    "type Fault interface {\n\terror\n\tCode() int\n}\n\n"
    "type Square struct{ S float64 }\n\n"
    "func (s Square) Area() float64 { return 1 }\n"
    "func (s Square) Perimeter() float64 { return 4 }\n"
    'func (s Square) Name() string { return "s" }\n'
    'func (s Square) String() string { return "s" }\n\n'
    "type Zoom struct{}\n\nfunc (z Zoom) Scale() {}\n\n"
    "type Painter struct{}\n\nfunc (p Painter) Area(layers int) float64 { return 0 }\n"
    "func (p Painter) Perimeter(dash int) float64 { return 0 }\n\n"
    'type Failure struct{}\n\nfunc (f Failure) Error() string { return "" }\n'
    "func (f Failure) Code() int { return 1 }\n"
)


def _tagged_embeds(count: int) -> dict[str, str]:
    # J embeds E1..En, each one method under tag t<k> and another without:
    # 2**n method sets, past the cap of 64 at seven.
    files: dict[str, str] = {}
    for index in range(1, count + 1):
        for header, method, name in (
            (f"t{index}", "A", "a"),
            (f"!t{index}", "B", "b"),
        ):
            files[f"p/e{index}{name}.go"] = (
                f"//go:build {header}\n\npackage p\n\n"
                f"type E{index} interface {{\n\t{method}{index}()\n}}\n"
            )
    embeds = "".join(f"\tE{index}\n" for index in range(1, count + 1))
    files["p/j.go"] = f"package p\n\ntype J interface {{\n{embeds}\tN()\n}}\n"
    methods = "".join(f"func (T) B{index}() {{}}\n" for index in range(1, count + 1))
    files["p/t.go"] = f"package p\n\ntype T struct{{}}\n\n{methods}func (T) N() {{}}\n"
    files["p/u.go"] = "package p\n\ntype U struct{}\n\nfunc (U) N() {}\n"
    return files


def _diamond(levels: int) -> dict[str, str]:
    body = ["package p\n", "type A0 interface{ M0() }\n", "type B0 interface{ N0() }\n"]
    for k in range(1, levels):
        for name, method in (("A", "M"), ("B", "N")):
            body.append(
                f"type {name}{k} interface {{\n\tA{k - 1}\n\tB{k - 1}\n"
                f"\t{method}{k}()\n}}\n"
            )
    methods = "".join(
        f"func (T) {method}{k}() {{}}\n" for k in range(levels) for method in "MN"
    )
    return {
        "p/d.go": "\n".join(body),
        "p/t.go": f"package p\n\ntype T struct{{}}\n\n{methods}",
    }


def _chain(links: int, forward: bool) -> dict[str, str]:
    decls = []
    for k in range(links):
        below = k + 1 if forward else k - 1
        body = "\tM()\n" if below in (-1, links) else f"\tI{below}\n"
        decls.append(f"type I{k} interface {{\n{body}}}\n")
    return {
        "p/chain.go": "package p\n\n" + "\n".join(decls),
        "p/t.go": "package p\n\ntype T struct{}\n\nfunc (T) M() {}\n",
    }


def _cascade(count: int) -> dict[str, str]:
    decls = ["type A0 interface {\n\tM()\n}\n", "type C0 interface {\n\tA0\n}\n"]
    for index in range(1, count):
        decls.append(f"type A{index} interface {{\n\tM()\n}}\n")
        decls.append(f"type C{index} interface {{\n\tC{index - 1}\n\tA{index}\n}}\n")
    return {"p/cascade.go": "package p\n\n" + "\n".join(decls)}


_UNDECIDED = "//go:build " + " && ".join(f"(t{k} || !t{k + 1})" for k in range(13))

# Python's link reads its one registry, so what another language holds
# directly under a Go module's name is one of that package's declarations
# to it: here `Core.cs`'s `namespace Util` beside Go's `Core/Util.go`
# (#3944 review), whose classes and interface are `demo.Core.Util.<name>`.
_CORE_UTIL = "Core/Util.go"
HELD_CORNERS: dict[str, dict[str, str]] = {
    # The embed `Reader` names the package's interface and the C# class:
    # two declarations one build compiles, so it resolves to neither.
    "embed": {
        "Core.cs": "namespace Util {\n    public class Reader {}\n}\n",
        "Core/io.go": "package util\n\ntype Reader interface {\n\tRead()\n}\n",
        _CORE_UTIL: (
            "package util\n\ntype ReadCloser interface {\n\tReader\n\tClose()\n}\n\n"
            "type File struct{}\n\nfunc (File) Read() {}\n\nfunc (File) Close() {}\n"
        ),
    },
    # A C# class named `error` is the package's own `error` to the embed.
    "shadow": {
        "Core.cs": "namespace Util {\n    public class error {}\n}\n",
        _CORE_UTIL: (
            "package util\n\ntype Fault interface {\n\terror\n\tCode() int\n}\n\n"
            'type Failure struct{}\n\nfunc (Failure) Error() string { return "" }\n'
            "func (Failure) Code() int { return 1 }\n"
        ),
    },
    # The C# interface `Shape` is a build variant of Windows' `Shape`, as
    # Linux builds `Core/Util.go`.
    "variant": {
        "Core.cs": "namespace Util {\n    public interface Shape {\n"
        "        double Area();\n    }\n}\n",
        _CORE_UTIL: "//go:build linux\n\npackage util\n\nfunc Use() {}\n",
        "Core/shape_windows.go": (
            "package util\n\ntype Shape interface {\n\tArea() float64\n}\n"
        ),
        "Core/sq.go": (
            "package util\n\ntype Square struct{}\n\n"
            "func (Square) Area() float64 { return 1 }\n"
        ),
    },
}

# The shapes of the link, each a repository of its own.
LINK_CORNERS: dict[str, dict[str, str]] = {
    "shapes": {"shapes/shapes.go": _SHAPES},
    "other_packages": {
        "geo/shape.go": "package geo\n\ntype Shape interface {\n\tArea() float64\n}\n",
        "geo/square.go": (
            "package geo\n\ntype Square struct{}\n\n"
            "func (s Square) Area() float64 { return 1 }\n"
        ),
        "tiles/hex.go": (
            "package tiles\n\ntype Hex struct{}\n\n"
            "func (h *Hex) Area() float64 { return 2 }\n"
        ),
        "solids/solid.go": (
            'package solids\n\nimport "example.com/m/geo"\n\n'
            "type Solid interface {\n\tgeo.Shape\n\tVolume() float64\n}\n\n"
            "type Cube struct{}\n\nfunc (c Cube) Area() float64 { return 6 }\n"
            "func (c Cube) Volume() float64 { return 1 }\n"
        ),
        "solids/solid_test.go": (
            "package solids_test\n\ntype Solid interface{ Weight() int }\n"
        ),
    },
    "negatives": {"shapes/shapes.go": _NEGATIVES},
    "unexported": {
        "store/store.go": (
            "package store\n\ntype Store interface {\n\tget(key string) string\n}\n\n"
            "type mem struct{}\n\nfunc (m mem) get(key string) string { return key }\n"
        ),
        "store/named.go": (
            "package store\n\ntype named struct{}\n\n"
            "func (n named) get(key string) string { return key }\n"
            'func (n named) Name() string { return "n" }\n'
        ),
        "api/api.go": (
            'package api\n\nimport "example.com/m/store"\n\n'
            "type Named interface {\n\tstore.Store\n\tName() string\n}\n"
        ),
        "other/other.go": (
            "package other\n\ntype Fake struct{}\n\n"
            "func (f Fake) get(key string) string { return key }\n"
            'func (f Fake) Name() string { return "f" }\n'
        ),
    },
    "build_variants": {
        "shape/shape.go": (
            "package shape\n\ntype Shape interface {\n\tArea() float64\n}\n\n"
            "type T struct{}\n\ntype U struct{}\n\ntype W struct{}\n\n"
            "type Celsius float64\n\ntype Square struct{}\n\n"
            "func (s Square) Area() float64 { return 3 }\n"
        ),
        "shape/t_windows.go": (
            "package shape\n\nfunc (t T) Area() float64 { return 1 }\n\n"
            "func (u U) Area() float64 { return 1 }\n\n"
            "func (w W) Area() float64 { return 1 }\n"
        ),
        "shape/t_other.go": (
            "//go:build !windows\n\npackage shape\n\n"
            "func (t T) Area() float64 { return 2 }\n\n"
            "func (u U) Area() int { return 2 }\n\n"
            "func (w W) Area() Celsius { return 2 }\n"
        ),
        "shape/i_linux.go": "package shape\n\ntype I interface{ Area() float64 }\n",
        "shape/i_windows.go": "package shape\n\ntype I interface{ Size() int }\n",
        "shape/j.go": "package shape\n\ntype J interface {\n\tI\n\tShape\n}\n",
        "shape/v_linux.go": "package shape\n\ntype V struct{}\n",
        "shape/v_windows.go": "package shape\n\ntype V struct{}\n",
        "shape/v.go": "package shape\n\nfunc (V) Area() float64 { return 1 }\n",
    },
    "cap_at_64": _tagged_embeds(6),
    "past_the_cap": _tagged_embeds(7),
    "undecided": {
        "p/i.go": "package p\n\ntype I interface{ M() }\n",
        "p/t.go": "package p\n\ntype T struct{}\n\nfunc (T) M() {}\n",
        "p/v.go": f"{_UNDECIDED}\n\npackage p\n\ntype V struct{{}}\n\nfunc (V) M() {{}}\n",
    },
    "own_error": {
        "p/e.go": (
            "package p\n\ntype error interface {\n\tFail()\n}\n\n"
            "type Fault interface {\n\terror\n\tCode() int\n}\n\n"
            'type Failure struct{}\n\nfunc (Failure) Error() string { return "" }\n'
            "func (Failure) Code() int { return 1 }\n\n"
            "type Broken struct{}\n\nfunc (Broken) Fail() {}\n"
            "func (Broken) Code() int { return 1 }\n\n"
            "type int = string\n\ntype Sized interface{ Size() int }\n\n"
            'type Box struct{}\n\nfunc (Box) Size() string { return "" }\n'
        ),
        "p/e_test.go": "package p\n\ntype any interface{ Probe() }\n",
    },
    "interface_methods": {
        "p/i.go": (
            "package p\n\ntype A interface {\n\tM()\n}\n\n"
            "type B interface {\n\tA\n\tM()\n}\n\n"
            "type C interface {\n\tA\n\tM()\n}\n\n"
            "type D interface {\n\tB\n\tC\n\tM()\n}\n\n"
            "type E interface {\n\tM()\n}\n\ntype F interface {\n\tE\n\tB\n}\n"
        ),
        "p/a_linux.go": "package p\n\ntype G interface {\n\tN()\n}\n",
        "p/a_other.go": (
            "//go:build !linux\n\npackage p\n\ntype G interface {\n\tN()\n}\n"
        ),
        "p/h.go": "package p\n\ntype H interface {\n\tG\n\tN()\n}\n",
    },
    "cascade": _cascade(40),
    "diamond": _diamond(10),
    "forward_chain": _chain(120, forward=True),
    "backward_chain": _chain(120, forward=False),
    # T has N through the struct it embeds, which only the type checker sees.
    "promoted": {
        "p/p.go": (
            "package p\n\ntype I interface {\n\tM()\n\tN()\n}\n\n"
            "type S struct{}\n\nfunc (S) N() {}\n\n"
            "type T struct {\n\tS\n}\n\nfunc (T) M() {}\n\nvar _ I = T{}\n"
        ),
    },
    "cycle": {
        "p/c.go": (
            "package p\n\ntype A interface {\n\tB\n\tM()\n}\n\n"
            "type B interface {\n\tA\n\tM()\n}\n\n"
            "type T struct{}\n\nfunc (T) M() {}\n"
        ),
    },
    **{f"corner_{name}": files for name, files in CORNERS.items()},
    **{f"handoff_{name}": files for name, files in GO_SECTION_FIXTURES.items()},
    **{f"held_{name}": files for name, files in HELD_CORNERS.items()},
}


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    # The names decide on these; the type checker's own tests follow.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


@pytest.fixture
def go_previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({L.GO}))


class Indexed:
    """A repository indexed afresh: its updater, the `index.txt` its run
    wrote and its stored graph, each as lines."""

    def __init__(self, repo: Path, scratch: Path, spec: str) -> None:
        parsers, queries = load_parsers()
        if L.GO not in parsers:
            pytest.skip("go parser not available")
        with _embedded_graph(scratch / "graph.sqlite") as ingestor:
            self.updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=scratch / "state",
                handoff_dir=scratch / "handoffs",
                index_engine=parse_index_engine(spec),
            )
            self.updater.run(force=True)
            export = json.loads(
                json.dumps(ingestor.export_graph_to_dict(), ensure_ascii=False)
            )
        index = (scratch / "handoffs" / _INDEX).read_text(encoding=cs.ENCODING_UTF8)
        self.index = index.splitlines()
        self.graph = canonical(export, repo)


def _both(repo: Path, scratch: Path) -> tuple[Indexed, Indexed]:
    return (
        Indexed(repo, scratch / "python", L.PYTHON),
        Indexed(repo, scratch / "rust", f"{L.GO}=rust"),
    )


def _assert_same(python: Indexed, rust: Indexed) -> None:
    for name, expected, found in (
        ("index.txt", python.index, rust.index),
        ("graph", python.graph, rust.graph),
    ):
        differs = difference(expected, found)
        assert not differs, (
            f"{name}: {len(differs)} lines differ, - Python's, + the engine's:\n"
            + "\n".join(differs[:_SHOWN])
        )


class Links:
    """Each link a test's runs took from the engine, by the run's updater:
    a run that never asked would compare Python with itself. The `both`
    engine mode indexes a compared repository twice more, with updaters of
    its own."""

    def __init__(self) -> None:
        self.made: list[tuple[set[tuple[str, str]], GoLinkParts]] = []

    def of(self, updater: GraphUpdater) -> list[GoLinkParts]:
        proven = updater.factory.definition_processor.go_proven_pairs
        return [link for held, link in self.made if held is proven]


@pytest.fixture
def linked(monkeypatch: pytest.MonkeyPatch) -> Links:
    made = Links()
    real = go_engine.hand_back_link

    def counted(
        link: GoLinkParts,
        into: go_engine.GoLinkRegistries,
        sink: go_engine.IngestorProtocol,
    ) -> None:
        made.made.append((into.proven, link))
        real(link, into, sink)

    monkeypatch.setattr(go_engine, "hand_back_link", counted)
    return made


class LinkTables(NamedTuple):
    """The tables the link fills that the index and the graph do not show:
    the predeclared names each package declares, the interfaces each build
    declares again, the methods build variants share, each pair's builds
    and the implementers of each interface."""

    shadows: dict[str, frozenset[str]]
    declaration_variants: dict[str, tuple[str, ...]]
    variant_methods: dict[str, dict[str, list[str]]]
    pair_builds: dict[tuple[str, str], Expr]
    implementers: dict[str, set[str]]


def _tables(indexed: Indexed) -> LinkTables:
    dp = indexed.updater.factory.definition_processor
    return LinkTables(
        shadows=dict(dp.go_builtin_shadows),
        declaration_variants=dict(dp.go_declaration_variants),
        variant_methods=dict(dp.go_variant_methods),
        pair_builds=dict(dp.go_pair_builds),
        implementers={
            qn: set(found) for qn, found in dp.interface_implementers.items()
        },
    )


def _go_kinds(lines: list[str], kind: cs.HandoffKind) -> list[str]:
    return [line for line in lines if line.startswith(f"{kind}\t")]


_LINK_BUCKETS: dict[str, tuple[str, ...]] = {
    "core_shapes": (
        "shapes",
        "other_packages",
        "negatives",
        "unexported",
        "own_error",
        "interface_methods",
        "promoted",
        "cycle",
    ),
    "builds_and_chains": (
        "build_variants",
        "cap_at_64",
        "past_the_cap",
        "undecided",
        "cascade",
        "diamond",
        "forward_chain",
        "backward_chain",
    ),
    "pass2_corners": tuple(
        sorted(f"corner_{name}" for name in CORNERS if not name.startswith("handoff_"))
    ),
    "handoff_and_held": (
        *sorted(f"handoff_{name}" for name in GO_SECTION_FIXTURES),
        *sorted(f"held_{name}" for name in HELD_CORNERS),
    ),
}


@pytest.mark.usefixtures("go_previewed")
class TestTheEnginesLinkIsPythons:
    @pytest.mark.parametrize("bucket", sorted(_LINK_BUCKETS))
    def test_on_each_shape_of_the_link(
        self, bucket: str, tmp_path: Path, linked: Links
    ) -> None:
        for corner in _LINK_BUCKETS[bucket]:
            case_dir = tmp_path / corner
            repo = _write(case_dir / "repo", LINK_CORNERS[corner])

            python, rust = _both(repo, case_dir)

            assert len(linked.of(rust.updater)) == 1, corner
            _assert_same(python, rust)

    def test_the_shapes_hold_what_the_link_decides(
        self, tmp_path: Path, linked: Links
    ) -> None:
        # The comparison above would pass on two empty links: these do not.
        files = {
            f"{name}/{rel}": text
            for name in ("shapes", "past_the_cap", "undecided", "interface_methods")
            for rel, text in LINK_CORNERS[name].items()
        }
        repo = _write(tmp_path / "repo", files)

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        (link,) = linked.of(rust.updater)
        marks = {
            dict(properties)[cs.KEY_QUALIFIED_NAME]: dict(properties)[
                cs.KEY_IMPLEMENTERS_UNKNOWN
            ]
            for _label, properties in link.nodes
        }
        assert marks["demo.past_the_cap.p.j.J"] == cs.GoImplementersUnknown.BUILDS
        assert marks["demo.undecided.p.i.I"] == cs.GoImplementersUnknown.CONSTRAINT
        square = ("demo.shapes.shapes.shapes.Shape", "demo.shapes.shapes.shapes.Square")
        assert square in link.guessed
        rel_types = {row[2] for row in link.relationships}
        assert rel_types == {
            cs.RelationshipType.IMPLEMENTS,
            cs.RelationshipType.INHERITS,
            cs.RelationshipType.OVERRIDES,
        }
        assert _go_kinds(rust.index, cs.HandoffKind.GO_IMPLEMENTS)
        assert _go_kinds(rust.index, cs.HandoffKind.GO_INTERFACE)

    def test_what_another_language_holds_under_a_go_module_counts_as_in_python(
        self, tmp_path: Path, linked: Links
    ) -> None:
        for corner in sorted(HELD_CORNERS):
            case_dir = tmp_path / corner
            repo = _write(case_dir / "repo", HELD_CORNERS[corner])

            python, rust = _both(repo, case_dir)

            assert len(linked.of(rust.updater)) == 1, corner
            tables = _tables(rust)
            assert tables == _tables(python), corner
            # The C# declaration is one of the package's to the link.
            match corner:
                case "embed":
                    assert not tables.implementers.get("demo.Core.Util.ReadCloser")
                case "shadow":
                    assert "error" in tables.shadows["Core:util"]
                case "variant":
                    (group,) = tables.declaration_variants.values()
                    assert "demo.Core.Util.Shape" in group

    def test_on_every_go_snippet_the_tests_write(
        self, tmp_path: Path, linked: Links
    ) -> None:
        snippets = _go_snippets()
        files = {
            f"s{index:04d}/s.go": source.decode(cs.ENCODING_UTF8, errors="replace")
            for index, source in enumerate(snippets)
        }
        repo = _write(tmp_path / "repo", files)

        python, rust = _both(repo, tmp_path)

        assert len(snippets) > 400
        (link,) = linked.of(rust.updater)
        # The corpus must keep exercising the link.
        assert len(link.guessed) > 100
        assert len(link.nodes) > 100
        _assert_same(python, rust)


def _go_types_or_skip() -> None:
    if shutil.which("go") is None or not go_frontend_available():
        pytest.skip("go toolchain not available")


_GO_TYPES_BUCKETS: dict[str, tuple[str, ...]] = {
    "core": ("shapes", "other_packages", "negatives"),
    "advanced": ("unexported", "build_variants", "promoted"),
}


@pytest.mark.usefixtures("go_previewed")
class TestWithTheTypeChecker:
    @pytest.mark.parametrize("bucket", sorted(_GO_TYPES_BUCKETS))
    def test_its_proven_pairs_join_as_pythons_do(
        self,
        bucket: str,
        tmp_path: Path,
        linked: Links,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _go_types_or_skip()
        monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
        for corner in _GO_TYPES_BUCKETS[bucket]:
            case_dir = tmp_path / corner
            repo = _write(
                case_dir / "repo", {**LINK_CORNERS[corner], "go.mod": _GO_TYPES_MODULE}
            )

            python, rust = _both(repo, case_dir)

            (link,) = linked.of(rust.updater)
            if not link.proven:
                pytest.skip("the go/types helper could not build here")
            proven = [
                line
                for line in _go_kinds(python.index, cs.HandoffKind.GO_IMPLEMENTS)
                if cs.GoPairSource.PROVEN in line
            ]
            assert proven, corner
            _assert_same(python, rust)

    def test_a_module_it_failed_on_keeps_the_name_match(
        self, tmp_path: Path, linked: Links, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A module that does not type-check is degraded: its pairs are
        # matched by name on both sides.
        _go_types_or_skip()
        monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
        broken = {
            **LINK_CORNERS["shapes"],
            "shapes/broken.go": 'package shapes\n\nvar x int = "no"\n',
            "go.mod": _GO_TYPES_MODULE,
        }
        repo = _write(tmp_path / "repo", broken)

        python, rust = _both(repo, tmp_path)

        (link,) = linked.of(rust.updater)
        assert link.guessed
        _assert_same(python, rust)


@pytest.mark.usefixtures("go_previewed")
class TestTheRunTakesTheEnginesLink:
    def test_a_pair_the_engine_leaves_out_leaves_the_graph_and_the_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Python's own link never runs: only the engine's rows and pairs
        # reach the run, so a pair dropped from them is gone.
        real = go_engine.hand_back_link
        first: list[set[tuple[str, str]]] = []

        def without_circle(
            link: GoLinkParts,
            into: go_engine.GoLinkRegistries,
            sink: go_engine.IngestorProtocol,
        ) -> None:
            first.append(into.proven)
            if into.proven is first[0]:
                link = link._replace(
                    relationships=[
                        row for row in link.relationships if "Circle" not in row[1]
                    ],
                    guessed=[pair for pair in link.guessed if "Circle" not in pair[1]],
                )
            real(link, into, sink)

        monkeypatch.setattr(go_engine, "hand_back_link", without_circle)
        repo = _write(tmp_path / "repo", LINK_CORNERS["shapes"])

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        implements = _go_kinds(rust.index, cs.HandoffKind.GO_IMPLEMENTS)
        assert [line for line in implements if "Square" in line]
        assert not [line for line in implements if "Circle" in line]
        assert any("Square" in line and "IMPLEMENTS" in line for line in rust.graph)
        assert not any("Circle" in line and "IMPLEMENTS" in line for line in rust.graph)

    def test_pythons_join_and_link_do_not_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: Links
    ) -> None:
        # Recorded, not refused: the `both` engine mode's all-Python scratch
        # run, after this test's own, runs Python's link.
        from codebase_rag.parsers.go.interface_ingest import GoInterfaceMixin

        ran: list[GoInterfaceMixin] = []
        real = GoInterfaceMixin.link_go_interfaces

        def recorded(
            processor: GoInterfaceMixin,
            analysed_roots: frozenset[str],
            checked_files: frozenset[str],
            compared: frozenset[str],
        ) -> int:
            ran.append(processor)
            return real(processor, analysed_roots, checked_files, compared)

        monkeypatch.setattr(GoInterfaceMixin, "link_go_interfaces", recorded)
        repo = _write(tmp_path / "repo", LINK_CORNERS["negatives"])

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        assert len(linked.of(rust.updater)) == 1
        assert rust.updater.factory.definition_processor not in ran
        # The engine joined and linked, and nothing of Python's join did.
        assert rust.updater.factory.definition_processor.go_guessed_pairs

    # On a build that lists no language: Go's own lists it since step 10.
    @pytest.mark.usefixtures("engine_lists_nothing")
    def test_without_a_preview_no_run_asks_the_engine(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: Links
    ) -> None:
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset())
        Indexed(
            _write(tmp_path / "no_preview_repo", LINK_CORNERS["shapes"]),
            tmp_path / "no_preview",
            f"{L.GO}=rust",
        )
        assert linked.made == []


def _engine_link(repo: Path, threads: int) -> GoLinkParts:
    """The engine's link of every Go file of `repo`, on `threads`, with no
    type checker run."""
    files = sorted(
        (path.relative_to(repo).as_posix(), path)
        for path in repo.rglob("*")
        if path.is_file()
    )
    claims = [
        engine_frame.ModuleClaim(index, rel, L.GO)
        for index, (rel, _path) in enumerate(files)
        if rel.endswith(cs.EXT_GO)
    ]
    made = engine_frame.new_engine(threads)
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_frame, "engine", lambda: made)
        parts, held = go_engine.go_index(
            repo, _PROJECT, dict(files), claims, [], None, None
        )
        return go_engine.go_link(
            held, parts.imports, (), go_engine.GoFacts((), (), (), ())
        )


@pytest.fixture(scope="module")
def link_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    files = {
        f"s{index:04d}/s.go": source.decode(cs.ENCODING_UTF8, errors="replace")
        for index, source in enumerate(_go_snippets())
    }
    files.update(
        (f"c_{corner}/{rel}", text)
        for corner, corner_files in LINK_CORNERS.items()
        for rel, text in corner_files.items()
        if rel.endswith(cs.EXT_GO)
    )
    return _write(tmp_path_factory.mktemp("go_link") / "repo", files)


class TestTheEnginesLinkIsTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(
        self, link_repo: Path, tmp_path: Path
    ) -> None:
        one = _engine_link(link_repo, 1)

        assert len(one.relationships) > 500
        assert _engine_link(link_repo, 2) == one
        assert _engine_link(link_repo, 0) == one

        # Same at another path and under another hash seed.
        moved = tmp_path / "elsewhere" / "repo"
        shutil.copytree(link_repo, moved)
        written = []
        for seed, repo in (("1", link_repo), ("4242", moved)):
            out = tmp_path / f"link-{seed}.txt"
            subprocess.run(
                [sys.executable, "-c", _CHILD, str(repo), str(out)],
                check=True,
                cwd=_REPO_ROOT,
                env={**os.environ, "PYTHONHASHSEED": seed},
                timeout=_CHILD_TIMEOUT_SECONDS,
            )
            written.append(out.read_bytes())

        assert written[0] == written[1]
        assert written[0].count(b"\n") > 500


# Writes the engine's link of a repository, as the hand-back takes it, in a
# process of its own: its hash seed and its path are the test's.
_CHILD = r"""
import sys
from pathlib import Path
from codebase_rag import constants as cs, engine_frame, go_engine
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted((p.relative_to(repo).as_posix(), p) for p in repo.rglob("*") if p.is_file())
claims = [engine_frame.ModuleClaim(i, rel, cs.SupportedLanguage.GO)
          for i, (rel, _p) in enumerate(files) if rel.endswith(cs.EXT_GO)]
parts, held = go_engine.go_index(repo, "demo", dict(files), claims, [], None, None)
link = go_engine.go_link(held, parts.imports, (), go_engine.GoFacts((), (), (), ()))
lines = [repr(row) for row in link.relationships]
lines += [repr(row) for row in link.nodes]
lines += [repr(link.proven), repr(link.guessed)]
lines += [repr(item) for item in sorted(link.parents.items())]
lines += [repr(item) for item in sorted(link.pair_builds.items())]
lines += [repr((scope, sorted(names))) for scope, names in sorted(link.shadows.items())]
lines += [repr(item) for item in sorted(link.variant_methods.items())]
lines += [repr(item) for item in sorted(link.declaration_variants.items())]
lines += [repr(item) for item in parts.interfaces.items()]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
"""


class TestTheNames:
    def test_the_rows_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, cs.EG_RUST_GO_LINK):
            pytest.skip("the extension lacks the Go engine's link")
        names = {
            "INTERFACE": cs.NodeLabel.INTERFACE,
            "METHOD": cs.NodeLabel.METHOD,
            "CLASS": cs.NodeLabel.CLASS,
            "IMPLEMENTS": cs.RelationshipType.IMPLEMENTS,
            "INHERITS": cs.RelationshipType.INHERITS,
            "OVERRIDES": cs.RelationshipType.OVERRIDES,
            "KEY_QUALIFIED_NAME": cs.KEY_QUALIFIED_NAME,
            "KEY_RESOLUTION": cs.KEY_RESOLUTION,
            "KEY_BASE_INDEX": cs.KEY_BASE_INDEX,
            "KEY_IMPLEMENTERS_UNKNOWN": cs.KEY_IMPLEMENTERS_UNKNOWN,
            "HEURISTIC": cs.EdgeResolution.HEURISTIC,
            "BUILDS": cs.GoImplementersUnknown.BUILDS,
            "EMBEDS": cs.GoImplementersUnknown.EMBEDS,
            "CONSTRAINT": cs.GoImplementersUnknown.CONSTRAINT,
        }
        assert dict(type(made).GO_LINK_NAMES) == names

        types, aliases, interfaces = type(made).GO_PREDECLARED
        assert frozenset(types) == cs.GO_PREDECLARED_TYPES
        assert dict(aliases) == cs.GO_PREDECLARED_ALIASES
        held: defaultdict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]] = (
            defaultdict(list)
        )
        for name, methods in interfaces:
            held[name] = [
                (method, tuple(params), tuple(results))
                for method, params, results in methods
            ]
        assert held == {
            name: list(methods)
            for name, methods in cs.GO_BUILTIN_INTERFACE_METHODS.items()
        }
