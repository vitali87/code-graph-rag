"""Go implicit interface satisfaction on the tree-sitter path (issue #2483).

A Go type implements an interface by having its methods, with no clause
naming it. The graph used to record none of that: the interface's method set
had no nodes, no type IMPLEMENTS any interface, and `s.Area()` through a
`Shape` bound to one implementation picked by name, leaving the others with no
caller. Every case indexes a small module through the real parsers with the
go/types frontend off, which is what most installs run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from filelock import FileLock

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.checkout_state import state_file
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.graph_query import QueryFn
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.go import interfaces as go_ifaces
from codebase_rag.parsers.go.builds import Expr
from codebase_rag.parsers.go_frontend import GoCallSite, GoImplements, GoSemanticFacts
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_relationships,
    shared_session_dir,
)
from codebase_rag.tests.test_rename_op import RecordedGraph, _write
from codebase_rag.tests.test_rename_op import _index as _rename_index
from codebase_rag.utils import qn_markers
from evals.cgr_graph import _StatefulIngestor

# Every go/types test here shares one helper build per session, one helper
# run per tree and GOOS (`_one_real_go_run_per_tree`) and one `go vet` per
# tree and GOOS; every index, the fingerprint's tool and grammar versions.
pytestmark = pytest.mark.usefixtures(
    "one_go_helper_per_session",
    "fingerprint_inputs_once_per_session",
    "_one_real_go_run_per_tree",
    "_shared_vet_cache",
)


def _query(graph: RecordedGraph) -> QueryFn:
    # The recording graph spelled as the query function a rename takes.
    return lambda query, params: graph.fetch_all(
        query, dict(params) if params is not None else None
    )


SHAPES = """package shapes

type Shape interface {
\tArea() float64
}

type Square struct{ S float64 }

func (s Square) Area() float64 { return s.S * s.S }

type Circle struct{ R float64 }

func (c *Circle) Area() float64 { return 3.14 * c.R * c.R }

type NotAShape struct{}

func (n NotAShape) Perimeter() float64 { return 0 }

func Total(shapes []Shape) float64 {
\tt := 0.0
\tfor _, s := range shapes {
\t\tt += s.Area()
\t}
\treturn t
}
"""


def _index(
    root: Path,
    files: dict[str, str],
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    module: str | None = None,
) -> str:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root.mkdir(parents=True)
    (root / "go.mod").write_text(
        f"module {module or root.name}\n\ngo 1.22\n", encoding="utf-8"
    )
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    create_and_run_updater(root, mock_ingestor, skip_if_missing="go")
    return root.name


def _edges(
    mock_ingestor: MagicMock, rel: cs.RelationshipType
) -> dict[tuple[str, str], dict]:
    edges: dict[tuple[str, str], dict] = {}
    for c in get_relationships(mock_ingestor, rel.value):
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        edges[(c.args[0][2], c.args[2][2])] = dict(props or {})
    return edges


def _node_labels(mock_ingestor: MagicMock) -> dict[str, str]:
    return {
        str(c.args[1][cs.KEY_QUALIFIED_NAME]): str(c.args[0])
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if cs.KEY_QUALIFIED_NAME in c.args[1]
    }


def _implementers(mock_ingestor: MagicMock, interface_qn: str) -> set[str]:
    return {
        source
        for source, target in _edges(mock_ingestor, cs.RelationshipType.IMPLEMENTS)
        if target == interface_qn
    }


# --- across files and packages ---------------------------------------------

GEO_SHAPE = """package geo

type Shape interface {
\tArea() float64
}

func Sum(shapes ...Shape) float64 {
\tt := 0.0
\tfor _, s := range shapes {
\t\tt += s.Area()
\t}
\treturn t
}
"""

GEO_SQUARE = """package geo

type Square struct{ S float64 }

func (s Square) Area() float64 { return s.S * s.S }
"""

HEX = """package tiles

type Hex struct{ R float64 }

func (h *Hex) Area() float64 { return 2.6 * h.R * h.R }
"""

SOLIDS = """package solids

import "example.com/goapp/geo"

type Solid interface {
\tgeo.Shape
\tVolume() float64
}

type Cube struct{ S float64 }

func (c Cube) Area() float64   { return 6 * c.S * c.S }
func (c Cube) Volume() float64 { return c.S * c.S * c.S }
"""

# --- what must not implement, or be dispatched to ---------------------------

NEGATIVES = """package shapes

import "fmt"

type Shape interface {
\tArea() float64
\tPerimeter() float64
}

type Scaler interface {
\tScale(f float64)
}

type Anything interface{}

type Whatever interface {
\tany
}

type Named interface {
\tfmt.Stringer
\tName() string
}

type Number interface {
\t~int | ~float64
\tString() string
}

type Fault interface {
\terror
\tCode() int
}

type Square struct{ S float64 }

func (s Square) Area() float64      { return s.S * s.S }
func (s Square) Perimeter() float64 { return 4 * s.S }
func (s Square) Name() string       { return "square" }
func (s Square) String() string     { return "square" }

// Area only: a Shape needs Perimeter too.
type Disc struct{ R float64 }

func (d Disc) Area() float64 { return 3.14 * d.R * d.R }

// Scale with no factor is not Scale(f float64).
type Zoom struct{}

func (z Zoom) Scale() {}

// The same names as Shape's, with other parameter counts.
type Painter struct{}

func (p Painter) Area(layers int) float64    { return 0 }
func (p Painter) Perimeter(dash int) float64 { return 0 }

type Failure struct{}

func (f Failure) Error() string { return "failed" }
func (f Failure) Code() int     { return 1 }

func Measure(s Shape) float64 { return s.Area() + s.Perimeter() }

func Direct() float64 {
\tsq := Square{S: 2}
\treturn sq.Area()
}
"""

GUESSED = """package shapes

type Shape interface {
\tArea() float64
}

func load() []Shape { return nil }

func Guess() float64 {
\tt := 0.0
\tfor _, s := range load() {
\t\tt += s.Area()
\t}
\treturn t
}
"""

IMPLS = """package shapes

type Square struct{ S float64 }

func (s Square) Area() float64 { return s.S * s.S }

type Circle struct{ R float64 }

func (c *Circle) Area() float64 { return 3.14 * c.R * c.R }
"""

FIELDS = """package logs

type Formatter interface {
\tFormat(e *Entry) ([]byte, error)
}

type Logger struct {
\tFormatter Formatter
}

type Entry struct {
\tLogger *Logger
}

type JSONFormatter struct{}

func (f *JSONFormatter) Format(e *Entry) ([]byte, error) { return nil, nil }

type TextFormatter struct{}

func (f *TextFormatter) Format(e *Entry) ([]byte, error) { return nil, nil }

func (entry *Entry) write() {
\t_, _ = entry.Logger.Formatter.Format(entry)
}

type Handler interface {
\tServeHTTP(code int)
}

type HandlerFunc func(code int)

func (f HandlerFunc) ServeHTTP(code int) { f(code) }
"""

# --- unexported methods keep their package (PR #3360 review) ---------------

STORE = """package store

type Store interface {
\tget(key string) string
}

type mem struct{}

func (m mem) get(key string) string { return key }

func Lookup(s Store) string { return s.get("k") }
"""

API = """package api

import "example.com/unexp/store"

type Named interface {
\tstore.Store
\tName() string
}
"""

STORE_NAMED = """package store

type named struct{}

func (n named) get(key string) string { return key }
func (n named) Name() string          { return "named" }
"""

OTHER = """package other

type Fake struct{}

func (f Fake) get(key string) string { return key }
func (f Fake) Name() string          { return "fake" }
"""


def test_interface_methods_implementers_overrides_and_dispatch(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Core SHAPES: METHOD node, DEFINES_METHOD, value & pointer IMPLEMENTS,
    # unique OVERRIDES, range & interface-param CALLS fan-out.
    sh_ing = MagicMock()
    source = SHAPES + "\nfunc Twice(s Shape) float64 { return 2 * s.Area() }\n"
    sh_proj = _index(temp_repo / "goiface", {"shapes.go": source}, sh_ing, monkeypatch)
    pkg = f"{sh_proj}.shapes"
    assert _node_labels(sh_ing).get(f"{pkg}.Shape.Area") == cs.NodeLabel.METHOD
    assert (f"{pkg}.Shape", f"{pkg}.Shape.Area") in _edges(
        sh_ing, cs.RelationshipType.DEFINES_METHOD
    )
    implements = _edges(sh_ing, cs.RelationshipType.IMPLEMENTS)
    for implementer in ("Square", "Circle"):
        edge = (f"{pkg}.{implementer}", f"{pkg}.Shape")
        assert edge in implements, implements
        assert implements[edge][cs.KEY_RESOLUTION] == cs.EdgeResolution.HEURISTIC
    assert (f"{pkg}.NotAShape", f"{pkg}.Shape") not in implements
    overriding = sorted(
        method
        for method, base in _edges(sh_ing, cs.RelationshipType.OVERRIDES)
        if base == f"{pkg}.Shape.Area"
    )
    assert overriding == [f"{pkg}.Circle.Area", f"{pkg}.Square.Area"]
    total_calls = {
        callee: props[cs.KEY_RESOLUTION]
        for (caller, callee), props in _edges(sh_ing, cs.RelationshipType.CALLS).items()
        if caller == f"{pkg}.Total"
    }
    assert total_calls == {
        f"{pkg}.Shape.Area": cs.EdgeResolution.EXACT,
        f"{pkg}.Square.Area": cs.EdgeResolution.HEURISTIC,
        f"{pkg}.Circle.Area": cs.EdgeResolution.HEURISTIC,
    }
    all_calls = _edges(sh_ing, cs.RelationshipType.CALLS)
    for callee in ("Shape.Area", "Square.Area", "Circle.Area"):
        assert (f"{pkg}.Twice", f"{pkg}.{callee}") in all_calls, all_calls

    # 2. Field-typed interface receiver and func-type implementer.
    fld_ing = MagicMock()
    fld_pkg = f"{_index(temp_repo / 'gofields', {'logs.go': FIELDS}, fld_ing, monkeypatch)}.logs"
    fld_calls = {
        callee
        for caller, callee in _edges(fld_ing, cs.RelationshipType.CALLS)
        if caller == f"{fld_pkg}.Entry.write"
    }
    assert fld_calls == {
        f"{fld_pkg}.Formatter.Format",
        f"{fld_pkg}.JSONFormatter.Format",
        f"{fld_pkg}.TextFormatter.Format",
    }
    assert (f"{fld_pkg}.HandlerFunc", f"{fld_pkg}.Handler") in _edges(
        fld_ing, cs.RelationshipType.IMPLEMENTS
    )

    # 3. Cross-file & cross-package satisfaction, embedded interface INHERITS,
    # and variadic interface parameter dispatch.
    app_ing = MagicMock()
    goapp = _index(
        temp_repo / "goapp",
        {
            "geo/shape.go": GEO_SHAPE,
            "geo/square.go": GEO_SQUARE,
            "tiles/hex.go": HEX,
            "solids/solid.go": SOLIDS,
        },
        app_ing,
        monkeypatch,
        "example.com/goapp",
    )
    app_impl = _edges(app_ing, cs.RelationshipType.IMPLEMENTS)
    shape, solid = f"{goapp}.geo.shape.Shape", f"{goapp}.solids.solid.Solid"
    assert (f"{goapp}.geo.square.Square", shape) in app_impl
    assert (f"{goapp}.tiles.hex.Hex", shape) in app_impl
    assert (f"{goapp}.solids.solid.Cube", shape) in app_impl
    assert (solid, shape) in _edges(app_ing, cs.RelationshipType.INHERITS)
    assert (f"{goapp}.solids.solid.Cube", solid) in app_impl
    assert (f"{goapp}.geo.square.Square", solid) not in app_impl
    assert (f"{goapp}.tiles.hex.Hex", solid) not in app_impl
    sum_calls = {
        callee
        for caller, callee in _edges(app_ing, cs.RelationshipType.CALLS)
        if caller == f"{goapp}.geo.shape.Sum"
    }
    assert sum_calls == {
        f"{goapp}.geo.shape.Shape.Area",
        f"{goapp}.geo.square.Square.Area",
        f"{goapp}.tiles.hex.Hex.Area",
        f"{goapp}.solids.solid.Cube.Area",
    }

    # 4. A guessed interface callee is never fanned out to implementers.
    g_ing = MagicMock()
    g_proj = _index(
        temp_repo / "goguess",
        {"shape.go": GUESSED, "impl.go": IMPLS},
        g_ing,
        monkeypatch,
    )
    g_calls = {
        callee: props[cs.KEY_RESOLUTION]
        for (caller, callee), props in _edges(g_ing, cs.RelationshipType.CALLS).items()
        if caller == f"{g_proj}.shape.Guess" and callee.endswith(".Area")
    }
    assert g_calls == {f"{g_proj}.shape.Shape.Area": cs.EdgeResolution.HEURISTIC}
    assert _implementers(g_ing, f"{g_proj}.shape.Shape") == {
        f"{g_proj}.impl.Square",
        f"{g_proj}.impl.Circle",
    }


def test_negative_satisfaction_and_unexported_method_scoping(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Missing method, arity mismatch, empty interfaces, unknown embeds,
    # type-set constraints, predeclared error embed, and concrete receivers.
    neg_ing = MagicMock()
    neg = f"{_index(temp_repo / 'goneg', {'shapes.go': NEGATIVES}, neg_ing, monkeypatch)}.shapes"
    assert _implementers(neg_ing, f"{neg}.Shape") == {f"{neg}.Square"}
    assert _implementers(neg_ing, f"{neg}.Scaler") == set()
    assert _implementers(neg_ing, f"{neg}.Anything") == set()
    assert _implementers(neg_ing, f"{neg}.Whatever") == set()
    assert _implementers(neg_ing, f"{neg}.Named") == set()
    assert _implementers(neg_ing, f"{neg}.Number") == set()
    assert _implementers(neg_ing, f"{neg}.Fault") == {f"{neg}.Failure"}
    measure_calls = {
        callee
        for caller, callee in _edges(neg_ing, cs.RelationshipType.CALLS)
        if caller == f"{neg}.Measure"
    }
    assert measure_calls == {
        f"{neg}.Shape.Area",
        f"{neg}.Shape.Perimeter",
        f"{neg}.Square.Area",
        f"{neg}.Square.Perimeter",
    }
    neg_ov = _edges(neg_ing, cs.RelationshipType.OVERRIDES)
    assert not any(
        source.startswith((f"{neg}.Painter.", f"{neg}.Disc."))
        for source, _target in neg_ov
    ), neg_ov
    direct_calls = {
        callee
        for caller, callee in _edges(neg_ing, cs.RelationshipType.CALLS)
        if caller == f"{neg}.Direct"
    }
    assert direct_calls == {f"{neg}.Square.Area"}

    # 2. Unexported methods (direct and embedded) stay scoped to their package.
    un_ing = MagicMock()
    unexp = _index(
        temp_repo / "unexp",
        {
            "store/store.go": STORE,
            "store/named.go": STORE_NAMED,
            "api/api.go": API,
            "other/other.go": OTHER,
        },
        un_ing,
        monkeypatch,
        "example.com/unexp",
    )
    store = f"{unexp}.store.store.Store"
    assert _implementers(un_ing, store) == {
        f"{unexp}.store.store.mem",
        f"{unexp}.store.named.named",
    }
    un_ov = _edges(un_ing, cs.RelationshipType.OVERRIDES)
    assert (f"{unexp}.store.store.mem.get", f"{store}.get") in un_ov
    assert not any(source.startswith(f"{unexp}.other.") for source, _target in un_ov), (
        un_ov
    )
    lookup_calls = {
        callee
        for caller, callee in _edges(un_ing, cs.RelationshipType.CALLS)
        if caller == f"{unexp}.store.store.Lookup"
    }
    assert f"{unexp}.other.other.Fake.get" not in lookup_calls
    assert f"{unexp}.store.store.mem.get" in lookup_calls
    assert _implementers(un_ing, f"{unexp}.api.api.Named") == {
        f"{unexp}.store.named.named"
    }


# --- with the go/types frontend's facts -------------------------------------


def _position(source: str, needle: str, offset: int = 0) -> tuple[int, int]:
    # (1-based line, 0-based byte column) of `needle`'s first occurrence,
    # shifted `offset` characters into it.
    for line_no, line in enumerate(source.splitlines(), 1):
        if (index := line.find(needle)) >= 0:
            return line_no, len(line[: index + offset].encode("utf-8"))
    raise AssertionError(needle)


def _compared(rel: str, source: str) -> frozenset[tuple[str, int, int]]:
    # Every package-level type a go/types run compares in `source`, as the
    # helper reports them: the declaring identifier of each non-generic
    # `type` and its non-empty interfaces alike.
    return frozenset(
        (rel, *_position(source, f"type {name} ", len("type ")))
        for name in re.findall(r"^type (\w+) ", source, re.MULTILINE)
    )


def _gotypes(
    monkeypatch: pytest.MonkeyPatch,
    call_sites: dict[tuple[str, int, int, str], GoCallSite],
    implementers: tuple[str, ...],
) -> None:
    from codebase_rag.parsers.frontends import go as go_fe

    shape_line, shape_col = _position(SHAPES, "Shape interface")
    implements = [
        GoImplements(
            "shapes.go",
            *_position(SHAPES, f"{name} struct"),
            "shapes.go",
            shape_line,
            shape_col,
        )
        for name in implementers
    ]
    facts = GoSemanticFacts(
        call_sites=call_sites,
        external_sites=set(),
        implements=implements,
        analysed_modules=(".",),
        checked_files=frozenset({"shapes.go"}),
        compared_types=_compared("shapes.go", SHAPES),
    )
    monkeypatch.setattr(go_fe, "go_frontend_available", lambda: True)
    monkeypatch.setattr(go_fe, "run_go_frontend", lambda repo_path, ignored_dirs: facts)
    # The same answer from the engine's driver, which Go on Rust reads.
    monkeypatch.setattr(go_fe, "engine_go_facts", lambda repo_path, ignored_dirs: facts)


def _index_with_gotypes(
    root: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> str:
    root.mkdir(parents=True)
    (root / "go.mod").write_text(f"module {root.name}\n\ngo 1.22\n", encoding="utf-8")
    (root / "shapes.go").write_text(SHAPES, encoding="utf-8")
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    create_and_run_updater(root, mock_ingestor, skip_if_missing="go")
    return f"{root.name}.shapes"


# --- incremental runs --------------------------------------------------------

INCREMENTAL = {
    "shape.go": """package shapes

import "fmt"

type Shape interface {
\tArea() float64
}

type Solid interface {
\tShape
\tVolume() float64
}

type Named interface {
\tfmt.Stringer
\tName() string
}
""",
    "square.go": """package shapes

type Square struct{ S float64 }

func (s Square) Area() float64 { return s.S * s.S }
func (s Square) Name() string  { return "square" }

type Cube struct{ S float64 }

func (c *Cube) Area() float64   { return 6 * c.S * c.S }
func (c *Cube) Volume() float64 { return c.S * c.S * c.S }
""",
}

CONTRACT_ONE = """package one

type Contract interface {
\tFirst() int
}
"""

CONTRACT_TWO = """package two

type Contract interface {
\tSecond() int
}
"""

BOTH = """package outer

import (
\ta "example.com/both/one"
\tb "example.com/both/two"
)

type Both interface {
\ta.Contract
\tb.Contract
}
"""

PARTS = """package impl

type Full struct{}

func (f Full) First() int  { return 1 }
func (f Full) Second() int { return 2 }

type Half struct{}

func (h Half) First() int { return 1 }
"""


def _incremental_implements(
    store: _StatefulIngestor,
) -> set[tuple[str, str, str]]:
    return {
        (
            str(key[1]),
            str(key[4]),
            str(store.edge_props.get(key, {}).get(cs.KEY_RESOLUTION)),
        )
        for key in store.keyed_edges
        if key[2] == cs.RelationshipType.IMPLEMENTS.value
    }


def _incremental_index(store: _StatefulIngestor, root: Path, force: bool) -> None:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("go parser not available")
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    ).run(force=force)


# --- whose pairs are the compiler's ------------------------------------------

# Put(Celsius) is not Put(int), which the fallback cannot see: Celsius is a
# name of the package's, and as far as names go it may be `= int`.
SINK = """package sink

type Celsius float64

type Sink interface {
\tPut(v int)
}

type Box struct{}

func (b Box) Put(v Celsius) {}
"""

LEGACY = """package legacy

type Shape interface {
\tArea() float64
}

type Tile struct{}

func (t Tile) Area() float64 { return 1 }
"""


def _gotypes_facts(monkeypatch: pytest.MonkeyPatch, facts: GoSemanticFacts) -> None:
    from codebase_rag.parsers.frontends import go as go_fe

    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    monkeypatch.setattr(go_fe, "go_frontend_available", lambda: True)
    monkeypatch.setattr(go_fe, "run_go_frontend", lambda repo_path, ignored_dirs: facts)
    # The same answer from the engine's driver, which Go on Rust reads.
    monkeypatch.setattr(go_fe, "engine_go_facts", lambda repo_path, ignored_dirs: facts)


def test_gotypes_recorded_facts_replace_name_match_and_degraded_fallback(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. go/types call target at interface method fans out as EXACT + OVERLOAD.
    call_line, call_col = _position(SHAPES, "s.Area()", offset=2)
    target_line, target_col = _position(SHAPES, "\tArea() float64", offset=1)
    with monkeypatch.context() as patch:
        _gotypes(
            patch,
            {
                ("shapes.go", call_line, call_col, "Area"): GoCallSite(
                    "Area", "shapes.go", target_line, target_col
                )
            },
            ("Square", "Circle"),
        )
        ing1 = MagicMock()
        pkg1 = _index_with_gotypes(temp_repo / "gt1" / "gotypes", ing1, patch)
        calls1 = {
            callee: props[cs.KEY_RESOLUTION]
            for (caller, callee), props in _edges(
                ing1, cs.RelationshipType.CALLS
            ).items()
            if caller == f"{pkg1}.Total"
        }
        assert calls1 == {
            f"{pkg1}.Shape.Area": cs.EdgeResolution.EXACT,
            f"{pkg1}.Square.Area": cs.EdgeResolution.OVERLOAD,
            f"{pkg1}.Circle.Area": cs.EdgeResolution.OVERLOAD,
        }

    # 2. Compiler proofs replace heuristic name matching (omitted Circle stays absent).
    with monkeypatch.context() as patch:
        _gotypes(patch, {}, ("Square",))
        ing2 = MagicMock()
        pkg2 = _index_with_gotypes(temp_repo / "gt2" / "gotypes", ing2, patch)
        impl2 = _edges(ing2, cs.RelationshipType.IMPLEMENTS)
        assert set(impl2) == {(f"{pkg2}.Square", f"{pkg2}.Shape")}
        assert cs.KEY_RESOLUTION not in impl2[(f"{pkg2}.Square", f"{pkg2}.Shape")]
        ov2 = _edges(ing2, cs.RelationshipType.OVERRIDES)
        assert (f"{pkg2}.Square.Area", f"{pkg2}.Shape.Area") in ov2
        assert (f"{pkg2}.Circle.Area", f"{pkg2}.Shape.Area") not in ov2

    # 3. Empty go/types proof adds no heuristic pair, whereas treesitter matches arity.
    with monkeypatch.context() as patch:
        sink_root = temp_repo / "sink_gt" / "gosink"
        sink_root.mkdir(parents=True)
        (sink_root / "go.mod").write_text(
            "module gosink\n\ngo 1.22\n", encoding="utf-8"
        )
        (sink_root / "sink.go").write_text(SINK, encoding="utf-8")
        _gotypes_facts(
            patch,
            GoSemanticFacts(
                call_sites={},
                external_sites=set(),
                implements=[],
                analysed_modules=(".",),
                checked_files=frozenset({"sink.go"}),
                compared_types=_compared("sink.go", SINK),
            ),
        )
        ing3 = MagicMock()
        create_and_run_updater(sink_root, ing3, skip_if_missing="go")
        assert _edges(ing3, cs.RelationshipType.IMPLEMENTS) == {}
    ts_sink_ing = MagicMock()
    ts_sink_proj = _index(
        temp_repo / "sink_ts" / "gosink", {"sink.go": SINK}, ts_sink_ing, monkeypatch
    )
    assert (
        _edges(ts_sink_ing, cs.RelationshipType.IMPLEMENTS)[
            (f"{ts_sink_proj}.sink.Box", f"{ts_sink_proj}.sink.Sink")
        ][cs.KEY_RESOLUTION]
        == cs.EdgeResolution.HEURISTIC
    )

    # 4. Degraded nested module keeps fallback while analysed root module stays strict.
    with monkeypatch.context() as patch:
        mods_root = temp_repo / "gomods"
        mods_root.mkdir(parents=True)
        (mods_root / "go.mod").write_text(
            "module gomods\n\ngo 1.22\n", encoding="utf-8"
        )
        (mods_root / "shapes.go").write_text(SHAPES, encoding="utf-8")
        (mods_root / "legacy").mkdir()
        (mods_root / "legacy" / "go.mod").write_text("module legacy\n\ngo 1.22\n")
        (mods_root / "legacy" / "legacy.go").write_text(LEGACY, encoding="utf-8")
        shape_line, shape_col = _position(SHAPES, "Shape interface")
        square_line, square_col = _position(SHAPES, "Square struct")
        _gotypes_facts(
            patch,
            GoSemanticFacts(
                call_sites={},
                external_sites=set(),
                implements=[
                    GoImplements(
                        "shapes.go",
                        square_line,
                        square_col,
                        "shapes.go",
                        shape_line,
                        shape_col,
                    )
                ],
                degraded_modules=("legacy",),
                analysed_modules=(".",),
                checked_files=frozenset({"shapes.go"}),
                compared_types=_compared("shapes.go", SHAPES),
            ),
        )
        ing4 = MagicMock()
        create_and_run_updater(mods_root, ing4, skip_if_missing="go")
        impl4 = {
            pair: props.get(cs.KEY_RESOLUTION)
            for pair, props in _edges(ing4, cs.RelationshipType.IMPLEMENTS).items()
        }
        root_shape, legacy_shape = "gomods.shapes.Shape", "gomods.legacy.legacy.Shape"
        assert {impl for impl, iface in impl4 if iface == root_shape} == {
            "gomods.shapes.Square",
            "gomods.legacy.legacy.Tile",
        }
        assert impl4[("gomods.shapes.Square", root_shape)] is None
        assert ("gomods.shapes.Circle", root_shape) not in impl4
        assert impl4[("gomods.legacy.legacy.Tile", legacy_shape)] == (
            cs.EdgeResolution.HEURISTIC
        )
        assert impl4[("gomods.legacy.legacy.Tile", root_shape)] == (
            cs.EdgeResolution.HEURISTIC
        )
        assert impl4[("gomods.shapes.Circle", legacy_shape)] == (
            cs.EdgeResolution.HEURISTIC
        )


def test_real_gotypes_shapes_sink_and_long_chain(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # End-to-end checks through the bundled go/types helper; skipped offline
    # where the helper cannot build.
    from codebase_rag.parsers.go_frontend import go_frontend_available, run_go_frontend

    if shutil.which("go") is None or not go_frontend_available():
        pytest.skip("go toolchain not available")

    # 1. SHAPES: proven IMPLEMENTS + EXACT/OVERLOAD dispatch fan-out.
    sh_root = temp_repo / "real_shapes" / "gotypes"
    sh_root.mkdir(parents=True)
    (sh_root / "go.mod").write_text("module gotypes\n\ngo 1.22\n", encoding="utf-8")
    (sh_root / "shapes.go").write_text(SHAPES, encoding="utf-8")
    _real_gotypes_files_or_skip(sh_root, {"shapes.go"})
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    sh_ing = MagicMock()
    create_and_run_updater(sh_root, sh_ing, skip_if_missing="go")
    pkg = "gotypes.shapes"
    implements = _edges(sh_ing, cs.RelationshipType.IMPLEMENTS)
    assert set(implements) == {
        (f"{pkg}.Square", f"{pkg}.Shape"),
        (f"{pkg}.Circle", f"{pkg}.Shape"),
    }
    calls = {
        callee: props[cs.KEY_RESOLUTION]
        for (caller, callee), props in _edges(sh_ing, cs.RelationshipType.CALLS).items()
        if caller == f"{pkg}.Total"
    }
    assert calls == {
        f"{pkg}.Shape.Area": cs.EdgeResolution.EXACT,
        f"{pkg}.Square.Area": cs.EdgeResolution.OVERLOAD,
        f"{pkg}.Circle.Area": cs.EdgeResolution.OVERLOAD,
    }

    # 2. SINK: proves no pair, adds no fallback IMPLEMENTS.
    sink_root = temp_repo / "real_sink" / "gosink"
    sink_root.mkdir(parents=True)
    (sink_root / "go.mod").write_text("module gosink\n\ngo 1.22\n", encoding="utf-8")
    (sink_root / "sink.go").write_text(SINK, encoding="utf-8")
    if run_go_frontend(sink_root).analysed_modules != (".",):
        pytest.skip("gotypes frontend could not build in this environment")
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    sink_ing = MagicMock()
    create_and_run_updater(sink_root, sink_ing, skip_if_missing="go")
    assert _edges(sink_ing, cs.RelationshipType.IMPLEMENTS) == {}

    # 3. 600-link chain of embedded interfaces indexes with real go/types.
    chain_files = _chain(600, "forward")
    chain_root = _variant_repo(temp_repo / "real_chain" / "proj", chain_files)
    _real_gotypes_files_or_skip(chain_root, set(chain_files))
    chain_ing = MagicMock()
    create_and_run_updater(chain_root, chain_ing, skip_if_missing="go")
    assert (
        _labels(chain_ing, cs.RelationshipType.IMPLEMENTS)[
            ("proj.p.t.T", "proj.p.chain.I0")
        ]
        is None
    )
    assert "proj.p.t.T.M" in _calls_from(chain_ing, "proj.p.call.Call")


def test_incremental_sync_preserves_interfaces_embeds_and_drops_stale(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Touching either square.go or shape.go preserves clean IMPLEMENTS set.
    for touched in ("square.go", "shape.go"):
        root = temp_repo / f"inc_{touched}" / "proj"
        root.mkdir(parents=True)
        (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
        for rel, text in INCREMENTAL.items():
            (root / rel).write_text(text, encoding="utf-8")
        store = _StatefulIngestor()
        _incremental_index(store, root, force=True)
        clean = _incremental_implements(store)
        assert {(impl, iface) for impl, iface, _ in clean} == {
            ("proj.square.Square", "proj.shape.Shape"),
            ("proj.square.Cube", "proj.shape.Shape"),
            ("proj.square.Cube", "proj.shape.Solid"),
        }
        path = root / touched
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        path.write_text(path.read_text(encoding="utf-8") + "// touched\n")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        _incremental_index(store, root, force=False)
        assert _incremental_implements(store) == clean

    # 2. Two embedded interfaces of the same short name stay apart after incremental run.
    both_root = temp_repo / "both"
    both_root.mkdir()
    (both_root / "go.mod").write_text("module example.com/both\n\ngo 1.22\n")
    for rel, text in {
        "one/one.go": CONTRACT_ONE,
        "two/two.go": CONTRACT_TWO,
        "outer/outer.go": BOTH,
        "impl/impl.go": PARTS,
    }.items():
        (both_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (both_root / rel).write_text(text, encoding="utf-8")
    both_store = _StatefulIngestor()
    _incremental_index(both_store, both_root, force=True)
    both_clean = _incremental_implements(both_store)
    assert {
        impl for impl, iface, _ in both_clean if iface == "proj.outer.outer.Both"
    } == {"proj.impl.impl.Full"}
    impl_path = both_root / "impl/impl.go"
    cache_mtime = state_file(both_root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    impl_path.write_text(impl_path.read_text(encoding="utf-8") + "// touched\n")
    os.utime(impl_path, (cache_mtime + 1, cache_mtime + 1))
    _incremental_index(both_store, both_root, force=False)
    assert _incremental_implements(both_store) == both_clean

    # 3. A reused updater drops an implementer that no longer matches (incremental & reingest).
    for how in ("incremental", "reingest"):
        base = temp_repo / f"drop_{how}"
        root = _reconciled_repo(base / "reused")
        store = _StatefulIngestor()
        updater = _go_updater(store, root)
        updater.run(force=True)
        _require_perimeter(root)
        if how == "incremental":
            updater.run(force=False)
        else:
            updater.reingest(["shape.go"])
        clean_root = _reconciled_repo(base / "clean")
        (clean_root / "shape.go").write_text(
            (root / "shape.go").read_text(encoding="utf-8"), encoding="utf-8"
        )
        clean_store = _StatefulIngestor()
        _go_updater(clean_store, clean_root).run(force=True)
        assert _interface_edges(store) == _interface_edges(clean_store)
        assert not any("Square" in edge[0] for edge in _interface_edges(store))

    # 4. Rehydrated Go pairs stay out of the generic override walk while Java pairs join it.
    walk_updater = _go_updater(_StatefulIngestor(), temp_repo)
    dp = walk_updater.factory.definition_processor
    dp.rehydrated_definition_paths.update(
        {"proj.square.Square": "square.go", "proj.Upper.Upper": "Upper.java"}
    )
    dp.rehydrated_interface_implementers.update(
        {
            "proj.shape.Shape": {"proj.square.Square"},
            "proj.Strategy.Strategy": {"proj.Upper.Upper"},
        }
    )
    assert dp._override_walk_implementers() == {
        "proj.Strategy.Strategy": {"proj.Upper.Upper"}
    }


# --- what `cgr rename` reads from these edges --------------------------------

RENAMED = """package shapes

type Shape interface {
\tArea() float64
}

type Square struct{ S float64 }

func (s Square) Area() float64 { return s.S * s.S }

type Circle struct{ R float64 }

func (c *Circle) Area() float64 { return 3.14 * c.R * c.R }

func Use(s Shape) float64 { return s.Area() }

var _ Shape = Square{}
var _ Shape = &Circle{}
"""

GUESSED_GETTER = """package app

type Label string

type Getter interface {
\tGet() int
}

type Name struct{}

func (n Name) Get() Label { return "name" }
"""

PROVEN_GETTER = """package app

type Getter interface {
\tGet() int
}

type Count struct{}

func (c Count) Get() int { return 1 }

func Read(g Getter) int { return g.Get() }
"""


def test_rename_guessed_proven_and_cross_module_hierarchies(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Renaming one implementation renames the interface method set only on opt-in.
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    ren_dir = temp_repo / "ren_shapes"
    ren_dir.mkdir()
    _write(ren_dir, "go.mod", "module goren\n\ngo 1.22\n")
    _write(ren_dir, "shapes.go", RENAMED)
    graph = _rename_index(ren_dir, MagicMock())
    pkg = f"{graph.project}.shapes"
    _arg_1 = _query(graph)
    with pytest.raises(RenameRefused):
        rename(ren_dir, _arg_1, graph.project, f"{pkg}.Square.Area", "Size")
    assert (ren_dir / "shapes.go").read_text(encoding="utf-8") == RENAMED
    report = rename(
        ren_dir,
        _query(graph),
        graph.project,
        f"{pkg}.Square.Area",
        "Size",
        allow_heuristic=True,
    )
    assert report.applied, report.message
    assert set(report.hierarchy) == {
        f"{pkg}.Square.Area",
        f"{pkg}.Shape.Area",
        f"{pkg}.Circle.Area",
    }
    text = (ren_dir / "shapes.go").read_text(encoding="utf-8")
    assert "Area" not in text
    for renamed in (
        "\tSize() float64",
        "func (s Square) Size()",
        "func (c *Circle) Size()",
        "return s.Size()",
    ):
        assert renamed in text, text
    _go_checks(ren_dir)

    # 2. Guessed override requires opt-in, and sole guessed dispatch target stays heuristic.
    gg_dir = temp_repo / "ren_guessed"
    gg_dir.mkdir()
    _write(gg_dir, "go.mod", "module goguessed\n\ngo 1.22\n")
    _write(gg_dir, "app.go", GUESSED_GETTER)
    gg_ing = MagicMock()
    gg_graph = _rename_index(gg_dir, gg_ing)
    gg_pkg = f"{gg_graph.project}.app"
    assert _edges(gg_ing, cs.RelationshipType.OVERRIDES)[
        (f"{gg_pkg}.Name.Get", f"{gg_pkg}.Getter.Get")
    ] == {cs.KEY_RESOLUTION: cs.EdgeResolution.HEURISTIC}
    _arg_1 = _query(gg_graph)
    with pytest.raises(RenameRefused):
        rename(gg_dir, _arg_1, gg_graph.project, f"{gg_pkg}.Name.Get", "Fetch")
    assert (gg_dir / "app.go").read_text(encoding="utf-8") == GUESSED_GETTER
    gg_report = rename(
        gg_dir,
        _query(gg_graph),
        gg_graph.project,
        f"{gg_pkg}.Name.Get",
        "Fetch",
        allow_heuristic=True,
    )
    assert gg_report.applied, gg_report.message
    gg_text = (gg_dir / "app.go").read_text(encoding="utf-8")
    assert "\tFetch() int" in gg_text
    assert "func (n Name) Fetch() Label" in gg_text

    sole_ing = MagicMock()
    sole_src = GUESSED_GETTER + "\nfunc Read(g Getter) int { return g.Get() }\n"
    sole_pkg = f"{_index(temp_repo / 'gosole', {'app.go': sole_src}, sole_ing, monkeypatch)}.app"
    assert {
        callee: props[cs.KEY_RESOLUTION]
        for (caller, callee), props in _edges(
            sole_ing, cs.RelationshipType.CALLS
        ).items()
        if caller == f"{sole_pkg}.Read"
    } == {
        f"{sole_pkg}.Getter.Get": cs.EdgeResolution.EXACT,
        f"{sole_pkg}.Name.Get": cs.EdgeResolution.HEURISTIC,
    }

    # 3. Proven override and sole target rename without opt-in.
    with monkeypatch.context() as patch:
        getter_line, getter_col = _position(PROVEN_GETTER, "Getter interface")
        count_line, count_col = _position(PROVEN_GETTER, "Count struct")
        _gotypes_facts(
            patch,
            GoSemanticFacts(
                call_sites={},
                external_sites=set(),
                implements=[
                    GoImplements(
                        "app.go",
                        count_line,
                        count_col,
                        "app.go",
                        getter_line,
                        getter_col,
                    )
                ],
                analysed_modules=(".",),
                checked_files=frozenset({"app.go"}),
                compared_types=_compared("app.go", PROVEN_GETTER),
            ),
        )
        pg_dir = temp_repo / "ren_proven"
        pg_dir.mkdir()
        _write(pg_dir, "go.mod", "module goproven\n\ngo 1.22\n")
        _write(pg_dir, "app.go", PROVEN_GETTER)
        pg_ing = MagicMock()
        pg_graph = _rename_index(pg_dir, pg_ing)
        pg_pkg = f"{pg_graph.project}.app"
        assert (
            _edges(pg_ing, cs.RelationshipType.OVERRIDES)[
                (f"{pg_pkg}.Count.Get", f"{pg_pkg}.Getter.Get")
            ]
            == {}
        )
        assert {
            callee: props[cs.KEY_RESOLUTION]
            for (caller, callee), props in _edges(
                pg_ing, cs.RelationshipType.CALLS
            ).items()
            if caller == f"{pg_pkg}.Read"
        } == {
            f"{pg_pkg}.Getter.Get": cs.EdgeResolution.EXACT,
            f"{pg_pkg}.Count.Get": cs.EdgeResolution.EXACT,
        }
        pg_report = rename(
            pg_dir, _query(pg_graph), pg_graph.project, f"{pg_pkg}.Count.Get", "Fetch"
        )
        assert pg_report.applied, pg_report.message
        pg_text = (pg_dir / "app.go").read_text(encoding="utf-8")
        for renamed in ("\tFetch() int", "func (c Count) Fetch() int", "g.Fetch()"):
            assert renamed in pg_text, pg_text

    # 4. Cross-module guessed bridge needs opt-in; single proven module does not.
    with monkeypatch.context() as patch:
        two_dir = temp_repo / "two_mods"
        two_dir.mkdir()
        _two_modules(two_dir, patch)
        two_graph = _rename_index(two_dir, MagicMock())
        target = f"{two_graph.project}.a.I1.M"
        _arg_1 = _query(two_graph)
        with pytest.raises(RenameRefused):
            rename(two_dir, _arg_1, two_graph.project, target, "N")
        assert (two_dir / "a.go").read_text(encoding="utf-8") == MODULE_A
        assert (two_dir / "modb" / "b.go").read_text(encoding="utf-8") == MODULE_B
        two_report = rename(
            two_dir,
            _query(two_graph),
            two_graph.project,
            target,
            "N",
            allow_heuristic=True,
        )
        assert two_report.applied, two_report.message
        for rel in ("a.go", "modb/b.go"):
            mod_text = (two_dir / rel).read_text(encoding="utf-8")
            assert "\tN() int" in mod_text, mod_text
            assert ") N() int" in mod_text, mod_text
        if (go := shutil.which("go")) is not None:
            for module in (two_dir, two_dir / "modb"):
                built = subprocess.run(
                    [go, "build", "./..."],
                    cwd=module,
                    capture_output=True,
                    text=True,
                    encoding=cs.ENCODING_UTF8,
                    check=False,
                )
                assert built.returncode == 0, built.stderr

    with monkeypatch.context() as patch:
        one_dir = temp_repo / "one_mod"
        one_dir.mkdir()
        _write(one_dir, "go.mod", "module moda\n\ngo 1.22\n")
        _write(one_dir, "a.go", MODULE_A)
        _gotypes_facts(
            patch,
            GoSemanticFacts(
                call_sites={},
                external_sites=set(),
                implements=[
                    GoImplements(
                        "a.go",
                        *_position(MODULE_A, "T1 struct"),
                        "a.go",
                        *_position(MODULE_A, "I1 interface"),
                    )
                ],
                analysed_modules=(".",),
                checked_files=frozenset({"a.go"}),
                compared_types=_compared("a.go", MODULE_A),
            ),
        )
        one_graph = _rename_index(one_dir, MagicMock())
        one_report = rename(
            one_dir,
            _query(one_graph),
            one_graph.project,
            f"{one_graph.project}.a.I1.M",
            "N",
        )
        assert one_report.applied, one_report.message
        one_text = (one_dir / "a.go").read_text(encoding="utf-8")
        assert "\tN() int" in one_text
        assert "func (T1) N() int" in one_text


# --- a reused updater forgets what no longer holds ---------------------------

RECONCILED_SHAPE = """package shapes

type Shape interface {
\tArea() float64
}

func Total(shapes []Shape) float64 {
\tt := 0.0
\tfor _, s := range shapes {
\t\tt += s.Area()
\t}
\treturn t
}
"""

RECONCILED_IMPL = """package shapes

type Square struct{}

func (s Square) Area() float64 { return 1 }

type Circle struct{}

func (c Circle) Area() float64      { return 2 }
func (c Circle) Perimeter() float64 { return 3 }
"""


def _interface_edges(store: _StatefulIngestor) -> set[tuple[str, ...]]:
    kinds = {
        cs.RelationshipType.IMPLEMENTS.value,
        cs.RelationshipType.OVERRIDES.value,
        cs.RelationshipType.CALLS.value,
    }
    # Every edge, not only those with properties: a proven pair's edges
    # carry none.
    return {
        (
            str(key[1]),
            str(key[2]),
            str(key[4]),
            str(store.edge_props.get(key, {}).get(cs.KEY_RESOLUTION)),
        )
        for key in store.keyed_edges
        if key[2] in kinds
    }


def _reconciled_repo(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    (root / "shape.go").write_text(RECONCILED_SHAPE, encoding="utf-8")
    (root / "impl.go").write_text(RECONCILED_IMPL, encoding="utf-8")
    return root


def _require_perimeter(root: Path) -> None:
    # Shape gains a method Square lacks: Square is no longer a Shape.
    path = root / "shape.go"
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "\tArea() float64\n", "\tArea() float64\n\tPerimeter() float64\n"
        ),
        encoding="utf-8",
    )
    os.utime(path, (cache_mtime + 1, cache_mtime + 1))


def _go_updater(store: _StatefulIngestor, root: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("go parser not available")
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )


# --- a range's container is the declaration in scope -------------------------

SCOPED = """package shapes

type Shape interface {
\tArea() float64
}

type Square struct{}

func (s Square) Area() float64 { return 1 }

type Other struct{}

func (o Other) Area(scale int) float64 { return float64(scale) }

func Blocked(xs []Shape, ok bool) float64 {
\tif ok {
\t\tvar xs []Other
\t\t_ = xs
\t}
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}

func Nested(xs []Shape) float64 {
\tf := func() {
\t\tvar xs []Other
\t\t_ = xs
\t}
\tf()
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}

func Inner(xs []Shape) float64 {
\tt := 0.0
\tif len(xs) > 0 {
\t\tvar xs []Other
\t\tfor _, o := range xs {
\t\t\tt += o.Area(2)
\t\t}
\t}
\treturn t
}
"""


def _area_calls(mock_ingestor: MagicMock, caller: str) -> dict[str, str]:
    # `T.Area@3` is a second declaration of `T.Area`, as a build variant.
    return {
        callee: props[cs.KEY_RESOLUTION]
        for (source, callee), props in _edges(
            mock_ingestor, cs.RelationshipType.CALLS
        ).items()
        if source == caller and qn_markers.natural_qn(callee).endswith(".Area")
    }


# --- a range variable shadows only inside its loop ---------------------------

LOOP_SCOPED = """package shapes

type Shape interface {
\tArea() float64
}

type Square struct{}

func (s Square) Area() float64 { return 1 }

type Other struct{}

func (o Other) Area(scale int) float64 { return float64(scale) }

func Shadowed(x Other, xs []Shape) float64 {
\tt := 0.0
\tfor _, x := range xs {
\t\tt += x.Area()
\t}
\treturn t + x.Area(2)
}

func Assigned(squares []Square) float64 {
\tvar x Shape
\tt := 0.0
\tfor _, x = range squares {
\t\tt += x.Area()
\t}
\treturn t
}
"""


def _calls_by_line(mock_ingestor: MagicMock, caller: str) -> dict[int, dict[str, str]]:
    by_line: dict[int, dict[str, str]] = {}
    for c in get_relationships(mock_ingestor, cs.RelationshipType.CALLS.value):
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        if c.args[0][2] == caller and str(c.args[2][2]).endswith(".Area"):
            by_line.setdefault(props[cs.KEY_LINE], {})[c.args[2][2]] = props[
                cs.KEY_RESOLUTION
            ]
    return by_line


# --- a local that shadows the range variable owns its calls ------------------

LOOP_SHADOWS = """package shapes

type Shape interface {
\tArea() float64
}

type Square struct{}

func (s Square) Area() float64 { return 1 }

type Other struct{}

func (o Other) Area(scale int) float64 { return float64(scale) }

func InLoop(shapes []Shape) float64 {
\tt := 0.0
\tfor _, s := range shapes {
\t\ts := Other{}
\t\tt += s.Area(2)
\t}
\treturn t
}

func InBlock(shapes []Shape, ok bool) float64 {
\tt := 0.0
\tfor _, s := range shapes {
\t\tif ok {
\t\t\ts := Other{}
\t\t\tt += s.Area(3)
\t\t}
\t}
\treturn t
}

func makeOther() Other { return Other{} }

func FromCall(shapes []Shape) float64 {
\tt := 0.0
\tfor _, s := range shapes {
\t\ts := makeOther()
\t\tt += s.Area(6)
\t}
\treturn t
}

func After(shapes []Shape) float64 {
\tt := 0.0
\tfor _, s := range shapes {
\t\tt += s.Area()
\t\ts := Other{}
\t\t_ = s
\t}
\treturn t
}

func Closure(shapes []Shape) float64 {
\tt := 0.0
\tfor _, s := range shapes {
\t\tf := func(s Other) float64 { return s.Area(4) }
\t\tt += f(Other{}) + s.Area()
\t}
\treturn t
}

func Outside(shapes []Shape) float64 {
\ts := Other{}
\tt := 0.0
\tfor _, s := range shapes {
\t\tt += 2 * s.Area()
\t}
\treturn t + s.Area(5)
}
"""

_SHAPE_DISPATCH = {"Shape.Area": "exact", "Square.Area": "heuristic"}
_OTHER = {"Other.Area": "exact"}


def _calls_at(
    loop_shadows: tuple[str, MagicMock], caller: str, needle: str
) -> dict[str, str]:
    pkg, mock_ingestor = loop_shadows
    line, _ = _position(LOOP_SHADOWS, needle)
    calls = _calls_by_line(mock_ingestor, f"{pkg}.{caller}").get(line, {})
    return {
        callee.removeprefix(f"{pkg}."): str(resolution)
        for callee, resolution in calls.items()
    }


def test_range_loop_and_local_shadowing_scoping(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Container shadow out of scope (Blocked, Nested) vs in scope (Inner).
    sc_ing = MagicMock()
    sc_pkg = f"{_index(temp_repo / 'goscoped', {'shapes.go': SCOPED}, sc_ing, monkeypatch)}.shapes"
    for caller in ("Blocked", "Nested"):
        assert _area_calls(sc_ing, f"{sc_pkg}.{caller}") == {
            f"{sc_pkg}.Shape.Area": cs.EdgeResolution.EXACT,
            f"{sc_pkg}.Square.Area": cs.EdgeResolution.HEURISTIC,
        }
    assert _area_calls(sc_ing, f"{sc_pkg}.Inner") == {
        f"{sc_pkg}.Other.Area": cs.EdgeResolution.EXACT
    }

    # 2. Range `:=` shadows a parameter inside the loop only; `=` keeps declared type.
    ls_ing = MagicMock()
    ls_pkg = f"{_index(temp_repo / 'goloop', {'shapes.go': LOOP_SCOPED}, ls_ing, monkeypatch)}.shapes"
    inside, _ = _position(LOOP_SCOPED, "t += x.Area()")
    after, _ = _position(LOOP_SCOPED, "return t + x.Area(2)")
    shadowed_calls = _calls_by_line(ls_ing, f"{ls_pkg}.Shadowed")
    assert shadowed_calls[inside] == {
        f"{ls_pkg}.Shape.Area": cs.EdgeResolution.EXACT,
        f"{ls_pkg}.Square.Area": cs.EdgeResolution.HEURISTIC,
    }
    assert shadowed_calls[after] == {f"{ls_pkg}.Other.Area": cs.EdgeResolution.EXACT}
    assign_line, _ = _position(LOOP_SCOPED, "for _, x = range squares")
    assert _calls_by_line(ls_ing, f"{ls_pkg}.Assigned")[assign_line + 1] == {
        f"{ls_pkg}.Shape.Area": cs.EdgeResolution.EXACT,
        f"{ls_pkg}.Square.Area": cs.EdgeResolution.HEURISTIC,
    }

    # 3. Locals shadowing the range variable own their calls, while the range variable keeps its own.
    sh_ing = MagicMock()
    sh_ctx = (
        f"{_index(temp_repo / 'goshadow', {'shapes.go': LOOP_SHADOWS}, sh_ing, monkeypatch)}.shapes",
        sh_ing,
    )
    for caller, needle, expected in (
        ("InLoop", "t += s.Area(2)", _OTHER),
        ("InBlock", "t += s.Area(3)", _OTHER),
        ("Closure", "return s.Area(4)", _OTHER),
        ("FromCall", "t += s.Area(6)", _OTHER),
        ("After", "t += s.Area()", _SHAPE_DISPATCH),
        ("Closure", "t += f(Other{}) + s.Area()", _SHAPE_DISPATCH),
        ("Outside", "t += 2 * s.Area()", _SHAPE_DISPATCH),
        ("Outside", "return t + s.Area(5)", _OTHER),
    ):
        assert _calls_at(sh_ctx, caller, needle) == expected, (caller, needle)

    # 4. Untyped inner shadows hide the outer variable inside the loop, not after it.
    un_ing = MagicMock()
    un_proj = _index(
        temp_repo / "gountyped", {"shapes.go": UNTYPED_SHADOWS}, un_ing, monkeypatch
    )
    for caller, needle in (
        ("FromCall", "t += x.Area()"),
        ("NamedSlice", "t += 4 * x.Area()"),
        ("External", "t += 5 * x.Area()"),
    ):
        calls = _untyped_calls(un_ing, un_proj, caller, needle)
        assert calls.get("Other.Area") != "exact", (caller, calls)
    assert _untyped_calls(un_ing, un_proj, "FromCall", "return t + 3*x.Area()") == {
        "Other.Area": "exact"
    }


# --- a range element of another package is that package's type ---------------

QUALIFIED_GEO = """package geo

type Shape interface {
\tArea() float64
}

type Square struct{}

func (s Square) Area() float64 { return 1 }
"""

# The local Shape also asks for Name, so only Local implements it, while
# Local, geo's Square and the local Square all implement geo's Shape.
QUALIFIED_APP = """package app

import (
\t"example.com/qual/geo"
\t"github.com/elsewhere/ext"
)

type Shape interface {
\tArea() float64
\tName() string
}

type Local struct{}

func (l Local) Area() float64 { return 2 }
func (l Local) Name() string  { return "local" }

type Square struct{}

func (s Square) Area() float64 { return 3 }

func Slice(xs []geo.Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}

func Map(xs map[string]geo.Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}

func Pointers(xs []*geo.Square) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}

func Own(xs []Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}

func External(xs []ext.Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}

func Param(s geo.Shape) float64 {
\treturn s.Area()
}

func Var() float64 {
\tvar s geo.Shape
\treturn s.Area()
}
"""

QUALIFIED_OTHER = """package other

import "example.com/qual/geo"

func Slice(xs []geo.Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}
"""

_GEO_DISPATCH = {
    "geo.geo.Shape.Area": "exact",
    "geo.geo.Square.Area": "heuristic",
    "app.app.Local.Area": "heuristic",
    "app.app.Square.Area": "heuristic",
}


def _area_calls_of(qualified: tuple[str, MagicMock], caller: str) -> dict[str, str]:
    project, mock_ingestor = qualified
    return {
        callee.removeprefix(f"{project}."): str(resolution)
        for callee, resolution in _area_calls(
            mock_ingestor, f"{project}.{caller}"
        ).items()
    }


def test_qualified_and_unqualified_range_param_and_var_types(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "geo/geo.go": QUALIFIED_GEO,
        "app/app.go": QUALIFIED_APP,
        "other/other.go": QUALIFIED_OTHER,
    }
    qualified = (
        _index(
            temp_repo / "qual", files, mock_ingestor, monkeypatch, "example.com/qual"
        ),
        mock_ingestor,
    )
    for caller, expected in (
        ("app.app.Slice", _GEO_DISPATCH),
        ("app.app.Map", _GEO_DISPATCH),
        ("app.app.Pointers", {"geo.geo.Square.Area": "exact"}),
        ("other.other.Slice", _GEO_DISPATCH),
        ("app.app.Param", _GEO_DISPATCH),
        ("app.app.Var", _GEO_DISPATCH),
        (
            "app.app.Own",
            {"app.app.Shape.Area": "exact", "app.app.Local.Area": "heuristic"},
        ),
    ):
        assert _area_calls_of(qualified, caller) == expected, caller

    ext_calls = _area_calls_of(qualified, "app.app.External")
    assert "app.app.Shape.Area" not in ext_calls
    assert cs.EdgeResolution.EXACT not in ext_calls.values()


# --- a file go/types skipped keeps the fallback (PR #3360 review) -------------

# Built for another OS than the one indexing, so go/packages leaves these
# files out of the build it type-checks while tree-sitter indexes them all.
_OTHER_OS = "plan9" if sys.platform == "win32" else "windows"

BUILT = """package shapes

type Shape interface {
\tArea() float64
}

type Square struct{}

func (s Square) Area() float64 { return 1 }

type Celsius float64

type Wrong struct{}

func (w Wrong) Area() Celsius { return 0 }

type Mixed struct{}

func Total(xs []Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}
"""

SKIPPED = {
    # Constrained by its file name alone.
    f"tile_{_OTHER_OS}.go": """package shapes

type Tile struct{}

func (t Tile) Area() float64 { return 2 }
""",
    # Constrained by its build tag alone.
    "tagged.go": f"""//go:build {_OTHER_OS}

package shapes

type Tagged struct{{}}

func (t Tagged) Area() float64 {{ return 3 }}
""",
    # A type the build sees whose method only the other OS's build declares.
    f"mixed_{_OTHER_OS}.go": """package shapes

func (m Mixed) Area() float64 { return 4 }
""",
}


def _skipped_files_repo(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "go.mod").write_text("module goskip\n\ngo 1.22\n", encoding="utf-8")
    (root / "shapes.go").write_text(BUILT, encoding="utf-8")
    for name, text in SKIPPED.items():
        (root / name).write_text(text, encoding="utf-8")


def _below_file(qn: str) -> str:
    # `goskip.tile_windows.Tile.Area` -> `Tile.Area`: past project and file.
    return qn.split(".", 2)[-1]


def _resolutions(
    mock_ingestor: MagicMock, rel: cs.RelationshipType
) -> dict[tuple[str, str], str | None]:
    return {
        (_below_file(source), _below_file(target)): props.get(cs.KEY_RESOLUTION)
        for (source, target), props in _edges(mock_ingestor, rel).items()
    }


def _real_gotypes_or_skip(root: Path) -> None:
    # The build for this OS reads shapes.go alone.
    _real_gotypes_files_or_skip(root, {"shapes.go"})


# Where the real helper's output is kept, by the Go sources it read (paths
# relative to the module), the GOOS it read them for and the directories it
# left out, for every xdist worker of the session: one run per tree, where
# a fixture shared across parametrizations, a precondition check and the
# index after it, a sync and the clean index it is compared with, and the
# host's build named twice (`real` and `real-linux` on Linux) each ran the
# helper again. Its output holds module-relative paths only.
_REAL_RUNS: list[Path] = []


def _real_go_frontend(
    root: Path, ignored_dirs: frozenset[str] = cs.IGNORE_PATTERNS
) -> GoSemanticFacts:
    from codebase_rag.parsers.go_frontend import frontend

    return frontend.run_go_frontend(root, ignored_dirs=ignored_dirs)


def _real_gotypes_files_or_skip(root: Path, checked: set[str]) -> None:
    from codebase_rag.parsers.go_frontend import go_frontend_available

    if shutil.which("go") is None or not go_frontend_available():
        pytest.skip("go toolchain not available")
    facts = _real_go_frontend(root)
    if facts.analysed_modules != (".",):
        pytest.skip("gotypes frontend could not build in this environment")
    assert facts.checked_files == checked


@pytest.fixture
def _one_real_go_run_per_tree(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    from codebase_rag.parsers.go_frontend import frontend

    _REAL_RUNS[:] = [shared_session_dir(tmp_path_factory, "go-helper-runs")]
    run = frontend._run_tool_once

    def once(
        binary: Path,
        module_root: Path,
        ignored_dirs: frozenset[str],
        in_repo_modules: Mapping[str, frozenset[Path]] | None = None,
        overlay: Path | None = None,
    ) -> GoSemanticFacts | None:
        key = hashlib.sha256(
            "\0".join(
                (
                    _go_sources_digest(module_root),
                    _analysed_goos(),
                    *sorted(ignored_dirs),
                )
            ).encode()
        ).hexdigest()
        kept = _REAL_RUNS[0] / f"{key}.json"
        # One worker runs the helper for a tree while the others wait for its
        # copy. Unserialised, two workers that both missed both published,
        # and Windows refuses to open a file mid-replace or to replace one
        # held open: whichever worker came second failed with PermissionError.
        with FileLock(kept.with_suffix(".lock")):
            if kept.is_file():
                stdout, stderr = json.loads(kept.read_text(encoding="utf-8"))
                return frontend._parse_payload(stdout, stderr, in_repo_modules)
            captured: list[tuple[str, str]] = []
            parse = frontend._parse_payload

            def keep(
                stdout: str, stderr: str, in_repo: Mapping[str, frozenset[Path]] | None
            ) -> GoSemanticFacts | None:
                captured.append((stdout, stderr))
                return parse(stdout, stderr, in_repo)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(frontend, "_parse_payload", keep)
                facts = run(binary, module_root, ignored_dirs, in_repo_modules, overlay)
            if facts is not None and captured:
                partial = kept.with_suffix(f".{os.getpid()}.part")
                partial.write_text(json.dumps(captured[0]), encoding="utf-8")
                os.replace(partial, kept)
            return facts

    monkeypatch.setattr(frontend, "_run_tool_once", once)


# The GOOS go/packages reads for the helper, by $GOOS: `go env GOOS` once.
_ANALYSED_GOOS: dict[str, str] = {}


def _analysed_goos() -> str:
    # The GOOS go/packages reads for the helper: $GOOS, else the host's.
    go = shutil.which("go")
    if go is None:
        pytest.skip("go toolchain not available")
    wanted = os.environ.get("GOOS", "")
    if wanted not in _ANALYSED_GOOS:
        _ANALYSED_GOOS[wanted] = subprocess.run(
            [go, "env", "GOOS"],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
        ).stdout.strip()
    return _ANALYSED_GOOS[wanted]


def _real_build(
    monkeypatch: pytest.MonkeyPatch, root: Path, files: Iterable[str], frontend: str
) -> str:
    """Index with the real helper on the build `frontend` names (`real` for
    the host's, `real-windows` for GOOS=windows), after checking it read
    that build's files of `files`: the ones not of the other OS. These
    fixtures declare their packages for Linux and Windows alone, so for
    Darwin no package compiles: go/types checks no file and proves no pair,
    and every pair is matched by name. Returns the GOOS it read."""
    if shutil.which("go") is None:
        pytest.skip("go toolchain not available")
    if forced := frontend.removeprefix("real").removeprefix("-"):
        monkeypatch.setenv("GOOS", forced)
    goos = _analysed_goos()
    if goos == "darwin":
        _real_gotypes_files_or_skip(root, set())
    elif goos in ("linux", "windows"):
        other = "windows" if goos == "linux" else "linux"
        _real_gotypes_files_or_skip(root, {rel for rel in files if other not in rel})
    else:
        pytest.skip(f"these builds declare nothing for GOOS={goos}")
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    return goos


def _recorded_gotypes(monkeypatch: pytest.MonkeyPatch) -> None:
    # What the bundled tool reports for the repository on a build that leaves
    # the other OS's files out: it type-checked shapes.go alone and proved
    # Square, while Wrong's Area() Celsius is no Area() float64.
    _gotypes_facts(
        monkeypatch,
        GoSemanticFacts(
            call_sites={},
            external_sites=set(),
            implements=[
                GoImplements(
                    "shapes.go",
                    *_position(BUILT, "Square struct"),
                    "shapes.go",
                    *_position(BUILT, "Shape interface"),
                )
            ],
            analysed_modules=(".",),
            checked_files=frozenset({"shapes.go"}),
            compared_types=_compared("shapes.go", BUILT),
        ),
    )


@pytest.mark.parametrize("mode", ["offline", "real"])
def test_skipped_build_files_keep_name_match(
    temp_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    if mode == "offline":
        # 1. Tree-sitter reads no build constraint: every matching method is heuristic.
        ts_ingestor = MagicMock()
        _index(
            temp_repo / "ts" / "goskip",
            {"shapes.go": BUILT, **SKIPPED},
            ts_ingestor,
            monkeypatch,
        )
        assert _resolutions(ts_ingestor, cs.RelationshipType.IMPLEMENTS) == {
            (name, "Shape"): cs.EdgeResolution.HEURISTIC
            for name in ("Square", "Wrong", "Tile", "Tagged", "Mixed")
        }

    # 2. go/types (recorded offline, or real helper) proves Square, rejects Wrong,
    # and leaves skipped other-OS files to the name match.
    root = temp_repo / mode / "goskip"
    _skipped_files_repo(root)
    if mode == "real":
        _real_gotypes_or_skip(root)
        monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    else:
        _recorded_gotypes(monkeypatch)
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor, skip_if_missing="go")
    assert _resolutions(ingestor, cs.RelationshipType.IMPLEMENTS) == {
        ("Square", "Shape"): None,
        ("Tile", "Shape"): cs.EdgeResolution.HEURISTIC,
        ("Tagged", "Shape"): cs.EdgeResolution.HEURISTIC,
        ("Mixed", "Shape"): cs.EdgeResolution.HEURISTIC,
    }
    overrides = _resolutions(ingestor, cs.RelationshipType.OVERRIDES)
    assert overrides[("Square.Area", "Shape.Area")] is None
    assert ("Wrong.Area", "Shape.Area") not in overrides
    for name in ("Tile", "Tagged", "Mixed"):
        assert overrides[(f"{name}.Area", "Shape.Area")] == cs.EdgeResolution.HEURISTIC
    calls = {
        target: resolution
        for (source, target), resolution in _resolutions(
            ingestor, cs.RelationshipType.CALLS
        ).items()
        if source == "Total"
    }
    assert calls == {
        "Shape.Area": cs.EdgeResolution.EXACT,
        "Square.Area": cs.EdgeResolution.OVERLOAD,
        "Tile.Area": cs.EdgeResolution.HEURISTIC,
        "Tagged.Area": cs.EdgeResolution.HEURISTIC,
        "Mixed.Area": cs.EdgeResolution.HEURISTIC,
    }


# --- the pairs an incremental sync reads back (PR #3360, after #2503) --------

SYNCED = {
    "shape.go": """package shapes

type Shape interface {
\tArea() float64
}
""",
    "square.go": """package shapes

type Square struct{}
""",
    # Square's method lives apart from its type, as Go allows.
    "square_area.go": """package shapes

func (s Square) Area() float64 { return 1 }
""",
    "circle.go": """package shapes

type Circle struct{}

func (c Circle) Area() float64      { return 2 }
func (c Circle) Perimeter() float64 { return 3 }
""",
    "caller.go": """package shapes

func Total(xs []Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}
""",
}

# Each edit, as (file, old, new): a caller-only sync, and an interface that
# Square stops satisfying while the file holding Square.Area is not re-parsed.
SYNC_EDITS = {
    "caller": ("caller.go", "return t\n", "return t // synced\n"),
    "interface": (
        "shape.go",
        "\tArea() float64\n",
        "\tArea() float64\n\tPerimeter() float64\n",
    ),
}


def _synced_repo(root: Path, edit: str | None = None) -> Path:
    root.mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    for rel, text in SYNCED.items():
        (root / rel).write_text(text, encoding="utf-8")
    if edit is not None:
        _apply_sync_edit(root, edit)
    return root


def _apply_sync_edit(root: Path, edit: str) -> None:
    rel, old, new = SYNC_EDITS[edit]
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_sync_source_swap_and_rehydrated_pairs_match_clean_index(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers.frontends import go as go_fe

    # 1. A pair swapping between degraded (heuristic) and analysed (proven) on a
    # reused updater matches a clean index across repeated, incremental, and reingest.
    getter_line, getter_col = _position(PROVEN_GETTER, "Getter interface")
    count_line, count_col = _position(PROVEN_GETTER, "Count struct")
    facts = {
        "degraded": GoSemanticFacts(
            call_sites={}, external_sites=set(), implements=[], degraded_modules=(".",)
        ),
        "analysed": GoSemanticFacts(
            call_sites={},
            external_sites=set(),
            implements=[
                GoImplements(
                    "app.go", count_line, count_col, "app.go", getter_line, getter_col
                )
            ],
            analysed_modules=(".",),
            checked_files=frozenset({"app.go"}),
            compared_types=_compared("app.go", PROVEN_GETTER),
        ),
    }

    def getter_repo(path: Path) -> Path:
        path.mkdir(parents=True)
        (path / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
        (path / "app.go").write_text(PROVEN_GETTER, encoding="utf-8")
        return path

    with monkeypatch.context() as patch:
        current = {"facts": facts["degraded"]}
        patch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
        patch.setattr(go_fe, "go_frontend_available", lambda: True)
        patch.setattr(
            go_fe, "run_go_frontend", lambda repo_path, ignored_dirs: current["facts"]
        )
        # The same answer from the engine's driver, which Go on Rust reads.
        patch.setattr(
            go_fe, "engine_go_facts", lambda repo_path, ignored_dirs: current["facts"]
        )
        for first in ("degraded", "analysed"):
            second = "analysed" if first == "degraded" else "degraded"
            for how in ("repeated", "incremental", "reingest"):
                base = temp_repo / f"swap_{first}_{how}"
                current["facts"] = facts[first]
                root = getter_repo(base / "reused")
                store = _StatefulIngestor()
                updater = _go_updater(store, root)
                updater.run(force=True)
                current["facts"] = facts[second]
                path = root / "app.go"
                cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
                path.write_text(PROVEN_GETTER + "// touched\n", encoding="utf-8")
                os.utime(path, (cache_mtime + 1, cache_mtime + 1))
                if how == "reingest":
                    updater.reingest(["app.go"])
                else:
                    updater.run(force=how == "repeated")
                clean_root = getter_repo(base / "clean")
                (clean_root / "app.go").write_text(PROVEN_GETTER + "// touched\n")
                clean = _StatefulIngestor()
                _go_updater(clean, clean_root).run(force=True)
                edges = _interface_edges(store)
                assert edges == _interface_edges(clean)
                assert ("proj.app.Count.Get", "OVERRIDES", "proj.app.Getter.Get") in {
                    edge[:3] for edge in edges
                }
                assert ("proj.app.Read", "CALLS", "proj.app.Count.Get") in {
                    edge[:3] for edge in edges
                }

    # 2. Reading Go pairs back on sync matches a clean index across edits & sync modes.
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    for edit in SYNC_EDITS:
        for sync in ("fresh", "reused", "reingest-fresh", "reingest-reused"):
            base = temp_repo / f"rehyd_{edit}_{sync}"
            root = _synced_repo(base / "synced")
            store = _StatefulIngestor()
            first = _go_updater(store, root)
            first.run(force=True)
            cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
            _apply_sync_edit(root, edit)
            rel = SYNC_EDITS[edit][0]
            os.utime(root / rel, (cache_mtime + 1, cache_mtime + 1))
            updater = first if sync.endswith("reused") else _go_updater(store, root)
            if sync.startswith("reingest"):
                updater.reingest([rel])
            else:
                updater.run(force=False)
            clean = _StatefulIngestor()
            _go_updater(clean, _synced_repo(base / "clean", edit)).run(force=True)
            assert _interface_edges(store) == _interface_edges(clean)


# --- a method each build declares again (PR #3360 review) ---------------------

VARIANT_SHAPE = """package shapes

type Shape interface {
\tArea() float64
}

type T struct{}

type U struct{}

type W struct{}

type Celsius float64

type Square struct{}

func (s Square) Area() float64 { return 3 }

func Total(xs []Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}

var _ Shape = T{}
var _ Shape = Square{}
"""

# Two mutually exclusive builds, each declaring T.Area and T.Size again; U's
# Area is a Shape's only on Windows, where it returns a float64. W's is too,
# but only go/types can tell: Celsius may be any type as far as names go.
VARIANT_FILES = {
    "shape.go": VARIANT_SHAPE,
    "t_windows.go": """package shapes

func (t T) Area() float64 { return 1 }

func (t T) Size() float64 { return 1 }

func (u U) Area() float64 { return 1 }

func (w W) Area() float64 { return 1 }
""",
    "t_other.go": """//go:build !windows

package shapes

func (t T) Area() float64 { return 2 }

func (t T) Size() float64 { return 2 }

func (u U) Area() int { return 2 }

func (w W) Area() Celsius { return 2 }
""",
}


def _method_files(mock_ingestor: MagicMock) -> dict[str, str]:
    # Method qn -> the file declaring it, which names a variant (`T.Area` or
    # `T.Area@3`) whichever file the index happened to read first.
    return {
        str(c.args[1][cs.KEY_QUALIFIED_NAME]): str(c.args[1].get(cs.KEY_PATH))
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c.args[0] == cs.NodeLabel.METHOD and cs.KEY_QUALIFIED_NAME in c.args[1]
    }


def _declared_in(files: dict[str, str], prefix: str, path: str) -> str:
    (qn,) = [
        qn
        for qn, declared in files.items()
        if declared == path and qn.split("@")[0] == prefix
    ]
    return qn


def _go_build(root: Path, goos: str) -> subprocess.CompletedProcess[str]:
    go = shutil.which("go")
    assert go is not None
    return subprocess.run(
        [go, "build", "./..."],
        cwd=root,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
        env={**os.environ, "GOOS": goos, "GOARCH": "amd64", "CGO_ENABLED": "0"},
    )


def test_build_variant_methods_override_dispatch_rename_and_sync(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Every build variant overrides Shape.Area and is reached by Total.
    ingestor = MagicMock()
    project = _index(temp_repo / "govar", VARIANT_FILES, ingestor, monkeypatch)
    pkg = f"{project}.shape"
    files = _method_files(ingestor)
    qns = {
        "T.Area/windows": _declared_in(files, f"{pkg}.T.Area", "t_windows.go"),
        "T.Area/other": _declared_in(files, f"{pkg}.T.Area", "t_other.go"),
        "U.Area/windows": _declared_in(files, f"{pkg}.U.Area", "t_windows.go"),
        "U.Area/other": _declared_in(files, f"{pkg}.U.Area", "t_other.go"),
        "W.Area/windows": _declared_in(files, f"{pkg}.W.Area", "t_windows.go"),
        "W.Area/other": _declared_in(files, f"{pkg}.W.Area", "t_other.go"),
        "Square.Area": f"{pkg}.Square.Area",
    }
    overriding = {
        method
        for method, base in _edges(ingestor, cs.RelationshipType.OVERRIDES)
        if base == f"{pkg}.Shape.Area"
    }
    assert overriding == {
        qns["T.Area/windows"],
        qns["T.Area/other"],
        qns["U.Area/windows"],
        qns["W.Area/windows"],
        qns["W.Area/other"],
        qns["Square.Area"],
    }
    implements = _edges(ingestor, cs.RelationshipType.IMPLEMENTS)
    assert {impl for impl, iface in implements if iface == f"{pkg}.Shape"} == {
        f"{pkg}.T",
        f"{pkg}.U",
        f"{pkg}.W",
        f"{pkg}.Square",
    }
    assert _area_calls(ingestor, f"{pkg}.Total") == {
        f"{pkg}.Shape.Area": cs.EdgeResolution.EXACT,
        qns["T.Area/windows"]: cs.EdgeResolution.HEURISTIC,
        qns["T.Area/other"]: cs.EdgeResolution.HEURISTIC,
        qns["U.Area/windows"]: cs.EdgeResolution.HEURISTIC,
        qns["W.Area/windows"]: cs.EdgeResolution.HEURISTIC,
        qns["W.Area/other"]: cs.EdgeResolution.HEURISTIC,
        qns["Square.Area"]: cs.EdgeResolution.HEURISTIC,
    }

    # 2. Renaming Shape.Area renames every build variant and leaves both OS builds green.
    ren_root = temp_repo / "ren"
    ren_root.mkdir()
    _write(ren_root, "go.mod", "module govar\n\ngo 1.22\n")
    for rel, text in VARIANT_FILES.items():
        _write(ren_root, rel, text)
    graph = _rename_index(ren_root, MagicMock())
    report = rename(
        ren_root,
        _query(graph),
        graph.project,
        f"{graph.project}.shape.Shape.Area",
        "Measure",
        allow_heuristic=True,
    )
    assert report.applied, report.message
    windows = (ren_root / "t_windows.go").read_text(encoding="utf-8")
    other = (ren_root / "t_other.go").read_text(encoding="utf-8")
    assert "func (t T) Measure() float64" in windows
    assert "func (t T) Measure() float64" in other
    assert "func (u U) Measure() float64" in windows
    assert "func (w W) Measure() float64" in windows
    assert "func (w W) Measure() Celsius" in other
    assert "func (u U) Measure() int" in other
    assert "func (t T) Size() float64" in windows
    assert "func (t T) Size() float64" in other
    if shutil.which("go") is not None:
        for goos in ("linux", "windows"):
            built = _go_build(ren_root, goos)
            assert built.returncode == 0, (goos, built.stderr)

    # 3. Syncing any single build file matches a clean index across all 4 sync modes.
    def repo(root: Path) -> Path:
        root.mkdir(parents=True)
        (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
        for rel, text in VARIANT_FILES.items():
            (root / rel).write_text(text, encoding="utf-8")
        return root

    for touched in ("t_windows.go", "t_other.go", "shape.go"):
        for sync in ("fresh", "reused", "reingest-fresh", "reingest-reused"):
            base = temp_repo / f"sync_{touched}_{sync}"
            root = repo(base / "synced")
            store = _StatefulIngestor()
            first = _go_updater(store, root)
            first.run(force=True)
            cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
            path = root / touched
            path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
            os.utime(path, (cache_mtime + 1, cache_mtime + 1))
            updater = first if sync.endswith("reused") else _go_updater(store, root)
            if sync.startswith("reingest"):
                updater.reingest([touched])
            else:
                updater.run(force=False)

            clean_root = repo(base / "clean")
            (clean_root / touched).write_text(
                path.read_text(encoding="utf-8"), encoding="utf-8"
            )
            clean = _StatefulIngestor()
            _go_updater(clean, clean_root).run(force=True)
            assert _interface_edges(store) == _interface_edges(clean)


def _recorded_variant_gotypes(monkeypatch: pytest.MonkeyPatch) -> None:
    # The bundled tool's answer on Linux: it read shape.go and t_other.go,
    # and proved Square and T (Area() float64 there), never U (Area() int).
    shape_at = _position(VARIANT_SHAPE, "Shape interface")
    _gotypes_facts(
        monkeypatch,
        GoSemanticFacts(
            call_sites={},
            external_sites=set(),
            implements=[
                GoImplements(
                    "shape.go",
                    *_position(VARIANT_SHAPE, f"{name} struct"),
                    "shape.go",
                    *shape_at,
                )
                for name in ("T", "Square")
            ],
            analysed_modules=(".",),
            checked_files=frozenset({"shape.go", "t_other.go"}),
            compared_types=_compared("shape.go", VARIANT_SHAPE),
        ),
    )


@pytest.mark.parametrize("facts", ["real", "recorded"])
def test_go_types_leaves_a_build_it_did_not_read_to_the_name_match(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    facts: str,
) -> None:
    # go/types read the Linux build only and proved T there: T implements
    # Shape for certain, and its Linux Area overrides Shape.Area, while its
    # Windows Area is matched by name. U's Windows Area, the only Area U has
    # that is a Shape's, keeps U matched by name, and so does W's: go/types
    # read W's Linux Area() Celsius and proved nothing, which says nothing
    # of the Windows build.
    root = temp_repo / "govar"
    root.mkdir()
    (root / "go.mod").write_text("module govar\n\ngo 1.22\n", encoding="utf-8")
    for rel, text in VARIANT_FILES.items():
        (root / rel).write_text(text, encoding="utf-8")
    if facts == "real":
        if _analysed_goos() == "windows":
            pytest.skip("the Windows build reads the other files")
        _real_gotypes_files_or_skip(root, {"shape.go", "t_other.go"})
        monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    else:
        _recorded_variant_gotypes(monkeypatch)
    create_and_run_updater(root, mock_ingestor, skip_if_missing="go")
    pkg = "govar.shape"
    implements = {
        impl: props.get(cs.KEY_RESOLUTION)
        for (impl, iface), props in _edges(
            mock_ingestor, cs.RelationshipType.IMPLEMENTS
        ).items()
        if iface == f"{pkg}.Shape"
    }
    assert implements == {
        f"{pkg}.Square": None,
        f"{pkg}.T": None,
        f"{pkg}.U": cs.EdgeResolution.HEURISTIC,
        f"{pkg}.W": cs.EdgeResolution.HEURISTIC,
    }
    files = _method_files(mock_ingestor)
    t_windows = _declared_in(files, f"{pkg}.T.Area", "t_windows.go")
    t_other = _declared_in(files, f"{pkg}.T.Area", "t_other.go")
    u_windows = _declared_in(files, f"{pkg}.U.Area", "t_windows.go")
    w_both = {
        _declared_in(files, f"{pkg}.W.Area", path): "heuristic"
        for path in ("t_windows.go", "t_other.go")
    }
    overrides = {
        method: props.get(cs.KEY_RESOLUTION)
        for (method, base), props in _edges(
            mock_ingestor, cs.RelationshipType.OVERRIDES
        ).items()
        if base == f"{pkg}.Shape.Area"
    }
    assert overrides == {
        f"{pkg}.Square.Area": None,
        t_other: None,
        t_windows: "heuristic",
        u_windows: "heuristic",
        **w_both,
    }
    calls = {
        callee: str(resolution)
        for callee, resolution in _area_calls(mock_ingestor, f"{pkg}.Total").items()
    }
    # Total compiles in every build, and t_other.go's Area runs in none of
    # Windows': proven, but a candidate of some of Total's builds only.
    assert calls == {
        f"{pkg}.Shape.Area": "exact",
        f"{pkg}.Square.Area": "overload",
        t_other: "heuristic",
        t_windows: "heuristic",
        u_windows: "heuristic",
        **w_both,
    }


# --- the signature check never rejects what may be the same (PR #3360) --------

SIG_RESULTS = """package results

type Pair interface {
\tBoth() (int, error)
\tNothing()
\tTwo() (int, int)
\tArgs(a int, b string) error
\tGroup(a int, b int)
\tMany(prefix string, xs ...int)
}

type Boths interface {
\tBoth() (
\t\tint,
\t\terror,
\t)
}

type Impl struct{}

func (Impl) Both() (
\tint,
\terror,
) {
\treturn 0, nil
}

func (Impl) Nothing() () {}

func (Impl) Two() (x, y int) { return 0, 0 }

func (Impl) Args(
\ta int,
\tb string,
) error {
\treturn nil
}

func (Impl) Group(a, b int) {}

func (Impl) Many(
\tprefix string,
\txs ...int,
) {
}

type Wrong struct{}

func (Wrong) Both() (float64, error) { return 0, nil }

func Use(p Pair) error {
\tp.Nothing()
\t_, err := p.Both()
\treturn err
}

var _ Pair = Impl{}
"""

# `int` is string in this package: Name(int) int is Name(string) string.
SIG_ALIAS = """package alias

type int = string

type Namer interface {
\tName(s string) string
}

type Impl struct{}

func (Impl) Name(s int) int { return s }

func Call(n Namer) string { return n.Name("x") }

var _ Namer = Impl{}
"""

# `uint8` is a defined type here, so only go/types can tell Size() uint8 from
# Size() int; the name match may not rule it out.
SIG_DEFINED = """package defined

type uint8 int

type Sizer interface {
\tSize() int
}

type T struct{}

func (T) Size() uint8 { return 0 }
"""

# Implements results.Boths from another package, so a sync re-parsing this
# file alone matches it against Boths read back from the graph.
SIG_OTHER = """package other

type Both2 struct{}

func (Both2) Both() (int, error) { return 0, nil }
"""

SIG_FILES = {
    "results/results.go": SIG_RESULTS,
    "alias/alias.go": SIG_ALIAS,
    "defined/defined.go": SIG_DEFINED,
    "other/other.go": SIG_OTHER,
}


def _sig_repo(root: Path) -> None:
    (root / "go.mod").write_text("module gosig\n\ngo 1.22\n", encoding="utf-8")
    for rel, text in SIG_FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _sig_frontend(monkeypatch: pytest.MonkeyPatch, frontend: str, root: Path) -> None:
    if frontend == "gotypes":
        from codebase_rag.parsers.go_frontend import (
            go_frontend_available,
            run_go_frontend,
        )

        if shutil.which("go") is None or not go_frontend_available():
            pytest.skip("go toolchain not available")
        if run_go_frontend(root).analysed_modules != (".",):
            pytest.skip("gotypes frontend could not build in this environment")
        monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    else:
        monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


def _sig_index(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    frontend: str,
) -> str:
    root = temp_repo / "gosig"
    root.mkdir()
    _sig_repo(root)
    _sig_frontend(monkeypatch, frontend, root)
    create_and_run_updater(root, mock_ingestor, skip_if_missing="go")
    return "gosig"


def _labels(mock_ingestor: MagicMock, rel: cs.RelationshipType) -> dict:
    return {
        pair: props.get(cs.KEY_RESOLUTION)
        for pair, props in _edges(mock_ingestor, rel).items()
    }


@pytest.mark.parametrize("frontend", ["treesitter", "gotypes"])
def test_signature_spellings_aliases_and_renames(
    temp_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    frontend: str,
) -> None:
    # Multiline/grouped/variadic result & parameter lists, package-declared type
    # aliases shadowing builtins (`type int = string`), defined types shadowing
    # builtins (`type uint8 int`), and renames through alternate spellings.
    idx_root = temp_repo / "idx" / "gosig"
    idx_root.mkdir(parents=True)
    _sig_repo(idx_root)
    _sig_frontend(monkeypatch, frontend, idx_root)
    ingestor = MagicMock()
    create_and_run_updater(idx_root, ingestor, skip_if_missing="go")

    pkg = "gosig.results.results"
    label = cs.EdgeResolution.HEURISTIC if frontend == "treesitter" else None
    implements = _labels(ingestor, cs.RelationshipType.IMPLEMENTS)
    overrides = _labels(ingestor, cs.RelationshipType.OVERRIDES)
    assert implements[(f"{pkg}.Impl", f"{pkg}.Pair")] == label
    assert implements[(f"{pkg}.Impl", f"{pkg}.Boths")] == label
    for method in ("Both", "Nothing", "Two", "Args", "Group", "Many"):
        assert overrides[(f"{pkg}.Impl.{method}", f"{pkg}.Pair.{method}")] == label
    calls = {
        callee
        for caller, callee in _edges(ingestor, cs.RelationshipType.CALLS)
        if caller == f"{pkg}.Use"
    }
    assert {f"{pkg}.Impl.Nothing", f"{pkg}.Impl.Both"} <= calls
    assert (f"{pkg}.Wrong", f"{pkg}.Boths") not in implements
    assert (f"{pkg}.Wrong.Both", f"{pkg}.Boths.Both") not in overrides
    assert f"{pkg}.Wrong.Both" not in calls

    alias, defined = "gosig.alias.alias", "gosig.defined.defined"
    assert implements[(f"{alias}.Impl", f"{alias}.Namer")] == label
    assert overrides[(f"{alias}.Impl.Name", f"{alias}.Namer.Name")] == label
    alias_calls = {
        callee
        for caller, callee in _edges(ingestor, cs.RelationshipType.CALLS)
        if caller == f"{alias}.Call"
    }
    assert f"{alias}.Impl.Name" in alias_calls
    pair = (f"{defined}.T", f"{defined}.Sizer")
    if frontend == "treesitter":
        assert implements[pair] == cs.EdgeResolution.HEURISTIC
    else:
        assert pair not in implements

    for case, target, renamed, expected in (
        (
            "trailing_comma",
            "results.results.Pair.Both",
            "BothX",
            ("results/results.go", "func (Impl) BothX() ("),
        ),
        (
            "alias",
            "alias.alias.Namer.Name",
            "Title",
            ("alias/alias.go", "func (Impl) Title(s int) int"),
        ),
    ):
        ren_root = temp_repo / f"ren_{case}"
        ren_root.mkdir()
        _sig_repo(ren_root)
        _sig_frontend(monkeypatch, frontend, ren_root)
        graph = _rename_index(ren_root, MagicMock())
        report = rename(
            ren_root,
            _query(graph),
            graph.project,
            f"{graph.project}.{target}",
            renamed,
            allow_heuristic=True,
        )
        assert report.applied, report.message
        rel, needle = expected
        assert needle in (ren_root / rel).read_text(encoding="utf-8")
        if shutil.which("go") is not None:
            built = _go_build(ren_root, "linux")
            assert built.returncode == 0, built.stderr


def test_gotypes_proof_not_vetoed_and_sync_reads_stored_results(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Recorded go/types proof is never vetoed by the heuristic signature check.
    shape_at = _position(VARIANT_SHAPE, "Shape interface")
    with monkeypatch.context() as patch:
        _gotypes_facts(
            patch,
            GoSemanticFacts(
                call_sites={},
                external_sites=set(),
                implements=[
                    GoImplements(
                        "shape.go",
                        *_position(VARIANT_SHAPE, "U struct"),
                        "shape.go",
                        *shape_at,
                    )
                ],
                analysed_modules=(".",),
                checked_files=frozenset({"shape.go", "t_other.go"}),
                compared_types=_compared("shape.go", VARIANT_SHAPE),
            ),
        )
        root = temp_repo / "veto" / "govar"
        root.mkdir(parents=True)
        (root / "go.mod").write_text("module govar\n\ngo 1.22\n", encoding="utf-8")
        for rel, text in VARIANT_FILES.items():
            (root / rel).write_text(text, encoding="utf-8")
        ingestor = MagicMock()
        create_and_run_updater(root, ingestor, skip_if_missing="go")
        pkg = "govar.shape"
        u_other = _declared_in(_method_files(ingestor), f"{pkg}.U.Area", "t_other.go")
        assert (
            _labels(ingestor, cs.RelationshipType.OVERRIDES)[
                (u_other, f"{pkg}.Shape.Area")
            ]
            is None
        )
        assert u_other in _area_calls(ingestor, f"{pkg}.Total")

    # 2. Fresh and reused syncs read stored multiline return_type back cleanly.
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    for sync in ("fresh", "reused"):
        base = temp_repo / f"res_sync_{sync}"
        s_root = base / "synced"
        s_root.mkdir(parents=True)
        _sig_repo(s_root)
        store = _StatefulIngestor()
        first = _go_updater(store, s_root)
        first.run(force=True)
        cache_mtime = state_file(s_root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        path = s_root / "other" / "other.go"
        path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        (first if sync == "reused" else _go_updater(store, s_root)).run(force=False)

        clean_root = base / "clean"
        clean_root.mkdir(parents=True)
        _sig_repo(clean_root)
        (clean_root / "other" / "other.go").write_text(path.read_text(encoding="utf-8"))
        clean = _StatefulIngestor()
        _go_updater(clean, clean_root).run(force=True)
        assert _interface_edges(store) == _interface_edges(clean)
        assert (
            "proj.other.other.Both2",
            "IMPLEMENTS",
            "proj.results.results.Boths",
            "heuristic",
        ) in _interface_edges(store)


# --- a sync re-parsing only the caller (CodeRabbit review 5484914382) ---------

CALLER_ONLY = {
    "shapes/shape.go": """package shapes

type Shape interface {
\tArea() float64
}
""",
    "shapes/square.go": """package shapes

type Square struct{}

func (s Square) Area() float64 { return 1 }
""",
    "shapes/circle.go": """package shapes

type Circle struct{}

func (c *Circle) Area() float64 { return 2 }
""",
    # Its own package, so a sync touching it re-parses this directory alone
    # and reads every implementer back from the graph.
    "app/app.go": """package app

import "proj/shapes"

func Total(xs []shapes.Shape) float64 {
\tt := 0.0
\tfor _, s := range xs {
\t\tt += s.Area()
\t}
\treturn t
}
""",
}


def _caller_only_repo(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    for rel, text in CALLER_ONLY.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _total_calls(store: _StatefulIngestor) -> set[tuple[str, ...]]:
    return {
        edge
        for edge in _interface_edges(store)
        if edge[0] == "proj.app.app.Total" and edge[1] == "CALLS"
    }


@pytest.mark.parametrize("frontend", ["treesitter", "gotypes"])
def test_a_sync_reparsing_only_the_caller_keeps_every_dispatch_target(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, frontend: str
) -> None:
    # Only app/ is re-parsed across all 4 sync modes: Square and Circle come
    # from the unchanged shapes/ files and `s.Area()` reaches both with the
    # same labels as a clean index.
    label = "heuristic" if frontend == "treesitter" else "overload"
    for sync in ("fresh", "reused", "reingest-fresh", "reingest-reused"):
        base = temp_repo / f"caller_{sync}"
        root = _caller_only_repo(base / "synced")
        _sig_frontend(monkeypatch, frontend, root)
        store = _StatefulIngestor()
        first = _go_updater(store, root)
        first.run(force=True)
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        path = root / "app" / "app.go"
        path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        updater = first if sync.endswith("reused") else _go_updater(store, root)
        if sync.startswith("reingest"):
            updater.reingest(["app/app.go"])
        else:
            updater.run(force=False)

        clean_root = _caller_only_repo(base / "clean")
        (clean_root / "app" / "app.go").write_text(path.read_text(encoding="utf-8"))
        clean = _StatefulIngestor()
        _go_updater(clean, clean_root).run(force=True)
        assert _interface_edges(store) == _interface_edges(clean)
        assert _total_calls(store) == {
            ("proj.app.app.Total", "CALLS", "proj.shapes.shape.Shape.Area", "exact"),
            ("proj.app.app.Total", "CALLS", "proj.shapes.square.Square.Area", label),
            ("proj.app.app.Total", "CALLS", "proj.shapes.circle.Circle.Area", label),
        }


# --- a local nothing can type hides the outer one (CodeRabbit, PR #3360) ------

UNTYPED_SHADOWS = """package shapes

import "example.com/ext"

type Shape interface {
\tArea() float64
}

type Square struct{}

func (s Square) Area() float64 { return 1 }

type Other struct{}

func (o Other) Area() float64 { return 2 }

type Things []Shape

func FromCall(x Other, xs []Shape) float64 {
\tt := 0.0
\tfor _, x := range xs {
\t\tx := (func() Shape { return x })()
\t\tt += x.Area()
\t}
\treturn t + 3*x.Area()
}

func NamedSlice(x Other, xs Things) float64 {
\tt := 0.0
\tfor _, x := range xs {
\t\tt += 4 * x.Area()
\t}
\treturn t
}

func External(x Other, xs []ext.Shape) float64 {
\tt := 0.0
\tfor _, x := range xs {
\t\tt += 5 * x.Area()
\t}
\treturn t
}
"""


def _untyped_calls(
    mock_ingestor: MagicMock, project: str, caller: str, needle: str
) -> dict[str, str]:
    line, _ = _position(UNTYPED_SHADOWS, needle)
    pkg = f"{project}.shapes"
    return {
        callee.removeprefix(f"{pkg}."): str(resolution)
        for callee, resolution in _calls_by_line(mock_ingestor, f"{pkg}.{caller}")
        .get(line, {})
        .items()
    }


# --- a rename reaching a definition through a guess asks first (CodeRabbit) ---

MODULE_A = """package moda

type I1 interface {
\tM() int
}

type T1 struct{}

func (T1) M() int { return 1 }

var _ I1 = T1{}
"""

MODULE_B = """package modb

type I2 interface {
\tM() int
}

type T2 struct{}

func (T2) M() int { return 2 }

var _ I2 = T2{}
"""


def _two_modules(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # go/types proves each module's own pair; the pairs across the two, which
    # no single run compares, are matched by name.
    _write(root, "go.mod", "module moda\n\ngo 1.22\n")
    _write(root, "a.go", MODULE_A)
    _write(root, "modb/go.mod", "module modb\n\ngo 1.22\n")
    _write(root, "modb/b.go", MODULE_B)
    _gotypes_facts(
        monkeypatch,
        GoSemanticFacts(
            call_sites={},
            external_sites=set(),
            implements=[
                GoImplements(
                    "a.go",
                    *_position(MODULE_A, "T1 struct"),
                    "a.go",
                    *_position(MODULE_A, "I1 interface"),
                ),
                GoImplements(
                    "modb/b.go",
                    *_position(MODULE_B, "T2 struct"),
                    "modb/b.go",
                    *_position(MODULE_B, "I2 interface"),
                ),
            ],
            analysed_modules=(".", "modb"),
            checked_files=frozenset({"a.go", "modb/b.go"}),
            compared_types=_compared("a.go", MODULE_A)
            | _compared("modb/b.go", MODULE_B),
        ),
    )


# --- a package's own `error` and `any` (Greptile, PR #3360) ------------------

OWN_BUILTINS = """package errs

type error interface {
\tCode() int
}

type any interface {
\tCode() int
}

type I interface {
\terror
\tN()
}

type J interface {
\tany
\tN()
}

type T struct{}

func (T) Code() int { return 0 }
func (T) N()        {}

type U struct{}

func (U) N() {}

var _ I = T{}
"""

# Another package, so a sync touching it reads errs/ back from the graph.
OWN_BUILTINS_CALLER = """package other

import "proj/errs"

func Run(i errs.I) { i.N() }
"""


def _own_builtins_repo(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    for rel, text in (
        ("errs/errs.go", OWN_BUILTINS),
        ("other/other.go", OWN_BUILTINS_CALLER),
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


# --- a shadow is its package's, not its directory's (Greptile, PR #3360) -----

# Greptile's fixture: `p_test`, the external test package `go test` builds
# beside p, declares an `error` (or `any`) of its own. That name is another
# package's: p's `error` is still the predeclared one, and T is an I.
TEST_SHADOW_PACKAGE = """package p

type I interface {
\tBUILTIN
\tN()
}

type T struct{}

func (T) Error() string { return "" }
func (T) N()            {}

var _ I = T{}

func Run(i I) { i.N() }
"""

TEST_SHADOW = """package p_test

type BUILTIN interface {
\tCode()
}
"""

# p declares the name itself, in a production file or in one of its own
# `_test.go` files. T has Code() as well, so p compiles under `go test`
# (whose I asks for Code()) as under `go build`.
OWN_SHADOW_PACKAGE = """package p

type I interface {
\tBUILTIN
\tN()
}

type T struct{}

func (T) Code()         {}
func (T) Error() string { return "" }
func (T) N()            {}

type U struct{}

func (U) Error() string { return "" }
func (U) N()            {}

var _ I = T{}

func Run(i I) { i.N() }
"""

OWN_SHADOW = """package p

type BUILTIN interface {
\tCode()
}

type K interface {
\tBUILTIN
\tN()
}

type V struct{}

func (V) Code() {}
func (V) N()    {}

type W struct{}

func (W) Error() string { return "" }
func (W) N()            {}

var _ K = V{}
"""

SHADOW_CALLER = """package other

import "proj/p"

func Call(i p.I) { i.N() }
"""

_SHADOW_FILES = {
    "external_test": {"p/p.go": TEST_SHADOW_PACKAGE, "p/shadow_test.go": TEST_SHADOW},
    "production": {"p/p.go": OWN_SHADOW_PACKAGE, "p/own.go": OWN_SHADOW},
    "in_package_test": {"p/p.go": OWN_SHADOW_PACKAGE, "p/own_test.go": OWN_SHADOW},
}


def _shadow_repo(root: Path, name: str, files: dict[str, str]) -> Path:
    root.mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.replace("BUILTIN", name), encoding="utf-8")
    return root


def _go_checks(root: Path) -> None:
    # `go vet` on the host's build: it type-checks the test packages as
    # well, which `go build` skips.
    _go_checks_on(root, ("",))


# An import names a directory's importable package: p_test's Reader, which
# no importer can see, is no candidate for q's `p.Reader`.
IMPORTED_READER = """package p

type Reader interface {
\tRead()
}
"""

TEST_READER = """package p_test

type Reader interface {
\tClose()
}
"""

READER_EMBEDDER = """package q

import "proj/p"

type I interface {
\tp.Reader
\tN()
}

type T struct{}

func (T) Read() {}
func (T) N()    {}

var _ I = T{}
"""

# A method named `error` declares nothing in its package's scope.
METHOD_NAMED_ERROR = """package p

type I interface {
\terror
\tN()
}

type scanner struct{}

func (s *scanner) error(msg string) {}
"""

METHOD_NAMED_ERROR_USER = """package q

import "proj/p"

type T struct{}

func (T) Error() string { return "" }
func (T) N()            {}

var _ p.I = T{}
"""


def test_package_and_test_builtin_shadows_and_embedded_imports(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Package's own `error` and `any` replace the predeclared ones.
    own_root = _own_builtins_repo(temp_repo / "own" / "proj")
    own_ingestor = MagicMock()
    create_and_run_updater(own_root, own_ingestor, skip_if_missing="go")
    pkg = "proj.errs.errs"
    own_impl = _labels(own_ingestor, cs.RelationshipType.IMPLEMENTS)
    assert own_impl[(f"{pkg}.T", f"{pkg}.I")] == cs.EdgeResolution.HEURISTIC
    assert own_impl[(f"{pkg}.T", f"{pkg}.J")] == cs.EdgeResolution.HEURISTIC
    assert (f"{pkg}.U", f"{pkg}.I") not in own_impl
    assert (f"{pkg}.U", f"{pkg}.J") not in own_impl
    own_ov = _labels(own_ingestor, cs.RelationshipType.OVERRIDES)
    assert own_ov[(f"{pkg}.T.N", f"{pkg}.I.N")] == cs.EdgeResolution.HEURISTIC
    assert (f"{pkg}.U.N", f"{pkg}.J.N") not in own_ov
    own_calls = {
        callee
        for caller, callee in _edges(own_ingestor, cs.RelationshipType.CALLS)
        if caller == "proj.other.other.Run"
    }
    assert f"{pkg}.T.N" in own_calls
    assert f"{pkg}.U.N" not in own_calls
    _go_checks(own_root)

    # 2. External test package `p_test` shadowing error/any leaves `p` alone.
    for name in ("error", "any"):
        root = _shadow_repo(
            temp_repo / f"ext_{name}" / "proj", name, _SHADOW_FILES["external_test"]
        )
        before = _go_sources(root)
        ingestor = MagicMock()
        graph = _rename_index(root, ingestor)
        p_pkg = "proj.p.p"
        assert (
            _labels(ingestor, cs.RelationshipType.IMPLEMENTS)[
                (f"{p_pkg}.T", f"{p_pkg}.I")
            ]
            == cs.EdgeResolution.HEURISTIC
        )
        assert (
            _labels(ingestor, cs.RelationshipType.OVERRIDES)[
                (f"{p_pkg}.T.N", f"{p_pkg}.I.N")
            ]
            == cs.EdgeResolution.HEURISTIC
        )
        assert (f"{p_pkg}.Run", f"{p_pkg}.T.N") in _edges(
            ingestor, cs.RelationshipType.CALLS
        )
        report = rename(
            root,
            _query(graph),
            graph.project,
            f"{p_pkg}.T.N",
            "M",
            allow_heuristic=True,
        )
        assert report.applied, report.message
        text = (root / "p" / "p.go").read_text(encoding="utf-8")
        assert "\tM()\n" in text, text
        assert "func (T) M()" in text, text
        _go_checks_after(root, before, ("",))

    # 3. Package shadow in production vs in-package `_test.go` file.
    for where in ("production", "in_package_test"):
        for name in ("error", "any"):
            root = _shadow_repo(
                temp_repo / f"sh_{where}_{name}" / "proj", name, _SHADOW_FILES[where]
            )
            before = _go_sources(root)
            ingestor = MagicMock()
            graph = _rename_index(root, ingestor)
            p_pkg = "proj.p.p"
            own = "proj.p.own" if where == "production" else "proj.p.own_test"
            implements = _labels(ingestor, cs.RelationshipType.IMPLEMENTS)
            assert (
                implements[(f"{p_pkg}.T", f"{p_pkg}.I")] == cs.EdgeResolution.HEURISTIC
            )
            assert ((f"{p_pkg}.U", f"{p_pkg}.I") in implements) is (
                where != "production"
            )
            assert implements[(f"{own}.V", f"{own}.K")] == cs.EdgeResolution.HEURISTIC
            assert (f"{own}.W", f"{own}.K") not in implements
            report = rename(
                root,
                _query(graph),
                graph.project,
                f"{p_pkg}.T.N",
                "M",
                allow_heuristic=True,
            )
            assert report.applied, report.message
            text = (root / "p" / "p.go").read_text(encoding="utf-8")
            assert "\tM()\n" in text, text
            assert "func (T) M()" in text, text
            assert ("func (U) M()" in text) is (where != "production"), text
            _go_checks_after(root, before, ("",))

    # 4. Embedded import `p.Reader` ignores `p_test.Reader`.
    imp_root = _shadow_repo(
        temp_repo / "imp_reader" / "proj",
        "error",
        {
            "p/p.go": IMPORTED_READER,
            "p/reader_test.go": TEST_READER,
            "q/q.go": READER_EMBEDDER,
        },
    )
    imp_before = _go_sources(imp_root)
    imp_ingestor = MagicMock()
    imp_graph = _rename_index(imp_root, imp_ingestor)
    assert (
        _labels(imp_ingestor, cs.RelationshipType.IMPLEMENTS)[
            ("proj.q.q.T", "proj.q.q.I")
        ]
        == cs.EdgeResolution.HEURISTIC
    )
    inherits = _edges(imp_ingestor, cs.RelationshipType.INHERITS)
    assert ("proj.q.q.I", "proj.p.p.Reader") in inherits
    assert ("proj.q.q.I", "proj.p.reader_test.Reader") not in inherits
    imp_report = rename(
        imp_root,
        _query(imp_graph),
        imp_graph.project,
        "proj.q.q.T.N",
        "M",
        allow_heuristic=True,
    )
    assert imp_report.applied, imp_report.message
    imp_text = (imp_root / "q" / "q.go").read_text(encoding="utf-8")
    assert "\tM()\n" in imp_text, imp_text
    assert "func (T) M()" in imp_text, imp_text
    _go_checks_after(imp_root, imp_before, ("",))


def test_sync_reads_builtin_shadows_and_method_named_error_back(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Sync reads package's own `error` back as initial parse did.
    for sync in ("fresh", "reused"):
        base = temp_repo / f"own_sync_{sync}"
        root = _own_builtins_repo(base / "synced")
        store = _StatefulIngestor()
        first = _go_updater(store, root)
        first.run(force=True)
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        path = root / "other" / "other.go"
        path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        (first if sync == "reused" else _go_updater(store, root)).run(force=False)
        clean_root = _own_builtins_repo(base / "clean")
        (clean_root / "other" / "other.go").write_text(path.read_text(encoding="utf-8"))
        clean = _StatefulIngestor()
        _go_updater(clean, clean_root).run(force=True)
        assert _interface_edges(store) == _interface_edges(clean)
        assert (
            "proj.other.other.Run",
            "CALLS",
            "proj.errs.errs.T.N",
            "heuristic",
        ) in _interface_edges(store)

    # 2. Sync reads shadows back by package across all 3 shadow scopes & both builtins.
    for where in sorted(_SHADOW_FILES):
        for name in ("error", "any"):
            for sync in ("fresh", "reused"):
                files = {**_SHADOW_FILES[where], "other/other.go": SHADOW_CALLER}
                base = temp_repo / f"shsync_{where}_{name}_{sync}"
                root = _shadow_repo(base / "synced", name, files)
                store = _StatefulIngestor()
                first = _go_updater(store, root)
                first.run(force=True)
                cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
                path = root / "other" / "other.go"
                path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
                os.utime(path, (cache_mtime + 1, cache_mtime + 1))
                (first if sync == "reused" else _go_updater(store, root)).run(
                    force=False
                )
                clean_root = _shadow_repo(base / "clean", name, files)
                (clean_root / "other" / "other.go").write_text(
                    path.read_text(encoding="utf-8")
                )
                clean = _StatefulIngestor()
                _go_updater(clean, clean_root).run(force=True)
                synced = _interface_edges(store)
                assert synced == _interface_edges(clean)
                assert ("proj.p.p.T", "IMPLEMENTS", "proj.p.p.I", "heuristic") in synced
                assert (
                    "proj.other.other.Call",
                    "CALLS",
                    "proj.p.p.T.N",
                    "heuristic",
                ) in synced

    # 3. A method named `error` shadows nothing on fresh or reused sync.
    err_files = {"p/p.go": METHOD_NAMED_ERROR, "q/q.go": METHOD_NAMED_ERROR_USER}
    for sync in ("fresh", "reused"):
        base = temp_repo / f"meth_err_{sync}"
        root = _shadow_repo(base / "synced", "error", err_files)
        _go_checks(root)
        store = _StatefulIngestor()
        first = _go_updater(store, root)
        first.run(force=True)
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        path = root / "q" / "q.go"
        path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        (first if sync == "reused" else _go_updater(store, root)).run(force=False)
        clean_root = _shadow_repo(base / "clean", "error", err_files)
        (clean_root / "q" / "q.go").write_text(path.read_text(encoding="utf-8"))
        clean = _StatefulIngestor()
        _go_updater(clean, clean_root).run(force=True)
        synced = _interface_edges(store)
        assert synced == _interface_edges(clean)
        assert ("proj.q.q.T", "IMPLEMENTS", "proj.p.p.I", "heuristic") in synced


# --- a type go/types skips keeps the name match (Greptile, PR #3360) ----------

GENERIC = """package gen

type Speaker interface {
\tSpeak() string
}

type Box[T any] struct{ v T }

func (b Box[T]) Speak() string { return "box" }

type Getter[T any] interface {
\tGet() T
}

type IntBox struct{}

func (IntBox) Get() int { return 1 }

type Label string

type Cat struct{}

func (Cat) Speak() Label { return "" }

func Use(s Speaker) string { return s.Speak() }

var _ Speaker = Box[int]{}
var _ Getter[int] = IntBox{}
"""


@pytest.mark.parametrize("mode", ["offline", "real"])
def test_a_generic_type_or_interface_keeps_the_name_match(
    temp_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    # go/types compares no generic type or interface, so its silence about
    # Box and Getter is no verdict; Cat's Speak() Label is one it gave.
    variants = ("recorded", "treesitter") if mode == "offline" else ("real",)
    for facts in variants:
        with monkeypatch.context() as patch:
            root = temp_repo / f"gen_{facts}" / "gogen"
            root.mkdir(parents=True)
            (root / "go.mod").write_text("module gogen\n\ngo 1.22\n", encoding="utf-8")
            (root / "gen.go").write_text(GENERIC, encoding="utf-8")
            if facts == "real":
                _sig_frontend(patch, "gotypes", root)
            elif facts == "recorded":
                _gotypes_facts(
                    patch,
                    GoSemanticFacts(
                        call_sites={},
                        external_sites=set(),
                        implements=[],
                        analysed_modules=(".",),
                        checked_files=frozenset({"gen.go"}),
                        compared_types=_compared("gen.go", GENERIC),
                    ),
                )
            else:
                patch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
            ingestor = MagicMock()
            create_and_run_updater(root, ingestor, skip_if_missing="go")
            pkg = "gogen.gen"
            implements = _labels(ingestor, cs.RelationshipType.IMPLEMENTS)
            assert implements[(f"{pkg}.Box", f"{pkg}.Speaker")] == "heuristic"
            assert implements[(f"{pkg}.IntBox", f"{pkg}.Getter")] == "heuristic"
            overrides = _labels(ingestor, cs.RelationshipType.OVERRIDES)
            assert (
                overrides[(f"{pkg}.Box.Speak", f"{pkg}.Speaker.Speak")] == "heuristic"
            )
            calls = {
                callee
                for caller, callee in _edges(ingestor, cs.RelationshipType.CALLS)
                if caller == f"{pkg}.Use"
            }
            assert f"{pkg}.Box.Speak" in calls
            cat = (f"{pkg}.Cat", f"{pkg}.Speaker")
            if facts == "treesitter":
                assert implements[cat] == "heuristic"
            else:
                assert cat not in implements
                assert f"{pkg}.Cat.Speak" not in calls


# --- a name each build declares again (Greptile, PR #3360) -------------------

_LINUX_ONLY = "//go:build linux\n\n"
_NOT_LINUX = "//go:build !linux\n\n"

VARIANT_I = """package p

type I interface {
\tM()
}
"""

# Greptile's fixture: `p.I` is declared once per build, the same in both.
VARIANT_EMBEDDER = """package q

import "proj/p"

type J interface {
\tp.I
\tN()
}

type T struct{}

func (T) M() {}
func (T) N() {}

var _ J = T{}
"""

_VARIANT_STYLES = {
    # By file name, and by `//go:build` line; a single declaration is the
    # control both must match.
    "suffix": {"p/i_linux.go": VARIANT_I, "p/i_windows.go": VARIANT_I},
    "tag": {
        "p/i_a.go": _LINUX_ONLY + VARIANT_I,
        "p/i_b.go": _NOT_LINUX + VARIANT_I,
    },
    "single": {"p/i.go": VARIANT_I},
}


def _variant_repo(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


# Where `_go_checks_on` marks the (sources, GOOS) pairs it found compiling,
# shared by every xdist worker of the session.
_VETTED: list[Path] = []


@pytest.fixture
def _shared_vet_cache(tmp_path_factory: pytest.TempPathFactory) -> None:
    _VETTED[:] = [shared_session_dir(tmp_path_factory, "go-vetted")]


def _go_sources_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix == cs.EXT_GO or path.name == "go.mod":
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _go_checks_on(root: Path, goos: tuple[str, ...] = ("linux", "windows")) -> None:
    # `go vet` for each GOOS: a rename must leave every build that compiled
    # compiling, and vet type-checks every package and every test file (a
    # `go build` of these libraries added a second compile and nothing
    # more). Sources already vetted for a GOOS in this session, as a
    # parametrized fixture is, are not vetted again.
    if (go := shutil.which("go")) is None:
        return
    digest = _go_sources_digest(root)
    for target in goos:
        marker = _VETTED[0] / f"{digest}-{target or 'host'}" if _VETTED else None
        if marker is not None and marker.exists():
            continue
        done = subprocess.run(
            [go, "vet", "./..."],
            cwd=root,
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            # "" is the host's build.
            env=(
                {**os.environ, "GOOS": target, "GOARCH": "amd64", "CGO_ENABLED": "0"}
                if target
                else None
            ),
        )
        assert done.returncode == 0, (target, done.stderr)
        if marker is not None:
            marker.touch()


def _go_sources(root: Path) -> dict[str, bytes]:
    # The Go sources as they stand, for `_go_checks_after`.
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.suffix == cs.EXT_GO or path.name == "go.mod"
    }


def _go_checks_after(
    root: Path,
    before: dict[str, bytes],
    goos: tuple[str, ...] = ("linux", "windows"),
) -> None:
    """`go vet` on each GOOS after a rename: it must leave every build
    compiling. The tree before it (`before`, from `_go_sources`) is vetted
    only when one fails, to tell a fixture that never compiled from a build
    the rename broke; vetting it first as well cost a `go` process per GOOS
    and test, slowest on Windows, and could fail no test this passes."""
    try:
        _go_checks_on(root, goos)
    except AssertionError:
        with tempfile.TemporaryDirectory() as tmp:
            for rel, data in before.items():
                path = Path(tmp) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            _go_checks_on(Path(tmp), goos)
        raise


# The builds' `I` differ: T and Y are a J on Linux, U and X on Windows, V
# on neither.
DIFFERING_FILES = {
    "p/i_linux.go": VARIANT_I,
    "p/i_windows.go": """package p

type I interface {
\tW()
}
""",
    "p/j.go": """package p

type J interface {
\tI
\tN()
}
""",
    "p/t_linux.go": """package p

type T struct{}

func (T) M() {}
func (T) N() {}

var _ J = T{}
""",
    "p/u_windows.go": """package p

type U struct{}

func (U) W() {}
func (U) N() {}

var _ J = U{}
""",
    "p/v.go": """package p

type V struct{}

func (V) N() {}
""",
    # Files every build compiles, whose types are a J on one OS alone.
    "p/x.go": """package p

type X struct{}

func (X) W() {}
func (X) N() {}
""",
    "p/y.go": """package p

type Y struct{}

func (Y) M() {}
func (Y) N() {}
""",
}


# What the helper proves on each OS: the pairs of the files that build reads.
_DIFFERING_PROOFS = {
    "linux": [
        ("p/t_linux.go", "T", "p/j.go", "J"),
        ("p/t_linux.go", "T", "p/i_linux.go", "I"),
        ("p/y.go", "Y", "p/j.go", "J"),
        ("p/y.go", "Y", "p/i_linux.go", "I"),
    ],
    "windows": [
        ("p/u_windows.go", "U", "p/j.go", "J"),
        ("p/u_windows.go", "U", "p/i_windows.go", "I"),
        ("p/x.go", "X", "p/j.go", "J"),
        ("p/x.go", "X", "p/i_windows.go", "I"),
    ],
}


def _differing_gotypes(monkeypatch: pytest.MonkeyPatch, goos: str) -> None:
    other = "windows" if goos == "linux" else "linux"
    read = {rel: text for rel, text in DIFFERING_FILES.items() if other not in rel}
    _gotypes_facts(
        monkeypatch,
        GoSemanticFacts(
            call_sites={},
            external_sites=set(),
            implements=[
                GoImplements(
                    impl_file,
                    *_position(DIFFERING_FILES[impl_file], f"{impl} struct"),
                    iface_file,
                    *_position(DIFFERING_FILES[iface_file], f"{iface} interface"),
                )
                for impl_file, impl, iface_file, iface in _DIFFERING_PROOFS[goos]
            ],
            analysed_modules=(".",),
            checked_files=frozenset(read),
            compared_types=frozenset().union(
                *(_compared(rel, text) for rel, text in read.items())
            ),
        ),
    )


def _recorded_identical_gotypes(monkeypatch: pytest.MonkeyPatch) -> None:
    _gotypes_facts(
        monkeypatch,
        GoSemanticFacts(
            call_sites={},
            external_sites=set(),
            implements=[
                GoImplements(
                    "q/q.go",
                    *_position(VARIANT_EMBEDDER, "T struct"),
                    "q/q.go",
                    *_position(VARIANT_EMBEDDER, "J interface"),
                ),
                GoImplements(
                    "q/q.go",
                    *_position(VARIANT_EMBEDDER, "T struct"),
                    "p/i_linux.go",
                    *_position(VARIANT_I, "I interface"),
                ),
            ],
            analysed_modules=(".",),
            checked_files=frozenset({"p/i_linux.go", "q/q.go"}),
            compared_types=_compared("p/i_linux.go", VARIANT_I)
            | _compared("q/q.go", VARIANT_EMBEDDER),
        ),
    )


# Files one build compiles together: a redeclaration there, so `I` names
# no one interface, and J's method set stays unknown.
_OVERLAPPING = {
    "arch": {"p/i_linux.go": VARIANT_I, "p/i_amd64.go": VARIANT_I},
    "plain": {"p/a.go": VARIANT_I, "p/b.go": VARIANT_I},
    "tag": {"p/i_a.go": _LINUX_ONLY + VARIANT_I, "p/i_b.go": VARIANT_I},
}

LOCAL_EMBEDDER = """package p

type J interface {
\tI
\tN()
}

type T struct{}

func (T) M() {}
func (T) N() {}
"""

# A type each build declares again, its methods in a file both compile.
TYPE_VARIANT_FILES = {
    "p/t_linux.go": "package p\n\ntype T struct{ a int }\n",
    "p/t_windows.go": "package p\n\ntype T struct{ b int }\n",
    "p/t.go": """package p

func (T) M() {}
func (T) N() {}
""",
    "p/m_windows.go": """package p

func (T) W() {}

type I2 interface {
\tM()
\tW()
}

var _ I2 = T{}

func Run2(i I2) { i.M() }
""",
    "p/i.go": """package p

type I interface {
\tM()
\tN()
}

var _ I = T{}

func Run(i I) { i.M() }
""",
}

# `error` is p's own on Windows alone: elsewhere it is the predeclared one.
PARTIAL_SHADOW_FILES = {
    "p/err_windows.go": """package p

type error interface {
\tCode()
}
""",
    "p/i.go": """package p

type I interface {
\terror
\tN()
}
""",
    "p/t_linux.go": """package p

type T struct{}

func (T) Error() string { return "" }
func (T) N()            {}

var _ I = T{}
""",
    "p/u_windows.go": """package p

type U struct{}

func (U) Code() {}
func (U) N()    {}

var _ I = U{}
""",
}

PARTIAL_SHADOW_CALLER = """package other

import "proj/p"

func Call(i p.I) { i.N() }
"""

# A asks for M() on Linux and W() on Windows, B for L() and R(): J is
# {M, L, N} on Linux and {W, R, N} on Windows, and never {M, R, N}.
COMBINED_FILES = {
    "p/a_linux.go": "package p\n\ntype A interface {\n\tM()\n}\n",
    "p/a_windows.go": "package p\n\ntype A interface {\n\tW()\n}\n",
    "p/b_linux.go": "package p\n\ntype B interface {\n\tL()\n}\n",
    "p/b_windows.go": "package p\n\ntype B interface {\n\tR()\n}\n",
    "p/j.go": "package p\n\ntype J interface {\n\tA\n\tB\n\tN()\n}\n",
    "p/t.go": """package p

type T struct{}

func (T) M() {}
func (T) L() {}
func (T) N() {}
""",
    "p/t_linux.go": "package p\n\nvar _ J = T{}\n",
    "p/v.go": """package p

type V struct{}

func (V) W() {}
func (V) R() {}
func (V) N() {}
""",
    "p/v_windows.go": "package p\n\nvar _ J = V{}\n",
    # M from Linux's A, R from Windows' B: a J in no build.
    "p/u.go": """package p

type U struct{}

func (U) M() {}
func (U) R() {}
func (U) N() {}
""",
}


def _combined_gotypes(monkeypatch: pytest.MonkeyPatch) -> None:
    linux = {rel: text for rel, text in COMBINED_FILES.items() if "windows" not in rel}
    t_file, j_file = COMBINED_FILES["p/t.go"], COMBINED_FILES["p/j.go"]
    _gotypes_facts(
        monkeypatch,
        GoSemanticFacts(
            call_sites={},
            external_sites=set(),
            implements=[
                GoImplements(
                    "p/t.go",
                    *_position(t_file, "T struct"),
                    "p/j.go",
                    *_position(j_file, "J interface"),
                )
            ],
            analysed_modules=(".",),
            checked_files=frozenset(linux),
            compared_types=frozenset().union(
                *(_compared(rel, text) for rel, text in linux.items())
            ),
        ),
    )


def test_build_variant_embeds_overlapping_ambiguity_and_type_variants(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Embedded name declared once per build (suffix, tag, single) keeps its method set.
    for style in sorted(_VARIANT_STYLES):
        files = {**_VARIANT_STYLES[style], "q/q.go": VARIANT_EMBEDDER}
        root = _variant_repo(temp_repo / f"style_{style}" / "proj", files)
        before = _go_sources(root)
        ingestor = MagicMock()
        graph = _rename_index(root, ingestor)
        assert (
            _labels(ingestor, cs.RelationshipType.IMPLEMENTS)[
                ("proj.q.q.T", "proj.q.q.J")
            ]
            == cs.EdgeResolution.HEURISTIC
        )
        assert (
            _labels(ingestor, cs.RelationshipType.OVERRIDES)[
                ("proj.q.q.T.N", "proj.q.q.J.N")
            ]
            == cs.EdgeResolution.HEURISTIC
        )
        report = rename(
            root,
            _query(graph),
            graph.project,
            "proj.q.q.T.N",
            "O",
            allow_heuristic=True,
        )
        assert report.applied, report.message
        text = (root / "q" / "q.go").read_text(encoding="utf-8")
        assert "\tO()\n" in text, text
        assert "func (T) O()" in text, text
        _go_checks_after(root, before)

    # 2. Overlapping declarations compiled by one build stay ambiguous (imported & local).
    for overlap in sorted(_OVERLAPPING):
        for embed in ("imported", "local"):
            ov_files = dict(_OVERLAPPING[overlap])
            if embed == "imported":
                ov_files["q/q.go"] = VARIANT_EMBEDDER.replace("\nvar _ J = T{}\n", "")
                pkg = "proj.q.q"
            else:
                ov_files["p/j.go"] = LOCAL_EMBEDDER
                pkg = "proj.p.j"
            ov_root = _variant_repo(
                temp_repo / f"ov_{overlap}_{embed}" / "proj", ov_files
            )
            ov_ingestor = MagicMock()
            create_and_run_updater(ov_root, ov_ingestor, skip_if_missing="go")
            assert (f"{pkg}.T", f"{pkg}.J") not in _labels(
                ov_ingestor, cs.RelationshipType.IMPLEMENTS
            )

    # 3. A type declared in each build inherits methods from files both compile.
    tv_root = _variant_repo(temp_repo / "type_var" / "proj", TYPE_VARIANT_FILES)
    tv_before = _go_sources(tv_root)
    tv_ingestor = MagicMock()
    tv_graph = _rename_index(tv_root, tv_ingestor)
    linux, windows = "proj.p.t_linux.T", "proj.p.t_windows.T"
    tv_impl = _labels(tv_ingestor, cs.RelationshipType.IMPLEMENTS)
    assert tv_impl[(linux, "proj.p.i.I")] == cs.EdgeResolution.HEURISTIC
    assert tv_impl[(windows, "proj.p.i.I")] == cs.EdgeResolution.HEURISTIC
    assert tv_impl[(windows, "proj.p.m_windows.I2")] == cs.EdgeResolution.HEURISTIC
    assert (linux, "proj.p.m_windows.I2") not in tv_impl
    nodes = _node_labels(tv_ingestor)
    assert {f"{linux}.M", f"{linux}.N", f"{windows}.W"} <= nodes.keys()
    assert f"{windows}.M" not in nodes
    assert f"{linux}.W" not in nodes
    assert (f"{linux}.M", "proj.p.m_windows.I2.M") in _labels(
        tv_ingestor, cs.RelationshipType.OVERRIDES
    )
    tv_calls = _edges(tv_ingestor, cs.RelationshipType.CALLS)
    assert ("proj.p.m_windows.Run2", f"{linux}.M") in tv_calls
    assert ("proj.p.i.Run", f"{linux}.M") in tv_calls
    tv_report = rename(
        tv_root,
        _query(tv_graph),
        tv_graph.project,
        "proj.p.m_windows.I2.M",
        "Y",
        allow_heuristic=True,
    )
    assert tv_report.applied, tv_report.message
    assert "func (T) Y()" in (tv_root / "p" / "t.go").read_text(encoding="utf-8")
    _go_checks_after(tv_root, tv_before)


@pytest.mark.parametrize("mode", ["offline", "real"])
def test_differing_agreeing_and_combined_build_embeds(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    real_frontends = ("real", "real-linux", "real-windows", "real-darwin")

    # 1. Differing per-build `I`: links each build's implementers and keeps one-build proofs.
    diff_frontends = (
        ("treesitter", "recorded-linux", "recorded-windows")
        if mode == "offline"
        else real_frontends
    )
    for frontend in diff_frontends:
        with monkeypatch.context() as patch:
            root = _variant_repo(
                temp_repo / f"diff_{frontend}" / "proj", DIFFERING_FILES
            )
            before = _go_sources(root)
            proven_on = frontend.removeprefix("recorded-")
            if frontend.startswith("real"):
                proven_on = _real_build(patch, root, DIFFERING_FILES, frontend)
            elif frontend != "treesitter":
                _differing_gotypes(patch, proven_on)
            else:
                patch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
            ingestor = MagicMock()
            graph = _rename_index(root, ingestor)
            implements = _labels(ingestor, cs.RelationshipType.IMPLEMENTS)
            for owner in (
                "proj.p.t_linux.T",
                "proj.p.u_windows.U",
                "proj.p.x.X",
                "proj.p.y.Y",
            ):
                assert implements[(owner, "proj.p.j.J")] == cs.EdgeResolution.HEURISTIC
            assert ("proj.p.v.V", "proj.p.j.J") not in implements
            for owner, own in (
                ("proj.p.t_linux.T", "linux"),
                ("proj.p.x.X", "windows"),
            ):
                expected = (
                    None
                    if frontend != "treesitter" and own == proven_on
                    else cs.EdgeResolution.HEURISTIC
                )
                assert implements[(owner, f"proj.p.i_{own}.I")] == expected
            overrides = _labels(ingestor, cs.RelationshipType.OVERRIDES)
            for owner in ("proj.p.t_linux.T", "proj.p.u_windows.U"):
                assert (
                    overrides[(f"{owner}.N", "proj.p.j.J.N")]
                    == cs.EdgeResolution.HEURISTIC
                )
            assert ("proj.p.v.V.N", "proj.p.j.J.N") not in overrides
            report = rename(
                root,
                _query(graph),
                graph.project,
                "proj.p.t_linux.T.N",
                "O",
                allow_heuristic=True,
            )
            assert report.applied, report.message
            assert "func (U) O()" in (root / "p" / "u_windows.go").read_text(
                encoding="utf-8"
            )
            assert "func (X) O()" in (root / "p" / "x.go").read_text(encoding="utf-8")
            assert "func (Y) O()" in (root / "p" / "y.go").read_text(encoding="utf-8")
            assert "func (V) N()" in (root / "p" / "v.go").read_text(encoding="utf-8")
            _go_checks_after(root, before)

    # 2. Agreeing builds keep the go/types proof (Darwin has no p.I -> heuristic).
    agree_files = {**_VARIANT_STYLES["suffix"], "q/q.go": VARIANT_EMBEDDER}
    agree_frontends = ("recorded",) if mode == "offline" else real_frontends
    for frontend in agree_frontends:
        with monkeypatch.context() as patch:
            root = _variant_repo(temp_repo / f"agree_{frontend}" / "proj", agree_files)
            goos = "linux"
            if frontend.startswith("real"):
                goos = _real_build(patch, root, agree_files, frontend)
            else:
                _recorded_identical_gotypes(patch)
            ingestor = MagicMock()
            create_and_run_updater(root, ingestor, skip_if_missing="go")
            expected = None if goos != "darwin" else cs.EdgeResolution.HEURISTIC
            assert (
                _labels(ingestor, cs.RelationshipType.IMPLEMENTS)[
                    ("proj.q.q.T", "proj.q.q.J")
                ]
                == expected
            )
            assert (
                _labels(ingestor, cs.RelationshipType.OVERRIDES)[
                    ("proj.q.q.T.N", "proj.q.q.J.N")
                ]
                == expected
            )

    # 3. Multiple embeds combine only builds that compile together (never cross-OS U).
    comb_frontends = ("treesitter", "recorded") if mode == "offline" else real_frontends
    for frontend in comb_frontends:
        with monkeypatch.context() as patch:
            root = _variant_repo(
                temp_repo / f"comb_{frontend}" / "proj", COMBINED_FILES
            )
            before = _go_sources(root)
            if frontend.startswith("real"):
                _real_build(patch, root, COMBINED_FILES, frontend)
            elif frontend == "recorded":
                _combined_gotypes(patch)
            else:
                patch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
            ingestor = MagicMock()
            graph = _rename_index(root, ingestor)
            implements = _labels(ingestor, cs.RelationshipType.IMPLEMENTS)
            assert ("proj.p.t.T", "proj.p.j.J") in implements
            assert ("proj.p.v.V", "proj.p.j.J") in implements
            assert ("proj.p.u.U", "proj.p.j.J") not in implements
            overrides = _labels(ingestor, cs.RelationshipType.OVERRIDES)
            assert ("proj.p.u.U.N", "proj.p.j.J.N") not in overrides
            assert ("proj.p.t.T.N", "proj.p.j.J.N") in overrides
            report = rename(
                root,
                _query(graph),
                graph.project,
                "proj.p.t.T.N",
                "O",
                allow_heuristic=True,
            )
            assert report.applied, report.message
            assert "func (V) O()" in (root / "p" / "v.go").read_text(encoding="utf-8")
            assert "func (U) N()" in (root / "p" / "u.go").read_text(encoding="utf-8")
            _go_checks_after(root, before)


def test_sync_reads_partial_shadow_and_build_variant_embeds_back(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Partial-build `error` shadow (parse, fresh sync, reused sync).
    ps_files = {**PARTIAL_SHADOW_FILES, "other/other.go": PARTIAL_SHADOW_CALLER}
    for sync in ("parse", "fresh", "reused"):
        base = temp_repo / f"ps_{sync}"
        root = _variant_repo(base / "synced", ps_files)
        _go_checks_on(root)
        store = _StatefulIngestor()
        first = _go_updater(store, root)
        first.run(force=True)
        if sync != "parse":
            cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
            path = root / "other" / "other.go"
            path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
            os.utime(path, (cache_mtime + 1, cache_mtime + 1))
            (first if sync == "reused" else _go_updater(store, root)).run(force=False)
            clean_root = _variant_repo(base / "clean", ps_files)
            (clean_root / "other" / "other.go").write_text(
                path.read_text(encoding="utf-8")
            )
            clean = _StatefulIngestor()
            _go_updater(clean, clean_root).run(force=True)
            assert _interface_edges(store) == _interface_edges(clean)
        edges = _interface_edges(store)
        for owner in ("proj.p.t_linux.T", "proj.p.u_windows.U"):
            assert (owner, "IMPLEMENTS", "proj.p.i.I", "heuristic") in edges
            assert (
                "proj.other.other.Call",
                "CALLS",
                f"{owner}.N",
                "heuristic",
            ) in edges

    # 2. Imported build-variant embeds read back on sync (fresh & reused).
    imp_files = {
        **_VARIANT_STYLES["suffix"],
        "p/i_windows.go": DIFFERING_FILES["p/i_windows.go"],
        "q/q.go": VARIANT_EMBEDDER.replace("\nvar _ J = T{}\n", ""),
        "q/u_windows.go": """package q

type U struct{}

func (U) W() {}
func (U) N() {}
""",
        "other/other.go": """package other

import "proj/q"

func Call(j q.J) { j.N() }
""",
    }
    for sync in ("fresh", "reused"):
        base = temp_repo / f"imp_emb_{sync}"
        root = _variant_repo(base / "synced", imp_files)
        _go_checks_on(root)
        store = _StatefulIngestor()
        first = _go_updater(store, root)
        first.run(force=True)
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        path = root / "other" / "other.go"
        path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        (first if sync == "reused" else _go_updater(store, root)).run(force=False)
        clean_root = _variant_repo(base / "clean", imp_files)
        (clean_root / "other" / "other.go").write_text(path.read_text(encoding="utf-8"))
        clean = _StatefulIngestor()
        _go_updater(clean, clean_root).run(force=True)
        synced = _interface_edges(store)
        assert synced == _interface_edges(clean)
        for owner in ("proj.q.q.T", "proj.q.u_windows.U"):
            assert (owner, "IMPLEMENTS", "proj.q.q.J", "heuristic") in synced
            assert (
                "proj.other.other.Call",
                "CALLS",
                f"{owner}.N",
                "heuristic",
            ) in synced

    # 3. Local build-variant embeds read back on sync (fresh & reused).
    loc_files = {
        **DIFFERING_FILES,
        "other/other.go": """package other

import "proj/p"

func Call(j p.J) { j.N() }
""",
    }
    for sync in ("fresh", "reused"):
        base = temp_repo / f"loc_emb_{sync}"
        root = _variant_repo(base / "synced", loc_files)
        store = _StatefulIngestor()
        first = _go_updater(store, root)
        first.run(force=True)
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        path = root / "other" / "other.go"
        path.write_text(path.read_text(encoding="utf-8") + "// synced\n")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        (first if sync == "reused" else _go_updater(store, root)).run(force=False)
        clean_root = _variant_repo(base / "clean", loc_files)
        (clean_root / "other" / "other.go").write_text(path.read_text(encoding="utf-8"))
        clean = _StatefulIngestor()
        _go_updater(clean, clean_root).run(force=True)
        synced = _interface_edges(store)
        assert synced == _interface_edges(clean)
        for owner in ("proj.p.t_linux.T", "proj.p.u_windows.U"):
            assert (owner, "IMPLEMENTS", "proj.p.j.J", "heuristic") in synced
            assert (
                "proj.other.other.Call",
                "CALLS",
                f"{owner}.N",
                "heuristic",
            ) in synced
        assert not any(edge[0] == "proj.p.v.V" for edge in synced)


# --- a call binds the build its caller compiles in (Greptile, PR #3360) -------

CALLER_BUILD_FILES = {
    "p/i_linux.go": "package p\n\ntype I interface {\n\tM() int\n}\n",
    "p/i_windows.go": "package p\n\ntype I interface {\n\tM() string\n\tX()\n}\n",
    "p/j.go": "package p\n\ntype J interface {\n\tI\n\tN()\n}\n",
    "p/t_linux.go": """package p

type T struct{}

func (T) M() int { return 0 }
func (T) N()     {}

var _ J = T{}
""",
    "p/u_windows.go": """package p

type U struct{}

func (U) M() string { return "" }
func (U) X()        {}
func (U) N()        {}

var _ J = U{}
""",
    "p/c_windows.go": """package p

func CallM(j J) { j.M() }

func CallX(j J) { j.X() }
""",
    "p/c.go": "package p\n\nfunc CallAny(j J) { j.M() }\n",
}


def _calls_from(mock_ingestor: MagicMock, caller: str) -> dict[str, str | None]:
    return {
        callee: props.get(cs.KEY_RESOLUTION)
        for (source, callee), props in _edges(
            mock_ingestor, cs.RelationshipType.CALLS
        ).items()
        if source == caller
    }


# Each build declares T.M at the same line and column.
SAME_PLACE_FILES = {
    "p/i.go": "package p\n\ntype I interface {\n\tM()\n}\n\nvar _ I = T{}\n",
    "p/t.go": "package p\n\ntype T struct{}\n",
    "p/m_linux.go": "package p\n\nfunc (T) M() {}\n",
    "p/m_windows.go": "package p\n\nfunc (T) M() {}\n",
    "p/m_darwin.go": "package p\n\nfunc (T) M() {}\n",
}

# A header Go's own reader takes, nested past any depth this one reads.
DEEP_HEADER = "//go:build " + "(" * 300 + "linux" + ")" * 300 + "\n\n"

VARIANT_NEIGHBOURS = {
    "p/h_linux.go": "package p\n\nfunc Helper() {}\n",
    "p/h_windows.go": "package p\n\nfunc Helper() {}\n",
    "p/c.go": "package p\n\nfunc Run() { Helper() }\n",
    # Same name, same directory, never the same declaration.
    "p/helper.py": "def Helper():\n    return 1\n\n\ndef use():\n    return Helper()\n",
    "p/helper.js": "function Helper() {\n  return 1;\n}\n\nHelper();\n",
    "p/ext_test.go": "package p_test\n\nfunc Helper() {}\n\nfunc use() { Helper() }\n",
    "r/r.go": "package r\n\nfunc Helper() {}\n",
}

PROBE_FILES = {
    "p/p.go": "package p\n",
    "p/probe_linux_test.go": "package p\n\nfunc Probe() {}\n",
    "p/probe_windows_test.go": "package p\n\nfunc Probe() {}\n",
    "p/use_test.go": "package p\n\nfunc use() { Probe() }\n",
    # `p_test`: same directory, a `_test.go` file, the other build, another
    # package.
    "p/ext_windows_test.go": "package p_test\n\nfunc Probe() {}\n",
}


def test_caller_build_binding_same_place_decls_deep_header_and_licenses(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Calls through an embed bind the caller's builds, and renaming one
    # build's interface method renames every build's.
    cb_root = _variant_repo(temp_repo / "caller_build" / "proj", CALLER_BUILD_FILES)
    before = _go_sources(cb_root)
    cb_ingestor = MagicMock()
    cb_graph = _rename_index(cb_root, cb_ingestor)
    linux, windows = "proj.p.i_linux.I", "proj.p.i_windows.I"
    t_m, u_m, u_x = "proj.p.t_linux.T.M", "proj.p.u_windows.U.M", "proj.p.u_windows.U.X"
    windows_m = _calls_from(cb_ingestor, "proj.p.c_windows.CallM")
    assert windows_m[f"{windows}.M"] == cs.EdgeResolution.EXACT
    assert windows_m[u_m] == cs.EdgeResolution.HEURISTIC
    assert f"{linux}.M" not in windows_m
    assert t_m not in windows_m
    assert _calls_from(cb_ingestor, "proj.p.c_windows.CallX") == {
        f"{windows}.X": cs.EdgeResolution.EXACT,
        u_x: cs.EdgeResolution.HEURISTIC,
    }
    assert _calls_from(cb_ingestor, "proj.p.c.CallAny") == {
        f"{linux}.M": cs.EdgeResolution.HEURISTIC,
        f"{windows}.M": cs.EdgeResolution.HEURISTIC,
        t_m: cs.EdgeResolution.HEURISTIC,
        u_m: cs.EdgeResolution.HEURISTIC,
    }
    report = rename(
        cb_root,
        _query(cb_graph),
        cb_graph.project,
        "proj.p.i_linux.I.M",
        "Z",
        allow_heuristic=True,
    )
    assert report.applied, report.message
    assert "\tZ() string\n" in (cb_root / "p" / "i_windows.go").read_text(
        encoding="utf-8"
    )
    assert "j.Z()" in (cb_root / "p" / "c.go").read_text(encoding="utf-8")
    _go_checks_after(cb_root, before)

    # 2. Each build declaring T.M at the same line/column keeps every declaration.
    sp_root = _variant_repo(temp_repo / "same_place" / "proj", SAME_PLACE_FILES)
    sp_before = _go_sources(sp_root)
    sp_ingestor = MagicMock()
    sp_graph = _rename_index(sp_root, sp_ingestor)
    files = _method_files(sp_ingestor)
    declared = {
        files[qn] for qn in files if qn_markers.natural_qn(qn) == "proj.p.t.T.M"
    }
    assert declared == {"p/m_linux.go", "p/m_windows.go", "p/m_darwin.go"}
    overrides = _labels(sp_ingestor, cs.RelationshipType.OVERRIDES)
    assert {
        files[method] for method, base in overrides if base == "proj.p.i.I.M"
    } == declared
    sp_report = rename(
        sp_root,
        _query(sp_graph),
        sp_graph.project,
        "proj.p.i.I.M",
        "Z",
        allow_heuristic=True,
    )
    assert sp_report.applied, sp_report.message
    for rel in ("p/m_linux.go", "p/m_windows.go", "p/m_darwin.go"):
        assert "func (T) Z()" in (sp_root / rel).read_text(encoding="utf-8"), rel
    _go_checks_after(sp_root, sp_before, ("linux", "windows", "darwin"))

    # 3. Deeply nested //go:build header stops neither index nor reingest.
    for how in ("index", "reingest"):
        deep_files = {
            "p/i_a.go": DEEP_HEADER + VARIANT_I,
            "p/i_b.go": _NOT_LINUX + VARIANT_I,
            "p/j.go": LOCAL_EMBEDDER.replace("package p\n", "package p\n", 1),
        }
        deep_root = _variant_repo(temp_repo / f"deep_{how}" / "proj", deep_files)
        store = _StatefulIngestor()
        updater = _go_updater(store, deep_root)
        updater.run(force=True)
        if how == "reingest":
            path = deep_root / "p" / "i_a.go"
            path.write_text(path.read_text(encoding="utf-8") + "// edited\n")
            updater.reingest([path])
        assert not any(
            edge[1] == "IMPLEMENTS" and edge[2] == "proj.p.j.J"
            for edge in _interface_edges(store)
        )

    # 4. License comments before //go:build do not hide the build line.
    for license_style, head in sorted(_LICENSES.items()):
        lic_files = {
            "p/getter_a.go": f"{head}//go:build linux\n\npackage p\n\n"
            "type Getter interface {\n\tGet() int\n}\n",
            "p/getter_b.go": f"{head}//go:build !linux\n\npackage p\n\n"
            "type Getter interface {\n\tGet() string\n}\n",
            "p/j.go": "package p\n\ntype J interface {\n\tGetter\n\tN()\n}\n",
            "p/t.go": f"{head}//go:build linux\n\npackage p\n\ntype T struct{{}}\n\n"
            "func (T) Get() int { return 0 }\n\nfunc (T) N() {}\n\nvar _ J = T{}\n",
        }
        lic_root = _variant_repo(temp_repo / f"lic_{license_style}" / "proj", lic_files)
        _go_checks_on(lic_root)
        lic_ingestor = MagicMock()
        create_and_run_updater(lic_root, lic_ingestor, skip_if_missing="go")
        lic_implements = _labels(lic_ingestor, cs.RelationshipType.IMPLEMENTS)
        assert ("proj.p.t.T", "proj.p.getter_a.Getter") in lic_implements
        assert ("proj.p.t.T", "proj.p.j.J") in lic_implements
        assert ("proj.p.t.T", "proj.p.getter_b.Getter") not in lic_implements


def test_rename_build_variant_scope_boundaries(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Renaming a build variant reaches only the same package's other builds,
    # leaving .py, .js, p_test, and other packages untouched.
    for opt_in in (False, True):
        nb_root = _variant_repo(temp_repo / f"nb_{opt_in}" / "proj", VARIANT_NEIGHBOURS)
        nb_before = _go_sources(nb_root)
        nb_graph = _rename_index(nb_root, MagicMock())
        query, target = _query(nb_graph), "proj.p.h_linux.Helper"
        if opt_in:
            report = rename(
                nb_root, query, nb_graph.project, target, "Assist", allow_heuristic=True
            )
            assert report.applied, report.message
            for rel in ("p/h_linux.go", "p/h_windows.go"):
                assert "func Assist()" in (nb_root / rel).read_text(encoding="utf-8"), (
                    rel
                )
            assert "Assist()" in (nb_root / "p" / "c.go").read_text(encoding="utf-8")
        else:
            with pytest.raises(RenameRefused):
                rename(nb_root, query, nb_graph.project, target, "Assist")
        _go_checks_after(nb_root, nb_before)
        for rel in ("p/helper.py", "p/helper.js", "p/ext_test.go", "r/r.go"):
            assert (nb_root / rel).read_text(encoding="utf-8") == VARIANT_NEIGHBOURS[
                rel
            ], rel

    # 2. Overlapping declarations compiled in one build are not rename variants.
    ov_files = {
        "s/a.go": "package s\n\nfunc Helper() {}\n",
        "s/b_linux.go": "package s\n\nfunc Helper() {}\n",
    }
    ov_root = _variant_repo(temp_repo / "overlap_rename" / "proj", ov_files)
    ov_graph = _rename_index(ov_root, MagicMock())
    ov_report = rename(
        ov_root,
        _query(ov_graph),
        ov_graph.project,
        "proj.s.a.Helper",
        "Assist",
        allow_heuristic=True,
    )
    assert ov_report.applied, ov_report.message
    assert (ov_root / "s" / "b_linux.go").read_text(encoding="utf-8") == ov_files[
        "s/b_linux.go"
    ]

    # 3. An in-package test's build variant is renamed; external p_test's is not.
    pr_root = _variant_repo(temp_repo / "probe" / "proj", PROBE_FILES)
    pr_before = _go_sources(pr_root)
    pr_graph = _rename_index(pr_root, MagicMock())
    pr_report = rename(
        pr_root,
        _query(pr_graph),
        pr_graph.project,
        "proj.p.probe_linux_test.Probe",
        "Assist",
        allow_heuristic=True,
    )
    assert pr_report.applied, pr_report.message
    for rel in ("p/probe_linux_test.go", "p/probe_windows_test.go", "p/use_test.go"):
        assert "Assist()" in (pr_root / rel).read_text(encoding="utf-8"), rel
    assert (pr_root / "p" / "ext_windows_test.go").read_text(
        encoding="utf-8"
    ) == PROBE_FILES["p/ext_windows_test.go"]
    _go_checks_after(pr_root, pr_before)


# --- a diamond of embeds is walked once per interface (Greptile, PR #3360) ---


def _diamond(levels: int) -> dict[str, str]:
    # A0 and B0, then per level A<k> and B<k>, each embedding both of the
    # level below; T implements every one, and Call calls through the top.
    body = ["package p\n", "type A0 interface{ M0() }\n", "type B0 interface{ N0() }\n"]
    for k in range(1, levels):
        for name, method in (("A", "M"), ("B", "N")):
            body.append(
                f"type {name}{k} interface {{\n\tA{k - 1}\n\tB{k - 1}\n"
                f"\t{method}{k}()\n}}\n"
            )
    top = levels - 1
    methods = "".join(
        f"func (T) {method}{k}() {{}}\n" for k in range(levels) for method in "MN"
    )
    return {
        "p/d.go": "\n".join(body),
        "p/t.go": f"package p\n\ntype T struct{{}}\n\n{methods}",
        "p/call.go": f"package p\n\nfunc Call(a A{top}) {{\n\ta.M{top}()\n}}\n",
    }


def _chain(links: int, order: str) -> dict[str, str]:
    # `forward`: I0 embeds I1, declared after it, ... and the last asks for
    # M(); `backward`: each embeds the one declared before it.
    decls = []
    for k in range(links):
        below = k + 1 if order == "forward" else k - 1
        body = "\tM()\n" if below in (-1, links) else f"\tI{below}\n"
        decls.append(f"type I{k} interface {{\n{body}}}\n")
    top = "I0" if order == "forward" else f"I{links - 1}"
    return {
        "p/chain.go": "package p\n\n" + "\n".join(decls),
        "p/t.go": f"package p\n\ntype T struct{{}}\n\nfunc (T) M() {{}}\n\nvar _ {top} = T{{}}\n",
        "p/call.go": f"package p\n\nfunc Call(i {top}) {{\n\ti.M()\n}}\n",
        "other/other.go": "package other\n\nfunc Other() {}\n",
    }


def _cascade_files(count: int) -> dict[str, str]:
    # Greptile's fixture (PR #3360): each `A<i>` declares M; `C0` embeds A0,
    # and each `C<i>` embeds `C<i-1>` and `A<i>`, so `C<i>` holds i + 1
    # declarations of M, and F converts A0 to the last C.
    decls = ["type A0 interface {\n\tM()\n}\n", "type C0 interface {\n\tA0\n}\n"]
    for index in range(1, count):
        decls.append(f"type A{index} interface {{\n\tM()\n}}\n")
        decls.append(f"type C{index} interface {{\n\tC{index - 1}\n\tA{index}\n}}\n")
    return {
        "p/cascade.go": "package p\n\n" + "\n".join(decls),
        "p/use.go": f"package p\n\nfunc F(a A0) C{count - 1} {{\n\treturn a\n}}\n",
        "other/other.go": "package other\n\nfunc Other() {}\n",
    }


def _cascade_work(
    root: Path, files: dict[str, str], sync: str, decided: list[int]
) -> tuple[int, int, float]:
    # The decisions the interface passes made and the links between
    # interface methods the index wrote, fresh or in a sync after a
    # comment-only edit, and how long that run took.
    store = _StatefulIngestor()
    decided.clear()
    started = time.monotonic()
    _go_updater(store, root).run(force=True)
    if sync == "incremental":
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        path = root / "other" / "other.go"
        path.write_text(files["other/other.go"] + "// synced\n", encoding="utf-8")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        decided.clear()
        started = time.monotonic()
        _go_updater(store, root).run(force=False)
    elapsed = time.monotonic() - started
    joins = {
        (source, target)
        for source, kind, target, _ in _interface_edges(store)
        if kind == cs.RelationshipType.OVERRIDES.value
        and source.startswith("proj.p.cascade.A")
        and target.startswith("proj.p.cascade.A")
    }
    return len(decided), len(joins), elapsed


def test_diamond_chain_and_cascade_embeds_scale_linearly(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag import cypher_queries as cq
    from codebase_rag.editing.sites import hierarchy
    from codebase_rag.parsers.class_ingest import method_override
    from codebase_rag.tests.time_bounds import cpu_ceiling

    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    # 1. Diamond of embeds is walked once per interface (16 and 40 levels).
    combined: list[int] = []
    combine = go_ifaces._combined

    def counted_combine(
        sets: list[go_ifaces.GoBuildSet], options: list[go_ifaces.GoBuildSet]
    ) -> list[go_ifaces.GoBuildSet]:
        combined.append(1)
        return combine(sets, options)

    walked: list[str] = []
    linearized = method_override._linearized_ancestors

    def counted_linearize(
        class_qn: str, inheritance: dict[str, list[str]]
    ) -> list[str]:
        walked.append(class_qn)
        return linearized(class_qn, inheritance)

    monkeypatch.setattr(go_ifaces, "_combined", counted_combine)
    monkeypatch.setattr(method_override, "_linearized_ancestors", counted_linearize)

    for levels in (16, 40):
        combined.clear()
        root = _variant_repo(temp_repo / f"diamond_{levels}" / "proj", _diamond(levels))
        ingestor = MagicMock()
        create_and_run_updater(root, ingestor, skip_if_missing="go")
        assert len(combined) <= 4 * levels
        top = levels - 1
        implements = _labels(ingestor, cs.RelationshipType.IMPLEMENTS)
        assert ("proj.p.t.T", f"proj.p.d.A{top}") in implements
        assert ("proj.p.t.T", "proj.p.d.B0") in implements
        assert f"proj.p.t.T.M{top}" in _calls_from(ingestor, "proj.p.call.Call")

    # 2. Long chains (forward & backward, fresh & incremental) index iteratively.
    for order in ("forward", "backward"):
        for sync in ("fresh", "incremental"):
            links = 1000 if (order, sync) == ("forward", "fresh") else 600
            combined.clear()
            walked.clear()
            files = _chain(links, order)
            root = _variant_repo(temp_repo / f"chain_{order}_{sync}" / "proj", files)
            store = _StatefulIngestor()
            updater = _go_updater(store, root)
            started = time.monotonic()
            updater.run(force=True)
            if sync == "incremental":
                cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
                path = root / "other" / "other.go"
                path.write_text(
                    files["other/other.go"] + "// synced\n", encoding="utf-8"
                )
                os.utime(path, (cache_mtime + 1, cache_mtime + 1))
                combined.clear()
                started = time.monotonic()
                _go_updater(store, root).run(force=False)
            elapsed = time.monotonic() - started
            assert len(combined) <= links
            assert [qn for qn in walked if qn.startswith("proj.p.chain.")] == []
            assert elapsed < 60, elapsed
            top = "I0" if order == "forward" else f"I{links - 1}"
            edges = _interface_edges(store)
            assert (
                "proj.p.t.T",
                "IMPLEMENTS",
                f"proj.p.chain.{top}",
                "heuristic",
            ) in edges
            assert ("proj.p.call.Call", "CALLS", "proj.p.t.T.M", "heuristic") in edges

    # 3. 600-link chain feeding a 12-level diamond.
    cd_files = _chain(600, "forward")
    diamond = _diamond(12)
    cd_files["p/d.go"] = diamond["p/d.go"].replace(
        "type A0 interface{ M0() }", "type A0 interface {\n\tI0\n\tM0()\n}"
    )
    cd_files["p/t.go"] = diamond["p/t.go"] + "\nfunc (T) M() {}\n\nvar _ A11 = T{}\n"
    cd_files["p/call.go"] = "package p\n\nfunc Call(a A11) {\n\ta.M()\n}\n"
    cd_root = _variant_repo(temp_repo / "chain_diamond" / "proj", cd_files)
    cd_ingestor = MagicMock()
    create_and_run_updater(cd_root, cd_ingestor, skip_if_missing="go")
    cd_implements = _labels(cd_ingestor, cs.RelationshipType.IMPLEMENTS)
    assert ("proj.p.t.T", "proj.p.d.A11") in cd_implements
    assert ("proj.p.t.T", "proj.p.chain.I599") in cd_implements
    assert "proj.p.t.T.M" in _calls_from(cd_ingestor, "proj.p.call.Call")

    # 4. Cascade of gathered declarations indexes in linear work (fresh & incremental).
    decide = go_ifaces.decide
    decided: list[int] = []

    def counted_decide(exprs: Iterable[Expr]) -> bool | None:
        decided.append(1)
        return decide(exprs)

    monkeypatch.setattr(go_ifaces, "decide", counted_decide)
    for sync in ("fresh", "incremental"):
        work = {}
        for count in (150, 300, 2000) if sync == "fresh" else (150, 300):
            files = _cascade_files(count)
            root = _variant_repo(temp_repo / f"casc_{sync}_{count}" / "proj", files)
            work[count] = _cascade_work(root, files, sync, decided)
            assert work[count][1] == count - 1, (count, work[count])
        assert work[300][0] <= 3 * max(work[150][0], 1), work
        if sync == "fresh":
            assert work[2000][2] < 60, work

    # 5. Rename hierarchy of 50,000 members is collected linearly.
    members = 50_000

    def fetch_all(query: str, params: dict | None) -> list[dict]:
        if query != cq.CYPHER_GRAPH_OVERRIDES:
            return []
        k = int(str((params or {})[cs.KEY_QN]).rpartition("m")[2])
        return [
            {cs.KEY_QUALIFIED_NAME: f"proj.p.m{other}", cs.KEY_RESOLUTION: None}
            for other in (k - 1, k + 1)
            if 0 <= other < members
        ]

    started = time.thread_time()
    found = hierarchy(fetch_all, "proj", "proj.p.m0")
    assert time.thread_time() - started < cpu_ceiling(10)
    assert len(found.members) == members
    assert found.guessed == frozenset()


# Interfaces alone, no type implementing any: each conversion compiles only
# while every declaration of `M` keeps one name (Greptile, PR #3360).
_INTERFACE_ONLY: dict[str, dict[str, str]] = {
    "redeclare": {
        "p/i.go": (
            "package p\n\ntype A interface {\n\tM()\n}\n\n"
            "type B interface {\n\tA\n\tM()\n}\n\n"
            "func F(a A) B {\n\treturn a\n}\n\n"
            "func Use(b B) {\n\tb.M()\n}\n"
        ),
    },
    "chain": {
        "p/i.go": (
            "package p\n\ntype A interface {\n\tM()\n}\n\n"
            "type B interface {\n\tA\n\tM()\n}\n\n"
            "type C interface {\n\tB\n\tM()\n}\n\n"
            "func F(a A) C {\n\treturn a\n}\n"
        ),
    },
    "chain-gap": {
        "p/i.go": (
            "package p\n\ntype A interface {\n\tM()\n}\n\n"
            "type B interface {\n\tA\n}\n\n"
            "type C interface {\n\tB\n\tM()\n}\n\n"
            "func F(a A) C {\n\treturn a\n}\n"
        ),
    },
    "siblings": {
        "p/i.go": (
            "package p\n\ntype B interface {\n\tM()\n}\n\n"
            "type C interface {\n\tM()\n}\n\n"
            "type D interface {\n\tB\n\tC\n}\n\n"
            "func F(b B) D {\n\treturn b\n}\n\n"
            "func G(c C) D {\n\treturn c\n}\n"
        ),
    },
    "diamond-redeclare": {
        "p/i.go": (
            "package p\n\ntype B interface {\n\tM()\n}\n\n"
            "type C interface {\n\tM()\n}\n\n"
            "type D interface {\n\tB\n\tC\n\tM()\n}\n\n"
            "func F(c C) D {\n\treturn c\n}\n"
        ),
    },
    "diamond": {
        "p/i.go": (
            "package p\n\ntype A interface {\n\tM()\n}\n\n"
            "type B interface {\n\tA\n\tM()\n}\n\n"
            "type C interface {\n\tA\n\tM()\n}\n\n"
            "type D interface {\n\tB\n\tC\n\tM()\n}\n\n"
            "func F(a A) D {\n\treturn a\n}\n"
        ),
    },
    # Greptile's cascade, small: renaming one A renames every A.
    "cascade": {
        "p/i.go": _cascade_files(5)["p/cascade.go"]
        + "\nfunc F(a A0) C4 {\n\treturn a\n}\n",
    },
    "per-build": {
        "p/a_linux.go": "package p\n\ntype A interface {\n\tM()\n}\n",
        "p/a_other.go": (
            "//go:build !linux\n\npackage p\n\ntype A interface {\n\tM()\n}\n"
        ),
        "p/b.go": (
            "package p\n\ntype B interface {\n\tA\n\tM()\n}\n\n"
            "func F(a A) B {\n\treturn a\n}\n"
        ),
    },
}


# Per frontend, each rename: the shape, in a package of its own, and the
# declaration renamed.
_INTERFACE_ONLY_RENAMES = {
    "treesitter": (
        ("redeclare", "i.A.M"),
        ("redeclare", "i.B.M"),
        ("chain", "i.C.M"),
        ("chain-gap", "i.A.M"),
        ("siblings", "i.B.M"),
        ("diamond-redeclare", "i.C.M"),
        ("diamond", "i.A.M"),
        ("cascade", "i.A2.M"),
        ("per-build", "a_other.A.M"),
    ),
    "gotypes": (("redeclare", "i.A.M"), ("per-build", "a_other.A.M")),
}


@pytest.mark.parametrize("frontend", ["treesitter", "gotypes"])
def test_an_interface_only_hierarchy_renames_every_declaration(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    frontend: str,
) -> None:
    # The generic override walk linked `B.M` to `A.M` where B embeds A and
    # declares M again; leaving Go's interfaces out of it (for the chain's
    # sake) left B.M behind a rename of A.M with no type to tie them, and F
    # stopped compiling. Siblings two embeds bring together, and every
    # build's declaration of an embed, were never all linked. Each rename
    # is in a package of its own, so one index serves them all and one
    # `go vet` per GOOS checks them all.
    monkeypatch.setattr(
        gu.settings,
        "GO_FRONTEND",
        cs.GoFrontend.GOTYPES if frontend == "gotypes" else cs.GoFrontend.TREESITTER,
    )
    renames = _INTERFACE_ONLY_RENAMES[frontend]
    files = {
        f"r{index}/{rel.removeprefix('p/')}": text.replace(
            "package p\n", f"package r{index}\n", 1
        )
        for index, (shape, _) in enumerate(renames)
        for rel, text in _INTERFACE_ONLY[shape].items()
    }
    root = _variant_repo(temp_repo / "proj", files)
    before = _go_sources(root)
    graph = _rename_index(root, mock_ingestor)

    for index, (shape, target) in enumerate(renames):
        report = rename(
            root, _query(graph), graph.project, f"proj.r{index}.{target}", "N"
        )
        assert report.applied, (shape, target, report.message)
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8")
        assert "M()" not in text, (rel, text)
    _go_checks_after(root, before)


# --- a license comment before the build line (Greptile, PR #3360) ------------

_LICENSES = {
    "block": "/* Copyright 2026 The Authors. */\n\n",
    "multi-line-block": "/*\n * Copyright 2026 The Authors.\n * SPDX-License-Identifier: MIT\n */\n\n",
    "line-then-block": "// Code by the Authors.\n/* Copyright 2026 */\n\n",
}


# --- past the alternatives cap the method set is unknown (Greptile, PR #3360) -


def _tagged_embeds(count: int) -> dict[str, str]:
    # E1..En each ask for A<k>() under tag t<k> and B<k>() without it: J has
    # 2**n method sets, and the build without tags asks for every B<k>.
    files: dict[str, str] = {}
    for index in range(1, count + 1):
        for header, method in ((f"t{index}", "A"), (f"!t{index}", "B")):
            name = "a" if method == "A" else "b"
            files[f"p/e{index}{name}.go"] = (
                f"//go:build {header}\n\npackage p\n\n"
                f"type E{index} interface {{\n\t{method}{index}()\n}}\n"
            )
    embeds = "".join(f"\tE{index}\n" for index in range(1, count + 1))
    files["p/j.go"] = f"package p\n\ntype J interface {{\n{embeds}\tN()\n}}\n"
    methods = "".join(f"func (T) B{index}() {{}}\n" for index in range(1, count + 1))
    files["p/t.go"] = f"package p\n\ntype T struct{{}}\n\n{methods}func (T) N() {{}}\n"
    files["p/u.go"] = "package p\n\ntype U struct{}\n\nfunc (U) N() {}\n"
    files["p/run.go"] = "package p\n\nfunc Run(j J) { j.N() }\n"
    return files


def _changed(root: Path, files: dict[str, str]) -> list[str]:
    return [
        rel
        for rel, text in files.items()
        if (root / rel).read_text(encoding="utf-8") != text
    ]


def _unknown_marks(store: _StatefulIngestor) -> dict[str, object]:
    return {
        str(uid): props.get(cs.KEY_IMPLEMENTERS_UNKNOWN)
        for (label, uid), props in store.nodes.items()
        if label == cs.NodeLabel.INTERFACE
    }


UNRESOLVED_EMBED_FILES = {
    # K embeds io.Closer, which cgr does not read: K's method set is unknown.
    "q/k.go": 'package q\n\nimport "io"\n\ntype K interface {\n\tio.Closer\n\tn()\n}\n',
    "q/v.go": (
        "package q\n\ntype V struct{}\n\nfunc (V) n() {}\n\n"
        "func (V) Close() error { return nil }\n\nvar _ K = V{}\n"
    ),
    # Another package's `n` is another name: no K is satisfied through it.
    "r/w.go": "package r\n\ntype W struct{}\n\nfunc (W) n() {}\n\nfunc use() { W{}.n() }\n",
}

# Thirteen clauses, each tag but the ends both asked for and ruled out: no
# tags satisfy it, and twelve tags are more than cgr enumerates.
UNDECIDED_HEADER = "//go:build " + " && ".join(
    f"(t{k} || !t{k + 1})" for k in range(13)
)
UNDECIDED_FILES = {
    "p/i.go": "package p\n\ntype I interface{ M() }\n",
    "p/t.go": "package p\n\ntype T struct{}\n\nfunc (T) M() {}\n\nfunc (T) Other() {}\n",
    "p/v.go": f"{UNDECIDED_HEADER}\n\npackage p\n\ntype V struct{{}}\n\nfunc (V) M() {{}}\n",
    "p/use.go": "package p\n\nvar _ I = T{}\n\nvar _ I = V{}\n",
}


def test_unknown_implementers_cap_embeds_and_undecided_constraints(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Past 64 method sets (7 embeds), unresolved stdlib embeds (io.Closer), or
    # undecided build constraints, the interface marks implementers_unknown and
    # refuses renaming any method of that name (in its package if unexported),
    # while known interfaces (6 embeds) and unrelated method names still rename.
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)

    for count in (6, 7):
        files = _tagged_embeds(count)
        root = _variant_repo(temp_repo / f"cap_{count}" / "proj", files)
        before = _go_sources(root)
        ingestor = MagicMock()
        graph = _rename_index(root, ingestor)
        implements = _labels(ingestor, cs.RelationshipType.IMPLEMENTS)
        overrides = _labels(ingestor, cs.RelationshipType.OVERRIDES)
        calls = _calls_from(ingestor, "proj.p.run.Run")
        assert ("proj.p.u.U", "proj.p.j.J") not in implements
        assert ("proj.p.u.U.N", "proj.p.j.J.N") not in overrides
        assert "proj.p.u.U.N" not in calls
        linked = count == 6
        assert (("proj.p.t.T", "proj.p.j.J") in implements) is linked
        assert ("proj.p.t.T.N" in calls) is linked
        query = _query(graph)
        if linked:
            report = rename(
                root, query, graph.project, "proj.p.u.U.N", "M", allow_heuristic=True
            )
            assert report.applied, report.message
        else:
            with pytest.raises(RenameRefused, match=r"proj\.p\.j\.J"):
                rename(
                    root,
                    query,
                    graph.project,
                    "proj.p.u.U.N",
                    "M",
                    allow_heuristic=True,
                )
        assert (root / "p" / "j.go").read_text(encoding="utf-8") == files["p/j.go"]
        _go_checks_after(root, before)

    # Past the cap, every declaration of N refuses regardless of opt-in.
    refuse_files = {**_tagged_embeds(7), "p/use.go": "package p\n\nvar _ J = T{}\n"}
    refuse_root = _variant_repo(temp_repo / "refuse_7" / "proj", refuse_files)
    _go_checks_on(refuse_root)
    refuse_graph = _rename_index(refuse_root, MagicMock())
    assert refuse_graph.nodes["proj.p.j.J"][cs.KEY_IMPLEMENTERS_UNKNOWN] == "builds"
    refuse_query = _query(refuse_graph)
    for target in ("proj.p.j.J.N", "proj.p.t.T.N", "proj.p.u.U.N"):
        for opt_in in (False, True):
            with pytest.raises(RenameRefused) as refused:
                rename(
                    refuse_root,
                    refuse_query,
                    refuse_graph.project,
                    target,
                    "M",
                    allow_heuristic=opt_in,
                )
            assert "proj.p.j.J" in str(refused.value)
            assert "differs between builds" in str(refused.value)
            assert _changed(refuse_root, refuse_files) == []

    # Negatives: at 64 sets T.N renames with J.N; past them T.B1 still renames.
    for count, target in ((6, "proj.p.t.T.N"), (7, "proj.p.t.T.B1")):
        ok_files = {**_tagged_embeds(count), "p/use.go": "package p\n\nvar _ J = T{}\n"}
        ok_root = _variant_repo(temp_repo / f"ok_{count}" / "proj", ok_files)
        ok_graph = _rename_index(ok_root, MagicMock())
        report = rename(
            ok_root,
            _query(ok_graph),
            ok_graph.project,
            target,
            "Renamed",
            allow_heuristic=True,
        )
        assert report.applied, report.message
        assert "Renamed()" in (ok_root / "p" / "t.go").read_text(encoding="utf-8")
        _go_checks_on(ok_root)

    # Unresolved embed: unexported `n` refuses in K's package only; `r.W.n` renames.
    for opt_in in (False, True):
        emb_root = _variant_repo(
            temp_repo / f"unres_{opt_in}" / "proj", UNRESOLVED_EMBED_FILES
        )
        before = _go_sources(emb_root)
        emb_graph = _rename_index(emb_root, MagicMock())
        assert emb_graph.nodes["proj.q.k.K"][cs.KEY_IMPLEMENTERS_UNKNOWN] == "embeds"
        emb_query = _query(emb_graph)
        with pytest.raises(
            RenameRefused, match="embeds an interface cgr cannot resolve"
        ):
            rename(
                emb_root,
                emb_query,
                emb_graph.project,
                "proj.q.v.V.n",
                "m",
                allow_heuristic=opt_in,
            )
        assert _changed(emb_root, UNRESOLVED_EMBED_FILES) == []
        report = rename(
            emb_root,
            emb_query,
            emb_graph.project,
            "proj.r.w.W.n",
            "m",
            allow_heuristic=opt_in,
        )
        assert report.applied, report.message
        assert "func (W) m()" in (emb_root / "r" / "w.go").read_text(encoding="utf-8")
        _go_checks_after(emb_root, before)

    # Undecided build constraint: every M target refuses, unrelated T.Other renames.
    und_root = _variant_repo(temp_repo / "undecided" / "proj", UNDECIDED_FILES)
    _go_checks_on(und_root)
    und_graph = _rename_index(und_root, MagicMock())
    assert und_graph.nodes["proj.p.i.I"][cs.KEY_IMPLEMENTERS_UNKNOWN] == "constraint"
    und_query = _query(und_graph)
    for target in ("proj.p.i.I.M", "proj.p.t.T.M", "proj.p.v.V.M"):
        with pytest.raises(RenameRefused, match="build constraint cgr cannot read"):
            rename(
                und_root,
                und_query,
                und_graph.project,
                target,
                "N",
                allow_heuristic=True,
            )
        assert _changed(und_root, UNDECIDED_FILES) == []
    report = rename(und_root, und_query, und_graph.project, "proj.p.t.T.Other", "Else")
    assert report.applied, report.message
    _go_checks_on(und_root)


def test_unknown_implementers_sync_protobuf_and_many_tags(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.services.protobuf_service import ProtobufFileIngestor
    from codec import schema_pb2 as pb

    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    files = {
        **_tagged_embeds(7),
        "other/other.go": "package other\n\nfunc Other() {}\n",
    }
    for edit in ("other", "interface"):
        for sync in ("fresh", "reused"):
            base = temp_repo / f"sync_{edit}_{sync}"
            root = _variant_repo(base / "synced", files)
            store = _StatefulIngestor()
            first = _go_updater(store, root)
            first.run(force=True)
            assert _unknown_marks(store)["proj.p.j.J"] == "builds"
            assert _unknown_marks(store)["proj.p.e1b.E1"] == ""
            edited = dict(files)
            if edit == "other":
                edited["other/other.go"] = files["other/other.go"] + "// synced\n"
            else:
                edited["p/j.go"] = files["p/j.go"].replace("\tE7\n", "")
            cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
            for rel, text in edited.items():
                if text != files[rel]:
                    (root / rel).write_text(text, encoding="utf-8")
                    os.utime(root / rel, (cache_mtime + 1, cache_mtime + 1))
            (first if sync == "reused" else _go_updater(store, root)).run(force=False)
            clean = _StatefulIngestor()
            _go_updater(clean, _variant_repo(base / "clean", edited)).run(force=True)
            assert _unknown_marks(store) == _unknown_marks(clean)
            assert _unknown_marks(store)["proj.p.j.J"] == (
                "builds" if edit == "other" else ""
            )

    # Protobuf export carries implementers_unknown so imported graphs refuse the same renames.
    pb_root = _variant_repo(temp_repo / "pb" / "proj", _tagged_embeds(7))
    out = temp_repo / "export"
    out.mkdir()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=ProtobufFileIngestor(str(out), split_index=False),
        repo_path=pb_root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
        skip_embeddings=True,
    ).run(force=True)
    index = pb.GraphCodeIndex()
    index.ParseFromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    marks = {
        node.interface_node.qualified_name: node.interface_node.implementers_unknown
        for node in index.nodes
        if node.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF) == "interface_node"
    }
    assert marks["proj.p.j.J"] == "builds"
    assert marks["proj.p.e1b.E1"] == ""

    # A pair resting on the build go/types read survives 12 ruled-out `!t<k>` tags.
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
    many_files = {
        "p/i.go": "//go:build !windows\n\npackage p\n\ntype I interface{ M() int }\n",
        "p/i_windows.go": "package p\n\ntype I interface{ M() string }\n",
        "p/t.go": (
            "package p\n\ntype T struct{}\n\nfunc (T) M() int { return 0 }\n\n"
            "func (T) N() {}\n"
        ),
        "p/j.go": "package p\n\ntype J interface {\n\tI\n\tN()\n}\n",
        "p/run.go": "package p\n\nfunc Run(j J) { j.N() }\n",
        **{f"p/y{k}.go": f"//go:build !t{k}\n\npackage p\n" for k in range(12)},
    }
    many_root = _variant_repo(temp_repo / "many_tags" / "proj", many_files)
    many_ingestor = MagicMock()
    create_and_run_updater(many_root, many_ingestor, skip_if_missing="go")
    assert ("proj.p.t.T", "proj.p.j.J") in _labels(
        many_ingestor, cs.RelationshipType.IMPLEMENTS
    )
    assert "proj.p.t.T.N" in _calls_from(many_ingestor, "proj.p.run.Run")


def test_a_pair_go_types_proves_on_an_interface_of_many_method_sets_is_a_guess(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # go/types proves T a J in the tagless build while J asks for other methods
    # in every other build; at 6 embeds and past the cap (7), the proven pair
    # stays heuristic on every GOOS.
    heuristic = cs.EdgeResolution.HEURISTIC
    for count, goos in ((6, "host"), (7, "host"), (7, "darwin"), (7, "windows")):
        with monkeypatch.context() as patch:
            if goos != "host":
                patch.setenv("GOOS", goos)
            files = _tagged_embeds(count)
            root = _variant_repo(temp_repo / f"cap_{count}_{goos}" / "proj", files)
            _real_gotypes_files_or_skip(
                root,
                {rel for rel, text in files.items() if "//go:build t" not in text},
            )
            patch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
            ingestor = MagicMock()
            create_and_run_updater(root, ingestor, skip_if_missing="go")
            implements = _labels(ingestor, cs.RelationshipType.IMPLEMENTS)
            overrides = _labels(ingestor, cs.RelationshipType.OVERRIDES)
            calls = _calls_from(ingestor, "proj.p.run.Run")
            assert implements[("proj.p.t.T", "proj.p.j.J")] == heuristic
            assert overrides[("proj.p.t.T.N", "proj.p.j.J.N")] == heuristic
            assert calls["proj.p.t.T.N"] == heuristic
            assert ("proj.p.u.U", "proj.p.j.J") not in implements
            assert "proj.p.u.U.N" not in calls
