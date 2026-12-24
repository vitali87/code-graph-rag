"""Struct selectors follow Go's shallowest unique embedding path (#3063)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker
from codebase_rag.tests.test_rename_op import _write

FILES = {
    "go.mod": """module example.com/demo

go 1.22
""",
    "main.go": """package main

import "example.com/demo/web"

func viaClosure() func(*web.Engine) string {
	return func(e *web.Engine) string { return e.GET("/c") }
}

func viaNew() string {
	router := web.New()
	return router.GET("/a")
}

func viaGroup() string {
	router := web.New()
	group := router.Group()
	return group.GET("/g")
}

func viaField(e *web.Engine) string {
	return e.RouterGroup.GET("/c")
}

func main() { _ = viaNew() + viaField(web.New()) }
""",
    "main_test.go": """package main

import (
	"testing"

	"example.com/demo/web"
)

func TestGet(t *testing.T) {
	router := web.New()
	if router.GET("/t") != "/t" {
		t.Fatal("bad")
	}
}
""",
    "web/group.go": """package web

type RouterGroup struct{ prefix string }

func (g *RouterGroup) GET(path string) string { return g.prefix + path }

func (g *RouterGroup) Group() *RouterGroup { return g }

type Engine struct {
	RouterGroup
	name string
}

func New() *Engine { return &Engine{name: "e"} }
""",
    "websugar/sugar.go": """package websugar

import "example.com/demo/web"

var engine = web.New()

func GET(path string) string {
	return engine.GET(path)
}

type Local struct{}
func (Local) GET(path string) string { return path }
func shadow(engine Local) string { return engine.GET("/local") }
""",
}


@pytest.mark.parametrize("frontend", [cs.GoFrontend.TREESITTER, cs.GoFrontend.GOTYPES])
def test_promoted_method_beats_an_unimported_free_function(
    tmp_path: Path,
    mock_ingestor: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    frontend: cs.GoFrontend,
) -> None:
    if frontend == cs.GoFrontend.GOTYPES:
        needs_go_type_checker()
    monkeypatch.setattr(settings, "GO_FRONTEND", frontend)
    root = tmp_path / "demo"
    for name, contents in FILES.items():
        _write(root, name, contents)
    updater = create_and_run_updater(root, mock_ingestor)
    if (
        frontend == cs.GoFrontend.GOTYPES
        and not updater.factory.definition_processor.go_call_sites
    ):
        pytest.skip("go/types helper is unavailable")
    sites = sorted(
        (edge.args[0][2], edge.args[2][2], edge.kwargs["properties"][cs.KEY_RESOLUTION])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if edge.args[2][2].endswith(".GET")
    )
    assert sites == [
        *(
            (caller, "demo.web.group.RouterGroup.GET", "exact")
            for caller in (
                "demo.main.viaClosure",
                "demo.main.viaField",
                "demo.main.viaGroup",
                "demo.main.viaNew",
                "demo.main_test.TestGet",
                "demo.websugar.sugar.GET",
            )
        ),
        ("demo.websugar.sugar.shadow", "demo.websugar.sugar.Local.GET", "exact"),
    ]


def test_embedded_pointer_depth_ambiguity_and_field_shadowing(
    tmp_path: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    root = tmp_path / "promote"
    _write(root, "go.mod", FILES["go.mod"])
    _write(
        root,
        "lib/log.go",
        """package lib
type Logger struct{}
func (*Logger) Log() {}
func (*Logger) Elsewhere() {}
""",
    )
    _write(
        root,
        "app/types.go",
        """package app
import l "example.com/demo/lib"
type Logger struct{}
func (Logger) Log() {}
type Deep struct{ *l.Logger }
type Layer struct{ Deep }
type Nearest struct{ Layer; Logger }
type Own struct{ Deep }
func (Own) Log() {}
type Duplicate struct{ *Logger }
type Ambiguous struct{ Deep; Duplicate }
type Diamond struct{ Left; Right }
type Left struct{ Logger }
type Right struct{ Logger }
type Masks struct { Deep; Log func() }
type Named struct { Logger Logger }
type Loop struct { *Loop }
func Log() {}
func Missing() {}
""",
    )
    _write(
        root,
        "app/use.go",
        """package app
func use(n Nearest, l Layer, o Own) {
    n.Log()
    l.Log()
    l.Deep.Logger.Log()
    o.Log()
    (&Layer{}).Log()
}
func unresolved(a Ambiguous, d Diamond, m Masks, n Named, r Loop, x any) {
    a.Log()
    d.Log()
    m.Log()
    n.Log()
    r.Log()
    x.Missing()
    x.Elsewhere()
}
""",
    )
    create_and_run_updater(root, mock_ingestor)
    seen = {
        edge.kwargs["properties"][cs.KEY_LINE]: (
            edge.args[2][2],
            edge.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if edge.args[0][2].startswith("promote.app.use.")
    }
    assert seen == {
        3: ("promote.app.types.Logger.Log", "exact"),
        4: ("promote.lib.log.Logger.Log", "exact"),
        5: ("promote.lib.log.Logger.Log", "exact"),
        6: ("promote.app.types.Own.Log", "exact"),
        7: ("promote.lib.log.Logger.Log", "exact"),
    }
