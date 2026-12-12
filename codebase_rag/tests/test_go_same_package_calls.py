"""Issue #2571: Go same-package resolution on the tree-sitter path.

Every file in a directory that shares one `package` clause shares one
namespace, so an unqualified `NewRouter()` in `app.go` naming `func
NewRouter()` in `router.go` is as certain as a same-file call. cgr keys each
file as its own module (`pkg.file.Name`), so the call fell to the bare-name
trie and was labelled `heuristic`; and a bare type name (`var m Mux`) could
bind a same-named type of ANOTHER package, labelled `exact`.

The go/types frontend is pinned off: these are the tree-sitter answers.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater

GO_MOD = "module example.com/proj\n\ngo 1.24\n"

ROUTER = (
    "package gotest\n"
    "\n"
    "type Mux struct{ routes []string }\n"
    "\n"
    "func NewRouter() *Mux { return &Mux{} }\n"
    "\n"
    "func (m *Mux) Get(p string) { m.routes = append(m.routes, p) }\n"
    "\n"
    "func (m *Mux) Reset() { m.routes = nil }\n"
)
APP = (
    "package gotest\n"
    "\n"
    "func Build() *Mux {\n"
    "\tr := NewRouter()\n"
    '\tr.Get("/a")\n'
    "\treturn r\n"
    "}\n"
)
ROUTER_TEST = (
    "package gotest\n"
    "\n"
    'import "testing"\n'
    "\n"
    "func TestRouter(t *testing.T) {\n"
    "\tr := NewRouter()\n"
    '\tr.Get("/b")\n'
    "\t_ = t\n"
    "}\n"
)
EXTERNAL_TEST = (
    "package gotest_test\n"
    "\n"
    "import (\n"
    '\t"testing"\n'
    "\n"
    '\t"example.com/proj/gotest"\n'
    ")\n"
    "\n"
    "func TestExternal(t *testing.T) {\n"
    "\tr := gotest.NewRouter()\n"
    '\tr.Get("/c")\n'
    "\t_ = t\n"
    "}\n"
)
# The same names in ANOTHER package (another directory): never in scope for
# an unqualified name in `gotest`, and sorted ahead of it (`aaa` < `gotest`),
# so a name-only pick lands here first.
OTHER_PACKAGE = (
    "package aaa\n"
    "\n"
    "type Mux struct{}\n"
    "\n"
    "func NewRouter() *Mux { return &Mux{} }\n"
    "\n"
    "func (m *Mux) Get(p string) {}\n"
    "\n"
    "func Only() {}\n"
)


@pytest.fixture(autouse=True)
def _tree_sitter_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gu.settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _calls(root: Path, files: dict[str, str]) -> dict[tuple[str, str], set[str]]:
    """{(caller qn, callee qn): resolutions} for every CALLS edge."""
    _write(root, files)
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor)
    edges: dict[tuple[str, str], set[str]] = {}
    for c in ingestor.ensure_relationship_batch.call_args_list:
        if c.args[1] != cs.RelationshipType.CALLS:
            continue
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        key = (str(c.args[0][2]), str(c.args[2][2]))
        edges.setdefault(key, set()).add(str(props.get(cs.KEY_RESOLUTION)))
    return edges


def _issue_repo(temp_repo: Path) -> dict[tuple[str, str], set[str]]:
    return _calls(
        temp_repo / "proj",
        {
            "go.mod": GO_MOD,
            "gotest/router.go": ROUTER,
            "gotest/app.go": APP,
            "gotest/router_test.go": ROUTER_TEST,
            "gotest/external_test.go": EXTERNAL_TEST,
        },
    )


# --- red: the rows of the issue's table -----------------------------------------


def test_a_bare_call_into_a_sibling_file_of_the_package_is_exact(
    temp_repo: Path,
) -> None:
    # Covers sibling bare call, internal test bare call, package-qualified
    # constructor typing in external test, and already-exact rows.
    calls = _issue_repo(temp_repo)
    exact = {cs.EdgeResolution.EXACT}

    assert calls[("proj.gotest.app.Build", "proj.gotest.router.NewRouter")] == exact
    assert (
        calls[("proj.gotest.router_test.TestRouter", "proj.gotest.router.NewRouter")]
        == exact
    )
    assert (
        calls[("proj.gotest.external_test.TestExternal", "proj.gotest.router.Mux.Get")]
        == exact
    )
    assert calls[("proj.gotest.app.Build", "proj.gotest.router.Mux.Get")] == exact
    assert (
        calls[("proj.gotest.router_test.TestRouter", "proj.gotest.router.Mux.Get")]
        == exact
    )
    assert (
        calls[
            ("proj.gotest.external_test.TestExternal", "proj.gotest.router.NewRouter")
        ]
        == exact
    )


def test_a_method_on_a_package_type_declared_in_another_file(
    temp_repo: Path,
) -> None:
    # `var m Mux` names gotest's Mux over `aaa.Mux`; `Only` in `aaa` is out of
    # scope; `*aaa.Mux` when `aaa` is imported keeps its imported lookup.
    calls = _calls(
        temp_repo / "proj_typed",
        {
            "go.mod": "module example.com/proj\n\ngo 1.24\n",
            "aaa/mux.go": OTHER_PACKAGE,
            "gotest/router.go": ROUTER,
            "gotest/app.go": (
                "package gotest\n"
                "\n"
                "func Typed(q *Mux) {\n"
                "\tvar m Mux\n"
                '\tm.Get("/m")\n'
                '\tq.Get("/q")\n'
                "\tr := NewRouter()\n"
                '\tr.Get("/r")\n'
                "}\n"
            ),
        },
    )
    assert calls[
        ("proj_typed.gotest.app.Typed", "proj_typed.gotest.router.Mux.Get")
    ] == {cs.EdgeResolution.EXACT}
    assert ("proj_typed.gotest.app.Typed", "proj_typed.aaa.mux.Mux.Get") not in calls
    assert calls[
        ("proj_typed.gotest.app.Typed", "proj_typed.gotest.router.NewRouter")
    ] == {cs.EdgeResolution.EXACT}
    assert ("proj_typed.gotest.app.Typed", "proj_typed.aaa.mux.NewRouter") not in calls

    other_calls = _calls(
        temp_repo / "proj_other",
        {
            "aaa/mux.go": OTHER_PACKAGE,
            "gotest/app.go": "package gotest\n\nfunc Build() { Only() }\n",
        },
    )
    assert cs.EdgeResolution.EXACT not in other_calls.get(
        ("proj_other.gotest.app.Build", "proj_other.aaa.mux.Only"), set()
    )

    imp_calls = _calls(
        temp_repo / "proj",
        {
            "go.mod": "module example.com/proj\n\ngo 1.24\n",
            "aaa/mux.go": OTHER_PACKAGE,
            "gotest/router.go": ROUTER,
            "gotest/wrap.go": (
                "package gotest\n"
                "\n"
                'import "example.com/proj/aaa"\n'
                "\n"
                'func Wrap(q *aaa.Mux) { q.Get("/q") }\n'
            ),
        },
    )
    assert ("proj.gotest.wrap.Wrap", "proj.gotest.router.Mux.Get") not in imp_calls
    assert ("proj.gotest.wrap.Wrap", "proj.aaa.mux.Mux.Get") in imp_calls


# --- negative: what stays out of the package's scope ----------------------------


def test_an_external_test_package_does_not_see_the_package_unqualified(
    temp_repo: Path,
) -> None:
    # External `_test` package isolation, production hiding `_test.go`, and
    # `//go:build ignore` `package main` exclusion.
    ext_calls = _calls(
        temp_repo / "gotest_ext",
        {
            "go.mod": GO_MOD,
            "util.go": "package gotest\n\nfunc helper() int { return 1 }\n",
            "helpers_test.go": "package gotest_test\n\nfunc helper() int { return 2 }\n",
            "external_test.go": (
                "package gotest_test\n\nfunc TestExternal() { helper() }\n"
            ),
            "internal_test.go": "package gotest\n\nfunc TestInternal() { helper() }\n",
        },
    )
    assert ext_calls[
        ("gotest_ext.external_test.TestExternal", "gotest_ext.helpers_test.helper")
    ] == {cs.EdgeResolution.EXACT}
    assert (
        "gotest_ext.external_test.TestExternal",
        "gotest_ext.util.helper",
    ) not in ext_calls
    assert ext_calls[
        ("gotest_ext.internal_test.TestInternal", "gotest_ext.util.helper")
    ] == {cs.EdgeResolution.EXACT}
    assert (
        "gotest_ext.internal_test.TestInternal",
        "gotest_ext.helpers_test.helper",
    ) not in ext_calls

    prod_calls = _calls(
        temp_repo / "gotest_prod",
        {
            "go.mod": GO_MOD,
            "fixture_test.go": "package gotest\n\nfunc fixture() int { return 1 }\n",
            "app.go": "package gotest\n\nfunc Build() { fixture() }\n",
        },
    )
    assert cs.EdgeResolution.EXACT not in prod_calls.get(
        ("gotest_prod.app.Build", "gotest_prod.fixture_test.fixture"), set()
    )

    clause_calls = _calls(
        temp_repo / "gotest_clause",
        {
            "go.mod": GO_MOD,
            "gen.go": (
                "//go:build ignore\n\npackage main\n\nfunc helper() int { return 0 }\n"
            ),
            "util.go": "package gotest\n\nfunc helper() int { return 1 }\n",
            "app.go": "package gotest\n\nfunc Build() { helper() }\n",
        },
    )
    assert clause_calls[("gotest_clause.app.Build", "gotest_clause.util.helper")] == {
        cs.EdgeResolution.EXACT
    }
    assert ("gotest_clause.app.Build", "gotest_clause.gen.helper") not in clause_calls


def test_two_build_tag_variants_stay_heuristic(temp_repo: Path) -> None:
    # Build-tag variants: bare call stays heuristic; differing return types
    # leave local untyped; agreeing return types still type the local.
    calls = _calls(
        temp_repo / "gotest",
        {
            "go.mod": GO_MOD,
            "v_msgpack.go": (
                "//go:build !nomsgpack\n\npackage gotest\n\n"
                "func validate() int { return 1 }\n"
            ),
            "v_nomsgpack.go": (
                "//go:build nomsgpack\n\npackage gotest\n\n"
                "func validate() int { return 2 }\n"
            ),
            "app.go": "package gotest\n\nfunc Build() { validate() }\n",
        },
    )
    msgpack = calls[("gotest.app.Build", "gotest.v_msgpack.validate")]
    nomsgpack = calls[("gotest.app.Build", "gotest.v_nomsgpack.validate")]
    assert cs.EdgeResolution.EXACT not in msgpack | nomsgpack

    diff_calls = _calls(
        temp_repo / "proj_diff",
        {
            "go.mod": GO_MOD,
            "gotest/router_a.go": _variant(
                "a", "MuxA", "type MuxA struct{}\n\nfunc (m *MuxA) Get(p string) {}\n\n"
            ),
            "gotest/router_b.go": _variant(
                "!a",
                "MuxB",
                "type MuxB struct{}\n\nfunc (m *MuxB) Get(p string) {}\n\n",
            ),
            "gotest/app.go": _BUILD_APP,
            "gotest/external_test.go": EXTERNAL_TEST,
        },
    )
    exact_diff = [
        edge
        for edge, resolutions in diff_calls.items()
        if edge[1].endswith(".Get") and cs.EdgeResolution.EXACT in resolutions
    ]
    assert exact_diff == []

    same_calls = _calls(
        temp_repo / "proj_same",
        {
            "go.mod": GO_MOD,
            "gotest/mux.go": (
                "package gotest\n\ntype Mux struct{}\n\nfunc (m *Mux) Get(p string) {}\n"
            ),
            "gotest/router_a.go": _variant("a", "Mux", ""),
            "gotest/router_b.go": _variant("!a", "Mux", ""),
            "gotest/app.go": _BUILD_APP,
            "gotest/external_test.go": EXTERNAL_TEST,
        },
    )
    assert same_calls[
        ("proj_same.gotest.app.Build", "proj_same.gotest.mux.Mux.Get")
    ] == (_EXACT)
    assert (
        same_calls[
            (
                "proj_same.gotest.external_test.TestExternal",
                "proj_same.gotest.mux.Mux.Get",
            )
        ]
        == _EXACT
    )


def test_a_parameter_or_local_named_like_the_function_is_not_it(
    temp_repo: Path,
) -> None:
    # Bare call never binds a method; same-file function still wins; param or
    # local shadows package/file function while unshadowed callers stay exact.
    method_calls = _calls(
        temp_repo / "gotest_method",
        {
            "go.mod": GO_MOD,
            "router.go": ROUTER,
            "app.go": "package gotest\n\nfunc Build() { Reset() }\n",
        },
    )
    assert cs.EdgeResolution.EXACT not in method_calls.get(
        ("gotest_method.app.Build", "gotest_method.router.Mux.Reset"), set()
    )

    same_file_calls = _calls(
        temp_repo / "gotest_same",
        {
            "go.mod": GO_MOD,
            "app.go": (
                "package gotest\n\nfunc helper() int { return 1 }\n\n"
                "func Build() { helper() }\n"
            ),
            "b.go": "package gotest\n\nfunc other() {}\n",
        },
    )
    assert same_file_calls[("gotest_same.app.Build", "gotest_same.app.helper")] == {
        cs.EdgeResolution.EXACT
    }

    calls = _calls(
        temp_repo / "gotest",
        {
            "go.mod": GO_MOD,
            "util.go": "package gotest\n\nfunc helper() int { return 1 }\n",
            "app.go": (
                "package gotest\n"
                "\n"
                "func local() int { return 2 }\n"
                "\n"
                "func Param(helper func() int) int { return helper() }\n"
                "\n"
                "func Closure() int {\n"
                "\tlocal := func() int { return 3 }\n"
                "\treturn local()\n"
                "}\n"
                "\n"
                "func Plain() int { return helper() + local() }\n"
            ),
        },
    )
    assert cs.EdgeResolution.EXACT not in calls.get(
        ("gotest.app.Param", "gotest.util.helper"), set()
    )
    assert cs.EdgeResolution.EXACT not in calls.get(
        ("gotest.app.Closure", "gotest.app.local"), set()
    )
    exact = {cs.EdgeResolution.EXACT}
    assert calls[("gotest.app.Plain", "gotest.util.helper")] == exact
    assert calls[("gotest.app.Plain", "gotest.app.local")] == exact


# --- #2616 review: a local shadows the package's name only where it is in
# scope, and an incremental run keeps the `package` clauses apart. ---

_SCOPED_LOCAL = (
    "package gotest\n"
    "\n"
    "func Before() int {\n"
    "\tn := helper()\n"
    "\t{\n"
    "\t\thelper := 2\n"
    "\t\tn += helper\n"
    "\t}\n"
    "\treturn n\n"
    "}\n"
    "\n"
    "func Inside() int {\n"
    "\tif ok := true; ok {\n"
    "\t\thelper := func() int { return 3 }\n"
    "\t\treturn helper()\n"
    "\t}\n"
    "\treturn 0\n"
    "}\n"
    "\n"
    "func After() int {\n"
    "\ttotal := 0\n"
    "\tfor _, helper := range []int{1} {\n"
    "\t\ttotal += helper * 2\n"
    "\t}\n"
    "\treturn total + helper()\n"
    "}\n"
    "\n"
    "func Self() int {\n"
    "\thelper := helper()\n"
    "\treturn helper\n"
    "}\n"
)


def _scoped_calls(temp_repo: Path) -> dict[tuple[str, str], set[str]]:
    return _calls(
        temp_repo / "gotest",
        {
            "go.mod": GO_MOD,
            "util.go": "package gotest\n\nfunc helper() int { return 1 }\n",
            "app.go": _SCOPED_LOCAL,
        },
    )


def test_a_call_before_a_later_inner_local_stays_exact(temp_repo: Path) -> None:
    calls = _scoped_calls(temp_repo)
    exact = {cs.EdgeResolution.EXACT}

    assert calls[("gotest.app.Before", "gotest.util.helper")] == exact
    assert calls[("gotest.app.After", "gotest.util.helper")] == exact
    assert calls[("gotest.app.Self", "gotest.util.helper")] == exact
    assert cs.EdgeResolution.EXACT not in calls.get(
        ("gotest.app.Inside", "gotest.util.helper"), set()
    )


def _incremental_calls(root: Path, files: dict[str, str], edit: tuple[str, str]):
    from evals.cgr_graph import _StatefulIngestor

    _write(root, files)
    store = _StatefulIngestor()
    parsers, queries = load_parsers()

    def run(force: bool) -> None:
        gu.GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        ).run(force=force)

    run(True)
    (root / edit[0]).write_text(edit[1], encoding="utf-8")
    run(False)
    return {
        (key[1], key[4]): props.get(cs.KEY_RESOLUTION)
        for key, props in store.edge_props.items()
        if key[2] == cs.RelationshipType.CALLS
    }


def test_an_incremental_run_sees_unchanged_siblings_by_their_path(
    temp_repo: Path,
) -> None:
    # Unchanged siblings, another package clause, build-tag variants, and
    # dotted-stem files after an incremental re-parse of the caller.
    sibling_calls = _incremental_calls(
        temp_repo / "inc_sibling",
        {
            "p/router.go": ROUTER.replace("package gotest", "package p"),
            "p/helpers_test.go": "package p_test\n\nfunc NewRouter() int { return 1 }\n",
            "p/app.go": "package p\n\nfunc Build() { NewRouter() }\n",
        },
        ("p/app.go", "package p\n\nfunc Build() {\n\tNewRouter()\n}\n"),
    )
    assert sibling_calls == {
        ("proj.p.app.Build", "proj.p.router.NewRouter"): cs.EdgeResolution.EXACT
    }

    clause_calls = _incremental_calls(
        temp_repo / "inc_clause",
        {
            "p/gen.go": (
                "//go:build ignore\n\npackage main\n\nfunc helper() int { return 0 }\n"
            ),
            "p/util.go": "package p\n\nfunc helper() int { return 1 }\n",
            "p/app.go": "package p\n\nfunc Build() { helper() }\n",
        },
        ("p/app.go", "package p\n\nfunc Build() {\n\thelper()\n}\n"),
    )
    assert clause_calls == {
        ("proj.p.app.Build", "proj.p.util.helper"): cs.EdgeResolution.EXACT
    }

    variant_calls = _incremental_calls(
        temp_repo / "inc_variant",
        {
            "p/v_a.go": "//go:build a\n\npackage p\n\nfunc helper() int { return 1 }\n",
            "p/v_b.go": "//go:build !a\n\npackage p\n\nfunc helper() int { return 2 }\n",
            "p/app.go": "package p\n\nfunc Build() { helper() }\n",
        },
        ("p/app.go", "package p\n\nfunc Build() {\n\thelper()\n}\n"),
    )
    assert set(variant_calls) == {
        ("proj.p.app.Build", "proj.p.v_a.helper"),
        ("proj.p.app.Build", "proj.p.v_b.helper"),
    }
    assert cs.EdgeResolution.EXACT not in set(variant_calls.values())

    dotted_calls = _incremental_calls(
        temp_repo / "inc_dotted",
        {
            "pkg/helper.gen.go": "package pkg\n\nfunc Helper() {}\n",
            "pkg/aaa/x.go": _SUB_PACKAGE,
            "pkg/a.go": "package pkg\n\nfunc Run() { Helper() }\n",
        },
        ("pkg/a.go", "package pkg\n\nfunc Run() {\n\tHelper()\n}\n"),
    )
    assert dotted_calls == {
        ("proj.pkg.a.Run", "proj.pkg.helper.gen.Helper"): cs.EdgeResolution.EXACT
    }


# --- #2616 review: a file's stem can hold dots (`helper.gen.go`, `y.pb.go`),
# so the qn segments below the package are not one per file. The file's
# directory decides its package, not the depth of its qn. ---

_DOTTED_APP = (
    "package pkg\n"
    "\n"
    "func Run() {\n"
    "\tHelper()\n"
    "\tFromPb()\n"
    "\tPlain()\n"
    "\tvar m Mux\n"
    "\tm.Get()\n"
    "}\n"
)
_DOTTED_TEST = (
    "package pkg\n"
    "\n"
    'import "testing"\n'
    "\n"
    "func TestRun(t *testing.T) {\n"
    "\tHelper()\n"
    "\tFromPb()\n"
    "\t_ = t\n"
    "}\n"
)
# A sub-package declaring every name again. Its qns sort ahead of the
# package's own (`aaa` < `helper`, `types`, `y`) at the same import
# distance, so a name-only pick lands here first.
_SUB_PACKAGE = (
    "package aaa\n"
    "\n"
    "type Mux struct{}\n"
    "\n"
    "func (m *Mux) Get() {}\n"
    "\n"
    "func Helper() {}\n"
    "\n"
    "func FromPb() {}\n"
    "\n"
    "func Plain() {}\n"
)
_DOTTED_FILES = {
    "go.mod": GO_MOD,
    "pkg/a.go": _DOTTED_APP,
    "pkg/a_test.go": _DOTTED_TEST,
    "pkg/helper.gen.go": "package pkg\n\nfunc Helper() {}\n",
    "pkg/y.pb.go": "package pkg\n\nfunc FromPb() {}\n\nfunc PbCaller() {\n\tPlain()\n}\n",
    "pkg/types.gen.go": "package pkg\n\ntype Mux struct{}\n\nfunc (m *Mux) Get() {}\n",
    "pkg/plain.go": "package pkg\n\nfunc Plain() {}\n",
    "pkg/aaa/x.go": _SUB_PACKAGE,
}


def test_a_call_into_a_file_with_a_dotted_stem_is_exact(temp_repo: Path) -> None:
    calls = _calls(temp_repo / "proj", _DOTTED_FILES)
    exact = {cs.EdgeResolution.EXACT}

    assert calls[("proj.pkg.a.Run", "proj.pkg.helper.gen.Helper")] == exact
    assert calls[("proj.pkg.a.Run", "proj.pkg.y.pb.FromPb")] == exact
    assert ("proj.pkg.a.Run", "proj.pkg.aaa.x.Helper") not in calls
    assert ("proj.pkg.a.Run", "proj.pkg.aaa.x.FromPb") not in calls
    assert calls[("proj.pkg.a_test.TestRun", "proj.pkg.helper.gen.Helper")] == exact
    assert calls[("proj.pkg.a_test.TestRun", "proj.pkg.y.pb.FromPb")] == exact
    assert ("proj.pkg.a_test.TestRun", "proj.pkg.aaa.x.Helper") not in calls
    assert calls[("proj.pkg.y.pb.PbCaller", "proj.pkg.plain.Plain")] == exact
    assert calls[("proj.pkg.a.Run", "proj.pkg.types.gen.Mux.Get")] == exact
    assert ("proj.pkg.a.Run", "proj.pkg.aaa.x.Mux.Get") not in calls
    assert calls[("proj.pkg.a.Run", "proj.pkg.plain.Plain")] == exact
    assert ("proj.pkg.a.Run", "proj.pkg.aaa.x.Plain") not in calls

    # Sub-package sharing the same qn prefix is never the package.
    sub_calls = _calls(
        temp_repo / "proj_sub",
        {
            "go.mod": GO_MOD,
            "pkg/a.go": "package pkg\n\nfunc Run() {\n\tOnly()\n\tDeep()\n}\n",
            "pkg/helper/gen.go": "package helper\n\nfunc Only() {}\n",
            "pkg/aaa/x.go": "package aaa\n\nfunc Deep() {}\n",
        },
    )
    assert cs.EdgeResolution.EXACT not in sub_calls.get(
        ("proj_sub.pkg.a.Run", "proj_sub.pkg.helper.gen.Only"), set()
    )
    assert cs.EdgeResolution.EXACT not in sub_calls.get(
        ("proj_sub.pkg.a.Run", "proj_sub.pkg.aaa.x.Deep"), set()
    )


# --- #2616 review: a qualified constructor (`r := gotest.NewRouter()`) types
# its local only when the qualifier is the import where the call is, the
# package's variants agree on what it returns, and the package is found by its
# files' directory. ---

_EXACT = {cs.EdgeResolution.EXACT}
_SHADOW_TEST = (
    "package gotest_test\n"
    "\n"
    "import (\n"
    '\t"testing"\n'
    "\n"
    '\t"example.com/proj/gotest"\n'
    ")\n"
    "\n"
    "type fakeMux struct{}\n"
    "\n"
    "func (f *fakeMux) Get(p string) {}\n"
    "\n"
    "type fakeFactory struct{}\n"
    "\n"
    "func (fakeFactory) NewRouter() *fakeMux { return &fakeMux{} }\n"
    "\n"
    "func TestShadowed(t *testing.T) {\n"
    "\tfactories := []fakeFactory{{}}\n"
    "\tgotest := factories[0]\n"
    "\tr := gotest.NewRouter()\n"
    '\tr.Get("/s")\n'
    "\t_ = t\n"
    "}\n"
    "\n"
    "func TestLaterLocal(t *testing.T) {\n"
    "\tr := gotest.NewRouter()\n"
    '\tr.Get("/l")\n'
    "\t{\n"
    "\t\tgotest := 1\n"
    "\t\t_ = gotest\n"
    "\t}\n"
    "\t_ = t\n"
    "}\n"
)


def test_a_local_shadowing_the_import_is_not_the_package(temp_repo: Path) -> None:
    calls = _calls(
        temp_repo / "proj",
        {
            "go.mod": GO_MOD,
            "gotest/router.go": ROUTER,
            "gotest/shadow_test.go": _SHADOW_TEST,
        },
    )
    assert cs.EdgeResolution.EXACT not in calls.get(
        ("proj.gotest.shadow_test.TestShadowed", "proj.gotest.router.Mux.Get"), set()
    )
    assert (
        calls[("proj.gotest.shadow_test.TestLaterLocal", "proj.gotest.router.Mux.Get")]
        == _EXACT
    )


def _variant(tag: str, mux: str, body: str) -> str:
    return (
        f"//go:build {tag}\n\npackage gotest\n\n"
        f"{body}func NewRouter() *{mux} {{ return &{mux}{{}} }}\n"
    )


_BUILD_APP = 'package gotest\n\nfunc Build() {\n\tr := NewRouter()\n\tr.Get("/a")\n}\n'
_MUX_ONLY = "package gotest\n\ntype Mux struct{}\n\nfunc (m *Mux) Get(p string) {}\n"
_NEW_ROUTER_ONLY = "package gotest\n\nfunc NewRouter() *Mux { return &Mux{} }\n"


def test_a_qualified_constructor_types_its_local_from_a_dotted_stem_type(
    temp_repo: Path,
) -> None:
    # Type in dotted-stem file, constructor in dotted-stem file, caller in
    # dotted-stem file, and sub-package namesake exclusion.
    type_calls = _calls(
        temp_repo / "p_type",
        {
            "go.mod": GO_MOD,
            "gotest/router.go": _NEW_ROUTER_ONLY,
            "gotest/types.gen.go": _MUX_ONLY,
            "gotest/external_test.go": EXTERNAL_TEST,
        },
    )
    assert (
        type_calls[
            (
                "p_type.gotest.external_test.TestExternal",
                "p_type.gotest.types.gen.Mux.Get",
            )
        ]
        == _EXACT
    )

    ctor_calls = _calls(
        temp_repo / "p_ctor",
        {
            "go.mod": GO_MOD,
            "gotest/router.gen.go": _NEW_ROUTER_ONLY,
            "gotest/mux.go": _MUX_ONLY,
            "gotest/app.go": _BUILD_APP,
            "gotest/external_test.go": EXTERNAL_TEST,
        },
    )
    assert (
        ctor_calls[("p_ctor.gotest.app.Build", "p_ctor.gotest.mux.Mux.Get")] == _EXACT
    )
    assert (
        ctor_calls[
            ("p_ctor.gotest.external_test.TestExternal", "p_ctor.gotest.mux.Mux.Get")
        ]
        == _EXACT
    )

    caller_calls = _calls(
        temp_repo / "p_caller",
        {
            "go.mod": GO_MOD,
            "gotest/router.go": ROUTER,
            "gotest/app.gen.go": _BUILD_APP,
        },
    )
    assert (
        caller_calls[
            ("p_caller.gotest.app.gen.Build", "p_caller.gotest.router.Mux.Get")
        ]
        == _EXACT
    )

    sub_calls = _calls(
        temp_repo / "p_sub",
        {
            "go.mod": GO_MOD,
            "gotest/router.go": ROUTER,
            "gotest/aaa/mux.go": OTHER_PACKAGE,
            "gotest/external_test.go": EXTERNAL_TEST,
        },
    )
    caller = "p_sub.gotest.external_test.TestExternal"
    assert sub_calls[(caller, "p_sub.gotest.router.Mux.Get")] == _EXACT
    assert cs.EdgeResolution.EXACT not in sub_calls.get(
        (caller, "p_sub.gotest.aaa.mux.Mux.Get"), set()
    )


# --- #2616 review: a directory can hold two packages, `web` and the external
# test package `web_test`, so the return-type index keys a function by its
# file's `package` clause as well as its directory. An internal test file
# (`package web` in a `_test.go`) is `web` itself and keeps sharing. ---

_WEB_ROUTER = (
    "package web\n"
    "\n"
    "type Mux struct{ routes []string }\n"
    "\n"
    "func NewRouter() *Mux { return &Mux{} }\n"
    "\n"
    "func (m *Mux) Get(p string) { m.routes = append(m.routes, p) }\n"
    "\n"
    "func Serve() {\n"
    "\tr := NewRouter()\n"
    '\tr.Get("/serve")\n'
    "}\n"
)
_WEB_APP = 'package web\n\nfunc Build() {\n\tr := NewRouter()\n\tr.Get("/a")\n}\n'
# `package web_test` declares its own `NewRouter`, returning its own type.
_WEB_EXT_TEST = (
    "package web_test\n"
    "\n"
    "type fakeMux struct{}\n"
    "\n"
    "func (f *fakeMux) Get(p string) {}\n"
    "\n"
    "func NewRouter() *fakeMux { return &fakeMux{} }\n"
)
_WEB_INTERNAL_TEST = (
    "package web\n"
    "\n"
    'import "testing"\n'
    "\n"
    "func TestRouter(t *testing.T) {\n"
    "\tr := NewRouter()\n"
    '\tr.Get("/t")\n'
    "\th := newTestRouter()\n"
    '\th.Get("/h")\n'
    "\t_ = t\n"
    "}\n"
)
_WEB_INTERNAL_HELPER = (
    "package web\n\nfunc newTestRouter() *Mux { return &Mux{routes: nil} }\n"
)
_WEB_EXT_CALLER = (
    "package web_test\n"
    "\n"
    "import (\n"
    '\t"testing"\n'
    "\n"
    '\t"example.com/proj/web"\n'
    ")\n"
    "\n"
    "func TestOwn(t *testing.T) {\n"
    "\tr := NewRouter()\n"
    '\tr.Get("/own")\n'
    "\t_ = t\n"
    "}\n"
    "\n"
    "func TestImported(t *testing.T) {\n"
    "\tr := web.NewRouter()\n"
    '\tr.Get("/imported")\n'
    "\t_ = t\n"
    "}\n"
)


def _two_package_repo(temp_repo: Path) -> dict[tuple[str, str], set[str]]:
    return _calls(
        temp_repo / "proj",
        {
            "go.mod": GO_MOD,
            "web/router.go": _WEB_ROUTER,
            "web/app.go": _WEB_APP,
            "web/router_ext_test.go": _WEB_EXT_TEST,
            "web/router_test.go": _WEB_INTERNAL_TEST,
            "web/helpers_test.go": _WEB_INTERNAL_HELPER,
            "web/caller_ext_test.go": _WEB_EXT_CALLER,
        },
    )


def test_an_external_test_packages_constructor_leaves_production_typed(
    temp_repo: Path,
) -> None:
    calls = _two_package_repo(temp_repo)

    # Production callers stay typed from web.NewRouter.
    assert calls[("proj.web.app.Build", "proj.web.router.Mux.Get")] == _EXACT
    assert calls[("proj.web.router.Serve", "proj.web.router.Mux.Get")] == _EXACT
    # Qualified web.NewRouter ignores web_test.NewRouter.
    assert (
        calls[("proj.web.caller_ext_test.TestImported", "proj.web.router.Mux.Get")]
        == _EXACT
    )
    # Internal test file shares web's return types.
    internal = "proj.web.router_test.TestRouter"
    assert calls[(internal, "proj.web.router.Mux.Get")] == _EXACT
    assert calls[(internal, "proj.web.helpers_test.newTestRouter")] == _EXACT
    assert (internal, "proj.web.router_ext_test.fakeMux.Get") not in calls
    # External test package binds its own bare NewRouter to fakeMux.
    ext_own = "proj.web.caller_ext_test.TestOwn"
    assert calls[(ext_own, "proj.web.router_ext_test.NewRouter")] == _EXACT
    assert calls[(ext_own, "proj.web.router_ext_test.fakeMux.Get")] == _EXACT
    assert cs.EdgeResolution.EXACT not in calls.get(
        (ext_own, "proj.web.router.Mux.Get"), set()
    )

    # Qualified constructor ignores web_test's same-named Mux type too.
    type_calls = _calls(
        temp_repo / "proj_ext_type",
        {
            "go.mod": GO_MOD,
            "web/router.go": _WEB_ROUTER,
            "web/mux_ext_test.go": (
                "package web_test\n\ntype Mux struct{}\n\nfunc (m *Mux) Get(p string) {}\n"
            ),
            "web/caller_ext_test.go": _WEB_EXT_CALLER.replace(
                "\tr := NewRouter()\n", "\tr := web.NewRouter()\n"
            ),
        },
    )
    caller = "proj_ext_type.web.caller_ext_test.TestImported"
    assert type_calls[(caller, "proj_ext_type.web.router.Mux.Get")] == _EXACT
    assert cs.EdgeResolution.EXACT not in type_calls.get(
        (caller, "proj_ext_type.web.mux_ext_test.Mux.Get"), set()
    )


# --- #2616 review: the external test package is a `_test.go` file under a
# `_test` clause. A non-test file under `package library_test` is an
# ordinary package, and an import of its directory names it. ---

_LIBRARY = (
    "package library_test\n"
    "\n"
    "type Mux struct{}\n"
    "\n"
    "func New() *Mux { return &Mux{} }\n"
    "\n"
    "func (m *Mux) Get(p string) {}\n"
)
# The import is aliased: unaliased, it would bind the clause's name.
_LIBRARY_CONSUMER = (
    "package app\n"
    "\n"
    'import lib "example.com/proj/lib"\n'
    "\n"
    "func Run() {\n"
    "\tr := lib.New()\n"
    '\tr.Get("/x")\n'
    "}\n"
)


def test_a_production_package_named_like_a_test_package_types_its_importers_local(
    temp_repo: Path,
) -> None:
    calls = _calls(
        temp_repo / "proj_lib",
        {
            "go.mod": GO_MOD,
            "lib/lib.go": _LIBRARY,
            "app/app.go": _LIBRARY_CONSUMER,
            "aaa/mux.go": OTHER_PACKAGE,
        },
    )
    assert calls[("proj_lib.app.app.Run", "proj_lib.lib.lib.New")] == _EXACT
    assert calls[("proj_lib.app.app.Run", "proj_lib.lib.lib.Mux.Get")] == _EXACT
    assert ("proj_lib.app.app.Run", "proj_lib.aaa.mux.Mux.Get") not in calls

    ext_calls = _calls(
        temp_repo / "proj_lib_ext",
        {
            "go.mod": GO_MOD,
            "lib/lib.go": _LIBRARY,
            "lib/lib_ext_test.go": (
                "package library_test_test\n"
                "\n"
                "type Mux struct{}\n"
                "\n"
                "func (m *Mux) Get(p string) {}\n"
                "\n"
                "type fakeMux struct{}\n"
                "\n"
                "func New() *fakeMux { return &fakeMux{} }\n"
            ),
            "lib/use.go": (
                'package library_test\n\nfunc Use() {\n\tr := New()\n\tr.Get("/u")\n}\n'
            ),
            "app/app.go": _LIBRARY_CONSUMER,
        },
    )
    assert ext_calls[("proj_lib_ext.app.app.Run", "proj_lib_ext.lib.lib.Mux.Get")] == (
        _EXACT
    )
    assert (
        "proj_lib_ext.app.app.Run",
        "proj_lib_ext.lib.lib_ext_test.Mux.Get",
    ) not in ext_calls
    assert ext_calls[("proj_lib_ext.lib.use.Use", "proj_lib_ext.lib.lib.Mux.Get")] == (
        _EXACT
    )
    assert (
        "proj_lib_ext.lib.use.Use",
        "proj_lib_ext.lib.lib_ext_test.Mux.Get",
    ) not in ext_calls
