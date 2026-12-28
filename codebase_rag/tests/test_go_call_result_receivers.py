"""Go method calls on a call result or a composite literal bind to the type (#2467).

`b := NewBox(); b.Bump()` already typed `b` from NewBox's declared result and
bound `Bump` exactly, but the same call written as a chain, `NewBox().Bump()`,
got no CALLS edge, and neither did a fluent chain (`NewBox().With(1).Bump()`)
or a parenthesised literal receiver (`(&Box{}).Bump()`). These pin the
receiver typing on the default tree-sitter path (no go/types frontend), plus
the shapes that must keep binding nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker
from evals.cgr_graph import _StatefulIngestor


@pytest.fixture(autouse=True)
def _pin_treesitter(monkeypatch: pytest.MonkeyPatch) -> None:
    # The default GO_FRONTEND=auto runs go/types wherever its helper builds
    # with the local Go, and go/types binds what tree-sitter cannot (a method
    # promoted through an embedded field), so these tree-sitter facts are only
    # pinned with the frontend pinned too.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


BOX_GO = (
    "package m\n\n"
    "type Box struct{}\n\n"
    "func (b Box) Bump() int        { return 1 }\n"
    "func (b *Box) With(n int) *Box { return b }\n\n"
    "func NewBox() *Box { return &Box{} }\n\n"
    "type Other struct{}\n\n"
    "func (o *Other) Bump() int { return 2 }\n"
    "func (o *Other) Lock()     {}\n"
)


def _index(root: Path) -> _StatefulIngestor:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("go parser not available")
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    ).run()
    store.flush_all()
    return store


def _project(tmp_path: Path, files: dict[str, str]) -> _StatefulIngestor:
    root = tmp_path / "proj"
    root.mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return _index(root)


def _calls(store: _StatefulIngestor, caller: str) -> dict[str, str | None]:
    # callee qn -> the edge's resolution stamp, for the caller's CALLS edges.
    out: dict[str, str | None] = {}
    for edge, props in store.edge_props.items():
        _sl, src, rel, _tl, dst, _site = edge
        if rel == cs.RelationshipType.CALLS.value and str(src) == caller:
            stamp = props.get(cs.KEY_RESOLUTION)
            out[str(dst)] = None if stamp is None else str(stamp)
    for _sl, src, rel, _tl, dst in store.edges:
        if rel == cs.RelationshipType.CALLS.value and str(src) == caller:
            out.setdefault(str(dst), None)
    return out


def _instantiates(store: _StatefulIngestor, caller: str) -> set[str]:
    return {
        str(dst)
        for _sl, src, rel, _tl, dst in store.edges
        if rel == cs.RelationshipType.INSTANTIATES.value and str(src) == caller
    }


EXACT = cs.EdgeResolution.EXACT.value


def test_method_on_a_constructor_result_binds_exactly(tmp_path: Path) -> None:
    # Single hop, fluent chain, multiline builder chain, and method-rooted chain.
    store = _project(
        tmp_path / "basic",
        {
            "m/box.go": (
                BOX_GO + "\nfunc chained() int { return NewBox().Bump() }\n\n"
                "func fluent() int { return NewBox().With(1).With(2).Bump() }\n\n"
                "func multiLine() int {\n"
                "\treturn NewBox().\n"
                "\t\tWith(1).\n"
                "\t\tBump()\n"
                "}\n\n"
                "func (b *Box) Again() int {\n"
                "\treturn b.With(1).\n"
                "\t\tBump()\n"
                "}\n"
            ),
            "m/cmd.go": (
                "package m\n\n"
                "type Command struct{}\n\n"
                "func (c *Command) Root() *Command   { return c }\n"
                "func (c *Command) Kids() []Command { return nil }\n"
                "func (c *Command) Run() int        { return 1 }\n\n"
                "func (c *Command) Use() int  { return c.Root().Run() }\n"
                "func (c *Command) Fan() int  { return c.Kids().Run() }\n"
            ),
        },
    )
    assert _calls(store, "proj.m.box.chained") == {
        "proj.m.box.NewBox": EXACT,
        "proj.m.box.Box.Bump": EXACT,
    }
    fluent = _calls(store, "proj.m.box.fluent")
    assert fluent.get("proj.m.box.Box.With") == EXACT, fluent
    assert fluent.get("proj.m.box.Box.Bump") == EXACT, fluent
    assert "proj.m.box.Other.Bump" not in fluent, fluent
    multiline = _calls(store, "proj.m.box.multiLine")
    assert multiline.get("proj.m.box.Box.With") == EXACT, multiline
    assert multiline.get("proj.m.box.Box.Bump") == EXACT, multiline
    assert _calls(store, "proj.m.box.Box.Again").get("proj.m.box.Box.Bump") == EXACT
    assert (
        _calls(store, "proj.m.cmd.Command.Use").get("proj.m.cmd.Command.Run") == EXACT
    )
    assert "proj.m.cmd.Command.Run" not in _calls(store, "proj.m.cmd.Command.Fan")


def test_a_composite_literal_receiver_binds_to_its_type(tmp_path: Path) -> None:
    # Pointer, parenthesised value, and bare composite literals, plus literal
    # chains and a literal receiver lacking the called method.
    for index, receiver in enumerate(("(&Box{})", "(Box{})", "Box{}")):
        store = _project(
            tmp_path / f"lit_{index}",
            {
                "m/box.go": BOX_GO,
                "m/use.go": f"package m\n\nfunc literal() {{ _ = {receiver}.Bump() }}\n",
            },
        )
        assert _calls(store, "proj.m.use.literal") == {"proj.m.box.Box.Bump": EXACT}
        assert _instantiates(store, "proj.m.use.literal") == {"proj.m.box.Box"}

    chain_store = _project(
        tmp_path / "lit_chain",
        {
            "m/box.go": BOX_GO
            + "\nfunc literalChain() int { return (&Box{}).With(1).Bump() }\n",
            "m/use.go": "package m\n\nfunc lacks() { (&Box{}).Lock() }\n",
        },
    )
    assert _calls(chain_store, "proj.m.box.literalChain") == {
        "proj.m.box.Box.With": EXACT,
        "proj.m.box.Box.Bump": EXACT,
    }
    assert _calls(chain_store, "proj.m.use.lacks") == {}


def test_a_constructor_in_a_sibling_file_types_the_chain(tmp_path: Path) -> None:
    # Sibling-file constructor, imported constructor/literal, and non-binding
    # external/missing import namesakes.
    sib_store = _project(
        tmp_path / "sib",
        {
            "m/box.go": BOX_GO,
            "m/use.go": (
                "package m\n\nfunc sibling() int { return NewBox().With(1).Bump() }\n"
            ),
        },
    )
    sib = _calls(sib_store, "proj.m.use.sibling")
    assert sib.get("proj.m.box.Box.With") == EXACT, sib
    assert sib.get("proj.m.box.Box.Bump") == EXACT, sib
    assert "proj.m.box.Other.Bump" not in sib, sib

    imp_store = _project(
        tmp_path / "imp",
        {
            "box/box.go": (
                "package box\n\n"
                "type Box struct{}\n\n"
                "func (b *Box) Bump() int       { return 1 }\n"
                "func (b *Box) With(n int) *Box { return b }\n\n"
                "func New() *Box { return &Box{} }\n"
            ),
            "app/main.go": (
                "package app\n\n"
                'import "proj/box"\n\n'
                "type Box struct{}\n\n"
                "func (b *Box) Bump() int { return 3 }\n\n"
                "func viaImport() int { return box.New().With(1).Bump() }\n\n"
                "func viaLiteral() int { return (&box.Box{}).Bump() }\n"
            ),
        },
    )
    calls = _calls(imp_store, "proj.app.main.viaImport")
    assert "proj.box.box.New" in calls, calls
    assert calls.get("proj.box.box.Box.With") == EXACT, calls
    assert calls.get("proj.box.box.Box.Bump") == EXACT, calls
    assert "proj.app.main.Box.Bump" not in calls, calls
    assert _calls(imp_store, "proj.app.main.viaLiteral") == {
        "proj.box.box.Box.Bump": EXACT
    }

    ns_store = _project(
        tmp_path / "namesake",
        {
            "box/box.go": "package box\n\ntype Box struct{}\n",
            "m/box.go": (
                "package m\n\n"
                'import (\n\t"bytes"\n\n\t"proj/box"\n)\n\n'
                "type Local struct{}\n\n"
                "func (l *Local) Len() int { return 0 }\n\n"
                "func NewBuffer(b []byte) *Local { return &Local{} }\n"
                "func Missing() *Local           { return &Local{} }\n\n"
                "var _ = box.Box{}\n\n"
                "func viaStdlib() int  { return bytes.NewBuffer(nil).Len() }\n"
                "func viaMissing() int { return box.Missing().Len() }\n"
                "func viaLocal() int   { return NewBuffer(nil).Len() }\n"
            ),
        },
    )
    for caller in ("proj.m.box.viaStdlib", "proj.m.box.viaMissing"):
        assert "proj.m.box.Local.Len" not in _calls(ns_store, caller), caller
    assert _calls(ns_store, "proj.m.box.viaLocal").get("proj.m.box.Local.Len") == EXACT


# Shapes that must keep binding nothing.


def test_a_method_the_result_struct_lacks_binds_no_namesake(tmp_path: Path) -> None:
    # A promoted method binds to its embedded owner. Multi-result, slice
    # container and interface results must never bind namesake methods.
    store = _project(
        tmp_path / "negatives",
        {
            "m/box.go": (
                BOX_GO + "\ntype Crate struct{ Box }\n\n"
                "func NewCrate() *Crate { return &Crate{} }\n\n"
                "func Pair() (*Box, error) { return &Box{}, nil }\n\n"
                "func pairChain() int { return Pair().Bump() }\n\n"
                "func Boxes() []Box { return nil }\n\n"
                "func sliceChain() int { return Boxes().Bump() }\n\n"
                "type Bumper interface{ Bump() int }\n\n"
                "func NewBumper() Bumper { return &Box{} }\n\n"
                "func ifaceChain() int { return NewBumper().Bump() }\n"
            ),
            "m/use.go": "package m\n\nfunc promoted() int { return NewCrate().Bump() }\n",
            "z/crate.go": (
                "package z\n\ntype Crate struct{}\n\nfunc (c *Crate) Bump() int { return 7 }\n"
            ),
            "z/bumper.go": (
                "package z\n\ntype Bumper struct{}\n\nfunc (b *Bumper) Bump() int { return 9 }\n"
            ),
        },
    )
    assert set(_calls(store, "proj.m.use.promoted")) == {
        "proj.m.box.NewCrate",
        "proj.m.box.Box.Bump",
    }
    for caller in ("proj.m.box.pairChain", "proj.m.box.sliceChain"):
        calls = _calls(store, caller)
        assert "proj.m.box.Box.Bump" not in calls, (caller, calls)
        assert "proj.m.box.Other.Bump" not in calls, (caller, calls)
    iface = _calls(store, "proj.m.box.ifaceChain")
    assert "proj.z.bumper.Bumper.Bump" not in iface, iface
    assert "proj.m.box.Other.Bump" not in iface, iface


def test_an_external_literal_receiver_binds_no_first_party_method(
    tmp_path: Path,
) -> None:
    # Standard-library literal receivers (pointer and value) and untyped or
    # external receivers must not bind first-party namesake methods.
    for index, (package, call) in enumerate(
        (("bytes", "(&bytes.Buffer{}).Len()"), ("time", "time.Time{}.Unix()"))
    ):
        store = _project(
            tmp_path / f"ext_{index}",
            {
                "m/box.go": BOX_GO + "\nfunc (b *Box) Len() int   { return 0 }\n"
                "func (b *Box) Unix() int64 { return 0 }\n",
                "m/use.go": (
                    f'package m\n\nimport "{package}"\n\nfunc ext() {{ _ = {call} }}\n'
                ),
            },
        )
        assert _calls(store, "proj.m.use.ext") == {}, call

    untyped_store = _project(
        tmp_path / "untyped",
        {
            "m/box.go": BOX_GO + "\ntype Getter struct{}\n\n"
            "func (g *Getter) Get() *Box { return &Box{} }\n",
            "m/use.go": (
                'package m\n\nimport (\n\t"strings"\n\n\t"example.com/ext"\n)\n\n'
                "func typedExternal(r *strings.Reader) int { return r.Get().Bump() }\n\n"
                "func untyped() int {\n\tx := ext.Make()\n\treturn x.Get().Bump()\n}\n"
            ),
        },
    )
    for caller in ("proj.m.use.typedExternal", "proj.m.use.untyped"):
        calls = _calls(untyped_store, caller)
        assert "proj.m.box.Box.Bump" not in calls, (caller, calls)
        assert "proj.m.box.Other.Bump" not in calls, (caller, calls)


# A result type spelled with another package's name (`*model.Item`) is read
# through the DECLARING file's imports, the way a qualified literal is.

MODEL_GO = (
    "package model\n\n"
    "type Item struct{}\n\n"
    'func (i *Item) Name() string { return "" }\n'
    "func (i *Item) Next() *Item  { return i }\n"
)
QUALIFIED_BOX_GO = (
    "package box\n\n"
    "import (\n"
    '\t"bytes"\n\n'
    '\t"proj/model"\n'
    '\tm "proj/model"\n'
    ")\n\n"
    "type Box struct{}\n\n"
    "func (b *Box) Item() *model.Item     { return &model.Item{} }\n"
    "func (b *Box) Buf() *bytes.Buffer    { return nil }\n"
    "func (b *Box) Ghost() *model.Ghost   { return nil }\n"
    "func (b *Box) Len() int              { return 0 }\n"
    'func (b *Box) Name() string          { return "" }\n\n'
    "func New() *Box                      { return &Box{} }\n"
    "func NewItem() *model.Item           { return &model.Item{} }\n"
    "func NewAliased() *m.Item            { return &m.Item{} }\n"
    "func NewBuf() *bytes.Buffer          { return nil }\n\n"
    "func sameFile() string { return NewItem().Next().Name() }\n"
)


def _qualified_project(tmp_path: Path, app_body: str) -> _StatefulIngestor:
    # The app imports only box: every result type is spelled in box's file.
    return _project(
        tmp_path,
        {
            "model/item.go": MODEL_GO,
            "box/box.go": QUALIFIED_BOX_GO,
            "app/main.go": (
                'package app\n\nimport "proj/box"\n\n'
                "type Item struct{}\n\n"
                'func (i *Item) Name() string { return "" }\n\n' + app_body
            ),
        },
    )


def test_a_hop_returning_another_packages_struct_binds(tmp_path: Path) -> None:
    store = _qualified_project(
        tmp_path / "qual",
        "func viaMethod() string { return box.New().Item().Next().Name() }\n\n"
        "func viaConstructor() string { return box.NewItem().Name() }\n\n"
        "func viaAlias() string { return box.NewAliased().Name() }\n\n"
        "func extCtor() int { return box.NewBuf().Len() }\n\n"
        "func extHop() int { return box.New().Buf().Len() }\n\n"
        "func ghostHop() string { return box.New().Ghost().Name() }\n",
    )
    via_method = _calls(store, "proj.app.main.viaMethod")
    assert via_method.get("proj.box.box.Box.Item") == EXACT, via_method
    assert via_method.get("proj.model.item.Item.Next") == EXACT, via_method
    assert via_method.get("proj.model.item.Item.Name") == EXACT, via_method
    assert "proj.app.main.Item.Name" not in via_method, via_method

    via_constructor = _calls(store, "proj.app.main.viaConstructor")
    assert via_constructor.get("proj.model.item.Item.Name") == EXACT, via_constructor
    assert "proj.app.main.Item.Name" not in via_constructor, via_constructor

    same_file = _calls(store, "proj.box.box.sameFile")
    assert same_file.get("proj.model.item.Item.Next") == EXACT, same_file
    assert same_file.get("proj.model.item.Item.Name") == EXACT, same_file
    assert "proj.box.box.Box.Name" not in same_file, same_file

    via_alias = _calls(store, "proj.app.main.viaAlias")
    assert via_alias.get("proj.model.item.Item.Name") == EXACT, via_alias
    assert "proj.app.main.Item.Name" not in via_alias, via_alias

    assert set(_calls(store, "proj.app.main.extCtor")) == {"proj.box.box.NewBuf"}
    assert set(_calls(store, "proj.app.main.extHop")) == {
        "proj.box.box.New",
        "proj.box.box.Box.Buf",
    }
    assert set(_calls(store, "proj.app.main.ghostHop")) == {
        "proj.box.box.New",
        "proj.box.box.Box.Ghost",
    }

    # A local bound from a qualified result keeps its edge by name.
    local_store = _project(
        tmp_path / "local_qual",
        {
            "model/item.go": MODEL_GO,
            "box/box.go": (
                'package box\n\nimport "proj/model"\n\ntype Box struct{}\n\n'
                "func (b *Box) Item() *model.Item { return &model.Item{} }\n"
            ),
            "app/main.go": (
                'package app\n\nimport "proj/box"\n\n'
                "func viaLocal(b *box.Box) string { y := b.Item(); return y.Name() }\n"
            ),
        },
    )
    assert "proj.model.item.Item.Name" in _calls(local_store, "proj.app.main.viaLocal")


# A result type that is a type parameter names the call's type argument, not a
# declared type; an instantiated generic result binds its base type.


def test_a_type_parameter_result_binds_no_same_named_struct(tmp_path: Path) -> None:
    store = _project(
        tmp_path / "generics",
        {
            "m/box.go": BOX_GO
            + "\ntype T struct{}\n\nfunc (t T) Bump() int { return 3 }\n\n"
            "type Holder[T any] struct{ v T }\n\n"
            "func (h *Holder[T]) Get() T { return h.v }\n\n"
            "func Identity[T any](v T) T { return v }\n\n"
            "func Wrap[T any](v T) *Box { return &Box{} }\n",
            "m/use.go": (
                "package m\n\n"
                "func viaFunction() int { return Identity(Other{}).Bump() }\n\n"
                "func viaMethod() int { return (&Holder[Other]{}).Get().Bump() }\n\n"
                "func viaConcrete() int { return Wrap(Other{}).Bump() }\n"
            ),
            "m/gen.go": (
                "package m\n\n"
                "type Gen[X any] struct{}\n\n"
                "func (g *Gen[X]) Bump() int { return 1 }\n\n"
                "func NewGen() *Gen[int] { return &Gen[int]{} }\n\n"
                "func generic() int { return NewGen().Bump() }\n"
            ),
        },
    )
    for caller in ("proj.m.use.viaFunction", "proj.m.use.viaMethod"):
        assert "proj.m.box.T.Bump" not in _calls(store, caller), caller
    assert _calls(store, "proj.m.use.viaConcrete").get("proj.m.box.Box.Bump") == EXACT
    assert _calls(store, "proj.m.gen.generic").get("proj.m.gen.Gen.Bump") == EXACT


# A `_test.go` file is compiled only under `go test`, and a `package m_test`
# file is another package: neither declares anything a production file sees.

TEST_SIBLING_GO = (
    "package m\n\n"
    "type Other2 struct{}\n\n"
    "func (o *Other2) Bump() int { return 4 }\n\n"
    "func NewBox() *Other2 { return &Other2{} }\n"
)


def test_a_test_file_namesake_does_not_hide_the_production_function(
    tmp_path: Path,
) -> None:
    # Production sees production NewBox past `_test.go` namesake.
    prod_store = _project(
        tmp_path / "prod",
        {
            "m/box.go": BOX_GO,
            "m/box_test.go": TEST_SIBLING_GO,
            "m/use.go": "package m\n\nfunc prod() int { return NewBox().Bump() }\n",
        },
    )
    prod = _calls(prod_store, "proj.m.use.prod")
    assert prod.get("proj.m.box.Box.Bump") == EXACT, prod
    assert "proj.m.box_test.Other2.Bump" not in prod, prod

    # Internal test binds production NewBox; external test binds its own NewBox.
    caller_store = _project(
        tmp_path / "callers",
        {
            "m/box.go": BOX_GO,
            "m/box_test.go": (
                "package m\n\nfunc TestChain() int { return NewBox().Bump() }\n"
            ),
            "m/ext_test.go": (
                "package m_test\n\n"
                "type Ext struct{}\n\n"
                "func (e *Ext) Bump() int { return 5 }\n\n"
                "func NewBox() *Ext { return &Ext{} }\n\n"
                "func TestExt() int { return NewBox().Bump() }\n"
            ),
        },
    )
    assert (
        _calls(caller_store, "proj.m.box_test.TestChain").get("proj.m.box.Box.Bump")
        == EXACT
    )
    external = _calls(caller_store, "proj.m.ext_test.TestExt")
    assert external.get("proj.m.ext_test.Ext.Bump") == EXACT, external
    assert "proj.m.box.Box.Bump" not in external, external

    # External test importing its package (named and dot-imported).
    imp_store = _project(
        tmp_path / "ext_imp",
        {
            "m/box.go": BOX_GO,
            "m/ext_test.go": (
                'package m_test\n\nimport "proj/m"\n\n'
                "func TestExt() int { return m.NewBox().Bump() }\n"
            ),
            "m/dot_test.go": (
                'package m_test\n\nimport . "proj/m"\n\n'
                "func TestDot() int { return NewBox().With(1).Bump() }\n"
            ),
        },
    )
    assert (
        _calls(imp_store, "proj.m.ext_test.TestExt").get("proj.m.box.Box.Bump") == EXACT
    )
    dotted = _calls(imp_store, "proj.m.dot_test.TestDot")
    assert dotted.get("proj.m.box.Box.With") == EXACT, dotted
    assert dotted.get("proj.m.box.Box.Bump") == EXACT, dotted


def test_build_variants_returning_one_struct_still_bind(tmp_path: Path) -> None:
    # `//go:build` variants each declare NewBox; they agree on the result.
    store = _project(
        tmp_path,
        {
            "m/box.go": BOX_GO.replace("func NewBox() *Box { return &Box{} }\n\n", ""),
            "m/new_linux.go": (
                "//go:build linux\n\npackage m\n\n"
                "func NewBox() *Box { return &Box{} }\n"
            ),
            "m/new_other.go": (
                "//go:build !linux\n\npackage m\n\n"
                "func NewBox() *Box { return new(Box) }\n"
            ),
            "m/use.go": "package m\n\nfunc variants() int { return NewBox().Bump() }\n",
        },
    )
    calls = _calls(store, "proj.m.use.variants")
    assert calls.get("proj.m.box.Box.Bump") == EXACT, calls


def test_a_locally_bound_root_types_nothing_from_the_package_function(
    tmp_path: Path,
) -> None:
    # Local/parameter shadowing package function, out-of-scope block, and local
    # shadowing an imported package name.
    store = _project(
        tmp_path / "shadow",
        {
            "box/box.go": (
                "package box\n\ntype Box struct{}\n\n"
                "func (b *Box) Bump() int { return 1 }\n\n"
                "func New() *Box { return &Box{} }\n"
            ),
            "m/box.go": BOX_GO,
            "m/use.go": (
                'package m\n\nimport "proj/box"\n\n'
                "type Maker struct{}\n\n"
                "func (k *Maker) New() *Other { return &Other{} }\n\n"
                "var _ = box.New\n\n"
                "func viaClosure() int {\n"
                "\tNewBox := func() *Other { return &Other{} }\n"
                "\treturn NewBox().Bump()\n"
                "}\n\n"
                "func viaParam(NewBox func() *Other) int { return NewBox().Bump() }\n\n"
                "func outOfScope(ok bool) int {\n"
                "\tif ok {\n"
                "\t\tNewBox := func() *Other { return &Other{} }\n"
                "\t\t_ = NewBox\n"
                "\t}\n"
                "\treturn NewBox().Bump()\n"
                "}\n\n"
                "func viaLocal(box *Maker) int { return box.New().Bump() }\n"
            ),
        },
    )
    for caller in ("proj.m.use.viaClosure", "proj.m.use.viaParam"):
        assert "proj.m.box.Box.Bump" not in _calls(store, caller), caller
    assert _calls(store, "proj.m.use.outOfScope").get("proj.m.box.Box.Bump") == EXACT
    via_local = _calls(store, "proj.m.use.viaLocal")
    assert "proj.box.box.Box.Bump" not in via_local, via_local
    assert via_local.get("proj.m.box.Other.Bump") == EXACT, via_local


@pytest.mark.parametrize("frontend", [cs.GoFrontend.TREESITTER, cs.GoFrontend.GOTYPES])
def test_imported_results_in_production_and_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frontend: cs.GoFrontend
) -> None:
    if frontend == cs.GoFrontend.GOTYPES:
        needs_go_type_checker()
    monkeypatch.setattr(settings, "GO_FRONTEND", frontend)
    body = """
    f, _ := os.CreateTemp("", "x")
    f.Close()
    r := bufio.NewReader(f)
    r.Reset(f)
    b := util.NewBuilder()
    b.Add()
"""
    store = _project(
        tmp_path,
        {
            "strutil/build.go": """package strutil
type Builder struct{}
func NewBuilder() *Builder { return &Builder{} }
func (*Builder) Add() {}
""",
            "app/app.go": f"""package app
import ("bufio"; "os"; util "proj/strutil")
type Renderer struct{{}}
func (Renderer) Close() {{}}
func (Renderer) Reset() {{}}
func (Renderer) Add() {{}}
func Use() {{{body}}}
""",
            "app/app_test.go": f"""package app
import ("bufio"; "os"; "testing"; util "proj/strutil")
func TestFile(t *testing.T) {{{body}}}
""",
        },
    )
    for caller in ("proj.app.app.Use", "proj.app.app_test.TestFile"):
        assert _calls(store, caller) == {
            "proj.strutil.build.NewBuilder": EXACT,
            "proj.strutil.build.Builder.Add": EXACT,
        }


def test_result_qualifier_belongs_to_declaring_file(tmp_path: Path) -> None:
    store = _project(
        tmp_path,
        {
            "model/item.go": """package model
type Item struct{}
func (Item) Add() {}
""",
            "factory/type.go": "package factory\ntype Factory struct{}\n",
            "factory/new.go": """package factory
import m "proj/model"
func New() (*m.Item, error) { return &m.Item{}, nil }
func (Factory) Make() *m.Item { return &m.Item{} }
""",
            "app/app.go": """package app
import m "proj/factory"
type Item struct{}
func (Item) Add() {}
func Use() { b, _ := m.New(); b.Add() }
func ViaMethod(f m.Factory) { v := f.Make(); v.Add() }
""",
        },
    )
    for caller in ("Use", "ViaMethod"):
        calls = _calls(store, f"proj.app.app.{caller}")
        assert calls.get("proj.model.item.Item.Add") == EXACT, calls
        assert "proj.app.app.Item.Add" not in calls


def test_package_result_cannot_leak_across_blocks(tmp_path: Path) -> None:
    store = _project(
        tmp_path,
        {
            "app/app.go": """package app
import files "os"
type Renderer struct{}
func (Renderer) Close() {}
func Use(f Renderer) {
    { f, _ := files.Open("x"); f.Close() }
    f.Close()
}
""",
        },
    )
    sites = [
        props[cs.KEY_LINE]
        for (_, src, rel, _, dst, _), props in store.edge_props.items()
        if src == "proj.app.app.Use"
        and rel == cs.RelationshipType.CALLS
        and dst == "proj.app.app.Renderer.Close"
    ]
    assert sites == [7]


# Each build's `Make` spells its result by its own file's imports.
VARIANT_RESULTS = {
    "go.mod": "module proj\n\ngo 1.22\n",
    "a/a.go": "package a\ntype Item struct{}\nfunc (*Item) Add() {}\n",
    "b/b.go": "package b\ntype Item struct{}\nfunc (*Item) Add() {}\n",
    "f/f.go": """package f
type Factory struct{}
func same(f Factory) { v := f.Make(); v.Add() }
func split(f Factory) { v := f.Split(); v.Add() }
""",
    "f/make_linux.go": """package f
import model "proj/a"
func (Factory) Make() *model.Item { return nil }
func (Factory) Split() *model.Item { return nil }
""",
    "f/make_windows.go": """package f
import (
    other "proj/a"
    model "proj/b"
)
func (Factory) Make() *other.Item { return nil }
func (Factory) Split() *model.Item { return nil }
""",
}


def test_each_build_reads_its_methods_result_with_its_own_imports(
    tmp_path: Path,
) -> None:
    store = _project(tmp_path, VARIANT_RESULTS)
    same = _calls(store, "proj.f.f.same")
    assert same.get("proj.a.a.Item.Add") == EXACT, same
    assert "proj.b.b.Item.Add" not in same, same
    split = _calls(store, "proj.f.f.split")
    assert EXACT not in {
        split.get("proj.a.a.Item.Add"),
        split.get("proj.b.b.Item.Add"),
    }, split


def test_a_result_declared_many_times_is_looked_up_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # N files that each declare `New() q.X`, N that each declare `X` and N
    # callers of `New` made N * N * N checks of a declaration.
    files = {}
    for n in range(12):
        files[f"a/new{n}.go"] = (
            f'package a\nimport q "proj/b"\nfunc New() q.X {{ return q.X{{}} }}\n'
            f"func use{n}() {{ v := New(); v.Add() }}\n"
        )
        files[f"b/x{n}.go"] = "package b\ntype X struct{}\n"
    asked: list[str] = []
    find = FunctionRegistryTrie.find_ending_with

    def counted(self: FunctionRegistryTrie, suffix: str) -> list[str]:
        asked.append(suffix)
        return find(self, suffix)

    monkeypatch.setattr(FunctionRegistryTrie, "find_ending_with", counted)
    _project(tmp_path, files)
    assert asked.count("X") <= 2, asked.count("X")
