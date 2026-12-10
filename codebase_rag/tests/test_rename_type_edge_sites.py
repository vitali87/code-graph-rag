"""Issue #2651: rewrite sites on INHERITS, IMPLEMENTS, ACCEPTS and RETURNS edges.

Without site properties on base-class and annotation edges, `rename` refused
nearly every class in typed code (`6 structural edge(s) carry no rewrite site`).
Recording `(line, col, end_line, end_col)` on those edges lets `rename` rewrite
base lists, `implements` clauses, parameter annotations, return annotations,
repeated occurrences in a single signature, unions/subscripts, qualified names,
and forward-reference strings while leaving aliased annotations and Go implicit
interface implementations intact.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.graph_query import QueryFn
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyValue, ResultRow
from evals.cgr_graph import _StatefulIngestor


def _index_repo(
    root: Path, files: dict[str, str], project: str = "proj"
) -> _StatefulIngestor:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
    ).run(force=True)
    return store


def _as_query_fn(store: _StatefulIngestor) -> QueryFn:
    def _fetch(
        query: str, params: Mapping[str, PropertyValue] | None = None
    ) -> list[ResultRow]:
        return store.fetch_all(query, dict(params) if params is not None else None)

    return _fetch


class TestPythonClassRenameWithTypeEdgeSites:
    def test_renames_class_across_inherits_accepts_returns_and_imports(
        self, temp_repo: Path
    ) -> None:
        files = {
            "pkg/__init__.py": "from .models import Store\n\n__all__ = ['Store']\n",
            "pkg/models.py": (
                "class Store:\n    pass\n\nclass SpecialStore(Store):\n    pass\n"
            ),
            "app.py": (
                "from typing import Optional\n"
                "from pkg.models import Store\n\n"
                "def build() -> Store:\n"
                "    return Store()\n\n"
                "def typed(s: Store) -> None:\n"
                "    pass\n\n"
                "def opt(s: Optional[Store]) -> Store | None:\n"
                "    return s\n\n"
                "def pair(a: Store, b: Store) -> tuple[Store, Store]:\n"
                "    return a, b\n\n"
                'def fwd(s: "Store") -> "Store":\n'
                "    return s\n"
            ),
            "aliased.py": (
                "from pkg.models import Store as S2\n\n"
                "def keep_alias(s: S2) -> S2:\n"
                "    return s\n"
            ),
            "qualified.py": (
                "import pkg.models as m\n\n"
                "def use_mod(s: m.Store) -> m.Store:\n"
                "    return s\n"
            ),
        }
        store = _index_repo(temp_repo, files)
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.pkg.models.Store",
            "Repository",
            dry_run=False,
        )
        assert report.applied

        models_text = (temp_repo / "pkg" / "models.py").read_text(encoding="utf-8")
        assert "class Repository:" in models_text
        assert "class SpecialStore(Repository):" in models_text
        assert "Store" not in models_text.replace("SpecialStore", "")

        init_text = (temp_repo / "pkg" / "__init__.py").read_text(encoding="utf-8")
        assert "from .models import Repository" in init_text
        assert "__all__ = ['Repository']" in init_text

        app_text = (temp_repo / "app.py").read_text(encoding="utf-8")
        assert "from pkg.models import Repository" in app_text
        assert "def build() -> Repository:" in app_text
        assert "return Repository()" in app_text
        assert "def typed(s: Repository) -> None:" in app_text
        assert "def opt(s: Optional[Repository]) -> Repository | None:" in app_text
        assert (
            "def pair(a: Repository, b: Repository) -> tuple[Repository, Repository]:"
            in app_text
        )
        assert 'def fwd(s: "Repository") -> "Repository":' in app_text

        # Aliased import rewrites the import target but leaves alias `S2` intact.
        aliased_text = (temp_repo / "aliased.py").read_text(encoding="utf-8")
        assert "from pkg.models import Repository as S2" in aliased_text
        assert "def keep_alias(s: S2) -> S2:" in aliased_text

        # Qualified attribute annotation rewrites only the rightmost identifier.
        qualified_text = (temp_repo / "qualified.py").read_text(encoding="utf-8")
        assert "def use_mod(s: m.Repository) -> m.Repository:" in qualified_text

    def test_multiline_annotation_and_generic_base_record_exact_sites(
        self, temp_repo: Path
    ) -> None:
        files = {
            "types_.py": (
                "from typing import Generic, TypeVar, Union\n\n"
                "T = TypeVar('T')\n\n"
                "class Box(Generic[T]):\n"
                "    pass\n\n"
                "class IntBox(Box[int]):\n"
                "    pass\n\n"
                "def wrap(\n"
                "    x: Union[\n"
                "        Box,\n"
                "        None,\n"
                "    ],\n"
                ") -> Box:\n"
                "    return x\n"
            )
        }
        store = _index_repo(temp_repo, files)
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.types_.Box",
            "Crate",
            dry_run=False,
        )
        assert report.applied
        text = (temp_repo / "types_.py").read_text(encoding="utf-8")
        assert "class Crate(Generic[T]):" in text
        assert "class IntBox(Crate[int]):" in text
        assert "        Crate,\n" in text
        assert ") -> Crate:" in text

    def test_siteless_structural_edge_still_refuses_even_with_allow_heuristic(
        self, temp_repo: Path
    ) -> None:
        files = {
            "m.py": "class Base:\n    pass\n\nclass Sub(Base):\n    pass\n",
        }
        store = _index_repo(temp_repo, files)
        # Drop site properties from the INHERITS edge to simulate a siteless edge.
        for key, props in list(store.edge_props.items()):
            if key[2] == cs.RelationshipType.INHERITS.value:
                for site_key in (
                    cs.KEY_LINE,
                    cs.KEY_COL,
                    cs.KEY_END_LINE,
                    cs.KEY_END_COL,
                ):
                    props.pop(site_key, None)

        query_fn = _as_query_fn(store)
        with pytest.raises(RenameRefused) as exc_info:
            rename(
                temp_repo,
                query_fn,
                "proj",
                "proj.m.Base",
                "Root",
                allow_heuristic=True,
            )
        assert "structural edge" in str(exc_info.value)


class TestMultiLanguageTypeEdgeSites:
    def test_typescript_interface_and_class_rename_rewrites_implements_extends_and_annotations(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.TS not in parsers:
            pytest.skip("TypeScript parser not available")
        files = {
            "shapes.ts": (
                "export interface Shape {\n"
                "  area(): number;\n"
                "}\n\n"
                "export class Circle implements Shape {\n"
                "  area(): number { return 1; }\n"
                "}\n\n"
                "export class Dot extends Circle {}\n"
            ),
            "use.ts": (
                'import { Shape } from "./shapes";\n\n'
                "export function identity(s: Shape): Shape {\n"
                "  return s;\n"
                "}\n"
            ),
        }
        store = _index_repo(temp_repo, files)
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.shapes.Shape",
            "Figure",
            dry_run=False,
        )
        assert report.applied
        shapes_text = (temp_repo / "shapes.ts").read_text(encoding="utf-8")
        assert "export interface Figure {" in shapes_text
        assert "export class Circle implements Figure {" in shapes_text
        use_text = (temp_repo / "use.ts").read_text(encoding="utf-8")
        assert 'import { Figure } from "./shapes";' in use_text
        assert "export function identity(s: Figure): Figure {" in use_text

    def test_go_implicit_implements_does_not_block_interface_rename(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.GO not in parsers:
            pytest.skip("Go parser not available")
        files = {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "reader.go": (
                "package app\n\n"
                "type Reader interface {\n"
                "\tRead() int\n"
                "}\n\n"
                "type File struct{}\n\n"
                "func (f File) Read() int { return 1 }\n\n"
                "func Pass(r Reader) Reader { return r }\n"
            ),
        }
        store = _index_repo(temp_repo, files)
        # Verify Go implicit IMPLEMENTS exists in the graph.
        assert any(
            edge[2] == cs.RelationshipType.IMPLEMENTS.value
            and str(edge[4]).endswith(".Reader")
            for edge in store.edges
        )
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.reader.Reader",
            "Source",
            dry_run=False,
        )
        assert report.applied
        text = (temp_repo / "reader.go").read_text(encoding="utf-8")
        assert "type Source interface {" in text
        assert "func Pass(r Source) Source { return r }" in text

    def test_rust_trait_rename_rewrites_same_file_and_cross_file_impl_blocks(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.RUST not in parsers:
            pytest.skip("Rust parser not available")
        files = {
            "src/lib.rs": "pub mod traits;\npub mod impls;\n",
            "src/traits.rs": (
                "pub trait Runner {\n"
                "    fn run(&self);\n"
                "}\n\n"
                "pub struct Local;\n\n"
                "impl Runner for Local {\n"
                "    fn run(&self) {}\n"
                "}\n"
            ),
            "src/impls.rs": (
                "use crate::traits::Runner;\n\n"
                "pub struct Remote;\n\n"
                "impl Runner for Remote {\n"
                "    fn run(&self) {}\n"
                "}\n"
            ),
        }
        store = _index_repo(temp_repo, files)
        # Both IMPLEMENTS edges carry exact site spans.
        impl_edges = [
            (edge, props)
            for edge, props in store.edge_props.items()
            if edge[2] == cs.RelationshipType.IMPLEMENTS.value
            and str(edge[4]).endswith(".Runner")
        ]
        assert len(impl_edges) == 2
        for _edge, props in impl_edges:
            assert isinstance(props.get(cs.KEY_LINE), int)
            assert isinstance(props.get(cs.KEY_COL), int)

        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.src.traits.Runner",
            "Executor",
            dry_run=False,
        )
        assert report.applied
        traits_text = (temp_repo / "src" / "traits.rs").read_text(encoding="utf-8")
        assert "pub trait Executor {" in traits_text
        assert "impl Executor for Local {" in traits_text
        impls_text = (temp_repo / "src" / "impls.rs").read_text(encoding="utf-8")
        assert "use crate::traits::Executor;" in impls_text
        assert "impl Executor for Remote {" in impls_text

    def test_rust_qualified_trait_path_and_supertrait_rename(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.RUST not in parsers:
            pytest.skip("Rust parser not available")
        files = {
            "src/lib.rs": "pub mod traits;\npub mod wire;\n",
            "src/traits.rs": (
                "pub trait Runner {\n"
                "    fn run(&self);\n"
                "}\n\n"
                "pub trait FastRunner: Runner {}\n"
            ),
            "src/wire.rs": (
                "pub struct Job;\n\n"
                "impl crate::traits::Runner for Job {\n"
                "    fn run(&self) {}\n"
                "}\n"
            ),
        }
        store = _index_repo(temp_repo, files)
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.src.traits.Runner",
            "Executor",
            dry_run=False,
        )
        assert report.applied
        assert "pub trait FastRunner: Executor {}" in (
            temp_repo / "src" / "traits.rs"
        ).read_text(encoding="utf-8")
        assert "impl crate::traits::Executor for Job {" in (
            temp_repo / "src" / "wire.rs"
        ).read_text(encoding="utf-8")

    def test_python_literal_and_annotated_metadata_strings_are_not_renamed(
        self, temp_repo: Path
    ) -> None:
        files = {
            "store.py": (
                "from typing import Annotated, Literal\n\n"
                "class Store:\n"
                "    pass\n\n"
                'def mode(kind: Literal["Store"], tag: Annotated[int, "Store"]) -> "Store":\n'
                "    return Store()\n\n"
                'def wrapped(item: Annotated["Store", "Store"]) -> Annotated[Store, "Store"]:\n'
                "    return item\n"
            ),
        }
        store = _index_repo(temp_repo, files)
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.store.Store",
            "Repository",
            dry_run=False,
        )
        assert report.applied
        text = (temp_repo / "store.py").read_text(encoding="utf-8")
        assert "class Repository:" in text
        assert 'Literal["Store"]' in text
        assert 'Annotated[int, "Store"]' in text
        assert '-> "Repository":' in text
        assert 'Annotated["Repository", "Store"]' in text
        assert '-> Annotated[Repository, "Store"]:' in text

    def test_rust_lifetime_marks_do_not_hide_type_sites(self, temp_repo: Path) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.RUST not in parsers:
            pytest.skip("Rust parser not available")
        files = {
            "src/lib.rs": (
                "pub struct Store<'a> {\n"
                "    pub data: &'a str,\n"
                "}\n\n"
                "pub fn inspect<'a, 'b>(s: &'a Store<'b>) -> &'a Store<'b> {\n"
                "    s\n"
                "}\n"
            ),
        }
        store = _index_repo(temp_repo, files)
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.src.lib.Store",
            "Repository",
            dry_run=False,
        )
        assert report.applied
        text = (temp_repo / "src" / "lib.rs").read_text(encoding="utf-8")
        assert "pub struct Repository<'a>" in text
        assert (
            "pub fn inspect<'a, 'b>(s: &'a Repository<'b>) -> &'a Repository<'b>"
            in text
        )

    def test_go_struct_tags_in_anonymous_types_do_not_block_rename(
        self, temp_repo: Path
    ) -> None:
        parsers, _ = load_parsers()
        if cs.SupportedLanguage.GO not in parsers:
            pytest.skip("Go parser not available")
        files = {
            "store.go": (
                "package main\n\n"
                "type Store struct{}\n\n"
                'func Wrap(x struct { ID string `json:"Store"`; Inner *Store }) *Store {\n'
                "    return x.Inner\n"
                "}\n\n"
                'func Empty() (out struct { Data *Store `json:"Store"` }) {\n'
                "    return\n"
                "}\n"
            ),
        }
        store = _index_repo(temp_repo, files)
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.store.Store",
            "Repository",
            dry_run=False,
        )
        assert report.applied
        text = (temp_repo / "store.go").read_text(encoding="utf-8")
        assert "type Repository struct{}" in text
        assert 'ID string `json:"Store"`; Inner *Repository' in text
        assert ") *Repository {" in text
        assert 'out struct { Data *Repository `json:"Store"` }' in text

    def test_incremental_sync_does_not_duplicate_aliased_type_edges(
        self, temp_repo: Path
    ) -> None:
        from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
        from codebase_rag.services.graph_service import MemgraphIngestor

        files = {
            "matcher/__init__.py": "",
            "matcher/core.py": "class Match:\n    start = 0\n",
            "printer/__init__.py": "",
            "printer/util.py": (
                "from matcher.core import Match as Bar\n\n\n"
                "def trim(line: Bar) -> Bar:\n    return line\n"
            ),
        }
        for rel, content in files.items():
            target = temp_repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        parsers, queries = load_parsers()
        db_path = temp_repo.parent / f"{temp_repo.name}.sqlite"
        with MemgraphIngestor(
            host="",
            port=0,
            dialect=get_dialect(DIALECT_SQLITE),
            sqlite_path=str(db_path),
        ) as ingestor:
            GraphUpdater(
                ingestor=ingestor,
                repo_path=temp_repo,
                parsers=parsers,
                queries=queries,
                project_name="proj",
            ).run(force=True)
            (temp_repo / "printer" / "jsont.py").write_text(
                'class Bar:\n    text = b""\n', encoding="utf-8"
            )
            GraphUpdater(
                ingestor=ingestor,
                repo_path=temp_repo,
                parsers=parsers,
                queries=queries,
                project_name="proj",
            ).run(force=False)
            rows = ingestor.fetch_all(
                "MATCH (f:Function {name: 'trim'})-[r:RETURNS|ACCEPTS]->(t) "
                "RETURN type(r) AS rel, t.qualified_name AS target, "
                "r.line AS line, r.col AS col"
            )
        returns_rows = [row for row in rows if row["rel"] == "RETURNS"]
        accepts_rows = [row for row in rows if row["rel"] == "ACCEPTS"]
        assert len(returns_rows) == 1, returns_rows
        assert len(accepts_rows) == 1, accepts_rows
        assert returns_rows[0]["target"] == "proj.matcher.core.Match"
        assert accepts_rows[0]["target"] == "proj.matcher.core.Match"
        assert isinstance(returns_rows[0]["line"], int)
        assert isinstance(accepts_rows[0]["line"], int)

    def test_ts_and_go_declared_names_inside_annotations_are_not_renamed(
        self, temp_repo: Path
    ) -> None:
        ts_src = (
            "export class Store {\n"
            "  id = 1;\n"
            "}\n"
            "export function keyOnly(x: { Store: number }): void {}\n"
            "export function keyAndType<T>(\n"
            "  a: { Store: Store; Store(): Store },\n"
            "  b: (Store: Store) => void,\n"
            "  c: [Store: Store],\n"
            "  d: { [Store in keyof { k: 1 }]: Store },\n"
            "  g: { [Store in keyof Store]: number },\n"
            "  e: <Store>(x: Store) => Store,\n"
            "  f: T extends infer Store ? Store : Store,\n"
            "): Store {\n"
            "  return c[0];\n"
            "}\n"
        )
        store = _index_repo(temp_repo, {"store.ts": ts_src})
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.store.Store",
            "Repository",
        )
        assert report.applied, report.message
        updated = (temp_repo / "store.ts").read_text(encoding="utf-8")
        assert "export class Repository {" in updated
        assert "export function keyOnly(x: { Store: number }): void {}" in updated
        assert "a: { Store: Repository; Store(): Repository }," in updated
        assert "b: (Store: Repository) => void," in updated
        assert "c: [Store: Repository]," in updated
        assert "d: { [Store in keyof { k: 1 }]: Store }," in updated
        assert "g: { [Store in keyof Repository]: number }," in updated
        assert "e: <Store>(x: Store) => Store," in updated
        assert "f: T extends infer Store ? Store : Repository," in updated
        assert "): Repository {" in updated

    def test_go_struct_field_and_param_names_in_type_annotations_not_renamed(
        self, temp_repo: Path
    ) -> None:
        go_src = (
            "package demo\n\n"
            "type Store struct {\n"
            "\tID int\n"
            "}\n\n"
            "func Use(a struct { Store int; Item Store }, b func(Store int) Store) Store {\n"
            "\treturn a.Item\n"
            "}\n\n"
            "func NamedResult() (Store int, ok Store) {\n"
            "\tStore = 1\n"
            "\treturn Store, ok\n"
            "}\n"
        )
        store = _index_repo(temp_repo, {"store.go": go_src})
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.store.Store",
            "Repository",
        )
        assert report.applied, report.message
        updated = (temp_repo / "store.go").read_text(encoding="utf-8")
        assert "type Repository struct {" in updated
        assert (
            "func Use(a struct { Store int; Item Repository }, "
            "b func(Store int) Repository) Repository {"
        ) in updated
        assert "func NamedResult() (Store int, ok Repository) {" in updated
        assert "\tStore = 1" in updated

    def test_python_aliased_literal_and_annotated_preserve_metadata_strings(
        self, temp_repo: Path
    ) -> None:
        py_src = (
            "import typing as t\n"
            "from typing import Annotated as A, Literal as L\n\n"
            "class Store:\n"
            "    pass\n\n"
            'def use(a: L["Store"], b: t.Literal["Store"], c: A[Store, "Store"]) -> "Store":\n'
            "    return Store()\n"
        )
        store = _index_repo(temp_repo, {"app.py": py_src})
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.app.Store",
            "Repository",
        )
        assert report.applied, report.message
        updated = (temp_repo / "app.py").read_text(encoding="utf-8")
        assert (
            'def use(a: L["Store"], b: t.Literal["Store"], c: A[Repository, "Store"]) -> "Repository":'
            in updated
        )

    def test_csharp_bodyless_interface_method_and_qualified_generic_base_and_cpp_template_base(
        self, temp_repo: Path
    ) -> None:
        cs_files = {
            "Order.cs": (
                "namespace Shop {\n"
                "  public class Order {}\n"
                "  public interface IConsumer {\n"
                "    void Consume(Order value);\n"
                "  }\n"
                "}\n"
            ),
            "Bases.cs": (
                "namespace N {\n  public class Base<T> {}\n}\n"
                "namespace Other {\n  public class Base {}\n}\n"
                "namespace App {\n  public class Child : N.Base<Other.Base> {}\n}\n"
            ),
            "bases.cpp": (
                "namespace ns { template <typename T> struct Base {}; }\n"
                "namespace other { struct Base {}; }\n"
                "struct Child : ns::Base<other::Base> {};\n"
            ),
        }
        for rel, content in cs_files.items():
            (temp_repo / rel).write_text(content, encoding="utf-8")
        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        updater.run(force=True)

        # Bodyless C# interface method rename passes postcondition with reingest enabled.
        order_report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.Order.Shop.Order",
            "Purchase",
            reingest=updater.reingest,
        )
        assert order_report.applied, order_report.message
        assert order_report.verdict is not None
        assert order_report.verdict.ok
        order_src = (temp_repo / "Order.cs").read_text(encoding="utf-8")
        assert "public class Purchase {}" in order_src
        assert "void Consume(Purchase value);" in order_src

        # Qualified generic C# base N.Base<Other.Base> records N.Base's identifier column, not Other.Base.
        cs_inherits = [
            props
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if rel == cs.RelationshipType.INHERITS.value
            and src.endswith(".App.Child")
            and tgt.endswith(".N.Base")
        ]
        assert len(cs_inherits) == 1, [
            (src, tgt, props)
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if rel == cs.RelationshipType.INHERITS.value
        ]
        assert cs_inherits[0][cs.KEY_LINE] == 8
        assert cs_inherits[0][cs.KEY_COL] == len("  public class Child : N.")

        # Qualified C++ template base ns::Base<other::Base> records ns::Base's identifier, not other::Base.
        cpp_inherits = [
            props
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if rel == cs.RelationshipType.INHERITS.value
            and src.endswith(".bases.Child")
            and tgt.endswith(".ns.Base")
        ]
        assert len(cpp_inherits) == 1, [
            (src, tgt, props)
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if rel == cs.RelationshipType.INHERITS.value
        ]
        assert cpp_inherits[0][cs.KEY_LINE] == 3
        assert cpp_inherits[0][cs.KEY_COL] == len("struct Child : ns::")

    def test_csharp_global_param_and_nextjs_route_group_rename(
        self, temp_repo: Path
    ) -> None:
        files = {
            "Order.cs": (
                "namespace Shop {\n"
                "  public class Order {}\n"
                "  public interface IConsumer {\n"
                "    void Consume(global::Shop.Order value);\n"
                "  }\n"
                "}\n"
            ),
            "app/(auth)/page.ts": (
                "export abstract class Box {\n  abstract copy(value: Box): void;\n}\n"
            ),
        }
        for rel, content in files.items():
            path = temp_repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        updater.run(force=True)

        cs_report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.Order.Shop.Order",
            "Purchase",
            reingest=updater.reingest,
        )
        assert cs_report.applied, cs_report.message
        assert "void Consume(global::Shop.Purchase value);" in (
            temp_repo / "Order.cs"
        ).read_text(encoding="utf-8")

        ts_report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.app.(auth).page.Box",
            "Crate",
            reingest=updater.reingest,
        )
        assert ts_report.applied, ts_report.message
        ts_src = (temp_repo / "app" / "(auth)" / "page.ts").read_text(encoding="utf-8")
        assert "export abstract class Crate {" in ts_src
        assert "abstract copy(value: Crate): void;" in ts_src

    def test_type_param_infer_lifetime_go_group_and_python_literal_masking(
        self, temp_repo: Path
    ) -> None:
        files = {
            "ts_scopes.ts": (
                "export class Store {}\n"
                "export function identity<Store>(value: Store): Store {\n"
                "  return value;\n"
                "}\n"
                "export function ctorType(\n"
                "  a: new <Store>(x: Store) => Store,\n"
                "  b: { new <Store>(x: Store): Store },\n"
                "  c: Store,\n"
                "): void {}\n"
                "export function condInfer<T>(\n"
                "  a: T extends (string extends infer Store ? Store : never) ? Store : never,\n"
                "  b: T extends infer U extends Store ? U : never,\n"
                "): void {}\n"
            ),
            "src/lib.rs": (
                "pub struct Store;\n"
                "pub fn f<'Store, 'a>(x: &'Store str, y: &'a Store) -> &'Store str {\n"
                "    let _ = y;\n"
                "    x\n"
                "}\n"
            ),
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "grouped.go": (
                "package app\n\n"
                "type Store struct{}\n\n"
                "func Use(cb func(Repository, Store int), s Store) Store {\n"
                "\t_ = cb\n"
                "\treturn s\n"
                "}\n"
            ),
            "py_local_literal.py": (
                "from typing import Annotated, Generic, TypeVar\n\n"
                "T = TypeVar('T')\n\n"
                "class Store:\n"
                "    pass\n\n"
                "class Literal(Generic[T]):\n"
                "    pass\n\n"
                "def local_lit(x: Literal[Store]) -> Store:\n"
                "    raise NotImplementedError\n\n"
                'def meta_bracket(x: Annotated[int, "Literal["] | Store) -> Store:\n'
                "    raise NotImplementedError\n"
            ),
        }
        store = _index_repo(temp_repo, files)

        # TS: identity<Store> emits no Store sites; ctorType emits only `c: Store` (line 8);
        # condInfer emits outer conditional `Store` (line 11) and `infer` constraint `Store` (line 12).
        ts_edges = sorted(
            (src.rsplit(".", 1)[-1], rel, props.get(cs.KEY_LINE))
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if tgt == "proj.ts_scopes.Store"
            and rel
            in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        )
        assert ts_edges == [
            ("condInfer", cs.RelationshipType.ACCEPTS.value, 11),
            ("condInfer", cs.RelationshipType.ACCEPTS.value, 12),
            ("ctorType", cs.RelationshipType.ACCEPTS.value, 8),
        ], ts_edges

        # Rust: lifetime `'Store` is masked; `&'a Store` still records an ACCEPTS site.
        rs_edges = [
            (rel, props.get(cs.KEY_LINE), props.get(cs.KEY_COL))
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if src == "proj.src.lib.f"
            and tgt == "proj.src.lib.Store"
            and rel
            in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        ]
        assert rs_edges == [
            (
                cs.RelationshipType.ACCEPTS.value,
                2,
                len("pub fn f<'Store, 'a>(x: &'Store str, y: &'a "),
            )
        ], rs_edges

        # Go: `Store` inside `cb func(Repository, Store int)` is a param name, not a Store site.
        go_accepts = [
            (props.get(cs.KEY_LINE), props.get(cs.KEY_COL))
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if src == "proj.grouped.Use"
            and tgt == "proj.grouped.Store"
            and rel == cs.RelationshipType.ACCEPTS.value
        ]
        assert go_accepts == [
            (5, len("func Use(cb func(Repository, Store int), s "))
        ], go_accepts

        # Python: module-local `Literal[Store]` keeps `Store` as an ACCEPTS site, and
        # `Annotated[int, "Literal["] | Store` does not let the metadata string mask `| Store`.
        py_accepts = sorted(
            (src.rsplit(".", 1)[-1], props.get(cs.KEY_LINE))
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if tgt == "proj.py_local_literal.Store"
            and rel == cs.RelationshipType.ACCEPTS.value
        )
        assert py_accepts == [("local_lit", 11), ("meta_bracket", 14)], py_accepts

    def test_csharp_global_namespace_scoping_and_signature_rewrite(
        self, temp_repo: Path
    ) -> None:
        files = {
            "Order.cs": (
                "using Store = Other.Shop.Store;\n"
                "public class Order {}\n"
                "namespace Shop {\n"
                "  public class Order {}\n"
                "  public interface IConsumer {\n"
                "    void Consume(Shop.Order a, global::Order b, global::Shop.Order c);\n"
                "    void Missing(global::Shop.Store s, global::Store g);\n"
                "  }\n"
                "}\n"
                "namespace Other.Shop {\n"
                "  public class Store {}\n"
                "}\n"
            ),
            "GlobalWidget.cs": "public class Widget {}\n",
            "Shop/Widget.cs": (
                "namespace Shop {\n"
                "  public class Widget {}\n"
                "  public interface IWidgetConsumer {\n"
                "    void Use(global::Widget a, global::Shop.Widget b);\n"
                "  }\n"
                "}\n"
            ),
        }
        for rel, content in files.items():
            path = temp_repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        updater.run(force=True)

        # `global::Shop.Store` and `global::Store` must never bind to
        # `Other.Shop.Store` via suffix fallback or `using Store = ...`.
        missing_accepts = [
            tgt
            for (_sl, src, rel, _tl, tgt, _site) in store.edge_props
            if ".IConsumer.Missing(" in src and rel == cs.RelationshipType.ACCEPTS.value
        ]
        assert missing_accepts == [], missing_accepts

        # Renaming Shop.Order must rewrite Shop.Order and global::Shop.Order
        # while leaving global::Order untouched and passing contract verification.
        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.Order.Shop.Order",
            "Purchase",
            reingest=updater.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None
        assert report.verdict.ok
        order_src = (temp_repo / "Order.cs").read_text(encoding="utf-8")
        assert (
            "void Consume(Shop.Purchase a, global::Order b, global::Shop.Purchase c);"
            in order_src
        )

        # Directory-folded C# namespace (`Shop/Widget.cs` -> `proj.Shop.Widget.Widget`)
        # still matches `global::Shop.Widget` and leaves `global::Widget` alone.
        widget_report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.Shop.Widget.Widget",
            "Gadget",
            reingest=updater.reingest,
        )
        assert widget_report.applied, widget_report.message
        assert widget_report.verdict is not None
        assert widget_report.verdict.ok
        widget_src = (temp_repo / "Shop" / "Widget.cs").read_text(encoding="utf-8")
        assert "void Use(global::Widget a, global::Shop.Gadget b);" in widget_src

    def test_python_quoted_type_param_spaced_literal_and_ts_template_interpolation(
        self, temp_repo: Path
    ) -> None:
        files = {
            "py_edge.py": (
                "import typing as t\n\n"
                "class Store:\n"
                "    pass\n\n"
                'def identity[Store](x: "Store") -> "Store":\n'
                "    return x\n\n"
                'def spaced(x: t . Literal["Store"], y: t . Annotated[Store, "Store"]) -> Store:\n'
                "    return Store()\n"
            ),
            "ts_tmpl.ts": (
                "export class Store {}\n"
                'export function tmpl(a: `prefix-${Store}`, b: `Store-${Store}`, c: "Store"): `id-${Store}` {\n'
                "  return `id-${a}` as unknown as `id-${Store}`;\n"
                "}\n"
            ),
        }
        store = _index_repo(temp_repo, files)

        py_edges = sorted(
            (src.rsplit(".", 1)[-1], rel, props.get(cs.KEY_LINE), props.get(cs.KEY_COL))
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if tgt == "proj.py_edge.Store"
            and rel
            in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        )
        assert py_edges == [
            (
                "spaced",
                cs.RelationshipType.ACCEPTS.value,
                9,
                len('def spaced(x: t . Literal["Store"], y: t . Annotated['),
            ),
            (
                "spaced",
                cs.RelationshipType.RETURNS.value,
                9,
                len(
                    'def spaced(x: t . Literal["Store"], y: t . Annotated[Store, "Store"]) -> '
                ),
            ),
        ], py_edges

        ts_edges = sorted(
            (rel, props.get(cs.KEY_LINE), props.get(cs.KEY_COL))
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if src == "proj.ts_tmpl.tmpl"
            and tgt == "proj.ts_tmpl.Store"
            and rel
            in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        )
        assert ts_edges == [
            (
                cs.RelationshipType.ACCEPTS.value,
                2,
                len("export function tmpl(a: `prefix-${"),
            ),
            (
                cs.RelationshipType.ACCEPTS.value,
                2,
                len("export function tmpl(a: `prefix-${Store}`, b: `Store-${"),
            ),
            (
                cs.RelationshipType.RETURNS.value,
                2,
                len(
                    'export function tmpl(a: `prefix-${Store}`, b: `Store-${Store}`, c: "Store"): `id-${'
                ),
            ),
        ], ts_edges

    def test_requeued_unchanged_type_fact_recovers_sites_without_duplicates(
        self, temp_repo: Path
    ) -> None:
        (temp_repo / "models.py").write_text(
            "class Existing:\n    pass\n", encoding="utf-8"
        )
        (temp_repo / "consumer.py").write_text(
            "from models import Existing, Later\n\n"
            "def make(a: Existing, b: Later) -> Existing | Later:\n"
            "    return a\n",
            encoding="utf-8",
        )
        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        updater.run(force=True)

        # Now add `Later` in `models.py` while leaving `consumer.py` untouched
        # and run a fresh incremental sync so `consumer.py` is requeued from
        # the graph rather than re-parsed.
        (temp_repo / "models.py").write_text(
            "class Existing:\n    pass\n\nclass Later:\n    pass\n",
            encoding="utf-8",
        )
        sync_updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        sync_updater.run(force=False)

        make_edges = sorted(
            (
                rel,
                tgt,
                props.get(cs.KEY_LINE),
                props.get(cs.KEY_COL),
            )
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if src == "proj.consumer.make"
            and rel
            in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        )
        assert make_edges == [
            (
                cs.RelationshipType.ACCEPTS.value,
                "proj.models.Existing",
                3,
                len("def make(a: "),
            ),
            (
                cs.RelationshipType.ACCEPTS.value,
                "proj.models.Later",
                3,
                len("def make(a: Existing, b: "),
            ),
            (
                cs.RelationshipType.RETURNS.value,
                "proj.models.Existing",
                3,
                len("def make(a: Existing, b: Later) -> "),
            ),
            (
                cs.RelationshipType.RETURNS.value,
                "proj.models.Later",
                3,
                len("def make(a: Existing, b: Later) -> Existing | "),
            ),
        ], make_edges

        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.models.Later",
            "Delayed",
            reingest=sync_updater.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None
        assert report.verdict.ok
        updated = (temp_repo / "consumer.py").read_text(encoding="utf-8")
        assert "def make(a: Existing, b: Delayed) -> Existing | Delayed:" in updated

    def test_requeued_same_line_methods_recover_distinct_sites(
        self, temp_repo: Path
    ) -> None:
        (temp_repo / "Service.java").write_text(
            "public class Service {\n"
            "  Later a(Later x) { return x; } Later b(Later x) { return x; }\n"
            "}\n",
            encoding="utf-8",
        )
        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        updater.run(force=True)

        # Now add `Later.java` while leaving `Service.java` unchanged and run a
        # fresh incremental sync so both same-line methods are requeued.
        (temp_repo / "Later.java").write_text(
            "public class Later {}\n", encoding="utf-8"
        )
        sync_updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        sync_updater.run(force=False)

        svc_edges = sorted(
            (src, rel, props.get(cs.KEY_LINE), props.get(cs.KEY_COL))
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if tgt == "proj.Later.Later"
            and rel
            in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        )
        line2 = "  Later a(Later x) { return x; } Later b(Later x) { return x; }"
        assert svc_edges == [
            (
                "proj.Service.Service.a(Later)",
                cs.RelationshipType.ACCEPTS.value,
                2,
                line2.index("Later x)"),
            ),
            (
                "proj.Service.Service.a(Later)",
                cs.RelationshipType.RETURNS.value,
                2,
                line2.index("Later a("),
            ),
            (
                "proj.Service.Service.b(Later)",
                cs.RelationshipType.ACCEPTS.value,
                2,
                line2.rindex("Later x)"),
            ),
            (
                "proj.Service.Service.b(Later)",
                cs.RelationshipType.RETURNS.value,
                2,
                line2.index("Later b("),
            ),
        ], svc_edges

        report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.Later.Later",
            "Delayed",
            reingest=sync_updater.reingest,
        )
        assert report.applied, report.message
        assert report.verdict is not None
        assert report.verdict.ok
        assert (
            "  Delayed a(Delayed x) { return x; } Delayed b(Delayed x) { return x; }"
            in (temp_repo / "Service.java").read_text(encoding="utf-8")
        )

    def test_csharp_dotted_global_ns_mixed_overload_and_spaced_global_alias(
        self, temp_repo: Path
    ) -> None:
        files = {
            "DottedGlobal.cs": (
                "namespace global.Shop {\n"
                "  public class Ticket {}\n"
                "}\n"
                "public interface IDotted {\n"
                "  void Use(global.Shop.Ticket t);\n"
                "}\n"
            ),
            "MixedOverload.cs": (
                "public class Order {}\n"
                "public class Purchase {}\n"
                "namespace Shop {\n"
                "  public class Order {}\n"
                "}\n"
                "public interface IMixed {\n"
                "  void M(Shop.Order a, Order b); void M(Shop.Order a, Purchase b);\n"
                "  Shop.Order R(Order b);\n"
                "}\n"
            ),
            "SpacedAndArity.cs": (
                "public class Box {}\n"
                "namespace Shop {\n"
                "  public class Store {}\n"
                "}\n"
                "namespace Other.Shop {\n"
                "  public class Store {}\n"
                "}\n"
                "public interface IStoreUser {\n"
                "  void Spaced(global :: Shop . Store a);\n"
                "  void GenericMissing(global::Box<int> x);\n"
                "}\n"
            ),
        }
        for rel, content in files.items():
            (temp_repo / rel).write_text(content, encoding="utf-8")
        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        updater.run(force=True)

        # `global::Box<int>` must NOT hijack non-generic `class Box`.
        generic_missing = [
            tgt
            for (_sl, src, rel, _tl, tgt, _site) in store.edge_props
            if ".IStoreUser.GenericMissing(" in src
            and rel == cs.RelationshipType.ACCEPTS.value
        ]
        assert generic_missing == [], generic_missing

        # `global :: Shop . Store` must resolve ONLY to `Shop.Store`, not `Other.Shop.Store`.
        spaced_targets = [
            tgt
            for (_sl, src, rel, _tl, tgt, _site) in store.edge_props
            if ".IStoreUser.Spaced(" in src and rel == cs.RelationshipType.ACCEPTS.value
        ]
        assert spaced_targets == ["proj.SpacedAndArity.Shop.Store"], spaced_targets

        # Renaming `global.Shop.Ticket` must not treat `global.` as `global::`.
        dotted_report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.DottedGlobal.global.Shop.Ticket",
            "Pass",
            reingest=updater.reingest,
        )
        assert dotted_report.applied, dotted_report.message
        assert dotted_report.verdict is not None
        assert dotted_report.verdict.ok
        assert "void Use(global.Shop.Pass t);" in (
            temp_repo / "DottedGlobal.cs"
        ).read_text(encoding="utf-8")

        # Renaming `Shop.Order` must update only `Shop.Order` in `M(Shop.Order, Order)`
        # without rewriting bare `Order` or tripping the edit contract.
        mixed_report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.MixedOverload.Shop.Order",
            "Purchase",
            reingest=updater.reingest,
        )
        assert mixed_report.applied, mixed_report.message
        assert mixed_report.verdict is not None
        assert mixed_report.verdict.ok
        mixed_src = (temp_repo / "MixedOverload.cs").read_text(encoding="utf-8")
        assert (
            "void M(Shop.Purchase a, Order b); void M(Shop.Purchase a, Purchase b);"
            in mixed_src
        )
        assert "Shop.Purchase R(Order b);" in mixed_src

        # Renaming `Shop.Store` rewrites `global :: Shop . Store` cleanly.
        spaced_report = rename(
            temp_repo,
            _as_query_fn(store),
            "proj",
            "proj.SpacedAndArity.Shop.Store",
            "Vault",
            reingest=updater.reingest,
        )
        assert spaced_report.applied, spaced_report.message
        assert spaced_report.verdict is not None
        assert spaced_report.verdict.ok
        assert "void Spaced(global :: Shop . Vault a);" in (
            temp_repo / "SpacedAndArity.cs"
        ).read_text(encoding="utf-8")

    def test_incremental_sync_kind_change_and_csharp_global_partial_arity(
        self, temp_repo: Path
    ) -> None:
        (temp_repo / "store.ts").write_text(
            "export interface Store { id: number; }\n", encoding="utf-8"
        )
        (temp_repo / "consumer.ts").write_text(
            "import { Store } from './store';\n"
            "export function take(value: Store): Store {\n"
            "  return value;\n"
            "}\n",
            encoding="utf-8",
        )
        (temp_repo / "StoreA.cs").write_text(
            "namespace Shop {\n"
            "  public partial class Store {}\n"
            "  public partial class Store<T> {}\n"
            "}\n",
            encoding="utf-8",
        )
        (temp_repo / "Consumer.cs").write_text(
            "public class Consumer {\n"
            "  public (global::Shop.Store, global::Shop.Store<int>) Both(\n"
            "    global::Shop.Store a,\n"
            "    global::Shop.Store<int> b\n"
            "  ) => (a, b);\n"
            "}\n",
            encoding="utf-8",
        )
        store = _StatefulIngestor()
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        updater.run(force=True)

        # Change TS `interface Store` -> `class Store` at the same QN and add a
        # second C# partial part of generic `Shop.Store<T>` while leaving both
        # consumers untouched across a fresh incremental sync.
        (temp_repo / "store.ts").write_text(
            "export class Store { id: number = 0; }\n", encoding="utf-8"
        )
        (temp_repo / "StoreB.cs").write_text(
            "namespace Shop {\n  public partial class Store<T> {}\n}\n",
            encoding="utf-8",
        )
        sync_updater = GraphUpdater(
            ingestor=store,
            repo_path=temp_repo,
            parsers=parsers,
            queries=queries,
            project_name="proj",
        )
        sync_updater.run(force=False)

        # TS consumer must hold located ACCEPTS/RETURNS edges targeting `(Class, Store)`.
        ts_edges = sorted(
            (tl, rel, props.get(cs.KEY_LINE))
            for (_sl, src, rel, tl, tgt, _site), props in store.edge_props.items()
            if src == "proj.consumer.take"
            and tgt == "proj.store.Store"
            and rel
            in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        )
        assert ts_edges == [
            (cs.NodeLabel.CLASS.value, cs.RelationshipType.ACCEPTS.value, 2),
            (cs.NodeLabel.CLASS.value, cs.RelationshipType.RETURNS.value, 2),
        ], ts_edges

        # C# StoreB.cs partial `Store<T>` must ONLY receive edge sites from
        # `global::Shop.Store<int>` (lines 2 & 4), NOT from bare `global::Shop.Store` (line 3).
        store_b_lines = sorted(
            (rel, props.get(cs.KEY_LINE), props.get(cs.KEY_COL))
            for (_sl, src, rel, _tl, tgt, _site), props in store.edge_props.items()
            if ".Consumer.Both(" in src
            and tgt == "proj.StoreB.Shop.Store"
            and rel
            in (cs.RelationshipType.ACCEPTS.value, cs.RelationshipType.RETURNS.value)
        )
        assert store_b_lines == [
            (cs.RelationshipType.ACCEPTS.value, 4, len("    ")),
            (
                cs.RelationshipType.RETURNS.value,
                2,
                len("  public (global::Shop.Store, "),
            ),
        ], store_b_lines
