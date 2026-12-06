"""End-to-end and edge-case tests for `change_signature` on Rust (#1908)."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.editing.signature import change_signature
from codebase_rag.editing.signature_spec import SignatureRefused
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "sigrust"


def _index(
    temp_repo: Path, files: dict[str, str]
) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = temp_repo / PROJECT
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return root, store, updater


def test_rust_reorders_and_adds_param_preserving_turbofish_and_contract(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "src/lib.rs": (
                "pub fn add(a: i32, b: i32) -> i32 {\n"
                "    a + b\n"
                "}\n\n"
                "pub fn use_add(x: i32) -> i32 {\n"
                "    add(x, 2)\n"
                "}\n"
            ),
        },
    )
    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.src.lib.add",
        ["b", "scale: i32", "a"],
        {"scale": "=10"},
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    text = (root / "src/lib.rs").read_text(encoding="utf-8")
    assert "pub fn add(b: i32, scale: i32, a: i32) -> i32 {" in text
    assert "add(2, 10, x)" in text


def test_rust_method_keeps_self_receiver_and_mut_param(temp_repo: Path) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "src/svc.rs": (
                "pub struct Svc { base: i32 }\n\n"
                "impl Svc {\n"
                "    pub fn run(&mut self, mut x: i32) -> i32 {\n"
                "        x += self.base;\n"
                "        x\n"
                "    }\n"
                "}\n\n"
                "pub fn call(s: &mut Svc) -> i32 {\n"
                "    s.run(4) + Svc::run(s, 5)\n"
                "}\n"
            ),
        },
    )
    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.src.svc.Svc.run",
        ["x", "bonus: i32"],
        {"bonus": "=1"},
    )
    assert report.applied, report.message
    text = (root / "src/svc.rs").read_text(encoding="utf-8")
    assert "pub fn run(&mut self, mut x: i32, bonus: i32) -> i32 {" in text
    assert "s.run(4, 1)" in text
    # UFCS call passes receiver explicitly so it stays untouched and unmapped.
    assert "Svc::run(s, 5)" in text


def test_rust_refuses_dropped_shorthand_field_self_add_and_bad_literal(
    temp_repo: Path,
) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "src/edge.rs": (
                "pub struct Pair { pub a: i32, pub b: i32 }\n"
                "pub fn make(a: i32, b: i32) -> Pair {\n"
                "    Pair { a, b }\n"
                "}\n"
            ),
        },
    )
    with pytest.raises(SignatureRefused, match="still uses `b`"):
        change_signature(
            root, store.fetch_all, PROJECT, f"{PROJECT}.src.edge.make", ["a"]
        )
    with pytest.raises(SignatureRefused, match="`self` is reserved"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.src.edge.make",
            ["a", "b", "self: i32"],
            {"self": "=1"},
        )
    with pytest.raises(SignatureRefused, match="not one Rust expression"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.src.edge.make",
            ["a", "b", "c: i32"],
            {"c": "=1, 2"},
        )


def test_rust_catches_format_macro_captures_and_rewrites_turbofish_method_calls(
    temp_repo: Path,
) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "src/fmt_and_turbo.rs": (
                "pub fn show(x: i32, width: usize, prec: usize, unused: i32) {\n"
                '    println!("{x} {:width$.prec$}", 1.5);\n'
                "    let _ = unused;\n"
                "}\n\n"
                "pub struct Boxed;\n"
                "impl Boxed {\n"
                "    pub fn run<T>(&self, x: i32) -> i32 {\n"
                "        x\n"
                "    }\n"
                "}\n\n"
                "pub fn use_box(b: &Boxed) -> i32 {\n"
                "    b.run::<u32>(4) + Boxed::run::<u32>(b, 5)\n"
                "}\n"
            ),
        },
    )
    # Implicit format capture `println!("{x} {:width$.prec$}")` must block dropping any of them.
    with pytest.raises(SignatureRefused, match="still uses `x`"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.src.fmt_and_turbo.show",
            ["width", "prec", "unused"],
        )
    with pytest.raises(SignatureRefused, match="still uses `width`"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.src.fmt_and_turbo.show",
            ["x", "prec", "unused"],
        )
    with pytest.raises(SignatureRefused, match="still uses `prec`"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.src.fmt_and_turbo.show",
            ["x", "width", "unused"],
        )

    # Turbofish method call `b.run::<u32>(4)` rewrites cleanly; UFCS stays unmapped
    # and its shifted post-edit column passes the re-ingest postcondition contract.
    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.src.fmt_and_turbo.Boxed.run",
        ["x", "bonus: i32"],
        {"bonus": "=1"},
        reingest=_updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    assert len(report.unmapped) == 1
    text = (root / "src/fmt_and_turbo.rs").read_text(encoding="utf-8")
    assert "b.run::<u32>(4, 1)" in text
    assert "Boxed::run::<u32>(b, 5)" in text


def test_rust_refuses_const_generic_collision_and_keeps_mut_param_with_ufcs_reingest(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "src/svc.rs": (
                "pub fn sized<const N: usize>() -> usize {\n"
                "    N\n"
                "}\n\n"
                "pub fn empty_const<const N: usize>() {}\n\n"
                "pub struct Svc;\n"
                "impl Svc {\n"
                "    pub fn run(&mut self, mut x: i32) -> i32 { x }\n"
                "}\n"
                "pub fn caller(s: &mut Svc) -> i32 { s.run(4) + Svc::run(s, 4) }\n"
            ),
        },
    )
    with pytest.raises(SignatureRefused, match="already used"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.src.svc.empty_const",
            ["N: usize"],
            {"N": "=1"},
        )
    ok_added = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.src.svc.empty_const",
        ["x: usize"],
        {"x": "=1"},
        reingest=updater.reingest,
    )
    assert ok_added.applied, ok_added.message

    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.src.svc.Svc.run",
        ["x", "bonus: i32"],
        {"bonus": "=1"},
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    svc_text = (root / "src/svc.rs").read_text(encoding="utf-8")
    assert "pub fn run(&mut self, mut x: i32, bonus: i32) -> i32" in svc_text
    assert "s.run(4, 1) + Svc::run(s, 4)" in svc_text
    assert len(report.unmapped) == 1
    assert report.unmapped[0].col == svc_text.splitlines()[-1].index("Svc::run")
