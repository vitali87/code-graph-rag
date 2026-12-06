"""End-to-end and edge-case tests for `change_signature` on Go (#1908)."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.editing.signature import change_signature
from codebase_rag.editing.signature_spec import SignatureRefused
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "siggo"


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


def test_go_reorders_grouped_params_and_adds_literal_with_contract(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "pkg/math.go": (
                "package pkg\n\nfunc Add(a, b int) int {\n\treturn a + b\n}\n"
            ),
            "pkg/use.go": (
                "package pkg\n\nfunc Use(x int) int {\n\treturn Add(x, 2)\n}\n"
            ),
        },
    )
    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.math.Add",
        ["b", "scale int", "a"],
        {"scale": "=10"},
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None and report.verdict.ok
    assert "func Add(b int, scale int, a int) int {" in (
        root / "pkg/math.go"
    ).read_text(encoding="utf-8")
    assert "return Add(2, 10, x)" in (root / "pkg/use.go").read_text(encoding="utf-8")


def test_go_method_keeps_receiver_and_ignores_field_selector_for_dropped_param(
    temp_repo: Path,
) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "pkg/svc.go": (
                "package pkg\n\n"
                "type Svc struct{ unused int }\n\n"
                "func (s *Svc) Run(x int, unused int) int {\n"
                "\treturn x + s.unused\n"
                "}\n\n"
                "func Call(s *Svc) int {\n"
                "\treturn s.Run(5, 9)\n"
                "}\n"
            ),
        },
    )
    # `s.unused` is a field_identifier, NOT a read of parameter `unused`.
    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.svc.Svc.Run",
        ["x", "tag string"],
        {"tag": '="ok"'},
    )
    assert report.applied, report.message
    text = (root / "pkg/svc.go").read_text(encoding="utf-8")
    assert "func (s *Svc) Run(x int, tag string) int {" in text
    assert 'return s.Run(5, "ok")' in text


def test_go_refuses_variadic_receiver_shadow_and_bad_literal(temp_repo: Path) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "pkg/edge.go": (
                "package pkg\n\n"
                "type S struct{}\n"
                "func (s *S) Work(a int) (res int) {\n"
                "\treturn a\n"
                "}\n"
                "func Variadic(xs ...int) int {\n"
                "\treturn len(xs)\n"
                "}\n"
            ),
        },
    )
    with pytest.raises(SignatureRefused, match="receiver"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.edge.S.Work",
            ["a", "s int"],
            {"s": "=1"},
        )
    with pytest.raises(SignatureRefused, match="named result"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.edge.S.Work",
            ["a", "res int"],
            {"res": "=1"},
        )
    with pytest.raises(SignatureRefused, match="not a plain parameter"):
        change_signature(
            root, store.fetch_all, PROJECT, f"{PROJECT}.pkg.edge.Variadic", ["xs []int"]
        )
    with pytest.raises(SignatureRefused, match="not one Go expression"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.edge.S.Work",
            ["a", "b int"],
            {"b": "=1, 2"},
        )


def test_go_refuses_type_shadowing_and_guessed_interface_without_opt_in(
    temp_repo: Path,
) -> None:
    from codebase_rag import constants as cs

    root, store, _updater = _index(
        temp_repo,
        {
            "pkg/types.go": (
                "package pkg\n\n"
                "type Item struct{}\n\n"
                "func Make() int {\n"
                "\tvar value Item\n"
                "\t_ = value\n"
                "\treturn 1\n"
                "}\n\n"
                "type Runner interface {\n"
                "\tGo(a int) string\n"
                "}\n\n"
                "type Worker struct{}\n\n"
                "func (w *Worker) Go(a int) int {\n"
                "\treturn a\n"
                "}\n"
            ),
        },
    )
    # Adding `Item int` would hide `type Item` in the body.
    with pytest.raises(SignatureRefused, match="already used"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.types.Make",
            ["Item int"],
            {"Item": "=1"},
        )

    # Simulate a guessed OVERRIDES edge to an unrelated interface method.
    worker_qn = f"{PROJECT}.pkg.types.Worker.Go"
    iface_qn = f"{PROJECT}.pkg.types.Runner.Go"
    store.ensure_relationship_batch(
        ("Method", cs.KEY_QUALIFIED_NAME, worker_qn),
        "OVERRIDES",
        ("Method", cs.KEY_QUALIFIED_NAME, iface_qn),
        {cs.KEY_RESOLUTION: cs.EdgeResolution.HEURISTIC.value},
    )

    with pytest.raises(SignatureRefused, match="allow_heuristic"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            worker_qn,
            ["a", "b int"],
            {"b": "=2"},
            allow_heuristic=False,
        )
    allowed = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        worker_qn,
        ["a", "b int"],
        {"b": "=2"},
        allow_heuristic=True,
    )
    assert allowed.applied, allowed.message
