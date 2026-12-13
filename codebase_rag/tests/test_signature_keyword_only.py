"""A bare star separates keyword-only parameters without changing old callers."""

from pathlib import Path

import pytest

from codebase_rag.editing.signature import change_signature
from codebase_rag.editing.signature_spec import SignatureRefused
from codebase_rag.editing.transaction import undo_transaction
from codebase_rag.graph_query import QueryFn
from codebase_rag.tests.change_signature_support import (
    FIXTURE,
    HELPER,
    PROJECT,
    _index,
    _project,
    _read,
    _smoke,
    indexed_fixture,
)
from evals.cgr_graph import _StatefulIngestor


def _query(store: _StatefulIngestor) -> QueryFn:
    return lambda query, params: store.fetch_all(
        query, dict(params) if params is not None else None
    )


def test_required_keyword_only_is_applied_and_undone_in_one_edit(
    temp_repo: Path,
) -> None:
    root, store, updater = indexed_fixture(temp_repo)
    refreshed: list[tuple[str, ...]] = []

    def reingest(paths):
        refreshed.append(tuple(paths))
        return updater.reingest(paths)

    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["a", "b", "*", "pad: str"],
        {"pad": '=" "'},
        reingest=reingest,
    )
    assert report.applied, report
    assert report.verdict is not None and report.verdict.ok, report
    assert report.new_params == ("a", "b", "pad")
    assert len(refreshed) == 1
    assert set(refreshed[0]) == {"pkg/app.py", "pkg/util.py"}
    assert "b: str = 'x', *, pad: str" in _read(root, "pkg/util.py")
    assert "helper(3, 'z', pad=\" \")" in _read(root, "pkg/app.py")
    _smoke(
        root,
        "from pkg.app import run, run_kw, run_both\n"
        "assert (run(), run_kw(), run_both()) == ('xx', 'yy', 'zzz')\n",
    )
    assert undo_transaction(root, report.transaction_id).applied
    assert all(_read(root, p) == s for p, s in FIXTURE.items())


def test_existing_keyword_only_parameters_stay_keyword_only(temp_repo: Path) -> None:
    fixture = FIXTURE | {
        "pkg/util.py": "def helper(a: int, b: str = 'x', *, mode: int = 0) -> str:\n    return b * a\n",
    }
    root = _project(temp_repo, fixture)
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["a", "b", "mode", "pad: str"],
        {"pad": '=" "'},
        reingest=updater.reingest,
    )
    assert report.applied and report.verdict is not None and report.verdict.ok, report
    assert "*, mode: int = 0, pad: str" in _read(root, "pkg/util.py")
    app = _read(root, "pkg/app.py")
    assert 'helper(2, pad=" ")' in app
    assert "helper(3, 'z', pad=\" \")" in app


@pytest.mark.parametrize("new", [["a", "b", "*"], ["a", "*", "*", "b"]])
def test_invalid_separator_does_not_write(temp_repo: Path, new: list[str]) -> None:
    root, store, _ = indexed_fixture(temp_repo)
    with pytest.raises(SignatureRefused):
        change_signature(root, _query(store), PROJECT, HELPER, new)
    assert all(_read(root, p) == s for p, s in FIXTURE.items())


def test_body_change_is_part_of_the_same_verified_transaction(temp_repo: Path) -> None:
    root, store, updater = indexed_fixture(temp_repo)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["a", "b", "*", "pad: str"],
        {"pad": '=""'},
        reingest=updater.reingest,
        body_replacements={"return b * a": "return b * a + pad"},
    )
    assert report.applied and report.verdict is not None and report.verdict.ok, report
    assert "helper(3, 'z', pad=\"\")" in _read(root, "pkg/app.py")
    _smoke(
        root,
        "from pkg.app import run; from pkg.util import helper\n"
        "assert run() == 'xx' and helper(2, 'y', pad='!') == 'yy!'",
    )
    assert undo_transaction(root, report.transaction_id).applied
    assert all(_read(root, p) == s for p, s in FIXTURE.items())


def test_body_change_cannot_match_the_header(temp_repo: Path) -> None:
    root, store, _ = indexed_fixture(temp_repo)
    with pytest.raises(SignatureRefused, match="once in the function body"):
        change_signature(
            root,
            _query(store),
            PROJECT,
            HELPER,
            ["a", "b"],
            body_replacements={"def helper": "def wrong"},
        )
    assert all(_read(root, p) == s for p, s in FIXTURE.items())


def test_keyword_only_unmapped_caller_refuses_before_any_write(temp_repo: Path) -> None:
    fixture = FIXTURE | {
        "pkg/app.py": "from pkg.util import helper\n\ndef run():\n    return helper(*(2,))\n",
    }
    root = _project(temp_repo, fixture)
    store, _ = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["a", "b", "*", "pad: str"],
        {"pad": '=""'},
    )
    assert not report.applied and report.unmapped, report
    assert all(_read(root, p) == s for p, s in fixture.items())


def test_src_layout_named_reexport_is_not_a_heuristic_call(temp_repo: Path) -> None:
    root = _project(
        temp_repo,
        {
            "src/demo/__init__.py": "",
            "src/demo/api/__init__.py": "from .detail import helper\n__all__ = ['helper']\n",
            "src/demo/api/detail.py": "def helper(x):\n    return x\n",
            "src/demo/consumer.py": (
                "from demo.api import helper as public_helper\n"
                "def result():\n    return public_helper(2)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.src.demo.api.detail.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None and report.verdict.ok, report
    assert not report.unmapped
    assert "public_helper(2, pad=0)" in _read(root, "src/demo/consumer.py")
    assert len([site for site in report.sites if site.kind == "call"]) == 1
