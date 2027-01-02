"""A bare star separates keyword-only parameters without changing old callers."""

import ast
from pathlib import Path
from unittest.mock import patch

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
    assert report.verdict is not None, report
    assert report.verdict.ok, report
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
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "*, mode: int = 0, pad: str" in _read(root, "pkg/util.py")
    app = _read(root, "pkg/app.py")
    assert 'helper(2, pad=" ")' in app
    assert "helper(3, 'z', pad=\" \")" in app


@pytest.mark.parametrize("new", [["a", "b", "*"], ["a", "*", "*", "b"]])
def test_invalid_separator_does_not_write(temp_repo: Path, new: list[str]) -> None:
    root, store, _ = indexed_fixture(temp_repo)
    query = _query(store)
    with pytest.raises(SignatureRefused):
        change_signature(root, query, PROJECT, HELPER, new)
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
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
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
    query = _query(store)
    with pytest.raises(SignatureRefused, match="once in the function body"):
        change_signature(
            root,
            query,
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
    assert not report.applied, report
    assert report.unmapped, report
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
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert not report.unmapped
    assert "public_helper(2, pad=0)" in _read(root, "src/demo/consumer.py")
    assert len([site for site in report.sites if site.kind == "call"]) == 1


def test_folded_effectful_body_replacement_is_not_dropped_or_reordered(
    temp_repo: Path,
) -> None:
    drop_src = (
        "def record():\n    return 1\n\n"
        "def helper(a: int, b: int) -> int:\n"
        "    if a > 0:\n"
        "        return helper(0, 2)\n"
        "    return a\n"
    )
    drop_dir = temp_repo / "drop"
    drop_dir.mkdir()
    root = _project(drop_dir, {"pkg/__init__.py": "", "pkg/util.py": drop_src})
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["a"],
        reingest=updater.reingest,
        body_replacements={"2": "record()"},
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert _read(root, "pkg/util.py") == drop_src

    reorder_src = (
        "def helper(a: int, b: int) -> int:\n"
        "    if a > 0:\n"
        "        return helper(10, 20)\n"
        "    return a + b\n"
    )
    reorder_dir = temp_repo / "reorder"
    reorder_dir.mkdir()
    root2 = _project(reorder_dir, {"pkg/__init__.py": "", "pkg/util.py": reorder_src})
    store2, updater2 = _index(root2)
    report2 = change_signature(
        root2,
        _query(store2),
        PROJECT,
        HELPER,
        ["b", "*", "a"],
        reingest=updater2.reingest,
        body_replacements={"10": "print('first')", "20": "print('second')"},
    )
    assert report2.applied, report2
    assert report2.verdict is not None, report2
    assert report2.verdict.ok, report2
    assert "helper(a=print('first'), b=print('second'))" in _read(root2, "pkg/util.py")


def test_valid_nested_call_in_mapped_argument_is_applied(temp_repo: Path) -> None:
    fixture = {
        "pkg/__init__.py": "",
        "pkg/util.py": (
            "def needs_arg(x: int) -> str:\n    return str(x)\n\n"
            "def helper(a: int) -> int:\n    return a\n"
        ),
        "pkg/app.py": (
            "from pkg.util import helper, needs_arg\n\n"
            "def run() -> int:\n    return helper(1)\n"
        ),
        "pkg/unrelated.py": "def other():\n    return 42\n",
    }
    root = _project(temp_repo, fixture)
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["a", "*", "pad: str"],
        {"pad": "=needs_arg(7)"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None
    assert report.verdict.ok
    assert not report.unmapped
    expected = fixture | {
        "pkg/util.py": fixture["pkg/util.py"].replace(
            "helper(a: int)", "helper(a: int, *, pad: str)"
        ),
        "pkg/app.py": fixture["pkg/app.py"].replace(
            "helper(1)", "helper(1, pad=needs_arg(7))"
        ),
    }
    assert all(_read(root, p) == s for p, s in expected.items())
    _smoke(root, "from pkg.app import run\nassert run() == 1")
    assert undo_transaction(root, report.transaction_id).applied
    assert all(_read(root, p) == s for p, s in fixture.items())


def test_nested_call_arity_in_mapped_argument_rolls_back(temp_repo: Path) -> None:
    fixture = {
        "pkg/__init__.py": "",
        "pkg/util.py": (
            "def needs_arg(x: int) -> str:\n    return str(x)\n\n"
            "def helper(a: int) -> int:\n    return a\n"
        ),
        "pkg/app.py": (
            "from pkg.util import helper, needs_arg\n\n"
            "def run() -> int:\n    return helper(1)\n"
        ),
    }
    root = _project(temp_repo, fixture)
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["a", "*", "pad: str"],
        {"pad": "=needs_arg()"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.verdict is not None, report
    assert not report.verdict.ok, report
    assert any("too_few" in failure for failure in report.verdict.failures), report
    assert all(_read(root, p) == s for p, s in fixture.items())


def test_conditional_python_reexport_stays_ambiguous(temp_repo: Path) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/fast.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/slow.py": "def helper(x: int) -> int:\n    return x + 1\n",
            "pkg/api.py": (
                "import sys\n"
                "if sys.version_info >= (3, 12):\n"
                "    from .fast import helper\n"
                "else:\n"
                "    from .slow import helper\n"
            ),
            "pkg/app.py": (
                "from pkg.api import helper\n\ndef run() -> int:\n    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.slow.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "helper(1)" in _read(root, "pkg/app.py")


def test_python_reexport_honors_later_wildcard_over_earlier_named(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": (
                "__all__ = ['helper']\n\ndef helper(x: int) -> int:\n    return x + 1\n"
            ),
            "pkg/api.py": "from .left import helper\nfrom .right import *\n",
            "pkg/app.py": (
                "from pkg.api import helper\n\ndef run() -> int:\n    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "helper(1, pad=0)" in _read(root, "pkg/app.py")


def test_python_reexport_follows_later_import_over_earlier_def(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/right.py": "def helper(x: int) -> int:\n    return x + 1\n",
            "pkg/api.py": (
                "def helper(x: int) -> int:\n"
                "    return x\n\n"
                "from .right import helper\n"
            ),
            "pkg/facade.py": "from .api import helper\n",
            "pkg/app.py": (
                "from pkg.facade import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.api.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert "helper(1)" in _read(root, "pkg/app.py")

    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert right_report.applied, right_report
    assert "helper(1, pad=0)" in _read(root, "pkg/app.py")


def test_python_reexport_with_conditional_override_after_def_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/right.py": "def helper(x: int) -> int:\n    return x + 1\n",
            "pkg/api.py": (
                "import sys\n\n"
                "def helper(x: int) -> int:\n"
                "    return x\n\n"
                "if sys.version_info >= (3, 12):\n"
                "    from .right import helper\n"
            ),
            "pkg/facade.py": "from .api import helper\n",
            "pkg/app.py": (
                "from pkg.facade import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.api.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "helper(1)" in _read(root, "pkg/app.py")


def test_signature_receipt_keeps_affected_tests_and_rollback_tail() -> None:
    from codebase_rag.mcp.signature_receipt import signature_receipt

    long_msg = ("verifier failure " * 60) + "ROLLBACK_REFUSED: working tree modified"
    payload: dict[str, object] = {
        "qualified_name": "proj.pkg.helper",
        "applied": False,
        "undone": False,
        "transaction_id": "tx-keep-me",
        "graph_incomplete": False,
        "message": long_msg,
        "files": [f"pkg/f_{i}.py" for i in range(40)],
        "sites": [{"path": f"pkg/f_{i}.py"} for i in range(40)],
        "unmapped": [],
        "diff": "+x\n" * 5000,
        "verdict": {
            "ok": False,
            "failures": ["bad arity"],
            "affected_tests": [
                {"qualified_name": f"proj.tests.test_case_{i}", "path": "tests/t.py"}
                for i in range(12)
            ],
        },
    }
    compact = signature_receipt(payload, dry_run=False, include_details=None)
    assert compact["compact"] is True
    assert compact["transaction_id"] == "tx-keep-me"
    assert compact["undone"] is False
    msg = compact["message"]
    assert isinstance(msg, str)
    assert "ROLLBACK_REFUSED: working tree modified" in msg
    verdict = compact["verdict"]
    assert isinstance(verdict, dict)
    assert verdict["affected_test_count"] == 12
    assert len(verdict["affected_tests"]) == 10
    assert verdict["affected_tests"][0] == "proj.tests.test_case_0"


def test_python_reexport_overwritten_by_assignment_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def helper(x: int) -> int:\n    return x + 1\n",
            "pkg/facade.py": (
                "from .left import helper\n"
                "from .right import helper as replacement\n"
                "helper = replacement\n"
            ),
            "pkg/app.py": (
                "from pkg.facade import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "helper(1)" in _read(root, "pkg/app.py")


def test_python_reexport_shadowed_by_later_wildcard_assignment_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/other.py": "helper = lambda x: x + 1\n",
            "pkg/api.py": "from .left import helper\nfrom .other import *\n",
            "pkg/app.py": (
                "from pkg.api import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "helper(1)" in _read(root, "pkg/app.py")


def test_python_reexport_unaffected_by_unrelated_later_wildcard(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/other.py": "def unrelated(x: int) -> int:\n    return x + 1\n",
            "pkg/api.py": "from .left import helper\nfrom .other import *\n",
            "pkg/app.py": (
                "from pkg.api import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "helper(1, pad=0)" in _read(root, "pkg/app.py")


def test_python_reexport_shadowed_by_default_walrus_in_wildcard_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def replacement(x: int) -> int:\n    return x + 1\n",
            "pkg/other.py": (
                "from .right import replacement\n\n"
                "def setup(x=(helper := replacement)):\n"
                "    return x\n"
            ),
            "pkg/api.py": "from .left import helper\nfrom .other import *\n",
            "pkg/app.py": (
                "from pkg.api import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "helper(1)" in _read(root, "pkg/app.py")


def test_python_reexport_overwritten_by_class_base_walrus_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/facade.py": (
                "from .left import helper\n\nclass Box((helper := object)):\n    pass\n"
            ),
            "pkg/app.py": (
                "from pkg.facade import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "helper(1)" in _read(root, "pkg/app.py")


def test_python_wildcard_diamond_memoizes_reachability(temp_repo: Path) -> None:
    depth = 14
    files: dict[str, str] = {
        "pkg/__init__.py": "",
        "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
        f"pkg/l{depth}_a.py": "def leaf_a() -> int:\n    return 1\n",
        f"pkg/l{depth}_b.py": "def leaf_b() -> int:\n    return 2\n",
    }
    for level in range(depth):
        body = f"from .l{level + 1}_a import *\nfrom .l{level + 1}_b import *\n"
        files[f"pkg/l{level}_a.py"] = body
        files[f"pkg/l{level}_b.py"] = body
    files["pkg/api.py"] = (
        "from .left import helper\nfrom .l0_a import *\nfrom .l0_b import *\n"
    )
    files["pkg/app.py"] = (
        "from pkg.api import helper\n\ndef run() -> int:\n    return helper(1)\n"
    )
    root = _project(temp_repo, files)
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "helper(1, pad=0)" in _read(root, "pkg/app.py")


def test_python_reexport_shadowed_by_caller_later_wildcard_not_rewritten(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def helper(y: int) -> int:\n    return y + 1\n",
            "pkg/facade.py": "from .left import helper\n",
            "pkg/app.py": (
                "from pkg.facade import helper\n"
                "from pkg.right import *\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert "helper(1)" in _read(root, "pkg/app.py")
    assert "helper(1, pad=0)" not in _read(root, "pkg/app.py")
    assert report.applied, report


def test_python_reexport_unaffected_by_caller_unrelated_wildcard(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/other.py": "def unrelated(y: int) -> int:\n    return y + 1\n",
            "pkg/facade.py": "from .left import helper\n",
            "pkg/app.py": (
                "from pkg.facade import helper\n"
                "from pkg.other import *\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "helper(1, pad=0)" in _read(root, "pkg/app.py")


def test_python_circular_reexport_stays_ambiguous(temp_repo: Path) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/a.py": (
                "def helper(x: int) -> int:\n    return x\n\nfrom .b import helper\n"
            ),
            "pkg/b.py": (
                "def helper(x: int) -> int:\n"
                "    return x + 1\n\n"
                "from .a import helper\n"
            ),
            "pkg/facade.py": "from .b import helper\n",
            "pkg/app.py": (
                "from pkg.facade import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.b.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "helper(1)" in _read(root, "pkg/app.py")


def test_python_dynamic_dunder_all_shadows_private_reexport(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def _helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": (
                "def _helper(x: int) -> int:\n"
                "    return x + 1\n\n"
                "__all__ = list(('_helper',))\n"
            ),
            "pkg/facade.py": "from .left import _helper\nfrom .right import *\n",
            "pkg/app.py": (
                "from pkg.facade import _helper\n\n"
                "def run() -> int:\n"
                "    return _helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left._helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "_helper(1)" in _read(root, "pkg/app.py")


def test_python_annotation_only_subscript_walrus_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def helper(y: int) -> int:\n    return y + 1\n",
            "pkg/facade.py": (
                "from .left import helper\n"
                "from .right import helper as replacement\n"
                "holder: dict[object, int] = {}\n"
                "holder[(helper := replacement)]: int\n"
            ),
            "pkg/app.py": (
                "from pkg.facade import helper\n\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "helper(1)" in _read(root, "pkg/app.py")


def test_python_function_local_reexport_beats_module_def(temp_repo: Path) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/facade.py": "from .left import helper\n",
            "pkg/app.py": (
                "def helper(y: int) -> int:\n"
                "    return y + 10\n\n"
                "def run_local() -> int:\n"
                "    from pkg.facade import helper\n"
                "    return helper(1)\n\n"
                "def run_module() -> int:\n"
                "    return helper(2)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.app.helper",
        ["y", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "return helper(1)" in app_src
    assert "return helper(2, pad=0)" in app_src

    left_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert left_report.applied, left_report
    assert left_report.verdict is not None, left_report
    assert left_report.verdict.ok, left_report
    app_after = _read(root, "pkg/app.py")
    assert "return helper(1, pad=0)" in app_after
    assert "return helper(2, pad=0)" in app_after


def test_python_circular_init_rebound_exporter_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/right.py": "def helper(x: int) -> int:\n    return x + 1\n",
            "pkg/a.py": (
                "def helper(x: int) -> int:\n"
                "    return x\n\n"
                "import pkg.b\n"
                "from .right import helper\n"
            ),
            "pkg/b.py": "from .a import helper\n",
            "pkg/app.py": (
                "from pkg.b import helper\n\ndef run() -> int:\n    return helper(1)\n"
            ),
        },
    )
    _smoke(root, "import pkg.app\nassert pkg.app.run() == 2\n")
    _smoke(root, "import pkg.a, pkg.app\nassert pkg.app.run() == 1\n")

    store, updater = _index(root)
    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not right_report.applied, right_report
    assert right_report.unmapped, right_report
    assert "helper(1)" in _read(root, "pkg/app.py")

    a_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.a.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not a_report.applied, a_report
    assert a_report.unmapped, a_report
    assert "helper(1)" in _read(root, "pkg/app.py")
    _smoke(root, "import pkg.app\nassert pkg.app.run() == 2\n")
    _smoke(root, "import pkg.a, pkg.app\nassert pkg.app.run() == 1\n")


def test_signature_receipt_preserves_all_unmapped_locations_on_applied_edit() -> None:
    from codebase_rag.mcp.signature_receipt import signature_receipt

    unmapped = [
        {"path": "pkg/app.py", "line": 10, "col": 4, "reason": "star_args"},
        {"path": "pkg/app.py", "line": 10, "col": 18, "reason": "star_args"},
        {"path": "pkg/app.py", "line": 20, "col": 8, "reason": "kwargs"},
        {"path": "pkg/other.py", "line": 30, "col": 12, "reason": "heuristic"},
        {"path": "pkg/third.py", "line": 40, "col": 6, "reason": "heuristic"},
    ]
    payload: dict[str, object] = {
        "qualified_name": "proj.pkg.helper",
        "applied": True,
        "transaction_id": "tx-applied-1",
        "graph_incomplete": False,
        "files": [f"pkg/f_{i}.py" for i in range(40)],
        "sites": [{"path": f"pkg/f_{i}.py"} for i in range(40)],
        "unmapped": unmapped,
        "diff": "+x\n" * 5000,
        "verdict": {"ok": True, "failures": [], "affected_tests": []},
    }
    compact = signature_receipt(payload, dry_run=False, include_details=None)
    assert compact["compact"] is True
    assert compact["unmapped_count"] == 5
    sites = compact["unmapped"]
    assert isinstance(sites, list)
    assert len(sites) == 5
    assert sites[0]["col"] == 4
    assert sites[1]["col"] == 18
    assert sites[4]["path"] == "pkg/third.py"


def test_python_package_init_reexport_with_unrelated_wildcard_is_acyclic(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "from .impl import helper\nfrom .other import *\n",
            "pkg/impl.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/other.py": "def unrelated(x: int) -> int:\n    return x + 1\n",
            "pkg/app.py": (
                "from pkg import helper\n\ndef run() -> int:\n    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "helper(1, pad=0)" in _read(root, "pkg/app.py")


def test_python_package_ancestor_init_cycle_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "from api import helper\n",
            "pkg/impl.py": "def helper(x: int) -> int:\n    return x + 1\n",
            "api.py": (
                "def helper(x: int) -> int:\n"
                "    return x\n\n"
                "from pkg.impl import helper\n"
            ),
            "app.py": (
                "from pkg import helper\n\ndef run() -> int:\n    return helper(1)\n"
            ),
        },
    )
    _smoke(root, "import app\nassert app.run() == 2\n")
    _smoke(root, "import api, app\nassert app.run() == 1\n")

    store, updater = _index(root)
    impl_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not impl_report.applied, impl_report
    assert impl_report.unmapped, impl_report
    assert "helper(1)" in _read(root, "app.py")

    api_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.api.helper",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not api_report.applied, api_report
    assert api_report.unmapped, api_report
    assert "helper(1)" in _read(root, "app.py")
    _smoke(root, "import app\nassert app.run() == 2\n")
    _smoke(root, "import api, app\nassert app.run() == 1\n")


def test_overlapping_folded_edits_refuse_while_disjoint_fold(temp_repo: Path) -> None:
    overlap_src = (
        "def helper(a: int, b: int) -> int:\n"
        "    if a > 0:\n"
        "        return helper(0, 1234)\n"
        "    return a + b\n"
    )
    overlap_dir = temp_repo / "overlap"
    overlap_dir.mkdir()
    root = _project(overlap_dir, {"pkg/__init__.py": "", "pkg/util.py": overlap_src})
    store, updater = _index(root)
    query = _query(store)
    with pytest.raises(SignatureRefused):
        change_signature(
            root,
            query,
            PROJECT,
            HELPER,
            ["b", "*", "a"],
            reingest=updater.reingest,
            body_replacements={"23": "8", "12": "9"},
        )
    assert _read(root, "pkg/util.py") == overlap_src

    disjoint_report = change_signature(
        root,
        query,
        PROJECT,
        HELPER,
        ["b", "*", "a"],
        reingest=updater.reingest,
        body_replacements={"12": "9", "34": "8"},
    )
    assert disjoint_report.applied, disjoint_report
    assert disjoint_report.verdict is not None, disjoint_report
    assert disjoint_report.verdict.ok, disjoint_report
    assert "return helper(98, a=0)" in _read(root, "pkg/util.py")
    _smoke(root, "from pkg.util import helper\nassert helper(0, a=1) == 98\n")

    rename_src = (
        "def helper(a: int, b: int) -> int:\n"
        "    if a > 0:\n"
        "        return helper(a - 1, b)\n"
        "    return a + b\n"
    )
    rename_dir = temp_repo / "rename_overlap"
    rename_dir.mkdir()
    root2 = _project(rename_dir, {"pkg/__init__.py": "", "pkg/util.py": rename_src})
    store2, updater2 = _index(root2)
    query2 = _query(store2)
    with pytest.raises(SignatureRefused):
        change_signature(
            root2,
            query2,
            PROJECT,
            HELPER,
            ["x", "b"],
            {"x": "a"},
            reingest=updater2.reingest,
            body_replacements={"a - 1": "a - 2"},
        )
    assert _read(root2, "pkg/util.py") == rename_src


def test_walrus_moved_to_keyword_argument_is_parenthesized(temp_repo: Path) -> None:
    files = {
        "pkg/__init__.py": "",
        "pkg/util.py": "def helper(a: int) -> int:\n    return a\n",
        "pkg/app.py": (
            "from pkg.util import helper\n\n"
            "def run() -> tuple[int, int]:\n"
            "    out = helper(x := 1)\n"
            "    return out, x\n"
        ),
    }
    kw_dir = temp_repo / "kw"
    kw_dir.mkdir()
    root = _project(kw_dir, files)
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["*", "a"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "helper(a=(x := 1))" in _read(root, "pkg/app.py")
    _smoke(root, "from pkg.app import run\nassert run() == (1, 1)\n")

    pos_dir = temp_repo / "pos"
    pos_dir.mkdir()
    root2 = _project(pos_dir, files)
    store2, updater2 = _index(root2)
    report2 = change_signature(
        root2,
        _query(store2),
        PROJECT,
        HELPER,
        ["a", "*", "pad: int = 0"],
        reingest=updater2.reingest,
    )
    assert report2.applied, report2
    assert report2.verdict is not None, report2
    assert report2.verdict.ok, report2
    assert "helper(x := 1)" in _read(root2, "pkg/app.py")
    assert "helper((x := 1))" not in _read(root2, "pkg/app.py")
    _smoke(root2, "from pkg.app import run\nassert run() == (1, 1)\n")


def test_reordering_carried_defaults_checks_evaluation_order(temp_repo: Path) -> None:
    effectful_src = (
        "it = iter([1, 2])\n\n"
        "def helper(*, a=next(it), b=next(it)) -> tuple[int, int]:\n"
        "    return (a, b)\n"
    )
    eff_dir = temp_repo / "eff"
    eff_dir.mkdir()
    root = _project(eff_dir, {"pkg/__init__.py": "", "pkg/util.py": effectful_src})
    store, updater = _index(root)
    query = _query(store)
    with pytest.raises(SignatureRefused, match="evaluation order"):
        change_signature(
            root,
            query,
            PROJECT,
            HELPER,
            ["b", "a"],
            reingest=updater.reingest,
        )
    assert _read(root, "pkg/util.py") == effectful_src

    same_order = change_signature(
        root,
        query,
        PROJECT,
        HELPER,
        ["a", "b", "c=0"],
        reingest=updater.reingest,
    )
    assert same_order.applied, same_order
    _smoke(root, "from pkg.util import helper\nassert helper() == (1, 2)\n")

    lit_dir = temp_repo / "lit"
    lit_dir.mkdir()
    lit_src = (
        "def helper(*, a: int = 1, b: int = 2) -> tuple[int, int]:\n    return (a, b)\n"
    )
    root2 = _project(lit_dir, {"pkg/__init__.py": "", "pkg/util.py": lit_src})
    store2, updater2 = _index(root2)
    lit_report = change_signature(
        root2,
        _query(store2),
        PROJECT,
        HELPER,
        ["b", "a"],
        reingest=updater2.reingest,
    )
    assert lit_report.applied, lit_report
    assert "def helper(*, b: int = 2, a: int = 1)" in _read(root2, "pkg/util.py")
    _smoke(root2, "from pkg.util import helper\nassert helper() == (1, 2)\n")


def test_body_replacement_changing_or_rebinding_recursive_callee_refuses(
    temp_repo: Path,
) -> None:
    direct_src = (
        "def g(a: int, b: int) -> tuple[int, int]:\n"
        "    return (a, b)\n\n"
        "def helper(a: int, b: int) -> tuple[int, int]:\n"
        "    if a > 0:\n"
        "        return helper(0, 20)\n"
        "    return (a, b)\n"
    )
    direct_dir = temp_repo / "direct"
    direct_dir.mkdir()
    root = _project(direct_dir, {"pkg/__init__.py": "", "pkg/util.py": direct_src})
    store, _ = _index(root)
    query = _query(store)
    with pytest.raises(SignatureRefused, match="callee"):
        change_signature(
            root,
            query,
            PROJECT,
            HELPER,
            ["b", "a"],
            body_replacements={"return helper": "return g"},
        )
    assert _read(root, "pkg/util.py") == direct_src

    rebind_src = (
        "def g(a: int, b: int) -> tuple[int, int]:\n"
        "    return (a, b)\n\n"
        "def helper(a: int, b: int) -> tuple[int, int]:\n"
        "    flag = True\n"
        "    if a > 0 and flag:\n"
        "        return helper(0, 20)\n"
        "    return (a, b)\n"
    )
    rebind_dir = temp_repo / "rebind"
    rebind_dir.mkdir()
    root2 = _project(rebind_dir, {"pkg/__init__.py": "", "pkg/util.py": rebind_src})
    store2, _ = _index(root2)
    query2 = _query(store2)
    with pytest.raises(SignatureRefused, match="callee"):
        change_signature(
            root2,
            query2,
            PROJECT,
            HELPER,
            ["b", "a"],
            body_replacements={"flag = True": "helper = g"},
        )
    assert _read(root2, "pkg/util.py") == rebind_src


def test_python_function_local_import_does_not_shadow_sibling_wildcard(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def helper(y: int) -> int:\n    return y + 10\n",
            "pkg/facade.py": "from .left import helper\n",
            "pkg/app.py": (
                "from pkg.right import *\n\n"
                "def run_local() -> int:\n"
                "    from pkg.facade import helper\n"
                "    return helper(1)\n\n"
                "def run_sibling() -> int:\n"
                "    return helper(2)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "return helper(x=1)" in app_src
    assert "return helper(2)" in app_src
    _smoke(
        root,
        "from pkg.app import run_local, run_sibling\n"
        "assert run_local() == 1\n"
        "assert run_sibling() == 12\n",
    )


def test_folded_replacement_cannot_split_argument_into_tuple(temp_repo: Path) -> None:
    src = (
        "def helper(a: int, b: int = 1, c: int = 2) -> tuple[int, int, int]:\n"
        "    if a > 0:\n"
        "        return helper(0, 10)\n"
        "    return (a, b, c)\n"
    )
    root = _project(temp_repo, {"pkg/__init__.py": "", "pkg/util.py": src})
    store, updater = _index(root)
    query = _query(store)
    with pytest.raises(SignatureRefused, match="argument structure"):
        change_signature(
            root,
            query,
            PROJECT,
            HELPER,
            ["a", "*", "b", "c"],
            reingest=updater.reingest,
            body_replacements={"10": "20, 30"},
        )
    assert _read(root, "pkg/util.py") == src


def test_uncompilable_python_body_replacement_is_rejected_without_reingest(
    temp_repo: Path,
) -> None:
    src = "def helper(a: int) -> None:\n    pass\n"
    root = _project(temp_repo, {"pkg/__init__.py": "", "pkg/util.py": src})
    store, _ = _index(root)
    preview = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["*", "a"],
        dry_run=True,
        body_replacements={"pass": "break"},
    )
    assert "would no longer parse" in preview.message
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        HELPER,
        ["*", "a"],
        body_replacements={"pass": "break"},
    )
    assert not report.applied, report
    assert "would no longer parse" in report.message
    assert _read(root, "pkg/util.py") == src


def test_python_global_and_nonlocal_import_writes_stay_ambiguous(
    temp_repo: Path,
) -> None:
    global_dir = temp_repo / "global_write"
    global_dir.mkdir()
    root = _project(
        global_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def helper(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": (
                "from pkg.left import helper\n\n"
                "def run() -> int:\n"
                "    global helper\n"
                "    from pkg.right import helper\n"
                "    return helper(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    left_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert not left_report.applied, left_report
    assert left_report.unmapped, left_report
    assert "return helper(1)" in _read(root, "pkg/app.py")

    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.helper",
        ["*", "y"],
        reingest=updater.reingest,
    )
    assert not right_report.applied, right_report
    assert right_report.unmapped, right_report
    _smoke(root, "from pkg.app import run\nassert run() == 11\n")

    read_dir = temp_repo / "global_read"
    read_dir.mkdir()
    root2 = _project(
        read_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/app.py": (
                "from pkg.left import helper\n\n"
                "def run() -> int:\n"
                "    global helper\n"
                "    return helper(1)\n"
            ),
        },
    )
    store2, updater2 = _index(root2)
    read_report = change_signature(
        root2,
        _query(store2),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["*", "x"],
        reingest=updater2.reingest,
    )
    assert read_report.applied, read_report
    assert "return helper(x=1)" in _read(root2, "pkg/app.py")

    nonlocal_dir = temp_repo / "nonlocal_write"
    nonlocal_dir.mkdir()
    root3 = _project(
        nonlocal_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def helper(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": (
                "def outer() -> int:\n"
                "    from pkg.left import helper\n"
                "    def inner() -> int:\n"
                "        nonlocal helper\n"
                "        from pkg.right import helper\n"
                "        return helper(1)\n"
                "    return inner()\n"
            ),
        },
    )
    store3, updater3 = _index(root3)
    nl_report = change_signature(
        root3,
        _query(store3),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["*", "x"],
        reingest=updater3.reingest,
    )
    assert not nl_report.applied, nl_report
    assert nl_report.unmapped, nl_report
    assert "return helper(1)" in _read(root3, "pkg/app.py")


def test_python_wildcard_ambiguous_aliased_reexport_blocks_both_targets(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(x: int) -> int:\n    return x + 1\n",
            "pkg/api.py": (
                "import sys\n"
                "if sys.version_info >= (3, 12):\n"
                "    from .left import first as run_job\n"
                "else:\n"
                "    from .right import second as run_job\n"
            ),
            "pkg/app.py": (
                "from pkg.api import *\n\ndef run() -> int:\n    return run_job(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    left_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not left_report.applied, left_report
    assert left_report.unmapped, left_report
    assert "run_job(1)" in _read(root, "pkg/app.py")

    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.second",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not right_report.applied, right_report
    assert right_report.unmapped, right_report
    assert "run_job(1)" in _read(root, "pkg/app.py")


def test_python_try_except_external_fallback_retains_indexed_candidate(
    temp_repo: Path,
) -> None:
    fallback_dir = temp_repo / "fallback"
    fallback_dir.mkdir()
    root = _project(
        fallback_dir,
        {
            "pkg/__init__.py": "",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/api.py": (
                "try:\n"
                "    from accelerator import execute as run_job\n"
                "except ImportError:\n"
                "    from .impl import execute as run_job\n"
            ),
            "pkg/app.py": (
                "from pkg.api import run_job\n\n"
                "def run() -> int:\n"
                "    return run_job(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "run_job(1)" in _read(root, "pkg/app.py")

    direct_dir = temp_repo / "direct"
    direct_dir.mkdir()
    root2 = _project(
        direct_dir,
        {
            "pkg/__init__.py": "",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/api.py": "from .impl import execute as run_job\n",
            "pkg/app.py": (
                "from pkg.api import run_job\n\n"
                "def run() -> int:\n"
                "    return run_job(1)\n"
            ),
        },
    )
    store2, updater2 = _index(root2)
    direct_report = change_signature(
        root2,
        _query(store2),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater2.reingest,
    )
    assert direct_report.applied, direct_report
    assert direct_report.verdict is not None, direct_report
    assert direct_report.verdict.ok, direct_report
    assert "run_job(1, pad=0)" in _read(root2, "pkg/app.py")


def test_python_ambiguous_wildcard_diamond_memoizes_candidates(temp_repo: Path) -> None:
    depth = 14
    files: dict[str, str] = {
        "pkg/__init__.py": "",
        "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
        f"pkg/l{depth}_a.py": "def leaf_a() -> int:\n    return 1\n",
        f"pkg/l{depth}_b.py": "def leaf_b() -> int:\n    return 2\n",
    }
    for level in range(depth):
        body = f"from .l{level + 1}_a import *\nfrom .l{level + 1}_b import *\n"
        files[f"pkg/l{level}_a.py"] = body
        files[f"pkg/l{level}_b.py"] = body
    files["pkg/api.py"] = (
        "try:\n"
        "    from accelerator import execute as run_job\n"
        "except ImportError:\n"
        "    from .impl import execute as run_job\n"
        "from .l0_a import *\n"
        "from .l0_b import *\n"
    )
    files["pkg/app.py"] = (
        "from pkg.api import run_job\n\ndef run() -> int:\n    return run_job(1)\n"
    )
    root = _project(temp_repo, files)
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "run_job(1)" in _read(root, "pkg/app.py")


def test_folded_replacement_rejects_closing_probe_call_and_allows_parenthesized_tuple(
    temp_repo: Path,
) -> None:
    bad_src = (
        "def helper(a: int, b: object = 1, c: int = 2) -> tuple[int, object, int]:\n"
        "    if a > 0:\n"
        "        return helper(0, 10, 40)\n"
        "    return (a, b, c)\n"
    )
    bad_dir = temp_repo / "bad"
    bad_dir.mkdir()
    root = _project(bad_dir, {"pkg/__init__.py": "", "pkg/util.py": bad_src})
    store, updater = _index(root)
    query = _query(store)
    with pytest.raises(SignatureRefused, match="argument structure"):
        change_signature(
            root,
            query,
            PROJECT,
            HELPER,
            ["a", "*", "b", "c"],
            reingest=updater.reingest,
            body_replacements={"10": "20)(30"},
        )
    assert _read(root, "pkg/util.py") == bad_src

    ok_dir = temp_repo / "ok"
    ok_dir.mkdir()
    root2 = _project(ok_dir, {"pkg/__init__.py": "", "pkg/util.py": bad_src})
    store2, updater2 = _index(root2)
    report = change_signature(
        root2,
        _query(store2),
        PROJECT,
        HELPER,
        ["a", "*", "b", "c"],
        reingest=updater2.reingest,
        body_replacements={"10": "(20, 30)"},
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "helper(0, b=(20, 30), c=40)" in _read(root2, "pkg/util.py")
    _smoke(
        root2, "from pkg.util import helper\nassert helper(1) == (0, (20, 30), 40)\n"
    )


def test_body_replacement_with_dynamic_rebind_refuses(temp_repo: Path) -> None:
    src = (
        "import sys\n\n"
        "def g(a: int, b: int) -> tuple[int, int]:\n"
        "    return (a, b)\n\n"
        "def helper(a: int, b: int) -> tuple[int, int]:\n"
        "    flag = True\n"
        "    if a > 0 and flag:\n"
        "        return helper(0, 20)\n"
        "    return (a, b)\n"
    )
    root = _project(temp_repo, {"pkg/__init__.py": "", "pkg/util.py": src})
    store, _ = _index(root)
    query = _query(store)
    with pytest.raises(SignatureRefused, match="callee"):
        change_signature(
            root,
            query,
            PROJECT,
            HELPER,
            ["b", "a"],
            body_replacements={"flag = True": "globals()['helper'] = g"},
        )
    assert _read(root, "pkg/util.py") == src
    with pytest.raises(SignatureRefused, match="callee"):
        change_signature(
            root,
            query,
            PROJECT,
            HELPER,
            ["b", "a"],
            body_replacements={
                "flag = True": "setattr(sys.modules[__name__], 'helper', g)"
            },
        )
    assert _read(root, "pkg/util.py") == src


def test_python_cyclic_wildcard_diamond_completes_quickly_and_refuses(
    temp_repo: Path,
) -> None:
    depth = 14
    files: dict[str, str] = {
        "pkg/__init__.py": "",
        "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
        f"pkg/l{depth}_a.py": "from .api import *\n",
        f"pkg/l{depth}_b.py": "from .api import *\n",
    }
    for level in range(depth):
        body = f"from .l{level + 1}_a import *\nfrom .l{level + 1}_b import *\n"
        files[f"pkg/l{level}_a.py"] = body
        files[f"pkg/l{level}_b.py"] = body
    files["pkg/api.py"] = (
        "from .impl import execute as run_job\nfrom .l0_a import *\nfrom .l0_b import *\n"
    )
    files["pkg/app.py"] = (
        "from pkg.api import *\n\ndef run() -> int:\n    return run_job(1)\n"
    )
    root = _project(temp_repo, files)
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "run_job(1)" in _read(root, "pkg/app.py")


def test_python_multilevel_nonlocal_write_blocks_both_owner_and_inner_targets(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(x: int) -> int:\n    return x + 1\n",
            "pkg/app.py": (
                "def outer(flag: bool) -> int:\n"
                "    from .left import first as run_job\n"
                "    def middle() -> int:\n"
                "        def inner() -> int:\n"
                "            nonlocal run_job\n"
                "            if flag:\n"
                "                from .right import second as run_job\n"
                "            return run_job(1)\n"
                "        return inner()\n"
                "    return middle()\n"
            ),
        },
    )
    store, updater = _index(root)
    left_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not left_report.applied, left_report
    assert left_report.unmapped, left_report
    assert "run_job(1)" in _read(root, "pkg/app.py")

    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.second",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not right_report.applied, right_report
    assert right_report.unmapped, right_report
    assert "run_job(1)" in _read(root, "pkg/app.py")


def test_python_same_definition_global_reimport_preserves_caller_and_single_candidate(
    temp_repo: Path,
) -> None:
    same_dir = temp_repo / "same_def"
    same_dir.mkdir()
    root = _project(
        same_dir,
        {
            "pkg/__init__.py": "",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/app.py": (
                "from pkg.impl import execute as run_job\n\n"
                "def run() -> int:\n"
                "    global run_job\n"
                "    from pkg.impl import execute as run_job\n"
                "    return run_job(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "run_job(1, pad=0)" in _read(root, "pkg/app.py")
    _smoke(root, "from pkg.app import run\nassert run() == 1\n")

    init_dir = temp_repo / "global_init"
    init_dir.mkdir()
    root2 = _project(
        init_dir,
        {
            "pkg/__init__.py": "",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/app.py": (
                "def run() -> int:\n"
                "    global run_job\n"
                "    from pkg.impl import execute as run_job\n"
                "    return run_job(1)\n"
            ),
        },
    )
    store2, updater2 = _index(root2)
    init_report = change_signature(
        root2,
        _query(store2),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater2.reingest,
    )
    assert not init_report.applied, init_report
    assert init_report.unmapped, init_report
    assert "run_job(1)" in _read(root2, "pkg/app.py")


def test_python_duplicate_def_parameter_not_flagged_by_ambiguous_module_import(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(x: int) -> int:\n    return x + 1\n",
            "pkg/app.py": (
                "import sys\n"
                "if sys.version_info >= (3, 12):\n"
                "    from pkg.left import first as run_job\n"
                "else:\n"
                "    from pkg.right import second as run_job\n\n"
                "def run(run_job):\n"
                "    return run_job(1)\n\n"
                "def run(run_job):\n"
                "    return run_job(2)\n"
            ),
        },
    )
    store, updater = _index(root)
    left_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert left_report.applied, left_report
    assert not left_report.unmapped, left_report
    assert "return run_job(1)" in _read(root, "pkg/app.py")
    assert "return run_job(2)" in _read(root, "pkg/app.py")

    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.second",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert right_report.applied, right_report
    assert not right_report.unmapped, right_report


def test_body_replacement_with_dunder_globals_rebind_refuses(temp_repo: Path) -> None:
    src = (
        "def g(a: int, b: int) -> tuple[int, int]:\n"
        "    return (a, b)\n\n"
        "def helper(a: int, b: int) -> tuple[int, int]:\n"
        "    sentinel = 0\n"
        "    if a > sentinel:\n"
        "        return helper(0, 20)\n"
        "    return (a, b)\n"
    )
    root = _project(temp_repo, {"pkg/__init__.py": "", "pkg/util.py": src})
    store, _ = _index(root)
    query = _query(store)
    with pytest.raises(SignatureRefused, match="callee"):
        change_signature(
            root,
            query,
            PROJECT,
            HELPER,
            ["b", "a"],
            body_replacements={"sentinel = 0": "helper.__globals__['helper'] = g"},
        )
    assert _read(root, "pkg/util.py") == src


def test_python_sibling_global_rebind_prevents_exact_rewrite_before_reimport(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": (
                "from pkg.left import first as run_job\n\n"
                "def select_right() -> None:\n"
                "    global run_job\n"
                "    from pkg.right import second as run_job\n\n"
                "def run() -> int:\n"
                "    global run_job\n"
                "    res = run_job(1)\n"
                "    from pkg.left import first as run_job\n"
                "    return res\n"
            ),
        },
    )
    store, updater = _index(root)
    left_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert not left_report.applied, left_report
    assert left_report.unmapped, left_report
    assert "res = run_job(1)" in _read(root, "pkg/app.py")

    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.second",
        ["*", "y"],
        reingest=updater.reingest,
    )
    assert not right_report.applied, right_report
    assert right_report.unmapped, right_report


def test_python_duplicate_definition_caller_resolves_local_import(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/app.py": (
                "def run() -> int:\n"
                "    return 0\n\n"
                "def run() -> int:\n"
                "    from pkg.left import helper as h\n"
                "    return h(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "return h(x=1)" in _read(root, "pkg/app.py")
    _smoke(root, "from pkg.app import run\nassert run() == 1\n")


def test_python_aliased_star_reexport_preserves_caller_for_strict_planning(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/api.py": "from .impl import execute as run_job\n",
            "pkg/app.py": (
                "from pkg.api import *\n\ndef run() -> int:\n    return run_job(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "run_job(1)" in _read(root, "pkg/app.py")


def test_python_deferred_reverse_import_does_not_create_init_cycle(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(x: int) -> int:\n    return x + 10\n",
            "pkg/api.py": (
                "from .left import first as run_job\n"
                "from .right import second as run_job\n\n"
                "def lazy():\n"
                "    from .app import run\n"
                "    return run\n"
            ),
            "pkg/app.py": (
                "from pkg.api import run_job\n\n"
                "def run() -> int:\n"
                "    return run_job(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.second",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert right_report.applied, right_report
    assert right_report.verdict is not None, right_report
    assert right_report.verdict.ok, right_report
    assert "run_job(1, pad=0)" in _read(root, "pkg/app.py")
    _smoke(root, "from pkg.app import run\nassert run() == 11\n")


def test_python_class_suite_import_precedes_module_import_only_in_class_body(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def helper(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def helper(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": (
                "from pkg.left import helper\n\n"
                "class C:\n"
                "    from pkg.right import helper\n"
                "    x = helper(1)\n\n"
                "    def m(self) -> int:\n"
                "        return helper(2)\n\n"
                "y = helper(3)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.helper",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "x = helper(1)" in app_src
    assert "return helper(x=2)" in app_src
    assert "y = helper(x=3)" in app_src
    _smoke(
        root,
        "from pkg.app import C, y\n"
        "assert C.x == 11\n"
        "assert C().m() == 2\n"
        "assert y == 3\n",
    )


def test_python_overwritten_local_import_excludes_earlier_binding(
    temp_repo: Path,
) -> None:
    uncond_dir = temp_repo / "uncond"
    uncond_dir.mkdir()
    root = _project(
        uncond_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(x: int) -> int:\n    return x + 10\n",
            "pkg/app.py": (
                "def run() -> int:\n"
                "    from pkg.left import first as run_job\n"
                "    from pkg.right import second as run_job\n"
                "    return run_job(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    left_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert left_report.applied, left_report
    assert not left_report.unmapped, left_report
    assert "return run_job(1)" in _read(root, "pkg/app.py")

    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.second",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert right_report.applied, right_report
    assert "return run_job(1, pad=0)" in _read(root, "pkg/app.py")
    _smoke(root, "from pkg.app import run\nassert run() == 11\n")

    cond_dir = temp_repo / "cond"
    cond_dir.mkdir()
    root2 = _project(
        cond_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(x: int) -> int:\n    return x + 10\n",
            "pkg/app.py": (
                "def run(flag: bool) -> int:\n"
                "    from pkg.left import first as run_job\n"
                "    if flag:\n"
                "        from pkg.right import second as run_job\n"
                "    return run_job(1)\n"
            ),
        },
    )
    store2, updater2 = _index(root2)
    cond_left = change_signature(
        root2,
        _query(store2),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater2.reingest,
    )
    assert not cond_left.applied, cond_left
    assert cond_left.unmapped, cond_left

    cond_right = change_signature(
        root2,
        _query(store2),
        PROJECT,
        f"{PROJECT}.pkg.right.second",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater2.reingest,
    )
    assert not cond_right.applied, cond_right
    assert cond_right.unmapped, cond_right


def test_python_same_line_semicolon_import_precedes_call(temp_repo: Path) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/app.py": (
                "def run() -> int:\n"
                "    from pkg.impl import execute as run_job; return run_job(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "return run_job(1, pad=0)" in _read(root, "pkg/app.py")
    _smoke(root, "from pkg.app import run\nassert run() == 1\n")


def test_python_closure_read_in_multi_binding_enclosing_function_stays_ambiguous(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(x: int) -> int:\n    return x + 10\n",
            "pkg/app.py": (
                "def outer() -> int:\n"
                "    from pkg.left import first as run_job\n"
                "    def inner() -> int:\n"
                "        return run_job(1)\n"
                "    res = inner()\n"
                "    from pkg.right import second as run_job\n"
                "    return res\n"
            ),
        },
    )
    store, updater = _index(root)
    left_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not left_report.applied, left_report
    assert left_report.unmapped, left_report
    assert "return run_job(1)" in _read(root, "pkg/app.py")

    right_report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.right.second",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not right_report.applied, right_report
    assert right_report.unmapped, right_report


def test_python_later_aliased_star_import_precedes_earlier_wildcard_def(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/old.py": "def run_job(x: int) -> int:\n    return x + 100\n",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/api.py": "from .impl import execute as run_job\n",
            "pkg/app.py": (
                "from pkg.old import *\n"
                "from pkg.api import *\n\n"
                "def run() -> int:\n"
                "    return run_job(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["x", "*", "pad: int"],
        {"pad": "=0"},
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert report.unmapped, report
    assert "return run_job(1)" in _read(root, "pkg/app.py")


def test_python_match_case_capture_invalidates_prior_import(temp_repo: Path) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": (
                "def run(data: dict[str, object]) -> int:\n"
                "    from pkg.left import first as run_job\n"
                "    match data:\n"
                '        case {"job": run_job}:\n'
                "            return run_job(1)\n"
                '        case {"other": _}:\n'
                "            return run_job(2)\n"
                "    return 0\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "return run_job(1)" in app_src
    assert "return run_job(x=2)" in app_src
    _smoke(
        root,
        "from pkg.app import run\n"
        "from pkg.right import second\n"
        'assert run({"job": second}) == 11\n'
        'assert run({"other": 0}) == 2\n',
    )


def test_change_signature_refuses_sensitive_file_when_disallowed(
    temp_repo: Path,
) -> None:
    src = "def helper(a: int) -> int:\n    return a\n"
    root = _project(temp_repo, {"pkg/__init__.py": "", "pkg/app.tfstate.py": src})
    store, updater = _index(root)
    query = _query(store)
    target = f"{PROJECT}.pkg.app.tfstate.helper"
    with pytest.raises(SignatureRefused, match="CGR_ALLOW_SENSITIVE_WRITES") as hit:
        change_signature(
            root,
            query,
            PROJECT,
            target,
            ["*", "a"],
            body_replacements={"return a": "return a + 1"},
            allow_sensitive=False,
        )
    with pytest.raises(SignatureRefused, match="CGR_ALLOW_SENSITIVE_WRITES") as miss:
        change_signature(
            root,
            query,
            PROJECT,
            target,
            ["*", "a"],
            body_replacements={"nonexistent_anchor": "return a + 1"},
            allow_sensitive=False,
        )
    assert str(hit.value) == str(miss.value)
    assert _read(root, "pkg/app.tfstate.py") == src

    report = change_signature(
        root,
        query,
        PROJECT,
        target,
        ["*", "a"],
        body_replacements={"return a": "return a + 1"},
        reingest=updater.reingest,
        allow_sensitive=True,
    )
    assert report.applied, report
    assert "return a + 1" in _read(root, "pkg/app.tfstate.py")


def test_python_def_then_star_does_not_certify_shadowed_local_def(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/right.py": "def helper(y: int) -> int:\n    return y + 10\n",
            "pkg/unrelated.py": "def other(z: int) -> int:\n    return z\n",
            "pkg/app.py": (
                "def helper(x: int) -> int:\n"
                "    return x\n"
                "from pkg.right import *\n"
                "def run() -> int:\n"
                "    return helper(1)\n"
            ),
            "pkg/app_safe.py": (
                "def safe_helper(x: int) -> int:\n"
                "    return x\n"
                "from pkg.unrelated import *\n"
                "def run_safe() -> int:\n"
                "    return safe_helper(2)\n"
            ),
        },
    )
    store, updater = _index(root)
    query = _query(store)
    report = change_signature(
        root,
        query,
        PROJECT,
        f"{PROJECT}.pkg.app.helper",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    assert "return helper(1)" in _read(root, "pkg/app.py")

    safe_report = change_signature(
        root,
        query,
        PROJECT,
        f"{PROJECT}.pkg.app_safe.safe_helper",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert safe_report.applied, safe_report
    assert "return safe_helper(x=2)" in _read(root, "pkg/app_safe.py")
    _smoke(
        root,
        "from pkg.app import run\n"
        "from pkg.app_safe import run_safe\n"
        "assert run() == 11\n"
        "assert run_safe() == 2\n",
    )


def test_python_lambda_param_shadows_enclosing_import_while_free_and_default_keep_it(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": (
                "def run(replacement):\n"
                "    from pkg.left import first as h; a = (lambda h: h(1))(replacement)\n"
                "    b = (lambda: h(2))()\n"
                "    c = (lambda v=h(3): v)()\n"
                "    return a, b, c\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "(lambda h: h(1))(replacement)" in app_src
    assert "(lambda: h(x=2))()" in app_src
    assert "(lambda v=h(x=3): v)()" in app_src
    _smoke(
        root,
        "from pkg.app import run\n"
        "from pkg.right import second\n"
        "assert run(second) == (11, 2, 3)\n",
    )


def test_python_import_time_call_before_later_reexport_uses_earlier_binding(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/old.py": "def first(y: int) -> int:\n    return y + 10\n",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/reexport.py": "from pkg.impl import execute as run_job\n",
            "pkg/app.py": (
                "from pkg.old import first as run_job\n"
                "EARLY = run_job(1)\n"
                "from pkg.reexport import run_job\n"
                "def later() -> int:\n"
                "    return run_job(2)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "EARLY = run_job(1)" in app_src
    assert "return run_job(x=2)" in app_src
    _smoke(
        root,
        "from pkg.app import EARLY, later\nassert EARLY == 11\nassert later() == 2\n",
    )


def _assert_first_refused(base: Path, subdir: str, app_before: str) -> None:
    case_dir = base / subdir
    case_dir.mkdir(parents=True, exist_ok=True)
    root = _project(
        case_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": app_before,
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert any(u.path == "pkg/app.py" for u in report.unmapped), report
    assert _read(root, "pkg/app.py") == app_before


def test_python_if_walrus_condition_binding_invalidates_prior_import(
    temp_repo: Path,
) -> None:
    _assert_first_refused(
        temp_repo,
        "walrus",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "callbacks = [second]\n"
            "A = 0\n"
            "if (h := callbacks[0]):\n"
            "    A = h(1)\n"
        ),
    )
    clean_dir = temp_repo / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    root = _project(
        clean_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/app.py": (
                "from pkg.left import first as g\nB = 0\nif True:\n    B = g(2)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "B = g(x=2)" in app_src
    _smoke(root, "from pkg.app import B\nassert B == 2\n")


def test_python_position_dependent_import_and_star_do_not_share_cache(
    temp_repo: Path,
) -> None:
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def h(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": (
                "from pkg.left import first as h\n"
                "A = h(1)\n"
                "from pkg.right import *\n"
                "B = h(2)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "A = h(x=1)" in app_src
    assert "B = h(2)" in app_src
    _smoke(root, "from pkg.app import A, B\nassert A == 1\nassert B == 12\n")


def test_python_header_evaluation_order_preserves_call_before_walrus_and_with_as(
    temp_repo: Path,
) -> None:
    _assert_first_refused(
        temp_repo,
        "if_walrus",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "callbacks = [second]\n"
            "A = 0\n"
            "if h(1) and (h := callbacks[0]):\n"
            "    A = h(2)\n"
        ),
    )
    with_dir = temp_repo / "with_as"
    with_dir.mkdir(parents=True, exist_ok=True)
    root = _project(
        with_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/app.py": (
                "from contextlib import nullcontext\n"
                "from pkg.left import first as g\n"
                "def make_ctx(val: int):\n"
                "    return nullcontext(lambda y: y + val)\n"
                "with make_ctx(g(3)) as g:\n"
                "    B = g(4)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "with make_ctx(g(x=3)) as g:" in app_src
    assert "B = g(4)" in app_src
    _smoke(root, "from pkg.app import B\nassert B == 7\n")


def test_python_function_invoked_at_init_before_rebind_stays_ambiguous(
    temp_repo: Path,
) -> None:
    app_before = (
        "from pkg.old import first as run_job\n"
        "def helper() -> int:\n"
        "    return run_job(1)\n"
        "EARLY = helper()\n"
        "from pkg.reexport import run_job\n"
    )
    root = _project(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/old.py": "def first(y: int) -> int:\n    return y + 10\n",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/reexport.py": "from pkg.impl import execute as run_job\n",
            "pkg/app.py": app_before,
        },
    )
    store, updater = _index(root)
    query = _query(store)
    report = change_signature(
        root,
        query,
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert any(u.path == "pkg/app.py" for u in report.unmapped), report
    assert _read(root, "pkg/app.py") == app_before

    earlier_report = change_signature(
        root,
        query,
        PROJECT,
        f"{PROJECT}.pkg.old.first",
        ["*", "y"],
        reingest=updater.reingest,
    )
    assert not earlier_report.applied, earlier_report
    assert any(u.path == "pkg/app.py" for u in earlier_report.unmapped), earlier_report
    assert _read(root, "pkg/app.py") == app_before


def test_python_ifexp_and_comp_walrus_evaluation_order(temp_repo: Path) -> None:
    _assert_first_refused(
        temp_repo,
        "ifexp_test",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "callbacks = [second]\n"
            "D = 0\n"
            "if h(1) if (h := callbacks[0]) else False:\n"
            "    D = 1\n"
        ),
    )
    _assert_first_refused(
        temp_repo,
        "ifexp_assign",
        (
            "from pkg.left import first as h2\n"
            "from pkg.right import second\n"
            "callbacks = [second]\n"
            "A = h2(1) if (h2 := callbacks[0]) else 0\n"
        ),
    )
    _assert_first_refused(
        temp_repo,
        "comp_if",
        (
            "from pkg.left import first as k\n"
            "from pkg.right import second\n"
            "callbacks = [second]\n"
            "C = [k(3) for _ in [1] if (k := callbacks[0])][0]\n"
        ),
    )
    _assert_first_refused(
        temp_repo,
        "comp_prior_filter",
        (
            "from pkg.left import first as k\n"
            "from pkg.right import second\n"
            "callbacks = [second]\n"
            "C = [i for i in [1] if k(3) if (k := callbacks[0])]\n"
        ),
    )
    _assert_first_refused(
        temp_repo,
        "genexp_walrus",
        (
            "from pkg.left import first as m\n"
            "from pkg.right import second\n"
            "callbacks = [second]\n"
            "E = ((m := callbacks[0]) for _ in [1]), m(4)\n"
        ),
    )
    _assert_first_refused(
        temp_repo,
        "stmt_boolop_walrus",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "flag = False\n"
            "callbacks = [second]\n"
            "X = flag and (h := callbacks[0])\n"
            "Y = h(5)\n"
        ),
    )
    clean_dir = temp_repo / "clean_ifexp"
    clean_dir.mkdir(parents=True, exist_ok=True)
    root = _project(
        clean_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/app.py": (
                "from pkg.left import first as g\nB = g(2) if True else 0\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "B = g(x=2) if True else 0" in app_src
    _smoke(root, "from pkg.app import B\nassert B == 2\n")


def test_python_conditional_ifexp_boolop_walrus_retains_heuristic_edge(
    temp_repo: Path,
) -> None:
    _assert_first_refused(
        temp_repo,
        "ifexp_boolop",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "flag = False\n"
            "callbacks = [second]\n"
            "A = h(1) if (flag and (h := callbacks[0])) else h(2)\n"
        ),
    )


def test_python_trystar_earlier_handler_rebind_invalidates_later_handler(
    temp_repo: Path,
) -> None:
    _assert_first_refused(
        temp_repo,
        "trystar_rebind",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "RES = 0\n"
            "try:\n"
            "    raise ExceptionGroup('g', [ValueError(), TypeError()])\n"
            "except* ValueError:\n"
            "    h = second\n"
            "except* TypeError:\n"
            "    RES = h(1)\n"
        ),
    )
    _assert_first_refused(
        temp_repo,
        "trystar_lambda_default",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "RES = 0\n"
            "try:\n"
            "    raise ExceptionGroup('g', [ValueError(), TypeError()])\n"
            "except* ValueError:\n"
            "    f = lambda _=(h := second): None\n"
            "except* TypeError:\n"
            "    RES = h(1)\n"
        ),
    )
    plain_dir = temp_repo / "plain_try"
    plain_dir.mkdir(parents=True, exist_ok=True)
    root = _project(
        plain_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": (
                "from pkg.left import first as h\n"
                "from pkg.right import second\n"
                "RES = 0\n"
                "try:\n"
                "    raise TypeError()\n"
                "except ValueError:\n"
                "    h = second\n"
                "except TypeError:\n"
                "    RES = h(1)\n"
            ),
        },
    )
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert report.applied, report
    assert report.verdict is not None, report
    assert report.verdict.ok, report
    app_src = _read(root, "pkg/app.py")
    assert "RES = h(x=1)" in app_src
    _smoke(root, "from pkg.app import RES\nassert RES == 1\n")


def test_python_match_failed_earlier_guard_walrus_invalidates_later_case(
    temp_repo: Path,
) -> None:
    _assert_first_refused(
        temp_repo,
        "match_guard_walrus",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "RES = 0\n"
            "match 1:\n"
            "    case 1 if (h := second) and False:\n"
            "        pass\n"
            "    case _:\n"
            "        RES = h(1)\n"
        ),
    )
    _assert_first_refused(
        temp_repo,
        "match_partial_capture",
        (
            "from pkg.left import first as h\n"
            "from pkg.right import second\n"
            "RES = 0\n"
            "match [second, 2]:\n"
            "    case [h, 1]:\n"
            "        pass\n"
            "    case _:\n"
            "        RES = h(1)\n"
        ),
    )


def test_python_non_utf8_pep263_column_alignment_refuses_same_line_walrus(
    temp_repo: Path,
) -> None:
    latin1_dir = temp_repo / "latin1"
    latin1_dir.mkdir(parents=True, exist_ok=True)
    root = _project(
        latin1_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
        },
    )
    latin1_bytes = (
        "# coding: latin-1\n"
        "from pkg.left import first as h\n"
        "from pkg.right import second\n"
        's = "é"; A = h(1) if (h := second) else 0\n'
    ).encode("latin-1")
    app_path = root / "pkg/app.py"
    app_path.write_bytes(latin1_bytes)
    store, updater = _index(root)
    report = change_signature(
        root,
        _query(store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=updater.reingest,
    )
    assert not report.applied, report
    assert any(u.path == "pkg/app.py" for u in report.unmapped), report
    assert app_path.read_bytes() == latin1_bytes

    trail_dir = temp_repo / "latin1_trailing"
    trail_dir.mkdir(parents=True, exist_ok=True)
    trail_root = _project(
        trail_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
        },
    )
    trail_bytes = (
        "# coding: latin-1\n"
        "from pkg.left import first as h\n"
        f's = "{"é" * 80}"; RESULT = h(1); from pkg.right import second as h\n'
    ).encode("latin-1")
    trail_app = trail_root / "pkg/app.py"
    trail_app.write_bytes(trail_bytes)
    trail_store, trail_updater = _index(trail_root)
    trail_report = change_signature(
        trail_root,
        _query(trail_store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=trail_updater.reingest,
    )
    assert trail_report.applied, trail_report
    assert trail_report.verdict is not None, trail_report
    assert trail_report.verdict.ok, trail_report
    assert "RESULT = h(x=1);" in trail_app.read_bytes().decode("latin-1")
    _smoke(trail_root, "from pkg.app import RESULT\nassert RESULT == 1\n")

    bom_dir = temp_repo / "utf8_bom"
    bom_dir.mkdir(parents=True, exist_ok=True)
    bom_root = _project(
        bom_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
        },
    )
    bom_bytes = (
        "\ufefffrom pkg.left import first as h; A = h(1); "
        "from pkg.right import second as h\n"
    ).encode("utf-8")
    bom_app = bom_root / "pkg/app.py"
    bom_app.write_bytes(bom_bytes)
    bom_store, bom_updater = _index(bom_root)
    bom_report = change_signature(
        bom_root,
        _query(bom_store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["*", "x"],
        reingest=bom_updater.reingest,
    )
    assert bom_report.applied, bom_report
    assert bom_report.verdict is not None, bom_report
    assert bom_report.verdict.ok, bom_report
    assert "A = h(x=1);" in bom_app.read_bytes().decode("utf-8-sig")
    _smoke(bom_root, "from pkg.app import A\nassert A == 1\n")

    shift_dir = temp_repo / "latin1_shift"
    shift_dir.mkdir(parents=True, exist_ok=True)
    shift_root = _project(
        shift_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
        },
    )
    shift_bytes = (
        "# coding: latin-1\n"
        "from pkg.left import first\n"
        "args = (2,)\n"
        f's = "{"é" * 80}"; A = first(1); B = first(*args)\n'
    ).encode("latin-1")
    shift_app = shift_root / "pkg/app.py"
    shift_app.write_bytes(shift_bytes)
    shift_store, shift_updater = _index(shift_root)
    shift_report = change_signature(
        shift_root,
        _query(shift_store),
        PROJECT,
        f"{PROJECT}.pkg.left.first",
        ["x", "y"],
        mapping={"y": "=0"},
        reingest=shift_updater.reingest,
    )
    assert shift_report.applied, shift_report
    assert len(shift_report.unmapped) == 1, shift_report
    unmapped = shift_report.unmapped[0]
    after_line = (
        shift_app.read_bytes().decode("latin-1").splitlines()[3].encode("utf-8")
    )
    assert unmapped.line == 4, unmapped
    assert unmapped.col == after_line.index(b"first(*args)"), unmapped


def test_python_module_ast_recursion_error_falls_back_safely(
    temp_repo: Path,
) -> None:
    app_before = (
        "flag = False\n"
        "if flag:\n"
        "    from pkg.left import first as h\n"
        "else:\n"
        "    from pkg.right import second as h\n"
        "A = h(1)\n"
    )
    rebind_dir = temp_repo / "rebind_fallback"
    rebind_dir.mkdir(parents=True, exist_ok=True)
    root = _project(
        rebind_dir,
        {
            "pkg/__init__.py": "",
            "pkg/left.py": "def first(x: int) -> int:\n    return x\n",
            "pkg/right.py": "def second(y: int) -> int:\n    return y + 10\n",
            "pkg/app.py": app_before,
        },
    )
    with patch(
        "codebase_rag.parsers.call_resolver.ast.parse",
        side_effect=RecursionError("maximum recursion depth exceeded"),
    ):
        store, updater = _index(root)
    query = _query(store)
    for target_qn, new_params in (
        (f"{PROJECT}.pkg.left.first", ["*", "x"]),
        (f"{PROJECT}.pkg.right.second", ["*", "y"]),
    ):
        report = change_signature(
            root,
            query,
            PROJECT,
            target_qn,
            new_params,
            reingest=updater.reingest,
        )
        assert not report.applied, report
        assert any(u.path == "pkg/app.py" for u in report.unmapped), report
        assert _read(root, "pkg/app.py") == app_before

    reexport_dir = temp_repo / "reexport_fallback"
    reexport_dir.mkdir(parents=True, exist_ok=True)
    reexport_app = "from pkg.api import run_job\nA = run_job(1)\n"
    reexport_root = _project(
        reexport_dir,
        {
            "pkg/__init__.py": "",
            "pkg/impl.py": "def execute(x: int) -> int:\n    return x\n",
            "pkg/api.py": "from pkg.impl import execute as run_job\n",
            "pkg/app.py": reexport_app,
        },
    )
    real_parse = ast.parse

    def fail_api_only(source: bytes | str) -> ast.Module:
        raw = source.encode("utf-8") if isinstance(source, str) else source
        if b"execute as run_job" in raw:
            raise RecursionError("maximum recursion depth exceeded")
        return real_parse(source)

    with patch(
        "codebase_rag.parsers.call_resolver.ast.parse",
        side_effect=fail_api_only,
    ):
        reexport_store, reexport_updater = _index(reexport_root)
    reexport_report = change_signature(
        reexport_root,
        _query(reexport_store),
        PROJECT,
        f"{PROJECT}.pkg.impl.execute",
        ["*", "x"],
        reingest=reexport_updater.reingest,
    )
    # The grammar's own tree answers where `ast.parse` cannot, so the call is
    # mapped through the module it could not read.
    assert reexport_report.applied, reexport_report
    assert not reexport_report.unmapped, reexport_report
    assert _read(reexport_root, "pkg/app.py") == reexport_app.replace(
        "run_job(1)", "run_job(x=1)"
    )
