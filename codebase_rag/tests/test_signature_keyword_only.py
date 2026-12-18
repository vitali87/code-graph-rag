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
    assert right_report.applied, right_report
    assert "helper(1)" in _read(root, "pkg/app.py")
    assert "helper(1, pad=0)" not in _read(root, "pkg/app.py")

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
    assert impl_report.applied, impl_report
    assert "helper(1)" in _read(root, "app.py")
    assert "helper(1, pad=0)" not in _read(root, "app.py")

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
