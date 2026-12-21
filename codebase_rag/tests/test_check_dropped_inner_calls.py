"""A caller that dropped its call along with the callee is not dangling.

Replacing a `reduce` callback with a loop, a named function expression with
an arrow, inlining a nested Python helper, or a Rust closure with a loop
removes the inner function and the caller's call to it in one edit. The
delta still reported the enclosing function as a dangling caller of what
it no longer calls, so `cgr check --fail-on-found` failed a correct change
(issue #3246). A re-parsed caller is now judged by its new body.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_check import run_check
from codebase_rag.structural_delta import StructuralDelta, has_findings, observe
from evals.cgr_graph import _StatefulIngestor

PROJECT = "cl"


def _index(root: Path, files: dict[str, str]) -> tuple[_StatefulIngestor, GraphUpdater]:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return store, updater


def _edit(root: Path, files: dict[str, str], edits: dict[str, str]) -> StructuralDelta:
    store, updater = _index(root, files)
    for rel, text in edits.items():
        (root / rel).write_text(text, encoding="utf-8")
    paths = sorted(edits)
    return observe(
        store.fetch_all,
        PROJECT,
        paths,
        lambda: updater.reingest(paths),
        repo_root=root,
    )


def _dangling(delta: StructuralDelta) -> list[tuple[str, str]]:
    return [
        (d["caller"].rsplit(".", 1)[-1], d["target"].rsplit(".", 1)[-1])
        for d in delta["dangling_callers"]
    ]


@pytest.mark.parametrize(
    ("edits", "dangling"),
    [
        # Negative: the edited caller still calls the helper it removed.
        pytest.param(
            {"m.py": "def run(xs):\n    return [helper(x) for x in xs]\n"},
            [("run", "helper")],
            id="call-left-in-the-same-file",
        ),
        # Negative: a caller the edit never touched is read from the base.
        pytest.param(
            {"lib.py": "def other():\n    return 0\n"},
            [("use", "helper")],
            id="caller-in-an-untouched-file",
        ),
    ],
)
def test_a_caller_that_still_names_the_removed_symbol_is_dangling(
    temp_repo: Path, edits: dict[str, str], dangling: list[tuple[str, str]]
) -> None:
    files = {
        "lib.py": "def helper(x):\n    return x + 1\n",
        "use.py": "from lib import helper\n\n\ndef use():\n    return helper(1)\n",
        "m.py": "from lib import helper\n\n\ndef run(xs):\n    return [helper(x) for x in xs]\n",
    }

    delta = _edit(temp_repo, files, {"lib.py": "def other():\n    return 0\n", **edits})

    assert ("use", "helper") in _dangling(delta)
    assert set(dangling) <= set(_dangling(delta))


# Each edit removes the callee and touches the caller's file, but the call
# stays, written under a name other than the callee's own: the body no
# longer naming the callee proves nothing.


def test_cgr_check_passes_a_callback_replaced_by_a_loop(temp_repo: Path) -> None:
    root = temp_repo
    before = "export function total(xs) { return xs.reduce((a, b) => a + b, 0); }\n"
    store, _updater = _index(root, {"tot.js": before})
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=x@x", "-c", "user.name=x", "commit", "-qm", "init"],
    ):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    (root / "tot.js").write_text(
        "export function total(xs) { let t = 0; for (const x of xs) t += x; return t; }\n",
        encoding="utf-8",
    )
    parsers, queries = load_parsers()

    delta = run_check(root, "HEAD", PROJECT, store, parsers, queries)

    assert delta["dangling_callers"] == []
    assert not has_findings(delta)


@pytest.mark.parametrize(
    ("files", "edits"),
    [
        pytest.param(
            {
                "lib.py": "def helper(x):\n    return x + 1\n",
                "m.py": "from lib import helper\n\n\ndef run(x):\n    return helper(x)\n",
            },
            {
                "lib.py": "def other():\n    return 0\n",
                "m.py": "def run(x):\n    return x + 1\n",
            },
            id="python-from-import",
        ),
        pytest.param(
            {
                "lib.py": "def helper(x):\n    return x + 1\n",
                "m.py": "from lib import helper as h\n\n\ndef run(x):\n    return h(x)\n",
            },
            {
                "lib.py": "def other():\n    return 0\n",
                "m.py": "def run(x):\n    return x + 1\n",
            },
            id="python-from-import-alias",
        ),
        pytest.param(
            {
                "lib.py": "def helper(x):\n    return x + 1\n",
                "m.py": "import lib as mod\n\n\ndef run(x):\n    return mod.helper(x)\n",
            },
            {
                "lib.py": "def other():\n    return 0\n",
                "m.py": "def run(x):\n    return x + 1\n",
            },
            id="python-module-import",
        ),
        pytest.param(
            {
                "util.js": "export function compute(x) {\n  return x + 1;\n}\n",
                "app.js": 'import { compute as calc } from "./util.js";\n\n'
                "export function run(x) {\n  return calc(x);\n}\n",
            },
            {
                "util.js": "export function other(x) {\n  return x;\n}\n",
                "app.js": "export function run(x) {\n  return x + 1;\n}\n",
            },
            id="js-named-import-alias",
        ),
    ],
)
def test_a_cross_file_helper_inlined_leaves_no_dangling_caller(
    temp_repo: Path,
    files: dict[str, str],
    edits: dict[str, str],
) -> None:
    delta = _edit(temp_repo, files, edits)

    assert delta["dangling_callers"] == []
    assert not has_findings(delta)


def test_cross_file_inlined_helper_still_reports_untouched_caller(
    temp_repo: Path,
) -> None:
    files = {
        "lib.py": "def helper(x):\n    return x + 1\n",
        "inlined.py": "from lib import helper\n\n\ndef done(x):\n    return helper(x)\n",
        "stale.py": "from lib import helper\n\n\ndef missed(x):\n    return helper(x)\n",
    }
    edits = {
        "lib.py": "def other():\n    return 0\n",
        "inlined.py": "def done(x):\n    return x + 1\n",
    }

    delta = _edit(temp_repo, files, edits)

    assert _dangling(delta) == [("missed", "helper")]


def test_cross_file_reexport_alias_and_wildcard_stay_dangling(
    temp_repo: Path,
) -> None:
    files = {
        "pkg/__init__.py": "from .lib import helper\n",
        "pkg/lib.py": "def helper(x):\n    return x + 1\n",
        "m.py": (
            "from pkg.lib import helper\n"
            "from pkg import helper as alias_h\n\n\n"
            "def run(x):\n    return helper(x) + alias_h(x)\n"
        ),
        "star.py": (
            "from pkg.lib import *\n"
            "from pkg.lib import helper\n\n\n"
            "def run_star(x):\n    return helper(x)\n"
        ),
        "other_star.py": (
            "from pkg.lib import helper\n"
            "from pkg import *\n\n\n"
            "def run_other_star(x):\n    return helper(x)\n"
        ),
    }
    edits = {
        "pkg/lib.py": "def other():\n    return 0\n",
        "m.py": (
            "from pkg import helper as alias_h\n\n\n"
            "def run(x):\n    return alias_h(x)\n"
        ),
        "star.py": "from pkg.lib import *\n\n\ndef run_star(x):\n    return x + 1\n",
        "other_star.py": (
            "from pkg import *\n\n\ndef run_other_star(x):\n    return x + 1\n"
        ),
    }

    delta = _edit(temp_repo, files, edits)

    assert ("run_star", "helper") in _dangling(delta)
    assert ("run_other_star", "helper") in _dangling(delta)
    # `m.py` still calls `alias_h`, which `_with_reexport_aliases` keeps tracked.
    assert ("run", "helper") in _dangling(delta)


def test_deleted_module_cjs_require_stays_dangling_while_clean_inline_clears(
    temp_repo: Path,
) -> None:
    files = {
        "util.js": "export function compute(x) {\n  return x + 1;\n}\n",
        "whole_req.ts": (
            'import { compute } from "./util";\n\n'
            "export function runWhole(x: number): number {\n  return compute(x);\n}\n"
        ),
        "ts_req.ts": (
            'import { compute } from "./util";\n\n'
            "export function runTsReq(x: number): number {\n  return compute(x);\n}\n"
        ),
        "destruct_req.ts": (
            'import { compute } from "./util";\n\n'
            "export function runDestruct(x: number): number {\n  return compute(x);\n}\n"
        ),
        "clean.ts": (
            'import { compute } from "./util";\n\n'
            "export function runClean(x: number): number {\n  return compute(x);\n}\n"
        ),
    }
    store, updater = _index(temp_repo, files)
    (temp_repo / "util.js").unlink()
    (temp_repo / "whole_req.ts").write_text(
        'const calc = require("./util");\n\n'
        "export function runWhole(x: number): number {\n  return calc(x);\n}\n",
        encoding="utf-8",
    )
    (temp_repo / "ts_req.ts").write_text(
        'import calc = require("./util");\n\n'
        "export function runTsReq(x: number): number {\n  return calc(x);\n}\n",
        encoding="utf-8",
    )
    (temp_repo / "destruct_req.ts").write_text(
        'const { compute: calc } = require("./util");\n\n'
        "export function runDestruct(x: number): number {\n  return calc(x);\n}\n",
        encoding="utf-8",
    )
    (temp_repo / "clean.ts").write_text(
        "export function runClean(x: number): number {\n  return x + 1;\n}\n",
        encoding="utf-8",
    )
    paths = ["clean.ts", "destruct_req.ts", "ts_req.ts", "util.js", "whole_req.ts"]

    delta = observe(
        store.fetch_all,
        PROJECT,
        paths,
        lambda: updater.reingest(paths),
        repo_root=temp_repo,
    )

    dangling = _dangling(delta)
    assert ("runWhole", "compute") in dangling
    assert ("runTsReq", "compute") in dangling
    assert ("runDestruct", "compute") in dangling
    assert ("runClean", "compute") not in dangling
