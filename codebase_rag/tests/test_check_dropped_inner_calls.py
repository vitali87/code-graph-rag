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
import sys
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_check import run_check
from codebase_rag.structural_delta import StructuralDelta, has_findings, observe
from evals.cgr_graph import _StatefulIngestor

PROJECT = "cl"

CARGO = '[package]\nname = "cl"\nversion = "0.1.0"\nedition = "2021"\n'
NESTED = (
    "def nested(xs):\n    def double(x):\n        return x * 2\n\n"
    "    return [double(x) for x in xs]\n"
)
SIBLING = "\n\ndef twice(x):\n    double = x * 2\n    return double\n"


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
    ("rel", "before", "after", "removed"),
    [
        pytest.param(
            "tot.js",
            "export function total(xs) { return xs.reduce((a, b) => a + b, 0); }\n",
            "export function total(xs) { let t = 0; for (const x of xs) t += x; return t; }\n",
            "total.anonymous_0_45",
            id="js-callback-to-loop",
        ),
        pytest.param(
            "n.js",
            "export function names(us) {\n  return us.map(function pick(u) {\n"
            "    return u.name;\n  });\n}\n",
            "export function names(us) {\n  return us.map((u) => u.name);\n}\n",
            "names.pick",
            id="js-named-function-to-arrow",
        ),
        pytest.param(
            "tot.py",
            NESTED + SIBLING,
            # `doubled` holds the name only as part of another identifier, and
            # the `double` below sits outside `nested`'s body.
            "def nested(xs):\n    doubled = [x * 2 for x in xs]\n    return doubled\n"
            + SIBLING,
            "nested.double",
            id="python-nested-def-inlined",
        ),
        pytest.param(
            "src/main.rs",
            "fn doubled(xs: &[i32]) -> Vec<i32> {\n    xs.iter().map(|x| x * 2).collect()\n}\n",
            "fn doubled(xs: &[i32]) -> Vec<i32> {\n    let mut out = Vec::new();\n"
            "    for x in xs {\n        out.push(x * 2);\n    }\n    out\n}\n",
            "anonymous_",
            id="rust-closure-to-loop",
        ),
    ],
)
def test_a_dropped_inner_function_leaves_no_dangling_caller(
    temp_repo: Path, rel: str, before: str, after: str, removed: str
) -> None:
    delta = _edit(temp_repo, {"Cargo.toml": CARGO, rel: before}, {rel: after})

    # Still listed as information; only no longer a finding.
    assert any(removed in qn for qn in delta["symbols"]["removed"]), delta["symbols"]
    assert delta["dangling_callers"] == []
    assert not has_findings(delta)


def test_a_nested_def_removed_while_its_call_stays_is_dangling(
    temp_repo: Path,
) -> None:
    # Negative: the body still calls `double`, which no longer exists.
    broken = NESTED.replace("    def double(x):\n        return x * 2\n\n", "")

    delta = _edit(temp_repo, {"tot.py": NESTED}, {"tot.py": broken})

    assert _dangling(delta) == [("nested", "double")]
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import tot; tot.nested([1])"],
        cwd=temp_repo,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )
    assert "NameError: name 'double' is not defined" in result.stderr


def test_a_helper_removed_with_its_only_call_is_not_dangling(temp_repo: Path) -> None:
    source = (
        "def helper(x):\n    return x + 1\n\n\n"
        "def run(xs):\n    return [helper(x) for x in xs]\n"
    )

    delta = _edit(
        temp_repo,
        {"m.py": source},
        {"m.py": "def run(xs):\n    return [x + 1 for x in xs]\n"},
    )

    assert delta["symbols"]["removed"] == [f"{PROJECT}.m.helper"]
    assert delta["dangling_callers"] == []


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
@pytest.mark.parametrize(
    ("files", "edits", "dangling"),
    [
        pytest.param(
            {
                "lib.py": "def helper(x):\n    return x + 1\n",
                "m.py": "from lib import helper as h\n\n\ndef run(x):\n    return h(x)\n",
            },
            {
                "lib.py": "def other():\n    return 0\n",
                "m.py": "from lib import helper as h\n\n\ndef run(x):\n    return h(x)\n"
                "\n\ndef extra():\n    return 0\n",
            },
            ("run", "helper"),
            id="python-import-alias",
        ),
        pytest.param(
            {
                "util.js": "export default function compute(x) {\n  return x + 1;\n}\n",
                "app.js": 'import calc from "./util.js";\n\n'
                "export function run(x) {\n  return calc(x);\n}\n",
            },
            {
                "util.js": "export function other(x) {\n  return x;\n}\n",
                "app.js": 'import calc from "./util.js";\n\n'
                "export function run(x) {\n  return calc(x);\n}\n\n"
                "export function extra() {\n  return 0;\n}\n",
            },
            ("run", "compute"),
            id="js-default-import",
        ),
        pytest.param(
            {
                "ser.js": "module.exports = function toText(v) {\n  return String(v);\n};\n",
                "app.js": 'const serialize = require("./ser");\n\n'
                "function run() {\n  return serialize(1);\n}\n"
                "module.exports = { run };\n",
            },
            {
                "ser.js": "module.exports = {};\n",
                "app.js": 'const serialize = require("./ser");\n\n'
                "function run() {\n  return serialize(2);\n}\n"
                "module.exports = { run };\n",
            },
            ("run", "toText"),
            id="commonjs-whole-module-require",
        ),
        pytest.param(
            {
                "m.py": "class Widget:\n    def __init__(self, x):\n        self.x = x\n\n\n"
                "def run():\n    return Widget(1)\n",
            },
            {
                "m.py": "class Widget:\n    pass\n\n\ndef run():\n    return Widget(2)\n",
            },
            ("run", "__init__"),
            id="python-implicit-constructor",
        ),
        pytest.param(
            {
                "m.py": "def helper(x):\n    return x + 1\n\n\n"
                "def run(x):\n    h = helper\n    return h(x)\n",
            },
            {"m.py": "def run(x):\n    return h(x)\n"},
            ("run", "helper"),
            id="python-local-alias",
        ),
    ],
)
def test_a_call_made_under_another_name_stays_dangling(
    temp_repo: Path,
    files: dict[str, str],
    edits: dict[str, str],
    dangling: tuple[str, str],
) -> None:
    delta = _edit(temp_repo, files, edits)

    assert dangling in _dangling(delta)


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


def test_cross_file_mixed_default_and_named_import_stays_dangling(
    temp_repo: Path,
) -> None:
    files = {
        "util.js": "export default function compute(x) {\n  return x + 1;\n}\n",
        "app.js": 'import calc, { compute } from "./util.js";\n\n'
        "export function run(x) {\n  return calc(x);\n}\n",
    }
    edits = {
        "util.js": "export function other(x) {\n  return x;\n}\n",
        "app.js": 'import calc from "./util.js";\n\n'
        "export function run(x) {\n  return calc(x);\n}\n",
    }

    delta = _edit(temp_repo, files, edits)

    assert ("run", "compute") in _dangling(delta)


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


def test_cross_file_inline_in_latin1_python_caller_leaves_no_dangling_caller(
    temp_repo: Path,
) -> None:
    before_caller = (
        "# -*- coding: latin-1 -*-\n"
        "# caf\xe9\n"
        "from lib import helper\n\n\n"
        "def run(x):\n    return helper(x)\n"
    )
    after_caller = (
        "# -*- coding: latin-1 -*-\n# caf\xe9\ndef run(x):\n    return x + 1\n"
    )
    (temp_repo / "lib.py").write_text(
        "def helper(x):\n    return x + 1\n", encoding="utf-8"
    )
    (temp_repo / "m.py").write_bytes(before_caller.encode("latin-1"))
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=temp_repo,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    (temp_repo / "lib.py").write_text("def other():\n    return 0\n", encoding="utf-8")
    (temp_repo / "m.py").write_bytes(after_caller.encode("latin-1"))

    delta = observe(
        store.fetch_all,
        PROJECT,
        ["lib.py", "m.py"],
        lambda: updater.reingest(["lib.py", "m.py"]),
        repo_root=temp_repo,
    )

    assert delta["dangling_callers"] == []
    assert not has_findings(delta)


def test_cross_file_renamed_barrel_reexport_and_whole_module_barrel_stay_dangling(
    temp_repo: Path,
) -> None:
    files = {
        "pkg/__init__.py": "from .lib import helper as renamed\n",
        "pkg/lib.py": "def helper(x):\n    return x + 1\n",
        "m.py": (
            "from pkg.lib import helper\n"
            "from pkg import renamed\n\n\n"
            "def run(x):\n    return helper(x) + renamed(x)\n"
        ),
        "mod_barrel.py": (
            "from pkg.lib import helper\n"
            "import pkg\n\n\n"
            "def run_mod(x):\n    return helper(x) + pkg.renamed(x)\n"
        ),
        "util.js": "export function add(x) {\n  return x + 1;\n}\n",
        "barrel.js": 'export { add as plus } from "./util.js";\n',
        "app.js": (
            'import { add } from "./util.js";\n'
            'import { plus } from "./barrel.js";\n\n'
            "export function runJs(x) {\n  return add(x) + plus(x);\n}\n"
        ),
    }
    edits = {
        "pkg/lib.py": "def other():\n    return 0\n",
        "m.py": "from pkg import renamed\n\n\ndef run(x):\n    return renamed(x)\n",
        "mod_barrel.py": "import pkg\n\n\ndef run_mod(x):\n    return pkg.renamed(x)\n",
        "util.js": "export function other(x) {\n  return x;\n}\n",
        "app.js": (
            'import { plus } from "./barrel.js";\n\n'
            "export function runJs(x) {\n  return plus(x);\n}\n"
        ),
    }

    delta = _edit(temp_repo, files, edits)

    dangling = _dangling(delta)
    assert ("run", "helper") in dangling
    assert ("run_mod", "helper") in dangling
    assert ("runJs", "add") in dangling


def test_cross_file_post_edit_import_realias_stays_dangling(
    temp_repo: Path,
) -> None:
    files = {
        "lib.py": "def helper(x):\n    return x + 1\n",
        "m.py": "from lib import helper\n\n\ndef run(x):\n    return helper(x)\n",
    }
    edits = {
        "lib.py": "def other():\n    return 0\n",
        "m.py": "from lib import helper as h\n\n\ndef run(x):\n    return h(x)\n",
    }

    delta = _edit(temp_repo, files, edits)

    assert ("run", "helper") in _dangling(delta)


def test_cross_file_deleted_module_realias_stays_dangling_while_clean_inline_passes(
    temp_repo: Path,
) -> None:
    files = {
        "lib.py": "def helper(x):\n    return x + 1\n",
        "realias.py": "from lib import helper\n\n\ndef kept(x):\n    return helper(x)\n",
        "clean.py": "from lib import helper\n\n\ndef gone(x):\n    return helper(x)\n",
    }
    store, updater = _index(temp_repo, files)
    (temp_repo / "lib.py").unlink()
    (temp_repo / "realias.py").write_text(
        "from lib import helper as h\n\n\ndef kept(x):\n    return h(x)\n",
        encoding="utf-8",
    )
    (temp_repo / "clean.py").write_text(
        "def gone(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    paths = ["clean.py", "lib.py", "realias.py"]

    delta = observe(
        store.fetch_all,
        PROJECT,
        paths,
        lambda: updater.reingest(paths),
        repo_root=temp_repo,
    )

    assert _dangling(delta) == [("kept", "helper")]


def test_cgr_check_retained_imports_and_latin1_cross_file_inlines_omit_dangling_callers(
    temp_repo: Path,
) -> None:
    files = {
        "helpers.py": "def helper(x):\n    return x + 1\n",
        "js_helpers.js": "export function helper(x) {\n  return x + 1;\n}\n",
        "named_caller.py": (
            "from helpers import helper\n\n\ndef named_caller(x):\n    return helper(x)\n"
        ),
        "aliased_caller.py": (
            "from helpers import helper as h\n\n\ndef aliased_caller(x):\n    return h(x)\n"
        ),
        "module_caller.py": (
            "import helpers as mod\n\n\ndef module_caller(x):\n    return mod.helper(x)\n"
        ),
        "js_named_caller.js": (
            'import { helper as h } from "./js_helpers.js";\n\n'
            "export function js_named_caller(x) {\n  return h(x);\n}\n"
        ),
    }
    latin_before = (
        "# -*- coding: latin-1 -*-\n"
        "# caf\xe9\n"
        "from helpers import helper\n\n\n"
        "def latin_caller(x):\n    return helper(x)\n"
    )
    latin_after = (
        "# -*- coding: latin-1 -*-\n"
        "# caf\xe9\n"
        "from helpers import helper\n\n\n"
        "def latin_caller(x):\n    return x + 1\n"
    )
    for rel, text in files.items():
        (temp_repo / rel).write_text(text, encoding="utf-8")
    (temp_repo / "latin_caller.py").write_bytes(latin_before.encode("latin-1"))
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=temp_repo,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=x@x", "-c", "user.name=x", "commit", "-qm", "init"],
    ):
        subprocess.run(["git", *args], cwd=temp_repo, check=True, capture_output=True)

    # Remove helpers while retaining imports in all callers (inlined bodies).
    (temp_repo / "helpers.py").write_text(
        "def other():\n    return 0\n", encoding="utf-8"
    )
    (temp_repo / "js_helpers.js").write_text(
        "export function other(x) {\n  return x;\n}\n", encoding="utf-8"
    )
    (temp_repo / "named_caller.py").write_text(
        "from helpers import helper\n\n\ndef named_caller(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    (temp_repo / "aliased_caller.py").write_text(
        "from helpers import helper as h\n\n\ndef aliased_caller(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    (temp_repo / "module_caller.py").write_text(
        "import helpers as mod\n\n\ndef module_caller(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    (temp_repo / "js_named_caller.js").write_text(
        'import { helper as h } from "./js_helpers.js";\n\n'
        "export function js_named_caller(x) {\n  return x + 1;\n}\n",
        encoding="utf-8",
    )
    (temp_repo / "latin_caller.py").write_bytes(latin_after.encode("latin-1"))

    delta = run_check(temp_repo, "HEAD", PROJECT, store, parsers, queries)

    assert delta["dangling_callers"] == []


def test_post_edit_module_value_alias_stays_dangling_while_sibling_inline_clears(
    temp_repo: Path,
) -> None:
    files = {
        "support.py": "VAL = 1\n",
        "lib.py": "import support\n\n\ndef helper(x):\n    return x + support.VAL\n",
        "m.py": "import lib\n\n\ndef run(x):\n    return lib.helper(x)\n",
        "util.js": "export function compute(x) {\n  return x + 1;\n}\n",
        "app.js": (
            'import { compute as calc } from "./util.js";\n\n'
            "export function runJs(x) {\n  return calc(x);\n}\n"
        ),
        "mixed.py": (
            "from lib import helper\n\n\n"
            "def inlined(x):\n    return helper(x)\n\n\n"
            "def untouched(x):\n    return helper(x)\n"
        ),
    }
    edits = {
        "lib.py": "import support\n",
        "m.py": "import lib\n\nh = lib.helper\n\n\ndef run(x):\n    return h(x)\n",
        "util.js": "export function other(x) {\n  return x;\n}\n",
        "app.js": (
            'import { compute as calc } from "./util.js";\n'
            "const h = calc;\n\n"
            "export function runJs(x) {\n  return h(x);\n}\n"
        ),
        "mixed.py": (
            "from lib import helper\n\n\n"
            "def inlined(x):\n    return x + 1\n\n\n"
            "def untouched(x):\n    return helper(x)\n"
        ),
    }

    delta = _edit(temp_repo, files, edits)

    dangling = _dangling(delta)
    assert ("run", "helper") in dangling
    assert ("runJs", "compute") in dangling
    assert ("untouched", "helper") in dangling
    assert ("inlined", "helper") not in dangling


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
