# change_signature on JavaScript definitions (issue #1908), end to end
# against a real index of a small fixture repo. The header and site rules
# themselves are covered in test_signature_js.py and test_signature_js_bind.py.

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.editing.signature import change_signature
from codebase_rag.editing.signature_spec import SignatureRefused, SignatureReport
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "sigjs"
UTIL = "lib/util.js"
APP = "lib/app.js"
HELPER = f"{PROJECT}.lib.util.helper"
AREA = f"{PROJECT}.lib.util.Shape.area"
UTIL_SOURCE = (
    "function helper(a, b = 'x') {\n  return String(a) + b;\n}\n\n"
    "class Shape {\n  area(scale, pad = 0) {\n    return scale + pad;\n  }\n}\n\n"
    "module.exports = { helper, Shape };\n"
)
APP_SOURCE = (
    "const { helper, Shape } = require('./util');\n\n"
    "function run() {\n  return helper(2);\n}\n\n"
    "function runBoth() {\n  return helper(3, 'z') + new Shape().area(1, 2);\n}\n"
)


def _indexed(temp_repo: Path, util: str = UTIL_SOURCE, app: str = APP_SOURCE) -> Path:
    root = temp_repo / PROJECT
    for rel, text in {UTIL: util, APP: app}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    _STORES[root] = store
    return root


_STORES: dict[Path, _StatefulIngestor] = {}


def _change(
    root: Path,
    qn: str,
    new_params: list[str],
    mapping: dict[str, str] | None = None,
) -> SignatureReport:
    return change_signature(
        root, _STORES[root].fetch_all, PROJECT, qn, new_params, mapping
    )


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


def test_js_signature_edits_add_reorder_override_and_void_0(temp_repo: Path) -> None:
    # Add parameter to function and method.
    r1 = _indexed(temp_repo / "add")
    rep1 = _change(r1, HELPER, ["a", "n", "b"], {"n": "=1"})
    assert rep1.applied
    assert "function helper(a, n, b = 'x') {" in _read(r1, UTIL)
    assert "return helper(2, 1);" in _read(r1, APP)
    assert "return helper(3, 1, 'z')" in _read(r1, APP)

    r2 = _indexed(temp_repo / "method")
    rep2 = _change(r2, AREA, ["scale", "pad = 0", "unit = 'px'"], {"unit": "='em'"})
    assert rep2.applied
    assert "  area(scale, pad = 0, unit = 'px') {" in _read(r2, UTIL)
    assert "new Shape().area(1, 2, 'em')" in _read(r2, APP)

    # Override hierarchy keeps per-override default for `$a`.
    r3 = _indexed(
        temp_repo / "override",
        util=(
            "class Base {\n  f($a = 1) {\n    return $a;\n  }\n}\n\n"
            "class Sub extends Base {\n  f($a = 2) {\n    return $a * 2;\n  }\n}\n\n"
            "module.exports = { Base, Sub };\n"
        ),
        app=(
            "const { Base, Sub } = require('./util');\n\n"
            "function run() {\n  return new Base().f() + new Sub().f();\n}\n"
        ),
    )
    rep3 = _change(r3, f"{PROJECT}.lib.util.Base.f", ["$a", "n = 0"])
    assert rep3.applied
    assert len(rep3.hierarchy) == 2
    assert "  f($a = 1, n = 0) {\n    return $a;" in _read(r3, UTIL)
    assert "  f($a = 2, n = 0) {\n    return $a * 2;" in _read(r3, UTIL)

    # Reorder swaps arguments; skipped default uses `void 0`; required after defaulted works.
    r4 = _indexed(
        temp_repo / "swap",
        util="function helper(a, b) {\n  return a - b;\n}\nmodule.exports = { helper };\n",
        app="const { helper } = require('./util');\nconst x = 1;\nconst y = 2;\n"
        "function run() {\n  return helper(x, y);\n}\n",
    )
    assert _change(r4, HELPER, ["b", "a"]).applied
    assert "function helper(b, a) {" in _read(r4, UTIL)
    assert "return helper(y, x);" in _read(r4, APP)

    r5 = _indexed(temp_repo / "void0")
    assert _change(r5, HELPER, ["a", "b = 'x'", "c = 0"], {"c": "=5"}).applied
    assert "return helper(2, void 0, 5);" in _read(r5, APP)

    r6 = _indexed(
        temp_repo / "req_after_def",
        util="function helper(a = 1, b) {\n  return a + b;\n}\nmodule.exports = { helper };\n",
        app="const { helper } = require('./util');\nfunction run() {\n  return helper(2, 3);\n}\n",
    )
    assert _change(r6, HELPER, ["a = 1", "b", "c"], {"c": "=4"}).applied
    assert "function helper(a = 1, b, c) {" in _read(r6, UTIL)
    assert "return helper(2, 3, 4);" in _read(r6, APP)


def test_js_signature_refusals(temp_repo: Path) -> None:
    root = _indexed(temp_repo / "basic")
    with pytest.raises(SignatureRefused, match="not one JavaScript expression"):
        _change(root, HELPER, ["a", "n", "b"], {"n": "=1, 2"})
    with pytest.raises(SignatureRefused, match="still uses `b`"):
        _change(root, HELPER, ["a"])
    assert _read(root, UTIL) == UTIL_SOURCE
    assert _read(root, APP) == APP_SOURCE

    strict_util = (
        "function helper(a) {\n  'use strict';\n  return a;\n}\n"
        "module.exports = { helper };\n"
    )
    strict_app = "const { helper } = require('./util');\nfunction run() {\n  return helper(1);\n}\n"
    r_strict = _indexed(temp_repo / "strict", util=strict_util, app=strict_app)
    with pytest.raises(SignatureRefused, match="'use strict' directive"):
        _change(r_strict, HELPER, ["a", "n = 0"])
    assert _read(r_strict, UTIL) == strict_util

    for idx, (params, reason) in enumerate(
        (
            ("(a = 1, b = a)", "the default of b reads `a`"),
            ("(a = f(), b = g())", "would run in the other order"),
        )
    ):
        util = (
            "function f() { return 1; }\nfunction g() { return 2; }\n"
            f"function helper{params} {{\n  return b;\n}}\nmodule.exports = {{ helper }};\n"
        )
        app = "const { helper } = require('./util');\nfunction run() {\n  return helper();\n}\n"
        r = _indexed(temp_repo / f"def_{idx}", util=util, app=app)
        with pytest.raises(SignatureRefused, match=reason):
            _change(r, HELPER, ["b", "a"])
        assert _read(r, UTIL) == util
        assert _read(r, APP) == app


def test_js_unmapped_positional_sites(temp_repo: Path) -> None:
    for idx, (call, reason) in enumerate(
        (
            ("helper(...xs)", "cannot be read positionally"),
            ("helper(1, 2, 3)", "passes 3"),
            ("helper(first(), second())", "in another order"),
        )
    ):
        app = (
            "const { helper } = require('./util');\nconst xs = [1];\n"
            "function first() { return 1; }\nfunction second() { return 2; }\n"
            f"function run() {{\n  return {call};\n}}\n"
        )
        root = _indexed(
            temp_repo / f"unmapped_{idx}",
            util="function helper(a, b) {\n  return a - b;\n}\nmodule.exports = { helper };\n",
            app=app,
        )
        report = _change(root, HELPER, ["b", "a"])
        assert [site.reason for site in report.unmapped if reason in site.reason], call
        assert f"return {call};" in _read(root, APP)
