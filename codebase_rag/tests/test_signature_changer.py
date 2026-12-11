"""`change_signature` planning, apply/preview, refusals, unmapped sites, and receiver detection (#1533)."""

from __future__ import annotations

from pathlib import Path

import pytest
import tree_sitter_python as tspython
from tree_sitter import Language, Parser

from codebase_rag import constants as cs
from codebase_rag.editing.patcher import Patcher
from codebase_rag.editing.signature import (
    SignatureChanger,
    _binds_its_receiver,
    _passes_receiver,
    change_signature,
)
from codebase_rag.editing.signature_spec import SignatureRefused, _Edit, _Header
from codebase_rag.graph_query import CallSiteRow
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "sigchange"
UTIL = "pkg/util.py"
APP = "pkg/app.py"
HELPER = f"{PROJECT}.pkg.util.helper"
FILES: dict[str, str] = {
    "pkg/__init__.py": "",
    UTIL: "def helper(a: int, b: str = 'x') -> str:\n    return b * a\n",
    APP: (
        "from pkg.util import helper\n\n\n"
        "def run():\n    return helper(2)\n\n\n"
        "def run_both():\n    return helper(3, 'z')\n"
    ),
}
SHAPES = "pkg/shapes.py"
SHAPES_SOURCE = (
    "class Base:\n    def f(self, a, b=0):\n        return a - b\n\n"
    "    @classmethod\n    def make(cls, a, b=0):\n        return a - b\n\n\n"
    "def through_class(obj):\n    return Base.f(obj, 5)\n\n\n"
    "def through_type(obj):\n    return type(obj).f(obj, 5)\n\n\n"
    "def through_instance():\n    return Base().f(5)\n\n\n"
    "def classmethod_through_class():\n    return Base.make(5)\n"
)
BASE_F = f"{PROJECT}.pkg.shapes.Base.f"
BASE_MAKE = f"{PROJECT}.pkg.shapes.Base.make"


def _indexed(
    parent: Path, files: dict[str, str]
) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = parent / PROJECT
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


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


def test_apply_dry_run_plan_and_parse_rollback(tmp_path: Path) -> None:
    # 1. Dry-run returns diff & unmapped site without writing disk.
    r1, st1, u1 = _indexed(tmp_path / "r1", FILES)
    before = {rel: _read(r1, rel) for rel in (UTIL, APP)}
    dry = change_signature(
        r1, st1.fetch_all, PROJECT, HELPER, ["b: str", "a: int"], dry_run=True
    )
    assert not dry.applied
    assert dry.files == (APP, UTIL)
    assert "+def helper(b: str, a: int) -> str:" in dry.diff
    assert "+    return helper('z', 3)" in dry.diff
    assert [(s.owner, s.reason) for s in dry.unmapped] == [
        (f"{PROJECT}.pkg.app.run", cs.SIGNATURE_SITE_NO_VALUE.format(name="b"))
    ]
    assert {rel: _read(r1, rel) for rel in (UTIL, APP)} == before

    # 2. Plan lists edits without staging.
    changer = SignatureChanger(r1, st1.fetch_all, PROJECT)
    plan_rep, edits = changer.plan(
        HELPER, ["a", "text: str = 'x'"], {"text": "b"}, False
    )
    assert plan_rep.old_params == ("a", "b")
    assert plan_rep.new_params == ("a", "text")
    assert plan_rep.message == cs.SIGNATURE_PLANNED.format(count=2, skipped=0)
    assert sorted(e.text for e in edits) == ["(a: int, text: str = 'x')", "text"]
    assert {e.path for e in edits} == {UTIL}
    assert _read(r1, UTIL) == FILES[UTIL]

    # 3. Unparsable rewrite is rejected in preview and rolled back on apply.
    bad_args = (r1, st1.fetch_all, PROJECT, HELPER, ["a", "n", "b"], {"n": "=)"})
    assert change_signature(
        *bad_args, dry_run=True
    ).message == cs.SIGNATURE_PARSE_FAILED.format(files=APP)
    bad_apply = change_signature(*bad_args)
    assert not bad_apply.applied
    assert bad_apply.message == cs.SIGNATURE_PARSE_FAILED.format(files=APP)
    assert _read(r1, APP) == FILES[APP]
    assert _read(r1, UTIL) == FILES[UTIL]

    # 4. Apply with reingest rewrites definition + sites under contract.
    rep = change_signature(
        r1,
        st1.fetch_all,
        PROJECT,
        HELPER,
        ["a", "n: int", "b"],
        {"n": "=1"},
        reingest=u1.reingest,
    )
    assert rep.applied
    assert rep.transaction_id
    assert set(rep.files) == {UTIL, APP}
    assert rep.verdict is not None
    assert rep.verdict.ok
    assert "def helper(a: int, n: int, b: str = 'x') -> str:" in _read(r1, UTIL)
    assert "return helper(2, 1)" in _read(r1, APP)
    assert "return helper(3, 1, 'z')" in _read(r1, APP)
    assert [s.kind for s in rep.sites] == ["definition", "call", "call"]

    # 5. Apply without reingest skips contract; defaulted param touches only definition.
    r2, st2, _ = _indexed(tmp_path / "r2", FILES)
    rep2 = change_signature(r2, st2.fetch_all, PROJECT, HELPER, ["a", "b", "c=None"])
    assert rep2.applied
    assert rep2.verdict is None
    assert rep2.files == (UTIL,)
    assert "def helper(a: int, b: str = 'x', c=None) -> str:" in _read(r2, UTIL)


def test_refusals_body_reads_shadowing_types_headers_and_disk_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _ = _indexed(tmp_path / "base", FILES)

    with pytest.raises(SignatureRefused, match="No definition named"):
        change_signature(
            root, store.fetch_all, PROJECT, f"{PROJECT}.pkg.util.nothing", ["a"]
        )
    with pytest.raises(SignatureRefused, match="Cannot drop parameter b"):
        change_signature(root, store.fetch_all, PROJECT, HELPER, ["a"])
    with pytest.raises(SignatureRefused, match="does not fit the declared type"):
        change_signature(
            root, store.fetch_all, PROJECT, HELPER, ["a", "n: int", "b"], {"n": "='x'"}
        )
    _target = SignatureChanger(root, store.fetch_all, PROJECT)
    _arg_2 = [_Edit(UTIL, (0, 10_000), "x")]
    _arg_3 = Patcher(root)
    with pytest.raises(SignatureRefused, match="Cannot stage the signature change"):
        _target._stage(_arg_2, _arg_3)

    # File changed between planning and staging is refused.
    changed_app = "# line added\n" + FILES[APP]
    orig_stage = SignatureChanger._stage
    with monkeypatch.context() as mp:

        def race(self: SignatureChanger, *args: object) -> object:
            (root / APP).write_text(changed_app, encoding="utf-8")
            return orig_stage(self, *args)  # type: ignore[arg-type]

        mp.setattr(SignatureChanger, "_stage", race)
        with pytest.raises(SignatureRefused, match="changed on disk after"):
            change_signature(
                root, store.fetch_all, PROJECT, HELPER, ["a", "n", "b"], {"n": "=1"}
            )
    assert _read(root, APP) == changed_app
    assert _read(root, UTIL) == FILES[UTIL]

    # Moved definition & deleted file refused.
    (root / UTIL).write_text("\n\n\n\n" + FILES[UTIL], encoding="utf-8")
    with pytest.raises(SignatureRefused, match="Could not locate the definition"):
        change_signature(root, store.fetch_all, PROJECT, HELPER, ["a"])
    (root / UTIL).unlink()
    with pytest.raises(SignatureRefused, match="cannot be read"):
        change_signature(root, store.fetch_all, PROJECT, HELPER, ["a"])

    # Unsupported language refused.
    r_lean, st_lean, _ = _indexed(
        tmp_path / "lean",
        {"web/lib.lean": "def helper (a : Nat) (b : Nat) : Nat := a + b\n"},
    )
    with pytest.raises(SignatureRefused, match="does not support yet"):
        change_signature(
            r_lean, st_lean.fetch_all, PROJECT, f"{PROJECT}.web.lib.helper", ["b", "a"]
        )

    # Adding a parameter shadowed in body or nested scope is refused; keyword label is allowed.
    for idx, body in enumerate(
        (
            "    return len(a)\n",
            "    def inner():\n        return len(a)\n    return inner()\n",
        )
    ):
        src = f"def helper(a):\n{body}"
        rs, sts, _ = _indexed(tmp_path / f"sh{idx}", {"pkg/__init__.py": "", UTIL: src})
        with pytest.raises(SignatureRefused, match="Cannot add parameter len"):
            change_signature(rs, sts.fetch_all, PROJECT, HELPER, ["a", "len=None"])
        assert _read(rs, UTIL) == src

    r_kw, st_kw, _ = _indexed(
        tmp_path / "kw",
        {"pkg/__init__.py": "", UTIL: "def helper(a):\n    return dict(len=a)\n"},
    )
    assert change_signature(
        r_kw, st_kw.fetch_all, PROJECT, HELPER, ["a", "len=None"]
    ).applied
    assert "def helper(a, len=None):" in _read(r_kw, UTIL)

    # Invalid Python headers (default ordering & duplicate receiver) refused.
    hier = (
        "class Base:\n    def f(self, a, b=1, c=2):\n        return a + b + c\n\n\n"
        "class Sub(Base):\n    def f(self, a, b, c=2):\n        return a * b * c\n"
    )
    rh, sth, _ = _indexed(tmp_path / "hdr", {"pkg/__init__.py": "", SHAPES: hier})
    for new_params, err in (
        (["a", "c", "b"], "parameter without a default follows"),
        (["a", "b", "c", "self=None"], "duplicate argument 'self'"),
    ):
        with pytest.raises(SignatureRefused, match="is not valid Python") as exc:
            change_signature(rh, sth.fetch_all, PROJECT, BASE_F, new_params)
        assert err in str(exc.value)
        assert _read(rh, SHAPES) == hier


def test_unmapped_sites_side_effects_generators_and_unreadable_rows(
    tmp_path: Path,
) -> None:
    # Dropped side-effecting argument vs inert arg.
    r_eff, st_eff, _ = _indexed(
        tmp_path / "eff",
        {
            "pkg/__init__.py": "",
            UTIL: "def helper(a, b):\n    return a\n",
            APP: (
                "from pkg.util import helper\n\n\ndef save():\n    return 1\n\n\n"
                "def run():\n    return helper(1, save())\n\n\n"
                "def run_inert(x):\n    return helper(1, x)\n"
            ),
        },
    )
    rep_eff = change_signature(
        r_eff, st_eff.fetch_all, PROJECT, HELPER, ["a"], dry_run=True
    )
    assert [(s.owner, s.reason) for s in rep_eff.unmapped] == [
        (f"{PROJECT}.pkg.app.run", cs.SIGNATURE_SITE_DROPS_EFFECT.format(text="save()"))
    ]
    assert [ln for ln in rep_eff.diff.splitlines() if ln.startswith("+ ")] == [
        "+    return helper(1)"
    ]

    # Generator argument unmapped.
    r_gen, st_gen, _ = _indexed(
        tmp_path / "gen",
        {
            "pkg/__init__.py": "",
            UTIL: "def helper(xs):\n    return list(xs)\n",
            APP: "from pkg.util import helper\n\n\ndef run():\n    return helper(x for x in range(3))\n",
        },
    )
    rep_gen = change_signature(
        r_gen, st_gen.fetch_all, PROJECT, HELPER, ["xs", "n=0"], dry_run=True
    )
    assert [s.reason.split("`")[0] for s in rep_gen.unmapped] == [
        "arguments cannot be read positionally: "
    ]

    # All 6 unreadable/untrusted call-site rows rejected by _consider.
    r_row, st_row, _ = _indexed(tmp_path / "rows", FILES)
    changer = SignatureChanger(r_row, st_row.fetch_all, PROJECT)
    patcher = Patcher(r_row)
    header = changer._header(HELPER, patcher)
    base_row: dict[str, object] = {
        "label": "Function",
        "qualified_name": f"{PROJECT}.pkg.app.run",
        "path": APP,
        "line": 5,
        "col": 11,
        "end_line": 5,
        "end_col": 20,
        "arg_count": 1,
        "kwarg_names": [],
        "resolution": cs.EdgeResolution.EXACT.value,
        "depth": 1,
        "through": HELPER,
    }
    for overrides, prefix in (
        ({"line": None, "resolution": None}, "site carries no location (dynamic)"),
        ({"resolution": "heuristic"}, "site was resolved by heuristic"),
        ({"path": "web/app.js"}, "web/app.js is not in the definition's language"),
        ({"path": "pkg/gone.py"}, "file cannot be read"),
        ({"line": 4, "col": 0}, "no call found at the recorded position"),
        ({"end_col": 99}, "no call found at the recorded position"),
    ):
        cands: list = []
        unmapped: list = []
        row: CallSiteRow = {**base_row, **overrides}  # type: ignore[assignment]
        changer._consider(row, header, header.params, False, patcher, cands, unmapped)
        assert cands == []
        assert len(unmapped) == 1
        assert unmapped[0].reason.startswith(prefix)


def test_explicit_receiver_calls_alias_and_classmethod(tmp_path: Path) -> None:
    r1, st1, _ = _indexed(
        tmp_path / "r1", {"pkg/__init__.py": "", SHAPES: SHAPES_SOURCE}
    )
    rep1 = change_signature(
        r1, st1.fetch_all, PROJECT, BASE_F, ["a", "n", "b"], {"n": "=9"}
    )
    assert rep1.applied
    text1 = _read(r1, SHAPES)
    assert "def f(self, a, n, b=0):" in text1
    assert "return Base().f(5, 9)" in text1
    assert "return Base.f(obj, 5)" in text1
    assert "return type(obj).f(obj, 5)" in text1
    reasons = {s.owner.rsplit(".", 1)[-1]: s.reason for s in rep1.unmapped}
    assert set(reasons) <= {"through_class", "through_type"}
    assert reasons["through_class"] == (
        cs.SIGNATURE_SITE_EXPLICIT_RECEIVER.format(text="Base.f(obj, 5)")
    )

    use = "pkg/use.py"
    r2, st2, _ = _indexed(
        tmp_path / "r2",
        {
            "pkg/__init__.py": "",
            SHAPES: "class Base:\n    def f(self, a, b=0):\n        return a - b\n",
            use: "from pkg.shapes import Base as base\n\n\ndef through_alias(obj):\n    return base.f(obj, 5)\n",
        },
    )
    rep2 = change_signature(
        r2, st2.fetch_all, PROJECT, BASE_F, ["a", "n", "b"], {"n": "=9"}
    )
    assert rep2.applied
    assert "return base.f(obj, 5)" in _read(r2, use)
    assert [s.reason for s in rep2.unmapped] == [
        cs.SIGNATURE_SITE_EXPLICIT_RECEIVER.format(text="base.f(obj, 5)")
    ]

    r3, st3, _ = _indexed(
        tmp_path / "r3", {"pkg/__init__.py": "", SHAPES: SHAPES_SOURCE}
    )
    rep3 = change_signature(
        r3, st3.fetch_all, PROJECT, BASE_MAKE, ["a", "n", "b"], {"n": "=9"}
    )
    assert rep3.applied
    assert rep3.unmapped == ()
    assert "return Base.make(5, 9)" in _read(r3, SHAPES)


def test_passes_receiver_and_binds_receiver_helpers() -> None:
    py = Parser(Language(tspython.language()))
    for expr, method_qn, explicit in (
        ("Base.f(obj, 5)", "p.m.Base.f", True),
        ("pkg.Sub.f(obj, 5)", "p.m.Base.f", True),
        ("cls.f(obj, 5)", "p.m.Base.f", True),
        ("type(obj).f(obj, 5)", "p.m.Base.f", True),
        ("obj.__class__.f(obj, 5)", "p.m.Base.f", True),
        ("widget.f(obj, 5)", "p.m.widget.f", True),
        ("obj.f(5)", "p.m.Base.f", False),
        ("self.helper.f(5)", "p.m.Base.f", False),
        ("LOGGER.f(5)", "p.m.Base.f", False),
        ("Base().f(5)", "p.m.Base.f", False),
        ("super().f(5)", "p.m.Base.f", False),
        ("items[0].f(5)", "p.m.Base.f", False),
        ("f(5)", "f", False),
    ):
        src = expr.encode()
        call = py.parse(src).root_node.named_children[0].named_children[0]
        assert _passes_receiver(call, src, method_qn) is explicit, expr

    for imports, name, explicit in (
        ("from pkg.shapes import Base as base", "base", True),
        ("from pkg.shapes import Base as B", "B", True),
        ("from pkg.shapes import widget as base", "base", False),
        ("import pkg.shapes as base", "base", False),
        ("from pkg.shapes import Base", "base", False),
    ):
        src = f"{imports}\n{name}.f(obj, 5)\n".encode()
        call = py.parse(src).root_node.named_children[-1].named_children[0]
        assert _passes_receiver(call, src, "p.m.Base.f") is explicit, (imports, name)

    for receiver, binds in (
        (None, False),
        ("self", True),
        ("self: 'Base'", True),
        ("cls", False),
    ):
        assert (
            _binds_its_receiver(
                _Header("q", "m.py", (0, 0), 1, 0, receiver, [], None, b"")
            )
            is binds
        )  # type: ignore[arg-type]
