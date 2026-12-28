"""`cgr port check` (epic #3413): cross-language pairing, call/arity parity, CLI, and helpers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag.cli import app
from codebase_rag.config import settings
from codebase_rag.graph_dialects import DIALECT_SQLITE
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.port_parity import (
    PairReport,
    ParityReport,
    PortCheckError,
    PortScope,
    _Arity,
    _arity,
    _arity_parity,
    _Callable,
    _calls_parity,
    _merge_resolution,
    has_differences,
    normalize_name,
    parse_pairs,
    port_check,
)
from codebase_rag.services.graph_service import MemgraphIngestor

PROJECT = "port_fixture"

FIXTURE: dict[str, str] = {
    "py/geometry.py": (
        "def area(width, height):\n    return scale(width) * height\n\n\n"
        "def scale(value):\n    return value * 2\n\n\n"
        "def perimeter(width, height):\n    return 2 * (width + height)\n\n\n"
        "def label():\n    return 'shape'\n\n\n"
        "def only_in_python():\n    return 1\n\n\n"
        "class Shape:\n    def describe(self, prefix):\n        return prefix + label()\n"
    ),
    "py/tests/test_geometry.py": (
        "from py.geometry import area\n\n\ndef test_area():\n    assert area(1, 2) == 4\n"
    ),
    "rs/geometry.rs": (
        "pub fn area(width: i64, height: i64) -> i64 {\n    scale(width) * height\n}\n\n"
        "pub fn scale(value: i64) -> i64 {\n    value * 2\n}\n\n"
        "pub fn perimeter(width: i64) -> i64 {\n    4 * width\n}\n\n"
        'pub fn label() -> String {\n    String::from("shape")\n}\n\n'
        "pub fn only_in_rust() -> i64 {\n    1\n}\n\n"
        "pub struct Shape;\n\nimpl Shape {\n"
        '    pub fn describe(&self, prefix: &str) -> String {\n        format!("{}!", prefix)\n    }\n}\n'
    ),
    "py/jobs/nightly.py": "def run():\n    return 'nightly'\n",
    "py/jobs/weekly.py": "def run():\n    return 'weekly'\n",
    "rs/jobs.rs": 'pub fn run() -> &\'static str {\n    "nightly"\n}\n',
}

LAYOUTS = "port_layouts"
LAYOUT_FIXTURE: dict[str, str] = {
    "legacy/a/utils.py": "def run(x):\n    return x\n",
    "legacy/b/utils.py": "def run():\n    return 0\n",
    "legacy/lexer.py": "def tokenize(text):\n    return text\n",
    "rewrite/a/utils.rs": "pub fn run(x: i64) -> i64 {\n    x\n}\n",
    "rewrite/b/utils.rs": "pub fn run() -> i64 {\n    0\n}\n",
    "rewrite/cypher/lexer.rs": "pub fn tokenize(text: &str) -> &str {\n    text\n}\n",
}


def _qn(rel: str, project: str = PROJECT) -> str:
    return f"{project}.{rel}"


def _index(parent: Path, project: str, files: dict[str, str]) -> Path:
    root = parent / project
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    parsers, queries = load_parsers()
    with MemgraphIngestor(host="unused", port=0) as ingestor:
        ingestor.ensure_constraints()
        GraphUpdater(
            ingestor=ingestor,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            skip_embeddings=True,
            project_name=project,
        ).run(force=True)
    return root


@pytest.fixture
def indexed(temp_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    return _index(temp_repo, PROJECT, FIXTURE)


def _check(
    old: str = "py",
    new: str = "rs",
    pairs: Sequence[tuple[str, str]] = (),
    include_tests: bool = False,
    project: str = PROJECT,
) -> ParityReport:
    with MemgraphIngestor(host="unused", port=0) as ingestor:
        return port_check(
            ingestor.fetch_all,
            PortScope(project, old),
            PortScope(project, new),
            pairs,
            include_tests=include_tests,
        )


def _pair_of(report: ParityReport, old_qn: str) -> PairReport:
    (pair,) = [p for p in report["pairs"] if p["old"]["qualified_name"] == old_qn]
    return pair


def test_end_to_end_pairing_verdicts_ambiguity_tests_and_summary(
    indexed: Path,
) -> None:
    report = _check()

    area = _pair_of(report, _qn("py.geometry.area"))
    assert area["new"]["qualified_name"] == _qn("rs.geometry.area")
    assert area["paired_by"] == cs.PairedBy.MODULE
    assert area["verdict"] == cs.ParityVerdict.MATCH
    assert area["calls"]["verdict"] == cs.ParityVerdict.MATCH
    assert area["arity"] == {
        "verdict": cs.ParityVerdict.MATCH,
        "old": 2,
        "new": 2,
        "open": False,
    }
    assert (
        _pair_of(report, _qn("py.geometry.scale"))["verdict"] == cs.ParityVerdict.MATCH
    )

    perimeter = _pair_of(report, _qn("py.geometry.perimeter"))
    assert perimeter["verdict"] == cs.ParityVerdict.DIFFERS
    assert (perimeter["arity"]["old"], perimeter["arity"]["new"]) == (2, 1)

    describe = _pair_of(report, _qn("py.geometry.Shape.describe"))
    assert describe["arity"]["verdict"] == cs.ParityVerdict.MATCH
    assert describe["calls"]["verdict"] == cs.ParityVerdict.DIFFERS
    assert describe["calls"]["missing"] == [
        {
            "old": _qn("py.geometry.label"),
            "new": _qn("rs.geometry.label"),
            "resolution": cs.EdgeResolution.EXACT.value,
        }
    ]
    assert describe["calls"]["extra"] == []

    assert [r["qualified_name"] for r in report["old_only"]] == [
        _qn("py.geometry.only_in_python")
    ]
    assert [r["qualified_name"] for r in report["new_only"]] == [
        _qn("rs.geometry.only_in_rust")
    ]

    test_qn = _qn("py.tests.test_geometry.test_area")
    assert test_qn not in [r["qualified_name"] for r in report["old_only"]]
    assert test_qn in [
        r["qualified_name"] for r in _check(include_tests=True)["old_only"]
    ]

    summary = report["summary"]
    assert (summary["pairs"], summary["match"], summary["differs"]) == (5, 3, 2)
    assert summary["paired_by"] == {
        "explicit": 0,
        "module": 5,
        "container": 0,
        "name": 0,
    }
    assert (summary["old_only"], summary["new_only"], summary["ambiguous"]) == (1, 1, 1)
    assert has_differences(report)
    assert report["old"] == {
        "project": PROJECT,
        "scope": "py",
        "definitions": 8,
    }

    assert report["ambiguous"][0]["name"] == "run"
    paired = _check(pairs=[("nightly.run", "rs.jobs.run")])
    assert paired["ambiguous"] == []
    nightly = _pair_of(paired, _qn("py.jobs.nightly.run"))
    assert nightly["paired_by"] == cs.PairedBy.EXPLICIT
    assert nightly["verdict"] == cs.ParityVerdict.MATCH
    assert _qn("py.jobs.weekly.run") in [
        r["qualified_name"] for r in paired["old_only"]
    ]


def test_repeated_basenames_and_moved_module_pairing(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    _index(temp_repo, LAYOUTS, LAYOUT_FIXTURE)
    report = _check("legacy", "rewrite", project=LAYOUTS)
    assert report["ambiguous"] == []
    pairs = {
        p["old"]["qualified_name"]: (p["new"]["qualified_name"], p["paired_by"])
        for p in report["pairs"]
    }
    assert pairs == {
        _qn("legacy.a.utils.run", LAYOUTS): (
            _qn("rewrite.a.utils.run", LAYOUTS),
            cs.PairedBy.MODULE,
        ),
        _qn("legacy.b.utils.run", LAYOUTS): (
            _qn("rewrite.b.utils.run", LAYOUTS),
            cs.PairedBy.MODULE,
        ),
        _qn("legacy.lexer.tokenize", LAYOUTS): (
            _qn("rewrite.cypher.lexer.tokenize", LAYOUTS),
            cs.PairedBy.CONTAINER,
        ),
    }
    assert report["summary"]["match"] == 3


def test_scope_pair_refusals_and_cli_behavior(indexed: Path) -> None:
    for old, new in (("py", "py/jobs"), (".", "rs"), ("py/", "./py")):
        with pytest.raises(PortCheckError) as raised:
            _check(old, new)
        assert raised.value.exit_code == cs.PORT_EXIT_USAGE

    with pytest.raises(PortCheckError, match="lies under 'go'") as r_empty:
        _check("py", "go")
    assert r_empty.value.exit_code == cs.GRAPH_EXIT_UNKNOWN_TARGET

    with pytest.raises(PortCheckError, match="names 2 definitions") as r_amb:
        _check(pairs=[("run", "rs.jobs.run")])
    assert r_amb.value.exit_code == cs.GRAPH_EXIT_UNKNOWN_TARGET

    with pytest.raises(PortCheckError, match="more than once") as r_dup:
        _check(pairs=[("nightly.run", "rs.jobs.run"), ("weekly.run", "rs.jobs.run")])
    assert r_dup.value.exit_code == cs.PORT_EXIT_USAGE

    def _cli(*args: str) -> tuple[int, str, str]:
        res = CliRunner().invoke(
            app, ["port", "check", *args, "--project", PROJECT], prog_name="cgr"
        )
        return res.exit_code, res.stdout, res.stderr

    code, out, _ = _cli("py", "rs")
    assert code == 0
    assert json.loads(out)["summary"]["pairs"] == 5

    code, out, _ = _cli("py", "rs", "--fail-on-found")
    assert code == cs.PORT_EXIT_DIFFERS
    assert json.loads(out)["summary"]["differs"] == 2

    code, out, err = _cli("py", "rs", "--new-project", "nope__00000000")
    assert code == cs.GRAPH_EXIT_UNKNOWN_PROJECT
    assert out == ""
    assert "nope__00000000" in err

    code, out, err = _cli("py", "rs", "--pair", "nightly.run")
    assert code == cs.PORT_EXIT_USAGE
    assert out == ""
    assert "OLD=NEW" in err


def test_parity_helpers_normalization_calls_and_arity() -> None:
    for name, expected in (
        ("read_number", "read_number"),
        ("_read_number", "read_number"),
        ("readNumber", "read_number"),
        ("ReadNumber", "read_number"),
        ("HTTPServer", "http_server"),
        ("parseHTTP", "parse_http"),
        ("__init__", "init"),
        ("__", "__"),
    ):
        assert normalize_name(name) == expected

    assert parse_pairs(["a.f = b.g", "x=y"]) == [("a.f", "b.g"), ("x", "y")]
    for bad in ("a.f", "=b", "a="):
        with pytest.raises(PortCheckError, match="OLD=NEW"):
            parse_pairs([bad])

    twins = {"old.f": "new.f", "old.g": "new.g"}
    rev = {v: k for k, v in twins.items()}
    heur, exact = cs.EdgeResolution.HEURISTIC.value, cs.EdgeResolution.EXACT.value
    assert (
        _calls_parity({"old.f": heur}, {}, twins, rev)["verdict"]
        == cs.ParityVerdict.UNKNOWN
    )
    assert (
        _calls_parity({"old.f": heur}, {"new.g": exact}, twins, rev)["verdict"]
        == cs.ParityVerdict.DIFFERS
    )
    assert (
        _calls_parity({"old.f": exact}, {"new.f": heur}, twins, rev)["verdict"]
        == cs.ParityVerdict.MATCH
    )
    unpaired = _calls_parity({"old.helper": exact}, {"new.inlined": exact}, {}, {})
    assert unpaired["verdict"] == cs.ParityVerdict.MATCH
    assert unpaired["unpaired_old"] == ["old.helper"]
    assert unpaired["unpaired_new"] == ["new.inlined"]

    callees: dict[str, str | None] = {}
    for res in (heur, exact, cs.EdgeResolution.OVERLOAD.value):
        _merge_resolution(callees, "f", res)
    assert callees == {"f": exact}

    def _c(
        path: str,
        label: str = cs.NodeLabel.FUNCTION.value,
        dec: tuple[str, ...] = (),
        decl: int = 0,
    ) -> _Callable:
        return _Callable("p.m.f", label, "f", "m", path, 1, dec, decl)

    method = cs.NodeLabel.METHOD.value
    assert _arity(_c("m.py", method, decl=2), ("self", "x")) == _Arity(1, False)
    assert _arity(_c("m.py", method, ("@staticmethod",), decl=1), ("x",)) == _Arity(
        1, False
    )
    assert _arity(_c("m.rs", method), ("self", "x")) == _Arity(1, False)
    assert _arity(_c("m.cs"), ("this s", "n?")) == _Arity(1, False)

    for path, positional, fixed in (
        ("m.js", ("self",), 1),
        ("m.go", ("self", "x"), 2),
        ("m.ts", ("this s",), 1),
        ("m.java", ("self",), 1),
    ):
        assert _arity(_c(path), positional) == _Arity(fixed, False)

    star = _arity(_c("m.py", method, decl=2), ("self",))
    assert star == _Arity(0, True)
    assert _arity(_c("m.ts"), ("a", "...rest")) == _Arity(1, True)
    assert _arity_parity(star, _Arity(1, False))["verdict"] == cs.ParityVerdict.UNKNOWN
    assert _arity(_c("m.lua"), None) is None
    assert _arity_parity(None, _Arity(2, False)) == {
        "verdict": cs.ParityVerdict.UNKNOWN,
        "old": None,
        "new": 2,
        "open": False,
    }
