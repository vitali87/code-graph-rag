"""The reference graphs are deterministic, host-independent, and manifest-backed."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import canonical, difference, read_graph, write_graph
from codebase_rag.types_defs import ExportRecord, ReferenceRepo
from scripts import reference_graphs
from scripts.reference_graphs import (
    REFERENCE_DIR,
    _index_env,
    cgr_command,
    environment_path,
    graph_path,
    load_manifest,
)

ROOT = Path("/work/checkout/demo")
_COMMIT = re.compile(r"[0-9a-f]{40}")
WORKFLOW = reference_graphs.PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
_SEP = cs.REFERENCE_FIELD_SEPARATOR
_SCRIPT = "scripts/reference_graphs.py"
ENVIRONMENT = sorted(
    [
        f"{cs.LanguageTier.AST_GREP}{_SEP}bash",
        f"{cs.LanguageTier.AST_GREP}{_SEP}ruby",
        f"{cs.LanguageTier.TREE_SITTER}{_SEP}c",
        f"{cs.LanguageTier.TREE_SITTER}{_SEP}python",
    ]
)
WITHOUT_AST_GREP = [
    line for line in ENVIRONMENT if not line.startswith(cs.LanguageTier.AST_GREP)
]

_SELECTION_CGR = (
    "import json, os, sys\n"
    "out = sys.argv[sys.argv.index('-o') + 1]\n"
    "export = {'nodes': [], 'relationships': [], 'selection': os.environ.get('CGR_INDEX_ENGINE')}\n"
    "with open(out, 'w', encoding='utf-8') as file:\n"
    "    json.dump(export, file)\n"
)


def _export(order: list[int]) -> ExportRecord:
    project, folder, function, method = order
    return {
        "nodes": [
            {
                "node_id": function,
                "labels": ["Function"],
                "properties": {
                    "qualified_name": "demo.app.main",
                    "name": "main",
                    "path": "app.py",
                    "start_line": 1,
                },
            },
            {
                "node_id": project,
                "labels": ["Project"],
                "properties": {
                    "name": "demo",
                    "root_path": str(ROOT),
                    "last_synced_at": "2026-11-18T13:14:10+00:00",
                },
            },
            {
                "node_id": folder,
                "labels": ["Folder"],
                "properties": {
                    "absolute_path": f"{ROOT}/pkg",
                    "path": "pkg",
                    "name": "pkg",
                },
            },
            {
                "node_id": method,
                "labels": ["Method"],
                "properties": {"qualified_name": "demo.app.C.run", "name": "run"},
            },
        ],
        "relationships": [
            {
                "from_id": project,
                "to_id": folder,
                "type": "CONTAINS_FOLDER",
                "properties": {},
            },
            {
                "from_id": function,
                "to_id": method,
                "type": "CALLS",
                "properties": {"line": 2, "resolution": "exact"},
            },
        ],
    }


def _not_indexed(repo: ReferenceRepo, cache: Path) -> Path:
    raise AssertionError(f"{repo['name']} fetched on a machine that cannot compare")


def _machine(
    monkeypatch: pytest.MonkeyPatch, environment: list[str], graph: list[str]
) -> None:
    monkeypatch.setattr(reference_graphs, "_runs_this_python", lambda _cgr: True)
    monkeypatch.setattr(reference_graphs, "probe", lambda: environment)
    monkeypatch.setattr(reference_graphs, "fetch", lambda _repo, _cache: Path())
    monkeypatch.setattr(reference_graphs, "_graphs", lambda *_a: (graph, []))


def test_canonical_graph_determinism_placeholders_diff_and_roundtrip(
    tmp_path: Path,
) -> None:
    lines = canonical(_export([1, 2, 3, 4]), ROOT)
    assert lines == canonical(_export([40, 7, 12, 3]), ROOT)
    assert lines == sorted(lines)

    text = "\n".join(lines)
    assert str(ROOT) not in text
    assert "last_synced_at" not in text
    assert f"{cs.REFERENCE_ROOT_PLACEHOLDER}/pkg" in text

    calls = next(line for line in lines if "\tCALLS\t" in line)
    assert calls.split(_SEP)[2:6] == [
        "Function",
        '"demo.app.main"',
        "Method",
        '"demo.app.C.run"',
    ]

    # Forward-slash root spelling is replaced too; duplicate edges show up in diff.
    exp2 = _export([1, 2, 3, 4])
    exp2["nodes"][2]["properties"]["absolute_path"] = f"{ROOT.as_posix()}/pkg"  # type: ignore[index]
    assert ROOT.as_posix() not in "\n".join(canonical(exp2, ROOT))

    exp2["relationships"].append(exp2["relationships"][-1])  # type: ignore[union-attr]
    dup_diff = difference(lines, canonical(exp2, ROOT))
    assert len(dup_diff) == 1
    assert dup_diff[0].startswith("+ E\tCALLS")
    assert difference(["a", "b"], ["b", "c"]) == ["- a", "+ c"]
    assert difference(["a"], ["a"]) == []

    with pytest.raises(SystemExit):
        canonical({"nodes": []}, ROOT)
    assert canonical({"nodes": [], "relationships": []}, ROOT) == []

    # U+2028 line separator survives write_graph/read_graph intact.
    u_lines = ['N\tFunction\t"demo.f"\t{"docstring":"one\u2028two"}', "N\tx"]
    p = tmp_path / "demo.graph"
    write_graph(p, u_lines)
    assert read_graph(p) == u_lines


def test_manifest_recorded_graphs_environment_and_go_interface_edges() -> None:
    repos = load_manifest()
    names = [r["name"] for r in repos]
    languages = {str(lang) for lang in cs.SupportedLanguage}
    assert len(names) == len(set(names))

    recorded_env = read_graph(environment_path())
    go_edges: set[str] = set()
    for repo in repos:
        assert _COMMIT.fullmatch(repo["commit"]), repo["name"]
        assert repo["language"] in languages, repo["name"]
        gp = graph_path(repo)
        assert gp.is_file(), repo["name"]
        assert f"{cs.LanguageTier.TREE_SITTER}{_SEP}{repo['language']}" in recorded_env
        for line in read_graph(gp):
            assert '"absolute_path":"/' not in line
            assert '"root_path":"/' not in line
            if repo["language"] == cs.SupportedLanguage.GO and line.startswith(
                f"{cs.REFERENCE_EDGE_TAG}{_SEP}"
            ):
                go_edges.add(line.split(_SEP)[1])

    required = languages - cs.REFERENCE_EXEMPT_LANGUAGES
    assert required <= {r["language"] for r in repos}
    assert {
        cs.RelationshipType.IMPLEMENTS,
        cs.RelationshipType.OVERRIDES,
        cs.RelationshipType.INHERITS,
    } <= go_edges
    listed = {graph_path(r).name for r in repos}
    recorded = {p.name for p in REFERENCE_DIR.glob(f"*{cs.REFERENCE_GRAPH_SUFFIX}")}
    assert recorded == listed


# What each repository of several languages is pinned for: the suffixes of the
# files its graph has functions or methods from. `gradlew` has none: its
# shebang makes it a shell script.
_SEVERAL_LANGUAGES = {
    "open-location-code": {
        "", ".c", ".cc", ".dart", ".go", ".h", ".java", ".js", ".py", ".rb", ".rs", ".sh",
        ".sql",
    },
    "rtoml": {".py", ".pyi", ".rs"},
    "bcrypt-ruby": {".c", ".java", ".rb"},
    "bcrypt-elixir": {".c", ".ex", ".exs"},
    "react-native-localize": {"", ".js", ".kt", ".swift", ".ts", ".tsx"},
}  # fmt: skip


def _suffixes_with_functions(lines: list[str]) -> set[str]:
    callables = {cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD}
    return {
        Path(json.loads(fields[3])["path"]).suffix
        for fields in (line.split(_SEP) for line in lines)
        if fields[0] == cs.REFERENCE_NODE_TAG and fields[1] in callables
    }


def test_repositories_of_several_languages_have_functions_from_each() -> None:
    repos = {repo["name"]: repo for repo in load_manifest()}
    recorded = {
        name: read_graph(graph_path(repos[name]))
        for name in (*_SEVERAL_LANGUAGES, "uuid")
    }
    found = {name: _suffixes_with_functions(lines) for name, lines in recorded.items()}
    # uuid is the control: one language reads as one.
    assert found == {**_SEVERAL_LANGUAGES, "uuid": {".go"}}
    # A language that lost its functions is missed even where its files and
    # modules are still in the graph.
    lost = [
        line
        for line in recorded["open-location-code"]
        if not (line.startswith("N\tFunction\t") and '.sql"' in line)
    ]
    assert any(line.startswith("N\tModule\t") and '.sql"' in line for line in lost)
    assert _suffixes_with_functions(lost) == found["open-location-code"] - {".sql"}


def test_env_isolation_selection_probe_and_command_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for k, v in [
        ("GO_FRONTEND", "gotypes"),
        ("SQLITE_GRAPH_PATH", "/elsewhere.sqlite"),
        ("sqlite_graph_path", "/elsewhere.sqlite"),
        ("go_frontend", "gotypes"),
        ("cgr_home", "/elsewhere"),
        ("CGR_CAPTURE", "-CALLS"),
        ("PYTHON_FRONTEND", "jedi"),
        ("PATH_FOR_THE_INDEX", "kept"),
        ("CGR_INDEX_ENGINE", "python"),
        ("PYTHONHASHSEED", "1"),
        ("pythonhashseed", "1"),
        ("GIT_DIR", "/elsewhere/.git"),
        ("GIT_CONFIG_GLOBAL", "/g"),
    ]:
        monkeypatch.setitem(reference_graphs._CALLER_ENV, k, v)

    env = _index_env(tmp_path, seed=3)
    assert env["GO_FRONTEND"] == cs.REFERENCE_ENV["GO_FRONTEND"]
    assert env["PYTHON_FRONTEND"] == cs.REFERENCE_ENV["PYTHON_FRONTEND"]
    assert env[cs.REFERENCE_HOME_ENV] == str(tmp_path)
    assert env[cs.REFERENCE_SEED_ENV] == "3"
    assert env["PATH_FOR_THE_INDEX"] == "kept"
    assert "SQLITE_GRAPH_PATH" not in env
    assert "CGR_CAPTURE" not in env
    assert "CGR_INDEX_ENGINE" not in env
    assert not (
        {n.upper() for n in env if n.islower()}
        & {"SQLITE_GRAPH_PATH", "GO_FRONTEND", "CGR_HOME", "PYTHONHASHSEED"}
    )
    unseeded = _index_env(tmp_path, None, "go=rust")
    assert unseeded["CGR_INDEX_ENGINE"] == "go=rust"
    assert cs.REFERENCE_SEED_ENV not in unseeded
    assert "pythonhashseed" not in unseeded

    git_env = reference_graphs._git_env()
    assert "GIT_DIR" not in git_env
    assert git_env["GIT_CONFIG_GLOBAL"] == "/g"

    # Selection reaches index subprocess only when requested.
    repo = load_manifest()[0]
    cgr = [sys.executable, "-c", _SELECTION_CGR]
    assert (
        reference_graphs.index(cgr, repo, tmp_path, None, "go=rust")["selection"]
        == "go=rust"
    )
    assert reference_graphs.index(cgr, repo, tmp_path, None)["selection"] is None

    # `_runs_this_python` & `cgr_command`.
    assert reference_graphs._runs_this_python([sys.executable, "-m", "codebase_rag"])
    if own := shutil.which(
        cs.REFERENCE_CGR_PROGRAM, path=str(Path(sys.executable).parent)
    ):
        assert reference_graphs._runs_this_python([own])
    if other := shutil.which("git"):
        assert not reference_graphs._runs_this_python([other])
    assert not reference_graphs._runs_this_python(["no-such-cgr-anywhere"])
    prog, *rest = cgr_command("./target/release/cgr --flag")
    assert Path(prog).is_absolute()
    assert rest == ["--flag"]
    assert cgr_command("cgr") == ["cgr"]

    # `probe()` reports sorted tiers & forced frontends; `_setting_env_names()` leaves os.environ alone.
    probed = reference_graphs.probe()
    assert probed == sorted(probed)
    assert f"{cs.LanguageTier.TREE_SITTER}{_SEP}python" in probed
    for setting, mode in cs.REFERENCE_ENV.items():
        if setting.endswith("_FRONTEND"):
            assert f"{cs.REFERENCE_FRONTEND_TIER}{_SEP}{setting}={mode}" in probed

    (tmp_path / ".env").write_text("CGR_REFERENCE_PROBE=1\n", encoding="utf-8")
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; from scripts import reference_graphs; reference_graphs._setting_env_names(); print('CGR_REFERENCE_PROBE' in os.environ)",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(reference_graphs.PROJECT_ROOT)},
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=True,
    )
    assert res.stdout.strip() == "False"


def test_run_check_record_environment_gating_and_cli_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = load_manifest()[0]

    # Missing environment file fails before fetching.
    write_graph(graph_path(repo, tmp_path), ["a"])
    _machine(monkeypatch, ENVIRONMENT, ["a"])
    monkeypatch.setattr(reference_graphs, "fetch", _not_indexed)
    assert (
        reference_graphs.run("check", [repo], ["cgr"], tmp_path, 1, tmp_path)
        == cs.REFERENCE_EXIT_FAILED
    )
    assert cs.REFERENCE_REGENERATE in capsys.readouterr().out

    # Matching & differing check; missing & extra languages refused.
    write_graph(environment_path(tmp_path), ENVIRONMENT)
    _machine(monkeypatch, ENVIRONMENT, ["a"])
    assert reference_graphs.run("check", [repo], ["cgr"], tmp_path, 1, tmp_path) == 0
    _machine(monkeypatch, ENVIRONMENT, ["b"])
    assert (
        reference_graphs.run("check", [repo], ["cgr"], tmp_path, 1, tmp_path)
        == cs.REFERENCE_EXIT_DIFFERENT
    )

    _machine(monkeypatch, WITHOUT_AST_GREP, ["a"])
    monkeypatch.setattr(reference_graphs, "fetch", _not_indexed)
    assert (
        reference_graphs.run("check", [repo], ["cgr"], tmp_path, 1, tmp_path)
        == cs.REFERENCE_EXIT_FAILED
    )
    out = capsys.readouterr().out
    assert "this machine cannot parse: bash, ruby (ast-grep missing)" in out
    assert cs.REFERENCE_INSTALL in out

    write_graph(environment_path(tmp_path), WITHOUT_AST_GREP)
    _machine(monkeypatch, ENVIRONMENT, ["a"])
    assert (
        reference_graphs.run("check", [repo], ["cgr"], tmp_path, 1, tmp_path)
        == cs.REFERENCE_EXIT_FAILED
    )
    assert "this machine also parses: bash, ruby (ast-grep)" in capsys.readouterr().out

    # Full & partial recording; disagreeing runs write nothing.
    _machine(monkeypatch, ENVIRONMENT, ["a"])
    assert reference_graphs.run("record", [repo], ["cgr"], tmp_path, 1, tmp_path) == 0
    assert read_graph(environment_path(tmp_path)) == ENVIRONMENT
    assert read_graph(graph_path(repo, tmp_path)) == ["a"]

    _machine(monkeypatch, WITHOUT_AST_GREP, ["b"])
    assert (
        reference_graphs.run(
            "record", [repo], ["cgr"], tmp_path, 1, tmp_path, partial=True
        )
        == cs.REFERENCE_EXIT_FAILED
    )
    assert read_graph(graph_path(repo, tmp_path)) == ["a"]
    _machine(monkeypatch, ENVIRONMENT, ["c"])
    assert (
        reference_graphs.run(
            "record", [repo], ["cgr"], tmp_path, 1, tmp_path, partial=True
        )
        == 0
    )
    assert read_graph(graph_path(repo, tmp_path)) == ["c"]

    monkeypatch.setattr(reference_graphs, "_graphs", lambda *_a: (["x"], [(1, ["y"])]))
    assert (
        reference_graphs.run("record", [repo], ["cgr"], tmp_path, 2, tmp_path)
        == cs.REFERENCE_EXIT_DIFFERENT
    )
    assert read_graph(graph_path(repo, tmp_path)) == ["c"]

    # Foreign `--cgr` cannot record, and compares only graphs on check.
    monkeypatch.setattr(reference_graphs, "_runs_this_python", lambda _cgr: False)
    monkeypatch.setattr(
        reference_graphs,
        "probe",
        lambda: (_ for _ in ()).throw(AssertionError("probed")),
    )
    monkeypatch.setattr(reference_graphs, "fetch", _not_indexed)
    assert (
        reference_graphs.run("record", [repo], ["/other/cgr"], tmp_path, 1, tmp_path)
        == cs.REFERENCE_EXIT_FAILED
    )
    assert "/other/cgr" in capsys.readouterr().out

    monkeypatch.setattr(reference_graphs, "fetch", lambda _r, _c: Path())
    monkeypatch.setattr(reference_graphs, "_graphs", lambda *_a: (["c"], []))
    assert (
        reference_graphs.run("check", [repo], ["rust-cgr"], tmp_path, 1, tmp_path) == 0
    )
    assert "rust-cgr" in capsys.readouterr().out
    monkeypatch.setattr(reference_graphs, "_graphs", lambda *_a: (["d"], []))
    assert (
        reference_graphs.run("check", [repo], ["rust-cgr"], tmp_path, 1, tmp_path)
        == cs.REFERENCE_EXIT_DIFFERENT
    )

    # `main` forwards `--index-engine` and rejects invalid selections.
    asked: list[str | None] = []
    monkeypatch.setattr(reference_graphs, "_runs_this_python", lambda _c: True)
    monkeypatch.setattr(
        reference_graphs, "probe", lambda: read_graph(environment_path())
    )
    monkeypatch.setattr(reference_graphs, "fetch", lambda _r, _c: tmp_path)
    monkeypatch.setattr(
        reference_graphs,
        "_graphs",
        lambda _c, r, _co, _ru, eng: (
            asked.append(eng) or read_graph(graph_path(r)),
            [],
        ),
    )
    assert reference_graphs.main(["check", "uuid", "--index-engine", "go=rust"]) == 0
    assert reference_graphs.main(["check", "uuid"]) == 0
    assert asked == ["go=rust", None]
    with pytest.raises(SystemExit) as exited:
        reference_graphs.main(["check", "--index-engine", "go=fortran"])
    assert exited.value.code == 2
    assert "'fortran' is not an engine" in capsys.readouterr().err


def test_ci_workflow_installs_extras_and_checks_every_engine() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding=cs.ENCODING_UTF8))
    steps = workflow["jobs"]["reference-graphs"]["steps"]
    flags = [arg for extra in cs.REFERENCE_EXTRAS for arg in ("--extra", extra)]
    installs = [
        shlex.split(line)
        for s in steps
        for line in s.get("run", "").splitlines()
        if line.strip().startswith("uv sync")
    ]
    assert installs == [["uv", "sync", *flags]]
    assert shlex.split(cs.REFERENCE_INSTALL) == ["uv", "sync", *flags]
    assert shlex.split(cs.REFERENCE_REGENERATE)[: 2 + len(flags)] == [
        "uv",
        "run",
        *flags,
    ]
    assert set(cs.TIER_EXTRAS.values()) <= set(cs.REFERENCE_EXTRAS)

    runs = [
        shlex.split(line)
        for s in steps
        for line in s.get("run", "").splitlines()
        if _SCRIPT in line
    ]
    checks = [argv[argv.index(_SCRIPT) + 1 :] for argv in runs]
    assert all(args[0] == "check" for args in checks)
    engines = [
        args[args.index("--index-engine") + 1]
        if "--index-engine" in args
        else cs.IndexEngine.AUTO
        for args in checks
    ]
    assert sorted(engines) == sorted(cs.IndexEngine)
