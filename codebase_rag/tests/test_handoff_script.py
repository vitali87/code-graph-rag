"""`scripts/handoff.py`: run-against-run determinism, frame checks, CLI, and CI wiring."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml

from codebase_rag import constants as cs
from codebase_rag import engine_frame
from codebase_rag import logs as ls
from codebase_rag.config import load_ignore_patterns
from codebase_rag.types_defs import ReferenceRepo
from scripts import handoff, reference_graphs
from scripts.reference_graphs import load_manifest

REPO = ReferenceRepo(
    name="demo", language="python", repository="example/demo", commit="0" * 40
)
FILES = {
    "main.py": "from pkg.util import upper\n\n\ndef helper():\n    return upper('x')\n\n\ndef main():\n    return helper()\n",
    "pkg/__init__.py": "",
    "pkg/util.py": "def upper(text):\n    return text.upper()\n",
}
HELPER = 'definition\tdemo.main.helper\t{"label":"Function"}'
WORKFLOW = handoff.PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
SEED = cs.REFERENCE_SEED_ENV
ENGINE = cs.INDEX_ENGINE_ENV


class Child(NamedTuple):
    command: list[str]
    cwd: Path
    env: dict[str, str]
    result: subprocess.CompletedProcess[str]


@pytest.fixture
def pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    checkout = tmp_path / "cache" / REPO["commit"] / REPO["name"]
    for rel, text in FILES.items():
        path = checkout / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    monkeypatch.setattr(handoff, "fetch", lambda _repo, _cache: checkout)
    for name in (SEED, ENGINE):
        monkeypatch.delitem(reference_graphs._CALLER_ENV, name, raising=False)
    return checkout


@pytest.fixture
def children(monkeypatch: pytest.MonkeyPatch) -> list[Child]:
    started: list[Child] = []
    real = subprocess.run

    def spy(
        command: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        **options: object,
    ) -> subprocess.CompletedProcess[str]:
        kwargs = dict(options)
        if cwd is not None:
            kwargs["cwd"] = cwd
        if env is not None:
            kwargs["env"] = env
        result = real(command, **kwargs)
        if cwd is not None and env is not None:
            started.append(Child(command, cwd, env, result))
        return result

    monkeypatch.setattr(subprocess, "run", spy)
    return started


def _drop_helper_on_later_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    original = handoff.index_run

    def planted(
        repo: ReferenceRepo,
        source: Path,
        seed: int | None,
        out: Path,
        options: handoff.IndexOptions,
    ) -> None:
        original(repo, source, seed, out, options)
        if seed is not None:
            index = out / cs.HandoffFile.INDEX
            lines = [
                ln for ln in index.read_bytes().split(b"\n") if ln != HELPER.encode()
            ]
            index.write_bytes(b"\n".join(lines))

    monkeypatch.setattr(handoff, "index_run", planted)


def test_handoff_runs_agreement_recording_and_frame_checks(
    pinned: Path,
    children: list[Child],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Caller hash seed does not leak into first run's child env.
    with monkeypatch.context() as mp:
        mp.setitem(reference_graphs._CALLER_ENV, SEED, "1")
        assert SEED not in handoff._child_env(tmp_path, None, None)
        assert handoff._child_env(tmp_path, 1, None)[SEED] == "1"

    # Two runs agree, use separate seeds/paths/cwds, check frame & ignore files, and record files.
    (pinned / ".gitignore").write_text("build/\n!build/keep.py\n", encoding="utf-8")
    out_dir = tmp_path / "handoffs"
    status = handoff.run([REPO], tmp_path / "cache", 2, out=out_dir)
    out = capsys.readouterr().out
    assert status == 0
    assert out.splitlines() == ["demo (python): 4 files, 10 index lines"]
    first, second = children
    assert SEED not in first.env
    assert second.env[SEED] == "1"
    src1 = Path(first.command[first.command.index(handoff.INDEX_COMMAND) + 1])
    src2 = Path(second.command[second.command.index(handoff.INDEX_COMMAND) + 1])
    assert src1 == pinned.resolve()
    assert src2 != pinned.resolve()
    assert src2.name == REPO["name"]
    assert first.cwd != second.cwd
    assert handoff.PROJECT_ROOT not in (
        first.cwd,
        second.cwd,
    )
    assert all(
        c.env["PYTHONPATH"].split(os.pathsep)[0] == str(handoff.PROJECT_ROOT)
        for c in children
    )
    assert sorted(
        p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.txt")
    ) == ["demo/files.txt", "demo/index.txt"]
    index = (out_dir / "demo" / cs.HandoffFile.INDEX).read_bytes()
    assert index.startswith(b"# cgr handoff index.txt 3\n")
    assert f"\n{HELPER}\n".encode() in index

    # Frame module & ignore reading diff checks.
    check = handoff._FrameCheck()
    diff = [
        '- module\tdemo.main\t{"language":"python","path":"main.py"}',
        '+ module\tdemo.main.py\t{"language":"python","path":"main.py"}',
    ]
    assert check.compares_modules()
    check.modules_differ(tmp_path, diff)
    assert (check.compared, check.lines) == (1, diff)

    (pinned / ".cgrignore").write_text("docs/\n!keep.py\n", encoding="utf-8")
    py_ign = load_ignore_patterns(pinned)
    assert handoff._reading_difference(pinned, py_ign) == []
    read_ign = engine_frame.frame_ignore_patterns(pinned)
    assert read_ign is not None
    with monkeypatch.context() as mp:
        mp.setattr(
            engine_frame,
            "frame_ignore_patterns",
            lambda _r: read_ign._replace(
                exclude=(read_ign.exclude - {"docs/"}) | {"doc/"}
            ),
        )
        assert handoff._reading_difference(pinned, py_ign) == [
            "- ignore exclude\tdocs/",
            "+ ignore exclude\tdoc/",
        ]

    # Planted index diff fails and does not overwrite recorded output; planted frame diff fails too.
    (out_dir / "demo" / cs.HandoffFile.INDEX).write_bytes(b"kept\n")
    with monkeypatch.context() as mp:
        _drop_helper_on_later_runs(mp)
        assert (
            handoff.run([REPO], tmp_path / "cache", 2, out=out_dir)
            == cs.REFERENCE_EXIT_DIFFERENT
        )
        assert f"    - {HELPER}" in capsys.readouterr().out
    assert (out_dir / "demo" / cs.HandoffFile.INDEX).read_bytes() == b"kept\n"

    orig_run = handoff.index_run
    with monkeypatch.context() as mp:

        def _plant_frame(
            repo: ReferenceRepo,
            source: Path,
            seed: int | None,
            out_p: Path,
            options: handoff.IndexOptions,
        ) -> None:
            orig_run(repo, source, seed, out_p, options)
            if seed is not None:
                (out_p / handoff.FRAME_FILE).write_bytes(
                    b"- file\tmain.py\t0\n+ symlink\tmain.py"
                )

        mp.setattr(handoff, "index_run", _plant_frame)
        assert handoff.run([REPO], tmp_path / "cache", 2) == cs.REFERENCE_EXIT_DIFFERENT
        assert "the frame differs from Python" in capsys.readouterr().out


def test_handoff_engine_selection_cli_dispatch_and_validation(
    pinned: Path,
    children: list[Child],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(reference_graphs._CALLER_ENV, ENGINE, "python")
    warned = ls.INDEX_ENGINE_NOT_ON_RUST.format(language="java")

    status = handoff.run([REPO], tmp_path / "cache", 2, index_engine="java=rust")

    assert status == 0
    assert [child.env[ENGINE] for child in children] == ["java=rust", "java=rust"]
    # Each index read it: this build cannot index Java on Rust, and says so.
    assert all(warned in child.result.stderr for child in children)

    children.clear()
    assert handoff.run([REPO], tmp_path / "cache", 2) == 0
    assert [ENGINE in c.env for c in children] == [False, False]

    calls: list[tuple[list[str], int, Path | None, str | None, str | None]] = []
    monkeypatch.setattr(
        handoff,
        "run",
        lambda repos, _c, runs, *, out, index_engine, preview: (
            calls.append(([r["name"] for r in repos], runs, out, index_engine, preview))
            or 0
        ),
    )
    assert handoff.main(["check", "uuid", "--index-engine", "go=rust"]) == 0
    assert handoff.main(["check", "--runs", "3"]) == 0
    assert handoff.main(["record", "uuid", "--out", str(tmp_path)]) == 0
    assert handoff.main(["check", "uuid", "--preview", "go"]) == 0
    assert calls == [
        (["uuid"], 2, None, "go=rust", None),
        ([r["name"] for r in load_manifest()], 3, None, None, None),
        (["uuid"], 2, tmp_path, None, None),
        (["uuid"], 2, None, None, "go"),
    ]

    for argv, refusal in [
        (
            ["check", "--index-engine", "go=fortran"],
            "'fortran' is not an engine; use one of auto, python, rust.",
        ),
        (["check", "no-such-repo"], "unknown repositories: no-such-repo"),
        (["check", "--runs", "1"], "--runs 2"),
        (["record", "uuid"], "--out"),
        (["check", "--preview", "c"], "this preview names only c."),
    ]:
        with pytest.raises(SystemExit) as exited:
            handoff.main(argv)
        assert exited.value.code == 2
        assert refusal in capsys.readouterr().err


def test_ci_workflow_checks_handoffs_and_compares_with_go() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding=cs.ENCODING_UTF8))
    steps = workflow["jobs"]["reference-graphs"]["steps"]
    checks = [step for step in steps if "scripts.handoff" in step.get("run", "")]
    assert [step["run"] for step in checks] == [
        "uv run --no-sync python -m scripts.handoff check --runs 2",
        "uv run --no-sync python -m scripts.handoff compare --engines python,go=rust",
        "uv run --no-sync python -m scripts.handoff compare"
        " --engines 'python,go=python;javascript=rust;typescript=rust;tsx=rust'"
        " --preview javascript,typescript,tsx",
    ]
    assert [step["if"] for step in checks] == ["${{ !cancelled() }}"] * 3
    go_steps = [
        i
        for i, s in enumerate(steps)
        if s.get("uses", "").startswith("actions/setup-go@")
    ]
    assert len(go_steps) == 1
    assert go_steps[0] < steps.index(checks[1])
    assert steps[go_steps[0]]["with"]["go-version"] == ">=1.27.2"
