"""`scripts/handoff.py compare`: engine comparison and CLI."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import read_graph, write_graph
from codebase_rag.types_defs import ReferenceRepo
from scripts import handoff, reference_graphs
from scripts.reference_graphs import load_manifest

L = cs.SupportedLanguage
REPO = ReferenceRepo(
    name="demo", language="python", repository="example/demo", commit="0" * 40
)
FILES = {
    "main.py": "from pkg.util import upper\n\n\ndef helper():\n    return upper('x')\n\n\ndef main():\n    return helper()\n",
    "pkg/__init__.py": "",
    "pkg/util.py": "def upper(text):\n    return text.upper()\n",
}
HELPER = 'definition\tdemo.main.helper\t{"label":"Function"}'
SEED = cs.REFERENCE_SEED_ENV
ENGINE = cs.INDEX_ENGINE_ENV
FIRST, SECOND = "python", "rust"


class Child(NamedTuple):
    command: list[str]
    env: dict[str, str]


def _setup_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repo: ReferenceRepo,
    files: dict[str, str],
) -> Path:
    checkout = tmp_path / "cache" / repo["commit"] / repo["name"]
    for rel, text in files.items():
        path = checkout / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    monkeypatch.setattr(handoff, "fetch", lambda _r, _c: checkout)
    for name in (SEED, ENGINE):
        monkeypatch.delitem(reference_graphs._CALLER_ENV, name, raising=False)
    return checkout


def test_compare_agreement_planted_diffs_and_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    checkout = _setup_checkout(tmp_path, monkeypatch, REPO, FILES)
    started: list[Child] = []
    real_run = subprocess.run
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, *, env, **opts: (
            started.append(Child(cmd, env)),
            real_run(cmd, env=env, **opts),
        )[1],
    )

    assert handoff.compare([REPO], tmp_path / "cache", (FIRST, SECOND)) == 0
    assert capsys.readouterr().out.splitlines() == [
        "demo (python): python against rust",
        "  files.txt: same",
        "  index.txt: same",
        "  graph.txt: same",
    ]
    assert [c.env[ENGINE] for c in started] == [FIRST, SECOND]
    for c in started:
        assert SEED not in c.env
        assert c.env[cs.SETTING_GO_FRONTEND] == cs.GoFrontend.TREESITTER
        assert handoff.GRAPH_FLAG in c.command
        assert (
            Path(c.command[c.command.index(handoff.INDEX_COMMAND) + 1])
            == checkout.resolve()
        )

    # Preview flag reaches every run.
    started.clear()
    assert (
        handoff.compare(
            [REPO], tmp_path / "cache", (FIRST, "python=rust"), preview="python"
        )
        == 0
    )
    capsys.readouterr()
    assert [c.command[c.command.index(handoff.PREVIEW_FLAG) + 1] for c in started] == [
        "python",
        "python",
    ]

    # Planted index/graph difference & file-plan order difference are reported cleanly.
    orig = handoff.index_run

    def _plant_drop(
        repo: ReferenceRepo,
        source: Path,
        seed: int | None,
        out: Path,
        options: handoff.IndexOptions,
    ) -> None:
        orig(repo, source, seed, out, options)
        if options.index_engine == SECOND:
            idx = out / cs.HandoffFile.INDEX
            idx.write_bytes(
                b"\n".join(
                    ln for ln in idx.read_bytes().split(b"\n") if ln != HELPER.encode()
                )
            )
            g = out / handoff.GRAPH_FILE
            write_graph(
                g,
                [
                    ln
                    for ln in read_graph(g)
                    if not ("\tCALLS\t" in ln and '\t"demo.main.helper"\t{' in ln)
                ],
            )

    with monkeypatch.context() as mp:
        mp.setattr(handoff, "index_run", _plant_drop)
        assert (
            handoff.compare([REPO], tmp_path / "cache", (FIRST, SECOND))
            == cs.REFERENCE_EXIT_DIFFERENT
        )
        out = capsys.readouterr().out.splitlines()
        assert "<- first difference" in out[2]
        assert f"    - {HELPER}" in out
        assert out[4].startswith("  graph.txt: 1 lines")

    def _plant_swap(
        repo: ReferenceRepo,
        source: Path,
        seed: int | None,
        out: Path,
        options: handoff.IndexOptions,
    ) -> None:
        orig(repo, source, seed, out, options)
        if options.index_engine == SECOND:
            plan = out / cs.HandoffFile.FILES
            header, first, second, *rest = plan.read_bytes().split(b"\n")
            plan.write_bytes(b"\n".join([header, second, first, *rest]))

    with monkeypatch.context() as mp:
        mp.setattr(handoff, "index_run", _plant_swap)
        assert (
            handoff.compare([REPO], tmp_path / "cache", (FIRST, SECOND))
            == cs.REFERENCE_EXIT_DIFFERENT
        )
        out = capsys.readouterr().out.splitlines()
        assert out[1].startswith("  files.txt: 1 lines")
        assert out[1].endswith("<- first difference")


def test_compare_parted_languages_and_cli_validation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every selection puts Go on Rust, so no two part on it.
    family = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
    for first, second, expected in [
        ("python", "python;java=rust", {L.JAVA}),
        ("python", "java=rust", {L.JAVA, *cs.JS_TS_LANGUAGES}),
        ("java=python", "java=rust", {L.JAVA}),
        ("python", "rust", set(L) - {L.GO}),
        ("python", family, set(cs.JS_TS_LANGUAGES)),
        ("auto", "python", set(cs.JS_TS_LANGUAGES)),
        ("auto", "go=rust", set()),
        ("go=python", "go=rust", set()),
        ("python", "python;java=python", set()),
    ]:
        assert handoff.parted_languages(first, second) == expected

    compared = handoff.compared_repos(load_manifest(), "java=python", "java=rust")
    assert all(r["language"] == L.JAVA for r in compared)
    java_repos = [r["name"] for r in load_manifest() if r["language"] == L.JAVA]
    assert [r["name"] for r in compared] == java_repos
    assert "javapoet" in java_repos

    calls: list[tuple[list[str], tuple[str, str], str | None]] = []
    monkeypatch.setattr(
        handoff,
        "compare",
        lambda repos, _c, engines, preview=None: (
            calls.append(([r["name"] for r in repos], engines, preview)) or 0
        ),
    )
    assert handoff.main(["compare", "--engines", "java=python,java=rust"]) == 0
    assert (
        handoff.main(
            [
                "compare",
                "javapoet",
                "--engines",
                "java=python,java=rust",
                "--preview",
                "java",
            ]
        )
        == 0
    )
    assert calls == [
        (java_repos, ("java=python", "java=rust"), None),
        (["javapoet"], ("java=python", "java=rust"), "java"),
    ]

    for argv, refusal in [
        (["compare"], "--engines"),
        (["compare", "--engines", "python"], "give two CGR_INDEX_ENGINE values"),
        (
            ["compare", "--engines", "python,java=rust,rust"],
            "give two CGR_INDEX_ENGINE values",
        ),
        (["compare", "--engines", "python,"], "give two CGR_INDEX_ENGINE values"),
        (
            ["compare", "--engines", "python,java=fortran"],
            "'fortran' is not an engine; use one of auto, python, rust.",
        ),
        (
            ["compare", "--engines", "python,java=rust", "--preview", "fortran"],
            "'fortran' is not a language",
        ),
        (
            ["compare", "--engines", "auto,go=rust"],
            "no repository chosen holds a language",
        ),
        (
            ["compare", "itsdangerous", "--engines", "python,java=rust"],
            "no repository chosen holds a language",
        ),
        (["compare", "no-such-repo", "--engines", "python,rust"], "unknown"),
    ]:
        with pytest.raises(SystemExit) as exited:
            handoff.main(argv)
        assert exited.value.code == 2
        assert refusal in capsys.readouterr().err
