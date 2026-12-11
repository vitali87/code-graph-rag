"""`scripts/handoff.py compare`: engine comparison, Go type-checker enforcement, and CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import read_graph, write_graph
from codebase_rag.parsers.go_frontend.frontend import _build_tool
from codebase_rag.types_defs import ReferenceRepo
from scripts import handoff, reference_graphs
from scripts.reference_graphs import load_manifest

L = cs.SupportedLanguage
REPO = ReferenceRepo(
    name="demo", language="python", repository="example/demo", commit="0" * 40
)
GO_REPO = ReferenceRepo(
    name="demo-go", language="go", repository="example/demo-go", commit="1" * 40
)
FILES = {
    "main.py": "from pkg.util import upper\n\n\ndef helper():\n    return upper('x')\n\n\ndef main():\n    return helper()\n",
    "pkg/__init__.py": "",
    "pkg/util.py": "def upper(text):\n    return text.upper()\n",
}
GO_FILES = {
    "go.mod": "module example.com/demo\n\ngo 1.22\n",
    "main.go": (
        "package main\n\ntype Shape interface {\n\tArea() int\n}\n\n"
        "type Square struct{}\n\nfunc (Square) Area() int {\n\treturn 1\n}\n\n"
        "func main() {\n\tvar s Shape = Square{}\n\t_ = s.Area()\n}\n"
    ),
}
HELPER = 'definition\tdemo.main.helper\t{"label":"Function"}'
UNAVAILABLE = (
    "Go frontend enabled but the go toolchain is unavailable; using tree-sitter"
)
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
        assert (
            SEED not in c.env and c.env[cs.SETTING_GO_FRONTEND] == cs.GoFrontend.GOTYPES
        )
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
        assert (
            "<- first difference" in out[2]
            and f"    - {HELPER}" in out
            and out[4].startswith("  graph.txt: 1 lines")
        )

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
        assert out[1].startswith("  files.txt: 1 lines") and out[1].endswith(
            "<- first difference"
        )


@pytest.mark.usefixtures("fingerprint_inputs_once_per_session")
def test_compare_go_type_checker_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing `go` on PATH fails before fetching.
    uuid = next(r for r in load_manifest() if r["language"] == L.GO)
    with monkeypatch.context() as mp:
        mp.setattr(handoff.shutil, "which", lambda _p: None)
        mp.setattr(
            handoff,
            "fetch",
            lambda *_: (_ for _ in ()).throw(AssertionError("fetched")),
        )
        with pytest.raises(SystemExit, match="there is no `go` on PATH"):
            handoff.compare([uuid], tmp_path / "cache", ("python", "go=rust"))

    # Unit checks for `_type_checked`: missing file, partial module analysis, empty go.mod, and full success.
    with pytest.raises(SystemExit, match="wrote no gotypes.json"):
        handoff._type_checked(GO_REPO, "python", tmp_path / "empty")

    for idx, (rec, expected) in enumerate(
        [
            (
                handoff.GoTypesRun(
                    modules=[".", "tools"],
                    analysed=["."],
                    warnings=["Go frontend tool failed for module anchor tools"],
                ),
                "did not analyse tools",
            ),
            (handoff.GoTypesRun(modules=[], analysed=[], warnings=[]), "no go.mod"),
        ]
    ):
        d = tmp_path / f"rec_{idx}"
        d.mkdir()
        (d / handoff.GO_TYPES_FILE).write_text(json.dumps(rec), encoding="utf-8")
        with pytest.raises(SystemExit, match=expected):
            handoff._type_checked(GO_REPO, "go=rust", d)

    ok_d = tmp_path / "rec_ok"
    ok_d.mkdir()
    (ok_d / handoff.GO_TYPES_FILE).write_text(
        json.dumps(
            handoff.GoTypesRun(
                modules=[".", "tools"], analysed=[".", "tools"], warnings=[]
            )
        ),
        encoding="utf-8",
    )
    handoff._type_checked(GO_REPO, "python", ok_d)

    # Child fallback to tree-sitter fails comparison with warning surfaced.
    _setup_checkout(tmp_path, monkeypatch, GO_REPO, GO_FILES)
    with monkeypatch.context() as mp:
        mp.setattr(handoff.shutil, "which", lambda _p: "go")
        mp.setitem(
            reference_graphs._CALLER_ENV, "PATH", str(Path(sys.executable).parent)
        )
        with pytest.raises(SystemExit) as exited:
            handoff.compare([GO_REPO], tmp_path / "cache", ("python", "go=rust"))
        assert UNAVAILABLE in str(exited.value)

    # Real Go toolchain check when available.
    go = shutil.which("go")
    if go is not None and _build_tool(go) is not None:
        written: list[handoff.GoTypesRun] = []
        orig = handoff.index_run

        def _capture(
            repo: ReferenceRepo,
            source: Path,
            seed: int | None,
            out: Path,
            options: handoff.IndexOptions,
        ) -> None:
            orig(repo, source, seed, out, options)
            written.append(
                json.loads(
                    (out / handoff.GO_TYPES_FILE).read_text(encoding=cs.ENCODING_UTF8)
                )
            )

        with monkeypatch.context() as mp:
            mp.setattr(handoff, "index_run", _capture)
            assert (
                handoff.compare([GO_REPO], tmp_path / "cache", ("python", "go=rust"))
                == 0
            )
        assert [(r["modules"], r["analysed"]) for r in written] == [
            (["."], ["."]),
            (["."], ["."]),
        ]


def test_compare_parted_languages_and_cli_validation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for first, second, expected in [
        ("python", "go=rust", {L.GO}),
        ("go=python", "go=rust", {L.GO}),
        ("python", "rust", set(L)),
        ("auto", "python", set()),
        ("python", "python;go=python", set()),
    ]:
        assert handoff.parted_languages(first, second) == expected

    compared = handoff.compared_repos(load_manifest(), "python", "go=rust")
    assert all(r["language"] == L.GO for r in compared) and "uuid" in [
        r["name"] for r in compared
    ]

    calls: list[tuple[list[str], tuple[str, str], str | None]] = []
    monkeypatch.setattr(
        handoff,
        "compare",
        lambda repos, _c, engines, preview=None: (
            calls.append(([r["name"] for r in repos], engines, preview)) or 0
        ),
    )
    go_repos = [r["name"] for r in load_manifest() if r["language"] == L.GO]
    assert handoff.main(["compare", "--engines", "python,go=rust"]) == 0
    assert (
        handoff.main(
            ["compare", "uuid", "--engines", "go=python,go=rust", "--preview", "go"]
        )
        == 0
    )
    assert calls == [
        (go_repos, ("python", "go=rust"), None),
        (["uuid"], ("go=python", "go=rust"), "go"),
    ]

    for argv, refusal in [
        (["compare"], "--engines"),
        (["compare", "--engines", "python"], "give two CGR_INDEX_ENGINE values"),
        (
            ["compare", "--engines", "python,go=rust,rust"],
            "give two CGR_INDEX_ENGINE values",
        ),
        (["compare", "--engines", "python,"], "give two CGR_INDEX_ENGINE values"),
        (
            ["compare", "--engines", "python,go=fortran"],
            "'fortran' is not an engine; use one of auto, python, rust.",
        ),
        (
            ["compare", "--engines", "python,go=rust", "--preview", "fortran"],
            "'fortran' is not a language",
        ),
        (
            ["compare", "--engines", "auto,python"],
            "no repository chosen holds a language",
        ),
        (
            ["compare", "itsdangerous", "--engines", "python,go=rust"],
            "no repository chosen holds a language",
        ),
        (["compare", "no-such-repo", "--engines", "python,rust"], "unknown"),
    ]:
        with pytest.raises(SystemExit) as exited:
            handoff.main(argv)
        assert exited.value.code == 2 and refusal in capsys.readouterr().err
