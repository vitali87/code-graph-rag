"""What each Go file states for the project index, read by the Rust engine.

docs/reports/PHASE3_GO.md, section 10, step 4. With Go on the Rust engine
(a preview, until Go joins the engine's languages) the project index takes
each Go file's package clause, import map and build constraint from the
engine, which reads them from its own parse of the file
(`cgr_graph_rs.Engine.go_file_facts`), and the import paths through its own
reading of the repository's `go.mod` files. These tests index Go
repositories under both selections and hold the two `index.txt` files to be
the same, line for line, and read the engine's answers for the cases the
resolution decides between, against `resolve_go_import_path`.
"""

from __future__ import annotations

import codecs
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, index_engine
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.go import discover_go_module_paths, resolve_go_import_path
from codebase_rag.tests.test_graph_updater_index_engine import _write
from codebase_rag.tests.test_handoff_go_sections import (
    GO_SECTION_FIXTURES,
    _embedded_graph,
)

_PROJECT = "demo"

# Every way a spec binds a name, in one file and across two declarations,
# a later binding of a name replacing an earlier one; nested modules, one
# under a folder the walk ignores; a module root that holds a package.
IMPORT_SHAPES = {
    "go.mod": "module example.com/shop\n\ngo 1.22\n",
    "shop.go": "package shop\n\nfunc Open() {}\n",
    "store/item.go": (
        "package store\n\n"
        'import "fmt"\n\n'
        "import (\n"
        '\t"net/http"\n'
        '\tstr "strings"\n'
        '\t. "math"\n'
        '\t_ "embed"\n'
        '\t"example.com/shop"\n'
        '\tu "example.com/shop/util"\n'
        '\tu "example.com/shop/util/deep"\n'
        '\t"example.com/shop/tools/cli"\n'
        '\t"example.com/shop/nowhere"\n'
        ")\n\n"
        "func Use() { fmt.Println(http.MethodGet, str.ToUpper(Pi)) }\n"
    ),
    "util/util.go": "package util\n\nfunc Help() {}\n",
    "util/deep/deep.go": "package deep\n",
    "tools/go.mod": "module example.com/shop/tools\n",
    "tools/cli/cli.go": 'package cli\n\nimport "example.com/shop/util"\n\nfunc Run() { util.Help() }\n',
    "vendor/example.com/x/go.mod": "module example.com/shop/util\n",
    "vendor/example.com/x/v.go": "package x\n",
}
# A dependency-pinning stub declaring the real module's path (#941): an
# import of the module resolves to the folder that holds the package.
STUB_MODULE = {
    "stub/go.mod": "module example.com/real\n",
    "stub/main.go": "package main\n\nfunc main() {}\n",
    "real/go.mod": "module example.com/real\n",
    "real/real.go": "// Package real.\npackage real\n\nfunc Do() {}\n",
    "real/sub/sub.go": "package sub\n",
    "app/go.mod": "module example.com/app\n",
    "app/app.go": (
        'package app\n\nimport (\n\t"example.com/real"\n\t"example.com/real/sub"\n)\n\n'
        "func Go() { real.Do(); _ = sub.X }\n"
    ),
}
# A Go package folder sharing its name with a Python module: the Go import
# names `demo.util`, which only the Python file holds (#2586).
STEM_SHARED_ACROSS_LANGUAGES = {
    "go.mod": "module example.com/mixed\n",
    "util.py": "def helper():\n    return 1\n",
    "util/u.go": "package util\n\nfunc U() {}\n",
    "cmd/main.go": 'package main\n\nimport "example.com/mixed/util"\n\nfunc main() { util.U() }\n',
}
# A file with no clause, one whose bytes are not all UTF-8, an import the
# parser recovers inside a function, and constrained files.
ODD_FILES = {
    "go.mod": "module example.com/odd\n",
    "noclause.go": "func f() {}\n",
    "recovered.go": 'package odd\n\nfunc g() {\n\timport "os"\n}\n',
    "tuned_linux.go": "//go:build amd64 || arm64\n\npackage odd\n",
    "old.go": "// +build ignore\n\npackage odd\n",
}
ODD_BYTES = {
    "latin.go": b'package odd\n\n// caf\xe9\nimport "fm\xfft"\n',
    # Parsed as its text, the mark dropped (#3153).
    "wide.go": codecs.BOM_UTF16_LE
    + 'package odd\n\nimport w "strings"\n'.encode("utf-16-le"),
    "wide_be.go": codecs.BOM_UTF32_BE
    + 'package odd\n\nimport "unicode"\n'.encode("utf-32-be"),
}

FIXTURES = {
    **GO_SECTION_FIXTURES,
    "import_shapes": IMPORT_SHAPES,
    "stub_module": STUB_MODULE,
    "stem_shared_across_languages": STEM_SHARED_ACROSS_LANGUAGES,
    "odd_files": ODD_FILES,
}


@pytest.fixture(autouse=True)
def _go_previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({cs.SupportedLanguage.GO}))


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[list[str]]]:
    """The paths each call asked the engine for Go's facts of."""
    calls: list[list[str]] = []
    original = engine_frame.go_file_facts

    def recorded(
        repo_path: Path, project_name: str, rel_paths: list[str]
    ) -> list[engine_frame.GoFileFacts]:
        calls.append(sorted(rel_paths))
        return original(repo_path, project_name, rel_paths)

    monkeypatch.setattr(engine_frame, "go_file_facts", recorded)
    yield calls


def _index(repo: Path, scratch: Path, selection: str) -> list[str]:
    parsers, queries = load_parsers()
    with _embedded_graph(scratch / "graph.sqlite") as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=scratch / "state",
            handoff_dir=scratch / "handoffs",
            index_engine=index_engine.parse_index_engine(selection),
        ).run()
    data = (scratch / "handoffs" / "index.txt").read_bytes()
    return data.decode(cs.ENCODING_UTF8).split(cs.LINE_FEED)


def _repo(name: str, tmp_path: Path) -> Path:
    repo = _write(tmp_path / "repo", FIXTURES[name])
    if name == "odd_files":
        for rel_path, data in ODD_BYTES.items():
            (repo / rel_path).write_bytes(data)
    return repo


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_index_is_the_same_with_go_on_either_engine(
    name: str, tmp_path: Path, asked: list[list[str]]
) -> None:
    repo = _repo(name, tmp_path)

    python = _index(repo, tmp_path / "python", "python")
    assert not asked
    rust = _index(repo, tmp_path / "rust", "go=rust")

    # The engine was asked for every Go file the index holds, once.
    go_files = sorted(
        json.loads(line.split("\t")[2])["path"]
        for line in python
        if line.startswith("module\t") and '"language":"go"' in line
    )
    assert go_files
    assert asked == [go_files]
    assert rust == python


def test_the_go_lines_each_fixture_states_are_many(tmp_path: Path) -> None:
    # So the comparison above compares something: each section the engine
    # writes is there, and the shapes the resolution decides between are.
    lines = _index(_repo("import_shapes", tmp_path), tmp_path, "go=rust")
    imports = [line for line in lines if line.startswith("imports\t")]

    assert (
        'imports\tdemo.store.item\t{".math":"math","cli":"demo.tools.cli",'
        '"embed":"embed","fmt":"fmt","http":"net/http","nowhere":"demo.nowhere",'
        '"shop":"demo","str":"strings","u":"demo.util.deep"}'
    ) in imports
    assert 'imports\tdemo.tools.cli.cli\t{"util":"demo.util"}' in imports
    assert 'go_package\tdemo.store.item\t{"clause":"store"}' in lines


def test_a_stub_module_yields_to_the_folder_that_holds_the_package(
    tmp_path: Path,
) -> None:
    lines = _index(_repo("stub_module", tmp_path), tmp_path, "go=rust")

    assert 'imports\tdemo.app.app\t{"real":"demo.real","sub":"demo.real.sub"}' in lines


def _python_targets(repo: Path, paths: list[str]) -> list[str]:
    modules = discover_go_module_paths(repo)
    targets = []
    for path in paths:
        mapped = resolve_go_import_path(modules, path)
        targets.append(
            path
            if mapped is None
            else f"{_PROJECT}{cs.SEPARATOR_DOT}{mapped}"
            if mapped
            else _PROJECT
        )
    return targets


def test_each_import_path_resolves_as_python_resolves_it(tmp_path: Path) -> None:
    repo = _repo("import_shapes", tmp_path)
    _write(repo, STUB_MODULE)
    paths = [
        "example.com/shop",
        "example.com/shop/",
        "example.com/shop/util",
        "example.com/shop/util/deep",
        "example.com/shop/util/nowhere",
        "example.com/shop/tools",
        "example.com/shop/tools/cli",
        "example.com/shop/toolsx",
        "example.com/shopping",
        "example.com/real",
        "example.com/real/sub",
        "example.com/real//sub",
        "example.com/app",
        "fmt",
        "net/http",
        "",
    ]
    source = "package probe\n\nimport (\n" + "".join(
        f'\tp{index} "{path}"\n' for index, path in enumerate(paths)
    )
    (repo / "probe.go").write_text(f"{source})\n", encoding=cs.ENCODING_UTF8)

    [facts] = engine_frame.go_file_facts(repo, _PROJECT, ["probe.go"])

    assert facts.clause == "probe"
    assert facts.imports is not None
    expected = {
        f"p{index}": target
        for index, (path, target) in enumerate(
            zip(paths, _python_targets(repo, paths), strict=True)
        )
        if path
    }
    assert facts.imports == expected


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_a_go_mod_reached_only_through_a_linked_folder_declares_nothing(
    tmp_path: Path,
) -> None:
    outside = _write(tmp_path / "outside", {"go.mod": "module example.com/far\n"})
    repo = _write(
        tmp_path / "repo",
        {"main.go": 'package main\n\nimport "example.com/far/x"\n'},
    )
    (repo / "linked").symlink_to(outside, target_is_directory=True)
    (outside / "x").mkdir()

    [facts] = engine_frame.go_file_facts(repo, _PROJECT, ["main.go"])

    assert discover_go_module_paths(repo) == []
    assert facts.imports == {"x": "example.com/far/x"}


def test_a_wide_file_is_read_as_its_text(tmp_path: Path) -> None:
    repo = _repo("odd_files", tmp_path)

    wide, wide_be = engine_frame.go_file_facts(
        repo, _PROJECT, ["wide.go", "wide_be.go"]
    )

    assert wide == engine_frame.GoFileFacts(
        clause="odd", imports={"w": "strings"}, constraint="<always>"
    )
    assert wide_be.imports == {"unicode": "unicode"}


def test_a_file_that_cannot_be_read_still_has_its_name_s_constraint(
    tmp_path: Path,
) -> None:
    [facts] = engine_frame.go_file_facts(tmp_path, _PROJECT, ["gone_windows.go"])

    assert facts == engine_frame.GoFileFacts(
        clause=None, imports=None, constraint="windows"
    )
