"""Go's definitions on the Rust engine against Python's pass 2.

docs/reports/PHASE3_GO.md, section 10 (step 4). Under a preview that puts Go
on Rust, the engine reads every Go file of a full build, registers what pass
2 registers from each and places the receiver methods, and the run takes
that index in place of Python's (`go_engine.py`). These tests index the same
repository with Go on Python and on the engine and compare the project
index hand-offs line for line: every corner pass 2 meets (generics, embeds,
receivers of either kind, package clauses, build variants, `init` and blank
names, cgo and the other import forms, first results, a recovered parse,
another language's names beside Go's), and every Go snippet the Go tests
write. The engine's index is the same on one thread, two and every core, at
another path and under another hash seed; without a preview no run asks for
it.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, index_engine
from codebase_rag.config import settings
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.go.builds import ALWAYS, GoBuilds, name_constraint
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_engine_go import _go_snippets
from codebase_rag.tests.test_handoff_go_sections import GO_SECTION_FIXTURES
from codebase_rag.types_defs import EngineDefinition, NodeType
from codebase_rag.utils import qn_markers

L = cs.SupportedLanguage
_PROJECT = "demo"
_INDEX = "index.txt"
_GO_MOD = "go.mod"
_MODULE = "module example.com/m\n\ngo 1.22\n"
_SHOWN = 20
_REPO_ROOT = Path(__file__).resolve().parents[2]
# A deadline for the child process, not a performance assertion.
_CHILD_TIMEOUT_SECONDS = 300

# The corners of pass 2, each a repository of its own.
CORNERS: dict[str, dict[str, str]] = {
    "generics": {
        "box/box.go": (
            "package box\n\ntype Box[T any] struct{ v T }\n\n"
            "type Pair[K comparable, V any] = struct{ k K; v V }\n\n"
            "type Number interface{ ~int | ~float64 }\n\n"
            "func New[T any](v T) *Box[T] { return &Box[T]{v} }\n\n"
            "func (b *Box[T]) Get() T { return b.v }\n\n"
            "func (b Box[T]) Map(f func(T) T, rest ...T) (out Box[T], ok bool) "
            "{ return }\n\n"
            "func Keys[M ~map[K]V, K comparable, V any](m M) []K { return nil }\n"
        ),
    },
    "embeds": {
        "shape/shape.go": (
            'package shape\n\nimport "io"\n\ntype Base struct{ ID int }\n\n'
            "type Square struct {\n\tBase\n\t*io.PipeReader\n\tSide int\n}\n\n"
            "type Shape interface{ Area() float64 }\n\n"
            "type Solid interface {\n\tShape\n\tio.Reader\n\tVolume() float64\n}\n\n"
            "func (s Square) Area() float64 { return float64(s.Side) }\n"
        ),
    },
    "receivers": {
        "p/methods.go": (
            "package p\n\nfunc (s *S) Ptr() {}\n\nfunc (s S) Val() {}\n\n"
            "func (o Other) X() {}\n\nfunc (Missing) Y() {}\n"
        ),
        "p/types.go": "package p\n\ntype S struct{}\n",
        "q/other.go": "package q\n\ntype Other struct{}\n",
        "p/fixture_test.go": "package p\n\ntype Fixture struct{}\n",
        "p/uses.go": "package p\n\nfunc (f Fixture) Use() {}\n",
        "p/uses_test.go": "package p\n\nfunc (f Fixture) Check() {}\n",
        "p/ext_test.go": "package p_test\n\nfunc (s S) Ext() {}\n",
    },
    "build_variants": {
        "v/t.go": "package v\n\ntype T struct{}\n",
        "v/m_linux.go": "package v\n\nfunc (T) M() {}\n",
        "v/m_windows.go": "package v\n\nfunc (T) M() {}\n",
        "v/m_darwin.go": "package v\n\nfunc (T) M() {}\n",
        "v/u_linux.go": "package v\n\ntype U struct{}\n",
        "v/u_windows.go": "package v\n\ntype U struct{}\n",
        "v/w_windows.go": "package v\n\nfunc (U) W() {}\n",
        "v/x.go": "package v\n\nfunc (U) X() {}\n",
        "v/tuned.go": (
            "//go:build !windows && (amd64 || arm64)\n\npackage v\n\n"
            "func tuned() bool { return true }\n"
        ),
        "v/old.go": "// +build linux,386 darwin\n\npackage v\n\nfunc old() {}\n",
    },
    "init_and_blank": {
        "i/i.go": (
            'package i\n\nimport _ "embed"\n\nvar _ = 1\n\nfunc init() {}\n\n'
            "func init() {}\n\nfunc _() {}\n\nfunc _() {}\n\ntype _ struct{}\n\n"
            "func f() {}; func f() {}\n"
        ),
    },
    "imports": {
        "c/c.go": (
            'package c\n\n// #include <stdio.h>\nimport "C"\n\nimport (\n'
            '\t. "strings"\n\tf "fmt"\n\t"fmt"\n\t"example.com/m/lib/inner"\n'
            '\t"example.com/m"\n\t`raw/path`\n\t"github.com/x/y"\n'
            '\t"example.com/m/missing"\n)\n'
        ),
        "lib/inner/x.go": "package inner\n",
        "root.go": "package m\n",
    },
    "results": {
        "r/r.go": (
            'package r\n\nimport "example.com/m/model"\n\n'
            "func A() (*model.Item, error) { return nil, nil }\n\n"
            "func B() []Thing { return nil }\n\nfunc C() (n int) { return }\n\n"
            "func D() map[string]int { return nil }\n\n"
            'func E() int { return 0 }\n\nfunc E() string { return "" }\n\n'
            "func G[T any]() T { var t T; return t }\n"
        ),
    },
    "recovered": {
        "l/l.go": (
            "package l\n\nfunc f() {\n\ttype local struct{}\n\t_ = local{}\n}\n\n"
            "func (\n\ntype T struct {\n\nfunc g() {}\n"
        ),
        "l/noname.go": "package l\n\nfunc () {}\n\nfunc (r T) () {}\n",
    },
    "beside_another_language": {
        "util.go": "package m\n\nfunc Helper() {}\n\ntype Run struct{}\n",
        "util.py": "def Helper():\n    pass\n\nclass Run:\n    pass\n",
        "pkg/__init__.py": "",
        "pkg.go": "package m\n\nfunc InPkg() {}\n",
        "app/app.go": (
            'package app\n\nimport "example.com/m"\n\nfunc Run() { m.Helper() }\n'
        ),
    },
    # A C# class of `namespace Util` in `Core.cs` is `demo.Core.Util.Helper`,
    # extending the name of the Go module `Core/Util.go`: still C#'s, which
    # the hand-back must keep (#3944 review).
    "namespace_beside_a_go_module": {
        "Core.cs": (
            "namespace Util {\n    public class Helper {\n"
            "        public void Run() {}\n    }\n}\n"
        ),
        "Core/Util.go": "package util\n\nfunc F() {}\n",
    },
    # The same name declared in a C# namespace and a Go package that share a
    # qualified prefix: the C# class keeps it, and Go's function takes the
    # variant (#3944 review).
    "same_name_in_a_namespace_and_a_go_module": {
        "Core.cs": "namespace Util {\n    public class Helper {}\n}\n",
        "Core/Util.go": "package util\n\nfunc Helper() {}\n",
    },
    # A Go method placed in stage 6 under the name a Python function of a
    # later file took in pass 2 (#3944 review).
    "go_method_beside_a_python_function": {
        "util.go": "package util\n\ntype x struct{}\n\nfunc (x) f() {}\n",
        "util/x.py": "def f():\n    pass\n",
    },
    # Another language's variant claims the line a Go function's own
    # variant asks for, so Go's takes its column too (#3944 review).
    "a_variant_claims_the_line_go_asks_for": {
        "Core.py": (
            "class Util:\n    def Helper(self):\n        pass\n"
            "    def Helper(self):\n        pass\n"
        ),
        "Core/Util.go": "package util\n\n// x\nfunc Helper() {}\n",
    },
    # A Go method's receiver named like a C# class another language holds
    # under the package's name: the method goes to the Go type, which took
    # the variant (#3944).
    "receiver_beside_a_held_class": {
        "Core.cs": "namespace Util {\n    public class T {}\n}\n",
        "Core/Util.go": "package util\n\ntype T struct{}\n\nfunc (T) M() {}\n",
    },
    # A Go method's receiver named like a Python class beside the package:
    # only the Go type takes it (#3944 review).
    "receiver_beside_a_python_class": {
        "a.py": "class T:\n    pass\n",
        "z.go": "package m\n\ntype T struct{}\n",
        "m.go": "package m\n\nfunc (T) M() {}\n",
    },
    # A Go interface method of a file walked before a Python function of the
    # same name: the Go file's place in pass 2 registers it first, as pass 2
    # does, though the engine reads the file, so Python's takes the variant.
    "python_function_after_a_go_interface_method": {
        "a.go": "package a\n\ntype b interface {\n\tX()\n}\n",
        "a/b.py": "def X():\n    pass\n",
    },
    # A notebook of another language registers no module, so the Go file of
    # its stem takes the name a notebook would (#3944 review).
    "notebook_not_python_beside_go": {
        "analysis.ipynb": json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "metadata": {},
                        "source": ["x <- 1\n"],
                        "outputs": [],
                        "execution_count": None,
                    }
                ],
                "metadata": {
                    "kernelspec": {"language": "R", "name": "ir"},
                    "language_info": {"name": "R"},
                },
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        "analysis.ipynb.go": "package m\n\nfunc Plot() {}\n",
    },
    **{f"handoff_{name}": files for name, files in GO_SECTION_FIXTURES.items()},
}


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    # Both sides run the same helper; the corners are about pass 2.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


@pytest.fixture
def go_previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({L.GO}))


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in {_GO_MOD: _MODULE, **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=cs.ENCODING_UTF8)
    return root


@contextmanager
def _embedded_graph(path: Path) -> Iterator[MemgraphIngestor]:
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(path),
    ) as ingestor:
        ingestor.ensure_constraints()
        yield ingestor


def _index_by(repo: Path, scratch: Path, spec: str) -> tuple[GraphUpdater, bytes]:
    """`repo` indexed afresh under `spec`: the updater, and the `index.txt`
    its run wrote."""
    parsers, queries = load_parsers()
    if L.GO not in parsers:
        pytest.skip("go parser not available")
    with _embedded_graph(scratch / "graph.sqlite") as ingestor:
        updater = GraphUpdater(
            ingestor=ingestor,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=scratch / "state",
            handoff_dir=scratch / "handoffs",
            index_engine=parse_index_engine(spec),
        )
        updater.run(force=True)
    return updater, (scratch / "handoffs" / _INDEX).read_bytes()


def _index(repo: Path, scratch: Path, spec: str) -> bytes:
    return _index_by(repo, scratch, spec)[1]


def _difference(python: bytes, rust: bytes) -> list[str]:
    python_lines = set(python.decode(cs.ENCODING_UTF8).splitlines())
    rust_lines = set(rust.decode(cs.ENCODING_UTF8).splitlines())
    return sorted(
        [f"-{line}" for line in python_lines - rust_lines]
        + [f"+{line}" for line in rust_lines - python_lines]
    )


def _assert_same(python: bytes, rust: bytes) -> None:
    difference = _difference(python, rust)
    assert not difference, (
        f"{len(difference)} lines differ, - Python's, + the engine's:\n"
        + "\n".join(difference[:_SHOWN])
    )


# The corners where another language holds a name a Go definition asks for.
_HELD_CORNERS = (
    "a_variant_claims_the_line_go_asks_for",
    "go_method_beside_a_python_function",
    "python_function_after_a_go_interface_method",
    "receiver_beside_a_held_class",
    "same_name_in_a_namespace_and_a_go_module",
)
# A column and a file no corner's definitions hold.
_UNHELD_COLUMN = 77
_LATER_FILE = "later.go"


class HandBacks:
    """Each hand-back of a test, with the registry it wrote into, as how
    many definitions it carried: a run that never asked the engine would
    compare Python with itself. Counted by updater: the `both` engine mode
    indexes a compared repository twice more, into registries of its own."""

    def __init__(self) -> None:
        self.made: list[tuple[FunctionRegistryTrie, int]] = []

    def of(self, updater: GraphUpdater) -> list[int]:
        return [
            count
            for registry, count in self.made
            if registry is updater.function_registry
        ]


@pytest.fixture
def handed_back(monkeypatch: pytest.MonkeyPatch) -> HandBacks:
    made = HandBacks()
    real = go_engine.hand_back

    def counted(parts: go_engine.GoIndexParts, into: go_engine.GoRegistries) -> None:
        made.made.append((into.registry, len(parts.definitions)))
        real(parts, into)

    monkeypatch.setattr(go_engine, "hand_back", counted)
    return made


_CORNER_BUCKETS: dict[str, tuple[str, ...]] = {
    "core": ("generics", "embeds", "receivers", "results", "recovered"),
    "builds_and_imports": ("build_variants", "init_and_blank", "imports"),
    "cross_language": (
        "beside_another_language",
        "namespace_beside_a_go_module",
        "same_name_in_a_namespace_and_a_go_module",
        "go_method_beside_a_python_function",
        "python_function_after_a_go_interface_method",
        "a_variant_claims_the_line_go_asks_for",
        "receiver_beside_a_held_class",
        "receiver_beside_a_python_class",
        "notebook_not_python_beside_go",
    ),
    "handoff": tuple(sorted(f"handoff_{name}" for name in GO_SECTION_FIXTURES)),
}


@pytest.mark.usefixtures("go_previewed")
class TestTheEnginesIndexIsPythons:
    @pytest.mark.parametrize("bucket", sorted(_CORNER_BUCKETS))
    def test_on_each_corner_of_pass_2(
        self, bucket: str, tmp_path: Path, handed_back: HandBacks
    ) -> None:
        assert {c for cs_ in _CORNER_BUCKETS.values() for c in cs_} == set(CORNERS)
        for corner in _CORNER_BUCKETS[bucket]:
            case_dir = tmp_path / corner
            repo = _write(case_dir / "repo", CORNERS[corner])

            python = _index(repo, case_dir / "python", L.PYTHON)
            updater, rust = _index_by(repo, case_dir / "rust", f"{L.GO}=rust")

            assert len(handed_back.of(updater)) == 1, corner
            _assert_same(python, rust)

    def test_a_name_another_language_holds_keeps_its_duplicates(
        self, tmp_path: Path, handed_back: HandBacks
    ) -> None:
        for corner in _HELD_CORNERS:
            case_dir = tmp_path / corner
            repo = _write(case_dir / "repo", CORNERS[corner])

            python, _ = _index_by(repo, case_dir / "python", L.PYTHON)
            rust, _ = _index_by(repo, case_dir / "rust", f"{L.GO}=rust")

            assert len(handed_back.of(rust)) == 1, corner
            naturals = sorted(
                {qn_markers.natural_qn(qn) for qn in python.function_registry.keys()}
            )
            for natural in naturals:
                held = python.function_registry.variants(natural)
                assert rust.function_registry.variants(natural) == held, (
                    corner,
                    natural,
                )
                # The lines and files claimed are the same: a later definition
                # of each line, at a column no one holds, is named alike.
                for qn in held:
                    line = qn_markers.marker_line(qn) or 1
                    assert rust.function_registry.register_unique_qn(
                        natural, line, _UNHELD_COLUMN, origin=_LATER_FILE
                    ) == python.function_registry.register_unique_qn(
                        natural, line, _UNHELD_COLUMN, origin=_LATER_FILE
                    )

    def test_on_every_go_snippet_the_tests_write(
        self, tmp_path: Path, handed_back: HandBacks
    ) -> None:
        snippets = _go_snippets()
        files = {
            f"s{index:04d}/s.go": source.decode(cs.ENCODING_UTF8, errors="replace")
            for index, source in enumerate(snippets)
        }
        repo = _write(tmp_path / "repo", files)

        python = _index(repo, tmp_path / "python", L.PYTHON)
        updater, rust = _index_by(repo, tmp_path / "rust", f"{L.GO}=rust")

        # The corpus must not shrink unnoticed.
        assert len(snippets) > 400
        assert handed_back.of(updater)[0] > 1000
        _assert_same(python, rust)

    def test_on_wide_sources(self, tmp_path: Path, handed_back: HandBacks) -> None:
        # A UTF-16 or UTF-32 file with its mark is parsed as the UTF-8 it
        # holds (#3153); one that does not decode, as the bytes it is.
        text = "package w\n\nfunc Caf\u00e9() int { return 1 }\n"
        repo = _write(tmp_path / "repo", {})
        utf16 = codecs.BOM_UTF16_LE + text.encode("utf-16-le")
        sources = {
            "a.go": utf16,
            "b.go": codecs.BOM_UTF32_BE + text.encode("utf-32-be"),
            "c.go": utf16[:-1],
            "d.go": codecs.BOM_UTF16_BE + b"\xd8\x00\x00a",
        }
        for name, data in sources.items():
            (repo / name).write_bytes(data)

        python = _index(repo, tmp_path / "python", L.PYTHON)
        updater, rust = _index_by(repo, tmp_path / "rust", f"{L.GO}=rust")

        assert handed_back.of(updater) == [2]
        _assert_same(python, rust)


@pytest.mark.usefixtures("go_previewed")
class TestTheRunTakesTheEnginesAnswers:
    def test_a_definition_the_engine_leaves_out_leaves_the_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Python registered `New` too: only a hand-back that replaces what
        # pass 2 registered drops it. The test's own run hands back first;
        # the `both` engine mode's scratch runs, after it, keep the engine's
        # answers.
        real = go_engine.hand_back
        first: list[FunctionRegistryTrie] = []

        def without_new(
            parts: go_engine.GoIndexParts, into: go_engine.GoRegistries
        ) -> None:
            first.append(into.registry)
            if into.registry is first[0]:
                kept = [found for found in parts.definitions if found.name != "New"]
                parts = parts._replace(definitions=kept)
            real(parts, into)

        monkeypatch.setattr(go_engine, "hand_back", without_new)
        repo = _write(tmp_path / "repo", GO_SECTION_FIXTURES["go_package_across_files"])

        lines = _index(repo, tmp_path / "rust", f"{L.GO}=rust").decode().splitlines()

        assert not [line for line in lines if "store.item.New" in line]
        assert any("store.item.Item" in line for line in lines)

    # On a build that lists no language: Go's own lists it since step 10.
    @pytest.mark.usefixtures("engine_lists_nothing")
    def test_without_a_preview_no_run_asks_the_engine(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handed_back: HandBacks
    ) -> None:
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset())
        repo = _write(tmp_path / "repo", CORNERS["receivers"])

        _index(repo, tmp_path / "rust", f"{L.GO}=rust")

        assert handed_back.made == []

    def test_an_incremental_run_takes_the_engines_answers_too(
        self, tmp_path: Path, handed_back: HandBacks
    ) -> None:
        # The engine reads every walked Go file on a sync as on a full build,
        # and its index replaces what Python registered and would have read
        # back (step 8; test_go_engine_incremental.py).
        repo = _write(tmp_path / "repo", CORNERS["receivers"])
        parsers, queries = load_parsers()
        if L.GO not in parsers:
            pytest.skip("go parser not available")
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
                index_engine=parse_index_engine(f"{L.GO}=rust"),
            )
            updater.run()
            (repo / "p" / "types.go").write_text(
                "package p\n\ntype S struct{ A int }\n", encoding=cs.ENCODING_UTF8
            )
            updater.run()

        assert len(handed_back.of(updater)) == 2


def _engine_index(repo: Path, threads: int) -> go_engine.GoIndexParts:
    """The engine's Go index of every file of `repo`, on `threads`."""
    files = sorted(
        (path.relative_to(repo).as_posix(), path)
        for path in repo.rglob("*")
        if path.is_file()
    )
    claims = [
        engine_frame.ModuleClaim(index, rel, L.GO)
        for index, (rel, _path) in enumerate(files)
        if rel.endswith(cs.EXT_GO)
    ]
    made = engine_frame.new_engine(threads)
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_frame, "engine", lambda: made)
        return go_engine.go_index(
            repo, _PROJECT, dict(files), claims, [], None, None
        ).parts


@pytest.fixture(scope="module")
def snippet_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    files = {
        f"s{index:04d}/s.go": source.decode(cs.ENCODING_UTF8, errors="replace")
        for index, source in enumerate(_go_snippets())
    }
    files.update(
        (f"c_{corner}/{rel}", text)
        for corner, corner_files in CORNERS.items()
        for rel, text in corner_files.items()
        if rel.endswith(cs.EXT_GO)
    )
    return _write(tmp_path_factory.mktemp("go_engine") / "repo", files)


class TestTheEnginesIndexIsTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(
        self, snippet_repo: Path, tmp_path: Path
    ) -> None:
        one = _engine_index(snippet_repo, 1)

        assert len(one.definitions) > 1000
        assert _engine_index(snippet_repo, 2) == one
        assert _engine_index(snippet_repo, 0) == one

        # Same at another path and under another hash seed.
        moved = tmp_path / "elsewhere" / "repo"
        shutil.copytree(snippet_repo, moved)
        written = []
        for seed, repo in (("1", snippet_repo), ("4242", moved)):
            out = tmp_path / f"index-{seed}.txt"
            subprocess.run(
                [sys.executable, "-c", _CHILD, str(repo), str(out)],
                check=True,
                cwd=_REPO_ROOT,
                env={**os.environ, "PYTHONHASHSEED": seed},
                timeout=_CHILD_TIMEOUT_SECONDS,
            )
            written.append(out.read_bytes())

        assert written[0] == written[1]
        assert written[0].count(b"\n") > 1000


# Writes the engine's Go index of a repository, as the hand-back takes it,
# in a process of its own: its hash seed and its path are the test's.
_CHILD = r"""
import sys
from pathlib import Path
from codebase_rag import constants as cs, engine_frame, go_engine
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted((p.relative_to(repo).as_posix(), p) for p in repo.rglob("*") if p.is_file())
claims = [engine_frame.ModuleClaim(i, rel, cs.SupportedLanguage.GO)
          for i, (rel, _p) in enumerate(files) if rel.endswith(cs.EXT_GO)]
parts = go_engine.go_index(repo, "demo", dict(files), claims, [], None, None).parts
lines = [repr(d._replace(origin=None)) for d in parts.definitions]
lines += [repr((qn, p.relative_to(repo).as_posix())) for qn, p in parts.modules.items()]
lines += [repr(item) for item in sorted(parts.parents.items())]
lines += [repr(item) for item in sorted(parts.imports.items())]
lines += [repr(item) for item in sorted(parts.packages.items())]
lines += [repr(item) for item in sorted(parts.methods.items())]
lines += [repr(item) for item in sorted(parts.return_types.items())]
lines += [repr(item) for item in sorted(parts.builds.items())]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
"""


class TestTheHandBack:
    def test_the_registry_numbers_a_later_duplicate_as_its_own_would(
        self, tmp_path: Path
    ) -> None:
        # Hold `F` and `F@3` as the engine registered them, then register a
        # third `F` at line 3 from another file, and a fourth: the
        # bookkeeping the engine's order rebuilt numbers them as a registry
        # that had registered all four itself.
        simple_names: defaultdict[str, set[str]] = defaultdict(set)
        held = FunctionRegistryTrie(simple_name_lookup=simple_names)
        held["p.a.F"] = NodeType.METHOD
        held["p.a.Stale"] = NodeType.FUNCTION
        own = FunctionRegistryTrie(simple_name_lookup=defaultdict(set))
        taken = []
        for line, column, origin in ((1, 0, "x"), (3, 0, "y")):
            qn = own.register_unique_qn("p.a.F", line, column, origin=origin)
            own[qn] = NodeType.METHOD
            taken.append(
                EngineDefinition(
                    qn, "p.a.F", NodeType.METHOD, "F", line, column, origin
                )
            )

        held.replace_definitions({"p.a.F", "p.a.Stale"}, taken)

        assert dict(held.items()) == dict(own.items())
        assert held.variants("p.a.F") == own.variants("p.a.F")
        assert simple_names["F"] == {"p.a.F", "p.a.F@3"}
        assert simple_names["Stale"] == set()
        for registry in (held, own):
            assert registry.register_unique_qn("p.a.F", 3, 0, origin="z") == (
                "p.a.F@3_10000"
            )
            assert registry.register_unique_qn("p.a.F", 3, 4, origin="z") == (
                "p.a.F@3_4"
            )

        # A constraint read by the engine is held until the file changes.
        (tmp_path / "a_linux.go").write_text("package a\n", encoding=cs.ENCODING_UTF8)
        builds = GoBuilds(tmp_path)
        builds.adopt("a_linux.go", ALWAYS)
        assert builds.constraint("a_linux.go") == ALWAYS
        os.utime(tmp_path / "a_linux.go", ns=(0, 0))
        assert builds.constraint("a_linux.go") == name_constraint("a_linux.go")


class TestTheReadAhead:
    """The read `go_engine.go_read` makes before pass 2 is of one repository,
    for the rows and members it was asked for: `go_index` folds it only
    where the call asks for the same, and refuses it otherwise, keeping it."""

    @staticmethod
    def _claims() -> list[engine_frame.ModuleClaim]:
        return [engine_frame.ModuleClaim(0, "p/a.go", L.GO)]

    def test_a_read_of_another_root_is_refused_and_kept(self, tmp_path: Path) -> None:
        here = _write(tmp_path / "here", {"p/a.go": "package p\n\nfunc Here() {}\n"})
        there = _write(tmp_path / "there", {"p/a.go": "package p\n\nfunc There() {}\n"})
        read = go_engine.go_read(there, ["p/a.go"])
        files = {"p/a.go": here / "p" / "a.go"}
        claims = self._claims()

        with pytest.raises(ValueError, match="another root"):
            go_engine.go_index(here, _PROJECT, files, claims, [], None, None, read=read)

        slots = go_engine.go_slot_definitions(read, ["p/a.go"])["p/a.go"]
        assert slots is not None
        assert [definition.name for definition in slots] == ["There"]
        found = go_engine.go_index(
            there,
            _PROJECT,
            {"p/a.go": there / "p" / "a.go"},
            claims,
            [],
            None,
            None,
            read=read,
        )
        assert [d.qualified_name for d in found.parts.definitions] == [
            f"{_PROJECT}.p.a.There"
        ]

    def test_a_relative_root_is_one_folder_for_the_fold_and_after(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The fold runs without the interpreter lock, so another thread can
        # move the process to another working folder meanwhile. A relative
        # root names the folder it named when the call began, for the read's
        # check, the fold and every stage after it on the handle: the call
        # pass reads here's file, not there's, though the process moved.
        here = _write(
            tmp_path / "here" / "repo", {"p/a.go": "package p\n\nfunc F() {}\n"}
        )
        _write(tmp_path / "there" / "repo", {"p/a.go": "package p\n\nfunc G() {}\n"})
        monkeypatch.chdir(tmp_path / "here")
        root = Path("repo")
        read = go_engine.go_read(root, ["p/a.go"])
        found = go_engine.go_index(
            root,
            _PROJECT,
            {"p/a.go": root / "p" / "a.go"},
            self._claims(),
            [],
            None,
            None,
            read=read,
        )
        monkeypatch.chdir(tmp_path / "there")
        go_engine.go_link(found.held, {}, [], go_engine.GoFacts((), (), (), ()))
        calls = go_engine.go_calls(
            found.held, ["p/a.go"], go_engine.GoCallFacts({}, (), ())
        )

        assert [d.qualified_name for d in found.parts.definitions] == [
            f"{_PROJECT}.p.a.F"
        ]
        assert calls.apart == []
        assert [file.digest for file in calls.files] == [
            hashlib.md5((here / "p" / "a.go").read_bytes()).hexdigest()
        ]

    def test_a_read_for_other_rows_is_refused(self, tmp_path: Path) -> None:
        repo = _write(tmp_path / "repo", {"p/a.go": "package p\n\nfunc F() {}\n"})
        read = go_engine.go_read(repo, ["p/a.go"])
        files = {"p/a.go": repo / "p" / "a.go"}
        claims = self._claims()

        with pytest.raises(ValueError, match="other rows or members"):
            go_engine.go_index(
                repo,
                _PROJECT,
                files,
                claims,
                [],
                None,
                None,
                definition_props=True,
                rows_paths=["p/a.go"],
                read=read,
            )
