"""The I/O group's view of Go on the Rust engine against Python's.

docs/reports/PHASE3_GO.md, section 10 (step 9). With the `io` capture group
on, under a preview that puts Go on Rust, the engine walks Go's calls as it
does with the group off, and lists each Go caller where Python's call pass
would reach it: its node's span, its local variable types, its positional
parameter slots and the callee of each call under it. Python's I/O access,
RPC exposure and flow walks run on those callers (`engine_io_view.py`), the
flow walk's `resolve_function_call` answered for a Go call from the
engine's table, and Python's call pass walks no Go file and reads nothing of
Go back from the graph. These tests index the same repository with Go on
Python and on the engine, every capture group on, and compare the project
index hand-offs and the stored graphs line for line: reads and writes
through the standard library and through handles, flows through helpers,
returns, parameters (variadic and unnamed ones too), methods, closures and
module-scope values, connect-go clients and servers, call-registered
routes, a sync after an edit, and every Go snippet the tests write, on one
thread, two and every core. Under the preview py-tree-sitter reads Go with
the grammar the extension compiles, as the engine does, and the RPC pass
reads Go's trees without Go's analysis.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from tree_sitter import Language, Node

from codebase_rag import constants as cs
from codebase_rag import (
    engine_frame,
    go_engine,
    graph_updater,
    index_engine,
    parser_loader,
)
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.crate_grammars import crate_language
from codebase_rag.engine_frame import GoIndexHandle
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.call_resolver import CallResolver
from codebase_rag.tests import test_go_engine_incremental as incremental
from codebase_rag.tests.test_engine_go import _go_snippets
from codebase_rag.tests.test_go_engine_index import _write
from codebase_rag.tests.test_go_engine_interfaces import (
    Indexed,
    _assert_same,
    _both,
)
from codebase_rag.types_defs import GoCaller, GoCallParts
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_RPC_EXPOSURE = Path(__file__).resolve().parents[1] / "parsers" / "rpc_exposure.py"
_GO_ANALYSIS = "codebase_rag.parsers.go"
_IO_RELATIONSHIPS = tuple(
    f"\t{rel}\t" for rel in cs.CAPTURE_GROUP_RELS[cs.CaptureGroup.IO]
)
_CONNECT_GEN = (
    "package userv1connect\n\n"
    "type UserServiceHandler interface {\n"
    "\tGetUser(id string) error\n"
    "\tPutUser(id string) error\n"
    "}\n\n"
    "type UserServiceClient interface {\n\tGetUser(id string) error\n}\n\n"
    "func NewUserServiceHandler(svc UserServiceHandler) (string, int) {\n"
    '\treturn "", 0\n'
    "}\n\n"
    "func NewUserServiceClient(c any, url string) UserServiceClient {\n"
    "\treturn nil\n"
    "}\n"
)

_HELPER_WRITES = (
    'package util\n\nimport "os"\n\n'
    "func Helper(s string) {\n"
    '\tos.WriteFile("held.txt", []byte(s), 0o600)\n}\n\n'
    'func Use() {\n\tHelper(os.Getenv("A"))\n}\n'
)
_OTHER_CALLS_HELPER = (
    'package util\n\nimport "os"\n\nfunc Other() {\n\tHelper(os.Getenv("B"))\n}\n'
)


def _go_build_writing(tag: str) -> str:
    return (
        f'//go:build {tag}\n\npackage util\n\nimport "os"\n\n'
        "func (T) M(s string) {\n"
        f'\tos.WriteFile("{tag}.txt", []byte(s), 0o600)\n}}\n'
    )


IO_CORNERS: dict[str, dict[str, str]] = {
    "reads_and_writes": {
        "s/s.go": (
            'package s\n\nimport (\n\t"net/http"\n\t"os"\n)\n\n'
            "func Load(path string) ([]byte, error) {\n"
            "\treturn os.ReadFile(path)\n}\n\n"
            "func Save(data []byte) error {\n"
            '\treturn os.WriteFile("out.json", data, 0o644)\n}\n\n'
            "func Fetch() (*http.Response, error) {\n"
            '\treturn http.Get("https://example.com/items")\n}\n'
        ),
    },
    "flows_through_helpers": {
        "f/f.go": (
            'package f\n\nimport "os"\n\n'
            'func key() string {\n\treturn os.Getenv("API_KEY")\n}\n\n'
            "func pass(s string) string {\n\treturn s\n}\n\n"
            "func write(path string, s string) {\n"
            "\tos.WriteFile(path, []byte(s), 0o600)\n}\n\n"
            "func Run() {\n\tv := pass(key())\n"
            '\twrite("out.txt", v)\n'
            "\tfunc(s string) {\n"
            '\t\tos.WriteFile("lit.txt", []byte(s), 0o600)\n'
            "\t}(v)\n}\n"
        ),
    },
    "slots": {
        "v/v.go": (
            'package v\n\nimport "os"\n\n'
            "func log(prefix string, _ int, parts ...string) {\n"
            "\tos.WriteFile(prefix, []byte(parts[0]), 0o600)\n}\n\n"
            "func drop(string, data string) {\n"
            '\tos.WriteFile("drop.txt", []byte(data), 0o600)\n}\n\n'
            "func Run() {\n"
            '\tlog("p.txt", 1, os.Getenv("A"), os.Getenv("B"))\n'
            '\tdrop(os.Getenv("C"), os.Getenv("D"))\n}\n'
        ),
    },
    "methods": {
        "m/m.go": (
            'package m\n\nimport "os"\n\n'
            "type Store struct {\n\tpath string\n}\n\n"
            "func (s *Store) Put(v string) {\n"
            "\tos.WriteFile(s.path, []byte(v), 0o600)\n}\n\n"
            "func (s Store) Get() string {\n"
            '\tdata, _ := os.ReadFile("store.db")\n'
            "\treturn string(data)\n}\n\n"
            'func Use(s *Store) {\n\ts.Put(os.Getenv("X"))\n'
            "\tother := &Store{}\n\tother.Put(s.Get())\n}\n"
        ),
    },
    "module_scope": {
        "g/g.go": (
            'package g\n\nimport "os"\n\n'
            'var home = os.Getenv("HOME")\n\n'
            'var config, _ = os.ReadFile("config.yaml")\n\n'
            "func Dump() {\n"
            '\tos.WriteFile("home.txt", []byte(home), 0o600)\n}\n'
        ),
    },
    "handles": {
        "h/h.go": (
            'package h\n\nimport "os"\n\n'
            "func Log() error {\n"
            '\tf, err := os.Create("app.log")\n'
            "\tif err != nil {\n\t\treturn err\n\t}\n"
            "\tdefer f.Close()\n"
            '\t_, err = f.Write([]byte(os.Getenv("Y")))\n'
            "\treturn err\n}\n"
        ),
    },
    "shadowed_package": {
        "w/w.go": (
            'package w\n\nimport "os"\n\n'
            "type fake struct{}\n\n"
            "func (fake) WriteFile(name string, data []byte, mode int) {}\n\n"
            "func Run() {\n"
            '\tsecret := os.Getenv("S")\n'
            "\tos := fake{}\n"
            '\tos.WriteFile("x.txt", []byte(secret), 0)\n}\n'
        ),
    },
    "across_packages": {
        "p/p.go": (
            'package p\n\nimport (\n\t"os"\n\n\t"example.com/m/q"\n)\n\n'
            'func Run() {\n\tq.Write(os.Getenv("TOKEN"))\n}\n'
        ),
        "q/q.go": (
            'package q\n\nimport "os"\n\n'
            "func Write(v string) {\n"
            '\tos.WriteFile("token.txt", []byte(v), 0o600)\n}\n'
        ),
    },
    "connect": {
        "gen/userv1connect/user.connect.go": _CONNECT_GEN,
        "svc/server.go": (
            "package server\n\ntype Server struct{}\n\n"
            "func New() *Server {\n\treturn &Server{}\n}\n\n"
            "func (s *Server) GetUser(id string) error {\n\treturn nil\n}\n\n"
            "func (s *Server) PutUser(id string) error {\n\treturn nil\n}\n"
        ),
        "main.go": (
            "package main\n\n"
            'import userv1 "example.com/m/gen/userv1connect"\n'
            'import "example.com/m/svc"\n\n'
            "func main() {\n"
            "\tuSrv := server.New()\n"
            "\tpath, handler := userv1.NewUserServiceHandler(uSrv)\n"
            "\t_ = path\n\t_ = handler\n"
            '\tclient := userv1.NewUserServiceClient(nil, "http://users")\n'
            '\tclient.GetUser("1")\n'
            "}\n"
        ),
    },
    "routes": {
        "main.go": (
            "package main\n\n"
            'import (\n\t"net/http"\n\n\t"github.com/gin-gonic/gin"\n)\n\n'
            "func handleInventory(w http.ResponseWriter, r *http.Request) {}\n\n"
            "func getUser(c *gin.Context) {}\n\n"
            "func main() {\n"
            '\thttp.HandleFunc("/inventory", handleInventory)\n'
            '\thttp.HandleFunc("GET /health", func(w http.ResponseWriter, '
            "r *http.Request) {})\n"
            "\tr := gin.Default()\n"
            '\tr.GET("/users/:id", getUser)\n'
            "}\n"
        ),
    },
    # `Core.cs`'s `namespace Util` holds `demo.Core.Util.Helper` under Go's
    # module of `Core/Util.go`, so Go's `Helper` is its `@line` variant, a
    # caller that writes and a callee another file of the package hands a
    # value; `Use`'s `Helper(...)`, in its own file, resolves to the C#
    # class, as Python's one registry does (step 4's naming, step 7's
    # calls), and its flow binds Go's own first variant (#3954).
    "held_names": {
        "Core.cs": "namespace Util {\n    public class Helper {}\n}\n",
        "Core/Util.go": _HELPER_WRITES,
        "Core/x.go": _OTHER_CALLS_HELPER,
    },
    # `Core.py`, walked before `Core/Util.go`, holds the plain name with a
    # Python method: Go's `Helper` takes `@5` beside it.
    "held_by_a_python_method": {
        "Core.py": "class Util:\n    def Helper(self, s):\n        return s\n",
        "Core/Util.go": _HELPER_WRITES,
        "Core/x.go": _OTHER_CALLS_HELPER,
    },
    # Python's `def M` of `Core/Util/T.py` holds `demo.Core.Util.T.M`, so
    # each build's method `M` takes a variant of it, the Linux one first.
    "builds_beside_python": {
        "Core/Util/T.py": "def M(s):\n    return s\n",
        "Core/Util.go": (
            'package util\n\nimport "os"\n\ntype T struct{}\n\n'
            'func Use(t T) {\n\tt.M(os.Getenv("A"))\n}\n'
        ),
        "Core/t_linux.go": _go_build_writing("linux"),
        "Core/t_windows.go": _go_build_writing("windows"),
    },
}
_HELD_CLASS = "demo.Core.Util.Helper"
_HELD_FUNCTION = f"{_HELD_CLASS}@5"
# Each corner whose Go call names what another language holds: the holder,
# Go's own first definition under its name, and the file that one writes.
_HELD_CORNERS: dict[str, tuple[str, str, str]] = {
    "held_names": (_HELD_CLASS, _HELD_FUNCTION, "held.txt"),
    "held_by_a_python_method": (_HELD_CLASS, _HELD_FUNCTION, "held.txt"),
    "builds_beside_python": ("demo.Core.Util.T.M", "demo.Core.Util.T.M@7", "linux.txt"),
}
_EDITED_BESIDE_A_HOLDER = [
    (corner, edited)
    for corner in sorted(_HELD_CORNERS)
    for edited in sorted(IO_CORNERS[corner])
]


@pytest.fixture(autouse=True)
def _every_group_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # The names decide on these; the type checker's own tests follow.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)


@pytest.fixture
def go_previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({L.GO}))


class Calls:
    """The call passes the engine's runs handed back, by the run's
    unresolved-references map: a run that never asked would compare Python
    with itself, and `--engine-mode both` indexes a compared repository
    twice more, with updaters of its own."""

    def __init__(self) -> None:
        self.made: list[tuple[dict[str, set[str]], GoCallParts]] = []

    def callers(self, updater: GraphUpdater | None) -> list[GoCaller]:
        assert updater is not None
        held = updater.factory.import_processor.unresolved_references
        return [
            caller
            for into, found in self.made
            if into is held
            for file in found.files
            for caller in file.callers
        ]


@pytest.fixture
def called(monkeypatch: pytest.MonkeyPatch) -> Calls:
    made = Calls()
    real = go_engine.hand_back_calls

    def counted(
        found: GoCallParts,
        unresolved: dict[str, set[str]],
        sink: go_engine.IngestorProtocol,
    ) -> None:
        made.made.append((unresolved, found))
        real(found, unresolved, sink)

    monkeypatch.setattr(go_engine, "hand_back_calls", counted)
    return made


def _io_lines(graph: list[str]) -> list[str]:
    return [line for line in graph if any(rel in line for rel in _IO_RELATIONSHIPS)]


def _flows_through(lines: list[str], written: str, through: str) -> bool:
    # `Use`'s environment variable reaches the file through `through`.
    return any(
        '"resource::ENV::A"' in line
        and f'"resource::FILE::{written}"' in line
        and f'"through":["{through}"]' in line
        for line in lines
    )


@pytest.mark.usefixtures("go_previewed")
class TestTheIoGroupsViewIsPythons:
    @pytest.mark.parametrize("corner", sorted(IO_CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path, called: Calls) -> None:
        repo = _write(tmp_path / "repo", IO_CORNERS[corner])

        python, rust = _both(repo, tmp_path)

        assert called.callers(rust.updater)
        # The corner must keep exercising the group.
        assert _io_lines(python.graph)
        _assert_same(python, rust)

    def test_a_held_name_is_listed_and_keyed_as_pythons_call_pass_names_it(
        self, tmp_path: Path, called: Calls
    ) -> None:
        repo = _write(tmp_path / "repo", IO_CORNERS["held_names"])

        python, rust = _both(repo, tmp_path)

        listed = {
            caller.qualified_name: {
                callee for callee, _ in caller.callees.values() if callee is not None
            }
            for caller in called.callers(rust.updater)
        }
        assert _HELD_FUNCTION in listed, sorted(listed)
        assert listed["demo.Core.Util.Use"] >= {(cs.NodeLabel.CLASS, _HELD_CLASS)}
        assert listed["demo.Core.x.Other"] >= {(cs.NodeLabel.FUNCTION, _HELD_FUNCTION)}
        # The writer's edge, and the value `Other` hands it, are keyed by
        # the name Python's call pass gives `Helper`.
        held = [
            line for line in _io_lines(python.graph) if f'"{_HELD_FUNCTION}"' in line
        ]
        assert {line.split("\t")[1] for line in held} == {
            cs.RelationshipType.WRITES_TO,
            cs.RelationshipType.FLOWS_TO,
        }, _io_lines(python.graph)
        _assert_same(python, rust)

    @pytest.mark.parametrize("corner", sorted(_HELD_CORNERS))
    def test_a_go_call_of_a_held_name_flows_into_gos_own_first_definition(
        self, corner: str, tmp_path: Path
    ) -> None:
        # The call means Go's own definitions, never another language's
        # namesake holding their natural name (#3954): its flow binds Go's
        # first, as the call pass reads what is under one definition, and
        # the value `Use` hands it reaches what that one writes.
        holder, own, written = _HELD_CORNERS[corner]
        repo = _write(tmp_path / "repo", IO_CORNERS[corner])

        python, rust = _both(repo, tmp_path)

        for indexed in (python, rust):
            lines = _io_lines(indexed.graph)
            assert not [line for line in lines if f'"{holder}"' in line], lines
            assert _flows_through(lines, written, own), lines
        _assert_same(python, rust)

    @pytest.mark.parametrize("how", ["sync", "reingest"])
    @pytest.mark.parametrize(("corner", "edited"), _EDITED_BESIDE_A_HOLDER)
    def test_after_an_edit_beside_a_holder(
        self, corner: str, edited: str, how: str, tmp_path: Path
    ) -> None:
        # Each file edited alone, so the holder or Go's definitions are read
        # back from the graph, or re-parsed, before Go's calls are walked.
        _holder, own, written = _HELD_CORNERS[corner]
        files = IO_CORNERS[corner]
        repo = incremental._repo(tmp_path / "repo", files)
        python, rust = incremental._synced(repo, tmp_path)
        comment = "# edited\n" if edited.endswith(cs.EXT_PY) else "// edited\n"

        incremental._write(repo, {edited: files[edited] + comment})
        for synced in (python, rust):
            if how == "sync":
                synced.run()
            else:
                synced.reingest([edited], [])

        assert _flows_through(_io_lines(rust.graph), written, own)
        incremental._assert_engines_agree(python, rust)
        incremental._assert_fresh(rust, tmp_path / "fresh")

    def test_on_every_go_snippet_the_tests_write(
        self, tmp_path: Path, called: Calls
    ) -> None:
        snippets = _go_snippets()
        files = {
            f"s{index:04d}/s.go": source.decode(cs.ENCODING_UTF8, errors="replace")
            for index, source in enumerate(snippets)
        }
        repo = _write(tmp_path / "repo", files)

        python, rust = _both(repo, tmp_path)

        assert len(snippets) > 400
        assert len(called.callers(rust.updater)) > 1000
        assert len(_io_lines(python.graph)) > 50
        _assert_same(python, rust)

    @pytest.mark.parametrize("threads", [1, 2, 0])
    def test_on_one_thread_two_and_every_core(
        self,
        threads: int,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        called: Calls,
    ) -> None:
        made = engine_frame.new_engine(threads)
        assert made is not None, "the extension lacks the engine; rebuild the crate"
        monkeypatch.setattr(engine_frame, "engine", lambda: made)
        files = {
            f"{corner}/{rel}": text
            for corner, corner_files in IO_CORNERS.items()
            if corner != "connect"
            for rel, text in corner_files.items()
        }
        repo = _write(tmp_path / "repo", files)

        python, rust = _both(repo, tmp_path)

        assert called.callers(rust.updater)
        _assert_same(python, rust)

    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_after_an_edit(self, how: str, tmp_path: Path, called: Calls) -> None:
        files = {
            f"{corner}/{rel}": text
            for corner in ("flows_through_helpers", "across_packages")
            for rel, text in IO_CORNERS[corner].items()
        }
        repo = incremental._repo(tmp_path / "repo", files)
        python, rust = incremental._synced(repo, tmp_path)
        edited = "flows_through_helpers/f/f.go"

        incremental._write(
            repo, {edited: files[edited].replace("API_KEY", "OTHER_KEY")}
        )
        for synced in (python, rust):
            if how == "sync":
                synced.run()
            else:
                synced.reingest([edited], [])

        assert called.callers(rust.held)
        incremental._assert_engines_agree(python, rust)
        assert any("OTHER_KEY" in line for line in _io_lines(rust.graph))


@pytest.mark.usefixtures("go_previewed")
class TestTheRunReadsGoFromTheEngine:
    def test_pythons_call_pass_walks_no_go_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, called: Calls
    ) -> None:
        walked: list[tuple[CallProcessor, cs.SupportedLanguage]] = []
        real = CallProcessor.process_calls_in_file

        def counted(self: CallProcessor, file_path: Path, *args, **kwargs) -> None:
            walked.append((self, args[1]))
            real(self, file_path, *args, **kwargs)

        monkeypatch.setattr(CallProcessor, "process_calls_in_file", counted)
        repo = _write(tmp_path / "repo", IO_CORNERS["flows_through_helpers"])

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        # This run's own walks: `--engine-mode both` indexes the repository
        # twice more, once all on Python.
        processor = rust.updater.factory.call_processor
        assert [language for walker, language in walked if walker is processor] == []
        assert called.callers(rust.updater)
        assert _io_lines(rust.graph)

    def test_the_flow_walks_callees_are_the_engines(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answered: list[tuple[CallResolver, str, tuple[str, str] | None]] = []
        real = CallResolver.resolve_function_call

        def watched(
            self: CallResolver, call_name: str, *args, **kwargs
        ) -> tuple[str, str] | None:
            found = real(self, call_name, *args, **kwargs)
            if self.go_engine_callees is not None:
                answered.append((self, call_name, found))
            return found

        monkeypatch.setattr(CallResolver, "resolve_function_call", watched)
        repo = _write(tmp_path / "repo", IO_CORNERS["flows_through_helpers"])

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        resolver = rust.updater.factory.call_processor._resolver
        found = {name: callee for held, name, callee in answered if held is resolver}
        assert found["pass"] == (cs.NodeLabel.FUNCTION, "demo.f.f.pass")
        assert found["write"] == (cs.NodeLabel.FUNCTION, "demo.f.f.write")
        # Nothing is left held once the walks are done.
        assert resolver.go_engine_callees is None

    def test_a_caller_the_engine_leaves_out_is_not_walked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The walks run on the engine's callers alone: with Run dropped from
        # them, the flows Run makes are gone. Only from this test's own run:
        # `--engine-mode both` indexes the repository again.
        real = go_engine.go_calls
        dropped: list[bool] = []

        def without_run(
            held: GoIndexHandle,
            paths: Sequence[str],
            facts: go_engine.GoCallFacts,
            io: bool = False,
        ) -> GoCallParts:
            found = real(held, paths, facts, io)
            if dropped:
                return found
            dropped.append(True)
            return found._replace(
                files=[
                    file._replace(
                        callers=[
                            caller
                            for caller in file.callers
                            if not caller.qualified_name.endswith(".Run")
                        ]
                    )
                    for file in found.files
                ]
            )

        monkeypatch.setattr(go_engine, "go_calls", without_run)
        repo = _write(tmp_path / "repo", IO_CORNERS["across_packages"])

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        assert not any("demo.p.p.Run" in line for line in _io_lines(rust.graph))
        assert any("demo.q.q.Write" in line for line in _io_lines(rust.graph))

    _SAVE = (
        'package app\n\nimport "os"\n\nfunc Save(s string) {\n'
        '\tos.WriteFile("out.txt", []byte(s), 0o600)\n}\n'
    )

    def test_a_go_file_whose_tree_python_cannot_load_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The engine walked app/app.go's calls, and the I/O walk reads its
        # tree from disk, as pass 2 parses no Go file: one Python cannot load
        # leaves the file without its I/O edges, so the hash cache marks it
        # and the next sync writes them. Only this test's own run: `--engine-
        # mode both` indexes the repository again.
        repo = _write(tmp_path / "repo", {"app/app.go": self._SAVE})
        own_state = tmp_path / "rust" / "state"
        real = GraphUpdater._go_tree

        def unloadable(
            self: GraphUpdater, path: Path, digest: str | None
        ) -> Node | None:
            if self._state_dir == own_state and path.name == "app.go":
                return None
            return real(self, path, digest)

        with monkeypatch.context() as failing:
            failing.setattr(GraphUpdater, "_go_tree", unloadable)
            rust = incremental.Synced(repo, tmp_path / "rust", f"{L.GO}=rust")
        hashes = json.loads(
            (own_state / cs.HASH_CACHE_FILENAME).read_text(encoding=cs.ENCODING_UTF8)
        )
        assert hashes["app/app.go"] == cs.HASH_CACHE_UNREADABLE
        assert not _io_lines(rust.graph)

        rust.run()

        python = incremental.Synced(repo, tmp_path / "python", L.PYTHON)
        incremental._assert_same(python.graph, rust.graph, "graph")
        assert _io_lines(rust.graph)

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX named pipes")
    def test_a_named_pipe_in_a_go_files_place_is_no_source_to_read(
        self, tmp_path: Path
    ) -> None:
        # Put in a Go file's place after the walk listed it, a named pipe
        # would hold the I/O walk's read until something wrote to it. The
        # read finds it no regular file at once and gives nothing, so the
        # file is marked for the next sync as one whose tree Python cannot
        # load is.
        pipe = tmp_path / "app.go"
        os.mkfifo(pipe)
        read: list[bytes | None] = []
        reader = threading.Thread(
            target=lambda: read.append(graph_updater._read_bytes_or_none(pipe)),
            daemon=True,
        )
        reader.start()
        reader.join(timeout=10)

        assert read == [None]

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX named pipes")
    def test_a_named_pipe_in_a_files_place_is_no_tree_to_reload(
        self, tmp_path: Path
    ) -> None:
        # The AST cache reloads a tree it holds none of from disk, as the
        # route scan has it do for a file pass 2 parsed none of: a named pipe
        # in the file's place gives no tree at once, where its open would
        # wait for a writer.
        parsers, queries = parser_loader.load_parsers()
        if L.GO not in parsers:
            pytest.skip("go parser not available")
        repo = _write(tmp_path / "repo", {"app/app.go": self._SAVE})
        updater = GraphUpdater(
            ingestor=_StatefulIngestor(),
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=incremental._PROJECT,
            skip_embeddings=True,
        )
        pipe = repo / "app" / "app.go"
        pipe.unlink()
        os.mkfifo(pipe)
        reloaded: list[object] = []
        reader = threading.Thread(
            target=lambda: reloaded.append(updater._load_ast_from_disk(pipe)),
            daemon=True,
        )
        reader.start()
        reader.join(timeout=10)

        assert reloaded == [None]

    def test_a_go_file_edited_before_the_io_walk_reads_it_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The engine listed app/app.go's callers by their spans in the bytes
        # it read; the file is edited before the I/O walk reads it, and put
        # back before the next sync, whose hash then matches. The walk takes
        # no tree of other bytes than the engine's, so it writes no I/O edge
        # off a span that moved, and the file is marked for the next sync,
        # which writes them. Only this test's own run.
        save = self._SAVE
        repo = _write(tmp_path / "repo", {"app/app.go": save})
        path = repo / "app" / "app.go"
        own_state = tmp_path / "rust" / "state"
        real = GraphUpdater._walk_go_io_on_the_engine

        def edited_first(
            self: GraphUpdater,
            found: GoCallParts,
            by_key: Mapping[str, Path],
        ) -> None:
            if self._state_dir == own_state:
                path.write_text("// moved\n" + save, encoding=cs.ENCODING_UTF8)
            real(self, found, by_key)

        with monkeypatch.context() as racing:
            racing.setattr(GraphUpdater, "_walk_go_io_on_the_engine", edited_first)
            rust = incremental.Synced(repo, tmp_path / "rust", f"{L.GO}=rust")
        path.write_text(save, encoding=cs.ENCODING_UTF8)
        hashes = json.loads(
            (own_state / cs.HASH_CACHE_FILENAME).read_text(encoding=cs.ENCODING_UTF8)
        )
        assert hashes["app/app.go"] == cs.HASH_CACHE_UNREADABLE

        rust.run()

        python = incremental.Synced(repo, tmp_path / "python", L.PYTHON)
        incremental._assert_same(python.graph, rust.graph, "graph")
        assert _io_lines(rust.graph)

    def test_a_caller_the_tree_holds_no_node_for_is_counted(
        self, tmp_path: Path, called: Calls
    ) -> None:
        # A tree of other bytes than the engine read may hold no node at a
        # caller's span: the walk says how many it missed, which marks the
        # file for the next sync.
        repo = _write(tmp_path / "repo", {"app/app.go": self._SAVE})
        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")
        callers = called.callers(rust.updater)
        assert callers
        parser = rust.updater.queries[L.GO][cs.KEY_PARSER]
        assert parser is not None
        shifted = parser.parse(("// moved\n" + self._SAVE).encode()).root_node

        missed = rust.updater.factory.call_processor.walk_engine_callers(
            repo / "app" / "app.go", shifted, "demo.app.app", callers
        )

        assert missed == len(callers)


class TestTheTrees:
    @staticmethod
    def _fresh_grammars(monkeypatch: pytest.MonkeyPatch) -> None:
        # The grammars load once per process: these tests load them again,
        # and the process gets its own back after.
        monkeypatch.setattr(parser_loader, "_loader_cache", {})
        monkeypatch.setattr(parser_loader, "_store", None)
        for name in (
            "COMBINED_FUNC_CLASS_QUERIES",
            "COMBINED_FUNC_CLASS_IMPORT_QUERIES",
        ):
            monkeypatch.setattr(parser_loader, name, {})

    def test_under_the_preview_python_reads_go_with_the_crates_grammar(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("tree_sitter_go")
        self._fresh_grammars(monkeypatch)
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset({L.GO}))
        _, queries = parser_loader.load_parsers()

        compiled = crate_language(L.GO)

        assert compiled is not None
        assert queries[L.GO][cs.QUERY_LANGUAGE] == compiled

    def test_on_this_build_python_reads_go_with_the_crates_grammar(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # No preview: the engine lists Go since phase 3's step 10.
        pytest.importorskip("tree_sitter_go")
        self._fresh_grammars(monkeypatch)
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset())
        _, queries = parser_loader.load_parsers()

        compiled = crate_language(L.GO)

        assert compiled is not None
        assert queries[L.GO][cs.QUERY_LANGUAGE] == compiled

    # On a build that lists no language, as every build before step 10.
    @pytest.mark.usefixtures("engine_lists_nothing")
    def test_without_it_python_reads_go_with_its_package(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tree_sitter_go = pytest.importorskip("tree_sitter_go")
        self._fresh_grammars(monkeypatch)
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset())
        _, queries = parser_loader.load_parsers()

        assert queries[L.GO][cs.QUERY_LANGUAGE] == Language(tree_sitter_go.language())
        assert queries[L.GO][cs.QUERY_LANGUAGE] != crate_language(L.GO)

    def test_the_preview_makes_no_grammar_of_a_missing_package(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Whether Go is installed stays its package's until phase 5.
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset({L.GO}))
        monkeypatch.setattr(parser_loader, "_loader_cache", {})
        monkeypatch.setattr(parser_loader, "_try_import_language", lambda *_args: None)

        assert parser_loader._get_language_library(L.GO) is None


def test_the_rpc_pass_reads_go_without_gos_analysis() -> None:
    tree = ast.parse(_RPC_EXPOSURE.read_text(encoding=cs.ENCODING_UTF8))
    imported = [
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ]

    assert imported
    assert not [name for name in imported if name == "go" or name.startswith("go.")]
    assert _GO_ANALYSIS not in _RPC_EXPOSURE.read_text(encoding=cs.ENCODING_UTF8)
