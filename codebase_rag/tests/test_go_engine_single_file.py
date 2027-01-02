"""A single Go file indexed by the Rust engine (`cgr index path/to/file.go`).

Such a run walks its target alone, while what the target's calls and types
name is in the files the graph holds, so the engine reads those beside it
(`GraphUpdater._engine_walk`) and writes the target's rows. These tests
hold the graph it leaves to a fresh index's.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import go_engine
from codebase_rag.canonical_graph import canonical
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_go_engine_incremental import (
    SYNC_CORNERS,
    _assert_same,
    _repo,
    _write,
)
from codebase_rag.tests.test_go_engine_index import _embedded_graph

L = cs.SupportedLanguage
_PROJECT = "demo"
# The corners whose edit a run of the edited file alone settles: no file
# deleted, and no other file whose own rows the edit changes.
_SETTLED = [
    "build_variants",
    "callback_into_another_package",
    "callback_to_an_unchanged_holder",
    "callers_across_packages",
    "imported_result",
    "interface_gains_a_method",
    "interface_method_chain",
    "method_beside_its_type",
    "test_packages",
    "unchanged_methods_file",
    "unchanged_r_notebook",
    "unchanged_types_file",
]


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


class Indexed:
    """A scratch graph of `repo`, which each run opens afresh, as `cgr` does,
    on the engines that `spec` selects."""

    def __init__(self, repo: Path, scratch: Path, spec: str = f"{L.GO}=rust") -> None:
        self.repo = repo
        self.scratch = scratch
        self.spec = spec
        self.parsers, self.queries = load_parsers()
        self.graph: list[str] = []
        scratch.mkdir()
        # Without a project's marker the file's folder would be the root.
        (repo / ".git").mkdir(exist_ok=True)

    def run(self, target: str = "", force: bool = False) -> None:
        with _embedded_graph(self.scratch / "graph.sqlite") as ingestor:
            GraphUpdater(
                ingestor=ingestor,
                repo_path=self.repo / target,
                parsers=self.parsers,
                queries=self.queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=self.scratch / "state",
                index_engine=parse_index_engine(self.spec),
            ).run(force=force)
            assert isinstance(ingestor, MemgraphIngestor)
            ingestor.flush_all()
        self.graph = self.stored()

    def stored(self) -> list[str]:
        """The graph as the store holds it."""
        with _embedded_graph(self.scratch / "graph.sqlite") as ingestor:
            export = json.loads(json.dumps(ingestor.export_graph_to_dict()))
        return canonical(export, self.repo)

    def assert_fresh(self) -> None:
        fresh = Indexed(self.repo, self.scratch.with_name("fresh"), self.spec)
        fresh.run(force=True)
        _assert_same(fresh.graph, self.graph, "graph against a fresh index")

    def calls(self, caller: str, callee: str) -> bool:
        return any(
            line.startswith("E\tCALLS\t") and f'"{caller}"' in line and callee in line
            for line in self.graph
        )


@pytest.mark.parametrize("corner", _SETTLED)
def test_an_edited_file_run_alone_leaves_a_fresh_indexs_graph(
    corner: str, tmp_path: Path
) -> None:
    files, edit = SYNC_CORNERS[corner]
    repo = _repo(tmp_path / "repo", files)
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)

    _write(repo, edit)
    for key in edit:
        indexed.run(key)

    indexed.assert_fresh()


def test_files_indexed_one_after_another_place_a_method_on_its_type(
    tmp_path: Path,
) -> None:
    # The type's file is in the graph when the method's is indexed, so the
    # method hangs off the type as a whole index hangs it, and a call to it
    # resolves; a file on disk the graph holds nothing of adds nothing.
    repo = _repo(
        tmp_path / "repo",
        {
            "p/a.go": "package p\n\ntype T struct{}\n\nfunc New() *T { return &T{} }\n",
            "p/b.go": "package p\n\nfunc (t *T) M() {}\n",
            "p/c.go": "package p\n\nfunc Use() {\n\tNew().M()\n\tunseen()\n}\n",
            "p/d.go": "package p\n\nfunc unseen() {}\n",
        },
    )
    indexed = Indexed(repo, tmp_path / "scratch")

    for key in ("p/a.go", "p/b.go", "p/c.go"):
        indexed.run(key)

    assert indexed.calls("demo.p.c.Use", '"demo.p.a.New"')
    assert indexed.calls("demo.p.c.Use", '"demo.p.a.T.M"')
    assert any(
        line.startswith("E\tDEFINES_METHOD\t") and '"demo.p.a.T.M"' in line
        for line in indexed.graph
    )
    assert not any("p.d" in line for line in indexed.graph)
    assert any(
        line.startswith("N\tModule\t")
        and '"demo.p.c"' in line
        and '"unresolved_references":["unseen"]' in line
        for line in indexed.graph
    )


def test_a_new_file_beside_a_namesake_of_another_language_keeps_the_graphs_names(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path / "repo", {"p/x.py": "def go():\n    pass\n"})
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)

    _write(repo, {"p/x.go": "package p\n\nfunc F() { G() }\n\nfunc G() {}\n"})
    indexed.run("p/x.go")

    modules = {
        json.loads(line.split("\t")[2])
        for line in indexed.graph
        if line.startswith("N\tModule\t") and '"path":"p/x.' in line
    }
    assert modules == {"demo.p.x", "demo.p.x.go"}
    assert indexed.calls("demo.p.x.go.F", '"demo.p.x.go.G"')


def test_a_file_changed_since_the_graph_took_it_is_settled_by_the_next_sync(
    tmp_path: Path,
) -> None:
    # The run resolves `Added` in what the disk holds of q, which the graph
    # does not: the next sync reads q, and the caller again with it.
    repo = _repo(
        tmp_path / "repo",
        {
            "q/q.go": "package q\n\nfunc Old() {}\n",
            "p/p.go": 'package p\n\nimport "example.com/m/q"\n\nfunc F() { q.Old() }\n',
        },
    )
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)
    _write(
        repo,
        {
            "q/q.go": "package q\n\nfunc Old() {}\n\nfunc Added() {}\n",
            "p/p.go": (
                'package p\n\nimport "example.com/m/q"\n\n'
                "func F() {\n\tq.Old()\n\tq.Added()\n}\n"
            ),
        },
    )

    indexed.run("p/p.go")

    assert indexed.calls("demo.p.p.F", '"demo.q.q.Old"')
    assert not indexed.calls("demo.p.p.F", '"demo.q.q.Added"')

    indexed.run()

    assert indexed.calls("demo.p.p.F", '"demo.q.q.Added"')
    indexed.assert_fresh()


def test_a_declared_dispatchers_string_names_its_target(tmp_path: Path) -> None:
    # The routine is one the graph holds, in a file this run does not read.
    repo = _repo(
        tmp_path / "repo",
        {
            ".cgr.toml": '[[string_calls]]\ncallee = "callSp"\narg_index = 0\n',
            "p/p.go": "package p\n\nfunc callSp(name string) {}\n",
            "q.py": "def usp_get_user():\n    pass\n",
        },
    )
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)
    _write(
        repo,
        {
            "p/p.go": (
                "package p\n\nfunc callSp(name string) {}\n\n"
                'func F() { callSp("{call usp_get_user(?)}") }\n'
            )
        },
    )

    indexed.run("p/p.go")

    assert indexed.calls("demo.p.p.F", '"demo.p.p.callSp"')
    assert indexed.calls("demo.p.p.F", '"demo.q.usp_get_user"')
    indexed.assert_fresh()


def test_a_graph_that_cannot_say_which_files_it_holds_is_left_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Read alone, p/b.go would hang its method off its own module, and the
    # next sync would skip the file: the run stops before it writes.
    method = "package p\n\nfunc (t *T) M() {}\n"
    repo = _repo(
        tmp_path / "repo",
        {"p/a.go": "package p\n\ntype T struct{}\n", "p/b.go": method},
    )
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)
    before = indexed.graph
    _write(repo, {"p/b.go": f"{method}\nfunc (t *T) N() {{}}\n"})
    monkeypatch.setattr(GraphUpdater, "_existing_module_paths", lambda _self: None)

    with pytest.raises(RuntimeError, match="module paths"):
        indexed.run("p/b.go")

    monkeypatch.undo()
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    assert indexed.stored() == before
    indexed.run()
    indexed.assert_fresh()


def test_a_file_of_another_language_reads_no_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files, _edit = SYNC_CORNERS["callers_across_packages"]
    repo = _repo(tmp_path / "repo", {**files, "app.py": "def f():\n    pass\n"})
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)
    read: list[Sequence[str]] = []
    real = go_engine.go_read

    def counted(repo_path: Path, paths: Sequence[str], **options: bool) -> object:
        read.append(paths)
        return real(repo_path, paths, **options)

    monkeypatch.setattr(go_engine, "go_read", counted)
    _write(repo, {"app.py": "def f():\n    pass\n\n\ndef g():\n    f()\n"})

    indexed.run("app.py")

    assert read == []
    indexed.assert_fresh()
