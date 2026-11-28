"""Go's incremental runs and the watcher on the Rust engine against Python's.

docs/reports/PHASE3_GO.md, section 10 (step 8). Under a preview that puts Go
on Rust, a sync and a re-ingest take Go's index, link and calls from the
engine as a full build does. The engine reads every walked Go file on every
run, so nothing of Go is read back from the graph, and it writes rows for
the re-parsed files alone; the files a sync re-parses beside each Go file it
re-parses or deletes come from the engine's same-folder rule, which the file
plan names as dependents. These tests index a repository on each engine,
edit it and sync (or re-ingest) both, and compare the file plans, the
project indexes and the stored graphs line for line, and the engine's sync
with a fresh index of the edited repository: an edited method beside its
receiver's type, an edited type, a deleted, a new and a moved file, build
variants, `_test` packages, an interface that gains a method, an edit in
another language, callers across packages, the type checker on, a re-ingest
on a fresh updater and on the watcher's, and every thread count.
"""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, graph_updater, index_engine
from codebase_rag.canonical_graph import canonical, difference
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.go_frontend import go_frontend_available
from codebase_rag.services import IngestorProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_go_engine_index import _embedded_graph
from codebase_rag.types_defs import GoCallParts, ResultRow

L = cs.SupportedLanguage
_PROJECT = "demo"
_FILES = "files.txt"
_INDEX = "index.txt"
_SHOWN = 20
_MODULE = "module example.com/m\n\ngo 1.22\n"

# Each corner: the repository's files, then the edit (None deletes a file).
type Corner = tuple[dict[str, str], dict[str, str | None]]

_TYPE = "package p\n\ntype T struct{ n int }\n\nfunc New() *T { return &T{} }\n"
_METHODS = (
    "package p\n\nfunc (t *T) M() int { return t.n }\n\n"
    "func (t *T) N() int { return t.M() }\n"
)
_IFACE = (
    "package p\n\ntype I interface {\n\tM() int\n}\n\n"
    "func Use(i I) int { return i.M() }\n"
)
_CALLER = (
    'package q\n\nimport "example.com/m/p"\n\n'
    "func Q() int {\n\tt := p.New()\n\treturn t.N() + p.Use(t)\n}\n"
)
_PACKAGE = {"p/t.go": _TYPE, "p/m.go": _METHODS, "p/i.go": _IFACE, "q/q.go": _CALLER}
# A package no edit reaches, whose files a sync does not re-parse; its type
# implements `p.I` until an edit gives `I` a method it lacks.
_UNTOUCHED = {
    "z/z.go": "package z\n\ntype Z struct{}\n\nfunc (Z) M() int { return 3 }\n\n"
    "func NewZ() Z { return Z{} }\n"
}

SYNC_CORNERS: dict[str, Corner] = {
    "method_beside_its_type": (
        _PACKAGE,
        {
            "p/m.go": (
                "package p\n\nfunc (t *T) M() int { return t.n + 1 }\n\n"
                "func (t *T) N() int { return t.M() * 2 }\n\n"
                "func (t T) V() {}\n"
            )
        },
    ),
    "type_edited": (
        _PACKAGE,
        {"p/t.go": _TYPE + "\ntype U struct{ T }\n\nfunc (u U) M() int { return 0 }\n"},
    ),
    "deleted_file": (_PACKAGE, {"p/m.go": None}),
    "new_file": (
        _PACKAGE,
        {
            "p/x.go": (
                "package p\n\ntype W struct{}\n\nfunc (W) M() int { return 2 }\n\n"
                "func (t *T) X() *W { return &W{} }\n"
            ),
            "q/r.go": (
                'package q\n\nimport "example.com/m/p"\n\n'
                "func R() int { return p.New().X().M() }\n"
            ),
        },
    ),
    "moved_file": (
        {**_PACKAGE, "p/x.go": "package p\n\nfunc Helper() int { return 1 }\n"},
        {
            "p/x.go": None,
            "q/x.go": "package q\n\nfunc Helper() int { return 1 }\n",
            "q/q.go": _CALLER.replace("p.Use(t)", "Helper()"),
        },
    ),
    "build_variants": (
        {
            "p/a_linux.go": "package p\n\nfunc impl() int { return 1 }\n\ntype T struct{}\n",
            "p/a_windows.go": "package p\n\nfunc impl() int { return 2 }\n\ntype T struct{}\n",
            "p/b.go": "package p\n\nfunc (T) M() int { return impl() }\n",
            "p/c.go": "//go:build darwin\n\npackage p\n\nfunc (T) D() {}\n",
            "p/run.go": "package p\n\nfunc Run(t T) int { return t.M() + impl() }\n",
        },
        {
            "p/a_linux.go": (
                "package p\n\nfunc impl() int { return 3 }\n\ntype T struct{ x int }\n\n"
                "func (T) L() {}\n"
            )
        },
    ),
    "test_packages": (
        {
            "p/x.go": "package p\n\ntype S struct{}\n\nfunc (S) Do() int { return 1 }\n",
            "p/x_test.go": (
                'package p\n\nimport "testing"\n\nfunc helper() S { return S{} }\n\n'
                "func TestDo(t *testing.T) { helper().Do() }\n"
            ),
            "p/ext_test.go": (
                'package p_test\n\nimport (\n\t"testing"\n\n\t"example.com/m/p"\n)\n\n'
                "func TestExt(t *testing.T) { p.S{}.Do() }\n"
            ),
        },
        {
            "p/x.go": (
                "package p\n\ntype S struct{}\n\nfunc (S) Do() int { return 1 }\n\n"
                "func (S) Undo() {}\n"
            )
        },
    ),
    "interface_gains_a_method": (
        _PACKAGE,
        {"p/i.go": _IFACE.replace("\tM() int\n", "\tM() int\n\tGone()\n")},
    ),
    "another_language_only": (
        {**_PACKAGE, "tools/gen.py": "def gen():\n    return 1\n"},
        {
            "tools/gen.py": "def gen():\n    return 2\n\n\ndef more():\n    return gen()\n"
        },
    ),
    "callers_across_packages": (
        _PACKAGE,
        {
            "p/t.go": (
                "package p\n\ntype T struct{ n int }\n\n"
                "func Make() *T { return &T{} }\n"
            ),
            "q/q.go": _CALLER.replace("p.New()", "p.Make()"),
        },
    ),
}


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    # The names decide on these; the type checker's own case follows.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


@pytest.fixture
def go_previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({L.GO}))


def _write(repo: Path, files: Mapping[str, str | None]) -> None:
    for rel, text in files.items():
        path = repo / rel
        if text is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=cs.ENCODING_UTF8)


def _repo(root: Path, files: Mapping[str, str]) -> Path:
    _write(root, {"go.mod": _MODULE, **_UNTOUCHED, **files})
    return root


def _lines(path: Path) -> list[str]:
    return (
        path.read_text(encoding=cs.ENCODING_UTF8).splitlines() if path.is_file() else []
    )


class Synced:
    """A repository indexed afresh into a scratch graph on one selection,
    then synced or re-ingested as the test edits it: the updater of its last
    run, and the file plan, project index and stored graph that run left,
    each as lines (no hand-off file after a re-ingest, which writes none).

    Each run opens the graph and makes an updater afresh, as `cgr` does;
    given `held_open`, the graph stays open on it and one updater makes every
    run, as the watcher and the MCP server hold theirs."""

    def __init__(
        self, repo: Path, scratch: Path, spec: str, held_open: ExitStack | None = None
    ) -> None:
        self.parsers, self.queries = load_parsers()
        if L.GO not in self.parsers:
            pytest.skip("go parser not available")
        self.repo = repo
        self.scratch = scratch
        self.spec = spec
        self.held: GraphUpdater | None = None
        self._held_open = held_open
        self.run(force=True)

    def _new(self, ingestor: MemgraphIngestor) -> GraphUpdater:
        return GraphUpdater(
            ingestor=ingestor,
            repo_path=self.repo,
            parsers=self.parsers,
            queries=self.queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=self.scratch / "state",
            handoff_dir=self.scratch / "handoffs",
            index_engine=parse_index_engine(self.spec),
        )

    @contextmanager
    def _updater(self) -> Generator[GraphUpdater]:
        if self._held_open is None:
            with _embedded_graph(self.scratch / "graph.sqlite") as ingestor:
                self.held = self._new(ingestor)
                yield self.held
                self._read(ingestor)
            return
        if self.held is None:
            ingestor = self._held_open.enter_context(
                _embedded_graph(self.scratch / "graph.sqlite")
            )
            self.held = self._new(ingestor)
        yield self.held
        self._read(self.held.ingestor)

    def _read(self, ingestor: IngestorProtocol) -> None:
        assert isinstance(ingestor, MemgraphIngestor)
        export = json.loads(
            json.dumps(ingestor.export_graph_to_dict(), ensure_ascii=False)
        )
        self.graph = canonical(export, self.repo)
        self.files = _lines(self.scratch / "handoffs" / _FILES)
        self.index = _lines(self.scratch / "handoffs" / _INDEX)

    def run(self, force: bool = False) -> None:
        with self._updater() as updater:
            updater.run(force=force)

    def reingest(self, paths: list[str], deleted: list[str]) -> None:
        shutil.rmtree(self.scratch / "handoffs", ignore_errors=True)
        with self._updater() as updater:
            updater.reingest(paths, deleted)


def _assert_same(expected: list[str], found: list[str], name: str) -> None:
    differs = difference(expected, found)
    assert not differs, (
        f"{name}: {len(differs)} lines differ, - first, + second:\n"
        + "\n".join(differs[:_SHOWN])
    )


def _synced(repo: Path, scratch: Path) -> tuple[Synced, Synced]:
    return (
        Synced(repo, scratch / "python", L.PYTHON),
        Synced(repo, scratch / "rust", f"{L.GO}=rust"),
    )


def _assert_engines_agree(python: Synced, rust: Synced, fresh: bool = False) -> None:
    """The two engines' plans and graphs agree, and their project indexes
    after a fresh index: after a sync Python's registries hold what it read
    back from the graph and what the re-parsed files reach, the engine's a
    fresh index's, which `_assert_fresh` holds it to."""
    _assert_same(python.files, rust.files, _FILES)
    if fresh:
        _assert_same(python.index, rust.index, _INDEX)
    _assert_same(python.graph, rust.graph, "graph")


def _assert_fresh(synced: Synced, scratch: Path) -> None:
    """The engine's sync left what a fresh index of the edited repository
    writes (the plan apart, which says what the sync re-parsed)."""
    fresh = Synced(synced.repo, scratch, synced.spec)
    _assert_same(fresh.graph, synced.graph, "graph against a fresh index")
    if synced.index:
        _assert_same(fresh.index, synced.index, "index.txt against a fresh index")


class Calls:
    """The call passes the engine's runs handed back, by the run's
    unresolved-references map: a run that never asked would compare Python
    with itself."""

    def __init__(self) -> None:
        self.made: list[tuple[dict[str, set[str]], GoCallParts]] = []

    def of(self, updater: GraphUpdater) -> list[GoCallParts]:
        held = updater.factory.import_processor.unresolved_references
        return [found for into, found in self.made if into is held]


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


def _walked_go(parts: list[GoCallParts]) -> list[str]:
    return sorted(file.path for found in parts for file in found.files)


@pytest.mark.usefixtures("go_previewed")
class TestASyncIsPythons:
    @pytest.mark.parametrize("corner", sorted(SYNC_CORNERS))
    def test_on_each_corner_of_change_detection(
        self, corner: str, tmp_path: Path, called: Calls
    ) -> None:
        files, edit = SYNC_CORNERS[corner]
        repo = _repo(tmp_path / "repo", files)
        python, rust = _synced(repo, tmp_path)

        _write(repo, edit)
        python.run()
        rust.run()

        assert rust.held is not None
        # The engine walked the calls of the files the sync re-parsed alone.
        reparsed = sorted(
            line.split("\t")[1]
            for line in rust.files
            if line.startswith("reparse\t") and line.split("\t")[1].endswith(".go")
        )
        assert _walked_go(called.of(rust.held)) == reparsed
        _assert_engines_agree(python, rust)
        _assert_fresh(rust, tmp_path / "fresh")

    def test_the_plan_names_the_engines_siblings_as_dependents(
        self, tmp_path: Path
    ) -> None:
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust")

        _write(repo, edit)
        rust.run()

        reasons = {
            line.split("\t")[1]: json.loads(line.split("\t")[2])["reason"]
            for line in rust.files
            if line.startswith("reparse\t")
        }
        # The edited file, its package's other files, and the caller the
        # graph's edges name.
        assert reasons == {
            "p/m.go": "changed",
            "p/i.go": "dependent",
            "p/t.go": "dependent",
            "q/q.go": "dependent",
        }

    def test_a_sync_with_nothing_of_go_changed_writes_no_go_call(
        self, tmp_path: Path, called: Calls
    ) -> None:
        files, edit = SYNC_CORNERS["another_language_only"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust")

        _write(repo, edit)
        rust.run()

        assert rust.held is not None
        (found,) = called.of(rust.held)
        assert found.files == []

    def test_with_the_type_checker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if shutil.which("go") is None or not go_frontend_available():
            pytest.skip("go toolchain not available")
        monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
        files, edit = SYNC_CORNERS["new_file"]
        repo = _repo(tmp_path / "repo", files)
        python, rust = _synced(repo, tmp_path)

        _write(repo, edit)
        python.run()
        rust.run()

        assert rust.held is not None
        if not rust.held.factory.definition_processor.go_call_sites:
            pytest.skip("the go/types helper could not build here")
        _assert_engines_agree(python, rust)
        _assert_fresh(rust, tmp_path / "fresh")

    def test_a_forced_run_after_a_sync(self, tmp_path: Path) -> None:
        files, edit = SYNC_CORNERS["deleted_file"]
        repo = _repo(tmp_path / "repo", files)
        python, rust = _synced(repo, tmp_path)
        _write(repo, edit)
        python.run()
        rust.run()

        _write(repo, {"p/m.go": _METHODS})
        python.run(force=True)
        rust.run(force=True)

        _assert_engines_agree(python, rust, fresh=True)


@pytest.mark.usefixtures("go_previewed")
class TestAReingestIsPythons:
    @pytest.mark.parametrize("held", [False, True], ids=["fresh_updater", "watcher"])
    @pytest.mark.parametrize("corner", sorted(SYNC_CORNERS))
    def test_on_each_corner(
        self, corner: str, held: bool, tmp_path: Path, called: Calls
    ) -> None:
        files, edit = SYNC_CORNERS[corner]
        repo = _repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            python, rust = (
                Synced(repo, tmp_path / name, spec, held_open if held else None)
                for name, spec in (("python", L.PYTHON), ("rust", f"{L.GO}=rust"))
            )
            indexed_by = rust.held
            assert indexed_by is not None
            before = len(called.of(indexed_by))

            _write(repo, edit)
            paths = sorted(rel for rel, text in edit.items() if text is not None)
            deleted = sorted(rel for rel, text in edit.items() if text is None)
            python.reingest(paths, deleted)
            rust.reingest(paths, deleted)

        # The engine's entry walked the calls of the Go files re-ingested,
        # and of none when no Go file changed.
        assert rust.held is not None
        # The watcher's updater made the fresh index's call pass too.
        since = before if rust.held is indexed_by else 0
        walked = _walked_go(called.of(rust.held)[since:])
        named = {rel for rel in paths if rel.endswith(cs.EXT_GO)}
        assert named <= set(walked)
        if not named and not deleted:
            assert walked == []
        _assert_same(python.graph, rust.graph, "graph")

    def test_a_go_file_reruns_the_type_checker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # As Python's path does (test_reingest.py): the engine's driver runs
        # it, and the engine joins its facts at stages 6 and 7.
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust")
        ran: list[GraphUpdater] = []
        real = GraphUpdater._run_go_frontend

        def counted(self: GraphUpdater) -> None:
            ran.append(self)
            real(self)

        monkeypatch.setattr(GraphUpdater, "_run_go_frontend", counted)

        _write(repo, edit)
        rust.reingest(["p/m.go"], [])

        assert rust.held in ran


@pytest.mark.usefixtures("go_previewed")
class TestNothingOfGoIsReadBack:
    READ_BACK = (
        "_rehydrate_go_return_types",
        "_rehydrate_go_method_sets",
        "_rehydrate_go_package_clause",
        "_rehydrate_go_type_locations",
        "_prune_go_return_types",
    )

    def _watched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> list[tuple[GraphUpdater, str]]:
        # By updater: `--engine-mode both` syncs scratch graphs beside the
        # test's own, once all on Python.
        made: list[tuple[GraphUpdater, str]] = []
        for name in self.READ_BACK:
            real = getattr(GraphUpdater, name)

            def watched(
                self: GraphUpdater,
                *args: list[ResultRow] | set[str] | str,
                _name: str = name,
                _real: Callable[..., None] = real,
            ) -> None:
                made.append((self, _name))
                _real(self, *args)

            monkeypatch.setattr(GraphUpdater, name, watched)
        return made

    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_on_the_engine(
        self, how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files, edit = SYNC_CORNERS["deleted_file"]
        edit = {**edit, "p/t.go": _TYPE + "\nfunc Other() {}\n"}
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust")
        made = self._watched(monkeypatch)

        _write(repo, edit)
        if how == "sync":
            rust.run()
        else:
            rust.reingest(["p/t.go"], ["p/m.go"])

        assert [name for updater, name in made if updater is rust.held] == []

    def test_on_python(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # The same sync on Python reads each back: the test above would
        # pass on a sync that read nothing at all.
        files, edit = SYNC_CORNERS["deleted_file"]
        edit = {**edit, "p/t.go": _TYPE + "\nfunc Other() {}\n"}
        repo = _repo(tmp_path / "repo", files)
        python = Synced(repo, tmp_path / "python", L.PYTHON)
        made = self._watched(monkeypatch)

        _write(repo, edit)
        python.run()

        assert {name for updater, name in made if updater is python.held} == set(
            self.READ_BACK
        )

    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_with_the_io_group_on_neither(
        self, how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Since step 9 the I/O group's walks read Go's callers from the
        # engine, so Python's call pass, which read these, walks no Go file.
        monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)
        files, edit = SYNC_CORNERS["deleted_file"]
        edit = {**edit, "p/t.go": _TYPE + "\nfunc Other() {}\n"}
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust")
        made = self._watched(monkeypatch)

        _write(repo, edit)
        if how == "sync":
            rust.run()
        else:
            rust.reingest(["p/t.go"], ["p/m.go"])

        assert [name for updater, name in made if updater is rust.held] == []


def _keys(rng: random.Random) -> list[str]:
    folders = ["", "p", "p/sub", "q", "./r", "p//s"]
    names = ["a.go", "b_test.go", "c_linux.go", "d.py", "e.GO", "f.go.txt", "g"]
    return [
        f"{folder}/{name}" if folder else name
        for folder in folders
        for name in names
        if rng.random() < 0.7
    ]


class TestTheSameFolderRule:
    def test_is_pythons_on_a_generated_corpus(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, cs.EG_RUST_GO_SIBLINGS):
            pytest.skip("the extension lacks the Go engine's same-folder rule")
        rng = random.Random(8)
        for _ in range(300):
            walked = _keys(rng)
            changed = rng.sample(walked, min(len(walked), rng.randint(0, 4)))
            changed += [key for key in _keys(rng) if rng.random() < 0.1]
            eligible = {key: Path(key) for key in walked}
            assert go_engine.go_package_siblings(changed, walked) == (
                graph_updater._go_package_siblings(changed, eligible)
            ), (changed, walked)

    def test_a_run_takes_the_engines(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, go_previewed: None
    ) -> None:
        asked: list[tuple[list[str], list[str], list[str]]] = []
        real = go_engine.go_package_siblings

        def counted(changed: list[str], walked: list[str]) -> list[str]:
            changed, walked = list(changed), list(walked)
            found = real(changed, walked)
            asked.append((changed, walked, found))
            return found

        monkeypatch.setattr(go_engine, "go_package_siblings", counted)
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust", f"{L.GO}=rust")

        _write(repo, edit)
        rust.run()

        assert "p/t.go" in {key for _changed, _walked, found in asked for key in found}
        for changed, walked, found in asked:
            eligible = {key: Path(key) for key in walked}
            assert found == graph_updater._go_package_siblings(changed, eligible)


class TestTheRelinkTable:
    @pytest.mark.parametrize(
        ("rel", "path", "relinked"),
        [
            (cs.RelationshipType.IMPLEMENTS, "p/t.go", True),
            (cs.RelationshipType.OVERRIDES, "p/t.go", True),
            (cs.RelationshipType.CALLS, "p/t.go", False),
            (cs.RelationshipType.IMPLEMENTS, "p/t.py", False),
            (cs.RelationshipType.IMPLEMENTS, None, False),
        ],
    )
    def test_names_gos_link(
        self, rel: cs.RelationshipType, path: str | None, relinked: bool
    ) -> None:
        row: ResultRow = {cs.KEY_REL: rel.value, cs.KEY_CALLER_PATH: path}
        assert graph_updater._relinked_edge(row) is relinked


@pytest.mark.usefixtures("go_previewed")
class TestASyncIsTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(self, tmp_path: Path) -> None:
        synced: list[Synced] = []
        for threads in (1, 2, 0):
            files, edit = SYNC_CORNERS["new_file"]
            repo = _repo(tmp_path / f"t{threads}" / "repo", files)
            made = engine_frame.new_engine(threads)
            assert made is not None
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda made=made: made)
                rust = Synced(repo, tmp_path / f"t{threads}" / "rust", f"{L.GO}=rust")
                _write(repo, {**edit, "p/m.go": None})
                rust.run()
            synced.append(rust)

        one = synced[0]
        assert any("\tCALLS\t" in line for line in one.graph)
        for other in synced[1:]:
            _assert_same(one.files, other.files, _FILES)
            _assert_same(one.index, other.index, _INDEX)
            _assert_same(one.graph, other.graph, "graph")
