"""Issue #2406: git-tracked source under a default-excluded name is indexed."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from loguru import logger
from watchdog.events import (
    FileCreatedEvent,
    FileModifiedEvent,
    FileMovedEvent,
    FileSystemEvent,
    FileSystemEventHandler,
)

from codebase_rag import constants as cs
from codebase_rag import watch
from codebase_rag.config import (
    CGRIGNORE_FILENAME,
    git_index_path,
    load_ignore_patterns,
    settings,
)
from codebase_rag.graph_updater import CaptureChangedError, GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.csharp_frontend import frontend as csharp_frontend
from codebase_rag.parsers.frontends import go as go_frontend
from codebase_rag.parsers.frontends.csharp import CSharpFrontend
from codebase_rag.parsers.frontends.go import GoFrontend
from codebase_rag.parsers.frontends.java import JavaJavacFrontend
from codebase_rag.parsers.go_frontend import GoSemanticFacts
from codebase_rag.parsers.java_frontend import frontend as java_frontend
from codebase_rag.tests.conftest import git_env
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker
from codebase_rag.tests.test_concurrent_sync_lock import _competing_sync
from codebase_rag.utils.path_utils import (
    frontend_ignored_dirs,
    is_eligible_rel_file,
    rescued_files,
)
from evals.cgr_graph import _StatefulIngestor

TRACKED = {
    "bin/main.dart": 'import "package:defex/defex.dart";\nvoid main() { print(greet()); }\n',
    "lib/defex.dart": 'String greet() => "hi";\n',
    "pubspec.yaml": "name: defex\n",
    "src/app.js": "import { loadEnv } from './env/index.js';\nloadEnv();\n",
    "src/env/index.js": "export function loadEnv() { return 1; }\n",
    "pkg/out/out.go": "package out\nfunc Print(s string) string { return s }\n",
}

GO_MOD = "module example.com/defex\n\ngo 1.22\n"
GO_PROMOTED = (
    "package out\n\n"
    "type Base struct{}\n\n"
    'func (b Base) Hello() string { return "hi" }\n\n'
    "type Outer struct {\n\tBase\n}\n\n"
    "func Caller() string {\n\to := Outer{}\n\treturn o.Hello()\n}\n"
)
JAVA_BASE = (
    "package demo;\n\npublic class Base {\n"
    '  public String hello() { return "hi"; }\n}\n'
)
JAVA_CALLER = (
    "package demo;\n\npublic class Caller {\n"
    "  public String run() {\n    return new Base().hello();\n  }\n}\n"
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        env=git_env(),
    )


def _commit(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "more")


@pytest.fixture
def defex(git_repo: Path) -> Path:
    _commit(git_repo, TRACKED)
    return git_repo


def _index(repo: Path) -> tuple[_StatefulIngestor, GraphUpdater]:
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    patterns = load_ignore_patterns(repo)
    updater = GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name="defex",
        unignore_paths=patterns.unignore or None,
        exclude_paths=patterns.exclude or None,
    )
    updater.run(force=True)
    return store, updater


def _file_paths(store: _StatefulIngestor) -> set[str]:
    return {
        str(props.get(cs.KEY_PATH))
        for (label, _uid), props in store.nodes.items()
        if label == cs.NodeLabel.FILE
    }


def _indexed_paths(repo: Path) -> set[str]:
    return _file_paths(_index(repo)[0])


def _functions(store: _StatefulIngestor) -> set[str]:
    return {str(uid) for label, uid in store.nodes if label == cs.NodeLabel.FUNCTION}


def test_tracked_source_rescued_logged_and_untracked_or_excluded_skipped(
    defex: Path,
) -> None:
    # Log names kept dirs.
    messages: list[str] = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    try:
        patterns = load_ignore_patterns(defex)
    finally:
        logger.remove(sink)
    assert any("bin" in m and "src/env" in m and "pkg/out" in m for m in messages), (
        messages
    )

    # Committed vendor stays excluded; untracked output (same names and beside tracked files) stays excluded.
    _commit(defex, {"vendor/lib.js": "export const V = 1;\n"})
    for rel in (
        "out/gen.js",
        "tools/bin/tool.js",
        "target/debug/x.js",
        "bin/generated.js",
        "src/env/local.js",
    ):
        (defex / rel).parent.mkdir(parents=True, exist_ok=True)
        (defex / rel).write_text("export const X = 1;\n")

    # Watcher predicate and rescued_files agree with full walk.
    patterns = load_ignore_patterns(defex)
    rescued = rescued_files(defex, patterns.exclude or None, patterns.unignore or None)
    assert rescued == {"bin/main.dart", "src/env/index.js", "pkg/out/out.go"}
    assert frontend_ignored_dirs(rescued) == cs.IGNORE_PATTERNS - {"bin", "env", "out"}
    assert is_eligible_rel_file(
        "bin/main.dart", patterns.exclude or None, patterns.unignore or None
    )
    assert not is_eligible_rel_file(
        "bin/generated.js", patterns.exclude or None, patterns.unignore or None
    )

    indexed = _indexed_paths(defex)
    assert {"bin/main.dart", "src/env/index.js", "pkg/out/out.go"} <= indexed
    assert (
        not {
            "out/gen.js",
            "tools/bin/tool.js",
            "target/debug/x.js",
            "bin/generated.js",
            "src/env/local.js",
            "vendor/lib.js",
        }
        & indexed
    )

    # Explicit .cgrignore exclusion overrides rescue.
    (defex / CGRIGNORE_FILENAME).write_text("bin\n")
    assert "bin/main.dart" not in _indexed_paths(defex)


def test_outside_git_defaults_apply_without_rescue(tmp_path: Path) -> None:
    repo = tmp_path / "plain"
    for rel, text in TRACKED.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)

    assert load_ignore_patterns(repo).unignore == frozenset()
    assert rescued_files(repo) == frozenset()
    assert frontend_ignored_dirs(frozenset()) == cs.IGNORE_PATTERNS
    assert "bin/main.dart" not in _indexed_paths(repo)


def test_nested_default_exclusions_glob_chars_and_trailing_space_stay_excluded(
    defex: Path,
) -> None:
    nested = {
        "vendor/bin/lib.js": "export const x = 1;\n",
        "node_modules/pkg/bin/cli.js": "export const x = 1;\n",
        "bin/vendor/x.js": "export const x = 1;\n",
    }
    if sys.platform != "win32":
        for name in ("*.js", "?.js", "[a-z].js", "q.js ", "q.js\t"):
            nested[f"bin/{name}"] = "export const x = 1;\n"
    _commit(defex, nested)
    (defex / "bin" / "q.js").write_text("export const leaked = 1;\n")

    indexed = _indexed_paths(defex)
    assert "bin/main.dart" in indexed
    for bad in (
        "vendor/bin/lib.js",
        "node_modules/pkg/bin/cli.js",
        "bin/vendor/x.js",
        "bin/q.js",
    ):
        assert bad not in indexed, bad


def test_go_calls_in_tracked_source_keep_the_compiler_answer(defex: Path) -> None:
    # The go/types tool filtered its positions by the default-excluded NAMES,
    # so a rescued `pkg/out/out.go` entered the graph while its calls lost the
    # compiler's binding (review of PR 2490).
    needs_go_type_checker()
    _commit(
        defex,
        {
            "go.mod": GO_MOD,
            "pkg/out/out.go": GO_PROMOTED,
            "pkg/util/util.go": GO_PROMOTED.replace("package out", "package util"),
        },
    )
    store, _ = _index(defex)
    calls = {
        (str(edge[1]), str(edge[4])): str(
            store.edge_props.get(edge, {}).get(cs.KEY_RESOLUTION)
        )
        for edge in store.keyed_edges
        if edge[2] == cs.RelationshipType.CALLS.value
    }
    exact = cs.EdgeResolution.EXACT.value
    assert (
        calls[("defex.pkg.util.util.Caller", "defex.pkg.util.util.Base.Hello")] == exact
    )
    assert calls[("defex.pkg.out.out.Caller", "defex.pkg.out.out.Base.Hello")] == exact


def test_javac_compiles_tracked_source_and_nothing_else_under_its_name(
    defex: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not java_frontend.java_frontend_available():
        pytest.skip("JDK not available")
    monkeypatch.setattr(settings, "JAVA_FRONTEND", cs.JavaFrontend.JAVAC)
    _commit(
        defex, {"out/demo/Base.java": JAVA_BASE, "out/demo/Caller.java": JAVA_CALLER}
    )
    for rel, text in (
        ("tools/out/demo/Base.java", JAVA_BASE.replace("hi", "copy")),
        ("tools/out/demo/Copy.java", JAVA_CALLER.replace("Caller", "Copy")),
    ):
        (defex / rel).parent.mkdir(parents=True, exist_ok=True)
        (defex / rel).write_text(text)

    _store, updater = _index(defex)
    sites = updater.factory.definition_processor.java_call_sites
    assert {key[0] for key in sites} == {"out/demo/Caller.java"}
    assert {site.target_file for site in sites.values()} == {"out/demo/Base.java"}


class _ToolRuns:
    def __init__(self) -> None:
        self.envs: list[dict[str, str]] = []
        self.listings: list[str | None] = []

    def __call__(
        self, command: list[str], **kwargs: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        env = kwargs["env"]
        self.envs.append(env)
        listing = env.get(java_frontend.EXTRA_SOURCES_ENV)
        self.listings.append(Path(listing).read_text() if listing else None)
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")


def test_native_frontends_receive_rescued_files_and_empty_javac_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rescued = frozenset({"out/Tracked.java", "out/tracked.go", "out/Tracked.cs"})
    (tmp_path / "go.mod").write_text(GO_MOD)
    (tmp_path / "App.csproj").write_text("<Project />\n")
    monkeypatch.setattr(java_frontend, "program_on_path", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(java_frontend, "_build_tool", lambda _j: Path("/fake"))
    monkeypatch.setattr(
        csharp_frontend, "program_on_path", lambda _n: "/usr/bin/dotnet"
    )
    monkeypatch.setattr(csharp_frontend, "_build_tool", lambda _d: Path("/f.dll"))
    monkeypatch.setattr(csharp_frontend, "_restore", lambda _d, _p: None)

    for module, run_fn, expected_ignored, expected_listing in (
        (
            csharp_frontend,
            lambda: CSharpFrontend().run(tmp_path, (), rescued_files=rescued),
            cs.IGNORE_PATTERNS - {"out"},
            None,
        ),
        (
            java_frontend,
            lambda: JavaJavacFrontend().run(tmp_path, (), rescued_files=rescued),
            cs.IGNORE_PATTERNS,
            "out/Tracked.java",
        ),
        (
            java_frontend,
            lambda: JavaJavacFrontend().run(tmp_path, ()),
            cs.IGNORE_PATTERNS,
            None,
        ),
    ):
        runs = _ToolRuns()
        monkeypatch.setattr(module.subprocess, "run", runs)
        run_fn()
        assert [env["CGR_IGNORE_DIRS"] for env in runs.envs] == [
            ",".join(sorted(expected_ignored))
        ]
        assert runs.listings == [expected_listing]

    # The Rust engine runs Go's type checker, and is told what to leave out.
    told: list[frozenset[str]] = []

    def go_facts(_repo_path: Path, ignored_dirs: frozenset[str]) -> GoSemanticFacts:
        told.append(ignored_dirs)
        return GoSemanticFacts({}, set(), [])

    monkeypatch.setattr(go_frontend, "engine_go_facts", go_facts)
    GoFrontend().run(tmp_path, (), rescued_files=rescued)
    assert told == [cs.IGNORE_PATTERNS - {"out"}]


class _Observer:
    def __init__(self) -> None:
        self.handlers: list[FileSystemEventHandler] = []

    def schedule(
        self, handler: FileSystemEventHandler, _path: str, recursive: bool
    ) -> None:
        self.handlers.append(handler)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def join(self) -> None:
        pass


def _start_watcher(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[_StatefulIngestor, FileSystemEventHandler]:
    observer = _Observer()
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    with monkeypatch.context() as patched:
        patched.setattr(watch, "Observer", lambda: observer)
        patched.setattr(
            watch,
            "time",
            SimpleNamespace(
                sleep=lambda _s: (_ for _ in ()).throw(KeyboardInterrupt),
                time=time.time,
            ),
        )
        watch._run_watcher_loop(store, repo, parsers, queries, 0, 0, "defex", True)
    (handler,) = set(observer.handlers)
    return store, handler


def test_watcher_follows_tracked_edits_adds_renames_ignore_edits_and_noop_index(
    defex: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen = defex / "pkg" / "out" / "gen.go"
    gen.write_text("package out\nfunc Gen() {}\n")
    store, handler = _start_watcher(defex, monkeypatch)

    # Initial scan rescues tracked files and skips untracked output.
    scanned = _file_paths(store)
    assert {"bin/main.dart", "src/env/index.js", "pkg/out/out.go"} <= scanned
    assert "pkg/out/gen.go" not in scanned

    # Edit tracked file vs untracked file.
    out_go = defex / "pkg" / "out" / "out.go"
    out_go.write_text(out_go.read_text() + 'func Edited() string { return "e" }\n')
    handler.dispatch(FileModifiedEvent(str(out_go)))
    handler.dispatch(FileModifiedEvent(str(gen)))
    assert "defex.pkg.out.out.Edited" in _functions(store)
    assert "defex.pkg.out.gen.Gen" not in _functions(store)

    # Index touch without rule change keeps updater instance.
    before = handler.updater
    handler.dispatch(FileModifiedEvent(str(defex / ".git" / "index")))
    assert handler.updater is before

    # Tracking a new file under `out/` brings it into the graph on index change.
    _git(defex, "add", "pkg/out/gen.go")
    handler.dispatch(FileModifiedEvent(str(defex / ".git" / "index")))
    assert "defex.pkg.out.gen.Gen" in _functions(store)

    # `git mv` under `out/` updates graph once index reloads.
    moved = defex / "pkg" / "out" / "moved.go"
    _git(defex, "mv", "pkg/out/out.go", "pkg/out/moved.go")
    handler.dispatch(FileMovedEvent(str(out_go), str(moved)))
    handler.dispatch(FileModifiedEvent(str(defex / ".git" / "index")))
    assert "defex.pkg.out.moved.Print" in _functions(store)
    assert "defex.pkg.out.out.Print" not in _functions(store)

    # Editing `.cgrignore` drops newly excluded files and blocks subsequent events.
    cgrignore = defex / CGRIGNORE_FILENAME
    cgrignore.write_text("src/\n")
    handler.dispatch(FileCreatedEvent(str(cgrignore)))
    app = defex / "src" / "app.js"
    app.write_text(app.read_text() + "export function added() { return 2; }\n")
    handler.dispatch(FileModifiedEvent(str(app)))
    assert "src/app.js" not in _file_paths(store)
    assert not any(qn.endswith(".added") for qn in _functions(store))
    assert "bin/main.dart" in _file_paths(store)


def test_linked_worktree_watches_its_index_outside_the_checkout(
    git_repo: Path, tmp_path: Path
) -> None:
    _git(git_repo, "commit", "-q", "--allow-empty", "-m", "init")
    linked = tmp_path / "linked"
    _git(git_repo, "worktree", "add", "-q", str(linked))

    rules = watch.IgnoreRules(
        linked, lambda _p: (_ for _ in ()).throw(AssertionError("should not build"))
    )
    index = git_index_path(linked)
    assert index is not None
    assert not index.is_relative_to(linked)
    info = git_repo / ".git/info/exclude"
    assert rules.outside_dirs() == {index.parent, info.parent}
    assert {index, info} <= rules.inputs
    info.write_text("private.ts\n", encoding="utf-8")
    assert rules.reload()
    assert "private.ts" in rules.patterns.exclude


def test_rules_change_restores_partial_graph_after_failed_reingest(
    defex: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, handler = _start_watcher(defex, monkeypatch)
    out_go = defex / "pkg" / "out" / "out.go"
    with monkeypatch.context() as patched:
        patched.setattr(
            handler.updater,
            "_reingest_reparse",
            lambda *_a: (_ for _ in ()).throw(RuntimeError("died after delete")),
        )
        handler.dispatch(FileModifiedEvent(str(out_go)))
    assert "defex.pkg.out.out.Print" not in _functions(store)

    (defex / "pkg" / "out" / "gen.go").write_text("package out\nfunc Gen() {}\n")
    _git(defex, "add", "pkg/out/gen.go")
    handler.dispatch(FileModifiedEvent(str(defex / ".git" / "index")))

    assert "defex.pkg.out.out.Print" in _functions(store)
    assert "defex.pkg.out.gen.Gen" in _functions(store)
    assert not handler._needs_full_rebuild


def test_a_capture_another_sync_replaced_gets_a_new_updater(
    defex: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, handler = _start_watcher(defex, monkeypatch)
    outdated = handler.updater
    monkeypatch.setattr(
        outdated,
        "_require_current_capture",
        lambda: (_ for _ in ()).throw(CaptureChangedError("capture changed")),
    )
    out_go = defex / "pkg" / "out" / "out.go"
    out_go.write_text(out_go.read_text() + 'func Edited() string { return "e" }\n')
    rules = handler._ignore_rules
    assert rules is not None
    build = rules.build_updater
    meanwhile: list[str] = []

    def build_seeing_the_lock() -> GraphUpdater:
        # No other sync can save other settings between this and the run.
        meanwhile.append(_competing_sync(defex))
        return build()

    monkeypatch.setattr(rules, "build_updater", build_seeing_the_lock)
    handler.dispatch(FileModifiedEvent(str(out_go)))

    assert meanwhile == ["refused"]
    assert handler.updater is not outdated
    assert "defex.pkg.out.out.Edited" in _functions(store)
    assert not handler._needs_full_rebuild


def test_an_updater_that_cannot_be_built_is_built_by_the_next_change(
    defex: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, handler = _start_watcher(defex, monkeypatch)
    outdated = handler.updater
    rules = handler._ignore_rules
    assert rules is not None
    out_go = defex / "pkg" / "out" / "out.go"
    with monkeypatch.context() as patched:
        patched.setattr(
            outdated,
            "_require_current_capture",
            lambda: (_ for _ in ()).throw(CaptureChangedError("capture changed")),
        )
        patched.setattr(
            rules,
            "build_updater",
            lambda: (_ for _ in ()).throw(RuntimeError("settings unavailable")),
        )
        out_go.write_text(out_go.read_text() + 'func Edited() string { return "e" }\n')
        handler.dispatch(FileModifiedEvent(str(out_go)))
        assert handler._needs_full_rebuild
        # A rebuild by the outdated updater would settle nothing.
        handler.dispatch(FileModifiedEvent(str(out_go)))
        assert handler._needs_full_rebuild
        assert "defex.pkg.out.out.Edited" not in _functions(store)

    handler.dispatch(FileModifiedEvent(str(out_go)))
    assert handler.updater is not outdated
    assert not handler._needs_full_rebuild
    assert "defex.pkg.out.out.Edited" in _functions(store)


def test_each_owed_rebuild_takes_the_settings_of_its_own_time(
    defex: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, handler = _start_watcher(defex, monkeypatch)
    out_go = defex / "pkg" / "out" / "out.go"
    used: list[GraphUpdater] = []

    def dies(updater: GraphUpdater, force: bool = False) -> None:
        used.append(updater)
        raise RuntimeError("rebuild died")

    handler._needs_full_rebuild = True
    with monkeypatch.context() as patched:
        patched.setattr(GraphUpdater, "run", dies)
        for _ in range(2):
            handler.dispatch(FileModifiedEvent(str(out_go)))
    assert handler._needs_full_rebuild
    out_go.write_text(out_go.read_text() + 'func Edited() string { return "e" }\n')
    handler.dispatch(FileModifiedEvent(str(out_go)))
    # A run writes back what its updater holds, so none is used twice.
    assert len({id(updater) for updater in (*used, handler.updater)}) == 3
    assert not handler._needs_full_rebuild
    assert "defex.pkg.out.out.Edited" in _functions(store)


def test_rules_change_rebuild_flag_transitions(tmp_path: Path) -> None:
    class _ChangedRules:
        def __init__(self, repo: Path, built: MagicMock) -> None:
            self.repo_path = repo
            self.inputs = frozenset({repo / ".git" / "index"})
            self._built = built

        def changed_by(self, event: FileSystemEvent, paths: list[Path]) -> bool:
            return True

        def reload(self) -> bool:
            return True

        def build_updater(self) -> MagicMock:
            return self._built

    def _double() -> MagicMock:
        return MagicMock(
            repo_path=tmp_path,
            project_name="defex",
            exclude_paths=None,
            unignore_paths=None,
        )

    for owed, side_effect, expected_force, expected_after in (
        (True, None, True, False),
        (False, None, False, False),
        (True, RuntimeError("rebuild died"), True, True),
    ):
        built = _double()
        built.run.side_effect = side_effect
        handler = watch.CodeChangeEventHandler(
            _double(), debounce_seconds=0, ignore_rules=_ChangedRules(tmp_path, built)
        )
        handler._needs_full_rebuild = owed
        handler.dispatch(FileModifiedEvent(str(tmp_path / ".git" / "index")))
        built.run.assert_called_once_with(force=expected_force)
        assert handler._needs_full_rebuild is expected_after
