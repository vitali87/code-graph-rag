"""Issue #2451 / #3721 / #3722 / #3740 / #3744 / #3797 / #3814: repository walk policy
for symlinks, Windows junctions, named pipes / special files, and non-UTF-8 names."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat
import sys
import threading
import time
from collections.abc import Callable, Generator
from pathlib import Path, PureWindowsPath
from typing import NamedTuple
from unittest.mock import MagicMock, call

import pytest
from loguru import logger
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from codebase_rag import constants as cs
from codebase_rag import logs as ls
from codebase_rag.capture import resolve_capture
from codebase_rag.checkout_state import state_file
from codebase_rag.config import settings
from codebase_rag.go_sources import discover_go_module_paths
from codebase_rag.go_type_checker import engine_go_run, go_type_event_text
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.ignore_setup import detect_excludable_directories
from codebase_rag.language_spec import has_other_language_sibling
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import java_generated
from codebase_rag.parsers.contracts import discover_contract_operations
from codebase_rag.parsers.csharp_frontend.frontend import (
    find_csharp_project,
    uncovered_csharp_projects,
)
from codebase_rag.parsers.dart.package_paths import discover_dart_packages
from codebase_rag.parsers.go_frontend import GoCallSite, GoSemanticFacts
from codebase_rag.parsers.java_lombok import _overlay_from_root, overlay_identity
from codebase_rag.parsers.js_ts.module_paths import (
    _read_manifest as _read_package_manifest,
)
from codebase_rag.parsers.js_ts.module_paths import (
    discover_js_workspace_packages,
)
from codebase_rag.parsers.python_source_roots import discover_python_source_roots
from codebase_rag.tests import fake_go_toolchain
from codebase_rag.tests.conftest import (
    _MockIngestor,
    create_and_run_updater,
    force_mtime_after_cache,
    get_node_names,
    get_nodes,
    get_relationships,
)
from codebase_rag.tests.fake_go_toolchain import (
    FakeGo,
    needs_go_type_checker,
)
from codebase_rag.tests.fake_go_toolchain import records as read_records
from codebase_rag.tools.ast_grep_service import AstGrepService
from codebase_rag.utils import path_utils
from codebase_rag.utils.path_utils import (
    has_implementation_sibling,
    python_stub_has_implementation,
    walk_eligible_files,
)
from codebase_rag.watch import CodeChangeEventHandler
from evals.cgr_graph import _StatefulIngestor

OUTSIDE_MARKER = "outside-sentinel-123"
LINKS = ["NOTES.md", "app/vendored", "pkg/alias.py", "pkg/linkdir", "pkg/linked.py"]

needs_junctions = pytest.mark.skipif(
    sys.platform != "win32", reason="directory junctions are Windows'"
)
needs_fifo = pytest.mark.skipif(sys.platform == "win32", reason="named pipes are POSIX")

# `--engine-mode both` runs Go type-checking and indexing three times per call,
# which can exceed 60s under saturated CI shards without touching the pipe.
_RUN_DEADLINE_SECONDS = 180
# cgr opens a file it is about to read without waiting, asks what it is and
# closes a pipe again. That takes microseconds, but a look at the pipe right
# then finds a reader, so a run that gets on is left alone this long: only one
# that waits at the pipe is still there afterwards.
_PIPE_GRACE_SECONDS = 30.0
_PIPE_POLL_SECONDS = 0.25
_PIPE_RELEASES = 20
_LOOKED_UP_MANIFESTS = [
    "go.mod",
    "package.json",
    "pyproject.toml",
    cs.PKG_CARGO_TOML,
    cs.DEP_FILE_PUBSPEC,
]
_GO_CALL = ("sub/sub.go", 6, 10, "F")
_GO_CALLEE = GoCallSite("F", "m.go", 3, 5)
_REPLACE_LAYOUTS = ["outside", "absolute", "outside-link", "inside-link"]
_WORKSPACE_LAYOUTS = ["replace", "use", "use-replace"]
_MODFILE_FLAGS = [
    ("alt.mod", "-modfile=alt.mod"),
    ("alt.mod", "-mod=mod --modfile=alt.mod"),
    ("alt b.mod", "'-modfile=alt b.mod'"),
    ("alt b.mod", '-mod=mod\t"-modfile=alt b.mod" '),
    ("alt.mod", "-modfile=other.mod -modfile=alt.mod"),
    ("../alt.mod", "-modfile=../alt.mod"),
    ("../elsewhere/deep/alt.mod", "-modfile={root}/elsewhere/deep/alt.mod"),
]
_GO_LIST_HELPER = (
    'cd "$1" && go list -deps -test ${CGR_GO_OVERLAY:+"-overlay=$CGR_GO_OVERLAY"} '
    '${CGR_GO_MODFILE:+"-modfile=$CGR_GO_MODFILE"} ./... >/dev/null && echo "{}"\n'
)
_OVERLAY_RECORDER = (
    'if [ -n "$CGR_GO_OVERLAY" ]; then tr -d "\\n" < "$CGR_GO_OVERLAY"; '
    'else printf "{{}}"; fi >> {record}\necho >> {record}\necho "{{}}"\n'
)
_UNDECODABLE = ["dir\\xff", "notes\\xff.txt", "pkg/bad\\xff.py", "pkg\\xff"]
_OPENAPI = {
    "openapi": "3.0.0",
    "paths": {"/things": {"get": {"operationId": "listThings"}}},
}
_STUB = "def f() -> int: ...\n"
_IMPL = "def f():\n    return 1\n"


def _link(link: Path, target: str, *, directory: bool = False) -> None:
    try:
        link.symlink_to(Path(target), target_is_directory=directory)
    except OSError:
        pytest.skip("symlinks need privileges on this host")


def _junction(junction: Path, target: Path, *, loop: bool = False) -> None:
    import _winapi

    assert loop or not junction.is_relative_to(target), "a junction that loops"
    _winapi.CreateJunction(str(target), str(junction))


def _loops_repo(repo: Path) -> Path:
    for rel in ("A/a.py", "B/b.py", "F/x.py"):
        _write(repo / rel, f"# {rel}\n")
    _junction(repo / "F" / "J1", repo / "F", loop=True)
    _junction(repo / "F" / "J2", repo / "F", loop=True)
    _junction(repo / "top", repo, loop=True)
    _junction(repo / "A" / "J", repo / "B")
    _junction(repo / "B" / "K", repo / "A")
    return repo


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def layout(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    _write(outside / "private.py", "def outside_fn():\n    return 1\n")
    _write(outside / "notes.txt", f"# Private notes\n\nMarker: {OUTSIDE_MARKER}\n")
    _write(outside / "lib" / "mod.py", "def lib_fn():\n    return 1\n")
    repo = tmp_path / "repo"
    _write(repo / "pkg" / "__init__.py", "")
    _write(
        repo / "pkg" / "core.py",
        "def helper():\n    a = 1\n    b = 2\n    return a + b\n",
    )
    _link(repo / "pkg" / "alias.py", "core.py")
    _link(repo / "pkg" / "linked.py", "../../outside/private.py")
    _link(repo / "NOTES.md", "../outside/notes.txt")
    _link(repo / "pkg" / "linkdir", "../../outside/lib", directory=True)
    (repo / "app").mkdir()
    _link(repo / "app" / "vendored", "../pkg", directory=True)
    return repo


@pytest.fixture
def records() -> Generator[list[tuple[str, str]], None, None]:
    seen: list[tuple[str, str]] = []
    handler_id = logger.add(
        lambda message: seen.append(
            (message.record["level"].name, message.record["message"])
        ),
        level="DEBUG",
    )
    yield seen
    logger.remove(handler_id)


def _walked(repo: Path, **kwargs: frozenset[str] | None) -> list[str]:
    return [rel for _dir, _name, rel in walk_eligible_files(repo, **kwargs)]


def _as_junctions(monkeypatch: pytest.MonkeyPatch, targets: dict[Path, Path]) -> None:
    isjunction, readlink = os.path.isjunction, os.readlink
    spelled = {os.fspath(junction): target for junction, target in targets.items()}

    def is_junction(path: str | os.PathLike[str]) -> bool:
        return os.fspath(path) in spelled or isjunction(path)

    def read_link(path: str | os.PathLike[str]) -> str:
        if (target := spelled.get(os.fspath(path))) is None:
            return readlink(path)
        if target.drive:
            return f"{cs.WINDOWS_VERBATIM_PREFIX}{target}"
        return os.fspath(target)

    monkeypatch.setattr(os.path, "isjunction", is_junction)
    monkeypatch.setattr(os, "readlink", read_link)


def _stateful_updater(root: Path, store: _StatefulIngestor) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store, repo_path=root, parsers=parsers, queries=queries
    )


def _function_qns(store: _StatefulIngestor) -> set[str]:
    return {
        str(uid) for label, uid in store.nodes if label == cs.NodeLabel.FUNCTION.value
    }


def _file_paths(store: _StatefulIngestor) -> set[str]:
    return {
        str(props[cs.KEY_PATH])
        for (label, _uid), props in store.nodes.items()
        if label == cs.NodeLabel.FILE.value
    }


def _packages(store: _StatefulIngestor) -> set[str]:
    return {
        str(uid) for label, uid in store.nodes if label == cs.NodeLabel.PACKAGE.value
    }


def _remove_indexed_file(
    tmp_path: Path, *, replace_with_link: bool
) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    repo = tmp_path / "repo"
    _write(repo / "core.py", "def helper():\n    return 1\n")
    _write(repo / "old.py", "def old_fn():\n    return 2\n")
    store = _StatefulIngestor()
    updater = _stateful_updater(repo, store)
    updater.run(force=True)
    assert _file_paths(store) == {"core.py", "old.py"}
    (repo / "old.py").unlink()
    if replace_with_link:
        _link(repo / "old.py", "core.py")
    return repo, store, updater


def _run_within_deadline(updater: GraphUpdater, pipe: Path, **kwargs: bool) -> None:
    _call_within_deadline(lambda: updater.run(**kwargs), pipe)


def _unblock_pipe_reader(pipe: Path) -> bool:
    try:
        if not stat.S_ISFIFO(pipe.stat().st_mode):
            return False
        fd = os.open(pipe, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        return False
    os.close(fd)
    return True


def _call_within_deadline(work: Callable[[], object], pipe: Path) -> None:
    raised: list[BaseException] = []

    def _run() -> None:
        try:
            work()
        except BaseException as exc:
            raised.append(exc)

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    deadline = time.monotonic() + _RUN_DEADLINE_SECONDS
    worker.join(_PIPE_GRACE_SECONDS)
    opened_pipe = False
    while worker.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        worker.join(min(_PIPE_POLL_SECONDS, remaining))
        if worker.is_alive() and _unblock_pipe_reader(pipe):
            opened_pipe = True
            break
    if opened_pipe or worker.is_alive():
        for _ in range(_PIPE_RELEASES):
            _unblock_pipe_reader(pipe)
            worker.join(1)
            if not worker.is_alive():
                break
        if opened_pipe:
            pytest.fail(f"the run opened the named pipe {pipe.name}")
        pytest.fail(
            f"the run did not finish within {_RUN_DEADLINE_SECONDS}s "
            f"(named pipe {pipe.name})"
        )
    if raised:
        raise raised[0]


@needs_fifo
def test_a_run_that_waits_at_a_pipe_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(globals(), "_PIPE_GRACE_SECONDS", 0.0)
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    with pytest.raises(pytest.fail.Exception, match="opened the named pipe pipe"):
        _call_within_deadline(pipe.read_bytes, pipe)


@needs_fifo
def test_a_look_at_what_a_pipe_is_is_not_taken_for_a_read(tmp_path: Path) -> None:
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)

    def _look() -> None:
        fd = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
        # Longer than the time between two looks at the pipe.
        time.sleep(_PIPE_POLL_SECONDS * 4)
        os.close(fd)

    _call_within_deadline(_look, pipe)


def _pipe_repo(root: Path) -> Path:
    repo = root / "repo"
    _write(repo / "a.py", "def a():\n    return 1\n")
    os.mkfifo(repo / "pipe.py")
    (repo / "sub").mkdir()
    os.mkfifo(repo / "sub" / "mypipe")
    return repo


def _manifest_repo(root: Path) -> Path:
    repo = root / "repo"
    _write(repo / "a.py", "def a():\n    return 1\n")
    _write(repo / "b.js", "export function b() {\n  return 1;\n}\n")
    _write(repo / "c.go", "package main\n\nfunc c() int {\n\treturn 1\n}\n")
    _write(
        repo / "src" / "main.rs",
        "mod d;\nuse crate::d::d;\n\nfn main() {\n    d();\n}\n",
    )
    _write(repo / "src" / "d.rs", "pub fn d() {}\n")
    _write(
        repo / "lib" / "e.dart",
        "import 'package:repo/f.dart';\n\nvoid e() {\n  f();\n}\n",
    )
    _write(repo / "lib" / "f.dart", "void f() {}\n")
    return repo


def _needs_go_type_checker() -> None:
    needs_go_type_checker()


def _needs_go() -> None:
    if shutil.which("go") is None:
        pytest.skip("go toolchain not available")


def _go_module_repo(root: Path) -> Path:
    repo = root / "repo"
    _write(repo / "go.mod", "module example.com/m\n\ngo 1.21\n")
    _write(repo / "m.go", "package m\n\nfunc F() int {\n\treturn 1\n}\n")
    _write(
        repo / "sub" / "sub.go",
        'package sub\n\nimport "example.com/m"\n\nfunc G() int {\n\treturn m.F()\n}\n',
    )
    return repo


def _go_facts_within_deadline(repo: Path, pipe: Path) -> GoSemanticFacts:
    facts: list[GoSemanticFacts] = []
    _call_within_deadline(lambda: facts.append(engine_go_run(repo)[0]), pipe)
    return facts[0]


def _replacing_module(folder: Path, target: str) -> None:
    _write(
        folder / "go.mod",
        "module example.com/app\n\ngo 1.21\n\n"
        "require example.com/lib v0.0.0\n\n"
        f"replace example.com/lib => {target}\n",
    )
    _write(
        folder / "main.go",
        'package main\n\nimport "example.com/lib"\n\nfunc main() {\n\tlib.F()\n}\n',
    )


def _lib_with_pipe(folder: Path) -> Path:
    _write(folder / "go.mod", "module example.com/lib\n\ngo 1.21\n")
    _write(folder / "lib.go", "package lib\n\nfunc F() {}\n")
    pipe = folder / "zz.go"
    os.mkfifo(pipe)
    return pipe


def _replace_layout(root: Path, layout: str) -> tuple[Path, Path, Path, str]:
    repo = root / "repo"
    if layout == "inside-link":
        pipe = _lib_with_pipe(repo / "lib")
        _link(repo / "alias", "lib", directory=True)
        _replacing_module(repo / "app", "../alias")
        return repo, pipe, repo / "alias" / "zz.go", "app"
    pipe = _lib_with_pipe(root / "lib")
    if layout == "outside-link":
        _link(root / "alias", "lib", directory=True)
        _replacing_module(repo, "../alias")
        return repo, pipe, root / "alias" / "zz.go", "."
    _replacing_module(repo, str(root / "lib") if layout == "absolute" else "../lib")
    return repo, pipe, pipe, "."


def _workspace_layout(root: Path, layout: str) -> tuple[Path, Path]:
    repo = root / "repo"
    _write(
        repo / "main.go",
        'package main\n\nimport "example.com/lib"\n\nfunc main() {\n\tlib.F()\n}\n',
    )
    require = ""
    if layout == "replace":
        pipe = _lib_with_pipe(root / "lib")
        uses = "use ./repo\n\nreplace example.com/lib => ./lib\n"
        require = "require example.com/lib v0.0.0\n"
    elif layout == "use":
        pipe = _lib_with_pipe(root / "lib")
        uses = "use (\n\t./repo\n\t./lib\n)\n"
    else:
        _write(
            root / "lib" / "go.mod",
            "module example.com/lib\n\ngo 1.21\n\n"
            "require example.com/dep v0.0.0\n\n"
            "replace example.com/dep => ../dep\n",
        )
        _write(
            root / "lib" / "lib.go",
            'package lib\n\nimport "example.com/dep"\n\nfunc F() {\n\tdep.G()\n}\n',
        )
        _write(root / "dep" / "go.mod", "module example.com/dep\n\ngo 1.21\n")
        _write(root / "dep" / "dep.go", "package dep\n\nfunc G() {}\n")
        pipe = root / "dep" / "zz.go"
        os.mkfifo(pipe)
        uses = "use (\n\t./repo\n\t./lib\n)\n"
    _write(root / "go.work", f"go 1.21\n\n{uses}")
    _write(repo / "go.mod", f"module example.com/app\n\ngo 1.21\n\n{require}")
    return repo, pipe


def _modfile_layout(root: Path, modfile: str = "alt.mod") -> tuple[Path, Path]:
    repo = root / "repo"
    pipe = _lib_with_pipe(root / "lib")
    _replacing_module(repo, "../lib")
    replacing = (repo / "go.mod").read_text(encoding="utf-8")
    _write(repo / modfile, replacing)
    _write(repo / "go.mod", "module example.com/app\n\ngo 1.21\n")
    return repo, pipe


def _go_settings_file(root: Path, monkeypatch: pytest.MonkeyPatch, line: str) -> None:
    monkeypatch.setenv("GOENV", str(_write(root / "go-settings" / "env", f"{line}\n")))


def _kept_by_go_env(
    root: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> tuple[Path, Path]:
    monkeypatch.delenv("GOFLAGS", raising=False)
    monkeypatch.delenv("GOWORK", raising=False)
    if setting == "GOFLAGS":
        _go_settings_file(root, monkeypatch, "GOFLAGS=-modfile=alt.mod")
        return _modfile_layout(root)
    repo, pipe = _workspace_layout(root, "replace")
    workfile = (root / "go.work").rename(root / "kept.work")
    _go_settings_file(root, monkeypatch, f"GOWORK={workfile}")
    return repo, pipe


def _graph_lines(store: _StatefulIngestor) -> list[str]:
    nodes = [
        [label, uid, {k: v for k, v in props.items() if k != cs.KEY_LAST_SYNCED_AT}]
        for (label, uid), props in store.nodes.items()
    ]
    edges = [[edge, store.props_for(edge)] for edge in store.keyed_edges]
    return sorted(
        json.dumps(entry, sort_keys=True, default=str) for entry in nodes + edges
    )


class _HandedRun(NamedTuple):
    facts: GoSemanticFacts
    overlays: list[dict[str, str]]
    commands: list[list[str]]
    warnings: list[str]


@contextlib.contextmanager
def _fake_go_ctx(folder: Path) -> Generator[FakeGo, None, None]:
    """Install a fake `go` on PATH for a sub-block without polluting real-go checks."""
    folder.mkdir(parents=True, exist_ok=True)
    real = shutil.which(cs.GO_TOOLCHAIN_COMMAND)
    if real is not None:
        link = folder / "real-go"
        if not link.exists():
            link.symlink_to(real)
    go = folder / cs.GO_TOOLCHAIN_COMMAND
    go.write_text(
        fake_go_toolchain._FAKE_GO.format(fake=folder), encoding=cs.ENCODING_UTF8
    )
    go.chmod(0o755)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
        mp.delenv(cs.GO_ENV_GOWORK, raising=False)
        fake = FakeGo(folder)
        fake.set()
        yield fake


def _overlays_handed(
    repo: Path, fake_go: FakeGo, limits: dict[str, float | int] | None = None
) -> _HandedRun:
    record = fake_go.folder / "overlays"
    fake_go.set(helper=_OVERLAY_RECORDER.format(record=record))
    fake_go.commands()
    facts, events = engine_go_run(repo, cgr_home=fake_go.folder / "home", limits=limits)
    overlays = (
        [json.loads(line).get("Replace", {}) for line in read_records(record)]
        if record.exists()
        else []
    )
    return _HandedRun(
        facts,
        overlays,
        [command.split(" ") for command in fake_go.commands()],
        [text for level, text in map(go_type_event_text, events) if level == "WARNING"],
    )


def _special_files_listed(
    repo: Path, fake_go: FakeGo, limits: dict[str, float | int] | None = None
) -> tuple[set[str], list[str]]:
    if not (repo / "go.mod").exists():
        _write(repo / "go.mod", "module example.com/listed\n\ngo 1.21\n")
    record = fake_go.folder / "overlays"
    fake_go.set(helper=_OVERLAY_RECORDER.format(record=record))
    _facts, events = engine_go_run(
        repo, cgr_home=fake_go.folder / "home", limits=limits
    )
    [overlay] = [json.loads(line).get("Replace", {}) for line in read_records(record)]
    warnings = [
        text for level, text in map(go_type_event_text, events) if level == "WARNING"
    ]
    return set(overlay), warnings


def _emitted_paths(mock_ingestor: MagicMock) -> set[str]:
    return {
        str(node_call.args[1][cs.KEY_PATH])
        for node_call in mock_ingestor.ensure_node_batch.call_args_list
        if cs.KEY_PATH in node_call.args[1]
    }


def _make_undecodable(parent: Path, raw_name: bytes, text: str | None = None) -> Path:
    if sys.platform == "win32":
        pytest.skip("this filesystem refuses a name that is not valid UTF-8")
    raw = os.path.join(os.fsencode(parent), raw_name)
    try:
        if text is None:
            os.mkdir(raw)
        else:
            with open(raw, "wb") as handle:
                handle.write(text.encode(cs.ENCODING_UTF8))
    except (OSError, UnicodeError):
        pytest.skip("this filesystem refuses a name that is not valid UTF-8")
    return Path(os.fsdecode(raw))


def _undecodable_repo(root: Path) -> Path:
    repo = root / "repo"
    _write(repo / "a.py", "def a():\n    return 1\n")
    _write(repo / "pkg" / "__init__.py", "")
    _make_undecodable(repo, b"notes\xff.txt", "notes\n")
    _make_undecodable(repo / "pkg", b"bad\xff.py", "def g():\n    return 2\n")
    folder = _make_undecodable(repo, b"dir\xff")
    _write(folder / "c.py", "def c():\n    return 3\n")
    package = _make_undecodable(repo, b"pkg\xff")
    _write(package / "__init__.py", "")
    _write(package / "d.py", "def d():\n    return 4\n")
    return repo


def _unstorable(mock_ingestor: MagicMock) -> list[str]:
    emitted = [
        *mock_ingestor.ensure_node_batch.call_args_list,
        *mock_ingestor.ensure_relationship_batch.call_args_list,
    ]
    bad: list[str] = []
    for emitted_call in emitted:
        text = json.dumps(emitted_call.args, default=str, ensure_ascii=False)
        try:
            text.encode(cs.ENCODING_UTF8)
        except UnicodeEncodeError:
            bad.append(text)
    return bad


def _package_repo(root: Path, name: str) -> Path:
    repo = root / name
    _write(repo / "pkg" / "__init__.py", "")
    _write(repo / "pkg" / "m.py", "X = 1\n")
    return repo


def _sync(repo: Path, store: _StatefulIngestor, project: str, force: bool) -> None:
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=project,
    ).run(force=force)


def _module_paths(ingestor: MagicMock) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for node_call in get_nodes(ingestor, cs.NodeLabel.MODULE.value):
        props = node_call[0][1]
        path = props.get(cs.KEY_PATH)
        entry = found.setdefault(props[cs.KEY_QUALIFIED_NAME], set())
        if isinstance(path, str):
            entry.add(path)
    return found


def _stored_module_path(store: _StatefulIngestor, qn: str) -> object:
    return store.nodes.get((cs.NodeLabel.MODULE.value, qn), {}).get(cs.KEY_PATH)


def test_walk_skips_links_reports_them_honors_ignores_and_linked_root(
    layout: Path,
) -> None:
    walked = _walked(layout)
    assert "pkg/linked.py" not in walked
    assert "NOTES.md" not in walked
    assert "pkg/alias.py" not in walked
    assert "pkg/core.py" in walked

    reported: list[str] = []
    list(walk_eligible_files(layout, on_symlink=reported.append))
    assert sorted(reported) == LINKS

    # Ignore rules apply before reporting symlinks.
    (layout / "node_modules").mkdir()
    _link(layout / "node_modules" / "dep.py", "../pkg/core.py")
    filtered_rep: list[str] = []
    filtered_walked = [
        rel
        for _d, _n, rel in walk_eligible_files(
            layout,
            exclude_paths=frozenset({"NOTES.md"}),
            on_symlink=filtered_rep.append,
        )
    ]
    assert "NOTES.md" not in filtered_rep
    assert not any(rel.startswith("node_modules/") for rel in filtered_rep)
    assert filtered_walked == ["pkg/__init__.py", "pkg/core.py"]

    # Linked repo root is walked in full.
    entry = layout.parent / "repo-link"
    _link(entry, "repo", directory=True)
    assert _walked(entry) == _walked(layout)


def test_junction_policy_verbatim_prefix_and_loop_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Target containment + unreadable + non-junction.
    for idx, (target, outside) in enumerate(
        [
            ("repo/real", False),
            ("outside", True),
            ("repo/gone", False),
            ("gone", True),
            ("repo/real/../../outside", True),
        ]
    ):
        base = tmp_path / f"j{idx}"
        repo = base / "repo"
        (repo / "real").mkdir(parents=True)
        (base / "outside").mkdir()
        j = repo / "junction"
        j.mkdir()
        with monkeypatch.context() as mp:
            _as_junctions(mp, {j: base / target})
            assert path_utils.is_junction_left_out(j, repo) is outside, target

    plain = tmp_path / "plain"
    plain.mkdir()
    assert path_utils.is_junction_left_out(plain, tmp_path) is False
    with monkeypatch.context() as mp:
        mp.setattr(os.path, "isjunction", lambda _p: True)
        mp.setattr(os, "readlink", lambda _p: (_ for _ in ()).throw(PermissionError()))
        assert path_utils.is_junction_left_out(plain, tmp_path) is True

    for target, spelled in (
        ("\\\\?\\C:\\repo\\x", "C:\\repo\\x"),
        ("\\\\?\\UNC\\host\\share\\x", "\\\\host\\share\\x"),
        ("\\\\?\\Volume{0}\\x", "\\\\?\\Volume{0}\\x"),
        ("C:\\repo\\x", "C:\\repo\\x"),
        ("/repo/x", "/repo/x"),
    ):
        assert path_utils.without_verbatim_prefix(target) == spelled

    for target, root_s, left_out in (
        ("C:\\repo\\real", "C:\\repo", False),
        ("\\\\?\\C:\\repo\\real", "C:\\repo", False),
        ("C:\\repo\\real", "\\\\?\\C:\\repo", False),
        ("c:\\REPO\\Real", "\\\\?\\C:\\repo", False),
        ("\\\\?\\UNC\\host\\share\\repo\\x", "\\\\host\\share\\repo", False),
        ("C:\\outside", "C:\\repo", True),
        ("\\\\?\\C:\\outside", "C:\\repo", True),
        ("C:\\repository", "C:\\repo", True),
    ):
        wroot = PureWindowsPath(root_s)
        assert (
            path_utils.junction_left_out(PureWindowsPath(target), [wroot], wroot)
            is left_out
        )

    wroot = PureWindowsPath("C:\\repo")
    for target, way, left_out in (
        ("C:\\repo\\F", ["F"], True),
        ("C:\\repo", ["F", "F\\G"], True),
        ("C:\\repo\\F", ["F", "F\\G"], True),
        ("\\\\?\\c:\\REPO\\f", ["F"], True),
        ("C:\\repo\\A", ["A", "B"], True),
        ("C:\\repo\\F\\H", ["F", "F\\G"], False),
        ("C:\\repo\\F\\G\\H", ["F", "F\\G"], False),
    ):
        chain = [wroot, *(wroot / p for p in way)]
        assert (
            path_utils.junction_left_out(PureWindowsPath(target), chain, wroot)
            is left_out
        )

    # walk_eligible_files, walk_tree, and rglob_files skip loops & outside junctions, enter inside ones.
    repo = tmp_path / "walk_j"
    for rel in (
        "F/x.py",
        "F/J1/x.py",
        "F/J2/x.py",
        "top/t.py",
        "real/a.py",
        "alias/a.py",
        "elsewhere/secret.py",
        "pruned/p.py",
    ):
        _write(repo / rel, "X = 1\n")
    (repo / "real" / "folder.py").mkdir()
    _write(tmp_path / "outside_j" / "secret.py", "S = 1\n")
    assert [e[0] for e in path_utils.walk_tree(repo)] == [e[0] for e in os.walk(repo)]
    assert sorted(path_utils.rglob_files(repo, "*.py")) == sorted(
        p for p in repo.rglob("*.py") if not p.is_dir()
    )

    with monkeypatch.context() as mp:
        _as_junctions(
            mp,
            {
                repo / "F" / "J1": repo / "F",
                repo / "F" / "J2": repo / "F",
                repo / "top": repo,
                repo / "alias": repo / "real",
                repo / "elsewhere": tmp_path / "outside_j",
            },
        )
        rep: list[str] = []
        walked_j = [r for _d, _n, r in walk_eligible_files(repo, on_symlink=rep.append)]
        assert walked_j == ["F/x.py", "alias/a.py", "pruned/p.py", "real/a.py"]
        assert sorted(rep) == ["F/J1", "F/J2", "elsewhere", "top"]
        walked_dirs: list[str] = []
        for dirpath, dirnames, _ in path_utils.walk_tree(repo):
            dirnames[:] = [n for n in dirnames if n != "pruned"]
            walked_dirs.append(Path(dirpath).relative_to(repo).as_posix())
        assert sorted(walked_dirs) == [".", "F", "alias", "real", "real/folder.py"]
        assert sorted(
            p.relative_to(repo).as_posix() for p in path_utils.rglob_files(repo, "*.py")
        ) == [
            "F/x.py",
            "alias/a.py",
            "pruned/p.py",
            "real/a.py",
        ]


def test_index_skips_links_logs_summary_and_resolves_explicit_single_file(
    layout: Path, mock_ingestor: MagicMock, records: list[tuple[str, str]]
) -> None:
    create_and_run_updater(layout, mock_ingestor)
    root = layout.resolve()
    for node_call in mock_ingestor.ensure_node_batch.call_args_list:
        props = node_call.args[1]
        absolute = props.get(cs.KEY_ABSOLUTE_PATH)
        if isinstance(absolute, str):
            assert Path(absolute).is_relative_to(root), props
        assert OUTSIDE_MARKER not in json.dumps(props, default=str)

    modules = get_node_names(mock_ingestor, cs.NodeLabel.MODULE)
    assert "repo.pkg.linked" not in modules
    assert "repo.NOTES_md" not in modules
    assert not get_node_names(mock_ingestor, cs.NodeLabel.SECTION)
    assert get_node_names(mock_ingestor, cs.NodeLabel.FUNCTION) == {
        "repo.pkg.core.helper"
    }

    containers = {
        c.args[1].get(cs.KEY_PATH)
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if c.args[0] in (cs.NodeLabel.PACKAGE, cs.NodeLabel.FOLDER)
    }
    assert "app/vendored" not in containers
    assert "pkg/linkdir" not in containers
    assert "pkg" in containers
    cache = json.loads(
        state_file(layout, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
    )
    assert sorted(cache) == ["pkg/__init__.py", "pkg/core.py"]

    debug = [text for level, text in records if level == "DEBUG"]
    for link in LINKS:
        assert any(link in text and "symlink" in text for text in debug), link
    summaries = [
        text for level, text in records if level == "INFO" and "symlink" in text.lower()
    ]
    assert len(summaries) == 1
    assert str(len(LINKS)) in summaries[0]

    # Single-file symlink target resolves to its target.
    (layout / ".git").mkdir()
    single_mock = _MockIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=single_mock,
        repo_path=layout / "pkg" / "alias.py",
        parsers=parsers,
        queries=queries,
    ).run()
    assert get_node_names(single_mock, cs.NodeLabel.FUNCTION) == {
        "repo.pkg.core.helper"
    }


def test_incremental_sync_link_replacement_in_sync_and_upgrade(
    tmp_path: Path, layout: Path
) -> None:
    # 1. File becoming link in unchanged dir is dropped.
    _write(tmp_path / "outside" / "x.py", "def outside_fn():\n    return 1\n")
    r1 = tmp_path / "unch"
    _write(r1 / "main.py", "def main():\n    return 0\n")
    _write(r1 / "sub" / "own.py", "def own():\n    return 1\n")
    linked = _write(r1 / "sub" / "linked.py", "def outside_fn():\n    return 1\n")
    st1 = _StatefulIngestor()
    _stateful_updater(r1, st1).run(force=True)
    sub_stat = (r1 / "sub").stat()
    linked.unlink()
    _link(linked, "../../outside/x.py")
    os.utime(r1 / "sub", ns=(sub_stat.st_atime_ns, sub_stat.st_mtime_ns))
    _stateful_updater(r1, st1).run()
    assert "unch.sub.linked.outside_fn" not in _function_qns(st1)
    assert "unch.sub.own.own" in _function_qns(st1)
    assert "sub/linked.py" not in json.loads(
        state_file(r1, cs.HASH_CACHE_FILENAME).read_text(encoding="utf-8")
    )

    # 2. Replaced-by-link and plain delete both keep target's File node.
    for replace_with_link in (True, False):
        rp, st, _u = _remove_indexed_file(
            tmp_path / f"rm_{replace_with_link}", replace_with_link=replace_with_link
        )
        _stateful_updater(rp, st).run()
        assert _file_paths(st) == {"core.py"}

    # 3. Repo with links stays in sync.
    st_l = _StatefulIngestor()
    _stateful_updater(layout, st_l).run(force=True)
    assert _stateful_updater(layout, st_l)._is_already_in_sync() is True

    # 4. Older index holding link nodes loses them on next sync without dropping real Package.
    alias = layout / "pkg" / "alias.py"
    vendored = layout / "app" / "vendored"
    alias.unlink()
    vendored.unlink()
    shutil.copy2(layout / "pkg" / "core.py", alias)
    shutil.copytree(layout / "pkg", vendored, symlinks=True)
    for extra in ("alias.py", "linked.py", "linkdir", "broken.py"):
        if (cand := vendored / extra).is_symlink() or cand.exists():
            cand.unlink()
    st_u = _StatefulIngestor()
    _stateful_updater(layout, st_u).run(force=True)
    st_u.nodes[(cs.NodeLabel.PACKAGE.value, "repo.app.vendored")][
        cs.KEY_ABSOLUTE_PATH
    ] = (layout / "pkg").resolve().as_posix()
    alias.unlink()
    shutil.rmtree(vendored)
    _link(alias, "core.py")
    _link(vendored, "../pkg", directory=True)
    upgraded = _stateful_updater(layout, st_u)
    assert upgraded._is_already_in_sync() is False
    upgraded.run()
    assert _function_qns(st_u) == {"repo.pkg.core.helper"}
    assert _packages(st_u) == {"repo.pkg"}


@needs_fifo
def test_named_pipes_skipped_in_walk_index_sync_csharp_and_ast_grep(
    tmp_path: Path, mock_ingestor: MagicMock, records: list[tuple[str, str]]
) -> None:
    repo = _pipe_repo(tmp_path / "walk")
    special: list[str] = []
    assert [
        r for _d, _n, r in walk_eligible_files(repo, on_special=special.append)
    ] == ["a.py"]
    assert sorted(special) == ["pipe.py", "sub/mypipe"]

    parsers, queries = load_parsers()
    _run_within_deadline(
        GraphUpdater(
            ingestor=mock_ingestor, repo_path=repo, parsers=parsers, queries=queries
        ),
        repo / "pipe.py",
    )
    paths = _emitted_paths(mock_ingestor)
    assert "a.py" in paths
    assert not ({"pipe.py", "sub/mypipe"} & paths)
    assert sorted(json.loads(state_file(repo, cs.HASH_CACHE_FILENAME).read_text())) == [
        "a.py"
    ]
    warns = [t for lvl, t in records if lvl == "WARNING" and "pipe" in t.lower()]
    assert len(warns) == 1
    assert "pipe.py" in warns[0]
    assert "sub/mypipe" in warns[0]

    # Repo with pipe stays in sync; cached file replaced by pipe is dropped.
    st = _StatefulIngestor()
    _run_within_deadline(_stateful_updater(repo, st), repo / "pipe.py", force=True)
    stamp = repo.stat().st_mtime + 1
    os.utime(repo, (stamp, stamp))
    assert _stateful_updater(repo, st)._is_already_in_sync() is True

    r_rep = tmp_path / "rep_pipe"
    _write(r_rep / "a.py", "def a():\n    return 1\n")
    _write(r_rep / "b.py", "def b():\n    return 2\n")
    st_r = _StatefulIngestor()
    _stateful_updater(r_rep, st_r).run(force=True)
    (r_rep / "b.py").unlink()
    os.mkfifo(r_rep / "b.py")
    _run_within_deadline(_stateful_updater(r_rep, st_r), r_rep / "b.py")
    assert _file_paths(st_r) == {"a.py"}
    assert _function_qns(st_r) == {"rep_pipe.a.a"}

    # C# project discovery & AstGrepService search/replace ignore pipes.
    r_cs = tmp_path / "cs_pipe"
    _write(r_cs / "src" / "App.csproj", "<Project />\n")
    os.mkfifo(r_cs / "App.sln")
    os.mkfifo(r_cs / "bench.csproj")
    found_cs: list[object] = []
    _call_within_deadline(
        lambda: (
            (p := find_csharp_project(r_cs)),
            found_cs.extend([p, uncovered_csharp_projects(r_cs, p)]),  # type: ignore[arg-type]
        ),
        r_cs / "App.sln",
    )
    assert found_cs == [r_cs / "src" / "App.csproj", []]

    r_sg = tmp_path / "sg_pipe"
    _write(r_sg / "core.py", "API_TOKEN = 1\n")
    os.mkfifo(r_sg / "zz.py")
    svc = AstGrepService(project_root=str(r_sg))
    sg_out: list[list[str]] = []
    _call_within_deadline(
        lambda: sg_out.extend(
            [
                [m["file"] for m in svc.search(pattern="API_TOKEN", language="python")],
                [
                    c["file"]
                    for c in svc.replace(
                        pattern="API_TOKEN", rewrite="API_KEY", language="python"
                    )
                ],
            ]
        ),
        r_sg / "zz.py",
    )
    assert sg_out == [["core.py"], ["core.py"]]


@needs_fifo
def test_named_pipes_in_manifests_contracts_go_root_and_rust_never_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsers, queries = load_parsers()
    for manifest in _LOOKED_UP_MANIFESTS:
        # Direct pipe manifest and symlink-to-pipe manifest.
        r1 = _manifest_repo(tmp_path / f"dir_{manifest}")
        os.mkfifo(r1 / manifest)
        m1 = _MockIngestor()
        _run_within_deadline(
            GraphUpdater(ingestor=m1, repo_path=r1, parsers=parsers, queries=queries),
            r1 / manifest,
        )
        assert "a.py" in _emitted_paths(m1)
        assert manifest not in _emitted_paths(m1)

        base2 = tmp_path / f"lnk_{manifest}"
        r2 = _manifest_repo(base2)
        pipe2 = base2 / "pipe"
        os.mkfifo(pipe2)
        (r2 / manifest).symlink_to(pipe2)
        m2 = _MockIngestor()
        _run_within_deadline(
            GraphUpdater(ingestor=m2, repo_path=r2, parsers=parsers, queries=queries),
            pipe2,
        )
        assert "a.py" in _emitted_paths(m2)
        assert manifest not in _emitted_paths(m2)

    # Contracts & package manifest replaced by pipe.
    for contract in ("api.json", "svc.proto"):
        rc = tmp_path / f"ct_{contract}"
        _write(rc / "a.py", "def a():\n    return 1\n")
        os.mkfifo(rc / contract)
        mc = _MockIngestor()
        _run_within_deadline(
            GraphUpdater(
                ingestor=mc,
                repo_path=rc,
                parsers=parsers,
                queries=queries,
                capture=resolve_capture([cs.CaptureGroup.IO.value]),
            ),
            rc / contract,
        )
        assert "a.py" in _emitted_paths(mc)
        assert contract not in _emitted_paths(mc)

    pkg = tmp_path / "pkg_m"
    pkg.mkdir()
    os.mkfifo(pkg / cs.DEP_FILE_PACKAGE_JSON)
    read_m: list[object] = []
    _call_within_deadline(
        lambda: read_m.append(_read_package_manifest(pkg)),
        pkg / cs.DEP_FILE_PACKAGE_JSON,
    )
    assert read_m == [{}]

    # Go treesitter root pipe.
    with monkeypatch.context() as mp:
        mp.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
        rgo = tmp_path / "go_root"
        _write(rgo / "go.mod", "module example.com/m\n\ngo 1.21\n")
        _write(
            rgo / "cmd" / "main.go",
            'package main\n\nimport "example.com/m"\n\nfunc main() {\n\tm.F()\n}\n',
        )
        os.mkfifo(rgo / "zz.go")
        mgo = _MockIngestor()
        _run_within_deadline(
            GraphUpdater(ingestor=mgo, repo_path=rgo, parsers=parsers, queries=queries),
            rgo / "zz.go",
        )
        assert "cmd/main.go" in _emitted_paths(mgo)
        assert "zz.go" not in _emitted_paths(mgo)

    # Rust: super:: sweep pipe, squatter pipe/dir vs mod.rs, workspace member Cargo.toml pipe, entry/mod pipes.
    r_rs = tmp_path / "rs_super"
    _write(r_rs / cs.PKG_CARGO_TOML, '[package]\nname = "c"\n')
    _write(r_rs / "src" / "lib.rs", "mod a;\nmod b;\n")
    _write(r_rs / "src" / "a.rs", "use super::b::f;\n\npub fn g() {\n    f();\n}\n")
    _write(r_rs / "src" / "b.rs", "pub fn f() {}\n")
    os.mkfifo(r_rs / "src" / "zz.rs")
    mrs = _MockIngestor()
    _run_within_deadline(
        GraphUpdater(ingestor=mrs, repo_path=r_rs, parsers=parsers, queries=queries),
        r_rs / "src" / "zz.rs",
    )
    assert {"src/a.rs", "src/b.rs"} <= _emitted_paths(mrs)
    assert "src/zz.rs" not in _emitted_paths(mrs)

    def _rs_imports(kind: str) -> set[tuple[object, object]]:
        r = tmp_path / f"sq_{kind}" / "repo"
        _write(r / cs.PKG_CARGO_TOML, '[package]\nname = "c"\n')
        _write(
            r / "src" / "lib.rs",
            "mod engine;\nuse crate::engine::inner::run;\n\npub fn go() {\n    run();\n}\n",
        )
        _write(
            r / "src" / "engine" / "mod.rs",
            '#[path = "impl_inner.rs"]\npub mod inner;\n',
        )
        _write(r / "src" / "engine" / "impl_inner.rs", "pub fn run() {}\n")
        ing = _MockIngestor()
        up = GraphUpdater(ingestor=ing, repo_path=r, parsers=parsers, queries=queries)
        if kind == "pipe":
            os.mkfifo(r / "src" / "engine.rs")
            _run_within_deadline(up, r / "src" / "engine.rs")
        elif kind == "directory":
            (r / "src" / "engine.rs").mkdir()
            up.run()
        else:
            up.run()
        return {
            (rel.args[0][2], rel.args[2][2])
            for rel in get_relationships(ing, cs.RelationshipType.IMPORTS)
        }

    plain_rs = _rs_imports("plain")
    assert plain_rs
    assert _rs_imports("pipe") == plain_rs
    assert _rs_imports("directory") == plain_rs

    r_ws = tmp_path / "rs_ws"
    _write(r_ws / cs.PKG_CARGO_TOML, '[workspace]\nmembers = ["crates/*"]\n')
    _write(
        r_ws / "crates" / "app" / cs.PKG_CARGO_TOML,
        '[package]\nname = "app"\n\n[dependencies]\nother = { path = "../other" }\n',
    )
    _write(
        r_ws / "crates" / "app" / "src" / "main.rs",
        "use other::thing;\n\nfn main() {\n    thing();\n}\n",
    )
    _write(r_ws / "crates" / "other" / "src" / "lib.rs", "pub fn thing() {}\n")
    os.mkfifo(r_ws / "crates" / "other" / cs.PKG_CARGO_TOML)
    mws = _MockIngestor()
    _run_within_deadline(
        GraphUpdater(ingestor=mws, repo_path=r_ws, parsers=parsers, queries=queries),
        r_ws / "crates" / "other" / cs.PKG_CARGO_TOML,
    )
    assert "crates/app/src/main.rs" in _emitted_paths(mws)
    assert "crates/other/Cargo.toml" not in _emitted_paths(mws)

    for pipe in ("src/lib.rs", "src/a.rs"):
        re = tmp_path / f"rs_ent_{pipe.replace('/', '_')}"
        files = {
            cs.PKG_CARGO_TOML: '[package]\nname = "c"\n',
            "src/main.rs": "mod a;\nuse crate::a::inner::x;\n\nfn main() {\n    x();\n}\n",
            "src/lib.rs": "pub mod a;\n",
            "src/a.rs": "pub mod inner;\n",
            "src/a/inner.rs": "pub fn x() {}\n",
        }
        for rel, text in files.items():
            if rel != pipe:
                _write(re / rel, text)
        os.mkfifo(re / pipe)
        me = _MockIngestor()
        _run_within_deadline(
            GraphUpdater(ingestor=me, repo_path=re, parsers=parsers, queries=queries),
            re / pipe,
        )
        assert "src/main.rs" in _emitted_paths(me)
        assert pipe not in _emitted_paths(me)


@needs_fifo
@pytest.mark.usefixtures("one_go_helper_per_session")
def test_go_type_checker_overlay_skips_in_repo_and_sibling_pipes(
    tmp_path: Path,
) -> None:
    # 1. Mocked overlay unit check (runs even without go toolchain).
    repo_m = _go_module_repo(tmp_path / "mock")
    os.mkfifo(repo_m / "zz.go")
    (repo_m / "build").mkdir()
    os.mkfifo(repo_m / "build" / "zz.go")
    ext_pipe = tmp_path / "mock" / "pipe"
    os.mkfifo(ext_pipe)
    _link(repo_m / "yy.go", str(ext_pipe))
    _link(repo_m / "alias.go", "m.go")
    _link(repo_m / "linkdir", "sub", directory=True)
    _link(repo_m / "dangling.go", "missing.go")
    with _fake_go_ctx(tmp_path / "fake-go-mock") as fg:
        handed = _overlays_handed(repo_m, fg).overlays
    assert handed == [
        {
            str(repo_m / "build" / "zz.go"): "",
            str(repo_m / "yy.go"): "",
            str(repo_m / "zz.go"): "",
        }
    ]

    # 2. Real gotypes over root/sub/ignored-dir pipes, linked pipe, and sibling-module replace pipe.
    _needs_go_type_checker()
    for pipe in ("zz.go", "sub/zz.go", "build/zz.go"):
        r = _go_module_repo(tmp_path / f"real_{pipe.replace('/', '_')}")
        (r / pipe).parent.mkdir(exist_ok=True)
        os.mkfifo(r / pipe)
        facts = _go_facts_within_deadline(r, r / pipe)
        assert facts.degraded_modules == ()
        assert facts.call_sites[_GO_CALL] == _GO_CALLEE

    r_lnk = _go_module_repo(tmp_path / "real_lnk")
    p_lnk = tmp_path / "real_lnk" / "pipe"
    os.mkfifo(p_lnk)
    _link(r_lnk / "zz.go", str(p_lnk))
    f_lnk = _go_facts_within_deadline(r_lnk, p_lnk)
    assert f_lnk.degraded_modules == ()
    assert f_lnk.call_sites[_GO_CALL] == _GO_CALLEE

    r_sib = tmp_path / "real_sib" / "repo"
    _write(r_sib / "lib" / "go.mod", "module example.com/lib\n\ngo 1.21\n")
    _write(r_sib / "lib" / "lib.go", "package lib\n\nfunc F() {}\n")
    _replacing_module(r_sib / "app", "../lib")
    os.mkfifo(r_sib / "lib" / "zz.go")
    f_sib = _go_facts_within_deadline(r_sib, r_sib / "lib" / "zz.go")
    assert f_sib.degraded_modules == ()
    assert f_sib.analysed_modules == ("app", "lib")


@needs_fifo
@pytest.mark.usefixtures("one_go_helper_per_session")
def test_go_type_checker_replace_workspace_and_entry_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _needs_go()
    with _fake_go_ctx(tmp_path / "fake-go-bounds") as fg:
        for layout_name in _REPLACE_LAYOUTS:
            repo, pipe, opened, _mod = _replace_layout(
                tmp_path / f"ov_rep_{layout_name}", layout_name
            )
            expected = {str(opened)} | (
                {str(pipe)} if pipe.is_relative_to(repo) else set()
            )
            overlays = _overlays_handed(repo, fg).overlays
            assert overlays
            assert all(ov == dict.fromkeys(expected, "") for ov in overlays)

        for target in ("example.com/other v1.0.0", "../missing"):
            r = tmp_path / f"nonlocal_{abs(hash(target))}" / "repo"
            _replacing_module(r, target)
            os.mkfifo(r / "zz.go")
            run = _overlays_handed(r, fg)
            assert run.overlays == [{str(r / "zz.go"): ""}]
            assert run.facts.analysed_modules == (".",)

        for layout_name in _WORKSPACE_LAYOUTS:
            repo, pipe = _workspace_layout(
                tmp_path / f"ov_ws_{layout_name}", layout_name
            )
            with monkeypatch.context() as mp:
                mp.delenv("GOWORK", raising=False)
                assert _overlays_handed(repo, fg).overlays == [{str(pipe): ""}]

        # GOWORK=off and plain module without replace run no `go` command.
        with monkeypatch.context() as mp:
            mp.setenv("GOWORK", "off")
            r_off, _ = _workspace_layout(tmp_path / "ws_off", "replace")
            run_off = _overlays_handed(r_off, fg)
            assert run_off.overlays == [{}]
            assert run_off.commands == []

        with monkeypatch.context() as mp:
            mp.delenv("GOWORK", raising=False)
            r_plain = _go_module_repo(tmp_path / "plain_no_cmd")
            os.mkfifo(r_plain / "zz.go")
            run_p = _overlays_handed(r_plain, fg)
            assert run_p.overlays == [{str(r_plain / "zz.go"): ""}]
            assert run_p.commands == []

        # Bounded replace target listing warns.
        r_cap, _, _, _ = _replace_layout(tmp_path / "cap", "outside")
        run_c = _overlays_handed(r_cap, fg, limits={"listing_limit": 1})
        assert run_c.facts.analysed_modules == (".",)
        assert len(run_c.overlays[0]) <= 1
        assert any(str(tmp_path / "cap" / "lib") in t for t in run_c.warnings)

    # Real gotypes over replace & workspace layouts.
    _needs_go_type_checker()
    for layout_name in _REPLACE_LAYOUTS:
        repo, pipe, _, mod = _replace_layout(
            tmp_path / f"gt_rep_{layout_name}", layout_name
        )
        facts = _go_facts_within_deadline(repo, pipe)
        assert facts.degraded_modules == ()
        assert mod in facts.analysed_modules
    with monkeypatch.context() as mp:
        mp.delenv("GOWORK", raising=False)
        for layout_name in _WORKSPACE_LAYOUTS:
            repo, pipe = _workspace_layout(
                tmp_path / f"gt_ws_{layout_name}", layout_name
            )
            facts = _go_facts_within_deadline(repo, pipe)
            assert facts.degraded_modules == ()
            assert facts.analysed_modules == (".",)


@needs_fifo
def test_go_modfile_goenv_and_directory_link_overlays(
    tmp_path: Path,
    fake_go: FakeGo,
    monkeypatch: pytest.MonkeyPatch,
    records: list[tuple[str, str]],
) -> None:
    _needs_go()
    # 1. Real go list helper with -modfile & graph parity.
    base_mf = tmp_path / "mf_real"
    repo_mf, pipe_mf = _modfile_layout(base_mf)
    with monkeypatch.context() as mp:
        mp.delenv("GOWORK", raising=False)
        mp.setenv("GOFLAGS", "-modfile=alt.mod")
        mp.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
        fake_go.set(helper=_GO_LIST_HELPER)
        with_pipe = _StatefulIngestor()
        _run_within_deadline(_stateful_updater(repo_mf, with_pipe), pipe_mf, force=True)
        assert ls.GO_FRONTEND_ANCHOR_DEGRADED.format(anchor=repo_mf) not in {
            t for _, t in records
        }
        pipe_mf.unlink()
        without_pipe = _StatefulIngestor()
        _stateful_updater(repo_mf, without_pipe).run(force=True)
        assert _graph_lines(with_pipe) == _graph_lines(without_pipe)

    # 2. All _MODFILE_FLAGS parsing cases & negative GOFLAGS & workspace refusal.
    for idx, (modfile, goflags) in enumerate(_MODFILE_FLAGS):
        b = tmp_path / f"mf_{idx}"
        r, p = _modfile_layout(b, modfile)
        with monkeypatch.context() as mp:
            mp.delenv("GOWORK", raising=False)
            mp.setenv("GOFLAGS", goflags.format(root=b))
            assert _overlays_handed(r, fake_go).overlays == [{str(p): ""}], goflags

    for goflags in ("", "-mod=mod", "-modfile=alt.mod -modfile="):
        r, _ = _modfile_layout(tmp_path / f"mf_neg_{abs(hash(goflags))}")
        with monkeypatch.context() as mp:
            mp.delenv("GOWORK", raising=False)
            mp.setenv("GOFLAGS", goflags)
            run = _overlays_handed(r, fake_go)
            assert run.overlays == [{}]
            assert run.commands == []

    b_ws = tmp_path / "mf_ws"
    r_ws, p_ws = _workspace_layout(b_ws, "replace")
    shutil.copy(r_ws / "go.mod", r_ws / "alt.mod")
    with monkeypatch.context() as mp:
        mp.delenv("GOWORK", raising=False)
        mp.setenv("GOFLAGS", "-modfile=alt.mod")
        fake_go.set(helper=_GO_LIST_HELPER)
        assert _go_facts_within_deadline(r_ws, p_ws).degraded_modules == (".",)
        assert _overlays_handed(r_ws, fake_go).overlays == [{}]

    # 3. GOENV kept settings (GOFLAGS & GOWORK): real load, unset/empty env, and env precedence.
    for setting in ("GOFLAGS", "GOWORK"):
        b_env = tmp_path / f"env_{setting}"
        with monkeypatch.context() as mp:
            r, p = _kept_by_go_env(b_env, mp, setting)
            assert _overlays_handed(r, fake_go).overlays == [{str(p): ""}]
            mp.setenv(setting, "")
            assert _overlays_handed(r, fake_go).overlays == [{str(p): ""}]
            mp.delenv(setting, raising=False)
            fake_go.set(helper=_GO_LIST_HELPER)
            facts = _go_facts_within_deadline(r, p)
            assert (facts.degraded_modules, facts.analysed_modules) == ((), (".",))
            mp.setenv(setting, "-mod=mod" if setting == "GOFLAGS" else "off")
            assert _overlays_handed(r, fake_go).overlays == [{}]

    # 4. Pipes behind directory symlinks enter overlay & real go list succeeds.
    for kind in ("outside-replace", "in-repo-replace", "use", "main"):
        b = tmp_path / f"dlnk_{kind}"
        target_pkg = b / "ext_sub"
        _write(target_pkg / "sub.go", "package sub\n\nfunc G() {}\n")
        os.mkfifo(target_pkg / "zz.go")
        repo = b / "repo"
        if kind == "outside-replace":
            lib = b / "lib"
            _write(lib / "go.mod", "module example.com/lib\n\ngo 1.21\n")
            _link(lib / "sub", str(target_pkg), directory=True)
            _write(
                repo / "go.mod",
                "module example.com/app\n\ngo 1.21\n\nrequire example.com/lib v0.0.0\n\nreplace example.com/lib => ../lib\n",
            )
            _write(
                repo / "main.go",
                'package main\n\nimport "example.com/lib/sub"\n\nfunc main() {\n\tsub.G()\n}\n',
            )
            opened = lib / "sub" / "zz.go"
        elif kind == "in-repo-replace":
            lib = repo / "vendor_lib"
            _write(lib / "go.mod", "module example.com/lib\n\ngo 1.21\n")
            _link(lib / "sub", str(target_pkg), directory=True)
            _write(
                repo / "go.mod",
                "module example.com/app\n\ngo 1.21\n\nrequire example.com/lib v0.0.0\n\nreplace example.com/lib => ./vendor_lib\n",
            )
            _write(
                repo / "main.go",
                'package main\n\nimport "example.com/lib/sub"\n\nfunc main() {\n\tsub.G()\n}\n',
            )
            opened = lib / "sub" / "zz.go"
        elif kind == "use":
            lib = b / "lib"
            _write(lib / "go.mod", "module example.com/lib\n\ngo 1.21\n")
            _link(lib / "sub", str(target_pkg), directory=True)
            _write(b / "go.work", "go 1.21\n\nuse (\n\t./repo\n\t./lib\n)\n")
            _write(repo / "go.mod", "module example.com/app\n\ngo 1.21\n")
            _write(
                repo / "main.go",
                'package main\n\nimport "example.com/lib/sub"\n\nfunc main() {\n\tsub.G()\n}\n',
            )
            opened = lib / "sub" / "zz.go"
        else:
            _write(repo / "go.mod", "module example.com/app\n\ngo 1.21\n")
            _link(repo / "sub", str(target_pkg), directory=True)
            _write(
                repo / "main.go",
                'package main\n\nimport "example.com/app/sub"\n\nfunc main() {\n\tsub.G()\n}\n',
            )
            opened = repo / "sub" / "zz.go"
        with monkeypatch.context() as mp:
            mp.delenv("GOWORK", raising=False)
            mp.delenv("GOFLAGS", raising=False)
            run = _overlays_handed(repo, fake_go)
            assert run.overlays
            assert all(ov.get(str(opened)) == "" for ov in run.overlays)
            fake_go.set(helper=_GO_LIST_HELPER)
            assert (
                _go_facts_within_deadline(repo, target_pkg / "zz.go").degraded_modules
                == ()
            )

    # 5. _special_files dual spellings, cycle termination, and independent root-link cap.
    shared = tmp_path / "sp" / "shared"
    shared.mkdir(parents=True)
    os.mkfifo(shared / "zz.go")
    r_sp = tmp_path / "sp" / "repo"
    (r_sp / "a").mkdir(parents=True)
    (r_sp / "b").mkdir(parents=True)
    os.mkfifo(r_sp / "a" / "p.go")
    _link(r_sp / "link_one", str(shared), directory=True)
    _link(r_sp / "link_two", str(shared), directory=True)
    _link(r_sp / "a" / "self_loop", str(r_sp / "a"), directory=True)
    _link(r_sp / "a" / "to_b", str(r_sp / "b"), directory=True)
    _link(r_sp / "b" / "to_a", str(r_sp / "a"), directory=True)
    found, _warnings = _special_files_listed(r_sp, fake_go)
    assert {
        str(r_sp / "link_one" / "zz.go"),
        str(r_sp / "link_two" / "zz.go"),
        str(r_sp / "a" / "p.go"),
        str(r_sp / "b" / "to_a" / "p.go"),
    } <= found

    r_root = tmp_path / "sp_root" / "repo"
    (r_root / "real").mkdir(parents=True)
    os.mkfifo(r_root / "real" / "unlinked.go")
    other = tmp_path / "sp_root" / "other"
    other.mkdir()
    os.mkfifo(other / "linked.go")
    _link(r_root / "a_to_root", "/", directory=True)
    _link(r_root / "z_other", str(other), directory=True)
    found_r, warnings_r = _special_files_listed(
        r_root, fake_go, limits={"listing_limit": 5}
    )
    assert {
        str(r_root / "real" / "unlinked.go"),
        str(r_root / "z_other" / "linked.go"),
    } <= found_r
    assert any(str(r_root / "a_to_root") in t for t in warnings_r)


def test_undecodable_non_utf8_names_skipped_across_walks_and_overlays(
    tmp_path: Path,
    mock_ingestor: MagicMock,
    records: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _undecodable_repo(tmp_path / "walk")
    undecodable: list[str] = []
    assert [
        rel
        for _d, _n, rel in walk_eligible_files(repo, on_undecodable=undecodable.append)
    ] == ["a.py", "pkg/__init__.py"]
    assert sorted(path_utils.readable_name(rel) for rel in undecodable) == _UNDECODABLE

    create_and_run_updater(repo, mock_ingestor)
    assert _unstorable(mock_ingestor) == []
    assert get_node_names(mock_ingestor, cs.NodeLabel.FUNCTION) == {"repo.a.a"}
    assert sorted(json.loads(state_file(repo, cs.HASH_CACHE_FILENAME).read_text())) == [
        "a.py",
        "pkg/__init__.py",
    ]
    warns = [t for lvl, t in records if lvl == "WARNING" and "UTF-8" in t]
    assert len(warns) == 1
    assert all(n in warns[0] for n in _UNDECODABLE)

    # Go sibling edit & Python package flip skip undecodable sibling.
    with monkeypatch.context() as mp:
        mp.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
        r_go = tmp_path / "go_u"
        _write(r_go / "go.mod", "module example.com/m\n\ngo 1.21\n")
        _write(r_go / "a.go", "package main\n\nfunc a() int {\n\treturn 1\n}\n")
        _make_undecodable(
            r_go, b"bad\xff.go", "package main\n\nfunc b() int {\n\treturn 2\n}\n"
        )
        m_go = _MockIngestor()
        u_go = create_and_run_updater(r_go, m_go)
        m_go.reset_mock()
        edited = _write(
            r_go / "a.go", "package main\n\nfunc a() int {\n\treturn 3\n}\n"
        )
        CodeChangeEventHandler(u_go, debounce_seconds=0).dispatch(
            FileModifiedEvent(str(edited))
        )
        assert "a.go" in _emitted_paths(m_go)
        assert _unstorable(m_go) == []

    r_pkg = tmp_path / "pkg_u"
    _write(r_pkg / "pkg" / "core.py", "def helper():\n    return 1\n")
    _make_undecodable(r_pkg / "pkg", b"bad\xff.py", "def g():\n    return 2\n")
    m_pkg = _MockIngestor()
    u_pkg = create_and_run_updater(r_pkg, m_pkg)
    m_pkg.reset_mock()
    u_pkg.reingest((_write(r_pkg / "pkg" / "__init__.py", ""),))
    assert "pkg/core.py" in _emitted_paths(m_pkg)
    assert _unstorable(m_pkg) == []

    # Rust workspace crate roots & Java delombok overlay skip undecodable entries.
    r_rs = tmp_path / "rs_u"
    _write(r_rs / cs.PKG_CARGO_TOML, '[workspace]\nmembers = ["crates/*"]\n')
    _write(r_rs / "crates" / "app" / cs.PKG_CARGO_TOML, '[package]\nname = "app"\n')
    _write(r_rs / "crates" / "app" / "src" / "lib.rs", "pub fn run() {}\n")
    bad_mem = _make_undecodable(r_rs / "crates", b"other\xff")
    _write(bad_mem / cs.PKG_CARGO_TOML, '[package]\nname = "other"\n')
    parsers, queries = load_parsers()
    u_rs = GraphUpdater(
        ingestor=_MockIngestor(), repo_path=r_rs, parsers=parsers, queries=queries
    )
    assert u_rs.factory.import_processor._rust_workspace_crate_roots() == {
        "app": (("crates", "app"), ("crates", "app", "src"), "lib")
    }

    r_jv = tmp_path / "jv_u" / "repo"
    src_root = r_jv / "src" / "main" / "java"
    expanded = tmp_path / "jv_u" / "expanded"
    _write(src_root / "Good.java", "class Good {}\n")
    _write(expanded / "Good.java", "class Good { int x; }\n")
    _make_undecodable(src_root, b"Bad\xff.java", "class Bad {}\n")
    _make_undecodable(expanded, b"Bad\xff.java", "class Bad { int y; }\n")
    overlay = _overlay_from_root(r_jv, src_root, expanded)
    assert sorted(overlay) == ["src/main/java/Good.java"]
    assert overlay_identity(overlay)


def test_watcher_link_filtering_and_replacement(
    temp_repo: Path, mock_updater: MagicMock, tmp_path: Path
) -> None:
    outside = temp_repo.parent / f"{temp_repo.name}-outside.py"
    _write(outside, "def outside_fn():\n    return 1\n")
    _write(temp_repo / "core.py", "def helper():\n    return 1\n")
    _link(temp_repo / "alias.py", "core.py")
    _link(temp_repo / "linked.py", str(outside))
    try:
        handler = CodeChangeEventHandler(mock_updater, debounce_seconds=0)
        names = ["alias.py", "core.py", "linked.py"]
        assert {n for n in names if handler._is_relevant(str(temp_repo / n))} == set(
            _walked(temp_repo)
        )

        mock_updater.has_indexed.return_value = False
        handler.dispatch(FileCreatedEvent(str(temp_repo / "linked.py")))
        handler.dispatch(FileCreatedEvent(str(temp_repo / "alias.py")))
        mock_updater.reingest.assert_not_called()

        mock_updater.has_indexed.return_value = True
        alias = temp_repo / "alias.py"
        handler.dispatch(FileDeletedEvent(str(alias)))
        handler.dispatch(FileCreatedEvent(str(alias)))
        assert mock_updater.reingest.call_args_list == [call((), deleted=(alias,))] * 2

        mock_updater.reingest.reset_mock()
        alias.unlink()
        handler.dispatch(FileDeletedEvent(str(alias)))
        mock_updater.reingest.assert_called_once_with((), deleted=(alias,))
    finally:
        outside.unlink(missing_ok=True)

    # Stateful watcher replacement & reingest deletion of replaced/deleted file.
    r1 = tmp_path / "w_rep"
    _write(r1 / "core.py", "def helper():\n    return 1\n")
    _write(r1 / "old.py", "def old_fn():\n    return 2\n")
    st1 = _StatefulIngestor()
    u1 = _stateful_updater(r1, st1)
    u1.run(force=True)
    (r1 / "old.py").unlink()
    _link(r1 / "old.py", "core.py")
    h1 = CodeChangeEventHandler(u1, debounce_seconds=0)
    h1.dispatch(FileDeletedEvent(str(r1 / "old.py")))
    h1.dispatch(FileCreatedEvent(str(r1 / "old.py")))
    assert _function_qns(st1) == {"w_rep.core.helper"}
    assert sorted(json.loads(state_file(r1, cs.HASH_CACHE_FILENAME).read_text())) == [
        "core.py"
    ]

    for replace_with_link in (True, False):
        rp, st, up = _remove_indexed_file(
            tmp_path / f"ri_{replace_with_link}", replace_with_link=replace_with_link
        )
        up.reingest((), deleted=(rp / "old.py",))
        assert _file_paths(st) == {"core.py"}


def test_sibling_predicates_and_other_walks_skip_links_and_junction_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sibling predicates.
    s1 = tmp_path / "sib"
    _write(s1 / "src" / "foo.ts", "export const a = 1;\n")
    decl = _write(s1 / "types" / "foo.d.ts", "export const a: 1;\n")
    _link(s1 / "types" / "foo.ts", "../src/foo.ts")
    assert not has_implementation_sibling(decl, s1)

    decl2 = _write(s1 / "real" / "foo.d.ts", "export const a: 1;\n")
    _write(s1 / "real" / "foo.ts", "export const a = 1;\n")
    assert has_implementation_sibling(decl2, s1)

    mod = _write(s1 / "pkg" / "m.py", "X = 1\n")
    _write(s1 / "web" / "m.js", "export const x = 1;\n")
    _link(s1 / "pkg" / "m.js", "../web/m.js")
    assert not has_other_language_sibling(mod, s1)

    # Contracts, AstGrep, and interactive excludable-directory detection skip links.
    w1 = tmp_path / "walks"
    _write(w1 / "api" / "things.json", json.dumps(_OPENAPI))
    _link(w1 / "api" / "alias.json", "things.json")
    assert [op.contract for op in discover_contract_operations(w1)] == ["api/things"]

    _write(w1 / "core.py", "API_TOKEN = 1\n")
    _link(w1 / "alias.py", "core.py")
    assert [
        m["file"]
        for m in AstGrepService(project_root=str(w1)).search(
            pattern="API_TOKEN", language="python"
        )
    ] == ["core.py"]

    _write(tmp_path / "shared_ex" / "node_modules" / "dep" / "index.js", "x\n")
    r_ex = tmp_path / "repo_ex"
    _write(r_ex / "node_modules" / "own" / "index.js", "x\n")
    _link(r_ex / "linked", "../shared_ex", directory=True)
    assert detect_excludable_directories(r_ex) == {"node_modules"}

    # None of the discovery walks loop on a junction.
    for idx, (files, find) in enumerate(
        [
            ({"pkg/__init__.py": ""}, discover_python_source_roots),
            ({"package.json": '{"name": "looped"}'}, discover_js_workspace_packages),
            ({"go.mod": "module example.com/looped\n"}, discover_go_module_paths),
            (
                {"pubspec.yaml": "name: looped\n", "lib/looped.dart": ""},
                discover_dart_packages,
            ),
            ({"pom.xml": "<project />\n"}, java_generated._build_dirs),
            ({"api.json": json.dumps(_OPENAPI)}, discover_contract_operations),
            ({"App.csproj": "<Project />\n"}, find_csharp_project),
        ]
    ):
        rj = tmp_path / f"jloop_{idx}"
        _write(rj / "F" / "x.py", "X = 1\n")
        loop = rj / "F" / "J1"
        for rel, text in files.items():
            _write(loop / rel, text)
        assert find(rj)
        with monkeypatch.context() as mp:
            _as_junctions(mp, {loop: rj / "F"})
            assert not find(rj)


def test_package_prune_scope_across_projects_checkouts_and_links(
    tmp_path: Path,
) -> None:
    # 1. Pruning one project leaves another project's package.
    st1 = _StatefulIngestor()
    alpha = _package_repo(tmp_path / "p1", "alpha")
    beta = _package_repo(tmp_path / "p1", "beta")
    _sync(alpha, st1, "alpha", force=True)
    _sync(beta, st1, "beta", force=True)
    (alpha / "pkg" / "__init__.py").unlink()
    _sync(alpha, st1, "alpha", force=False)
    assert "alpha.pkg" not in _packages(st1)
    assert "beta.pkg" in _packages(st1)

    # 2. Shared project name leaves other checkout's package & _delete_package itself is scoped.
    st2 = _StatefulIngestor()
    mine = _package_repo(tmp_path / "p2", "mine")
    other = _package_repo(tmp_path / "p2", "other")
    _sync(mine, st2, "shared", force=True)
    _sync(other, st2, "shared", force=True)
    (mine / "pkg" / "__init__.py").unlink()
    _sync(mine, st2, "shared", force=False)
    assert "shared.pkg" in _packages(st2)

    parsers, queries = load_parsers()
    mine_pkg = (mine / "pkg").resolve().as_posix()
    other_pkg = (other / "pkg").resolve().as_posix()
    GraphUpdater(
        ingestor=st2,
        repo_path=mine,
        parsers=parsers,
        queries=queries,
        project_name="shared",
    )._delete_package(st2, "shared.pkg", mine_pkg)
    GraphUpdater(
        ingestor=st2,
        repo_path=other,
        parsers=parsers,
        queries=queries,
        project_name="elsewhere",
    )._delete_package(st2, "shared.pkg", other_pkg)
    assert "shared.pkg" in _packages(st2)
    GraphUpdater(
        ingestor=st2,
        repo_path=other,
        parsers=parsers,
        queries=queries,
        project_name="shared",
    )._delete_package(st2, "shared.pkg", other_pkg)
    assert "shared.pkg" not in _packages(st2)

    # 3. Package behind outside link is pruned while unrelated outside checkout package stays.
    r3 = _package_repo(tmp_path / "p3", "repo")
    target = tmp_path / "p3" / "outside" / "lib"
    _write(target / "__init__.py", "")
    _link(r3 / "pkg" / "linkdir", "../../outside/lib", directory=True)
    st3 = _StatefulIngestor()
    _sync(r3, st3, "proj", force=True)
    pkg_lbl = cs.NodeLabel.PACKAGE.value
    st3.ensure_node_batch(
        pkg_lbl,
        {
            cs.KEY_QUALIFIED_NAME: "proj.pkg.linkdir",
            cs.KEY_NAME: "linkdir",
            cs.KEY_PATH: "pkg/linkdir",
            cs.KEY_ABSOLUTE_PATH: target.resolve().as_posix(),
        },
    )
    st3.ensure_relationship_batch(
        (pkg_lbl, cs.KEY_QUALIFIED_NAME, "proj.pkg"),
        cs.RelationshipType.CONTAINS_PACKAGE,
        (pkg_lbl, cs.KEY_QUALIFIED_NAME, "proj.pkg.linkdir"),
    )
    st3.ensure_node_batch(
        pkg_lbl,
        {
            cs.KEY_QUALIFIED_NAME: "proj.vendor",
            cs.KEY_NAME: "vendor",
            cs.KEY_PATH: "vendor",
            cs.KEY_ABSOLUTE_PATH: (tmp_path / "p3" / "elsewhere" / "vendor").as_posix(),
        },
    )
    edited = _write(r3 / "pkg" / "m.py", "X = 2\n")
    force_mtime_after_cache(r3, edited)
    _sync(r3, st3, "proj", force=False)
    assert "proj.pkg.linkdir" not in _packages(st3)
    assert {
        "proj.pkg",
        "proj.vendor",
    } <= _packages(st3)

    # 4. Link to other checkout's package leaves it; link-derived sibling beside it is pruned.
    st4 = _StatefulIngestor()
    other4 = _package_repo(tmp_path / "p4", "other")
    mine4 = tmp_path / "p4" / "mine"
    main4 = _write(mine4 / "main.py", "X = 1\n")
    _link(mine4 / "pkg", "../other/pkg", directory=True)
    _link(mine4 / "vendored", "../other/pkg", directory=True)
    _sync(mine4, st4, "shared", force=True)
    _sync(other4, st4, "shared", force=True)
    st4.ensure_node_batch(
        pkg_lbl,
        {
            cs.KEY_QUALIFIED_NAME: "shared.vendored",
            cs.KEY_NAME: "vendored",
            cs.KEY_PATH: "vendored",
            cs.KEY_ABSOLUTE_PATH: (other4 / "pkg").resolve().as_posix(),
        },
    )
    _write(mine4 / "main.py", "X = 2\n")
    force_mtime_after_cache(mine4, main4)
    _sync(mine4, st4, "shared", force=False)
    assert "shared.pkg" in _packages(st4)
    assert "shared.vendored" not in _packages(st4)


def test_python_stub_beside_linked_or_real_implementation_and_transition(
    tmp_path: Path,
) -> None:
    def _impl(root: Path, rel: str, *, inside: bool) -> str:
        if inside:
            _write(root / "proj" / "lib" / rel, _IMPL)
            return f"lib/{rel}"
        _write(root / "vendor" / rel, _IMPL)
        return f"../vendor/{rel}"

    def _builders() -> list[tuple[str, Callable[[Path, bool], Path], str]]:
        def f_link(r: Path, inside: bool) -> Path:
            t = _impl(r, "x.py", inside=inside)
            s = _write(r / "proj" / "x.pyi", _STUB)
            _link(r / "proj" / "x.py", t)
            return s

        def d_link(r: Path, inside: bool) -> Path:
            t = _impl(r, "x/__init__.py", inside=inside)
            s = _write(r / "proj" / "x.pyi", _STUB)
            _link(r / "proj" / "x", Path(t).parent.as_posix(), directory=True)
            return s

        def i_link(r: Path, inside: bool) -> Path:
            t = _impl(r, "x.py", inside=inside)
            s = _write(r / "proj" / "x.pyi", _STUB)
            (r / "proj" / "x").mkdir()
            _link(r / "proj" / "x" / "__init__.py", f"../{t}")
            return s

        def ii_link(r: Path, inside: bool) -> Path:
            t = _impl(r, "x.py", inside=inside)
            s = _write(r / "proj" / "pkg" / "__init__.pyi", _STUB)
            _link(r / "proj" / "pkg" / "__init__.py", f"../{t}")
            return s

        return [
            ("file", f_link, "proj.x"),
            ("pkg_dir", d_link, "proj.x"),
            ("pkg_init", i_link, "proj.x"),
            ("init_stub", ii_link, "proj.pkg"),
        ]

    for name, build, module in _builders():
        for inside in (True, False):
            base = tmp_path / f"s_{name}_{inside}"
            stub = build(base, inside)
            repo = base / "proj"
            assert not python_stub_has_implementation(stub, repo), (name, inside)
            if inside or name == "file":
                mock = _MockIngestor()
                create_and_run_updater(repo, mock)
                assert _module_paths(mock).get(module) == {
                    stub.relative_to(repo).as_posix()
                }
                assert f"{module}.f" in get_node_names(mock, cs.NodeLabel.FUNCTION)

    # Real implementation controls & linked repo root.
    c_file = tmp_path / "ctrl_file"
    s_f = _write(c_file / "x.pyi", _STUB)
    _write(c_file / "x.py", _IMPL)
    assert python_stub_has_implementation(s_f, c_file)

    c_pkg = tmp_path / "ctrl_pkg"
    s_p = _write(c_pkg / "x.pyi", _STUB)
    _write(c_pkg / "x" / "__init__.py", _IMPL)
    assert python_stub_has_implementation(s_p, c_pkg)

    c_init = tmp_path / "ctrl_init"
    s_i = _write(c_init / "pkg" / "__init__.pyi", _STUB)
    _write(c_init / "pkg" / "__init__.py", _IMPL)
    assert python_stub_has_implementation(s_i, c_init)

    c_none = tmp_path / "ctrl_none"
    assert not python_stub_has_implementation(_write(c_none / "x.pyi", _STUB), c_none)

    c_root = tmp_path / "ctrl_root"
    _write(c_root / "repo" / "x.py", _IMPL)
    _write(c_root / "repo" / "x.pyi", _STUB)
    entry = c_root / "repo-link"
    _link(entry, "repo", directory=True)
    assert python_stub_has_implementation(entry / "x.pyi", entry)

    c_e2e = tmp_path / "ctrl_e2e" / "proj"
    _write(c_e2e / "x.py", _IMPL)
    _write(c_e2e / "x.pyi", _STUB + "def only_in_stub() -> None: ...\n")
    m_e2e = _MockIngestor()
    create_and_run_updater(c_e2e, m_e2e)
    assert _module_paths(m_e2e).get("proj.x") == {"x.py"}
    assert "proj.x.f" in get_node_names(m_e2e, cs.NodeLabel.FUNCTION)
    assert "proj.x.only_in_stub" not in get_node_names(m_e2e, cs.NodeLabel.FUNCTION)

    # Real implementation replaced by a link: both sync and reingest hand module to stub.
    for mode in ("sync", "reingest"):
        repo = tmp_path / f"flip_{mode}" / "proj"
        _write(repo / "lib" / "x.py", _IMPL)
        _write(repo / "x.py", "def g():\n    return 2\n")
        _write(repo / "x.pyi", _STUB)
        st = _StatefulIngestor()
        up = _stateful_updater(repo, st)
        up.run(force=True)
        assert _stored_module_path(st, "proj.x") == "x.py"
        (repo / "x.py").unlink()
        _link(repo / "x.py", "lib/x.py")
        if mode == "sync":
            _stateful_updater(repo, st).run()
        else:
            up.reingest((), deleted=(repo / "x.py",))
        assert _stored_module_path(st, "proj.x") == "x.pyi"
        assert _function_qns(st) == {"proj.x.f", "proj.lib.x.f"}


def test_reingest_skips_links_on_package_flip_and_same_stem_survivor(
    tmp_path: Path,
) -> None:
    # Package flip skips symlink sibling while still re-parsing real sibling onto new Package.
    r1 = tmp_path / "pflip"
    _write(r1 / "pkg" / "core.py", "def helper():\n    return 1\n")
    _link(r1 / "pkg" / "alias.py", "core.py")
    st1 = _StatefulIngestor()
    u1 = _stateful_updater(r1, st1)
    u1.run(force=True)
    u1.reingest((_write(r1 / "pkg" / "__init__.py", ""),))
    assert "pflip.pkg" in _packages(st1)
    assert _function_qns(st1) == {"pflip.pkg.core.helper"}
    assert "pkg/alias.py" not in _file_paths(st1)
    assert "pkg/alias.py" not in json.loads(
        state_file(r1, cs.HASH_CACHE_FILENAME).read_text()
    )
    contains = {
        (e[1], e[4])
        for e in st1.keyed_edges
        if e[2] == cs.RelationshipType.CONTAINS_MODULE.value
    }
    assert ("pflip.pkg", "pflip.pkg.core") in contains

    # Same-stem survivor skips symlink.
    r2 = tmp_path / "stem"
    _write(r2 / "web" / "m.js", "export function shown() {\n  return 1;\n}\n")
    (r2 / "pkg").mkdir()
    _link(r2 / "pkg" / "m.js", "../web/m.js")
    st2 = _StatefulIngestor()
    u2 = _stateful_updater(r2, st2)
    u2.run(force=True)
    before = _function_qns(st2)
    u2.reingest((_write(r2 / "pkg" / "m.py", "def own():\n    return 1\n"),))
    assert _function_qns(st2) == before | {"stem.pkg.m.own"}
    assert "pkg/m.js" not in _file_paths(st2)
